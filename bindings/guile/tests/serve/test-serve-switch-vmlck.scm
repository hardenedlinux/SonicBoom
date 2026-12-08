;;; SonicBoom — inference service: a model switch returns its host pins
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Run from the repository root (needs GNU Artanis, the Qwen3.6 GGUF, the
;;; MOSS-Image model and a CUDA device; skips cleanly when any is absent):
;;;
;;;   LD_LIBRARY_PATH=build/core guile -L bindings/guile/scheme \
;;;       bindings/guile/tests/serve/test-serve-switch-vmlck.scm
;;;
;;; Serving an MoE model pins its GGUF expert ranges in place for direct DMA.
;;; The residency manager unloads the chat model when an image request makes
;;; the image model resident, and the unload must give those pins back. The
;;; test starts a real-backend server with Qwen3.6 and switches it twice with
;;; ordinary /v1 requests — chat (Qwen3.6), image (MOSS-Image; Qwen3.6 is
;;; unloaded), chat again (Qwen3.6 reloaded) — reading the server's VmLck in
;;; /proc/<pid>/status each time:
;;;
;;;   - after the first chat request the chat model has had a pool, so its
;;;     expert ranges may be pinned (VmLck >= the post-startup value);
;;;   - after the image request the chat model is gone, so VmLck is back
;;;     within 1 MiB of the post-startup value (before any pool existed);
;;;   - after the second chat request the reloaded model serves again.

(use-modules (srfi srfi-1)
             (srfi srfi-64)
             (ice-9 match)
             (ice-9 rdelim)
             (rnrs bytevectors)
             (web client)
             (web response)
             (json)
             (sonicboom ffi))

;;; ---------------------------------------------------------------------------
;;; Preconditions

(define root (or (getenv "SONICBOOM_SRC_DIR") "."))
(define qwen36
  (let ((env (getenv "SONICBOOM_QWEN36_GGUF")))
    (if (and env (not (string-null? env)))
        env
        (string-append root "/models/Qwen3.6-35B-A3B-Q4_K_M.gguf"))))
(define image-dir
  (or (getenv "SONICBOOM_MOSS_IMAGE_DIR")
      (string-append root "/models/MOSS-Image-SFT")))

(define (artanis-available?)
  (catch #t (lambda () (resolve-interface '(artanis artanis)) #t) (lambda _ #f)))

(define (cuda-build?)
  (let ((cuda (assq-ref (build-info) 'cuda)))
    (and cuda (eq? (assq-ref cuda 'enabled) #t))))

(unless (and (artanis-available?)
             (file-exists? qwen36)
             (file-exists? (string-append image-dir "/transformer"))
             (file-exists? "/dev/nvidia0")
             (cuda-build?))
  (format (current-error-port)
          "SKIP: needs GNU Artanis, ~a, ~a/transformer and a CUDA build~%"
          qwen36 image-dir)
  (exit 0))

;;; ---------------------------------------------------------------------------
;;; The server, and its locked-page count

(define (free-port)
  (let ((s (socket PF_INET SOCK_STREAM 0)))
    (bind s AF_INET INADDR_LOOPBACK 0)
    (let ((p (sockaddr:port (getsockname s))))
      (close s)
      p)))

(define port (free-port))
(define base (format #f "http://127.0.0.1:~a" port))
(define tmp (or (getenv "TMPDIR") "/tmp"))
(define log-file (format #f "~a/sonicboom-serve-switch-~a.log" tmp (getpid)))

(define server-pid
  (let ((pid (primitive-fork)))
    (if (zero? pid)
        (let ((out (open-output-file log-file)))
          (dup2 (fileno out) 1)
          (dup2 (fileno out) 2)
          (execlp "guile" "guile" "-L" "bindings/guile/scheme"
                  "bindings/guile/scheme/sonicboom/serve/app.scm"
                  "--backend" "real"
                  "--model" qwen36 "--model-id" "qwen36"
                  "--image-model" image-dir
                  "--port" (number->string port) "--queue" "1"
                  "--runtime-dir" (format #f "~a/sonicboom-serve-switch-~a"
                                          tmp (getpid))))
        pid)))

(define (stop-server)
  (catch #t (lambda () (kill server-pid SIGKILL) (waitpid server-pid)) (lambda _ #f)))

;; VmLck from /proc/<pid>/status, in kB, or #f.
(define (vmlck-kb pid)
  (catch #t
    (lambda ()
      (with-input-from-file (format #f "/proc/~a/status" pid)
        (lambda ()
          (let loop ()
            (let ((line (read-line)))
              (cond
               ((eof-object? line) #f)
               ((string-prefix? "VmLck:" line)
                (string->number (cadr (string-tokenize line))))
               (else (loop))))))))
    (lambda _ #f)))

(define* (http method path #:optional body)
  ;; -> (status . json)
  (call-with-values
      (lambda ()
        (http-request (string-append base path) #:method method
                      #:body (and body (string->utf8 (if (string? body)
                                                         body
                                                         (scm->json-string body))))
                      #:headers '((content-type application/json))
                      #:decode-body? #f #:keep-alive? #f))
    (lambda (resp bv)
      (cons (response-code resp)
            (and bv (> (bytevector-length bv) 0)
                 (catch #t (lambda () (json-string->scm (utf8->string bv)))
                   (lambda _ (utf8->string bv))))))))

(define (jref obj . path)
  (fold (lambda (k o)
          (cond ((not o) #f)
                ((integer? k) (and (vector? o) (< k (vector-length o)) (vector-ref o k)))
                (else (match (assoc k o) ((_ . v) v) (#f #f)))))
        obj path))

(define (wait-for-server)
  (let lp ((i 0))
    (cond ((catch #t (lambda () (= 200 (car (http 'GET "/health"))))
                  (lambda _ #f)) #t)
          ((> i 1200) #f)  ; loading a 35B model takes minutes
          (else (usleep 500000) (lp (1+ i))))))

(define (chat-turn)
  (http 'POST "/v1/chat/completions"
        `(("model" . "qwen36")
          ("messages" . #((("role" . "user") ("content" . "Hello"))))
          ("max_tokens" . 4))))

;; The server's error object carries the ABI's message (a failed unload names
;; its reason); print it with the test's own diagnostics.
(define (report-failure label status body)
  (unless (= 200 status)
    (format (current-error-port) "  ~a failed: ~s~%" label body)))

;;; ---------------------------------------------------------------------------
;;; The switches

(test-begin "sonicboom-serve-switch-vmlck")

(define (run-checks)
  (test-assert "the server starts and loads Qwen3.6" (wait-for-server))
  ;; Startup loads the chat model; the expert pool, and so the pins, only
  ;; appear when a request asks it to route.
  (let ((l0 (vmlck-kb server-pid)))
    (test-assert "VmLck is readable at startup" (integer? l0))
    (match (chat-turn)
      ((status . body)
       (test-equal "first chat request: 200" 200 status)
       (test-assert "first chat request: content"
         (string? (jref body "choices" 0 "message" "content")))))
    (let ((l1 (vmlck-kb server-pid)))
      (test-assert "VmLck is readable after the chat request" (integer? l1))
      ;; A pool may have pinned ranges; never a drop.
      (test-assert "the chat model's pins do not shrink the locked set"
        (and (integer? l0) (integer? l1) (>= l1 l0)))
      ;; An image request makes the image model resident, which unloads the
      ;; chat model through the same bundle destructor serve uses on a switch.
      (match (http 'POST "/v1/images/generations"
                   `(("prompt" . "a red fox") ("size" . "64x64")
                     ("steps" . 2) ("response_format" . "b64_json")))
        ((status . body)
         (report-failure "first image request" status body)
         (test-equal "image request: 200" 200 status)
         (test-assert "image request: one image"
           (= 1 (vector-length (jref body "data"))))))
      (let ((l2 (vmlck-kb server-pid)))
        (test-assert "VmLck is readable after the image request" (integer? l2))
        (format (current-error-port)
                "  VmLck: ~a kB at startup, ~a after chat, ~a after the switch~%"
                l0 l1 l2)
        (test-assert "the unloaded chat model's host pins are gone (within 1 MiB)"
          (and (integer? l0) (integer? l2) (<= (- l2 l0) 1024))))
      ;; Switch back: the chat model reloads and serves again.
      (match (chat-turn)
        ((status . body)
         (test-equal "chat after the switch: 200" 200 status)
         (test-assert "chat after the switch: content"
           (string? (jref body "choices" 0 "message" "content")))))
      ;; A second switch away from the chat model must return the pins again:
      ;; the unload path has now run for a reloaded bundle too.
      (match (http 'POST "/v1/images/generations"
                   `(("prompt" . "a blue fox") ("size" . "64x64")
                     ("steps" . 2) ("response_format" . "b64_json")))
        ((status . body)
         (report-failure "second image request" status body)
         (test-equal "second image request: 200" 200 status)
         (test-assert "second image request: one image"
           (= 1 (vector-length (jref body "data"))))))
      (let ((l3 (vmlck-kb server-pid)))
        (test-assert "VmLck is readable after the second switch" (integer? l3))
        (format (current-error-port)
                "  VmLck: ~a kB after the second switch~%" l3)
        (test-assert "the second switch returns the pins too (within 1 MiB)"
          (and (integer? l0) (integer? l3) (<= (- l3 l0) 1024)))))))

(dynamic-wind (lambda () #t) run-checks stop-server)

(define failures (test-runner-fail-count (test-runner-current)))
(test-end "sonicboom-serve-switch-vmlck")
(exit (if (zero? failures) 0 1))
