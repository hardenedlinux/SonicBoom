;;; SonicBoom — inference service: multimodal gateway and remote CLI tests
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Drives serve/app.scm with --models-dir models --backend mock: discovery,
;;; the multimodal endpoints, async video jobs, the static Web UI, input
;;; validation, and `boom --remote URL SUBCOMMAND'.

(use-modules (srfi srfi-1)
             (srfi srfi-64)
             (ice-9 popen)
             (ice-9 match)
             (ice-9 rdelim)
             (ice-9 binary-ports)
             (ice-9 textual-ports)
             (rnrs bytevectors)
             (web client)
             (web response)
             (json)
             (sonicboom serve openai))

(define (free-port)
  (let ((s (socket PF_INET SOCK_STREAM 0)))
    (bind s AF_INET INADDR_LOOPBACK 0)
    (let ((p (sockaddr:port (getsockname s))))
      (close s)
      p)))

(define port (free-port))
(define base (format #f "http://127.0.0.1:~a" port))
(define tmp (or (getenv "TMPDIR") "/tmp"))
(define tag (format #f "~a-~a" (getpid) (random 1000000)))
(define rt (format #f "~a/sonicboom-serve-mm-~a" tmp tag))
(define log-file (string-append rt ".log"))

(define* (spawn-server)
  (let ((pid (primitive-fork)))
    (if (zero? pid)
        (let ((out (open-output-file log-file)))
          (dup2 (fileno out) 1)
          (dup2 (fileno out) 2)
          (execlp "guile" "guile" "--no-auto-compile"
                  "-L" "bindings/guile/scheme"
                  "bindings/guile/scheme/sonicboom/serve/app.scm"
                  "--backend" "mock" "--models-dir" "models"
                  "--port" (number->string port)
                  "--runtime-dir" rt))
        pid)))

(define server-pid (spawn-server))

(define (stop-server)
  (catch #t (lambda () (kill server-pid SIGKILL) (waitpid server-pid)) (lambda _ #f))
  (catch #t (lambda () (delete-file rt)) (lambda _ #f))
  (catch #t (lambda () (delete-file log-file)) (lambda _ #f)))

(define (jref obj . path)
  (fold (lambda (k o)
          (cond ((not o) #f)
                ((integer? k) (and (vector? o) (< k (vector-length o)) (vector-ref o k)))
                (else (match (assoc k o) ((_ . v) v) (#f #f)))))
        obj path))

(define* (http-bytes method path #:optional body)
  ;; -> (status headers bytes)
  (call-with-values
      (lambda ()
        (http-request (string-append base path) #:method method
                      #:body (and body (string->utf8
                                        (if (string? body) body
                                            (scm->json-string body))))
                      #:headers '((content-type application/json))
                      #:decode-body? #f #:keep-alive? #f))
    (lambda (resp bv)
      (values (response-code resp) (response-headers resp)
              (or bv #vu8())))))

(define* (http-json method path #:optional body)
  (call-with-values (lambda () (http-bytes method path body))
    (lambda (status headers bytes)
      (cons status
            (and (> (bytevector-length bytes) 0)
                 (catch #t
                   (lambda () (json->scm (open-input-string (utf8->string bytes))))
                   (lambda _ (utf8->string bytes))))))))

(define (header-value headers name)
  (any (lambda (h)
         (and (string-ci=? (symbol->string (car h)) name)
              (let ((v (cdr h)))
                (cond
                 ((string? v) v)
                 ((pair? v) (let ((x (car v)))
                              (if (symbol? x) (symbol->string x)
                                  (format #f "~a" x))))
                 ((symbol? v) (symbol->string v))
                 (else "")))))
       headers))

(define (wait-for-server)
  (let lp ((i 0))
    (cond
     ((catch #t (lambda () (= 200 (car (http-json 'GET "/health")))) (lambda _ #f)) #t)
     ((> i 240) #f)
     (else (usleep 250000) (lp (1+ i))))))

;; Tiny 8x8 P6 PPM input for the matte endpoint.
(define (tiny-ppm)
  (let* ((header (string->utf8 "P6\n8 8\n255\n"))
         (pixels (make-bytevector 192 128))
         (out (make-bytevector (+ (bytevector-length header) 192))))
    (bytevector-copy! header 0 out 0 (bytevector-length header))
    (bytevector-copy! pixels 0 out (bytevector-length header) 192)
    out))

(define (remote-command . args)
  ;; Run `boom --remote BASE ARGS...' through the real main entry point,
  ;; returning (status . stdout). stderr is discarded.
  (let* ((cmd (string-join
               (append (list "guile" "--no-auto-compile"
                             "-L" "bindings/guile/scheme"
                             "bindings/guile/scheme/sonicboom/cli/main.scm"
                             "--remote" base)
                       args)
               " "))
         (port (open-input-pipe (string-append cmd " 2>/dev/null")))
         (text (get-string-all port))
         (status (close-pipe port)))
    (cons status text)))

(test-begin "sonicboom-serve-multimodal")

(if (not (wait-for-server))
    (begin
      (display "server failed to start; log:\n")
      (catch #t (lambda () (display (call-with-input-file log-file get-string-all)))
        (lambda _ #f))
      (stop-server)
      (error "mock server did not start")))

;; --- discovery / model catalog ---------------------------------------------
(test-group "models"
  (let* ((r (http-json 'GET "/v1/models"))
         (data (jref (cdr r) "data"))
         (kinds (and (vector? data)
                     (map (lambda (m) (jref m "kind")) (vector->list data)))))
    (test-assert "200" (= 200 (car r)))
    (test-assert "all multimodal kinds discovered"
      (every (lambda (k) (member k kinds))
             '("chat" "image" "tts" "video" "matte" "foley" "classify")))
    (test-equal "moss-image is image" "image"
      (jref (cdr (http-json 'GET "/v1/models/moss-image")) "kind"))
    (test-equal "qwen3-tts alias resolves" "tts"
      (jref (cdr (http-json 'GET "/v1/models/qwen3-tts")) "kind"))
    (test-assert "unknown model 404"
      (= 404 (car (http-json 'GET "/v1/models/does-not-exist"))))))

;; --- Web UI ----------------------------------------------------------------
(test-group "web-ui"
  (call-with-values (lambda () (http-bytes 'GET "/"))
    (lambda (status headers bytes)
      (let ((html (utf8->string bytes)))
        (test-equal "root 200" 200 status)
        (test-assert "html content type"
          (string-prefix? "text/html" (or (header-value headers "content-type") "")))
        (test-assert "under 30 KB" (< (bytevector-length bytes) 30720))
        (test-assert "has tabs"
          (and (string-contains html "Chat") (string-contains html "Image")
               (string-contains html "TTS") (string-contains html "Matte")
               (string-contains html "Classify") (string-contains html "Models")))
        (test-assert "calls endpoints"
          (and (string-contains html "/v1/chat/completions")
               (string-contains html "/v1/audio/speech")
               (string-contains html "/v1/images/matte"))))))
  (call-with-values (lambda () (http-bytes 'GET "/index.html"))
    (lambda (status headers bytes)
      (test-equal "index 200" 200 status)
      (test-assert "index has doctype"
        (string-prefix? "<!doctype html" (utf8->string bytes))))))

;; --- OpenAI completions compatibility --------------------------------------
(test-group "completions"
  (let* ((r (http-json 'POST "/v1/completions"
                       '(("model" . "gemma-4-E4B-it-Q5_K_M")
                         ("prompt" . "hello") ("max_tokens" . 8))))
         (obj (cdr r))
         (ch (jref obj "choices" 0)))
    (test-equal "200" 200 (car r))
    (test-equal "text_completion" (jref obj "object") "text_completion")
    (test-assert "choice text"
      (string? (jref ch "text")))
    (test-assert "cmpl id"
      (string-prefix? "cmpl-" (or (jref obj "id") "")))
    (test-assert "invalid json 400"
      (= 400 (car (http-json 'POST "/v1/completions" "{bad"))))))

;; --- TTS -------------------------------------------------------------------
(test-group "speech"
  (let ((r (http-json 'POST "/v1/audio/speech"
                      '(("model" . "ming3-tts") ("input" . "hello")))))
    (test-equal "json 200" 200 (car r))
    (test-equal "audio.speech" (jref (cdr r) "object") "audio.speech")
    (test-assert "audio_b64 present"
      (string? (jref (cdr r) "audio_b64"))))
  (call-with-values
      (lambda ()
        (http-bytes 'POST "/v1/audio/speech"
                    '(("input" . "hello") ("response_format" . "wav"))))
    (lambda (status headers bytes)
      (test-equal "wav 200" 200 status)
      (test-assert "audio/wav header"
        (string-prefix? "audio/wav" (or (header-value headers "content-type") "")))
      (test-assert "RIFF header"
        (and (> (bytevector-length bytes) 12)
             (= 82 (bytevector-u8-ref bytes 0))
             (= 73 (bytevector-u8-ref bytes 1))
             (= 70 (bytevector-u8-ref bytes 2))
             (= 70 (bytevector-u8-ref bytes 3))))))
  (test-equal "kind mismatch 404"
    404 (car (http-json 'POST "/v1/audio/speech"
                        '(("model" . "gemma-4-E4B-it-Q5_K_M")
                          ("input" . "hi"))))))

;; --- Foley -----------------------------------------------------------------
(test-group "foley"
  (let ((r (http-json 'POST "/v1/audio/foley"
                      '(("model" . "mmaudio") ("prompt" . "rain")
                        ("duration" . 1)))))
    (test-equal "200" 200 (car r))
    (test-equal "audio.foley" (jref (cdr r) "object") "audio.foley")
    (test-assert "44100 rate" (= 44100 (jref (cdr r) "sample_rate")))
    (test-assert "audio_b64" (string? (jref (cdr r) "audio_b64")))))

;; --- Matte -----------------------------------------------------------------
(test-group "matte"
  (let* ((b64 (base64-encode-bytevector (tiny-ppm)))
         (r (http-json 'POST "/v1/images/matte"
                       `(("model" . "birefnet") ("image_b64" . ,b64)))))
    (test-equal "200" 200 (car r))
    (test-equal "image.matte" (jref (cdr r) "object") "image.matte")
    (test-assert "png base64"
      (string-prefix? "iVBOR" (or (jref (cdr r) "image_b64") ""))))
  (test-equal "path traversal rejected"
    400 (car (http-json 'POST "/v1/images/matte"
                        '(("image_path" . "../etc/passwd")))))
  (test-equal "absolute path rejected"
    400 (car (http-json 'POST "/v1/images/matte"
                        '(("image_path" . "/etc/passwd"))))))

;; --- Classify --------------------------------------------------------------
(test-group "classify"
  (let* ((r (http-json 'POST "/v1/classify"
                       '(("model" . "argus-refine-v1-2027.01")
                         ("items" . #((("id" . "a") ("text" . "hello")))))))
         (obj (cdr r)))
    (test-equal "200" 200 (car r))
    (test-equal "classify.list" (jref obj "object") "classify.list")
    (test-equal "one result" 1 (vector-length (jref obj "results")))
    (test-equal "id roundtrip" (jref obj "results" 0 "id") "a")
    (test-assert "head probability"
      (number? (jref obj "results" 0 "heads" 0 "probability"))))
  (test-equal "empty items 400"
    400 (car (http-json 'POST "/v1/classify"
                        '(("items" . #()))))))

;; --- Video sync and async jobs ---------------------------------------------
(test-group "video"
  (let* ((body '(("model" . "wan22-i2v-a14b") ("prompt" . "cat")
                 ("frames" . 1) ("width" . 32) ("height" . 32)
                 ("steps" . 1)))
         (r (http-json 'POST "/v1/videos/generations" body))
         (obj (cdr r)))
    (test-equal "sync 200" 200 (car r))
    (test-equal "video.generation" (jref obj "object") "video.generation")
    (test-equal "one frame" 1 (vector-length (jref obj "frames")))
    (test-assert "frame png"
      (string-prefix? "iVBOR" (or (jref obj "frames" 0) ""))))
  (let* ((r (http-json 'POST "/v1/videos/generations"
                       '(("model" . "wan22-i2v-a14b") ("prompt" . "cat")
                         ("frames" . 1) ("width" . 32) ("height" . 32)
                         ("async" . #t))))
         (job-id (jref (cdr r) "id")))
    (test-equal "async 202" 202 (car r))
    (test-assert "job id" (string-prefix? "vjob-" job-id))
    (let loop ((i 0))
      (let* ((jr (http-json 'GET (string-append "/v1/jobs/" job-id)))
             (status (jref (cdr jr) "status")))
        (cond ((equal? status "completed")
               (test-equal "job result object"
                 (jref (cdr jr) "result" "object") "video.generation"))
              ((= i 80)
               (test-assert "job completed" #f))
              (else (usleep 100000) (loop (1+ i))))))
    (test-equal "unknown job 404"
      404 (car (http-json 'GET "/v1/jobs/job-does-not-exist"))))
  (test-equal "bad frame count 400"
    400 (car (http-json 'POST "/v1/videos/generations"
                        '(("frames" . 2) ("width" . 32) ("height" . 32))))))

;; --- Remote CLI ------------------------------------------------------------
(test-group "remote-cli"
  (let ((r (remote-command "models")))
    (test-equal "models exit 0" 0 (car r))
    (test-assert "lists chat model"
      (string-contains (cdr r) "gemma-4-E4B-it-Q5_K_M"))
    (test-assert "lists kind"
      (string-contains (cdr r) "classify")))
  (let ((r (remote-command "models" "--json")))
    (test-equal "models --json exit 0" 0 (car r))
    (test-assert "json model list"
      (string-contains (cdr r) "\"object\":\"list\"")))
  (let ((r (remote-command "chat" "--model" "gemma-4-E4B-it-Q5_K_M"
                           "--prompt" "hello")))
    (test-equal "chat exit 0" 0 (car r))
    (test-assert "chat content" (string-contains (cdr r) "You said: hello")))
  (let* ((wav (format #f "~a/sonicboom-mm-~a.wav" tmp tag))
         (r (remote-command "tts" "--text" "hello" "--out" wav)))
    (test-equal "tts exit 0" 0 (car r))
    (test-assert "tts wav written" (file-exists? wav))
    (catch #t (lambda () (delete-file wav)) (lambda _ #f)))
  (let ((r (remote-command "classify" "--text" "hello")))
    (test-equal "classify exit 0" 0 (car r))
    (test-assert "classify json" (string-contains (cdr r) "classify.list")))
  (let* ((in-ppm (format #f "~a/sonicboom-mm-~a.ppm" tmp tag))
         (out-png (format #f "~a/sonicboom-mm-~a.png" tmp tag)))
    (call-with-output-file in-ppm
      (lambda (p) (put-bytevector p (tiny-ppm))))
    (let ((r (remote-command "matte" "--in" in-ppm "--out" out-png)))
      (test-equal "matte exit 0" 0 (car r))
      (test-assert "matte png written" (file-exists? out-png)))
    (for-each (lambda (p) (catch #t (lambda () (delete-file p)) (lambda _ #f)))
              (list in-ppm out-png)))
  (let ((r (remote-command "chat" "--model" "missing-model" "--prompt" "hi")))
    (test-assert "remote error exits non-zero" (not (zero? (car r))))))

(test-end "sonicboom-serve-multimodal")
(stop-server)
