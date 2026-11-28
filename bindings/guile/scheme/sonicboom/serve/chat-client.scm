;;; SonicBoom — inference service: a small chat client for the server
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The client half of the reproducible-generation protocol: one chat turn
;;; through POST /v1/chat/completions, returning the text together with the
;;; seed and the sonicboom object the server reported. `chat-seed-line' is the
;;; one line every shipped chat client prints after a reply, so a person using
;;; it always sees how to get the same reply again:
;;;
;;;   seed 2871560934 · reproducible      (sampled)
;;;   greedy · reproducible               (temperature 0)
;;;
;;; The line is dim on a terminal and plain when the output is redirected.
;;; Nothing here is part of the C ABI; it is an HTTP client over the serving
;;; layer's OpenAI-compatible endpoint.

(define-module (sonicboom serve chat-client)
  #:use-module (ice-9 binary-ports)
  #:use-module (ice-9 format)
  #:use-module (ice-9 rdelim)
  #:use-module (json)
  #:use-module (rnrs bytevectors)
  #:use-module (srfi srfi-13)
  #:use-module (web client)
  #:use-module (web response)
  #:use-module (web uri)
  #:export (serve-chat-turn chat-seed-line print-seed-line))

;;; A JSON object is an alist with string keys; arrays are vectors; JSON null
;;; is the symbol null. Field lookup with an explicit fallback.
(define (jref obj key fallback)
  (if (and (pair? obj) (assoc key obj)) (cdr (assoc key obj)) fallback))

(define (uri-for url path)
  (let ((base (string->uri url)))
    (build-uri (uri-scheme base) (uri-host base) #:port (uri-port base)
               #:path path)))

(define (json-body port)
  (json->scm (open-input-string
              (if (string? port)
                  port
                  (utf8->string (get-bytevector-all port))))))

(define* (serve-chat-turn url #:key model messages (temperature 0.0)
                          seed max-tokens stream? (display-port #f))
  "One chat completion against URL's /v1/chat/completions.

Args:
  url: the server base, e.g. \"http://127.0.0.1:8000\".
  model: the served model id.
  messages: a list of ((role . string) (content . string)), in order.
  temperature: number; 0.0 is greedy (default).
  seed: an integer, or #f to let the server pick one (default #f).
  max-tokens: the reply budget (default 256).
  stream?: whether to request SSE (default #t).
  display-port: a port to write content deltas to while streaming, or #f.
Returns: an alist with \"content\", \"seed\" (integer or the symbol null),
  \"guarantee\", \"fingerprint\" and \"replay_id\".
No Example: block: a turn is an HTTP request and needs a running server;
  chat-seed-line, which takes a reply's numbers, has one.
PyTorch: none"
  (let* ((body `(("model" . ,model)
                 ("messages" . ,(list->vector messages))
                 ("max_tokens" . ,max-tokens)
                 ("temperature" . ,temperature)
                 ("stream" . ,stream?)
                 ,@(if seed `(("seed" . ,seed)) '())))
         (uri (uri-for url "/v1/chat/completions")))
    (if stream?
        (call-with-values
            (lambda ()
              (http-request uri
                            #:method 'POST
                            #:headers '((content-type application/json))
                            #:body (scm->json-string body)
                            #:streaming? #t))
          (lambda (resp port)
            (unless (= (response-code resp) 200)
              (error "chat server answered" (response-code resp)))
            (set-port-encoding! port "UTF-8")
            (let loop ((chunks '()) (seed 'null) (sb '())
                       (done #f))
              (let ((line (read-line port)))
                (cond
                 ((eof-object? line)
                  (unless done (error "stream ended without [DONE]"))
                  `(("content" . ,(apply string-append (reverse chunks)))
                    ("seed" . ,seed)
                    ("guarantee" . ,(jref sb "guarantee" "unknown"))
                    ("fingerprint" . ,(jref (jref sb "fingerprint" '()) "id" #f))
                    ("replay_id" . ,(jref sb "replay_id" #f))))
                 ((not (string-prefix? "data: " line))
                  (loop chunks seed sb done))
                 (else
                  (let ((payload (string-trim-both (substring line 6))))
                    (cond
                     ((string-null? payload) (loop chunks seed sb done))
                     ((string=? payload "[DONE]") (loop chunks seed sb #t))
                     (else
                      (let* ((obj (json->scm (open-input-string payload)))
                             (err (jref obj "error" #f))
                             (_ (and (pair? err)
                                     (error "chat server error:"
                                            (jref err "message" "?"))))
                             (s (jref obj "seed" #f))
                             (o (jref obj "sonicboom" #f))
                             (choices (jref obj "choices" #f))
                             (choice (and (vector? choices)
                                          (> (vector-length choices) 0)
                                          (vector-ref choices 0)))
                             (delta (jref choice "delta" #f))
                             (content (jref delta "content" #f)))
                        (when (and display-port (string? content))
                          (display content display-port)
                          (force-output display-port))
                        (loop (if (string? content) (cons content chunks) chunks)
                              (if (eq? s #f) seed s)
                              (if (pair? o) o sb)
                              done)))))))))))
        (call-with-values
            (lambda ()
              (http-request uri
                            #:method 'POST
                            #:headers '((content-type application/json))
                            #:body (scm->json-string body)))
          (lambda (resp port)
            (let* ((obj (json-body port))
                   (err (jref obj "error" #f)))
              (unless (= (response-code resp) 200)
                (error "chat server answered" (response-code resp)))
              (and (pair? err) (error "chat server error:"
                                      (jref err "message" "?")))
              (let* ((choices (jref obj "choices" #f))
                     (choice (and (vector? choices)
                                  (> (vector-length choices) 0)
                                  (vector-ref choices 0)))
                     (message (jref choice "message" #f))
                     (sb (jref obj "sonicboom" '())))
                `(("content" . ,(or (jref message "content" #f) ""))
                  ("seed" . ,(jref obj "seed" 'null))
                  ("guarantee" . ,(jref sb "guarantee" "unknown"))
                  ("fingerprint" . ,(jref (jref sb "fingerprint" '()) "id" #f))
                  ("replay_id" . ,(jref sb "replay_id" #f))))))))))

(define (chat-seed-line seed guarantee)
  "The trailing line a chat client prints after a reply.

Args:
  seed: the reply's seed (an integer), or null for a greedy reply.
  guarantee: the reply's sonicboom guarantee string.
Returns: a string, without terminal escapes.
Example:
  (use-modules (sonicboom serve chat-client))
  (chat-seed-line 2871560934 \"bit-identical\")
  => \"seed 2871560934 · reproducible\"
PyTorch: none"
  (let ((word (if (equal? guarantee "bit-identical") "reproducible" guarantee)))
    (if (and (integer? seed) (exact? seed))
        (format #f "seed ~a · ~a" seed word)
        (format #f "greedy · ~a" word))))

(define (print-seed-line port seed guarantee)
  "Print the seed line dim on a terminal and plain otherwise.

Args:
  port: the output port.
  seed: the reply's seed, or null.
  guarantee: the reply's guarantee string.
Returns: unspecified.
PyTorch: none"
  (if (isatty? port) (display "\x1b[2m" port))
  (display (chat-seed-line seed guarantee) port)
  (if (isatty? port) (display "\x1b[0m" port))
  (newline port))
