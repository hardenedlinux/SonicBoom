;;; SonicBoom command line — `boom --remote URL <subcommand>'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Client for a running `boom serve` HTTP server.  The subcommands mirror the
;;; local tools where the server exposes them: models, chat, image, tts,
;;; matte, foley and classify (plus video).  Only plain HTTP and JSON are used
;;; here; the local library is never loaded, so the remote client works from a
;;; bare Guile installation.

(define-module (sonicboom cli remote)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (ice-9 binary-ports)
  #:use-module (ice-9 rdelim)
  #:use-module (json)
  #:use-module (rnrs bytevectors)
  #:use-module (web client)
  #:use-module (web response)
  #:use-module (web uri)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom serve openai)
  #:export (run-remote help))

(define (remote-help)
  (display "\
Usage: boom --remote URL COMMAND [OPTIONS]

Send a command to a running `boom serve' server.

Commands:
  models                       list served models
  chat --model ID --prompt T   one chat completion
  image --model ID --out P     generate an image
  tts --model ID --out F.wav   synthesize speech
  matte --model ID --in P --out P.png
                               remove image background
  foley --model ID --out F.wav synthesize Foley audio
  classify --model ID --input F.jsonl
                               classify JSONL records
  video --model ID --out DIR   generate video frames

Common options:
  --model ID     served model id (defaults exist for each endpoint)
  --out PATH     output file or directory
  --json         print the raw server JSON response
  -h, --help     show this help
")
  (newline))

(define (help)
  "Print the usage text for the remote client.
Returns: unspecified.
PyTorch: none"
  (remote-help))

(define (normalize-url url)
  (if (string-contains url "://") url (string-append "http://" url)))

(define (endpoint-uri url path)
  (let* ((base (string->uri (normalize-url url)))
         (base-path (or (uri-path base) ""))
         (prefix (if (and (> (string-length base-path) 1)
                          (string-suffix? "/" base-path))
                     (substring base-path 0 (string-length base-path -1))
                     (if (string=? base-path "/") "" base-path)))
         (full-path (string-append prefix path)))
    (build-uri (uri-scheme base) #:host (uri-host base)
               #:port (uri-port base) #:path full-path)))

(define (response-bytes url method path body)
  (let* ((uri (endpoint-uri url path))
         (headers (if body '((content-type application/json)) '()))
         (args (append (list uri #:method method #:headers headers)
                       (if body (list #:body (scm->json-string body)) '()))))
    (call-with-values
        (lambda () (apply http-request args))
      (lambda (resp body)
        (let* ((status (response-code resp))
               (raw (cond
                     ((input-port? body) (get-bytevector-all body))
                     ((bytevector? body) body)
                     (else #vu8())))
               (bytes (if raw raw #vu8())))
          (values status bytes))))))

(define (error-message bytes)
  (catch #t
    (lambda ()
      (let* ((s (utf8->string bytes))
             (obj (json->scm (open-input-string s)))
             (err (and (pair? obj) (assoc "error" obj)))
             (msg (and err (pair? (cdr err)) (assoc "message" (cdr err)))))
        (if (and msg (string? (cdr msg))) (cdr msg) s)))
    (lambda _ (utf8->string bytes))))

(define (http-json url method path body)
  (call-with-values (lambda () (response-bytes url method path body))
    (lambda (status bytes)
      (let ((text (utf8->string bytes)))
        (if (>= status 400)
            (die "server answered ~a: ~a" status (error-message bytes))
            (json->scm (open-input-string text)))))))

(define (get-json url path)
  (http-json url 'GET path #f))

(define (post-json url path body)
  (http-json url 'POST path body))

(define (read-all-bytes path)
  (call-with-input-file path
    (lambda (port) (get-bytevector-all port))))

(define (write-bytes path bytes)
  (call-with-output-file path
    (lambda (port) (put-bytevector port bytes))))

(define (read-json-body-port port)
  (json->scm (open-input-string (utf8->string (get-bytevector-all port)))))

(define (jref obj key fallback)
  (if (and (pair? obj) (assoc key obj))
      (let ((v (cdr (assoc key obj))))
        (if (eq? v 'null) fallback v))
      fallback))

(define (print-json obj)
  (display (scm->json-string obj))
  (newline))

(define (parse-int name v default)
  (if (not v) default
      (let ((n (string->number v)))
        (unless (and n (integer? n) (exact? n))
          (die "--~a must be an integer: ~a" name v))
        n)))

(define (parse-num name v default)
  (if (not v) default
      (let ((n (string->number v)))
        (unless n (die "--~a must be a number: ~a" name v))
        n)))

(define (parse-size text)
  (let* ((sep (or (string-index text #\x) (string-index text #\X)))
         (w (and sep (string->number (substring text 0 sep))))
         (h (and sep (string->number
                      (substring text (+ sep 1) (string-length text))))))
    (unless (and (integer? w) (exact? w) (integer? h) (exact? h)
                 (> w 0) (> h 0) (zero? (modulo w 16)) (zero? (modulo h 16)))
      (die "--size expects WIDTHxHEIGHT with positive multiples of 16: ~a" text))
    (values w h)))

(define (read-optional-text opts names positional)
  (let loop ((ns names))
    (if (null? ns)
        (if (pair? positional) (string-join positional " ") #f)
        (let ((v (opt-value opts (car ns))))
          (if (string? v) v (loop (cdr ns)))))))

(define (cmd-models url args)
  (call-with-values
      (lambda ()
        (parse-options args '(("json" #f) ("kind" #t) ("model" #t))))
    (lambda (opts pos)
      (let* ((obj (get-json url "/v1/models"))
             (data (jref obj "data" #()))
             (kind (opt-string opts "kind" #f))
             (wanted (opt-string opts "model" #f))
             (rows (filter
                    (lambda (m)
                      (and (or (not wanted)
                               (equal? (jref m "id" "") wanted))
                           (or (not kind)
                               (equal? (jref m "kind" "") kind))))
                    (vector->list data))))
        (if (opt-value opts "json")
            (print-json `(("object" . "list")
                          ("data" . ,(list->vector rows))))
            (begin
              (format #t "~a\t~a\t~a~%" "id" "kind" "loaded")
              (for-each
               (lambda (m)
                 (format #t "~a\t~a\t~a~%"
                         (jref m "id" "") (jref m "kind" "chat")
                         (if (eq? (jref m "loaded" #f) #t) "yes" "no")))
               rows)))))))

(define (cmd-chat url args)
  (call-with-values
      (lambda ()
        (parse-options args '(("model" #t) ("prompt" #t "-p")
                              ("message" #t "-m") ("text" #t)
                              ("system" #t) ("max-tokens" #t "-n")
                              ("temperature" #t) ("temp" #t) ("seed" #t)
                              ("stream" #f) ("json" #f))))
    (lambda (opts pos)
      (let* ((prompt (read-optional-text opts '("prompt" "message" "text") pos))
             (model (or (opt-string opts "model" #f)
                        (die "--model is required")))
             (_ (unless prompt (die "--prompt is required")))
             (system (opt-string opts "system" #f))
             (max-tokens (parse-int "max-tokens" (opt-value opts "max-tokens") 256))
             (temperature (parse-num "temperature"
                                     (or (opt-value opts "temperature")
                                         (opt-value opts "temp"))
                                     0.0))
             (seed (opt-value opts "seed"))
             (seed-n (and seed (parse-int "seed" seed #f)))
             (messages (list->vector
                        (append
                         (if system
                             `((("role" . "system") ("content" . ,system)))
                             '())
                         `((("role" . "user") ("content" . ,prompt))))))
             (body `(("model" . ,model)
                     ("messages" . ,messages)
                     ("max_tokens" . ,max-tokens)
                     ("temperature" . ,temperature)
                     ("stream" . #f)
                     ,@(if seed-n `(("seed" . ,seed-n)) '())))
             (obj (post-json url "/v1/chat/completions" body)))
        (if (opt-value opts "json")
            (print-json obj)
            (let* ((choices (jref obj "choices" #()))
                   (choice (and (vector? choices)
                                (> (vector-length choices) 0)
                                (vector-ref choices 0)))
                   (message (jref choice "message" #f))
                   (content (jref message "content" "")))
              (display (if (string? content) content ""))
              (newline)))))))

(define (cmd-image url args)
  (call-with-values
      (lambda ()
        (parse-options args '(("model" #t) ("prompt" #t "-p")
                              ("negative" #t) ("size" #t) ("steps" #t)
                              ("cfg" #t) ("seed" #t) ("out" #t "-o")
                              ("json" #f))))
    (lambda (opts pos)
      (let* ((model (opt-string opts "model" #f))
             (prompt (read-optional-text opts '("prompt") pos))
             (out (opt-string opts "out" #f))
             (size (opt-string opts "size" "512x512"))
             (steps (parse-int "steps" (opt-value opts "steps") 20))
             (cfg (parse-num "cfg" (opt-value opts "cfg") 3.0))
             (seed (parse-int "seed" (opt-value opts "seed") 0)))
        (call-with-values (lambda () (parse-size size))
          (lambda (w h)
            (let* ((body `(("model" . ,(or model 'null))
                           ("prompt" . ,(or prompt ""))
                           ("n" . 1)
                           ("width" . ,w) ("height" . ,h)
                           ("steps" . ,steps)
                           ("guidance_scale" . ,cfg)
                           ("seed" . ,seed)
                           ,@(let ((neg (opt-string opts "negative" #f)))
                               (if neg `(("negative_prompt" . ,neg)) '()))))
                   (obj (post-json url "/v1/images/generations" body)))
              (if (opt-value opts "json")
                  (print-json obj)
                  (let* ((data (jref obj "data" #()))
                         (first (and (vector? data) (> (vector-length data) 0)
                                     (vector-ref data 0)))
                         (b64 (jref first "b64_json" #f)))
                    (if (and out b64)
                        (begin
                          (write-bytes out (base64-decode-bytevector b64))
                          (format #t "~a~%" out))
                        (print-json obj)))))))))))

(define (cmd-tts url args)
  (call-with-values
      (lambda ()
        (parse-options args '(("model" #t) ("text" #t "-t") ("input" #t)
                              ("prompt" #t "-p") ("out" #t "-o")
                              ("seed" #t) ("speaker" #t) ("language" #t)
                              ("instruct" #t) ("prompt-wav" #t)
                              ("prompt-dir" #t) ("json" #f))))
    (lambda (opts pos)
      (let* ((model (opt-string opts "model" "ming3-tts"))
             (text (read-optional-text opts '("text" "input" "prompt") pos))
             (_ (unless text (die "--text is required")))
             (out (opt-string opts "out" #f))
             (seed (opt-value opts "seed"))
             (seed-n (and seed (parse-int "seed" seed #f)))
             (body `(("model" . ,model) ("input" . ,text)
                     ("response_format" . ,(if out "wav" "json"))
                     ,@(if seed-n `(("seed" . ,seed-n)) '())
                     ,@(let ((v (opt-string opts "speaker" #f)))
                         (if v `(("speaker" . ,v)) '()))
                     ,@(let ((v (opt-string opts "language" #f)))
                         (if v `(("language" . ,v)) '()))
                     ,@(let ((v (opt-string opts "instruct" #f)))
                         (if v `(("instruct" . ,v)) '()))
                     ,@(let ((v (opt-string opts "prompt-wav" #f)))
                         (if v `(("prompt_wav" . ,v)) '()))
                     ,@(let ((v (opt-string opts "prompt-dir" #f)))
                         (if v `(("prompt_dir" . ,v)) '())))))
        (if out
            (call-with-values (lambda () (response-bytes url 'POST "/v1/audio/speech" body))
              (lambda (status bytes)
                (if (>= status 400)
                    (die "server answered ~a: ~a" status (error-message bytes))
                    (begin (write-bytes out bytes)
                           (format #t "~a~%" out)))))
            (print-json (post-json url "/v1/audio/speech" body)))))))

(define (cmd-matte url args)
  (call-with-values
      (lambda ()
        (parse-options args '(("model" #t) ("in" #t "-i") ("input" #t)
                              ("out" #t "-o") ("threshold" #t) ("json" #f))))
    (lambda (opts pos)
      (let* ((model (opt-string opts "model" "birefnet"))
             (in (or (opt-string opts "in" #f)
                     (opt-string opts "input" #f)
                     (and (pair? pos) (car pos))
                     (die "--in is required")))
             (out (or (opt-string opts "out" #f)
                      (die "--out is required")))
             (threshold (parse-num "threshold" (opt-value opts "threshold") 0.0))
             (b64 (base64-encode-bytevector (read-all-bytes in)))
             (obj (post-json url "/v1/images/matte"
                             `(("model" . ,model) ("image_b64" . ,b64)
                               ("threshold" . ,threshold)))))
        (if (opt-value opts "json")
            (print-json obj)
            (let ((png (jref obj "image_b64" #f)))
              (unless png (die "server answered without image_b64"))
              (write-bytes out (base64-decode-bytevector png))
              (format #t "~a~%" out)))))))

(define (cmd-foley url args)
  (call-with-values
      (lambda ()
        (parse-options args '(("model" #t) ("prompt" #t "-p")
                              ("negative" #t) ("duration" #t) ("seed" #t)
                              ("video" #t) ("out" #t "-o") ("out-wav" #t)
                              ("json" #f))))
    (lambda (opts pos)
      (let* ((model (opt-string opts "model" "mmaudio"))
             (prompt (or (read-optional-text opts '("prompt") pos) ""))
             (duration (parse-num "duration" (opt-value opts "duration") 8.0))
             (seed (parse-int "seed" (opt-value opts "seed") 42))
             (out (or (opt-string opts "out" #f)
                      (opt-string opts "out-wav" #f)))
             (body `(("model" . ,model) ("prompt" . ,prompt)
                     ("duration" . ,duration) ("seed" . ,seed)
                     ,@(let ((v (opt-string opts "negative" #f)))
                         (if v `(("negative_prompt" . ,v)) '()))
                     ,@(let ((v (opt-string opts "video" #f)))
                         (if v `(("video_path" . ,v)) '()))))
             (obj (post-json url "/v1/audio/foley" body)))
        (if (and out (not (opt-value opts "json")))
            (let ((b64 (jref obj "audio_b64" #f)))
              (unless b64 (die "server answered without audio_b64"))
              (write-bytes out (base64-decode-bytevector b64))
              (format #t "~a~%" out))
            (print-json obj))))))

(define (read-jsonl-items path)
  (call-with-input-file path
    (lambda (port)
      (let loop ((acc '()))
        (let ((line (read-line port)))
          (if (eof-object? line)
              (reverse acc)
              (let ((trim (string-trim-both line)))
                (if (string-null? trim)
                    (loop acc)
                    (loop (cons (json->scm (open-input-string trim)) acc))))))))))

(define (cmd-classify url args)
  (call-with-values
      (lambda ()
        (parse-options args '(("model" #t) ("input" #t "-i")
                              ("text" #t "-t") ("out" #t "-o")
                              ("batch" #t) ("top-k" #t) ("max-tokens" #t)
                              ("device" #t) ("json" #f))))
    (lambda (opts pos)
      (let* ((model (opt-string opts "model" "argus-refine-v1-2027.01"))
             (input (opt-string opts "input" #f))
             (text (read-optional-text opts '("text") pos))
             (items (if input
                        (read-jsonl-items input)
                        (if text
                            (list `(("id" . "0") ("text" . ,text)))
                            (die "--input or --text is required"))))
             (out (opt-string opts "out" #f))
             (body `(("model" . ,model)
                     ("items" . ,(list->vector items))
                     ("batch" . ,(parse-int "batch" (opt-value opts "batch") 32))
                     ("top_k" . ,(parse-int "top-k" (opt-value opts "top-k") 1))
                     ("max_tokens" . ,(parse-int "max-tokens"
                                                 (opt-value opts "max-tokens") 0))
                     ("device" . ,(opt-string opts "device" "cpu"))))
             (obj (post-json url "/v1/classify" body)))
        (if out
            (begin
              (call-with-output-file out
                (lambda (port) (display (scm->json-string obj) port)))
              (format #t "~a~%" out))
            (print-json obj))))))

(define (cmd-video url args)
  (call-with-values
      (lambda ()
        (parse-options args '(("model" #t) ("prompt" #t "-p")
                              ("image" #t) ("size" #t) ("frames" #t)
                              ("steps" #t) ("cfg" #t) ("seed" #t)
                              ("out" #t "-o") ("json" #f))))
    (lambda (opts pos)
      (let* ((model (opt-string opts "model" "wan22-i2v-a14b"))
             (prompt (or (read-optional-text opts '("prompt") pos) ""))
             (size (opt-string opts "size" "832x480"))
             (frames (parse-int "frames" (opt-value opts "frames") 33))
             (steps (parse-int "steps" (opt-value opts "steps") 20))
             (cfg (parse-num "cfg" (opt-value opts "cfg") 5.0))
             (seed (parse-int "seed" (opt-value opts "seed") 0))
             (out (opt-string opts "out" #f)))
        (call-with-values (lambda () (parse-size size))
          (lambda (w h)
            (let* ((img (opt-string opts "image" #f))
                   (body `(("model" . ,model) ("prompt" . ,prompt)
                           ("width" . ,w) ("height" . ,h)
                           ("frames" . ,frames) ("steps" . ,steps)
                           ("guidance_scale" . ,cfg) ("seed" . ,seed)
                           ,@(if img
                                 `(("image_b64" . ,(base64-encode-bytevector
                                                    (read-all-bytes img))))
                                 '())))
                   (obj (post-json url "/v1/videos/generations" body)))
              (if (and out (not (opt-value opts "json")))
                  (let ((pngs (jref obj "frames" #())))
                    (ensure-dir! out)
                    (let loop ((i 0) (rest (vector->list pngs)))
                      (unless (null? rest)
                        (write-bytes (format #f "~a/frame-~4,'0d.png" out i)
                                     (base64-decode-bytevector (car rest)))
                        (loop (+ i 1) (cdr rest))))
                    (format #t "~a~%" out))
                  (print-json obj)))))))))

(define (run-remote url argv)
  "Dispatch a `--remote' subcommand against the HTTP server at URL.

Args:
  url: the base URL of a running `boom serve' server.
  argv: the subcommand and its arguments as a list of strings.
Returns: unspecified; output goes to standard output.
PyTorch: none"
  (set! current-command "remote")
  (cond
   ((or (null? argv) (member (car argv) '("-h" "--help" "help")))
    (remote-help))
   (else
    (let ((cmd (car argv)) (args (cdr argv)))
      (cond
       ((string=? cmd "models") (cmd-models url args))
       ((string=? cmd "chat") (cmd-chat url args))
       ((string=? cmd "image") (cmd-image url args))
       ((string=? cmd "tts") (cmd-tts url args))
       ((string=? cmd "matte") (cmd-matte url args))
       ((string=? cmd "foley") (cmd-foley url args))
       ((string=? cmd "classify") (cmd-classify url args))
       ((string=? cmd "video") (cmd-video url args))
       (else
        (die "unknown remote command: ~a (try --remote URL --help)" cmd)))))))
