;;; SonicBoom — request parsing for the multimodal HTTP endpoints
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Pure decoding and validation helpers for /v1/audio/speech,
;;; /v1/videos/generations, /v1/images/matte, /v1/audio/foley and /v1/classify.
;;; They never touch a model or a device: bad requests raise an OpenAI error
;;; before any queue slot or model load is taken.

(define-module (sonicboom serve multimodal)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 match)
  #:use-module (rnrs bytevectors)
  #:use-module (json)
  #:use-module (sonicboom serve openai)
  #:use-module (sonicboom serve discovery)
  #:export (parse-tts-request parse-video-request parse-matte-request
            parse-foley-request parse-classify-request parse-completion-request
            wav-bytes mock-audio-bytes parse-classify-line
            model-ref))

(define (invalid message param)
  (raise-openai-error 400 "invalid_request_error" message param))

(define (ref obj key)
  (and (list? obj)
       (match (assoc key obj)
         ((_ . 'null) #f)
         ((_ . v) v)
         (#f #f))))

(define (model-ref body default)
  "Return the requested model id or the endpoint default.

Args:
  body: the decoded JSON request alist.
  default: the id to use when the request omits or clears model.
Returns: the model id string; raises an OpenAI error when none is available.
PyTorch: none"
  (let ((m (ref body "model")))
    (cond ((and (string? m) (not (string-null? m))) m)
          ((string? default) default)
          (else (invalid "model is required" "model")))))

(define (string-field body key default param)
  (let ((v (ref body key)))
    (cond ((not v) default)
          ((string? v) v)
          (else (invalid (format #f "~a must be a string" param) param)))))

(define (integer-field body key default lo hi param)
  (let ((v (ref body key)))
    (cond ((not v) default)
          ((and (integer? v) (exact? v) (>= v lo) (<= v hi)) v)
          (else (invalid (format #f "~a must be an integer in [~a, ~a]"
                                 param lo hi)
                         param)))))

(define (number-field body key default lo hi param)
  (let ((v (ref body key)))
    (cond ((not v) default)
          ((and (real? v) (>= v lo) (<= v hi)) (exact->inexact v))
          (else (invalid (format #f "~a must be a number in [~a, ~a]"
                                 param lo hi)
                         param)))))

(define (optional-path body key param)
  (let ((v (ref body key)))
    (cond ((not v) #f)
          ((and (string? v) (valid-model-path? v)) v)
          (else (invalid (format #f "~a must be a safe relative path" param)
                         param)))))

(define (safe-base64 body key)
  (let ((v (ref body key)))
    (cond ((not v) #f)
          ((string? v)
           (call-with-values (lambda () (catch #t
                                      (lambda () (base64-decode-bytevector v))
                                      (lambda _ (invalid
                                                 (format #f "~a is not valid base64" key)
                                                 key))))
             (lambda (bv) bv)))
          (else (invalid (format #f "~a must be a base64 string" key) key)))))

(define (parse-tts-request body default-model)
  "Validate a /v1/audio/speech request and return its normalized fields.

Args:
  body: the decoded JSON request alist.
  default-model: the model id used when the request omits model.
Returns: an alist of validated speech parameters.
PyTorch: none"
  (let* ((model (model-ref body default-model))
         (text (or (string-field body "input" #f "input")
                   (string-field body "text" #f "text")))
         (text (or text (invalid "input is required" "input"))))
    (when (string-null? text)
      (invalid "input must not be empty" "input"))
    `(("model" . ,model)
      ("input" . ,text)
      ("seed" . ,(integer-field body "seed" 0 0 2147483647 "seed"))
      ("speaker" . ,(string-field body "speaker" #f "speaker"))
      ("language" . ,(string-field body "language" #f "language"))
      ("instruct" . ,(string-field body "instruct" #f "instruct"))
      ("prompt_wav" . ,(optional-path body "prompt_wav" "prompt_wav"))
      ("prompt_dir" . ,(optional-path body "prompt_dir" "prompt_dir"))
      ("response_format" . ,(string-field body "response_format" "json"
                                          "response_format")))))

;; Wan2.2 frames are 1 mod 4; accept any positive 1 mod 4 value.
(define (parse-video-request body default-model)
  "Validate a /v1/videos/generations request and return its normalized fields.

Args:
  body: the decoded JSON request alist.
  default-model: the model id used when the request omits model.
Returns: an alist of validated video parameters.
PyTorch: none"
  (let* ((model (model-ref body default-model))
         (prompt (string-field body "prompt" "" "prompt"))
         (image-b64 (safe-base64 body "image_b64"))
         (image-path (optional-path body "image_path" "image_path"))
         (images (ref body "images"))
         (images-b64
          (cond
           ((not images) #f)
           ((and (vector? images) (> (vector-length images) 0))
            (let ((first (vector-ref images 0)))
              (cond ((string? first) first)
                    ((and (list? first) (string? (ref first "b64_json")))
                     (ref first "b64_json"))
                    ((and (list? first) (string? (ref first "image_b64")))
                     (ref first "image_b64"))
                    (else (invalid "images[0] must carry base64 image data"
                                   "images")))))
           ((and (list? images) (> (length images) 0))
            (let ((first (car images)))
              (if (string? first)
                  first
                  (or (and (list? first) (ref first "b64_json"))
                      (and (list? first) (ref first "image_b64"))
                      (invalid "images[0] must carry base64 image data"
                               "images")))))
           (else (invalid "images must be a non-empty array" "images"))))
         (image-raw (or image-b64 images-b64))
         (image-b64
          (and image-raw
               (if (bytevector? image-raw)
                   image-raw
                   (catch #t
                     (lambda () (base64-decode-bytevector image-raw))
                     (lambda _ (invalid "images[0] is not valid base64"
                                        "images"))))))
         (frames (integer-field body "frames" 33 1 257 "frames"))
         (width (integer-field body "width" 832 32 4096 "width"))
         (height (integer-field body "height" 480 32 4096 "height"))
         (steps (integer-field body "steps" 20 1 200 "steps"))
         (seed (integer-field body "seed" 0 0 2147483647 "seed"))
         (refine (ref body "refine")))
    (when (not (= 1 (modulo frames 4)))
      (invalid "frames must be 1 mod 4 (e.g. 17, 33, 49)" "frames"))
    (unless (and (zero? (modulo width 32)) (zero? (modulo height 32)))
      (invalid "width and height must be multiples of 32" "width"))
    `(("model" . ,model)
      ("prompt" . ,prompt)
      ("negative_prompt" . ,(string-field body "negative_prompt" #f
                                          "negative_prompt"))
      ("image_b64" . ,image-b64)
      ("image_path" . ,image-path)
      ("frames" . ,frames)
      ("width" . ,width)
      ("height" . ,height)
      ("steps" . ,steps)
      ("guidance" . ,(number-field body "guidance_scale" 5.0 0.0 50.0
                                    "guidance_scale"))
      ("seed" . ,seed)
      ("refine" . ,(and refine (not (eq? refine #f)) (not (eq? refine 'null))))
      ("async" . ,(eq? #t (ref body "async"))))))

(define (parse-matte-request body default-model)
  "Validate a /v1/images/matte request and return its normalized fields.

Args:
  body: the decoded JSON request alist.
  default-model: the model id used when the request omits model.
Returns: an alist of validated matte parameters.
PyTorch: none"
  (let* ((model (model-ref body default-model))
         (b64 (or (safe-base64 body "image_b64")
                  (safe-base64 body "image")))
         (path (optional-path body "image_path" "image_path"))
         (threshold (number-field body "threshold" 0.0 0.0 0.999999
                                  "threshold")))
    (unless (or b64 path)
      (invalid "image_b64 or image_path is required" "image_b64"))
    `(("model" . ,model) ("image_b64" . ,b64) ("image_path" . ,path)
      ("threshold" . ,threshold))))

(define (parse-foley-request body default-model)
  "Validate a /v1/audio/foley request and return its normalized fields.

Args:
  body: the decoded JSON request alist.
  default-model: the model id used when the request omits model.
Returns: an alist of validated foley parameters.
PyTorch: none"
  (let* ((model (model-ref body default-model))
         (video (optional-path body "video_path" "video_path"))
         (video (or video (optional-path body "video" "video")))
         (duration (number-field body "duration" 8.0 0.0 120.0 "duration"))
         (seed (integer-field body "seed" 42 0 2147483647 "seed")))
    `(("model" . ,model)
      ("prompt" . ,(string-field body "prompt" "" "prompt"))
      ("negative_prompt" . ,(string-field body "negative_prompt"
          "speech, talking, vocals, singing, music" "negative_prompt"))
      ("duration" . ,duration)
      ("seed" . ,seed)
      ("video_path" . ,video))))

(define (classify-items body)
  (let ((items (ref body "items"))
        (input (ref body "input"))
        (text (ref body "text"))
        (context (string-field body "context" #f "context")))
    (cond
     ((vector? items)
      (let ((out (filter-map
                  (lambda (it i)
                    (cond
                     ((string? it) `((id . ,(number->string (+ i 1)))
                                     (text . ,it)))
                     ((list? it)
                      (let ((id (ref it "id"))
                            (t (ref it "text"))
                            (c (ref it "context")))
                        (unless (string? t)
                          (invalid (format #f "items[~a].text must be a string" i)
                                   "items"))
                        `((id . ,(if (string? id) id (number->string (+ i 1))))
                          (text . ,t)
                          (context . ,(and (string? c) c)))))
                     (else (invalid "items must hold objects or strings" "items"))))
                  (vector->list items) (iota (vector-length items)))))
        (if (null? out)
            (invalid "items must not be empty" "items")
            out)))
     ((string? input)
      `(((id . "1") (text . ,input) (context . ,context))))
     ((vector? input)
      (let ((out (filter-map
                  (lambda (it i)
                    (cond
                     ((string? it) `((id . ,(number->string (+ i 1)))
                                     (text . ,it) (context . ,context)))
                     ((list? it)
                      (let ((id (ref it "id")) (t (ref it "text"))
                            (c (ref it "context")))
                        (unless (string? t)
                          (invalid "input objects need a text string" "input"))
                        `((id . ,(if (string? id) id (number->string (+ i 1))))
                          (text . ,t)
                          (context . ,(and (string? c) c)))))
                     (else (invalid "input must hold objects or strings" "input"))))
                  (vector->list input) (iota (vector-length input)))))
        (if (null? out)
            (invalid "input must not be empty" "input")
            out)))
     ((string? text)
      `(((id . "1") (text . ,text) (context . ,context))))
     (else (invalid "text, input or items is required" "text")))))

(define (parse-classify-request body default-model)
  "Validate a /v1/classify request and return its normalized fields.

Args:
  body: the decoded JSON request alist.
  default-model: the model id used when the request omits model.
Returns: an alist of validated classification parameters.
PyTorch: none"
  (let* ((model (model-ref body default-model))
         (items (classify-items body))
         (batch (integer-field body "batch" 32 1 4096 "batch"))
         (top-k (integer-field body "top_k" 1 1 64 "top_k"))
         (max-tokens (integer-field body "max_tokens" 0 0 1000000
                                    "max_tokens"))
         (device (string-field body "device" "cpu" "device")))
    (unless (member device '("cpu" "cuda"))
      (invalid "device must be cpu or cuda" "device"))
    `(("model" . ,model) ("items" . ,items) ("batch" . ,batch)
      ("top_k" . ,top-k) ("max_tokens" . ,max-tokens)
      ("device" . ,device))))

;; Legacy /v1/completions: prompt (string or string array) -> chat messages.
(define (parse-completion-request body)
  "Validate a legacy /v1/completions request and return its normalized fields.

Args:
  body: the decoded JSON request alist.
Returns: an alist of validated completion parameters.
PyTorch: none"
  (let* ((prompt (ref body "prompt"))
         (prompt-text
          (cond ((string? prompt) prompt)
                ((and (vector? prompt) (> (vector-length prompt) 0)
                      (string? (vector-ref prompt 0)))
                 (vector-ref prompt 0))
                (else (invalid "prompt must be a string" "prompt"))))
         (model (model-ref body #f))
         (stream? (eq? #t (ref body "stream"))))
    (when stream?
      (invalid "stream is not supported on /v1/completions; use /v1/chat/completions"
               "stream"))
    `(("model" . ,model)
      ("prompt" . ,prompt-text)
      ("max_tokens" . ,(integer-field body "max_tokens" 256 1 1000000
                                      "max_tokens"))
      ("temperature" . ,(number-field body "temperature" 0.0 0.0 5.0
                                      "temperature"))
      ("seed" . ,(integer-field body "seed" 0 0 2147483647 "seed")))))

;;; --- deterministic mock media ----------------------------------------------

(define (write-u32-le bv off v)
  (bytevector-u32-native-set! bv off v))
(define (write-u16-le bv off v)
  (bytevector-u16-native-set! bv off v))

;; Mono 16-bit PCM WAV of DURATION seconds at RATE Hz. A fixed low-amplitude
;; square wave makes the mock output non-empty and deterministic for a seed.
(define* (wav-bytes duration #:key (rate 24000) (seed 0))
  "Build a deterministic mono 16-bit PCM WAV bytevector.

Args:
  duration: the duration in seconds.
  rate: the sample rate in hertz.
  seed: the seed selecting the square-wave period.
Returns: a bytevector holding a complete WAV file.
PyTorch: none"
  (let* ((nsamples (max 1 (inexact->exact (round (* duration rate)))))
         (nbytes (* nsamples 2))
         (bv (make-bytevector (+ 44 nbytes) 0))
         (half #x8000))
    (let ((s (string->utf8 "RIFF"))) (bytevector-copy! s 0 bv 0 (bytevector-length s)))
    (write-u32-le bv 4 (+ 36 nbytes))
    (let ((s (string->utf8 "WAVEfmt "))) (bytevector-copy! s 0 bv 8 (bytevector-length s)))
    (write-u32-le bv 16 16)
    (write-u16-le bv 20 1)
    (write-u16-le bv 22 1)
    (write-u32-le bv 24 rate)
    (write-u32-le bv 28 (* rate 2))
    (write-u16-le bv 32 2)
    (write-u16-le bv 34 16)
    (let ((s (string->utf8 "data"))) (bytevector-copy! s 0 bv 36 (bytevector-length s)))
    (write-u32-le bv 40 nbytes)
    (let loop ((i 0))
      (when (< i nsamples)
        (let* ((period (+ 32 (* (modulo seed 31) 4)))
               (sample (if (< (modulo i period) (quotient period 2))
                           6000 -6000)))
          (bytevector-s16-native-set! bv (+ 44 (* i 2)) sample))
        (loop (+ i 1))))
    bv))

(define (mock-audio-bytes duration . args)
  "Build deterministic mock audio bytes for a duration.

Args:
  duration: the duration in seconds.
  args: optional keyword arguments forwarded to wav-bytes.
Returns: a bytevector holding a complete WAV file.
PyTorch: none"
  (apply wav-bytes duration args))

;;; --- S-expression reader for classify output -------------------------------

(define (tokenize-sexpr line)
  (let ((len (string-length line)))
    (let loop ((i 0) (acc '()))
      (if (>= i len)
          (reverse acc)
          (let ((c (string-ref line i)))
            (cond
             ((char-whitespace? c) (loop (+ i 1) acc))
             ((char=? c #\() (loop (+ i 1) (cons 'open acc)))
             ((char=? c #\)) (loop (+ i 1) (cons 'close acc)))
             ((char=? c #\")
              (let str-loop ((j (+ i 1)) (chars '()))
                (if (>= j len)
                    (invalid "unterminated string in classifier output" 'null)
                    (let ((d (string-ref line j)))
                      (cond
                       ((char=? d #\") (loop (+ j 1)
                                             (cons (list 'str (list->string (reverse chars))) acc)))
                       ((char=? d #\\)
                        (if (>= (+ j 1) len)
                            (invalid "truncated escape in classifier output" 'null)
                            (let ((e (string-ref line (+ j 1))))
                              (str-loop (+ j 2)
                                        (cons (case e
                                                ((#\n) #\newline)
                                                ((#\t) #\tab)
                                                ((#\r) #\return)
                                                ((#\\) #\\)
                                                ((#\") #\")
                                                (else e))
                                              chars)))))
                       (else (str-loop (+ j 1) (cons d chars))))))))
             (else
              (let atom-loop ((j i))
                (if (or (>= j len)
                        (char-whitespace? (string-ref line j))
                        (memv (string-ref line j) '(#\( #\) #\")))
                    (let ((atom (substring line i j)))
                      (loop j (cons (list 'atom atom) acc)))
                    (atom-loop (+ j 1)))))))))))

(define (parse-sexpr-at tokens pos)
  ;; Returns (values value next-pos); value is a list or an atom/string pair.
  (let ((tok (and (< pos (length tokens)) (list-ref tokens pos))))
    (cond
     ((not tok) (values '() pos))
     ((eq? tok 'open)
      (let loop ((p (+ pos 1)) (acc '()))
        (let ((t (and (< p (length tokens)) (list-ref tokens p))))
          (cond
           ((not t) (values (reverse acc) p))
           ((eq? t 'close) (values (reverse acc) (+ p 1)))
           (else
            (call-with-values (lambda () (parse-sexpr-at tokens p))
              (lambda (v np) (loop np (cons v acc)))))))))
     ((eq? tok 'close) (values '() (+ pos 1)))
     ((pair? tok)
      (values (cadr tok) (+ pos 1)))
     (else (values "" (+ pos 1))))))

(define (sexpr-atom v)
  (if (string? v) v (format #f "~a" v)))

(define (parse-num v)
  (let ((n (and (string? v) (string->number v))))
    (if n (exact->inexact n) 0.0)))

(define (parse-head head)
  ;; (name label prob (alt label prob) ...)
  (when (pair? head)
    (let* ((name (sexpr-atom (car head)))
           (label (and (pair? (cdr head)) (sexpr-atom (cadr head))))
           (prob (and (pair? (cddr head)) (parse-num (caddr head))))
           (alts (filter-map
                  (lambda (x)
                    (and (pair? x) (equal? (sexpr-atom (car x)) "alt")
                         (pair? (cdr x)) (pair? (cddr x))
                         (list (cons "label" (sexpr-atom (cadr x)))
                               (cons "probability" (parse-num (caddr x))))))
                  (if (pair? (cdddr head)) (cdddr head) '()))))
      `(("name" . ,name)
        ("label" . ,label)
        ("probability" . ,prob)
        ("alternatives" . ,(list->vector alts))))))

(define (parse-model-spec spec)
  ;; (model NAME SCHEMA "BUILD")
  (when (and (pair? spec) (equal? (sexpr-atom (car spec)) "model"))
    `(("name" . ,(sexpr-atom (cadr spec)))
      ("schema" . ,(sexpr-atom (caddr spec)))
      ("build" . ,(and (pair? (cdddr spec)) (sexpr-atom (cadddr spec)))))))

;; Parse one `(item "id" (model ...) (head ...) ...)' line into a JSON alist.
(define (parse-classify-line line)
  "Parse one S-expression classifier output line into a JSON alist.

Args:
  line: the output line in (item ID (model ...) (head ...)) form.
Returns: an alist with id, model and heads entries.
PyTorch: none"
  (let* ((tokens (tokenize-sexpr line))
         (tree (call-with-values (lambda () (parse-sexpr-at tokens 0))
                 (lambda (v _) v))))
    (if (and (pair? tree) (equal? (sexpr-atom (car tree)) "item"))
        `(("id" . ,(and (pair? (cdr tree)) (sexpr-atom (cadr tree))))
          ("model" . ,(and (pair? (cddr tree))
                           (parse-model-spec (caddr tree))))
          ("heads" . ,(list->vector
                       (filter-map parse-head
                                   (if (pair? (cdddr tree)) (cdddr tree) '())))))
        `(("id" . "") ("model" . #f) ("heads" . #())))))
