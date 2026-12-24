;;; SonicBoom — inference service: model discovery under --models-dir
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Scans a model directory and classifies each entry from its metadata and
;;; component files, never by loading a model. The result is the catalog of
;;; models the HTTP gateway can serve: chat GGUF files, MOSS-Image roots,
;;; Wan2.2 video roots, TTS model directories (CosyVoice / Qwen3-TTS / Ming),
;;; BiRefNet matte models, MMAudio Foley models and XLM-R classifier
;;; directories.

(define-module (sonicboom serve discovery)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-9)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 ftw)
  #:use-module (ice-9 match)
  #:use-module (json)
  #:use-module (sonicboom serve chat-template)
  #:use-module (ice-9 textual-ports)
  #:export (<discovered-model> discovered-model?
            discovered-model-id discovered-model-kind discovered-model-path
            discovered-model-arch discovered-model-aliases
            discover-models discover-models-in
            discovery-slug valid-model-path?))

;; A model entry found under a served models directory.
;;
;; Its fields are the canonical id, the model kind symbol, the filesystem path,
;; the architecture name and the list of alias names. The constructor is
;; internal to discovery; discover-models returns records of this type.
;;
;; PyTorch: none
(define-record-type <discovered-model>
  (make-discovered-model id kind path arch aliases)
  discovered-model?
  (id discovered-model-id)
  (kind discovered-model-kind)
  (path discovered-model-path)
  (arch discovered-model-arch)
  (aliases discovered-model-aliases))

(define (dir? path)
  (and (file-exists? path) (file-is-directory? path)
       ;; file-exists? follows only existing paths; keep directories only.
       #t))

(define (has-file dir name)
  (let ((p (string-append dir "/" name)))
    (and (file-exists? p) (not (file-is-directory? p)))))

(define (has-dir dir name)
  (dir? (string-append dir "/" name)))

(define (path-basename path)
  (let* ((p (if (and (> (string-length path) 0)
                     (char=? (string-ref path (- (string-length path) 1)) #\/))
                (substring path 0 (- (string-length path) 1))
                path))
         (i (string-rindex p #\/)))
    (if i (substring p (+ i 1)) p)))

(define (read-json-file path)
  (and (file-exists? path)
       (catch #t
         (lambda ()
           (call-with-input-file path
             (lambda (port)
               (json-normalize (json-string->scm (get-string-all port))))))
         (lambda _ #f))))

(define (obj-ref obj key)
  (and (list? obj) (assoc-ref obj key)))

(define (list-value v)
  (cond ((vector? v) (vector->list v))
        ((list? v) v)
        (else '())))

(define (strings-in list-like pred)
  (any (lambda (s) (and (string? s) (pred s))) (list-value list-like)))

(define (contains-ci? haystack needle)
  (and (string? haystack) (string? needle)
       (string-contains (string-downcase haystack) (string-downcase needle))))

(define (prefix-ci? haystack prefix)
  (and (string? haystack) (string? prefix)
       (string-prefix? (string-downcase prefix) (string-downcase haystack))))

(define (slugify s)
  (let* ((lower (string-downcase s))
         (chars (string->list lower))
         (out (map (lambda (c)
                     (if (or (char-alphabetic? c) (char-numeric? c)
                             (memv c '(#\- #\_ #\.)))
                         c #\-))
                   chars)))
    (let ((s (list->string out)))
      (if (string-null? s) "model" s))))

(define (discovery-slug s)
  "Normalize a name into a lowercase identifier for discovery.

Args:
  s: the input name string.
Returns: a lowercase string with unsupported characters replaced by hyphens.
PyTorch: none"
  (slugify s))

;; Model directory kinds. Each predicate is metadata/component based; the
;; basename fallbacks cover the documented model layouts without ever trusting
;; a name alone when contradictory metadata is present.

(define (image-dir? path)
  (or (has-file path "model_index.json")
      (and (has-dir path "transformer") (has-dir path "vae"))))

(define (wan-config? path model-type)
  (let* ((cfg (read-json-file (string-append path "/config.json")))
         (cls (obj-ref cfg "_class_name"))
         (mt (obj-ref cfg "model_type")))
    (and (string? cls) (string=? cls "WanModel")
         (string? mt) (string=? mt model-type))))

(define (dir-has-gguf? path)
  (and (dir? path)
       (any (lambda (n) (string-suffix? ".gguf" n))
            (or (scandir path (lambda (n) (not (member n '("." "..")))))
                '()))))

(define (video-dir? path base)
  (let* ((cfg (read-json-file (string-append path "/configuration.json")))
         (task (obj-ref cfg "task")))
    (or (and (string? task)
             (or (string=? task "image-to-video")
                 (string=? task "text-to-video")))
        (and (has-file path "models_t5_umt5-xxl-enc-bf16.pth")
             (has-file path "google/umt5-xxl/tokenizer.json")
             (or (wan-config? path "ti2v")
                 (and (or (wan-config? (string-append path "/high_noise_model") "i2v")
                          (wan-config? (string-append path "/high_noise_model") "t2v"))
                      (or (dir-has-gguf? (string-append path "/HighNoise"))
                          (dir-has-gguf? (string-append path "/LowNoise"))))))
        (and (contains-ci? base "wan2")
             (or (has-dir path "HighNoise") (has-dir path "high_noise_model")
                 (has-dir path "LowNoise") (has-dir path "low_noise_model"))))))

(define (tts-dir? path base)
  (let* ((c1 (read-json-file (string-append path "/configuration.json")))
         (c2 (read-json-file (string-append path "/config.json")))
         (task (obj-ref c1 "task"))
         (mt (obj-ref c2 "model_type"))
         (archs (obj-ref c2 "architectures")))
    (or (and (string? task) (string=? task "text-to-speech"))
        (and (string? mt) (string=? mt "qwen3_tts"))
        (strings-in archs (lambda (s)
                            (or (string=? s "Qwen3TTSForConditionalGeneration")
                                (string=? s "BailingMMNativeForConditionalGeneration"))))
        (and (has-file path "model.safetensors")
             (or (prefix-ci? base "Ming-3.0-tts")
                 (prefix-ci? base "Qwen3-TTS")
                 (prefix-ci? base "CosyVoice"))))))

(define (matte-dir? path base)
  (let* ((cfg (read-json-file (string-append path "/config.json")))
         (archs (obj-ref cfg "architectures")))
    (and (or (strings-in archs (lambda (s) (prefix-ci? s "BiRefNet")))
             (contains-ci? base "birefnet")
             (and (string=? (string-downcase base) "matte")
                  (has-file path "model.safetensors")
                  (has-file path "birefnet.py")))
         (has-file path "model.safetensors"))))

(define (foley-dir? path base)
  (or (and (has-dir path "weights")
           (or (has-dir path "vocoder") (has-dir path "clip")
               (any (lambda (n) (or (string-suffix? ".pth" n)
                                    (string-suffix? ".pt" n)))
                    (or (scandir (string-append path "/weights")
                                 (lambda (n) (not (member n '("." "..")))))
                        '()))))
      (and (contains-ci? base "mmaudio") (has-dir path "weights"))))

(define (classifier-dir? path base)
  (let* ((cfg (read-json-file (string-append path "/config.json")))
         (archs (obj-ref cfg "architectures"))
         (mt (obj-ref cfg "model_type")))
    (and (has-file path "labels.scm")
         (or (strings-in archs (lambda (s) (string=? s "XLMRobertaModel")))
             (and (string? mt) (string=? mt "xlm-roberta"))
             (contains-ci? base "classif"))
         (or (has-file path "model.safetensors")
             (has-file path "model.gguf")))))

(define (chat-gguf? path base)
  (and (string-suffix? ".gguf" (string-downcase base))
       (not (file-is-directory? path))))

(define (classify-entry path base)
  (cond
   ((dir? path)
    (cond
     ((image-dir? path) 'image)
     ((video-dir? path base) 'video)
     ((tts-dir? path base) 'tts)
     ((matte-dir? path base) 'matte)
     ((foley-dir? path base) 'foley)
     ((classifier-dir? path base) 'classify)
     (else #f)))
   ((chat-gguf? path base) 'chat)
   (else #f)))

(define (canonical-id kind path base)
  (case kind
    ((chat) (if (string-suffix? ".gguf" base)
                (substring base 0 (- (string-length base) 5))
                base))
    ((image) (if (string=? base "MOSS-Image-SFT") "moss-image"
                 (if (string-prefix? "MOSS-Image" base) "moss-image"
                     (slugify base))))
    ((video) (if (contains-ci? base "wan22-i2v-a14b") "wan22-i2v-a14b"
                 (if (contains-ci? base "i2v") (slugify base)
                     (slugify base))))
    ((tts) (cond ((prefix-ci? base "Ming-3.0-tts") "ming3-tts")
                 ((prefix-ci? base "Qwen3-TTS") "qwen3-tts")
                 ((prefix-ci? base "CosyVoice") "cosyvoice")
                 (else (slugify base))))
    ((matte) (if (or (contains-ci? base "birefnet")
                     (string=? (string-downcase base) "matte"))
                 "birefnet" (slugify base)))
    ((foley) (if (contains-ci? base "mmaudio") "mmaudio" (slugify base)))
    (else (slugify base))))

(define (arch-for kind path base)
  (case kind
    ((image) "moss-image")
    ((video) "wan22-video")
    ((tts) "tts")
    ((matte) "birefnet")
    ((foley) "mmaudio")
    ((classify) "xlmr-classifier")
    ((chat) "gguf")
    (else #f)))

(define (unique-id id used)
  (if (not (member id used))
      id
      (let lp ((n 2))
        (let ((cand (format #f "~a-~a" id n)))
          (if (member cand used) (lp (1+ n)) cand)))))

(define (kind-aliases kind id0 base id)
  (append
   (list base id id0 (slugify base) (string-downcase base))
   (case kind
     ((image) '("moss-image" "MOSS-Image-SFT"))
     ((tts) '("ming3-tts" "qwen3-tts" "cosyvoice"))
     ((matte) '("birefnet" "matte"))
     ((foley) '("mmaudio"))
     ((video) '("wan22-i2v-a14b"))
     (else '()))))

(define (aliases-for kind id0 base id)
  (delete-duplicates
   (remove (lambda (a) (equal? a id))
           (filter string? (kind-aliases kind id0 base id)))))

(define (scan-dir root depth used)
  ;; Returns (values entries updated-used). Recurses at most DEPTH levels into
  ;; directories that are not themselves recognized model roots, skipping
  ;; hidden/VCS and release trees.
  (let* ((names (or (catch #t
                      (lambda ()
                        (scandir root
                                 (lambda (n)
                                   (and (not (member n '("." "..")))
                                        (not (string-prefix? "." n))))))
                      (lambda _ '()))
                    '()))
         (names (sort names string<?)))
    (let lp ((rest names) (out '()) (used used))
      (match rest
        (() (values (reverse out) used))
        ((base . more)
         (let* ((path (string-append root "/" base))
                (kind (classify-entry path base)))
           (cond
            (kind
             (let* ((id0 (canonical-id kind path base))
                    (id (unique-id id0 used))
                    (aliases (aliases-for kind id0 base id))
                    (entry (make-discovered-model id kind path
                                                  (arch-for kind path base)
                                                  aliases)))
               (lp more (cons entry out) (cons id used))))
            ((and (> depth 0)
                  (dir? path)
                  (not (has-file path "model.safetensors"))
                  (not (has-file path "model_index.json"))
                  (not (member base '("keys" "release" ".venv" ".venv-cuda"
                                      "huihui-patch-unsloth" "src" "include"
                                      "transformer" "vae" "text_encoder"
                                      "scheduler" "tokenizer" "HighNoise"
                                      "LowNoise" "google" "loras"
                                      "high_noise_model" "low_noise_model"
                                      "weights" "clip" "vocoder" "ext_weights"
                                      "checkpoints" "adapter" "merged"))))
             (call-with-values
                 (lambda () (scan-dir path (1- depth) used))
               (lambda (sub used2)
                 (lp more (append (reverse sub) out) used2))))
            (else (lp more out used)))))))))

(define (discover-models dir)
  "Discover every supported model file or directory under DIR.

Args:
  dir: the models directory.
Returns: a list of <discovered-model> records in deterministic id order.
PyTorch: none"
  (if (not (dir? dir))
      '()
      (call-with-values (lambda () (scan-dir dir 2 '()))
        (lambda (models _used)
          (sort models
                (lambda (a b) (string<? (discovered-model-id a)
                                        (discovered-model-id b))))))))

(define (discover-models-in dir)
  "Discover every supported model file or directory under DIR.

Args:
  dir: the models directory.
Returns: a list of <discovered-model> records in deterministic id order.
PyTorch: none"
  (discover-models dir))

;; Guard an input path accepted from an HTTP request: no NUL/newline/control
;; characters and no path traversal components. Absolute paths are refused so
;; a client cannot select arbitrary host files through the gateway.
(define (valid-model-path? path)
  "Return #t when PATH is a safe relative path accepted from an HTTP request.

Args:
  path: the candidate path string.
Returns: #t for a safe relative path, #f otherwise.
PyTorch: none"
  (and (string? path)
       (> (string-length path) 0)
       (<= (string-length path) 4096)
       (not (string-index path (lambda (c)
                                 (let ((n (char->integer c)))
                                   (or (< n 32) (= n 127))))))
       (not (string-prefix? "/" path))
       (let ((parts (string-split path #\/)))
         (and (not (member ".." parts))
              (not (member "" parts))
              (every (lambda (p) (not (string-null? p))) parts)))))
