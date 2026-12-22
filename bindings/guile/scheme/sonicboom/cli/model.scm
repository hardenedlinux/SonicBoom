;;; SonicBoom command line — model description.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Resolves the Qwen2/Llama-style hyper-parameters a training or export run
;;; needs from authoritative sources, never from a file name: tensor shapes in
;;; the safetensors header, the sibling GGUF's metadata, and (for a merged
;;; directory this CLI wrote) config.json.  An optional model definition
;;; (`--def') is evaluated against the same sources.

(define-module (sonicboom cli model)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-9)
  #:use-module (srfi srfi-34)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (ice-9 ftw)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 binary-ports)
  #:use-module (ice-9 iconv)
  #:use-module (system foreign)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli gguf)
  #:use-module (sonicboom compile)
  #:use-module (sonicboom error)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom image)
  #:use-module (sonicboom trace tensor)
  #:export (read-safetensors-header find-sibling-gguf
            detect-model-kind
            safetensors-in-dir resolve-tokenizer engine-gguf
            load-mcfg mcfg? mcfg-arch mcfg-hidden mcfg-ff mcfg-layers
            mcfg-qh mcfg-kvh mcfg-hd mcfg-vocab mcfg-eps mcfg-theta
            mcfg-q-width mcfg-kv-width mcfg-model-path mcfg-model-dir
            mcfg-safetensors mcfg-header mcfg-meta mcfg-cfg-json mcfg-storage-dtype
            mcfg-kind mcfg-prefix mcfg-layer-types mcfg-rot-dims
            mcfg-attn-gate? mcfg-linear-conv-kernel
            mcfg-linear-key-heads mcfg-linear-value-heads
            mcfg-linear-key-dim mcfg-linear-value-dim
            layer-base-names base-names tensor-shape tensor-present?
            open-base base-weight-name weight-zero))

;; The model configuration a training or export run needs.
;;
;; It carries the architecture name, the structural sizes (hidden width,
;; feed-forward width, layer count, query and key/value head counts, head
;; dimension, vocabulary), the norm and RoPE constants, and the sources they
;; came from: the model path and directory, the safetensors file, its tensor
;; header, the GGUF metadata alist and the config.json alist. The accessors
;; are named mcfg-FIELD; mcfg-q-width and mcfg-kv-width derive the fused
;; query and key/value projection widths.
;; PyTorch: none
(define-record-type <mcfg>
  (make-mcfg arch kind prefix layer-types rot-dims attn-gate?
             linear-conv-kernel linear-key-heads linear-value-heads
             linear-key-dim linear-value-dim
             hidden ff layers qh kvh hd vocab eps theta
             model-path model-dir safetensors header meta cfg-json)
  mcfg?
  (arch mcfg-arch)
  (kind mcfg-kind)
  (prefix mcfg-prefix)
  (layer-types mcfg-layer-types)
  (rot-dims mcfg-rot-dims)
  (attn-gate? mcfg-attn-gate?)
  (linear-conv-kernel mcfg-linear-conv-kernel)
  (linear-key-heads mcfg-linear-key-heads)
  (linear-value-heads mcfg-linear-value-heads)
  (linear-key-dim mcfg-linear-key-dim)
  (linear-value-dim mcfg-linear-value-dim)
  (hidden mcfg-hidden)
  (ff mcfg-ff)
  (layers mcfg-layers)
  (qh mcfg-qh)
  (kvh mcfg-kvh)
  (hd mcfg-hd)
  (vocab mcfg-vocab)
  (eps mcfg-eps)
  (theta mcfg-theta)
  (model-path mcfg-model-path)
  (model-dir mcfg-model-dir)
  (safetensors mcfg-safetensors)
  (header mcfg-header)
  (meta mcfg-meta)
  (cfg-json mcfg-cfg-json))

(define (mcfg-q-width c)
  "Return the query projection width of model configuration C.

It is the query head count times the head dimension.
Args:
  c: a model configuration.
Returns: the query width as an exact integer.
PyTorch: none"
  (* (mcfg-qh c) (mcfg-hd c)))
(define (mcfg-kv-width c)
  "Return the key/value projection width of model configuration C.

It is the key/value head count times the head dimension.
Args:
  c: a model configuration.
Returns: the key/value width as an exact integer.
PyTorch: none"
  (* (mcfg-kvh c) (mcfg-hd c)))

;;; --- safetensors header -----------------------------------------------------

(define (read-safetensors-header path)
  "Read PATH's tensor table: an alist NAME -> (DTYPE SHAPE OFFSETS).

The __metadata__ entry is dropped, leaving only tensor entries.
Args:
  path: a safetensors file.
Returns: an alist describing each tensor.
PyTorch: none"
  (call-with-input-file path
    (lambda (port)
      (let* ((len-bv (get-bytevector-n port 8))
             (n (bytevector-u64-ref len-bv 0 (endianness little)))
             (raw (get-bytevector-n port n)))
        (unless (and (bytevector? raw) (= (bytevector-length raw) n))
          (die "~a: truncated safetensors header" path))
        (let ((obj (json-parse-string (utf8->string raw))))
          (unless (list? obj)
            (die "~a: safetensors header is not a JSON object" path))
          (filter (lambda (e) (not (string=? (car e) "__metadata__")))
                  (map (lambda (e)
                         (let ((v (cdr e)))
                           (list (car e)
                                 (assoc-ref v "dtype")
                                 (assoc-ref v "shape")
                                 (assoc-ref v "data_offsets"))))
                       obj)))))))

(define (tensor-shape header name)
  "Return the shape of tensor NAME in HEADER, or #f when absent.

Args:
  header: the alist from read-safetensors-header.
  name: the tensor name.
Returns: the shape list, or #f.
PyTorch: none"
  (let ((e (assoc name header)))
    (and e (caddr e))))

(define (tensor-present? header name)
  "Return #t when tensor NAME appears in the safetensors HEADER.

Args:
  header: the alist from read-safetensors-header.
  name: the tensor name.
Returns: a boolean.
PyTorch: none"
  (and (assoc name header) #t))

;;; --- paths ------------------------------------------------------------------

(define (find-sibling-gguf dir)
  "Return a .gguf file inside DIR, or #f when there is none.

When several are present the alphabetically first is chosen, so the choice is
deterministic.
Args:
  dir: the directory to scan.
Returns: a path string, or #f.
PyTorch: none"
  (let ((names (filter (lambda (n) (ends-with? n ".gguf"))
                       (scandir dir))))
    (and (pair? names)
         (string-append dir "/" (car (sort names string<?))))))

(define (safetensors-in-dir dir)
  "Return DIR's safetensors checkpoint, preferring `model.safetensors'.

A merged export directory holds `merged.safetensors' and a `model.safetensors'
beside or linked to it; a base model directory holds `model.safetensors'.
Args:
  dir: a model directory.
Returns: a path string, or #f when the directory holds neither file.
PyTorch: none"
  (let ((a (string-append dir "/model.safetensors"))
        (b (string-append dir "/merged.safetensors")))
    (cond ((file-exists? a) a)
          ((file-exists? b) b)
          (else
           (let ((shards (filter
                          (lambda (n)
                            (and (string-prefix? "model.safetensors-" n)
                                 (ends-with? n ".safetensors")))
                          (scandir dir))))
             (cond ((= 1 (length shards))
                    (string-append dir "/" (car shards)))
                   ((> (length shards) 1)
                    (die "~a: multi-shard safetensors checkpoints are not \
supported (~a shards)" dir (length shards)))
                   (else #f)))))))

;; A merged export records the GGUF that supplied its tokenizer; a base model
;; normally has that GGUF beside it.
(define (resolve-tokenizer model-path explicit)
  "Return the GGUF that supplies the tokenizer for MODEL-PATH.

EXPLICIT wins. A GGUF model is its own tokenizer. Otherwise the model
directory's sibling GGUF, then its recorded tokenizer_source.txt, is tried.
Args:
  model-path: a GGUF file, a safetensors file or a merged model directory.
  explicit: the --tokenizer value, or #f.
Returns: a path string, or #f.
PyTorch: none"
  (cond
   (explicit explicit)
   ((and (file-exists? model-path) (ends-with? model-path ".gguf"))
    model-path)
   (else
    (let* ((dir (if (file-is-directory? model-path)
                    model-path
                    (path-dirname model-path)))
           (sibling (find-sibling-gguf dir))
           (recorded (string-append dir "/tokenizer_source.txt")))
      (cond (sibling sibling)
            ((file-exists? recorded)
             (let* ((text (read-text-file recorded))
                    (p (string-trim-both text)))
               (and (file-exists? p) p)))
            (else #f))))))

;;; --- the engine route -------------------------------------------------------
;;; The LLM engine (boom_llm_*, `(sonicboom inference)') reads GGUF files: the
;;; metadata names every tensor and the weights live in GGUF's quantized
;;; blocks. A merged safetensors export is not one, so the engine route converts
;;; it once into a q8_0 GGUF cached outside the model directory. The template
;;; GGUF supplies the metadata and tensor names; the closest quantized type is
;;; q8_0, whose decode agrees with the float checkpoint far more often than the
;;; 4-bit release quants while staying small. `--engine graph' runs the traced
;;; device graphs on the safetensors file itself instead.

(define (engine-cache-dir)
  (let ((env (getenv "SONICBOOM_ENGINE_CACHE"))
        (xdg (getenv "XDG_CACHE_HOME"))
        (home (getenv "HOME")))
    (cond
     ((and env (not (string-null? env))) env)
     ((and xdg (not (string-null? xdg))) (string-append xdg "/sonicboom/engine"))
     (else (string-append (or home ".") "/.cache/sonicboom/engine")))))

(define (cache-stem path)
  (let* ((base (path-basename path))
         (clean (string-map (lambda (c)
                              (if (or (char-alphabetic? c) (char-numeric? c)
                                      (memv c '(#\. #\- #\_)))
                                  c #\_))
                            base)))
    (if (string-null? clean) "model" clean)))

;; The cache key is what changes the conversion's inputs: the checkpoint's and
;; the template's size and mtime. A rebuilt export gets a new file rather than
;; silently reusing stale weights.
(define (cache-key safetensors template)
  (let ((s (stat safetensors)) (t (stat template)))
    (format #f "~a-~a-~a-~a-~a-q8_0.gguf"
            (cache-stem safetensors)
            (vector-ref s 7) (vector-ref s 11)
            (vector-ref t 7) (vector-ref t 11))))

(define (engine-gguf model-path template)
  "Return a GGUF file the LLM engine can load for MODEL-PATH.

A GGUF model is returned as is. A merged safetensors file or directory is
quantized to q8_0 once, with TEMPLATE (a full model GGUF of the same
architecture) supplying the metadata and tensor names, and cached under
$SONICBOOM_ENGINE_CACHE, $XDG_CACHE_HOME/sonicboom/engine or
~/.cache/sonicboom/engine. The conversion is deterministic, so a cache hit and
a fresh conversion describe the same bytes.
Args:
  model-path: a GGUF file, a safetensors file or a merged model directory.
  template: the template GGUF, or #f.
Returns: a path string.
PyTorch: none"
  (cond
   ((and (file-exists? model-path) (ends-with? model-path ".gguf"))
    model-path)
   (else
    (let ((st (if (file-is-directory? model-path)
                  (safetensors-in-dir model-path)
                  model-path)))
      (unless (and st (file-exists? st))
        (die "~a has no safetensors checkpoint" model-path))
      (unless (and template (file-exists? template))
        (die "the engine route needs a template GGUF that describes ~a; \
pass --tokenizer FILE or --gguf FILE" model-path))
      (let* ((out (string-append (engine-cache-dir) "/"
                                 (cache-key st template))))
        (unless (file-exists? out)
          (ensure-dir! (engine-cache-dir))
          (format #t "engine: converting ~a to q8_0 (~a, cached)~%"
                  (path-basename st) out)
          (let* ((tmp (string-append out ".tmp-"
                                     (number->string (getpid))))
                 (err (make-slot))
                 (status ((proc 'boom_gguf_quantize)
                          (string->pointer st)
                          (string->pointer template)
                          (string->pointer "q8_0")
                          (string->pointer tmp)
                          (slot-ptr err))))
            (unless (sb-status-ok? status)
              (when (file-exists? tmp) (delete-file tmp))
              (die "engine conversion failed: ~a" (capture-error err)))
            (rename-file tmp out)))
        out)))))

;;; --- model kind -------------------------------------------------------------

;; Load the image model just far enough to ask the C ABI for its architecture;
;; a directory whose markers matched but whose weights do not load is an
;; explicit error, not a silent fallback.
(define (probe-image-arch path)
  (let ((model (guard (c ((sonicboom-error? c)
                          (die "~a: not a loadable image model: ~a"
                               path (sonicboom-error-message c))))
                 (load-image-model path))))
    (dynamic-wind
      (lambda () #t)
      (lambda () (image-model-arch model))
      (lambda () (free-image-model! model)))))

(define (dir-exists? p)
  (and (file-exists? p) (file-is-directory? p)))

;; A TTS model directory is recognized by its metadata, never its directory
;; name: CosyVoice3 declares task "text-to-speech" in configuration.json;
;; Qwen3-TTS declares model_type "qwen3_tts" in config.json beside the
;; single-file model.safetensors; Ming-3.0-TTS declares architectures
;; ["BailingMMNativeForConditionalGeneration"] in config.json beside its
;; single-file model.safetensors.
(define (cosyvoice-tts-dir? path)
  (let ((cfg (string-append path "/configuration.json")))
    (and (file-exists? cfg)
         (let* ((obj (json-parse-string (read-text-file cfg)))
                (task (and (list? obj) (assoc-ref obj "task"))))
           (and (string? task) (string=? task "text-to-speech"))))))

(define (qwen3-tts-dir? path)
  (let ((cfg (string-append path "/config.json")))
    (and (file-exists? cfg)
         (file-exists? (string-append path "/model.safetensors"))
         (let* ((obj (json-parse-string (read-text-file cfg)))
                (mt (and (list? obj) (assoc-ref obj "model_type")))
                (archs (and (list? obj) (assoc-ref obj "architectures"))))
           (or (and (string? mt) (string=? mt "qwen3_tts"))
               (and (list? archs)
                    (member "Qwen3TTSForConditionalGeneration" archs)))))))

(define (ming-tts-dir? path)
  (let ((cfg (string-append path "/config.json")))
    (and (file-exists? cfg)
         (file-exists? (string-append path "/model.safetensors"))
         (let* ((obj (json-parse-string (read-text-file cfg)))
                (archs (and (list? obj) (assoc-ref obj "architectures"))))
           (and (list? archs)
                (member "BailingMMNativeForConditionalGeneration" archs))))))

(define (tts-model-dir? path)
  (or (cosyvoice-tts-dir? path)
      (qwen3-tts-dir? path)
      (ming-tts-dir? path)))

;; True when FILE holds a JSON config naming _class_name "WanModel" with the
;; expected model_type (ti2v for the 5B Transformer, t2v/i2v for each A14B
;; expert).
(define (wan-config-matches? file model-type)
  (and (file-exists? file)
       (let* ((obj (json-parse-string (read-text-file file)))
              (class-name (and (list? obj) (assoc-ref obj "_class_name")))
              (mt (and (list? obj) (assoc-ref obj "model_type"))))
         (and (string? class-name) (string=? class-name "WanModel")
              (string? mt) (string=? mt model-type)))))

(define (dir-has-gguf? dir)
  (and (dir-exists? dir)
       (pair? (filter (lambda (n) (ends-with? n ".gguf"))
                      (scandir dir)))))

;; A Wan2.2 video model directory is recognized from its metadata, never its
;; name. TI2V-5B: root config.json naming the WanModel transformer with
;; model_type ti2v, the DiT shard index, Wan2.2_VAE.pth, the UMT5-XXL text
;; encoder and tokenizer. T2V-A14B or I2V-A14B: high_noise_model/ and
;; low_noise_model/ configs naming WanModel/t2v or WanModel/i2v, a GGUF expert
;; under HighNoise/ and LowNoise/,
;; Wan2.1_VAE.pth (or Wan2.2_VAE.pth), the UMT5-XXL encoder and tokenizer.
(define (video-model-dir? path)
  (and (file-exists?
        (string-append path "/models_t5_umt5-xxl-enc-bf16.pth"))
       (file-exists?
        (string-append path "/google/umt5-xxl/tokenizer.json"))
       (or
        (and (wan-config-matches? (string-append path "/config.json") "ti2v")
             (file-exists?
              (string-append
               path "/diffusion_pytorch_model.safetensors.index.json"))
             (file-exists? (string-append path "/Wan2.2_VAE.pth")))
        (and (or (and (wan-config-matches?
                       (string-append path "/high_noise_model/config.json")
                       "t2v")
                      (wan-config-matches?
                       (string-append path "/low_noise_model/config.json")
                       "t2v"))
                 (and (wan-config-matches?
                       (string-append path "/high_noise_model/config.json")
                       "i2v")
                      (wan-config-matches?
                       (string-append path "/low_noise_model/config.json")
                       "i2v")))
             (dir-has-gguf? (string-append path "/HighNoise"))
             (dir-has-gguf? (string-append path "/LowNoise"))
             (or (file-exists? (string-append path "/Wan2.1_VAE.pth"))
                 (file-exists? (string-append path "/Wan2.2_VAE.pth")))))))

(define (detect-model-kind path)
  "Classify a model file or directory from its authoritative metadata.

A directory carrying model_index.json, or both transformer/ and vae/, is an
image model; its architecture is recognized through the C API's
boom_image_model_arch and a directory that fails to load is an error. A
directory recognized from its metadata as a Wan2.2 video model ('video) is
either TI2V-5B (config.json naming WanModel/ti2v, DiT shard index,
Wan2.2_VAE.pth, UMT5 encoder and tokenizer), T2V-A14B, or I2V-A14B
(high_noise_model/ and low_noise_model/ configs naming WanModel/t2v or i2v,
HighNoise/ and LowNoise/ GGUF experts, Wan2.1_VAE.pth or Wan2.2_VAE.pth,
UMT5 encoder and tokenizer). A directory whose configuration.json records the
text-to-speech task is a TTS model ('tts). A GGUF file is an LLM after its
header's general.architecture has been read. A directory with
model.safetensors and config.json is a merged safetensors LLM
('llm-weights). Anything else is an explicit error; a file name is never
guessed from.
Args:
  path: the model file or directory to classify.
Returns: one of the symbols 'image, 'video, 'tts, 'llm, 'llm-weights.
PyTorch: none"
  (cond
   ((not (file-exists? path))
    (die "model path does not exist: ~a" path))
   ((file-is-directory? path)
    (cond
     ((or (file-exists? (string-append path "/model_index.json"))
          (and (dir-exists? (string-append path "/transformer"))
               (dir-exists? (string-append path "/vae"))))
      (let ((arch (probe-image-arch path)))
        (unless (string=? arch "moss-image")
          (die "~a: unsupported image model architecture: ~a" path arch))
        'image))
     ((video-model-dir? path)
      'video)
     ((tts-model-dir? path)
      'tts)
     ((and (file-exists? (string-append path "/model.safetensors"))
           (file-exists? (string-append path "/config.json")))
      'llm-weights)
     (else
      (die "unrecognized model directory ~a (expected an image model with \
model_index.json or transformer/+vae/, a Wan2.2 video model (TI2V-5B or \
T2V-A14B metadata and component files), a TTS model with \
configuration.json declaring the text-to-speech task, or a merged model with \
model.safetensors and config.json)" path))))
   ((ends-with? path ".gguf")
    (gguf-arch (read-gguf-metadata path))
    'llm)
   (else
    (die "unrecognized model file ~a (expected a .gguf file or a model \
directory)" path))))

;;; --- model definition (optional) --------------------------------------------

(define (def-config path header gguf)
  (let* ((datum (call-with-input-file path read))
         (idx (list-index (lambda (x) (eq? x ':config)) (cdr datum))))
    (unless idx (die "~a: no :config in the model definition" path))
    (let ((entries (list-ref (cdr datum) (+ idx 1))))
      (map (lambda (e) (cons (car e) (eval-def (cadr e) header gguf)))
           entries))))

(define (eval-def expr header gguf)
  (cond
   ((number? expr) expr)
   ((string? expr) expr)
   ((symbol? expr)
    (case expr
      ((pi) 3.141592653589793)
      (else (die "model definition: unknown symbol ~a" expr))))
   ((pair? expr)
    (case (car expr)
      ((meta)
       (let ((key (cadr expr)))
         (or (and gguf (gguf-ref gguf key #f))
             (die "model definition needs GGUF metadata key ~a, but no GGUF \
was found (pass --gguf)" key))))
      ((tensor-dim)
       (let ((shape (tensor-shape header (cadr expr))))
         (unless shape (die "model definition: no tensor ~a" (cadr expr)))
         (list-ref shape (caddr expr))))
      ((inv-sqrt) (/ 1.0 (sqrt (eval-def (cadr expr) header gguf))))
      ((+ - * /)
       (apply (case (car expr)
                ((+) +) ((-) -) ((*) *) ((/) /))
              (map (lambda (a) (eval-def a header gguf)) (cdr expr))))
      (else (die "model definition: unknown form ~a" (car expr)))))
   (else (die "model definition: cannot evaluate ~a" expr))))

(define (cfg-json-value cfg path default)
  (if cfg
      (let ((v (assoc-ref cfg path)))
        (if v v default))
      default))

;;; --- config.json helpers ----------------------------------------------------

(define (text-config cfg)
  (and cfg (or (assoc-ref cfg "text_config") cfg)))

(define (text-value cfg key default)
  (let* ((tc (text-config cfg))
         (a (or (and tc (assoc key tc))
                (and cfg (assoc key cfg)))))
    (if a (cdr a) default)))

(define (text-bool cfg key default)
  (let* ((tc (text-config cfg))
         (a (or (and tc (assoc key tc))
                (and cfg (assoc key cfg)))))
    (if a (and (cdr a) #t) default)))

(define (rope-param cfg key default)
  (let* ((tc (text-config cfg))
         (rp (and tc (assoc-ref tc "rope_parameters"))))
    (if (and rp (assoc key rp))
        (cdr (assoc key rp))
        (text-value cfg key default))))

;;; --- resolution -------------------------------------------------------------

(define (qwen35-arch? arch)
  (or (string=? arch "qwen3_5") (string=? arch "qwen3_5_text")
      (string=? arch "qwen35")))

(define (header-has-prefix? header prefix)
  (any (lambda (e) (string-prefix? prefix (car e))) header))

(define (linear-layer-tensor? header prefix i)
  (tensor-present? header
                   (format #f "~alayers.~a.linear_attn.A_log" prefix i)))

(define (qwen35-layer-types cfg header prefix n)
  (let ((lt (text-value cfg "layer_types" #f)))
    (if lt
        (begin
          (unless (and (list? lt) (= (length lt) n))
            (die "config layer_types has ~a entries, expected ~a"
                 (if (list? lt) (length lt) lt) n))
          (list->vector
           (map (lambda (s)
                  (cond ((string=? s "linear_attention") 'linear)
                        ((string=? s "full_attention") 'full)
                        (else (die "unknown layer_types entry: ~a" s))))
                lt)))
        (list->vector
         (map (lambda (i)
                (if (linear-layer-tensor? header prefix i) 'linear 'full))
              (iota n))))))

(define* (load-mcfg path #:key (gguf-path #f) (def-path #f))
  "Describe the model at PATH (a safetensors file or a model directory).

GGUF-PATH is the metadata source; when absent, a sibling `*.gguf' is used,
then a sibling config.json.  DEF-PATH optionally supplies a model definition
whose :config overrides the structural fields.
Args:
  path: a safetensors file or a directory holding one.
  gguf-path: the GGUF metadata source, or #f.
  def-path: an optional model definition file.
Returns: an <mcfg> record checked against the tensor shapes.
PyTorch: none"
  (let* ((st (safetensors-in-dir path))
         (safetensors (if st st path))
         (dir (path-dirname safetensors)))
    (unless (file-exists? safetensors)
      (die "no safetensors file in ~a" path))
    (let* ((header (read-safetensors-header safetensors))
           (gguf-file (and (not gguf-path)
                           (find-sibling-gguf
                            (if (file-is-directory? path) path dir))))
           (gguf (cond (gguf-path (read-gguf-metadata gguf-path))
                       ((and gguf-file (file-exists? gguf-file))
                        (read-gguf-metadata gguf-file))
                       (else #f)))
           (cfg-file (string-append dir "/config.json"))
           (cfg (and (file-exists? cfg-file)
                     (json-parse-string (read-text-file cfg-file))))
           (arch (cond ((and gguf (gguf-ref gguf "general.architecture" #f)))
                       ((and cfg (assoc-ref cfg "model_type")))
                       (else "qwen2")))
           (has-text-config (and cfg (assoc "text_config" cfg) #t))
           (prefix (if (header-has-prefix? header "model.language_model.")
                       "model.language_model."
                       "model."))
           (kind (if (or (qwen35-arch? arch) has-text-config
                         (header-has-prefix? header "model.language_model."))
                     'qwen3_5
                     'qwen2))
           (def (and def-path (def-config def-path header gguf)))
           (emb (or (tensor-shape header (string-append prefix "embed_tokens.weight"))
                    (die "~a: no ~aembed_tokens.weight" safetensors prefix)))
           (vocab (car emb))
           (hidden (cadr emb))
           (layers (count-layers header prefix))
           (gate (or (tensor-shape header
                                   (string-append prefix
                                                  "layers.0.mlp.gate_proj.weight"))
                     (die "~a: no gate_proj weight (Qwen2/Llama or Qwen3.5 layout \
expected)" safetensors)))
           (ff (car gate))
           (qh0 (or (and gguf (gguf-ref gguf
                                        (string-append arch ".attention.head_count")
                                        #f))
                    (text-value cfg "num_attention_heads" #f)
                    (and def (assoc-ref def 'heads-q))
                    (die "cannot determine the query head count: no GGUF \
metadata and no config.json beside ~a" safetensors)))
           (kvh0 (or (and gguf (first-scalar
                                (gguf-ref gguf
                                          (string-append
                                           arch ".attention.head_count_kv")
                                          #f)))
                     (text-value cfg "num_key_value_heads" #f)
                     (and def (assoc-ref def 'heads-kv))
                     (die "cannot determine the key/value head count")))
           (hd0 (or (and gguf (gguf-ref gguf
                                        (string-append arch ".attention.key_length")
                                        #f))
                    (text-value cfg "head_dim" #f)
                    (and (zero? (modulo hidden qh0)) (quotient hidden qh0))
                    (die "cannot determine the head dimension")))
           (eps (or (and gguf (gguf-ref gguf
                                        (string-append
                                         arch ".attention.layer_norm_rms_epsilon")
                                        #f))
                    (text-value cfg "rms_norm_eps" #f)
                    (and (eq? kind 'qwen2) 1e-6)
                    (die "cannot determine the RMS epsilon (no GGUF/config.json)")))
           (theta (or (and gguf (gguf-ref gguf
                                          (string-append arch ".rope.freq_base")
                                          #f))
                      (if (eq? kind 'qwen3_5)
                          (or (rope-param cfg "rope_theta" #f) 1e6)
                          (or (text-value cfg "rope_theta" #f) 1e6))
                      (die "cannot determine the RoPE base (no GGUF/config.json)")))
           (attn-gate? (and (eq? kind 'qwen3_5)
                            (text-bool cfg "attn_output_gate" #f)))
           (rot-dims
            (if (eq? kind 'qwen3_5)
                (let* ((prf (rope-param cfg "partial_rotary_factor" #f))
                       (rd (and prf (inexact->exact (round (* hd0 prf))))))
                  (or rd hd0))
                hd0))
           (linear-conv-kernel
            (if (eq? kind 'qwen3_5)
                (text-value cfg "linear_conv_kernel_dim" 4) 0))
           (linear-key-heads
            (if (eq? kind 'qwen3_5)
                (text-value cfg "linear_num_key_heads" qh0) 0))
           (linear-value-heads
            (if (eq? kind 'qwen3_5)
                (text-value cfg "linear_num_value_heads" kvh0) 0))
           (linear-key-dim
            (if (eq? kind 'qwen3_5)
                (text-value cfg "linear_key_head_dim" hd0) 0))
           (linear-value-dim
            (if (eq? kind 'qwen3_5)
                (text-value cfg "linear_value_head_dim" hd0) 0))
           (layer-types
            (if (eq? kind 'qwen3_5)
                (qwen35-layer-types cfg header prefix layers)
                (make-vector layers 'qwen2)))
           (def-hidden (and def (assoc-ref def 'width)))
           (def-ff (and def (assoc-ref def 'feed-forward-length)))
           (def-vocab (and def (assoc-ref def 'vocab)))
           (def-layers (and def (assoc-ref def 'block-count)))
           (def-qh (and def (assoc-ref def 'heads-q)))
           (def-kvh (and def (assoc-ref def 'heads-kv)))
           (def-hd (and def (assoc-ref def 'head-dim)))
           (c (make-mcfg arch kind prefix layer-types rot-dims attn-gate?
                         linear-conv-kernel linear-key-heads linear-value-heads
                         linear-key-dim linear-value-dim
                         (or def-hidden hidden) (or def-ff ff)
                         (or def-layers layers)
                         (or def-qh qh0) (or def-kvh kvh0) (or def-hd hd0)
                         (or def-vocab vocab) eps theta
                         path dir safetensors header gguf cfg)))
      (when (and (eq? kind 'qwen2)
                 (tensor-present?
                  header (string-append prefix "layers.0.self_attn.q_norm.weight")))
        (die "~a looks like a Qwen3-style block (q_norm/k_norm); only the \
Qwen2/Llama block is supported for that layout" safetensors))
      (when (tensor-present? header (string-append prefix "lm_head.weight"))
        (die "~a has a separate lm_head; only tied-embedding models are \
supported" safetensors))
      (unless (zero? (modulo (mcfg-qh c) (mcfg-kvh c)))
        (die "query heads (~a) are not a multiple of key/value heads (~a)"
             (mcfg-qh c) (mcfg-kvh c)))
      (case kind
        ((qwen2)
         (let ((qdim (car (or (tensor-shape
                               header (string-append
                                       prefix "layers.0.self_attn.q_proj.weight"))
                              (die "~a: no q_proj weight" safetensors))))
               (kdim (car (or (tensor-shape
                               header (string-append
                                       prefix "layers.0.self_attn.k_proj.weight"))
                              (die "~a: no k_proj weight" safetensors)))))
           (unless (= (mcfg-q-width c) qdim)
             (die "q_proj width ~a does not equal ~a heads x ~a (from GGUF/config)"
                  qdim (mcfg-qh c) (mcfg-hd c)))
           (unless (= (mcfg-kv-width c) kdim)
             (die "k_proj width ~a does not equal ~a heads x ~a"
                  kdim (mcfg-kvh c) (mcfg-hd c)))))
        ((qwen3_5)
         (let* ((key-dim (* (mcfg-linear-key-heads c)
                            (mcfg-linear-key-dim c)))
                (val-dim (* (mcfg-linear-value-heads c)
                            (mcfg-linear-value-dim c)))
                (qkv-dim (+ (* 2 key-dim) val-dim))
                (qexp (* (mcfg-q-width c) (if attn-gate? 2 1)))
                (seen-full #f))
           (let loop ((i 0))
             (when (< i layers)
               (let* ((p (format #f "~alayers.~a." prefix i))
                      (lt (vector-ref layer-types i)))
                 (if (eq? lt 'linear)
                     (let ((qkv (tensor-shape header
                                              (string-append
                                               p "linear_attn.in_proj_qkv.weight")))
                           (z (tensor-shape header
                                            (string-append
                                             p "linear_attn.in_proj_z.weight")))
                           (b (tensor-shape header
                                            (string-append
                                             p "linear_attn.in_proj_b.weight")))
                           (a (tensor-shape header
                                            (string-append
                                             p "linear_attn.in_proj_a.weight")))
                           (cv (tensor-shape header
                                             (string-append
                                              p "linear_attn.conv1d.weight")))
                           (op (tensor-shape header
                                             (string-append
                                              p "linear_attn.out_proj.weight"))))
                       (unless (and qkv z b a cv op)
                         (die "~a: incomplete linear_attention layer ~a" safetensors i))
                       (unless (and (= (car qkv) qkv-dim)
                                    (= (car z) val-dim)
                                    (= (car b) (mcfg-linear-value-heads c))
                                    (= (car a) (mcfg-linear-value-heads c))
                                    (= (cadr op) val-dim)
                                    (= (cadr cv) 1)
                                    (= (caddr cv) linear-conv-kernel))
                         (die "~a: layer ~a GDN tensor shapes disagree with config"
                              safetensors i)))
                     (begin
                       (set! seen-full #t)
                       (let ((qp (tensor-shape
                                  header (string-append p "self_attn.q_proj.weight")))
                             (kp (tensor-shape
                                  header (string-append p "self_attn.k_proj.weight")))
                             (vp (tensor-shape
                                  header (string-append p "self_attn.v_proj.weight")))
                             (op (tensor-shape
                                  header (string-append p "self_attn.o_proj.weight"))))
                         (unless (and qp kp vp op)
                           (die "~a: incomplete full_attention layer ~a" safetensors i))
                         (unless (and (= (car qp) qexp)
                                      (= (car kp) (mcfg-kv-width c))
                                      (= (car vp) (mcfg-kv-width c))
                                      (= (cadr op) (mcfg-q-width c)))
                           (die "~a: layer ~a attention tensor shapes disagree with config"
                                safetensors i))))))
               (loop (+ i 1))))
           (unless seen-full
             (die "~a: qwen3_5 config has no full_attention layer" safetensors))))
        (else (die "unsupported model kind ~a" kind)))
      c)))

(define (mcfg-storage-dtype c)
  "The dtype C's checkpoint stores its weights in, as 'bf16 or 'f32.

The safetensors header names it per tensor; a merged export defaults to the
same dtype, so the written file matches the source model's size and the
weights are rounded once, not stored as a widened copy.
PyTorch: none"
  (let* ((header (mcfg-header c))
         (entry (or (assoc (string-append (mcfg-prefix c) "embed_tokens.weight")
                           header)
                    (car header))))
    (if (and entry (string=? "BF16" (cadr entry))) 'bf16 'f32)))

(define (first-scalar v)
  (cond ((number? v) v)
        ((and (list? v) (pair? v) (number? (car v))) (car v))
        (else #f)))

(define (count-layers header prefix)
  (let* ((base (string-append prefix "layers."))
         (blen (string-length base))
         (nums (filter-map
                (lambda (e)
                  (let ((n (car e)))
                    (and (string-prefix? base n)
                         (let* ((rest (substring n blen (string-length n)))
                                (dot (string-index rest #\.)))
                           (and dot (string->number (substring rest 0 dot)))))))
                header)))
    (unless (pair? nums)
      (die "the safetensors header has no ~alayers.* tensors" prefix))
    (+ 1 (apply max nums))))

;;; --- base tensor layout -----------------------------------------------------

(define (layer-base-names c i)
  "Return the base tensor names of decoder layer I, in forward order.

Qwen2/Llama layers hold the input norm, the query/key/value projections with
their biases and the output projection, then the post-attention norm and the
three MLP weights (twelve entries).  A Qwen3.5 layer depends on its type: the
GDN layer holds the input norm, the four GDN projections, the convolution,
A_log, dt_bias, the GDN norm and out_proj, the post-attention norm and the
three MLP weights (fourteen entries); the full-attention layer holds the input
norm, q/k/v projections, q/k norms and o_proj, the post-attention norm and the
three MLP weights (eleven entries).
Args:
  c: a model configuration.
  i: the zero-based layer index.
Returns: a list of tensor names.
PyTorch: none"
  (let ((p (format #f "~alayers.~a." (mcfg-prefix c) i)))
    (if (eq? (mcfg-kind c) 'qwen3_5)
        (case (vector-ref (mcfg-layer-types c) i)
          ((linear)
           (list (string-append p "input_layernorm.weight")
                 (string-append p "linear_attn.in_proj_qkv.weight")
                 (string-append p "linear_attn.in_proj_z.weight")
                 (string-append p "linear_attn.in_proj_b.weight")
                 (string-append p "linear_attn.in_proj_a.weight")
                 (string-append p "linear_attn.conv1d.weight")
                 (string-append p "linear_attn.A_log")
                 (string-append p "linear_attn.dt_bias")
                 (string-append p "linear_attn.norm.weight")
                 (string-append p "linear_attn.out_proj.weight")
                 (string-append p "post_attention_layernorm.weight")
                 (string-append p "mlp.gate_proj.weight")
                 (string-append p "mlp.up_proj.weight")
                 (string-append p "mlp.down_proj.weight")))
          ((full)
           (list (string-append p "input_layernorm.weight")
                 (string-append p "self_attn.q_proj.weight")
                 (string-append p "self_attn.k_proj.weight")
                 (string-append p "self_attn.v_proj.weight")
                 (string-append p "self_attn.q_norm.weight")
                 (string-append p "self_attn.k_norm.weight")
                 (string-append p "self_attn.o_proj.weight")
                 (string-append p "post_attention_layernorm.weight")
                 (string-append p "mlp.gate_proj.weight")
                 (string-append p "mlp.up_proj.weight")
                 (string-append p "mlp.down_proj.weight")))
          (else (die "unknown layer type" (mcfg-layer-types c) i)))
        (list (string-append p "input_layernorm.weight")
              (string-append p "self_attn.q_proj.weight")
              (string-append p "self_attn.q_proj.bias")
              (string-append p "self_attn.k_proj.weight")
              (string-append p "self_attn.k_proj.bias")
              (string-append p "self_attn.v_proj.weight")
              (string-append p "self_attn.v_proj.bias")
              (string-append p "self_attn.o_proj.weight")
              (string-append p "post_attention_layernorm.weight")
              (string-append p "mlp.gate_proj.weight")
              (string-append p "mlp.up_proj.weight")
              (string-append p "mlp.down_proj.weight")))))

(define (base-names c)
  "Return every frozen weight name of configuration C, in load order.

The order is the token embedding, the layers in order, then the final norm.
Args:
  c: a model configuration.
Returns: a list of tensor names.
PyTorch: none"
  (append (list (string-append (mcfg-prefix c) "embed_tokens.weight"))
          (append-map (lambda (i) (layer-base-names c i))
                      (iota (mcfg-layers c)))
          (list (string-append (mcfg-prefix c) "norm.weight"))))

(define (weight-zero shape)
  "Return a float32 zero tensor of SHAPE.

It stands in for a projection bias the checkpoint does not have.
Args:
  shape: the tensor shape list.
Returns: a zero ctensor.
PyTorch: none"
  (make-ctensor 'float32 shape (make-list (shape-numel shape) 0)))

(define (base-weight-name c)
  "Return a procedure mapping a traced input name to the base entry it holds.

A device graph of the training side takes the base list as its first traced
argument, so the tracer names the k-th entry `arg0.k`. The procedure returns
that entry's weight name when the store holds it, and #f for a stand-in (a
projection bias the checkpoint does not have), which is then uploaded normally.
Args:
  c: a model configuration.
Returns: a procedure from an input name to a weight name or #f.
PyTorch: none"
  (let ((names (list->vector (base-names c)))
        (header (mcfg-header c)))
    (lambda (input)
      (and (string-prefix? "arg0." input)
           (let ((k (string->number (substring input 5))))
             (and k (exact? k) (>= k 0) (< k (vector-length names))
                  (let ((name (vector-ref names k)))
                    (and (tensor-present? header name) name))))))))

(define (open-base c)
  "Load the frozen weights in base-names order as float32 ctensors.

The ctensors view a weight store's host bytes, so the caller keeps the store
alive. A projection bias the checkpoint does not have (Llama-style) is zero. A
device executor given the store binds the same resident copy into every graph
instead of each graph uploading its own (see `base-weight-name`).
Args:
  c: a model configuration.
Returns: two values, the weight store and the list of float32 ctensors.
PyTorch: none"
  (let ((store (load-model (mcfg-safetensors c) #:convert-to-f32? #t)))
    (values store
            (map (lambda (name)
                   (if (tensor-present? (mcfg-header c) name)
                       (weight-tensor store name)
                       (cond ((ends-with? name "q_proj.bias")
                              (weight-zero (list (mcfg-q-width c))))
                             ((or (ends-with? name "k_proj.bias")
                                  (ends-with? name "v_proj.bias"))
                              (weight-zero (list (mcfg-kv-width c))))
                             (else
                              (die "~a: missing required tensor ~a"
                                   (mcfg-safetensors c) name)))))
                 (base-names c)))))
