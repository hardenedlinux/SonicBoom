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
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom trace tensor)
  #:export (read-safetensors-header find-sibling-gguf
            safetensors-in-dir resolve-tokenizer engine-gguf
            load-mcfg mcfg? mcfg-arch mcfg-hidden mcfg-ff mcfg-layers
            mcfg-qh mcfg-kvh mcfg-hd mcfg-vocab mcfg-eps mcfg-theta
            mcfg-q-width mcfg-kv-width mcfg-model-path mcfg-model-dir
            mcfg-safetensors mcfg-header mcfg-meta mcfg-storage-dtype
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
  (make-mcfg arch hidden ff layers qh kvh hd vocab eps theta
             model-path model-dir safetensors header meta cfg-json)
  mcfg?
  (arch mcfg-arch)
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
          (else #f))))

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

;;; --- resolution -------------------------------------------------------------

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
           (def (and def-path (def-config def-path header gguf)))
           (emb (or (tensor-shape header "model.embed_tokens.weight")
                    (die "~a: no model.embed_tokens.weight" safetensors)))
           (vocab (car emb))
           (hidden (cadr emb))
           (layers (count-layers header))
           (gate (or (tensor-shape header "model.layers.0.mlp.gate_proj.weight")
                     (die "~a: no gate_proj weight (Qwen2/Llama layout expected)"
                          safetensors)))
           (ff (car gate))
           (qdim (car (or (tensor-shape header
                                        "model.layers.0.self_attn.q_proj.weight")
                          (die "~a: no q_proj weight" safetensors))))
           (kdim (car (or (tensor-shape header
                                        "model.layers.0.self_attn.k_proj.weight")
                          (die "~a: no k_proj weight" safetensors))))
           (qh0 (or (and gguf (gguf-ref gguf
                                        (string-append arch ".attention.head_count")
                                        #f))
                    (cfg-json-value cfg "num_attention_heads" #f)
                    (and def (assoc-ref def 'heads-q))
                    (die "cannot determine the query head count: no GGUF \
metadata and no config.json beside ~a" safetensors)))
           (kvh0 (or (and gguf (first-scalar
                                (gguf-ref gguf
                                          (string-append
                                           arch ".attention.head_count_kv")
                                          #f)))
                     (cfg-json-value cfg "num_key_value_heads" #f)
                     (and def (assoc-ref def 'heads-kv))
                     (die "cannot determine the key/value head count")))
           (hd0 (or (and gguf (gguf-ref gguf
                                        (string-append arch ".attention.key_length")
                                        #f))
                    (cfg-json-value cfg "head_dim" #f)
                    (and (zero? (modulo hidden qh0)) (quotient hidden qh0))
                    (die "cannot determine the head dimension")))
           (eps (or (and gguf (gguf-ref gguf
                                        (string-append
                                         arch ".attention.layer_norm_rms_epsilon")
                                        #f))
                    (cfg-json-value cfg "rms_norm_eps" #f)
                    (and (string=? arch "qwen2") 1e-6)
                    (die "cannot determine the RMS epsilon (no GGUF/config.json)")))
           (theta (or (and gguf (gguf-ref gguf
                                          (string-append arch ".rope.freq_base")
                                          #f))
                      (cfg-json-value cfg "rope_theta" #f)
                      (and (string=? arch "qwen2") 1e6)
                      (die "cannot determine the RoPE base (no GGUF/config.json)")))
           (def-hidden (and def (assoc-ref def 'width)))
           (def-ff (and def (assoc-ref def 'feed-forward-length)))
           (def-vocab (and def (assoc-ref def 'vocab)))
           (def-layers (and def (assoc-ref def 'block-count)))
           (def-qh (and def (assoc-ref def 'heads-q)))
           (def-kvh (and def (assoc-ref def 'heads-kv)))
           (def-hd (and def (assoc-ref def 'head-dim)))
           (c (make-mcfg arch
                         (or def-hidden hidden) (or def-ff ff)
                         (or def-layers layers)
                         (or def-qh qh0) (or def-kvh kvh0) (or def-hd hd0)
                         (or def-vocab vocab) eps theta
                         path dir safetensors header gguf cfg)))
      (when (tensor-present? header "model.layers.0.self_attn.q_norm.weight")
        (die "~a looks like a Qwen3-style block (q_norm/k_norm); only the \
Qwen2/Llama block is supported" safetensors))
      (when (tensor-present? header "lm_head.weight")
        (die "~a has a separate lm_head; only tied-embedding models are \
supported" safetensors))
      (unless (= (mcfg-q-width c) qdim)
        (die "q_proj width ~a does not equal ~a heads x ~a (from GGUF/config)"
             qdim (mcfg-qh c) (mcfg-hd c)))
      (unless (= (mcfg-kv-width c) kdim)
        (die "k_proj width ~a does not equal ~a heads x ~a"
             kdim (mcfg-kvh c) (mcfg-hd c)))
      (unless (zero? (modulo (mcfg-qh c) (mcfg-kvh c)))
        (die "query heads (~a) are not a multiple of key/value heads (~a)"
             (mcfg-qh c) (mcfg-kvh c)))
      c)))

(define (mcfg-storage-dtype c)
  "The dtype C's checkpoint stores its weights in, as 'bf16 or 'f32.

The safetensors header names it per tensor; a merged export defaults to the
same dtype, so the written file matches the source model's size and the
weights are rounded once, not stored as a widened copy.
PyTorch: none"
  (let ((header (mcfg-header c)))
    (if (and (pair? header)
             (string=? "BF16" (cadr (car header))))
        'bf16
        'f32)))

(define (first-scalar v)
  (cond ((number? v) v)
        ((and (list? v) (pair? v) (number? (car v))) (car v))
        (else #f)))

(define (count-layers header)
  (let ((nums (filter-map
               (lambda (e)
                 (let ((n (car e)))
                   (and (string-prefix? "model.layers." n)
                        (let* ((rest (substring n 13 (string-length n)))
                               (dot (string-index rest #\.)))
                          (and dot (string->number (substring rest 0 dot)))))))
               header)))
    (unless (pair? nums)
      (die "the safetensors header has no model.layers.* tensors"))
    (+ 1 (apply max nums))))

;;; --- base tensor layout -----------------------------------------------------

(define (layer-base-names i)
  "Return the base tensor names of decoder layer I, in forward order.

The order is the input norm, the query, key, value and output projections with
their biases, then the post-attention norm and the three MLP weights.
Args:
  i: the zero-based layer index.
Returns: a list of twelve tensor names.
PyTorch: none"
  (let ((p (format #f "model.layers.~a." i)))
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
          (string-append p "mlp.down_proj.weight"))))

(define (base-names c)
  "Return every frozen weight name of configuration C, in load order.

The order is the token embedding, the layers in order, then the final norm.
Args:
  c: a model configuration.
Returns: a list of tensor names.
PyTorch: none"
  (append (list "model.embed_tokens.weight")
          (append-map layer-base-names (iota (mcfg-layers c)))
          (list "model.norm.weight")))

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
