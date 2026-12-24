;;; SonicBoom command line — `boom quant'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Quantize float32 safetensors to a GGUF file with SonicBoom's own
;;; quantizers and writer.  With `--template' the template GGUF supplies the
;;; metadata and the tensor names.  Without it, `--in' is a merged XLM-R
;;; multi-head classifier directory and the exporter writes a self-describing
;;; quantized classifier directory.

(define-module (sonicboom cli quant)
  #:use-module (srfi srfi-1)
  #:use-module (ice-9 format)
  #:use-module (system foreign)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom ffi)
  #:export (run help))

(define %types '("q8_0" "q4_0" "q4_k_m" "q5_k_m"))
(define %classifier-types '("q4_k_m" "q5_k_m"))

(define (help)
  "Print the quant usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom quant --in PATH --template FILE.gguf --type TYPE --out FILE.gguf
       boom quant --in DIR --type q4_k_m|q5_k_m --out DIR [--no-quant-embed]

Quantize a float32 safetensors model into a GGUF file.  With `--template',
`--in' is either a merged model directory (model.safetensors or
merged.safetensors) or a safetensors file directly; the template supplies the
GGUF metadata and tensor names, and must describe the same architecture.

A directory written by `boom prune' also carries vocab_remap.json; when that
file sits beside the safetensors, the template's tokenizer tables and the
tokenizer's vocabulary size are renumbered to the pruned vocabulary before
the weights are quantized.

Without `--template', `--in' is a merged XLM-R multi-head classifier directory
(config.json, labels.scm, model.safetensors).  `--out' is then an output
directory that receives model.gguf and the companion files.  Only q4_k_m and
q5_k_m are accepted: encoder linear weights are quantized (Q4_K/Q6_K or Q5_K)
while classifier heads, LayerNorm, pooler, position/token-type embeddings and
all biases stay F32.  The word embedding table is quantized unless
`--no-quant-embed' is given.

Options:
  --in PATH        safetensors file, merged model directory, or (without
                   --template) merged classifier directory (required)
  --template FILE  base GGUF whose metadata and naming the output follows
                   (required for LLM export; omitted for classifier export)
  --type TYPE      q8_0, q4_0, q4_k_m or q5_k_m (required; classifier export
                   accepts q4_k_m or q5_k_m only)
  --out PATH       output GGUF file, or output directory for classifier export
                   (required)
  --no-quant-embed keep the classifier word embedding table F32 (classifier
                   export only)
  -h, --help       show this help

The output is deterministic: the same inputs produce the same bytes.
")
  (newline))

(define %spec
  '(("in" #t) ("template" #t) ("type" #t) ("out" #t) ("no-quant-embed" #f)))

(define (safetensors-in path)
  (if (file-is-directory? path)
      (let ((model (string-append path "/model.safetensors"))
            (merged (string-append path "/merged.safetensors")))
        (cond ((file-exists? model) model)
              ((file-exists? merged) merged)
              (else (die "~a has no model.safetensors or merged.safetensors"
                         path))))
      path))

;; `boom prune' leaves vocab_remap.json in the pruned directory; pairing it
;; with the safetensors beside it keeps the template usable for a vocabulary
;; that no longer matches it.
(define (remap-json in-path)
  (let ((candidate (string-append (parent-dir in-path) "/vocab_remap.json")))
    (and (file-exists? candidate) candidate)))

(define (run-llm quant-in template type out)
  (let ((in-path (safetensors-in quant-in)))
    (unless (file-exists? in-path)
      (die "no such file: ~a" in-path))
    (unless (file-exists? template)
      (die "no such file: ~a" template))
    (ensure-dir! (parent-dir out))
    (let* ((err (make-slot))
           (remap (remap-json in-path))
           (st (if remap
                   ((proc 'boom_gguf_quantize_remap)
                    (string->pointer in-path)
                    (string->pointer template)
                    (string->pointer type)
                    (string->pointer out)
                    (string->pointer remap)
                    (slot-ptr err))
                   ((proc 'boom_gguf_quantize)
                    (string->pointer in-path)
                    (string->pointer template)
                    (string->pointer type)
                    (string->pointer out)
                    (slot-ptr err)))))
      (unless (sb-status-ok? st)
        (die "quantization failed: ~a" (capture-error err)))
      (format #t "wrote ~a (~a, ~,1f MiB)~%" out type
              (/ (vector-ref (stat out) 7) (expt 2.0 20))))))

(define (run-classifier in-dir type out-dir no-quant-embed?)
  (unless (file-is-directory? in-dir)
    (die "classifier export needs a merged classifier directory for --in: ~a"
         in-dir))
  (unless (member type %classifier-types)
    (die "classifier export --type must be one of ~a (got ~a)"
         (string-join %classifier-types ", ") type))
  (ensure-dir! out-dir)
  (let* ((err (make-slot))
         (st ((proc 'boom_gguf_quantize_classifier)
              (string->pointer in-dir)
              (string->pointer type)
              (if no-quant-embed? 0 1)
              (string->pointer out-dir)
              (slot-ptr err))))
    (unless (sb-status-ok? st)
      (die "quantization failed: ~a" (capture-error err)))
    (let ((gguf (string-append out-dir "/model.gguf")))
      (format #t "wrote ~a (~a, ~,1f MiB)~%" gguf type
              (/ (vector-ref (stat gguf) 7) (expt 2.0 20))))))

(define (run argv)
  "Run the quant subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "quant")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((in-path (require-option opts "in"
                                      "safetensors file or model directory"))
             (template (opt-value opts "template"))
             (type (require-option opts "type" "quantization type"))
             (out (require-option opts "out" "output file or directory"))
             (no-quant-embed? (and (opt-value opts "no-quant-embed") #t)))
        (unless (member type %types)
          (die "--type must be one of ~a" (string-join %types ", ")))
        (if template
            (begin
              (when no-quant-embed?
                (die "--no-quant-embed is only valid for classifier export without --template"))
              (run-llm in-path template type out))
            (run-classifier in-path type out no-quant-embed?))))))
