;;; SonicBoom command line — `boom quant'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Quantize float32 safetensors to a GGUF file with SonicBoom's own
;;; quantizers and writer.  The template GGUF supplies the metadata and the
;;; tensor names, so the result describes the same model as the file the
;;; tokenizer and runtime already understand.

(define-module (sonicboom cli quant)
  #:use-module (srfi srfi-1)
  #:use-module (ice-9 format)
  #:use-module (system foreign)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom ffi)
  #:export (run help))

(define %types '("q8_0" "q4_0" "q4_k_m" "q5_k_m"))

(define (help)
  "Print the quant usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom quant --in PATH --template FILE.gguf --type TYPE --out FILE.gguf

Quantize a float32 safetensors model into a GGUF file.  `--in' is either a
merged model directory (model.safetensors or merged.safetensors) or a
safetensors file directly; the template supplies the GGUF metadata and tensor
names, and must describe the same architecture.

A directory written by `boom prune' also carries vocab_remap.json; when that
file sits beside the safetensors, the template's tokenizer tables and the
tokenizer's vocabulary size are renumbered to the pruned vocabulary before
the weights are quantized.

Options:
  --in PATH        safetensors file or merged model directory (required)
  --template FILE  base GGUF whose metadata and naming the output follows
                   (required)
  --type TYPE      q8_0, q4_0, q4_k_m or q5_k_m (required)
  --out FILE       output GGUF file (required)
  -h, --help       show this help

The output is deterministic: the same inputs produce the same bytes.
")
  (newline))

(define %spec
  '(("in" #t) ("template" #t) ("type" #t) ("out" #t)))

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
      (let* ((in-path (safetensors-in
                       (require-option opts "in" "safetensors or directory")))
             (template (require-option opts "template" "template GGUF"))
             (type (require-option opts "type" "quantization type"))
             (out (require-option opts "out" "output GGUF file")))
        (unless (file-exists? in-path)
          (die "no such file: ~a" in-path))
        (unless (file-exists? template)
          (die "no such file: ~a" template))
        (unless (member type %types)
          (die "--type must be one of ~a" (string-join %types ", ")))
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
                  (/ (vector-ref (stat out) 7) (expt 2.0 20))))))))
