;;; SonicBoom — Guile binding: generic multi-head XLM-R classification
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Inference over a self-contained classifier model directory produced by
;;; `boom train --task classify' (or its offline merge).  The model directory
;;; holds the XLM-R encoder (model.safetensors + config.json), tokenizer.json,
;;; labels.scm and one classifier.<head>.weight/.bias pair per head.  This
;;; module reaches only the C ABI (boom_classify_*) — no head or label name is
;;; baked in.

(define-module (sonicboom classify)
  #:use-module (ice-9 format)
  #:use-module (ice-9 optargs)
  #:use-module (rnrs bytevectors)
  #:use-module (system foreign)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom error)
  #:export (classify-free-vram classify-free-vram-or-false
            classify-cuda-available?
            classify-model-load classify-model-free
            classify-run))

;; Query the free CUDA device memory in bytes before loading a model. Raises
;; &sonicboom-error when the build has no CUDA or no usable device.
(define (classify-free-vram)
  "Return the free CUDA device memory in bytes.

Raises a &sonicboom-error when the library was built without CUDA or no CUDA
device is usable.
Args:
  none.
Returns: an exact integer byte count.
PyTorch: none"
  (let ((out (make-bytevector 8 0))
        (err (make-slot)))
    (let ((st ((proc 'boom_classify_free_vram) (bytevector->pointer out)
               (slot-ptr err))))
      (sb-check! st err "boom classify free-vram")
      (bytevector-s64-native-ref out 0))))

(define (classify-free-vram-or-false)
  "Return the free CUDA device memory in bytes, or #f when unavailable.

This is the probe used to pick the default device: a CUDA-enabled build with a
usable device answers an integer, a CPU-only build or a machine without a GPU
answers #f without raising.

Args:
  none.
Returns: an exact integer byte count or #f.
PyTorch: none"
  (catch #t
    (lambda () (classify-free-vram))
    (lambda args #f)))

(define (classify-cuda-available?)
  "Whether the loaded library can create a CUDA context on this machine.

Args:
  none.
Returns: #t when classify-free-vram succeeds, #f otherwise.
PyTorch: none"
  (and (classify-free-vram-or-false) #t))

;; Load a classifier model directory; returns an opaque handle pointer.
(define* (classify-model-load dir #:key (labels #f) (cuda #f))
  "Load a multi-head XLM-R classifier model directory.

The handle must be released with classify-model-free. `labels' overrides
DIR/labels.scm when given; `cuda' selects the CUDA encoder backend.
Args:
  dir: model directory path.
  labels: optional labels.scm path override.
  cuda: whether to use the CUDA backend.
Returns: an opaque model handle.
PyTorch: none"
  (let ((slot (make-slot))
        (err (make-slot)))
    (let ((st ((proc 'boom_classify_model_load)
               (string->pointer dir)
               (if labels (string->pointer labels) %null-pointer)
               (if cuda 1 0)
               (slot-ptr slot) (slot-ptr err))))
      (sb-check! st err "boom classify model load")
      (slot-ref slot))))

(define (classify-model-free model)
  "Release a classifier model handle and its device resources.

Null-safe; returns unspecified.
Args:
  model: a handle from classify-model-load.
Returns: unspecified.
PyTorch: none"
  (unless (null-pointer? model)
    ((proc 'boom_classify_model_free) model)))

;; boom_classify_options as a native-layout bytevector (x86-64; see capi.h):
;; struct_size, batch_size, top_k, max_tokens, reserved.
(define (make-options-bv batch top-k max-tokens)
  (let ((bv (make-bytevector 40 0)))
    (bytevector-u64-native-set! bv 0 40)
    (bytevector-s64-native-set! bv 8 batch)
    (bytevector-s64-native-set! bv 16 top-k)
    (bytevector-s64-native-set! bv 24 max-tokens)
    (bytevector-s64-native-set! bv 32 0)
    bv))

(define* (classify-run model input output #:key (embed #f) (batch 32)
                       (top-k 1) (max-tokens 0))
  "Classify JSONL records and write S-expression lines (and optional embed).

Each input line has string fields id and text and an optional context; extra
fields are ignored. Output lines preserve input order and are written in the
`(item \"id\" (model NAME SCHEMA \"BUILD\") (head LABEL P 0.91) ...)' form,
with up to top-k - 1 `(alt LABEL P)' entries per head when top-k > 1. When
EMBED is a path, the pooled embeddings are written as raw little-endian
float32 in input order (hidden_size values per record, 1024 for bge-m3).

Args:
  model: a handle from classify-model-load.
  input: input JSONL path.
  output: S-expression output path.
  embed: optional float32 embedding output path.
  batch: records per encoder batch.
  top-k: total labels reported per head (1 means top label only).
  max-tokens: truncation length; 0 uses labels.scm max-tokens.
Returns: an alist with items, seconds, peak-device-bytes and cuda.
PyTorch: none"
  (let* ((opts (make-options-bv batch top-k max-tokens))
         (stats (make-bytevector 40 0))
         (err (make-slot)))
    (bytevector-u64-native-set! stats 0 40)
    (let ((st ((proc 'boom_classify_run)
               model
               (string->pointer input)
               (string->pointer output)
               (if embed (string->pointer embed) %null-pointer)
               (bytevector->pointer opts)
               (bytevector->pointer stats)
               (slot-ptr err))))
      (sb-check! st err "boom classify run")
      (list (cons 'items (bytevector-s64-native-ref stats 8))
            (cons 'seconds (bytevector-ieee-double-native-ref stats 24))
            (cons 'peak-device-bytes (bytevector-u64-native-ref stats 16))
            (cons 'cuda (not (zero? (bytevector-s32-native-ref stats 32))))))))
