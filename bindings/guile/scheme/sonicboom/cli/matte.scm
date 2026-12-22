;;; SonicBoom command line — `boom matte'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Remove the background from an image with a native BiRefNet_lite model
;;; through the C ABI (boom_matte_*) and write a straight RGBA PNG. No Python,
;;; ONNX Runtime or external tool is launched.

(define-module (sonicboom cli matte)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (rnrs bytevectors)
  #:use-module (system foreign)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli image-io)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom image)
  #:export (run help))

(define (help)
  "Print the matte usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom matte --model DIR --in IMAGE --out OUT.png [options]

Remove the background from an IMAGE using a native BiRefNet_lite model
(model.safetensors + config.json) and write a 4-channel straight RGBA PNG.

Options:
  --model DIR           BiRefNet_lite model directory (required)
  --in PATH             input image (PNG, JPEG, WebP, PPM/PGM) (required)
  --out PATH            output RGBA PNG (required)
  --threshold F         soft alpha rescale threshold in [0, 1) (default 0)
  -h, --help            show this help
")
  (newline))

(define %spec
  '(("model" #t) ("in" #t) ("out" #t) ("threshold" #t)))

(define (run argv)
  "Run the matte subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "matte")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model-path (require-option opts "model" "BiRefNet_lite model directory"))
             (in-path (require-option opts "in" "input image"))
             (out (require-option opts "out" "output RGBA PNG"))
             (threshold (exact->inexact (opt-number opts "threshold" 0))))
        (when (or (< threshold 0.0) (>= threshold 1.0))
          (die "--threshold must be in [0, 1): ~a" threshold))
        (unless (file-exists? model-path)
          (die "model directory does not exist: ~a" model-path))
        (unless (ends-with? out ".png")
          (die "--out must end in .png: ~a" out))
        (ensure-dir! (parent-dir out))
        (let* ((img (read-image-file in-path))
               (width (car img))
               (height (cadr img))
               (rgb (caddr img))
               (model-slot (make-slot))
               (err-slot (make-slot)))
          (let ((st ((proc 'boom_matte_model_load) (string->pointer model-path)
                     (slot-ptr model-slot) (slot-ptr err-slot))))
            (sb-check! st err-slot "boom matte"))
          (let ((model (slot-ref model-slot)))
            (dynamic-wind
              (lambda () #t)
              (lambda ()
                (let* ((size-bv (make-bytevector 8 0))
                       (need 0)
                       (_ (let ((st ((proc 'boom_matte_process) model
                                     (bytevector->pointer rgb) width height threshold
                                     %null-pointer 0
                                     (bytevector->pointer size-bv)
                                     (slot-ptr err-slot))))
                            (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
                              (sb-check! st err-slot "boom matte"))
                            (capture-error err-slot)
                            (set! need (bytevector-u64-native-ref size-bv 0))))
                       (rgba (make-bytevector need 0))
                       (st ((proc 'boom_matte_process) model
                            (bytevector->pointer rgb) width height threshold
                            (bytevector->pointer rgba) need
                            (bytevector->pointer size-bv)
                            (slot-ptr err-slot))))
                  (sb-check! st err-slot "boom matte")
                  (write-png-rgba out rgba width height)
                  (format #t "wrote ~a (~ax~a, ~a bytes RGBA)~%"
                          out width height need)))
              (lambda ()
                ((proc 'boom_matte_model_free) model)))))))))
