;;; SonicBoom command line — shared input image reader
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; A thin wrapper over the C ABI's boom_image_read_file, shared by `boom
;;; image' (I2I/inpainting input and mask) and `boom video' (I2V input). The
;;; C implementation sniffs the file format and decodes PNG (compressed or
;;; stored, gray/gray+alpha/RGB/RGBA), JPEG, WebP and binary PPM/PGM; a gray
;;; input is expanded to RGB.

(define-module (sonicboom cli image-io)
  #:use-module (ice-9 format)
  #:use-module (rnrs bytevectors)
  #:use-module (system foreign)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom error)
  #:use-module (sonicboom ffi)
  #:export (read-image-file))

(define (discard-error! err) (capture-error err))

;; Read an input image file as RGB pixels through boom_image_read_file.
;; Returns (width height rgb-bytevector). Two-call sizing: the first call asks
;; for the dimensions and byte count, the second fills the buffer.
(define (read-image-file path)
  "Read an input image file as RGB pixels.

Supported inputs are PNG (any standard compressed 8/16-bit gray, gray+alpha,
RGB or RGBA), JPEG (baseline or progressive), WebP (lossy or lossless) and
binary PPM (P6) or PGM (P5); the format is detected from the file contents. A
gray image is expanded to RGB; alpha is dropped.

Args:
  path: the image file to read.
Returns: (width height rgb-bytevector), 8-bit RGB HWC.
PyTorch: none"
  (unless (file-exists? path)
    (die "input image does not exist: ~a" path))
  (let ((w-slot (make-bytevector 4 0))
        (h-slot (make-bytevector 4 0))
        (n-slot (make-bytevector 8 0))
        (err-slot (make-slot)))
    (let ((st ((proc 'boom_image_read_file) (string->pointer path)
               %null-pointer 0
               (bytevector->pointer w-slot) (bytevector->pointer h-slot)
               (bytevector->pointer n-slot) (slot-ptr err-slot))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "read-image-file"))
      (discard-error! err-slot))
    (let* ((w (bytevector-u32-native-ref w-slot 0))
           (h (bytevector-u32-native-ref h-slot 0))
           (n (bytevector-u64-native-ref n-slot 0))
           (rgb (make-bytevector n 0)))
      (let ((st ((proc 'boom_image_read_file) (string->pointer path)
                 (bytevector->pointer rgb) n
                 (bytevector->pointer w-slot) (bytevector->pointer h-slot)
                 (bytevector->pointer n-slot) (slot-ptr err-slot))))
        (sb-check! st err-slot "read-image-file"))
      (list w h rgb))))
