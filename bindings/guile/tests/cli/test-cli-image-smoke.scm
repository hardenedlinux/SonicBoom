;;; SonicBoom — `boom image' end-to-end smoke test
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Needs the MOSS-Image model, a CUDA device and a CUDA-enabled build;
;;; skips cleanly when any is absent.  Checks:
;;;
;;;   1. detect-model-kind reports 'image for the MOSS-Image directory;
;;;   2. `boom image --model DIR --steps 4 --size 512x512 --out out.png'
;;;      exits 0, writes a non-empty PNG of 512x512;
;;;   3. the same command twice writes byte-identical images.

(use-modules (srfi srfi-1)
             (srfi srfi-64)
             (rnrs bytevectors)
             (ice-9 binary-ports)
             (sonicboom ffi)
             (sonicboom cli model))

(define root (or (getenv "SONICBOOM_SRC_DIR") "."))
(define model-dir
  (or (getenv "SONICBOOM_MOSS_IMAGE_DIR")
      (string-append root "/models/MOSS-Image-SFT")))
(define boom-bin
  (or (getenv "BOOM_BIN") (string-append root "/build/bin/boom")))

(define (cuda-build?)
  (let ((cuda (assq-ref (build-info) 'cuda)))
    (and cuda (eq? (assq-ref cuda 'enabled) #t))))

(define (u32be bv off)
  (+ (* (bytevector-u8-ref bv off) 16777216)
     (* (bytevector-u8-ref bv (+ off 1)) 65536)
     (* (bytevector-u8-ref bv (+ off 2)) 256)
     (bytevector-u8-ref bv (+ off 3))))

(define (slurp path)
  (call-with-input-file path get-bytevector-all))

(unless (and (file-exists? (string-append model-dir "/transformer"))
             (file-exists? "/dev/nvidia0")
             (cuda-build?))
  (format (current-error-port)
          "SKIP: needs ~a and a CUDA device/build~%" model-dir)
  (exit 0))

(define tmp (format #f "/tmp/sb-guile-cli-image-smoke-~a" (getpid)))
(when (file-exists? tmp) (delete-file tmp))

(test-begin "sonicboom-cli-image-smoke")

(test-equal "the MOSS-Image directory is detected as image"
  'image (detect-model-kind model-dir))

(define (run-image out)
  (ash (system* boom-bin "image" "--model" model-dir
                "--prompt" "a red fox"
                "--size" "512x512" "--steps" "4"
                "--seed" "5" "--out" out)
       -8))

(let ((out1 (string-append tmp "-1.png"))
      (out2 (string-append tmp "-2.png")))
  (test-equal "boom image exits 0" 0 (run-image out1))
  (test-assert "the PNG output exists and is non-empty"
    (and (file-exists? out1) (> (stat:size (stat out1)) 1000)))
  (let ((png (slurp out1)))
    (test-equal "the output starts with the PNG signature"
      #vu8(137 80 78 71 13 10 26 10)
      (let ((sig (make-bytevector 8 0)))
        (bytevector-copy! png 0 sig 0 8)
        sig))
    (test-equal "the PNG width is 512" 512 (u32be png 16))
    (test-equal "the PNG height is 512" 512 (u32be png 20))
    (test-equal "a second identical run exits 0" 0 (run-image out2))
    (test-assert "the same command twice is byte-identical"
      (equal? png (slurp out2))))
  (delete-file out1)
  (when (file-exists? out2) (delete-file out2)))

(test-end "sonicboom-cli-image-smoke")
