;;; SonicBoom — `boom video' end-to-end smoke test
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Needs the Wan2.2-TI2V-5B model, a CUDA device and a CUDA-enabled build;
;;; skips cleanly when any is absent. Checks:
;;;
;;;   1. detect-model-kind reports 'video for the Wan2.2 directory;
;;;   2. `boom video --model DIR --size 64x64 --frames 5 --steps 2 --out DIR'
;;;      exits 0 and writes 5 non-empty 64x64 PNG frames;
;;;   3. adjacent frames differ (the output is not a repeated still).

(use-modules (srfi srfi-1)
             (srfi srfi-64)
             (rnrs bytevectors)
             (ice-9 binary-ports)
             (sonicboom ffi)
             (sonicboom cli model))

(define root (or (getenv "SONICBOOM_SRC_DIR") "."))
(define model-dir
  (or (getenv "SONICBOOM_WAN_MODEL_DIR")
      (string-append root "/models/wan22-ti2v-5b")))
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

(unless (and (file-exists? (string-append model-dir "/Wan2.2_VAE.pth"))
             (file-exists? (string-append model-dir "/config.json"))
             (file-exists? "/dev/nvidia0")
             (cuda-build?))
  (format (current-error-port)
          "SKIP: needs ~a and a CUDA device/build~%" model-dir)
  (exit 0))

(define tmp (format #f "/tmp/sb-guile-cli-video-smoke-~a" (getpid)))
(define out-dir (string-append tmp "-frames"))
(define (rm-rf dir)
  (when (file-exists? dir) (system* "rm" "-rf" dir)))

(rm-rf out-dir)

(test-begin "sonicboom-cli-video-smoke")

(test-equal "the Wan2.2 directory is detected as video"
  'video (detect-model-kind model-dir))

(define status
  (ash (system* boom-bin "video" "--model" model-dir
                "--prompt" "a cat walking on the grass"
                "--size" "64x64" "--frames" "5" "--steps" "2"
                "--seed" "5" "--quant" "q4_k" "--out" out-dir)
       -8))
(test-equal "boom video exits 0" 0 status)

(define frames
  (map (lambda (i)
         (string-append out-dir "/frame_"
                        (format #f "~4,'0d" i) ".png"))
       '(0 1 2 3 4)))

(test-assert "all five PNG frames exist and are non-empty"
  (every (lambda (p) (and (file-exists? p) (> (stat:size (stat p)) 1000)))
         frames))

(let ((png (slurp (car frames))))
  (test-equal "the output starts with the PNG signature"
    #vu8(137 80 78 71 13 10 26 10)
    (let ((sig (make-bytevector 8 0)))
      (bytevector-copy! png 0 sig 0 8)
      sig))
  (test-equal "the PNG width is 64" 64 (u32be png 16))
  (test-equal "the PNG height is 64" 64 (u32be png 20)))

(test-assert "adjacent frames differ"
  (not (equal? (slurp (car frames)) (slurp (cadr frames)))))

(rm-rf out-dir)
(test-end "sonicboom-cli-video-smoke")
