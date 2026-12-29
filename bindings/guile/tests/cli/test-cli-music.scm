;;; SonicBoom — `boom music' CLI: help and synthetic end-to-end smoke test
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Checks:
;;;   1. `boom music' help names the command and its options (exit 0);
;;;   2. a synthetic-weights generation writes a non-empty 48 kHz stereo
;;;      16-bit PCM WAV with a valid RIFF/WAVE header;
;;;   3. invalid loop passes are rejected without crashing.

(use-modules (srfi srfi-13)
             (srfi srfi-64)
             (ice-9 format)
             (ice-9 popen)
             (ice-9 rdelim)
             (ice-9 textual-ports)
             (ice-9 binary-ports)
             (rnrs bytevectors)
             (sonicboom cli common)
             (sonicboom cli music))

(define tmp (format #f "/tmp/sb-guile-test-cli-music-~a" (getpid)))
(define (rm-rf dir)
  (when (file-exists? dir)
    (system* "rm" "-rf" dir)))

(define (u16-ref bv off)
  (+ (bytevector-u8-ref bv off)
     (* 256 (bytevector-u8-ref bv (+ off 1)))))

(define (u32-ref bv off)
  (+ (bytevector-u8-ref bv off)
     (* 256 (bytevector-u8-ref bv (+ off 1)))
     (* 65536 (bytevector-u8-ref bv (+ off 2)))
     (* 16777216 (bytevector-u8-ref bv (+ off 3)))))

(test-begin "sonicboom-cli-music")

(call-with-output-file (string-append tmp ".help")
  (lambda (port) (with-output-to-port port help)))
(let ((text (call-with-input-file (string-append tmp ".help")
              (lambda (p) (get-string-all p)))))
  (test-assert "help names the command"
    (string-contains text "Usage: boom music"))
  (test-assert "help lists --synthetic-smoke"
    (string-contains text "--synthetic-smoke"))
  (test-assert "help lists --passes"
    (string-contains text "--passes")))
(catch 'system-error (lambda () (delete-file (string-append tmp ".help")))
  (lambda args #f))

(rm-rf tmp)
(mkdir tmp)
(let ((wav (string-append tmp "/smoke.wav")))
  (let ((st (catch 'quit
              (lambda ()
                (run (list "--synthetic-smoke" "--prompt" "test melody"
                           "--duration" "0.4" "--steps" "1" "--passes" "2"
                           "--device" "cpu" "--out" wav))
                #t)
              (lambda args args))))
    (test-assert "synthetic smoke run succeeds" (eq? st #t)))
  (test-assert "output wav exists" (file-exists? wav))
  (let ((bv (call-with-input-file wav get-bytevector-all)))
    (test-assert "wav is non-empty" (> (bytevector-length bv) 44))
    (test-assert "RIFF magic" (string=? "RIFF"
      (utf8->string (bytevector-copy bv 0 4))))
    (test-assert "WAVE magic" (string=? "WAVE"
      (utf8->string (bytevector-copy bv 8 12))))
    (test-equal "stereo channels" 2 (u16-ref bv 22))
    (test-equal "48 kHz sample rate" 48000 (u32-ref bv 24))
    (test-equal "16-bit PCM" 16 (u16-ref bv 34))
    (test-assert "non-zero data chunk" (> (u32-ref bv 40) 0))
    (test-assert "data length consistent with file size"
      (= (bytevector-length bv) (+ 44 (u32-ref bv 40))))))

(let ((st (catch 'quit
            (lambda ()
              (run (list "--synthetic-smoke" "--prompt" "x"
                         "--passes" "0" "--duration" "0.2" "--steps" "1"
                         "--out" (string-append tmp "/bad.wav")))
              'returned)
            (lambda args args))))
  (test-assert "passes=0 is rejected" (not (eq? st 'returned))))

(rm-rf tmp)
(test-end "sonicboom-cli-music")
