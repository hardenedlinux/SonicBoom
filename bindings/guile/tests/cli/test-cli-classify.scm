;;; SonicBoom — `boom classify' help and argument validation (quick test)
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; No model is loaded and no device is needed.

(use-modules (srfi srfi-13)
             (srfi srfi-64)
             (sonicboom cli common)
             (sonicboom cli classify))

(test-begin "sonicboom-cli-classify")

(let ((text (with-output-to-string (lambda () (help)))))
  (test-assert "the help text names the boom classify command"
    (string-contains text "Usage: boom classify"))
  (test-assert "the help text lists the core options"
    (and (string-contains text "--model")
         (string-contains text "--input")
         (string-contains text "--output")
         (string-contains text "--embed")
         (string-contains text "--batch")
         (string-contains text "--device")
         (string-contains text "--min-free-vram")
         (string-contains text "--top-k")
         (string-contains text "--max-tokens")
         (string-contains text "exit 75"))))

(test-assert "an invalid --device is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--input" "/nonexistent"
                     "--output" "/tmp/unused.sexp" "--device" "tpu"))
              'returned)
            (lambda args args))))

(test-assert "a non-positive --batch is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--input" "/nonexistent"
                     "--output" "/tmp/unused.sexp" "--batch" "0"))
              'returned)
            (lambda args args))))

(test-assert "a non-positive --top-k is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--input" "/nonexistent"
                     "--output" "/tmp/unused.sexp" "--top-k" "0"))
              'returned)
            (lambda args args))))

(test-assert "a non-numeric --min-free-vram exits with status 1"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--input" "/nonexistent"
                     "--output" "/tmp/unused.sexp"
                     "--min-free-vram" "lots"))
              'returned)
            (lambda args args))))

(test-end "sonicboom-cli-classify")
