;;; SonicBoom — `boom image' and model-kind detection: quick unit test
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Checks the metadata-only paths of detect-model-kind and the `boom image'
;;; help text; no model is loaded, so no device is needed:
;;;
;;;   1. a GGUF file whose metadata carries general.architecture is 'llm;
;;;   2. a directory with model.safetensors and config.json is 'llm-weights;
;;;   3. a missing path and an unrecognized directory exit with status 1;
;;;   4. `boom image' help names the command and its options.

(use-modules (srfi srfi-13)
             (srfi srfi-64)
             (rnrs bytevectors)
             (ice-9 binary-ports)
             (ice-9 format)
             (sonicboom cli common)
             (sonicboom cli model)
             (sonicboom cli image))

(define (u32-le n)
  (let ((bv (make-bytevector 4 0)))
    (bytevector-u32-set! bv 0 n (endianness little))
    bv))

(define (u64-le n)
  (let ((bv (make-bytevector 8 0)))
    (bytevector-u64-set! bv 0 n (endianness little))
    bv))

(define (write-gguf-string port s)
  (let ((b (string->utf8 s)))
    (put-bytevector port (u64-le (bytevector-length b)))
    (put-bytevector port b)))

;; A minimal valid GGUF v3 file holding one string metadata entry.
(define (write-gguf path key value)
  (call-with-output-file path
    (lambda (port)
      (put-bytevector port (string->utf8 "GGUF"))
      (put-bytevector port (u32-le 3))
      (put-bytevector port (u64-le 0))        ; tensor count
      (put-bytevector port (u64-le 1))        ; metadata count
      (write-gguf-string port key)
      (put-bytevector port (u32-le 8))        ; string type
      (write-gguf-string port value))))

(define tmp (format #f "/tmp/sb-guile-test-cli-~a" (getpid)))
(define (rm-rf dir)
  (when (file-exists? dir)
    (system* "rm" "-rf" dir)))

(test-begin "sonicboom-cli-image")

(if (file-exists? tmp) (rm-rf tmp))
(mkdir tmp)

(let ((gguf (string-append tmp "/model.gguf")))
  (write-gguf gguf "general.architecture" "llama")
  (test-equal "a GGUF file is an LLM" 'llm (detect-model-kind gguf)))

(let ((weights (string-append tmp "/merged")))
  (mkdir weights)
  (call-with-output-file (string-append weights "/model.safetensors")
    (lambda (port) (display "" port)))
  (call-with-output-file (string-append weights "/config.json")
    (lambda (port) (display "{}" port)))
  (test-equal "a safetensors + config.json directory is llm-weights"
    'llm-weights (detect-model-kind weights)))

(test-assert "a missing path fails with the CLI exit status"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (detect-model-kind (string-append tmp "/absent"))
              'returned)
            (lambda args args))))

(let ((junk (string-append tmp "/junk")))
  (mkdir junk)
  (call-with-output-file (string-append junk "/notes.txt")
    (lambda (port) (display "x" port)))
  (test-assert "an unrecognized directory fails instead of guessing"
    (equal? '(quit 1)
            (catch 'quit
              (lambda ()
                (detect-model-kind junk)
                'returned)
              (lambda args args)))))

(let ((text (with-output-to-string (lambda () (help)))))
  (test-assert "the help text names the boom image command"
    (string-contains text "Usage: boom image"))
  (test-assert "the help text lists the generation options"
    (and (string-contains text "--model")
         (string-contains text "--prompt")
         (string-contains text "--prompts-file")
         (string-contains text "--quant")
         (string-contains text "--step-cache")
         (string-contains text "--cache")
         (string-contains text "--no-cfg-batch")
         (string-contains text "--image")
         (string-contains text "--strength")
         (string-contains text "--mask")
         (string-contains text "--out"))))

(test-assert "an invalid --step-cache is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--step-cache" "bogus" "--out" "/tmp/x.png"))
              'returned)
            (lambda args args))))

(test-assert "disagreeing --step-cache and --cache are refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--step-cache" "balanced" "--cache" "fast"
                     "--out" "/tmp/x.png"))
              'returned)
            (lambda args args))))

(test-assert "--mask requires --image"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--mask" "/tmp/m.png" "--out" "/tmp/x.png"))
              'returned)
            (lambda args args))))

(test-assert "--strength requires --image"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--strength" "0.6" "--out" "/tmp/x.png"))
              'returned)
            (lambda args args))))

(test-assert "a --strength outside (0, 1] is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--image" "/nonexistent.png" "--strength" "0"
                     "--out" "/tmp/x.png"))
              'returned)
            (lambda args args))))

(test-assert "a non-numeric --strength is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--image" "/nonexistent.png" "--strength" "nan"
                     "--out" "/tmp/x.png"))
              'returned)
            (lambda args args))))

(test-equal "--prompts-file reads one trimmed prompt per non-empty line"
  '("first prompt" "second prompt")
  (let ((pf (string-append tmp "/prompts.txt")))
    (call-with-output-file pf
      (lambda (port)
        (display "\n  first prompt  \n\nsecond prompt\n\n" port)))
    (read-prompts-file pf)))

(test-equal "batch output paths insert the 1-based index before the extension"
  '("dir/out-0001.png" "dir/out-0002.png")
  (list (batch-output-path "dir/out.png" 1)
        (batch-output-path "dir/out.png" 2)))

(test-assert "--prompts-file cannot be combined with --prompt"
  (let ((pf (string-append tmp "/one-prompt.txt")))
    (call-with-output-file pf
      (lambda (port) (display "hello\n" port)))
    (equal? '(quit 1)
            (catch 'quit
              (lambda ()
                (run (list "--model" "/nonexistent" "--prompt" "x"
                           "--prompts-file" pf "--out" "/tmp/x.png"))
                'returned)
              (lambda args args)))))

(test-assert "a missing --prompts-file is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent"
                     "--prompts-file" "/nonexistent-prompts.txt"
                     "--out" "/tmp/x.png"))
              'returned)
            (lambda args args))))

(test-assert "an empty --prompts-file is refused"
  (let ((pf (string-append tmp "/empty-prompts.txt")))
    (call-with-output-file pf
      (lambda (port) (display "\n \n" port)))
    (equal? '(quit 1)
            (catch 'quit
              (lambda ()
                (run (list "--model" "/nonexistent"
                           "--prompts-file" pf
                           "--out" "/tmp/x.png"))
                'returned)
              (lambda args args)))))

(test-assert "--prompts-file requires a .png or .ppm --out"
  (let ((pf (string-append tmp "/one-prompt.txt")))
    (call-with-output-file pf
      (lambda (port) (display "hello\n" port)))
    (equal? '(quit 1)
            (catch 'quit
              (lambda ()
                (run (list "--model" "/nonexistent"
                           "--prompts-file" pf
                           "--out" "/tmp/x.jpg"))
                'returned)
              (lambda args args)))))

(rm-rf tmp)

(test-end "sonicboom-cli-image")
