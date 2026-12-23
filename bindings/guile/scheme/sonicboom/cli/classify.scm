;;; SonicBoom command line — `boom classify'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Generic batch classification over a multi-head XLM-R model directory
;;; produced by `boom train --task classify'.  When --device cuda and
;;; --min-free-vram MB are given, the device is probed before the model is
;;; loaded; insufficient memory exits with 75 (EX_TEMPFAIL) without touching
;;; the output.  No head or label names are known to this command.

(define-module (sonicboom cli classify)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-34)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom classify)
  #:use-module (sonicboom error)
  #:export (run help))

(define (help)
  "Print the classify usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom classify --model DIR --input IN.jsonl --output OUT.sexp [options]

Classify JSONL records with a multi-head XLM-R model directory.  Each input
line is {\"id\": \"...\", \"text\": \"...\", \"context\": \"...\"} (other
fields are ignored) and produces one S-expression line in the same order:

  (item \"id\" (model NAME SCHEMA \"BUILD\") (head LABEL P 0.91) ...)

Options:
  --model DIR          classifier model directory (required)
  --labels FILE        labels.scm override (default: <model>/labels.scm)
  --input FILE         input JSONL file (required)
  --output FILE        S-expression output file (required)
  --embed FILE         optional raw little-endian float32 embeddings
  --batch N            records per encoder batch (default 32)
  --device cuda|cpu    inference device (default: cuda when available)
  --min-free-vram MB   require at least MB MiB free CUDA memory before model
                       load; exit 75 (EX_TEMPFAIL) when insufficient
  --top-k K            report the top K labels per head (default 1)
  --max-tokens N       tokenizer truncation (default: labels.scm value)
  -h, --help           show this help
")
  (newline))

(define %spec
  '(("model" #t) ("labels" #t) ("input" #t) ("output" #t) ("embed" #t)
    ("batch" #t) ("device" #t) ("min-free-vram" #t)
    ("top-k" #t) ("max-tokens" #t)))

(define (run argv)
  "Run the classify subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "classify")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model (require-option opts "model" "classifier model directory"))
             (input (require-option opts "input" "input JSONL file"))
             (output (require-option opts "output" "output S-expression file"))
             (labels (opt-string opts "labels" #f))
             (embed (opt-string opts "embed" #f))
             (batch (opt-integer opts "batch" 32))
             (top-k (opt-integer opts "top-k" 1))
             (max-tokens (opt-integer opts "max-tokens" 0))
             (min-vram-str (opt-string opts "min-free-vram" #f))
             (min-vram (and min-vram-str
                            (opt-integer opts "min-free-vram" #f)))
             (device (opt-string opts "device" #f)))
        (unless (member device '(#f "cuda" "cpu"))
          (die "--device must be cuda or cpu (got ~a)" device))
        (unless (>= batch 1) (die "--batch must be at least 1"))
        (unless (>= top-k 1) (die "--top-k must be at least 1"))
        (unless (>= max-tokens 0) (die "--max-tokens must be non-negative"))
        (when (and min-vram-str (or (not min-vram) (< min-vram 0)))
          (die "--min-free-vram must be a non-negative integer"))
        (unless (file-exists? model)
          (die "model directory does not exist: ~a" model))
        (unless (file-exists? input)
          (die "input file does not exist: ~a" input))
        (let* ((device (or device
                           (if (classify-cuda-available?) "cuda" "cpu")))
               (cuda? (string=? device "cuda")))
          ;; R5: admission check happens before the model is loaded, and a
          ;; refusal leaves every output path untouched.
          (when (and cuda? min-vram)
            (let ((free (guard (c ((sonicboom-error? c)
                                   (die "cannot query CUDA free memory: ~a"
                                        (sonicboom-error-message c))))
                          (classify-free-vram))))
              (let ((need (* min-vram 1024 1024)))
                (when (< free need)
                  (format (current-error-port)
                          "boom: classify: insufficient free VRAM: need ~a MiB, ~a MiB free~%"
                          min-vram (quotient free (* 1024 1024)))
                  (exit 75)))))
          (let ((model-ptr #f))
            (guard (c ((sonicboom-error? c)
                       (when model-ptr
                         (classify-model-free model-ptr)
                         (set! model-ptr #f))
                       (die "~a" (sonicboom-error-message c))))
              (set! model-ptr
                    (classify-model-load model #:labels labels #:cuda cuda?))
              (let ((stats (classify-run model-ptr input output
                                         #:embed embed
                                         #:batch batch
                                         #:top-k top-k
                                         #:max-tokens max-tokens)))
                ;; Release all device memory before returning to the shell.
                (classify-model-free model-ptr)
                (set! model-ptr #f)
                (let ((items (assq-ref stats 'items))
                      (secs (assq-ref stats 'seconds))
                      (peak (assq-ref stats 'peak-device-bytes))
                      (used-cuda (assq-ref stats 'cuda)))
                  (format #t
                          "classify: ~a items in ~,3f s (~,1f items/s), peak ~,1f MiB device (~a), wrote ~a~%"
                          items secs
                          (if (> secs 0.0) (/ items secs) 0.0)
                          (/ (exact->inexact peak) (* 1024.0 1024.0))
                          (if used-cuda "CUDA" "CPU")
                          output))))))))))
