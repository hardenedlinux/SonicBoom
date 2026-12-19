;;; SonicBoom command line — `boom tts'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Synthesize speech from a TTS model directory through the (sonicboom tts)
;;; binding, which reaches the C ABI (boom_tts_*) — no external tool is
;;; launched.  The model directory is validated with detect-model-kind, so a
;;; path that is not a TTS model is refused before any work starts.

(define-module (sonicboom cli tts)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom tts)
  #:use-module (sonicboom error)
  #:export (run help))

(define (help)
  "Print the tts usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom tts --model DIR --text TEXT --out FILE.wav [options]

Synthesize speech from a TTS model directory (CosyVoice3).  The model
directory is recognized from its metadata, not its name.

Options:
  --model DIR       TTS model directory (required)
  --text TEXT       text to speak (required)
  --out PATH        output WAV file, 24 kHz mono PCM16 (required)
  --seed N          sampling seed (default 0)
  --instruct TEXT   CosyVoice3 instruction (tone, style, speed, language)
  --prompt-dir DIR  speaker reference directory (default: builtin voice)
  -h, --help        show this help
")
  (newline))

(define %spec
  '(("model" #t) ("text" #t) ("out" #t) ("seed" #t)
    ("instruct" #t) ("prompt-dir" #t)))

(define (run argv)
  "Run the tts subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "tts")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model-path (require-option opts "model" "TTS model directory"))
             (text (require-option opts "text" "text to speak"))
             (out (require-option opts "out" "output WAV file (.wav)"))
             (seed (opt-integer opts "seed" 0))
             (instruct (opt-value opts "instruct"))
             (prompt-dir (opt-value opts "prompt-dir")))
        (when (string-null? text)
          (die "--text must not be empty"))
        (unless (ends-with? out ".wav")
          (die "--out must end in .wav: ~a" out))
        (unless (eq? 'tts (detect-model-kind model-path))
          (die "~a is not a TTS model" model-path))
        (ensure-dir! (parent-dir out))
        (let* ((model (load-tts-model model-path))
               (samples (dynamic-wind
                         (lambda () #t)
                         (lambda ()
                           (synthesize-wav model text out #:seed seed
                                           #:instruct instruct
                                           #:prompt-dir prompt-dir))
                         (lambda () (free-tts-model! model)))))
          (format #t "wrote ~a (~a samples, ~,2f s)~%"
                  out samples (/ samples 24000.0)))))))
