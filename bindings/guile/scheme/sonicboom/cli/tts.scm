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
       boom tts --model DIR --segments-file FILE.json --out FILE.wav [options]

Synthesize speech from a TTS model directory (CosyVoice3, Qwen3-TTS or
Ming-3.0-TTS).  The model family is recognized from its metadata, not its
name.

Options:
  --model DIR           TTS model directory (required)
  --text TEXT           text to speak (or use --segments-file)
  --segments-file FILE  JSON array of script segments; synthesized in order
                        and concatenated into one WAV (Qwen3-TTS/Ming)
  --out PATH            output WAV file, mono PCM16 (required)
  --seed N              sampling seed (default 0)
  --speaker NAME        built-in speaker name (Qwen3-TTS custom voice)
  --language NAME       language name (Qwen3-TTS; e.g. english, auto)
  --instruct TEXT       style/instruction control
  --prompt-dir DIR      CosyVoice3 speaker reference directory
  --prompt-wav PATH     reference WAV for prompt-conditioned synthesis (Ming)
  -h, --help            show this help
")
  (newline))

(define %spec
  '(("model" #t) ("text" #t) ("out" #t) ("seed" #t)
    ("instruct" #t) ("prompt-dir" #t) ("speaker" #t) ("language" #t)
    ("prompt-wav" #t) ("segments-file" #t)))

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
             (text (opt-value opts "text"))
             (segments-file (opt-value opts "segments-file"))
             (out (require-option opts "out" "output WAV file (.wav)"))
             (seed (opt-integer opts "seed" 0))
             (instruct (opt-value opts "instruct"))
             (prompt-dir (opt-value opts "prompt-dir"))
             (speaker (opt-value opts "speaker"))
             (language (opt-value opts "language"))
             (prompt-wav (opt-value opts "prompt-wav")))
        (when (and text segments-file)
          (die "give either --text or --segments-file, not both"))
        (unless (or text segments-file)
          (die "either --text or --segments-file is required"))
        (when (and text (string-null? text))
          (die "--text must not be empty"))
        (when (and segments-file
                   (not (file-exists? segments-file)))
          (die "--segments-file does not exist: ~a" segments-file))
        (unless (ends-with? out ".wav")
          (die "--out must end in .wav: ~a" out))
        (unless (eq? 'tts (detect-model-kind model-path))
          (die "~a is not a TTS model" model-path))
        (ensure-dir! (parent-dir out))
        (let* ((model (load-tts-model model-path))
               (result (dynamic-wind
                         (lambda () #t)
                         (lambda ()
                           (let* ((samples
                                   (if segments-file
                                       (synthesize-segments-wav
                                        model
                                        (read-text-file segments-file)
                                        out
                                        #:seed seed
                                        #:instruct instruct
                                        #:prompt-dir prompt-dir
                                        #:speaker speaker
                                        #:language language
                                        #:prompt-wav prompt-wav)
                                       (synthesize-wav
                                        model text out
                                        #:seed seed
                                        #:instruct instruct
                                        #:prompt-dir prompt-dir
                                        #:speaker speaker
                                        #:language language
                                        #:prompt-wav prompt-wav)))
                                  (rate (tts-model-sample-rate model)))
                             (cons samples rate)))
                         (lambda () (free-tts-model! model)))))
          (format #t "wrote ~a (~a samples, ~,2f s, ~a Hz)~%"
                  out (car result)
                  (/ (car result) (exact->inexact (cdr result)))
                  (cdr result)))))))
