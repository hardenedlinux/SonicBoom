;;; SonicBoom command line — `boom music'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Generate stereo 48 kHz music from a text prompt through the
;;; (sonicboom music) binding, which reaches the C ABI (boom_music_*):
;;; a Looped Transformer music-token planner (8 + 8xR + 8), a Flow-Matching
;;; DiT over the 128-channel 25 Hz latent and a 48 kHz stereo decoder, all
;;; executed from the declarative models_def/ace-music-v1-flash .def graphs.
;;; Weights come from a runtime model directory (lm/dit/decoder safetensors
;;; plus tokenizers) or from deterministic synthetic smoke graphs
;;; (--synthetic-smoke) for tests and timing.

(define-module (sonicboom cli music)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom music)
  #:export (run help))

(define (help)
  "Print the music usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom music --model DIR --prompt TEXT --out FILE.wav [options]
       boom music --synthetic-smoke --prompt TEXT --out FILE.wav [options]

Generate 48 kHz stereo music from a prompt with the Looped Transformer
music-token planner (8 + 8xR + 8 layers), a Flow-Matching DiT over the
128-channel 25 Hz latent and a 48 kHz stereo decoder, executed from the
declarative model_def graphs. The output is deterministic for a fixed seed
and device.

Options:
  --model DIR           runtime model directory: lm.safetensors,
                        dit.safetensors, decoder.safetensors,
                        lm/tokenizer.json, dit/tokenizer.json (required
                        unless --synthetic-smoke)
  --prompt TEXT         text prompt (required)
  --lyrics TEXT         optional lyrics conditioning
  --abc TEXT            optional ABC notation conditioning
  --negative-prompt TXT CFG negative prompt (default: empty)
  --duration S          audio duration in seconds (default 30.72, max 600)
  --passes N            loop passes 1, 2 or 3 (default 2)
  --steps N             DiT ODE steps 1..256 (default 16)
  --cfg S               classifier-free guidance scale (default 1.0)
  --solver NAME         ODE solver: midpoint or euler (default midpoint)
  --seed N              latent noise seed (default 42)
  --device NAME         cpu, cuda or vulkan (default cpu)
  --synthetic-smoke     use deterministic CPU smoke model_def graphs
  --synthetic-seed N    seed for synthetic smoke weights (default 0: built-in)
  --real-shape          accepted for compatibility (model_def graphs carry
                        their own shapes)
  --out PATH            output 16-bit PCM WAV (required)
  -h, --help            show this help
")
  (newline))

(define %spec
  '(("model" #t) ("prompt" #t) ("lyrics" #t) ("abc" #t)
    ("negative-prompt" #t) ("duration" #t) ("passes" #t) ("steps" #t)
    ("cfg" #t) ("solver" #t) ("seed" #t) ("device" #t)
    ("synthetic-smoke" #f) ("synthetic-seed" #t) ("real-shape" #f)
    ("out" #t "-o")))

(define (parse-device s)
  (cond
   ((or (not s) (string=? s "cpu")) 'cpu)
   ((string=? s "cuda") 'cuda)
   ((string=? s "vulkan") 'vulkan)
   (else (die "--device must be cpu, cuda or vulkan: ~a" s))))

(define (parse-solver s)
  (cond
   ((or (not s) (string=? s "midpoint")) 'midpoint)
   ((string=? s "euler") 'euler)
   (else (die "--solver must be midpoint or euler: ~a" s))))

(define (run argv)
  "Run the music subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "music")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((synthetic (and (opt-value opts "synthetic-smoke") #t))
             (real-shape (and (opt-value opts "real-shape") #t))
             (model-dir (opt-string opts "model" #f))
             (prompt (require-option opts "prompt" "music prompt"))
             (lyrics (opt-string opts "lyrics" #f))
             (abc (opt-string opts "abc" #f))
             (negative (opt-string opts "negative-prompt" #f))
             (duration (exact->inexact (opt-number opts "duration" 30.72)))
             (passes (opt-integer opts "passes" 2))
             (steps (opt-integer opts "steps" 16))
             (cfg (exact->inexact (opt-number opts "cfg" 1.0)))
             (solver (parse-solver (opt-string opts "solver" #f)))
             (seed (opt-integer opts "seed" 42))
             (synth-seed (opt-integer opts "synthetic-seed" 0))
             (device (parse-device (opt-string opts "device" "cpu")))
             (out (require-option opts "out" "output WAV path")))
        (unless (or synthetic model-dir)
          (die "missing required option --model (or use --synthetic-smoke)"))
        (when (and model-dir (not synthetic) (not (file-exists? model-dir)))
          (die "model directory does not exist: ~a" model-dir))
        (unless (and (> duration 0.0) (<= duration 600.0))
          (die "--duration must be in (0, 600] seconds: ~a" duration))
        (unless (and (>= passes 1) (<= passes 3))
          (die "--passes must be 1, 2 or 3: ~a" passes))
        (unless (and (>= steps 1) (<= steps 256))
          (die "--steps must be in 1..256: ~a" steps))
        (unless (>= cfg 0.0)
          (die "--cfg must be non-negative: ~a" cfg))
        (ensure-dir! (parent-dir out))
        (let ((session (load-music-model
                        #:model-dir (and (not synthetic) model-dir)
                        #:synthetic-smoke synthetic
                        #:synthetic-seed synth-seed
                        #:backend device
                        #:passes passes
                        #:steps steps
                        #:cfg-strength cfg
                        #:solver solver
                        #:real-shape real-shape)))
          (dynamic-wind
            (lambda () #t)
            (lambda ()
              (music-generate-wav session out
                                   #:prompt prompt
                                   #:lyrics lyrics
                                   #:abc abc
                                   #:negative-prompt negative
                                   #:duration duration
                                   #:seed seed
                                   #:steps steps
                                   #:cfg-strength cfg
                                   #:solver solver)
              (let* ((stats (music-get-stats session))
                     (dev (case (assoc-ref stats 'backend)
                            ((1) "CUDA")
                            ((2) "Vulkan")
                            (else "CPU"))))
                (format #t
                        "wrote ~a (~,2f s audio, ttfa ~,2f ms, total ~,2f ms, rtf ~,3f, passes ~a, effective ~a/~a layers, peak ~,1f MiB, ~a, sha256 ~a)~%"
                        out
                        (assoc-ref stats 'audio_duration_s)
                        (assoc-ref stats 'ttfa_ms)
                        (assoc-ref stats 'total_ms)
                        (assoc-ref stats 'rtf)
                        (assoc-ref stats 'loop_passes)
                        (assoc-ref stats 'effective_layers)
                        (assoc-ref stats 'physical_layers)
                        (/ (assoc-ref stats 'peak_vram_bytes) 1048576.0)
                        dev
                        (assoc-ref stats 'wav_sha256))
                (force-output)))
            (lambda () (free-music-model! session))))))))
