;;; SonicBoom command line — `boom video'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Generate a video from a Wan2.2 model directory (TI2V-5B, T2V-A14B or
;;; I2V-A14B) through the (sonicboom video) binding, which reaches the C ABI
;;; (boom_video_*) — no external tool is launched for generation. Without
;;; --image the request is text-to-video; with --image it is image-to-video
;;; (TI2V-5B or I2V-A14B) and the input may be a PNG written by `boom image'
;;; or a binary PPM (P6). The frames are PNG files
;;; in the output directory; an .mp4 output wraps them with ffmpeg when it is
;;; installed; Wan2.2 native output is 16 fps.

(define-module (sonicboom cli video)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 binary-ports)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom cli image-io)
  #:use-module (sonicboom image)
  #:use-module (sonicboom video)
  #:use-module (sonicboom error)
  #:export (run help))

(define (help)
  "Print the video usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom video --model DIR --prompt TEXT --out PATH [options]

Generate a video from a Wan2.2 model directory (TI2V-5B, T2V-A14B or
I2V-A14B).  Without --image the request is text-to-video; with --image it is
image-to-video (TI2V-5B or I2V-A14B).  The model directory is recognized from
its metadata, not its name.

Options:
  --model DIR       Wan2.2-TI2V-5B, T2V-A14B or I2V-A14B model directory
                    (required)
  --prompt TEXT     text prompt (default: empty)
  --negative TEXT   negative prompt (default: the pipeline's reference negative)
  --image PATH      I2V input image (.png from `boom image' or .ppm P6);
                    omit for T2V
  --size WxH        output size, multiples of 32 (default 832x480; alias 480p)
  --frames N        number of frames, 1 mod 4 (default 33; e.g. 17, 33, 49)
  --steps N         denoising steps (default 20)
  --cfg X           classifier-free guidance scale (default 5.0)
  --seed N          noise seed (default 0)
  --quant Q         DiT weight format: q8_0 (default) or q4_k
  --lora PATH       LoRA for Wan2.2: A14B runtime low-rank (a directory with
                    high/low .safetensors is auto-paired; a single file is
                    used for both experts); TI2V-5B offline F32 merge
  --lora-high PATH  A14B high-noise LoRA .safetensors (with --lora-low)
  --lora-low PATH   A14B low-noise LoRA .safetensors (with --lora-high)
  --lora-scale F    LoRA multiplier (default 1.0)
  --step-cache T    cross-step residual cache: off (default), balanced or fast
  --fast            shorthand for --step-cache fast
  --out PATH        output directory of PNG frames, or .mp4 via ffmpeg
                    (required)
  -h, --help        show this help
")
  (newline))

(define %spec
  '(("model" #t) ("prompt" #t) ("negative" #t) ("image" #t) ("size" #t)
    ("frames" #t) ("steps" #t) ("cfg" #t) ("seed" #t) ("quant" #t)
    ("lora" #t) ("lora-high" #t) ("lora-low" #t) ("lora-scale" #t)
    ("step-cache" #t) ("fast" #f) ("out" #t)))

(define (parse-size text)
  (cond
   ((string=? text "480p") (values 832 480))
   (else
    (let* ((sep (or (string-index text #\x) (string-index text #\X)))
           (w (and sep (string->number (substring text 0 sep))))
           (h (and sep (string->number
                        (substring text (+ sep 1) (string-length text))))))
      (unless (and (integer? w) (exact? w) (integer? h) (exact? h)
                   (> w 0) (> h 0) (zero? (modulo w 32))
                   (zero? (modulo h 32)))
        (die "--size expects WIDTHxHEIGHT with positive multiples of 32 (or \
480p), got: ~a" text))
      (values w h)))))

;;; --- output -----------------------------------------------------------------

(define (write-frames dir frames)
  (ensure-dir! dir)
  (let loop ((i 0) (rest frames))
    (unless (null? rest)
      (let ((fr (car rest)))
        (write-png (string-append dir "/frame_"
                                  (format #f "~4,'0d" i) ".png")
                   (caddr fr) (car fr) (cadr fr)))
      (loop (+ i 1) (cdr rest)))))

(define (write-mp4 out frames)
  (ensure-dir! (parent-dir out))
  (let* ((tmp (format #f "/tmp/boom-video-~a-~a"
                      (getpid) (car (gettimeofday))))
         (_ (ensure-dir! tmp)))
    (write-frames tmp frames)
    (let ((st (catch 'system-error
                (lambda ()
                  (system* "ffmpeg" "-y" "-loglevel" "error"
                           "-framerate" "16" "-start_number" "0"
                           "-i" (string-append tmp "/frame_%04d.png")
                           "-c:v" "libx264" "-pix_fmt" "yuv420p"
                           "-crf" "18" out))
                (lambda args #f))))
      (system* "rm" "-rf" tmp)
      (unless (and (integer? st) (= st 0))
        (die "ffmpeg failed (~a); install ffmpeg or pass a directory to \
--out to keep the PNG frames" st)))))

(define (run argv)
  "Run the video subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "video")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model-path (require-option opts "model" "video model directory"))
             (prompt (opt-string opts "prompt" ""))
             (negative (opt-string opts "negative" ""))
             (image-path (opt-string opts "image" #f))
             (size (opt-string opts "size" "832x480"))
             (frames (opt-integer opts "frames" 33))
             (steps (opt-integer opts "steps" 20))
             (cfg (opt-number opts "cfg" 5.0))
             (seed (opt-integer opts "seed" 0))
             (quant (opt-string opts "quant" "q8_0"))
             (lora (opt-string opts "lora" #f))
             (lora-high (opt-string opts "lora-high" #f))
             (lora-low (opt-string opts "lora-low" #f))
             (lora-scale (opt-number opts "lora-scale" 1.0))
             (step-cache (opt-string opts "step-cache" "off"))
             (fast? (and (opt-value opts "fast") #t))
             (out (require-option opts "out" "output directory or .mp4")))
        (unless (and (>= frames 1) (zero? (modulo (- frames 1) 4)))
          (die "--frames must be >= 1 and 1 mod 4 (e.g. 17, 33, 49)"))
        (unless (>= steps 1)
          (die "--steps must be at least 1"))
        (unless (and (real? cfg) (finite? cfg))
          (die "--cfg must be a finite number"))
        (unless (member quant '("q8_0" "q4_k"))
          (die "--quant must be q8_0 or q4_k"))
        (unless (and (real? lora-scale) (finite? lora-scale))
          (die "--lora-scale must be a finite number"))
        (when (or lora-high lora-low)
          (unless (and lora-high lora-low)
            (die "--lora-high and --lora-low must be given together"))
          (when lora
            (die "--lora conflicts with --lora-high/--lora-low")))
        (when (and (not (or lora lora-high lora-low))
                   (opt-value opts "lora-scale"))
          (die "--lora-scale requires --lora"))
        (unless (member step-cache '("off" "balanced" "fast"))
          (die "--step-cache must be off, balanced or fast"))
        (when (and fast? (not (string=? step-cache "off")))
          (die "--fast conflicts with --step-cache ~a" step-cache))
        (let ((step-cache (if fast? "fast" step-cache)))
        (call-with-values (lambda () (parse-size size))
          (lambda (width height)
            (let ((image (and image-path (read-image-file image-path))))
              (unless (eq? 'video (detect-model-kind model-path))
                (die "~a is not a Wan2.2 video model" model-path))
              (setenv "SONICBOOM_WAN_QUANT" quant)
              (setenv "SONICBOOM_WAN_STEP_CACHE" step-cache)
              (let ((model (load-video-model model-path #:lora lora
                                             #:lora-high lora-high
                                             #:lora-low lora-low
                                             #:lora-scale lora-scale)))
                (dynamic-wind
                  (lambda () #t)
                  (lambda ()
                    (call-with-values
                      (lambda ()
                        (generate-video
                         model
                         #:prompt prompt
                         #:negative (and (not (string-null? negative))
                                         negative)
                         #:image image
                         #:width width #:height height
                         #:frames frames #:steps steps
                         #:guidance cfg #:seed seed
                         #:progress (lambda (step total)
                                     (format (current-error-port)
                                             "video: step ~a/~a~%"
                                             step total)
                                     #t)))
                      (lambda (vid-frames info)
                        (if (ends-with? (string-downcase out) ".mp4")
                            (write-mp4 out vid-frames)
                            (write-frames out vid-frames))
                        (format #t "wrote ~a (~ax~a, ~a frames; text ~,2fs, \
sample ~,2fs, decode ~,2fs, forwards ~a, dispatches ~a, clo ~a, \
vae tiles ~a, peak ~,1f MiB)~%"
                                out
                                (assoc-ref info 'width)
                                (assoc-ref info 'height)
                                (assoc-ref info 'frames)
                                (assoc-ref info 'text-seconds)
                                (assoc-ref info 'sample-seconds)
                                (assoc-ref info 'decode-seconds)
                                (assoc-ref info 'forwards)
                                (assoc-ref info 'node-dispatches)
                                (assoc-ref info 'clo)
                                (assoc-ref info 'vae-tile-count)
                                (/ (assoc-ref info 'vae-peak-device-bytes)
                                   (* 1024.0 1024.0))))))
                  (lambda () (free-video-model! model))))))))))))