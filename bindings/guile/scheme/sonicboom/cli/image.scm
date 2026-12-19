;;; SonicBoom command line — `boom image'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Generate an image from a diffusion model directory through the (sonicboom
;;; image) binding, which reaches the C ABI (boom_image_*) — no external tool
;;; is launched.  The model directory is validated with detect-model-kind, so a
;;; path that is not an image model is refused before any work starts.

(define-module (sonicboom cli image)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 binary-ports)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom cli image-io)
  #:use-module (sonicboom image)
  #:use-module (sonicboom error)
  #:export (run help))

(define (help)
  "Print the image usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom image --model DIR --prompt TEXT --out FILE.png|FILE.ppm [options]

Generate an image from a diffusion model directory (MOSS-Image).  The model
directory is recognized from its metadata, not its name.

Options:
  --model DIR       image model directory (required)
  --prompt TEXT     text prompt (default: empty)
  --negative TEXT   negative prompt for classifier-free guidance (default: empty)
  --size WxH        image size, multiples of 16 (default 512x512)
  --steps N         denoising steps (default 20)
  --cfg X           classifier-free guidance scale (default 3.0)
  --seed N          noise seed (default 0)
  --quant F         body weight format: q8_0 (default), q4_k or q4_0
  --cache T         cross-step residual cache: off (default), balanced or fast
  --no-cfg-batch    run the unconditional pass as a second forward
  --image PATH      image-to-image input (.png, .ppm P6 or .pgm P5); omit for
                    text-to-image
  --strength F      SDEdit strength in (0, 1], default 0.75 with --image;
                    1.0 is plain text-to-image
  --mask PATH       inpainting mask (.png gray/RGB or .pgm/.ppm; white >= 128
                    regenerates, black < 128 is kept); requires --image
  --out PATH        output image: .png or .ppm (required)
  -h, --help        show this help
")
  (newline))

(define %spec
  '(("model" #t) ("prompt" #t) ("negative" #t) ("size" #t) ("steps" #t)
    ("cfg" #t) ("seed" #t) ("quant" #t) ("cache" #t) ("no-cfg-batch" #f)
    ("image" #t) ("strength" #t) ("mask" #t) ("out" #t)))

(define (parse-size text)
  (let* ((sep (or (string-index text #\x) (string-index text #\X)))
         (w (and sep (string->number (substring text 0 sep))))
         (h (and sep (string->number
                      (substring text (+ sep 1) (string-length text))))))
    (unless (and (integer? w) (exact? w) (integer? h) (exact? h)
                 (> w 0) (> h 0) (zero? (modulo w 16)) (zero? (modulo h 16)))
      (die "--size expects WIDTHxHEIGHT with positive multiples of 16, got: ~a"
           text))
    (values w h)))

(define (write-ppm path rgb width height)
  "Write an RGB image to a binary PPM (P6) file.

Args:
  path: the file to write, overwritten if it exists.
  rgb: the pixels as a bytevector of width*height*3 bytes, RGB order.
  width: the image width in pixels.
  height: the image height in pixels.
Returns: unspecified.
PyTorch: none"
  (call-with-output-file path
    (lambda (port)
      (display (format #f "P6\n~a ~a\n255\n" width height) port)
      (put-bytevector port rgb))))

(define (write-image out rgb width height)
  (ensure-dir! (parent-dir out))
  (cond
   ((ends-with? out ".ppm") (write-ppm out rgb width height))
   ((ends-with? out ".png") (write-png out rgb width height))
   (else (die "--out must end in .png or .ppm: ~a" out))))

(define (run argv)
  "Run the image subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "image")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model-path (require-option opts "model" "image model directory"))
             (prompt (opt-string opts "prompt" ""))
             (negative (opt-string opts "negative" ""))
             (size (opt-string opts "size" "512x512"))
             (steps (opt-integer opts "steps" 20))
             (cfg (opt-number opts "cfg" 3.0))
             (seed (opt-integer opts "seed" 0))
             (quant (opt-string opts "quant" "q8_0"))
             (cache (opt-string opts "cache" "off"))
             (image-path (opt-value opts "image"))
             (mask-path (opt-value opts "mask"))
             (strength-opt (opt-value opts "strength"))
             (out (require-option opts "out" "output image (.png or .ppm)")))
        (unless (>= steps 1)
          (die "--steps must be at least 1"))
        (unless (and (real? cfg) (finite? cfg))
          (die "--cfg must be a finite number"))
        (unless (member quant '("q8_0" "q4_k" "q4_0"))
          (die "--quant must be q8_0, q4_k or q4_0"))
        (unless (member cache '("off" "balanced" "fast"))
          (die "--cache must be off, balanced or fast"))
        (when (and mask-path (not image-path))
          (die "--mask requires --image"))
        (when (and strength-opt (not image-path))
          (die "--strength requires --image"))
        (let ((strength (if strength-opt
                            (or (string->number strength-opt) #f)
                            0.75)))
          (unless (and (real? strength) (finite? strength)
                       (> strength 0) (<= strength 1))
            (die "--strength must be in (0, 1], got: ~a"
                 (or strength-opt strength)))
          (let ((image (and image-path (read-image-file image-path)))
                (mask (and mask-path (read-image-file mask-path))))
            (call-with-values (lambda () (parse-size size))
              (lambda (width height)
            ;; The format, cache and CFG-batch policy are read by the library
            ;; from the environment when the model loads and when it runs.
            (setenv "SONICBOOM_MOSS_QUANT" quant)
            (setenv "SONICBOOM_MOSS_STEP_CACHE" cache)
            (setenv "SONICBOOM_MOSS_CFG_BATCH"
                    (if (opt-value opts "no-cfg-batch") "0" "1"))
            (unless (eq? 'image (detect-model-kind model-path))
              (die "~a is not an image model" model-path))
            (let* ((model (load-image-model model-path))
                   (images (dynamic-wind
                             (lambda () #t)
                             (lambda ()
                               (generate-images
                                model
                                #:prompt prompt
                                #:negative negative
                                #:width width #:height height
                                #:steps steps
                                #:guidance cfg
                                #:seed seed
                                #:batch 1
                                #:image image
                                #:mask mask
                                #:strength strength
                                #:progress (lambda (image step total)
                                            (format (current-error-port)
                                                    "image: step ~a/~a~%"
                                                    step total)
                                            #t)))
                             (lambda () (free-image-model! model)))))
              (unless (= (length images) 1)
                (die "expected one image, got ~a" (length images)))
              (let ((img (car images)))
                (write-image out (caddr img) (car img) (cadr img))
                (format #t "wrote ~a (~ax~a)~%" out (car img) (cadr img))))))))))))