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
  #:use-module (ice-9 rdelim)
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
  --prompts-file P  batch mode: read one prompt per non-empty line and
                    generate one image per prompt on the same resident model;
                    --out must end in .png or .ppm and gets -NNNN inserted
                    before the extension; prompt i uses seed + i
  --negative TEXT   negative prompt for classifier-free guidance (default: empty)
  --size WxH        image size, multiples of 16 (default 512x512)
  --steps N         denoising steps (default 20)
  --cfg X           classifier-free guidance scale (default 3.0)
  --seed N          noise seed (default 0)
  --quant F         body weight format: q8_0 (default), q4_k or q4_0
  --lora PATH[:S]   stack a LoRA adapter (repeatable; default scale 1.0;
                    scale 0 disables that adapter)
  --step-cache T    cross-step residual cache: off (default), balanced or fast
  --cache T         alias for --step-cache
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
  '(("model" #t) ("prompt" #t) ("prompts-file" #t) ("negative" #t)
    ("size" #t) ("steps" #t)
    ("cfg" #t) ("seed" #t) ("quant" #t) ("lora" #t)
    ("step-cache" #t) ("cache" #t)
    ("no-cfg-batch" #f)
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

(define (parse-lora text)
  "Parse a --lora PATH[:SCALE] argument.

The scale suffix is recognized only when the text after the last colon parses
as a number; otherwise the whole argument is the path and the scale is 1.0.
Returns: a (path . scale) pair."
  (let* ((len (string-length text))
         (sep (string-index-right text #\:))
         (scale-text (and sep (substring text (+ sep 1) len)))
         (parsed (and scale-text (string->number scale-text)))
         (has-scale (and sep parsed))
         (path (if has-scale (substring text 0 sep) text))
         (scale (if has-scale parsed 1.0)))
    (when (string-null? path)
      (die "--lora path must not be empty: ~a" text))
    (unless (and (real? scale) (finite? scale))
      (die "--lora scale must be a finite number: ~a" text))
    (unless (file-exists? path)
      (die "--lora file not found: ~a" path))
    (cons path (exact->inexact scale))))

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

(define (read-prompts-file path)
  "Read prompts from PATH, one prompt per non-empty line.

Args:
  path: the prompts file, UTF-8 text.
Returns: a list of prompt strings.
PyTorch: none"
  (call-with-input-file path
    (lambda (port)
      (let loop ((prompts '()))
        (let ((line (read-line port)))
          (if (eof-object? line)
              (reverse prompts)
              (let ((trimmed (string-trim-both line)))
                (loop (if (string-null? trimmed)
                          prompts
                          (cons trimmed prompts))))))))))

(define (batch-output-path out index)
  "Derive the output path of batch image INDEX from OUT.

OUT ends in .png or .ppm and gets -NNNN inserted before the extension.
Args:
  out: the base output path.
  index: the 1-based image index.
Returns: the per-image output path.
PyTorch: none"
  (let ((ext (cond ((ends-with? out ".png") ".png")
                   ((ends-with? out ".ppm") ".ppm")
                   (else #f))))
    (unless ext
      (die "--prompts-file requires --out ending in .png or .ppm: ~a" out))
    (format #f "~a-~4,'0d~a"
            (substring out 0 (- (string-length out) (string-length ext)))
            index ext)))

(define (run-prompts model prompts image mask strength negative
                     width height steps cfg seed batch?)
  "Generate one image per prompt on MODEL, reusing the resident session.

Args:
  model: a loaded image-model handle.
  prompts: list of prompt strings.
  image, mask, strength, negative, width, height, steps, cfg, seed: request
    settings shared by every prompt; prompt i uses seed + i.
  batch?: #t prints the batch-indexed progress prefix.
Returns: list of generated (width height rgb-bytevector) images.
PyTorch: none"
  (let ((total (length prompts)))
    (let loop ((rest prompts) (idx 1) (acc '()))
      (if (null? rest)
          (reverse acc)
          (let* ((progress
                  (if batch?
                      (lambda (image step total-steps)
                        (format (current-error-port)
                                "image ~a/~a: step ~a/~a~%"
                                idx total step total-steps)
                        #t)
                      (lambda (image step total-steps)
                        (format (current-error-port)
                                "image: step ~a/~a~%"
                                step total-steps)
                        #t)))
                 (one (generate-images
                       model
                       #:prompt (car rest)
                       #:negative negative
                       #:width width #:height height
                       #:steps steps
                       #:guidance cfg
                       #:seed (+ seed (- idx 1))
                       #:batch 1
                       #:image image
                       #:mask mask
                       #:strength strength
                       #:progress progress)))
            (loop (cdr rest) (+ idx 1) (cons (car one) acc)))))))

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
             (prompts-file (opt-value opts "prompts-file"))
             (negative (opt-string opts "negative" ""))
             (size (opt-string opts "size" "512x512"))
             (steps (opt-integer opts "steps" 20))
             (cfg (opt-number opts "cfg" 3.0))
             (seed (opt-integer opts "seed" 0))
             (quant (opt-string opts "quant" "q8_0"))
             (loras (map parse-lora
                         (filter-map (lambda (entry)
                                       (and (string=? (car entry) "lora")
                                            (cdr entry)))
                                     opts)))
             (step-cache (opt-value opts "step-cache"))
             (cache-opt (opt-value opts "cache"))
             (cache (or (or step-cache cache-opt) "off"))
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
        (when (and step-cache cache-opt
                   (not (string=? step-cache cache-opt)))
          (die "--step-cache and --cache disagree"))
        (unless (member cache '("off" "balanced" "fast"))
          (die "--step-cache must be off, balanced or fast"))
        (when (and mask-path (not image-path))
          (die "--mask requires --image"))
        (when (and strength-opt (not image-path))
          (die "--strength requires --image"))
        (when (and prompts-file (not (string-null? prompt)))
          (die "--prompts-file cannot be combined with --prompt"))
        (when (and prompts-file (not (file-exists? prompts-file)))
          (die "--prompts-file not found: ~a" prompts-file))
        (let* ((batch? (and prompts-file #t))
               (prompts (if batch?
                            (read-prompts-file prompts-file)
                            (list prompt))))
          (when (and batch? (null? prompts))
            (die "--prompts-file contains no prompts: ~a" prompts-file))
          (let* ((out-paths
                  (if batch?
                      (begin
                        ;; Validate the output extension before any model work.
                        (batch-output-path out 1)
                        (map (lambda (i) (batch-output-path out (+ i 1)))
                             (iota (length prompts))))
                      (list out)))
                 (strength (if strength-opt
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
              (let* ((model (load-image-model model-path #:loras loras))
                     (images (dynamic-wind
                               (lambda () #t)
                               (lambda ()
                                 (run-prompts model prompts image mask
                                              strength negative
                                              width height steps cfg seed
                                              batch?))
                               (lambda () (free-image-model! model)))))
                (unless batch?
                  (unless (= (length images) 1)
                    (die "expected one image, got ~a" (length images))))
                (for-each
                 (lambda (img path)
                   (write-image path (caddr img) (car img) (cadr img))
                   (format #t "wrote ~a (~ax~a)~%" path
                           (car img) (cadr img)))
                 images out-paths)))))))))))
