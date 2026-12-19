;;; SonicBoom command line — `boom video'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Generate a video from a Wan2.2-TI2V-5B diffusion model directory through
;;; the (sonicboom video) binding, which reaches the C ABI (boom_video_*) — no
;;; external tool is launched for generation. Without --image the request is
;;; text-to-video; with --image it is image-to-video and the input may be a
;;; PNG written by `boom image' or a binary PPM (P6). The frames are PNG files
;;; in the output directory; an .mp4 output wraps them with ffmpeg when it is
;;; installed.

(define-module (sonicboom cli video)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 binary-ports)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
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

Generate a video from a Wan2.2-TI2V-5B model directory.  Without --image the
request is text-to-video; with --image it is image-to-video.  The model
directory is recognized from its metadata, not its name.

Options:
  --model DIR       Wan2.2-TI2V-5B model directory (required)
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
  --lora PATH       merge a safetensors LoRA into the DiT weights before quant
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
    ("lora" #t) ("lora-scale" #t)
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

;;; --- input image readers ----------------------------------------------------

(define (u16le bv off)
  (+ (bytevector-u8-ref bv off)
     (* 256 (bytevector-u8-ref bv (+ off 1)))))

(define (u32be bv off)
  (+ (* (bytevector-u8-ref bv off) 16777216)
     (* (bytevector-u8-ref bv (+ off 1)) 65536)
     (* (bytevector-u8-ref bv (+ off 2)) 256)
     (bytevector-u8-ref bv (+ off 3))))

;; A fresh bytevector with the bytes [start, end) of BV.  (rnrs bytevectors)
;; has no three-argument bytevector-copy in Guile 3.
(define (slice-bv bv start end)
  (let* ((n (- end start))
         (out (make-bytevector n 0)))
    (bytevector-copy! bv start out 0 n)
    out))

;; Concatenate a list of bytevectors in order.
(define (concat-bvs bvs)
  (let* ((total (apply + (map bytevector-length bvs)))
         (out (make-bytevector total 0)))
    (let loop ((rest bvs) (off 0))
      (if (null? rest)
          out
          (let ((b (car rest)))
            (bytevector-copy! b 0 out off (bytevector-length b))
            (loop (cdr rest) (+ off (bytevector-length b))))))))

(define (skip-ws-and-comments bv i len)
  (let loop ((i i))
    (cond
     ((>= i len) i)
     ((memv (bytevector-u8-ref bv i) '(9 10 11 12 13 32)) (loop (+ i 1)))
     ((= (bytevector-u8-ref bv i) 35)  ; '#': comment to newline
      (let cl ((j (+ i 1)))
        (if (or (>= j len) (= (bytevector-u8-ref bv j) 10))
            (loop (min (+ j 1) len))
            (cl (+ j 1)))))
     (else i))))

(define (ppm-token bv i len)
  (let ((start (skip-ws-and-comments bv i len)))
    (let loop ((j start))
      (if (or (>= j len)
              (memv (bytevector-u8-ref bv j) '(9 10 11 12 13 32)))
          (values (utf8->string (slice-bv bv start j)) j)
          (loop (+ j 1))))))

;; Binary PPM (P6, 8-bit RGB). Returns (width height rgb-bytevector).
(define (read-ppm path bv)
  (let ((len (bytevector-length bv)))
    (call-with-values (lambda () (ppm-token bv 0 len))
      (lambda (magic i)
        (unless (string=? magic "P6")
          (die "~a: unsupported PPM format ~a (expected P6)" path magic))
        (call-with-values (lambda () (ppm-token bv i len))
          (lambda (ws i2)
            (call-with-values (lambda () (ppm-token bv i2 len))
              (lambda (hs i3)
                (call-with-values (lambda () (ppm-token bv i3 len))
                  (lambda (ms i4)
                    (let ((w (string->number ws))
                          (h (string->number hs))
                          (m (string->number ms)))
                      (unless (and w h m (> w 0) (> h 0) (= m 255))
                        (die "~a: bad PPM header" path))
                      (when (>= i4 len)
                        (die "~a: truncated PPM pixel data" path))
                      (when (memv (bytevector-u8-ref bv i4) '(9 10 11 12 13 32))
                        (set! i4 (+ i4 1)))
                      (let ((need (* w h 3)))
                        (unless (<= (+ i4 need) len)
                          (die "~a: truncated PPM pixel data" path))
                        (let ((rgb (make-bytevector need 0)))
                          (bytevector-copy! bv i4 rgb 0 need)
                          (list w h rgb))))))))))))))

;; A stored-deflate RGB PNG, the format boom_image_write_png writes (8-bit
;; RGB, filter type 0, uncompressed deflate blocks). Returns
;; (width height rgb-bytevector).
(define (read-png path bv)
  (let ((len (bytevector-length bv)))
    (unless (and (>= len 8)
                 (= (bytevector-u8-ref bv 0) 137)
                 (= (bytevector-u8-ref bv 1) 80)
                 (= (bytevector-u8-ref bv 2) 78)
                 (= (bytevector-u8-ref bv 3) 71))
      (die "~a: not a PNG file" path))
    (let ((w #f) (h #f) (idats '()) (off 8))
      (let loop ()
        (when (< off len)
          (let* ((clen (u32be bv off))
                 (type (utf8->string
                        (slice-bv bv (+ off 4) (+ off 8))))
                 (data (+ off 8)))
            (when (> (+ data clen 4) len)
              (die "~a: truncated PNG chunk ~a" path type))
            (cond
             ((string=? type "IHDR")
              (when (< clen 13) (die "~a: short IHDR" path))
              (set! w (u32be bv data))
              (set! h (u32be bv (+ data 4)))
              (unless (and (= (bytevector-u8-ref bv (+ data 8)) 8)
                           (= (bytevector-u8-ref bv (+ data 9)) 2)
                           (= (bytevector-u8-ref bv (+ data 10)) 0)
                           (= (bytevector-u8-ref bv (+ data 11)) 0)
                           (= (bytevector-u8-ref bv (+ data 12)) 0))
                (die "~a: unsupported PNG (need 8-bit RGB, non-interlaced, \
filter method 0)" path)))
             ((string=? type "IDAT")
              (set! idats
                    (cons (slice-bv bv data (+ data clen)) idats)))
             ((string=? type "IEND") (set! off len)))
            (unless (>= off len)
              (set! off (+ data clen 4))
              (loop)))))
      (unless (and w h (> w 0) (> h 0) (pair? idats))
        (die "~a: PNG has no IHDR/IDAT" path))
      (let* ((z (concat-bvs (reverse idats)))
             (zlen (bytevector-length z)))
        (when (< zlen 6)
          (die "~a: truncated PNG image data" path))
        (let ((cmf (bytevector-u8-ref z 0))
              (flg (bytevector-u8-ref z 1)))
          (unless (and (= (logand cmf 15) 8)
                       (zero? (modulo (+ (* cmf 256) flg) 31))
                       (zero? (logand flg 32)))
            (die "~a: unsupported PNG zlib header" path)))
        (let* ((row-bytes (* w 3))
               (expected (* h (+ 1 row-bytes)))
               (raw (make-bytevector expected 0))
               (rawpos 0)
               (off 2))
          (let block-loop ()
            (when (> (+ off 5) zlen)
              (die "~a: truncated PNG deflate block" path))
            (let* ((head (bytevector-u8-ref z off))
                   (btype (logand (ash head -1) 3)))
              (unless (= btype 0)
                (die "~a: compressed PNG is not supported (only the \
stored-deflate PNG written by `boom image')" path))
              (let ((blen (u16le z (+ off 1)))
                    (nlen (u16le z (+ off 3))))
                (unless (= (logand blen 65535)
                           (logand (logxor nlen 65535) 65535))
                  (die "~a: bad PNG deflate block length" path))
                (when (> (+ off 5 blen) zlen)
                  (die "~a: truncated PNG deflate data" path))
                (when (> (+ rawpos blen) expected)
                  (die "~a: PNG raw data is larger than the image" path))
                (bytevector-copy! z (+ off 5) raw rawpos blen)
                (set! rawpos (+ rawpos blen))
                (set! off (+ off 5 blen))
                (unless (odd? head) (block-loop)))))
          (unless (= rawpos expected)
            (die "~a: PNG raw size mismatch" path))
          (let ((rgb (make-bytevector (* w h 3) 0)))
            (let loop ((y 0))
              (when (< y h)
                (let ((f (bytevector-u8-ref raw (* y (+ 1 row-bytes)))))
                  (unless (zero? f)
                    (die "~a: unsupported PNG row filter ~a" path f))
                  (bytevector-copy! raw
                                    (+ (* y (+ 1 row-bytes)) 1)
                                    rgb (* y row-bytes)
                                    row-bytes))
                (loop (+ y 1))))
            (list w h rgb)))))))

(define (read-image-file path)
  (unless (file-exists? path)
    (die "input image does not exist: ~a" path))
  (let ((bv (call-with-input-file path get-bytevector-all))
        (lower (string-downcase path)))
    (cond
     ((ends-with? lower ".ppm") (read-ppm path bv))
     ((ends-with? lower ".png") (read-png path bv))
     (else (die "--image supports .png (from `boom image') and .ppm (P6): ~a"
                path)))))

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
                           "-framerate" "24" "-start_number" "0"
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
        (when (and (not lora) (opt-value opts "lora-scale"))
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