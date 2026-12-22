;;; SonicBoom command line — `boom foley'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Synthesize Foley sound effects from a video (V2A) or a text prompt (T2A)
;;; with a native MMAudio medium_44k model through the C ABI (boom_foley_*).
;;; Video frames are decoded with ffmpeg/ffprobe to RGB plus presentation
;;; timestamps and passed as raw bytes; the WAV is written by the library.
;;; --mux-out copies the original video stream with ffmpeg `-c:v copy' and
;;; muxes the synthesized audio.

(define-module (sonicboom cli foley)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (ice-9 popen)
  #:use-module (ice-9 rdelim)
  #:use-module (ice-9 binary-ports)
  #:use-module (rnrs bytevectors)
  #:use-module (system foreign)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom ffi)
  #:export (run help))

(define (help)
  "Print the foley usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom foley --model DIR --out-wav FILE [options]

Synthesize mono 44.1 kHz Foley sound effects with a native MMAudio
medium_44k model. With --video the audio is conditioned on the video
(video-to-audio, V2A); without it the prompt drives text-to-audio (T2A).
The output is deterministic for a fixed seed and inputs.

Options:
  --model DIR           MMAudio model directory (required)
  --video PATH          input video for V2A (decoded with ffmpeg/ffprobe)
  --prompt TEXT         text prompt (default: empty)
  --negative-prompt TEXT
                        CFG negative prompt (default:
                        \"speech, talking, vocals, singing, music\";
                        empty string disables negative conditioning)
  --duration S          requested duration in seconds (default: 8.0 for T2A,
                        the full video duration for V2A)
  --seed N              noise seed (default 42)
  --out-wav PATH        output 16-bit PCM WAV (required)
  --mux-out PATH        mux the audio into --video, copying the video stream
                        with ffmpeg -c:v copy (V2A only)
  -h, --help            show this help
")
  (newline))

(define %spec
  '(("model" #t) ("video" #t) ("prompt" #t) ("negative-prompt" #t)
    ("duration" #t) ("seed" #t) ("out-wav" #t) ("mux-out" #t)))

;; Single-quote a path for the shell.
(define (shell-quote path)
  (string-append "'" (string-join (string-split path #\') "'\\''") "'"))

;; Probe width/height of the first video stream with ffprobe.
(define (probe-video-size path)
  (let* ((port (catch #t
                  (lambda ()
                    (open-input-pipe
                     (format #f "ffprobe -v error -select_streams v:0 \
-show_entries stream=width,height -of csv=p=0:s=x ~a"
                             (shell-quote path))))
                  (lambda args #f))))
    (unless port (die "ffprobe is required to read ~a" path))
    (let ((line (read-line port)))
      (close-pipe port)
      (let* ((parts (and line (string-split (string-trim-both line) #\x)))
             (w (and parts (string->number (car parts))))
             (h (and parts (pair? (cdr parts))
                     (string->number (cadr parts)))))
        (unless (and w h (> w 0) (> h 0))
          (die "cannot determine video dimensions of ~a" path))
        (values w h)))))

;; Per-frame presentation timestamps in seconds from ffprobe.
(define (probe-frame-times path)
  (let* ((port (catch #t
                  (lambda ()
                    (open-input-pipe
                     (format #f "ffprobe -v error -select_streams v:0 \
-show_entries frame=pts_time -of csv=p=0 ~a"
                             (shell-quote path))))
                  (lambda args #f))))
    (unless port (die "ffprobe is required to read ~a" path))
    (let loop ((times '()))
      (let ((line (read-line port)))
        (if (eof-object? line)
            (begin
              (close-pipe port)
              (let ((ts (reverse times)))
                (unless (pair? ts)
                  (die "no video frames found in ~a" path))
                ts))
            (let* ((trim (string-trim-both line))
                   (comma (string-index trim #\,))
                   (field (if comma (substring trim 0 comma) trim))
                   (t (string->number field)))
              (loop (if t (cons (exact->inexact t) times) times))))))))

;; Decode every video frame to RGB HWC bytes and return (w h times bytevector).
(define (decode-video path)
  (call-with-values (lambda () (probe-video-size path))
    (lambda (w h)
      (let* ((times (probe-frame-times path))
             (nframes (length times))
             (tmp (format #f "/tmp/boom-foley-~a-~a.rgb"
                          (getpid) (car (gettimeofday))))
             (st (catch 'system-error
                   (lambda ()
                     (system* "ffmpeg" "-y" "-loglevel" "error"
                              "-i" path "-map" "0:v:0"
                              "-fps_mode" "passthrough"
                              "-f" "rawvideo" "-pix_fmt" "rgb24" tmp))
                   (lambda args #f))))
        (unless (and (integer? st) (= st 0))
          (die "ffmpeg failed to decode ~a" path))
        (let* ((expected (* w h nframes 3))
               (bytes (call-with-input-file tmp get-bytevector-all)))
          (catch 'system-error (lambda () (delete-file tmp))
            (lambda args #f))
          (unless (and (bytevector? bytes)
                       (= (bytevector-length bytes) expected))
            (die "~a decoded to ~a bytes, expected ~a (~a frames of ~ax~a)"
                 path
                 (if (bytevector? bytes) (bytevector-length bytes) 0)
                 expected nframes w h))
          (values w h times bytes))))))

;; boom_foley_options as a native-layout bytevector (x86-64; see capi.h).
(define (make-options-bv prompt-ptr neg-ptr duration seed)
  (let ((bv (make-bytevector 48 0)))
    (bytevector-u64-native-set! bv 0 48)          ; struct_size
    (bytevector-u64-native-set! bv 8
                                (pointer-address prompt-ptr))
    (bytevector-u64-native-set! bv 16
                                (pointer-address neg-ptr))
    (bytevector-ieee-double-native-set! bv 24 duration)
    (bytevector-s64-native-set! bv 32 seed)
    (bytevector-s32-native-set! bv 40 25)         ; num_steps
    (bytevector-ieee-single-native-set! bv 44 4.5) ; cfg_strength
    bv))

;; boom_foley_video as a native-layout bytevector (x86-64; see capi.h).
(define (make-video-bv rgb-ptr width height nframes times-ptr)
  (let ((bv (make-bytevector 40 0)))
    (bytevector-u64-native-set! bv 0 40)          ; struct_size
    (bytevector-u64-native-set! bv 8
                                (pointer-address rgb-ptr))
    (bytevector-u32-native-set! bv 16 width)
    (bytevector-u32-native-set! bv 20 height)
    (bytevector-u32-native-set! bv 24 nframes)
    (bytevector-u64-native-set! bv 32
                                (pointer-address times-ptr))
    bv))

(define (run argv)
  "Run the foley subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "foley")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model-path (require-option opts "model" "MMAudio model directory"))
             (video-path (opt-string opts "video" #f))
             (prompt (opt-string opts "prompt" ""))
             (negative (opt-string opts "negative-prompt"
                                   "speech, talking, vocals, singing, music"))
             (duration (exact->inexact (opt-number opts "duration" 0)))
             (seed (opt-integer opts "seed" 42))
             (out-wav (require-option opts "out-wav" "output WAV path"))
             (mux-out (opt-string opts "mux-out" #f)))
        (when (< duration 0.0)
          (die "--duration must be non-negative: ~a" duration))
        (when (and mux-out (not video-path))
          (die "--mux-out requires --video"))
        (unless (file-exists? model-path)
          (die "model directory does not exist: ~a" model-path))
        (when (and video-path (not (file-exists? video-path)))
          (die "video does not exist: ~a" video-path))
        (ensure-dir! (parent-dir out-wav))
        (when mux-out (ensure-dir! (parent-dir mux-out)))
        (let* ((model-slot (make-slot))
               (err-slot (make-slot)))
          (let ((st ((proc 'boom_foley_model_load) (string->pointer model-path)
                     (slot-ptr model-slot) (slot-ptr err-slot))))
            (sb-check! st err-slot "boom foley"))
          (let ((model (slot-ref model-slot)))
            (dynamic-wind
              (lambda () #t)
              (lambda ()
                (let* ((prompt-ptr (string->pointer prompt))
                       (neg-ptr (string->pointer negative))
                       (opt-bv (make-options-bv prompt-ptr neg-ptr duration seed))
                       (stats-bv (make-bytevector 40 0))
                       (video-bv #f)
                       (times-bv #f)
                       (rgb-bv #f))
                  (bytevector-u64-native-set! stats-bv 0 40)
                  (when video-path
                    (call-with-values (lambda () (decode-video video-path))
                      (lambda (w h times rgb)
                        (set! rgb-bv rgb)
                        (set! times-bv (make-bytevector (* 8 (length times)) 0))
                        (let loop ((i 0) (rest times))
                          (unless (null? rest)
                            (bytevector-ieee-double-native-set!
                             times-bv (* i 8) (car rest))
                            (loop (+ i 1) (cdr rest))))
                        (set! video-bv
                              (make-video-bv (bytevector->pointer rgb)
                                             w h (length times)
                                             (bytevector->pointer times-bv))))))
                  (let* ((st ((proc 'boom_foley_generate_wav)
                              model
                              (if video-bv
                                  (bytevector->pointer video-bv)
                                  %null-pointer)
                              (bytevector->pointer opt-bv)
                              (string->pointer out-wav)
                              (bytevector->pointer stats-bv)
                              (slot-ptr err-slot))))
                    (sb-check! st err-slot "boom foley"))
                  ;; Keep the backing buffers and foreign strings alive across the
                  ;; C call.
                  (if (and prompt-ptr neg-ptr opt-bv stats-bv
                           (or (not video-path) (and video-bv times-bv rgb-bv)))
                      #t #f)
                  (let ((samples (bytevector-u64-native-ref stats-bv 32))
                        (rate (bytevector-u32-native-ref stats-bv 24))
                        (secs (bytevector-ieee-double-native-ref stats-bv 8))
                        (peak (bytevector-u64-native-ref stats-bv 16))
                        (cuda (bytevector-u32-native-ref stats-bv 28)))
                    (format #t
                            "wrote ~a (~a samples, ~a Hz, ~,3f s audio, ~,2f s wall, peak ~,1f MiB device, ~a)~%"
                            out-wav samples rate
                            (if (> rate 0) (/ (exact->inexact samples) rate) 0.0)
                            secs (/ (exact->inexact peak) (* 1024.0 1024.0))
                            (if (= cuda 1) "CUDA" "CPU"))
                    (when mux-out
                      (let ((mst (catch 'system-error
                                   (lambda ()
                                     (system* "ffmpeg" "-y" "-loglevel" "error"
                                              "-i" video-path "-i" out-wav
                                              "-map" "0:v:0" "-map" "1:a:0"
                                              "-c:v" "copy" "-c:a" "aac"
                                              mux-out))
                                   (lambda args #f))))
                        (unless (and (integer? mst) (= mst 0))
                          (die "ffmpeg mux failed (~a)" mst))
                        (format #t "muxed ~a~%" mux-out))))))
              (lambda ()
                ((proc 'boom_foley_model_free) model)))))))))
