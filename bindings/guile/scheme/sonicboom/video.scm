;;; SonicBoom — Guile binding: video generation
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The (sonicboom video) module binds the Wan2.2-TI2V-5B C ABI (capi.h
;;; boom_video_*) through (sonicboom ffi), the only path Guile uses to reach
;;; libsonicboom.so:
;;;
;;;   Guile → (sonicboom video) → (sonicboom ffi) → libsonicboom.so
;;;
;;; One opaque model handle (load-video-model / free-video-model!), one
;;; generation call for text-to-video and image-to-video that returns the
;;; frames as (width height rgb-bytevector) and generation statistics. The
;;; model directory is the Wan2.2-TI2V-5B root (config.json,
;;; diffusion_pytorch_model.safetensors.index.json,
;;; models_t5_umt5-xxl-enc-bf16.pth, Wan2.2_VAE.pth and
;;; google/umt5-xxl/tokenizer.json).

(define-module (sonicboom video)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom error)
  #:use-module (system foreign)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 optargs)
  #:export (load-video-model free-video-model! video-model-arch
            generate-video))

;;; --- errors -----------------------------------------------------------------

;; Free (and NULL) whatever error an expected non-OK status left in ERR.
(define (discard-error! err) (capture-error err))

;; A call the compiler cannot drop, used to keep foreign pointer objects
;; alive: the request bytevector holds only raw addresses, so the pointer
;; objects themselves must still be referenced after the C call returns.
(define (keep! . objects) (if (null? objects) #f #t))

;;; --- model ------------------------------------------------------------------

(define* (load-video-model dir #:key (lora #f) (lora-high #f) (lora-low #f)
                           (lora-scale 1.0) (low-noise-only #f))
  "Load a video-generation model directory, optionally applying LoRA.

The directory is a Wan2.2-TI2V-5B or T2V-A14B model root, holding config.json,
the diffusion weights (safetensors index or GGUF experts), the text encoder,
Wan2.2_VAE.pth and google/umt5-xxl/tokenizer.json.
Args:
  dir: the model directory.
  lora: #f, or a LoRA path. For TI2V-5B a .safetensors file is merged into the
        DiT F32 weights on the host before quantization. For T2V-A14B it is
        applied at runtime low-rank to the quantized experts; a directory
        with one high-noise and one low-noise .safetensors is auto-paired,
        and a single file is used for both experts.
  lora-high, lora-low: #f, or explicit high-noise and low-noise A14B LoRA
        .safetensors paths (must be given together, and not with lora).
  lora-scale: multiplier for the LoRA delta (default 1.0).
  low-noise-only: when true, load only the A14B low-noise expert for video
        latent refinement (HighNoise is never opened); lora or lora-low names
        the optional low-noise adapter.
Returns: an opaque video-model handle.
PyTorch: none
Note: Video diffusion inference is not part of PyTorch's core library."
  (let* ((model-slot (make-slot))
         (err-slot (make-slot))
         (both (and lora-high lora-low))
         (st (cond
              (low-noise-only
               (when (or lora-high (and lora lora-low))
                 (raise-sonicboom-error
                  BOOM_ERR_BINDING 'binding
                  "load-video-model: low-noise-only accepts one low-noise LoRA path"))
               ((proc 'boom_video_model_load_refine) (string->pointer dir)
                (if (or lora lora-low)
                    (string->pointer (or lora lora-low))
                    %null-pointer)
                (exact->inexact lora-scale)
                (slot-ptr model-slot) (slot-ptr err-slot)))
              ((and (or lora-high lora-low) (not both))
               (raise-sonicboom-error
                BOOM_ERR_BINDING 'binding
                "load-video-model: lora-high and lora-low must be given together"))
              (both
               ((proc 'boom_video_model_load_loras) (string->pointer dir)
                (string->pointer lora-high) (string->pointer lora-low)
                (exact->inexact lora-scale)
                (slot-ptr model-slot) (slot-ptr err-slot)))
              (lora
               ((proc 'boom_video_model_load_lora) (string->pointer dir)
                (string->pointer lora) (exact->inexact lora-scale)
                (slot-ptr model-slot) (slot-ptr err-slot)))
              (else
               ((proc 'boom_video_model_load) (string->pointer dir)
                (slot-ptr model-slot) (slot-ptr err-slot))))))
    (sb-check! st err-slot "load-video-model")
    (slot-ref model-slot)))

(define (free-video-model! model)
  "Release a video-model handle.

Idempotent: NULL and an already-released handle are no-ops. A generation in
flight holds the model, so the pipeline is destroyed after it returns.
Args:
  model: a video-model handle from load-video-model.
Returns: unspecified.
PyTorch: none"
  ((proc 'boom_video_model_free) model))

;; The architecture name, two-call sizing like image-model-arch: the sizing
;; call fills the length (no NUL) and reports BOOM_ERR_BINDING.
(define (video-model-arch model)
  "The video model's architecture name.

Args:
  model: a video-model handle.
Returns: \"wan2.2-ti2v-5b\", \"wan2.2-t2v-a14b\" or \"wan2.2-i2v-a14b\" for the loaded model.
PyTorch: none"
  (let* ((len-slot (make-bytevector 8 0))       ; size_t
         (err-slot (make-slot)))
    (let ((st ((proc 'boom_video_model_arch) model %null-pointer 0
               (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "video-model-arch"))
      (discard-error! err-slot))
    (let* ((m (bytevector-u64-native-ref len-slot 0))
           (out (make-bytevector (+ m 1) 0))    ; +1 for the NUL terminator
           (st ((proc 'boom_video_model_arch) model (bytevector->pointer out)
                (+ m 1) (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (sb-check! st err-slot "video-model-arch")
      (pointer->string (bytevector->pointer out)))))

;;; --- generation -------------------------------------------------------------

;; boom_video_request as a native-layout bytevector (x86-64; see capi.h):
;;   struct_size size_t@0, prompt ptr@8, negative_prompt ptr@16,
;;   image_rgb ptr@24, image_width u32@32, image_height u32@36,
;;   width u32@40, height u32@44, frames u32@48, steps u32@52,
;;   guide_scale f32@56, shift f32@60, seed u64@64, refine_rgb ptr@72,
;;   refine_width u32@80, refine_height u32@84, refine_frames u32@88,
;;   strength f32@92  -> 96 bytes.
(define (make-video-request-bv prompt-ptr negative-ptr image-ptr
                               image-width image-height
                               width height frames steps
                               guidance shift seed
                               refine-ptr refine-width refine-height
                               refine-frames strength)
  (let ((bv (make-bytevector 96 0)))
    (bytevector-u64-native-set! bv 0 96)
    (bytevector-u64-native-set! bv 8 (pointer-address prompt-ptr))
    (bytevector-u64-native-set! bv 16
                                (if negative-ptr
                                    (pointer-address negative-ptr)
                                    0))
    (bytevector-u64-native-set! bv 24
                                (if image-ptr
                                    (pointer-address image-ptr)
                                    0))
    (bytevector-u32-native-set! bv 32 image-width)
    (bytevector-u32-native-set! bv 36 image-height)
    (bytevector-u32-native-set! bv 40 width)
    (bytevector-u32-native-set! bv 44 height)
    (bytevector-u32-native-set! bv 48 frames)
    (bytevector-u32-native-set! bv 52 steps)
    (bytevector-ieee-single-native-set! bv 56 (exact->inexact guidance))
    (bytevector-ieee-single-native-set! bv 60 (exact->inexact shift))
    (bytevector-u64-native-set! bv 64 seed)
    (bytevector-u64-native-set! bv 72
                                (if refine-ptr
                                    (pointer-address refine-ptr)
                                    0))
    (bytevector-u32-native-set! bv 80 refine-width)
    (bytevector-u32-native-set! bv 84 refine-height)
    (bytevector-u32-native-set! bv 88 refine-frames)
    (bytevector-ieee-single-native-set! bv 92 (exact->inexact strength))
    bv))

;; The C progress callback returns non-zero to cancel; the Scheme procedure
;; returns #f to cancel. An exception must not unwind through the C decoder's
;; frame, so it is caught here, remembered in FAIL! and turned into a cancel;
;; generate-video re-throws it after boom_video_generate returns. Keep the
;; returned pointer referenced for the duration of the call.
(define (make-progress-callback progress fail!)
  (and progress
       (procedure->pointer int
         (lambda (user step total)
           (catch #t
             (lambda ()
               (if (eq? #f (progress step total)) 1 0))
             (lambda (key . args)
               (fail! (cons key args))
               1)))
         (list '* uint32 uint32))))

(define* (generate-video model
                         #:key
                         (prompt "")
                         (negative #f)
                         (image #f)
                         (refine-video #f)
                         (strength 0.45)
                         (width 832)
                         (height 480)
                         (frames 33)
                         (steps 20)
                         (guidance 5.0)
                         (shift 5.0)
                         (seed 0)
                         (progress #f))
  "Generate a video from a prompt, or from an image and a prompt.

Without image the request is text-to-video and width/height are the output
size, both multiples of 32. With image it is image-to-video: image is
(width height rgb-bytevector) with RGB HWC pixels, width*height is the
maximum output pixel area and the output geometry keeps the image aspect
ratio (multiples of 32).
Args:
  model: a video-model handle.
  prompt: the text prompt.
  negative: the negative prompt used by classifier-free guidance; #f uses
            the pipeline's default negative prompt.
  image: #f for text-to-video, or (width height rgb-bytevector) for
         image-to-video.
  refine-video: #f, or (width height frames rgb-bytevector) for pure-video
         latent refinement. Mutually exclusive with image.
  strength: refinement starting sigma in (0, 1]; 0.45 by default (recommended 0.40-0.60).
  width, height: the output size for text-to-video, or the maximum pixel
                 area for image-to-video; 832 by 480 by default.
  frames: the number of output frames, >= 1 and 1 mod 4 (e.g. 17, 33, 49);
          33 by default.
  steps: the number of denoising steps; 20 by default.
  guidance: the classifier-free guidance scale; 5.0 by default.
  shift: the flow-schedule shift; 5.0 by default.
  seed: the noise seed; 0 by default. The same request is reproducible.
  progress: a procedure (step total-steps) called after each denoising step;
            returning #f cancels the generation, which signals a
            &sonicboom-error of kind 'cancelled.
Returns: two values. The first is a list of (width height rgb-bytevector),
one per frame, RGB channels with 8 bits each in display order. The second is
an alist of generation statistics: width, height, frames, forwards,
node-dispatches, clo, text-seconds, sample-seconds, decode-seconds,
vae-tile-count and vae-peak-device-bytes.
PyTorch: none"
  (let* ((img-width 0)
         (img-height 0)
         (img-bv (and image (caddr image)))
         (img-ptr (and image
                       (begin
                         (unless (and (list? image) (= (length image) 3)
                                      (integer? (car image))
                                      (integer? (cadr image))
                                      (bytevector? (caddr image))
                                      (>= (bytevector-length (caddr image))
                                          (* (car image) (cadr image) 3)))
                           (raise-sonicboom-error
                            BOOM_ERR_BINDING 'binding
                            "generate-video: image must be (width height rgb-bytevector)"))
                         (set! img-width (car image))
                         (set! img-height (cadr image))
                         (bytevector->pointer (caddr image)))))
         (ref-width 0)
         (ref-height 0)
         (ref-frames 0)
         (ref-bv (and refine-video (cadddr refine-video)))
         (ref-ptr (and refine-video
                       (begin
                         (when image
                           (raise-sonicboom-error
                            BOOM_ERR_BINDING 'binding
                            "generate-video: refine-video conflicts with image"))
                         (unless (and (list? refine-video)
                                      (= (length refine-video) 4)
                                      (integer? (car refine-video))
                                      (integer? (cadr refine-video))
                                      (integer? (caddr refine-video))
                                      (bytevector? (cadddr refine-video))
                                      (> (car refine-video) 0)
                                      (> (cadr refine-video) 0)
                                      (> (caddr refine-video) 0)
                                      (= (bytevector-length
                                          (cadddr refine-video))
                                         (* (car refine-video)
                                            (cadr refine-video)
                                            (caddr refine-video) 3)))
                           (raise-sonicboom-error
                            BOOM_ERR_BINDING 'binding
                            "generate-video: refine-video must be (width height frames rgb-bytevector)"))
                         (set! ref-width (car refine-video))
                         (set! ref-height (cadr refine-video))
                         (set! ref-frames (caddr refine-video))
                         (bytevector->pointer (cadddr refine-video)))))
         (prompt-ptr (string->pointer prompt))
         (negative-ptr (and negative (string->pointer negative)))
         (req (make-video-request-bv prompt-ptr negative-ptr img-ptr
                                     img-width img-height
                                     width height frames steps
                                     guidance shift seed
                                     ref-ptr ref-width ref-height
                                     ref-frames strength))
         (failure #f)
         (cb (make-progress-callback progress
                                     (lambda (f) (set! failure f))))
         (bytes-slot (make-bytevector 8 0))
         (ow-slot (make-bytevector 4 0))
         (oh-slot (make-bytevector 4 0))
         (of-slot (make-bytevector 4 0))
         (err-slot (make-slot)))
    ;; Two-call sizing: the resolved output geometry and byte count depend
    ;; only on the request and the loaded model.
    (let ((st ((proc 'boom_video_generate) model (bytevector->pointer req)
               %null-pointer %null-pointer %null-pointer 0
               (bytevector->pointer bytes-slot)
               (bytevector->pointer ow-slot)
               (bytevector->pointer oh-slot)
               (bytevector->pointer of-slot)
               %null-pointer (slot-ptr err-slot))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "generate-video"))
      (discard-error! err-slot))
    (let* ((n (bytevector-u64-native-ref bytes-slot 0))
           (rgb (make-bytevector n 0))
           (stats (make-bytevector 80 0)))
      (bytevector-u64-native-set! stats 0 80)
      (let ((st ((proc 'boom_video_generate) model (bytevector->pointer req)
                 (if cb cb %null-pointer) %null-pointer
                 (bytevector->pointer rgb) n
                 (bytevector->pointer bytes-slot)
                 (bytevector->pointer ow-slot)
                 (bytevector->pointer oh-slot)
                 (bytevector->pointer of-slot)
                 (bytevector->pointer stats)
                 (slot-ptr err-slot))))
        (if failure
            (apply throw failure)
            (sb-check! st err-slot "generate-video")))
      (let* ((out-width (bytevector-u32-native-ref ow-slot 0))
             (out-height (bytevector-u32-native-ref oh-slot 0))
             (out-frames (bytevector-u32-native-ref of-slot 0))
             (stride (* out-width out-height 3))
             (frame-list
              (let loop ((i (- out-frames 1)) (acc '()))
                (if (< i 0)
                    acc
                    (let ((copy (make-bytevector stride 0)))
                      (bytevector-copy! rgb (* i stride) copy 0 stride)
                      (loop (- i 1)
                            (cons (list out-width out-height copy) acc))))))
             (info
              `((width . ,out-width)
                (height . ,out-height)
                (frames . ,out-frames)
                (forwards . ,(bytevector-u64-native-ref stats 8))
                (node-dispatches . ,(bytevector-u64-native-ref stats 16))
                (vae-tile-count . ,(bytevector-u64-native-ref stats 24))
                (vae-peak-device-bytes . ,(bytevector-u64-native-ref stats 32))
                (clo . ,(bytevector-u32-native-ref stats 52))
                (text-seconds . ,(bytevector-ieee-double-native-ref stats 56))
                (sample-seconds . ,(bytevector-ieee-double-native-ref stats 64))
                (decode-seconds . ,(bytevector-ieee-double-native-ref stats 72)))))
        (keep! prompt-ptr negative-ptr img-bv ref-bv cb stats)
        (values frame-list info)))))
