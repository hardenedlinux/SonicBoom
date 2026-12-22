;;; SonicBoom — Guile binding: image generation
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The (sonicboom image) module binds the MOSS-Image C ABI (capi.h
;;; boom_image_*) through (sonicboom ffi), the only path Guile uses to reach
;;; libsonicboom.so:
;;;
;;;   Guile → (sonicboom image) → (sonicboom ffi) → libsonicboom.so
;;;
;;; One opaque model handle (load-image-model / free-image-model!), one
;;; generation call that returns a list of (width height rgb-bytevector), and
;;; the library's own minimal PNG writer. The model directory is the
;;; MOSS-Image root (text_encoder/, transformer/, vae/, tokenizer/).

(define-module (sonicboom image)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom error)
  #:use-module (system foreign)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 optargs)
  #:use-module (json)
  #:export (load-image-model free-image-model! image-model-arch
            image-model-info generate-images write-png write-png-rgba))

;;; --- errors -----------------------------------------------------------------

;; sb-check! comes from (sonicboom ffi): a C ABI failure is a &sonicboom-error
;; with the status, the boom_error_kind and the message. A cancelled generation
;; arrives here with kind 'cancelled.

;; Free (and NULL) whatever error an expected non-OK status left in ERR.
(define (discard-error! err) (capture-error err))

;; A call the compiler cannot drop, used to keep foreign pointer objects
;; alive: the request bytevector holds only raw addresses, so the pointer
;; objects themselves must still be referenced after the C call returns.
(define (keep! . objects) (if (null? objects) #f #t))

;;; --- model ------------------------------------------------------------------

(define* (load-image-model dir #:key (loras '()))
  "Load an image-generation model directory, optionally stacking LoRA adapters.

The directory is the model root, holding text_encoder/, transformer/, vae/
and tokenizer/. The returned handle is a resident session: reuse it across
generate-images calls for consecutive T2I/I2I requests instead of reloading
the model.

LORAS is a list of (path . scale) pairs applied in order over the BF16 DiT
weights; scale defaults to 1.0 at the CLI, and a scale of 0 disables that
adapter (all-zero adapters leave the model byte-identical to no LoRA).
Args:
  dir: the model directory.
  loras: optional list of (lora-safetensors-path . scale) pairs.
Returns: an opaque image-model handle.
PyTorch: none
Note: Diffusion-model inference is not part of PyTorch's core library."
  (let ((model-slot (make-slot))
        (err-slot (make-slot)))
    (if (null? loras)
        (let ((st ((proc 'boom_image_model_load) (string->pointer dir)
                   (slot-ptr model-slot) (slot-ptr err-slot))))
          (sb-check! st err-slot "load-image-model")
          (slot-ref model-slot))
        (let* ((n (length loras))
               (paths-bv (make-bytevector (* 8 n) 0))
               (scales-bv (make-bytevector (* 4 n) 0))
               (path-ptrs
                (map (lambda (entry)
                       (unless (and (pair? entry) (string? (car entry))
                                    (not (string-null? (car entry))))
                         (raise-sonicboom-error
                          BOOM_ERR_BINDING 'binding
                          "load-image-model: each lora must be (path . scale)"))
                       (let ((scale (cdr entry)))
                         (unless (and (real? scale) (finite? scale))
                           (raise-sonicboom-error
                            BOOM_ERR_BINDING 'binding
                            "load-image-model: LoRA scale must be finite")))
                       (string->pointer (car entry)))
                     loras)))
          (let loop ((i 0) (rest loras) (ptrs path-ptrs))
            (unless (null? rest)
              (bytevector-u64-native-set! paths-bv (* i 8)
                                          (pointer-address (car ptrs)))
              (bytevector-ieee-single-native-set!
               scales-bv (* i 4) (exact->inexact (cdar rest)))
              (loop (+ i 1) (cdr rest) (cdr ptrs))))
          (let ((st ((proc 'boom_image_model_load_loras)
                     (string->pointer dir)
                     (bytevector->pointer paths-bv)
                     (bytevector->pointer scales-bv)
                     n
                     (slot-ptr model-slot) (slot-ptr err-slot))))
            (sb-check! st err-slot "load-image-model")
            (keep! path-ptrs loras paths-bv scales-bv)
            (slot-ref model-slot))))))

(define (free-image-model! model)
  "Release an image-model handle.

Idempotent: NULL and an already-released handle are no-ops. A generation in
flight holds the model, so the pipeline is destroyed after it returns. Unlike
the LLM surface there is no session to free first.
Args:
  model: an image-model handle from load-image-model.
Returns: unspecified.
PyTorch: none"
  ((proc 'boom_image_model_free) model))

;; The architecture name, two-call sizing like the LLM surface's model-arch:
;; the sizing call fills the length (no NUL) and reports BOOM_ERR_BINDING.
(define (image-model-arch model)
  "The image model's architecture name.

Args:
  model: an image-model handle.
Returns: \"moss-image\" for the model family this binding supports.
PyTorch: none"
  (let* ((len-slot (make-bytevector 8 0))       ; size_t
         (err-slot (make-slot)))
    (let ((st ((proc 'boom_image_model_arch) model %null-pointer 0
               (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "image-model-arch"))
      (discard-error! err-slot))
    (let* ((m (bytevector-u64-native-ref len-slot 0))
           (out (make-bytevector (+ m 1) 0))    ; +1 for the NUL terminator
           (st ((proc 'boom_image_model_arch) model (bytevector->pointer out)
                (+ m 1) (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (sb-check! st err-slot "image-model-arch")
      (pointer->string (bytevector->pointer out)))))

;; A JSON document parsed into the shape build-info and explain-json return:
;; symbol-keyed alists, JSON arrays as lists.
(define (normalize-json node)
  (cond ((pair? node)
         (map (lambda (entry)
                (cons (string->symbol (car entry))
                      (normalize-json (cdr entry))))
              node))
        ((vector? node) (map normalize-json (vector->list node)))
        (else node)))

;; The image model's JSON description (capi.h boom_image_model_info): the
;; weight counts and dtype mixture of its three components, its text encoder's
;; context length, and the tokenizer's vocabulary size.
(define (image-model-info model)
  "A description of the loaded image model.

The result is an alist with the keys arch, params, context_length,
vocab_size, has_vision, has_tool_template, tensors, quant (one alist per
dtype: type, tensors, weights, bytes) and components (text_encoder,
transformer, vae, each with tensors, weights and bytes).

Args:
  model: an image-model handle.
Returns: the alist.
PyTorch: none
Note: has_vision is true: an image pipeline carries image components (the VAE
decoder), where for an LLM the same flag means it accepts image input. It needs
a loaded model, so it has no Example block (the docs tests run examples without
loading one)."
  (let* ((len-slot (make-bytevector 8 0))       ; size_t
         (err-slot (make-slot)))
    ;; Sizing call (cap 0): fills *len_out (the count including the NUL).
    (let ((st ((proc 'boom_image_model_info) model %null-pointer 0
               (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (cond ((sb-status-ok? st) #t)
            ((= st BOOM_ERR_BINDING) (capture-error err-slot))
            (else (sb-check! st err-slot "image-model-info"))))
    (let* ((n (bytevector-u64-native-ref len-slot 0))
           (out (make-bytevector n 0))
           (st ((proc 'boom_image_model_info) model (bytevector->pointer out) n
                (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (sb-check! st err-slot "image-model-info")
      (normalize-json
       (json-string->scm
        (pointer->string (bytevector->pointer out) (- n 1) "UTF-8"))))))

;;; --- generation -------------------------------------------------------------

;; boom_image_request as a native-layout bytevector (x86-64; see capi.h):
;;   struct_size size_t@0, prompt ptr@8, negative_prompt ptr@16,
;;   width u32@24, height u32@28, steps u32@32, guidance_scale f32@36,
;;   seed u64@40, batch u32@48, init_image_rgb ptr@56,
;;   init_image_width u32@64, init_image_height u32@68,
;;   mask_rgb ptr@72, mask_width u32@80, mask_height u32@84,
;;   strength f32@88  → 96 bytes.
(define (make-image-request-bv prompt-ptr negative-ptr width height steps
                               guidance seed batch
                               init-ptr init-w init-h
                               mask-ptr mask-w mask-h strength)
  (let ((bv (make-bytevector 96 0)))
    (bytevector-u64-native-set! bv 0 96)
    (bytevector-u64-native-set! bv 8 (pointer-address prompt-ptr))
    (bytevector-u64-native-set! bv 16
                                (if negative-ptr
                                    (pointer-address negative-ptr)
                                    0))
    (bytevector-u32-native-set! bv 24 width)
    (bytevector-u32-native-set! bv 28 height)
    (bytevector-u32-native-set! bv 32 steps)
    (bytevector-ieee-single-native-set! bv 36 (exact->inexact guidance))
    (bytevector-u64-native-set! bv 40 seed)
    (bytevector-u32-native-set! bv 48 batch)
    (bytevector-u64-native-set! bv 56 (if init-ptr (pointer-address init-ptr) 0))
    (bytevector-u32-native-set! bv 64 (if init-ptr init-w 0))
    (bytevector-u32-native-set! bv 68 (if init-ptr init-h 0))
    (bytevector-u64-native-set! bv 72 (if mask-ptr (pointer-address mask-ptr) 0))
    (bytevector-u32-native-set! bv 80 (if mask-ptr mask-w 0))
    (bytevector-u32-native-set! bv 84 (if mask-ptr mask-h 0))
    (bytevector-ieee-single-native-set! bv 88 (exact->inexact strength))
    bv))

;; The C progress callback returns non-zero to cancel; the Scheme procedure
;; returns #f to cancel. An exception must not unwind through the C decoder's
;; frame, so it is caught here, remembered in FAIL! and turned into a cancel;
;; generate-images re-throws it after boom_image_generate returns. Keep the
;; returned pointer referenced for the duration of the call —
;; (procedure->pointer) does not keep the closure alive by itself.
(define (make-progress-callback progress fail!)
  (and progress
       (procedure->pointer int
         (lambda (user image step total)
           (catch #t
             (lambda ()
               (if (eq? #f (progress image step total)) 1 0))
             (lambda (key . args)
               (fail! (cons key args))
               1)))
         (list '* uint32 uint32 uint32))))

(define* (generate-images model
                          #:key
                          (prompt "")
                          (negative #f)
                          (width 512)
                          (height 512)
                          (steps 50)
                          (guidance 3.0)
                          (seed 0)
                          (batch 1)
                          (image #f)
                          (mask #f)
                          (strength 0.75)
                          (progress #f))
  "Generate images from a prompt.

Args:
  model: an image-model handle.
  prompt: the text prompt.
  negative: the negative prompt used by classifier-free guidance; #f uses
            the empty prompt.
  width, height: the image size, both multiples of 16; 512 by default.
  steps: the number of denoising steps; 50 by default.
  guidance: the classifier-free guidance scale; 3.0 by default.
  seed: the noise seed; 0 by default. The same request is reproducible, and
        image i of a batch starts from the same noise as a single image with
        that seed would.
  batch: the number of images to generate; 1 by default.
  image: optional (width height rgb-bytevector) input for image-to-image
         (SDEdit); #f is plain text-to-image.
  mask: optional (width height rgb-bytevector) inpainting mask, requiring
        image; white (>= 128) regenerates and black (< 128) is kept.
  strength: SDEdit strength in (0, 1], 0.75 by default when image is given;
            1.0 is pure text-to-image.
  progress: a procedure (image-index step total-steps) called after each
            denoising step; returning #f cancels the generation, which
            signals a &sonicboom-error of kind 'cancelled.
Returns: a list of (width height rgb-bytevector), one per image, RGB
channels with 8 bits each.
PyTorch: none"
  (let* ((prompt-ptr (string->pointer prompt))
         (negative-ptr (and negative (string->pointer negative)))
         (image-bv (and image (caddr image)))
         (mask-bv (and mask (caddr mask)))
         (init-ptr (and image-bv (bytevector->pointer image-bv)))
         (mask-ptr (and mask-bv (bytevector->pointer mask-bv)))
         (req (make-image-request-bv
               prompt-ptr negative-ptr width height steps
               guidance seed batch
               init-ptr (if image (car image) 0) (if image (cadr image) 0)
               mask-ptr (if mask (car mask) 0) (if mask (cadr mask) 0)
               strength))
         (failure #f)
         (cb (make-progress-callback progress
                                     (lambda (f) (set! failure f))))
         (bytes-slot (make-bytevector 8 0))
         (err-slot (make-slot)))
    ;; Two-call sizing: the byte count depends only on the request.
    (let ((st ((proc 'boom_image_generate) model (bytevector->pointer req)
               %null-pointer %null-pointer %null-pointer 0
               (bytevector->pointer bytes-slot) (slot-ptr err-slot))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "generate-images"))
      (discard-error! err-slot))
    (let* ((n (bytevector-u64-native-ref bytes-slot 0))
           (rgb (make-bytevector n 0))
           (st ((proc 'boom_image_generate) model (bytevector->pointer req)
                (if cb cb %null-pointer) %null-pointer
                (bytevector->pointer rgb) n
                (bytevector->pointer bytes-slot) (slot-ptr err-slot))))
      (if failure
          (apply throw failure)
          (sb-check! st err-slot "generate-images"))
      (let* ((stride (* width height 3))
             (images
              (let loop ((i (- batch 1)) (acc '()))
                (if (< i 0)
                    acc
                    (let ((copy (make-bytevector stride 0)))
                      (bytevector-copy! rgb (* i stride) copy 0 stride)
                      (loop (- i 1)
                            (cons (list width height copy) acc)))))))
        (keep! prompt-ptr negative-ptr cb image-bv mask-bv image mask)
        images))))

;;; --- output -----------------------------------------------------------------

(define (write-png path rgb width height)
  "Write an RGB image to a PNG file.

The PNG is 8-bit RGB and uses stored deflate blocks; it needs no external
library.
Args:
  path: the file to write, overwritten if it exists.
  rgb: the pixels as a bytevector of width*height*3 bytes, RGB order.
  width: the image width in pixels.
  height: the image height in pixels.
Returns: #t.
Example:
  (use-modules (sonicboom image) (rnrs bytevectors))
  (write-png \"/tmp/sonicboom-docs-1x1.png\" (make-bytevector 3 255) 1 1)
  => #t
PyTorch: none
Note: An rgb bytevector shorter than width*height*3 signals a
&sonicboom-error."
  (unless (and (bytevector? rgb) (>= (bytevector-length rgb) (* width height 3)))
    (raise-sonicboom-error BOOM_ERR_BINDING 'binding
                           "write-png: rgb is shorter than width*height*3"))
  (let ((err-slot (make-slot)))
    (sb-check! ((proc 'boom_image_write_png) (string->pointer path)
                (bytevector->pointer rgb) width height (slot-ptr err-slot))
               err-slot "write-png")
    #t))

(define (write-png-rgba path rgba width height)
  "Write an RGBA image to an 8-bit RGBA PNG file.

The PNG has four channels (colour type 6), with alpha straight (not
premultiplied).
Args:
  path: the file to write, overwritten if it exists.
  rgba: the pixels as a bytevector of width*height*4 bytes, RGBA order.
  width: the image width in pixels.
  height: the image height in pixels.
Returns: #t.
Example:
  (use-modules (sonicboom image) (rnrs bytevectors))
  (write-png-rgba \"/tmp/sonicboom-docs-1x1-rgba.png\"
                  (make-bytevector 4 255) 1 1)
  => #t
PyTorch: none
Note: An rgba bytevector shorter than width*height*4 signals a
&sonicboom-error."
  (unless (and (bytevector? rgba)
               (>= (bytevector-length rgba) (* width height 4)))
    (raise-sonicboom-error BOOM_ERR_BINDING 'binding
                           "write-png-rgba: rgba is shorter than width*height*4"))
  (let ((err-slot (make-slot)))
    (sb-check! ((proc 'boom_image_write_png_rgba) (string->pointer path)
                (bytevector->pointer rgba) width height (slot-ptr err-slot))
               err-slot "write-png-rgba")
    #t))
