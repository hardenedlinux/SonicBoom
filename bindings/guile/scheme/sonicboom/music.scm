;;; SonicBoom — Guile binding: music generation
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The (sonicboom music) module binds the music generation C ABI
;;; (capi.h boom_music_*) through (sonicboom ffi):
;;;
;;;   Guile -> (sonicboom music) -> (sonicboom ffi) -> libsonicboom.so
;;;
;;; A session runs the Looped Transformer music-token planner (8 + 8xR + 8),
;;; a Flow-Matching DiT over the 128-channel 25 Hz latent and the 48 kHz
;;; stereo decoder from the declarative models_def/ace-music-v1-flash .def
;;; graphs. Output is deterministic for a fixed seed and same device. A
;;; session may run with a runtime model directory (safetensors + tokenizers)
;;; or with deterministic synthetic smoke graphs (synthetic-smoke) for tests.

(define-module (sonicboom music)
  #:use-module (sonicboom ffi)
  #:use-module (system foreign)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 optargs)
  #:use-module (ice-9 format)
  #:export (load-music-model free-music-model!
            music-generate-wav music-generate-stream music-get-stats))

(define (backend-code backend)
  (case backend
    ((cpu) 0)
    ((cuda) 1)
    ((vulkan) 2)
    (else (error "music: unknown backend" backend))))

(define (config-solver-code solver)
  (case solver
    ((euler) 0)
    ((midpoint) 1)
    (else (error "music: unknown solver" solver))))

(define (request-solver-code solver)
  (cond
   ((not solver) 0)
   ((eq? solver 'euler) 1)
   ((eq? solver 'midpoint) 2)
   (else (error "music: unknown solver" solver))))

;; boom_music_config_t as a native-layout bytevector (see capi.h).
(define (make-music-config-bv model-ptr seed backend synthetic
                              passes steps cfg solver real-shape)
  (let ((bv (make-bytevector 56 0)))
    (bytevector-u64-native-set! bv 0 56)
    (bytevector-u64-native-set! bv 8
                                (if model-ptr (pointer-address model-ptr) 0))
    (bytevector-u64-native-set! bv 16 seed)
    (bytevector-s32-native-set! bv 24 backend)
    (bytevector-s32-native-set! bv 28 (if synthetic 1 0))
    (bytevector-s32-native-set! bv 32 passes)
    (bytevector-s32-native-set! bv 36 steps)
    (bytevector-ieee-single-native-set! bv 40 cfg)
    (bytevector-s32-native-set! bv 44 solver)
    (bytevector-s32-native-set! bv 48 (if real-shape 1 0))
    bv))

;; boom_music_request_t as a native-layout bytevector (see capi.h).
(define (make-music-request-bv model-ptr prompt-ptr lyrics-ptr abc-ptr
                               neg-ptr duration seed steps cfg solver)
  (let ((bv (make-bytevector 72 0)))
    (bytevector-u64-native-set! bv 0 72)
    (bytevector-u64-native-set! bv 8 (pointer-address prompt-ptr))
    (bytevector-u64-native-set! bv 16
                                (if lyrics-ptr (pointer-address lyrics-ptr) 0))
    (bytevector-u64-native-set! bv 24
                                (if abc-ptr (pointer-address abc-ptr) 0))
    (bytevector-u64-native-set! bv 32
                                (if neg-ptr (pointer-address neg-ptr) 0))
    (bytevector-ieee-double-native-set! bv 40 duration)
    (bytevector-s64-native-set! bv 48 seed)
    (bytevector-s32-native-set! bv 56 steps)
    (bytevector-ieee-single-native-set! bv 60 cfg)
    (bytevector-s32-native-set! bv 64 solver)
    bv))

(define* (load-music-model #:key model-dir (synthetic-smoke #f)
                           (synthetic-seed 0) (backend 'cpu) (passes 2)
                           (steps 16) (cfg-strength 1.0) (solver 'midpoint)
                           (real-shape #f))
  "Create a music generation session.

Args:
  model-dir: external model directory (required unless synthetic-smoke).
  synthetic-smoke: #t to use deterministic synthetic weights.
  synthetic-seed: seed for synthetic weights (0 selects the default).
  backend: 'cpu, 'cuda or 'vulkan.
  passes: loop passes in 1..3 (default 2).
  steps: default DiT ODE steps in 1..256 (default 16).
  cfg-strength: default classifier-free guidance scale (default 1.0).
  solver: 'euler or 'midpoint (default 'midpoint).
  real-shape: #t with synthetic-smoke selects Qwen3.5-2B real shapes.
Returns: an opaque music session handle.
PyTorch: none"
  (let* ((model-ptr (and model-dir (string->pointer model-dir)))
         (bv (make-music-config-bv model-ptr synthetic-seed
                                   (backend-code backend) synthetic-smoke
                                   passes steps cfg-strength
                                   (config-solver-code solver) real-shape))
         (session-slot (make-slot))
         (err-slot (make-slot))
         (st ((proc 'boom_music_create) (bytevector->pointer bv)
              (slot-ptr session-slot) (slot-ptr err-slot))))
    (sb-check! st err-slot "load-music-model")
    ;; Keep the model directory string alive across the C call.
    (and model-ptr bv)
    (slot-ref session-slot)))

(define (free-music-model! model)
  "Release a music session handle. NULL is safe.

Args:
  model: a handle from load-music-model.
Returns: unspecified.
PyTorch: none"
  ((proc 'boom_music_destroy) model))

(define* (music-generate-wav model out #:key (prompt "") (lyrics #f)
                             (abc #f) (negative-prompt #f)
                             (duration 30.72) (seed 42) (steps 0)
                             (cfg-strength 0.0) (solver #f))
  "Generate music and write a 48 kHz stereo 16-bit PCM WAV to OUT.

Args:
  model: a handle from load-music-model.
  out: the output WAV path.
  prompt: text prompt conditioning.
  lyrics: #f or lyrics text.
  abc: #f or ABC notation conditioning text.
  negative-prompt: #f or CFG negative prompt.
  duration: audio duration in seconds (default 30.72, max 600).
  seed: latent noise seed (default 42).
  steps: ODE steps, 0 for the session default.
  cfg-strength: guidance scale, <= 0 for the session default.
  solver: #f, 'euler or 'midpoint.
Returns: unspecified.
PyTorch: none"
  (let* ((prompt-ptr (string->pointer prompt))
         (lyrics-ptr (and lyrics (string->pointer lyrics)))
         (abc-ptr (and abc (string->pointer abc)))
         (neg-ptr (and negative-prompt (string->pointer negative-prompt)))
         (bv (make-music-request-bv model prompt-ptr lyrics-ptr abc-ptr
                                    neg-ptr (exact->inexact duration) seed
                                    steps (exact->inexact cfg-strength)
                                    (request-solver-code solver)))
         (out-ptr (string->pointer out))
         (err-slot (make-slot))
         (st ((proc 'boom_music_generate_wav) model
              (bytevector->pointer bv) out-ptr (slot-ptr err-slot))))
    (sb-check! st err-slot "music-generate-wav")
    (and prompt-ptr bv out-ptr)
    *unspecified*))

(define* (music-generate-stream model cb #:key (prompt "") (lyrics #f)
                                (abc #f) (negative-prompt #f)
                                (duration 30.72) (seed 42) (steps 0)
                                (cfg-strength 0.0) (solver #f))
  "Generate music and deliver stereophonic float32 PCM chunks to CB.

CB is called as (cb samples frames) where SAMPLES is a bytevector of
FRAMES * 2 IEEE float32 values (interleaved stereo, 48 kHz); #f runs the
pipeline without consuming audio. Other args match music-generate-wav.
Returns: unspecified.
PyTorch: none"
  (let* ((prompt-ptr (string->pointer prompt))
         (lyrics-ptr (and lyrics (string->pointer lyrics)))
         (abc-ptr (and abc (string->pointer abc)))
         (neg-ptr (and negative-prompt (string->pointer negative-prompt)))
         (bv (make-music-request-bv model prompt-ptr lyrics-ptr abc-ptr
                                    neg-ptr (exact->inexact duration) seed
                                    steps (exact->inexact cfg-strength)
                                    (request-solver-code solver)))
         (cb-ptr (and cb
                      (procedure->pointer
                       '*
                       (lambda (ptr frames user)
                         (catch #t
                           (lambda ()
                             (cb (pointer->bytevector ptr (* frames 8))
                                 frames))
                           (lambda (key . args)
                             (format (current-error-port)
                                     "music stream callback error: ~a~%"
                                     (cons key args)))))
                       (list '* uint64 '*))))
         (err-slot (make-slot))
         (st ((proc 'boom_music_generate_stream) model
              (bytevector->pointer bv)
              (if cb-ptr cb-ptr %null-pointer)
              %null-pointer (slot-ptr err-slot))))
    (sb-check! st err-slot "music-generate-stream")
    (and prompt-ptr bv)
    *unspecified*))

(define (bv->cstring bv off maxlen)
  (let loop ((i 0) (chars '()))
    (cond
     ((= i maxlen)
      (list->string (reverse chars)))
     ((= (bytevector-u8-ref bv (+ off i)) 0)
      (list->string (reverse chars)))
     (else
      (loop (+ i 1)
            (cons (integer->char (bytevector-u8-ref bv (+ off i))) chars))))))

(define (music-get-stats model)
  "Return the statistics of the most recent generation as an alist.

Keys: ttfa_ms, total_ms, audio_duration_s, rtf, peak_vram_bytes,
sample_frames, loop_passes, effective_layers, physical_layers, sample_rate,
channels, backend (0 cpu, 1 cuda, 2 vulkan), wav_sha256.
Args:
  model: a handle from load-music-model.
Returns: an alist.
PyTorch: none"
  (let ((bv (make-bytevector 152 0))
        (err-slot (make-slot)))
    (bytevector-u64-native-set! bv 0 152)
    (let ((st ((proc 'boom_music_get_stats) model (bytevector->pointer bv)
               (slot-ptr err-slot))))
      (sb-check! st err-slot "music-get-stats")
      (list (cons 'ttfa_ms (bytevector-ieee-double-native-ref bv 8))
            (cons 'total_ms (bytevector-ieee-double-native-ref bv 16))
            (cons 'audio_duration_s (bytevector-ieee-double-native-ref bv 24))
            (cons 'rtf (bytevector-ieee-double-native-ref bv 32))
            (cons 'peak_vram_bytes (bytevector-u64-native-ref bv 40))
            (cons 'sample_frames (bytevector-u64-native-ref bv 48))
            (cons 'loop_passes (bytevector-u32-native-ref bv 56))
            (cons 'effective_layers (bytevector-u32-native-ref bv 60))
            (cons 'physical_layers (bytevector-u32-native-ref bv 64))
            (cons 'sample_rate (bytevector-u32-native-ref bv 68))
            (cons 'channels (bytevector-u32-native-ref bv 72))
            (cons 'backend (bytevector-s32-native-ref bv 76))
            (cons 'wav_sha256 (bv->cstring bv 80 65))))))
