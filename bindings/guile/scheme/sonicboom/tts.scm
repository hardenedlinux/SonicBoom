;;; SonicBoom — Guile binding: text-to-speech
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The (sonicboom tts) module binds the CosyVoice3 C ABI (capi.h boom_tts_*)
;;; through (sonicboom ffi), the only path Guile uses to reach libsonicboom.so:
;;;
;;;   Guile → (sonicboom tts) → (sonicboom ffi) → libsonicboom.so
;;;
;;; One opaque model handle (load-tts-model / free-tts-model!), one synthesis
;;; call that writes a deterministic 24 kHz mono PCM16 WAV file, and the
;;; builtin voice embedded in the library. The model directory is the
;;; CosyVoice3 root (configuration.json, flow.safetensors, hift.safetensors,
;;; llm.safetensors, CosyVoice-BlankEN/). Synthesis needs a CUDA device; a
;;; CPU-only library answers BOOM_ERR_UNSUPPORTED and the FFI layer raises it
;;; as a &sonicboom-error.

(define-module (sonicboom tts)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom error)
  #:use-module (system foreign)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 optargs)
  #:export (load-tts-model free-tts-model! tts-model-sample-rate
            synthesize-wav synthesize-segments-wav))

;;; --- model ------------------------------------------------------------------

(define (load-tts-model dir)
  "Load a text-to-speech model directory.

The directory is the CosyVoice3 model root, recognized by its
configuration.json declaring the text-to-speech task; the model definitions,
builtin voice and pipeline orchestration are compiled into libsonicboom.so.
Args:
  dir: the model directory.
Returns: an opaque tts-model handle.
PyTorch: none
Note: Synthesis needs a CUDA build of the library; a CPU-only build raises
&sonicboom-error with status unsupported."
  (let* ((model-slot (make-slot))
         (err-slot (make-slot))
         (st ((proc 'boom_tts_model_load) (string->pointer dir)
              (slot-ptr model-slot) (slot-ptr err-slot))))
    (sb-check! st err-slot "load-tts-model")
    (slot-ref model-slot)))

(define (free-tts-model! model)
  "Release a tts-model handle.

Idempotent: NULL and an already-released handle are no-ops. A synthesis in
flight holds the model, so the pipeline is destroyed after it returns.
Args:
  model: a tts-model handle from load-tts-model.
Returns: unspecified.
PyTorch: none"
  ((proc 'boom_tts_model_free) model))

(define (tts-model-sample-rate model)
  "Return the native output sample rate of a loaded TTS model.

Args:
  model: a tts-model handle from load-tts-model.
Returns: an integer sample rate in Hz (24000 or 44100).
PyTorch: none"
  ((proc 'boom_tts_model_sample_rate) model))

;;; --- synthesis --------------------------------------------------------------

;; boom_tts_options as a native-layout bytevector (x86-64; see capi.h):
;;   struct_size size_t@0, instruct ptr@8, prompt_dir ptr@16,
;;   speaker ptr@24, language ptr@32, prompt_wav ptr@40 -> 48 bytes.
(define (make-tts-options-bv instruct-ptr prompt-dir-ptr speaker-ptr
                            language-ptr prompt-wav-ptr)
  (let ((bv (make-bytevector 48 0))
        (addrs (list instruct-ptr prompt-dir-ptr speaker-ptr
                     language-ptr prompt-wav-ptr)))
    (bytevector-u64-native-set! bv 0 48)
    (let loop ((i 0) (as addrs))
      (unless (null? as)
        (bytevector-u64-native-set!
         bv (+ 8 (* i 8))
         (if (car as) (pointer-address (car as)) 0))
        (loop (+ i 1) (cdr as))))
    bv))

(define* (synthesize-wav model text out #:key (seed 0) (instruct #f)
                         (prompt-dir #f) (speaker #f) (language #f)
                         (prompt-wav #f))
  "Synthesize speech for TEXT and write a WAV file to OUT.

The text is tokenized by the model directory's own tokenizer, decoded by the
autoregressive speech-token LM with the library's deterministic sampler
seeded by SEED, converted to a mel by the 10-step Flow solver and rendered by
the HiFT vocoder. The output is a 24 kHz mono 16-bit PCM WAV file; the same
text, seed and options produce byte-identical bytes.
Args:
  model: a tts-model handle from load-tts-model.
  text: the text to speak.
  out: the WAV file path to write, overwritten if it exists.
  seed: the sampling seed (default 0).
  instruct: #f or an instruction string (CosyVoice3 instruct2 form, or a
            Qwen3-TTS style instruction).
  prompt-dir: #f or a CosyVoice3 speaker reference asset directory (prompt
              speech tokens, prompt mel, speaker embedding and prompt text).
  speaker: #f or a built-in speaker name (Qwen3-TTS CustomVoice, e.g. 'aiden').
  language: #f or a language name (Qwen3-TTS, e.g. 'english', 'auto').
  prompt-wav: #f or a reference WAV path for prompt-conditioned backends
              (Ming-3.0-TTS).
Returns: the number of audio samples written.
PyTorch: none"
  (let* ((samples-slot (make-bytevector 8 0))     ; size_t
         (err-slot (make-slot)))
    (if (or instruct prompt-dir speaker language prompt-wav)
        (let* ((instruct-ptr (and instruct (string->pointer instruct)))
               (prompt-dir-ptr (and prompt-dir (string->pointer prompt-dir)))
               (speaker-ptr (and speaker (string->pointer speaker)))
               (language-ptr (and language (string->pointer language)))
               (prompt-wav-ptr (and prompt-wav (string->pointer prompt-wav)))
               (options (make-tts-options-bv instruct-ptr prompt-dir-ptr
                                             speaker-ptr language-ptr
                                             prompt-wav-ptr))
               (text-ptr (string->pointer text))
               (out-ptr (string->pointer out))
               (st ((proc 'boom_tts_synthesize_wav_ex) model text-ptr
                    seed out-ptr (bytevector->pointer options)
                    (bytevector->pointer samples-slot) (slot-ptr err-slot))))
          (sb-check! st err-slot "synthesize-wav")
          (bytevector-u64-native-ref samples-slot 0))
        (let ((st ((proc 'boom_tts_synthesize_wav) model
                   (string->pointer text) seed (string->pointer out)
                   (bytevector->pointer samples-slot) (slot-ptr err-slot))))
          (sb-check! st err-slot "synthesize-wav")
          (bytevector-u64-native-ref samples-slot 0)))))

(define* (synthesize-segments-wav model segments-json out #:key (seed 0)
                                  (instruct #f) (prompt-dir #f)
                                  (speaker #f) (language #f)
                                  (prompt-wav #f))
  "Synthesize a JSON segment script into one WAV file.

SEGMENTS-JSON is a JSON array (or an object with a \"segments\" array) of
strings or objects with a required \"text\" field and optional \"instruct\",
\"speaker\", \"language\", \"seed\" and \"pause_ms\" fields. Segments are
synthesized in order and concatenated; the keyword options supply defaults.
Args:
  model: a tts-model handle from load-tts-model.
  segments-json: the JSON script text.
  out: the WAV file path to write.
  seed: default sampling seed (default 0).
  instruct: #f or a default instruction string.
  prompt-dir: #f (CosyVoice3 only; segments need Qwen3-TTS or Ming-3.0-TTS).
  speaker: #f or a default built-in speaker name.
  language: #f or a default language name.
  prompt-wav: #f or a default reference WAV path.
Returns: the number of audio samples written.
PyTorch: none"
  (let* ((samples-slot (make-bytevector 8 0))
         (err-slot (make-slot))
         (instruct-ptr (and instruct (string->pointer instruct)))
         (prompt-dir-ptr (and prompt-dir (string->pointer prompt-dir)))
         (speaker-ptr (and speaker (string->pointer speaker)))
         (language-ptr (and language (string->pointer language)))
         (prompt-wav-ptr (and prompt-wav (string->pointer prompt-wav)))
         (options (make-tts-options-bv instruct-ptr prompt-dir-ptr
                                       speaker-ptr language-ptr
                                       prompt-wav-ptr))
         (seg-ptr (string->pointer segments-json))
         (out-ptr (string->pointer out))
         (st ((proc 'boom_tts_synthesize_segments_wav) model seg-ptr seed
              out-ptr (bytevector->pointer options)
              (bytevector->pointer samples-slot) (slot-ptr err-slot))))
    (sb-check! st err-slot "synthesize-segments-wav")
    (bytevector-u64-native-ref samples-slot 0)))
