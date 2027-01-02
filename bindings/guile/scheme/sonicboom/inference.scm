;;; SonicBoom — Guile binding: minimal inference surface
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The (sonicboom inference) module binds the minimal LLM C ABI (capi.h
;;; boom_llm_*) through (sonicboom ffi), which is the only path Guile uses to
;;; reach libsonicboom.so. It exposes load-model / make-session / generate —
;;; a decode inference loop over the GGUF built-in tokenizer (greedy by
;;; default, seeded sampling when temperature > 0).
;;;
;;;   Guile → (sonicboom inference) → (sonicboom ffi) → libsonicboom.so
;;;
;;; Handles are foreign pointers. Freeing is explicit (unload-model! /
;;; free-session!) so a caller owns the lifetime deterministically; the session
;;; holds a C++ shared_ptr to the model so a freed model handle does not dangle
;;; a live session. free-model! is the garbage-collected path (it drops the
;;; handle and lets the last session release the weights); unload-model! is the
;;; lifecycle path: it refuses while a session is live and, on return, all of
;;; the model's memory is back with the OS/driver. Three entry points:
;;;   - generate         string -> string   (tokenize + decode + detokenize)
;;;   - generate-tokens  token-ids -> token-ids  (the raw token-ID loop)
;;;   - generate-stream  tokens -> tokens, calling a procedure per token with
;;;                      the text that became available with it

(define-module (sonicboom inference)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom error)
  #:use-module (system foreign)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 optargs)
  #:use-module (json)
  #:export (load-model free-model! unload-model!
            model-arch model-eos model-info model-embedding
            make-session free-session! device-trim!
            set-grammar! set-json-schema! clear-grammar! constraint-state
            session-last-seed
            json-schema->gbnf
            set-steering! clear-steering! residual-capture
            set-kv-gc! session-kv-gc-stats make-kv-gc-config-bv
            prefill! tokenize tokenize-segments detokenize
            generate generate-tokens generate-stream make-sampling-bv
            make-token-batch-callback set-token-batch-callback!
            numerics-profile set-numerics-profile!))

;;; --- numerics profile -------------------------------------------------------

;;; The process-wide numeric contract (capi.h boom_set_numerics_profile): 'strict
;;; keeps every historical reduction, 'standard allows the profile's
;;; substitutions (today: f16 KV storage). It is latched at the first model or
;;; session, so call set-numerics-profile! first. Until either is called the
;;; process uses SONICBOOM_NUMERICS, then 'standard.

(define (numerics-profile)
  "The numerics profile this process is using.

The profile is the process-wide numeric contract: strict keeps every
historical reduction order, standard allows the profile's substitutions.
Args:
Returns: 'strict or 'standard.
Example:
  (use-modules (sonicboom inference))
  (memq (numerics-profile) '(strict standard))
  => (standard)
PyTorch: none
Note: The profile is chosen before the first model or session exists; see
set-numerics-profile!."
  (let ((err (make-slot))
        (out (make-bytevector (sizeof int) 0)))
    (sb-check! ((proc 'boom_get_numerics_profile) (bytevector->pointer out)
                (slot-ptr err))
               err "numerics-profile")
    (case (bytevector-s32-native-ref out 0)
      ((0) 'strict)
      (else 'standard))))

(define (set-numerics-profile! profile)
  "Request a numerics profile for this process.

The first model or session latches the profile, so call this before either.
Requesting the effective profile again is a no-op success; requesting the
other one after latching signals a &sonicboom-error.
Args:
  profile: 'strict or 'standard.
Returns: the effective profile after the request.
Example:
  (use-modules (sonicboom inference))
  (let ((p (numerics-profile))) (eq? p (set-numerics-profile! p)))
  => #t
PyTorch: none"
  (let ((code (case profile
                ((strict) 0)
                ((standard) 1)
                (else (raise-sonicboom-error
                       BOOM_ERR_BINDING 'binding
                       (string-append "unknown numerics profile: "
                                      (object->string profile))))))
        (err (make-slot)))
    (sb-check! ((proc 'boom_set_numerics_profile) code (slot-ptr err))
               err "set-numerics-profile!")
    (numerics-profile)))

;;; --- helpers ----------------------------------------------------------------

;; sb-check! comes from (sonicboom ffi): it raises a &sonicboom-error carrying
;; the C status, the boom_error_kind and the message.

;; A list of token ids → a native-endian int32 bytevector (boom_token[]).
(define (tokens->bv tokens)
  (let* ((n (length tokens))
         (bv (make-bytevector (* n 4) 0)))
    (let loop ((ts tokens) (i 0))
      (unless (null? ts)
        (bytevector-s32-native-set! bv (* i 4) (car ts))
        (loop (cdr ts) (+ i 1))))
    bv))

;; (sonicboom ffi)'s `proc` is the accessor for a C function, but
;; `generate-stream` takes the caller's per-token callback under that same name,
;; which would shadow it. This alias is how the streaming code reaches the C ABI.
(define (sb-fn name) (proc name))

;; Guile's `bytevector-copy` copies the whole vector; this is the range copy.
(define (bytevector-range bv start end)
  (let ((out (make-bytevector (- end start) 0)))
    (bytevector-copy! bv start out 0 (- end start))
    out))

;; A native-endian int32 bytevector of N elements → a list of token ids.
(define (s32-bv->list bv n)
  (let loop ((i 0) (acc '()))
    (if (< i n)
        (loop (+ i 1) (cons (bytevector-s32-native-ref bv (* i 4)) acc))
        (reverse acc))))

;; boom_llm_sampling as a native-layout bytevector (x86-64; see capi.h):
;;   struct_size u64@0, temperature f32@8, top_p f32@12, top_k u32@16,
;;   seed u64@24, max_tokens u32@32, min_p f32@36, repeat_penalty f32@40,
;;   repeat_last_n u32@44, presence_penalty f32@48,
;;   frequency_penalty f32@52  → 56 bytes.
;; The defaults are greedy/neutral: temperature 0, top_p 1 (off), top_k 0 (off),
;; min_p 0 (off), seed 0, repeat_penalty 1 (off), repeat_last_n 64, and the two
;; penalties 0. temperature 0 keeps the historical greedy path bit-identical.
(define* (make-sampling-bv max-tokens
                           #:key
                           (temperature 0.0)
                           (top-k 0)
                           (top-p 1.0)
                           (min-p 0.0)
                           (seed 0)
                           (repeat-penalty 1.0)
                           (repeat-last-n 64)
                           (presence-penalty 0.0)
                           (frequency-penalty 0.0))
  "Build the native sampling-parameters structure for a decode call.

Temperature 0 selects the greedy path; top-k 0, top-p 1, min-p 0,
repeat-penalty 1 and the two penalties 0 are neutral (off). A positive
temperature samples deterministically from seed.
Args:
  max-tokens: the maximum number of tokens to produce.
  temperature: the sampling temperature.
  top-k: keep the k most likely tokens; 0 disables.
  top-p: nucleus threshold; 1 disables.
  min-p: minimum relative probability; 0 disables.
  seed: the sampling seed.
  repeat-penalty: penalty for repeated tokens; 1 disables.
  repeat-last-n: how many recent tokens the repeat penalty looks at.
  presence-penalty: additive presence penalty; 0 disables.
  frequency-penalty: additive frequency penalty; 0 disables.
Returns: a bytevector holding the native structure.
Example:
  (use-modules (sonicboom inference))
  (bytevector-length (make-sampling-bv 8))
  => 56
PyTorch: none
Note: The bytevector is an internal representation; pass it through the
generation procedures rather than decoding it."
  (let ((bv (make-bytevector 56 0)))
    (bytevector-u64-native-set! bv 0 56)
    (bytevector-ieee-single-native-set! bv 8 (exact->inexact temperature))
    (bytevector-ieee-single-native-set! bv 12 (exact->inexact top-p))
    (bytevector-u32-native-set! bv 16 top-k)
    (bytevector-u64-native-set! bv 24 seed)
    (bytevector-u32-native-set! bv 32 max-tokens)
    (bytevector-ieee-single-native-set! bv 36 (exact->inexact min-p))
    (bytevector-ieee-single-native-set! bv 40 (exact->inexact repeat-penalty))
    (bytevector-u32-native-set! bv 44 repeat-last-n)
    (bytevector-ieee-single-native-set! bv 48 (exact->inexact presence-penalty))
    (bytevector-ieee-single-native-set! bv 52 (exact->inexact frequency-penalty))
    bv))

;;; --- model ------------------------------------------------------------------

(define (load-model path)
  "Load a model from a GGUF file.

Args:
  path: the path of the GGUF file.
Returns: an opaque model handle.
PyTorch: none
Note: GGUF is SonicBoom's model-file format; PyTorch core has no GGUF
loader."
  (let* ((model-slot (make-slot))
         (err-slot (make-slot))
         (st ((proc 'boom_llm_model_load) (string->pointer path)
              (slot-ptr model-slot) (slot-ptr err-slot))))
    (sb-check! st err-slot "load-model")
    (slot-ref model-slot)))

(define (free-model! model)
  "Release a model handle (the garbage-collected path).

A session keeps the model it was created from alive, so freeing the handle
does not invalidate a live session; the weights go when the last session is
freed. This call is idempotent (NULL and an already-freed handle are no-ops).
A caller that owns a load/unload lifecycle should use unload-model! instead,
which reports when the memory is actually back.
Args:
  model: a model handle from load-model.
Returns: unspecified.
PyTorch: none"
  ((proc 'boom_llm_model_free) model))

(define (unload-model! model)
  "Unload a model and return its memory before returning.

Frees the handle like free-model! and, when it returns, everything the model
owned is released: its GGUF buffer, its host pins, and its device weights,
session runtimes and pool blocks. A session keeps the model alive and makes
this call fail with a &sonicboom-error of kind 'runtime; free the session
first, then unload. NULL and an already-unloaded handle return normally, so an
exit path can call this unconditionally. After it returns, another call
through the same handle fails with a &sonicboom-error of kind 'internal
(\"model is freed\").
Args:
  model: a model handle from load-model.
Returns: unspecified.
PyTorch: none"
  (let ((err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_model_unload) model (slot-ptr err-slot))
               err-slot "unload-model!")
    (if #f #f)))

;; The model's architecture, as its GGUF declares it in general.architecture
;; ("gemma4", "qwen2", ...). Who formats the prompt reads this from the model
;; rather than guessing the family from the file name.
(define (model-arch model)
  "The model's architecture name, as recorded in its GGUF metadata.

Args:
  model: a model handle.
Returns: a string such as \"gemma4\" or \"qwen2\".
PyTorch: none
Note: The name comes from the file rather than the model family being
guessed from the path."
  (let* ((len-slot (make-bytevector 8 0))       ; size_t
         (err-slot (make-slot)))
    ;; Sizing call (cap 0): fills *len_out (the length, no NUL).
    (let ((st ((proc 'boom_llm_model_arch) model %null-pointer 0
               (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "model-arch")))
    (let* ((m (bytevector-u64-native-ref len-slot 0))
           (out (make-bytevector (+ m 1) 0))    ; +1 for the NUL terminator
           (st ((proc 'boom_llm_model_arch) model (bytevector->pointer out) (+ m 1)
                (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (sb-check! st err-slot "model-arch")
      (utf8->string (bytevector-range out 0 m)))))

;; The model's own end-of-sequence token ids (a possibly empty list), straight
;; from its metadata: what generation has to stop on, per model rather than per
;; family.
(define (model-eos model)
  "The model's end-of-sequence token ids.

Args:
  model: a model handle.
Returns: a list of token ids; empty when the file declares none.
PyTorch: none
Note: Generation stops on these ids, per model rather than per family."
  (let* ((n-slot (make-bytevector 8 0))        ; size_t
         (err-slot (make-slot)))
    ;; Sizing call (cap 0): fills *n_out (the count).
    (let ((st ((proc 'boom_llm_model_eos) model %null-pointer 0
               (bytevector->pointer n-slot) (slot-ptr err-slot))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "model-eos")))
    (let* ((n (bytevector-u64-native-ref n-slot 0))
           (bv (make-bytevector (* n 4) 0))
           (st ((proc 'boom_llm_model_eos) model (bytevector->pointer bv) n
                (bytevector->pointer n-slot) (slot-ptr err-slot))))
      (sb-check! st err-slot "model-eos")
      (s32-bv->list bv n))))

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

;; The model's JSON description (capi.h boom_llm_model_info): what the file
;; actually holds — its parameter count, its quantization mixture, its context
;; length — rather than what its name suggests. Two-call sizing: the sizing
;; call answers BOOM_ERR_BINDING and fills the byte count (including the NUL).
(define (model-info model)
  "A description of the model as its GGUF file declares it.

The result is an alist with the keys arch, params (the summed element count of
every tensor), context_length, vocab_size, has_vision, has_tool_template,
tensors, and quant: a list of (type tensors weights bytes) alists, one per
quantization in the file, sorted by type name.

Args:
  model: a model handle.
Returns: the alist.
PyTorch: none
Note: Read from the GGUF's own directory and metadata; nothing is guessed from
the file name. It needs a loaded model, so it has no Example block (the docs
tests run examples without loading one)."
  (let* ((len-slot (make-bytevector 8 0))       ; size_t
         (err-slot (make-slot)))
    ;; Sizing call (cap 0): fills *len_out (the count including the NUL).
    (let ((st ((proc 'boom_llm_model_info) model %null-pointer 0
               (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (cond ((sb-status-ok? st) #t)
            ((= st BOOM_ERR_BINDING) (capture-error err-slot))
            (else (sb-check! st err-slot "model-info"))))
    (let* ((n (bytevector-u64-native-ref len-slot 0))
           (out (make-bytevector n 0))
           (st ((proc 'boom_llm_model_info) model (bytevector->pointer out) n
                (bytevector->pointer len-slot) (slot-ptr err-slot))))
      (sb-check! st err-slot "model-info")
      (normalize-json
       (json-string->scm (utf8->string (bytevector-range out 0 (- n 1))))))))

;;; --- session ----------------------------------------------------------------

;; session handle -> the model handle it was created from, so the generation
;; helpers can read the model's declared EOS ids without the caller repeating
;; the model argument. Weak: both handles are freed explicitly.
(define %session-models (make-weak-key-hash-table))

(define (session-model session)
  (hash-ref %session-models session))

(define (make-session model n-ctx)
  "Create a session over a model.

A session holds the token history and the context window of one
conversation; it keeps the model alive.
Args:
  model: a model handle.
  n-ctx: the context-window size in tokens.
Returns: an opaque session handle.
PyTorch: none"
  (let* ((session-slot (make-slot))
         (err-slot (make-slot))
         (st ((proc 'boom_llm_session_new) model n-ctx
              (slot-ptr session-slot) (slot-ptr err-slot))))
    (sb-check! st err-slot "make-session")
    (let ((session (slot-ref session-slot)))
      (hash-set! %session-models session model)
      session)))

(define (free-session! session)
  "Release a session handle.

Args:
  session: a session handle from make-session.
Returns: unspecified.
PyTorch: none"
  (when session (hash-remove! %session-models session))
  ((proc 'boom_llm_session_free) session))

;;; --- device memory ----------------------------------------------------------

;;; A model's device memory already returns to the driver when the model is
;;; freed, after its last session. This call is for the free-list buffers a
;;; released session leaves behind so the next session on the same model starts
;;; without an allocation: they keep VRAM resident while nothing uses them. A
;;; loaded model and a live session are untouched, so a server can keep serving
;;; and simply allocate again on demand. It is the C ABI's boom_device_trim.

(define (device-trim!)
  "Return the device buffers the runtime keeps for reuse to the driver.

Live buffers (a loaded model's weights, a session's KV cache) are untouched;
the runtime allocates them again on demand afterwards. A model's own memory
already returns when the model is freed, so this is for the free-list
leftovers a released session holds. A no-op without a CUDA device.
Args:
Returns: unspecified.
Example:
  (use-modules (sonicboom inference))
  (device-trim!)
PyTorch: none
Note: Cheap and safe to call repeatedly; a live model keeps serving across it."
  ((proc 'boom_device_trim)))

;;; --- constrained decoding ---------------------------------------------------

;;; A session may carry a grammar (capi.h "Constrained decoding"): every sampled
;;; token must keep its text acceptable, and the model's EOS ids end the output
;;; where the grammar can end. The grammar restarts at every prefill, so install
;;; it before prefill! — that is what masks the turn's first token too.

(define (set-grammar! session gbnf)
  "Constrain a session's next turn to a grammar.

The grammar restarts at every prefill!, so install it before prefill! to
mask the turn's first token as well. Every sampled token must keep the
generated text acceptable to the grammar, and the model's end-of-sequence
ids end the output where the grammar can end.
Args:
  session: a session handle.
  gbnf: a grammar in the GBNF dialect.
Returns: unspecified.
PyTorch: none
Note: Constrained decoding is not part of PyTorch's generation loop."
  (let ((err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_session_set_grammar) session
                (string->pointer gbnf) (slot-ptr err-slot))
               err-slot "set-grammar!")))

(define (set-json-schema! session schema-json)
  "Constrain a session's next turn to a JSON Schema.

The schema is compiled to a grammar; an unsupported keyword is rejected
here by name rather than ignored.
Args:
  session: a session handle.
  schema-json: the schema as a JSON string.
Returns: unspecified.
PyTorch: none"
  (let ((err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_session_set_json_schema) session
                (string->pointer schema-json) (slot-ptr err-slot))
               err-slot "set-json-schema!")))

(define (clear-grammar! session)
  "Remove a session's grammar, so the next turn decodes unconstrained.

Args:
  session: a session handle.
Returns: unspecified.
PyTorch: none"
  ((proc 'boom_llm_session_clear_grammar) session))

(define (constraint-state session)
  "The state of a session's constrained decoding.

Args:
  session: a session handle.
Returns: two values: whether a grammar is installed, and whether the text
sampled so far is already a complete value of it.
PyTorch: none"
  (let* ((active (make-bytevector (sizeof int) 0))
         (complete (make-bytevector (sizeof int) 0))
         (err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_session_constraint_state) session
                (bytevector->pointer active) (bytevector->pointer complete)
                (slot-ptr err-slot))
               err-slot "constraint-state")
    (values (not (zero? (bytevector-s32-native-ref active 0)))
            (not (zero? (bytevector-s32-native-ref complete 0))))))

(define (session-last-seed session)
  "The seed of a session's most recent generation.

The value is the seed the last generate or generate-stream call passed for
this session, and 0 before the first one. It is the request's seed, not its
sampling mode: greedy is temperature 0, so a greedy call reports whatever seed
it passed (commonly 0). A caller that prints a reply's provenance
(\"seed N · reproducible\" or \"greedy · reproducible\") knows its own
temperature and reads the seed here for its sampled replies.
Args:
  session: a session handle.
Returns: the seed as an exact integer.
PyTorch: none"
  (let* ((seed (make-bytevector 8 0))           ; uint64_t
         (err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_session_last_seed) session
                (bytevector->pointer seed) (slot-ptr err-slot))
               err-slot "session-last-seed")
    (bytevector-u64-native-ref seed 0)))

(define* (json-schema->gbnf schema-json #:key (prefix "") (suffix ""))
  "Compile a JSON Schema to GBNF grammar text.

Args:
  schema-json: the schema as a JSON string.
  prefix: literal text that must appear before the schema value; empty by
          default.
  suffix: literal text that must appear after the schema value; empty by
          default.
Returns: the grammar text.
Example:
  (use-modules (sonicboom inference))
  (string? (json-schema->gbnf \"{\\\"type\\\": \\\"string\\\"}\"))
  => #t
PyTorch: none
Note: The prefix and suffix are how a tool-call envelope is built around a
function's arguments schema."
  (let* ((len-slot (make-bytevector 8 0))       ; size_t
         (err-slot (make-slot))
         (head (list (string->pointer schema-json)
                     (string->pointer prefix) (string->pointer suffix))))
    ;; Sizing call (cap 0): fills *len_out (the length, no NUL).
    (let ((st (apply (proc 'boom_llm_json_schema_to_gbnf)
                     (append head
                             (list %null-pointer 0
                                   (bytevector->pointer len-slot)
                                   (slot-ptr err-slot))))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "json-schema->gbnf")))
    (let* ((m (bytevector-u64-native-ref len-slot 0))
           (out (make-bytevector (+ m 1) 0))    ; +1 for the NUL terminator
           (st (apply (proc 'boom_llm_json_schema_to_gbnf)
                      (append head
                              (list (bytevector->pointer out) (+ m 1)
                                    (bytevector->pointer len-slot)
                                    (slot-ptr err-slot))))))
      (sb-check! st err-slot "json-schema->gbnf")
      (utf8->string (bytevector-range out 0 m)))))

;;; --- style steering ---------------------------------------------------------

;;; A session may add a fixed residual-stream vector after one block (capi.h
;;; "Style steering"). The engine only injects a vector; what vector a style is
;;; belongs to the caller. residual-capture is the read side: the residual rows
;;; of a text let a caller compute the mean difference that defines a vector.

(define (model-embedding model)
  "The model's residual-stream width.

This is the length set-steering! requires of its vector and the row width of
a residual-capture result.
Args:
  model: a model handle.
Returns: the width as an exact integer.
PyTorch: none"
  (let* ((width (make-bytevector 8 0))          ; uint64_t
         (err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_model_embedding) model
                (bytevector->pointer width) (slot-ptr err-slot))
               err-slot "model-embedding")
    (bytevector-u64-native-ref width 0)))

;; A vector of reals (list or Scheme vector) → native-endian f32 bytes.
(define (reals->f32-bv reals)
  (let* ((lst (if (vector? reals) (vector->list reals) reals))
         (bv (make-bytevector (* 4 (length lst)) 0)))
    (let loop ((xs lst) (i 0))
      (unless (null? xs)
        (bytevector-ieee-single-native-set! bv (* i 4)
                                            (exact->inexact (car xs)))
        (loop (cdr xs) (+ i 1))))
    bv))

(define (steering-vector-bv vec)
  (cond ((bytevector? vec) vec)
        ((or (list? vec) (vector? vec)) (reals->f32-bv vec))
        (else (raise-sonicboom-error
               BOOM_ERR_BINDING 'binding
               (string-append
                "steering vector must be a bytevector of native f32, a list, "
                "or a vector of reals")))))

(define (set-steering! session layer vec)
  "Add a residual-stream vector to a session after one block.

The vector is added to every position's residual stream right after block
layer, for the rest of the session. It is copied. Setting the same layer and
vector the session already holds is a no-op (its prompt prefix stays valid);
any other steering change retires the prefix, so call it before prefill!: the
next prefill re-prefills from position 0.
Args:
  session: a session handle.
  layer: the 0-based block the vector follows.
  vec: the vector: a bytevector of native f32 values, or a list/vector of
       reals, of length (model-embedding model).
Returns: unspecified.
PyTorch: none
Note: Generation is deterministic for a fixed (prompt, seed, vector) and
identical with speculative decoding on or off. There is no Example: block:
the call needs a loaded model and a live session, which this documentation's
examples do not build."
  (let* ((bv (steering-vector-bv vec))
         (n (quotient (bytevector-length bv) 4))
         (err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_session_set_steering) session layer
                (bytevector->pointer bv) n (slot-ptr err-slot))
               err-slot "set-steering!")))

(define (clear-steering! session)
  "Remove a session's steering vector.

The next prefill re-prefills from position 0 under the plain graph, like a
steering change also does.
Args:
  session: a session handle.
Returns: unspecified.
PyTorch: none"
  ((proc 'boom_llm_session_clear_steering) session))

;;; --- generational KV cache GC (gkvgc) ---------------------------------------

;;; An opt-in, compacting mark-sweep for the session's KV cache (see
;;; core/include/sonicboom/planner/kv_gc.h). Logical RoPE positions stay
;;; monotonic; physical slots are bounded by `budget` and densely packed. The
;;; session default is strict mode: disabled, no extra device memory, no extra
;;; launches. `set-kv-gc!` opts one session in (or out) with its own config; a
;;; session never configured follows SONICBOOM_KV_GC* exactly.

;; boom_kv_gc_config as a native-layout bytevector (x86-64; see capi.h):
;;   enabled int@0, (pad 4), budget u64@8, n_sink u64@16, n_young u64@24,
;;   obs_window u32@32, (pad 4), keep_old_ratio f32@40  → 48 bytes.
;; A 0 field keeps the policy default; the whole config is then clamped to its
;; valid ranges.
(define* (make-kv-gc-config-bv enabled
                               #:key
                              (budget 0)
                              (n-sink 0)
                              (n-young 0)
                              (obs-window 0)
                              (keep-old-ratio 0.0))
  "Build the native gkvgc configuration structure for a session.

A 0 field keeps the policy default; the whole config is then clamped to its
valid ranges (budget >= n_sink + n_young + 16, obs_window [1, 4096],
keep_old_ratio [0.1, 0.9]).
Args:
  enabled: #t to enable the compacting cache for the session, #f for strict.
  budget: the max physical KV length before a GC cycle (0 = default 1024).
  n-sink: attention-sink slots kept at the front (0 = default 4).
  n-young: young-generation slots kept at the tail (0 = default 256).
  obs-window: recent-query rows used to score old slots (0 = default 32).
  keep-old-ratio: fraction of old-gen slots kept (0.0 = default 0.5).
Returns: a bytevector holding the native structure.
Example:
  (use-modules (sonicboom inference))
  (bytevector-length (make-kv-gc-config-bv #t))
  => 48
PyTorch: none
Note: The bytevector is an internal representation; pass it to set-kv-gc!."
  (let ((bv (make-bytevector 48 0)))
    (bytevector-s32-native-set! bv 0 (if enabled 1 0))
    (bytevector-u64-native-set! bv 8 budget)
    (bytevector-u64-native-set! bv 16 n-sink)
    (bytevector-u64-native-set! bv 24 n-young)
    (bytevector-u32-native-set! bv 32 obs-window)
    (bytevector-ieee-single-native-set! bv 40 (exact->inexact keep-old-ratio))
    bv))

(define (set-kv-gc! session cfg)
  "Set a session's generational KV cache GC configuration.

Opts the session in (or out) with its own config. A session never configured
follows the SONICBOOM_KV_GC* environment exactly, so a process that sets
neither stays strict. A change retires the prompt prefix (the KV rows were
written without — or under another — GC config), so call it before prefill!:
the next prefill re-prefills from position 0. Setting the exact config the
session already holds is a no-op.
Args:
  session: a session handle.
  cfg: a config bytevector from make-kv-gc-config-bv.
Returns: unspecified.
PyTorch: none
Note: Requires a device-backed session; the CPU path errors. There is no
Example: block: the call needs a loaded model and a live session."
  (let ((err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_session_set_kv_gc) session
                (bytevector->pointer cfg) (slot-ptr err-slot))
               err-slot "set-kv-gc!")))

(define (session-kv-gc-stats session)
  "A session's live generational KV GC counters.

The counters are as of the last prefill/decode step; the backend publishes
them at each request boundary. All zero under strict mode.
Args:
  session: a session handle.
Returns: four values: gc-cycles, evicted-tokens, current-kv-len,
logical-pos — all exact integers.
PyTorch: none"
  (let* ((bv (make-bytevector 32 0))        ; boom_kv_gc_stats
         (err-slot (make-slot)))
    (sb-check! ((proc 'boom_llm_session_kv_gc_stats) session
                (bytevector->pointer bv) (slot-ptr err-slot))
               err-slot "session-kv-gc-stats")
    (values (bytevector-u64-native-ref bv 0)
            (bytevector-u64-native-ref bv 8)
            (bytevector-u64-native-ref bv 16)
            (bytevector-u64-native-ref bv 24))))

(define (residual-capture model tokens layer)
  "The residual stream after one block, for every position of a text.

Runs one prefill pass over the tokens on a throwaway KV cache (this is
tooling, not a serving path; no session is touched). The rows are
position-major: row p holds the width floats of token position p.
Args:
  model: a model handle.
  tokens: a list of token ids (see tokenize).
  layer: the 0-based block to read; the last block is the final hidden state.
Returns: a bytevector of n * (model-embedding model) native f32 values.
PyTorch: none
Note: Needs a CUDA device and a text that fits one prefill segment (the
sliding-window ring where the model has one)."
  (let* ((toks (tokens->bv tokens))
         (ntok (length tokens))
         (n-slot (make-bytevector 8 0))          ; size_t
         (err-slot (make-slot))
         (fn (proc 'boom_llm_residual_capture)))
    ;; Sizing call (cap 0): fills *n_out (the float count).
    (let ((st (fn model (bytevector->pointer toks) ntok layer %null-pointer 0
                 (bytevector->pointer n-slot) (slot-ptr err-slot))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "residual-capture")))
    (let* ((n (bytevector-u64-native-ref n-slot 0))
           (out (make-bytevector (* 4 n) 0))
           (st (fn model (bytevector->pointer toks) ntok layer
                   (bytevector->pointer out) n
                   (bytevector->pointer n-slot) (slot-ptr err-slot))))
      (sb-check! st err-slot "residual-capture")
      out)))

;;; --- tokenize / detokenize --------------------------------------------------

;; boom_llm_tokenize_ex flags, from capi.h.
(define sb-tokenize-parse-special 1)
(define sb-tokenize-add-special 2)

;; The two-call sizing path over boom_llm_tokenize_ex: TEXT with the given FLAGS.
(define (tokenize-flags model text flags)
  (let* ((bv (string->utf8 text))
         (len (bytevector-length bv))
         (n-slot (make-bytevector 8 0))          ; size_t
         (err-slot (make-slot))
         (fn (proc 'boom_llm_tokenize_ex))
         (head (list model (bytevector->pointer bv) len flags)))
    ;; Sizing call (cap 0): fills *n_out, returns BOOM_ERR_BINDING.
    (let ((st (apply fn (append head
                                (list %null-pointer 0
                                      (bytevector->pointer n-slot)
                                      (slot-ptr err-slot))))))
      (unless (or (sb-status-ok? st) (= st BOOM_ERR_BINDING))
        (sb-check! st err-slot "tokenize")))
    (let* ((n (bytevector-u64-native-ref n-slot 0))
           (out (make-bytevector (* n 4) 0))
           (st (apply fn (append head
                                 (list (bytevector->pointer out) n
                                       (bytevector->pointer n-slot)
                                       (slot-ptr err-slot))))))
      (sb-check! st err-slot "tokenize")
      (s32-bv->list out n))))

(define* (tokenize model text #:key (special? #f))
  "Encode text to a list of token ids.

A beginning-of-sequence token is prepended, matching the command-line
tokenizer. Special-token parsing is off by default: it turns text into
control structure, so use it only on text the caller generated itself, never
on a user's message.
Args:
  model: a model handle.
  text: the UTF-8 text to encode.
  special?: when true, control pieces of the vocabulary that occur verbatim
            in text become single tokens.
Returns: a list of token ids.
PyTorch: none"
  (tokenize-flags model text
                  (logior sb-tokenize-add-special
                               (if special? sb-tokenize-parse-special 0))))

(define (tokenize-segments model segments)
  "Encode a rendered chat prompt given as segments.

Segments are (kind . text) pairs with kind 'text or 'special, as produced by
a chat template. A 'special segment is tokenized with special parsing, so a
turn marker spelled out in it becomes the vocabulary's control token; a
'text segment is tokenized as plain text, so a marker that came from a user's
message stays text. The beginning-of-sequence token is added once, by the
first segment.
Args:
  model: a model handle.
  segments: the prompt segments.
Returns: a list of token ids.
PyTorch: none"
  (let ((parts (if (null? segments) (list (cons 'text "")) segments)))
    (let lp ((rest parts) (first? #t) (out '()))
      (if (null? rest)
          (apply append (reverse out))
          (let* ((seg (car rest))
                 (flags (logior
                         (if (eq? (car seg) 'special)
                             sb-tokenize-parse-special 0)
                         (if first? sb-tokenize-add-special 0))))
            (lp (cdr rest) #f
                (cons (tokenize-flags model (cdr seg) flags) out)))))))

;; --- detokenization ---------------------------------------------------------
;;
;; The C ABI renders a token list in one call (boom_llm_detokenize), but an
;; incremental decode calls it once or twice per token, and a foreign call's
;; per-argument pointer conversions dominate that cost. So the text is
;; assembled here instead: each token id's piece comes from boom_llm_token_piece
;; once and is cached on the model, and the C detokenizer's two cross-token
;; passes (leading-space removal, clean_up_tokenization_spaces) run over the
;; assembled bytes. For any token list the result is byte for byte the C
;; detokenizer's.

(define %vocab-clean-spaces-bit #x1)     ; BOOM_VOCAB_CLEAN_SPACES
(define %vocab-add-space-prefix-bit #x2) ; BOOM_VOCAB_ADD_SPACE_PREFIX

;; model handle -> vector: 0 flags, 1 boom_llm_token_piece, 2 piece table
;; (token id -> bytevector), 3..8 the reusable piece buffers and their
;; pointers, resolved once so a piece fetch converts no pointers.
(define %vocab-states (make-weak-key-hash-table))

(define (vocab-state model)
  (or (hash-ref %vocab-states model)
      (let* ((flags-bv (make-bytevector (sizeof int) 0))
             (err (make-slot))
             (st ((proc 'boom_llm_vocab_flags) model
                  (bytevector->pointer flags-bv) (slot-ptr err))))
        (sb-check! st err "vocab flags")
        (let* ((out (make-bytevector 64 0))
               (len-slot (make-bytevector 8 0))
               (state (vector (bytevector-s32-native-ref flags-bv 0)
                              (proc 'boom_llm_token_piece)
                              (make-hash-table)
                              out (bytevector->pointer out)
                              len-slot (bytevector->pointer len-slot)
                              err (slot-ptr err))))
          (hash-set! %vocab-states model state)
          state))))

;; The piece of one token, from the model cache or the C ABI.
(define (token-piece model token)
  (let* ((state (vocab-state model))
         (table (vector-ref state 2))
         (cached (hash-ref table token)))
    (or cached
        (let* ((out (vector-ref state 3))
               (len-slot (vector-ref state 5))
               (err (vector-ref state 7))
               (cap (bytevector-length out))
               (call (lambda (o c) ((vector-ref state 1) model token o c
                                    (vector-ref state 6) (vector-ref state 8))))
               (status (call (vector-ref state 4) cap))
               (m (bytevector-u64-native-ref len-slot 0)))
          (cond
           ((sb-status-ok? status)
            (let ((piece (bytevector-range out 0 m)))
              (hash-set! table token piece)
              piece))
           ((= status BOOM_ERR_BINDING)
            (if (zero? m)
                ;; a control/unknown/unused token (or an empty piece)
                (let ((piece (make-bytevector 0 0)))
                  (hash-set! table token piece)
                  piece)
                ;; longer than the reusable buffer: one more call, sized
                (let* ((big (make-bytevector (+ m 1) 0))
                       (st2 (call (bytevector->pointer big) (+ m 1))))
                  (sb-check! st2 err "token piece")
                  (let ((piece (bytevector-range big 0 m)))
                    (hash-set! table token piece)
                    piece))))
           (else (sb-check! status err "token piece") #f))))))

;; Concatenate pieces; a single piece is returned as is (callers must treat the
;; result as read-only, as it may be the cached piece itself).
(define (concat-pieces parts)
  (cond
   ((null? parts) (make-bytevector 0 0))
   ((null? (cdr parts)) (car parts))
   (else
    (let* ((n (let loop ((ps parts) (n 0))
                (if (null? ps) n
                    (loop (cdr ps) (+ n (bytevector-length (car ps)))))))
           (out (make-bytevector n 0)))
      (let loop ((ps parts) (at 0))
        (if (null? ps)
            out
            (let* ((p (car ps)) (len (bytevector-length p)))
              (bytevector-copy! p 0 out at len)
              (loop (cdr ps) (+ at len)))))))))

;; clean_up_tokenization_spaces, the three passes of
;; core/src/vocab/bpe_tokenizer.h over a fresh bytevector (results and the
;; in-place compaction order are identical).
(define (clean-spaces-bytes bv)
  (define (space? x) (= x 32))
  ;; first pass: a space before ? ! . ,
  (let* ((n (bytevector-length bv))
         (p1 (let loop ((i 1) (total (if (zero? n) 0 1)))
               (if (< i n)
                   (let* ((x (bytevector-u8-ref bv i))
                          (total (if (and (space? (bytevector-u8-ref bv (1- i)))
                                          (memv x '(63 33 46 44)))
                                     (1- total)
                                     total)))
                     (bytevector-u8-set! bv total x)
                     (loop (1+ i) (1+ total)))
                   (bytevector-range bv 0 total)))))
    ;; second pass: a lone apostrophe between two spaces
    (let* ((n (bytevector-length p1))
           (p2 (let loop ((i 1) (total (if (zero? n) 0 1)))
                 (if (< i n)
                     (let ((x (bytevector-u8-ref p1 i)))
                       (if (and (= x 39) (< (+ i 1) n)
                                (space? (bytevector-u8-ref p1 (- i 1)))
                                (space? (bytevector-u8-ref p1 (+ i 1))))
                           (let ((total (1- total)))
                             (bytevector-u8-set! p1 (+ i 1) 0)
                             (bytevector-u8-set! p1 total x)
                             (loop (+ i 2) (1+ total)))
                           (begin
                             (bytevector-u8-set! p1 total x)
                             (loop (1+ i) (1+ total)))))
                     (bytevector-range p1 0 total)))))
      ;; third pass: the space in front of a contraction
      (let* ((n (bytevector-length p2))
             (p3 (let loop ((i 1) (total (if (zero? n) 0 1)))
                   (if (< i n)
                       (let* ((x (bytevector-u8-ref p2 i))
                              (total
                               (if (and (space? (bytevector-u8-ref p2 (- i 1)))
                                        (= x 39) (< (+ i 1) n))
                                   (let ((x1 (bytevector-u8-ref p2 (+ i 1))))
                                     (cond ((memv x1 '(116 100)) total) ; t d
                                           ((memv x1 '(115 109)) (1- total)) ; s m
                                           ((and (< (+ i 2) n)
                                                 (let ((x2 (bytevector-u8-ref p2 (+ i 2))))
                                                   (or (and (= x1 108) (= x2 108)) ; ll
                                                       (and (= x1 114) (= x2 101)) ; re
                                                       (and (= x1 118) (= x2 101))))) ; ve
                                            (1- total))
                                           (else total)))
                                   total)))
                         (bytevector-u8-set! p2 total x)
                         (loop (1+ i) (1+ total)))
                       (bytevector-range p2 0 total)))))
        p3))))

(define (detokenize-bytes model tokens)
  "Decode TOKENS (a list of token ids) to its UTF-8 bytes, as a bytevector. The
bytes are not necessarily a whole number of characters: a token may carry only
the first bytes of a multi-byte character, which is exactly what streaming has
to hold back until the rest arrives."
  (if (null? tokens)
      (make-bytevector 0 0)
      (let* ((flags (vector-ref (vocab-state model) 0))
             (bv (let loop ((ts tokens)
                            (remove? (not (zero?
                                           (logand flags
                                                        %vocab-add-space-prefix-bit))))
                            (parts '()))
                   (if (null? ts)
                       (concat-pieces (reverse parts))
                       (let ((p (token-piece model (car ts))))
                         (if (zero? (bytevector-length p))
                             ;; stripped token: it does not use up remove_space
                             (loop (cdr ts) remove? parts)
                             (loop (cdr ts) #f
                                   (cons (if (and remove?
                                                  (= (bytevector-u8-ref p 0) 32))
                                             (bytevector-range p 1)
                                             p)
                                         parts))))))))
        (if (zero? (logand flags %vocab-clean-spaces-bit))
            bv
            (clean-spaces-bytes (bytevector-copy bv))))))

(define (detokenize model tokens)
  "Decode a list of token ids back to text.

A token boundary can fall inside a multi-byte character. When the list ends
inside one, the incomplete character decodes as a single U+FFFD; a streaming
caller holds that tail back until the next token completes it.
Args:
  model: a model handle.
  tokens: a list of token ids.
Returns: a UTF-8 string.
PyTorch: none"
  (let* ((bv (detokenize-bytes model tokens))
         (n (bytevector-length bv))
         (complete (utf8-complete-prefix bv n)))
    (if (= complete n)
        (utf8->string bv)
        (string-append (utf8->string (bytevector-range bv 0 complete))
                       "\ufffd"))))

;;; --- prefill / generate -----------------------------------------------------

(define (prefill! session tokens)
  "Set a session's prompt to a list of token ids.

Any tokens the session already holds that are a prefix of the new prompt
are reused rather than recomputed.
Args:
  session: a session handle.
  tokens: the prompt as a list of token ids.
Returns: the number of tokens reused from the previous prompt.
PyTorch: none"
  (let* ((bv (tokens->bv tokens))
         (n (length tokens))
         (reused-slot (make-bytevector 8 0))
         (err-slot (make-slot))
         (st ((proc 'boom_llm_prefill) session (bytevector->pointer bv) n
              (bytevector->pointer reused-slot) (slot-ptr err-slot))))
    (sb-check! st err-slot "prefill")
    (bytevector-u64-native-ref reused-slot 0)))

(define* (generate-tokens session prompt max-tokens #:optional (prefill? #t)
                          #:key
                          (temperature 0.0)
                          (top-k 0)
                          (top-p 1.0)
                          (min-p 0.0)
                          (seed 0)
                          (repeat-penalty 1.0)
                          (repeat-last-n 64)
                          (presence-penalty 0.0)
                          (frequency-penalty 0.0)
                          (stop-ids #f))
  "Generate token ids from a prompt given as token ids.

Args:
  session: a session handle.
  prompt: the prompt as a list of token ids.
  max-tokens: the maximum number of tokens to produce.
  prefill?: when false, decode from the prompt the session already holds.
  temperature, top-k, top-p, min-p, seed, repeat-penalty, repeat-last-n,
  presence-penalty, frequency-penalty: sampling parameters, as in
  make-sampling-bv; the default temperature 0 is greedy.
  stop-ids: token ids that end generation and are not included in the
  result; when #f (the default), the session model's declared EOS ids.
Returns: the list of produced token ids.
PyTorch: none"
  (when prefill? (prefill! session prompt))
  (let* ((model (session-model session))
         (stops (or stop-ids
                    (if model (model-eos model) '())))
         (tokens '())
         (cb (lambda (user token)
               (if (memv token stops)
                   1                ; stop; the end token is not text
                   (begin
                     (set! tokens (cons token tokens))
                     0))))          ; 0 = continue
         (cb-ptr (procedure->pointer int cb (list '* int32)))
         (smp-bv (make-sampling-bv max-tokens
                                   #:temperature temperature
                                   #:top-k top-k
                                   #:top-p top-p
                                   #:min-p min-p
                                   #:seed seed
                                   #:repeat-penalty repeat-penalty
                                   #:repeat-last-n repeat-last-n
                                   #:presence-penalty presence-penalty
                                   #:frequency-penalty frequency-penalty))
         (n-slot (make-bytevector 4 0))
         (err-slot (make-slot))
         (st ((proc 'boom_llm_decode) session (bytevector->pointer smp-bv)
              cb-ptr %null-pointer (bytevector->pointer n-slot)
              (slot-ptr err-slot))))
    (sb-check! st err-slot "decode")
    (reverse tokens)))

(define* (generate model session prompt max-tokens #:key
                   (temperature 0.0)
                   (top-k 0)
                   (top-p 1.0)
                   (min-p 0.0)
                   (seed 0)
                   (repeat-penalty 1.0)
                   (repeat-last-n 64)
                   (presence-penalty 0.0)
                   (frequency-penalty 0.0))
  "Generate text from a prompt.

Tokenizes the prompt, prefills the session, decodes up to max-tokens tokens
and detokenizes them.
Args:
  model: a model handle.
  session: a session handle over that model.
  prompt: the UTF-8 prompt text.
  max-tokens: the maximum number of tokens to produce.
  temperature, top-k, top-p, min-p, seed, repeat-penalty, repeat-last-n,
  presence-penalty, frequency-penalty: sampling parameters, as in
  make-sampling-bv; the default temperature 0 is greedy.
Returns: the generated text.
PyTorch: none"
  (detokenize model
              (generate-tokens session (tokenize model prompt) max-tokens #t
                               #:temperature temperature
                               #:top-k top-k
                               #:top-p top-p
                               #:min-p min-p
                               #:seed seed
                               #:repeat-penalty repeat-penalty
                               #:repeat-last-n repeat-last-n
                               #:presence-penalty presence-penalty
                               #:frequency-penalty frequency-penalty)))

;;; --- batched token delivery --------------------------------------------------
;;; A decode step can emit several tokens at once (the accepted run of a
;;; speculative verify), and the C ABI can deliver them to one batch callback
;;; instead of entering the per-token callback once per token
;;; (boom_llm_session_set_token_batch_callback). A Scheme callback entry is the
;;; expensive part of streaming, so a server registers this callback and lets
;;; one entry per step feed the whole run.

(define (make-token-batch-callback cb)
  "Wrap CB as a boom_llm_token_batch_cb foreign pointer.

CB receives the token ids one decode step produced, in generation order, and
returns how many leading tokens it consumed. A return below the list length
stops the decode after that prefix. Keep the returned pointer alive for as
long as the callback is registered: the C side holds the raw function
pointer, so the Scheme procedure must not be collected.
Args:
  cb: a procedure taking a list of token ids and returning a count.
Returns: the foreign pointer to pass to set-token-batch-callback!.
Example:
  (use-modules (system foreign) (sonicboom inference))
  (pointer? (make-token-batch-callback (lambda (ids) (length ids))))
  => #t
PyTorch: none"
  (procedure->pointer size_t
    (lambda (user tokens n)
      (let ((bv (pointer->bytevector tokens (* n 4))))
        (cb (let loop ((i (1- n)) (acc '()))
              (if (< i 0)
                  acc
                  (loop (1- i)
                        (cons (bytevector-s32-native-ref bv (* i 4)) acc)))))))
    (list '* '* size_t)))

(define (set-token-batch-callback! session cb-ptr)
  "Install or clear SESSION's batched token callback.

While one is installed, boom_llm_decode delivers every produced token through
it in one call per decode step, and its per-token callback argument must be a
null pointer. Pass a null pointer to clear the registration.
Args:
  session: a session handle.
  cb-ptr: a pointer from make-token-batch-callback, or %null-pointer.
Returns: unspecified.
PyTorch: none"
  (let ((err (make-slot)))
    (sb-check! ((proc 'boom_llm_session_set_token_batch_callback)
                session cb-ptr %null-pointer (slot-ptr err))
               err "set-token-batch-callback!")
    (if #f #f)))

;;; --- streaming --------------------------------------------------------------
;;; The C ABI hands each produced token to a callback as it is decoded
;;; (boom_llm_decode's boom_llm_token_cb), so a per-token stream only needs the text
;;; side to be assembled. Two things make that less trivial than "detokenize
;;; this token":
;;;
;;;   - a token's bytes may be an incomplete UTF-8 sequence, so a chunk may have
;;;     to wait for the next token; and
;;;   - detokenization is not additive. The tokenizer's space cleanup runs over
;;;     the whole text and looks across token boundaries, so a later token can
;;;     change text that an earlier token already produced — a per-token
;;;     piecewise concatenation would drift from `generate`'s output.
;;;
;;; So the running text is recomputed through the C ABI for the tokens produced
;;; so far and only the new, character-aligned tail is handed to the caller.
;;; That is O(tokens^2) detokenization for one call, against a decode that is
;;; orders of magnitude more expensive per step.

;; The length of the longest prefix of BV's first END bytes that ends on a UTF-8
;; character boundary: a trailing lead byte whose continuation bytes have not
;; arrived yet is left out (that is the point of the buffering). Bytes that are
;; not UTF-8 at all are passed through — there is nothing better to do with them,
;; and they decode exactly as they would at the end of a whole generation.
(define (utf8-complete-prefix bv end)
  (let ((floor (max 0 (- end 4))))
    (let loop ((i (- end 1)))
      (if (< i floor)
          end
          (let ((b (bytevector-u8-ref bv i)))
            (if (< b 128)                          ; ASCII byte: a boundary here
                (+ i 1)
                (if (< b 192)                      ; continuation byte: look back
                    (loop (- i 1))
                    (let ((need (cond ((< b 224) 2) ((< b 240) 3) (else 4))))
                      (if (<= (+ i need) end) end i)))))))))

(define (emit-upto model tokens emitted proc token)
  "Detokenize TOKENS and hand PROC the bytes past EMITTED that end on a character
boundary. Returns the new emitted length."
  (let* ((whole (detokenize-bytes model tokens))
         (boundary (utf8-complete-prefix whole (bytevector-length whole))))
    (if (> boundary emitted)
        (begin
          (proc token (utf8->string (bytevector-range whole emitted boundary)))
          boundary)
        emitted)))

(define* (generate-stream model session prompt max-tokens proc #:optional (prefill? #t)
                          #:key
                          (temperature 0.0)
                          (top-k 0)
                          (top-p 1.0)
                          (min-p 0.0)
                          (seed 0)
                          (repeat-penalty 1.0)
                          (repeat-last-n 64)
                          (presence-penalty 0.0)
                          (frequency-penalty 0.0)
                          (stop-ids #f))
  "Generate tokens while delivering the text as it becomes available.

Calls (proc token chunk) once per produced token, in order, on the calling
thread. Chunk is the text that became available with that token and may be
empty; chunks never split a UTF-8 character. A final call with token #f
flushes any bytes held back at the end. Concatenating every chunk in order
gives exactly the string generate returns for the same prompt.
Args:
  model: a model handle.
  session: a session handle.
  prompt: the prompt as a list of token ids.
  max-tokens: the maximum number of tokens to produce.
  proc: the per-token procedure (proc token chunk).
  prefill?: when false, decode from the prompt the session already holds.
  temperature, top-k, top-p, min-p, seed, repeat-penalty, repeat-last-n,
  presence-penalty, frequency-penalty: sampling parameters, as in
  make-sampling-bv.
  stop-ids: token ids that end generation and are not emitted; when #f (the
  default), the model's declared EOS ids.
Returns: the list of produced token ids.
PyTorch: none
Note: An exception raised by proc stops the decode and is re-thrown by
generate-stream."
  (when prefill? (prefill! session prompt))
  (let* ((stops (or stop-ids (model-eos model)))
         (tokens '())          ; reversed: as produced
         (emitted 0)           ; bytes of the running text already handed out
         (failure #f)          ; (key . args) from PROC, re-thrown after decode
         (cb (lambda (user token)
               (if (memv token stops)
                   1                  ; end-of-sequence: stop, do not emit
                   (begin
                     (set! tokens (cons token tokens))
                     (catch #t
                       (lambda ()
                         (set! emitted (emit-upto model (reverse tokens) emitted proc token))
                         0)                 ; 0 = keep decoding
                       (lambda (key . args)
                         (set! failure (cons key args))
                         1))))))           ; non-zero = stop the decode
         (cb-ptr (procedure->pointer int cb (list '* int32)))
         (smp-bv (make-sampling-bv max-tokens
                                   #:temperature temperature
                                   #:top-k top-k
                                   #:top-p top-p
                                   #:min-p min-p
                                   #:seed seed
                                   #:repeat-penalty repeat-penalty
                                   #:repeat-last-n repeat-last-n
                                   #:presence-penalty presence-penalty
                                   #:frequency-penalty frequency-penalty))
         (n-slot (make-bytevector 4 0))
         (err-slot (make-slot))
         (st ((sb-fn 'boom_llm_decode) session (bytevector->pointer smp-bv)
              cb-ptr %null-pointer (bytevector->pointer n-slot)
              (slot-ptr err-slot))))
    (if failure
        (apply throw failure)
        (sb-check! st err-slot "decode"))
    ;; Flush: bytes held back only because their sequence was incomplete.
    (set! emitted (emit-upto model (reverse tokens) emitted proc #f))
    (reverse tokens)))
