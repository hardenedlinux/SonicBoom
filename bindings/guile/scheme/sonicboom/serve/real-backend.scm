;;; SonicBoom — inference service: the libsonicboom GGUF backend
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The backend that runs a real model: it loads a GGUF through the C ABI,
;;; chooses the chat template from the model's architecture, keeps a KV-cache
;;; session per conversation, installs a JSON-schema or GBNF constraint at
;;; prefill, and samples on the device. The OpenAI-compatible server uses this
;;; backend when it is started with a model file.

(define-module (sonicboom serve real-backend)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-9)
  #:use-module (srfi srfi-13)
  #:use-module (srfi srfi-34)
  #:use-module (system foreign)
  #:use-module (rnrs bytevectors)
  #:use-module (sonicboom error)
  #:use-module (sonicboom ffi)
  #:use-module ((sonicboom inference) #:prefix inference:)
  #:use-module (sonicboom serve backend)
  #:use-module (sonicboom serve chat-template)
  #:export (make-real-backend))

(define-record-type <real-model>
  (make-real-model id handle arch context-length family eos-tokens kv-gc-cfg)
  real-model?
  (id real-model-id)
  (handle real-model-handle)
  (arch real-model-arch)
  (context-length real-model-context-length)
  (family real-model-family)
  (eos-tokens real-model-eos-tokens)
  ;; The session's gkvgc config, as an alist (enabled budget n-sink n-young
  ;; obs-window keep-ratio) or #f for "follow the environment". The entry's
  ;; config carries it from app.scm so real-create-session can apply it to
  ;; every session it makes.
  (kv-gc-cfg real-model-kv-gc-cfg))

;; The held token sequence is kept newest-first: the decode callback appends
;; one token per step, and consing is O(1) where appending to a forward list
;; copies the whole history. Readers take (session-history), which reverses
;; once per call.
(define-record-type <real-session>
  (make-real-session model handle rev-history)
  real-session?
  (model real-session-model)
  (handle real-session-handle)
  (rev-history real-session-rev-history set-real-session-rev-history!))

(define (session-history session)
  (reverse (real-session-rev-history session)))

;; The GGUF architecture the C ABI reports ("gemma4", "qwen2", "qwen35moe",
;; "qwen35") -> the chat template family. Qwen3.5 (dense and MoE) keeps the
;; Qwen ChatML template (the GGUF's own template names
;; <|im_start|>/<|im_end|>), so it selects the same family. This is the ONE
;; place the two names are matched: everything downstream (prompt formatting,
;; turn markers, stop tokens) is driven by the family the loaded model
;; selected, not by the file name or a flag.
(define (family-for-arch arch)
  (cond ((string=? arch "gemma4") 'gemma)
        ((or (string=? arch "qwen2")
             (string=? arch "qwen35moe")
             (string=? arch "qwen35"))
         'qwen)
        ((string=? arch "qwen4exp") 'qwen4)
        (else (error "no chat template for this model architecture" arch))))

(define (load-real-model config)
  (let* ((path (assq-ref config 'path))
         (id (or (assq-ref config 'id) path))
         (context-length (or (assq-ref config 'context-length) 8192))
         (kv-gc-cfg (assq-ref config 'kv-gc))
         (handle (inference:load-model path)))
    ;; Everything after the load can throw (an architecture with no chat
    ;; template, a failed tokenizer call). The handle is not owned by a record
    ;; yet, so it has to be freed on the way out or the weights leak for the
    ;; lifetime of the process.
    (guard (c (else (inference:free-model! handle) (raise c)))
      (let* ((arch (inference:model-arch handle))
             (family (family-for-arch arch))
             ;; Stop tokens, two sources, unioned:
             ;;  - the model's own eos ids, read from its metadata (Gemma 4:
             ;;    <turn|>, Qwen2: <|im_end|>), which is what generation must
             ;;    stop on;
             ;;  - the family template's end-of-turn markers. They are the same
             ;;    control token for these two families, and the union keeps the
             ;;    turn-end guarantee if a model's metadata ever names something
             ;;    else.
             ;; Either way the markers go through the tokenizer's special
             ;; parsing, so each becomes the vocabulary's own control token; as
             ;; plain text they would be subword pieces and never match a
             ;; sampled token.
             (eos (append
                   (inference:model-eos handle)
                   (append-map (lambda (s)
                                 (cdr (inference:tokenize handle s #:special? #t)))
                               (template-eos-strings family)))))
        (make-real-model id handle arch context-length family
                         (delete-duplicates eos) kv-gc-cfg)))))

(define (real-model-info model)
  `((id . ,(real-model-id model))
    (family . ,(real-model-family model))
    (arch . ,(real-model-arch model))
    (context-length . ,(real-model-context-length model))
    (eos-tokens . ,(real-model-eos-tokens model))))

;; The hand-written family templates are the model's own GGUF template where
;; it is model-specific:
;;
;;  - Qwen3.5/3.6 trims every message's content and, with thinking off, opens
;;    the assistant turn with an empty think block. This server has no
;;    reasoning channel, so thinking is always off. The block is a 'special
;;    segment: <think> and </think> are vocabulary tokens, and llama.cpp's
;;    tokenizer (parse_special on) turns them into those single ids.
;;  - Qwen2.5 has a default system turn ("You are a helpful assistant.") when
;;    the request has no system message of its own.
;;
;; Both are what llama.cpp's template renders for the same request, byte for
;; byte and token for token, which is what lets a benchmark compare the two
;; engines on the same prompt.
(define qwen35moe-thinking-off-block "<think>\n\n</think>\n\n")
(define qwen2-default-system "You are a helpful assistant.")

(define (trim-message-contents messages)
  (map (lambda (m)
         (map (lambda (kv)
                (if (and (string=? (car kv) "content") (string? (cdr kv)))
                    (cons (car kv) (string-trim-both (cdr kv)))
                    kv))
              m))
       messages))

(define (add-qwen2-default-system messages)
  (if (any (lambda (m) (member (message-ref m "role") '("system" "developer")))
           messages)
      messages
      (cons (list (cons "role" "system") (cons "content" qwen2-default-system))
            messages)))

;; The Qwen3.5 family (dense qwen35 and MoE qwen35moe) shares one chat format;
;; the server has no reasoning channel, so both open the assistant turn with
;; the empty think block exactly as the template does with thinking off.
(define (qwen35-arch? arch)
  (or (string=? arch "qwen35moe") (string=? arch "qwen35")))

(define (qwen4-arch? arch)
  (string=? arch "qwen4exp"))

(define (real-render-chat model messages tools tool-choice)
  (let* ((arch (real-model-arch model))
         (messages (cond ((qwen35-arch? arch)
                          (trim-message-contents messages))
                         ((string=? arch "qwen2")
                          (add-qwen2-default-system messages))
                         (else messages)))
         ;; qwen4 has no reasoning channel here either: reasoning effort "off"
         ;; closes the empty think block in the generation prompt, so the
         ;; model's reply is content, never an untagged reasoning preamble.
         (segments (render-chat-template-segments
                    (real-model-family model) messages
                    #:tools tools
                    #:tool-choice tool-choice
                    #:reasoning-effort (if (qwen4-arch? arch) "off" "high"))))
    (if (qwen35-arch? arch)
        (append segments (list (cons 'special qwen35moe-thinking-off-block)))
        segments)))

;; The template's own markers ('special segments) are parsed as the vocabulary's
;; control tokens; everything else — the message text, including a "<turn|>" a
;; user typed — is tokenized as text, so it stays text.
(define (real-tokenize-chat model segments)
  (inference:tokenize-segments (real-model-handle model) segments))

(define (real-create-session model)
  (let ((handle (inference:make-session (real-model-handle model)
                                        (real-model-context-length model))))
    ;; The server-wide --kv-gc* flags apply to every session: the entry config
    ;; carried them through load-real-model. A session never configured follows
    ;; the SONICBOOM_KV_GC* environment exactly.
    (let ((cfg (real-model-kv-gc-cfg model)))
      (when cfg
        (inference:set-kv-gc! handle
                              (apply inference:make-kv-gc-config-bv
                                     (assq-ref cfg 'enabled)
                                     (append
                                      (if (assq-ref cfg 'budget)
                                          (list #:budget (assq-ref cfg 'budget))
                                          '())
                                      (if (assq-ref cfg 'n-sink)
                                          (list #:n-sink (assq-ref cfg 'n-sink))
                                          '())
                                      (if (assq-ref cfg 'n-young)
                                          (list #:n-young (assq-ref cfg 'n-young))
                                          '()))))))
    (make-real-session model handle '())))

(define (real-free-session session)
  (inference:free-session! (real-session-handle session)))

;; A constraint that does not compile is the request's fault — the schema or
;; the grammar text came from the client — so it is rethrown as a typed error
;; and the route answers 400 on the offending parameter, not a 500.
(define (compile-constraint param thunk)
  (guard (c ((sonicboom-error? c)
             (throw 'invalid-constraint param (sonicboom-error-message c))))
    (thunk)))

;; Install (or clear) the session's grammar before a prefill: the core restarts
;; it there, and the first token sampled at the end of the prompt is masked like
;; every decode step. A tool-call constraint is the call object's schema wrapped
;; in the envelope the engine parses back out of the text.
(define (real-apply-constraint session constraint)
  (let ((handle (real-session-handle session)))
    (cond
     ((not constraint) (inference:clear-grammar! handle))
     ((constraint? constraint)
      (case (constraint-kind constraint)
        ((json-schema)
         (compile-constraint "response_format"
          (lambda ()
            (inference:set-json-schema! handle (constraint-text constraint)))))
        ((tool-call)
         (compile-constraint "tool_choice"
          (lambda ()
            (inference:set-grammar!
             handle
             (inference:json-schema->gbnf
              (constraint-text constraint)
              #:prefix (string-append tool-call-open "\n")
              #:suffix (string-append "\n" tool-call-close))))))
        ((gbnf) (inference:set-grammar! handle (constraint-text constraint)))
        (else (error "unknown constraint kind" (constraint-kind constraint)))))
     (else
      ;; A host token filter: this backend samples on the device, so there is
      ;; no candidate list to filter.
      (error "the libsonicboom backend cannot apply a procedure constraint")))))

;; A style is (layer . vector): the residual-stream vector already scaled to the
;; request's alpha, and the 0-based block it follows. The core keeps it in the
;; session and adds it at every later step too; a style different from the one
;; the session last held retires its prefix, which is exactly the re-prefill the
;; engine then asks for.
(define (real-apply-style session style)
  (let ((handle (real-session-handle session)))
    (if style
        (inference:set-steering! handle (car style) (cdr style))
        (inference:clear-steering! handle))))

(define (real-prefill session tokens constraint style)
  (real-apply-constraint session constraint)
  (real-apply-style session style)
  (let ((reused (inference:prefill! (real-session-handle session) tokens)))
    (set-real-session-rev-history! session (reverse tokens))
    reused))

(define (real-step session sampler constraint)
  ;; One boom_llm_decode call per token on the persistent session (prefill already
  ;; ran). The sampler's parameters go through on every call: the core keys its
  ;; draws by (seed, absolute position, history) and keeps that state in the
  ;; session, so a per-step decode follows the same stream as one decode call of
  ;; the whole reply. temperature 0 is the historical greedy path, unchanged.
  ;;
  ;; With a grammar the core masks every step and finishes the reply itself
  ;; (the stop token is not emitted), so an empty result means the constrained
  ;; output is complete: #f tells the engine there is nothing left to produce.
  (let* ((tokens (inference:generate-tokens
                  (real-session-handle session)
                  (session-history session) 1 #f
                  #:temperature (if (sampler-greedy? sampler)
                                    0.0
                                    (sampler-temperature sampler))
                  #:top-k (sampler-top-k sampler)
                  #:top-p (sampler-top-p sampler)
                  #:min-p (sampler-min-p sampler)
                  #:seed (or (sampler-seed sampler) 0)
                  #:repeat-penalty (sampler-repeat-penalty sampler)
                  #:presence-penalty (sampler-presence-penalty sampler)
                  #:frequency-penalty (sampler-frequency-penalty sampler)))
         (token (and (pair? tokens) (car tokens))))
    (cond
     (token
      (set-real-session-rev-history! session
                                     (cons token (real-session-rev-history session)))
      token)
     ((constraint? constraint) #f)
     (else (error "SonicBoom backend produced no token")))))

;; One boom_llm_decode call over the whole remaining reply. The callback appends
;; the token to the session history, so a session released after the reply holds
;; prompt + reply exactly as the per-step path leaves it, and calls ON-TOKEN;
;; ON-TOKEN returning #f aborts the decode, which commits the reply up to that
;; token. The decode's own callback contract is generate-stream's: an exception
;; in the callback stops the decode and is re-thrown here, not through the
;; decoder's stack frame. A grammar, when requested, was installed by prefill
;; and masks every step inside this same call.
(define (real-generate session sampler constraint max-tokens on-token)
  (let* ((handle (real-session-handle session))
         (produced 0)
         (failure #f)
         ;; Batched delivery: one Scheme entry per decode step, not one per
         ;; token. The ids are processed in order exactly as the per-token
         ;; callback did (session history, count, ON-TOKEN); the token that
         ;; stops the reply is booked the same way, and the count returned is
         ;; the prefix before it, which is where the core stops committing.
         (cb (lambda (token-ids)
               (catch #t
                 (lambda ()
                   (let loop ((ids token-ids) (took 0))
                     (cond
                      ((null? ids) took)
                      ((on-token (car ids))
                       (set-real-session-rev-history!
                        session
                        (cons (car ids) (real-session-rev-history session)))
                       (set! produced (1+ produced))
                       (loop (cdr ids) (1+ took)))
                      (else
                       (set-real-session-rev-history!
                        session
                        (cons (car ids) (real-session-rev-history session)))
                       (set! produced (1+ produced))
                       took))))
                 (lambda (key . args)
                   (set! failure (cons key args))
                   0))))
         (cb-ptr (inference:make-token-batch-callback cb))
         (smp-bv (inference:make-sampling-bv
                  max-tokens
                  #:temperature (if (sampler-greedy? sampler)
                                    0.0
                                    (sampler-temperature sampler))
                  #:top-k (sampler-top-k sampler)
                  #:top-p (sampler-top-p sampler)
                  #:min-p (sampler-min-p sampler)
                  #:seed (or (sampler-seed sampler) 0)
                  #:repeat-penalty (sampler-repeat-penalty sampler)
                  #:presence-penalty (sampler-presence-penalty sampler)
                  #:frequency-penalty (sampler-frequency-penalty sampler)))
         (n-slot (make-bytevector 4 0))
         (err-slot (make-slot)))
    (inference:set-token-batch-callback! handle cb-ptr)
    (dynamic-wind
      (lambda () #t)
      (lambda ()
        (let ((st ((proc 'boom_llm_decode) handle (bytevector->pointer smp-bv)
                   %null-pointer %null-pointer (bytevector->pointer n-slot)
                   (slot-ptr err-slot))))
          (if failure
              (apply throw failure)
              (sb-check! st err-slot "decode"))))
      (lambda ()
        (inference:set-token-batch-callback! handle %null-pointer)))
    produced))

(define (make-real-backend)
  "Create the backend that runs models with libsonicboom.

The backend loads a GGUF file, tokenizes with the model's own tokenizer, applies
the chat template its architecture selects (gemma4 to gemma, qwen2 to qwen), and
decodes on the device. Sessions hold a KV cache; a grammar constraint is
compiled and installed at prefill.

Returns: a backend.
Example:
  (use-modules (sonicboom serve backend) (sonicboom serve real-backend))
  (backend-name (make-real-backend))
  => \"libsonicboom\"
PyTorch: none
Note: the libsonicboom shared library must be loadable by the process."
  (make-backend
   #:name "libsonicboom"
   #:load-model load-real-model
   ;; Strict unload: the residency manager frees the pooled sessions first, and
   ;; unload-model! then refuses if any session is still live instead of
   ;; reporting success while the weights stay resident. On return the model's
   ;; host buffer, pins and device memory are back with the OS/driver, so a
   ;; switch to another model starts from the pre-load floor.
   #:unload-model (lambda (model) (inference:unload-model! (real-model-handle model)))
   #:model-info real-model-info
   #:tokenize (lambda (model text)
                (inference:tokenize (real-model-handle model) text))
   #:detokenize (lambda (model tokens)
                  (inference:detokenize (real-model-handle model) tokens))
   #:render-chat real-render-chat
   #:tokenize-chat real-tokenize-chat
   #:create-session real-create-session
   #:free-session real-free-session
   #:prefill real-prefill
   #:step real-step
   #:generate real-generate
   ;; Style assets: the width a steering vector must have, and the residual
   ;; stream a style's exemplars are measured from.
   #:embedding (lambda (model)
                 (inference:model-embedding (real-model-handle model)))
   #:residual-capture (lambda (model tokens layer)
                        (inference:residual-capture (real-model-handle model)
                                                    tokens layer))
   ;; real-step and real-generate pass the sampler to boom_llm_decode's sampled
   ;; session path.
   #:sampling? #t))
