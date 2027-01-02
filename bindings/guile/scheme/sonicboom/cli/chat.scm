;;; SonicBoom command line — `boom chat'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; An interactive chat over a local GGUF model, in-process and without a
;;; server: every turn renders the conversation so far with the model family's
;;; chat template, tokenizes it, and streams the reply.  The template family
;;; comes from the model's own architecture string.

(define-module (sonicboom cli chat)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (ice-9 rdelim)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom inference)
  #:use-module (sonicboom serve chat-template)
  #:export (run help))

(define (help)
  "Print the chat usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom chat --model PATH [options]

Interactive chat with a local model, decoded by the LLM engine (KV cache,
captures and speculative decode).  The conversation is kept in memory and
re-rendered with the model family's chat template on every turn.

Options:
  --model PATH     GGUF model file or merged model directory (required)
  --tokenizer FILE GGUF that supplies the tokenizer and the metadata template
                   for a merged safetensors model (default: a sibling GGUF,
                   or the export's recorded tokenizer source)
  --engine MODE    engine (default); graph is not supported by chat, use
                   `boom eval --engine graph' for the traced device graphs
  --n-ctx N        context length in tokens (default 2048)
  --temp X         sampling temperature; 0 is greedy (default 0.8)
  --min-p X        minimum relative probability cutoff, 0 disables (default 0)
  --seed N         sampling seed (default 0)
  --max-tokens N   maximum tokens per reply (default 512)
  --system TEXT    system message for the conversation
  --kv-gc[=ON]     generational KV cache GC for this session: on (default when
                   passed, or an explicit value), or off to pin strict mode
  --kv-gc-budget N max physical KV length before a GC cycle (default 1024)
  --kv-gc-sink N   attention-sink slots kept at the front (default 4)
  --kv-gc-young N  young-generation slots kept at the tail (default 256)
  -h, --help       show this help

A merged safetensors model is converted once to a q8_0 GGUF cached under
$XDG_CACHE_HOME/sonicboom/engine (or ~/.cache/sonicboom/engine) and the engine
loads that.

Commands while chatting: /exit or /quit ends the session.
")
  (newline))

(define %spec
  '(("model" #t) ("tokenizer" #t) ("engine" #t) ("n-ctx" #t) ("temp" #t)
    ("temperature" #t) ("min-p" #t) ("seed" #t) ("max-tokens" #t)
    ("system" #t)
    ("kv-gc" 'optional) ("kv-gc-budget" #t) ("kv-gc-sink" #t)
    ("kv-gc-young" #t)))

(define (engine-mode opts)
  (let ((v (opt-value opts "engine")))
    (cond ((not v) 'engine)
          ((member v '("engine" "auto")) 'engine)
          ((equal? v "graph")
           (die "chat has no traced graph path; use `boom eval --engine graph'"))
          (else (die "--engine must be engine")))))

(define (template-family arch)
  (cond ((string=? arch "qwen4exp") 'qwen4)
        ((string-prefix? "gemma" arch) 'gemma)
        ((string-prefix? "qwen" arch) 'qwen)
        (else (die "no chat template for architecture ~a" arch))))

;; A turn ends at the model's declared EOS ids and at the template's own
;; end-of-turn markers (Qwen's <|im_end|>/<|endoftext|>, Gemma's
;; <turn|>/<eos>), each tokenized as one control token.
(define (chat-stop-ids model family)
  (delete-duplicates
   (append (model-eos model)
           (filter-map
            (lambda (s)
              (let ((ids (tokenize-segments model (list (cons 'special s)))))
                (and (pair? ids) (last ids))))
            (template-eos-strings family)))))

;; A qwen4 reply with thinking on starts inside the open <think> block the
;; template wrote: the text up to </think> is the model's reasoning, not the
;; answer. Route it to stderr under one [thinking] tag and stream the answer
;; on stdout, so the reasoning preamble is never untagged body text. Markers
;; may be split across chunks, so a short tail is held back until the next
;; chunk (or finish) resolves it.
(define (qwen4-stream)
  (let ((pending "")
        (in-think #t)
        (reason-begun #f)
        (content-begun #f))
    (define (emit text)
      (unless (string-null? text)
        (if in-think
            (begin
              (unless reason-begun
                (format (current-error-port) "[thinking] ")
                (set! reason-begun #t))
              (display text (current-error-port))
              (force-output (current-error-port)))
            (begin
              (when (and reason-begun (not content-begun))
                (newline (current-error-port))
                (set! content-begun #t))
              (display text)
              (force-output)))))
    (define (find-marker s)
      (let ((open (string-contains s "<think>"))
            (close (string-contains s "</think>")))
        (cond ((and open close)
               (if (< open close) (cons open "<think>") (cons close "</think>")))
              (open (cons open "<think>"))
              (close (cons close "</think>"))
              (else #f))))
    (define (feed chunk)
      (set! pending (string-append pending chunk))
      (let loop ()
        (let ((m (find-marker pending)))
          (if (not m)
              (when (> (string-length pending) 7)
                (let ((cut (- (string-length pending) 7)))
                  (emit (substring pending 0 cut))
                  (set! pending (substring pending cut))))
              (let ((idx (car m)) (mark (cdr m)))
                (emit (substring pending 0 idx))
                (set! pending (substring pending (+ idx (string-length mark))))
                (set! in-think (equal? mark "<think>"))
                (loop))))))
    (define (finish)
      (emit pending)
      (set! pending "")
      (when reason-begun (newline (current-error-port))))
    (cons feed finish)))

(define (interactive?)
  (catch #t
    (lambda () (isatty? (current-input-port)))
    (lambda args #f)))

(define (message role content)
  (list (cons "role" role) (cons "content" content)))

(define (run argv)
  "Run the chat subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "chat")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model-path (require-option opts "model" "GGUF model file"))
             (n-ctx (opt-integer opts "n-ctx" 2048))
             (temperature (opt-number opts "temp"
                                      (opt-number opts "temperature" 0.8)))
             (min-p (opt-number opts "min-p" 0.0))
             (seed (opt-integer opts "seed" 0))
             (max-tokens (opt-integer opts "max-tokens" 512))
             (system-text (opt-string opts "system" #f)))
        (unless (> n-ctx 0) (die "--n-ctx must be positive"))
        (unless (> max-tokens 0) (die "--max-tokens must be positive"))
        (unless (and (>= min-p 0.0) (<= min-p 1.0))
          (die "--min-p must be in [0, 1]"))
        (engine-mode opts)
        (let* ((tokenizer (or (resolve-tokenizer model-path
                                                 (opt-value opts "tokenizer"))
                              (die "no tokenizer GGUF found for ~a; pass --tokenizer"
                                   model-path)))
               (engine-file (engine-gguf model-path tokenizer))
               (model (load-model engine-file))
               (arch (model-arch model))
               (family (template-family arch))
               (session (make-session model n-ctx))
               (interactive (interactive?)))
          ;; Apply the session's gkvgc config (if any) before the first turn:
          ;; --kv-gc[=on|off] with optional tuning knobs. A session never given
          ;; a flag follows the SONICBOOM_KV_GC* environment exactly.
          (let ((gc-on (opt-value opts "kv-gc")))
            (when gc-on
              (set-kv-gc! session
                          (make-kv-gc-config-bv
                           (not (and (string? gc-on)
                                     (or (string=? gc-on "off")
                                         (string=? gc-on "false"))))
                           #:budget (opt-integer opts "kv-gc-budget" 0)
                           #:n-sink (opt-integer opts "kv-gc-sink" 0)
                           #:n-young (opt-integer opts "kv-gc-young" 0)))))
          (format #t "~a (~a, ~a template, context ~a)~%"
                  (path-basename model-path) arch family n-ctx)
          (let loop ((messages (if system-text
                                   (list (message "system" system-text))
                                   '())))
            (when interactive
              (format (current-error-port) "you> ")
              (force-output (current-error-port)))
            (let ((line (read-line (current-input-port))))
              (cond
               ((eof-object? line)
                (when interactive (newline))
                #t)
               ((member (string-trim-both line) '("/exit" "/quit"))
                #t)
               ((string-null? (string-trim-both line))
                (loop messages))
               (else
                (let* ((user (string-trim-both line))
                       (messages (append messages (list (message "user" user))))
                       (segments (render-chat-template-segments family messages))
                       (prompt (tokenize-segments model segments)))
                  (when interactive
                    (format (current-error-port) "~a> " arch)
                    (force-output (current-error-port)))
                  (let* ((thinking (and (eq? family 'qwen4) (qwen4-stream)))
                         (feed (and thinking (car thinking)))
                         (finish (and thinking (cdr thinking))))
                    (generate-stream model session prompt max-tokens
                                     (lambda (token chunk)
                                       (when (string? chunk)
                                         (if feed
                                             (feed chunk)
                                             (begin
                                               (display chunk)
                                               (force-output)))))
                                     #:temperature temperature
                                     #:min-p min-p
                                     #:seed seed
                                     #:stop-ids (chat-stop-ids model family))
                    (when finish (finish)))
                  (newline)
                  (when (> temperature 0.0)
                    (format (current-error-port) "[seed ~a]~%" seed))
                  (loop messages)))))))))))
