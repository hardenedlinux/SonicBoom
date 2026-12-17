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
    ("system" #t)))

(define (engine-mode opts)
  (let ((v (opt-value opts "engine")))
    (cond ((not v) 'engine)
          ((member v '("engine" "auto")) 'engine)
          ((equal? v "graph")
           (die "chat has no traced graph path; use `boom eval --engine graph'"))
          (else (die "--engine must be engine")))))

(define (template-family arch)
  (cond ((string-prefix? "gemma" arch) 'gemma)
        ((string-prefix? "qwen" arch) 'qwen)
        (else (die "no chat template for architecture ~a" arch))))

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
                  (generate-stream model session prompt max-tokens
                                   (lambda (token chunk)
                                     (when (string? chunk)
                                       (display chunk)
                                       (force-output)))
                                   #:temperature temperature
                                   #:min-p min-p
                                   #:seed seed)
                  (newline)
                  (when (> temperature 0.0)
                    (format (current-error-port) "[seed ~a]~%" seed))
                  (loop messages)))))))))))
