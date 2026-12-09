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
  #:use-module (sonicboom inference)
  #:use-module (sonicboom serve chat-template)
  #:export (run help))

(define (help)
  "Print the chat usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom chat --model FILE.gguf [options]

Interactive chat with a local GGUF model.  The conversation is kept in memory
and re-rendered with the model family's chat template on every turn.

Options:
  --model FILE     GGUF model file (required)
  --n-ctx N        context length in tokens (default 2048)
  --temp X         sampling temperature; 0 is greedy (default 0.8)
  --seed N         sampling seed (default 0)
  --max-tokens N   maximum tokens per reply (default 512)
  --system TEXT    system message for the conversation
  -h, --help       show this help

Commands while chatting: /exit or /quit ends the session.
")
  (newline))

(define %spec
  '(("model" #t) ("n-ctx" #t) ("temp" #t) ("temperature" #t)
    ("seed" #t) ("max-tokens" #t) ("system" #t)))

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
             (seed (opt-integer opts "seed" 0))
             (max-tokens (opt-integer opts "max-tokens" 512))
             (system-text (opt-string opts "system" #f)))
        (unless (> n-ctx 0) (die "--n-ctx must be positive"))
        (unless (> max-tokens 0) (die "--max-tokens must be positive"))
        (let* ((model (load-model model-path))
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
                                   #:seed seed)
                  (newline)
                  (when (> temperature 0.0)
                    (format (current-error-port) "[seed ~a]~%" seed))
                  (loop messages)))))))))))
