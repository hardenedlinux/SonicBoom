;;; SonicBoom command line — `boom serve'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Runs the OpenAI-compatible server in this process by replacing the
;;; interpreter with the server's own entry module, so signals and the exit
;;; status belong to the server.  The server script is found through the load
;;; path the wrapper installed, which works in a build tree and under an
;;; installation alike.

(define-module (sonicboom cli serve)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:export (run help))

(define (help)
  "Print the serve usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom serve --model FILE.gguf [options]

Run the OpenAI-compatible API server on a local GGUF model.

Options:
  --model FILE     GGUF model file (required)
  --host ADDR      bind address (default 127.0.0.1)
  --port N         port (default 8000)
  --n-ctx N        context length in tokens (default 16384)
  --model-id ID    the model name clients ask for (default: the file name)
  --backend NAME   real (default) or mock
  -h, --help       show this help

Endpoints: /v1/chat/completions, /v1/completions, /v1/models and the rest of
the server's OpenAI-compatible surface.
")
  (newline))

(define %spec
  '(("model" #t) ("host" #t) ("port" #t) ("n-ctx" #t) ("model-id" #t)
    ("backend" #t)))

(define (find-load-path-file rel)
  (let ((hits (filter (lambda (d)
                        (file-exists? (string-append d "/" rel)))
                      %load-path)))
    (and (pair? hits) (string-append (car hits) "/" rel))))

(define (run argv)
  "Run the serve subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "serve")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model-path (require-option opts "model" "GGUF model file"))
             (host (opt-string opts "host" "127.0.0.1"))
             (port (opt-integer opts "port" 8000))
             (n-ctx (opt-integer opts "n-ctx" 16384))
             (model-id (opt-string opts "model-id"
                                   (let ((base (path-basename model-path)))
                                     (if (ends-with? base ".gguf")
                                         (substring base 0
                                                    (- (string-length base) 5))
                                         base))))
             (backend (opt-string opts "backend" "real"))
             (script (find-load-path-file "sonicboom/serve/app.scm")))
        (unless script
          (die "cannot find sonicboom/serve/app.scm on the load path"))
        (unless (member backend '("real" "mock"))
          (die "--backend must be real or mock"))
        (execlp "guile" "guile" "--no-auto-compile" script
                "--host" host
                "--port" (number->string port)
                "--backend" backend
                "--model" model-path
                "--model-id" model-id
                "--context-length" (number->string n-ctx))))))
