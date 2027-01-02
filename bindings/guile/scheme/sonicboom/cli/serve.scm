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
;;;
;;; --model accepts either a GGUF file (the OpenAI chat surface) or an image
;;; model directory (the MOSS-Image surface); detect-model-kind decides from
;;; the model's metadata, never the file name.  --image-model names the image
;;; model explicitly alongside a chat model, as before.

(define-module (sonicboom cli serve)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
  #:export (run help))

(define (help)
  "Print the serve usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom serve --model PATH [options]

Run the OpenAI-compatible API server.  PATH is a GGUF model file (chat
endpoints) or an image model directory (MOSS-Image; the image endpoint), as
identified from the model's metadata.

Options:
  --model PATH     GGUF model file or image model directory
  --image-model DIR  image model directory served alongside a chat model
  --models-dir DIR auto-discover chat, image, video, TTS, matte, Foley and
                   classifier models under DIR and serve them together
  --host ADDR      bind address (default 127.0.0.1)
  --port N         port (default 8000)
  --n-ctx N        context length in tokens (default 16384)
  --model-id ID    the model name clients ask for (default: the file name)
  --backend NAME   real (default) or mock
  --kv-gc[=ON]     generational KV cache GC for every served session: on
                   (default when passed), or off to pin strict mode
  --kv-gc-budget N max physical KV length before a GC cycle (default 1024)
  --kv-gc-sink N   attention-sink slots kept at the front (default 4)
  --kv-gc-young N  young-generation slots kept at the tail (default 256)
  -h, --help       show this help

Endpoints: /v1/chat/completions, /v1/completions, /v1/images/generations,
/v1/audio/speech, /v1/videos/generations, /v1/jobs/:id, /v1/images/matte,
/v1/audio/foley, /v1/classify, /v1/models and the built-in Web UI at /.
")
  (newline))

(define %spec
  '(("model" #t) ("image-model" #t) ("models-dir" #t) ("host" #t)
    ("port" #t) ("n-ctx" #t) ("model-id" #t) ("backend" #t)
    ("kv-gc" 'optional) ("kv-gc-budget" #t) ("kv-gc-sink" #t)
    ("kv-gc-young" #t)))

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
      (let* ((model-arg (opt-string opts "model" #f))
             (image-arg (opt-string opts "image-model" #f))
             (models-dir (opt-string opts "models-dir" #f))
             (host (opt-string opts "host" "127.0.0.1"))
             (port (opt-integer opts "port" 8000))
             (n-ctx (opt-integer opts "n-ctx" 16384))
             (backend (opt-string opts "backend" "real"))
             (script (find-load-path-file "sonicboom/serve/app.scm")))
        (unless script
          (die "cannot find sonicboom/serve/app.scm on the load path"))
        (unless (member backend '("real" "mock"))
          (die "--backend must be real or mock"))
        (let* ((kind (and model-arg (detect-model-kind model-arg))))
          (when (and (eq? kind 'image) image-arg)
            (die "give the image model once: --model DIR, not also --image-model"))
          (when (and model-arg (eq? kind 'llm-weights))
            (die "~a is a safetensors model directory; serve needs a GGUF chat \
model or an image model directory" model-arg))
          (when (and models-dir
                     (not (and (file-exists? models-dir)
                               (file-is-directory? models-dir))))
            (die "--models-dir is not a directory: ~a" models-dir))
          (unless (or model-arg image-arg models-dir)
            (die "missing required option --model (GGUF model file or image \
model directory), --image-model or --models-dir"))
          (let* ((image-kind (and image-arg (not (eq? kind 'image))
                                 (detect-model-kind image-arg)))
                (image-only? (or (eq? kind 'image)
                                 (and (not model-arg) image-arg
                                      (not models-dir)))))
            (when (and image-kind (not (eq? image-kind 'image)))
              (die "~a is not an image model" image-arg))
            (let* ((base (and model-arg (path-basename model-arg)))
                   (model-id (and model-arg
                                  (opt-string opts "model-id"
                                              (if (ends-with? base ".gguf")
                                                  (substring base 0
                                                             (- (string-length base) 5))
                                                  base))))
                   (mode-args
                    (if image-only?
                        (list "--image-only" "1"
                              "--image-model" (or image-arg model-arg))
                        (append
                         (if model-arg
                             (list "--model" model-arg
                                   "--model-id" model-id
                                   "--context-length" (number->string n-ctx))
                             '())
                         (if image-arg
                             (list "--image-model" image-arg)
                             '()))))
                   (kv-gc-args
                    (if (opt-value opts "kv-gc")
                        (append
                         (let ((v (opt-value opts "kv-gc")))
                           (list "--kv-gc"
                                 (if (and (string? v)
                                          (or (string=? v "off")
                                              (string=? v "false")))
                                     "off" "on")))
                         (if (opt-value opts "kv-gc-budget")
                             (list "--kv-gc-budget"
                                   (opt-value opts "kv-gc-budget"))
                             '())
                         (if (opt-value opts "kv-gc-sink")
                             (list "--kv-gc-sink" (opt-value opts "kv-gc-sink"))
                             '())
                         (if (opt-value opts "kv-gc-young")
                             (list "--kv-gc-young"
                                   (opt-value opts "kv-gc-young"))
                             '()))
                        '()))
                   (args (append (list "--host" host
                                       "--port" (number->string port)
                                       "--backend" backend)
                                 mode-args
                                 kv-gc-args
                                 (if models-dir
                                     (list "--models-dir" models-dir)
                                     '()))))
              (apply execlp "guile" "guile" "--no-auto-compile" script args))))))))
