;;; SonicBoom command line — entry point.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; `boom SUBCOMMAND [OPTIONS]', in the style of GNU Artanis's `art'.  Each
;;; subcommand is a module (sonicboom cli NAME) exporting `run' (the argument
;;; list, without the subcommand) and `help' (a thunk printing its usage).
;;; Modules are resolved on demand, so `boom version' does not load a
;;; tokenizer or open the library's model machinery.

(define-module (sonicboom cli main)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common))

;; Kept equal to the CMake project VERSION; `boom version' also prints the
;; library's build fingerprint, which is what identifies a build.
(define %version "0.2.1")

(define %commands
  '(("chat"    "interactive chat with a GGUF model")
    ("serve"   "run the OpenAI-compatible API server")
    ("image"   "generate images from a diffusion model directory")
    ("video"   "generate videos from a Wan2.2 video model directory")
    ("tts"     "synthesize speech from a TTS model directory")
    ("matte"   "remove image background and write an RGBA PNG")
    ("foley"   "synthesize Foley sound effects from video or text")
    ("music"   "generate 48 kHz stereo music from a prompt")
    ("classify" "classify JSONL records with a multi-head XLM-R model")
    ("prep"    "tokenize ChatML JSONL into training shards")
    ("train"   "LoRA fine-tune, export merged weights or an adapter")
    ("export"  "merge a checkpoint into base weights or write an adapter")
    ("eval"    "batch greedy evaluation over ChatML JSONL")
    ("quant"   "quantize safetensors to a GGUF file")
    ("prune"   "shrink the vocabulary to a corpus, losslessly")
    ("tune"    "forward arguments to sb-tune")
    ("version" "print version and build fingerprint")))

(define (print-help)
  (display "\
Usage: boom [--remote URL] COMMAND [OPTIONS]

SonicBoom native runtime command line.

  --remote URL   send the command to a running `boom serve' server
                 (chat, image, tts, matte, foley, music, classify, video, models)

Commands:
")
  (for-each (lambda (c)
              (format #t "  ~a~12t~a~%" (car c) (cadr c)))
            %commands)
  (display "  help      show help for a command

Run `boom help COMMAND' for a command's options.
"))

(define (build-info)
  (catch #t
    (lambda ()
      (let ((ffi (resolve-interface '(sonicboom ffi))))
        ((module-ref ffi 'build-info))))
    (lambda (key . args) #f)))

(define (print-version)
  (format #t "SonicBoom ~a~%" %version)
  (let ((info (build-info)))
    (if (not (and (list? info) (pair? info)))
        (format #t "build   (libsonicboom.so did not report build info)~%")
        (let* ((ref (lambda (k) (assoc-ref info k)))
               (llvm (ref 'llvm))
               (cuda (ref 'cuda))
               (commit (ref 'git_commit))
               (tag (ref 'git_tag)))
          (format #t "build   ~a~@[ (~a)~]  ~a  LLVM ~a~%"
                  (if (and (string? commit) (not (string-null? commit)))
                      commit "unknown")
                  (and (string? tag) (not (string-null? tag)) tag)
                  (or (ref 'build_type) "unknown")
                  (or (and llvm (assoc-ref llvm 'version)) "unknown"))
          (if (and cuda (assoc-ref cuda 'enabled))
              (format #t "cuda    ~a (toolkit ~a)~%"
                      (string-join (map (lambda (a) (format #f "~a" a))
                                        (or (assoc-ref cuda 'archs) '()))
                                   ",")
                      (or (assoc-ref cuda 'toolkit) "unknown"))
              (format #t "cuda    disabled~%"))
          (format #t "platform ~a~%" (or (ref 'platform) "unknown"))))))

(define (version-help)
  (display "\
Usage: boom version

Print the SonicBoom version, the build fingerprint of the loaded
libsonicboom.so (commit, release, LLVM and the CUDA configuration) and the
platform.
"))

(define (module-help name)
  (if (string=? name "version")
      (version-help)
      (let ((iface (resolve-interface (list 'sonicboom 'cli (string->symbol name)))))
        ((module-ref iface 'help)))))

(define (dispatch name args)
  ;; resolve-module loads the subcommand's module; #:ensure #f makes an
  ;; unknown name return #f instead of signalling, so an error raised *inside*
  ;; a subcommand is not mistaken for an unknown command.
  (let ((mod (resolve-module (list 'sonicboom 'cli (string->symbol name))
                             #:ensure #f)))
    (if mod
        ((module-ref mod 'run) args)
        (begin
          (format (current-error-port) "boom: unknown command: ~a~%" name)
          (format (current-error-port) "Run `boom --help' for the command list.~%")
          (exit 1)))))

(define (remote-option argv)
  ;; --remote URL COMMAND ... or --remote=URL COMMAND ...
  (and (pair? argv)
       (let ((first (car argv)))
         (cond
          ((string=? first "--remote")
           (if (and (pair? (cdr argv)) (not (string-null? (cadr argv))))
               (cons (cadr argv) (cddr argv))
               (begin
                 (format (current-error-port)
                         "boom: --remote needs a URL (try --help)~%")
                 (exit 1))))
          ((string-prefix? "--remote=" first)
           (let ((url (substring first (string-length "--remote="))))
             (if (string-null? url)
                 (begin
                   (format (current-error-port)
                           "boom: --remote needs a URL (try --help)~%")
                   (exit 1))
                 (cons url (cdr argv)))))
          (else #f)))))

(define (main argv)
  (cond
   ((remote-option argv)
    => (lambda (r)
         (let ((iface (resolve-interface '(sonicboom cli remote))))
           ((module-ref iface 'run-remote) (car r) (cdr r)))))
   ((null? argv) (print-help))
   ((member (car argv) '("-h" "--help" "help"))
    (if (and (string=? (car argv) "help") (pair? (cdr argv)))
        (module-help (cadr argv))
        (print-help)))
   ((member (car argv) '("version" "--version" "-V"))
    (if (and (pair? (cdr argv))
             (member (cadr argv) '("-h" "--help")))
        (version-help)
        (print-version)))
   (else (dispatch (car argv) (cdr argv)))))

(main (cdr (command-line)))
