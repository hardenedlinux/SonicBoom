;;; SonicBoom command line — `boom export'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Standalone export of a checkpoint written by `boom train': merge the LoRA
;;; factors into the base weights (float32 safetensors plus the model
;;; description), write a PEFT adapter, or both.  The rank comes from the
;;; checkpoint's factor shapes; alpha defaults to twice the rank and can be
;;; given with `--lora'.

(define-module (sonicboom cli export)
  #:use-module (srfi srfi-1)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom cli trainlib)
  #:use-module (sonicboom trace tensor)
  #:use-module (sonicboom trace tracer)
  #:export (run help))

(define (help)
  "Print the export usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom export --model PATH --ckpt FILE [--merged DIR] [--adapter DIR]

Merge a `boom train' checkpoint into the base model, write a PEFT adapter, or
both.  At least one of --merged and --adapter is required.

Options:
  --model PATH    base model.safetensors or its directory (required)
  --ckpt FILE     checkpoint saved by `boom train' (required)
  --merged DIR    write DIR/model.safetensors and the model description
                  (the logits are checked)
  --dtype TYPE    stored weight type for --merged: f32 or bf16, rounded to
                  nearest even (default: the base model's dtype)
  --adapter DIR   write DIR/adapter_model.safetensors and adapter_config.json
  --def FILE      optional model definition (.def)
  --gguf FILE     GGUF used for hyper-parameters (default: a sibling *.gguf,
                  then config.json)
  --lora r=N,alpha=M  adapter rank/alpha (default: rank from the checkpoint,
                  alpha = 2 * rank)
  -h, --help      show this help
")
  (newline))

(define %spec
  '(("model" #t) ("ckpt" #t) ("merged" #t) ("adapter" #t)
    ("def" #t) ("gguf" #t) ("lora" #t) ("dtype" #t)))

(define (parse-lora text)
  (let loop ((parts (string-split text #\,)) (r #f) (alpha #f))
    (if (null? parts)
        (cons r alpha)
        (let* ((part (car parts))
               (eq (string-index part #\=)))
          (unless eq (die "--lora: expected r=N,alpha=M, got ~a" part))
          (let ((key (substring part 0 eq))
                (val (string->number (substring part (+ eq 1)
                                                (string-length part)))))
            (unless (and (integer? val) (> val 0))
              (die "--lora: ~a is not a positive integer" part))
            (cond ((string=? key "r") (loop (cdr parts) val alpha))
                  ((string=? key "alpha") (loop (cdr parts) r val))
                  (else (die "--lora: unknown key ~a" key))))))))

(define (checkpoint-rank path)
  (let ((shapes (read-checkpoint-shapes path)))
    (let ((a0 (assoc "a0" shapes)))
      (unless a0
        (die "~a has no adapter entry 'a0'; is it a `boom train' checkpoint?"
             path))
      (cadr (cdr a0)))))

(define (run argv)
  "Run the export subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "export")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let ((model-path (require-option opts "model" "safetensors or directory"))
            (ckpt (require-option opts "ckpt" "checkpoint file"))
            (merged (opt-string opts "merged" #f))
            (adapter (opt-string opts "adapter" #f))
            (def-path (opt-string opts "def" #f))
            (gguf-path (opt-string opts "gguf" #f))
            (dtype-name (opt-string opts "dtype" #f))
            (lora (let ((s (opt-string opts "lora" #f)))
                    (and s (parse-lora s)))))
        (unless (or merged adapter)
          (die "nothing to do: give --merged DIR and/or --adapter DIR"))
        (let* ((c (load-mcfg model-path #:def-path def-path #:gguf-path gguf-path))
               (dtype (parse-dtype
                       (or dtype-name
                           (if (eq? (mcfg-storage-dtype c) 'bf16)
                               "bf16" "f32"))))
               (bs (call-with-values (lambda () (open-base c)) list))
               (store (car bs))
               (base (cadr bs))
               (rank0 (checkpoint-rank ckpt))
               (rank (or (and lora (car lora)) rank0))
               (alpha (or (and lora (cdr lora)) (* 2 rank)))
               (_ (unless (= rank rank0)
                    (die "--lora rank ~a disagrees with the checkpoint's ~a"
                         rank rank0)))
               (ad0 (make-adapters c rank))
               (ad (fresh-leaves ad0))
               (ms (fresh-leaves (make-moments ad0)))
               (vs (fresh-leaves (make-moments ad0)))
               (s (make-leaf (make-step))))
          (load-checkpoint! ckpt ad ms vs s)
          (format #t "checkpoint step ~a, rank ~a, alpha ~a (scale ~a)~%"
                  (- (step-ref s) 1) rank alpha (/ alpha rank))
          (when adapter
            (write-adapter! c ad rank alpha adapter))
          (when merged
            (write-merged! c base ad merged rank alpha #:dtype dtype
                           #:store store)))))))
