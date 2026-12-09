;;; SonicBoom — R29: activation checkpointing via a tensor-seeded VJP
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Run from the repository root:
;;;   LD_LIBRARY_PATH=build/core guile --no-auto-compile -L bindings/guile/scheme \
;;;       bindings/guile/tests/trace/test-checkpoint.scm
;;;
;;; Activation checkpointing trains one traced step per layer: the forward pass
;;; saves only each layer's input, and the backward pass recomputes the layer's
;;; forward from that input and differentiates it against the upstream
;;; gradient with `backward-seeded!`. This test checks that the blockwise path
;;; produces the same parameter gradients, bit for bit, as one monolithic
;;; forward + `backward!` over the whole model, on the GPU and in the
;;; interpreter.
;;;
;;; The toy model is two residual linear blocks and a language-model head:
;;;
;;;   h0 = emb[ids]                (emb is a frozen input)
;;;   h1 = h0 + h0 @ w1
;;;   h2 = h1 + h1 @ w2
;;;   loss = cross_entropy(h2 @ wout, targets)
;;;
;;; The monolithic step runs the whole chain in one trace. The checkpointed
;;; step runs three forward traces (h0, h1, h2), a tail trace that computes the
;;; loss and backpropagates to h2, and one seeded-VJP trace per block in
;;; reverse order. Every trace is replayed on the same executor.

(use-modules (srfi srfi-1)
             (srfi srfi-64)
             (ice-9 format)
             (sonicboom trace tensor)
             (sonicboom trace symbolic)
             (sonicboom trace tracer)
             (sonicboom trace interp)
             (sonicboom trace fused)
             (sonicboom trace backward)
             (sonicboom trace device))

;;; --- problem size -----------------------------------------------------------

(define V 20)                    ; vocabulary / embedding rows
(define D 16)                    ; hidden size
(define T 12)                    ; sequence length

;;; --- deterministic init -----------------------------------------------------

(define seed 2902)
(define (rand)
  (set! seed (modulo (+ (* seed 1103515245) 12345) 2147483648))
  (- (* 2.0 (/ seed 2147483648.0)) 1.0))

(define (rand-ct shape scale)
  (make-ctensor 'float32 shape
                (map (lambda (_) (* scale (rand)))
                     (iota (shape-numel shape)))))

(define emb-init (rand-ct (list V D) 0.2))
(define w1-init (rand-ct (list D D) 0.15))
(define w2-init (rand-ct (list D D) 0.15))
(define wout-init (rand-ct (list D V) 0.2))

(define ids (make-ctensor 'int32 (list T) (map (lambda (i) (modulo (* 5 i) V)) (iota T))))
(define targets (make-ctensor 'int32 (list T) (map (lambda (i) (modulo (* 7 i) V)) (iota T))))

(define (copy-ct t)
  (make-ctensor (ctensor-dtype t) (ctensor-shape t) (ctensor-data t)))

;;; --- the model --------------------------------------------------------------

(define (block h w) (add h (matmul h w)))

(define (monolithic emb w1 w2 wout)
  (let* ((h0 (index-select emb 0 ids))
         (h1 (block h0 w1))
         (h2 (block h1 w2))
         (loss (fused-cross-entropy (matmul h2 wout) targets)))
    (backward! loss)
    loss))

;;; Checkpointed pieces: one traced function each. The forward traces return
;;; the block's output; the tail returns the loss and leaves dL/dh in the
;;; hidden leaf's grad slot; a VJP trace recomputes a block from its saved
;;; input and differentiates against the upstream gradient.

(define (head-fwd emb) (index-select emb 0 ids))
(define (block-fwd h w) (block h w))
(define (tail h wout)
  (let ((loss (fused-cross-entropy (matmul h wout) targets)))
    (backward! loss)
    loss))
(define (block-vjp h w dy)
  (let ((out (block h w)))
    (backward-seeded! out dy)
    out))

;;; --- runs -------------------------------------------------------------------

(define (leaves-of)
  (list (make-leaf (copy-ct emb-init))
        (make-leaf (copy-ct w1-init))
        (make-leaf (copy-ct w2-init))
        (make-leaf (copy-ct wout-init))))

(define (grads-of leaves)
  (map leaf-grad (cdr leaves)))

(define (run-monolithic executor)
  (let* ((l (leaves-of))
         (f (trace-function monolithic #:executor executor))
         (loss (apply f l)))
    (list (ctensor-item loss) (map (lambda (g) (ctensor->list g)) (grads-of l)))))

(define (run-checkpointed executor)
  (let* ((l (leaves-of))
         (emb (car l)) (w1 (cadr l)) (w2 (caddr l)) (wout (cadddr l))
         (f-head (trace-function head-fwd #:executor executor))
         (f-block (trace-function block-fwd #:executor executor))
         (f-tail (trace-function tail #:executor executor))
         (f-vjp (trace-function block-vjp #:executor executor))
         ;; Forward: keep each block's input; the block outputs are needed to
         ;; produce the next input.
         (h0 (copy-ct (f-head emb)))
         (h1 (copy-ct (f-block (make-leaf h0) w1)))
         (h2 (copy-ct (f-block (make-leaf h1) w2)))
         ;; Tail: loss and dL/dh2.
         (h2-leaf (make-leaf h2))
         (loss (f-tail h2-leaf wout))
         (dh2 (copy-ct (leaf-grad h2-leaf)))
         ;; Reverse: recompute each block and run its adjoint against dY.
         (h1-leaf (make-leaf h1))
         (_ (f-vjp h1-leaf w2 (make-leaf dh2)))
         (dh1 (copy-ct (leaf-grad h1-leaf)))
         (h0-leaf (make-leaf h0))
         (_ (f-vjp h0-leaf w1 (make-leaf dh1))))
    (list (ctensor-item loss)
          (list (ctensor->list (leaf-grad w1))
                (ctensor->list (leaf-grad w2))
                (ctensor->list (leaf-grad wout))))))

;;; --- checks -----------------------------------------------------------------

(define (max-abs-diff as bs)
  (fold (lambda (a b w) (max w (apply max (map (lambda (x y) (abs (- x y))) a b))))
        0.0 as bs))

(unless (device-available?)
  (format #t "SKIP: libsonicboom.so was built without CUDA~%")
  (exit 0))

(test-begin "sonicboom-checkpoint")

(define mono-gpu (run-monolithic (device-executor)))
(define ckpt-gpu (run-checkpointed (device-executor)))
(define mono-cpu (run-monolithic interpret-sexpr-text))
(define ckpt-cpu (run-checkpointed interpret-sexpr-text))

(define (grads r) (cadr r))
(define (loss r) (car r))

(format #t "~%loss monolithic ~a checkpointed ~a~%"
        (loss mono-gpu) (loss ckpt-gpu))
(format #t "GPU grads vs monolithic: ~e | interpreter: ~e~%"
        (max-abs-diff (grads ckpt-gpu) (grads mono-gpu))
        (max-abs-diff (grads ckpt-cpu) (grads mono-cpu)))

(test-assert "the checkpointed loss matches the monolithic loss"
  (zero? (abs (- (loss mono-gpu) (loss ckpt-gpu)))))
(test-assert "the checkpointed GPU gradients are bit-identical to monolithic"
  (zero? (max-abs-diff (grads ckpt-gpu) (grads mono-gpu))))
(test-assert "the checkpointed interpreter gradients are bit-identical to monolithic"
  (zero? (max-abs-diff (grads ckpt-cpu) (grads mono-cpu))))
(test-assert "the GPU and interpreter agree bit for bit"
  (and (zero? (abs (- (loss mono-gpu) (loss mono-cpu))))
       (zero? (max-abs-diff (grads mono-gpu) (grads mono-cpu)))))

(define failures (test-runner-fail-count (test-runner-current)))
(test-end "sonicboom-checkpoint")
(exit (if (zero? failures) 0 1))
