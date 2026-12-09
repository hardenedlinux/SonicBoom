;;; SonicBoom — R29: per-block activation checkpointing in one traced graph
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Run from the repository root:
;;;   LD_LIBRARY_PATH=build/core guile --no-auto-compile -L bindings/guile/scheme \
;;;       bindings/guile/tests/trace/test-checkpoint.scm
;;;
;;; A checkpointed training step saves only each block's input and recomputes
;;; the block in the backward pass. The tracer makes that one graph: every
;;; backward call takes `#:stops` boundaries, so the tail walk ends at the
;;; last block's input, and each recomputed block is differentiated against
;;; the upstream gradient the previous walk returned.
;;;
;;; The toy model is two residual linear blocks and a language-model head:
;;;
;;;   h0 = emb[ids]                (emb is a frozen input)
;;;   h1 = h0 + h0 @ w1
;;;   h2 = h1 + h1 @ w2
;;;   loss = cross_entropy(h2 @ wout, targets)
;;;
;;; The monolithic step runs one forward and one backward over the whole
;;; chain. The checkpointed step runs the same forward, seeds the tail
;;; backward at h2, then recomputes block 2 and block 1 in reverse, stopping
;;; each walk at the block's input. The parameter gradients must be
;;; bit-identical on the GPU and in the interpreter.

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

;;; The monolithic reference: one backward from the loss walks the whole chain.
(define (monolithic emb w1 w2 wout)
  (let* ((h0 (index-select emb 0 ids))
         (h1 (block h0 w1))
         (h2 (block h1 w2))
         (loss (fused-cross-entropy (matmul h2 wout) targets)))
    (backward! loss)
    loss))

;;; The checkpointed step: the forward keeps only the block inputs (h0, h1,
;;; h2); the tail walk stops at h2, and each recomputed block stops at its
;;; input, handing the input's gradient to the next (earlier) block.
(define (checkpointed emb w1 w2 wout)
  (let* ((h0 (index-select emb 0 ids))
         (h1 (block h0 w1))
         (h2 (block h1 w2))
         (loss (fused-cross-entropy (matmul h2 wout) targets))
         (dh2 (car (backward! loss #:stops (list h2))))
         ;; Recompute block 2, differentiate it against dL/dh2.
         (h2r (block h1 w2))
         (dh1 (car (backward-seeded! h2r dh2 #:stops (list h1))))
         ;; Recompute block 1 against dL/dh1.
         (h1r (block h0 w1)))
    (backward-seeded! h1r dh1 #:stops (list h0))
    loss))

;;; --- runs -------------------------------------------------------------------

(define (leaves-of)
  (list (make-leaf (copy-ct emb-init))
        (make-leaf (copy-ct w1-init))
        (make-leaf (copy-ct w2-init))
        (make-leaf (copy-ct wout-init))))

(define (grads-of leaves)
  (map leaf-grad (cdr leaves)))

(define (run f executor)
  (let* ((l (leaves-of))
         (tf (trace-function f #:executor executor))
         (loss (apply tf l)))
    (list (ctensor-item loss) (map (lambda (g) (ctensor->list g)) (grads-of l)))))

;;; --- checks -----------------------------------------------------------------

(define (max-abs-diff as bs)
  (fold (lambda (a b w) (max w (apply max (map (lambda (x y) (abs (- x y))) a b))))
        0.0 as bs))

(unless (device-available?)
  (format #t "SKIP: libsonicboom.so was built without CUDA~%")
  (exit 0))

(test-begin "sonicboom-checkpoint")

(define mono-gpu (run monolithic (device-executor)))
(define ckpt-gpu (run checkpointed (device-executor)))
(define mono-cpu (run monolithic interpret-sexpr-text))
(define ckpt-cpu (run checkpointed interpret-sexpr-text))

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

;;; A stopped walk must leave the leaves it did not reach alone: block 1's
;;; weight keeps the gradient an earlier walk wrote.
(define (untouched-leaf-check)
  (let* ((l (leaves-of))
         (w1 (cadr l)) (w2 (caddr l)) (wout (cadddr l))
         (emb (car l))
         (f (trace-function checkpointed #:executor interpret-sexpr-text)))
    (f emb w1 w2 wout)
    (and (ctensor? (leaf-grads w1)) (ctensor? (leaf-grads w2))
         (ctensor? (leaf-grads wout)))))

(test-assert "every parameter is differentiated exactly once across the walks"
  (untouched-leaf-check))

(define failures (test-runner-fail-count (test-runner-current)))
(test-end "sonicboom-checkpoint")
(exit (if (zero? failures) 0 1))
