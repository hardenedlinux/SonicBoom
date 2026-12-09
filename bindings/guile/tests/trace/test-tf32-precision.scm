;;; SonicBoom — R29: the opt-in TF32 training precision
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Run from the repository root:
;;;   LD_LIBRARY_PATH=build/core guile --no-auto-compile -L bindings/guile/scheme \
;;;       bindings/guile/tests/trace/test-tf32-precision.scm
;;;
;;; `(device-executor #:precision 'tf32)` routes the training contraction ops to
;;; the fast kernels: forward matmul and dB take the tiled f32 GEMM, dA takes
;;; the TF32 tensor-core NT GEMM. The strict executor (the default) keeps the
;;; double-accumulation reference kernels. This test runs one matmul-training
;;; step three ways from identical parameters:
;;;
;;;   - the default executor and an explicit 'strict executor, which must agree
;;;     bit for bit (the default is unchanged);
;;;   - a second 'strict run, which must reproduce the first bit for bit (the
;;;     fast path is deterministic too, and strict never depends on timing);
;;;   - a 'tf32 run, which must stay close to strict but must not be identical:
;;;     the TF32 mantissa rounds the dA contraction, so an all-identical result
;;;     would mean the opt-in never reached the kernel.
;;;
;;; The precision is part of the device-segment cache key, so the strict and
;;; tf32 runs compile separate segments instead of sharing one.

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

(define M 64)                    ; rows
(define K 256)                   ; contraction (multiple of 4 for the TF32 tile)
(define N 96)                    ; columns

;;; --- deterministic init -----------------------------------------------------

(define seed 2029)
(define (rand)
  (set! seed (modulo (+ (* seed 1103515245) 12345) 2147483648))
  (- (* 2.0 (/ seed 2147483648.0)) 1.0))

(define (rand-ct shape scale)
  (make-ctensor 'float32 shape
                (map (lambda (_) (* scale (rand)))
                     (iota (shape-numel shape)))))

(define a-init (rand-ct (list M K) 0.1))
(define w-init (rand-ct (list K N) 0.1))
;; One labelled token per row, so every row contributes to the loss and the
;; logits' gradient is the masked cross-entropy adjoint.
(define targets
  (make-ctensor 'int32 (list M) (map (lambda (i) (modulo (* 7 i) N)) (iota M))))

(define (copy-ct t)
  (make-ctensor (ctensor-dtype t) (ctensor-shape t) (ctensor-data t)))

(define (fresh-leaves)
  (list (make-leaf (copy-ct a-init))
        (make-leaf (copy-ct w-init))))

;;; --- one traced training step ------------------------------------------------

(define (train-step a w)
  (let ((loss (fused-cross-entropy (matmul a w) targets)))
    (backward! loss)
    loss))

;;; --- checks -----------------------------------------------------------------

(define (max-abs-diff as bs)
  (fold (lambda (a b w)
          (max w (fold (lambda (x y w2) (max w2 (abs (- x y))))
                       w (ctensor->list a) (ctensor->list b))))
        0.0 as bs))

(define (max-rel-diff as bs)
  (fold (lambda (a b w)
          (max w (fold (lambda (x y w2)
                         (max w2 (/ (abs (- x y)) (max 1e-3 (abs x) (abs y)))))
                       w (ctensor->list a) (ctensor->list b))))
        0.0 as bs))

(define (run-step executor)
  "One traced step on fresh leaves; returns (loss grads)."
  (let* ((leaves (fresh-leaves))
         (f (trace-function train-step #:executor executor))
         (loss (f (car leaves) (cadr leaves))))
    (list (ctensor-item loss) (map leaf-grad leaves))))

(unless (device-available?)
  (format #t "SKIP: libsonicboom.so was built without CUDA~%")
  (exit 0))

(test-begin "sonicboom-tf32-precision")

(define default-run (run-step (device-executor)))
(define strict-run (run-step (device-executor #:precision 'strict)))
(define strict-again (run-step (device-executor #:precision 'strict)))
(define tf32-run (run-step (device-executor #:precision 'tf32)))

(define (loss-of r) (car r))
(define (grads-of r) (cadr r))

(format #t "~%loss: default ~a strict ~a tf32 ~a~%"
        (loss-of default-run) (loss-of strict-run) (loss-of tf32-run))
(format #t "strict vs tf32: loss |d| ~e, grad max |d| ~e, grad max rel ~e~%"
        (abs (- (loss-of strict-run) (loss-of tf32-run)))
        (max-abs-diff (grads-of strict-run) (grads-of tf32-run))
        (max-rel-diff (grads-of strict-run) (grads-of tf32-run)))
(test-assert "the default executor is strict (bit-identical to 'strict)"
  (and (zero? (abs (- (loss-of default-run) (loss-of strict-run))))
       (zero? (max-abs-diff (grads-of default-run) (grads-of strict-run)))))
(test-assert "the strict path is bit-identical across runs"
  (and (zero? (abs (- (loss-of strict-run) (loss-of strict-again))))
       (zero? (max-abs-diff (grads-of strict-run) (grads-of strict-again)))))
(test-assert "the tf32 loss stays close to strict"
  (< (abs (- (loss-of strict-run) (loss-of tf32-run)))
     (* 5e-3 (abs (loss-of strict-run)))))
(test-assert "the tf32 gradients stay within the TF32 mantissa's error"
  (< (max-rel-diff (grads-of strict-run) (grads-of tf32-run)) 1e-2))
(test-assert "the tf32 run is not a bit-identical copy of strict"
  (> (max-abs-diff (grads-of strict-run) (grads-of tf32-run)) 0.0))

;; The device segment cache keys on the precision: the default and 'strict runs
;; share one segment, the tf32 run compiles a second.
(test-assert "strict and tf32 compile separate device segments"
  (= 2 (compiled-device-segments)))

(define failures (test-runner-fail-count (test-runner-current)))
(test-end "sonicboom-tf32-precision")
(exit (if (zero? failures) 0 1))
