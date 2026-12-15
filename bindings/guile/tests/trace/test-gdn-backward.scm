;;; SonicBoom — Gated DeltaNet backward vocabulary (R32 Part 3)
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Exercises the new traced forward/backward ops in the interpreter and, when
;;; CUDA is available, on the device graph: conv1d (+ conv1d_bwd), l2-normalize
;;; (+ l2norm_bwd), silu/sigmoid, gdn-recurrence (+ gdn_recurrence_bwd) and
;;; partial RoPE (rot_dims). Every gradient is checked against central finite
;;; differences of the traced loss.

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

(define seed 3203)
(define (rand)
  (set! seed (modulo (+ (* seed 1103515245) 12345) 2147483648))
  (- (* 2.0 (/ seed 2147483648.0)) 1.0))
(define (rand-ct shape scale)
  (make-ctensor 'float32 shape
                (map (lambda (_) (* scale (rand))) (iota (shape-numel shape)))))

(define (copy-ct t) (ctensor-copy t))

(define (max-abs-diff as bs)
  (fold max 0 (map (lambda (a b) (abs (- a b))) as bs)))

(define (rel-error a n)
  (/ (abs (- a n)) (max (abs a) (abs n) 1e-3)))

(define (perturb t i delta)
  (let ((v (copy-ct t)))
    (ctensor-set! v i (+ (ctensor-ref v i) delta))
    v))

(define (replace-at lst k v)
  (append (take lst k) (list v) (drop lst (+ k 1))))

(define (eval-loss f args)
  (let* ((leaves (map (lambda (t) (make-leaf (copy-ct t))) args))
         (loss (apply f leaves)))
    (ctensor-item loss)))

(define (run-grads f args)
  (let* ((leaves (map (lambda (t) (make-leaf (copy-ct t))) args))
         (loss (apply f leaves)))
    (cons (ctensor-item loss)
          (map (lambda (l)
                 (let ((g (leaf-grad l)))
                   (and g (ctensor->list g))))
               leaves))))

;; Numeric gradient of the traced loss for each leaf argument, h = 1e-2
;; (ctensor elements are float32).
(define (numeric-grads f args h)
  (map (lambda (arg k)
         (map (lambda (i)
                (let ((up (replace-at args k (perturb arg i h)))
                      (dn (replace-at args k (perturb arg i (- h)))))
                  (/ (- (eval-loss f up) (eval-loss f dn)) (* 2.0 h))))
              (iota (ctensor-numel arg))))
       args (iota (length args))))

(define (check-leaf-grads label f args tol)
  (let* ((res (run-grads f args))
         (analytic (cdr res))
         (numeric (numeric-grads f args 1e-2)))
    (for-each
     (lambda (a n k)
       (let* ((rels (map (lambda (x y) (rel-error x y)) a n))
              (mx (fold max 0 rels)))
         (format #t "~a arg~a: max rel ~e~%" label k mx)
         (test-assert (string-append label " arg"
                                     (number->string k)
                                     ": gradient matches FD")
                      (< mx tol))))
     analytic numeric (iota (length analytic)))
    (car res)))

(test-begin "sonicboom-gdn-backward")

;;; --- conv1d forward orientation (causal left padding) ------------------------

(let* ((x (make-ctensor 'float32 '(1 1 3) '(1.0 2.0 3.0)))
       (w (make-ctensor 'float32 '(1 1 3) '(10.0 100.0 1000.0)))
       (y (ctensor->list (conv1d x w #:padding 2)))
       (expected '(1000.0 2100.0 3210.0 320.0 30.0)))
  (format #t "conv1d causal output ~a (expected ~a)~%" y expected)
  (test-assert "conv1d uses the causal left-padding index order"
               (< (max-abs-diff y expected) 1e-3)))

;;; --- individual traced forward/backward ops ----------------------------------

(define conv-w (rand-ct (list 4 4 3) 0.6))
(define conv-x-init (rand-ct (list 1 4 5) 0.8))
(define conv-dy (rand-ct (list 1 4 7) 0.7))
(define (dot y dy n)
  ;; A scalar-friendly inner product whose backward stays matmul/reshape
  ;; (reduce-sum backward expands and the device graph does not carry expand).
  (matmul (reshape y (list 1 n)) (reshape dy (list n 1))))

(define (conv-step x)
  (let* ((y (conv1d x conv-w #:padding 2))
         (loss (dot y conv-dy 28)))
    (backward! loss)
    loss))

(define (norm-step x)
  (let* ((y (l2-normalize x #:axis -1 #:epsilon 1e-3))
         (loss (dot y l2-dy 12)))
    (backward! loss)
    loss))
(define norm-x-init (rand-ct (list 3 4) 0.7))
(define l2-dy (rand-ct (list 3 4) 0.6))

(define (silu-step x)
  (let ((loss (dot (silu x) act-dy 6)))
    (backward! loss)
    loss))
(define (sigmoid-step x)
  (let ((loss (dot (sigmoid x) act-dy 6)))
    (backward! loss)
    loss))
(define act-x-init (rand-ct (list 2 3) 1.0))
(define act-dy (rand-ct (list 2 3) 0.7))

;; GDN recurrence: T=2, key_heads=1, value_heads=2, dk=2, dv=2.
(define gdn-T 2)
(define gdn-hk 2)
(define gdn-hv 2)
(define gdn-dk 2)
(define gdn-dv 2)
(define gdn-dy (rand-ct (list gdn-T (* gdn-hv gdn-dv)) 0.7))
(define gdn-a-log (make-ctensor 'float32 (list gdn-hv) '(-0.9 -0.6)))
(define gdn-dt-bias (make-ctensor 'float32 (list gdn-hv) '(0.1 -0.2)))
(define (gdn-step qn kn v br ar)
  (let* ((o (gdn-recurrence qn kn v br ar gdn-a-log gdn-dt-bias
                            #:key-heads gdn-hk #:value-heads gdn-hv
                            #:key-dim gdn-dk #:value-dim gdn-dv))
         (loss (dot o gdn-dy 8)))
    (backward! loss)
    loss))

(define gdn-qn-init (rand-ct (list gdn-T (* gdn-hk gdn-dk)) 0.7))
(define gdn-kn-init (rand-ct (list gdn-T (* gdn-hk gdn-dk)) 0.7))
(define gdn-v-init (rand-ct (list gdn-T (* gdn-hv gdn-dv)) 0.8))
(define gdn-br-init (rand-ct (list gdn-T gdn-hv) 1.0))
(define gdn-ar-init (rand-ct (list gdn-T gdn-hv) 0.8))

;; Partial RoPE: rows=2, heads=1, head_dim=8, rot_dims=4.
(define rope-x-init (rand-ct (list 2 8) 0.8))
(define rope-dy (rand-ct (list 2 8) 0.6))
(define (rope-step x)
  (let ((loss (dot (fused-rope x #:head-dim 8 #:rot-dims 4) rope-dy 16)))
    (backward! loss)
    loss))

(define (run-executor-tests name executor)
  (format #t "~%== ~a ==~%" name)
  (check-leaf-grads (string-append name " conv1d")
                    (trace-function conv-step #:executor executor)
                    (list conv-x-init) 1e-2)
  (check-leaf-grads (string-append name " l2-normalize")
                    (trace-function norm-step #:executor executor)
                    (list norm-x-init) 1e-2)
  (check-leaf-grads (string-append name " silu")
                    (trace-function silu-step #:executor executor)
                    (list act-x-init) 1e-2)
  (check-leaf-grads (string-append name " sigmoid")
                    (trace-function sigmoid-step #:executor executor)
                    (list act-x-init) 1e-2)
  (check-leaf-grads (string-append name " gdn-recurrence")
                    (trace-function gdn-step #:executor executor)
                    (list gdn-qn-init gdn-kn-init gdn-v-init
                          gdn-br-init gdn-ar-init)
                    5e-2)
  (check-leaf-grads (string-append name " rope partial")
                    (trace-function rope-step #:executor executor)
                    (list rope-x-init) 1e-2)
  ;; The non-rotated tail of fused-rope is the identity.
  (let* ((x (make-ctensor 'float32 '(1 8)
                          '(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)))
         (y (ctensor->list (fused-rope x #:head-dim 8 #:rot-dims 4)))
         (tail (drop y 4)))
    (format #t "partial rope tail ~a~%" tail)
    (test-assert (string-append name " partial rope tail unchanged")
                 (< (max-abs-diff tail '(0.5 0.6 0.7 0.8)) 1e-6))))

(run-executor-tests "interpreter" interpret-sexpr-text)

(when (device-available?)
  (run-executor-tests "device" (device-executor)))

(define failures (test-runner-fail-count (test-runner-current)))
(test-end "sonicboom-gdn-backward")
(exit (if (zero? failures) 0 1))
