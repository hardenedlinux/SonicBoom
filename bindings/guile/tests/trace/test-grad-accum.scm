;;; SonicBoom — R29: token-weighted gradient accumulation
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Run from the repository root:
;;;   LD_LIBRARY_PATH=build/core guile --no-auto-compile -L bindings/guile/scheme \
;;;       bindings/guile/tests/trace/test-grad-accum.scm
;;;
;;; A macro-batch whose labels carry -100 (the ignore_index convention) is
;;; trained two ways from identical state, for two macro-steps:
;;;
;;;   - whole batch: forward, backward, scale the mean-token gradients by the
;;;     batch's labelled-token count, accumulate once, then one optimizer step;
;;;   - two micro-batches: each forward+backward runs the masked language-model
;;;     head over only the gathered labelled rows (with a fixed row cap and
;;;     -100 padding), its gradient is scaled by its own labelled-token count
;;;     and accumulated; one optimizer step divides by the macro-batch count.
;;;
;;; Both runs must reach the same parameters: the accumulated gradient over
;;; micro-batches is the token-weighted sum, so dividing by the macro-batch
;;; count gives the whole-batch mean. The head projection runs on the gathered
;;; rows only, so this also checks that the gather's adjoint scatters the row
;;; gradients back into the full hidden state. Each way runs on the GPU and in
;;; the pure-Scheme interpreter, and the halves are also compared with each
;;; other, so the accumulation graph is checked against an independent executor.

(use-modules (srfi srfi-1)
             (srfi srfi-64)
             (ice-9 format)
             (sonicboom trace tensor)
             (sonicboom trace symbolic)
             (sonicboom trace tracer)
             (sonicboom trace interp)
             (sonicboom trace fused)
             (sonicboom trace backward)
             (sonicboom trace device)
             (sonicboom trace finetune))

;;; --- problem size -----------------------------------------------------------

(define V 32)                    ; vocabulary
(define D 16)                    ; hidden size
(define T 10)                    ; macro-batch rows
(define T1 6)                    ; micro-batch 1 rows
(define T2 4)                    ; micro-batch 2 rows
(define CAP 6)                   ; gathered-row cap (> either micro's valid count)

(define LR 0.01)
(define STEPS 2)

;;; --- deterministic init -----------------------------------------------------

(define seed 7)
(define (rand)
  (set! seed (modulo (+ (* seed 1103515245) 12345) 2147483648))
  (- (* 2.0 (/ seed 2147483648.0)) 1.0))

(define (rand-ct shape scale)
  (make-ctensor 'float32 shape
                (map (lambda (_) (* scale (rand)))
                     (iota (shape-numel shape)))))

(define emb-init (rand-ct (list V D) 0.2))
(define wout-init (rand-ct (list D V) 0.2))

;;; --- data -------------------------------------------------------------------

(define x-ids '(1 2 3 4 5 6 7 8 9 10))
;; Row 0's label is row 1's id, and so on; -100 on rows 3, 4 and 7.
(define y-ids '(2 3 4 -100 -100 7 8 -100 10 11))

(define (slice lst start end) (take (drop lst start) (- end start)))

(define x1 (make-ctensor 'int32 (list T1) (slice x-ids 0 T1)))
(define y1 (make-ctensor 'int32 (list T1) (slice y-ids 0 T1)))
(define x2 (make-ctensor 'int32 (list T2) (slice x-ids T1 T)))
(define y2 (make-ctensor 'int32 (list T2) (slice y-ids T1 T)))

(define x-all (make-ctensor 'int32 (list T) x-ids))
(define y-all (make-ctensor 'int32 (list T) y-ids))

;; The gathered rows of a micro-batch: the labelled positions, padded up to CAP
;; with row 0 and -100 (which the masked head ignores).
(define (gather-plan labels)
  (let* ((vals (ctensor->list labels))
         (valid (filter (lambda (p) (>= (list-ref vals p) 0))
                        (iota (length vals)))))
    (values (make-ctensor 'int32 (list CAP)
                          (append valid (make-list (- CAP (length valid)) 0)))
            (make-ctensor 'int32 (list CAP)
                          (append (map (lambda (i) (list-ref vals i)) valid)
                                  (make-list (- CAP (length valid)) -100))))))

(define-values (ids1 y-sel1) (gather-plan y1))
(define-values (ids2 y-sel2) (gather-plan y2))

(define total-valid (+ (valid-token-count y1) (valid-token-count y2)))

;;; --- parameter state --------------------------------------------------------

(define (copy-ct t)
  (make-ctensor (ctensor-dtype t) (ctensor-shape t) (ctensor-data t)))

(define (fresh-state)
  (let ((params (list (make-leaf (copy-ct emb-init))
                      (make-leaf (copy-ct wout-init))))
        (zeros (lambda (t) (make-ctensor 'float32 (ctensor-shape t)
                                         (make-list (ctensor-numel t) 0)))))
    (list params
          (list (make-leaf (zeros emb-init)) (make-leaf (zeros wout-init)))   ; accum
          (list (make-leaf (zeros emb-init)) (make-leaf (zeros wout-init)))   ; m1
          (list (make-leaf (zeros emb-init)) (make-leaf (zeros wout-init)))   ; m2
          (make-leaf (make-ctensor 'int32 '() '(1)))                          ; step
          (make-leaf (make-ctensor 'float32 '() (list (/ 1.0 total-valid))))  ; inv
          (make-leaf (make-ctensor 'float32 '() '(1.0))))))                   ; scale

(define (state-params s) (car s))
(define (state-accums s) (cadr s))

;;; --- traced steps -----------------------------------------------------------

(define (whole-step emb wout acc-emb acc-wout x y scale)
  ;; The whole macro-batch in one forward/backward, masked at the loss.
  (let* ((h (index-select emb 0 x))
         (logits (matmul h wout))
         (loss (fused-cross-entropy logits y)))
    (backward! loss)
    (gradient-accumulate! (list emb wout) (list acc-emb acc-wout)
                          #:scale scale)
    loss))

(define (micro-step emb wout acc-emb acc-wout x ids y-sel scale)
  ;; One micro-batch: the head projection runs on the gathered rows only.
  (let* ((h (index-select emb 0 x))
         (loss (masked-lm-head-loss h wout ids y-sel)))
    (backward! loss)
    (gradient-accumulate! (list emb wout) (list acc-emb acc-wout)
                          #:scale scale)
    loss))

(define (optim-step emb wout acc-emb acc-wout m1-emb v1-emb m1-wout v1-wout
                    step inv)
  (apply-accumulated-grads!
   (list emb wout) (list acc-emb acc-wout)
   (list m1-emb m1-wout) (list v1-emb v1-wout) step inv
   #:lr LR #:beta1 0.9 #:beta2 0.999 #:eps 1e-8
   #:weight-decay 0.0 #:max-norm 1.0))

(define (run-whole executor)
  (let ((step (trace-function whole-step #:executor executor))
        (opt (trace-function optim-step #:executor executor))
        (s (fresh-state)))
    (let ((scale (list-ref s 6)))
      ;; The whole batch's mean-token gradient times its token count is the
      ;; summed gradient, which the optimizer then divides by the count.
      (set-leaf-value! scale
                       (make-ctensor 'float32 '() (list (exact->inexact total-valid))))
      (let loop ((i 0) (losses '()))
        (if (= i STEPS)
            (values (state-params s) (reverse losses) step opt (state-accums s))
            (let ((p (state-params s))
                  (a (state-accums s)))
              (let ((loss (step (car p) (cadr p) (car a) (cadr a)
                                x-all y-all scale)))
                (opt (car p) (cadr p) (car a) (cadr a)
                     (car (list-ref s 2)) (cadr (list-ref s 2))
                     (car (list-ref s 3)) (cadr (list-ref s 3))
                     (list-ref s 4) (list-ref s 5))
                (loop (+ i 1) (cons (ctensor-item loss) losses)))))))))

(define (run-micro executor)
  (let ((step (trace-function micro-step #:executor executor))
        (opt (trace-function optim-step #:executor executor))
        (s (fresh-state)))
    (let ((scale (list-ref s 6)))
      (let loop ((i 0) (losses '()))
        (if (= i STEPS)
            (values (state-params s) losses step opt (state-accums s))
            (let* ((p (state-params s))
                   (a (state-accums s))
                   (n1 (valid-token-count y1))
                   (n2 (valid-token-count y2)))
              (set-leaf-value! scale (make-ctensor 'float32 '() (list (exact->inexact n1))))
              (let ((l1 (step (car p) (cadr p) (car a) (cadr a) x1 ids1 y-sel1 scale)))
                (set-leaf-value! scale (make-ctensor 'float32 '() (list (exact->inexact n2))))
                (let ((l2 (step (car p) (cadr p) (car a) (cadr a) x2 ids2 y-sel2 scale)))
                  ;; Token-weighted mean of the micro means is the batch mean.
                  (let ((weighted (/ (+ (* n1 (ctensor-item l1))
                                        (* n2 (ctensor-item l2)))
                                     total-valid)))
                    (opt (car p) (cadr p) (car a) (cadr a)
                         (car (list-ref s 2)) (cadr (list-ref s 2))
                         (car (list-ref s 3)) (cadr (list-ref s 3))
                         (list-ref s 4) (list-ref s 5))
                    (loop (+ i 1) (append losses (list weighted))))))))))))

;;; --- checks -----------------------------------------------------------------

(define (max-abs-diff as bs)
  (fold (lambda (a b w)
          (max w (fold (lambda (x y w2) (max w2 (abs (- x y))))
                       w (ctensor->list a) (ctensor->list b))))
        0.0 as bs))

(define (max-loss-diff a b) (apply max (map (lambda (x y) (abs (- x y))) a b)))

(unless (device-available?)
  (format #t "SKIP: libsonicboom.so was built without CUDA~%")
  (exit 0))

(test-begin "sonicboom-grad-accum")

(define gpu-whole (call-with-values (lambda () (run-whole (device-executor))) list))
(define gpu-micro (call-with-values (lambda () (run-micro (device-executor))) list))
(define ref-whole (call-with-values (lambda () (run-whole interpret-sexpr-text)) list))
(define ref-micro (call-with-values (lambda () (run-micro interpret-sexpr-text)) list))

(define (params-of r) (map leaf-value (car r)))
(define (losses-of r) (cadr r))

(define whole-loss (max-loss-diff (losses-of gpu-whole) (losses-of gpu-micro)))
(define gpu-consistency (max-abs-diff (params-of gpu-whole) (params-of gpu-micro)))
(define ref-consistency (max-abs-diff (params-of ref-whole) (params-of ref-micro)))
(define gpu-vs-ref-whole (max-abs-diff (params-of gpu-whole) (params-of ref-whole)))
(define gpu-vs-ref-micro (max-abs-diff (params-of gpu-micro) (params-of ref-micro)))

(format #t "~%losses (whole) ~a~%losses (micro) ~a~%"
        (losses-of gpu-whole) (losses-of gpu-micro))
(format #t "token-weighted micro losses vs whole: ~e~%" whole-loss)
(format #t "params whole vs micro: GPU ~e | interpreter ~e~%"
        gpu-consistency ref-consistency)
(format #t "params GPU vs interpreter: whole ~e | micro ~e~%"
        gpu-vs-ref-whole gpu-vs-ref-micro)

(test-assert "the masked batch has labelled rows"
  (and (< 0 total-valid T)
       (= total-valid (valid-token-count y-all))))
(test-assert "token-weighted micro losses equal the whole-batch losses"
  (< whole-loss 1e-5))
(test-assert "whole-batch and micro-batch runs reach the same GPU parameters"
  (< gpu-consistency 1e-5))
(test-assert "whole-batch and micro-batch agree in the interpreter too"
  (< ref-consistency 1e-6))
(test-assert "the GPU accumulation matches the interpreter (whole batch)"
  (< gpu-vs-ref-whole 1e-5))
(test-assert "the GPU accumulation matches the interpreter (micro-batches)"
  (< gpu-vs-ref-micro 1e-5))

;; The optim step is compiled once and replayed on the second macro-step; the
;; two micro-batch shapes are the two accumulation graphs.
(test-assert "the two micro-batch shapes trace two accumulation graphs"
  (= 2 (assq-ref (trace-stats (list-ref gpu-micro 2)) 'traces)))
(test-assert "the optimizer step traces on every call but compiles once"
  (let ((stats (trace-stats (list-ref gpu-micro 3))))
    (= 1 (assq-ref stats 'traces))))

(define failures (test-runner-fail-count (test-runner-current)))
(test-end "sonicboom-grad-accum")
(exit (if (zero? failures) 0 1))
