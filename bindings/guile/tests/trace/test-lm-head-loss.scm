;;; SonicBoom — chunked LM-head loss
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Checks the fused chunked LM-head loss against the existing masked LM head
;;; (gather + full projection + cross-entropy) in eager mode, the interpreter
;;; and the device graph, over several chunk sizes. Targets outside the
;;; vocabulary (including -100) are ignored without contributing to the loss
;;; or to the denominator, and the hidden-state gradient matches the unchunked
;;; path. The device check runs only when a CUDA build is available.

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

(define V 17)
(define H 9)
(define R 19)

(define seed 29)
(define (rand)
  (set! seed (modulo (+ (* seed 1103515245) 12345) 2147483648))
  (- (* 2.0 (/ seed 2147483648.0)) 1.0))
(define (rand-ct shape scale)
  (make-ctensor 'float32 shape
                (map (lambda (_) (* scale (rand))) (iota (shape-numel shape)))))

(define hidden (rand-ct (list R H) 0.6))
(define emb (rand-ct (list V H) 0.5))
(define row-ids (make-ctensor 'int32 (list R) (iota R)))
;; Mixed valid rows, -100 masked rows, and out-of-vocabulary labels.
(define labels
  (make-ctensor 'int32 (list R)
                (list 0 3 -100 16 7 1 -100 12 4 9 15 -100 2 11 6 0 23 5 -100)))

(define (copy-ct t)
  (make-ctensor (ctensor-dtype t) (ctensor-shape t) (ctensor-data t)))
(define (max-abs-diff as bs)
  (fold max 0 (map (lambda (a b) (abs (- a b))) as bs)))

;; Eager reference: the old gather + full projection + cross-entropy path,
;; valid only for in-vocabulary labels (the old kernel ignores only t < 0).
(define old-labels
  (make-ctensor 'int32 (list R)
                (map (lambda (x) (if (or (< x 0) (>= x V)) -100 x))
                     (ctensor->list labels))))
(define old-loss
  (masked-lm-head-loss hidden (transpose emb) row-ids old-labels))
(define new-loss (masked-lm-head-loss-emb hidden emb row-ids labels))

(define (old-step lh le ids lab)
  (let ((loss (masked-lm-head-loss lh (transpose le) ids lab)))
    (backward! loss)
    loss))
(define (new-step lh le ids lab)
  (let ((loss (masked-lm-head-loss-emb lh le ids lab)))
    (backward! loss)
    loss))

(define (run-step f hidden/emb ids lab)
  (let* ((lh (make-leaf (copy-ct (car hidden/emb))))
         (le (make-leaf (copy-ct (cadr hidden/emb))))
         (loss (f lh le ids lab)))
    (list (ctensor-item loss) (ctensor->list (leaf-grad lh)))))

(define (traced-new executor chunk)
  (let ((old (getenv "SONICBOOM_CE_CHUNK_T")))
    (setenv "SONICBOOM_CE_CHUNK_T" (number->string chunk))
    (let ((f (trace-function new-step #:executor executor)))
      (if old (setenv "SONICBOOM_CE_CHUNK_T" old)
          (unsetenv "SONICBOOM_CE_CHUNK_T"))
      f)))

(define (check-new-against-old executor-name executor)
  (let* ((old-f (trace-function old-step #:executor executor))
         (new-f (traced-new executor 64))
         (old-v (run-step old-f (list hidden emb) row-ids old-labels))
         (new-v (run-step new-f (list hidden emb) row-ids labels)))
    (format #t "~a: loss old ~,8f new ~,8f, grad max diff ~e~%"
            executor-name (car old-v) (car new-v)
            (max-abs-diff (cadr old-v) (cadr new-v)))
    (test-assert (string-append executor-name
                                ": chunked loss matches the masked head")
                 (< (abs (- (car old-v) (car new-v))) 1e-6))
    (test-assert (string-append executor-name
                                ": hidden gradient matches the masked head")
                 (< (max-abs-diff (cadr old-v) (cadr new-v)) 1e-5))
    new-v))

(test-begin "sonicboom-lm-head-loss")

(test-assert "eager chunked loss matches the masked head"
             (< (abs (- (ctensor-item old-loss)
                        (ctensor-item new-loss))) 1e-6))

;; Interpreter: all chunk sizes must match the unchunked (>= rows) path.
(define interp-ref (check-new-against-old "interpreter" interpret-sexpr-text))
(for-each
 (lambda (chunk)
   (let* ((f (traced-new interpret-sexpr-text chunk))
          (v (run-step f (list hidden emb) row-ids labels))
          (dl (abs (- (car v) (car interp-ref))))
          (dg (max-abs-diff (cadr v) (cadr interp-ref))))
     (format #t "interpreter chunk ~a: loss diff ~e, grad max diff ~e~%"
             chunk dl dg)
     (test-assert (string-append "interpreter chunk " (number->string chunk)
                                 ": loss")
                  (< dl 1e-6))
     (test-assert (string-append "interpreter chunk " (number->string chunk)
                                 ": hidden gradient")
                  (< dg 1e-5))))
 '(1 2 7 18 64 576))

;; A batch whose labels are all ignored yields zero loss and zero gradient.
(define ignored (make-ctensor 'int32 (list R) (make-list R -100)))
(let* ((f (traced-new interpret-sexpr-text 64))
       (v (run-step f (list hidden emb) row-ids ignored)))
  (test-assert "all-ignored targets give zero loss"
               (< (abs (car v)) 1e-7))
  (test-assert "all-ignored targets give zero hidden gradient"
               (< (max-abs-diff (cadr v) (make-list (* R H) 0.0)) 1e-7)))

(define (run-device-checks)
  (define dev-executor (device-executor))
  (define dev-ref (check-new-against-old "device" dev-executor))
  (for-each
   (lambda (chunk)
     (let* ((f (traced-new dev-executor chunk))
            (v (run-step f (list hidden emb) row-ids labels))
            (dl (abs (- (car v) (car dev-ref))))
            (dg (max-abs-diff (cadr v) (cadr dev-ref))))
       (format #t "device chunk ~a: loss diff ~e, grad max diff ~e~%"
               chunk dl dg)
       (test-assert (string-append "device chunk " (number->string chunk)
                                   ": loss")
                    (< dl 1e-6))
       (test-assert (string-append "device chunk " (number->string chunk)
                                   ": hidden gradient")
                    (< dg 1e-5))))
   '(2 7 64))
  ;; The default tf32 training profile keeps chunked and unchunked close.
  (let* ((old (getenv "SONICBOOM_CE_CHUNK_T"))
         (_ (setenv "SONICBOOM_CE_CHUNK_T" "64"))
         (tf-exec (device-executor #:precision 'tf32))
         (ref (run-step (trace-function new-step #:executor tf-exec)
                        (list hidden emb) row-ids labels))
         (_ (setenv "SONICBOOM_CE_CHUNK_T" "2"))
         (f2 (trace-function new-step #:executor tf-exec))
         (v2 (run-step f2 (list hidden emb) row-ids labels)))
    (if old (setenv "SONICBOOM_CE_CHUNK_T" old)
        (unsetenv "SONICBOOM_CE_CHUNK_T"))
    (format #t "tf32 chunk 2 vs 64: loss diff ~e, grad max diff ~e~%"
            (abs (- (car ref) (car v2)))
            (max-abs-diff (cadr ref) (cadr v2)))
    (test-assert "tf32 chunked loss is stable"
                 (< (abs (- (car ref) (car v2))) 1e-4))
    (test-assert "tf32 chunked hidden gradient is stable"
                 (< (max-abs-diff (cadr ref) (cadr v2)) 1e-4))))
(when (device-available?) (run-device-checks))

(define failures (test-runner-fail-count (test-runner-current)))
(test-end "sonicboom-lm-head-loss")
(exit (if (zero? failures) 0 1))
