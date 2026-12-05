;;; The Guile side of test_python_poc: the same 2-layer MLP as mlp2.def,
;;; traced with (sonicboom compile), run on the requested backend, and written
;;; as raw float32 bytes for a byte-for-byte comparison with the Python proof
;;; of concept.
;;;
;;;   mlp2-forward.scm WEIGHTS BACKEND INPUT OUTPUT

(use-modules (ice-9 binary-ports)
             (rnrs bytevectors)
             (sonicboom compile)
             (sonicboom trace tensor)
             (sonicboom trace symbolic))

(define args (command-line))
(define weights-path (list-ref args 1))
(define backend (string->symbol (list-ref args 2)))
(define input-path (list-ref args 3))
(define output-path (list-ref args 4))

(define (forward x w)
  (let* ((h0 (matmul x (w "fc1.weight" 'float32 '(4 8))))
         (h1 (add h0 (w "fc1.bias" 'float32 '(8))))
         (h2 (relu h1))
         (y0 (matmul h2 (w "fc2.weight" 'float32 '(8 3))))
         (y1 (add y0 (w "fc2.bias" 'float32 '(3)))))
    y1))

(define store (load-model weights-path))
(define fwd (compile-forward store '((x float32 (2 4))) forward
                             #:backend backend))
(define input-bv
  (call-with-input-file input-path get-bytevector-all))
(define out (fwd (bytevector->ctensor 'float32 '(2 4) input-bv)))
(call-with-output-file output-path
  (lambda (port) (put-bytevector port (ctensor-data out))))
