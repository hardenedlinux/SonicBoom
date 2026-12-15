;;; SonicBoom — tracing prototype: operator table (type rules + reference kernels)
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; One entry per canonical S-Expr op-name. Each entry carries
;;;   - a type rule:  (input-types attrs) -> output type   used while tracing,
;;;   - a kernel:     (input-ctensors attrs) -> ctensor     used by eager mode and
;;;                                                         the reference interpreter,
;;;   - the corresponding PyTorch Core ATen operator name (#f if none),
;;;   - a gradient rule (#f: not differentiable), see "gradients" below.
;;; A type is a pair (dtype . shape). Keeping both in one table guarantees that
;;; the shapes recorded at trace time are the shapes the interpreter computes.
;;;
;;; This table is the prototype's own; it is not SonicBoom's operator registry.

(define-module (sonicboom trace ops)
  #:use-module (srfi srfi-1)
  #:use-module (sonicboom trace tensor)
  #:export (op-known? op-arity op-type op-kernel op-effectful? attr-ref
            op-aten-name op-gradient op-elementwise? sum-to-shape
            broadcast-shapes))

;;; --- attributes ---------------------------------------------------------------

;; ATTRS is the S-Expr attr list: ((name (tag v ...)) ...).
(define (attr-ref attrs name default)
  "The value of attribute NAME in the attribute list ATTRS.

Attribute values are tagged: (int n), (float x), (string s), (bool b), and
the list forms (ints ...), (floats ...), (strings ...), (bools ...).

Args:
  attrs: an attribute list, ((name (tag value ...)) ...).
  name: the attribute name to look up.
  default: the value to return when the attribute is absent.
Returns: the value without its tag, or DEFAULT.
Example:
  (use-modules (sonicboom trace ops))
  (attr-ref '((shape (ints 2 3)) (k (int 5))) 'shape #f)
  => (2 3)
PyTorch: none"
  (let ((a (assq name attrs)))
    (if (not a)
        default
        (let ((tv (cadr a)))
          (case (car tv)
            ((int float string bool) (cadr tv))
            ((ints floats strings bools) (cdr tv))
            (else (error "attr-ref: unknown attribute tag" tv)))))))

;;; --- shapes -------------------------------------------------------------------

(define (broadcast-shapes . shapes)
  "The result of broadcasting SHAPES against each other.

Shapes align from the trailing axis; in each position the dimensions must be
equal or 1.

Args:
  shapes: one or more shapes, each a list of non-negative exact integers.
Returns: the broadcast shape.
Example:
  (use-modules (sonicboom trace ops))
  (broadcast-shapes '(2 1) '(1 3))
  => (2 3)
PyTorch: torch.broadcast_shapes"
  (let* ((rank (apply max 0 (map length shapes)))
         (padded (map (lambda (s) (append (make-list (- rank (length s)) 1) s))
                      shapes)))
    (if (null? padded)
        '()
        (fold (lambda (a b)
                (map (lambda (x y)
                       (cond ((= x y) x)
                             ((= x 1) y)
                             ((= y 1) x)
                             (else (error "broadcast: incompatible shapes" shapes))))
                     a b))
              (car padded) (cdr padded)))))

(define (broadcast-shapes* shapes)
  (if (every null? shapes) '() (apply broadcast-shapes shapes)))

;; Row-major strides of SHAPE, with stride 0 on broadcast dims, aligned to
;; OUT-SHAPE.
(define (broadcast-strides shape out-shape)
  (let* ((pad (- (length out-shape) (length shape)))
         (full (append (make-list pad 1) shape))
         (strides (let loop ((ds (reverse full)) (acc 1) (out '()))
                    (if (null? ds) out
                        (loop (cdr ds) (* acc (car ds)) (cons acc out))))))
    (map (lambda (d s) (if (= d 1) 0 s)) full strides)))

;; Call (PROC out-index operand-indices) for every element of OUT-SHAPE.
;; Walks the output with an odometer, updating each operand's offset
;; incrementally; operands of the output's own shape take a direct path.
(define (for-each-broadcast out-shape operand-shapes proc)
  (let ((n (shape-numel out-shape))
        (k (length operand-shapes)))
    (if (every (lambda (s) (equal? s out-shape)) operand-shapes)
        (do ((i 0 (+ i 1))) ((= i n)) (proc i (make-list k i)))
        (let* ((rank (length out-shape))
               (dims (list->vector out-shape))
               (strides (map (lambda (s) (list->vector (broadcast-strides s out-shape)))
                             operand-shapes))
               (idx (make-vector rank 0))
               (offs (make-vector k 0)))
          (do ((i 0 (+ i 1))) ((= i n))
            (proc i (vector->list offs))
            (let carry ((d (- rank 1)))
              (when (>= d 0)
                (vector-set! idx d (+ 1 (vector-ref idx d)))
                (for-each (lambda (st j)
                            (vector-set! offs j (+ (vector-ref offs j) (vector-ref st d))))
                          strides (iota k))
                (when (= (vector-ref idx d) (vector-ref dims d))
                  (for-each (lambda (st j)
                              (vector-set! offs j (- (vector-ref offs j)
                                                     (* (vector-ref st d) (vector-ref dims d)))))
                            strides (iota k))
                  (vector-set! idx d 0)
                  (carry (- d 1))))))))))

(define (row-major-strides shape)
  (let loop ((ds (reverse shape)) (acc 1) (out '()))
    (if (null? ds) out (loop (cdr ds) (* acc (car ds)) (cons acc out)))))

(define (unravel i shape)
  "Multi-index (list) of flat index I in SHAPE."
  (let loop ((ds (reverse shape)) (r i) (acc '()))
    (if (null? ds) acc
        (loop (cdr ds) (quotient r (car ds)) (cons (remainder r (car ds)) acc)))))

(define (ravel idx shape)
  (fold + 0 (map * idx (row-major-strides shape))))

;;; --- type rules ----------------------------------------------------------------

(define (vmap f v) (list->vector (map f (vector->list v))))

(define (numeric? dtype) (not (eq? dtype 'bool)))

(define (same-dtype op types)
  (let ((d (car (car types))))
    (unless (every (lambda (t) (eq? (car t) d)) types)
      (error "op: operand dtypes differ" op (map car types)))
    d))

(define (binary-type op result-dtype)
  (lambda (types attrs)
    (let ((d (same-dtype op types)))
      (unless (numeric? d) (error "op: numeric operands required" op d))
      (cons (or result-dtype d) (broadcast-shapes* (map cdr types))))))

(define (compare-type op)
  (lambda (types attrs)
    (same-dtype op types)
    (cons 'bool (broadcast-shapes* (map cdr types)))))

(define (logical-type op)
  (lambda (types attrs)
    (unless (eq? 'bool (same-dtype op types))
      (error "op: bool operands required" op (map car types)))
    (cons 'bool (broadcast-shapes* (map cdr types)))))

(define (unary-type op)
  (lambda (types attrs)
    (let ((d (car (car types))))
      (unless (numeric? d) (error "op: numeric operand required" op d))
      (car types))))

(define (normalize-axes axes rank)
  (map (lambda (a)
         (let ((a* (if (< a 0) (+ a rank) a)))
           (unless (and (>= a* 0) (< a* rank))
             (error "reduce_sum: axis out of range" a rank))
           a*))
       axes))

(define (reduce-shape shape attrs)
  (let* ((rank (length shape))
         (axes (normalize-axes (attr-ref attrs 'axes '()) rank))
         (axes (if (null? axes) (iota rank) axes))
         (keep (= 1 (attr-ref attrs 'keepdims 1))))
    (values axes
            (append-map (lambda (d i)
                          (cond ((not (memv i axes)) (list d))
                                (keep (list 1))
                                (else '())))
                        shape (iota rank)))))

(define (matmul-type types attrs)
  (let ((d (same-dtype 'matmul types))
        (a (cdr (car types))) (b (cdr (cadr types))))
    (unless (and (= 2 (length a)) (= 2 (length b)) (= (cadr a) (car b)))
      (error "matmul: expects [m k] x [k n]" a b))
    (cons d (list (car a) (cadr b)))))

(define (reduce-type types attrs)
  (let ((t (car types)))
    (unless (numeric? (car t)) (error "reduce_sum: numeric operand required"))
    (call-with-values (lambda () (reduce-shape (cdr t) attrs))
      (lambda (axes shape) (cons (car t) shape)))))

(define (where-type types attrs)
  (let ((c (car types)) (x (cadr types)) (y (caddr types)))
    (unless (eq? (car c) 'bool) (error "where: condition must be bool" (car c)))
    (unless (eq? (car x) (car y)) (error "where: branch dtypes differ"))
    (cons (car x) (broadcast-shapes* (map cdr types)))))

(define (permute-type types attrs)
  (let* ((t (car types)) (dims (attr-ref attrs 'dims #f)))
    (unless (and dims (equal? (sort dims <) (iota (length (cdr t)))))
      (error "permute: dims must be a permutation of the axes" dims (cdr t)))
    (cons (car t) (map (lambda (d) (list-ref (cdr t) d)) dims))))

(define (float-unary-type op)
  (lambda (types attrs)
    (let ((d (car (car types))))
      (unless (memq d '(float32 float16 bfloat16 float64))
        (error "op: float operand required" op d))
      (car types))))

;; A non-negative exact integer attribute; PADS and friends reject anything
;; else rather than let a stray negative pad reach the kernel.
(define (pad-type types attrs)
  (let* ((t (car types)) (shape (cdr t)) (pads (attr-ref attrs 'pads '())))
    (unless (and (= (length pads) (* 2 (length shape)))
                 (every (lambda (p) (and (integer? p) (>= p 0))) pads))
      (error "pad: pads must list a non-negative begin and end per axis"
             pads shape))
    (cons (car t)
          (map (lambda (d i)
                 (+ d (list-ref pads i) (list-ref pads (+ i (length shape)))))
               shape (iota (length shape))))))

(define (repeat-interleave-type types attrs)
  (let* ((t (car types)) (shape (cdr t)) (r (attr-ref attrs 'repeats 1))
         (axis (attr-ref attrs 'axis 0)))
    (unless (and (integer? r) (> r 0))
      (error "repeat_interleave: repeats must be a positive integer" r))
    (unless (and (integer? axis) (< -1 axis (length shape)))
      (error "repeat_interleave: axis out of range" axis shape))
    (cons (car t) (append (take shape axis) (list (* r (list-ref shape axis)))
                          (drop shape (+ axis 1))))))

(define (conv1d-type types attrs)
  (let* ((x (car types)) (w (cadr types)) (xs (cdr x)) (ws (cdr w))
         (stride (attr-ref attrs 'stride 1)) (padding (attr-ref attrs 'padding 0))
         (dilation (attr-ref attrs 'dilation 1)) (groups (attr-ref attrs 'groups 1)))
    (unless (and (= 3 (length xs)) (= 3 (length ws)))
      (error "conv1d: expects [B C L] x [O C/groups k]" xs ws))
    (unless (and (integer? groups) (> groups 0)
                 (= 0 (remainder (cadr xs) groups))
                 (= 0 (remainder (car ws) groups))
                 (= (cadr ws) (quotient (cadr xs) groups)))
      (error "conv1d: channel/group mismatch" xs ws groups))
    (let ((lout (+ 1 (quotient (- (+ (caddr xs) (* 2 padding))
                                 (* dilation (- (caddr ws) 1)) 1)
                              stride))))
      (cons (car x) (list (car xs) (car ws) lout)))))

(define (normalize-axis axis rank)
  (let ((a (if (< axis 0) (+ axis rank) axis)))
    (unless (< -1 a rank)
      (error "op: axis out of range" axis rank))
    a))

(define (layer-norm-prim-type types attrs)
  (let* ((t (car types)) (shape (cdr t)))
    (unless (pair? shape) (error "layer_norm: expected a non-scalar input"))
    (normalize-axis (attr-ref attrs 'axis -1) (length shape))
    t))

(define (l2-normalize-type types attrs)
  (let* ((t (car types)) (shape (cdr t)))
    (unless (pair? shape) (error "l2_normalize: expected a non-scalar input"))
    (normalize-axis (attr-ref attrs 'axis -1) (length shape))
    t))

(define (index-select-type types attrs)
  (let* ((t (car types)) (ix (cadr types))
         (axis (attr-ref attrs 'axis 0)))
    (unless (and (int-dtype? (car ix)) (= 1 (length (cdr ix))))
      (error "index_select: index must be a 1-D integer tensor" ix))
    (cons (car t) (append (take (cdr t) axis) (list (car (cdr ix)))
                          (drop (cdr t) (+ axis 1))))))

(define (index-add-type types attrs)
  (let* ((base (car types)) (ix (cadr types)) (src (caddr types))
         (axis (attr-ref attrs 'axis 0)))
    (unless (equal? (cdr (index-select-type (list base ix) attrs)) (cdr src))
      (error "index_add: source shape does not match" (cdr src)))
    base))

(define (gather-type types attrs)
  (let ((t (car types)) (ix (cadr types)))
    (unless (and (int-dtype? (car ix)) (= (length (cdr t)) (length (cdr ix))))
      (error "gather: index must be an integer tensor of the same rank" ix))
    (cons (car t) (cdr ix))))

(define (scatter-add-type types attrs)
  (let ((base (car types)) (ix (cadr types)) (src (caddr types)))
    (unless (and (int-dtype? (car ix)) (equal? (cdr ix) (cdr src)))
      (error "scatter_add: index and source shapes differ" ix src))
    base))

(define (concat-type types attrs)
  (let* ((axis (attr-ref attrs 'axis 0))
         (d (same-dtype 'concat types))
         (first (cdr (car types))))
    (for-each (lambda (t)
                (unless (and (= (length (cdr t)) (length first))
                             (every (lambda (a b i) (or (= i axis) (= a b)))
                                    (cdr t) first (iota (length first))))
                  (error "concat: shapes differ off the axis" (map cdr types))))
              types)
    (cons d (append (take first axis)
                    (list (fold + 0 (map (lambda (t) (list-ref (cdr t) axis)) types)))
                    (drop first (+ axis 1))))))

(define (slice-type types attrs)
  (let* ((t (car types)) (axis (attr-ref attrs 'axis 0))
         (start (attr-ref attrs 'start 0)) (end (attr-ref attrs 'end 0)))
    (unless (and (<= 0 start end (list-ref (cdr t) axis)))
      (error "slice: bad range" start end (cdr t)))
    (cons (car t) (append (take (cdr t) axis) (list (- end start))
                          (drop (cdr t) (+ axis 1))))))

(define (bmm-type types attrs)
  (let ((d (same-dtype 'bmm types))
        (a (cdr (car types))) (b (cdr (cadr types))))
    (unless (and (= 3 (length a)) (= 3 (length b)) (= (car a) (car b))
                 (= (caddr a) (cadr b)))
      (error "bmm: expects [b m k] x [b k n]" a b))
    (cons d (list (car a) (cadr a) (caddr b)))))

(define (reshape-type types attrs)
  (let ((t (car types)) (shape (attr-ref attrs 'shape #f)))
    (unless (and shape (= (shape-numel shape) (shape-numel (cdr t))))
      (error "reshape: element count differs" (cdr t) shape))
    (cons (car t) shape)))

(define (expand-type types attrs)
  (let ((t (car types)) (shape (attr-ref attrs 'shape #f)))
    (unless (and shape (equal? shape (broadcast-shapes* (list (cdr t) shape))))
      (error "expand: cannot broadcast" (cdr t) shape))
    (cons (car t) shape)))

;;; --- kernels ---------------------------------------------------------------------

(define (binary-kernel op f result-dtype)
  (lambda (ts attrs)
    (let* ((type ((binary-type op result-dtype)
                  (map (lambda (t) (cons (ctensor-dtype t) (ctensor-shape t))) ts)
                  attrs))
           (shape (cdr type))
           (n (shape-numel shape))
           (out (make-vector n))
           (at (car ts)) (bt (cadr ts))
           (sa (ctensor-shape at)) (sb (ctensor-shape bt)))
      (cond
       ((and (equal? sa shape) (equal? sb shape))
        (do ((i 0 (+ i 1))) ((= i n))
          (vector-set! out i (f (ctensor-ref at i) (ctensor-ref bt i)))))
       ((and (equal? sa shape) (= 1 (ctensor-numel bt)))
        (let ((y (ctensor-ref bt 0)))
          (do ((i 0 (+ i 1))) ((= i n)) (vector-set! out i (f (ctensor-ref at i) y)))))
       ((and (equal? sb shape) (= 1 (ctensor-numel at)))
        (let ((x (ctensor-ref at 0)))
          (do ((i 0 (+ i 1))) ((= i n)) (vector-set! out i (f x (ctensor-ref bt i))))))
       (else
        (for-each-broadcast shape (list sa sb)
          (lambda (i js)
            (vector-set! out i (f (ctensor-ref at (car js))
                                  (ctensor-ref bt (cadr js))))))))
      (make-ctensor (car type) shape out))))

(define (typed-binary-kernel type-rule f)
  (lambda (ts attrs)
    (let* ((type (type-rule (map (lambda (t) (cons (ctensor-dtype t) (ctensor-shape t)))
                                 ts)
                            attrs))
           (out (make-vector (shape-numel (cdr type)))))
      (for-each-broadcast (cdr type) (map ctensor-shape ts)
        (lambda (i js)
          (vector-set! out i (apply f (map ctensor-ref ts js)))))
      (make-ctensor (car type) (cdr type) out))))

(define (same-value? a b) (if (boolean? a) (eq? a b) (= a b)))

(define (unary-kernel f)
  (lambda (ts attrs)
    (let* ((t (car ts))
           (n (ctensor-numel t))
           (out (make-vector n)))
      (do ((i 0 (+ i 1))) ((= i n))
        (vector-set! out i (f (ctensor-ref t i))))
      (make-ctensor (ctensor-dtype t) (ctensor-shape t) out))))

(define (relu x) (if (> x 0) x (- x x)))

(define (matmul-kernel ts attrs)
  (let* ((a (car ts)) (b (cadr ts))
         (type (matmul-type (list (cons (ctensor-dtype a) (ctensor-shape a))
                                  (cons (ctensor-dtype b) (ctensor-shape b)))
                            attrs))
         (m (car (ctensor-shape a))) (k (cadr (ctensor-shape a)))
         (n (cadr (ctensor-shape b)))
         (out (make-vector (* m n))))
    (do ((i 0 (+ i 1))) ((= i m))
      (do ((j 0 (+ j 1))) ((= j n))
        (vector-set! out (+ (* i n) j)
                     (let loop ((p 0) (acc 0))
                       (if (= p k) acc
                           (loop (+ p 1)
                                 (+ acc (* (ctensor-ref a (+ (* i k) p))
                                           (ctensor-ref b (+ (* p n) j))))))))))
    (make-ctensor (car type) (cdr type) out)))

(define (reduce-kernel ts attrs)
  (let* ((t (car ts)) (shape (ctensor-shape t)))
    (call-with-values (lambda () (reduce-shape shape attrs))
      (lambda (axes out-shape)
        ;; Output index = input multi-index with the reduced axes zeroed, mapped
        ;; through the keepdims-shaped strides.
        (let* ((kept-shape (map (lambda (d i) (if (memv i axes) 1 d))
                                shape (iota (length shape))))
               (out (make-vector (shape-numel out-shape) 0)))
          (for-each-broadcast shape (list kept-shape)
            (lambda (i js)
              (vector-set! out (car js)
                           (+ (vector-ref out (car js)) (ctensor-ref t i)))))
          (make-ctensor (ctensor-dtype t) out-shape out))))))

(define (where-kernel ts attrs)
  (let* ((type (where-type (map (lambda (t) (cons (ctensor-dtype t)
                                                  (ctensor-shape t)))
                                ts)
                           attrs))
         (out (make-vector (shape-numel (cdr type)))))
    (for-each-broadcast (cdr type) (map ctensor-shape ts)
      (lambda (i js)
        (vector-set! out i (if (ctensor-ref (car ts) (car js))
                               (ctensor-ref (cadr ts) (cadr js))
                               (ctensor-ref (caddr ts) (caddr js))))))
    (make-ctensor (car type) (cdr type) out)))

;; print: identity on the value, writes "label: nested-values" as an effect.
(define (print-kernel ts attrs)
  (let ((t (car ts)) (port (current-output-port)))
    (display (attr-ref attrs 'label "print") port)
    (display ": " port)
    (ctensor-write t port)
    (newline port)
    t))

(define (permute-kernel ts attrs)
  (let* ((t (car ts)) (shape (ctensor-shape t))
         (type (permute-type (list (cons (ctensor-dtype t) shape)) attrs))
         (dims (attr-ref attrs 'dims #f))
         (in-strides (row-major-strides shape))
         ;; source stride for each output axis
         (strides (map (lambda (d) (list-ref in-strides d)) dims))
         (out (make-vector (shape-numel shape))))
    (for-each-broadcast (cdr type) '()
      (lambda (i js)
        (vector-set! out i (ctensor-ref t (fold + 0 (map * (unravel i (cdr type)) strides))))))
    (make-ctensor (car type) (cdr type) out)))

(define (reduce-with init combine finish)
  (lambda (ts attrs)
    (let* ((t (car ts)) (shape (ctensor-shape t)))
      (call-with-values (lambda () (reduce-shape shape attrs))
        (lambda (axes out-shape)
          (let* ((kept-shape (map (lambda (d i) (if (memv i axes) 1 d))
                                  shape (iota (length shape))))
                 (count (/ (shape-numel shape) (max 1 (shape-numel out-shape))))
                 (out (make-vector (shape-numel out-shape) init)))
            (for-each-broadcast shape (list kept-shape)
              (lambda (i js)
                (vector-set! out (car js) (combine (vector-ref out (car js))
                                                   (ctensor-ref t i)))))
            (make-ctensor (ctensor-dtype t) out-shape
                          (vmap (lambda (x) (finish x count)) out))))))))

(define (gelu-tanh x)
  ;; 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
  (* 0.5 x (+ 1 (tanh (* (sqrt (/ 2 (acos -1))) (+ x (* 0.044715 x x x)))))))

(define (index-select-kernel ts attrs)
  (let* ((t (car ts)) (ix (cadr ts)) (axis (attr-ref attrs 'axis 0))
         (shape (ctensor-shape t))
         (type (index-select-type (list (cons (ctensor-dtype t) shape)
                                        (cons (ctensor-dtype ix) (ctensor-shape ix)))
                                  attrs))
         (out (make-vector (shape-numel (cdr type)))))
    (do ((i 0 (+ i 1))) ((= i (vector-length out)))
      (let ((idx (unravel i (cdr type))))
        (vector-set! out i
                     (ctensor-ref t (ravel (append (take idx axis)
                                                   (list (ctensor-ref ix (list-ref idx axis)))
                                                   (drop idx (+ axis 1)))
                                           shape)))))
    (make-ctensor (car type) (cdr type) out)))

(define (index-add-kernel ts attrs)
  (let* ((base (car ts)) (ix (cadr ts)) (src (caddr ts)) (axis (attr-ref attrs 'axis 0))
         (shape (ctensor-shape base))
         (out (make-vector (ctensor-numel base))))
    (do ((i 0 (+ i 1))) ((= i (ctensor-numel base)))
      (vector-set! out i (ctensor-ref base i)))
    (do ((i 0 (+ i 1))) ((= i (ctensor-numel src)))
      (let* ((idx (unravel i (ctensor-shape src)))
             (j (ravel (append (take idx axis) (list (ctensor-ref ix (list-ref idx axis)))
                               (drop idx (+ axis 1)))
                       shape)))
        (vector-set! out j (+ (vector-ref out j) (ctensor-ref src i)))))
    (make-ctensor (ctensor-dtype base) shape out)))

(define (gather-kernel ts attrs)
  (let* ((t (car ts)) (ix (cadr ts)) (axis (attr-ref attrs 'axis 0))
         (shape (ctensor-shape t))
         (out (make-vector (ctensor-numel ix))))
    (do ((i 0 (+ i 1))) ((= i (vector-length out)))
      (let ((idx (unravel i (ctensor-shape ix))))
        (vector-set! out i
                     (ctensor-ref t (ravel (append (take idx axis) (list (ctensor-ref ix i))
                                                   (drop idx (+ axis 1)))
                                           shape)))))
    (make-ctensor (ctensor-dtype t) (ctensor-shape ix) out)))

(define (scatter-add-kernel ts attrs)
  (let* ((base (car ts)) (ix (cadr ts)) (src (caddr ts)) (axis (attr-ref attrs 'axis 0))
         (shape (ctensor-shape base))
         (out (make-vector (ctensor-numel base))))
    (do ((i 0 (+ i 1))) ((= i (ctensor-numel base)))
      (vector-set! out i (ctensor-ref base i)))
    (do ((i 0 (+ i 1))) ((= i (ctensor-numel src)))
      (let* ((idx (unravel i (ctensor-shape src)))
             (j (ravel (append (take idx axis) (list (ctensor-ref ix i)) (drop idx (+ axis 1)))
                       shape)))
        (vector-set! out j (+ (vector-ref out j) (ctensor-ref src i)))))
    (make-ctensor (ctensor-dtype base) shape out)))

(define (concat-kernel ts attrs)
  (let* ((axis (attr-ref attrs 'axis 0))
         (type (concat-type (map (lambda (t) (cons (ctensor-dtype t) (ctensor-shape t))) ts)
                            attrs))
         (out (make-vector (shape-numel (cdr type)))))
    (let loop ((ts ts) (offset 0))
      (unless (null? ts)
        (let* ((t (car ts)) (shape (ctensor-shape t)))
          (do ((i 0 (+ i 1))) ((= i (ctensor-numel t)))
            (let ((idx (unravel i shape)))
              (vector-set! out (ravel (append (take idx axis)
                                              (list (+ offset (list-ref idx axis)))
                                              (drop idx (+ axis 1)))
                                      (cdr type))
                           (ctensor-ref t i))))
          (loop (cdr ts) (+ offset (list-ref shape axis))))))
    (make-ctensor (car type) (cdr type) out)))

(define (slice-kernel ts attrs)
  (let* ((t (car ts)) (axis (attr-ref attrs 'axis 0)) (start (attr-ref attrs 'start 0))
         (type (slice-type (list (cons (ctensor-dtype t) (ctensor-shape t))) attrs))
         (out (make-vector (shape-numel (cdr type)))))
    (do ((i 0 (+ i 1))) ((= i (vector-length out)))
      (let ((idx (unravel i (cdr type))))
        (vector-set! out i
                     (ctensor-ref t (ravel (append (take idx axis)
                                                   (list (+ start (list-ref idx axis)))
                                                   (drop idx (+ axis 1)))
                                           (ctensor-shape t))))))
    (make-ctensor (car type) (cdr type) out)))

(define (bmm-kernel ts attrs)
  (let* ((a (car ts)) (b (cadr ts))
         (type (bmm-type (list (cons (ctensor-dtype a) (ctensor-shape a))
                               (cons (ctensor-dtype b) (ctensor-shape b)))
                         attrs))
         (bs (car (ctensor-shape a))) (m (cadr (ctensor-shape a)))
         (k (caddr (ctensor-shape a))) (n (caddr (ctensor-shape b)))
         (out (make-vector (* bs m n))))
    (do ((q 0 (+ q 1))) ((= q bs))
      (do ((i 0 (+ i 1))) ((= i m))
        (do ((j 0 (+ j 1))) ((= j n))
          (vector-set! out (+ (* q m n) (* i n) j)
                       (let loop ((p 0) (acc 0))
                         (if (= p k) acc
                             (loop (+ p 1)
                                   (+ acc (* (ctensor-ref a (+ (* q m k) (* i k) p))
                                             (ctensor-ref b (+ (* q k n) (* p n) j)))))))))))
    (make-ctensor (car type) (cdr type) out)))

(define (reshape-kernel ts attrs)
  ;; A view: the reshaped tensor shares the input's bytevector.
  (let ((t (car ts)))
    (bytevector->ctensor (ctensor-dtype t) (attr-ref attrs 'shape #f)
                         (ctensor-data t))))

(define (expand-kernel ts attrs)
  (let* ((t (car ts)) (shape (attr-ref attrs 'shape #f))
         (out (make-vector (shape-numel shape))))
    (for-each-broadcast shape (list (ctensor-shape t))
      (lambda (i js) (vector-set! out i (ctensor-ref t (car js)))))
    (make-ctensor (ctensor-dtype t) shape out)))

(define (mish! x)
  ;; x * tanh(softplus(x)), with the CPU interpreter's overflow guard.
  (let ((sp (if (> x 20) x (log (+ 1.0 (exp x))))))
    (* x (tanh sp))))
(define (silu! x) (* x (/ 1.0 (+ 1.0 (exp (- x))))))
(define (sigmoid! x) (/ 1.0 (+ 1.0 (exp (- x)))))

(define (pad-kernel ts attrs)
  (let* ((t (car ts)) (in-shape (ctensor-shape t))
         (pads (attr-ref attrs 'pads '())) (value (attr-ref attrs 'value 0.0))
         (out-shape (cdr (pad-type (list (cons (ctensor-dtype t) in-shape))
                                   attrs)))
         (rank (length in-shape))
         (out (make-vector (shape-numel out-shape) value)))
    (do ((i 0 (+ i 1))) ((= i (vector-length out)))
      (let ((src (map (lambda (c k) (- c (list-ref pads k)))
                      (unravel i out-shape) (iota rank))))
        (when (every (lambda (s d) (and (>= s 0) (< s d))) src in-shape)
          (vector-set! out i (ctensor-ref t (ravel src in-shape))))))
    (make-ctensor (ctensor-dtype t) out-shape out)))

(define (repeat-interleave-kernel ts attrs)
  (let* ((t (car ts)) (in-shape (ctensor-shape t))
         (r (attr-ref attrs 'repeats 1)) (axis (attr-ref attrs 'axis 0))
         (out-shape (cdr (repeat-interleave-type
                          (list (cons (ctensor-dtype t) in-shape)) attrs)))
         (out (make-vector (shape-numel out-shape))))
    (do ((i 0 (+ i 1))) ((= i (ctensor-numel t)))
      (let ((idx (unravel i in-shape)))
        (do ((k 0 (+ k 1))) ((= k r))
          (vector-set! out
                       (ravel (append (take idx axis)
                                      (list (+ (* (list-ref idx axis) r) k))
                                      (drop idx (+ axis 1)))
                              out-shape)
                       (ctensor-ref t i)))))
    (make-ctensor (ctensor-dtype t) out-shape out)))

(define (conv1d-kernel ts attrs)
  (let* ((x (car ts)) (w (cadr ts))
         (bias (and (> (length ts) 2) (caddr ts)))
         (xs (ctensor-shape x)) (ws (ctensor-shape w))
         (B (car xs)) (C (cadr xs)) (L (caddr xs))
         (O (car ws)) (K (caddr ws))
         (stride (attr-ref attrs 'stride 1)) (padding (attr-ref attrs 'padding 0))
         (dilation (attr-ref attrs 'dilation 1))
         (groups (attr-ref attrs 'groups 1))
         (cpg (quotient C groups)) (opg (quotient O groups))
         (type (conv1d-type (list (cons (ctensor-dtype x) xs)
                                  (cons (ctensor-dtype w) ws))
                            attrs))
         (Lout (caddr (cdr type)))
         (out (make-vector (* B O Lout))))
    (do ((b 0 (+ b 1))) ((= b B))
      (do ((o 0 (+ o 1))) ((= o O))
        (let ((c0 (* (quotient o opg) cpg)))
          (do ((l 0 (+ l 1))) ((= l Lout))
            (let loop-c ((c 0) (acc 0.0))
              (if (= c cpg)
                  (vector-set! out (+ (* (+ (* b O) o) Lout) l)
                               (if bias (let ((v (ctensor-ref bias o)))
                                          (+ acc v))
                                   acc))
                  (loop-c (+ c 1)
                          (let loop-k ((k 0) (acc acc))
                            (if (= k K) acc
                                (let ((pos (- (+ (* l stride) (* k dilation))
                                              padding)))
                                  (loop-k (+ k 1)
                                          (if (and (>= pos 0) (< pos L))
                                              (+ acc (* (ctensor-ref
                                                         x (+ (* (+ (* b C) (+ c0 c))
                                                               L)
                                                              pos))
                                                        (ctensor-ref
                                                         w (+ (* (+ (* o cpg) c)
                                                               K)
                                                              k))))
                                              acc))))))))))))
    (make-ctensor (ctensor-dtype x) (cdr type) out)))

(define (layer-norm-prim-kernel ts attrs)
  (let* ((x (car ts)) (w (and (> (length ts) 1) (cadr ts)))
         (b (and (> (length ts) 2) (caddr ts)))
         (shape (ctensor-shape x)) (axis (normalize-axis (attr-ref attrs 'axis -1)
                                                         (length shape)))
         (eps (attr-ref attrs 'epsilon 1e-5))
         (dim (apply * (drop shape axis)))
         (rows (quotient (ctensor-numel x) dim))
         (out (make-vector (ctensor-numel x))))
    (do ((r 0 (+ r 1))) ((= r rows))
      (let* ((off (* r dim))
             (mu (/ (let loop ((j 0) (s 0.0))
                      (if (= j dim) s (loop (+ j 1) (+ s (ctensor-ref x (+ off j))))))
                    dim))
             (var (/ (let loop ((j 0) (s 0.0))
                       (if (= j dim) s
                           (let ((d (- (ctensor-ref x (+ off j)) mu)))
                             (loop (+ j 1) (+ s (* d d))))))
                     dim))
             (inv (/ 1.0 (sqrt (+ var eps)))))
        (do ((j 0 (+ j 1))) ((= j dim))
          (let* ((v (* (- (ctensor-ref x (+ off j)) mu) inv))
                 (v (if w (* v (ctensor-ref w j)) v))
                 (v (if b (+ v (ctensor-ref b j)) v)))
            (vector-set! out (+ off j) v)))))
    (make-ctensor (ctensor-dtype x) shape out)))

(define (l2-normalize-kernel ts attrs)
  (let* ((x (car ts)) (shape (ctensor-shape x))
         (axis (normalize-axis (attr-ref attrs 'axis -1) (length shape)))
         (eps (attr-ref attrs 'epsilon 1e-12))
         (dim (list-ref shape axis))
         (out (make-vector (ctensor-numel x))))
    (do ((i 0 (+ i 1))) ((= i (vector-length out)))
      (let* ((idx (unravel i shape))
             (ss (let loop ((j 0) (s 0.0))
                   (if (= j dim) s
                       (let ((v (ctensor-ref
                                 x (ravel (append (take idx axis) (list j)
                                                  (drop idx (+ axis 1)))
                                          shape))))
                         (loop (+ j 1) (+ s (* v v)))))))
             (denom (max (sqrt ss) eps)))
        (vector-set! out i (/ (ctensor-ref x i) denom))))
    (make-ctensor (ctensor-dtype x) shape out)))

;;; --- Gated DeltaNet / backward-only reference kernels -----------------------------

(define (gdn-sigmoid z) (/ 1.0 (+ 1.0 (exp (- z)))))
(define (gdn-softplus z) (if (> z 20.0) z (log (+ 1.0 (exp z)))))

(define (conv1d-bwd-type types attrs)
  (car types))

(define (conv1d-bwd-kernel ts attrs)
  (let* ((x (car ts)) (w (cadr ts)) (dy (caddr ts))
         (xs (ctensor-shape x)) (ws (ctensor-shape w)) (dys (ctensor-shape dy))
         (B (car xs)) (C (cadr xs)) (L (caddr xs))
         (O (car ws)) (K (caddr ws)) (Lout (caddr dys))
         (stride (attr-ref attrs 'stride 1))
         (padding (attr-ref attrs 'padding 0))
         (dilation (attr-ref attrs 'dilation 1))
         (groups (attr-ref attrs 'groups 1))
         (cpg (quotient C groups)) (og (quotient O groups))
         (out (make-vector (* B C L) 0.0)))
    (do ((b 0 (+ b 1))) ((= b B))
      (do ((c 0 (+ c 1))) ((= c C))
        (let* ((g (quotient c cpg)) (cin (- c (* g cpg))))
          (do ((l 0 (+ l 1))) ((= l L))
            (let ((sum 0.0))
              (do ((o (* g og) (+ o 1))) ((= o (* (+ g 1) og)))
                (let ((wbase (* (+ (* o cpg) cin) K))
                      (dbbase (* (+ (* b O) o) Lout)))
                  (do ((k 0 (+ k 1))) ((= k K))
                    (let ((num (- (+ l padding) (* k dilation))))
                      (when (and (>= num 0) (= 0 (remainder num stride)))
                        (let ((j (quotient num stride)))
                          (when (< j Lout)
                            (set! sum
                                  (+ sum
                                     (* (ctensor-ref dy (+ dbbase j))
                                        (ctensor-ref w (+ wbase k))))))))))))
              (vector-set! out (+ (* (+ (* b C) c) L) l) sum))))))
    (make-ctensor (ctensor-dtype x) xs out)))

(define (l2norm-bwd-type types attrs) (car types))

(define (l2norm-bwd-kernel ts attrs)
  (let* ((x (car ts)) (dy (cadr ts))
         (shape (ctensor-shape x))
         (axis (normalize-axis (attr-ref attrs 'axis -1) (length shape)))
         (eps (attr-ref attrs 'epsilon 1e-12))
         (dim (list-ref shape axis))
         (out (make-vector (ctensor-numel x) 0.0)))
    (do ((i 0 (+ i 1))) ((= i (ctensor-numel x)))
      (let* ((idx (unravel i shape))
             (ss (let loop ((j 0) (s 0.0))
                   (if (= j dim) s
                       (let ((v (ctensor-ref
                                 x (ravel (append (take idx axis) (list j)
                                                  (drop idx (+ axis 1)))
                                          shape))))
                         (loop (+ j 1) (+ s (* v v)))))))
             (nrm (sqrt ss)))
        (if (and (> nrm eps) (> nrm 0.0))
            (let* ((dot (let loop ((j 0) (s 0.0))
                          (if (= j dim) s
                              (let* ((jid (ravel (append (take idx axis) (list j)
                                                         (drop idx (+ axis 1)))
                                                 shape))
                                     (xv (ctensor-ref x jid))
                                     (gv (ctensor-ref dy jid)))
                                (loop (+ j 1) (+ s (* gv (/ xv nrm))))))))
                   (gv (ctensor-ref dy i))
                   (xv (ctensor-ref x i)))
              (vector-set! out i (/ (- gv (* (/ xv nrm) dot)) nrm)))
            (let ((inv (if (> eps 0.0) (/ 1.0 eps) 0.0)))
              (vector-set! out i (* (ctensor-ref dy i) inv))))))
    (make-ctensor (ctensor-dtype x) shape out)))

(define (gdn-recurrence-type types attrs)
  (let* ((qn (car types)) (kn (cadr types)) (v (caddr types))
         (br (list-ref types 3)) (ar (list-ref types 4))
         (al (list-ref types 5)) (db (list-ref types 6))
         (hk (attr-ref attrs 'key_heads 0))
         (hv (attr-ref attrs 'value_heads 0))
         (dk (attr-ref attrs 'key_dim 0))
         (dv (attr-ref attrs 'value_dim 0))
         (qs (cdr qn)) (ks (cdr kn)) (vs (cdr v))
         (brs (cdr br)) (ars (cdr ar)) (als (cdr al)) (dbs (cdr db)))
    (unless (and (> hk 0) (> hv 0) (> dk 0) (> dv 0)
                 (= 0 (remainder hv hk)))
      (error "gdn_recurrence: invalid head attributes" hk hv dk dv))
    (let ((T (car qs)))
      (unless (and (= 2 (length qs)) (= 2 (length ks)) (= 2 (length vs))
                   (equal? qs (list T (* hk dk))) (equal? ks (list T (* hk dk)))
                   (equal? vs (list T (* hv dv)))
                   (equal? brs (list T hv)) (equal? ars (list T hv))
                   (equal? als (list hv)) (equal? dbs (list hv)))
        (error "gdn_recurrence: shape mismatch" qs ks vs brs ars als dbs))
      (cons (car qn) (list T (* hv dv))))))

(define (gdn-recurrence-kernel ts attrs)
  (let* ((qn (car ts)) (kn (cadr ts)) (v (caddr ts))
         (br (list-ref ts 3)) (ar (list-ref ts 4))
         (al (list-ref ts 5)) (db (list-ref ts 6))
         (types (map (lambda (t) (cons (ctensor-dtype t) (ctensor-shape t))) ts))
         (type (gdn-recurrence-type types attrs))
         (T (car (cdr (car types))))
         (hk (attr-ref attrs 'key_heads 0))
         (hv (attr-ref attrs 'value_heads 0))
         (dk (attr-ref attrs 'key_dim 0))
         (dv (attr-ref attrs 'value_dim 0))
         (sd (* dk dv))
         (scale (/ 1.0 (sqrt dk)))
         (out (make-vector (* T hv dv) 0.0))
         (state (make-vector sd 0.0))
         (kv (make-vector dv 0.0))
         (delta (make-vector dv 0.0)))
    (do ((h 0 (+ h 1))) ((= h hv))
      (do ((i 0 (+ i 1))) ((= i sd)) (vector-set! state i 0.0))
      (let* ((repeat (quotient hv hk)) (kh (quotient h repeat))
             (alog (exp (ctensor-ref al h)))
             (dtb (ctensor-ref db h)))
        (do ((t 0 (+ t 1))) ((= t T))
          (let* ((beta (gdn-sigmoid (ctensor-ref br (+ (* t hv) h))))
                 (z (+ (ctensor-ref ar (+ (* t hv) h)) dtb))
                 (decay (exp (- (* alog (gdn-softplus z))))))
            (do ((i 0 (+ i 1))) ((= i dk))
              (do ((j 0 (+ j 1))) ((= j dv))
                (vector-set! state (+ (* i dv) j)
                             (* (vector-ref state (+ (* i dv) j)) decay))))
            (do ((j 0 (+ j 1))) ((= j dv)) (vector-set! kv j 0.0))
            (do ((i 0 (+ i 1))) ((= i dk))
              (let ((ki (ctensor-ref kn (+ (* (+ (* t hk) kh) dk) i))))
                (do ((j 0 (+ j 1))) ((= j dv))
                  (vector-set! kv j (+ (vector-ref kv j)
                                       (* (vector-ref state (+ (* i dv) j)) ki))))))
            (do ((j 0 (+ j 1))) ((= j dv))
              (let ((vj (ctensor-ref v (+ (* (+ (* t hv) h) dv) j))))
                (vector-set! delta j (* (- vj (vector-ref kv j)) beta))))
            (do ((i 0 (+ i 1))) ((= i dk))
              (let ((ki (ctensor-ref kn (+ (* (+ (* t hk) kh) dk) i))))
                (do ((j 0 (+ j 1))) ((= j dv))
                  (vector-set! state (+ (* i dv) j)
                               (+ (vector-ref state (+ (* i dv) j))
                                  (* ki (vector-ref delta j)))))))
            (do ((j 0 (+ j 1))) ((= j dv))
              (let ((acc 0.0))
                (do ((i 0 (+ i 1))) ((= i dk))
                  (set! acc (+ acc (* (vector-ref state (+ (* i dv) j))
                                      (ctensor-ref qn (+ (* (+ (* t hk) kh) dk) i))
                                      scale))))
                (vector-set! out (+ (* (+ (* t hv) h) dv) j) acc)))))))
    (make-ctensor (car type) (cdr type) out)))

(define (gdn-recurrence-bwd-type types attrs)
  (first-input-type types attrs))

(define (gdn-recurrence-bwd-kernel ts attrs)
  (let* ((qn (car ts)) (kn (cadr ts)) (v (caddr ts))
         (br (list-ref ts 3)) (ar (list-ref ts 4))
         (al (list-ref ts 5)) (db (list-ref ts 6))
         (dO (list-ref ts 7))
         (qns (ctensor-shape qn)) (vs (ctensor-shape v))
         (T (car qns))
         (hk (attr-ref attrs 'key_heads 0))
         (hv (attr-ref attrs 'value_heads 0))
         (dk (attr-ref attrs 'key_dim 0))
         (dv (attr-ref attrs 'value_dim 0))
         (sd (* dk dv))
         (scale (/ 1.0 (sqrt dk)))
         (dqn (make-vector (* T hk dk) 0.0))
         (dkn (make-vector (* T hk dk) 0.0))
         (dvout (make-vector (* T hv dv) 0.0))
         (dbeta (make-vector (* T hv) 0.0))
         (da (make-vector (* T hv) 0.0))
         (states (make-vector (* (+ T 1) sd) 0.0))
         (carry (make-vector sd 0.0))
         (sd-buf (make-vector sd 0.0))
         (kv (make-vector dv 0.0))
         (delta (make-vector dv 0.0))
         (dkv (make-vector dv 0.0)))
    (do ((h 0 (+ h 1))) ((= h hv))
      (let* ((repeat (quotient hv hk)) (kh (quotient h repeat))
             (alog (exp (ctensor-ref al h)))
             (dtb (ctensor-ref db h)))
        ;; Forward states: states[t] is before step t.
        (do ((idx 0 (+ idx 1))) ((= idx sd))
          (vector-set! states idx 0.0))
        (do ((t 0 (+ t 1))) ((= t T))
          (let* ((beta (gdn-sigmoid (ctensor-ref br (+ (* t hv) h))))
                 (z (+ (ctensor-ref ar (+ (* t hv) h)) dtb))
                 (decay (exp (- (* alog (gdn-softplus z)))))
                 (sp (* t sd)) (sn (* (+ t 1) sd)))
            (do ((idx 0 (+ idx 1))) ((= idx sd))
              (vector-set! sd-buf idx (* (vector-ref states (+ sp idx)) decay)))
            (do ((j 0 (+ j 1))) ((= j dv)) (vector-set! kv j 0.0))
            (do ((i 0 (+ i 1))) ((= i dk))
              (let ((ki (ctensor-ref kn (+ (* (+ (* t hk) kh) dk) i))))
                (do ((j 0 (+ j 1))) ((= j dv))
                  (vector-set! kv j (+ (vector-ref kv j)
                                       (* (vector-ref sd-buf (+ (* i dv) j)) ki))))))
            (do ((j 0 (+ j 1))) ((= j dv))
              (let ((vj (ctensor-ref v (+ (* (+ (* t hv) h) dv) j))))
                (vector-set! delta j (* (- vj (vector-ref kv j)) beta))))
            (do ((i 0 (+ i 1))) ((= i dk))
              (let ((ki (ctensor-ref kn (+ (* (+ (* t hk) kh) dk) i))))
                (do ((j 0 (+ j 1))) ((= j dv))
                  (vector-set! states (+ sn (* i dv) j)
                               (+ (vector-ref sd-buf (+ (* i dv) j))
                                  (* ki (vector-ref delta j)))))))))
        ;; Backward sweep.
        (do ((idx 0 (+ idx 1))) ((= idx sd)) (vector-set! carry idx 0.0))
        (do ((t (- T 1) (- t 1))) ((< t 0))
          (let* ((beta (gdn-sigmoid (ctensor-ref br (+ (* t hv) h))))
                 (z (+ (ctensor-ref ar (+ (* t hv) h)) dtb))
                 (spv (gdn-softplus z))
                 (decay (exp (- (* alog spv))))
                 (sp (* t sd)) (sn (* (+ t 1) sd)))
            (do ((idx 0 (+ idx 1))) ((= idx sd))
              (vector-set! sd-buf idx (* (vector-ref states (+ sp idx)) decay)))
            (do ((j 0 (+ j 1))) ((= j dv)) (vector-set! kv j 0.0))
            (do ((i 0 (+ i 1))) ((= i dk))
              (let ((ki (ctensor-ref kn (+ (* (+ (* t hk) kh) dk) i))))
                (do ((j 0 (+ j 1))) ((= j dv))
                  (vector-set! kv j (+ (vector-ref kv j)
                                       (* (vector-ref sd-buf (+ (* i dv) j)) ki))))))
            (do ((j 0 (+ j 1))) ((= j dv))
              (let ((vj (ctensor-ref v (+ (* (+ (* t hv) h) dv) j))))
                (vector-set! delta j (* (- vj (vector-ref kv j)) beta))))
            ;; dqn
            (do ((i 0 (+ i 1))) ((= i dk))
              (let ((dq 0.0))
                (do ((j 0 (+ j 1))) ((= j dv))
                  (set! dq (+ dq (* (vector-ref states (+ sn (* i dv) j))
                                    (ctensor-ref dO (+ (* (+ (* t hv) h) dv) j))))))
                (let ((idx (+ (* (+ (* t hk) kh) dk) i)))
                  (vector-set! dqn idx (+ (vector-ref dqn idx) (* dq scale))))))
            ;; dv, dbeta, dkv
            (let ((d-beta 0.0))
              (do ((j 0 (+ j 1))) ((= j dv))
                (let* ((do-j (ctensor-ref dO (+ (* (+ (* t hv) h) dv) j)))
                       (ddelta 0.0))
                  (do ((i 0 (+ i 1))) ((= i dk))
                    (let* ((qi (* (ctensor-ref qn (+ (* (+ (* t hk) kh) dk) i))
                                  scale))
                           (dsn (+ (vector-ref carry (+ (* i dv) j))
                                   (* qi do-j))))
                      (set! ddelta
                            (+ ddelta
                               (* dsn (ctensor-ref kn (+ (* (+ (* t hk) kh) dk) i)))))))
                  (vector-set! dvout (+ (* (+ (* t hv) h) dv) j)
                               (* beta ddelta))
                  (set! d-beta
                        (+ d-beta
                           (* ddelta (- (ctensor-ref v (+ (* (+ (* t hv) h) dv) j))
                                        (vector-ref kv j)))))
                  (vector-set! dkv j (* (- beta) ddelta))))
              (vector-set! dbeta (+ (* t hv) h)
                           (* d-beta beta (- 1.0 beta))))
            ;; dkn, carry, decay
            (let ((d-decay 0.0))
              (do ((i 0 (+ i 1))) ((= i dk))
                (let* ((ki (ctensor-ref kn (+ (* (+ (* t hk) kh) dk) i)))
                       (qi (* (ctensor-ref qn (+ (* (+ (* t hk) kh) dk) i)) scale))
                       (dkn-i 0.0))
                  (do ((j 0 (+ j 1))) ((= j dv))
                    (let* ((do-j (ctensor-ref dO (+ (* (+ (* t hv) h) dv) j)))
                           (dsn (+ (vector-ref carry (+ (* i dv) j))
                                   (* qi do-j)))
                           (dsd (+ dsn (* ki (vector-ref dkv j)))))
                      (set! dkn-i
                            (+ dkn-i
                               (* dsn (vector-ref delta j))
                               (* (vector-ref sd-buf (+ (* i dv) j))
                                  (vector-ref dkv j))))
                      (set! d-decay (+ d-decay
                                       (* dsd (vector-ref states (+ sp (* i dv) j)))))
                      (vector-set! carry (+ (* i dv) j) (* dsd decay))))
                  (let ((idx (+ (* (+ (* t hk) kh) dk) i)))
                    (vector-set! dkn idx (+ (vector-ref dkn idx) dkn-i)))))
              (vector-set! da (+ (* t hv) h)
                           (* (- alog) (gdn-sigmoid z) d-decay decay)))))))
    (list (make-ctensor (ctensor-dtype qn) (ctensor-shape qn) dqn)
          (make-ctensor (ctensor-dtype kn) (ctensor-shape kn) dkn)
          (make-ctensor (ctensor-dtype v) (ctensor-shape v) dvout)
          (make-ctensor (ctensor-dtype br) (ctensor-shape br) dbeta)
          (make-ctensor (ctensor-dtype ar) (ctensor-shape ar) da))))

;;; --- fused training operators -------------------------------------------------------
;;;
;;; The forward forms of the training graph and the fused adjoints `backward!`
;;; emits (the boom.matmul_bwd / boom.softmax_bwd / ... dialect ops). The
;;; layouts are last-axis [rows, cols], as in the generated CUDA kernels
;;; (core/src/training/backward_ops.cu); these reference kernels accumulate in
;;; double precision (Scheme flonums). A backward op with several results
;;; returns a list, one ctensor per declared output.

(define (row-logsumexp t off cols)
  (define (loop-max i mx)
    (if (= i cols) mx (loop-max (+ i 1) (max mx (ctensor-ref t (+ off i))))))
  (define (loop-sum i mx acc)
    (if (= i cols) acc
        (loop-sum (+ i 1) mx
                  (+ acc (exp (- (ctensor-ref t (+ off i)) mx))))))
  (let ((mx (loop-max 0 -inf.0)))
    (+ mx (log (loop-sum 0 mx 0.0)))))

(define (softmax-kernel ts attrs)
  (let* ((x (car ts))
         (shape (ctensor-shape x))
         (cols (if (null? shape) 1 (last shape)))
         (rows (quotient (ctensor-numel x) cols))
         (out (make-vector (ctensor-numel x))))
    (let loop ((r 0))
      (unless (= r rows)
        (let* ((off (* r cols))
               (mx (let max-loop ((i 0) (m -inf.0))
                     (if (= i cols) m
                         (max-loop (+ i 1) (max m (ctensor-ref x (+ off i)))))))
               (sum (let sum-loop ((i 0) (acc 0.0))
                      (if (= i cols) acc
                          (let ((e (exp (- (ctensor-ref x (+ off i)) mx))))
                            (vector-set! out (+ off i) e)
                            (sum-loop (+ i 1) (+ acc e)))))))
          (do ((i 0 (+ i 1))) ((= i cols))
            (vector-set! out (+ off i) (/ (vector-ref out (+ off i)) sum)))
          (loop (+ r 1)))))
    (make-ctensor (ctensor-dtype x) shape out)))

(define (rms-norm-kernel ts attrs)
  (let* ((x (car ts)) (w (cadr ts))
         (shape (ctensor-shape x))
         (dim (last shape))
         (rows (quotient (ctensor-numel x) dim))
         (eps (attr-ref attrs 'eps 1e-6))
         (out (make-vector (ctensor-numel x))))
    (unless (= (ctensor-numel w) dim)
      (error "rms_norm: weight does not match the last axis" (ctensor-shape w) shape))
    (let loop ((r 0))
      (unless (= r rows)
        (let* ((off (* r dim))
               (ss (let sq ((i 0) (acc 0.0))
                     (if (= i dim) acc
                         (let ((v (ctensor-ref x (+ off i))))
                           (sq (+ i 1) (+ acc (* v v)))))))
               (inv (/ 1.0 (sqrt (+ (/ ss dim) eps)))))
          (do ((i 0 (+ i 1))) ((= i dim))
            (vector-set! out (+ off i)
                         (* (ctensor-ref x (+ off i)) inv (ctensor-ref w i))))
          (loop (+ r 1)))))
    (make-ctensor (ctensor-dtype x) shape out)))

(define (rope-angles pos base fs dims)
  (map (lambda (i) (* pos fs (expt (exact->inexact base) (/ (* -2.0 i) dims))))
       (iota (quotient dims 2))))

(define (rope-rot-dims attrs hd)
  (let ((rd (attr-ref attrs 'rot_dims 0)))
    (cond ((= rd 0) hd)
          ((and (> rd 0) (<= rd hd) (even? rd)) rd)
          (else (error "rope: rot_dims must be even, positive and <= head_dim"
                       rd hd)))))

(define (rope-kernel ts attrs)
  (let* ((x (car ts))
         (shape (ctensor-shape x))
         (hd (attr-ref attrs 'head_dim #f))
         (dims (rope-rot-dims attrs hd))
         (base (attr-ref attrs 'theta_base 10000.0))
         (fs (attr-ref attrs 'freq_scale 1.0))
         (pos0 (attr-ref attrs 'pos0 0))
         (heads (quotient (last shape) hd))
         (rows (quotient (ctensor-numel x) (* heads hd)))
         (half (quotient dims 2))
         (out (make-vector (ctensor-numel x))))
    (do ((i 0 (+ i 1))) ((= i (ctensor-numel x)))
      (vector-set! out i (ctensor-ref x i)))
    (let loop ((r 0))
      (unless (= r rows)
        (let ((angles (rope-angles (+ pos0 r) base fs dims)))
          (do ((h 0 (+ h 1))) ((= h heads))
            (let ((off (+ (* r heads hd) (* h hd))))
              (do ((i 0 (+ i 1))) ((= i half))
                (let* ((a (cos (list-ref angles i)))
                       (b (sin (list-ref angles i)))
                       (u (vector-ref out (+ off i)))
                       (v (vector-ref out (+ off i half))))
                  (vector-set! out (+ off i) (- (* u a) (* v b)))
                  (vector-set! out (+ off i half) (+ (* u b) (* v a))))))))
        (loop (+ r 1))))
    (make-ctensor (ctensor-dtype x) shape out)))

(define (silu-mul-kernel ts attrs)
  (let* ((g (car ts)) (u (cadr ts))
         (out (make-vector (ctensor-numel g))))
    (do ((i 0 (+ i 1))) ((= i (vector-length out)))
      (let ((v (ctensor-ref g i)))
        (vector-set! out i (* (/ v (+ 1 (exp (- v)))) (ctensor-ref u i)))))
    (make-ctensor (ctensor-dtype g) (ctensor-shape g) out)))

(define (cross-entropy-kernel ts attrs)
  (let* ((logits (car ts))
         (targets (cadr ts))
         (shape (ctensor-shape logits))
         (cols (last shape))
         (rows (quotient (ctensor-numel logits) cols))
         (total 0.0)
         (valid 0))
    (do ((r 0 (+ r 1))) ((= r rows))
      (let ((t (inexact->exact (ctensor-ref targets r))))
        ;; A negative target is ignore_index (-100): the row adds no loss.
        (unless (< t 0)
          (set! valid (+ valid 1))
          (set! total (+ total (- (row-logsumexp logits (* r cols) cols)
                                  (ctensor-ref logits (+ (* r cols) t))))))))
    (scalar->ctensor (/ total (if (> valid 0) valid 1)) 'float32)))

(define (lm-head-loss-kernel ts attrs)
  ;; HIDDEN [rows, hidden], EMB [vocab, hidden], TARGETS [rows] int32.
  ;; Targets outside [0, vocab) are ignored and excluded from the mean.
  (let* ((hidden (car ts))
         (emb (cadr ts))
         (targets (caddr ts))
         (hshape (ctensor-shape hidden))
         (eshape (ctensor-shape emb))
         (rows (car hshape))
         (dim (cadr hshape))
         (vocab (car eshape))
         (logits (make-vector vocab))
         (total 0.0)
         (valid 0))
    (do ((r 0 (+ r 1))) ((= r rows))
      (let ((t (inexact->exact (ctensor-ref targets r))))
        (when (and (>= t 0) (< t vocab))
          (set! valid (+ valid 1))
          (do ((v 0 (+ v 1))) ((= v vocab))
            (let ((acc 0.0))
              (do ((k 0 (+ k 1))) ((= k dim))
                (set! acc (+ acc (* (ctensor-ref hidden (+ (* r dim) k))
                                    (ctensor-ref emb (+ (* v dim) k))))))
              (vector-set! logits v acc)))
          (let ((mx -inf.0))
            (do ((v 0 (+ v 1))) ((= v vocab))
              (set! mx (max mx (vector-ref logits v))))
            (let ((sum 0.0))
              (do ((v 0 (+ v 1))) ((= v vocab))
                (set! sum (+ sum (exp (- (vector-ref logits v) mx)))))
              (set! total (+ total (- (+ mx (log sum))
                                      (vector-ref logits t)))))))))
    (scalar->ctensor (/ total (if (> valid 0) valid 1)) 'float32)))

(define (lm-head-loss-bwd-kernel ts attrs)
  ;; Returns dHIDDEN [rows, hidden]. EMB is the frozen table, so no table
  ;; gradient is produced here.
  (let* ((hidden (car ts))
         (emb (cadr ts))
         (targets (caddr ts))
         (seed (car (cdddr ts)))
         (hshape (ctensor-shape hidden))
         (eshape (ctensor-shape emb))
         (rows (car hshape))
         (dim (cadr hshape))
         (vocab (car eshape))
         (dz (ctensor-ref seed 0))
         (logits (make-vector vocab))
         (dlogits (make-vector vocab))
         (dh (make-vector (* rows dim) 0.0))
         (valid 0))
    (do ((r 0 (+ r 1))) ((= r rows))
      (let ((t (inexact->exact (ctensor-ref targets r))))
        (when (and (>= t 0) (< t vocab)) (set! valid (+ valid 1)))))
    (let ((scale (/ dz (if (> valid 0) valid 1))))
      (do ((r 0 (+ r 1))) ((= r rows))
        (let ((t (inexact->exact (ctensor-ref targets r))))
          (when (and (>= t 0) (< t vocab))
            (do ((v 0 (+ v 1))) ((= v vocab))
              (let ((acc 0.0))
                (do ((k 0 (+ k 1))) ((= k dim))
                  (set! acc (+ acc (* (ctensor-ref hidden (+ (* r dim) k))
                                      (ctensor-ref emb (+ (* v dim) k))))))
                (vector-set! logits v acc)))
            (let ((mx -inf.0))
              (do ((v 0 (+ v 1))) ((= v vocab))
                (set! mx (max mx (vector-ref logits v))))
              (let ((sum 0.0))
                (do ((v 0 (+ v 1))) ((= v vocab))
                  (set! sum (+ sum (exp (- (vector-ref logits v) mx)))))
                (do ((v 0 (+ v 1))) ((= v vocab))
                  (vector-set! dlogits v
                               (* scale
                                  (- (/ (exp (- (vector-ref logits v) mx)) sum)
                                     (if (= v t) 1.0 0.0)))))))
            (do ((k 0 (+ k 1))) ((= k dim))
              (let ((acc 0.0))
                (do ((v 0 (+ v 1))) ((= v vocab))
                  (set! acc (+ acc (* (vector-ref dlogits v)
                                      (ctensor-ref emb (+ (* v dim) k))))))
                (vector-set! dh (+ (* r dim) k) acc)))))))
    (make-ctensor (ctensor-dtype hidden) hshape dh)))

(define (matmul-bwd-kernel ts attrs)
  (let* ((a (car ts)) (b (cadr ts)) (dy (caddr ts))
         (ashape (ctensor-shape a)) (bshape (ctensor-shape b))
         (M (car ashape)) (K (cadr ashape)) (N (cadr bshape))
         (da (make-vector (* M K) 0.0))
         (db (make-vector (* K N) 0.0)))
    (do ((i 0 (+ i 1))) ((= i M))
      (do ((j 0 (+ j 1))) ((= j N))
        (let ((g (ctensor-ref dy (+ (* i N) j))))
          (do ((p 0 (+ p 1))) ((= p K))
            (vector-set! da (+ (* i K) p)
                         (+ (vector-ref da (+ (* i K) p))
                            (* g (ctensor-ref b (+ (* p N) j)))))
            (vector-set! db (+ (* p N) j)
                         (+ (vector-ref db (+ (* p N) j))
                            (* (ctensor-ref a (+ (* i K) p)) g)))))))
    (list (make-ctensor (ctensor-dtype a) ashape da)
          (make-ctensor (ctensor-dtype b) bshape db))))

(define (softmax-bwd-kernel ts attrs)
  (let* ((y (car ts)) (dy (cadr ts))
         (shape (ctensor-shape y))
         (cols (last shape))
         (rows (quotient (ctensor-numel y) cols))
         (out (make-vector (ctensor-numel y))))
    (do ((r 0 (+ r 1))) ((= r rows))
      (let* ((off (* r cols))
             (dot (let sum-loop ((i 0) (acc 0.0))
                    (if (= i cols) acc
                        (sum-loop (+ i 1)
                                  (+ acc (* (ctensor-ref y (+ off i))
                                            (ctensor-ref dy (+ off i)))))))))
        (do ((i 0 (+ i 1))) ((= i cols))
          (vector-set! out (+ off i)
                       (* (ctensor-ref y (+ off i))
                          (- (ctensor-ref dy (+ off i)) dot))))))
    (make-ctensor (ctensor-dtype y) shape out)))

(define (cross-entropy-bwd-kernel ts attrs)
  (let* ((logits (car ts))
         (targets (cadr ts))
         (shape (ctensor-shape logits))
         (cols (last shape))
         (rows (quotient (ctensor-numel logits) cols))
         (dlogits (make-vector (ctensor-numel logits) 0.0))
         (valid 0))
    (do ((r 0 (+ r 1))) ((= r rows))
      (let ((t (inexact->exact (ctensor-ref targets r))))
        (unless (< t 0) (set! valid (+ valid 1)))))
    (let* ((den (if (> valid 0) valid 1))
           (total 0.0))
      (do ((r 0 (+ r 1))) ((= r rows))
        (let* ((off (* r cols))
               (t (inexact->exact (ctensor-ref targets r))))
          ;; ignore_index rows keep their zero gradient.
          (unless (< t 0)
            (let ((lse (row-logsumexp logits off cols)))
              (set! total (+ total (- lse (ctensor-ref logits (+ off t)))))
              (do ((i 0 (+ i 1))) ((= i cols))
                (vector-set! dlogits (+ off i)
                             (- (/ (exp (- (ctensor-ref logits (+ off i)) lse))
                                   den)
                                (if (= i t) (/ 1.0 den) 0.0))))))))
      (list (scalar->ctensor (/ total den) 'float32)
            (make-ctensor (ctensor-dtype logits) shape dlogits)))))

(define (rmsnorm-bwd-kernel ts attrs)
  (let* ((x (car ts)) (w (cadr ts)) (dy (caddr ts))
         (shape (ctensor-shape x))
         (dim (last shape))
         (rows (quotient (ctensor-numel x) dim))
         (eps (attr-ref attrs 'eps 1e-6))
         (dx (make-vector (ctensor-numel x) 0.0))
         (dw (make-vector dim 0.0)))
    (do ((r 0 (+ r 1))) ((= r rows))
      (let* ((off (* r dim))
             (ss (let sq ((i 0) (acc 0.0))
                   (if (= i dim) acc
                       (let ((v (ctensor-ref x (+ off i))))
                         (sq (+ i 1) (+ acc (* v v)))))))
             (inv (/ 1.0 (sqrt (+ (/ ss dim) eps))))
             (s (let dot ((i 0) (acc 0.0))
                  (if (= i dim) (/ acc dim)
                      (dot (+ i 1)
                           (+ acc (* (ctensor-ref w i)
                                     (ctensor-ref dy (+ off i))
                                     (ctensor-ref x (+ off i)) inv)))))))
        (do ((i 0 (+ i 1))) ((= i dim))
          (let ((xhat (* (ctensor-ref x (+ off i)) inv)))
            (vector-set! dx (+ off i)
                         (- (* inv (ctensor-ref w i) (ctensor-ref dy (+ off i)))
                            (* inv xhat s)))
            (vector-set! dw i (+ (vector-ref dw i)
                                 (* (ctensor-ref dy (+ off i)) xhat)))))))
    (list (make-ctensor (ctensor-dtype x) shape dx)
          (make-ctensor (ctensor-dtype w) (ctensor-shape w) dw))))

(define (rope-bwd-kernel ts attrs)
  (let* ((dy (car ts))
         (shape (ctensor-shape dy))
         (hd (attr-ref attrs 'head_dim #f))
         (dims (rope-rot-dims attrs hd))
         (base (attr-ref attrs 'theta_base 10000.0))
         (fs (attr-ref attrs 'freq_scale 1.0))
         (pos0 (attr-ref attrs 'pos0 0))
         (heads (quotient (last shape) hd))
         (rows (quotient (ctensor-numel dy) (* heads hd)))
         (half (quotient dims 2))
         (out (make-vector (ctensor-numel dy) 0.0)))
    (do ((i 0 (+ i 1))) ((= i (ctensor-numel dy)))
      (vector-set! out i (ctensor-ref dy i)))
    (let loop ((r 0))
      (unless (= r rows)
        (let ((angles (rope-angles (+ pos0 r) base fs dims)))
          (do ((h 0 (+ h 1))) ((= h heads))
            (let ((off (+ (* r heads hd) (* h hd))))
              (do ((i 0 (+ i 1))) ((= i half))
                (let* ((a (cos (list-ref angles i)))
                       (b (sin (list-ref angles i)))
                       (ga (ctensor-ref dy (+ off i)))
                       (gb (ctensor-ref dy (+ off i half))))
                  (vector-set! out (+ off i) (+ (* ga a) (* gb b)))
                  (vector-set! out (+ off i half) (- (* gb a) (* ga b))))))))
        (loop (+ r 1))))
    (make-ctensor (ctensor-dtype dy) shape out)))

(define (silu-mul-bwd-kernel ts attrs)
  (let* ((g (car ts)) (u (cadr ts)) (dz (caddr ts))
         (dg (make-vector (ctensor-numel g) 0.0))
         (du (make-vector (ctensor-numel g) 0.0)))
    (do ((i 0 (+ i 1))) ((= i (vector-length dg)))
      (let* ((v (ctensor-ref g i))
             (sig (/ 1.0 (+ 1 (exp (- v)))))
             (z (ctensor-ref dz i)))
        (vector-set! du i (* z v sig))
        (vector-set! dg i (* z (ctensor-ref u i) sig (+ 1 (* v (- 1 sig)))))))
    (list (make-ctensor (ctensor-dtype g) (ctensor-shape g) dg)
          (make-ctensor (ctensor-dtype u) (ctensor-shape u) du))))

(define (embedding-bwd-kernel ts attrs)
  (let* ((ids (car ts)) (dy (cadr ts))
         (vocab (attr-ref attrs 'vocab #f))
         (dim (last (ctensor-shape dy)))
         (dw (make-vector (* vocab dim) 0.0)))
    (do ((r 0 (+ r 1))) ((= r (ctensor-numel ids)))
      (let ((row (* (inexact->exact (ctensor-ref ids r)) dim)))
        (do ((i 0 (+ i 1))) ((= i dim))
          (vector-set! dw (+ row i)
                       (+ (vector-ref dw (+ row i)) (ctensor-ref dy (+ (* r dim) i)))))))
    (make-ctensor 'float32 (list vocab dim) dw)))

(define (adamw-kernel ts attrs)
  "One fused AdamW update: (new param, new m1, new m2). Same arithmetic as the
device kernel (core/src/training/device_graph_kernels.cu): the moments see the
raw gradient, the weight decay is decoupled and applied with the step, and the
step counter is a 1-based int32 tensor. Inputs are [param, grad, m1, m2, step]
plus an optional sixth one-element float32 lr tensor; that operand, when
present, replaces the `lr` attribute."
  (let* ((p (car ts)) (g (cadr ts)) (m1 (caddr ts)) (m2 (cadddr ts))
         (step (car (cddddr ts)))
         (lr (if (>= (length ts) 6)
                 (ctensor-item (list-ref ts 5))
                 (attr-ref attrs 'lr 1e-3)))
         (beta1 (attr-ref attrs 'beta1 0.9))
         (beta2 (attr-ref attrs 'beta2 0.999))
         (eps (attr-ref attrs 'eps 1e-8))
         (wd (attr-ref attrs 'weight_decay 0.01))
         (t (inexact->exact (ctensor-item step)))
         (bc1 (/ 1.0 (- 1.0 (expt beta1 t))))
         (bc2 (/ 1.0 (- 1.0 (expt beta2 t))))
         (n (ctensor-numel p))
         (p* (make-vector n)) (m1* (make-vector n)) (m2* (make-vector n)))
    (do ((i 0 (+ i 1))) ((= i n))
      (let* ((gi (ctensor-ref g i))
             (m (+ (* beta1 (ctensor-ref m1 i)) (* (- 1.0 beta1) gi)))
             (v (+ (* beta2 (ctensor-ref m2 i)) (* (- 1.0 beta2) gi gi))))
        (vector-set! m1* i m)
        (vector-set! m2* i v)
        (vector-set! p* i (- (ctensor-ref p i)
                             (* lr (+ (/ (* m bc1) (+ (sqrt (* v bc2)) eps))
                                      (* wd (ctensor-ref p i))))))))
    (list (make-ctensor (ctensor-dtype p) (ctensor-shape p) p*)
          (make-ctensor (ctensor-dtype m1) (ctensor-shape m1) m1*)
          (make-ctensor (ctensor-dtype m2) (ctensor-shape m2) m2*))))

(define (clip-grad-norm-kernel ts attrs)
  "Global-norm gradient clipping: one clipped tensor per input, in order. The
norm is accumulated in double over every element of every input; when it does
not exceed max_norm the inputs are returned unchanged (a pure no-op), otherwise
each is scaled by max_norm / (norm + 1e-6). Same arithmetic as the host
reference (core/src/training/clip_grad_norm.cpp) and the device kernel."
  (let* ((max-norm (attr-ref attrs 'max_norm 1.0))
         (sumsq
          (fold (lambda (t acc)
                  (let ((n (ctensor-numel t)))
                    (do ((i 0 (+ i 1)) (s acc (+ s (* (ctensor-ref t i)
                                                     (ctensor-ref t i)))))
                        ((= i n) s))))
                0.0 ts))
         (norm (sqrt sumsq)))
    (if (<= norm max-norm)
        ts
        (let ((scale (/ max-norm (+ norm 1e-6))))
          (map (lambda (t)
                 (let* ((n (ctensor-numel t))
                        (out (make-vector n)))
                   (do ((i 0 (+ i 1))) ((= i n))
                     (vector-set! out i (* (ctensor-ref t i) scale)))
                   (make-ctensor (ctensor-dtype t) (ctensor-shape t) out)))
               ts)))))

;;; --- gradients ----------------------------------------------------------------------
;;; A gradient rule is a pure function
;;;   (rule emit shape ins out g attrs dtype) -> list of input gradients (#f
;;;   = none). DTYPE names the dtype of a tensor-like gradient value (a symbolic
;;;   or concrete tensor), so a rule can build constants of the right dtype.
;;; INS / OUT are the forward input and output values, G the gradient of OUT.
;;; EMIT is (emit op args attrs) -> value: it creates the backward node (args
;;; may be Scheme numbers, lifted to constants). SHAPE gives a value's shape.
;;; Rules of elementwise ops return input gradients at the OUTPUT shape; the
;;; autodiff engine masks them (double where) and then reduces them to the
;;; input shape with sum-to-shape. Other rules return input-shaped gradients.

(define (ints . xs) `(ints ,@xs))

(define (sum-to-shape emit shape g target)
  "Reduce the gradient G to TARGET's shape.

G has the shape of a broadcast result. The leading axes and the axes where
TARGET has size 1 are summed, and the result is reshaped to TARGET; when the
shapes already agree, G is returned unchanged.

Args:
  emit: a procedure (emit op args attrs) that builds one graph node.
  shape: a procedure returning the shape of a value.
  g: the gradient value.
  target: the shape to reduce to.
Returns: the reduced gradient, at TARGET's shape.
PyTorch: none"
  (let* ((gs (shape g))
         (lead (- (length gs) (length target))))
    (if (equal? gs target)
        g
        (let ((axes (filter (lambda (i)
                              (or (< i lead)
                                  (and (= 1 (list-ref target (- i lead)))
                                       (not (= 1 (list-ref gs i))))))
                            (iota (length gs)))))
          (emit 'reshape
                (list (emit 'reduce_sum (list g)
                            `((axes ,(apply ints axes)) (keepdims (int 1)))))
                `((shape ,(apply ints target))))))))

(define (grad-add e shape ins out g attrs dtype) (list g g))
(define (grad-sub e shape ins out g attrs dtype) (list g (e 'sub (list 0 g) '())))
(define (grad-mul e shape ins out g attrs dtype)
  (list (e 'mul (list g (cadr ins)) '()) (e 'mul (list g (car ins)) '())))
(define (grad-div e shape ins out g attrs dtype)
  (let ((a (car ins)) (b (cadr ins)))
    (list (e 'div (list g b) '())
          (e 'sub (list 0 (e 'div (list (e 'mul (list g a) '())
                                        (e 'mul (list b b) '()))
                              '()))
                  '()))))
(define (grad-neg e shape ins out g attrs dtype) (list (e 'sub (list 0 g) '())))
(define (grad-relu e shape ins out g attrs dtype)
  (list (e 'where (list (e 'greater (list (car ins) 0) '()) g 0) '())))
(define (grad-where e shape ins out g attrs dtype)
  (let ((c (car ins)))
    (list #f (e 'where (list c g 0) '()) (e 'where (list c 0 g) '()))))
(define (grad-identity e shape ins out g attrs dtype) (list g))
(define (grad-matmul e shape ins out g attrs dtype)
  (let ((a (car ins)) (b (cadr ins)))
    (list (e 'matmul (list g (e 'permute (list b) '((dims (ints 1 0))))) '())
          (e 'matmul (list (e 'permute (list a) '((dims (ints 1 0)))) g) '()))))
(define (inverse-permutation dims)
  (map (lambda (i) (list-index (lambda (d) (= d i)) dims)) (iota (length dims))))
(define (grad-permute e shape ins out g attrs dtype)
  (list (e 'permute (list g) `((dims ,(apply ints (inverse-permutation
                                                     (attr-ref attrs 'dims #f))))))))
(define (swap-last2 x shape)
  (let ((r (length (shape x))))
    `((dims ,(apply ints (append (iota (- r 2)) (list (- r 1) (- r 2))))))))
(define (zeros-like-shape dtype shp)
  (make-ctensor dtype shp (make-list (shape-numel shp) 0)))

(define (grad-exp e shape ins out g attrs dtype) (list (e 'mul (list g out) '())))
(define (grad-log e shape ins out g attrs dtype) (list (e 'div (list g (car ins)) '())))
(define (grad-tanh e shape ins out g attrs dtype)
  (list (e 'mul (list g (e 'sub (list 1 (e 'mul (list out out) '())) '())) '())))
(define (grad-sqrt e shape ins out g attrs dtype)
  (list (e 'div (list g (e 'mul (list out 2) '())) '())))
(define (grad-gelu e shape ins out g attrs dtype)
  ;; d/dx 0.5x(1+t), t = tanh(c(x + a x^3)):  0.5(1+t) + 0.5x(1-t^2) c(1 + 3a x^2)
  (let* ((x (car ins)) (a 0.044715) (c (sqrt (/ 2 (acos -1))))
         (x2 (e 'mul (list x x) '()))
         (u (e 'mul (list (e 'add (list x (e 'mul (list (e 'mul (list x2 x) '()) a) '())) '())
                          c) '()))
         (t (e 'tanh (list u) '()))
         (left (e 'mul (list (e 'add (list t 1) '()) 0.5) '()))
         (right (e 'mul (list (e 'mul (list x (e 'sub (list 1 (e 'mul (list t t) '())) '())) '())
                              (e 'mul (list (e 'add (list (e 'mul (list x2 (* 3 a)) '()) 1) '())
                                            (* 0.5 c)) '()))
                   '())))
    (list (e 'mul (list g (e 'add (list left right) '())) '()))))
(define (kept-shape-of in-shape attrs)
  (let* ((rank (length in-shape))
         (axes (normalize-axes (attr-ref attrs 'axes '()) rank))
         (axes (if (null? axes) (iota rank) axes)))
    (values axes (map (lambda (d i) (if (memv i axes) 1 d)) in-shape (iota rank)))))
(define (grad-reduce-mean e shape ins out g attrs dtype)
  (let ((in-shape (shape (car ins))))
    (call-with-values (lambda () (kept-shape-of in-shape attrs))
      (lambda (axes kept)
        (let ((count (fold * 1 (map (lambda (i) (list-ref in-shape i)) axes))))
          (list (e 'mul (list (e 'expand (list (e 'reshape (list g) `((shape ,(apply ints kept)))))
                                 `((shape ,(apply ints in-shape))))
                              (/ 1.0 count))
                   '())))))))
(define (grad-reduce-max e shape ins out g attrs dtype)
  ;; the gradient goes to the positions equal to the max (ties each get it)
  (let ((x (car ins)) (in-shape (shape (car ins))))
    (call-with-values (lambda () (kept-shape-of in-shape attrs))
      (lambda (axes kept)
        (let ((spread (lambda (v) (e 'expand (list (e 'reshape (list v) `((shape ,(apply ints kept)))))
                                     `((shape ,(apply ints in-shape)))))))
          (list (e 'where (list (e 'equal (list x (spread out)) '()) (spread g) 0) '())))))))
(define (grad-index-select e shape ins out g attrs dtype)
  (let ((t (car ins)))
    (list (e 'index_add (list (zeros-like-shape (dtype g) (shape t)) (cadr ins) g) attrs)
          #f)))
(define (grad-index-add e shape ins out g attrs dtype)
  (list g #f (e 'index_select (list g (cadr ins)) attrs)))
(define (grad-gather e shape ins out g attrs dtype)
  (let ((t (car ins)))
    (list (e 'scatter_add (list (zeros-like-shape (dtype g) (shape t)) (cadr ins) g) attrs)
          #f)))
(define (grad-scatter-add e shape ins out g attrs dtype)
  (list g #f (e 'gather (list g (cadr ins)) attrs)))
(define (grad-concat e shape ins out g attrs dtype)
  (let ((axis (attr-ref attrs 'axis 0)))
    (let loop ((ins ins) (start 0) (acc '()))
      (if (null? ins)
          (reverse acc)
          (let ((len (list-ref (shape (car ins)) axis)))
            (loop (cdr ins) (+ start len)
                  (cons (e 'slice (list g) `((axis (int ,axis)) (start (int ,start))
                                             (end (int ,(+ start len)))))
                        acc)))))))
(define (grad-slice e shape ins out g attrs dtype)
  ;; pad the gradient with zeros back to the input's extent along the axis
  (let* ((x (car ins)) (in-shape (shape x)) (axis (attr-ref attrs 'axis 0))
         (start (attr-ref attrs 'start 0)) (end (attr-ref attrs 'end 0))
         (block (lambda (len) (zeros-like-shape (dtype g)
                                                (append (take in-shape axis) (list len)
                                                        (drop in-shape (+ axis 1))))))
         (parts (append (if (> start 0) (list (block start)) '())
                        (list g)
                        (let ((rest (- (list-ref in-shape axis) end)))
                          (if (> rest 0) (list (block rest)) '())))))
    (list (if (null? (cdr parts)) g (e 'concat parts `((axis (int ,axis))))))))
(define (grad-bmm e shape ins out g attrs dtype)
  (let ((a (car ins)) (b (cadr ins)))
    (list (e 'bmm (list g (e 'permute (list b) (swap-last2 b shape))) '())
          (e 'bmm (list (e 'permute (list a) (swap-last2 a shape)) g) '()))))
(define (grad-reshape e shape ins out g attrs dtype)
  (list (e 'reshape (list g) `((shape ,(apply ints (shape (car ins))))))))
(define (grad-expand e shape ins out g attrs dtype)
  (list (sum-to-shape e shape g (shape (car ins)))))
(define (grad-reduce-sum e shape ins out g attrs dtype)
  (let* ((in-shape (shape (car ins)))
         (rank (length in-shape))
         (axes (normalize-axes (attr-ref attrs 'axes '()) rank))
         (axes (if (null? axes) (iota rank) axes))
         (kept (map (lambda (d i) (if (memv i axes) 1 d)) in-shape (iota rank))))
    (list (e 'expand (list (e 'reshape (list g) `((shape ,(apply ints kept)))))
             `((shape ,(apply ints in-shape)))))))
(define (grad-sin e shape ins out g attrs dtype)
  (list (e 'mul (list g (e 'cos (list (car ins)) '())) '())))
(define (grad-cos e shape ins out g attrs dtype)
  (list (e 'mul (list g (e 'sub (list 0 (e 'sin (list (car ins)) '())) '())) '())))
(define (grad-silu e shape ins out g attrs dtype)
  ;; d/dx x*sigmoid(x) = sigmoid(x) * (1 + x*(1 - sigmoid(x))).
  (let* ((x (car ins))
         (s (e 'div (list 1 (e 'add (list 1 (e 'exp (list (e 'sub (list 0 x) '())) '())) '())) '()))
         (oms (e 'sub (list 1 s) '()))
         (ds (e 'mul (list s (e 'add (list 1 (e 'mul (list x oms) '())) '())) '())))
    (list (e 'mul (list g ds) '()))))
(define (grad-sigmoid e shape ins out g attrs dtype)
  ;; d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x)).
  (let ((oms (e 'sub (list 1 out) '())))
    (list (e 'mul (list g (e 'mul (list out oms) '())) '()))))
(define (grad-mish e shape ins out g attrs dtype)
  ;; d/dx x*tanh(softplus(x)) = t + x*(1 - t^2)*sigmoid(x),
  ;; t = tanh(softplus(x)); sigmoid is written from exp and div.
  (let* ((x (car ins))
         (ex (e 'exp (list x) '()))
         (enx (e 'exp (list (e 'sub (list 0 x) '())) '()))
         (sp (e 'log (list (e 'add (list ex 1) '())) '()))
         (t (e 'tanh (list sp) '()))
         (sig (e 'div (list 1 (e 'add (list 1 enx) '())) '()))
         (t2 (e 'mul (list t t) '()))
         (omt (e 'sub (list 1 t2) '()))
         (term (e 'mul (list (e 'mul (list x omt) '()) sig) '())))
    (list (e 'mul (list g (e 'add (list t term) '())) '()))))
(define (grad-pad e shape ins out g attrs dtype)
  ;; The adjoint of a constant pad is the interior slice of the upstream
  ;; gradient: the padded positions have no input behind them.
  (let* ((in-shape (shape (car ins)))
         (pads (attr-ref attrs 'pads '()))
         (rank (length in-shape)))
    (list (let loop ((axis 0) (g g))
            (if (= axis rank)
                g
                (let ((begin (list-ref pads axis))
                      (dim (list-ref in-shape axis)))
                  (loop (+ axis 1)
                        (if (and (= begin 0)
                                 (= 0 (list-ref pads (+ axis rank))))
                            g
                            (e 'slice (list g)
                               `((axis (int ,axis)) (start (int ,begin))
                                 (end (int ,(+ begin dim)))))))))))))
(define (grad-repeat-interleave e shape ins out g attrs dtype)
  ;; The output axis holds REPEATS ascending copies of each input position;
  ;; the adjoint splits it into (position, copy) axes and sums over the copy
  ;; axis in ascending order (a deterministic segment sum).
  (let* ((in-shape (shape (car ins)))
         (r (attr-ref attrs 'repeats 1))
         (axis (attr-ref attrs 'axis 0))
         (split (append (take in-shape axis)
                        (list (list-ref in-shape axis) r)
                        (drop in-shape (+ axis 1)))))
    (list (e 'reduce_sum
             (list (e 'reshape (list g) `((shape ,(apply ints split)))))
             `((axes ,(apply ints (list (+ axis 1)))) (keepdims (int 0)))))))

(define (grad-layer-norm-prim e shape ins out g attrs dtype)
  ;; y = (x - mu) * inv * w + b, over the axes from AXIS on, biased variance.
  ;; The three-term form is the standard layer-norm adjoint:
  ;;   dx = inv * (ghat - mean_n(ghat) - xhat * mean_n(ghat * xhat))
  ;; with ghat = g * w and mean_n over the normalised axes (keepdims).
  (let* ((x (car ins))
         (w (and (> (length ins) 1) (cadr ins)))
         (b (and (> (length ins) 2) (caddr ins)))
         (rank (length (shape x)))
         (axis (normalize-axis (attr-ref attrs 'axis -1) rank))
         (eps (attr-ref attrs 'epsilon 1e-5))
         (norm-axes (iota (- rank axis) axis))
         (lead-axes (iota axis))
         (mean-n (lambda (t)
                   (e 'reduce_mean (list t)
                      `((axes ,(apply ints norm-axes)) (keepdims (int 1))))))
         (sum-lead (lambda (t)
                     (if (null? lead-axes)
                         t
                         (e 'reduce_sum (list t)
                            `((axes ,(apply ints lead-axes))
                              (keepdims (int 0)))))))
         (mu (mean-n x))
         (xc (e 'sub (list x mu) '()))
         (var (mean-n (e 'mul (list xc xc) '())))
         (inv (e 'div (list 1 (e 'sqrt (list (e 'add (list var eps) '())) '()))
                   '()))
         (xhat (e 'mul (list xc inv) '()))
         (ghat (if w (e 'mul (list g w) '()) g))
         (g1 (e 'sub (list ghat (mean-n ghat)) '()))
         (g2 (e 'mul (list xhat
                           (mean-n (e 'mul (list ghat xhat) '())))
                 '()))
         (gx (e 'mul (list inv (e 'sub (list g1 g2) '())) '())))
    (append (list gx)
            (if w (list (sum-lead (e 'mul (list g xhat) '()))) '())
            (if b (list (sum-lead g)) '()))))
(define (grad-l2-normalize e shape ins out g attrs dtype)
  ;; y = x / max(||x||, eps) over AXIS. Above the clamp the adjoint removes
  ;; the radial component; at or below it the denominator is the constant eps.
  (let* ((x (car ins))
         (rank (length (shape x)))
         (axis (normalize-axis (attr-ref attrs 'axis -1) rank))
         (eps (attr-ref attrs 'epsilon 1e-12))
         (axes (list axis))
         (sum-keep (lambda (t)
                     (e 'reduce_sum (list t)
                        `((axes ,(apply ints axes)) (keepdims (int 1))))))
         (sq (sum-keep (e 'mul (list x x) '())))
         (norm (e 'sqrt (list sq) '()))
         (above (e 'greater (list norm eps) '()))
         (proj (sum-keep (e 'mul (list g out) '())))
         (radial (e 'div (list (e 'sub (list g (e 'mul (list out proj) '())) '())
                               norm)
                    '()))
         (clamped (e 'div (list g eps) '())))
    (list (e 'where (list above radial clamped) '()))))

(define (no-grad e shape ins out g attrs dtype) (map (lambda (x) #f) ins))

;; Gradient rules see forward values through SHAPE only. Zero blocks take their
;; dtype from the incoming gradient G, which has the output's dtype (and, for
;; the scatter/slice families, the input's).

;; Type rules of the fused training ops: the forward forms keep the shape of
;; their first tensor; the backward forms are declared per result by the caller
;; (apply-op-multi), so the single type here is only the primary result.
(define (first-input-type types attrs) (car types))
(define (scalar-f32-type types attrs) (cons 'float32 '()))
(define (embedding-bwd-type types attrs)
  (cons 'float32 (list (attr-ref attrs 'vocab 0) (last (cdr (cadr types))))))

;;; --- table ------------------------------------------------------------------------

;; name -> (arity type-rule kernel aten-name gradient-rule elementwise?)
;; ATen names are PyTorch Core ATen IR operators (design doc, op table).
(define %ops
  `((add       2 ,(binary-type 'add #f) ,(binary-kernel 'add + #f)
               "aten::add.Tensor" ,grad-add #t)
    (sub       2 ,(binary-type 'sub #f) ,(binary-kernel 'sub - #f)
               "aten::sub.Tensor" ,grad-sub #t)
    (mul       2 ,(binary-type 'mul #f) ,(binary-kernel 'mul * #f)
               "aten::mul.Tensor" ,grad-mul #t)
    (div       2 ,(binary-type 'div #f) ,(binary-kernel 'div / #f)
               "aten::div.Tensor" ,grad-div #t)
    (greater   2 ,(binary-type 'greater 'bool) ,(binary-kernel 'greater > 'bool)
               "aten::gt.Tensor" ,no-grad #f)
    (less      2 ,(binary-type 'less 'bool) ,(binary-kernel 'less < 'bool)
               "aten::lt.Tensor" ,no-grad #f)
    (equal     2 ,(compare-type 'equal)
               ,(typed-binary-kernel (compare-type 'equal) same-value?)
               "aten::eq.Tensor" ,no-grad #f)
    (and       2 ,(logical-type 'and)
               ,(typed-binary-kernel (logical-type 'and) (lambda (a b) (and a b)))
               "aten::logical_and" ,no-grad #f)
    (or        2 ,(logical-type 'or)
               ,(typed-binary-kernel (logical-type 'or) (lambda (a b) (or a b)))
               "aten::logical_or" ,no-grad #f)
    (not       1 ,(logical-type 'not) ,(typed-binary-kernel (logical-type 'not) not)
               "aten::logical_not" ,no-grad #f)
    (matmul    2 ,matmul-type ,matmul-kernel "aten::mm" ,grad-matmul #f)
    (permute   1 ,permute-type ,permute-kernel "aten::permute" ,grad-permute #f)
    (bmm       2 ,bmm-type ,bmm-kernel "aten::bmm" ,grad-bmm #f)
    (exp       1 ,(float-unary-type 'exp) ,(unary-kernel exp) "aten::exp" ,grad-exp #t)
    (log       1 ,(float-unary-type 'log) ,(unary-kernel log) "aten::log" ,grad-log #t)
    (tanh      1 ,(float-unary-type 'tanh) ,(unary-kernel tanh) "aten::tanh" ,grad-tanh #t)
    (sqrt      1 ,(float-unary-type 'sqrt) ,(unary-kernel sqrt) "aten::sqrt" ,grad-sqrt #t)
    (gelu      1 ,(float-unary-type 'gelu) ,(unary-kernel gelu-tanh) "aten::gelu"
               ,grad-gelu #t)
    (sin       1 ,(float-unary-type 'sin) ,(unary-kernel sin) "aten::sin"
               ,grad-sin #t)
    (cos       1 ,(float-unary-type 'cos) ,(unary-kernel cos) "aten::cos"
               ,grad-cos #t)
    (mish      1 ,(float-unary-type 'mish) ,(unary-kernel mish!) "aten::mish"
               ,grad-mish #t)
    (silu      1 ,(float-unary-type 'silu) ,(unary-kernel silu!) "aten::silu"
               ,grad-silu #t)
    (sigmoid   1 ,(float-unary-type 'sigmoid) ,(unary-kernel sigmoid!) "aten::sigmoid"
               ,grad-sigmoid #t)
    (conv1d    (2 3) ,conv1d-type ,conv1d-kernel "aten::conv1d" ,no-grad #f)
    (pad       1 ,pad-type ,pad-kernel "aten::constant_pad_nd" ,grad-pad #f)
    (repeat_interleave 1 ,repeat-interleave-type ,repeat-interleave-kernel
               "aten::repeat_interleave" ,grad-repeat-interleave #f)
    (layer_norm (1 2 3) ,layer-norm-prim-type ,layer-norm-prim-kernel
               "aten::layer_norm" ,grad-layer-norm-prim #f)
    (l2_normalize 1 ,l2-normalize-type ,l2-normalize-kernel
               "aten::linalg_vector_norm" ,grad-l2-normalize #f)
    (reduce_max 1 ,reduce-type ,(reduce-with -inf.0 max (lambda (x n) x)) "aten::amax"
               ,grad-reduce-max #f)
    (reduce_mean 1 ,reduce-type ,(reduce-with 0 + (lambda (x n) (/ x n))) "aten::mean.dim"
               ,grad-reduce-mean #f)
    (index_select 2 ,index-select-type ,index-select-kernel "aten::index_select"
               ,grad-index-select #f)
    (index_add 3 ,index-add-type ,index-add-kernel "aten::index_add" ,grad-index-add #f)
    (gather    2 ,gather-type ,gather-kernel "aten::gather" ,grad-gather #f)
    (scatter_add 3 ,scatter-add-type ,scatter-add-kernel "aten::scatter_add"
               ,grad-scatter-add #f)
    (concat    n ,concat-type ,concat-kernel "aten::cat" ,grad-concat #f)
    (slice     1 ,slice-type ,slice-kernel "aten::slice.Tensor" ,grad-slice #f)
    (reshape   1 ,reshape-type ,reshape-kernel "aten::view" ,grad-reshape #f)
    (expand    1 ,expand-type ,expand-kernel "aten::expand" ,grad-expand #f)
    (relu      1 ,(unary-type 'relu) ,(unary-kernel relu) "aten::relu" ,grad-relu #t)
    (neg       1 ,(unary-type 'neg) ,(unary-kernel -) "aten::neg" ,grad-neg #t)
    (reduce_sum 1 ,reduce-type ,reduce-kernel "aten::sum.dim_IntList"
               ,grad-reduce-sum #f)
    (where     3 ,where-type ,where-kernel "aten::where.self" ,grad-where #t)
    (print     1 ,(lambda (types attrs) (car types)) ,print-kernel
               #f ,grad-identity #t)
    ;; Fused training vocabulary. The forward forms are what `backward!`
    ;; recognizes; the *_bwd entries are the adjoints it emits. None of them
    ;; has a Core ATen counterpart, and none is differentiated by the `grad`
    ;; walk (backward! supplies their adjoints).
    (softmax          1 ,first-input-type ,softmax-kernel #f #f #f)
    (rms_norm         2 ,first-input-type ,rms-norm-kernel #f #f #f)
    (rope             1 ,first-input-type ,rope-kernel #f #f #f)
    (silu_mul         2 ,first-input-type ,silu-mul-kernel #f #f #f)
    (cross_entropy    2 ,scalar-f32-type ,cross-entropy-kernel #f #f #f)
    (lm_head_loss     3 ,scalar-f32-type ,lm-head-loss-kernel #f #f #f)
    (lm_head_loss_bwd 4 ,first-input-type ,lm-head-loss-bwd-kernel #f #f #f)
    (matmul_bwd       3 ,first-input-type ,matmul-bwd-kernel #f #f #f)
    (softmax_bwd      2 ,first-input-type ,softmax-bwd-kernel #f #f #f)
    (cross_entropy_bwd 2 ,scalar-f32-type ,cross-entropy-bwd-kernel #f #f #f)
    (rmsnorm_bwd      3 ,first-input-type ,rmsnorm-bwd-kernel #f #f #f)
    (rope_bwd         1 ,first-input-type ,rope-bwd-kernel #f #f #f)
    (silu_mul_bwd     3 ,first-input-type ,silu-mul-bwd-kernel #f #f #f)
    (embedding_bwd    2 ,embedding-bwd-type ,embedding-bwd-kernel #f #f #f)
    (conv1d_bwd       3 ,conv1d-bwd-type ,conv1d-bwd-kernel #f #f #f)
    (l2norm_bwd       2 ,l2norm-bwd-type ,l2norm-bwd-kernel #f #f #f)
    (gdn_recurrence   7 ,gdn-recurrence-type ,gdn-recurrence-kernel #f #f #f)
    (gdn_recurrence_bwd 8 ,gdn-recurrence-bwd-type ,gdn-recurrence-bwd-kernel #f #f #f)
    ;; adamw takes [param, grad, m1, m2, step] and, in the lr-tensor form, a
    ;; sixth one-element float32 input; both arities are recorded.
    (adamw           (5 6) ,first-input-type ,adamw-kernel #f #f #f)
    (clip_grad_norm   n ,first-input-type ,clip-grad-norm-kernel #f #f #f)))

;; Ops whose kernel has an effect: always recorded while tracing and never
;; removed by DCE.
(define %effectful-ops '(print))
(define (op-effectful? op)
  "Whether OP's kernel has an effect.

An effectful operator is always recorded while tracing and is never removed
as dead computation.

Args:
  op: a known operator name.
Returns: #t for print, #f otherwise.
Example:
  (use-modules (sonicboom trace ops))
  (op-effectful? 'print)
  => #t
PyTorch: none"
  (and (memq op %effectful-ops) #t))

(define (entry op)
  (or (assq-ref %ops op) (error "unsupported op" op)))

(define (op-known? op)
  "Whether OP names an operator of the table.

Args:
  op: an operator name.
Returns: #t or #f.
Example:
  (use-modules (sonicboom trace ops))
  (op-known? 'add)
  => #t
PyTorch: none"
  (and (assq op %ops) #t))
(define (op-arity op)
  "The number of inputs OP takes.

The value is an exact integer, the symbol n for any number, or a list of the
accepted counts.

Args:
  op: a known operator name.
Returns: the arity.
Example:
  (use-modules (sonicboom trace ops))
  (op-arity 'add)
  => 2
PyTorch: none"
  (car (entry op)))

(define (check-arity op n)
  (let ((want (op-arity op)))
    (unless (cond ((eq? 'n want) #t)
                  ((list? want) (and (memv n want) #t))
                  (else (= n want)))
      (error "op: wrong number of inputs" op n))))

(define (op-type op types attrs)
  "The output type of OP for the input types TYPES.

Each input type is a pair (dtype . shape). OP's type rule computes the output
type and checks the inputs.

Args:
  op: a known operator name.
  types: the list of input types.
  attrs: the attribute list of the node.
Returns: the output type, (dtype . shape).
Example:
  (use-modules (sonicboom trace ops))
  (op-type 'add (list (cons 'float32 '(2)) (cons 'float32 '(2))) '())
  => (float32 2)
PyTorch: none"
  (check-arity op (length types))
  ((cadr (entry op)) types attrs))

(define (op-kernel op tensors attrs)
  "Run OP's reference kernel on concrete inputs.

TENSORS are ctensors in the order of OP's inputs. Eager mode and the
reference interpreter use the kernel; tracing uses op-type instead.

Args:
  op: a known operator name.
  tensors: the input ctensors.
  attrs: the attribute list of the node.
Returns: the output ctensor.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace ops))
  (ctensor->list (op-kernel 'add
                            (list (list->ctensor '(1.0 2.0))
                                  (list->ctensor '(3.0 4.0)))
                            '()))
  => (4.0 6.0)
PyTorch: none"
  (check-arity op (length tensors))
  ((caddr (entry op)) tensors attrs))

(define (op-aten-name op)
  "The PyTorch ATen name recorded for OP.

The table stores the corresponding Core ATen operator name, or #f when the
operator has none.

Args:
  op: a known operator name.
Returns: a string such as \"aten::add.Tensor\", or #f.
Example:
  (use-modules (sonicboom trace ops))
  (op-aten-name 'add)
  => \"aten::add.Tensor\"
PyTorch: none"
  (and (op-known? op) (list-ref (entry op) 3)))
(define (op-gradient op)
  "The gradient rule recorded for OP.

A rule computes the input gradients of one node; #f means the generic
backward walk does not differentiate the operator.

Args:
  op: a known operator name.
Returns: a procedure, or #f.
Example:
  (use-modules (sonicboom trace ops))
  (procedure? (op-gradient 'add))
  => #t
PyTorch: none"
  (and (op-known? op) (list-ref (entry op) 4)))
(define (op-elementwise? op)
  "Whether OP's gradient is an elementwise rule.

An elementwise rule returns input gradients at the output shape, which the
backward walk reduces to the input shapes; any other rule returns
input-shaped gradients directly.

Args:
  op: a known operator name.
Returns: #t or #f.
Example:
  (use-modules (sonicboom trace ops))
  (op-elementwise? 'add)
  => #t
PyTorch: none"
  (and (op-known? op) (list-ref (entry op) 5)))
