;;; SonicBoom — tracing prototype: tape reverse pass with fused adjoint ops
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; `backward!` is the training counterpart of `grad` in (sonicboom trace
;;; autodiff). Called on a symbolic loss inside a traced function, it walks the
;;; nodes recorded so far backwards from the loss and appends the adjoint nodes
;;; to the same recording, so the graph handed to the lowering holds the forward
;;; and the backward pass together.
;;;
;;; The difference from `grad` is where the adjoints come from: the fused
;;; training ops (matmul, softmax, cross-entropy, RMSNorm, RoPE, SwiGLU,
;;; embedding) emit their Boom IR backward operators
;;;
;;;   matmul_bwd, softmax_bwd, cross_entropy_bwd, rmsnorm_bwd,
;;;   rope_bwd, silu_mul_bwd, embedding_bwd
;;;
;;; instead of being decomposed into primitive ops. Every other op reuses its
;;; rule from the op table, so the walk covers the same elementwise, reduction,
;;; shape and indexing vocabulary as `grad`.
;;;
;;; Results land in the `.grad` field of the caller's leaf tensors (parameters):
;;; a leaf passed as an argument is a leaf in the trace too, `backward!` stores
;;; the symbolic adjoint there, the tracer makes it a segment output, and after
;;; replay writes the concrete gradient back into the caller's leaf. `zero-grad!`
;;; clears the slot. Because the training graph is replayed, parameters should
;;; be leaves passed as arguments, not free variables computed inside the body.

(define-module (sonicboom trace backward)
  #:use-module (srfi srfi-1)
  #:use-module (sonicboom trace compat)
  #:use-module (sonicboom trace tensor)
  #:use-module (sonicboom trace symbolic)
  #:use-module (sonicboom trace ops)
  #:use-module (sonicboom trace graph)
  #:use-module (sonicboom trace tracer)
  #:export (backward! backward-seeded! zero-grad! leaf-grads))

(define (sym-of ctx name)
  (let ((t (table-ref (trace-context-types ctx) name)))
    (unless t (error "backward!: untyped value" name))
    (make-sym name (car t) (cdr t))))

(define (emit op args attrs) (apply-op op args attrs))

(define (sym-type s) (cons (sym-dtype s) (sym-shape s)))

(define (zeros-like s)
  (make-ctensor (sym-dtype s) (sym-shape s)
                (make-list (shape-numel (sym-shape s)) 0)))

(define (scalar-mask? m) (= 1 (shape-numel (sym-shape (car m)))))

(define (apply-masks g masks)
  (fold (lambda (m acc)
          (if (cdr m)
              (emit 'where (list (car m) acc 0) '())
              (emit 'where (list (car m) 0 acc) '())))
        g masks))

;;; --- adjoints ----------------------------------------------------------------------
;;
;;; (adjoint op emit multi shape ins out g attrs needs?) -> list of input
;;; gradients (#f for inputs that carry none), in the forward op's input order.
;;; MULTI records a node with several results and returns their symbolic
;;; values; its result types are declared here because the op table describes
;;; single-result ops only. NEEDS? says whether a named value continues
;;; backwards, so an adjoint can skip a result no one consumes: a fused
;;; backward writes every result it declares, and the device graph allocates
;;; each one, so a frozen operand's gradient would cost its full size.

(define (adjoint op emit multi shape ins out g attrs needs?)
  (define (generic)
    (let ((rule (op-gradient op)))
      (unless rule (error "backward!: no adjoint rule for op" op))
      (rule emit shape ins out g attrs dtype-of)))
  (case op
    ((matmul)
     (let* ((a (car ins)) (b (cadr ins))
            (da? (needs? (sym-name a)))
            (db? (needs? (sym-name b))))
       (cond
        ((and da? db?)
         (multi 'matmul_bwd (list a b g) '()
                (list (sym-type a) (sym-type b))))
        ;; One operand is frozen: its gradient would only fill a buffer no one
        ;; reads, so compute the other half as a plain product.
        (da? (list (emit 'matmul
                         (list g (emit 'permute (list b) '((dims (ints 1 0)))))
                         '())
                   #f))
        (db? (list #f (emit 'matmul
                             (list (emit 'permute (list a) '((dims (ints 1 0)))) g)
                             '())))
        (else (list #f #f)))))
    ((softmax)
     ;; The backward needs the forward softmax output, not the logits.
     (list (emit 'softmax_bwd (list out g) attrs)))
    ((lm_head_loss)
     ;; Inputs are (hidden emb targets); emb is frozen, so its gradient is
     ;; skipped and only the hidden-state adjoint is emitted.
     (let ((hidden (car ins)) (emb (cadr ins)) (targets (caddr ins)))
       (if (needs? (sym-name hidden))
           (list (emit 'lm_head_loss_bwd (list hidden emb targets g) attrs) #f #f)
           (list #f #f #f))))
    ((cross_entropy)
     ;; Results are [loss, dlogits]; only dlogits continues backwards.
     (let ((ds (multi 'cross_entropy_bwd (list (car ins) (cadr ins)) attrs
                      (list (cons 'float32 '()) (sym-type (car ins))))))
       (list (emit 'mul (list (cadr ds) g) '()) #f)))
    ((rms_norm)
     (multi 'rmsnorm_bwd (list (car ins) (cadr ins) g) attrs
            (list (sym-type (car ins)) (sym-type (cadr ins)))))
    ((rope)
     ;; pos0/head_dim/theta_base/freq_scale/rot_dims ride on the forward node.
     (list (emit 'rope_bwd (list g) attrs)))
    ((silu_mul)
     (multi 'silu_mul_bwd (list (car ins) (cadr ins) g) attrs
            (list (sym-type (car ins)) (sym-type (cadr ins)))))
    ((conv1d)
     ;; Inputs are (x weight [bias]); weight and bias are frozen parameters.
     (let ((x (car ins)))
       (append (list (if (needs? (sym-name x))
                         (emit 'conv1d_bwd (list x (cadr ins) g) attrs)
                         #f))
               (map (lambda (_) #f) (cdr ins)))))
    ((l2_normalize)
     (let ((x (car ins)))
       (if (needs? (sym-name x))
           (list (emit 'l2norm_bwd (list x g) attrs))
           (list #f))))
    ((gdn_recurrence)
     ;; Inputs are (qn kn v beta_raw a_raw a_log dt_bias); a_log and dt_bias
     ;; are frozen parameters. The fused adjoint returns gradients for the
     ;; first five operands.
     (let ((qn (car ins)) (kn (cadr ins)) (v (caddr ins))
           (br (list-ref ins 3)) (ar (list-ref ins 4))
           (al (list-ref ins 5)) (db (list-ref ins 6)))
       (if (or (needs? (sym-name qn)) (needs? (sym-name kn))
               (needs? (sym-name v)) (needs? (sym-name br))
               (needs? (sym-name ar)))
           (let ((ds (multi 'gdn_recurrence_bwd
                            (list qn kn v br ar al db g) attrs
                            (list (sym-type qn) (sym-type kn) (sym-type v)
                                  (sym-type br) (sym-type ar)))))
             (append ds (list #f #f)))
           (list #f #f #f #f #f #f #f))))
    ((index_select)
     ;; A row gather is an embedding: the table's gradient is embedding_bwd's
     ;; result (the ids carry no gradient). A frozen table has none, and the
     ;; scatter would only build a vocab-sized buffer no one reads.
     (if (= 0 (attr-ref attrs 'axis 0))
         (let ((table (car ins)))
           (if (needs? (sym-name table))
               (let ((ids (cadr ins))
                     (vocab (car (sym-shape table))))
                 (list (emit 'embedding_bwd (list ids g)
                             `((vocab (int ,vocab))))
                       #f))
               (list #f #f)))
         (generic)))
    (else (generic))))

;;; --- public API ----------------------------------------------------------------------

(define (resolve-stops stops)
  "Validate the STOP boundary list and unwrap any leaves into their symbols."
  (map (lambda (s)
         (let ((s (if (leaf? s) (leaf-value s) s)))
           (unless (sym? s)
             (error "backward!: a stop boundary must be a symbolic tensor" s))
           s))
       stops))

(define* (backward! loss #:key stops)
  "Reverse-mode differentiation of LOSS on the tape being traced.

Walks the nodes recorded so far backwards from LOSS and appends the adjoint
nodes to the same recording, so the graph holds the forward and the backward
pass together. Each leaf's gradient is stored in its .grad slot.

STOPS, when given, is a list of symbolic tensors at which the walk stops:
their accumulated gradients are returned and the nodes that produced them are
not differentiated. A leaf this walk does not reach keeps the gradient it
already carries, so several stopped walks in one trace can differentiate
disjoint parts of the model (activation checkpointing). Without STOPS every
unreached leaf gets zeros.

Args:
  loss: a rank-0 symbolic tensor.
  stops: keyword; a list of symbolic boundary tensors (default none).
Returns: the list of gradients, in the order the leaves were bound; with
STOPS, the gradient of each stop boundary, in STOPS order.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace symbolic)
               (sonicboom trace macro) (sonicboom trace backward))
  (define-traced (f x) (let ((loss (sum (mul x x)))) (backward! loss) loss))
  (let ((leaf (make-leaf (list->ctensor '(1.0 2.0)))))
    (f leaf)
    (ctensor->list (leaf-grad leaf)))
  => (2.0 4.0)
PyTorch: torch.autograd.backward
Note: Gradients are recorded into the traced graph and land in each leaf's
grad slot when it is replayed."
  (let* ((rec (current-tracer))
         (loss (and rec (unwrap-leaf loss)))
         (stops (if stops (resolve-stops stops) '())))
    (unless rec
      (error "backward!: needs tracing (call it inside a traced function)"))
    (unless (sym? loss)
      (error "backward!: loss must be a symbolic tensor"))
    (unless (= 1 (shape-numel (sym-shape loss)))
      (error "backward!: loss must have one element" (sym-shape loss)))
    (let ((seed (as-value rec
                          (make-ctensor (sym-dtype loss) (sym-shape loss) '(1))
                          #f)))
      (call-with-values (lambda () (%backward-walk! rec loss seed #f stops))
        (lambda (leaf-grads stop-grads)
          (if (null? stops) leaf-grads stop-grads))))))

(define* (backward-seeded! output seed #:key stops)
  "Vector-Jacobian product of OUTPUT against SEED on the tape being traced.

Like `backward!`, but the adjoint of OUTPUT is SEED (a tensor of OUTPUT's
shape) instead of a scalar loss's unit gradient. The reverse walk accumulates
SEED's contribution through OUTPUT's recorded nodes into each leaf's .grad
slot. This is the primitive activation checkpointing needs: a recomputed
block can be differentiated against the upstream gradient it produced in the
forward pass, with no scalar reduction to broadcast back.

STOPS behaves as in `backward!`: each listed boundary tensor ends the walk and
its gradient is returned, and leaves this walk does not reach keep their
existing gradient. A checkpointed step seeds the walk at a recomputed block's
output, lets it stop at the block's input, and uses the returned input
gradient as the next block's seed.

The SEED leaf itself receives no gradient (it is the direction, not a
parameter).

Args:
  output: a symbolic tensor recorded in this trace.
  seed: a symbolic tensor of OUTPUT's shape.
  stops: keyword; a list of symbolic boundary tensors (default none).
Returns: the list of leaf gradients, in the order the leaves were bound; with
STOPS, the gradient of each stop boundary, in STOPS order.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace symbolic)
               (sonicboom trace macro) (sonicboom trace backward))
  (define-traced (f x dy) (let ((y (mul x x)))
                            (backward-seeded! y dy) y))
  (let ((x (make-leaf (list->ctensor '(1.0 2.0))))
        (dy (make-leaf (list->ctensor '(1.0 1.0)))))
    (f x dy)
    (ctensor->list (leaf-grad x)))
  => (2.0 4.0)
PyTorch: torch.autograd.grad
Note: The walk covers the nodes recorded before this call, so a recomputed
forward must precede it in the same traced function."
  (let* ((rec (current-tracer))
         (output (and rec (unwrap-leaf output)))
         (seed (and rec (unwrap-leaf seed)))
         (stops (if stops (resolve-stops stops) '())))
    (unless rec
      (error "backward-seeded!: needs tracing (call it inside a traced function)"))
    (unless (sym? output)
      (error "backward-seeded!: output must be a symbolic tensor"))
    (unless (sym? seed)
      (error "backward-seeded!: seed must be a symbolic tensor"))
    (unless (equal? (sym-shape output) (sym-shape seed))
      (error "backward-seeded!: seed shape does not match the output"
             (sym-shape output) (sym-shape seed)))
    (call-with-values
        (lambda ()
          (%backward-walk! rec output seed (sym-name seed) stops))
      (lambda (leaf-grads stop-grads)
        (if (null? stops) leaf-grads stop-grads)))))

(define (%backward-walk! rec loss seed seed-name stops)
  "Walk REC's recorded nodes backwards from LOSS seeded with SEED (a symbolic
tensor of LOSS's shape), accumulating leaf gradients. SEED-NAME, when given,
is the leaf whose gradient is left untouched. STOPS, a list of symbolic
tensors, are boundaries: their producers are not differentiated, and a leaf
the walk does not reach keeps its existing gradient (without STOPS every
unreached leaf is set to zeros). Returns two values: the leaf gradients in
binding order, and each stop boundary's accumulated gradient."
  (let* ((ctx (recorder-context rec))
         (nodes (reverse (recorder-nodes rec)))
         (leaves (trace-context-leaves ctx))
         (stop-names (map sym-name stops)))
    (let* ((leaf-names (filter-map (lambda (p)
                                     (let ((v (leaf-value (cdr p))))
                                       (and (sym? v) (sym-name v))))
                                   leaves))
           ;; forward reachability from the leaves: nothing else needs an adjoint
           (fwd (let ((h (make-table)))
                  (for-each (lambda (n) (table-set! h n #t)) leaf-names)
                  (for-each (lambda (g)
                              (when (any (lambda (i) (table-ref h i #f))
                                         (gnode-inputs g))
                                (for-each (lambda (o) (table-set! h o #t))
                                          (gnode-output-names g))))
                            nodes)
                  h))
           (grads (make-table)))
      (define (needs-grad? name) (table-ref fwd name #f))
      (define (accumulate! name g masks)
        (let ((old (table-ref grads name #f)))
          (table-set! grads name
                      (if old
                          (cons (emit 'add (list (car old) g) '())
                                (filter (lambda (m) (member m (cdr old))) masks))
                          (cons g masks)))))
      (when (needs-grad? (sym-name loss))
        (accumulate! (sym-name loss) seed '()))
      ;; reverse walk
      (for-each
       (lambda (g)
         (let* ((out-name (car (gnode-output-names g)))
                (entry (table-ref grads out-name #f)))
           ;; A boundary value ends the walk: its producers are not adjoints.
           (when (and entry (not (member out-name stop-names)))
             (let* ((ins (map (lambda (n) (sym-of ctx n)) (gnode-inputs g)))
                    (out (sym-of ctx out-name))
                    (elementwise? (op-elementwise? (gnode-op g)))
                    (masks (if elementwise?
                               (cdr entry)
                               (filter scalar-mask? (cdr entry))))
                    (multi (lambda (op args attrs out-types)
                             (apply-op-multi op args attrs out-types)))
                    (locals (adjoint (gnode-op g) emit multi shape-of ins out
                                     (car entry) (gnode-attrs g) needs-grad?)))
               (for-each
                (lambda (in local i)
                  (when (and local (needs-grad? (sym-name in)))
                    (let* ((masked (apply-masks local masks))
                           (reduced (if elementwise?
                                        (sum-to-shape emit shape-of masked
                                                      (sym-shape in))
                                        masked))
                           (own (if (and (eq? (gnode-op g) 'where) (> i 0))
                                    (list (cons (car ins) (= i 1)))
                                    '()))
                           (carry (if (and elementwise?
                                           (equal? (sym-shape in) (sym-shape out)))
                                      (append masks own)
                                      (filter scalar-mask? (append masks own)))))
                      (accumulate! (sym-name in) reduced carry))))
                ins locals (iota (length ins)))))))
       (reverse nodes))
      ;; write the gradients into the leaves. With STOPS the walk covers only
      ;; part of the model, so a leaf it did not reach keeps its gradient;
      ;; several stopped walks can then fill disjoint leaves in one trace.
      (values
       (map (lambda (p)
              (let* ((v (leaf-value (cdr p)))
                     (name (and (sym? v) (sym-name v)))
                     (entry (and name (table-ref grads name #f)))
                     (seed? (and seed-name name (equal? seed-name name))))
                (cond
                 (seed? (leaf-grad (cdr p)))
                 (entry
                  (let* ((old (leaf-grad (cdr p)))
                         (g (if (sym? old)
                                (emit 'add (list old (car entry)) '())
                                (car entry))))
                    (set-leaf-grad! (cdr p) g)
                    g))
                 ((null? stops)
                  (let ((g (as-value rec (zeros-like v) #f)))
                    (set-leaf-grad! (cdr p) g)
                    g))
                 (else (leaf-grad (cdr p))))))
            leaves)
       ;; The gradient of each boundary, with any mask its consumers left
       ;; attached applied — its producing node is not processed to do it.
       (map (lambda (s)
              (let ((entry (table-ref grads (sym-name s) #f)))
                (and entry (apply-masks (car entry) (cdr entry)))))
            stops)))))

(define* (zero-grad! leaves)
  "Clear the .grad slot of a leaf or of every leaf in a list.

Args:
  leaves: a leaf or a list of leaves.
Returns: LEAVES.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace backward))
  (let ((leaf (make-leaf (list->ctensor '(1.0)))))
    (set-leaf-grad! leaf (list->ctensor '(5.0)))
    (zero-grad! leaf)
    (leaf-grad leaf))
  => #f
PyTorch: torch.optim.Optimizer.zero_grad
Note: Clears the gradient of every leaf it is given; PyTorch's method clears
the parameters of one optimizer and by default sets them to None."
  (for-each (lambda (l) (set-leaf-grad! l #f))
            (if (leaf? leaves) (list leaves) leaves))
  leaves)

(define* (leaf-grads leaves)
  "The current .grad of a leaf or of every leaf in a list.

Args:
  leaves: a leaf or a list of leaves.
Returns: the gradient tensor of one leaf, or a list of gradients in LEAVES
order.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace backward))
  (let ((leaf (make-leaf (list->ctensor '(1.0)))))
    (set-leaf-grad! leaf (list->ctensor '(5.0)))
    (ctensor->list (leaf-grads leaf)))
  => (5.0)
PyTorch: none
Note: a leaf without a gradient returns #f."
  (if (leaf? leaves)
      (leaf-grad leaves)
      (map leaf-grad leaves)))
