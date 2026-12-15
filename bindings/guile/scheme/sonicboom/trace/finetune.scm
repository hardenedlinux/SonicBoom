;;; SonicBoom — tracing prototype: fine-tuning helpers
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Micro-batch gradient accumulation and the masked language-model head, both
;;; meant to be called inside a traced training step. Accumulation keeps one
;;; accumulator tensor per trainable parameter: a micro-batch's traced step
;;; computes its gradients, scales them by the count of its labelled tokens and
;;; adds them into the accumulators. The optimizer step then divides the
;;; accumulators by the macro-batch's labelled-token count, clips the result and
;;; applies AdamW, so a macro-batch split into any number of micro-batches
;;; produces the token-weighted gradient of the whole batch. Everything is a
;;; graph input (token counts included), so neither the accumulation graph nor
;;; the optimizer step is retraced when the batch size or the token count
;;; changes.

(define-module (sonicboom trace finetune)
  #:use-module (srfi srfi-1)
  #:use-module (sonicboom trace tensor)
  #:use-module (sonicboom trace symbolic)
  #:use-module (sonicboom trace fused)
  #:use-module (sonicboom trace ops)
  #:export (valid-token-count
            make-accumulators
            gradient-accumulate!
            masked-lm-head-loss
            masked-lm-head-loss-emb
            apply-accumulated-grads!))

(define (valid-token-count labels)
  "The number of labelled rows in LABELS.

A label of -100 is the ignore_index convention: that row contributes no loss
and no gradient, so it is not counted.
Args:
  labels: an int tensor of token ids, possibly with -100 entries.
Returns: the count of non-negative entries as an exact integer.
Example:
  (use-modules (sonicboom trace finetune))
  (valid-token-count (make-ctensor 'int32 '(4) '(1 -100 2 -100)))
  => 2
PyTorch: none
Note: counts on the host; the value is normally then used to build the
accumulation scale or the inverse token count."
  (unless (ctensor? labels)
    (error "valid-token-count: labels must be a ctensor" labels))
  (count (lambda (t) (>= t 0)) (ctensor->list labels)))

(define (make-accumulators params)
  "Fresh zero accumulators for PARAMS.

There is one float32 tensor per parameter, with the same shape and dtype, so a
micro-batch's gradient can be added into it element by element.
Args:
  params: a list of ctensors.
Returns: a list of zero tensors, in the same order.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace finetune))
  (map ctensor->list
       (make-accumulators (list (list->ctensor '(1.0 2.0)))))
  => ((0.0 0.0))
PyTorch: none
Note: the accumulators are plain ctensors; the caller wraps each one in a leaf
so a traced step can update it."
  (map (lambda (p)
         (make-ctensor (ctensor-dtype p) (ctensor-shape p)
                       (make-list (ctensor-numel p) 0)))
       params))

(define* (gradient-accumulate! params accums #:key (scale 1))
  "Add each parameter's gradient into its accumulator, scaled.

Call this after `backward!` inside a traced step. Each accumulator becomes
ACC + SCALE * grad(P). The scale is what makes accumulation token-weighted: a
micro-batch with n labelled tokens scales its mean-token gradient by n, so the
sum over micro-batches is the summed gradient over all the batch's tokens.
Parameters that did not receive a gradient (frozen weights) are skipped.

Args:
  params: the traced parameter tensors, leaves or symbolic values.
  accums: the accumulator tensors, in the same order, normally leaves.
  scale: keyword; a number or a rank-0 tensor (default 1).
Returns: ACCUMS.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace finetune))
  (let* ((p (make-leaf (list->ctensor '(1.0 2.0))))
         (a (make-leaf (list->ctensor '(0.0 0.0)))))
    (set-leaf-grad! p (list->ctensor '(0.5 0.25)))
    (gradient-accumulate! (list p) (list a) #:scale 2)
    (ctensor->list (leaf-value a)))
  => (1.0 0.5)
PyTorch: torch.autograd.backward
Note: PyTorch sums raw gradients into .grad; the token weighting is applied
here so that micro-batches of different lengths average correctly."
  (unless (= (length params) (length accums))
    (error "gradient-accumulate!: params and accums differ in length"
           (length params) (length accums)))
  (for-each
   (lambda (p a)
     (let ((g (leaf-grad p)))
       (when g
         (set-leaf-value! a
                          (add (leaf-value a) (mul g scale))))))
   params accums)
  accums)

(define (masked-lm-head-loss hidden wout row-ids row-labels)
  "The masked cross-entropy of a language-model head over gathered rows.

HIDDEN is [rows, hidden]; ROW-IDS selects the rows that carry a label and
ROW-LABELS is their token ids, with -100 for padding rows that the caller's
fixed row cap forced. Selecting the labelled rows before the vocabulary
projection shrinks the projection from [rows, vocab] to the cap's [cap, vocab].

Args:
  hidden: the final hidden states, [rows, hidden].
  wout: the vocabulary projection, [hidden, vocab].
  row-ids: an int tensor of row indices to gather, at most `rows` long.
  row-labels: the token ids of those rows, with -100 where padded.
Returns: the rank-0 mean cross-entropy over the labelled rows.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace finetune))
  (ctensor-item
   (masked-lm-head-loss (list->ctensor '((1.0 0.0) (0.0 1.0)))
                        (list->ctensor '((1.0 0.0) (0.0 1.0)))
                        (make-ctensor 'int32 '(2) '(0 1))
                        (make-ctensor 'int32 '(2) '(0 -100))))
  => 0.3132616877555847
PyTorch: torch.nn.functional.cross_entropy
Note: the gather's adjoint scatters the row gradients back into HIDDEN, so the
truncated projection still yields the full hidden-state gradient."
  (let* ((sel (index-select hidden 0 row-ids))
         (logits (matmul sel wout)))
    (fused-cross-entropy logits row-labels)))

(define (ce-chunk-t)
  "The row-chunk size of the chunked LM-head loss: SONICBOOM_CE_CHUNK_T,
default 64. A chunk bounds the temporary logits table to [chunk, vocab]."
  (let* ((raw (getenv "SONICBOOM_CE_CHUNK_T"))
         (n (and raw (string->number raw))))
    (if (and (exact-integer? n) (> n 0)) n 64)))

(define (masked-lm-head-loss-emb hidden emb row-ids row-labels)
  "The masked LM-head loss projecting directly against the embedding table.

EMB is [vocab, hidden] (the tied embedding table), not its transpose, so the
caller never materializes an [hidden, vocab] copy. Fused into chunked
`lm_head_loss' and its `lm_head_loss_bwd' adjoint, the projection is computed
CHUNK_T rows at a time and the full [rows, vocab] logits table is never held.

Args:
  hidden: the final hidden states, [rows, hidden].
  emb: the vocabulary projection table, [vocab, hidden].
  row-ids: an int tensor of row indices to gather.
  row-labels: the token ids of those rows, with -100 where padded.
Returns: the rank-0 mean cross-entropy over the labelled rows.
PyTorch: torch.nn.functional.cross_entropy"
  (let* ((sel (index-select hidden 0 row-ids))
         (loss (apply-op 'lm_head_loss (list sel emb row-labels)
                         `((chunk_t (int ,(ce-chunk-t)))))))
    loss))

(define* (apply-accumulated-grads! params accums m1s v1s step inv
                                   #:key (lr 1e-3) (beta1 0.9) (beta2 0.999)
                                   (eps 1e-8) (weight-decay 0.01)
                                   (max-norm 1.0))
  "Apply accumulated gradients as one AdamW update, then zero the accumulators.

Each accumulator's value times INV (the reciprocal of the number of labelled
tokens in the whole macro-batch) is the macro-batch's mean gradient. The
scaled gradients are clipped together by their global norm, applied with
`adamw-step`, the step counter is incremented and the accumulators are reset to
zero for the next macro-batch.

Args:
  params: the trainable parameter leaves.
  accums: their accumulators, same order.
  m1s: the first moments.
  v1s: the second moments.
  step: the rank-0 int32 step counter (1-based).
  inv: a rank-0 float32 tensor holding 1 / labelled-token count.
  lr: keyword; the learning rate, a number or a rank-0 tensor (default 1e-3).
  beta1: keyword; the first moment decay (default 0.9).
  beta2: keyword; the second moment decay (default 0.999).
  eps: keyword; added under the root (default 1e-8).
  weight-decay: keyword; decoupled weight decay (default 0.01).
  max-norm: keyword; the global gradient-norm limit (default 1.0).
Returns: the list of clipped gradients, one per parameter.
Example:
  (use-modules (sonicboom trace tensor) (sonicboom trace finetune))
  (let* ((p (make-leaf (list->ctensor '(1.0 2.0))))
         (a (make-leaf (list->ctensor '(0.5 0.5))))
         (z (make-leaf (list->ctensor '(0.0 0.0))))
         (t (make-leaf (make-ctensor 'int32 '() '(1))))
         (inv (make-leaf (make-ctensor 'float32 '() '(1.0)))))
    (map ctensor->list
         (apply-accumulated-grads! (list p) (list a) (list z) (list z) t inv
                                   #:lr 0.1 #:weight-decay 0.0)))
  => ((0.5 0.5))
PyTorch: torch.nn.utils.clip_grad_norm_
Note: the step counter is an input, so the graph is compiled once; the call
increments it in place like the parameter and moment leaves."
  (let* ((scaled (map (lambda (a) (mul (leaf-value a) inv)) accums))
         (clipped (fused-clip-grad-norm scaled #:max-norm max-norm)))
    (for-each
     (lambda (p g m1 m2)
       (adamw-step! p g m1 m2 step
                    #:lr lr #:beta1 beta1 #:beta2 beta2
                    #:eps eps #:weight-decay weight-decay))
     params clipped m1s v1s)
    (set-leaf-value! step
                     (add (leaf-value step)
                          (make-ctensor 'int32 '() '(1))))
    (for-each (lambda (a)
                (set-leaf-value! a (sub (leaf-value a) (leaf-value a))))
              accums)
    clipped))
