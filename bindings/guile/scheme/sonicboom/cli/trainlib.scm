;;; SonicBoom command line — LoRA machinery shared by train/export/eval.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The Qwen2/Llama transformer block with LoRA on the seven projections
;;; (q, k, v, o, gate, up, down), the deterministic adapter initialisation,
;;; per-block activation checkpointing, the assistant-only loss, AdamW over the
;;; accumulated gradients, checkpoint contents, and the merged/adapter writers.
;;; Base weights stay frozen; the embedding and the tied output head are never
;;; adapted.

(define-module (sonicboom cli trainlib)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-9)
  #:use-module (srfi srfi-13)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 binary-ports)
  #:use-module (ice-9 iconv)
  #:use-module (ice-9 format)
  #:use-module (ice-9 regex)
  #:use-module (ice-9 optargs)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli gguf)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom ffi)
  #:use-module (system foreign)
  #:use-module (sonicboom trace tensor)
  #:use-module (sonicboom trace symbolic)
  #:use-module (sonicboom trace tracer)
  #:use-module (sonicboom trace fused)
  #:use-module (sonicboom trace backward)
  #:use-module (sonicboom trace finetune)
  #:use-module (sonicboom trace layers)
  #:use-module (sonicboom trace device)
  #:use-module (sonicboom checkpoint)
  #:export (per-layer-base per-layer-adapter projection-weight-offsets
            projection-weight-indices base-tail-index layer-base-offset
            layer-adapter-offset adapter-count
            adapter-specs make-adapters make-moments make-step step-ref
            fresh-leaves zero-tensor make-causal make-block
            make-masked-forward make-checkpointed-micro-step
            make-planned-micro-step
            make-monolithic-micro-step make-optimizer-step
            make-validation-step sample-ctensors
            checkpoint-entries load-checkpoint! read-checkpoint-shapes
            merged-base-tensors check-merged-logits merge-one
            save-safetensors! write-merged! write-adapter!
            adapter-export-entries max-abs-diff f32->bf16 parse-dtype))

;; The number of base tensors one transformer layer uses.
;; A layer is two norms, the q/k/v biases and the seven projection weights.
(define per-layer-base 12)

;; The number of adapter leaves one transformer layer uses.
;; A layer has an A/B pair for each of the seven projections.
(define per-layer-adapter 14)

;; Offsets of the seven projection weights within a layer's 12 base entries.
;; The order matches the adapter's: q, k, v, o, gate, up, down.
(define projection-weight-offsets '(1 3 5 7 9 10 11))

(define (projection-weight-indices c i)
  "Return the base-entry indices of layer I's LoRA projection weights.

A projection weight is any tensor whose name contains \"proj\" and ends in
\".weight\"; the order is the layer's base-tensor order. For the Qwen2/Llama
layer this is q, k, v, o, gate, up, down; for a Qwen3.5 linear-attention layer
it is qkv, z, b, a, out, gate, up, down, and for the full-attention layer
q, k, v, o, gate, up, down.
Args:
  c: a model configuration.
  i: the zero-based layer index.
Returns: a list of base-entry indices.
PyTorch: none"
  (let loop ((names (layer-base-names c i)) (k 0) (acc '()))
    (if (null? names)
        (reverse acc)
        (loop (cdr names) (+ k 1)
              (if (and (string-contains (car names) "proj")
                       (string-suffix? ".weight" (car names)))
                  (cons k acc)
                  acc)))))

(define (layer-base-offset c i)
  "Return the base-list index of layer I's first tensor.

Entry 0 is the token embedding, so layer 0 starts at 1 and each earlier
layer contributes its base-name count.
Args:
  c: a model configuration.
  i: the zero-based layer index.
Returns: an exact integer.
PyTorch: none"
  (let loop ((j 0) (off 1))
    (if (= j i)
        off
        (loop (+ j 1) (+ off (length (layer-base-names c j)))))))

(define (layer-adapter-offset c i)
  "Return the adapter-list index of layer I's first factor.

Each earlier layer contributes two factors per adapted projection.
Args:
  c: a model configuration.
  i: the zero-based layer index.
Returns: an exact integer.
PyTorch: none"
  (let loop ((j 0) (off 0))
    (if (= j i)
        off
        (loop (+ j 1)
              (+ off (* 2 (length (projection-weight-indices c j))))))))

(define (adapter-count c)
  "Return the total number of adapter factors of configuration C.
Args:
  c: a model configuration.
Returns: an exact integer.
PyTorch: none"
  (+ (layer-adapter-offset c (mcfg-layers c)) 0))

(define (base-tail-index c)
  "Return the base-list index of the final norm tensor.
Args:
  c: a model configuration.
Returns: an exact integer.
PyTorch: none"
  (- (length (base-names c)) 1))

(define (make-layout c)
  "Return the per-layer base/adapter offsets and projection indices.

Returns five values: a vector of layer base offsets, a vector of layer adapter
offsets, a vector of per-layer projection-index lists, the base-list index of
the final norm, and the total adapter-factor count.
Args:
  c: a model configuration.
Returns: five values (see above).
PyTorch: none"
  (let* ((n (mcfg-layers c))
         (pinds (map (lambda (i) (projection-weight-indices c i)) (iota n)))
         (boffs (make-vector n))
         (aoffs (make-vector n)))
    (let loop ((i 0) (bo 1) (ao 0))
      (if (= i n)
          (values boffs aoffs (list->vector pinds) bo ao)
          (begin
            (vector-set! boffs i bo)
            (vector-set! aoffs i ao)
            (loop (+ i 1)
                  (+ bo (length (layer-base-names c i)))
                  (+ ao (* 2 (length (list-ref pinds i))))))))))

(define (adapter-specs c r)
  "Return the adapter shapes as (rows cols) pairs, two per projection per layer.

The projection list and output widths come from the safetensors header, so the
same rule covers the Qwen2/Llama projections and the Qwen3.5 linear-attention
and full-attention projections.
Args:
  c: a model configuration.
  r: the LoRA rank.
Returns: a list of (rows cols) shapes in layer order.
PyTorch: none"
  (let ((header (mcfg-header c)))
    (append-map
     (lambda (i)
       (append-map
        (lambda (k)
          (let* ((name (list-ref (layer-base-names c i) k))
                 (shape (or (tensor-shape header name)
                            (die "adapter: no tensor ~a in the header" name)))
                 (out (car shape)) (in (cadr shape)))
            (list (list in r) (list r out))))
        (projection-weight-indices c i)))
     (iota (mcfg-layers c)))))

;;; --- deterministic initialisation -------------------------------------------

(define (make-lcg seed)
  (lambda ()
    (set! seed (modulo (+ (* seed 1103515245) 12345) 2147483648))
    (- (* 2.0 (/ seed 2147483648.0)) 1.0)))

(define (rand-tensor rnd shape scale)
  (make-ctensor 'float32 shape
                (map (lambda (_) (* scale (rnd)))
                     (iota (shape-numel shape)))))

(define (zero-tensor shape)
  "Return a zero-filled float32 ctensor of SHAPE.

Args:
  shape: a list of dimensions.
Returns: a float32 ctensor.
PyTorch: torch.zeros"
  (make-ctensor 'float32 shape (make-list (shape-numel shape) 0)))

(define (make-adapters c r)
  "Return a deterministically initialised adapter list.

A is random and small, B is zero, so the adapter is the identity at step 0.

Args:
  c: a model configuration.
  r: the LoRA rank.
Returns: a list of float32 ctensors in adapter-specs order.
PyTorch: none"
  (let ((rnd (make-lcg 777)) (specs (adapter-specs c r)))
    (let loop ((specs specs) (k 0) (acc '()))
      (if (null? specs)
          (reverse acc)
          (let* ((shape (car specs))
                 ;; Even entries are the down factors A (random), odd entries
                 ;; the up factors B (zero), so the adapter starts at identity.
                 (t (if (even? k)
                        (rand-tensor rnd shape 0.01)
                        (zero-tensor shape))))
            (loop (cdr specs) (+ k 1) (cons t acc)))))))

(define (make-moments ts)
  "Return zero moments with the same shapes as TS.

Args:
  ts: a list of float32 ctensors.
Returns: a list of zero-filled float32 ctensors.
PyTorch: none"
  (map (lambda (t) (zero-tensor (ctensor-shape t))) ts))

(define (make-step)
  "Return the step counter leaf, initialised to 1.

Returns: an int32 scalar ctensor leaf.
PyTorch: none"
  (make-ctensor 'int32 '() '(1)))

(define (step-ref leaf)
  "Return the integer value held by the step LEAF.

Args:
  leaf: the step counter leaf.
Returns: an exact integer.
PyTorch: none"
  (inexact->exact (ctensor-item (leaf-value leaf))))

(define (fresh-leaves ts)
  "Return leaf copies of the ctensors TS with their data copied.

Args:
  ts: a list of float32 ctensors.
Returns: a list of leaves ready for set-leaf-value!.
PyTorch: none"
  (map (lambda (t)
         (make-leaf (bytevector->ctensor 'float32 (ctensor-shape t)
                                         (bytevector-copy (ctensor-data t)))))
       ts))

;;; --- model pieces -----------------------------------------------------------

(define (make-causal t)
  "Return the additive causal attention mask for a sequence of length T.

Zero keeps a position and -1e9 masks a future one.

Args:
  t: the sequence length.
Returns: a (t t) float32 ctensor.
PyTorch: none"
  (make-ctensor 'float32 (list t t)
                (append-map (lambda (i)
                              (map (lambda (j) (if (<= j i) 0.0 -1e9)) (iota t)))
                            (iota t))))

(define (make-qwen2-block c t)
  "Return the LoRA-adapted Qwen2/Llama transformer block for T positions.

Args:
  c: a model configuration.
  t: the number of token positions in the sequence.
Returns: a procedure (base ad scale causal i x) returning the block output.
PyTorch: none"
  (define hd (mcfg-hd c))
  (define (rms x w) (fused-rms-norm x w #:eps (mcfg-eps c)))
  (define (heads n x) (permute (reshape x (list t n hd)) (list 1 0 2)))
  (define (merge x) (reshape (permute x (list 1 0 2)) (list t (mcfg-q-width c))))
  (lambda (base ad scale causal i x)
    (let* ((o (+ 1 (* per-layer-base i)))
           (n1 (list-ref base o))
           (wq (list-ref base (+ o 1))) (bq (list-ref base (+ o 2)))
           (wk (list-ref base (+ o 3))) (bk (list-ref base (+ o 4)))
           (wv (list-ref base (+ o 5))) (bv (list-ref base (+ o 6)))
           (wo (list-ref base (+ o 7)))
           (n2 (list-ref base (+ o 8)))
           (wg (list-ref base (+ o 9)))
           (wu (list-ref base (+ o 10)))
           (wd (list-ref base (+ o 11)))
           (d (* per-layer-adapter i))
           (qa (list-ref ad (+ d 0))) (qb (list-ref ad (+ d 1)))
           (ka (list-ref ad (+ d 2))) (kb (list-ref ad (+ d 3)))
           (va (list-ref ad (+ d 4))) (vb (list-ref ad (+ d 5)))
           (oa (list-ref ad (+ d 6))) (ob (list-ref ad (+ d 7)))
           (ga (list-ref ad (+ d 8))) (gb (list-ref ad (+ d 9)))
           (ua (list-ref ad (+ d 10))) (ub (list-ref ad (+ d 11)))
           (da (list-ref ad (+ d 12))) (db (list-ref ad (+ d 13)))
           (h (rms x n1))
           (q (heads (mcfg-qh c) (fused-rope (add (lora-linear h wq qa qb scale) bq)
                                             #:head-dim hd
                                             #:theta-base (mcfg-theta c))))
           (k (heads (mcfg-kvh c) (fused-rope (add (lora-linear h wk ka kb scale) bk)
                                              #:head-dim hd
                                              #:theta-base (mcfg-theta c))))
           (v (heads (mcfg-kvh c) (add (lora-linear h wv va vb scale) bv)))
           (g (quotient (mcfg-qh c) (mcfg-kvh c)))
           (kr (repeat-interleave k g 0))
           (vr (repeat-interleave v g 0))
           (scores (mul (bmm q (transpose kr)) (/ 1.0 (sqrt hd))))
           (attn (merge (bmm (fused-softmax (add scores causal)) vr)))
           (x1 (add x (lora-linear attn wo oa ob scale)))
           (m (rms x1 n2))
           (act (fused-silu-mul (lora-linear m wg ga gb scale)
                                (lora-linear m wu ua ub scale)))
           (x2 (add x1 (lora-linear act wd da db scale))))
      x2)))

(define (make-qwen35-block c t)
  "Return the LoRA-adapted Qwen3.5 block for T positions.

The layer type comes from the model configuration: a linear-attention layer
runs the causal depthwise convolution, gated delta-rule recurrence and gated
head norm; a full-attention layer runs the gated query projection, per-head
q/k norm, partial RoPE and causal softmax.
Args:
  c: a model configuration.
  t: the number of token positions in the sequence.
Returns: a procedure (base ad scale causal i x) returning the block output.
PyTorch: none"
  (call-with-values
      (lambda () (make-layout c))
    (lambda (boffs aoffs pinds tail total-adapters)
      (define hd (mcfg-hd c))
      (define eps (mcfg-eps c))
      (define theta (mcfg-theta c))
      (define rot (mcfg-rot-dims c))
      (define qh (mcfg-qh c))
      (define kvh (mcfg-kvh c))
      (define q-width (* qh hd))
      (define kv-width (* kvh hd))
      (define group (quotient qh kvh))
      (define lkh (mcfg-linear-key-heads c))
      (define lvh (mcfg-linear-value-heads c))
      (define lkd (mcfg-linear-key-dim c))
      (define lvd (mcfg-linear-value-dim c))
      (define ck (mcfg-linear-conv-kernel c))
      (define key-dim (* lkh lkd))
      (define val-dim (* lvh lvd))
      (define qkv-dim (+ (* 2 key-dim) val-dim))
      (define attn-gate? (mcfg-attn-gate? c))
      (define (one-plus w) (add w 1.0))
      (define (mlp x1 n2 wg wu wd ga gb ua ub da db scale)
        (let* ((m (fused-rms-norm x1 (one-plus n2) #:eps eps))
               (act (fused-silu-mul (lora-linear m wg ga gb scale)
                                    (lora-linear m wu ua ub scale))))
          (add x1 (lora-linear act wd da db scale))))
      (lambda (base ad scale causal i x)
        (let* ((lt (vector-ref (mcfg-layer-types c) i))
               (o (vector-ref boffs i))
               (p (vector-ref pinds i))
               (d (vector-ref aoffs i))
               (n1 (list-ref base o))
               (h (fused-rms-norm x (one-plus n1) #:eps eps)))
          (define (fa j) (list-ref ad (+ d (* 2 j))))
          (define (fb j) (list-ref ad (+ d (* 2 j) 1)))
          (case lt
            ((linear)
             (let* ((wqkv (list-ref base (+ o (list-ref p 0))))
                    (wz (list-ref base (+ o (list-ref p 1))))
                    (wb (list-ref base (+ o (list-ref p 2))))
                    (wa (list-ref base (+ o (list-ref p 3))))
                    (wconv (list-ref base (+ o 5)))
                    (alog (list-ref base (+ o 6)))
                    (dtb (list-ref base (+ o 7)))
                    (gn (list-ref base (+ o 8)))
                    (wout (list-ref base (+ o (list-ref p 4))))
                    (n2 (list-ref base (+ o 10)))
                    (wg (list-ref base (+ o (list-ref p 5))))
                    (wu (list-ref base (+ o (list-ref p 6))))
                    (wd (list-ref base (+ o (list-ref p 7))))
                    (qkv-raw (lora-linear h wqkv (fa 0) (fb 0) scale))
                    (z (lora-linear h wz (fa 1) (fb 1) scale))
                    (br (lora-linear h wb (fa 2) (fb 2) scale))
                    (ar (lora-linear h wa (fa 3) (fb 3) scale))
                    (xconv (reshape (transpose qkv-raw)
                                    (list 1 qkv-dim t)))
                    (conv-y (conv1d xconv wconv
                                    #:padding (- ck 1)
                                    #:groups qkv-dim))
                    (sliced (slice conv-y 2 0 t))
                    (mixed (silu (transpose (reshape sliced
                                                     (list qkv-dim t)))))
                    (qraw (slice mixed 1 0 key-dim))
                    (kraw (slice mixed 1 key-dim (* 2 key-dim)))
                    (vraw (slice mixed 1 (* 2 key-dim) qkv-dim))
                    (qn (reshape (l2-normalize (reshape qraw
                                                        (list t lkh lkd))
                                               #:axis -1 #:epsilon 1e-6)
                                 (list t key-dim)))
                    (kn (reshape (l2-normalize (reshape kraw
                                                        (list t lkh lkd))
                                               #:axis -1 #:epsilon 1e-6)
                                 (list t key-dim)))
                    (gdn (gdn-recurrence qn kn vraw br ar alog dtb
                                         #:key-heads lkh
                                         #:value-heads lvh
                                         #:key-dim lkd
                                         #:value-dim lvd))
                    (attn-n (fused-rms-norm (reshape gdn (list t lvh lvd))
                                            gn #:eps eps))
                    (gated (mul (reshape attn-n (list t val-dim))
                                (silu z)))
                    (mix (lora-linear gated wout (fa 4) (fb 4) scale))
                    (x1 (add x mix)))
               (mlp x1 n2 wg wu wd
                    (fa 5) (fb 5) (fa 6) (fb 6) (fa 7) (fb 7)
                    scale)))
            ((full)
             (let* ((wq (list-ref base (+ o (list-ref p 0))))
                    (wk (list-ref base (+ o (list-ref p 1))))
                    (wv (list-ref base (+ o (list-ref p 2))))
                    (wqn (list-ref base (+ o 4)))
                    (wkn (list-ref base (+ o 5)))
                    (wo (list-ref base (+ o (list-ref p 3))))
                    (n2 (list-ref base (+ o 7)))
                    (wg (list-ref base (+ o (list-ref p 4))))
                    (wu (list-ref base (+ o (list-ref p 5))))
                    (wd (list-ref base (+ o (list-ref p 6))))
                    (qg (lora-linear h wq (fa 0) (fb 0) scale))
                    (qg4 (reshape qg (list t qh 2 hd)))
                    (qflat (if attn-gate?
                               (reshape (slice qg4 2 0 1) (list t q-width))
                               (reshape qg (list t q-width))))
                    (gateflat (and attn-gate?
                                   (reshape (slice qg4 2 1 2)
                                            (list t q-width))))
                    (q-normed (fused-rms-norm (reshape qflat (list t qh hd))
                                              (one-plus wqn)
                                              #:eps eps))
                    (qrot (fused-rope (reshape q-normed (list t q-width))
                                      #:head-dim hd
                                      #:theta-base theta
                                      #:rot-dims rot))
                    (q (permute (reshape qrot (list t qh hd))
                                (list 1 0 2)))
                    (kflat (lora-linear h wk (fa 1) (fb 1) scale))
                    (k-normed (fused-rms-norm (reshape kflat (list t kvh hd))
                                              (one-plus wkn)
                                              #:eps eps))
                    (krot (fused-rope (reshape k-normed (list t kv-width))
                                      #:head-dim hd
                                      #:theta-base theta
                                      #:rot-dims rot))
                    (k (permute (reshape krot (list t kvh hd))
                                (list 1 0 2)))
                    (v (permute (reshape (lora-linear h wv
                                                       (fa 2) (fb 2) scale)
                                         (list t kvh hd))
                                (list 1 0 2)))
                    (kr (repeat-interleave k group 0))
                    (vr (repeat-interleave v group 0))
                    (scores (mul (bmm q (transpose kr))
                                 (/ 1.0 (sqrt hd))))
                    (attn-o (bmm (fused-softmax (add scores causal)) vr))
                    (o-flat (reshape (permute attn-o (list 1 0 2))
                                     (list t q-width)))
                    (o-gated (if attn-gate?
                                 (mul o-flat (sigmoid gateflat))
                                 o-flat))
                    (mix (lora-linear o-gated wo (fa 3) (fb 3) scale))
                    (x1 (add x mix)))
               (mlp x1 n2 wg wu wd
                    (fa 4) (fb 4) (fa 5) (fb 5) (fa 6) (fb 6)
                    scale)))
            (else (die "unknown layer type ~a" lt))))))))

(define (make-block c t)
  "Return the LoRA-adapted transformer block for T token positions.

Dispatches on the model architecture: the Qwen2/Llama block or the Qwen3.5
hybrid linear/full-attention block.
Args:
  c: a model configuration.
  t: the number of token positions in the sequence.
Returns: a procedure (base ad scale causal i x) returning the block output.
PyTorch: none"
  (if (eq? (mcfg-kind c) 'qwen3_5)
      (make-qwen35-block c t)
      (make-qwen2-block c t)))

(define (final-rms-norm c x w)
  "Apply the model's final RMS norm to X with frozen weight W.

Qwen3.5 stores its norms as deltas from one and applies (1 + w).
Args:
  c: a model configuration.
  x: the hidden states.
  w: the final norm weight.
Returns: the normalised hidden states.
PyTorch: none"
  (if (eq? (mcfg-kind c) 'qwen3_5)
      (fused-rms-norm x (add w 1.0) #:eps (mcfg-eps c))
      (fused-rms-norm x w #:eps (mcfg-eps c))))

(define (make-masked-forward c t)
  "Return the forward pass that ends in the assistant-only masked loss.

Args:
  c: a model configuration.
  t: the number of token positions in the sequence.
Returns: a procedure (base ad scale causal x-ids row-ids row-labels)
  returning the masked cross-entropy loss.
PyTorch: none"
  (let ((block (make-block c t)))
    (lambda (base ad scale causal x-ids row-ids row-labels)
      (let* ((emb (list-ref base 0))
             (tail (list-ref base (base-tail-index c)))
             (x0 (index-select emb 0 x-ids)))
        (let loop ((i 0) (x x0))
          (if (= i (mcfg-layers c))
              (masked-lm-head-loss-emb (final-rms-norm c x tail)
                                       emb row-ids row-labels)
              (loop (+ i 1) (block base ad scale causal i x))))))))

(define (make-checkpointed-micro-step c t)
  "Return one micro-batch step with per-block activation checkpointing.

The forward keeps only the block boundaries; the backward recomputes each
block, accumulates the gradient scaled by WEIGHT, and returns the loss.

Args:
  c: a model configuration.
  t: the number of token positions in the sequence.
Returns: a procedure (base ad acc scale causal x-ids row-ids row-labels weight).
PyTorch: none"
  (let ((block (make-block c t)))
    (lambda (base ad acc scale causal x-ids row-ids row-labels weight)
      (let* ((n (mcfg-layers c))
             (emb (list-ref base 0))
             (tail (list-ref base (base-tail-index c)))
             (h0 (index-select emb 0 x-ids))
             (hs (let loop ((i 0) (x h0) (out (list h0)))
                   (if (= i n)
                       (reverse out)
                       (let ((nx (block base ad scale causal i x)))
                         (loop (+ i 1) nx (cons nx out))))))
             (h-last (list-ref hs n))
             (loss (masked-lm-head-loss-emb
                    (final-rms-norm c h-last tail)
                    emb row-ids row-labels))
             (dh (car (backward! loss #:stops (list h-last)))))
        (let loop ((i (- n 1)) (dh dh))
          (when (>= i 0)
            (let ((h (list-ref hs i)))
              (loop (- i 1)
                    (car (backward-seeded! (block base ad scale causal i h) dh
                                           #:stops (list h)))))))
        (gradient-accumulate! ad acc #:scale weight)
        loss))))

(define (make-planned-micro-step c t keep)
  "Return one micro-batch step keeping the blocks KEEP selects.

KEEP is a vector of booleans: block i keeps its forward activation when
(vector-ref KEEP i) is true, and is recomputed in the backward otherwise.
A kept block seeds its backward from the forward boundary tensor still live
in the trace, so its intermediates are not recomputed; a recomputed block
runs its forward again immediately before the seeded backward. Either way
the per-block arithmetic and the walk order are the same, so the gradient
matches `make-checkpointed-micro-step' bit for bit.

Args:
  c: a model configuration.
  t: the number of token positions in the sequence.
  keep: a vector of booleans, one per block.
Returns: a procedure (base ad acc scale causal x-ids row-ids row-labels weight).
PyTorch: none"
  (let ((block (make-block c t)))
    (lambda (base ad acc scale causal x-ids row-ids row-labels weight)
      (let* ((n (mcfg-layers c))
             (emb (list-ref base 0))
             (tail (list-ref base (base-tail-index c)))
             (h0 (index-select emb 0 x-ids))
             (hs (let loop ((i 0) (x h0) (out (list h0)))
                   (if (= i n)
                       (reverse out)
                       (let ((nx (block base ad scale causal i x)))
                         (loop (+ i 1) nx (cons nx out))))))
             (h-last (list-ref hs n))
             (loss (masked-lm-head-loss-emb
                    (final-rms-norm c h-last tail)
                    emb row-ids row-labels))
             (dh (car (backward! loss #:stops (list h-last)))))
        (let loop ((i (- n 1)) (dh dh))
          (when (>= i 0)
            (let ((h (list-ref hs i)))
              (loop (- i 1)
                    (car (backward-seeded!
                          (if (vector-ref keep i)
                              (list-ref hs (+ i 1))
                              (block base ad scale causal i h))
                          dh #:stops (list h)))))))
        (gradient-accumulate! ad acc #:scale weight)
        loss))))

(define (make-monolithic-micro-step c t)
  "Return one micro-batch step with a single traced forward and backward.

Args:
  c: a model configuration.
  t: the number of token positions in the sequence.
Returns: a procedure (base ad acc scale causal x-ids row-ids row-labels weight).
PyTorch: none"
  (let ((forward (make-masked-forward c t)))
    (lambda (base ad acc scale causal x-ids row-ids row-labels weight)
      (let ((loss (forward base ad scale causal x-ids row-ids row-labels)))
        (backward! loss)
        (gradient-accumulate! ad acc #:scale weight)
        loss))))

(define* (make-optimizer-step #:key (beta1 0.9) (beta2 0.999) (eps 1e-8)
                              (weight-decay 0.01) (max-norm 1.0))
  "Return the AdamW update over a whole macro-batch.

The step leaf increments inside the graph and the accumulators return to zero.

Args:
  #:beta1: the first-moment decay, default 0.9.
  #:beta2: the second-moment decay, default 0.999.
  #:eps: the denominator epsilon, default 1e-8.
  #:weight-decay: the decoupled decay, default 0.01.
  #:max-norm: the gradient clipping norm, default 1.0.
Returns: a procedure (ad acc ms vs s inv lr) returning the updated adapters.
PyTorch: torch.optim.AdamW"
  (lambda (ad acc ms vs s inv lr)
    (car (apply-accumulated-grads! ad acc ms vs s inv
                                   #:lr lr
                                   #:beta1 beta1 #:beta2 beta2
                                   #:eps eps
                                   #:weight-decay weight-decay
                                   #:max-norm max-norm))))

(define (make-validation-step c t)
  "Return the forward-only pass used to measure the validation loss.

Args:
  c: a model configuration.
  t: the number of token positions in the sequence.
Returns: a procedure (base ad scale causal x-ids row-ids row-labels)
  returning the masked cross-entropy loss.
PyTorch: torch.nn.functional.cross_entropy"
  (let ((forward (make-masked-forward c t)))
    (lambda (base ad scale causal x-ids row-ids row-labels)
      (forward base ad scale causal x-ids row-ids row-labels))))

;;; --- sample views -----------------------------------------------------------

(define (sample-ctensors t row-cap s)
  "Return the token ids and labelled row views of sample S as int32 ctensors.

Args:
  t: the sequence length.
  row-cap: the maximum number of labelled positions.
  s: a sample vector (tokens, x-ids, row-ids, row-labels).
Returns: a list of three int32 ctensors.
PyTorch: torch.tensor"
  (list (make-ctensor 'int32 (list t) (vector-ref s 1))
        (make-ctensor 'int32 (list row-cap) (vector-ref s 2))
        (make-ctensor 'int32 (list row-cap) (vector-ref s 3))))

;;; --- checkpoints ------------------------------------------------------------

(define (read-checkpoint-shapes path)
  "Return the (name . dimensions) entries of the checkpoint at PATH.

The checkpoint file (\"SBCKPT1\\n\", u64 count, then per entry a u32 name
length, the name, a dtype byte, a u32 rank, u64 dimensions, a u64 byte
count and the float32 data) is read here only as far as the dimensions.

Args:
  path: the checkpoint path.
Returns: a list of (name . dimensions) pairs.
PyTorch: none"
  (call-with-input-file path
    (lambda (port)
      (define (read-u32)
        (bytevector-u32-ref (get-bytevector-n port 4) 0 (endianness little)))
      (define (read-u64)
        (bytevector-u64-ref (get-bytevector-n port 8) 0 (endianness little)))
      (let ((magic (get-bytevector-n port 8)))
        (unless (and (bytevector? magic) (= (bytevector-length magic) 8)
                     (string=? (utf8->string magic) "SBCKPT1\n"))
          (die "~a is not a SonicBoom checkpoint" path)))
      (let ((count (read-u64)))
        (let loop ((i 0) (acc '()))
          (if (= i count)
              (reverse acc)
              (let* ((nlen (read-u32))
                     (name (utf8->string (get-bytevector-n port nlen)))
                     (dtype (get-bytevector-n port 1))
                     (rank (read-u32))
                     (dims (map (lambda (_) (read-u64)) (iota rank)))
                     (bytes (read-u64)))
                (unless (and (= (bytevector-length dtype) 1)
                             (= (bytevector-u8-ref dtype 0) 0))
                  (die "~a: entry ~a is not float32" path name))
                (seek port bytes SEEK_CUR)
                (loop (+ i 1) (cons (cons name dims) acc)))))))))

(define (checkpoint-entries ad ms vs s)
  "Return the checkpoint entries for adapters AD, moments MS/VS and step S.

Args:
  ad: the adapter leaves.
  ms: the first-moment leaves.
  vs: the second-moment leaves.
  s: the step counter leaf.
Returns: a list of (name . ctensor) pairs.
PyTorch: none"
  (append (map (lambda (p n) (cons (string-append "a" (number->string n))
                                   (leaf-value p)))
               ad (iota (length ad)))
          (map (lambda (p n) (cons (string-append "m" (number->string n))
                                   (leaf-value p)))
               ms (iota (length ms)))
          (map (lambda (p n) (cons (string-append "v" (number->string n))
                                   (leaf-value p)))
               vs (iota (length vs)))
          (list (cons "step" (make-ctensor 'float32 '()
                                           (list (exact->inexact (step-ref s))))))))

(define (load-checkpoint! path ad ms vs s)
  "Load the checkpoint at PATH into the adapter, moment and step leaves.

Args:
  path: the checkpoint path.
  ad: the adapter leaves.
  ms: the first-moment leaves.
  vs: the second-moment leaves.
  s: the step counter leaf.
Returns: unspecified; the leaves hold the saved values.
PyTorch: none"
  (let* ((templates
          (append (map (lambda (p n) (cons (string-append "a" (number->string n))
                                           (leaf-value p)))
                       ad (iota (length ad)))
                  (map (lambda (p n) (cons (string-append "m" (number->string n))
                                           (leaf-value p)))
                       ms (iota (length ms)))
                  (map (lambda (p n) (cons (string-append "v" (number->string n))
                                           (leaf-value p)))
                       vs (iota (length vs)))
                  (list (cons "step" (make-ctensor 'float32 '() '(0.0))))))
         (vals (load-params! path templates))
         (lookup (lambda (name) (cdr (assoc name vals)))))
    (for-each (lambda (p n) (set-leaf-value! p (lookup (string-append "a" (number->string n)))))
              ad (iota (length ad)))
    (for-each (lambda (p n) (set-leaf-value! p (lookup (string-append "m" (number->string n)))))
              ms (iota (length ms)))
    (for-each (lambda (p n) (set-leaf-value! p (lookup (string-append "v" (number->string n)))))
              vs (iota (length vs)))
    (set-leaf-value! s (make-ctensor 'int32 '()
                                     (list (inexact->exact
                                            (ctensor-item (lookup "step"))))))))

;;; --- safetensors writing ----------------------------------------------------

(define (f32-transpose bv in out)
  (let ((o (make-bytevector (* 4 in out))))
    (do ((r 0 (+ r 1))) ((= r out))
      (do ((c 0 (+ c 1))) ((= c in))
        (bytevector-ieee-single-native-set!
         o (* 4 (+ (* r in) c))
         (bytevector-ieee-single-native-ref bv (* 4 (+ (* c out) r))))))
    o))

(define (u64-le n)
  (let ((bv (make-bytevector 8)))
    (bytevector-u64-set! bv 0 n (endianness little))
    bv))

(define* (save-safetensors! path entries #:key (dtype 'f32))
  "Write ENTRIES (name shape bytes) to PATH, header padded to 8.

DTYPE is 'f32 (the default) or 'bf16; the bytes must already be in that
format (see `f32->bf16' for the rounding).
Args:
  path: the destination file.
  entries: a list of (name shape bytes) entries.
  dtype: the safetensors dtype to declare, 'f32 or 'bf16.
Returns: unspecified; the file is written.
PyTorch: none"
  (ensure-dir! (parent-dir path))
  (let* ((dtype-name (case dtype
                       ((f32) "F32")
                       ((bf16) "BF16")
                       (else (error "save-safetensors!: unsupported dtype" dtype))))
         (json
          (string-append
           "{"
           (string-join
            (let loop ((es entries) (off 0) (acc '()))
              (if (null? es)
                  (reverse acc)
                  (let* ((e (car es)) (n (caddr e)) (len (bytevector-length n)))
                    (loop (cdr es) (+ off len)
                          (cons (format #f "~s:{\"dtype\":\"~a\",\"shape\":[~a],\"data_offsets\":[~a,~a]}"
                                        (car e) dtype-name
                                        (string-join (map number->string (cadr e)) ",")
                                        off (+ off len))
                                acc)))))
            ",")
           "}"))
         (pad (modulo (- 8 (modulo (string-length json) 8)) 8))
         (header (string-append json (make-string pad #\space)))
         (port (open-file path "wb")))
    (put-bytevector port (u64-le (string-length header)))
    (put-bytevector port (string->utf8 header))
    (for-each (lambda (e) (put-bytevector port (caddr e))) entries)
    (close-port port)))

(define (parse-dtype text)
  "Parse a storage dtype name: \"f32\" or \"bf16\".
Args:
  text: the option value.
Returns: the symbol 'f32 or 'bf16.
PyTorch: none"
  (case (and text (string->symbol text))
    ((f32) 'f32)
    ((bf16) 'bf16)
    (else (die "--dtype must be f32 or bf16"))))

(define (f32->bf16 bv)
  "Round little-endian float32 bytes BV to bfloat16 bytes.

The rounding is IEEE round-to-nearest, ties to even, done in libsonicboom.so
so the conversion stays element-wise and deterministic.
Args:
  bv: a bytevector of little-endian float32 values.
Returns: a bytevector of the same length divided by two holding BF16 values.
PyTorch: none"
  (let* ((n (quotient (bytevector-length bv) 4))
         (out (make-bytevector (* 2 n)))
         (err (make-slot)))
    (unless (zero? n)
      (sb-check! ((proc 'boom_f32_to_bf16) (bytevector->pointer bv)
                  (bytevector->pointer out) n (slot-ptr err))
                 err "bfloat16 conversion"))
    out))

(define (entries->dtype entries dtype)
  "Return ENTRIES with their float32 bytes converted to DTYPE.
Args:
  entries: a list of (name shape f32-bytes) entries.
  dtype: 'f32 (unchanged) or 'bf16 (rounded).
Returns: a list of entries whose bytes suit DTYPE.
PyTorch: none"
  (if (eq? dtype 'bf16)
      (map (lambda (e) (list (car e) (cadr e) (f32->bf16 (caddr e)))) entries)
      entries))

(define (strip-weight-suffix name)
  "Return NAME without a trailing \".weight\"."
  (if (string-suffix? ".weight" name)
      (substring name 0 (- (string-length name) (string-length ".weight")))
      name))

(define (projection-module-names c)
  "Return the unique projection module names (last dotted component)."
  (call-with-values
      (lambda () (make-layout c))
    (lambda (boffs aoffs pinds tail total)
      (delete-duplicates
       (append-map
        (lambda (i)
          (map (lambda (k)
                 (let* ((name (strip-weight-suffix
                               (list-ref (layer-base-names c i) k)))
                        (dot (string-rindex name #\.)))
                   (if dot (substring name (+ dot 1) (string-length name))
                       name)))
               (vector-ref pinds i)))
        (iota (mcfg-layers c)))))))

(define (adapter-export-entries c r ad)
  "Return the adapter tensors under their PEFT names.

Each projection's base weight name (without \".weight\") gets the \".lora_A.weight\"
and \".lora_B.weight\" suffix, so Qwen2/Llama and Qwen3.5 projections follow
the same naming rule.
Args:
  c: a model configuration.
  r: the LoRA rank.
  ad: the adapter leaves.
Returns: a list of (name shape bytes) F32 entries.
PyTorch: none"
  (call-with-values
      (lambda () (make-layout c))
    (lambda (boffs aoffs pinds tail total)
      (append-map
       (lambda (i)
         (let ((base-off (vector-ref boffs i))
               (ad-off (vector-ref aoffs i))
               (names (layer-base-names c i))
               (p (vector-ref pinds i)))
           (append-map
            (lambda (k j)
              (let* ((prefix (string-append
                              (strip-weight-suffix (list-ref names k))
                              ".lora_"))
                     (a (leaf-value (list-ref ad (+ ad-off (* 2 j)))))
                     (b (leaf-value (list-ref ad (+ ad-off (* 2 j) 1))))
                     (ashape (ctensor-shape a))
                     (bshape (ctensor-shape b)))
                (unless (and (= r (cadr ashape)) (= r (car bshape)))
                  (error "export: adapter factors disagree with the rank"
                         ashape bshape))
                (list (list (string-append prefix "A.weight")
                            (list r (car ashape))
                            (f32-transpose (ctensor-data a) (car ashape) r))
                      (list (string-append prefix "B.weight")
                            (list (cadr bshape) r)
                            (f32-transpose (ctensor-data b) r (cadr bshape))))))
            p (iota (length p)))))
       (iota (mcfg-layers c))))))

(define (write-adapter! c ad rank alpha dir)
  "Write the PEFT adapter files for AD into DIR.

Args:
  c: a model configuration.
  ad: the adapter leaves.
  rank: the LoRA rank.
  alpha: the LoRA alpha.
  dir: the destination directory.
Returns: unspecified; the adapter and its config are written.
PyTorch: none"
  (ensure-dir! dir)
  (let ((path (string-append dir "/adapter_model.safetensors")))
    (save-safetensors! path (adapter-export-entries c rank ad))
    (let ((targets (string-join
                    (map (lambda (n) (format #f "\"~a\"" n))
                         (projection-module-names c))
                    ",")))
      (write-text-file
       (string-append dir "/adapter_config.json")
       (format #f
               "{\"peft_type\":\"LORA\",\"r\":~a,\"lora_alpha\":~a,\"lora_dropout\":0.0,\"target_modules\":[~a],\"task_type\":\"CAUSAL_LM\",\"base_model_name_or_path\":~s}~%"
               rank alpha targets (path-basename (mcfg-model-dir c)))))
    (format #t "wrote adapter to ~a~%" path)))

;;; --- merged weights ---------------------------------------------------------

(define merge-op #f)
(define merge-scale 1.0)

(define (merge-one w a b)
  "Merge one projection: W + merge-scale * (B A)^T.

Args:
  w: the base weight ctensor.
  a: the A adapter factor.
  b: the B adapter factor.
Returns: the merged float32 ctensor.
PyTorch: none"
  (unless merge-op
    (set! merge-op
          (trace-function
           (lambda (w a b)
             (add w (mul (matmul (transpose b) (transpose a)) merge-scale)))
           #:executor (device-executor #:precision 'strict))))
  (merge-op w a b))

(define (merged-base-tensors c base ad scale)
  "Return the merged model as (name ctensor) in base-name order.

Every projection indexed by the generic layer layout has its LoRA update
merged into the base weight; all other frozen tensors pass through.
Args:
  c: a model configuration.
  base: the base ctensors.
  ad: the adapter leaves.
  scale: the LoRA scale (alpha / r).
Returns: a list of (name ctensor) pairs.
PyTorch: none"
  (call-with-values
      (lambda () (make-layout c))
    (lambda (boffs aoffs pinds tail total)
      (set! merge-scale scale)
      (let* ((n (mcfg-layers c))
             (emb (list-ref base 0))
             (tail-t (list-ref base tail))
             (prefix (mcfg-prefix c)))
        (cons
         (list (string-append prefix "embed_tokens.weight") emb)
         (append
          (append-map
           (lambda (i)
             (let* ((o (vector-ref boffs i))
                    (d (vector-ref aoffs i))
                    (names (layer-base-names c i))
                    (p (vector-ref pinds i)))
               (map (lambda (k name)
                      (let ((t (list-ref base (+ o k))))
                        (if (memv k p)
                            (let* ((j (list-index (lambda (x) (= x k)) p))
                                   (a (leaf-value
                                       (list-ref ad (+ d (* 2 j)))))
                                   (b (leaf-value
                                       (list-ref ad (+ d (* 2 j) 1)))))
                              (list name (merge-one t a b)))
                            (list name t))))
                    (iota (length names)) names)))
           (iota n))
          (list (list (string-append prefix "norm.weight") tail-t))))))))

(define (max-abs-diff a b)
  "Return the largest absolute element difference between A and B.

Args:
  a: a float32 ctensor.
  b: a float32 ctensor of the same shape.
Returns: a real.
PyTorch: none"
  (let ((ba (ctensor-data a)) (bb (ctensor-data b)) (n (ctensor-numel a)))
    (unless (= n (ctensor-numel b))
      (error "logits check: shapes differ" (ctensor-shape a) (ctensor-shape b)))
    (let loop ((i 0) (m 0.0))
      (if (= i n)
          m
          (loop (+ i 1)
                (max m (abs (- (bytevector-ieee-single-native-ref ba (* 4 i))
                               (bytevector-ieee-single-native-ref bb (* 4 i))))))))))

(define (make-full-forward c t)
  "Return the full-sequence forward returning logits [t vocab]."
  (let ((block (make-block c t)))
    (lambda (base ad scale causal x-ids)
      (let* ((emb (list-ref base 0))
             (x (index-select emb 0 x-ids)))
        (let loop ((i 0) (x x))
          (if (= i (mcfg-layers c))
              (let* ((tail (list-ref base (base-tail-index c)))
                     (h (final-rms-norm c x tail)))
                (transpose (matmul emb (transpose h))))
              (loop (+ i 1) (block base ad scale causal i x))))))))

(define (logit-argmax-mismatches a b vocab)
  "Return how many rows of A and B disagree on their argmax.
  Args: a, b: [tokens vocab] float32 ctensors. vocab: the row length.
  Returns: an integer. PyTorch: none"
  (let ((ba (ctensor-data a)) (bb (ctensor-data b)) (n (ctensor-numel a)))
    (let loop ((row 0) (bad 0))
      (if (= n (* row vocab))
          bad
          (let ((ia 0) (ib 0) (ma -1e30) (mb -1e30))
            (do ((k 0 (+ k 1)))
                ((= k vocab))
              (let ((x (bytevector-ieee-single-native-ref ba (* 4 (+ (* row vocab) k))))
                    (y (bytevector-ieee-single-native-ref bb (* 4 (+ (* row vocab) k)))))
                (when (> x ma) (set! ma x) (set! ia k))
                (when (> y mb) (set! mb y) (set! ib k))))
            (loop (+ row 1) (if (= ia ib) bad (+ bad 1))))))))

(define* (check-merged-logits c base ad scale merged-base #:key store)
  "Check that the merged weights reproduce the LoRA forward logits.

Both logits come from the same traced forward, compiled in the strict profile.
The strict profile keeps the traced node set and its `matmul` accumulates the
contraction in double; the fast profile's GEMM folds run the f32 tile instead,
whose reassociation noise over 24 layers is larger than this check's tolerance
with no weight wrong, so the check stays in the reference arithmetic. The
merged weights run in the base slot with the adapter factors zeroed and the
LoRA side binds the base from the store, so the program is the same on both
sides and the only difference is how the update was combined -- W_merged in
one product versus W plus the live adapter product. Binding the base from the
store and pinning it as an input were measured bit-identical, so the two sides
need no further alignment.

Args:
  c: a model configuration.
  base: the base ctensors.
  ad: the adapter leaves.
  scale: the LoRA scale (alpha / r).
  merged-base: the merged weight ctensors.
  store: the base weight store, whose resident base the LoRA graph binds.
Returns: the largest absolute logit difference.
PyTorch: none"
  (unless store
    (die "merged logits check: the base weight store is required"))
  (let* ((t 32)
         (causal (make-causal t))
         (ids (make-ctensor 'int32 (list t)
                            (map (lambda (i) (modulo (+ 3 (* 5 i)) (mcfg-vocab c)))
                                 (iota t))))
         (pinned (lambda (name) (string-prefix? "arg0." name)))
         (executor (device-executor #:precision 'strict #:weights store
                                    #:weight-name (base-weight-name c)))
         (pinned-executor (device-executor #:precision 'strict #:pinned pinned))
         (lora (trace-function (make-full-forward c t) #:executor executor))
         (merged-forward (trace-function (make-full-forward c t)
                                         #:executor pinned-executor))
         (saved (map leaf-value ad))
         (zeros (map (lambda (v) (zero-tensor (ctensor-shape v))) saved))
         (l-lora (lora base ad scale causal ids)))
    (dynamic-wind
      (lambda () (for-each set-leaf-value! ad zeros))
      (lambda ()
        (let* ((l-merged (merged-forward merged-base ad scale causal ids))
               (d (max-abs-diff l-merged l-lora)))
          (format #t "merged logits check: max |diff| = ~,3e (~a tokens ~a vocab), argmax mismatches ~a~%"
                  d t (mcfg-vocab c)
                  (logit-argmax-mismatches l-merged l-lora (mcfg-vocab c)))
          (unless (< d 1e-4)
            (die "merged logits check: max |diff| exceeds 1e-4 (~a)" d))
          d))
      (lambda () (for-each set-leaf-value! ad saved)))))

;;; --- merged directory -------------------------------------------------------

(define (cfg-eos-ids c)
  (let* ((cfg (mcfg-cfg-json c))
         (tc (and cfg (or (assoc-ref cfg "text_config") cfg))))
    (let ((v (or (and tc (assoc-ref tc "eos_token_id"))
                 (and cfg (assoc-ref cfg "eos_token_id")))))
      (cond ((number? v) (list v))
            ((and (list? v) (pair? v) (number? (car v))) (list (car v)))
            (else #f)))))

(define (mcfg-eos-ids c)
  (let* ((meta (mcfg-meta c))
         (v (and meta (gguf-ref meta "tokenizer.ggml.eos_token_id" #f)))
         (cv (cfg-eos-ids c)))
    (cond ((number? v) (list v))
          ((and (list? v) (pair? v) (number? (car v))) v)
          (cv cv)
          ((string=? (mcfg-arch c) "qwen2") (list 151645))
          (else (list 2)))))

(define (mcfg-bos-ids c)
  (let* ((meta (mcfg-meta c))
         (v (and meta (gguf-ref meta "tokenizer.ggml.bos_token_id" #f)))
         (cfg (mcfg-cfg-json c))
         (tc (and cfg (or (assoc-ref cfg "text_config") cfg)))
         (bv (or (and tc (assoc-ref tc "bos_token_id"))
                 (and cfg (assoc-ref cfg "bos_token_id")))))
    (cond ((number? v) (list v))
          ((and (list? v) (pair? v) (number? (car v))) v)
          ((number? bv) (list bv))
          (else (mcfg-eos-ids c)))))

(define* (write-config-json c dir #:key (dtype 'f32))
  (if (eq? (mcfg-kind c) 'qwen3_5)
      ;; The merged Qwen3.5 directory keeps the source config.json structure
      ;; (nested text_config and rope_parameters); update the stored dtype.
      (let* ((src (string-append (mcfg-model-dir c) "/config.json"))
             (text (read-text-file src))
             (torch-dtype (if (eq? dtype 'bf16) "bfloat16" "float32"))
             (patched (regexp-substitute/global
                       #f "\"torch_dtype\"[[:space:]]*:[[:space:]]*\"[^\"]*\""
                       text 'pre "\"torch_dtype\": \"" torch-dtype "\"" 'post)))
        (write-text-file (string-append dir "/config.json") patched))
      (let* ((archs (if (string=? (mcfg-arch c) "qwen2")
                        "Qwen2ForCausalLM"
                        "LlamaForCausalLM"))
             (model-type (if (string=? (mcfg-arch c) "qwen2") "qwen2" "llama"))
             (eos (mcfg-eos-ids c))
             (bos (mcfg-bos-ids c))
             (torch-dtype (if (eq? dtype 'bf16) "bfloat16" "float32")))
        (write-text-file
         (string-append dir "/config.json")
         (format #f "{
  \"architectures\": [~s],
  \"attention_dropout\": 0.0,
  \"bos_token_id\": ~a,
  \"eos_token_id\": ~a,
  \"head_dim\": ~a,
  \"hidden_act\": \"silu\",
  \"hidden_size\": ~a,
  \"intermediate_size\": ~a,
  \"max_position_embeddings\": 32768,
  \"model_type\": ~s,
  \"num_attention_heads\": ~a,
  \"num_hidden_layers\": ~a,
  \"num_key_value_heads\": ~a,
  \"rms_norm_eps\": ~a,
  \"rope_theta\": ~a,
  \"tie_word_embeddings\": true,
  \"torch_dtype\": ~s,
  \"use_cache\": true,
  \"vocab_size\": ~a
}
"
                 archs (car bos) (car eos) (mcfg-hd c)
                 (mcfg-hidden c) (mcfg-ff c) model-type
                 (mcfg-qh c) (mcfg-layers c) (mcfg-kvh c)
                 (mcfg-eps c) (mcfg-theta c) torch-dtype (mcfg-vocab c))))))

;; The merged directory keeps the source model's tokenizer files when it has
;; them; Qwen2 models also get the ChatML template description this CLI trained
;; against.
(define (copy-tokenizer-files c dir)
  (let ((src (mcfg-model-dir c)))
    (for-each
     (lambda (name)
       (let ((from (string-append src "/" name)))
         (when (and (not (string=? from (string-append dir "/" name)))
                    (file-exists? from))
           (let ((text (read-text-file from)))
             (write-text-file (string-append dir "/" name) text)))))
     '("tokenizer.json" "tokenizer_config.json" "special_tokens_map.json"
       "chat_template.jinja" "vocab.json" "merges.txt"))))

(define (write-merged-readme c dir rank alpha dtype)
  (write-text-file
   (string-append dir "/README.md")
   (format #f "\
# Merged LoRA model

`model.safetensors` holds the base weights with every LoRA factor merged in
~a:

    W_merged = W_base + (alpha / r) * B @ A

for the q/k/v/o and gate/up/down projections of all ~a layers
(r = ~a, alpha = ~a).

`config.json` describes the model; the tokenizer files are copied from the
source model directory, when it has any.  A model trained from a GGUF-only
source keeps its vocabulary in the GGUF; `boom prune' writes complete
Hugging Face tokenizer files.
" (if (eq? dtype 'bf16) "bfloat16" "float32")
  (mcfg-layers c) rank alpha)))

(define* (write-merged! c base ad dir rank alpha #:key (dtype 'f32) store)
  "Write the merged model and its metadata into DIR.

The directory gets model.safetensors (in DTYPE, 'f32 or 'bf16), config.json,
the source tokenizer files, a README and a tokenizer source note. A stale
`merged.safetensors' from an older export is replaced by a relative symlink to
model.safetensors, so the weights are stored once.

Args:
  c: a model configuration.
  base: the base ctensors.
  ad: the adapter leaves.
  dir: the destination directory.
  rank: the LoRA rank.
  alpha: the LoRA alpha.
  dtype: the stored dtype, 'f32 or 'bf16.
  store: keyword; the base weight store, when the caller has one, so the
    logits check binds it instead of pinning a second copy.
Returns: unspecified; the directory is written and the logits checked.
PyTorch: none"
  (let ((tensors (merged-base-tensors c base ad (/ alpha rank))))
    (ensure-dir! dir)
    (let* ((entries (map (lambda (e)
                           (list (car e) (ctensor-shape (cadr e))
                                 (ctensor-data (cadr e))))
                         tensors))
           (model-path (string-append dir "/model.safetensors"))
           (out-entries (entries->dtype entries dtype))
           (bytes (fold + 0 (map (lambda (e) (bytevector-length (caddr e)))
                                 out-entries))))
      (save-safetensors! model-path out-entries #:dtype dtype)
      ;; Older exports also wrote `merged.safetensors'; keep the name working
      ;; with a relative symlink instead of a second copy of the weights.
      (let ((alias (string-append dir "/merged.safetensors")))
        (when (file-exists? alias) (delete-file alias))
        (catch #t (lambda () (symlink "model.safetensors" alias))
          (lambda _ #f)))
      (format #t "wrote ~a (~a tensors, ~,2f GiB, ~a)~%"
              model-path (length entries)
              (/ bytes (expt 2.0 30))
              (if (eq? dtype 'bf16) "bfloat16" "float32"))
      (write-config-json c dir #:dtype dtype)
      (copy-tokenizer-files c dir)
      ;; The tokenizer vocabulary lives in the GGUF; record which file supplied
      ;; the architecture metadata so `boom eval' on the merged directory can
      ;; find the tokenizer without another option.
      (let ((gguf (find-sibling-gguf (mcfg-model-dir c))))
        (when gguf
          (write-text-file (string-append dir "/tokenizer_source.txt")
                           (string-append gguf "\n"))))
      (write-merged-readme c dir rank alpha dtype)
      (check-merged-logits c base ad (/ alpha rank) (map cadr tensors)
                           #:store store))))
