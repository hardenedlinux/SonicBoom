;;; SonicBoom command line — `boom train`.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Deterministic LoRA fine-tuning over the shards `boom prep' writes:
;;;
;;;   - one token-weighted macro-batch per optimizer update: micro-batch
;;;     gradients are accumulated in proportion to their labelled-token counts
;;;     and the update uses the macro-batch's mean gradient;
;;;   - an assistant-only LM head (labelled rows are gathered before the
;;;     vocabulary projection);
;;;   - per-block activation checkpointing by default (`--checkpoint'), or the
;;;     monolithic backward (`--no-checkpoint');
;;;   - deterministic data order, initialisation and arithmetic, so two runs of
;;;     the same command write byte-identical checkpoints and a resumed run
;;;     continues byte-identically (adapter, AdamW moments, step, epoch and
;;;     dataset position are all recovered from the step counter).

(define-module (sonicboom cli train)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom cli chatml)
  #:use-module (sonicboom cli trainlib)
  #:use-module (sonicboom checkpoint)
  #:use-module (sonicboom trace tensor)
  #:use-module (sonicboom trace tracer)
  #:use-module (sonicboom trace finetune)
  #:use-module (sonicboom trace device)
  #:use-module (sonicboom compile)
  #:use-module (sonicboom ffi)
  #:use-module (rnrs bytevectors)
  #:use-module (system foreign)
  #:export (run help))

(define (help)
  "Print the train usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom train --task classify --model DIR --labels FILE \\
                   --train-data FILE --out DIR [options]
       boom train --model PATH --shards DIR [options]

Without --task (or with --task lm) LoRA fine-tune a Qwen2/Llama-layout
safetensors model on ChatML shards from `boom prep'.  The base weights are
frozen; q/k/v/o and gate/up/down get a low-rank adapter, and the embedding and
tied output head are untouched.

With --task classify, LoRA fine-tune the multi-head classification heads and
q/k/v/o adapters over a native XLM-R encoder (e.g. BAAI/bge-m3), calibrate a
per-head temperature on the held-out split, merge the adapters offline and
write a self-contained model directory suitable for `boom classify'.

Classification options:
  --labels FILE        labels.scm declaring heads, labels and temperatures
                       (default: <model>/labels.scm)
  --train-data FILE    training JSONL records
  --calib-data FILE    held-out calibration JSONL (default: --train-data)
  --out DIR            output model directory (required)
  --lora-rank N        LoRA rank (default 8)
  --lora-alpha X       LoRA alpha (default 16)
  --batch N            micro-batch size (default 4)
  --grad-accum K       micro-batches per optimizer step (default 4)
  --lr X               AdamW peak learning rate (default 2e-4)
  --weight-decay X     AdamW weight decay (default 0.01)
  --grad-clip X        gradient max-norm (default 1.0)
  --max-tokens N       tokenizer truncation (default: labels.scm value)
  --device DEV         cuda or cpu (default: cpu)

Language-model options:
  --model PATH         base model.safetensors or its directory (required)
  --shards DIR         shard directory from `boom prep' (required)
  --def FILE           optional model definition (.def) for the architecture
  --gguf FILE          GGUF used for hyper-parameters (default: a sibling
                       *.gguf, then config.json)
  --lora r=16,alpha=32 adapter rank and alpha (defaults shown; QLoRA uses
                       r=8,alpha=16 when --lora is omitted)
  --qlora              QLoRA: keep a quantized GGUF base packed (also enabled
                       automatically when --model is a .gguf file)
  --precision P        tf32 (default) or strict float32
  --checkpoint MODE    activation plan: auto (default; keep the blocks the
                       device budget holds), all (recompute every block) or
                       none (monolithic backward).  A bare --checkpoint means
                       all, as before.
  --no-checkpoint      same as --checkpoint none
  --epochs N           epochs to plan (default 3)
  --steps N            stop after N macro-steps in total
  --grad-accum K       micro-batches per macro-batch (default 8)
  --lr X               peak learning rate (default 2e-4)
  --min-lr X           final cosine learning rate (default 1e-5)
  --warmup F           linear warmup fraction of the plan (default 0.05)
  --weight-decay X     AdamW weight decay (default 0.01)
  --grad-clip X        gradient max-norm (default 1.0)
  --seed N             data-order seed (default 20261209)
  --save PATH          final checkpoint (default ./boom-final.ckpt)
  --save-every-epoch D  DIR/epoch-N.ckpt at every completed epoch and
                       DIR/best.ckpt at the lowest validation loss
  --save-every-steps N  atomically write <save dir>/latest.ckpt every N steps
  --resume PATH        continue from a checkpoint
  --export-merged DIR  write DIR/model.safetensors and the model description,
                       after checking the logits
  --dtype TYPE         stored weight type for --export-merged: f32 or bf16,
                       rounded to nearest even (default: the base model's
                       dtype)
  --export-adapter DIR write a PEFT adapter (adapter_model.safetensors)
  --device DEV         QLoRA backend: auto, cuda, vulkan or cpu (default:
                       auto; SONICBOOM_BACKEND overrides auto)
  -h, --help           show this help
")
  (newline))

(define %spec
  '(("task" #t) ("labels" #t) ("train-data" #t) ("calib-data" #t)
    ("out" #t) ("lora-rank" #t) ("lora-alpha" #t) ("batch" #t)
    ("max-tokens" #t) ("device" #t)
    ("model" #t) ("shards" #t) ("def" #t) ("gguf" #t) ("lora" #t)
    ("precision" #t) ("checkpoint" optional) ("no-checkpoint" #f)
    ("qlora" #f)
    ("epochs" #t) ("steps" #t) ("max-steps" #t) ("grad-accum" #t)
    ("lr" #t) ("min-lr" #t) ("warmup" #t) ("weight-decay" #t)
    ("grad-clip" #t) ("seed" #t) ("save" #t) ("save-every-epoch" #t)
    ("save-every-steps" #t) ("resume" #t) ("export-merged" #t)
    ("export-adapter" #t) ("dtype" #t)))

(define (parse-lora text)
  (let loop ((parts (string-split text #\,)) (r 16) (alpha 32))
    (if (null? parts)
        (list r alpha)
        (let* ((part (car parts))
               (eq (string-index part #\=)))
          (unless eq (die "--lora: expected r=N,alpha=M, got ~a" part))
          (let ((key (substring part 0 eq))
                (val (string->number (substring part (+ eq 1)
                                                (string-length part)))))
            (unless (and (integer? val) (> val 0))
              (die "--lora: ~a is not a positive integer" part))
            (cond ((string=? key "r") (loop (cdr parts) val alpha))
                  ((string=? key "alpha") (loop (cdr parts) r val))
                  (else (die "--lora: unknown key ~a" key))))))))

(define (read-split-samples shards split t row-cap)
  (let ((manifest (read-manifest (string-append shards "/manifest.txt"))))
    (append-map
     (lambda (entry)
       (let* ((b (cadr entry))
              (file (list-ref entry 4))
              (path (string-append shards "/" file)))
         (call-with-values
             (lambda () (read-shard path))
           (lambda (bucket cap pad-id samples)
             (unless (= bucket b)
               (die "shard ~a disagrees with the manifest" path))
             (format #t "loaded ~a: bucket ~a, ~a samples, cap ~a~%"
                     file bucket (length samples) cap)
             (map (lambda (s)
                    (prepare-training-sample t row-cap pad-id
                                             bucket (cadr s) (caddr s) (car s)))
                  samples)))))
     (filter (lambda (e) (eq? split (car e))) manifest))))

;; A sample: #(row-id padded-ids row-ids row-labels n bucket).  padded-ids is
;; T long; row-ids/row-labels are ROW-CAP long, the tail of row-labels -100.
(define (prepare-training-sample t row-cap pad-id bucket ids labels row)
  (let* ((n (count (lambda (l) (>= l 0)) labels))
         (padded-ids (append ids (make-list (- t bucket) pad-id)))
         (pos+lab (filter (lambda (p) (>= (cdr p) 0))
                          (map cons (iota bucket) labels))))
    (unless (<= n row-cap)
      (die "a sample has more labelled tokens than the row cap: ~a > ~a"
           n row-cap))
    (vector row
            padded-ids
            (append (map car pos+lab) (make-list (- row-cap n) 0))
            (append (map cdr pos+lab) (make-list (- row-cap n) -100))
            n bucket)))

(define (shuffled-samples samples seed)
  (let* ((v (list->vector samples))
         (n (vector-length v))
         (rnd (make-lcg-int seed)))
    (do ((i (- n 1) (- i 1))) ((<= i 0))
      (let ((j (rnd (+ i 1))))
        (let ((tmp (vector-ref v i)))
          (vector-set! v i (vector-ref v j))
          (vector-set! v j tmp))))
    v))

(define (make-lcg-int seed)
  (lambda (n)
    (set! seed (modulo (+ (* seed 1103515245) 12345) 2147483648))
    (modulo seed n)))

(define (schedule-lr k total peak-lr min-lr warmup-fraction)
  (let ((warm (max 1 (round (* warmup-fraction total)))))
    (cond ((<= k warm) (* peak-lr (/ k warm)))
          ((<= total warm) peak-lr)
          (else
           (let ((p (/ (- k warm) (- total warm))))
             (+ min-lr (* (- peak-lr min-lr)
                          0.5 (+ 1.0 (cos (* 3.141592653589793 p))))))))))

(define (atomic-save! path entries)
  (let ((tmp (format #f "~a.tmp.~a" path (getpid))))
    (save-params! tmp entries)
    (if (file-exists? path) (delete-file path))
    (rename-file tmp path)))

;;; --- activation plan --------------------------------------------------------

(define (tensor-bytes tensors)
  (fold + 0 (map (lambda (x)
                   (* 4 (shape-numel
                         (ctensor-shape (if (leaf? x) (leaf-value x) x)))))
                 tensors)))

(define (base-device-bytes c base precision)
  "The device bytes the frozen base occupies once every graph binds it.

A weight stored bf16 stays bf16 on the device when the fast profile folds its
transpose into the contraction and the kernels widen it on read (exactly), so
it costs two bytes an element; the strict profile keeps every weight float32
and the stand-in zero biases are float32 either way. This is the figure the
kept-block planner must subtract from the device budget, not the float32 host
conversion's size.
Args:
  c: a model configuration.
  base: the base ctensors, in base-names order.
  precision: the training arithmetic profile, 'tf32 or 'strict.
Returns: a byte count, exact for the projections the fold covers."
  (let ((header (mcfg-header c))
        (folded (eq? precision 'tf32)))
    (fold + 0
          (map (lambda (name x)
                 (let* ((entry (assoc name header))
                        (bf16 (and folded entry
                                   (string=? "BF16" (cadr entry)))))
                   (* (if bf16 2 4)
                      (shape-numel
                       (ctensor-shape (if (leaf? x) (leaf-value x) x))))))
               (base-names c) base))))

(define (per-block-activation-bytes c t)
  "The float32 bytes one block keeps for its backward.

Float32 because every graph intermediate is stored in one dtype; the
estimate covers the boundary and the projections, the two attention matrices
and the MLP pair. The plan keeps a block's forward activations alive while
the backward also materializes its intermediate gradients, so the per-block
dtype-4 term is scaled by 2.5: that factor was calibrated against the arena's
measured peak on Qwen2.5-1.5B (monolithic 6744.2 MiB / 28 blocks = 240.9 MiB
per block against 103.5 MiB for the unscaled term). It remains an estimator
for planning, not the arena's exact figure -- the run logs the arena's
measured peak beside it."
  (let ((d (mcfg-hidden c)) (f (mcfg-ff c)) (qh (mcfg-qh c)))
    (if (eq? (mcfg-kind c) 'qwen3_5)
        ;; A Qwen3.5 linear-attention block widens to the GDN projections
        ;; (qkv, z, gate, up, down) and keeps the causal-conv and gated-delta
        ;; intermediates; the full-attention layers add the qh * t * t scores.
        ;; Charge both terms for every block so the planner stays conservative.
        (let* ((key (* 2 (mcfg-linear-key-heads c) (mcfg-linear-key-dim c)))
               (val (* (mcfg-linear-value-heads c) (mcfg-linear-value-dim c)))
               (qkv (+ (* 2 key) val)))
          (* 10 (+ (* 10 t d) (* 4 t qkv) (* 4 t val)
                   (* 2 t f) (* 2 qh t t))))
        ;; 2.5 * 4 = 10, exact integer arithmetic; no intermediate rounding.
        (* 10 (+ (* 10 t d) (* 2 t f) (* 2 qh t t))))))

(define (parse-checkpoint-mode opts)
  (let ((v (opt-value opts "checkpoint")))
    (cond ((eq? v #t) 'all)
          ((string? v)
           (if (member v '("auto" "all" "none"))
               (string->symbol v)
               (die "--checkpoint must be auto, all or none (got ~a)" v)))
          ((opt-value opts "no-checkpoint") 'none)
          (else 'auto))))

(define (plan-kept-blocks c t mode base ad precision)
  "Decide which blocks keep their forward activation for the backward.

Blocks are homogeneous, so 'bytes saved per recomputed FLOP' ranks them
equally; the tie is broken toward the loss (the last blocks), whose kept
intervals are the shortest. The budget is the free device memory less 5%,
or SONICBOOM_TRAIN_MEM_MB when set. Returns (values KEEP MODE USED TEXT):
KEEP is a vector of booleans, MODE the effective step ('none, 'all or
'planned) and TEXT the decision line to log."
  (let* ((n (mcfg-layers c))
         (per-block (per-block-activation-bytes c t))
         (boundaries (* 4 (+ n 1) t (mcfg-hidden c)))
         (weights (base-device-bytes c base precision))
         (persistent (* 3 (tensor-bytes ad)))
         (override (getenv "SONICBOOM_TRAIN_MEM_MB"))
         (dev (device-memory-info))
         (free (car dev)))
    (case mode
      ((none)
       (values (make-vector n #t) 'none
               (format #f "none: monolithic (~,1f MiB saved per block, free ~a)"
                       (/ per-block 1048576.0)
                       (if free (format #f "~,1f MiB" (/ free 1048576.0))
                           "unavailable"))))
      ((all)
       (values (make-vector n #f) 'all
               (format #f "all: every block recomputed (~,1f MiB each)"
                       (/ per-block 1048576.0))))
      (else
       ;; The budget and the kept-block decision are the planner's
       ;; (boom_train_kept_blocks), the same one the inference pool uses.
       (call-with-values
        (lambda ()
          (train-kept-blocks free
                             (and override
                                  (* 1024 1024 (string->number override)))
                             weights persistent boundaries per-block n))
        (lambda (k all budget)
          (if all
              (values (make-vector n #f) 'all
                      "auto: no free-memory figure; every block recomputed")
              (let ((keep (let ((v (make-vector n #f)))
                            (do ((i (- n k) (+ i 1))) ((>= i n) v)
                              (vector-set! v i #t)))))
                (values keep
                        (cond ((= k 0) 'all)
                              ((= k n) 'none)
                              (else 'planned))
                        (format #f "auto: keep ~a/~a blocks (budget ~,1f MiB, weights ~,1f MiB, block ~,1f MiB, free ~,1f MiB)"
                                k n (/ budget 1048576.0) (/ weights 1048576.0)
                                (/ per-block 1048576.0)
                                (/ free 1048576.0)))))))))))

;; Device-resident training state. The step and validation graphs take
;; (base ad acc ...): ad is arg1, acc arg2. The optimizer takes
;; (ad acc ms vs s inv lr): arg0..arg3. Adapter leaf k lives in entry
;; "<group>.k"; the store is uploaded once and every graph reads and writes it
;; in place, so no parameter, accumulator or moment crosses PCIe per step.
(define (train-state-name input)
  (cond ((string-prefix? "arg1." input)
         (string-append "ad." (substring input 5)))
        ((string-prefix? "arg2." input)
         (string-append "acc." (substring input 5)))
        (else #f)))

(define (optimizer-state-name input)
  (cond ((string-prefix? "arg0." input)
         (string-append "ad." (substring input 5)))
        ((string-prefix? "arg1." input)
         (string-append "acc." (substring input 5)))
        ((string-prefix? "arg2." input)
         (string-append "ms." (substring input 5)))
        ((string-prefix? "arg3." input)
         (string-append "vs." (substring input 5)))
        (else #f)))

(define (train-state-leaf? name)
  (or (string-prefix? "arg1." name) (string-prefix? "arg2." name)))

(define (optimizer-state-leaf? name)
  (or (string-prefix? "arg0." name) (string-prefix? "arg1." name)
      (string-prefix? "arg2." name) (string-prefix? "arg3." name)))

(define (install-state! store prefix leaves)
  (for-each (lambda (leaf k)
              (let ((name (string-append prefix "." (number->string k)))
                    (v (leaf-value leaf)))
                (state-store-add! store name (ctensor-shape v))
                (state-store-write! store name v)))
            leaves (iota (length leaves))))

(define (sync-state-leaves! store prefix leaves)
  (for-each (lambda (leaf k)
              (set-leaf-value!
               leaf
               (state-store-read store
                                 (string-append prefix "." (number->string k)))))
            leaves (iota (length leaves))))

;; Returns (values total-labelled-tokens wall-start).
(define* (run-train c opts base ad ms vs s
                    #:key t row-cap shards-dir epochs grad-accum
                    rank alpha
                    peak-lr min-lr warmup-fraction max-steps
                    save-path save-every-epoch save-every-steps
                    checkpoint-mode precision weights)
  (unless (device-available?)
    (die "libsonicboom.so was built without CUDA; training needs the device"))
  ;; Every graph that reads the base list binds it from the one store, so the
  ;; model holds one resident copy instead of one per graph. All training
  ;; graphs likewise share one activation arena, sized to the largest graph's
  ;; need; they run one at a time, so their scratch can alias.
  (define arena (make-activation-arena))
  (define acc-leaves (fresh-leaves (make-accumulators (map leaf-value ad))))
  ;; One store holds the parameters (ad), accumulators (acc) and moments
  ;; (ms/vs) for the whole run; the step, validation and optimizer graphs all
  ;; bind their operands to it instead of carrying host copies.
  (define state (make-state-store))
  (install-state! state "ad" ad)
  (install-state! state "acc" acc-leaves)
  (install-state! state "ms" ms)
  (install-state! state "vs" vs)
  (format #t "state store: ~,1f MiB resident~%"
          (/ (state-store-bytes state) 1048576.0))
  (define executor (device-executor
                    #:precision precision
                    #:weights weights
                    #:weight-name (base-weight-name c)
                    #:arena arena
                    #:state state
                    #:state-name train-state-name))
  (define optimizer-executor (device-executor #:precision precision
                                              #:arena arena
                                              #:state state
                                              #:state-name optimizer-state-name))
  (define-values (keep step-mode plan-text)
    (plan-kept-blocks c t checkpoint-mode base ad precision))
  (define micro
    (trace-function
     (case step-mode
       ((none) (make-monolithic-micro-step c t))
       ((all) (make-checkpointed-micro-step c t))
       (else (make-planned-micro-step c t keep)))
     #:executor executor
     #:device-state train-state-leaf?))
  (define optimizer
    (trace-function (make-optimizer-step #:beta1 0.9 #:beta2 0.999
                                         #:eps 1e-8
                                         #:weight-decay (opt-number opts "weight-decay" 0.01)
                                         #:max-norm (opt-number opts "grad-clip" 1.0))
                    #:executor optimizer-executor
                    #:device-state optimizer-state-leaf?))
  ;; Parameters and moments are updated on the device; read them back before
  ;; anything saves or exports them.
  (define (sync-state!)
    (sync-state-leaves! state "ad" ad)
    (sync-state-leaves! state "ms" ms)
    (sync-state-leaves! state "vs" vs))
  (define (save-checkpoint! path)
    (sync-state!)
    (save-params! path (checkpoint-entries ad ms vs s)))
  (define (save-checkpoint-atomic! path)
    (sync-state!)
    (atomic-save! path (checkpoint-entries ad ms vs s)))
  (define causal (make-causal t))
  (define samples (read-split-samples shards-dir 'train t row-cap))
  (define plan (map (lambda (e) (shuffled-samples samples (+ (opt-integer opts "seed" 20261209) e)))
                    (iota epochs)))
  (define steps-per-epoch
    (map (lambda (v) (ceiling (/ (vector-length v) grad-accum))) plan))
  (define total (fold + 0 steps-per-epoch))
  (define done (- (step-ref s) 1))
  (define limit (min total (or max-steps total)))
  (define offsets
    (let loop ((ss steps-per-epoch) (acc 0) (out '()))
      (if (null? ss)
          (reverse out)
          (loop (cdr ss) (+ acc (car ss)) (cons acc out)))))
  (define epoch-dir (or save-every-epoch (parent-dir save-path)))
  (define best-path (string-append epoch-dir "/best.ckpt"))
  (define val-samples (read-split-samples shards-dir 'val t row-cap))
  (define have-val? (pair? val-samples))
  (define best +inf.0)
  (ensure-dir! epoch-dir)

  (define (run-macro! k e batch)
    (let* ((N (fold + 0 (map sample-n batch)))
           (inv (make-ctensor 'float32 '() (list (/ 1.0 N))))
           (lr-value (schedule-lr k total peak-lr min-lr warmup-fraction))
           (lr (make-ctensor 'float32 '() (list lr-value)))
           (ts (get-internal-real-time)))
      (let ((loss-sum
             (fold (lambda (smp sofar)
                     (let* ((cts (sample-ctensors t row-cap smp))
                            (weight (make-ctensor 'float32 '()
                                                  (list (exact->inexact
                                                         (sample-n smp))))))
                       (+ sofar
                          (* (ctensor-item
                              (apply micro
                                     (append (list base ad acc-leaves
                                                   (/ alpha rank) causal)
                                             cts (list weight))))
                             (sample-n smp)))))
                   0.0 batch)))
        (optimizer ad acc-leaves ms vs s inv lr)
        (let ((step-ms (/ (* 1000 (- (get-internal-real-time) ts))
                          internal-time-units-per-second)))
          (format #t "macro ~a/~a  epoch ~a  loss ~,6f  lr ~,3e  ~,1f ms~%"
                  k total (+ e 1) (/ loss-sum N) lr-value step-ms))
        (when (and save-every-steps (> save-every-steps 0)
                   (zero? (modulo k save-every-steps)))
          (save-checkpoint-atomic!
           (string-append (parent-dir save-path) "/latest.ckpt")))
        (values (/ loss-sum N) N))))

  (format #t "checkpoint plan: ~a~%" plan-text)
  (format #t "training step: ~a (~a), seq ~a, row cap ~a~%"
          (case step-mode
            ((none) "monolithic")
            ((all) "checkpointed")
            (else "planned keep/recompute"))
          precision t row-cap)
  (format #t "~a train samples, ~a macro-steps/epoch, plan ~a steps, resume at ~a, stop at ~a~%"
          (length samples) (car steps-per-epoch) total done limit)

  (let ((t0 (get-internal-real-time)))
    (let loop-e ((e 0) (tokens 0))
      (if (>= e epochs)
          (begin
            (format #t "planned steps complete~%")
            (let ((info (activation-arena-info arena)))
              (when (and (car info) (> (car info) 0))
                (format #t "activation arena: capacity ~,1f MiB, peak need ~,1f MiB~%"
                        (/ (car info) 1048576.0)
                        (/ (cdr info) 1048576.0))))
            (sync-state!)
            (values tokens t0))
          (let* ((v (list-ref plan e))
                 (S (list-ref steps-per-epoch e))
                 (offset (list-ref offsets e))
                 (start (max 0 (- done offset))))
            (let loop-i ((i start) (tokens tokens))
              (cond
               ((>= i S)
                (let ((completed (+ offset S)))
                  (when (> completed done)
                    (let ((path (string-append epoch-dir
                                               "/epoch-"
                                               (number->string (+ e 1))
                                               ".ckpt")))
                      (save-checkpoint! path)
                      (format #t "saved epoch-~a checkpoint to ~a~%"
                              (+ e 1) path))
                    (when have-val?
                      ;; The validation forward graph binds the same store the
                      ;; training graphs do, so it runs beside them with no
                      ;; eviction and no second copy of the base.
                      (let* ((r (val-loss c base ad executor (/ alpha rank) t row-cap
                                          val-samples))
                             (vl (/ (car r) (cadr r))))
                        (format #t "epoch ~a val loss ~,6f over ~a labelled tokens~%"
                                (+ e 1) vl (cadr r))
                        (when (< vl best)
                          (set! best vl)
                          (save-checkpoint! best-path)
                          (format #t "saved best checkpoint (val ~,6f) to ~a~%"
                                  vl best-path))))))
                (loop-e (+ e 1) tokens))
               ((> (+ offset i 1) limit)
                (format #t "stopped after ~a macro-steps~%" limit)
                (sync-state!)
                (values tokens t0))
               (else
                (let* ((lo (* i grad-accum))
                       (hi (min (vector-length v) (+ lo grad-accum)))
                       (batch (map (lambda (j) (vector-ref v j))
                                   (iota (- hi lo) lo))))
                  (call-with-values
                      (lambda () (run-macro! (+ offset i 1) e batch))
                    (lambda (loss n)
                      (loop-i (+ i 1) (+ tokens n)))))))))))))

(define (sample-n s) (vector-ref s 4))

(define (val-loss c base ad executor scale t row-cap samples)
  (define validate (trace-function (make-validation-step c t)
                                   #:executor executor))
  (define causal (make-causal t))
  (define total-sum 0.0)
  (define total-n 0)
  (let loop ((ss samples))
    (if (null? ss)
        (list total-sum total-n)
        (let* ((smp (car ss))
               (cts (sample-ctensors t row-cap smp))
               (loss (ctensor-item (apply validate
                                          (append (list base ad scale causal) cts))))
               (n (sample-n smp)))
          (set! total-sum (+ total-sum (* loss n)))
          (set! total-n (+ total-n n))
          (loop (cdr ss))))))

;; boom_classify_train_config as a native-layout bytevector (x86-64; see
;; capi.h): struct_size, 5 string pointers, lora_rank/alpha, epochs, batch,
;; grad_accum, lr, weight_decay, grad_clip, seed, max_tokens, use_cuda, pad.
(define (make-classify-config-bv model-ptr labels-ptr train-ptr calib-ptr
                                 out-ptr rank alpha epochs batch grad-accum
                                 lr weight-decay grad-clip seed max-tokens cuda)
  (let ((bv (make-bytevector 136 0)))
    (bytevector-u64-native-set! bv 0 136)
    (bytevector-u64-native-set! bv 8 (pointer-address model-ptr))
    (bytevector-u64-native-set! bv 16
                                (if labels-ptr (pointer-address labels-ptr) 0))
    (bytevector-u64-native-set! bv 24 (pointer-address train-ptr))
    (bytevector-u64-native-set! bv 32
                                (if calib-ptr (pointer-address calib-ptr) 0))
    (bytevector-u64-native-set! bv 40 (pointer-address out-ptr))
    (bytevector-s64-native-set! bv 48 rank)
    (bytevector-ieee-double-native-set! bv 56 alpha)
    (bytevector-s64-native-set! bv 64 epochs)
    (bytevector-s64-native-set! bv 72 batch)
    (bytevector-s64-native-set! bv 80 grad-accum)
    (bytevector-ieee-double-native-set! bv 88 lr)
    (bytevector-ieee-double-native-set! bv 96 weight-decay)
    (bytevector-ieee-double-native-set! bv 104 grad-clip)
    (bytevector-s64-native-set! bv 112 seed)
    (bytevector-s64-native-set! bv 120 max-tokens)
    (bytevector-s32-native-set! bv 128 (if cuda 1 0))
    (bytevector-s32-native-set! bv 132 0)
    bv))

(define (run-classify opts)
  (let* ((model (require-option opts "model" "XLM-R model directory"))
         (train-data (require-option opts "train-data" "training JSONL"))
         (out (require-option opts "out" "output model directory"))
         (labels (opt-string opts "labels" #f))
         (calib (opt-string opts "calib-data" #f))
         (device (opt-string opts "device" "cpu"))
         (rank (opt-integer opts "lora-rank" 8))
         (alpha (opt-number opts "lora-alpha" 16.0))
         (epochs (opt-integer opts "epochs" 3))
         (batch (opt-integer opts "batch" 4))
         (grad-accum (opt-integer opts "grad-accum" 4))
         (lr (opt-number opts "lr" 2e-4))
         (weight-decay (opt-number opts "weight-decay" 0.01))
         (grad-clip (opt-number opts "grad-clip" 1.0))
         (seed (opt-integer opts "seed" 42))
         (max-tokens (opt-integer opts "max-tokens" 0)))
    (unless (member device '("cuda" "cpu"))
      (die "--device must be cuda or cpu (got ~a)" device))
    (unless (> rank 0) (die "--lora-rank must be positive"))
    (unless (and (> alpha 0) (> lr 0) (> weight-decay 0) (> grad-clip 0))
      (die "--lora-alpha, --lr, --weight-decay and --grad-clip must be positive"))
    (unless (and (>= epochs 1) (>= batch 1) (>= grad-accum 1))
      (die "--epochs, --batch and --grad-accum must be at least 1"))
    (unless (file-exists? model)
      (die "model directory does not exist: ~a" model))
    (unless (file-exists? train-data)
      (die "training data does not exist: ~a" train-data))
    (when (and calib (not (file-exists? calib)))
      (die "calibration data does not exist: ~a" calib))
    (let* ((model-ptr (string->pointer model))
           (labels-ptr (and labels (string->pointer labels)))
           (train-ptr (string->pointer train-data))
           (calib-ptr (and calib (string->pointer calib)))
           (out-ptr (string->pointer out))
           (cfg (make-classify-config-bv model-ptr labels-ptr train-ptr
                                         calib-ptr out-ptr rank
                                         (exact->inexact alpha) epochs batch
                                         grad-accum (exact->inexact lr)
                                         (exact->inexact weight-decay)
                                         (exact->inexact grad-clip) seed
                                         max-tokens (string=? device "cuda")))
           (stats (make-bytevector 64 0))
           (err-slot (make-slot)))
      (bytevector-u64-native-set! stats 0 64)
      (let ((st ((proc 'boom_classify_train_run)
                 (bytevector->pointer cfg)
                 (bytevector->pointer stats)
                 (slot-ptr err-slot))))
        (sb-check! st err-slot "boom train --task classify")
        (let ((steps (bytevector-s64-native-ref stats 8))
              (micro (bytevector-s64-native-ref stats 16))
              (first (bytevector-ieee-double-native-ref stats 24))
              (final (bytevector-ieee-double-native-ref stats 32))
              (secs (bytevector-ieee-double-native-ref stats 40))
              (peak (bytevector-u64-native-ref stats 48))
              (cuda (bytevector-s32-native-ref stats 56)))
          (format #t
                  "classify train: ~a steps (~a micro), loss ~,6f -> ~,6f, wall ~,2f s, peak ~,1f MiB device (~a), wrote ~a~%"
                  steps micro first final secs
                  (/ (exact->inexact peak) (* 1024.0 1024.0))
                  (if (= cuda 1) "CUDA" "CPU") out))))))

;; boom_qlora_train_config as a native-layout bytevector (x86-64; see
;; capi.h): struct_size, 8 string pointers, rank/alpha, epochs, max_steps,
;; grad_accum, lr, min_lr, warmup, weight_decay, grad_clip, seed,
;; save_every_steps, use_cuda, backend (176 bytes).
(define (qlora-backend-code device)
  (cond ((string=? device "auto") 1)
        ((string=? device "cpu") 2)
        ((string=? device "cuda") 3)
        ((string=? device "vulkan") 4)
        (else (die "--device must be auto, cuda, vulkan or cpu (got ~a)"
                   device))))

(define (make-qlora-config-bv p-model p-shards p-save p-save-epoch p-resume
                              p-merged p-adapter p-ckpt
                              rank alpha epochs max-steps grad-accum
                              lr min-lr warmup weight-decay grad-clip
                              seed save-every-steps cuda backend)
  (define (addr p) (if p (pointer-address p) 0))
  (let ((bv (make-bytevector 176 0)))
    (bytevector-u64-native-set! bv 0 176)
    (bytevector-u64-native-set! bv 8 (addr p-model))
    (bytevector-u64-native-set! bv 16 (addr p-shards))
    (bytevector-u64-native-set! bv 24 (addr p-save))
    (bytevector-u64-native-set! bv 32 (addr p-save-epoch))
    (bytevector-u64-native-set! bv 40 (addr p-resume))
    (bytevector-u64-native-set! bv 48 (addr p-merged))
    (bytevector-u64-native-set! bv 56 (addr p-adapter))
    (bytevector-u64-native-set! bv 64 (addr p-ckpt))
    (bytevector-s64-native-set! bv 72 rank)
    (bytevector-ieee-double-native-set! bv 80 alpha)
    (bytevector-s64-native-set! bv 88 epochs)
    (bytevector-s64-native-set! bv 96 max-steps)
    (bytevector-s64-native-set! bv 104 grad-accum)
    (bytevector-ieee-double-native-set! bv 112 lr)
    (bytevector-ieee-double-native-set! bv 120 min-lr)
    (bytevector-ieee-double-native-set! bv 128 warmup)
    (bytevector-ieee-double-native-set! bv 136 weight-decay)
    (bytevector-ieee-double-native-set! bv 144 grad-clip)
    (bytevector-s64-native-set! bv 152 seed)
    (bytevector-s64-native-set! bv 160 save-every-steps)
    (bytevector-s32-native-set! bv 168 (if cuda 1 0))
    (bytevector-s32-native-set! bv 172 backend)
    bv))

(define (run-qlora opts)
  (let* ((model-path (require-option opts "model" "quantized GGUF model"))
         (shards-dir (require-option opts "shards" "shard directory"))
         (lora (parse-lora (opt-string opts "lora" "r=8,alpha=16")))
         (rank (car lora))
         (alpha (cadr lora))
         (epochs (opt-integer opts "epochs" 3))
         (grad-accum (opt-integer opts "grad-accum" 8))
         (lr (opt-number opts "lr" 2e-4))
         (min-lr (opt-number opts "min-lr" 1e-5))
         (warmup (opt-number opts "warmup" 0.05))
         (weight-decay (opt-number opts "weight-decay" 0.01))
         (grad-clip (opt-number opts "grad-clip" 1.0))
         (seed (opt-integer opts "seed" 20261209))
         (steps-opt (opt-number opts "steps" (opt-number opts "max-steps" #f)))
         (max-steps (if steps-opt (inexact->exact steps-opt) 0))
         (save-path (opt-string opts "save" "boom-final.ckpt"))
         (save-every-epoch (opt-string opts "save-every-epoch" #f))
         (save-every-steps (opt-integer opts "save-every-steps" 0))
         (resume-path (opt-string opts "resume" #f))
         (export-merged (opt-string opts "export-merged" #f))
         (export-adapter (opt-string opts "export-adapter" #f))
         (checkpoint-mode (parse-checkpoint-mode opts))
         (device (opt-string opts "device" "auto")))
    (unless (string-suffix? ".gguf" model-path)
      (die "QLoRA base model must be a quantized .gguf file: ~a" model-path))
    (unless (and (file-exists? model-path)
                 (not (file-is-directory? model-path)))
      (die "model file does not exist: ~a" model-path))
    (unless (file-exists? (string-append shards-dir "/manifest.txt"))
      (die "~a has no manifest.txt" shards-dir))
    (unless (member device '("auto" "cuda" "vulkan" "cpu"))
      (die "--device must be auto, cuda, vulkan or cpu (got ~a)" device))
    (unless (and (>= epochs 1) (>= grad-accum 1))
      (die "--epochs and --grad-accum must be at least 1"))
    (unless (and (> lr 0) (> min-lr 0) (>= warmup 0) (<= warmup 1)
                 (> weight-decay 0) (> grad-clip 0))
      (die "learning-rate and regularization options are out of range"))
    (unless (>= max-steps 0)
      (die "--steps must be non-negative"))
    (when (eq? checkpoint-mode 'none)
      (die "QLoRA recomputes every block during backward; --checkpoint none is not supported"))
    (let* ((ckpt-str (symbol->string checkpoint-mode))
           (p-model (string->pointer model-path))
           (p-shards (string->pointer shards-dir))
           (p-save (string->pointer save-path))
           (p-save-epoch
            (and save-every-epoch (string->pointer save-every-epoch)))
           (p-resume (and resume-path (string->pointer resume-path)))
           (p-merged (and export-merged (string->pointer export-merged)))
           (p-adapter (and export-adapter (string->pointer export-adapter)))
           (p-ckpt (string->pointer ckpt-str))
           (keep (list model-path shards-dir save-path save-every-epoch
                       resume-path export-merged export-adapter ckpt-str
                       p-model p-shards p-save p-save-epoch p-resume p-merged
                       p-adapter p-ckpt))
           (cfg (make-qlora-config-bv p-model p-shards p-save p-save-epoch
                                      p-resume p-merged p-adapter p-ckpt
                                      rank (exact->inexact alpha) epochs
                                      max-steps grad-accum
                                      (exact->inexact lr)
                                      (exact->inexact min-lr)
                                      (exact->inexact warmup)
                                      (exact->inexact weight-decay)
                                      (exact->inexact grad-clip) seed
                                      save-every-steps
                                      (member device '("auto" "cuda"))
                                      (qlora-backend-code device)))
           (stats (make-bytevector 88 0))
           (err-slot (make-slot)))
      (bytevector-u64-native-set! stats 0 88)
      (let ((st ((proc 'boom_qlora_train_run)
                 (bytevector->pointer cfg)
                 (bytevector->pointer stats)
                 (slot-ptr err-slot))))
        (sb-check! st err-slot "boom train (qlora)")
        (let ((steps (bytevector-s64-native-ref stats 8))
              (micro (bytevector-s64-native-ref stats 16))
              (labelled (bytevector-s64-native-ref stats 24))
              (first (bytevector-ieee-double-native-ref stats 32))
              (final (bytevector-ieee-double-native-ref stats 40))
              (secs (bytevector-ieee-double-native-ref stats 48))
              (peak (bytevector-s64-native-ref stats 56))
              (total (bytevector-s64-native-ref stats 64))
              (final-step (bytevector-s64-native-ref stats 72))
              (backend (bytevector-s32-native-ref stats 84)))
          (if (and keep (< (length keep) 0)) (error "unreachable"))
          (format #t
                  "qlora train: ~a steps (~a micro, ~a labelled tokens), loss ~,6f -> ~,6f, wall ~,1f s, peak ~,1f of ~,1f MiB device (~a), step ~a~%"
                  steps micro labelled first final secs
                  (/ (exact->inexact peak) (* 1024.0 1024.0))
                  (/ (exact->inexact total) (* 1024.0 1024.0))
                  (cond ((= backend 1) "CUDA")
                        ((= backend 2) "Vulkan")
                        (else "CPU"))
                  final-step))))))

(define (run argv)
  "Run the train subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "train")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let ((task (opt-string opts "task" "lm")))
        (cond
         ((string=? task "classify") (run-classify opts))
         ((string=? task "lm") #t)
         (else (die "--task must be lm or classify (got ~a)" task))))
      (when (string=? (opt-string opts "task" "lm") "classify")
        ;; run-classify already handled everything.
        (exit 0))
      (let* ((pre-model (require-option opts "model" "safetensors, directory or GGUF"))
             (qlora? (or (opt-value opts "qlora")
                         (and (string-suffix? ".gguf" pre-model)
                              (file-exists? pre-model)
                              (not (file-is-directory? pre-model))))))
        (when qlora?
          (run-qlora opts)
          (exit 0)))
      (let* ((model-path (require-option opts "model" "safetensors or directory"))
             (shards-dir (require-option opts "shards" "shard directory"))
             (def-path (opt-string opts "def" #f))
             (gguf-path (opt-string opts "gguf" #f))
             (epochs (opt-integer opts "epochs" 3))
             (max-steps (opt-number opts "steps" (opt-number opts "max-steps" #f)))
             (grad-accum (opt-integer opts "grad-accum" 8))
             (save-path (opt-string opts "save" "boom-final.ckpt"))
             (save-every-epoch (opt-string opts "save-every-epoch" #f))
             (save-every-steps (opt-integer opts "save-every-steps" 0))
             (resume-path (opt-string opts "resume" #f))
             (export-merged (opt-string opts "export-merged" #f))
             (dtype-name (opt-string opts "dtype" #f))
             (export-adapter (opt-string opts "export-adapter" #f))
             (precision-name (opt-string opts "precision" "tf32"))
             (checkpoint-mode (parse-checkpoint-mode opts))
             (lora (parse-lora (opt-string opts "lora" "r=16,alpha=32")))
             (rank (car lora))
             (alpha (cadr lora)))
        (unless (member precision-name '("tf32" "strict"))
          (die "--precision must be tf32 or strict"))
        (unless (>= epochs 1) (die "--epochs must be at least 1"))
        (unless (>= grad-accum 1) (die "--grad-accum must be at least 1"))
        (let* ((c (load-mcfg model-path #:def-path def-path #:gguf-path gguf-path))
               (export-dtype
                (parse-dtype (or dtype-name
                                 (if (eq? (mcfg-storage-dtype c) 'bf16)
                                     "bf16" "f32"))))
               (manifest (read-manifest (string-append shards-dir "/manifest.txt")))
               (train-entries (filter (lambda (e) (eq? (car e) 'train)) manifest)))
          (unless (pair? train-entries)
            (die "~a has no train split" shards-dir))
          (let* ((t (apply max (map cadr train-entries)))
                 (row-cap (apply max (map cadddr train-entries)))
                 (bs (call-with-values (lambda () (open-base c)) list))
                 (store (car bs))
                 (base (cadr bs))
                 (ad0 (make-adapters c rank))
                 (ad (fresh-leaves ad0))
                 (ms (fresh-leaves (make-moments ad0)))
                 (vs (fresh-leaves (make-moments ad0)))
                 (s (make-leaf (make-step))))
            (when resume-path
              (let ((a0 (assoc "a0" (read-checkpoint-shapes resume-path))))
                (unless a0
                  (die "~a has no adapter entry 'a0'" resume-path))
                (unless (= rank (cadr (cdr a0)))
                  (die "~a holds a rank-~a adapter but --lora says rank ~a"
                       resume-path (cadr (cdr a0)) rank)))
              (load-checkpoint! resume-path ad ms vs s))
            (format #t "base: ~a tensors, adapters: ~a leaves (rank ~a, alpha ~a, scale ~a), params ~,2f M~%"
                    (length base) (length ad) rank alpha (/ alpha rank)
                    (/ (fold + 0 (map (lambda (p)
                                        (shape-numel (ctensor-shape
                                                      (leaf-value p))))
                                      ad))
                       1e6))
            (set! current-command "train")
            (call-with-values
                (lambda ()
                  (run-train c opts base ad ms vs s
                             #:t t #:row-cap row-cap
                             #:shards-dir shards-dir
                             #:epochs epochs
                             #:grad-accum grad-accum
                             #:rank rank
                             #:alpha alpha
                             #:peak-lr (opt-number opts "lr" 2e-4)
                             #:min-lr (opt-number opts "min-lr" 1e-5)
                             #:warmup-fraction (opt-number opts "warmup" 0.05)
                             #:max-steps (and max-steps
                                              (inexact->exact max-steps))
                             #:save-path save-path
                             #:save-every-epoch save-every-epoch
                             #:save-every-steps save-every-steps
                             #:checkpoint-mode checkpoint-mode
                             #:precision (string->symbol precision-name)
                             #:weights store))
              (lambda (tokens t0)
                (ensure-dir! (parent-dir save-path))
                (save-params! save-path (checkpoint-entries ad ms vs s))
                (format #t "saved step-~a checkpoint to ~a~%"
                        (- (step-ref s) 1) save-path)
                (when export-adapter
                  (write-adapter! c ad rank alpha export-adapter))
                (when export-merged
                  (write-merged! c base ad export-merged rank alpha
                                 #:dtype export-dtype #:store store))
                (let ((wall (seconds t0)))
                  (format #t "wall ~,1f s, labelled tokens this run ~a, tokens/s ~,1f, step leaf ~a~%"
                          wall tokens (/ (* 1.0 tokens) (max wall 1e-9))
                          (step-ref s)))))))))))
