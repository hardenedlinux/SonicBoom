;;; SonicBoom — tracing prototype: GPU executor for training graphs
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; An executor for (sonicboom trace tracer) that runs each cached segment on
;;; the GPU through the C ABI:
;;;
;;;   S-Expr text → boom_parse → boom_compile_device
;;;     → Blade → Boom IR → Training passes → per-node CUDA kernels
;;;     → boom_run_multi
;;;
;;; The executable is compiled once per distinct text and cached, so every
;;; later call of the traced function reuses the same device buffers and the
;;; same compiled plan. Inputs and outputs are bound by name: the tracer names
;;; every tensor argument, and the device graph keeps those names. The
;;; interpreter in (sonicboom trace interp) is the reference this executes
;;; against.
;;;
;;; Ownership: a cached segment owns its native boom_executable. A caller that
;;; looks one up receives a borrowed Scheme reference to the segment. A lost
;;; compile race drops the duplicate; either way the native executable stays
;;; alive for as long as any caller still holds the segment, and is released by
;;; a guardian once the last reference is gone. Runs of one segment are
;;; serialized by a per-segment mutex, because the device graph owns one set of
;;; device buffers; different segments still run in parallel.

(define-module (sonicboom trace device)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-9)
  #:use-module (ice-9 match)
  #:use-module (ice-9 threads)
  #:use-module (rnrs bytevectors)
  #:use-module (system foreign)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom trace tensor)
  #:export (device-available? device-memory-info train-kept-blocks device-executor
            run-device-executable
            make-activation-arena activation-arena-info free-activation-arena
            make-state-store state-store? state-store-add! state-store-write!
            state-store-read state-store-bytes state-store-pack!
            state-store-adamw! free-state-store
            device-segment-memory-stats compiled-device-memory-stats
            compiled-device-segments evict-device-cache!))

;;; --- dtype mapping ----------------------------------------------------------

(define %dtype-by-code
  '((0 . float32) (1 . float16) (2 . bfloat16) (3 . float64)
    (4 . int8) (5 . uint8) (6 . int16) (7 . int32) (8 . int64) (9 . bool)))

(define (dtype-name code)
  (or (assq-ref %dtype-by-code code)
      (error "sonicboom-device: unknown boom_dtype code" code)))

(define (dtype-size dtype)
  (case dtype
    ((float64 int64) 8)
    ((float32 int32) 4)
    ((float16 bfloat16 int16) 2)
    ((int8 uint8 bool) 1)
    (else (error "sonicboom-device: unsupported dtype" dtype))))

;;; --- native calls -----------------------------------------------------------

(define (u64-slot) (make-bytevector 8 0))
(define (u64-ref bv) (bytevector-u64-native-ref bv 0))
(define (u64-set! bv i x) (bytevector-u64-native-set! bv i x))

(define (fail who err-slot)
  (let ((msg (capture-error err-slot)))
    (error who (if (string-null? msg) "unknown C ABI error" msg))))

(define (device-available?)
  "True when the loaded libsonicboom.so has CUDA and can run a device graph.

Returns: a boolean.
Example:
  (use-modules (sonicboom trace device))
  (boolean? (device-available?))
  => #t
PyTorch: none
Note: a CPU-only build returns #f."
  (and (libsonicboom-available?)
       (let ((cuda (assq-ref (build-info) 'cuda)))
         (and cuda (eq? (assq-ref cuda 'enabled) #t)))))

;;; --- introspection ----------------------------------------------------------

(define (query-info exe index direction)
  "Descriptor (name dtype shape num-bytes) of input/output INDEX."
  (let* ((info (if (eq? direction 'in) 'boom_input_info_at 'boom_output_info_at))
         (named (if (eq? direction 'in) 'boom_input_name_at 'boom_output_name_at))
         (dtype-bv (make-bytevector 4 0))
         (rank-bv (make-bytevector 8 0))
         (dims-slot (make-slot))
         (bytes-bv (u64-slot))
         (name-slot (make-slot))
         (st ((proc info) exe index (bytevector->pointer dtype-bv)
              (bytevector->pointer rank-bv) (slot-ptr dims-slot)
              (bytevector->pointer bytes-bv))))
    (unless (sb-status-ok? st)
      (error "sonicboom-device: introspection failed" st))
    (let* ((dtype (dtype-name (bytevector-s32-native-ref dtype-bv 0)))
           (rank (bytevector-s64-native-ref rank-bv 0))
           (dims (slot-ref dims-slot))
           (shape
            (if (= rank 0) '()
                (let ((bv (pointer->bytevector dims (* 8 rank))))
                  (do ((i 0 (+ i 1)) (acc '()))
                      ((= i rank) (reverse acc))
                    (set! acc (cons (bytevector-s64-native-ref bv (* 8 i)) acc))))))
           (st ((proc named) exe index (slot-ptr name-slot))))
      (unless (sb-status-ok? st)
        (error "sonicboom-device: name introspection failed" st))
      (let ((p (slot-ref name-slot)))
        (list (if (null-pointer? p) #f (pointer->string p))
              dtype shape (u64-ref bytes-bv))))))

(define (query-count exe direction)
  (let* ((bv (u64-slot))
         (st ((proc (if (eq? direction 'in) 'boom_input_count 'boom_output_count))
              exe (bytevector->pointer bv))))
    (unless (sb-status-ok? st)
      (error "sonicboom-device: count introspection failed" st))
    (u64-ref bv)))

(define (query-resident exe index)
  "True when the graph updates input INDEX in place on the device."
  (let ((bv (make-bytevector 4 0))
        (err-slot (make-slot)))
    (let ((st ((proc 'boom_input_is_resident) exe index
               (bytevector->pointer bv) (slot-ptr err-slot))))
      (unless (sb-status-ok? st)
        (fail "sonicboom-device: residency introspection failed" err-slot))
      (not (zero? (bytevector-s32-native-ref bv 0))))))

;;; --- compile (cached per text) ----------------------------------------------

;; A compiled device graph. The record owns the native handle EXE. INPUTS,
;; OUTPUTS and RESIDENT? describe the binding contract; STATE is (uploaded? .
;; snapshot), a mutable pair: UPLOADED? records that the device holds this
;; segment's resident inputs and SNAPSHOT holds, per resident input, the bytes
;; of the value the device held after the last run (the input's own bytes for an
;; input the graph does not update). A call whose resident bytes differ from the
;; snapshot is running on a different head state; see run-device-executable.
;;
;; LOCK serializes every use of the native handle (a device graph owns one set
;; of device buffers) and the STATE update. FREED? is claimed by whoever
;; releases the handle first, so a duplicate compile dropped during insertion
;; and the guardian's later reap cannot double-free.
(define-record-type <device-segment>
  (%make-device-segment exe inputs outputs resident pinned bound weights arena
                        state text precision lock freed)
  device-segment?
  (exe device-segment-exe)
  (inputs device-segment-inputs)
  (outputs device-segment-outputs)
  (resident device-segment-resident)
  (pinned device-segment-pinned)
  (bound device-segment-bound)
  (weights device-segment-weights)
  (arena device-segment-arena)
  (state device-segment-state)
  (text device-segment-text)
  (precision device-segment-precision)
  (lock device-segment-lock)
  (freed device-segment-freed? set-device-segment-freed!))

;; Alist text -> segment, compared with `equal?` so the same emitted text
;; shares one compiled graph. A traced function has a handful of segments, so
;; a list is the right size. The alist is only ever read or replaced under
;; %segments-lock, and no native work happens while that lock is held.
(define %segments '())
(define %segments-lock (make-mutex))

;; Evicted segments are released only when nothing can reach them any more.
;; The guardian holds a weak reference; reap-device-segments! drains the ones
;; the GC has collected and frees their handles. This is the same ownership
;; rule as (sonicboom executable): a cache eviction never invalidates a handle
;; a caller still holds.
(define %segment-guardian (make-guardian))
(define %segment-reap-lock (make-mutex))

(define (release-device-segment! seg)
  "Release SEG's native handle once. Idempotent: the loser of a double release
observes the claimed flag and does nothing."
  (unless (device-segment-freed? seg)
    (set-device-segment-freed! seg #t)
    (let ((p (device-segment-exe seg)))
      (unless (null-pointer? p)
        ((proc 'boom_executable_free) p)))))

(define (reap-device-segments!)
  "Release every evicted segment the GC has collected. Returns the count."
  (let ((n 0))
    (with-mutex %segment-reap-lock
      (let loop ()
        (let ((dead (%segment-guardian)))
          (cond ((or (not dead) (null? dead)) n)
                (else
                 (release-device-segment! dead)
                 (set! n (+ n 1))
                 (loop))))))))

(define (compiled-device-segments)
  "How many distinct segment texts have been compiled for the GPU.

Returns: a non-negative integer.
Example:
  (use-modules (sonicboom trace device))
  (integer? (compiled-device-segments))
  => #t
PyTorch: none"
  (lock-mutex %segments-lock)
  (let ((n (length %segments)))
    (unlock-mutex %segments-lock)
    n))

(define (device-segment-memory-stats seg)
  "The device memory SEG's graph holds, in bytes, by what it is for.

Returns: an alist ((activation . n) (weights . n) (scratch . n) (total . n)).
Weights bound from a store belong to the store, so every graph bound to the
same store reports them; count the store once.
PyTorch: none"
  (let ((stats (make-bytevector 32 0))
        (err-slot (make-slot)))
    (unless (sb-status-ok? ((proc 'boom_executable_memory_stats)
                            (device-segment-exe seg)
                            (bytevector->pointer stats) (slot-ptr err-slot)))
      (fail "sonicboom-device: memory stats query failed" err-slot))
    (list (cons 'activation (bytevector-u64-native-ref stats 0))
          (cons 'weights (bytevector-u64-native-ref stats 8))
          (cons 'scratch (bytevector-u64-native-ref stats 16))
          (cons 'total (bytevector-u64-native-ref stats 24)))))

(define (compiled-device-memory-stats)
  "Per cached device graph, its memory statistics, in compile order.

Each entry is an alist: `precision', `chars' (the emitted text)
and the fields `device-segment-memory-stats' reports.
PyTorch: none"
  (lock-mutex %segments-lock)
  (let ((segs (map cdr %segments)))
    (unlock-mutex %segments-lock)
    (map (lambda (seg)
           (append (list (cons 'precision (device-segment-precision seg))
                         (cons 'chars (string-length (device-segment-text seg))))
                   (device-segment-memory-stats seg)))
         segs)))

(define (evict-device-cache!)
  "Release every cached compiled device graph and empty the cache.

A traced function whose graph was evicted recompiles it on its next call, so
callers keep working. Training, validation and export do not need it: their
graphs share one weight store and one activation arena. It remains a way for
other callers to bound device memory when graphs that will not run again hold
per-graph buffers. Do not call while a run is in flight.

Returns: the number of graphs released.
Example:
  (use-modules (sonicboom trace device))
  (integer? (evict-device-cache!))
  => #t
PyTorch: none
Note: a graph compiled with a weight store bound (see `device-executor`)
holds no base copy of its own; a graph that pins instead holds one per graph,
so freeing graphs that will not be used again is worth several hundred MiB
each."
  (lock-mutex %segments-lock)
  (let ((segs %segments))
    (set! %segments '())
    (unlock-mutex %segments-lock)
    (for-each (lambda (p) (release-device-segment! (cdr p))) segs)
    (length segs)))

(define (precision-code precision)
  (case precision
    ((strict) 0)
    ((tf32) 1)
    (else (error "sonicboom-device: unknown precision" precision))))

;;; --- shared activation arena ------------------------------------------------

(define (make-activation-arena)
  "Create the shared activation arena a model's training graphs compile into.

One allocation serves every graph (the step, a validation forward, export
checks); each addresses its slots from offset 0 because only one runs at a
time. Returns the native handle for `device-executor` #:arena; release it with
free-activation-arena when the run ends (cached graphs keep the arena alive
until they are released).

Returns: a foreign pointer (the boom_activation_arena handle).
Example:
  (use-modules (sonicboom trace device))
  (pointer? (make-activation-arena))
  => #t
PyTorch: none"
  (let ((out (make-slot))
        (err-slot (make-slot)))
    (let ((st ((proc 'boom_activation_arena_create) (slot-ptr out)
               (slot-ptr err-slot))))
      (unless (sb-status-ok? st)
        (fail "sonicboom-device: cannot create the activation arena" err-slot)))
    (slot-ref out)))

(define (device-memory-info)
  "Return the device's (free . total) bytes, or (#f . #f) when unavailable.

The free figure is what a plan may spend; `boom train --checkpoint auto'
sizes its activation budget from it.
Returns: a pair of exact byte counts, or (#f . #f).
PyTorch: none"
  (let ((free (u64-slot))
        (total (u64-slot))
        (err-slot (make-slot)))
    (let ((st ((proc 'boom_device_memory_info) (bytevector->pointer free)
               (bytevector->pointer total) (slot-ptr err-slot))))
      (if (sb-status-ok? st)
          (cons (u64-ref free) (u64-ref total))
          (cons #f #f)))))

(define (train-kept-blocks free override weights persistent boundaries
                           per-block n-layers)
  "The planner's kept-block decision for a training activation budget.

One call to the planner every device-memory plan uses (C ABI
boom_train_kept_blocks), so `boom train --checkpoint auto' and the inference
pool cannot disagree about what a device holds.

Args:
  free: live free device bytes, or #f when unavailable.
  override: SONICBOOM_TRAIN_MEM_MB in bytes, or #f when unset.
  weights: the frozen base weights in bytes.
  persistent: the persistent state in bytes (adapter, accumulator, moments).
  boundaries: the per-segment boundary bytes.
  per-block: one block's saved activation bytes.
  n-layers: the number of blocks.
Returns: (values KEEP ALL BUDGET-BYTES); KEEP trailing blocks keep their
activations, ALL is #t when no budget figure exists (recompute everything).
PyTorch: none"
  (let ((keep (make-bytevector 4 0))
        (all (make-bytevector 4 0))
        (budget (make-bytevector 8 0))
        (err-slot (make-slot)))
    (let ((st ((proc 'boom_train_kept_blocks)
               (if free 1 0) (or free 0)
               (if override 1 0) (or override 0)
               weights persistent boundaries per-block n-layers
               (bytevector->pointer keep) (bytevector->pointer all)
               (bytevector->pointer budget) (slot-ptr err-slot))))
      (unless (sb-status-ok? st)
        (fail "sonicboom-device: training memory plan failed" err-slot))
      (values (bytevector-u32-native-ref keep 0)
              (not (zero? (bytevector-s32-native-ref all 0)))
              (bytevector-ieee-double-native-ref budget 0)))))

(define (activation-arena-info arena)
  "The arena's (capacity . peak-need) in bytes, or (#f . #f) without one.
PyTorch: none"
  (if arena
      (let ((cap (u64-slot))
            (peak (u64-slot))
            (err-slot (make-slot)))
        (let ((st ((proc 'boom_activation_arena_info) arena
                   (bytevector->pointer cap) (bytevector->pointer peak)
                   (slot-ptr err-slot))))
          (unless (sb-status-ok? st)
            (fail "sonicboom-device: arena query failed" err-slot)))
        (cons (u64-ref cap) (u64-ref peak)))
      (cons #f #f)))

(define (free-activation-arena arena)
  "Drop this handle's reference to the activation arena ARENA.

Graphs compiled into the arena keep it alive until they are released.
PyTorch: none"
  (unless (null-pointer? arena)
    ((proc 'boom_activation_arena_free) arena))
  (if #f #f))

;;; --- training state store ---------------------------------------------------

;; Device-resident training state: parameters, gradient accumulators, moments.
;;
;; One store per training run; every graph the run compiles binds its
;; parameter/accumulator/moment inputs to the store's copy, so the step never
;; uploads or downloads them. ENTRIES is (name . shape), used to validate a
;; write and to shape a read.
(define-record-type <state-store>
  (%make-state-store handle entries freed?)
  state-store?
  (handle state-store-handle)
  (entries state-store-entries set-state-store-entries!)
  (freed? state-store-freed? set-state-store-freed!))

(define (s64-array xs)
  (let ((bv (make-bytevector (* 8 (length xs)) 0)))
    (for-each (lambda (x i) (bytevector-s64-native-set! bv (* 8 i) x))
              xs (iota (length xs)))
    bv))

(define (make-state-store)
  "Create the device store a training run keeps its state in.

Every entry is a float32 tensor the graphs read and write in place; the run
binds a graph input to an entry with `device-executor` #:state/#:state-name.
Release the store with `free-state-store` when the run ends (executables that
bound it keep its memory alive until they are released).

Returns: a state store.
Example:
  (use-modules (sonicboom trace device))
  (state-store? (make-state-store))
  => #t
PyTorch: none
Note: the store is single-threaded, like the graphs that bind it."
  (let ((out (make-slot))
        (err-slot (make-slot)))
    (let ((st ((proc 'boom_state_store_create) (slot-ptr out)
               (slot-ptr err-slot))))
      (unless (sb-status-ok? st)
        (fail "sonicboom-device: cannot create the state store" err-slot)))
    (%make-state-store (slot-ref out) '() #f)))

(define (state-store-add! store name shape)
  "Add entry NAME with SHAPE to STORE, zero-filled on the device.
Returns: STORE.
PyTorch: none"
  (when (state-store-freed? store)
    (error "sonicboom-device: the state store has been released"))
  (when (assoc name (state-store-entries store))
    (error "sonicboom-device: duplicate state entry" name))
  (let ((err-slot (make-slot)))
    (unless (sb-status-ok?
             ((proc 'boom_state_store_add) (state-store-handle store)
              (string->pointer name) (bytevector->pointer (s64-array shape))
              (length shape) (slot-ptr err-slot)))
      (fail "sonicboom-device: state entry alloc failed" err-slot)))
  (set-state-store-entries! store (acons name shape (state-store-entries store)))
  store)

(define (state-store-write! store name t)
  "Copy T into the store's entry NAME.

T's dtype and shape must match the entry's.
Returns: T.
PyTorch: none"
  (when (state-store-freed? store)
    (error "sonicboom-device: the state store has been released"))
  (let ((entry (assoc name (state-store-entries store))))
    (unless entry
      (error "sonicboom-device: no such state entry" name))
    (unless (eq? (ctensor-dtype t) 'float32)
      (error "sonicboom-device: state dtype mismatch" name (ctensor-dtype t)))
    (unless (equal? (ctensor-shape t) (cdr entry))
      (error "sonicboom-device: state shape mismatch" name
             (cdr entry) (ctensor-shape t)))
    (let* ((data (ctensor-data t))
           (err-slot (make-slot)))
      (unless (sb-status-ok?
               ((proc 'boom_state_store_write) (state-store-handle store)
                (string->pointer name) (bytevector->pointer data)
                (bytevector-length data) (slot-ptr err-slot)))
        (fail "sonicboom-device: state write failed" err-slot))))
  t)

(define (state-store-read store name)
  "Copy the store's entry NAME back into a fresh ctensor.
Returns: the float32 ctensor.
PyTorch: none"
  (when (state-store-freed? store)
    (error "sonicboom-device: the state store has been released"))
  (let ((entry (assoc name (state-store-entries store))))
    (unless entry
      (error "sonicboom-device: no such state entry" name))
    (let* ((shape (cdr entry))
           (bv (make-bytevector (* 4 (fold * 1 shape)) 0))
           (got (u64-slot))
           (err-slot (make-slot)))
      (unless (sb-status-ok?
               ((proc 'boom_state_store_read) (state-store-handle store)
                (string->pointer name) (bytevector->pointer bv)
                (bytevector-length bv) (bytevector->pointer got)
                (slot-ptr err-slot)))
        (fail "sonicboom-device: state read failed" err-slot))
      (bytevector->ctensor 'float32 shape bv))))

(define (state-store-bytes store)
  "The device bytes the store's entries hold.
Returns: an exact byte count.
PyTorch: none"
  (let ((bv (u64-slot))
        (err-slot (make-slot)))
    (unless (sb-status-ok?
             ((proc 'boom_state_store_device_bytes) (state-store-handle store)
              (bytevector->pointer bv) (slot-ptr err-slot)))
      (fail "sonicboom-device: state byte count failed" err-slot))
    (u64-ref bv)))

(define (state-store-pack! store prefix)
  "Lay out the entries named PREFIX.<k> in one contiguous device buffer.

Entries keep PREFIX's numeric k order and are pointed into the buffer, so the
packed optimizer covers a whole parameter group with one kernel pass. Pack
before any executable binds an entry: the entries move.
Returns: STORE.
PyTorch: none"
  (when (state-store-freed? store)
    (error "sonicboom-device: the state store has been released"))
  (let ((err-slot (make-slot)))
    (unless (sb-status-ok?
             ((proc 'boom_state_store_pack) (state-store-handle store)
              (string->pointer prefix) (slot-ptr err-slot)))
      (fail "sonicboom-device: state pack failed" err-slot)))
  store)

(define* (state-store-adamw! store params grads m1s m2s step
                             #:key (lr 1e-3) (beta1 0.9) (beta2 0.999)
                             (eps 1e-8) (weight-decay 0.01) (max-norm 1.0)
                             (inv 1.0))
  "Apply one AdamW update over four packed state groups.

PARAMS, GRADS (the step's accumulated gradients), M1S and M2S are the packed
group names (they must have been laid out by `state-store-pack!`, in the same
order). STEP is the 1-based step counter and INV the reciprocal labelled-token
count of the macro-batch, so GRADS * INV is the mean gradient. The gradient
norm, the clip decision and the elementwise update run on the device in one
pass, and the accumulator is zeroed in the same pass. Returns the pre-clip
gradient norm.
PyTorch: none"
  (when (state-store-freed? store)
    (error "sonicboom-device: the state store has been released"))
  (let ((norm-bv (make-bytevector 4 0))
        (err-slot (make-slot)))
    (unless (sb-status-ok?
             ((proc 'boom_state_store_adamw_packed) (state-store-handle store)
              (string->pointer params) (string->pointer grads)
              (string->pointer m1s) (string->pointer m2s)
              (inexact->exact step)
              (exact->inexact lr) (exact->inexact beta1)
              (exact->inexact beta2) (exact->inexact eps)
              (exact->inexact weight-decay) (exact->inexact inv)
              (exact->inexact max-norm)
              (bytevector->pointer norm-bv) (slot-ptr err-slot)))
      (fail "sonicboom-device: packed AdamW failed" err-slot))
    (bytevector-ieee-single-native-ref norm-bv 0)))

(define (free-state-store store)
  "Release STORE's handle.

Idempotent; executables that bound an entry keep its memory alive until they
are released.
PyTorch: none"
  (unless (or (state-store-freed? store) (null-pointer? (state-store-handle store)))
    (set-state-store-freed! store #t)
    ((proc 'boom_state_store_free) (state-store-handle store)))
  (if #f #f))

(define* (compile-device text #:key (precision 'strict) pinned weights
                         weight-name arena state state-name)
  (let ((doc-slot (make-slot))
        (exe-slot (make-slot))
        (err-slot (make-slot)))
    (let ((st ((proc 'boom_parse) (string->pointer text) (string-length text)
               (slot-ptr doc-slot) (slot-ptr err-slot))))
      (unless (sb-status-ok? st)
        (fail "sonicboom-device: parse failed" err-slot)))
    (let ((st (if arena
                   ((proc 'boom_compile_device_arena) (slot-ref doc-slot) 0
                    (precision-code precision) arena (slot-ptr exe-slot)
                    (slot-ptr err-slot))
                   ((proc 'boom_compile_device_prec) (slot-ref doc-slot) 0
                    (precision-code precision) (slot-ptr exe-slot)
                    (slot-ptr err-slot)))))
      ((proc 'boom_document_free) (slot-ref doc-slot))
      (unless (sb-status-ok? st)
        (fail "sonicboom-device: compile failed" err-slot)))
    ;; From here the handle is owned by this procedure: if introspection fails,
    ;; release it before propagating the error rather than leaking it.
    (let ((exe (slot-ref exe-slot)))
      (catch #t
        (lambda ()
          (let* ((n-in (query-count exe 'in))
                 (n-out (query-count exe 'out))
                 (inputs (map (lambda (i) (query-info exe i 'in)) (iota n-in)))
                 (outputs (map (lambda (i) (query-info exe i 'out)) (iota n-out)))
                 (resident (map (lambda (i) (query-resident exe i))
                                (iota n-in))))
            (unless (every (lambda (d) (car d)) inputs)
              (error "sonicboom-device: the device graph does not name its inputs"))
            (unless (every (lambda (d) (car d)) outputs)
              (error "sonicboom-device: the device graph does not name its outputs"))
            ;; Frozen operands bound from the model's store: WEIGHT-NAME maps
            ;; an input name to the store entry holding it. Binding reads the
            ;; store's one resident copy and releases the per-graph copy the
            ;; compile allocated, so every graph of a model shares the base
            ;; weights instead of carrying its own.
            ;; Training state bound from the run's store: STATE-NAME maps an
            ;; input name to the entry holding it. The graph reads and writes
            ;; the entry in place, resident inputs (the optimizer's
            ;; parameters, accumulators and moments) included.
            (let ((bound
                   (map (lambda (i desc res)
                          (let ((sn (and state state-name
                                         (state-name (car desc)))))
                            (cond
                             (sn
                              (unless (sb-status-ok?
                                       ((proc 'boom_executable_bind_input_state)
                                        exe i (state-store-handle state)
                                        (string->pointer sn) (slot-ptr err-slot)))
                                (fail "sonicboom-device: state bind failed"
                                      err-slot))
                              #t)
                             ((and weights weight-name (not res)
                                   (let ((wn (weight-name (car desc))))
                                     (and wn
                                          (begin
                                            (let ((st ((proc 'boom_executable_bind_input_weight)
                                                       exe i (weights-native-ptr weights)
                                                       (string->pointer wn)
                                                       (slot-ptr err-slot))))
                                              (unless (sb-status-ok? st)
                                                (fail "sonicboom-device: weight bind failed"
                                                      err-slot)))
                                            #t))))
                              #t)
                             (else #f))))
                        (iota n-in) inputs resident)))
              ;; Frozen operands not bound: the caller's PRED names the inputs
              ;; whose value never changes. Pin one before the first run so the
              ;; device uploads it once instead of every step.
              (let ((pinned-flags
                     (map (lambda (i desc res bnd)
                            (if (and pinned (not res) (not bnd)
                                     (pinned (car desc)))
                                (begin
                                  (let ((st ((proc 'boom_executable_pin_input)
                                             exe i (slot-ptr err-slot))))
                                    (unless (sb-status-ok? st)
                                      (fail "sonicboom-device: pin failed"
                                            err-slot)))
                                  #t)
                                #f))
                          (iota n-in) inputs resident bound)))
                (let ((seg (%make-device-segment
                            exe inputs outputs resident pinned-flags bound
                            weights arena (list #f '()) text precision
                            (make-mutex) #f)))
                  (%segment-guardian seg)
                  seg)))))
        (lambda (key . args)
          ;; No segment record owns the handle yet, so release it directly.
          ((proc 'boom_executable_free) exe)
          (apply throw key args))))))

;; The weight store record and its native handle live in (sonicboom compile),
;; which uses this module; resolve the accessor at run time so the dependency
;; stays one-way (the caller has loaded that module before it compiles here).
(define (weights-native-ptr weights)
  ((module-ref (resolve-module '(sonicboom compile)) 'weights-native-handle)
   weights))

(define (cache-key precision weights arena state state-name text)
  (list precision weights arena state state-name text))

(define (cache-lookup key)
  (lock-mutex %segments-lock)
  (let ((hit (assoc-ref %segments key)))
    (unlock-mutex %segments-lock)
    hit))

(define* (segment-for text #:key (precision 'strict) pinned weights
                      weight-name arena state state-name)
  (let* ((key (cache-key precision weights arena state state-name text))
         (hit (cache-lookup key)))
    (if (and hit (not (device-segment-freed? hit)))
        hit
        (let ((fresh (compile-device text #:precision precision #:pinned pinned
                                     #:weights weights
                                     #:weight-name weight-name
                                     #:arena arena
                                     #:state state
                                     #:state-name state-name)))
          (lock-mutex %segments-lock)
          (let ((race (assoc-ref %segments key)))
            (if (and race (not (device-segment-freed? race)))
                ;; Another thread won the race; drop ours and use the winner.
                (begin (unlock-mutex %segments-lock)
                       (release-device-segment! fresh)
                       (reap-device-segments!)
                       race)
                (begin
                  ;; Insert FRESH and drop every entry for KEY, including a
                  ;; released RACE the lookup refused, so the alist holds one
                  ;; live entry per key.
                  (set! %segments
                        (acons key fresh
                               (filter (lambda (p) (not (equal? (car p) key)))
                                       %segments)))
                  (unlock-mutex %segments-lock)
                  fresh)))))))

;;; --- ctensor <-> little-endian bytes ----------------------------------------

(define (encode-ctensor t dtype shape)
  "T's row-major elements as native-endian bytes of DTYPE."
  (unless (eq? (ctensor-dtype t) dtype)
    (error "sonicboom-device: input dtype mismatch" dtype (ctensor-dtype t)))
  (unless (equal? (ctensor-shape t) shape)
    (error "sonicboom-device: input shape mismatch" shape (ctensor-shape t)))
  ;; The dtype and shape match, so the ctensor already stores exactly the bytes
  ;; the device boundary takes.
  (bytevector-copy (ctensor-data t)))

(define (decode-ctensor dtype shape bv)
  ;; Copy: the output buffer is also kept as resident state and reused by later
  ;; runs, so the returned ctensor must not alias it.
  (bytevector->ctensor dtype shape (bytevector-copy bv)))

;; A flat array of pointers as the C ABI takes `const void* const*`. The
;; bytevectors themselves are kept alive by the caller for the duration of the
;; call; Guile's bytevectors do not move. A #f entry becomes a null pointer
;; (a resident input whose state is already on the device).
(define (pointer-array bytevectors)
  (let* ((n (length bytevectors))
         (bv (make-bytevector (* 8 n) 0)))
    (for-each (lambda (b i)
                (when b
                  (u64-set! bv (* 8 i) (pointer-address (bytevector->pointer b)))))
              bytevectors (iota n))
    bv))

(define (u64-array xs)
  (let ((bv (make-bytevector (* 8 (length xs)) 0)))
    (for-each (lambda (x i) (u64-set! bv (* 8 i) x)) xs (iota (length xs)))
    bv))

;;; --- execute ----------------------------------------------------------------

(define (encode-inputs inputs ins-alist pinned bound uploaded?)
  "One entry per input: its encoded bytes, or #f for a bound input (the store's
buffer already holds it) and for a pinned input the device already holds."
  (map (lambda (desc pin bnd)
         (cond
          (bnd #f)
          ((and uploaded? pin) #f)
          (else
           (let ((t (assoc-ref ins-alist (car desc))))
             (unless t
               (error "sonicboom-device: no value for input" (car desc)))
             (match desc
               ((name dtype shape _)
                (encode-ctensor t dtype shape)))))))
       inputs pinned bound))

(define (resident-synced? state resident encoded)
  "True when the device holds the resident inputs' current ENCODED bytes."
  (and (car state)
       (= (length encoded) (length (cdr state)))
       (every (lambda (res bv snap) (or (not res) (equal? bv snap)))
              resident encoded (cdr state))))

;; Outputs the running segment may leave on the device (see <cseg> in the
;; tracer). The tracer binds this parameter around the executor call; state
;; leaves whose value and gradient the store already holds are not downloaded
;; and do not enter the caller's environment.
(define (deferred-output-names)
  (or ((module-ref (resolve-module '(sonicboom trace tracer))
                   'current-deferred-outputs))
      '()))

(define (call-with-segment-lock segment thunk)
  "Run THUNK while holding SEGMENT's run lock. The lock also protects STATE."
  (let ((lock (device-segment-lock segment)))
    (dynamic-wind
      (lambda () (lock-mutex lock))
      thunk
      (lambda () (unlock-mutex lock)))))

(define (run-executable segment encoded synced?)
  "Run SEGMENT with ENCODED (the resident inputs' bytes, #f when synced), and
record the resident state the device holds afterwards. The caller must hold
SEGMENT's run lock (see run-device-executable)."
  (let* ((exe (device-segment-exe segment))
         (inputs (device-segment-inputs segment))
         (outputs (device-segment-outputs segment))
         (resident (device-segment-resident segment))
         (state (device-segment-state segment))
         (in-bvs (map (lambda (bv res)
                        (if (and synced? res) #f bv))
                      encoded resident))
         (deferred (deferred-output-names))
         ;; Download only the outputs the caller needs: every output no
         ;; deferred name covers.
         (dl (if (null? deferred)
                 (iota (length outputs))
                 (filter-map (lambda (desc i)
                               (and (not (member (car desc) deferred)) i))
                             outputs (iota (length outputs)))))
         (out-bvs (map (lambda (i)
                         (match (list-ref outputs i)
                           ((_ _ _ bytes) (make-bytevector bytes 0))))
                       dl))
         (in-ptr (pointer-array in-bvs))
         (in-lens (u64-array (map (match-lambda ((_ _ _ b) b)) inputs)))
         (dl-idx (u64-array dl))
         (out-ptr (pointer-array out-bvs))
         (out-caps (u64-array (map (lambda (i)
                                     (match (list-ref outputs i)
                                       ((_ _ _ b) b)))
                                   dl)))
         (out-lens (u64-array (map (lambda (i) 0) dl)))
         (err-slot (make-slot))
         (st ((proc 'boom_run_resident) exe
              (bytevector->pointer in-ptr) (bytevector->pointer in-lens)
              (length inputs)
              (bytevector->pointer dl-idx) (length dl)
              (bytevector->pointer out-ptr) (bytevector->pointer out-caps)
              (bytevector->pointer out-lens) (slot-ptr err-slot))))
    (unless (sb-status-ok? st)
      (fail "sonicboom-device: run failed" err-slot))
    (let ((out-alist (map (lambda (i bv)
                            (match (list-ref outputs i)
                              ((name dtype shape _) (cons name bv))))
                          dl out-bvs)))
      ;; What the device holds now. A value the graph rewrites under a new name
      ;; is read back through that output and the caller's leaf picks it up;
      ;; the input's own bytes are kept as the snapshot, so the next call
      ;; uploads the caller's updated bytes (the input is not synced).
      (set-car! (cdr state)
                (map (lambda (desc res bv)
                       (and res (or (assoc-ref out-alist (car desc)) bv)))
                     inputs resident encoded))
      (set-car! state #t)
      (map (lambda (i bv)
             (match (list-ref outputs i)
               ((name dtype shape _)
                (cons name (decode-ctensor dtype shape bv)))))
           dl out-bvs))))

(define (run-device-executable segment ins-alist)
  "Run one compiled segment with INPUTS and return its outputs.

The first call uploads the whole leaf state. After it, an input the graph
updates in place is kept on the device when the caller still holds exactly what
the device holds; every other input is uploaded on every call, and a resident
input whose caller-side bytes moved is uploaded again.

Args:
  segment: a compiled segment.
  ins-alist: an alist (input-name . ctensor).
Returns: an alist (output-name . ctensor) in the executable's output order.
PyTorch: none
Note: runs of one segment are serialized; different segments may run in
parallel."
  (unless (device-segment? segment)
    (error "sonicboom-device: bad segment record"))
  (call-with-segment-lock
   segment
   (lambda ()
     (when (device-segment-freed? segment)
       (error "sonicboom-device: segment has already been released"))
     (let* ((inputs (device-segment-inputs segment))
            (resident (device-segment-resident segment))
            (pinned (device-segment-pinned segment))
            (bound (device-segment-bound segment))
            (state (device-segment-state segment))
            (encoded (encode-inputs inputs ins-alist pinned bound
                                    (car state)))
            (synced? (resident-synced? state resident encoded)))
       ;; A resident input whose caller-side bytes moved (the optimizer update
       ;; came back and the leaf now holds it) is uploaded again, so the device
       ;; state always follows the caller's.
       (run-executable segment encoded synced?)))))

(define* (device-executor #:key (precision 'strict) pinned weights weight-name
                          arena state state-name)
  "An executor (text inputs) -> outputs for `trace-function` #:executor.

Each distinct segment text is compiled once and cached, so later calls of a
traced function reuse the same compiled graph.

PRECISION is 'strict (the default reference arithmetic) or 'tf32 (the opt-in
fast training profile: TF32 tensor-core GEMMs and tiled VJP kernels). PINNED is
an optional predicate over input names; an input it accepts is a frozen
operand whose device copy is uploaded once and held, so the caller may pass the
same tensor every step without a per-step copy.

WEIGHTS is a weight store (see `load-model`) and WEIGHT-NAME an optional
procedure from an input name to the store entry holding it: every graph this
executor compiles binds those inputs to the store's one resident copy instead
of carrying its own, so all the graphs of one model share the frozen base. A
name for which WEIGHT-NAME returns #f falls back to PINNED.

ARENA is an optional shared activation arena (a `boom_activation_arena`
handle). Every graph this executor compiles addresses its activation and
workspace slots in that one allocation, so several graphs of a model (a step,
a validation forward) cost the largest graph's need rather than the sum.

STATE is an optional training state store and STATE-NAME a procedure from an
input name to the entry holding it: every graph this executor compiles binds
those inputs to the store's one resident copy, resident inputs included, and
the run neither uploads nor downloads them. Pair it with `trace-function`
#:device-state over the same leaves: their updated values and gradients then
stay in the store, and the caller syncs the leaves before reading them.

Returns: a procedure taking an S-Expr text and an alist (name . ctensor) and
returning an alist (output-name . ctensor).
Example:
  (use-modules (sonicboom trace device))
  (procedure? (device-executor))
  => #t
PyTorch: none"
  (lambda (text ins-alist)
    (run-device-executable
     (segment-for text #:precision precision #:pinned pinned
                  #:weights weights #:weight-name weight-name
                  #:arena arena #:state state #:state-name state-name)
     ins-alist)))
