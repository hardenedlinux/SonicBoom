;;; SonicBoom command line — `boom eval'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Deterministic greedy evaluation over a ChatML JSONL validation set.
;;;
;;; For every row the prompt is the conversation rendered as ChatML up to the
;;; assistant turn, and the reply is generated greedily.  A merged safetensors
;;; model is decoded in-process with a fixed-shape KV-cache graph: one masked
;;; forward over the prompt padding streams the weights once, then one step
;;; per generated token.  A GGUF model uses the runtime's own session decoder.
;;; With `--ckpt' and `--base' the same rows are decoded the training way —
;;; frozen base weights plus the separate LoRA factors — so the merged export
;;; can be spot-checked against the adapter.
;;;
;;; The verdict parser is strict: the whole reply must be exactly
;;;   (verdict (status benign|attack) (confidence N) (category C)
;;;            (inclination I))
;;; with C one of the ten categories and I one of the five levels.  Anything
;;; else is a syntax failure and counts as missing in the attack confusion;
;;; metrics are reported over the full set and per `dataset' field.

(define-module (sonicboom cli eval)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-9)
  #:use-module (srfi srfi-11)
  #:use-module (srfi srfi-13)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 binary-ports)
  #:use-module (ice-9 format)
  #:use-module (ice-9 match)
  #:use-module (ice-9 rdelim)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom cli trainlib)
  #:use-module ((sonicboom inference) #:prefix inf:)
  #:use-module (sonicboom serve chat-template)
  #:use-module (sonicboom checkpoint)
  #:use-module (sonicboom trace tensor)
  #:use-module (sonicboom trace symbolic)
  #:use-module (sonicboom trace fused)
  #:use-module (sonicboom trace tracer)
  #:use-module (sonicboom trace device)
  #:use-module (sonicboom compile)
  #:export (run help))

(define (help)
  "Print the eval usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom eval --model PATH --val FILE --out FILE [options]

Deterministically evaluate a model on a ChatML JSONL validation set.  Each row
is answered greedily (`--temp 0'); the reply text, token ids and parsed verdict
are written to `--out' as JSON lines, followed by an accuracy report.

Options:
  --model PATH        merged model directory, safetensors file or GGUF file
                      (required)
  --val FILE          validation JSONL (required)
  --out FILE          predictions JSONL (required)
  --max-tokens N      maximum generated tokens per row (default 32)
  --temp X            sampling temperature; only 0 (greedy) is supported
  --tokenizer FILE    GGUF that supplies the tokenizer (default: a sibling
                      *.gguf of the model, or the export's tokenizer source)
  --limit N           evaluate only the first N rows
  --ckpt FILE         checkpoint to spot-check base + adapter against the
                      merged model; requires --base
  --base PATH         base (unmerged) model the checkpoint's adapters apply to
  --lora r=R,alpha=A  adapter rank and alpha for --ckpt (default r=16,alpha=32)
  --compare FILE      merged predictions JSONL to tally token agreement with
  --def FILE          model definition for unusual architectures
  --gguf FILE         GGUF metadata source for the model configuration
  --engine MODE       engine (default) evaluates with the LLM engine's KV
                      cache, captures and speculative decode; a merged
                      safetensors model is first converted once to a cached
                      q8_0 GGUF. graph runs the traced device graphs on the
                      safetensors file itself
  -h, --help          show this help

The run is deterministic: no sampling and a fixed row order.
")
  (newline))

(define %spec
  '(("model" #t) ("val" #t) ("out" #t) ("max-tokens" #t) ("temp" #t)
    ("tokenizer" #t) ("limit" #t) ("ckpt" #t) ("base" #t) ("lora" #t)
    ("compare" #t) ("def" #t) ("gguf" #t) ("engine" #t)))

;; `--engine graph' selects the traced device graphs; the default is the LLM
;; engine, which decodes a GGUF (a merged safetensors model is converted once
;; to a cached q8_0 GGUF with the tokenizer GGUF as template).
(define (engine-mode opts)
  (let ((v (opt-value opts "engine")))
    (cond ((not v) 'engine)
          ((member v '("engine" "auto")) 'engine)
          ((equal? v "graph") 'graph)
          (else (die "--engine must be engine or graph")))))

(define %categories
  '(benign anomaly credential-access defense-evasion discovery execution
    exfiltration lateral-movement persistence privilege-escalation))
(define %inclinations '(none low medium high critical))

;;; --- corpus -----------------------------------------------------------------

(define (read-jsonl path)
  (let loop ((lines (read-file-lines path)) (rows '()) (n 0))
    (if (null? lines)
        (reverse rows)
        (let ((line (car lines)))
          (if (string-null? line)
              (loop (cdr lines) rows (+ n 1))
              (loop (cdr lines)
                    (cons (json-parse-string line) rows)
                    (+ n 1)))))))

(define (message-content messages role)
  (let ((m (find (lambda (m) (equal? (assoc-ref m "role") role)) messages)))
    (and m (assoc-ref m "content"))))

;; The prompt is every message before the first assistant turn, rendered the
;; way `boom prep' rendered the training shards, then the assistant header.
(define (message-segments m)
  (let ((role (assoc-ref m "role"))
        (content (or (assoc-ref m "content") "")))
    (list (cons 'special "<|im_start|>")
          (cons 'text (string-append (or role "") "\n"))
          (cons 'text content)
          (cons 'special "<|im_end|>")
          (cons 'text "\n"))))

(define (prompt-segments messages)
  (define (finish groups)
    (append (apply append (reverse groups))
            (list (cons 'special "<|im_start|>")
                  (cons 'text "assistant\n"))))
  (let loop ((ms messages) (groups '()))
    (cond
     ((null? ms) (finish groups))
     ((equal? (assoc-ref (car ms) "role") "assistant") (finish groups))
     (else (loop (cdr ms) (cons (message-segments (car ms)) groups))))))

(define (row-prompt-ids tok row)
  (inf:tokenize-segments tok (prompt-segments (assoc-ref row "messages"))))

(define (template-family arch)
  (cond ((string=? arch "qwen4exp") 'qwen4)
        ((string-prefix? "gemma" arch) 'gemma)
        ((string-prefix? "qwen" arch) 'qwen)
        (else (die "no chat template for architecture ~a" arch))))

;;; --- verdict and records ----------------------------------------------------

(define (parse-verdict text)
  ;; (list valid? status confidence category inclination) or (list #f error).
  (catch #t
    (lambda ()
      (call-with-input-string text
        (lambda (port)
          (let ((form (read port))
                (rest (read port)))
            (unless (eof-object? rest) (error "trailing content" rest))
            (match form
              (('verdict ('status st) ('confidence cf) ('category cat)
                ('inclination inc))
               (unless (memq st '(benign attack)) (error "status" st))
               (unless (number? cf) (error "confidence" cf))
               (unless (memq cat %categories) (error "category" cat))
               (unless (memq inc %inclinations) (error "inclination" inc))
               (list #t (symbol->string st) (exact->inexact cf)
                     (symbol->string cat) (symbol->string inc)))
              (else (error "not a verdict form" form)))))))
    (lambda (key . args)
      (list #f (with-output-to-string
                 (lambda () (format #t "~a ~s" key args)))))))

(define (ms-since t0)
  (/ (* 1000.0 (- (get-internal-real-time) t0))
     internal-time-units-per-second))

(define (json-bool x) (if x "true" "false"))
(define (json-str x) (if x (json-escape x) "false"))
(define (json-maybe-number x) (if (number? x) (json-number x) "null"))

(define (record-json r)
  (string-append
   "{"
   "\"id\":" (json-str (assq-ref r 'id)) ","
   "\"dataset\":" (json-str (assq-ref r 'dataset)) ","
   "\"prompt_len\":" (json-number (assq-ref r 'plen)) ","
   "\"gen_len\":" (json-number (length (assq-ref r 'tokens))) ","
   "\"stopped\":" (json-bool (assq-ref r 'stopped)) ","
   "\"ms\":" (json-number (assq-ref r 'ms)) ","
   "\"valid\":" (json-bool (assq-ref r 'valid)) ","
   "\"error\":" (json-str (assq-ref r 'error)) ","
   "\"status\":" (json-str (assq-ref r 'pred-status)) ","
   "\"confidence\":" (json-maybe-number (assq-ref r 'pred-confidence)) ","
   "\"category\":" (json-str (assq-ref r 'pred-category)) ","
   "\"inclination\":" (json-str (assq-ref r 'pred-inclination)) ","
   "\"tokens\":[" (string-join
                   (map (lambda (t) (number->string t))
                        (assq-ref r 'tokens))
                   ",") "],"
   "\"text\":" (json-str (assq-ref r 'text)) ","
   "\"truth_status\":" (json-str (assq-ref r 'truth-status)) ","
   "\"truth_confidence\":" (json-maybe-number (assq-ref r 'truth-confidence)) ","
   "\"truth_category\":" (json-str (assq-ref r 'truth-category)) ","
   "\"truth_inclination\":" (json-str (assq-ref r 'truth-inclination)) ","
   "\"scenario\":" (json-str (assq-ref r 'scenario)) ","
   "\"label\":" (json-str (assq-ref r 'label))
   "}"))

(define (row-record row plen gen stopped text ms)
  (let* ((pv (parse-verdict text))
         (valid (car pv)))
    (list (cons 'id (assoc-ref row "id"))
          (cons 'dataset (assoc-ref row "dataset"))
          (cons 'plen plen)
          (cons 'tokens gen)
          (cons 'stopped stopped)
          (cons 'ms ms)
          (cons 'valid valid)
          (cons 'error (and (not valid) (cadr pv)))
          (cons 'pred-status (and valid (cadr pv)))
          (cons 'pred-confidence (and valid (caddr pv)))
          (cons 'pred-category (and valid (cadddr pv)))
          (cons 'pred-inclination (and valid (list-ref pv 4)))
          (cons 'text text)
          (cons 'truth-status (assoc-ref row "status"))
          (cons 'truth-confidence (assoc-ref row "confidence"))
          (cons 'truth-category (assoc-ref row "category"))
          (cons 'truth-inclination (assoc-ref row "inclination"))
          (cons 'scenario (assoc-ref row "scenario"))
          (cons 'label (assoc-ref row "label")))))

;;; --- metrics ----------------------------------------------------------------

(define (count-with pred lst) (count pred lst))

(define (ratio a b) (if (> b 0) (/ (* 1.0 a) b) 0.0))

(define (valid-pred? r) (assq-ref r 'valid))
(define (pred-attack? r)
  (and (valid-pred? r) (equal? (assq-ref r 'pred-status) "attack")))
(define (truth-attack? r) (equal? (assq-ref r 'truth-status) "attack"))
(define (truth-benign? r) (not (truth-attack? r)))

(define (stats recs)
  (let* ((n (length recs))
         (nv (count-with valid-pred? recs))
         (tp (count-with (lambda (r) (and (pred-attack? r) (truth-attack? r))) recs))
         (fp (count-with (lambda (r) (and (pred-attack? r) (truth-benign? r))) recs))
         (fn (count-with (lambda (r) (and (not (pred-attack? r)) (truth-attack? r))) recs))
         (tn (count-with (lambda (r) (and (not (pred-attack? r)) (truth-benign? r))) recs))
         (p (ratio tp (+ tp fp)))
         (rec (ratio tp (+ tp fn)))
         (f1 (if (> (+ p rec) 0) (/ (* 2.0 p rec) (+ p rec)) 0.0))
         (fpr (ratio fp (+ fp tn)))
         (cat-ok (count-with (lambda (r)
                               (and (valid-pred? r)
                                    (equal? (assq-ref r 'pred-category)
                                            (assq-ref r 'truth-category))))
                             recs))
         (inc-ok (count-with (lambda (r)
                               (and (valid-pred? r)
                                    (equal? (assq-ref r 'pred-inclination)
                                            (assq-ref r 'truth-inclination))))
                             recs))
         (conf-err (fold (lambda (r acc)
                           (if (valid-pred? r)
                               (+ acc (abs (- (assq-ref r 'pred-confidence)
                                              (assq-ref r 'truth-confidence))))
                               acc))
                         0.0 recs))
         (conf-ok (count-with (lambda (r)
                                (and (valid-pred? r)
                                     (= (assq-ref r 'pred-confidence)
                                        (assq-ref r 'truth-confidence))))
                              recs)))
    (list (cons 'n n)
          (cons 'valid nv)
          (cons 'tp tp) (cons 'fp fp) (cons 'fn fn) (cons 'tn tn)
          (cons 'precision p) (cons 'recall rec) (cons 'f1 f1)
          (cons 'fpr fpr)
          (cons 'cat-acc (ratio cat-ok nv))
          (cons 'inc-acc (ratio inc-ok nv))
          (cons 'conf-mae (ratio conf-err nv))
          (cons 'conf-exact (ratio conf-ok nv)))))

(define (print-stats label s)
  (format #t "~a  n=~a valid=~a (~,1f%)~%"
          label
          (assq-ref s 'n) (assq-ref s 'valid)
          (* 100.0 (ratio (assq-ref s 'valid) (assq-ref s 'n))))
  (format #t "   attack  P=~,4f R=~,4f F1=~,4f  (tp ~a fp ~a fn ~a tn ~a)  benign FPR=~,4f~%"
          (assq-ref s 'precision) (assq-ref s 'recall) (assq-ref s 'f1)
          (assq-ref s 'tp) (assq-ref s 'fp) (assq-ref s 'fn) (assq-ref s 'tn)
          (assq-ref s 'fpr))
  (format #t "   category acc=~,4f  inclination acc=~,4f  conf MAE=~,3f exact=~,4f~%"
          (assq-ref s 'cat-acc) (assq-ref s 'inc-acc)
          (assq-ref s 'conf-mae) (assq-ref s 'conf-exact)))

(define (dataset-of r) (or (assq-ref r 'dataset) "all"))

(define (scenario-of r) (or (assq-ref r 'scenario) (assq-ref r 'label) "?"))

(define (fp-breakdown recs dataset)
  (let* ((fps (filter (lambda (r)
                        (and (equal? (dataset-of r) dataset)
                             (truth-benign? r)
                             (pred-attack? r)))
                      recs))
         (rows (map (lambda (k)
                      (cons k (count-with
                               (lambda (r) (equal? (scenario-of r) k)) fps)))
                    (delete-duplicates (map scenario-of fps)))))
    (format #t "~a false positives: ~a~%" dataset (length fps))
    (for-each
     (lambda (e)
       (format #t "   ~a x ~a~%" (cdr e) (car e)))
     (sort rows (lambda (a b) (> (cdr a) (cdr b)))))))

(define (report recs)
  (format #t "~%=== overall ===~%")
  (print-stats "all" (stats recs))
  (let ((datasets (delete-duplicates (map dataset-of recs))))
    (for-each
     (lambda (d)
       (let ((rs (filter (lambda (r) (equal? (dataset-of r) d)) recs)))
         (unless (null? rs)
           (format #t "~%=== ~a ===~%" d)
           (print-stats d (stats rs)))))
     datasets))
  (format #t "~%=== false positives ===~%")
  (for-each (lambda (d) (fp-breakdown recs d))
            (delete-duplicates (map dataset-of recs))))

;;; --- tokenizer --------------------------------------------------------------

(define (safetensors-file path)
  (if (file-is-directory? path)
      (let ((a (string-append path "/model.safetensors"))
            (b (string-append path "/merged.safetensors")))
        (cond ((file-exists? a) a)
              ((file-exists? b) b)
              (else (die "~a has no model.safetensors or merged.safetensors"
                         path))))
      path))

(define (stop-ids tok-model arch)
  (let* ((base (inf:model-eos tok-model))
         (family (template-family arch))
         (extra (append-map
                 (lambda (s)
                   (let ((ids (inf:tokenize-segments
                               tok-model (list (cons 'special s)))))
                     (if (= (length ids) 1) ids '())))
                 (template-eos-strings family))))
    (delete-duplicates (append base extra))))

(define (argmax-f32 t)
  (let* ((bv (ctensor-data t)) (n (ctensor-numel t)))
    (let loop ((i 1) (mi 0) (mv (bytevector-ieee-single-native-ref bv 0)))
      (if (= i n)
          mi
          (let ((v (bytevector-ieee-single-native-ref bv (* 4 i))))
            (if (> v mv)
                (loop (+ i 1) i v)
                (loop (+ i 1) mi mv)))))))

;;; --- merged decode graphs ---------------------------------------------------

(define (q-width c) (* (mcfg-qh c) (mcfg-hd c)))
(define (kv-width c) (* (mcfg-kvh c) (mcfg-hd c)))

(define (rope-freqs c)
  (let* ((hd (mcfg-hd c)) (half (quotient hd 2)) (theta (mcfg-theta c)))
    (map (lambda (i) (expt theta (/ (* -2.0 i) hd))) (iota half))))

(define (repeat-list lst k)
  (append-map (lambda (_) lst) (iota k)))

(define (position-trig freqs pos heads)
  (let* ((ang (map (lambda (f) (* pos f)) freqs))
         (cv (append (map cos ang) (map cos ang)))
         (sv (append (map sin ang) (map sin ang))))
    (list (repeat-list cv heads) (repeat-list sv heads))))

(define (trig-ctensors freqs pos c)
  (let ((ts (position-trig freqs pos (mcfg-qh c))) (qw (q-width c)))
    (list (make-ctensor 'float32 (list 1 qw) (car ts))
          (make-ctensor 'float32 (list 1 qw) (cadr ts)))))

(define (mask-ctensor pos l)
  (let* ((bv (make-bytevector (* 4 l) 0)))
    (do ((i 0 (+ i 1))) ((= i l))
      (bytevector-ieee-single-native-set!
       bv (* 4 i) (if (<= i pos) 0.0 -1e9)))
    (bytevector->ctensor 'float32 (list 1 1 l) bv)))

(define (body-inputs c l)
  (let ((hd (mcfg-hd c)) (kvh (mcfg-kvh c)) (qw (q-width c)) (n (mcfg-layers c)))
    (append (list (list 'ids 'int32 (list 1))
                  (list 'cos 'float32 (list 1 qw))
                  (list 'sin 'float32 (list 1 qw))
                  (list 'mask 'float32 (list 1 1 l)))
            (append-map
             (lambda (i)
               (let ((k (string->symbol (string-append "ck" (number->string i))))
                     (v (string->symbol (string-append "cv" (number->string i)))))
                 (list (list k 'float32 (list kvh l hd))
                       (list v 'float32 (list kvh l hd)))))
             (iota n)))))

(define (make-body-proc c l)
  (let* ((n (mcfg-layers c)) (h (mcfg-hidden c)) (hd (mcfg-hd c))
         (half (quotient hd 2)) (qw (q-width c)) (kvw (kv-width c))
         (qh (mcfg-qh c)) (kvh (mcfg-kvh c))
         (g (quotient qh kvh))
         (eps (mcfg-eps c))
         (scale (/ 1.0 (sqrt hd)))
         ;; At batch 1 the tiled gemm loses to the plain reference matmul, so
         ;; the decode body keeps the transpose-of-matmul form.
         (lin (lambda (x w) (transpose (matmul w (transpose x)))))
         (rope-half
          (lambda (x cosv sinv width)
            (let* ((x3 (reshape x (list 1 (quotient width hd) hd)))
                   (lo (slice x3 2 0 half))
                   (hi (slice x3 2 half hd))
                   (rot (reshape (concat (list (mul hi -1.0) lo) 2)
                                 (list 1 width))))
              (add (mul x cosv) (mul rot sinv))))))
    (lambda args
      (let* ((w (last args))
             (ins (drop-right args 1))
             (ids (list-ref ins 0))
             (cosv (list-ref ins 1))
             (sinv (list-ref ins 2))
             (mask (list-ref ins 3))
             (kvs (drop ins 4))
             (wb (lambda (name shape) (w name 'float32 shape)))
             (emb (wb "model.embed_tokens.weight" (list (mcfg-vocab c) h)))
             (tail (wb "model.norm.weight" (list h)))
             (kcos (slice cosv 1 0 kvw))
             (ksin (slice sinv 1 0 kvw)))
        (let loop ((i 0) (x (index-select emb 0 ids)) (rest kvs) (caches '()))
          (if (= i n)
              (cons (fused-rms-norm x tail #:eps eps)
                    (append-map (lambda (p) p) (reverse caches)))
              (let* ((k-in (car rest))
                     (v-in (cadr rest))
                     (p (string-append "model.layers." (number->string i) "."))
                     (n1 (wb (string-append p "input_layernorm.weight") (list h)))
                     (wq (wb (string-append p "self_attn.q_proj.weight") (list qw h)))
                     (bq (wb (string-append p "self_attn.q_proj.bias") (list qw)))
                     (wk (wb (string-append p "self_attn.k_proj.weight") (list kvw h)))
                     (bk (wb (string-append p "self_attn.k_proj.bias") (list kvw)))
                     (wv (wb (string-append p "self_attn.v_proj.weight") (list kvw h)))
                     (bv (wb (string-append p "self_attn.v_proj.bias") (list kvw)))
                     (wo (wb (string-append p "self_attn.o_proj.weight") (list h qw)))
                     (n2 (wb (string-append p "post_attention_layernorm.weight") (list h)))
                     (wg (wb (string-append p "mlp.gate_proj.weight") (list (mcfg-ff c) h)))
                     (wu (wb (string-append p "mlp.up_proj.weight") (list (mcfg-ff c) h)))
                     (wd (wb (string-append p "mlp.down_proj.weight") (list h (mcfg-ff c))))
                     (xn (fused-rms-norm x n1 #:eps eps))
                     (q (rope-half (add (lin xn wq) bq) cosv sinv qw))
                     (kf (rope-half (add (lin xn wk) bk) kcos ksin kvw))
                     (vf (add (lin xn wv) bv))
                     (qh3 (permute (reshape q (list 1 qh hd)) (list 1 0 2)))
                     (kh3 (permute (reshape kf (list 1 kvh hd)) (list 1 0 2)))
                     (vh3 (permute (reshape vf (list 1 kvh hd)) (list 1 0 2)))
                     (kc (concat (list kh3 (slice k-in 1 0 (- l 1))) 1))
                     (vc (concat (list vh3 (slice v-in 1 0 (- l 1))) 1))
                     (kr (repeat-interleave kc g 0))
                     (vr (repeat-interleave vc g 0))
                     (scores (mul (bmm qh3 (permute kr (list 0 2 1))) scale))
                     (probs (fused-softmax (add scores mask)))
                     (att (bmm probs vr))
                     (x1 (add x (lin (reshape (permute att (list 1 0 2))
                                              (list 1 qw))
                                     wo)))
                     (m (fused-rms-norm x1 n2 #:eps eps))
                     (act (fused-silu-mul (lin m wg) (lin m wu)))
                     (x2 (add x1 (lin act wd))))
                (loop (+ i 1) x2 (cddr rest) (cons (list kc vc) caches)))))))))

(define (make-head-proc c)
  (lambda (hv w)
    (let ((emb (w "model.embed_tokens.weight"
                  'float32 (list (mcfg-vocab c) (mcfg-hidden c)))))
      (car (apply-op-multi 'gemm (list hv emb) '((transB (int 1)))
                           (list (cons 'float32
                                       (list 1 (mcfg-vocab c)))))))))

;; --- the prompt prefill graph ------------------------------------------------
;;
;; A fixed P-row forward with the prompt right-aligned.  PMASK zeroes the pad
;; rows' K and V, REV reverses the time axis, so the decode caches end up with
;; the newest position in row 0 and zero rows beyond the prompt.

(define (prefill-cos-sin c t)
  (let ((freqs (rope-freqs c)) (qh (mcfg-qh c)))
    (let loop ((pos (- t 1)) (cs '()) (ss '()))
      (if (< pos 0)
          (list (make-ctensor 'float32 (list t (q-width c))
                              (append-map identity cs))
                (make-ctensor 'float32 (list t (q-width c))
                              (append-map identity ss)))
          (let ((ts (position-trig freqs pos qh)))
            (loop (- pos 1) (cons (car ts) cs) (cons (cadr ts) ss)))))))

(define (prefill-mask t)
  (let ((bv (make-bytevector (* 4 t t) 0)))
    (do ((i 0 (+ i 1))) ((= i t))
      (do ((j 0 (+ j 1))) ((= j t))
        (bytevector-ieee-single-native-set!
         bv (* 4 (+ (* i t) j)) (if (<= j i) 0.0 -1e9))))
    (bytevector->ctensor 'float32 (list 1 t t) bv)))

(define (prefill-pmask t plen)
  (let ((bv (make-bytevector (* 4 t) 0)))
    (do ((i 0 (+ i 1))) ((= i t))
      (bytevector-ieee-single-native-set!
       bv (* 4 i) (if (>= i (- t plen)) 1.0 0.0)))
    (bytevector->ctensor 'float32 (list t 1) bv)))

(define (prefill-colmask t plen)
  (let ((bv (make-bytevector (* 4 t) 0)))
    (do ((j 0 (+ j 1))) ((= j t))
      (bytevector-ieee-single-native-set!
       bv (* 4 j) (if (>= j (- t plen)) 0.0 -1e9)))
    (bytevector->ctensor 'float32 (list 1 1 t) bv)))

(define (prefill-zeros c l)
  (let ((kvh (mcfg-kvh c)) (hd (mcfg-hd c)))
    (bytevector->ctensor 'float32 (list kvh l hd)
                         (make-bytevector (* 4 kvh l hd) 0))))

(define (prefill-rev c t)
  (let* ((kvh (mcfg-kvh c))
         (bv (make-bytevector (* 4 kvh t t) 0)))
    (do ((b 0 (+ b 1))) ((= b kvh))
      (do ((i 0 (+ i 1))) ((= i t))
        (bytevector-ieee-single-native-set!
         bv (* 4 (+ (* b t t) (* i t) (- t 1 i))) 1.0)))
    (bytevector->ctensor 'float32 (list kvh t t) bv)))

(define (prefill-inputs c t l)
  (let ((hd (mcfg-hd c)) (qw (q-width c)) (kvh (mcfg-kvh c)))
    (list (list 'ids 'int32 (list t))
          (list 'cos 'float32 (list t qw))
          (list 'sin 'float32 (list t qw))
          (list 'mask 'float32 (list 1 t t))
          (list 'colmask 'float32 (list 1 1 t))
          (list 'pmask 'float32 (list t 1))
          (list 'zk 'float32 (list kvh l hd))
          (list 'zv 'float32 (list kvh l hd))
          (list 'rev 'float32 (list kvh t t))
          (list 'ridx 'int32 (list 1)))))

(define (make-prefill-proc c t l)
  (let* ((n (mcfg-layers c)) (h (mcfg-hidden c)) (hd (mcfg-hd c))
         (half (quotient hd 2)) (qw (q-width c)) (kvw (kv-width c))
         (qh (mcfg-qh c)) (kvh (mcfg-kvh c))
         (g (quotient qh kvh))
         (eps (mcfg-eps c))
         (scale (/ 1.0 (sqrt hd)))
         ;; `gemm' with transB reaches the tiled kernel for the prompt pass.
         (lin (lambda (x w out in . bias)
                (car (apply-op-multi
                      'gemm
                      (if (null? bias) (list x w) (list x w (car bias)))
                      '((transB (int 1)))
                      (list (cons 'float32 (list t out)))))))
         (rope-half
          (lambda (x cosv sinv width)
            (let* ((x3 (reshape x (list t (quotient width hd) hd)))
                   (lo (slice x3 2 0 half))
                   (hi (slice x3 2 half hd))
                   (rot (reshape (concat (list (mul hi -1.0) lo) 2)
                                 (list t width))))
              (add (mul x cosv) (mul rot sinv)))))
         (reverse-time
          (lambda (x rev)
            (permute (bmm (permute x (list 0 2 1)) rev) (list 0 2 1))))
         (pad-cache
          (lambda (x zero)
            (concat (list x (slice zero 1 0 (- l t))) 1))))
    (lambda args
      (let* ((w (last args))
             (ins (drop-right args 1))
             (ids (list-ref ins 0))
             (cosv (list-ref ins 1))
             (sinv (list-ref ins 2))
             (mask (list-ref ins 3))
             (colmask (list-ref ins 4))
             (pmask (list-ref ins 5))
             (zk (list-ref ins 6))
             (zv (list-ref ins 7))
             (rev (list-ref ins 8))
             (ridx (list-ref ins 9))
             (wb (lambda (name shape) (w name 'float32 shape)))
             (emb (wb "model.embed_tokens.weight" (list (mcfg-vocab c) h)))
             (tail (wb "model.norm.weight" (list h)))
             (kcos (slice cosv 1 0 kvw))
             (ksin (slice sinv 1 0 kvw)))
        (let loop ((i 0) (x (index-select emb 0 ids)) (caches '()))
          (if (= i n)
              (cons (index-select (fused-rms-norm x tail #:eps eps) 0 ridx)
                    (append-map (lambda (p) p) (reverse caches)))
              (let* ((p (string-append "model.layers." (number->string i) "."))
                     (n1 (wb (string-append p "input_layernorm.weight") (list h)))
                     (wq (wb (string-append p "self_attn.q_proj.weight") (list qw h)))
                     (bq (wb (string-append p "self_attn.q_proj.bias") (list qw)))
                     (wk (wb (string-append p "self_attn.k_proj.weight") (list kvw h)))
                     (bk (wb (string-append p "self_attn.k_proj.bias") (list kvw)))
                     (wv (wb (string-append p "self_attn.v_proj.weight") (list kvw h)))
                     (bv (wb (string-append p "self_attn.v_proj.bias") (list kvw)))
                     (wo (wb (string-append p "self_attn.o_proj.weight") (list h qw)))
                     (n2 (wb (string-append p "post_attention_layernorm.weight") (list h)))
                     (wg (wb (string-append p "mlp.gate_proj.weight") (list (mcfg-ff c) h)))
                     (wu (wb (string-append p "mlp.up_proj.weight") (list (mcfg-ff c) h)))
                     (wd (wb (string-append p "mlp.down_proj.weight") (list h (mcfg-ff c))))
                     (xn (fused-rms-norm x n1 #:eps eps))
                     (q (rope-half (lin xn wq qw h bq) cosv sinv qw))
                     (kf (mul (rope-half (lin xn wk kvw h bk) kcos ksin kvw)
                              pmask))
                     (vf (mul (lin xn wv kvw h bv) pmask))
                     (qh3 (permute (reshape q (list t qh hd)) (list 1 0 2)))
                     (kf3 (permute (reshape kf (list t kvh hd)) (list 1 0 2)))
                     (vf3 (permute (reshape vf (list t kvh hd)) (list 1 0 2)))
                     (kr (repeat-interleave kf3 g 0))
                     (vr (repeat-interleave vf3 g 0))
                     (scores (mul (bmm qh3 (permute kr (list 0 2 1))) scale))
                     (probs (fused-softmax (add (add scores mask) colmask)))
                     (att (bmm probs vr))
                     (x1 (add x (lin (reshape (permute att (list 1 0 2))
                                              (list t qw))
                                     wo h qw)))
                     (m (fused-rms-norm x1 n2 #:eps eps))
                     (act (fused-silu-mul (lin m wg (mcfg-ff c) h)
                                          (lin m wu (mcfg-ff c) h)))
                     (x2 (add x1 (lin act wd h (mcfg-ff c))))
                     (kc (pad-cache (reverse-time kf3 rev) zk))
                     (vc (pad-cache (reverse-time vf3 rev) zv)))
                (loop (+ i 1) x2 (cons (list kc vc) caches)))))))))

(define (make-prefill-decoder body head pfill c t l max-new pad freqs)
  (let* ((const-cos-sin (prefill-cos-sin c t))
         (const-cos (car const-cos-sin))
         (const-sin (cadr const-cos-sin))
         (const-mask (prefill-mask t))
         (const-zero (prefill-zeros c l))
         (const-rev (prefill-rev c t)))
    (lambda (prompt-ids)
      (let* ((plen (length prompt-ids))
             (padded (append (make-list (- t plen) pad) prompt-ids))
             (outs (pfill (make-ctensor 'int32 (list t) padded)
                          const-cos const-sin const-mask
                          (prefill-colmask t plen)
                          (prefill-pmask t plen)
                          const-zero const-zero const-rev
                          (make-ctensor 'int32 (list 1) (list (- t 1)))))
             (caches (cdr outs))
             (first-logits (head (car outs))))
        (define (run-token tok maskpos trigpos)
          (let* ((ts (trig-ctensors freqs trigpos c))
                 (outs (apply body
                              (append (list (make-ctensor 'int32 (list 1) (list tok))
                                            (car ts) (cadr ts)
                                            (mask-ctensor maskpos l))
                                      caches))))
            (set! caches (cdr outs))
            (car outs)))
        (let ((maxnew (min max-new (- l plen))))
          (let gen ((g 0) (lg first-logits) (out '()) (stopped #f))
            (if (or stopped (>= g maxnew))
                (values (reverse out) stopped)
                (let ((tok (argmax-f32 lg)))
                  (if (memv tok stop-ids-global)
                      (gen g lg out #t)
                      (let ((h2 (run-token tok (+ plen g) (+ t g))))
                        (gen (+ g 1) (head h2) (cons tok out) #f)))))))))))

(define stop-ids-global '())

;;; --- merged mode ------------------------------------------------------------

(define (run-merged tok c arch model-path rows max-new limit)
  (let* ((store (load-model (safetensors-file model-path) #:format 'safetensors
                            #:convert-to-f32? #t))
         (ids (map (lambda (row) (row-prompt-ids tok row)) rows))
         (p (if (null? ids) 1 (apply max (map length ids))))
         (l (+ p max-new))
         (body (compile-forward store (body-inputs c l)
                                (make-body-proc c l)))
         (head (compile-forward store
                                (list (list 'hv 'float32
                                            (list 1 (mcfg-hidden c))))
                                (make-head-proc c)))
         (pfill (compile-forward store (prefill-inputs c p l)
                                 (make-prefill-proc c p l)))
         (decoder (make-prefill-decoder body head pfill c p l max-new
                                        (or (and=> (inf:model-eos tok) car) 0)
                                        (rope-freqs c))))
    (format #t "merged: ~a rows, ~a, prefill T=~a, cache L=~a~%"
            (length rows) model-path p l)
    (let ((recs '())
          (t0 (get-internal-real-time)))
      (for-each
       (lambda (row prompt)
         (let* ((t1 (get-internal-real-time))
                (res (call-with-values (lambda () (decoder prompt)) list))
                (gen (car res)) (stopped (cadr res))
                (ms (ms-since t1))
                (text (inf:detokenize tok gen))
                (rec (row-record row (length prompt) gen stopped text ms)))
           (set! recs (cons rec recs))
           (format #t "[~a] prompt ~a gen ~a ~a ~,1f ms ~a~%"
                   (length recs) (length prompt) (length gen)
                   (if stopped "stop" "max") ms
                   (if (assq-ref rec 'valid) "valid" "INVALID"))))
       rows ids)
      (free-compiled-forward! body)
      (free-compiled-forward! head)
      (free-compiled-forward! pfill)
      (reverse recs))))

;;; --- spot mode: base + adapter, full-sequence forward -----------------------

(define (parse-lora s)
  (let* ((parts (string-split (or s "r=16,alpha=32") #\,))
         (pairs (map (lambda (p)
                       (let ((kv (string-split p #\=)))
                         (cons (string-trim-both (car kv))
                               (and (pair? (cdr kv))
                                    (string->number (string-trim-both (cadr kv)))))))
                     parts))
         (r (assoc-ref pairs "r"))
         (a (assoc-ref pairs "alpha")))
    (unless (and r a) (die "--lora must look like r=16,alpha=32"))
    (list r a)))

(define (make-spot-forward c t)
  (let ((block (make-block c t)))
    (lambda (base ad scale causal x-ids row-ids)
      (let* ((emb (list-ref base 0))
             (tail (list-ref base (+ 1 (* per-layer-base (mcfg-layers c))))))
        (let loop ((i 0) (x (index-select emb 0 x-ids)))
          (if (= i (mcfg-layers c))
              (let ((h (fused-rms-norm x tail #:eps (mcfg-eps c))))
                (matmul (index-select h 0 row-ids) (transpose emb)))
              (loop (+ i 1) (block base ad scale causal i x))))))))

(define (run-spot tok c arch rows max-new limit base-path ckpt-path rank alpha)
  (unless (device-available?)
    (die "spot mode needs the CUDA device build"))
  (let* ((bc (load-mcfg base-path))
         (bs (call-with-values (lambda () (open-base bc)) list))
         (bstore (car bs))
         (base (cadr bs))
         (executor (device-executor
                    #:precision 'strict
                    #:weights bstore
                    #:weight-name (base-weight-name bc)))
         (ad0 (make-adapters bc rank))
         (ad (fresh-leaves ad0))
         (ms (fresh-leaves (make-moments ad0)))
         (vs (fresh-leaves (make-moments ad0)))
         (s (make-leaf (make-step)))
         (ids (map (lambda (row) (row-prompt-ids tok row)) rows))
         (p (if (null? ids) 1 (apply max (map length ids))))
         (t (+ p max-new))
         (causal (make-causal t))
         (fwd (trace-function (make-spot-forward bc t) #:executor executor))
         (scale (/ alpha rank)))
    (load-checkpoint! ckpt-path ad ms vs s)
    (format #t "spot: ~a rows, base ~a, rank ~a, checkpoint ~a~%"
            (length rows) base-path rank ckpt-path)
    (let ((recs '())
          (t0 (get-internal-real-time)))
      (for-each
       (lambda (row prompt)
         (let* ((plen (length prompt))
                (maxnew (min max-new (- t plen)))
                (seq (append prompt (make-list (- t plen) 0)))
                (t1 (get-internal-real-time)))
           (let gen ((g 0) (seq seq) (out '()) (stopped #f))
             (if (or stopped (>= g maxnew))
                 (let* ((ms (ms-since t1))
                        (text (inf:detokenize tok (reverse out)))
                        (rec (row-record row plen (reverse out) stopped text ms)))
                   (set! recs (cons rec recs))
                   (format #t "[~a] prompt ~a gen ~a ~a ~,1f ms ~a~%"
                           (length recs) plen (length out)
                           (if stopped "stop" "max") ms
                           (if (assq-ref rec 'valid) "valid" "INVALID")))
                 (let* ((last (+ plen g -1))
                        (xids (make-ctensor 'int32 (list t) seq))
                        (rids (make-ctensor 'int32 (list 1) (list last)))
                        (lg (fwd base ad scale causal xids rids))
                        (tok (argmax-f32 lg)))
                   (if (memv tok stop-ids-global)
                       (gen g seq out #t)
                       (gen (+ g 1)
                            (append (take seq (+ last 1))
                                    (list tok)
                                    (drop seq (+ last 2)))
                            (cons tok out) #f)))))))
       rows ids)
      (reverse recs))))

;;; --- agreement against a merged predictions file ----------------------------

(define (read-prediction-tokens path)
  (let loop ((lines (read-file-lines path)) (acc '()))
    (if (null? lines)
        (reverse acc)
        (let* ((line (car lines))
               (rec (and (not (string-null? line)) (json-parse-string line))))
          (loop (cdr lines)
                (if rec (cons rec acc) acc))))))

(define (tally-agreement recs predictions)
  (let ((agree 0) (total 0))
    (for-each
     (lambda (r)
       (let ((m (find (lambda (p)
                        (equal? (assoc-ref p "id") (assq-ref r 'id)))
                      predictions)))
         (when m
           (set! total (+ total 1))
           (let ((mtok (assoc-ref m "tokens")))
             (when (and (list? mtok)
                        (equal? mtok (assq-ref r 'tokens)))
               (set! agree (+ agree 1)))))))
     recs)
    (values agree total)))

;;; --- run --------------------------------------------------------------------

(define (run argv)
  "Run the eval subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "eval")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((model-path (require-option opts "model" "model path"))
             (val-path (require-option opts "val" "validation JSONL"))
             (out-path (require-option opts "out" "predictions JSONL"))
             (max-new (opt-integer opts "max-tokens" 32))
             (temp (opt-number opts "temp" 0.0))
             (limit (opt-integer opts "limit" #f))
             (ckpt (opt-value opts "ckpt"))
             (base-path (opt-value opts "base"))
             (compare (opt-value opts "compare"))
             (def-path (opt-value opts "def"))
             (gguf-path (opt-value opts "gguf")))
        (unless (file-exists? val-path)
          (die "no such validation file: ~a" val-path))
        (unless (> max-new 0) (die "--max-tokens must be positive"))
        (unless (= temp 0.0)
          (die "--temp must be 0: boom eval is deterministic greedy"))
        (when (and ckpt (not base-path))
          (die "--ckpt needs --base (the unmerged model to apply it to)"))
        (let* ((mode (engine-mode opts))
               (gguf-model? (ends-with? model-path ".gguf"))
               (traced? (or ckpt (eq? mode 'graph))))
          (when (and (eq? mode 'graph) gguf-model?)
            (die "--engine graph evaluates a merged safetensors model; ~a is a \
GGUF (the engine is its only path)" model-path))
          (let* ((tokenizer (or (resolve-tokenizer model-path
                                                   (opt-value opts "tokenizer"))
                                (die "no tokenizer GGUF found for ~a; pass --tokenizer"
                                     model-path)))
                 (engine-file (and (not traced?)
                                   (if gguf-model?
                                       model-path
                                       (engine-gguf model-path tokenizer))))
                 (tok (inf:load-model (or engine-file tokenizer))))
            (let* ((rows (read-jsonl val-path))
                   (rows (if limit (take rows (min limit (length rows))) rows)))
              (when (null? rows) (die "no rows in ~a" val-path))
              (let* ((c (and traced?
                             (load-mcfg model-path #:def-path def-path
                                        #:gguf-path gguf-path)))
                     (arch (if c (mcfg-arch c) (inf:model-arch tok))))
                (set! stop-ids-global (stop-ids tok arch))
                (format #t "eval: ~a rows, ~a, tokenizer ~a, stop ~a~%"
                        (length rows) model-path tokenizer stop-ids-global)
                (when engine-file
                  (format #t "engine: ~a~%" engine-file))
                (let* ((t1 (get-internal-real-time))
                       (recs
                        (cond
                         (ckpt
                          (let-values (((rank alpha)
                                        (apply values
                                               (parse-lora
                                                (opt-value opts "lora")))))
                            (run-spot tok c arch rows max-new limit base-path
                                      ckpt rank alpha)))
                         ((eq? mode 'graph)
                          (run-merged tok c arch model-path rows max-new limit))
                         (else
                          (run-gguf tok rows max-new))))
                       (t2 (get-internal-real-time)))
                (ensure-dir! (parent-dir out-path))
                (with-output-to-file out-path
                  (lambda ()
                    (for-each (lambda (r)
                                (display (record-json r))
                                (newline))
                              recs)))
                (report recs)
                (when compare
                  (when (file-exists? compare)
                    (let-values (((agree total)
                                  (tally-agreement recs
                                                   (read-prediction-tokens compare))))
                      (format #t "~%agreement with ~a: ~a/~a identical token streams~%"
                              compare agree total))))
                (format #t "~%wall ~,1f s (~,2f s/sample), predictions -> ~a~%"
                        (/ (- t2 t1) internal-time-units-per-second)
                        (/ (- t2 t1) internal-time-units-per-second
                           (length recs))
                        out-path)
                (inf:free-model! tok)
                (exit 0))))))))))

;; The session decoder returns every produced token; the caller decides where
;; the reply ends, so cut the stream at the first EOS id and report the stop.
(define (cut-at-stop ids stops)
  (let loop ((ids ids) (kept '()))
    (cond ((null? ids) (values (reverse kept) #f))
          ((memv (car ids) stops) (values (reverse kept) #t))
          (else (loop (cdr ids) (cons (car ids) kept))))))

;; A GGUF model is evaluated with the runtime's own session decoder.
(define (run-gguf tok rows max-new)
  (let ((session (inf:make-session tok 16384))
        (recs '())
        (t0 (get-internal-real-time)))
    (for-each
     (lambda (row)
       (let* ((t1 (get-internal-real-time))
              (segments (prompt-segments (assoc-ref row "messages")))
              (prompt (inf:tokenize-segments tok segments))
              (raw (inf:generate-tokens session prompt max-new
                                        #:temperature 0.0)))
         (let-values (((gen stopped) (cut-at-stop raw stop-ids-global)))
           (let* ((text (inf:detokenize tok gen))
                  (ms (ms-since t1))
                  (rec (row-record row (length prompt) gen stopped text ms)))
             (set! recs (cons rec recs))
             (format #t "[~a] prompt ~a ~,1f ms ~a~%"
                     (length recs) (length prompt) ms
                     (if (assq-ref rec 'valid) "valid" "INVALID"))))))
     rows)
    (reverse recs)))
