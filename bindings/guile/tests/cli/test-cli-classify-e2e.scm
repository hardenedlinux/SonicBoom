;;; SonicBoom — `boom classify' end-to-end test (self-contained 1024-hidden model)
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Builds a synthetic one-layer, 1024-hidden XLM-R multi-head classifier in a
;;; temp directory (no external data), then checks through the real `boom'
;;; subprocess:
;;;   1. CPU run writes one S-expression line per input in order, each line
;;;      parseable by Guile `(read)', probabilities with exactly two decimals,
;;;      and `--top-k' alternatives;
;;;   2. `--embed' is exactly N * 1024 * 4 bytes;
;;;   3. a repeat CPU run is byte-identical for OUT.sexp and OUT.f32;
;;;   4. bad inputs exit 1;
;;;   5. on a CUDA build/device: the CUDA run also works and is byte-identical
;;;      across two runs, and --device cuda --min-free-vram 999999 exits
;;;      exactly 75 without creating any output.

(use-modules (srfi srfi-1)
             (srfi srfi-13)
             (srfi srfi-64)
             (rnrs bytevectors)
             (ice-9 binary-ports)
             (ice-9 format)
             (ice-9 regex)
             (ice-9 rdelim)
             (sonicboom ffi))

(define root (or (getenv "SONICBOOM_SRC_DIR") "."))
(define boom-bin
  (or (getenv "BOOM_BIN") (string-append root "/build/bin/boom")))

(define (cuda-build?)
  (let* ((info (build-info)) (cuda (assq-ref info 'cuda)))
    (and cuda (eq? (assq-ref cuda 'enabled) #t))))

(define (slurp path)
  (call-with-input-file path get-bytevector-all))

(define (write-text path text)
  (call-with-output-file path
    (lambda (port) (display text port))))

(define tmp (format #f "/tmp/sb-guile-cli-classify-~a" (getpid)))
(define (rm-rf dir)
  (when (file-exists? dir)
    (system* "rm" "-rf" dir)))

(define kTokenizerJson "
{
  \"model\": {
    \"type\": \"Unigram\",
    \"unk_id\": 3,
    \"vocab\": [
      [\"<s>\", -1000.0], [\"<pad>\", -1000.0], [\"</s>\", -1000.0],
      [\"<unk>\", -1000.0], [\"▁\", -5.0],
      [\"a\", -1.0], [\"b\", -1.0], [\"c\", -1.0], [\"d\", -1.0], [\"e\", -1.0],
      [\"f\", -1.0], [\"g\", -1.0], [\"h\", -1.0], [\"i\", -1.0], [\"j\", -1.0],
      [\"k\", -1.0], [\"l\", -1.0], [\"m\", -1.0], [\"n\", -1.0], [\"o\", -1.0],
      [\"p\", -1.0], [\"q\", -1.0], [\"r\", -1.0], [\"s\", -1.0], [\"t\", -1.0],
      [\"u\", -1.0], [\"v\", -1.0], [\"w\", -1.0], [\"x\", -1.0], [\"y\", -1.0],
      [\"z\", -1.0], [\".\", -1.0], [\",\", -1.0], [\"!\", -1.0], [\"?\", -1.0],
      [\"0\", -1.0], [\"1\", -1.0], [\"2\", -1.0], [\"3\", -1.0], [\"4\", -1.0],
      [\"5\", -1.0], [\"6\", -1.0], [\"7\", -1.0], [\"8\", -1.0], [\"9\", -1.0]
    ]
  },
  \"normalizer\": null,
  \"added_tokens\": [
    {\"id\": 0, \"content\": \"<s>\", \"special\": true},
    {\"id\": 1, \"content\": \"<pad>\", \"special\": true},
    {\"id\": 2, \"content\": \"</s>\", \"special\": true},
    {\"id\": 3, \"content\": \"<unk>\", \"special\": true}
  ]
}
")


(define kLabels "(labels
  (name test-classifier)
  (schema 1)
  (build \"2027.01\")
  (max-tokens 16)
  (heads
    (topic (alpha beta gamma) (temperature 1.0))
    (sentiment (pos neg) (temperature 1.0))))
")


(define (shape-count shape) (apply * shape))

(define (build-layout specs)
  (let loop ((ss specs) (off 0) (acc '()))
    (if (null? ss)
        (reverse acc)
        (let* ((name (caar ss))
               (shape (cadar ss))
               (bytes (* 4 (shape-count shape))))
          (loop (cdr ss) (+ off bytes)
                (cons (list name shape off bytes) acc))))))

(define (header-json layout)
  (call-with-output-string
    (lambda (p)
      (display "{" p)
      (let loop ((l layout) (first #t))
        (unless (null? l)
          (unless first (display "," p))
          (let* ((rec (car l))
                 (name (car rec))
                 (shape (cadr rec))
                 (off (caddr rec))
                 (bytes (cadddr rec)))
            (format p "~s:{\"dtype\":\"F32\",\"shape\":[~a],\"data_offsets\":[~a,~a]}"
                    name
                    (string-join (map number->string shape) ",")
                    off (+ off bytes)))
          (loop (cdr l) #f)))
      (display "}" p))))

(define (pad8 s)
  (let ((rem (modulo (string-length s) 8)))
    (if (zero? rem) s (string-append s (make-string (- 8 rem) #\space)))))

(define H 1024)

(define (write-tiny-1024-model dir)
  (mkdir dir)
  (write-text (string-append dir "/config.json")
              (string-append
               "{\"vocab_size\":64,\"hidden_size\":1024,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":4,"
               "\"intermediate_size\":64,\"max_position_embeddings\":32,"
               "\"type_vocab_size\":1,\"pad_token_id\":1,"
               "\"layer_norm_eps\":1e-5,\"hidden_act\":\"gelu\"}\n"))
  (write-text (string-append dir "/tokenizer.json") kTokenizerJson)
  (write-text (string-append dir "/labels.scm") kLabels)
  (let* ((specs
          `(("embeddings.word_embeddings.weight" (64 ,H))
            ("embeddings.position_embeddings.weight" (32 ,H))
            ("embeddings.token_type_embeddings.weight" (1 ,H))
            ("embeddings.LayerNorm.weight" (,H))
            ("embeddings.LayerNorm.bias" (,H))
            ("encoder.layer.0.attention.self.query.weight" (,H ,H))
            ("encoder.layer.0.attention.self.query.bias" (,H))
            ("encoder.layer.0.attention.self.key.weight" (,H ,H))
            ("encoder.layer.0.attention.self.key.bias" (,H))
            ("encoder.layer.0.attention.self.value.weight" (,H ,H))
            ("encoder.layer.0.attention.self.value.bias" (,H))
            ("encoder.layer.0.attention.output.dense.weight" (,H ,H))
            ("encoder.layer.0.attention.output.dense.bias" (,H))
            ("encoder.layer.0.attention.output.LayerNorm.weight" (,H))
            ("encoder.layer.0.attention.output.LayerNorm.bias" (,H))
            ("encoder.layer.0.intermediate.dense.weight" (64 ,H))
            ("encoder.layer.0.intermediate.dense.bias" (64))
            ("encoder.layer.0.output.dense.weight" (,H 64))
            ("encoder.layer.0.output.dense.bias" (,H))
            ("encoder.layer.0.output.LayerNorm.weight" (,H))
            ("encoder.layer.0.output.LayerNorm.bias" (,H))
            ("classifier.topic.weight" (3 ,H))
            ("classifier.topic.bias" (3))
            ("classifier.sentiment.weight" (2 ,H))
            ("classifier.sentiment.bias" (2))))
         (layout (build-layout specs))
         (total (let ((last (last layout)))
                  (+ (caddr last) (cadddr last))))
         (data (make-bytevector total 0)))
    (define (rec name) (assoc name layout))
    (define (base name) (caddr (rec name)))
    (define (set-f32! off v)
      (bytevector-ieee-single-native-set! data off (exact->inexact v)))
    (define (fill-sin! name n scale freq)
      (let ((off (base name)))
        (let loop ((i 0))
          (when (< i n)
            (set-f32! (+ off (* 4 i))
                      (* scale (sin (+ (* freq i) 0.37))))
            (loop (+ i 1))))))
    (define (fill-const! name n v)
      (let ((off (base name)))
        (let loop ((i 0))
          (when (< i n)
            (set-f32! (+ off (* 4 i)) v)
            (loop (+ i 1))))))
    (fill-sin! "embeddings.word_embeddings.weight" (* 64 H) 0.08 0.0131)
    (fill-sin! "embeddings.position_embeddings.weight" (* 32 H) 0.05 0.0173)
    (fill-const! "embeddings.LayerNorm.weight" H 1.0)
    (fill-const! "encoder.layer.0.attention.output.LayerNorm.weight" H 1.0)
    (fill-const! "encoder.layer.0.output.LayerNorm.weight" H 1.0)
    (fill-sin! "classifier.topic.weight" (* 3 H) 0.05 0.0191)
    (fill-sin! "classifier.sentiment.weight" (* 2 H) 0.04 0.0233)
    (let ((off (base "classifier.topic.bias")))
      (for-each (lambda (v i) (set-f32! (+ off (* 4 i)) v))
                '(-0.2 0.1 0.3) '(0 1 2)))
    (let ((off (base "classifier.sentiment.bias")))
      (for-each (lambda (v i) (set-f32! (+ off (* 4 i)) v))
                '(0.15 -0.1) '(0 1)))
    (let* ((hdr (pad8 (header-json layout)))
           (hlen (string-length hdr))
           (len-bv (make-bytevector 8 0)))
      (bytevector-u64-native-set! len-bv 0 hlen)
      (call-with-output-file (string-append dir "/model.safetensors")
        (lambda (port)
          (put-bytevector port len-bv)
          (put-bytevector port (string->utf8 hdr))
          (put-bytevector port data))
        #:binary #t))))

(define (run-boom . args)
  (ash (apply system* boom-bin "classify" args) -8))

(define (read-lines path)
  (call-with-input-file path
    (lambda (port)
      (let loop ((acc '()))
        (let ((line (read-line port)))
          (if (eof-object? line)
              (reverse acc)
              (loop (cons line acc))))))))

(define decimal-re (make-regexp "[0-9]+\\.[0-9]+"))

(define (check-line-format line lineno alts-expected)
  (test-assert (format #f "line ~a parses as one S-expression" lineno)
    (call-with-input-string line
      (lambda (port)
        (let ((form (read port)))
          (and (pair? form)
               (eq? (car form) 'item)
               (string? (cadr form))
               (equal? (caddr form) '(model test-classifier 1 "2027.01"))
               (eof-object? (read port)))))))
  (let ((p (string-index line #\.)))
    (test-assert (format #f "line ~a has a probability" lineno)
      (and p (> p 0))))
  (let loop ((start 0) (count 0))
    (let ((m (regexp-exec decimal-re line start)))
      (if m
          (let* ((tok (match:substring m 0))
                 (dot (string-index tok #\.)))
            (test-equal (format #f "line ~a probability ~a has 2 decimals" lineno tok)
              2 (- (string-length tok) dot 1))
            (loop (match:end m 0) (+ count 1)))
          (test-assert (format #f "line ~a has probabilities" lineno)
            (> count 0)))))
  (let ((form (call-with-input-string line read)))
    (let* ((heads (cdddr form))
           (alts (apply + (map (lambda (h)
                                 (length (filter (lambda (x)
                                                   (and (pair? x) (eq? (car x) 'alt)))
                                                 (cdddr h))))
                               heads))))
      (test-equal (format #f "line ~a has ~a top-k alternatives" lineno alts-expected)
        alts-expected alts))))

(define (check-output path alts-expected expected-ids)
  (let* ((lines (read-lines path))
         (text (utf8->string (slurp path))))
    (test-equal "one output line per input record" 5 (length lines))
    (test-assert "output ends with a newline and has no blank lines"
      (and (string-suffix? "\n" text)
           (not (string-contains text "\n\n"))))
    (for-each (lambda (line id i) 
                (let ((form (with-input-from-string line read)))
                  (test-equal (format #f "record ~a keeps input order" i)
                    id (cadr form))))
              lines expected-ids '(0 1 2 3 4))
    (let loop ((ls lines) (i 0))
      (unless (null? ls)
        (check-line-format (car ls) i alts-expected)
        (loop (cdr ls) (+ i 1))))))

(test-begin "sonicboom-cli-classify-e2e")

(rm-rf tmp)
(mkdir tmp)
(define model (string-append tmp "/model"))
(write-tiny-1024-model model)

(define input (string-append tmp "/input.jsonl"))
(write-text input
            (string-append
             "{\"id\": \"t3_abc:c_def\", \"text\": \"alpha beta gamma\", \"context\": \"ctx one\", \"extra\": 1}\n"
             "{\"id\": \"t4\", \"text\": \"beta gamma\", \"context\": \"\"}\n"
             "{\"id\": \"t5\", \"text\": \"alpha\", \"context\": null}\n"
             "{\"id\": \"quote\\\"id\", \"text\": \"gamma alpha\"}\n"
             "{\"id\": \"back\\\\slash\", \"text\": \"delta epsilon\"}\n"))
(define expected-ids '("t3_abc:c_def" "t4" "t5" "quote\"id" "back\\slash"))

(define out1 (string-append tmp "/out1.sexp"))
(define emb1 (string-append tmp "/emb1.f32"))
(test-equal "CPU classify exits 0" 0
  (run-boom "--model" model "--input" input "--output" out1
            "--embed" emb1 "--batch" "2" "--device" "cpu" "--top-k" "2"))
(test-assert "the output file exists" (file-exists? out1))
(test-assert "the embed file exists" (file-exists? emb1))
(test-equal "embed is N * 1024 * 4 bytes" (* 5 1024 4)
  (bytevector-length (slurp emb1)))
(check-output out1 2 expected-ids)

(let ((out2 (string-append tmp "/out2.sexp"))
      (emb2 (string-append tmp "/emb2.f32")))
  (test-equal "a second CPU run exits 0" 0
    (run-boom "--model" model "--input" input "--output" out2
              "--embed" emb2 "--batch" "2" "--device" "cpu" "--top-k" "2"))
  (test-assert "CPU repeat OUT.sexp is byte-identical"
    (equal? (slurp out1) (slurp out2)))
  (test-assert "CPU repeat OUT.f32 is byte-identical"
    (equal? (slurp emb1) (slurp emb2))))

(let ((out3 (string-append tmp "/out3.sexp")))
  (test-equal "top-k 1 run exits 0" 0
    (run-boom "--model" model "--input" input "--output" out3
              "--device" "cpu"))
  (check-output out3 0 expected-ids)
  (test-assert "top-k 1 emits no alt forms"
    (not (string-contains (utf8->string (slurp out3)) "(alt "))))

(let ((bad-out (string-append tmp "/bad.sexp")))
  (test-equal "a missing model directory exits 1" 1
    (run-boom "--model" (string-append tmp "/absent") "--input" input
              "--output" bad-out "--device" "cpu"))
  (test-assert "a failed run writes no output" (not (file-exists? bad-out))))

(if (and (cuda-build?) (file-exists? "/dev/nvidia0"))
    (begin
      (let ((cout1 (string-append tmp "/cuda1.sexp"))
            (cemb1 (string-append tmp "/cuda1.f32"))
            (cout2 (string-append tmp "/cuda2.sexp"))
            (cemb2 (string-append tmp "/cuda2.f32")))
        (test-equal "CUDA classify exits 0" 0
          (run-boom "--model" model "--input" input "--output" cout1
                    "--embed" cemb1 "--batch" "2" "--device" "cuda"
                    "--top-k" "2"))
        (test-equal "CUDA embed is N * 1024 * 4 bytes" (* 5 1024 4)
          (bytevector-length (slurp cemb1)))
        (check-output cout1 2 expected-ids)
        (test-equal "a second CUDA run exits 0" 0
          (run-boom "--model" model "--input" input "--output" cout2
                    "--embed" cemb2 "--batch" "2" "--device" "cuda"
                    "--top-k" "2"))
        (test-assert "CUDA repeat OUT.sexp is byte-identical"
          (equal? (slurp cout1) (slurp cout2)))
        (test-assert "CUDA repeat OUT.f32 is byte-identical"
          (equal? (slurp cemb1) (slurp cemb2))))
      (let ((out75 (string-append tmp "/out75.sexp"))
            (emb75 (string-append tmp "/emb75.f32")))
        (test-equal "--min-free-vram 999999 exits exactly 75" 75
          (run-boom "--model" model "--input" input "--output" out75
                    "--embed" emb75 "--device" "cuda"
                    "--min-free-vram" "999999"))
        (test-assert "the VRAM refusal writes no output"
          (and (not (file-exists? out75))
               (not (file-exists? emb75))))))
    (format #t "cuda path skipped (no CUDA build/device)~%"))

(test-end "sonicboom-cli-classify-e2e")
(rm-rf tmp)
