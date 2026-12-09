;;; SonicBoom command line — `boom prep`.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Tokenize a standard ChatML JSONL corpus into deterministic, length-bucketed
;;; training shards.  Each JSONL row has a `messages' array of {role, content}
;;; objects.  The conversation is rendered as ChatML:
;;;
;;;   <|im_start|>ROLE\nCONTENT<|im_end|>\n   (one per message)
;;;
;;; with the template markers tokenized as special tokens and every message as
;;; plain text, so a marker spelled inside a message stays text and cannot
;;; forge a turn.  The training labels are the next-token targets of assistant
;;; content and its closing <|im_end|>; system, user, headers, the trailing
;;; newline and padding are -100.

(define-module (sonicboom cli prep)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-11)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli chatml)
  #:use-module (sonicboom inference)
  #:export (run help))

(define (help)
  "Print the prep usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom prep --data FILE --tokenizer MODEL.gguf --out DIR [options]

Tokenize ChatML JSONL into deterministic length-bucketed shards for `boom
train'.  Every row has a `messages' array with role/content objects.

Options:
  --data FILE          training JSONL (required)
  --val FILE           validation JSONL (optional; sharded as split `val')
  --tokenizer GGUF     the model whose tokenizer is used (required)
  --out DIR            shard directory (required)
  --buckets LIST       comma-separated ascending lengths
                       (default 160,256,384,576); a row longer than the
                       largest bucket is left out whole and reported
  --emit-lm-ids FILE   write the sorted unique assistant target token ids
                       plus the model EOS ids as JSON
  -h, --help           show this help
")
  (newline))

(define %spec
  '(("data" #t) ("val" #t) ("tokenizer" #t) ("out" #t)
    ("buckets" #t) ("emit-lm-ids" #t)))

(define (parse-buckets text)
  (let ((bs (map (lambda (p)
                   (or (string->number p)
                       (die "--buckets: not a number: ~a" p)))
                 (string-split text #\,))))
    (unless (and (pair? bs)
                 (every (lambda (b) (and (integer? b) (exact? b) (> b 0))) bs))
      (die "--buckets: expected positive integers"))
    (unless (every < bs (cdr bs))
      (die "--buckets: lengths must be ascending"))
    bs))

;; One tokenized piece: (valid? . ids).
(define (piece model kind text valid?)
  (cons valid? (tokenize-segments model (list (cons kind text)))))

(define (render-row model row row-number)
  (let* ((messages (assoc-ref row "messages")))
    (unless (and (list? messages) (pair? messages))
      (die "row ~a: missing or empty `messages' array" row-number))
    ;; Assemble the pieces, then tokenize each; validity marks the tokens the
    ;; assistant must learn to emit.
    (let ((pieces
           (let loop ((ms messages) (groups '()) (any-assistant? #f))
             (if (null? ms)
                 (begin
                   (unless any-assistant?
                     (die "row ~a: no assistant message to learn" row-number))
                   (apply append (reverse groups)))
                 (let* ((m (car ms))
                        (role (message-role m))
                        (content (message-content m)))
                   (unless (and (string? role) (string? content))
                     (die "row ~a: every message needs string role and content"
                          row-number))
                   (let ((assistant? (string=? role "assistant")))
                     (loop (cdr ms)
                           (cons (list
                                  (piece model 'special "<|im_start|>" #f)
                                  (piece model 'text (string-append role "\n") #f)
                                  (piece model 'text content assistant?)
                                  (piece model 'special "<|im_end|>" assistant?)
                                  (piece model 'text "\n" #f))
                                 groups)
                           (or any-assistant? assistant?))))))))
      (let* ((ids (append-map cdr pieces))
             (valid (append-map (lambda (p)
                                  (make-list (length (cdr p)) (car p)))
                                pieces))
             (valid-ids (delete-duplicates
                         (fold-right (lambda (id ok acc)
                                       (if ok (cons id acc) acc))
                                     '() ids valid)
                         =)))
        (unless (pair? valid-ids)
          (die "row ~a: the assistant reply has no tokens" row-number))
        (let ((labels
               ;; Position t predicts token t+1 when that token is an
               ;; assistant target; the last target has no successor.
               (let loop ((ok (cdr valid)) (id (cdr ids)) (acc '()))
                 (if (null? ok)
                     (reverse (cons -100 acc))
                     (loop (cdr ok) (cdr id)
                           (cons (if (car ok) (car id) -100) acc))))))
          (list ids labels valid-ids))))))

(define (read-jsonl path)
  (let loop ((lines (read-file-lines path)) (rows '()) (n 0))
    (if (null? lines)
        (reverse rows)
        (let ((line (car lines)))
          (if (string-null? line)
              (loop (cdr lines) rows n)
              (loop (cdr lines)
                    (cons (json-parse-string line) rows)
                    (+ n 1)))))))

(define (bucket-for buckets n)
  (or (find (lambda (b) (<= n b)) buckets)
      #f))

(define (write-split! model split path buckets out-dir pad-id lm-ids)
  "Return (values entries kept-valid-ids)."
  (let* ((rows (read-jsonl path))
         (rendered (map (lambda (i row) (render-row model row i))
                        (iota (length rows)) rows))
         (max-bucket (last buckets))
         (kept '())
         (skipped '()))
    (for-each
     (lambda (i r)
       (let ((ids (car r)))
         (if (or (> (length ids) max-bucket)
                 (not (bucket-for buckets (length ids))))
             (set! skipped (cons i skipped))
             (set! kept (cons (list i r (bucket-for buckets (length ids))) kept)))))
     (iota (length rendered)) rendered)
    (set! kept (reverse kept))
    (set! skipped (reverse skipped))
    (let ((entries
           (map (lambda (bucket)
                  (let* ((in-bucket (filter (lambda (k) (= bucket (caddr k))) kept))
                         ;; CAP bounds the number of labelled (assistant)
                         ;; positions in a row: training allocates per-sample
                         ;; target lists of this length.
                         (cap (fold (lambda (k m)
                                      (max m (count (lambda (l) (>= l 0))
                                                    (cadr (cadr k)))))
                                    0 in-bucket))
                         (count (length in-bucket))
                         (file (shard-file-name split bucket))
                         (samples
                          (map (lambda (k)
                                 (let* ((r (cadr k))
                                        (ids (car r))
                                        (labels (cadr r)))
                                   (list (car k)
                                         (append ids
                                                 (make-list (- bucket (length ids))
                                                            pad-id))
                                         (append labels
                                                 (make-list (- bucket (length labels))
                                                            -100)))))
                               in-bucket)))
                    (write-shard (string-append out-dir "/" file)
                                 bucket count cap pad-id samples)
                    (list split bucket count cap file)))
                buckets)))
      (for-each (lambda (k)
                  (set! lm-ids (lappend-unique lm-ids (caddr (cadr k)))))
                kept)
      (format #t "~a: ~a rows, ~a kept, ~a left out whole~%"
              split (length rows) (length kept) (length skipped))
      (for-each
       (lambda (i)
         (let ((row (list-ref rows i)))
           (format #t "  row ~a ~@[id ~a ~]~@[dataset ~a ~]exceeds bucket ~a~%"
                   i (assoc-ref row "id") (assoc-ref row "dataset") max-bucket)))
       skipped)
      (values entries lm-ids))))

(define (lappend-unique acc ids)
  (fold (lambda (id a) (if (memv id a) a (cons id a))) acc ids))

(define (write-lm-ids path ids eos-ids)
  (let ((all (sort (delete-duplicates (append ids eos-ids) =) <)))
    (write-text-file
     path
     (string-append
      "{\"eos\":[" (string-join (map number->string eos-ids) ",")
      "],\"ids\":[" (string-join (map number->string all) ",") "]}\n"))
    (format #t "wrote ~a assistant target ids (~a unique, EOS included)~%"
            path (length all))))

(define (run argv)
  "Run the prep subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "prep")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (unless (null? pos)
        (die "unexpected argument: ~a" (car pos)))
      (let* ((data (require-option opts "data" "training JSONL"))
             (tokenizer (require-option opts "tokenizer" "tokenizer GGUF"))
             (out (require-option opts "out" "shard directory"))
             (val (opt-string opts "val" #f))
             (buckets (parse-buckets
                       (opt-string opts "buckets" "160,256,384,576")))
             (emit (opt-string opts "emit-lm-ids" #f))
             (model (load-model tokenizer))
             (eos-ids (model-eos model))
             (pad-id (if (pair? eos-ids) (car eos-ids) 0)))
        (ensure-dir! out)
        (catch #t
          (lambda ()
            (call-with-values
                (lambda () (write-split! model 'train data buckets out pad-id '()))
              (lambda (train-entries lm-ids)
                (let-values (((val-entries lm-ids)
                              (if val
                                  (write-split! model 'val val buckets out
                                                pad-id lm-ids)
                                  (values '() lm-ids))))
                  (let ((manifest (append train-entries val-entries)))
                    (write-manifest (string-append out "/manifest.txt") manifest)
                    (format #t "~a shards, padding id ~a~%"
                            (length manifest) pad-id)
                    (when emit
                      (write-lm-ids emit lm-ids eos-ids)))))))
          (lambda (key . args)
            (free-model! model)
            (apply throw key args)))
        (free-model! model)))))
