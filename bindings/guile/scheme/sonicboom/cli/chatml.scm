;;; SonicBoom command line — ChatML shard format.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The on-disk interface between `boom prep` and `boom train` (and the
;;; validation split of `boom train --eval`): one binary shard per
;;; (split, bucket) plus a text manifest.
;;;
;;; Shard (little-endian):
;;;   header   8 x u32: magic "SBDS", version 1, bucket, count, cap, record
;;;                     size in bytes, padding id, reserved 0
;;;   record   u32 row-id, u32 ids[bucket], s32 labels[bucket]
;;; A label is -100 where the position is not trained.  The padding id fills
;;; the unused tail of `ids` and is never labelled.  Rows keep file order.
;;;
;;; Manifest, one line per shard: SPLIT BUCKET COUNT CAP FILE
;;; split is `train' or `val'; file is relative to the shard directory.

(define-module (sonicboom cli chatml)
  #:use-module (srfi srfi-1)
  #:use-module (ice-9 format)
  #:use-module (ice-9 binary-ports)
  #:use-module (rnrs bytevectors)
  #:use-module (sonicboom cli common)
  #:export (shard-magic shard-version shard-file-name
            write-shard read-shard write-manifest read-manifest
            message-role message-content chatml-segments))

;; The little-endian magic that opens a shard file, the ASCII bytes "SBDS".
(define shard-magic #x53424453)           ; "SBDS"
;; The shard format version written by write-shard and checked by read-shard.
(define shard-version 1)

(define (shard-file-name split bucket)
  "Return the shard file name for SPLIT and BUCKET.

The name is SPLIT-BUCKET.sbds, placed by the caller in the shards directory.
Args:
  split: the split symbol or name, normally train or val.
  bucket: the bucketed sequence length.
Returns: the file name as a string.
PyTorch: none"
  (format #f "~a-~a.sbds" split bucket))

(define (write-shard path bucket count cap pad-id samples)
  "Write SAMPLES, a list of (row-id ids labels), to PATH.
IDS and LABELS are bucket long; the record size is a function of the bucket,
so a truncated write is detectable on read.
PyTorch: none"
  (ensure-dir! (parent-dir path))
  (let* ((record (+ 4 (* 2 4 bucket)))       ; row-id + ids[] + labels[]
         (port (open-file path "wb")))
    (define (put-u32 v) (put-bytevector port (u32-le v)))
    (define (put-s32 v) (put-bytevector port (s32-le v)))
    (put-u32 shard-magic)
    (put-u32 shard-version)
    (put-u32 bucket)
    (put-u32 count)
    (put-u32 cap)
    (put-u32 record)
    (put-u32 pad-id)
    (put-u32 0)
    (for-each
     (lambda (s)
       (let ((row (list-ref s 0)) (ids (list-ref s 1)) (labels (list-ref s 2)))
         (unless (and (= (length ids) bucket) (= (length labels) bucket))
           (die "shard ~a: sample ~a is not bucket-wide" path row))
         (put-u32 row)
         (for-each put-u32 ids)
         (for-each put-s32 labels)))
     samples)
    (close-port port)))

(define (u32-le n)
  (let ((bv (make-bytevector 4)))
    (bytevector-u32-set! bv 0 n (endianness little))
    bv))

(define (s32-le n)
  (let ((bv (make-bytevector 4)))
    (bytevector-s32-set! bv 0 n (endianness little))
    bv))

(define (read-shard path)
  "Read PATH and return (values bucket cap pad-id samples).
PyTorch: none"
  (call-with-input-file path
    (lambda (port)
      (define (get-u32)
        (bytevector-u32-ref (get-bytevector-n port 4) 0 (endianness little)))
      (define (get-s32)
        (bytevector-s32-ref (get-bytevector-n port 4) 0 (endianness little)))
      (let ((magic (get-u32)) (version (get-u32)))
        (unless (= magic shard-magic)
          (die "~a is not a SonicBoom shard" path))
        (unless (= version shard-version)
          (die "~a: unsupported shard version ~a" path version)))
      (let ((bucket (get-u32)) (count (get-u32)) (cap (get-u32))
            (record (get-u32)) (pad-id (get-u32)))
        (get-u32)                                    ; reserved
        (unless (= record (+ 4 (* 2 (* 4 bucket))))
          (die "~a: record size ~a does not match bucket ~a" path record bucket))
        (let loop ((i 0) (acc '()))
          (if (= i count)
              (values bucket cap pad-id (reverse acc))
              (let ((row (get-u32))
                    (ids (map (lambda (_) (get-u32)) (iota bucket)))
                    (labels (map (lambda (_) (get-s32)) (iota bucket))))
                (loop (+ i 1) (cons (list row ids labels) acc)))))))))

(define (write-manifest path entries)
  "Write the manifest ENTRIES to PATH as one line per shard.

Each entry is (SPLIT BUCKET COUNT CAP FILE) and becomes a space-separated
line that read-manifest parses back.
Args:
  path: the manifest file.
  entries: the shard entries.
Returns: unspecified.
PyTorch: none"
  (ensure-dir! (parent-dir path))
  (call-with-output-file path
    (lambda (port)
      (for-each
       (lambda (e)
         (format port "~a ~a ~a ~a ~a~%"
                 (car e) (cadr e) (caddr e) (cadddr e) (list-ref e 4)))
       entries))))

(define (read-manifest path)
  "Read PATH into entries (SPLIT BUCKET COUNT CAP FILE); SPLIT is a symbol.
PyTorch: none"
  (map (lambda (line)
         (let ((parts (string-split line #\space)))
           (unless (= (length parts) 5)
             (die "~a: malformed manifest line: ~a" path line))
           (list (string->symbol (car parts))
                 (string->number (cadr parts))
                 (string->number (caddr parts))
                 (string->number (cadddr parts))
                 (list-ref parts 4))))
       (filter (lambda (l) (not (string-null? l)))
               (read-file-lines path))))

(define (message-role m)
  "Return the role of message M, or #f when it has none.

Args:
  m: a parsed ChatML message alist.
Returns: the role string, normally system, user or assistant.
PyTorch: none"
  (assoc-ref m "role"))
(define (message-content m)
  "Return the content of message M, or #f when it has none.

Args:
  m: a parsed ChatML message alist.
Returns: the content string.
PyTorch: none"
  (assoc-ref m "content"))

(define (chatml-segments messages)
  "Render MESSAGES as the ChatML tokenizer segment list.

Each message becomes five segments: the <|im_start|> marker and the role
header are special plus text, the content is text, and the <|im_end|> marker
and trailing newline are special plus text.  Markers are separate segments so
a marker spelled inside a message stays text and cannot forge a turn.
Args:
  messages: a parsed message alist list.
Returns: a list of (KIND . TEXT) pairs, KIND being 'special or 'text.
PyTorch: none"
  (append-map
   (lambda (m)
     (let ((role (message-role m)) (content (message-content m)))
       (unless (and (string? role) (string? content))
         (error "chatml-segments: every message needs string role and content"))
       (list (cons 'special "<|im_start|>")
             (cons 'text (string-append role "\n"))
             (cons 'text content)
             (cons 'special "<|im_end|>")
             (cons 'text "\n"))))
   messages))
