;;; SonicBoom command line — GGUF metadata reader.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; The C ABI exposes the model description as JSON but not the raw GGUF
;;; metadata keys, and the trainer needs the architecture's hyper-parameters
;;; (head counts, RMS epsilon, RoPE base).  This module reads the metadata
;;; block of a GGUF v2/v3 file directly.  Arrays larger than a small bound
;;; (the tokenizer tables) are skipped, not materialised.

(define-module (sonicboom cli gguf)
  #:use-module (srfi srfi-1)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 binary-ports)
  #:use-module (ice-9 iconv)
  #:use-module (ice-9 optargs)
  #:use-module (sonicboom cli common)
  #:export (read-gguf-metadata gguf-ref gguf-arch))

;; GGUF value type tags.
(define %uint8 0) (define %int8 1) (define %uint16 2) (define %int16 3)
(define %uint32 4) (define %int32 5) (define %float32 6) (define %bool 7)
(define %string 8) (define %array 9) (define %uint64 10) (define %int64 11)
(define %float64 12)

(define %array-decode-limit 4096)

(define (read-bytes port n)
  (let ((bv (get-bytevector-n port n)))
    (unless (and (bytevector? bv) (= (bytevector-length bv) n))
      (die "truncated GGUF metadata"))
    bv))

(define (read-u8 port) (bytevector-u8-ref (read-bytes port 1) 0))
(define (read-u16 port) (bytevector-u16-ref (read-bytes port 2) 0 (endianness little)))
(define (read-u32 port) (bytevector-u32-ref (read-bytes port 4) 0 (endianness little)))
(define (read-u64 port) (bytevector-u64-ref (read-bytes port 8) 0 (endianness little)))
(define (read-i8 port) (bytevector-s8-ref (read-bytes port 1) 0))
(define (read-i16 port) (bytevector-s16-ref (read-bytes port 2) 0 (endianness little)))
(define (read-i32 port) (bytevector-s32-ref (read-bytes port 4) 0 (endianness little)))
(define (read-i64 port) (bytevector-s64-ref (read-bytes port 8) 0 (endianness little)))
(define (read-f32 port)
  (bytevector-ieee-single-ref (read-bytes port 4) 0 (endianness little)))
(define (read-f64 port)
  (bytevector-ieee-double-ref (read-bytes port 8) 0 (endianness little)))

(define (read-string port)
  (let* ((n (read-u64 port))
         (bv (read-bytes port n)))
    (utf8->string bv)))

(define (fixed-size type)
  (case type
    ((0 1 7) 1)
    ((2 3) 2)
    ((4 5 6) 4)
    ((10 11 12) 8)
    (else #f)))

(define (skip-value port type)
  (let ((n (fixed-size type)))
    (if n
        (seek port n SEEK_CUR)
        (case type
          ((8) (seek port (read-u64 port) SEEK_CUR))
          ((9) (let ((elem (read-u32 port)) (count (read-u64 port)))
                 (let loop ((i 0))
                   (when (< i count)
                     (skip-value port elem)
                     (loop (+ i 1))))))
          (else (die "unknown GGUF metadata value type ~a" type))))))

;; MATERIALIZED bounds an array expansion; larger arrays are walked and
;; skipped.  The tokenizer tables are the only large arrays, and a caller that
;; needs them (prune, tokenizer rewriting) passes a limit above their size.
(define (read-value port type materialized)
  (case type
    ((0) (read-u8 port))
    ((1) (read-i8 port))
    ((2) (read-u16 port))
    ((3) (read-i16 port))
    ((4) (read-u32 port))
    ((5) (read-i32 port))
    ((6) (read-f32 port))
    ((7) (not (zero? (read-u8 port))))
    ((8) (read-string port))
    ((10) (read-u64 port))
    ((11) (read-i64 port))
    ((12) (read-f64 port))
    ((9)
     (let ((elem (read-u32 port)) (count (read-u64 port)))
       (if (<= count materialized)
           (let loop ((i 0) (acc '()))
             (if (= i count)
                 (reverse acc)
                 (loop (+ i 1) (cons (read-value port elem materialized) acc))))
           (begin
             (let loop ((i 0))
               (when (< i count)
                 (skip-value port elem)
                 (loop (+ i 1))))
             '()))))
    (else (die "unknown GGUF metadata value type ~a" type))))

(define* (read-gguf-metadata path #:key (array-limit %array-decode-limit))
  "Read PATH's GGUF metadata block and return it as an alist of string keys.

ARRAY-LIMIT bounds which arrays are materialized: an array longer than it is
skipped and yields the empty list.  The default keeps the tokenizer tables out
of memory; pass a larger limit to read them.
PyTorch: none"
  (call-with-input-file path
    (lambda (port)
      (let ((magic (read-bytes port 4)))
        (unless (string=? "GGUF" (utf8->string magic))
          (die "~a is not a GGUF file" path)))
      (let ((version (read-u32 port)))
        (unless (or (= version 2) (= version 3))
          (die "~a: unsupported GGUF version ~a" path version)))
      (read-u64 port)                     ; tensor count, not needed here
      (let ((count (read-u64 port)))
        (let loop ((i 0) (acc '()))
          (if (= i count)
              (reverse acc)
              (let* ((key (read-string port))
                     (type (read-u32 port))
                     (value (read-value port type array-limit)))
                (loop (+ i 1) (cons (cons key value) acc)))))))))

(define (gguf-ref metadata key default)
  "Return the value of KEY in the GGUF METADATA alist, or DEFAULT.

Args:
  metadata: the alist returned by read-gguf-metadata.
  key: the dotted metadata key, such as general.architecture.
  default: the value returned when the key is absent.
Returns: the stored value or DEFAULT.
PyTorch: none"
  (let ((p (assoc key metadata)))
    (if p (cdr p) default)))

(define (gguf-arch metadata)
  "Return the general.architecture value of the GGUF METADATA.

An absent architecture exits with an error, since it names the model family.
Args:
  metadata: the alist returned by read-gguf-metadata.
Returns: the architecture string, such as qwen2.
PyTorch: none"
  (or (gguf-ref metadata "general.architecture" #f)
      (die "GGUF metadata has no general.architecture")))
