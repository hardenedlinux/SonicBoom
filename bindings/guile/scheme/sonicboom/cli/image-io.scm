;;; SonicBoom command line — shared input image readers
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; PNG and PPM/PGM readers shared by `boom image' (I2I/inpainting input and
;;; mask) and `boom video' (I2V input). The PNG reader accepts the stored-
;;; deflate 8-bit RGB/gray files written by boom_image_write_png; PPM accepts
;;; binary P6 (RGB) and P5 (gray). A gray input is expanded to RGB.

(define-module (sonicboom cli image-io)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (rnrs bytevectors)
  #:use-module (ice-9 binary-ports)
  #:use-module (sonicboom cli common)
  #:export (read-image-file read-ppm read-png))

(define (u16le bv off)
  (+ (bytevector-u8-ref bv off)
     (* 256 (bytevector-u8-ref bv (+ off 1)))))

(define (u32be bv off)
  (+ (* (bytevector-u8-ref bv off) 16777216)
     (* (bytevector-u8-ref bv (+ off 1)) 65536)
     (* (bytevector-u8-ref bv (+ off 2)) 256)
     (bytevector-u8-ref bv (+ off 3))))

;; A fresh bytevector with the bytes [start, end) of BV.  (rnrs bytevectors)
;; has no three-argument bytevector-copy in Guile 3.
(define (slice-bv bv start end)
  (let* ((n (- end start))
         (out (make-bytevector n 0)))
    (bytevector-copy! bv start out 0 n)
    out))

;; Concatenate a list of bytevectors in order.
(define (concat-bvs bvs)
  (let* ((total (apply + (map bytevector-length bvs)))
         (out (make-bytevector total 0)))
    (let loop ((rest bvs) (off 0))
      (if (null? rest)
          out
          (let ((b (car rest)))
            (bytevector-copy! b 0 out off (bytevector-length b))
            (loop (cdr rest) (+ off (bytevector-length b))))))))

(define (skip-ws-and-comments bv i len)
  (let loop ((i i))
    (cond
     ((>= i len) i)
     ((memv (bytevector-u8-ref bv i) '(9 10 11 12 13 32)) (loop (+ i 1)))
     ((= (bytevector-u8-ref bv i) 35)  ; '#': comment to newline
      (let cl ((j (+ i 1)))
        (if (or (>= j len) (= (bytevector-u8-ref bv j) 10))
            (loop (min (+ j 1) len))
            (cl (+ j 1)))))
     (else i))))

(define (ppm-token bv i len)
  (let ((start (skip-ws-and-comments bv i len)))
    (let loop ((j start))
      (if (or (>= j len)
              (memv (bytevector-u8-ref bv j) '(9 10 11 12 13 32)))
          (values (utf8->string (slice-bv bv start j)) j)
          (loop (+ j 1))))))

;; Binary PPM (P6 RGB) or PGM (P5 gray), 8-bit. A gray input is expanded to
;; RGB. Returns (width height rgb-bytevector).
(define (read-ppm path bv)
  "Decode a binary 8-bit PPM (P6) or PGM (P5) image.

Args:
  path: the path shown in error messages.
  bv: the file contents as a bytevector.
Returns: (width height rgb-bytevector), gray expanded to RGB.
PyTorch: none"

  (let ((len (bytevector-length bv)))
    (call-with-values (lambda () (ppm-token bv 0 len))
      (lambda (magic i)
        (unless (or (string=? magic "P6") (string=? magic "P5"))
          (die "~a: unsupported PPM/PGM format ~a (expected P6 or P5)"
               path magic))
        (call-with-values (lambda () (ppm-token bv i len))
          (lambda (ws i2)
            (call-with-values (lambda () (ppm-token bv i2 len))
              (lambda (hs i3)
                (call-with-values (lambda () (ppm-token bv i3 len))
                  (lambda (ms i4)
                    (let ((w (string->number ws))
                          (h (string->number hs))
                          (m (string->number ms))
                          (gray? (string=? magic "P5")))
                      (unless (and w h m (> w 0) (> h 0) (= m 255))
                        (die "~a: bad PPM/PGM header" path))
                      (when (>= i4 len)
                        (die "~a: truncated PPM/PGM pixel data" path))
                      (when (memv (bytevector-u8-ref bv i4)
                                  '(9 10 11 12 13 32))
                        (set! i4 (+ i4 1)))
                      (let* ((channels (if gray? 1 3))
                             (need (* w h channels))
                             (rgb (make-bytevector (* w h 3) 0)))
                        (unless (<= (+ i4 need) len)
                          (die "~a: truncated PPM/PGM pixel data" path))
                        (if gray?
                            (let loop ((p 0))
                              (when (< p (* w h))
                                (let ((v (bytevector-u8-ref bv (+ i4 p))))
                                  (bytevector-u8-set! rgb (* p 3) v)
                                  (bytevector-u8-set! rgb (+ (* p 3) 1) v)
                                  (bytevector-u8-set! rgb (+ (* p 3) 2) v))
                                (loop (+ p 1))))
                            (bytevector-copy! bv i4 rgb 0 need))
                        (list w h rgb)))))))))))))

;; A stored-deflate 8-bit RGB or grayscale PNG, the format
;; boom_image_write_png writes (filter type 0, uncompressed deflate blocks).
;; A grayscale image is expanded to RGB. Returns (width height rgb-bytevector).
(define (read-png path bv)
  "Decode a stored-deflate 8-bit RGB or grayscale PNG image.

Args:
  path: the path shown in error messages.
  bv: the file contents as a bytevector.
Returns: (width height rgb-bytevector), gray expanded to RGB.
PyTorch: none"

  (let ((len (bytevector-length bv)))
    (unless (and (>= len 8)
                 (= (bytevector-u8-ref bv 0) 137)
                 (= (bytevector-u8-ref bv 1) 80)
                 (= (bytevector-u8-ref bv 2) 78)
                 (= (bytevector-u8-ref bv 3) 71))
      (die "~a: not a PNG file" path))
    (let ((w #f) (h #f) (channels #f) (idats '()) (off 8))
      (let loop ()
        (when (< off len)
          (let* ((clen (u32be bv off))
                 (type (utf8->string
                        (slice-bv bv (+ off 4) (+ off 8))))
                 (data (+ off 8)))
            (when (> (+ data clen 4) len)
              (die "~a: truncated PNG chunk ~a" path type))
            (cond
             ((string=? type "IHDR")
              (when (< clen 13) (die "~a: short IHDR" path))
              (set! w (u32be bv data))
              (set! h (u32be bv (+ data 4)))
              (let ((ct (bytevector-u8-ref bv (+ data 9))))
                (cond ((= ct 2) (set! channels 3))
                      ((= ct 0) (set! channels 1))
                      (else
                       (die "~a: unsupported PNG colour type ~a (need RGB or \
grayscale)" path ct))))
              (unless (and (= (bytevector-u8-ref bv (+ data 8)) 8)
                           (= (bytevector-u8-ref bv (+ data 10)) 0)
                           (= (bytevector-u8-ref bv (+ data 11)) 0)
                           (= (bytevector-u8-ref bv (+ data 12)) 0))
                (die "~a: unsupported PNG (need 8-bit RGB/gray, non-interlaced, \
filter method 0)" path)))
             ((string=? type "IDAT")
              (set! idats
                    (cons (slice-bv bv data (+ data clen)) idats)))
             ((string=? type "IEND") (set! off len)))
            (unless (>= off len)
              (set! off (+ data clen 4))
              (loop)))))
      (unless (and w h (> w 0) (> h 0) channels (pair? idats))
        (die "~a: PNG has no IHDR/IDAT" path))
      (let* ((z (concat-bvs (reverse idats)))
             (zlen (bytevector-length z)))
        (when (< zlen 6)
          (die "~a: truncated PNG image data" path))
        (let ((cmf (bytevector-u8-ref z 0))
              (flg (bytevector-u8-ref z 1)))
          (unless (and (= (logand cmf 15) 8)
                       (zero? (modulo (+ (* cmf 256) flg) 31))
                       (zero? (logand flg 32)))
            (die "~a: unsupported PNG zlib header" path)))
        (let* ((row-bytes (* w channels))
               (expected (* h (+ 1 row-bytes)))
               (raw (make-bytevector expected 0))
               (rawpos 0)
               (off 2))
          (let block-loop ()
            (when (> (+ off 5) zlen)
              (die "~a: truncated PNG deflate block" path))
            (let* ((head (bytevector-u8-ref z off))
                   (btype (logand (ash head -1) 3)))
              (unless (= btype 0)
                (die "~a: compressed PNG is not supported (only the \
stored-deflate PNG written by `boom image')" path))
              (let ((blen (u16le z (+ off 1)))
                    (nlen (u16le z (+ off 3))))
                (unless (= (logand blen 65535)
                           (logand (logxor nlen 65535) 65535))
                  (die "~a: bad PNG deflate block length" path))
                (when (> (+ off 5 blen) zlen)
                  (die "~a: truncated PNG deflate data" path))
                (when (> (+ rawpos blen) expected)
                  (die "~a: PNG raw data is larger than the image" path))
                (bytevector-copy! z (+ off 5) raw rawpos blen)
                (set! rawpos (+ rawpos blen))
                (set! off (+ off 5 blen))
                (unless (odd? head) (block-loop)))))
          (unless (= rawpos expected)
            (die "~a: PNG raw size mismatch" path))
          (let ((rgb (make-bytevector (* w h 3) 0)))
            (let row-loop ((y 0))
              (when (< y h)
                (let* ((base (* y (+ 1 row-bytes)))
                       (f (bytevector-u8-ref raw base)))
                  (unless (zero? f)
                    (die "~a: unsupported PNG row filter ~a" path f))
                  (if (= channels 3)
                      (bytevector-copy! raw (+ base 1) rgb (* y row-bytes)
                                        row-bytes)
                      (let pix-loop ((x 0))
                        (when (< x w)
                          (let ((v (bytevector-u8-ref raw (+ base 1 x)))
                                (dst (* (+ (* y w) x) 3)))
                            (bytevector-u8-set! rgb dst v)
                            (bytevector-u8-set! rgb (+ dst 1) v)
                            (bytevector-u8-set! rgb (+ dst 2) v))
                          (pix-loop (+ x 1))))))
                (row-loop (+ y 1))))
            (list w h rgb)))))))

(define (read-image-file path)
  "Read an input image file as RGB pixels.

Args:
  path: a .png, .ppm (P6) or .pgm (P5) file.
Returns: (width height rgb-bytevector).
PyTorch: none"

  (unless (file-exists? path)
    (die "input image does not exist: ~a" path))
  (let ((bv (call-with-input-file path get-bytevector-all))
        (lower (string-downcase path)))
    (cond
     ((ends-with? lower ".ppm") (read-ppm path bv))
     ((ends-with? lower ".pgm") (read-ppm path bv))
     ((ends-with? lower ".png") (read-png path bv))
     (else (die "input image supports .png, .ppm (P6) and .pgm (P5): ~a"
                path)))))
