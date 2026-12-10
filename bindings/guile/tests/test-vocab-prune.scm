;;; SonicBoom — vocabulary pruning closure tests
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Exercises the pure half of `boom prune': the GPT-2 byte alphabet, the merge
;;; closure, the multiple-of-256 fill and the per-token retokenization check,
;;; on a small synthetic byte-level BPE vocabulary.

(use-modules (srfi srfi-1)
             (srfi srfi-13)
             (srfi srfi-64)
             (ice-9 format)
             (sonicboom cli prune))

(test-begin "sonicboom-vocab-prune")

;; --- numbers -----------------------------------------------------------------

(test-equal "round-up-256"
  '(256 256 512 768)
  (map round-up-256 '(1 256 257 513)))

;; --- the byte alphabet -------------------------------------------------------

(test-equal "gpt2-byte-tokens covers every byte with a one-character string"
  256
  (let ((chars (gpt2-byte-tokens)))
    (length (filter (lambda (s) (= (string-length s) 1))
                    (vector->list chars)))))

(test-equal "gpt2-byte-tokens maps the printable bytes to themselves"
  (list #\a #\~ (integer->char 161))
  (let ((chars (gpt2-byte-tokens)))
    (list (string-ref (vector-ref chars 97) 0)
          (string-ref (vector-ref chars 126) 0)
          (string-ref (vector-ref chars 161) 0))))

(test-equal "gpt2-byte-tokens moves the whitespace bytes past U+0100"
  (list 288 256)
  (let ((chars (gpt2-byte-tokens)))
    (list (char->integer (string-ref (vector-ref chars 32) 0))
          (char->integer (string-ref (vector-ref chars 0) 0)))))

;; --- per-token retokenization ------------------------------------------------

(test-assert "bpe-token-stable? accepts a token its merges build"
  (call-with-values (lambda () (merge-rank-table '("a b" "ab c")))
    (lambda (rank produces)
      (and produces
           (bpe-token-stable? "abc" rank)))))

(test-assert "bpe-token-stable? rejects a token whose merge is missing"
  (call-with-values (lambda () (merge-rank-table '("a b")))
    (lambda (rank produces)
      (and produces
           (not (bpe-token-stable? "abc" rank))))))

(test-assert "bpe-token-stable? rejects a token with no merges at all"
  (call-with-values (lambda () (merge-rank-table '()))
    (lambda (rank _produces)
      (not (bpe-token-stable? "ab" rank)))))

;; --- the closure and the fill ------------------------------------------------

(define base (gpt2-byte-tokens))

(define (synthetic-vocabulary)
  ;; The 256 byte tokens, then "ab" and "abc" built by two merges, one
  ;; special, and enough filler tokens to exercise the fill.
  (let* ((tokens (append (vector->list base)
                         '("ab" "abc" "<s>")
                         (map (lambda (i) (format #f "f~a" i)) (iota 300))))
         (types (append (make-list 256 1) '(1 1 3) (make-list 300 1))))
    (list (list->vector tokens) (list->vector types))))

(test-group "closure"
  (let* ((v (synthetic-vocabulary))
         (vocab (car v))
         (types (cadr v))
         (merges '("a b" "ab c")))
    (call-with-values
        (lambda ()
          (prune-vocabulary vocab types merges '(257) #:target #f))
      (lambda (new-to-old kept stats)
        (test-equal "new ids are the next multiple of 256"
          512 (vector-length new-to-old))
        (test-equal "the fill takes the lowest original ids in ascending order"
          (iota 512)
          (vector->list new-to-old))
        (test-equal "both merges needed by the corpus token survive"
          merges kept)
        (test-equal "the closure keeps the ancestor, special and corpus tokens"
          '(256 257 258)
          (sort (list (vector-ref new-to-old 256)
                      (vector-ref new-to-old 257)
                      (vector-ref new-to-old 258))
                <))
        (test-equal "the corpus count is the distinct required ids"
          1 (assoc-ref stats 'corpus))))))

(test-group "dropped merge"
  ;; Required "ab" only: the "ab c" merge is not needed and its result token
  ;; sits above the fill window, so it is dropped along with the merge.
  (let* ((tokens (append (vector->list base)
                         '("ab" "<s>")
                         (map (lambda (i) (format #f "f~a" i)) (iota 300))
                         '("abc")))
         (types (append (make-list 256 1) '(1 3) (make-list 300 1) '(1)))
         (vocab (list->vector tokens))
         (merges '("a b" "ab c")))
    (call-with-values
        (lambda ()
          (prune-vocabulary vocab (list->vector types) merges '(256)
                            #:target 256))
      (lambda (new-to-old kept stats)
        (test-equal "only the merge the closure needs is kept"
          '("a b") kept)
        (test-equal "the required token closes over its operands"
          #t
          (let ((ids (vector->list new-to-old)))
            (and (member 256 ids) (member 97 ids)
                 (member 98 ids) #t)))
        (test-equal "the closure wins over a smaller requested size"
          512 (vector-length new-to-old))
        (test-equal "the merge result is not kept as a token"
          #f (memv 558 (vector->list new-to-old)))))))

(test-end "sonicboom-vocab-prune")
