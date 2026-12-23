;;; SonicBoom — Guile binding: classification label specification
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Generic parser and writer for `labels.scm', the S-expression file that
;;; declares the classifier name, schema, build, max-tokens and every
;;; classification head with its label list and temperature:
;;;
;;;   (labels
;;;     (name my-classifier)
;;;     (schema 1)
;;;     (build "2027.01")
;;;     (max-tokens 512)
;;;     (heads
;;;       (head_a (lbl1 lbl2 lbl3) (temperature 1.0))
;;;       (head_b (yes no)         (temperature 1.0))))
;;;
;;; This mirrors the C++ parser/writer in core/src/model/classify.cpp; the
;;; format is head-agnostic and knows nothing about any application.

(define-module (sonicboom labels)
  #:use-module (ice-9 format)
  #:use-module (ice-9 rdelim)
  #:use-module (srfi srfi-1)
  #:export (head-spec? make-head-spec head-spec-name head-spec-labels
            head-spec-temperature
            labels-spec? make-labels-spec labels-spec-name labels-spec-schema
            labels-spec-build labels-spec-max-tokens labels-spec-heads
            parse-labels-string read-labels-file write-labels-string
            write-labels-file! symbol->label-string))

;; A classification head: name, ordered label names and calibration temperature.
;; PyTorch: none
(define-record-type <head-spec>
  (make-head-spec name labels temperature)
  head-spec?
  (name head-spec-name)
  (labels head-spec-labels)
  (temperature head-spec-temperature))

;; A parsed labels.scm document with name, schema, build, token limit and heads.
;; PyTorch: none
(define-record-type <labels-spec>
  (make-labels-spec name schema build max-tokens heads)
  labels-spec?
  (name labels-spec-name)
  (schema labels-spec-schema)
  (build labels-spec-build)
  (max-tokens labels-spec-max-tokens)
  (heads labels-spec-heads))

(define (symbol->label-string x)
  "Render a label or head name as a string.

Symbols and strings are both accepted, matching the permissive S-expression
reader. Numbers are converted with number->string.
Args:
  x: a symbol, string or number.
Returns: a string.
PyTorch: none"
  (cond ((string? x) x)
        ((symbol? x) (symbol->string x))
        ((number? x) (number->string x))
        (else (error "labels: expected a symbol or string" x))))

(define (fail msg . args)
  (apply error (string-append "labels: " (apply format #f msg args)) '()))

;; Render a string as a double-quoted Scheme string literal.
(define (quote-scheme-string s)
  (let ((out (open-output-string)))
    (display #\" out)
    (string-for-each
     (lambda (c)
       (case c
         ((#\") (display "\\\"" out))
         ((#\\) (display "\\\\" out))
         ((#\newline) (display "\\n" out))
         ((#\tab) (display "\\t" out))
         ((#\return) (display "\\r" out))
         (else (display c out))))
     s)
    (display #\" out)
    (get-output-string out)))

(define (find-field form key)
  (let ((entry (find (lambda (f)
                       (and (pair? f) (eq? (car f) key)))
                     (cdr form))))
    entry))

(define (parse-head form)
  (unless (and (pair? form) (symbol? (car form)))
    (fail "head must be a list starting with a symbol"))
  ;; The head is (name (labels...) (temperature T)); find the first list
  ;; after the name that is not a (temperature ...) option.
  (let loop ((rest (cdr form)) (lbls #f) (temp 1.0))
    (cond
     ((null? rest)
      (unless lbls (fail "head ~a has no label list" (car form)))
      (make-head-spec (symbol->label-string (car form))
                      (map symbol->label-string lbls)
                      temp))
     ((and (pair? (car rest)) (eq? (caar rest) 'temperature))
      (loop (cdr rest) lbls
            (let ((v (cadr (car rest))))
              (unless (and (number? v) (> v 0))
                (fail "head ~a temperature must be a positive number"
                      (car form)))
              (exact->inexact v))))
     ((list? (car rest))
      (when lbls (fail "head ~a has multiple label lists" (car form)))
      (loop (cdr rest) (car rest) temp))
     (else (fail "head ~a: unexpected field ~a" (car form) (car rest))))))

(define (parse-labels-string text)
  "Parse a labels.scm S-expression from TEXT.

Args:
  text: the labels.scm document text.
Returns: a labels-spec record.
PyTorch: none"
  (let* ((port (open-input-string text))
         (form (catch #t
                 (lambda () (read port))
                 (lambda args (fail "syntax error: ~a" args)))))
    (unless (and (pair? form) (eq? (car form) 'labels))
      (fail "document must start with (labels ...)"))
    (let* ((name (find-field form 'name))
           (schema (find-field form 'schema))
           (build (find-field form 'build))
           (max-tokens (find-field form 'max-tokens))
           (heads-form (find-field form 'heads)))
      (unless (and name (pair? (cdr name)))
        (fail "missing (name ...)"))
      (unless (and schema (integer? (cadr schema)) (> (cadr schema) 0))
        (fail "missing or invalid (schema N)"))
      (unless (and build (string? (cadr build)))
        (fail "missing or invalid (build \"...\")"))
      (unless (and max-tokens (integer? (cadr max-tokens))
                   (> (cadr max-tokens) 0))
        (fail "missing or invalid (max-tokens N)"))
      (unless (and heads-form (list? (cdr heads-form)))
        (fail "missing (heads ...)"))
      (let ((heads (map parse-head (cdr heads-form))))
        (when (null? heads) (fail "at least one head is required"))
        (let ((seen '()))
          (for-each (lambda (h)
                      (when (member (head-spec-name h) seen)
                        (fail "duplicate head ~a" (head-spec-name h)))
                      (when (null? (head-spec-labels h))
                        (fail "head ~a has no labels" (head-spec-name h)))
                      (set! seen (cons (head-spec-name h) seen)))
                    heads))
        (make-labels-spec (symbol->label-string (cadr name))
                          (cadr schema)
                          (cadr build)
                          (cadr max-tokens)
                          heads)))))

(define (read-labels-file path)
  "Read and parse a labels.scm file at PATH.

Args:
  path: path to labels.scm.
Returns: a labels-spec record.
PyTorch: none"
  (parse-labels-string
   (call-with-input-file path
     (lambda (port)
       (let loop ((acc '()))
         (let ((c (read-char port)))
           (if (eof-object? c)
               (list->string (reverse acc))
               (loop (cons c acc)))))))))

(define (write-labels-string spec)
  "Format a labels-spec as labels.scm text.

Args:
  spec: a labels-spec record.
Returns: the formatted text.
PyTorch: none"
  (let ((out (open-output-string)))
    (format out "(labels\n")
    (format out "  (name ~a)\n" (labels-spec-name spec))
    (format out "  (schema ~a)\n" (labels-spec-schema spec))
    (format out "  (build ~a)\n" (quote-scheme-string (labels-spec-build spec)))
    (format out "  (max-tokens ~a)\n" (labels-spec-max-tokens spec))
    (format out "  (heads\n")
    (let loop ((heads (labels-spec-heads spec)) (first #t))
      (unless (null? heads)
        (unless first (newline out))
        (let ((h (car heads)))
          (format out "    (~a (~{~a~^ ~}) (temperature ~a))"
                  (head-spec-name h)
                  (head-spec-labels h)
                  (head-spec-temperature h)))
        (loop (cdr heads) #f)))
    (format out "))\n")
    (get-output-string out)))

(define (write-labels-file! path spec)
  "Write SPEC to PATH as labels.scm.

Args:
  path: destination path.
  spec: a labels-spec record.
Returns: unspecified.
PyTorch: none"
  (call-with-output-file path
    (lambda (port) (display (write-labels-string spec) port))))
