#!/usr/bin/env -S guile -L bindings/guile/scheme
!#
;;; sonicboom-chat: a small interactive chat client for the SonicBoom server.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Talks to an already-running server through its OpenAI-compatible endpoint
;;; (POST /v1/chat/completions). After every reply it prints the reply's seed,
;;; dim, so the same bytes can be asked for again:
;;;
;;;   seed 2871560934 · reproducible
;;;   greedy · reproducible
;;;
;;; Usage:
;;;   guile -L bindings/guile/scheme tools/sonicboom-chat.scm \
;;;       [--url http://127.0.0.1:8000] [--model qwen2.5-7b] \
;;;       [--temperature 0.8] [--seed N] [--max-tokens N] \
;;;       [--system TEXT] [--no-history]
;;;
;;; --greedy is --temperature 0. A fixed --seed is sent with every turn; without
;;; one the server picks a seed per turn and the line reports it. With history
;;; (the default) each turn carries the conversation so far.

(use-modules (ice-9 format)
             (ice-9 rdelim)
             (sonicboom serve chat-client))

(define url "http://127.0.0.1:8000")
(define model "qwen2.5-7b")
(define temperature 0.8)
(define fixed-seed #f)
(define max-tokens 512)
(define system-text #f)
(define history? #t)

(define (usage)
  (format (current-error-port)
          "usage: sonicboom-chat.scm [--url URL] [--model ID] [--temperature T]~%~
           \x20      [--greedy] [--seed N] [--max-tokens N] [--system TEXT]~%~
           \x20      [--no-history]~%")
  (exit 2))

(define (parse-args args)
  (let loop ((rest args))
    (cond
     ((null? rest) #t)
     ((string=? (car rest) "--url")
      (set! url (cadr rest)) (loop (cddr rest)))
     ((string=? (car rest) "--model")
      (set! model (cadr rest)) (loop (cddr rest)))
     ((string=? (car rest) "--temperature")
      (set! temperature (string->number (cadr rest))) (loop (cddr rest)))
     ((string=? (car rest) "--greedy")
      (set! temperature 0.0) (loop (cdr rest)))
     ((string=? (car rest) "--seed")
      (set! fixed-seed (string->number (cadr rest))) (loop (cddr rest)))
     ((string=? (car rest) "--max-tokens")
      (set! max-tokens (string->number (cadr rest))) (loop (cddr rest)))
     ((string=? (car rest) "--system")
      (set! system-text (cadr rest)) (loop (cddr rest)))
     ((string=? (car rest) "--no-history")
      (set! history? #f) (loop (cdr rest)))
     (else (usage)))))

(define (reply! messages)
  (let ((result (serve-chat-turn url
                                 #:model model
                                 #:messages messages
                                 #:temperature temperature
                                 #:seed fixed-seed
                                 #:max-tokens max-tokens
                                 #:stream? #t
                                 #:display-port (current-output-port))))
    (newline)
    (print-seed-line (current-output-port)
                     (assoc-ref result "seed")
                     (assoc-ref result "guarantee"))
    result))

(define (main)
  (parse-args (cdr (command-line)))
  (let ((history (if system-text
                     (list (cons "role" "system") (cons "content" system-text))
                     '())))
    (let loop ()
      (display "you> ") (force-output)
      (let ((line (read-line)))
        (cond
         ((eof-object? line) (newline))
         ((member (string-downcase line) '("quit" "exit" "/quit" "/exit"))
          (newline))
         ((string-null? (string-trim line)) (loop))
         (else
          (let ((turns (append history
                               (list (cons "role" "user")
                                     (cons "content" line)))))
            (catch #t
              (lambda ()
                (let* ((result (reply! turns))
                       (text (assoc-ref result "content")))
                  (when history?
                    (set! history
                          (append turns
                                  (list (cons "role" "assistant")
                                        (cons "content" text)))))))
              (lambda (key . args)
                (format (current-error-port) "sonicboom-chat: ~a ~s~%"
                        key args))))
          (loop)))))))

(main)
