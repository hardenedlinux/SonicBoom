;;; SonicBoom command line — `boom tune'.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; A thin forwarder to `sb-tune', the planner/autotune utility that ships
;;; beside `boom'.  Every argument is passed through unchanged.

(define-module (sonicboom cli tune)
  #:use-module (srfi srfi-1)
  #:use-module (ice-9 format)
  #:use-module (sonicboom cli common)
  #:export (run help))

(define (help)
  "Print the tune usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom tune ARG...

Run `sb-tune' (found on PATH, normally beside `boom') with the given arguments
unchanged.  `sb-tune --help' lists the autotune options.

  boom tune --plan --model FILE [--n-ctx N] [--free-mib M]
Print the runtime's memory-budget plan for FILE on a device with M MiB free
(the live device when --free-mib is absent): one [mem-plan] line per tier.
")
  (newline))

(define (run argv)
  "Run the tune subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "tune")
  (when (and (pair? argv) (null? (cdr argv))
             (member (car argv) '("-h" "--help")))
    (help)
    (exit 0))
  (catch 'system-error
    (lambda ()
      ;; `boom tune --plan ...' is the memorable spelling of `sb-tune plan ...'.
      (if (and (pair? argv) (string=? (car argv) "--plan"))
          (apply execlp "sb-tune" "sb-tune" "plan" (cdr argv))
          (apply execlp "sb-tune" "sb-tune" argv)))
    (lambda (key . args)
      (die "cannot run sb-tune (is it installed beside boom?): ~a"
           (if (pair? args) (car args) key)))))
