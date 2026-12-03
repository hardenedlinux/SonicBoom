;; SPDX-License-Identifier: GPL-3.0-or-later
;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;
;; This program is free software: you can redistribute it and/or modify
;; it under the terms of the GNU General Public License as published by
;; the Free Software Foundation, either version 3 of the License, or
;; (at your option) any later version.
;;
;; This program is distributed in the hope that it will be useful,
;; but WITHOUT ANY WARRANTY; without even the implied warranty of
;; MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
;; GNU General Public License for more details.
;;
;; You should have received a copy of the GNU General Public License
;; along with this program.  If not, see <https://www.gnu.org/licenses/>.

;; codeedit-chat: the code-edit turns in-process, chat-templated.
;;
;; Ten frozen edit requests (tools/bench/codeedit: NN.instruction, NN.file
;; and manifest.tsv), one user message per turn, rendered through the model's
;; own chat template exactly as the shipped server renders it: the Guile
;; binding's real backend (libsonicboom through the C ABI, no HTTP). This is
;; the same request shape llama.cpp's chat path serves, so the two engines'
;; numbers are comparable.
;;
;; One session for the ten turns of a rep, as the server keeps one; each turn
;; prefills its prompt and decodes greedily (temperature 0, seed 1234) for
;; the file's own token count. The rate is decode-only, the same definition
;; llama-server reports as predicted_ms: the time from the end of prefill to
;; the last token, summed over the turns, against the tokens generated.
;;
;; Output, one line per turn per rep, then one line per rep:
;;   turn=NN rep=R prompt_tokens=P gen_tokens=G decode_ms=T hash=H
;;   rep=R tok_s=<sum G / sum T over the ten turns * 1000>
;; The hash is the same cumulative FNV-1a over token ids codeedit_bench
;; prints, so a spec-auto rep can be compared with the spec-off rep turn by
;; turn. Each turn's text goes to OUT/repR/turnNN.txt.
;;
;; Usage:
;;   guile tools/bench/codeedit-chat.scm --model GGUF --data DIR --ctx N
;;        --reps N --out DIR
;; Speculation follows SONICBOOM_SPEC (off|on|auto|reckless), as in
;; codeedit_bench.

(use-modules (ice-9 binary-ports)
             (ice-9 format)
             (ice-9 rdelim)
             ((rnrs bytevectors) #:select (utf8->string))
             (srfi srfi-1)
             (sonicboom serve backend)
             (sonicboom serve real-backend))

(define model-path #f)
(define data-dir #f)
(define ctx-size #f)
(define reps 1)
(define out-dir #f)

(define (die fmt . args)
  (apply format (current-error-port) fmt args)
  (newline (current-error-port))
  (exit 1))

(define (slurp path)
  (call-with-input-file path
    (lambda (p) (utf8->string (get-bytevector-all p)))))

(define (now)
  (/ (get-internal-real-time) 1.0 internal-time-units-per-second))

(define (parse-args rest)
  (let loop ((rest rest))
    (cond
     ((null? rest) #t)
     ((string=? (car rest) "--model")
      (set! model-path (cadr rest)) (loop (cddr rest)))
     ((string=? (car rest) "--data")
      (set! data-dir (cadr rest)) (loop (cddr rest)))
     ((string=? (car rest) "--ctx")
      (set! ctx-size (string->number (cadr rest))) (loop (cddr rest)))
     ((string=? (car rest) "--reps")
      (set! reps (string->number (cadr rest))) (loop (cddr rest)))
     ((string=? (car rest) "--out")
      (set! out-dir (cadr rest)) (loop (cddr rest)))
     (else (die "codeedit-chat: unknown option ~a" (car rest))))))

;; manifest.tsv: index, source path, sha256, add_special.
(define (read-turns)
  (let ((rows '()))
    (call-with-input-file (string-append data-dir "/manifest.tsv")
      (lambda (p)
        (let loop ()
          (let ((line (read-line p)))
            (unless (eof-object? line)
              (unless (string-null? (string-trim-both line))
                (let ((fields (string-split line #\tab)))
                  (unless (or (null? fields) (string-null? (list-ref fields 0)))
                    (set! rows
                          (cons (list-ref fields 0) rows)))
                  (loop))))))))
    (reverse rows)))

(define hash-init 1469598103934665603)
(define hash-mul 1099511628211)
(define hash-mod (expt 2 64))
(define (hash-token h token)
  (modulo (* hash-mul (logxor h token)) hash-mod))

(define (mkdir-p path)
  (catch #t (lambda () (mkdir path #o777)) (lambda _ #t)))

(parse-args (cdr (command-line)))
(unless (and model-path data-dir ctx-size out-dir)
  (die "usage: codeedit-chat --model GGUF --data DIR --ctx N --reps N --out DIR"))

(define backend (make-real-backend))
(define model (load-model backend `((path . ,model-path)
                                    (context-length . ,ctx-size)
                                    (id . "codeedit-chat"))))

(define indexes (read-turns))
(define turns
  (map (lambda (index)
         (let ((content (string-append
                         (slurp (format #f "~a/~a.instruction" data-dir index))
                         (slurp (format #f "~a/~a.file" data-dir index)))))
           (list index content)))
       indexes))

;; The generation length is the file's own token count, tokenized alone. The
;; binding's tokenize always prepends one special token, so the count without
;; it is one less.
(define (file-tokens index)
  (1- (length (tokenize model
                        (slurp (format #f "~a/~a.file" data-dir index))))))

(define (turn-ids content)
  (tokenize-chat model
                 (render-chat-segments model
                                       `((("role" . "user")
                                          ("content" . ,content)))
                                       #:tools '() #:tool-choice "none")))

(define sampler (make-sampler #:temperature 0 #:top-k 0 #:top-p 1.0
                              #:min-p 0 #:seed 1234))

(define (make-run-session)
  (let ((session (create-session model)))
    (prefill session (turn-ids (cadr (car turns))) #f #f)
    (generate session sampler #f 16 (lambda (tok) #t))
    (free-session session)))

;; Warm the plan/capture/verify caches once, on the first turn, before the
;; timed reps (codeedit_bench's warm turn).
(make-run-session)

(define max-gen
  (apply max (map (lambda (t) (file-tokens (car t))) turns)))

(mkdir-p out-dir)
(for-each
 (lambda (rep)
   (let* ((sub (format #f "~a/rep~a" out-dir rep))
          (session (create-session model))
          (hash hash-init)
          (gen-total 0)
          (ms-total 0.0))
     (mkdir-p sub)
     (for-each
      (lambda (turn)
        (let* ((index (car turn))
               (ids (turn-ids (cadr turn)))
               (gen (file-tokens index))
               (tokens '()))
          (when (> (+ (length ids) gen 1) ctx-size)
            (die "codeedit-chat: turn ~a needs ~a tokens, ctx is ~a"
                 index (+ (length ids) gen 1) ctx-size))
          (prefill session ids #f #f)
          (let* ((t0 (now))
                 (_ (generate session sampler #f gen
                              (lambda (tok) (set! tokens (cons tok tokens)) #t)))
                 (decode-ms (* 1000.0 (- (now) t0)))
                 (tokens (reverse tokens)))
            (unless (= (length tokens) gen)
              (die "codeedit-chat: turn ~a produced ~a of ~a tokens"
                   index (length tokens) gen))
            (for-each (lambda (tok) (set! hash (hash-token hash tok))) tokens)
            (let ((path (format #f "~a/turn~a.txt" sub index)))
              (call-with-output-file path
                (lambda (p)
                  (display (detokenize model tokens) p))))
            (format #t "turn=~a rep=~a prompt_tokens=~a gen_tokens=~a decode_ms=~a hash=~16,'0x~%"
                    index rep (length ids) gen decode-ms hash)
            (set! gen-total (+ gen-total gen))
            (set! ms-total (+ ms-total decode-ms)))))
      turns)
     (format #t "rep=~a tok_s=~a~%" rep
             (if (zero? ms-total) 0.0 (/ (* 1000.0 gen-total) ms-total)))
     (free-session session)))
 (iota reps))
