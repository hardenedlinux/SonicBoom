;;; SonicBoom command line — shared helpers.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Options, small file helpers, and the JSON reader/writer the CLI needs.
;;; The CLI deliberately depends on nothing beyond Guile itself and the
;;; SonicBoom library: a `boom` installed from a package must run in a bare
;;; environment, so the JSON support here is local rather than guile-json.

(define-module (sonicboom cli common)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (ice-9 rdelim)
  #:use-module (ice-9 textual-ports)
  #:export (current-command
            parse-options opt-value opt-string opt-number opt-integer
            require-option die warn
            ensure-dir! parent-dir path-basename path-dirname ends-with?
            read-text-file read-file-lines write-text-file
            json-parse-string json-escape json-number
            seconds format-float))

;;; --- errors -----------------------------------------------------------------

;; The name of the command being run, used in error and warning prefixes.
(define current-command "boom")

(define (die fmt . args)
  "Print FMT and ARGS as `boom: COMMAND: ...` and exit with status 1.
PyTorch: none"
  (format (current-error-port) "boom: ~a: ~a~%"
          current-command (apply format #f fmt args))
  (exit 1))

(define (warn fmt . args)
  "Print a warning prefixed with the command name and return.

The message is formatted with ice-9 format and written to stderr.
Args:
  fmt: the format string.
  args: the format arguments.
Returns: unspecified.
PyTorch: none"
  (format (current-error-port) "boom: ~a: warning: ~a~%"
          current-command (apply format #f fmt args)))

;;; --- options ----------------------------------------------------------------
;;; A spec entry is (NAME ACCEPTS-VALUE? ALIAS...).  NAME is a string without
;;; the leading dashes; aliases are complete option strings such as "-h" or
;;; "--type".  ACCEPTS-VALUE? is #t for an option that always takes a value,
;;; #f for a flag, and `optional' for an option whose value may be omitted
;;; (`--opt', `--opt=value' or `--opt value' when VALUE does not begin with a
;;; dash).  --help and -h are accepted by every command.  The result is an
;;; alist of (NAME . VALUE), VALUE being the argument string or #t for a flag;
;;; positional arguments are returned as the second value.

(define (spec-name e) (car e))
(define (spec-value? e) (cadr e))
(define (spec-aliases e) (cddr e))

(define (find-spec spec token)
  (find (lambda (e)
          (or (string=? token (string-append "--" (spec-name e)))
              (member token (spec-aliases e))))
        spec))

(define (parse-options argv spec)
  "Parse ARGV against SPEC and return the options and the positionals.

SPEC is a list of (NAME ACCEPTS-VALUE? ALIAS...) entries. --help and -h are
accepted by every command and arrive as the option `help'.
Args:
  argv: the command-line arguments, without the program name.
  spec: the option specification.
Returns: two values, an alist of (NAME . VALUE) and the positional arguments.
PyTorch: none"
  (let loop ((args argv) (opts '()) (pos '()) (stop? #f))
    (if (null? args)
        (values (reverse opts) (reverse pos))
        (let ((arg (car args)) (rest (cdr args)))
          (cond
           ((and (not stop?) (string=? arg "--"))
            (loop rest opts pos #t))
           ((and (not stop?) (string=? arg "--help"))
            (loop rest (cons (cons "help" #t) opts) pos #f))
           ((and (not stop?) (string=? arg "-h"))
            (loop rest (cons (cons "help" #t) opts) pos #f))
           ((and (not stop?) (string-prefix? "--" arg))
            (let* ((eq (string-index arg #\=))
                   (name (if eq (substring arg 2 eq) (substring arg 2)))
                   (inline (and eq (substring arg (+ eq 1) (string-length arg))))
                   (entry (find (lambda (e) (string=? name (spec-name e))) spec)))
              (unless entry
                (die "unknown option --~a (try --help)" name))
              (cond
               ((eq? (spec-value? entry) 'optional)
                (let* ((word (and (pair? rest) (car rest)))
                       (separate (and word (> (string-length word) 0)
                                      (not (char=? (string-ref word 0) #\-))))
                       (value (or inline (and separate word))))
                  (loop (if separate (cdr rest) rest)
                        (cons (cons name (or value #t)) opts) pos #f)))
               ((spec-value? entry)
                (let ((value (or inline (and (pair? rest) (car rest)))))
                  (unless value
                    (die "option --~a needs a value" name))
                  (loop (if inline rest (cdr rest))
                        (cons (cons name value) opts) pos #f)))
               (inline
                (die "option --~a takes no value" name))
               (else
                (loop rest (cons (cons name #t) opts) pos #f)))))
           ((and (not stop?)
                 (> (string-length arg) 1)
                 (char=? (string-ref arg 0) #\-))
            (let ((entry (find-spec spec arg)))
              (unless entry
                (die "unknown option ~a (try --help)" arg))
              (if (spec-value? entry)
                  (if (or (null? rest)
                          (and (> (string-length (car rest)) 0)
                               (char=? (string-ref (car rest) 0) #\-)))
                      (die "option ~a needs a value" arg)
                      (loop (cdr rest)
                            (cons (cons (spec-name entry) (car rest)) opts)
                            pos #f))
                  (loop rest (cons (cons (spec-name entry) #t) opts) pos #f))))
           (else
            (loop rest opts (cons arg pos) #f)))))))

(define (opt-value opts name)
  "Return the value stored for NAME in OPTS, or #f when absent.

A flag's value is #t; an option with a value stores its argument string.
Args:
  opts: the option alist returned by parse-options.
  name: the option name without the leading dashes.
Returns: the stored value, or #f.
PyTorch: none"
  (let ((p (assoc name opts)))
    (and p (cdr p))))

(define (opt-string opts name default)
  "Return the string value of NAME, or DEFAULT when absent.

A flag value (#t) is not a string and yields DEFAULT too.
Args:
  opts: the option alist.
  name: the option name without the leading dashes.
  default: the value returned when the option is absent.
Returns: the string value or DEFAULT.
PyTorch: none"
  (let ((v (opt-value opts name)))
    (if (string? v) v default)))

(define (opt-number opts name default)
  "Return the numeric value of NAME, parsing its argument string.

An absent option yields DEFAULT and a malformed value exits with an error.
Args:
  opts: the option alist.
  name: the option name without the leading dashes.
  default: the value returned when the option is absent.
Returns: the number or DEFAULT.
PyTorch: none"
  (let ((v (opt-value opts name)))
    (cond ((not v) default)
          ((number? v) v)
          (else (or (string->number v)
                    (die "option --~a: not a number: ~a" name v))))))

(define (opt-integer opts name default)
  "Return the non-negative integer value of NAME.

An absent option yields DEFAULT unchanged, so a #f default marks an optional
count; any other value must parse as an exact non-negative integer.
Args:
  opts: the option alist.
  name: the option name without the leading dashes.
  default: the value returned when the option is absent.
Returns: the integer, DEFAULT, or #f for an absent optional count.
PyTorch: none"
  (let ((n (opt-number opts name default)))
    (if (eq? n #f)
        #f
        (begin
          (unless (and (integer? n) (exact? n) (>= n 0))
            (die "option --~a: expected a non-negative integer" name))
          n))))

(define (require-option opts name what)
  "Return the value of NAME or exit with a missing-option error.

WHAT names the option in the error message.
Args:
  opts: the option alist.
  name: the required option name.
  what: a short description used in the error.
Returns: the option's string value.
PyTorch: none"
  (or (opt-string opts name #f)
      (die "missing required option --~a~@[ (~a)~]" name what)))

;;; --- files ------------------------------------------------------------------

(define (parent-dir path)
  "Return the textual parent of PATH.

The result is a path string, not a resolved directory; a path without a slash
has parent \".\".
Args:
  path: the path whose parent is wanted.
Returns: the parent directory as a string.
PyTorch: none"
  (let loop ((i (- (string-length path) 1)))
    (cond ((< i 0) ".")
          ((char=? (string-ref path i) #\/) (substring path 0 i))
          (else (loop (- i 1))))))

(define (path-basename path)
  "Return the final component of PATH.

A path with no slash is returned unchanged.
Args:
  path: the path to inspect.
Returns: the last component as a string.
PyTorch: none"
  (let ((slash (string-rindex path #\/)))
    (if slash (substring path (+ slash 1) (string-length path)) path)))

(define (path-dirname path)
  "Return PATH without its final component.

A path with no slash yields \".\" and a leading-slash path yields \"/\".
Args:
  path: the path to inspect.
Returns: the directory part as a string.
PyTorch: none"
  (let ((slash (string-rindex path #\/)))
    (cond ((not slash) ".")
          ((= slash 0) "/")
          (else (substring path 0 slash)))))

(define (ends-with? s suffix)
  "Return #t when S ends with SUFFIX.

The comparison is exact on characters.
Args:
  s: the string to test.
  suffix: the suffix to look for.
Returns: a boolean.
PyTorch: none"
  (let ((n (string-length s)) (m (string-length suffix)))
    (and (>= n m) (string=? (substring s (- n m) n) suffix))))

(define (ensure-dir! d)
  "Create directory D and any missing parents.

An existing directory is left alone; concurrent creation is tolerated.
Args:
  d: the directory path to create.
Returns: unspecified.
PyTorch: none"
  (unless (or (string=? d "") (string=? d ".") (file-exists? d))
    (ensure-dir! (parent-dir d))
    (catch 'system-error
      (lambda () (mkdir d))
      (lambda (key . args)
        (unless (file-exists? d) (apply throw key args))))))

(define (read-text-file path)
  "Return the whole contents of PATH as one string.

The port is read to exhaustion, where get-string-all returns the empty string
rather than an end-of-file object.
Args:
  path: the file to read.
Returns: its contents as a string.
PyTorch: none"
  (call-with-input-file path
    (lambda (port)
      ;; get-string-all returns the rest of the port in one string and the
      ;; empty string (not EOF) once the port is exhausted.
      (let loop ((chunks '()))
        (let ((chunk (get-string-all port)))
          (if (or (eof-object? chunk) (string-null? chunk))
              (apply string-append (reverse chunks))
              (loop (cons chunk chunks))))))))

(define (read-file-lines path)
  "Return the lines of PATH as a list without line terminators.

An empty file yields the empty list.
Args:
  path: the file to read.
Returns: a list of strings.
PyTorch: none"
  (call-with-input-file path
    (lambda (port)
      (let loop ((lines '()))
        (let ((line (read-line port)))
          (if (eof-object? line)
              (reverse lines)
              (loop (cons line lines))))))))

(define (write-text-file path text)
  "Write TEXT to PATH, creating parent directories as needed.

An existing file is overwritten.
Args:
  path: the destination file.
  text: the contents to write.
Returns: unspecified.
PyTorch: none"
  (ensure-dir! (parent-dir path))
  (call-with-output-file path
    (lambda (port) (display text port))))

;;; --- JSON -------------------------------------------------------------------
;;; A JSON value maps to: object -> alist of string keys (source order),
;;; array -> list, string -> string, number -> number, true/false/null ->
;;; #t/#f/'null.

(define (json-parse-string s)
  "Parse the JSON text S with the local reader.

Objects become alists in source order, arrays become lists, true/false/null
become #t/#f/the symbol null, and malformed input exits with an error.
Args:
  s: the JSON text.
Returns: the parsed value.
PyTorch: none"
  (define len (string-length s))
  (define pos 0)
  (define (peek) (and (< pos len) (string-ref s pos)))
  (define (advance!) (set! pos (+ pos 1)))
  (define (fail msg) (die "invalid JSON: ~a at offset ~a" msg pos))
  (define (expect c)
    (unless (eqv? (peek) c) (fail (format #f "expected ~c" c)))
    (advance!))
  (define (skip-ws)
    (let loop ()
      (let ((c (peek)))
        (when (and c (memv c '(#\space #\tab #\newline #\return)))
          (advance!)
          (loop)))))
  (define (hex4)
    (let loop ((i 0) (v 0))
      (if (= i 4)
          v
          (let ((c (peek)))
            (unless c (fail "truncated \\u escape"))
            (let ((d (cond ((and (char>=? c #\0) (char<=? c #\9)) (- (char->integer c) 48))
                           ((and (char>=? c #\a) (char<=? c #\f)) (+ 10 (- (char->integer c) 97)))
                           ((and (char>=? c #\A) (char<=? c #\F)) (+ 10 (- (char->integer c) 65)))
                           (else (fail "bad hex digit in \\u escape")))))
              (advance!)
              (loop (+ i 1) (+ (* v 16) d)))))))
  (define (string-body)
    ;; The opening quote has been consumed.
    (let loop ((chars '()))
      (let ((c (peek)))
        (cond ((not c) (fail "unterminated string"))
              ((eqv? c #\") (advance!) (list->string (reverse chars)))
              ((eqv? c #\\)
               (advance!)
               (let ((e (peek)))
                 (unless e (fail "unterminated escape"))
                 (advance!)
                 (case e
                   ((#\") (loop (cons #\" chars)))
                   ((#\\) (loop (cons #\\ chars)))
                   ((#\/) (loop (cons #\/ chars)))
                   ((#\b) (loop (cons (integer->char 8) chars)))
                   ((#\f) (loop (cons (integer->char 12) chars)))
                   ((#\n) (loop (cons #\newline chars)))
                   ((#\r) (loop (cons #\return chars)))
                   ((#\t) (loop (cons #\tab chars)))
                   ((#\u)
                    (let ((hi (hex4)))
                      (if (and (>= hi #xD800) (<= hi #xDBFF)
                               (eqv? (peek) #\\) (eqv? (and (< (+ pos 1) len)
                                                          (string-ref s (+ pos 1)))
                                                      #\u))
                          (begin
                            (advance!) (advance!)
                            (let ((lo (hex4)))
                              (unless (and (>= lo #xDC00) (<= lo #xDFFF))
                                (fail "bad low surrogate"))
                              (loop (cons (integer->char
                                           (+ #x10000
                                              (* (- hi #xD800) #x400)
                                              (- lo #xDC00)))
                                          chars))))
                          (loop (cons (integer->char hi) chars)))))
                   (else (fail "unknown escape")))))
              ((< (char->integer c) 32) (fail "control character in string"))
              (else (advance!) (loop (cons c chars)))))))
  (define (number-body)
    (let loop ((start pos))
      (let ((c (peek)))
        (if (and c (memv c '(#\- #\+ #\0 #\1 #\2 #\3 #\4 #\5 #\6 #\7 #\8 #\9
                             #\. #\e #\E)))
            (begin (advance!) (loop start))
            (let ((text (substring s start pos)))
              (or (string->number text)
                  (fail (format #f "bad number ~a" text))))))))
  (define (value)
    (skip-ws)
    (let ((c (peek)))
      (cond ((not c) (fail "unexpected end of input"))
            ((eqv? c #\{)
             (advance!) (skip-ws)
             (if (eqv? (peek) #\})
                 (begin (advance!) '())
                 (let loop ((acc '()))
                   (skip-ws)
                   (expect #\")
                   (let ((key (string-body)))
                     (skip-ws) (expect #\:)
                     (let ((v (value)))
                       (skip-ws)
                       (let ((acc (cons (cons key v) acc)))
                         (cond ((eqv? (peek) #\,) (advance!) (loop acc))
                               ((eqv? (peek) #\}) (advance!) (reverse acc))
                               (else (fail "expected , or } in object")))))))))
            ((eqv? c #\[)
             (advance!) (skip-ws)
             (if (eqv? (peek) #\])
                 (begin (advance!) '())
                 (let loop ((acc '()))
                   (let ((v (value)))
                     (skip-ws)
                     (let ((acc (cons v acc)))
                       (cond ((eqv? (peek) #\,) (advance!) (loop acc))
                             ((eqv? (peek) #\]) (advance!) (reverse acc))
                             (else (fail "expected , or ] in array"))))))))
            ((eqv? c #\") (advance!) (string-body))
            ((or (eqv? c #\t) (eqv? c #\f) (eqv? c #\n))
             (let ((word (cond ((eqv? c #\t) "true")
                               ((eqv? c #\f) "false")
                               (else "null"))))
               (unless (and (<= (+ pos (string-length word)) len)
                            (string=? word (substring s pos (+ pos (string-length word)))))
                 (fail "bad literal"))
               (set! pos (+ pos (string-length word)))
               (case c ((#\t) #t) ((#\f) #f) (else 'null))))
            (else (number-body)))))
  (let ((v (value)))
    (skip-ws)
    (unless (= pos len) (fail "trailing characters after the value"))
    v))

(define (json-escape s)
  "Return S as a JSON string literal, quotes included.
PyTorch: none"
  (let ((out (open-output-string)))
    (write-char #\" out)
    (string-for-each
     (lambda (c)
       (case c
         ((#\") (display "\\\"" out))
         ((#\\) (display "\\\\" out))
         ((#\newline) (display "\\n" out))
         ((#\return) (display "\\r" out))
         ((#\tab) (display "\\t" out))
         ((#\backspace) (display "\\b" out))
         ((#\page) (display "\\f" out))
         (else
          (if (< (char->integer c) 32)
              (format out "\\u~4,'0x" (char->integer c))
              (write-char c out)))))
     s)
    (write-char #\" out)
    (get-output-string out)))

(define (json-number x)
  "Format X as a JSON number; non-finite values become null.
PyTorch: none"
  (if (and (real? x) (finite? x))
      (if (integer? x)
          (number->string (inexact->exact x))
          (number->string (exact->inexact x)))
      "null"))

;;; --- misc -------------------------------------------------------------------

(define (seconds t0)
  "Return the seconds elapsed since the internal-time T0.

The result is an inexact number of seconds.
Args:
  t0: an internal real-time value from get-internal-real-time.
Returns: the elapsed time in seconds.
PyTorch: none"
  (/ (- (get-internal-real-time) t0) internal-time-units-per-second))

(define (format-float x digits)
  "Format X with DIGITS digits after the decimal point.

The result uses ordinary decimal notation for the value's range.
Args:
  x: the real number to format.
  digits: the number of fraction digits.
Returns: the formatted string.
PyTorch: none"
  (format #f (string-append "~," (number->string digits) "f") x))
