;;; SonicBoom command line — `boom prune`.
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Shrink a model's vocabulary to the tokens a corpus actually needs, without
;;; changing how the corpus tokenizes.
;;;
;;; The GPT-2 byte-level BPE vocabulary is a merge tree: every token is either
;;; one of the 256 single-byte base tokens or the result of one recorded merge.
;;; Keeping a set of corpus tokens therefore forces its ancestors: every merge
;;; rule used to build them and every intermediate token those rules produced.
;;; With that closure kept, and every merge whose operands and result survived
;;; re-kept in its original priority order, the pruned tokenizer applies the
;;; very same merges to the very same text, so corpus token ids are unchanged
;;; up to the bijective renumbering.
;;;
;;; The output is a merged model directory: model.safetensors with the
;;; embedding (and untied head) rows sliced, a pruned config.json, complete
;;; Hugging Face tokenizer files built from the template GGUF, and
;;; vocab_remap.json for the GGUF quantizer and for provenance.

(define-module (sonicboom cli prune)
  #:use-module (srfi srfi-1)
  #:use-module (srfi srfi-11)
  #:use-module (srfi srfi-13)
  #:use-module (ice-9 format)
  #:use-module (ice-9 optargs)
  #:use-module (ice-9 binary-ports)
  #:use-module (ice-9 ftw)
  #:use-module (rnrs bytevectors)
  #:use-module (system foreign)
  #:use-module (sonicboom cli common)
  #:use-module (sonicboom cli chatml)
  #:use-module (sonicboom cli gguf)
  #:use-module (sonicboom cli model)
  #:use-module (sonicboom ffi)
  #:use-module (sonicboom inference)
  ;; common's warn intentionally shadows the core procedure of the same
  ;; name; say so once instead of letting every `warn' use re-resolve it.
  #:duplicates (replace)
  #:export (gpt2-byte-tokens merge-rank-table bpe-token-stable?
            prune-vocabulary round-up-256 run help))

;;; --- the byte-level alphabet ------------------------------------------------

(define (gpt2-byte-tokens)
  "Return the 256 GPT-2 byte-level token strings, indexed by byte value.

The GPT-2 mapping keeps the printable ranges 33-126, 161-172 and 174-255 as
themselves and moves every other byte to the first free code points from 256.
A byte-level BPE token string spells bytes through this table; these 256
single-character strings are the alphabet every other token is built from.
Returns: a vector of 256 one-character strings.
PyTorch: none"
  (define printable (append (iota 94 33) (iota 12 161) (iota 82 174)))
  (list->vector
   (reverse
    (let loop ((b 0) (n 0) (acc '()))
      (if (= b 256)
          acc
          (if (memv b printable)
              (loop (+ b 1) n (cons (string (integer->char b)) acc))
              (loop (+ b 1) (+ n 1)
                    (cons (string (integer->char (+ 256 n))) acc))))))))

;;; --- the merge closure ------------------------------------------------------

(define (round-up-256 n)
  "Return N rounded up to the next multiple of 256.
PyTorch: none"
  (* 256 (quotient (+ n 255) 256)))

(define (merge-rank-table merges)
  "Build the BPE merge tables from MERGES, a list of \"LEFT RIGHT\" strings.

Returns two hash tables: the pair string \"LEFT RIGHT\" to its rank (its index
in MERGES), and the result string LEFT++RIGHT to a list of (LEFT . RIGHT)
pairs that produce it.
PyTorch: none"
  (let ((rank (make-hash-table))
        (produces (make-hash-table)))
    (for-each
     (lambda (m i)
       (let ((p (string-split m #\space)))
         (unless (= (length p) 2)
           (die "malformed merge at rank ~a: ~s" i m))
         (hash-set! rank m i)
         (let ((r (string-append (car p) (cadr p))))
           (hash-set! produces r (cons (cons (car p) (cadr p))
                                       (or (hash-ref produces r) '()))))))
     merges (iota (length merges)))
    (values rank produces)))

(define (bpe-token-stable? token rank)
  "Return #t when the RANK merge table reduces TOKEN to TOKEN itself.

This is the per-token retokenization check: starting from the GPT-2 characters
of TOKEN and applying the lowest-ranked applicable merge until none applies
must leave exactly TOKEN as one symbol.  A token that splits, or that merges
into something else, would not survive corpus retokenization.
Args:
  token: the token string.
  rank: the pair-string to rank hash table from merge-rank-table.
Returns: a boolean.
PyTorch: none"
  (define (merge-at syms i)
    (if (= i 0)
        (cons (string-append (car syms) (cadr syms)) (cddr syms))
        (cons (car syms) (merge-at (cdr syms) (- i 1)))))
  (define (lowest syms)
    (let loop ((ss syms) (i 0) (best #f) (best-rank #f))
      (if (or (null? ss) (null? (cdr ss)))
          best
          (let ((r (hash-ref rank (string-append (car ss) " " (cadr ss)))))
            (if (and r (or (not best-rank) (< r best-rank)))
                (loop (cdr ss) (+ i 1) i r)
                (loop (cdr ss) (+ i 1) best best-rank))))))
  (let loop ((syms (map string (string->list token))))
    (let ((i (lowest syms)))
      (if i
          (loop (merge-at syms i))
          (and (= (length syms) 1) (string=? (car syms) token))))))

(define* (prune-vocabulary vocab token-types merges required #:key (target #f))
  "Compute the lossless pruned vocabulary and its merges.

The kept set starts with the 256 byte tokens, every non-normal (special or
added) token, and REQUIRED, the corpus token ids.  It is closed under
ancestors: a kept token built by a merge keeps both operands and both merges,
recursively, down to the byte alphabet.  It is then filled with the lowest
original ids not yet kept until the size reaches TARGET (rounded up to 256),
or just past the closure when TARGET is #f.  New ids are the kept original
ids in ascending order, a bijection.
Args:
  vocab: vector of token strings indexed by original id.
  token-types: vector of GGUF token types indexed by original id.
  merges: the original merge strings in priority order.
  required: the corpus token ids.
  target: the requested final size, or #f.
Returns three values: the new-to-old id vector, the kept merge strings, and an
alist of counts (corpus, required, filler, merges-kept, merges-total).
PyTorch: none"
  (let* ((total (vector-length vocab))
         (str->id (make-hash-table))
         (keep (make-hash-table))
         (expanded (make-hash-table))
         (work '()))
    (let loop ((i 0))
      (when (< i total)
        (let ((s (vector-ref vocab i)))
          (unless (hash-ref str->id s)
            (hash-set! str->id s i)))
        (loop (+ i 1))))
    (call-with-values (lambda () (merge-rank-table merges))
      (lambda (_rank produces)
        (let ((corpus-count (length required)))
          (define (add! id)
            (unless (hashv-ref keep id)
              (hashv-set! keep id #t)
              (set! work (cons id work))))
          ;; The alphabet.
          (let ((chars (gpt2-byte-tokens)))
            (let loop ((i 0))
              (when (< i 256)
                (let ((id (hash-ref str->id (vector-ref chars i))))
                  (unless id
                    (die "the vocabulary has no GPT-2 byte token ~s"
                         (vector-ref chars i)))
                  (add! id))
                (loop (+ i 1)))))
          ;; Special and added tokens are atomic; keep every one.
          (let loop ((i 0))
            (when (< i total)
              (unless (= (vector-ref token-types i) 1)
                (add! i))
              (loop (+ i 1))))
          ;; The corpus.
          (for-each (lambda (id)
                      (unless (and (integer? id) (< -1 id total))
                        (die "corpus token id ~s is outside the vocabulary" id))
                      (add! id))
                    required)
          ;; Close over merge ancestors.
          (let loop ()
            (unless (null? work)
              (let ((id (car work)))
                (set! work (cdr work))
                (unless (hashv-ref expanded id)
                  (hashv-set! expanded id #t)
                  (let ((s (vector-ref vocab id)))
                    (when (and (= (vector-ref token-types id) 1)
                               (> (string-length s) 1))
                      (let ((pairs (hash-ref produces s)))
                        (cond
                         ((not pairs)
                          (when (hashv-ref keep id)
                            (die "token ~s (id ~a) has no merge path"
                                 s id)))
                         (else
                          (for-each
                           (lambda (p)
                             (let ((ia (hash-ref str->id (car p)))
                                   (ib (hash-ref str->id (cdr p))))
                               (unless (and ia ib)
                                 (die "merge ~a ~a references a missing token"
                                      (car p) (cdr p)))
                               (add! ia) (add! ib)))
                           pairs))))))))
              (loop)))
          ;; Fill to the requested size, taking the lowest original ids.
          (let* ((kept-size (lambda () (hash-count (lambda (k v) #t) keep)))
                 (required-count (kept-size))
                 (want (max (round-up-256 required-count)
                            (if target (round-up-256 target) 0)))
                 (want (min want total))
                 (fill-start (kept-size)))
            (let loop ((i 0))
              (when (and (< i total) (< (kept-size) want))
                (unless (hashv-ref keep i)
                  (hashv-set! keep i #t))
                (loop (+ i 1))))
            (when (and target (< want (round-up-256 target)))
              (warn "the vocabulary holds only ~a tokens; ~a was requested"
                    total (round-up-256 target)))
            (let* ((new-to-old
                    (list->vector
                     (let loop ((i 0) (acc '()))
                       (if (= i total)
                           (reverse acc)
                           (loop (+ i 1)
                                 (if (hashv-ref keep i) (cons i acc) acc))))))
                   (old->new (make-hash-table)))
              (let loop ((new 0))
                (when (< new (vector-length new-to-old))
                  (hashv-set! old->new (vector-ref new-to-old new) new)
                  (loop (+ new 1))))
              (define (merge-kept? m)
                (let ((p (string-split m #\space)))
                  (and (= (length p) 2)
                       (let ((ia (hash-ref str->id (car p)))
                             (ib (hash-ref str->id (cadr p)))
                             (ir (hash-ref str->id (string-append (car p) (cadr p)))))
                         (and ia ib ir
                              (hashv-ref old->new ia)
                              (hashv-ref old->new ib)
                              (hashv-ref old->new ir))))))
              (let ((kept (filter merge-kept? merges)))
                (values new-to-old kept
                        `((corpus . ,corpus-count)
                          (required . ,required-count)
                          (filler . ,(- (vector-length new-to-old) fill-start))
                          (merges-kept . ,(length kept))
                          (merges-total . ,(length merges))))))))))))

;;; --- safetensors ------------------------------------------------------------

(define (dtype-code name)
  (case (string->symbol name)
    ((F32) 'f32)
    ((F16) 'f16)
    ((BF16) 'bf16)
    (else (die "unsupported safetensors dtype ~a" name))))

(define (dtype-size code)
  (case code
    ((f32) 4)
    ((f16 bf16) 2)
    (else (die "unsupported storage dtype ~a" code))))

(define (dtype-name code)
  (case code
    ((f32) "F32")
    ((bf16) "BF16")
    (else (die "unsupported output dtype ~a" code))))

(define (product xs)
  (apply * xs))

(define (safetensors-data-start path)
  (call-with-input-file path
    (lambda (port)
      (let ((bv (get-bytevector-n port 8)))
        (+ 8 (bytevector-u64-ref bv 0 (endianness little)))))))

(define (u64-le n)
  (let ((bv (make-bytevector 8)))
    (bytevector-u64-set! bv 0 n (endianness little))
    bv))

(define (f32-bytes->bf16 bv)
  (let* ((n (quotient (bytevector-length bv) 4))
         (out (make-bytevector (* 2 n)))
         (err (make-slot)))
    (unless (zero? n)
      (sb-check! ((proc 'boom_f32_to_bf16) (bytevector->pointer bv)
                  (bytevector->pointer out) n (slot-ptr err))
                 err "bfloat16 conversion"))
    out))

(define (bf16-bytes->f32 bv)
  (let* ((n (quotient (bytevector-length bv) 2))
         (out (make-bytevector (* 4 n))))
    (let loop ((i 0))
      (when (< i n)
        (bytevector-u32-set!
         out (* 4 i)
         (ash (bytevector-u16-ref bv (* 2 i) (endianness little)) 16)
         (endianness little))
        (loop (+ i 1))))
    out))

(define (convert-bytes bv in-code out-code)
  (cond ((eq? in-code out-code) bv)
        ((and (eq? in-code 'f32) (eq? out-code 'bf16)) (f32-bytes->bf16 bv))
        ((and (eq? in-code 'bf16) (eq? out-code 'f32)) (bf16-bytes->f32 bv))
        (else (die "cannot convert ~a to ~a" in-code out-code))))

(define (vocab-tensor? name shape old-vocab)
  "Return #t when tensor NAME is a vocabulary embedding of OLD-VOCAB rows.

The name test accepts the Hugging Face layouts (model.embed_tokens.weight,
lm_head.weight) as a dotted suffix, since tensor names are not file paths.
PyTorch: none"
  (and (= (length shape) 2)
       (= (car shape) old-vocab)
       (or (string=? name "embed_tokens.weight")
           (ends-with? name ".embed_tokens.weight")
           (string=? name "lm_head.weight")
           (ends-with? name ".lm_head.weight"))))

(define (write-pruned-safetensors in out entries old-vocab new-to-old out-code)
  "Stream IN's tensors to OUT, slicing vocabulary rows and converting storage.

ENTRIES is the input header alist.  A tensor whose first dimension is the old
vocabulary OLD-VOCAB and whose name is an embedding or head has its rows
permuted to the new id order.  All float data is converted to OUT-CODE.
PyTorch: none"
  (let* ((plan
          (let loop ((es entries) (off 0) (acc '()))
            (if (null? es)
                (reverse acc)
                (let* ((e (car es))
                       (name (car e))
                       (in-code (dtype-code (cadr e)))
                       (shape (caddr e))
                       (slice? (vocab-tensor? name shape old-vocab))
                       (out-shape (if slice?
                                      (cons (vector-length new-to-old) (cdr shape))
                                      shape))
                       (len (* (dtype-size out-code) (product out-shape))))
                  (loop (cdr es) (+ off len)
                        (cons (list name in-code shape out-shape off len)
                              acc))))))
         (header-json
          (string-append
           "{"
           (string-join
            (map (lambda (p)
                   (format #f "~s:{\"dtype\":\"~a\",\"shape\":[~a],\"data_offsets\":[~a,~a]}"
                           (list-ref p 0) (dtype-name out-code)
                           (string-join (map number->string (list-ref p 3)) ",")
                           (list-ref p 4) (+ (list-ref p 4) (list-ref p 5))))
                 plan)
            ",")
           "}"))
         (pad (modulo (- 8 (modulo (string-length header-json) 8)) 8))
         (header (string-append header-json (make-string pad #\space)))
         (data-start (safetensors-data-start in)))
    (call-with-input-file in
      (lambda (in-port)
        (call-with-output-file out
          (lambda (out-port)
            (put-bytevector out-port (u64-le (string-length header)))
            (put-bytevector out-port (string->utf8 header))
            (for-each
             (lambda (e p)
               (let* ((shape (caddr e))
                      (offsets (cadddr e))
                      (in-code (cadr p))
                      (slice? (not (equal? shape (list-ref p 3))))
                      (in-size (dtype-size in-code)))
                 (if slice?
                     (let ((row-in (* in-size (product (cdr shape)))))
                       (for-each
                        (lambda (old)
                          (seek in-port (+ data-start (car offsets) (* old row-in))
                                SEEK_SET)
                          (let ((row (get-bytevector-n in-port row-in)))
                            (put-bytevector out-port
                                            (convert-bytes row in-code out-code))))
                        (vector->list new-to-old)))
                     (begin
                       (seek in-port (+ data-start (car offsets)) SEEK_SET)
                       (let ((bv (get-bytevector-n in-port (- (cadr offsets) (car offsets)))))
                         (put-bytevector out-port
                                         (convert-bytes bv in-code out-code)))))))
             entries plan)))))
    out))

;;; --- JSON writing -----------------------------------------------------------

(define (json-value->text x)
  "Serialize the parsed JSON value X back to text.

Objects are alists (source order preserved), arrays are lists, null is the
symbol null.
PyTorch: none"
  (cond ((eq? x 'null) "null")
        ((boolean? x) (if x "true" "false"))
        ((string? x) (json-escape x))
        ((number? x) (json-number x))
        ((and (list? x) (pair? x) (pair? (car x)) (string? (caar x)))
         (string-append
          "{"
          (string-join
           (map (lambda (p)
                  (string-append (json-escape (car p)) ":"
                                 (json-value->text (cdr p))))
                x)
           ",")
          "}"))
        ((list? x)
         (string-append "[" (string-join (map json-value->text x) ",") "]"))
        (else (die "cannot serialize ~s as JSON" x))))

(define (with-key obj key value)
  (let ((hit #f))
    (let ((out (map (lambda (p)
                      (if (string=? (car p) key)
                          (begin (set! hit #t) (cons key value))
                          p))
                    obj)))
      (if hit out (append out (list (cons key value)))))))

;; The special-token ids in config.json follow the vocabulary: a pruned model
;; that kept <|endoftext|> and <|im_end|> names their new ids, not the ids the
;; base model used.
(define (write-pruned-config src dst vocab-size out-code new-to-old)
  (let* ((obj (json-parse-string (read-text-file src)))
         (old->new (make-hash-table))
         (_ (let loop ((new 0))
              (when (< new (vector-length new-to-old))
                (hashv-set! old->new (vector-ref new-to-old new) new)
                (loop (+ new 1)))))
         (remap (lambda (x)
                  (cond ((and (exact? x) (integer? x))
                         (or (hashv-ref old->new x) x))
                        ((list? x) (map remap x))
                        (else x))))
         (obj (fold (lambda (key obj)
                      (let ((hit (assoc key obj)))
                        (if hit (with-key obj key (remap (cdr hit))) obj)))
                    obj
                    '("bos_token_id" "eos_token_id" "pad_token_id")))
         (obj (with-key obj "vocab_size" vocab-size))
         (obj (with-key obj "torch_dtype"
                        (if (eq? out-code 'bf16) "bfloat16" "float32"))))
    (write-text-file dst (string-append (json-value->text obj) "\n"))))

;;; --- tokenizer files --------------------------------------------------------

(define (vocab-object-text vocab new-to-old)
  (string-append
   "{"
   (string-join
    (let loop ((new 0) (acc '()))
      (if (= new (vector-length new-to-old))
          (reverse acc)
          (loop (+ new 1)
                (cons (string-append
                       (json-escape (vector-ref vocab (vector-ref new-to-old new)))
                       ":" (number->string new))
                      acc))))
    ",")
   "}"))

(define (added-token-text id content special?)
  (format #f "{\"id\":~a,\"content\":~a,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":~a}"
          id (json-escape content) (if special? "true" "false")))

(define (merge-pair-text m)
  (let ((p (string-split m #\space)))
    (format #f "[~a,~a]" (json-escape (car p)) (json-escape (cadr p)))))

(define (added-tokens vocab token-types new-to-old)
  (let loop ((new 0) (acc '()))
    (if (= new (vector-length new-to-old))
        (reverse acc)
        (let ((old (vector-ref new-to-old new)))
          (loop (+ new 1)
                (if (= (vector-ref token-types old) 1)
                    acc
                    (cons (list new (vector-ref vocab old) #t) acc)))))))

;; The GPT-2 pre-tokenization regex Qwen2 uses.  The split runs before
;; ByteLevel so the merges never cross word boundaries.
(define %pretokenizer-regex
  "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")

(define (write-tokenizer-json path vocab token-types merges new-to-old)
  (write-text-file
   path
   (string-append
    "{\n"
    "  \"version\": \"1.0\",\n"
    "  \"truncation\": null,\n"
    "  \"padding\": null,\n"
    "  \"added_tokens\": [\n"
    (string-join
     (map (lambda (a)
            (string-append "    " (added-token-text (car a) (cadr a) (caddr a))))
          (added-tokens vocab token-types new-to-old))
     ",\n")
    "\n  ],\n"
    "  \"normalizer\": null,\n"
    "  \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [\n"
    "    {\"type\": \"Split\", \"pattern\": {\"Regex\": "
    (json-escape %pretokenizer-regex)
    "}, \"behavior\": \"Isolated\", \"invert\": false},\n"
    "    {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": true, \"use_regex\": false}\n"
    "  ]},\n"
    "  \"post_processor\": null,\n"
    "  \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": true, \"trim_offsets\": true, \"use_regex\": true},\n"
    "  \"model\": {\n"
    "    \"type\": \"BPE\",\n"
    "    \"dropout\": null,\n"
    "    \"unk_token\": null,\n"
    "    \"continuing_subword_prefix\": null,\n"
    "    \"end_of_word_suffix\": null,\n"
    "    \"fuse_unk\": false,\n"
    "    \"byte_fallback\": false,\n"
    "    \"ignore_merges\": false,\n"
    "    \"vocab\": " (vocab-object-text vocab new-to-old) ",\n"
    "    \"merges\": [" (string-join (map merge-pair-text merges) ",") "]\n"
    "  }\n"
    "}\n")))

(define (token-content-text token id)
  (format #f "{\"content\":~a,\"lstrip\":false,\"normalized\":false,\"rstrip\":false,\"single_word\":false,\"special\":true}"
          (json-escape token)))

(define (tokenizer-class arch)
  (cond ((string=? arch "qwen2") "Qwen2Tokenizer")
        ((string=? arch "llama") "LlamaTokenizer")
        ((string=? arch "gemma") "GemmaTokenizer")
        (else "PreTrainedTokenizer")))

(define (special-id meta key)
  (let ((v (gguf-ref meta key #f)))
    (cond ((not v) #f)
          ((list? v) (and (pair? v) (car v)))
          (else v))))

(define (write-tokenizer-config path meta vocab token-types new-to-old)
  (let* ((old->new (make-hash-table))
         (_ (let loop ((new 0))
              (when (< new (vector-length new-to-old))
                (hashv-set! old->new (vector-ref new-to-old new) new)
                (loop (+ new 1)))))
         (mapped (lambda (key)
                   (let ((old (special-id meta key)))
                     (and old (hashv-ref old->new old)))))
         (bos (mapped "tokenizer.ggml.bos_token_id"))
         (eos (mapped "tokenizer.ggml.eos_token_id"))
         (pad (mapped "tokenizer.ggml.padding_token_id"))
         (arch (gguf-arch meta))
         (context (gguf-ref meta (string-append arch ".context_length") 32768))
         (add-bos (gguf-ref meta "tokenizer.ggml.add_bos_token" #f))
         (template (gguf-ref meta "tokenizer.chat_template" #f))
         (decoder
          (string-append
           "{"
           (string-join
            (map (lambda (pair)
                   (string-append (json-escape (number->string (cdr pair)))
                                  ":" (token-content-text (car pair) (cdr pair))))
                 (map (lambda (id) (cons (vector-ref vocab (vector-ref new-to-old id)) id))
                      (filter (lambda (id)
                                (not (= (vector-ref token-types
                                                    (vector-ref new-to-old id))
                                        1)))
                              (iota (vector-length new-to-old)))))
            ",")
           "}")))
    (define (token-field name new-id)
      (and new-id
           (string-append (json-escape name) ":"
                          (json-escape
                           (vector-ref vocab (vector-ref new-to-old new-id))))))
    (write-text-file
     path
     (string-append
      "{\n"
      (string-join
       (filter (lambda (s) s)
               (list
                (string-append "  \"add_bos_token\": " (if add-bos "true" "false") ",")
                "  \"add_eos_token\": false,"
                (and bos (string-append "  " (token-field "bos_token" bos) ","))
                "  \"clean_up_tokenization_spaces\": false,"
                (and eos (string-append "  " (token-field "eos_token" eos) ","))
                (format #f "  \"model_max_length\": ~a," context)
                (and pad (string-append "  " (token-field "pad_token" pad) ","))
                (string-append "  \"tokenizer_class\": "
                               (json-escape (tokenizer-class arch)) ",")
                (and template
                     (string-append "  \"chat_template\": " (json-escape template) ","))
                (string-append "  \"added_tokens_decoder\": " decoder)))
       "\n")
      "\n}\n"))))

(define (write-special-tokens-map path meta vocab new-to-old)
  (let* ((old->new (make-hash-table))
         (_ (let loop ((new 0))
              (when (< new (vector-length new-to-old))
                (hashv-set! old->new (vector-ref new-to-old new) new)
                (loop (+ new 1)))))
         (field (lambda (key name)
                  (let* ((old (special-id meta key))
                         (new (and old (hashv-ref old->new old))))
                    (and new
                         (string-append (json-escape name) ":"
                                        (token-content-text
                                         (vector-ref vocab (vector-ref new-to-old new))
                                         new))))))
         (parts (filter (lambda (s) s)
                        (list (field "tokenizer.ggml.bos_token_id" "bos_token")
                              (field "tokenizer.ggml.eos_token_id" "eos_token")
                              (field "tokenizer.ggml.padding_token_id" "pad_token")))))
    (write-text-file path
                     (string-append "{" (string-join parts ",") "}\n"))))

;;; --- corpus -----------------------------------------------------------------

(define (read-jsonl path)
  (let loop ((lines (read-file-lines path)) (rows '()) (n 0))
    (if (null? lines)
        (reverse rows)
        (let ((line (car lines)))
          (if (string-null? line)
              (loop (cdr lines) rows n)
              (loop (cdr lines) (cons (json-parse-string line) rows) (+ n 1)))))))

(define (corpus-token-ids tokenizer files)
  "Return the set (hash table) of token ids the ChatML rendering of FILES uses."
  (let ((model (load-model tokenizer))
        (seen (make-hash-table)))
    (for-each
     (lambda (file)
       (for-each
        (lambda (row)
          (let ((messages (assoc-ref row "messages")))
            (unless (and (list? messages) (pair? messages))
              (die "~a: a row has no messages array" file))
            (for-each (lambda (id) (hashv-set! seen id #t))
                      (tokenize-segments model (chatml-segments messages)))))
        (read-jsonl file)))
     files)
    (free-model! model)
    seen))

;;; --- the command ------------------------------------------------------------

(define (help)
  "Print the prune usage text.

Returns: unspecified.
PyTorch: none"
  (display "\
Usage: boom prune --model DIR --out DIR --tokenizer FILE.gguf [options] CORPUS...

Shrink a model's vocabulary to the tokens a ChatML JSONL corpus uses, without
changing how that corpus tokenizes.  The 256 byte-level base tokens, every
special token, every corpus token and every merge-tree ancestor of a kept
token are retained; new ids are the retained original ids in ascending order.
The embedding (and an untied output head) are sliced to the new vocabulary.

Options:
  --model DIR          merged model directory (model.safetensors, config.json)
  --out DIR            new directory for the pruned model (must not exist)
  --tokenizer FILE     template GGUF supplying the vocabulary; defaults to
                       DIR/tokenizer_source.txt or DIR's only GGUF
  --target-vocab N     final vocabulary size; rounded up to a multiple of 256
                       and to the required closure
  --dtype TYPE         storage of model.safetensors: bf16 (default) or f32
  -h, --help           show this help

CORPUS files are ChatML JSONL rows with a messages array.  The tokenizer files
(vocab.json, merges.txt, tokenizer.json, tokenizer_config.json,
special_tokens_map.json) and vocab_remap.json are written beside the weights.
The output is deterministic: the same inputs produce the same bytes.
")
  (newline))

(define %spec
  '(("model" #t) ("out" #t) ("tokenizer" #t) ("target-vocab" #t) ("dtype" #t)))

(define (parse-dtype-option text)
  (case (and text (string->symbol text))
    ((f32 bf16) (string->symbol text))
    (else (die "--dtype must be f32 or bf16"))))

(define (parse-target text)
  (and text
       (let ((n (string->number text)))
         (unless (and n (integer? n) (> n 0))
           (die "--target-vocab must be a positive integer"))
         n)))

(define (model-safetensors dir)
  (let ((model (string-append dir "/model.safetensors"))
        (merged (string-append dir "/merged.safetensors")))
    (cond ((file-exists? model) model)
          ((file-exists? merged) merged)
          (else (die "~a has no model.safetensors" dir)))))

(define (tokenizer-for dir explicit)
  (cond
   (explicit explicit)
   (else
    (let ((source (string-append dir "/tokenizer_source.txt")))
      (cond ((file-exists? source)
             (let ((path (string-trim-both (read-text-file source))))
               (unless (file-exists? path)
                 (die "tokenizer_source.txt names a missing GGUF: ~a" path))
               path))
            ((find-sibling-gguf dir))
            (else (die "no --tokenizer and no tokenizer_source.txt or GGUF in ~a"
                       dir)))))))

(define (run argv)
  "Run the prune subcommand with ARGV.

Args:
  argv: the arguments after the subcommand name.
Returns: unspecified.
PyTorch: none"
  (set! current-command "prune")
  (call-with-values (lambda () (parse-options argv %spec))
    (lambda (opts pos)
      (when (opt-value opts "help") (help) (exit 0))
      (let* ((dir (require-option opts "model" "merged model directory"))
             (out (require-option opts "out" "output directory"))
             (dtype (parse-dtype-option (opt-string opts "dtype" "bf16")))
             (target (parse-target (opt-string opts "target-vocab" #f)))
             (tokenizer (tokenizer-for dir (opt-string opts "tokenizer" #f))))
        (unless (pair? pos)
          (die "give at least one corpus JSONL file"))
        (for-each (lambda (f)
                    (unless (file-exists? f)
                      (die "no such corpus file: ~a" f)))
                  pos)
        (when (and (file-exists? out) (< 0 (length (scandir out))))
          (die "~a already exists and is not empty" out))
        (unless (file-exists? tokenizer)
          (die "no such tokenizer: ~a" tokenizer))
        (let* ((st (model-safetensors dir))
               (config (string-append dir "/config.json"))
               (_ (unless (file-exists? config)
                    (die "~a has no config.json" dir)))
               (entries (read-safetensors-header st))
               (meta (read-gguf-metadata tokenizer #:array-limit 1000000))
               (tokens (gguf-ref meta "tokenizer.ggml.tokens" '()))
               (types (gguf-ref meta "tokenizer.ggml.token_type" '()))
               (merges (gguf-ref meta "tokenizer.ggml.merges" '()))
               (_ (unless (and (pair? tokens) (= (length tokens) (length types)))
                    (die "~a has no complete tokenizer tables" tokenizer)))
               (vocab (list->vector tokens))
               (token-types (list->vector types))
               (old-vocab (vector-length vocab))
               (corpus (corpus-token-ids tokenizer pos))
               (required (sort (hash-map->list (lambda (k v) k) corpus) <))
               (_ (format #t "corpus: ~a distinct token ids~%" (length required))))
          (call-with-values
              (lambda ()
                (prune-vocabulary vocab token-types merges required #:target target))
            (lambda (new-to-old kept-merges stats)
              (let* ((new-vocab (vector-length new-to-old))
                     (get (lambda (k) (assoc-ref stats k)))
                     (out-code dtype)
                     (kept-rank
                      (call-with-values (lambda () (merge-rank-table kept-merges))
                        (lambda (r p) r)))
                     (checked 0) (stable 0))
                (for-each
                 (lambda (old)
                   (set! checked (+ checked 1))
                   (let ((s (vector-ref vocab old)))
                     (when (or (not (= (vector-ref token-types old) 1))
                               (bpe-token-stable? s kept-rank))
                       (set! stable (+ stable 1)))))
                 required)
                (when (< stable checked)
                  (die "retokenization check failed: ~a of ~a corpus tokens"
                       stable checked))
                (format #t "vocabulary: ~a -> ~a (required ~a, filler ~a)~%"
                        old-vocab new-vocab (get 'required) (get 'filler))
                (format #t "merges: ~a of ~a kept~%"
                        (get 'merges-kept) (get 'merges-total))
                (format #t "retokenization: ~a/~a corpus tokens reproduce~%"
                        stable checked)
                (ensure-dir! out)
                (write-pruned-safetensors st (string-append out "/model.safetensors")
                                          entries old-vocab new-to-old out-code)
                (write-pruned-config config (string-append out "/config.json")
                                     new-vocab out-code new-to-old)
                (write-text-file (string-append out "/vocab.json")
                                 (string-append (vocab-object-text vocab new-to-old)
                                                "\n"))
                (write-text-file
                 (string-append out "/merges.txt")
                 (string-append "#version: 0.2\n"
                                (if (null? kept-merges)
                                    ""
                                    (string-append (string-join kept-merges "\n")
                                                   "\n"))))
                (write-tokenizer-json (string-append out "/tokenizer.json")
                                      vocab token-types kept-merges new-to-old)
                (write-tokenizer-config (string-append out "/tokenizer_config.json")
                                        meta vocab token-types new-to-old)
                (write-special-tokens-map (string-append out "/special_tokens_map.json")
                                          meta vocab new-to-old)
                (write-text-file
                 (string-append out "/vocab_remap.json")
                 (string-append
                  "{"
                  (string-join
                   (list
                    (format #f "\"old_vocab_size\":~a" old-vocab)
                    (format #f "\"vocab_size\":~a" new-vocab)
                    (format #f "\"required_tokens\":~a" (get 'required))
                    (format #f "\"filler_tokens\":~a" (get 'filler))
                    (format #f "\"kept_merges\":~a" (get 'merges-kept))
                    (format #f "\"total_merges\":~a" (get 'merges-total))
                    (format #f "\"dtype\":~a" (json-escape
                                               (if (eq? out-code 'bf16)
                                                   "bfloat16" "float32")))
                    (string-append "\"new_to_old\":["
                                   (string-join
                                    (map number->string (vector->list new-to-old))
                                    ",")
                                   "]"))
                   ",")
                  "}\n"))
                (format #t "wrote ~a (vocabulary ~a, ~a tensors)~%"
                        out new-vocab (length entries))))))))))
