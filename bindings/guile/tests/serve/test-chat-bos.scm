;;; SonicBoom — inference service: the chat prompt carries one BOS, first
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Run from the repository root:
;;;   guile -L bindings/guile/scheme bindings/guile/tests/serve/test-chat-bos.scm
;;;
;;; Round 21 shipped Gemma prompts with two BOS tokens: render-gemma wrote a
;;; literal "<bos>" segment *and* the tokenizer prepended the sequence token to
;;; the first segment (add_special), so the ids began `2 2 105 ...` where
;;; llama.cpp's began `2 105 ...`. This renders a two-turn chat with each
;;; shipped test model's own template and tokenizes it with the model's own
;;; tokenizer:
;;;
;;;   * the rendered text spells no literal <bos> anywhere (the tokenizer adds
;;;     the sequence token; the template must not);
;;;   * the ids carry at most one BOS — a vocabulary that adds none is fine —
;;;     and it is the first token when present.
;;;
;;; Each model's GGUF is loaded alone (freed before the next), so peak memory
;;; is one model's. A model whose file is absent is skipped, not failed.

(use-modules (srfi srfi-1)
             (srfi srfi-13)
             (srfi srfi-64)
             (sonicboom serve backend)
             (sonicboom serve chat-template)
             (sonicboom serve real-backend))

(define (find-model env file)
  (let ((cands (filter (lambda (p) (and p (file-exists? p)))
                       (list (getenv env)
                             (and=> (getenv "SONICBOOM_SRC_DIR")
                                    (lambda (d)
                                      (string-append d "/models/" file)))
                             (string-append "models/" file)
                             (string-append "../../models/" file)))))
    (and (pair? cands) (car cands))))

;; user, assistant, user: the second user turn is what a re-rendered
;; follow-up request looks like, and the template must start it the same way
;; it starts the first.
(define (two-turn)
  (list (list (cons "role" "user") (cons "content" "Hi"))
        (list (cons "role" "assistant") (cons "content" "Hello."))
        (list (cons "role" "user") (cons "content" "And again"))))

;; The sequence token the tokenizer prepends, or #f when the vocabulary adds
;; none (Qwen2 keeps its file's add_bos=false).
(define (bos-token model)
  (let ((ids (tokenize model "")))
    (and (pair? ids) (car ids))))

(define (check-model label env file)
  (let ((path (find-model env file)))
    (if (not path)
        (begin
          (format (current-error-port) "skip: ~a not found\n" label)
          (test-skip 3))
        (let* ((model (load-model (make-real-backend) (list (cons 'path path))))
               (segs (render-chat-segments model (two-turn)))
               (text (segments->string segs))
               (ids (tokenize-chat model segs))
               (bos (bos-token model)))
          (unload-model model)
          (test-assert (format #f "~a: the template writes no literal <bos>" label)
            (not (string-contains text "<bos>")))
          (test-assert (format #f "~a: the prompt carries at most one bos" label)
            (<= (if bos (count (lambda (t) (= t bos)) ids) 0) 1))
          (test-assert (format #f "~a: a bos is the first token" label)
            (or (not bos) (null? ids) (= (car ids) bos)))))))

(test-begin "sonicboom-serve-chat-bos")
(check-model "gemma-4-e4b"
             "SONICBOOM_GEMMA_GGUF" "gemma-4-E4B-it-Q5_K_M.gguf")
(check-model "qwen2.5-7b"
             "SONICBOOM_QWEN_GGUF" "qwen2.5-7b-instruct-1m-q4_k_m.gguf")
(check-model "qwen3.6-35b-a3b"
             "SONICBOOM_QWEN36_GGUF" "Qwen3.6-35B-A3B-Q4_K_M.gguf")
(test-end "sonicboom-serve-chat-bos")
