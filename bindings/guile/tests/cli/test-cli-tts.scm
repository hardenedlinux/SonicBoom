;;; SonicBoom — `boom tts' and TTS model-kind detection: quick unit test
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Checks the metadata-only paths of detect-model-kind for TTS models and the
;;; `boom tts' help text; no model is loaded, so no device is needed:
;;;
;;;   1. a directory whose configuration.json records task text-to-speech is
;;;      'tts;
;;;   2. a directory with another configuration.json task, or a directory
;;;      merely named tts, is an explicit error;
;;;   3. `boom tts' help names the command and its options.

(use-modules (srfi srfi-13)
             (srfi srfi-64)
             (ice-9 format)
             (sonicboom cli common)
             (sonicboom cli model)
             (sonicboom cli tts))

(define tmp (format #f "/tmp/sb-guile-test-cli-tts-~a" (getpid)))
(define (rm-rf dir)
  (when (file-exists? dir)
    (system* "rm" "-rf" dir)))

(test-begin "sonicboom-cli-tts")

(if (file-exists? tmp) (rm-rf tmp))
(mkdir tmp)

(let ((modeldir (string-append tmp "/voice-model")))
  (mkdir modeldir)
  (call-with-output-file (string-append modeldir "/configuration.json")
    (lambda (port)
      (display "{\"framework\": \"Pytorch\", \"task\": \"text-to-speech\"}" port)))
  (test-equal "a directory whose configuration.json task is text-to-speech is tts"
    'tts (detect-model-kind modeldir)))

(let ((other (string-append tmp "/other")))
  (mkdir other)
  (call-with-output-file (string-append other "/configuration.json")
    (lambda (port)
      (display "{\"framework\": \"Pytorch\", \"task\": \"image-to-image\"}" port)))
  (test-assert "a directory with another task fails instead of guessing"
    (equal? '(quit 1)
            (catch 'quit
              (lambda ()
                (detect-model-kind other)
                'returned)
              (lambda args args)))))

(let ((named (string-append tmp "/tts")))
  (mkdir named)
  (call-with-output-file (string-append named "/notes.txt")
    (lambda (port) (display "x" port)))
  (test-assert "a directory named tts without metadata is not tts"
    (equal? '(quit 1)
            (catch 'quit
              (lambda ()
                (detect-model-kind named)
                'returned)
              (lambda args args)))))

(let ((qwen (string-append tmp "/qwen3-voice-model")))
  (mkdir qwen)
  (call-with-output-file (string-append qwen "/config.json")
    (lambda (port)
      (display "{\"model_type\": \"qwen3_tts\"}" port)))
  (call-with-output-file (string-append qwen "/model.safetensors")
    (lambda (port) (display "placeholder" port)))
  (test-equal "Qwen3-TTS metadata is recognized as tts"
    'tts (detect-model-kind qwen)))

(let ((text (with-output-to-string (lambda () (help)))))
  (test-assert "the help text names the boom tts command"
    (string-contains text "Usage: boom tts"))
  (test-assert "the help text lists the synthesis options"
    (and (string-contains text "--model")
         (string-contains text "--text")
         (string-contains text "--segments-file")
         (string-contains text "--out")
         (string-contains text "--seed")))
  (test-assert "the help text lists the voice and instruct options"
    (and (string-contains text "--instruct")
         (string-contains text "--prompt-dir")
         (string-contains text "--speaker")
         (string-contains text "--language")
         (string-contains text "--prompt-wav"))))

(rm-rf tmp)

(test-end "sonicboom-cli-tts")
