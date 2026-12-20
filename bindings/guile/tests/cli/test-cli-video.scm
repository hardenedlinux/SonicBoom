;;; SonicBoom — `boom video' and model-kind detection: quick unit test
;;;
;;; SPDX-License-Identifier: GPL-3.0-or-later
;;; Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
;;;
;;; Checks the metadata-only paths of detect-model-kind for a Wan2.2 video
;;; model directory and the `boom video' help text; no model is loaded, so no
;;; device is needed:
;;;
;;;   1. a directory whose config.json names WanModel/ti2v and carries the
;;;      DiT index, UMT5 encoder, VAE and tokenizer files is 'video;
;;;   2. a directory missing one required component file is not detected;
;;;   3. wrong metadata (_class_name) is not detected;
;;;   4. a Wan2.2-T2V-A14B directory detected from its metadata (high/low
;;;      expert configs + GGUFs, Wan2.1 VAE, UMT5 encoder and tokenizer) is
;;;      'video even though the directory name is arbitrary;
;;;   5. an A14B directory missing a required GGUF expert is not detected;
;;;   6. `boom video' help names the command and its options.

(use-modules (srfi srfi-13)
             (srfi srfi-64)
             (ice-9 format)
             (sonicboom cli common)
             (sonicboom cli model)
             (sonicboom cli video))

(define tmp (format #f "/tmp/sb-guile-test-cli-video-~a" (getpid)))
(define (rm-rf dir)
  (when (file-exists? dir)
    (system* "rm" "-rf" dir)))

(define (touch path content)
  (ensure-dir! (parent-dir path))
  (call-with-output-file path
    (lambda (port) (display content port))))

(define (make-wan-dir dir class-name model-type)
  (ensure-dir! (string-append dir "/google/umt5-xxl"))
  (touch (string-append dir "/config.json")
         (format #f "{\"_class_name\": \"~a\", \"model_type\": \"~a\"}" class-name model-type))
  (touch (string-append dir "/diffusion_pytorch_model.safetensors.index.json") "{}")
  (touch (string-append dir "/Wan2.2_VAE.pth") "x")
  (touch (string-append dir "/models_t5_umt5-xxl-enc-bf16.pth") "x")
  (touch (string-append dir "/google/umt5-xxl/tokenizer.json") "{}"))

(test-begin "sonicboom-cli-video")

(rm-rf tmp)
(ensure-dir! tmp)

(let ((wan (string-append tmp "/wan-video")))
  (make-wan-dir wan "WanModel" "ti2v")
  (test-equal "a Wan2.2 WanModel/ti2v directory is video"
    'video (detect-model-kind wan)))

(let ((missing (string-append tmp "/missing-vae")))
  (make-wan-dir missing "WanModel" "ti2v")
  (delete-file (string-append missing "/Wan2.2_VAE.pth"))
  (test-assert "a Wan directory missing the VAE file is refused"
    (equal? '(quit 1)
            (catch 'quit
              (lambda () (detect-model-kind missing) 'returned)
              (lambda args args)))))

(define (make-a14b-dir dir)
  (ensure-dir! (string-append dir "/google/umt5-xxl"))
  (ensure-dir! (string-append dir "/high_noise_model"))
  (ensure-dir! (string-append dir "/low_noise_model"))
  (ensure-dir! (string-append dir "/HighNoise"))
  (ensure-dir! (string-append dir "/LowNoise"))
  (touch (string-append dir "/configuration.json")
         "{\"framework\": \"Pytorch\", \"task\": \"image-to-video\"}")
  (touch (string-append dir "/high_noise_model/config.json")
         "{\"_class_name\": \"WanModel\", \"model_type\": \"t2v\"}")
  (touch (string-append dir "/low_noise_model/config.json")
         "{\"_class_name\": \"WanModel\", \"model_type\": \"t2v\"}")
  (touch (string-append dir "/HighNoise/high.gguf") "x")
  (touch (string-append dir "/LowNoise/low.gguf") "x")
  (touch (string-append dir "/Wan2.1_VAE.pth") "x")
  (touch (string-append dir "/models_t5_umt5-xxl-enc-bf16.pth") "x")
  (touch (string-append dir "/google/umt5-xxl/tokenizer.json") "{}"))

(let ((a14b (string-append tmp "/arbitrary-name")))
  (make-a14b-dir a14b)
  (test-equal "a Wan2.2-T2V-A14B metadata directory is video"
    'video (detect-model-kind a14b)))

(let ((missing (string-append tmp "/a14b-missing-gguf")))
  (make-a14b-dir missing)
  (delete-file (string-append missing "/LowNoise/low.gguf"))
  (test-assert "an A14B directory missing an expert GGUF is refused"
    (equal? '(quit 1)
            (catch 'quit
              (lambda () (detect-model-kind missing) 'returned)
              (lambda args args)))))

(let ((wrong-low (string-append tmp "/a14b-wrong-low")))
  (make-a14b-dir wrong-low)
  (touch (string-append wrong-low "/low_noise_model/config.json")
         "{\"_class_name\": \"OtherModel\", \"model_type\": \"t2v\"}")
  (test-assert "an A14B directory with wrong low-noise metadata is refused"
    (equal? '(quit 1)
            (catch 'quit
              (lambda () (detect-model-kind wrong-low) 'returned)
              (lambda args args)))))

(let ((wrong (string-append tmp "/wrong-class")))
  (make-wan-dir wrong "OtherModel" "ti2v")
  (test-assert "wrong config metadata is refused instead of guessing"
    (equal? '(quit 1)
            (catch 'quit
              (lambda () (detect-model-kind wrong) 'returned)
              (lambda args args)))))

(let ((text (with-output-to-string (lambda () (help)))))
  (test-assert "the help text names the boom video command"
    (string-contains text "Usage: boom video"))
  (test-assert "the help text mentions both Wan2.2 model families"
    (and (string-contains text "TI2V-5B")
         (string-contains text "T2V-A14B")))
  (test-assert "the help text lists the generation options"
    (and (string-contains text "--model")
         (string-contains text "--prompt")
         (string-contains text "--negative")
         (string-contains text "--image")
         (string-contains text "--size")
         (string-contains text "--frames")
         (string-contains text "--steps")
         (string-contains text "--cfg")
         (string-contains text "--seed")
         (string-contains text "--quant")
         (string-contains text "--lora")
         (string-contains text "--lora-high")
         (string-contains text "--lora-low")
         (string-contains text "--lora-scale")
         (string-contains text "--step-cache")
         (string-contains text "--fast")
         (string-contains text "--out"))))

(test-assert "an invalid --step-cache value is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--step-cache" "bogus" "--out" "/tmp/x"))
              'returned)
            (lambda args args))))

(test-assert "--lora-scale requires --lora"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--lora-scale" "0.5" "--out" "/tmp/x"))
              'returned)
            (lambda args args))))

(test-assert "a non-finite --lora-scale is refused"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--lora" "/nonexistent.safetensors"
                     "--lora-scale" "nan" "--out" "/tmp/x"))
              'returned)
            (lambda args args))))

(test-assert "--lora-high and --lora-low must be paired"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--lora-high" "/nonexistent-high.safetensors"
                     "--out" "/tmp/x"))
              'returned)
            (lambda args args))))

(test-assert "--lora conflicts with --lora-high/--lora-low"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--lora" "/nonexistent-dir"
                     "--lora-high" "/nonexistent-high.safetensors"
                     "--lora-low" "/nonexistent-low.safetensors"
                     "--out" "/tmp/x"))
              'returned)
            (lambda args args))))

(test-assert "--fast conflicts with an explicit --step-cache"
  (equal? '(quit 1)
          (catch 'quit
            (lambda ()
              (run '("--model" "/nonexistent" "--prompt" "x"
                     "--step-cache" "balanced" "--fast" "--out" "/tmp/x"))
              'returned)
            (lambda args args))))

(rm-rf tmp)
(test-end "sonicboom-cli-video")
