// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

#pragma once

// Native Qwen3-TTS inference: the discrete multi-codebook talker LM
// (BF16 transformer + 5-layer code predictor) followed by the
// Qwen3-TTS-Tokenizer-12Hz non-DiT speech decoder (F32 causal conv/transconv
// stack with a sliding-window transformer and residual vector quantizer).
// All arithmetic is native CUDA; no Python runtime is involved.
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::model {

struct Qwen3TtsOptions {
  std::string text;
  // Built-in speaker name (e.g. "aiden"), or empty for no speaker slot.
  std::string speaker = "aiden";
  // Language name ("english", "chinese", ...) or "auto".
  std::string language = "english";
  // Optional free-form instruction text; wrapped in the assistant turn when
  // non-empty.
  std::string instruct;
  uint64_t seed = 0;
  // 0 = use generation_config.json max_new_tokens (8192).
  int64_t max_new_tokens = 0;
};

class Qwen3Tts {
 public:
  static std::unique_ptr<Qwen3Tts> load(const std::string& model_dir,
                                        std::string* error);
  ~Qwen3Tts();
  Qwen3Tts(const Qwen3Tts&) = delete;
  Qwen3Tts& operator=(const Qwen3Tts&) = delete;

  int sample_rate() const { return sample_rate_; }

  // Returns mono float PCM at sample_rate(). Deterministic for a fixed seed.
  bool synthesize(const Qwen3TtsOptions& options, std::vector<float>* wav,
                  std::string* error);

 private:
  struct Impl;
  explicit Qwen3Tts(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  int sample_rate_ = 24000;
};

// True when model_dir holds a Qwen3-TTS CustomVoice checkpoint (config.json
// model_type == "qwen3_tts" and a talker model.safetensors).
bool is_qwen3_tts_model_dir(const std::string& model_dir);

}  // namespace sonicboom::model
