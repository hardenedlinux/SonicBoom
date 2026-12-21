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

// Native Ming-3.0-TTS inference (Ming-3.0-tts-0.5B): Qwen2-0.5B LLM
// backbone with a continuous-latent autoregressive loop, an 8-layer DiT flow
// matching head (10 CFM steps, CFG 2.0), an 8-layer aggregator, and a 44.1 kHz
// Qwen2 decoder with ISTFT head. Optional speaker conditioning from a prompt
// WAV (CAM++ embedding via the native ONNX interpreter). All arithmetic is
// native CUDA; no Python runtime is involved.
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonicboom::model {

struct MingTtsOptions {
  std::string text;
  // Optional free-form style/voice description; stripped, omitted when blank.
  std::string instruct;
  // Optional reference speaker WAV path; enables speaker conditioning.
  std::string prompt_wav;
  // Target language name/code (e.g. "en", "english"); empty uses the default
  // prompt without a Target language line.
  std::string language = "en";
  uint64_t seed = 0;
  // 0 = use the model default (1000, capped by the 512-token cache budget).
  int64_t max_decode_steps = 0;
};

class MingTts {
 public:
  static std::unique_ptr<MingTts> load(const std::string& model_dir,
                                       std::string* error);
  ~MingTts();
  MingTts(const MingTts&) = delete;
  MingTts& operator=(const MingTts&) = delete;

  int sample_rate() const { return sample_rate_; }

  // Returns mono float PCM at sample_rate() (44.1 kHz), trailing silence
  // trimmed. Deterministic for a fixed seed.
  bool synthesize(const MingTtsOptions& options, std::vector<float>* wav,
                  std::string* error);

 private:
  struct Impl;
  explicit MingTts(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  int sample_rate_ = 44100;
};

// True when model_dir holds a Ming-3.0-TTS dense checkpoint (config.json
// architectures includes BailingMMNativeForConditionalGeneration and a
// model.safetensors).
bool is_ming_tts_model_dir(const std::string& model_dir);

}  // namespace sonicboom::model
