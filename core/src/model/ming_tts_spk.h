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

// Ming-3.0-TTS speaker conditioning on the CPU: WAV decode, torchaudio
// sinc_hann resampling to 16 kHz, Kaldi fbank(80) features, and the CAM++
// speaker encoder ONNX graph evaluated by a small native interpreter.
// No Python or ONNX runtime dependency.

#include <array>
#include <string>
#include <vector>

namespace sonicboom::model {

// Decode a RIFF/WAVE PCM/float file to mono float32 (multi-channel mean).
bool ming_read_wav_mono(const std::string& path, std::vector<float>* samples,
                        int* sample_rate, std::string* error);

// torchaudio.transforms.Resample(orig, 16000) sinc_interp_hann semantics.
bool ming_resample_16k(const float* in, size_t n, int orig_sr,
                       std::vector<float>* out, std::string* error);

// Kaldi fbank(80) on a 16 kHz mono waveform (dither=0, POVEY window).
bool ming_fbank80(const float* wav, size_t n, std::vector<float>* feats,
                  size_t* frames, std::string* error);

// Evaluates the CAM++ ONNX graph on normalized fbank features [frames,80]
// and returns the 192-d embedding.
bool ming_campplus_embed(const std::string& onnx_path,
                         const std::vector<float>& feats, size_t frames,
                         std::array<float, 192>* emb, std::string* error);

// Full prompt-WAV speaker embedding path (16 kHz resample + fbank + CAM++).
bool ming_speaker_embedding(const std::string& wav_path,
                            const std::string& onnx_path,
                            std::array<float, 192>* emb, std::string* error);

}  // namespace sonicboom::model
