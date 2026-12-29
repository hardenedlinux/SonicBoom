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

// End-to-end tests for the music generation pipeline (Stage A Looped
// Transformer planner + Stage B Flow-Matching DiT + Stage C 48 kHz stereo
// decoder), the external weights loader, and the boom_music_* C ABI.

#include <sonicboom/capi.h>
#include <sonicboom/model/looped_transformer.h>
#include <sonicboom/model/music_audio_decoder.h>
#include <sonicboom/model/music_dit.h>
#include <sonicboom/model/music_pipeline.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace sonicboom::model;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& what, const std::string& detail = {}) {
  if (!cond) {
    std::cerr << "FAIL: " << what;
    if (!detail.empty()) std::cerr << " (" << detail << ")";
    std::cerr << "\n";
    ++g_failures;
  } else {
    std::cout << "ok: " << what << "\n";
  }
}

const char* backend_name(MusicAudioBackend b) {
  switch (b) {
    case MusicAudioBackend::Cpu:
      return "cpu";
    case MusicAudioBackend::Cuda:
      return "cuda";
    case MusicAudioBackend::Vulkan:
      return "vulkan";
  }
  return "?";
}

bool backend_available(MusicAudioBackend b) {
  LoopedBackendKind lb = LoopedBackendKind::Cpu;
  if (b == MusicAudioBackend::Cuda) lb = LoopedBackendKind::Cuda;
  if (b == MusicAudioBackend::Vulkan) lb = LoopedBackendKind::Vulkan;
  return musicAudioBackendAvailable(b) && loopedBackendAvailable(lb);
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),
                              std::istreambuf_iterator<char>());
}

int16_t quantize(float v) {
  if (v > 1.0f) v = 1.0f;
  if (v < -1.0f) v = -1.0f;
  long s = std::lrintf(v * 32767.0f);
  if (s > 32767) s = 32767;
  if (s < -32768) s = -32768;
  return int16_t(s);
}

uint16_t rd16(const std::vector<uint8_t>& b, size_t o) {
  return uint16_t(b[o]) | (uint16_t(b[o + 1]) << 8);
}

uint32_t rd32(const std::vector<uint8_t>& b, size_t o) {
  return uint32_t(b[o]) | (uint32_t(b[o + 1]) << 8) |
         (uint32_t(b[o + 2]) << 16) | (uint32_t(b[o + 3]) << 24);
}

void check_wav_header(const std::vector<uint8_t>& b, uint64_t frames,
                      const std::string& what) {
  check(b.size() >= 44 && b[0] == 'R' && b[1] == 'I' && b[2] == 'F' &&
            b[3] == 'F' && b[8] == 'W' && b[9] == 'A' && b[10] == 'V' &&
            b[11] == 'E',
        what + ": RIFF/WAVE header");
  if (b.size() < 44) return;
  check(rd16(b, 22) == 2, what + ": stereo channels");
  check(rd32(b, 24) == kMusicSampleRate, what + ": 48 kHz sample rate");
  check(rd16(b, 34) == 16, what + ": 16-bit PCM");
  check(rd32(b, 40) == frames * 4, what + ": data byte count");
  check(b.size() == 44 + frames * 4, what + ": file size matches frames");
}

// ---------------------------------------------------------------- external
// Safetensors fixture writer for loader round-trip tests.

struct TensorEntry {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<float> data;
};

void add_entry(std::vector<TensorEntry>* out, const std::string& name,
               std::vector<uint64_t> shape, const std::vector<float>& data) {
  out->push_back({name, std::move(shape), data});
}

std::vector<uint8_t> write_safetensors(
    const std::vector<TensorEntry>& tensors) {
  std::string header = "{";
  uint64_t offset = 0;
  bool first = true;
  std::vector<uint8_t> payload;
  for (const auto& t : tensors) {
    if (!first) header += ",";
    first = false;
    header += "\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i) header += ",";
      header += std::to_string(t.shape[i]);
    }
    uint64_t bytes = uint64_t(t.data.size()) * sizeof(float);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(t.data.data());
    payload.insert(payload.end(), p, p + bytes);
  }
  header += "}";
  std::vector<uint8_t> out;
  uint64_t hlen = header.size();
  for (int i = 0; i < 8; ++i) out.push_back(uint8_t((hlen >> (8 * i)) & 0xff));
  out.insert(out.end(), header.begin(), header.end());
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

std::vector<TensorEntry> flatten_weights(const MusicPipelineWeights& w) {
  std::vector<TensorEntry> t;
  const auto& g = w.geometry;
  const uint32_t H = g.hidden;
  const uint32_t F = g.ffn_dim;
  const uint32_t C = 2 * g.gdn_key_heads * g.gdn_head_dim +
                     g.gdn_value_heads * g.gdn_head_dim;
  add_entry(&t, "planner.embed", {w.vocab_size, H}, w.planner_embed);
  add_entry(&t, "planner.proj", {w.dit_config.cond_dim, H}, w.planner_proj);
  for (size_t i = 0; i < w.loop_weights.layers.size(); ++i) {
    const auto& lw = w.loop_weights.layers[i];
    const std::string p = "loop.layers." + std::to_string(i) + ".";
    add_entry(&t, p + "attn_norm", {H}, lw.attn_norm);
    add_entry(&t, p + "ffn_norm", {H}, lw.ffn_norm);
    if (lw.shape.kind == LoopedLayerKind::FullAttention) {
      add_entry(&t, p + "wq", {H, H}, lw.wq);
      add_entry(&t, p + "wk", {H, H}, lw.wk);
      add_entry(&t, p + "wv", {H, H}, lw.wv);
      add_entry(&t, p + "wo", {H, H}, lw.wo);
    } else {
      add_entry(&t, p + "wqkv", {C, H}, lw.wqkv);
      add_entry(&t, p + "w_beta", {g.gdn_value_heads, H}, lw.w_beta);
      add_entry(&t, p + "w_alpha", {g.gdn_value_heads, H}, lw.w_alpha);
      add_entry(&t, p + "gdn_out", {H, uint64_t(g.gdn_value_heads) * g.gdn_head_dim},
                lw.gdn_out);
      add_entry(&t, p + "gdn_conv", {uint64_t(C) * g.gdn_kernel}, lw.gdn_conv);
      add_entry(&t, p + "gdn_dt", {g.gdn_value_heads}, lw.gdn_dt);
      add_entry(&t, p + "gdn_a", {g.gdn_value_heads}, lw.gdn_a);
    }
    add_entry(&t, p + "w_gate", {F, H}, lw.w_gate);
    add_entry(&t, p + "w_up", {F, H}, lw.w_up);
    add_entry(&t, p + "w_down", {H, F}, lw.w_down);
  }
  const auto& dc = w.dit_config;
  const uint32_t DL = dc.latent_channels;
  const uint32_t DD = dc.hidden_size;
  const uint32_t DF = dc.ffn_dim;
  add_entry(&t, "dit.x_proj", {DD, DL}, w.dit_weights.x_proj);
  add_entry(&t, "dit.cond_proj", {DD, dc.cond_dim}, w.dit_weights.cond_proj);
  add_entry(&t, "dit.time_w1", {DD, dc.time_dim}, w.dit_weights.time_w1);
  add_entry(&t, "dit.time_w2", {DD, DD}, w.dit_weights.time_w2);
  add_entry(&t, "dit.out_norm", {DD}, w.dit_weights.out_norm);
  add_entry(&t, "dit.out_proj", {DL, DD}, w.dit_weights.out_proj);
  for (size_t i = 0; i < w.dit_weights.layers.size(); ++i) {
    const auto& l = w.dit_weights.layers[i];
    const std::string p = "dit.layers." + std::to_string(i) + ".";
    add_entry(&t, p + "norm1", {DD}, l.norm1);
    add_entry(&t, p + "wqkv", {3 * uint64_t(DD), DD}, l.wqkv);
    add_entry(&t, p + "wo", {DD, DD}, l.wo);
    add_entry(&t, p + "norm2", {DD}, l.norm2);
    add_entry(&t, p + "w_gate", {DF, DD}, l.w_gate);
    add_entry(&t, p + "w_up", {DF, DD}, l.w_up);
    add_entry(&t, p + "w_down", {DD, DF}, l.w_down);
  }
  const auto& dw = w.decoder_weights;
  add_entry(&t, "decoder.conv_weight", {128, 3, 128}, dw.conv_weight);
  add_entry(&t, "decoder.conv_bias", {128}, dw.conv_bias);
  add_entry(&t, "decoder.head_l_weight",
            {kMusicSpectrumStride, 128}, dw.head_l_weight);
  add_entry(&t, "decoder.head_l_bias", {kMusicSpectrumStride},
            dw.head_l_bias);
  add_entry(&t, "decoder.head_r_weight",
            {kMusicSpectrumStride, 128}, dw.head_r_weight);
  add_entry(&t, "decoder.head_r_bias", {kMusicSpectrumStride},
            dw.head_r_bias);
  return t;
}

void write_config_json(const std::filesystem::path& dir,
                       const MusicPipelineConfig& cfg) {
  std::ofstream f(dir / "config.json", std::ios::binary | std::ios::trunc);
  f << "{\n"
    << "  \"hidden_size\": " << cfg.geometry.hidden << ",\n"
    << "  \"prelude_layers\": " << cfg.loop.prelude_layers << ",\n"
    << "  \"recurrent_layers\": " << cfg.loop.recurrent_layers << ",\n"
    << "  \"coda_layers\": " << cfg.loop.coda_layers << ",\n"
    << "  \"num_passes\": " << cfg.loop.num_passes << ",\n"
    << "  \"input_write_alpha\": " << cfg.loop.input_write_alpha << ",\n"
    << "  \"ffn_dim\": " << cfg.geometry.ffn_dim << ",\n"
    << "  \"attn_heads\": " << cfg.geometry.attn_heads << ",\n"
    << "  \"attn_head_dim\": " << cfg.geometry.attn_head_dim << ",\n"
    << "  \"gdn_key_heads\": " << cfg.geometry.gdn_key_heads << ",\n"
    << "  \"gdn_value_heads\": " << cfg.geometry.gdn_value_heads << ",\n"
    << "  \"gdn_head_dim\": " << cfg.geometry.gdn_head_dim << ",\n"
    << "  \"gdn_kernel\": " << cfg.geometry.gdn_kernel << ",\n"
    << "  \"rms_eps\": " << cfg.geometry.rms_eps << ",\n"
    << "  \"vocab_size\": " << cfg.vocab_size << ",\n"
    << "  \"latent_channels\": " << cfg.dit.latent_channels << ",\n"
    << "  \"dit_hidden_size\": " << cfg.dit.hidden_size << ",\n"
    << "  \"dit_num_layers\": " << cfg.dit.num_layers << ",\n"
    << "  \"dit_num_heads\": " << cfg.dit.num_heads << ",\n"
    << "  \"dit_head_dim\": " << cfg.dit.head_dim << ",\n"
    << "  \"dit_ffn_dim\": " << cfg.dit.ffn_dim << ",\n"
    << "  \"dit_cond_dim\": " << cfg.dit.cond_dim << ",\n"
    << "  \"dit_time_dim\": " << cfg.dit.time_dim << ",\n"
    << "  \"dit_max_window_frames\": " << cfg.dit.max_window_frames << ",\n"
    << "  \"dit_rms_eps\": " << cfg.dit.rms_eps << "\n"
    << "}\n";
}

void test_external_loader(const std::filesystem::path& tmp) {
  const std::string missing = (tmp / "does-not-exist").string();
  auto bad = loadMusicPipelineWeights(missing);
  check(!bad.has_value(), "loader rejects missing model directory");

  auto empty_dir = tmp / "empty-model";
  std::filesystem::create_directories(empty_dir);
  auto bad2 = loadMusicPipelineWeights(empty_dir.string());
  check(!bad2.has_value(), "loader rejects directory without config.json");

  auto cfg = makeMusicSmokeConfig();
  cfg.synthetic_weights = true;
  auto w_expected = makeSyntheticMusicPipelineWeights(cfg, 0xabcdef12ull);
  check(w_expected.has_value(), "synthetic pipeline weights generate");
  if (!w_expected) return;

  auto fixture = tmp / "external-model";
  std::filesystem::create_directories(fixture);
  write_config_json(fixture, cfg);
  auto flat = flatten_weights(*w_expected);
  auto st_bytes = write_safetensors(flat);
  {
    std::ofstream f(fixture / "model.safetensors",
                    std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(st_bytes.data()),
            std::streamsize(st_bytes.size()));
  }
  auto loaded = loadMusicPipelineWeights(fixture.string());
  check(loaded.has_value(), "loader loads external safetensors fixture",
        loaded ? "" : loaded.error());
  if (loaded) {
    check(loaded->geometry.hidden == cfg.geometry.hidden,
          "loader preserves hidden_size");
    check(loaded->loop_weights.layers.size() ==
              cfg.loop.physicalWeightLayers(),
          "loader reads every physical loop layer");
    check(loaded->planner_embed.size() ==
              size_t(cfg.vocab_size) * cfg.geometry.hidden,
          "loader reads planner embedding shape");
    check(loaded->planner_embed == w_expected->planner_embed,
          "loader reads planner embedding values");
    bool kinds_match = true;
    for (size_t i = 0; i < loaded->loop_weights.layers.size(); ++i)
      kinds_match = kinds_match &&
                    loaded->loop_weights.layers[i].shape.kind ==
                        w_expected->loop_weights.layers[i].shape.kind;
    check(kinds_match, "loader infers loop layer kinds from tensor names");

    MusicPipelineConfig ecfg = makeMusicSmokeConfig();
    ecfg.synthetic_weights = false;
    ecfg.model_dir = fixture.string();
    ecfg.steps = 2;
    auto pipe = MusicPipeline::create(ecfg);
    check(pipe.has_value(), "pipeline creates from external weights",
          pipe ? "" : pipe.error());
    if (pipe) {
      MusicRequest req;
      req.prompt = "external fixture";
      req.duration_sec = 0.2;
      req.steps = 2;
      req.seed = 7;
      MusicGenStats stats;
      std::string err;
      std::string out = (tmp / "external.wav").string();
      bool ok = (*pipe)->generateWav(req, out, &stats, &err);
      check(ok, "external-weight pipeline generates WAV", err);
      if (ok) {
        auto bytes = read_file(out);
        check_wav_header(bytes, stats.sample_frames, "external wav");
      }
    }
  }

  // Corrupt shape: config claims hidden 128 while tensors are hidden 64.
  auto corrupt = tmp / "corrupt-model";
  std::filesystem::create_directories(corrupt);
  auto ccfg = makeMusicSmokeConfig();
  ccfg.geometry.hidden = 128;
  ccfg.geometry.attn_heads = 4;
  ccfg.geometry.attn_head_dim = 32;
  ccfg.geometry.gdn_value_heads = 4;
  write_config_json(corrupt, ccfg);
  {
    std::ofstream f(corrupt / "model.safetensors",
                    std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(st_bytes.data()),
            std::streamsize(st_bytes.size()));
  }
  auto bad3 = loadMusicPipelineWeights(corrupt.string());
  check(!bad3.has_value(), "loader rejects mismatched tensor shapes");
}

// ------------------------------------------------------------ pipeline core

void test_passes_and_effective_layers(const std::filesystem::path& tmp) {
  for (uint32_t passes = 1; passes <= 3; ++passes) {
    auto cfg = makeMusicSmokeConfig();
    cfg.synthetic_weights = true;
    cfg.loop.num_passes = passes;
    cfg.steps = 1;
    auto pipe = MusicPipeline::create(cfg);
    check(pipe.has_value(), "passes=" + std::to_string(passes) + " create",
          pipe ? "" : pipe.error());
    if (!pipe) continue;
    MusicRequest req;
    req.prompt = "loop test";
    req.duration_sec = 0.2;
    req.steps = 1;
    req.seed = 11;
    MusicGenStats stats;
    std::string err;
    std::string out =
        (tmp / ("passes-" + std::to_string(passes) + ".wav")).string();
    bool ok = (*pipe)->generateWav(req, out, &stats, &err);
    check(ok, "passes=" + std::to_string(passes) + " generate", err);
    if (!ok) continue;
    check(stats.loop_passes == passes,
          "passes=" + std::to_string(passes) + " stats.loop_passes");
    check(stats.physical_layers == 24,
          "passes=" + std::to_string(passes) + " physical_layers == 24");
    check(stats.effective_layers == 8 + 8 * passes + 8,
          "passes=" + std::to_string(passes) +
              " effective_layers == 8 + 8R + 8");
    // 8 + 8*R + 8 = 24, 32, 40 for R = 1, 2, 3.
    check(stats.effective_layers == 24 + 8 * (passes - 1),
          "passes=" + std::to_string(passes) + " effective_layers 24/32/40");
  }
}

void test_streaming_and_determinism(const std::filesystem::path& tmp) {
  auto cfg = makeMusicSmokeConfig();
  cfg.synthetic_weights = true;
  cfg.steps = 2;
  auto pipe = MusicPipeline::create(cfg);
  check(pipe.has_value(), "smoke pipeline create", pipe ? "" : pipe.error());
  if (!pipe) return;

  MusicRequest req;
  req.prompt = "a bright synth motif";
  req.lyrics = "la la";
  req.abc = "X:1\nK:C\nCDEF|";
  req.duration_sec = 1.0;
  req.steps = 2;
  req.seed = 42;

  const std::string wav1 = (tmp / "steady-1.wav").string();
  const std::string wav2 = (tmp / "steady-2.wav").string();
  MusicGenStats st1;
  std::string err;
  bool ok1 = (*pipe)->generateWav(req, wav1, &st1, &err);
  check(ok1, "smoke generateWav #1", err);
  if (!ok1) return;
  bool ok2 = (*pipe)->generateWav(req, wav2, &st1, &err);
  check(ok2, "smoke generateWav #2", err);
  if (!ok2) return;

  auto b1 = read_file(wav1);
  auto b2 = read_file(wav2);
  check(b1.size() == b2.size() && !b1.empty() && b1 == b2,
        "same seed produces byte-identical WAV");
  check(b1.size() == 44 + size_t(25) * kMusicSamplesPerFrame * 4,
        "1.0 s WAV has 25 latent frames");
  check_wav_header(b1, 25ull * kMusicSamplesPerFrame, "smoke wav");
  check(st1.loop_passes == 2 && st1.effective_layers == 32 &&
            st1.physical_layers == 24,
        "smoke stats passes/effective/physical layers");
  check(st1.sample_frames == 25ull * kMusicSamplesPerFrame,
        "smoke stats sample_frames");
  check(std::fabs(st1.audio_duration_s - 1.0) < 1e-9,
        "smoke stats audio_duration_s");
  check(st1.total_ms > 0.0 && st1.ttfa_ms >= 0.0 &&
            st1.ttfa_ms <= st1.total_ms + 1.0,
        "smoke stats timing ordering");
  check(std::fabs(st1.rtf - (st1.total_ms / 1000.0) / st1.audio_duration_s) <
            1e-9,
        "smoke stats rtf definition");
  check(st1.backend == MusicAudioBackend::Cpu, "smoke stats backend cpu");

  MusicRequest diff = req;
  diff.seed = 43;
  const std::string wav3 = (tmp / "steady-3.wav").string();
  bool ok3 = (*pipe)->generateWav(diff, wav3, &st1, &err);
  check(ok3, "different seed generate", err);
  if (ok3) {
    auto b3 = read_file(wav3);
    check(!(b3 == b1), "different seed produces a different WAV");
  }

  // Streaming callback collects float PCM; quantize and compare to WAV data.
  struct Collect {
    std::vector<float> pcm;
    size_t chunks = 0;
  } col;
  auto cb = [](const float* pcm, size_t frames, void* user) {
    auto* c = static_cast<Collect*>(user);
    c->pcm.insert(c->pcm.end(), pcm, pcm + frames * 2);
    ++c->chunks;
  };
  MusicGenStats st_stream;
  std::string serr;
  bool sok = (*pipe)->generate(req, cb, &col, &st_stream, &serr);
  check(sok, "stream generate", serr);
  if (sok) {
    check(col.chunks >= 1, "stream delivered at least one chunk");
    check(col.pcm.size() * 2 == b1.size() - 44,
          "stream PCM matches WAV data length");
    if (col.pcm.size() * 2 == b1.size() - 44) {
      std::vector<uint8_t> q(col.pcm.size() * 2);
      for (size_t i = 0; i < col.pcm.size(); ++i) {
        int16_t s = quantize(col.pcm[i]);
        std::memcpy(q.data() + i * 2, &s, 2);
      }
      bool same = std::memcmp(q.data(), b1.data() + 44, q.size()) == 0;
      check(same, "stream callback PCM16 matches WAV writer bytes");
      check(st_stream.ttfa_ms >= 0.0 && st_stream.ttfa_ms <= st_stream.total_ms,
            "stream stats ttfa <= total");
    }
  }
}

void test_overlap_windows(const std::filesystem::path& tmp) {
  auto cfg = makeMusicSmokeConfig();
  cfg.synthetic_weights = true;
  cfg.steps = 1;
  auto pipe = MusicPipeline::create(cfg);
  check(pipe.has_value(), "overlap pipeline create", pipe ? "" : pipe.error());
  if (!pipe) return;
  MusicRequest req;
  req.prompt = "long window";
  req.duration_sec = 31.72;  // 793 frames: 768 + 25? final must exceed 256;
                             // 793-512=281 > 256 final overlap.
  req.steps = 1;
  req.seed = 5;
  MusicGenStats stats;
  std::string err;
  std::string out = (tmp / "overlap.wav").string();
  bool ok = (*pipe)->generateWav(req, out, &stats, &err);
  check(ok, "multi-window (>30.72 s) generate", err);
  if (!ok) return;
  check(stats.sample_frames == 793ull * kMusicSamplesPerFrame,
        "multi-window stats sample_frames");
  check(std::fabs(stats.audio_duration_s - 31.72) < 1e-9,
        "multi-window audio_duration_s");
  auto bytes = read_file(out);
  check_wav_header(bytes, 793ull * kMusicSamplesPerFrame, "overlap wav");
  check(bytes.size() > 44, "multi-window WAV non-empty");
}

void test_solvers_and_cfg(const std::filesystem::path& tmp) {
  auto cfg = makeMusicSmokeConfig();
  cfg.synthetic_weights = true;
  cfg.steps = 2;
  cfg.solver = MusicOdeSolver::Euler;
  auto pipe = MusicPipeline::create(cfg);
  check(pipe.has_value(), "euler/cfg pipeline create",
        pipe ? "" : pipe.error());
  if (!pipe) return;
  MusicRequest req;
  req.prompt = "solver";
  req.duration_sec = 0.2;
  req.steps = 2;
  req.seed = 3;
  req.solver = MusicOdeSolver::Euler;
  std::string err;
  MusicGenStats st_e;
  std::string euler_wav = (tmp / "euler.wav").string();
  check((*pipe)->generateWav(req, euler_wav, &st_e, &err), "euler generate",
        err);
  req.solver = MusicOdeSolver::Midpoint;
  MusicGenStats st_m;
  std::string mid_wav = (tmp / "midpoint.wav").string();
  check((*pipe)->generateWav(req, mid_wav, &st_m, &err), "midpoint generate",
        err);
  check(read_file(euler_wav) != read_file(mid_wav),
        "Euler and midpoint produce different outputs");

  req.cfg_strength = 1.5f;
  req.negative_prompt = "harsh noise";
  MusicGenStats st_cfg;
  std::string cfg_wav = (tmp / "cfg.wav").string();
  check((*pipe)->generateWav(req, cfg_wav, &st_cfg, &err), "CFG generate", err);
  check(read_file(cfg_wav) != read_file(mid_wav),
        "CFG guidance changes the output");
}

// --------------------------------------------------------------- C API tests

boom_music_config_t make_c_config(int32_t backend) {
  boom_music_config_t c;
  std::memset(&c, 0, sizeof(c));
  c.struct_size = sizeof(c);
  c.model_dir = nullptr;
  c.synthetic_seed = 0;
  c.backend = backend;
  c.synthetic_smoke = 1;
  c.passes = 2;
  c.steps = 2;
  c.cfg_strength = 1.0f;
  c.solver = 1;  // midpoint
  c.real_shape = 0;
  return c;
}

boom_music_request_t make_c_request() {
  boom_music_request_t r;
  std::memset(&r, 0, sizeof(r));
  r.struct_size = sizeof(r);
  r.prompt = "capi music";
  r.duration_sec = 0.2;
  r.seed = 42;
  r.steps = 2;
  r.cfg_strength = 0.0f;
  r.solver = 0;
  return r;
}

void test_capi_invalid_configs() {
  boom_music_config_t cfg = make_c_config(0);
  cfg.passes = 0;
  boom_music_session_t* s = nullptr;
  boom_error* err = nullptr;
  boom_status st = boom_music_create(&cfg, &s, &err);
  check(st != BOOM_OK, "C API rejects passes=0");
  check(s == nullptr, "C API leaves session NULL on passes=0");
  if (err) {
    check(std::string(boom_error_message(err)).size() > 0,
          "C API reports a message for passes=0");
    boom_error_free(err);
    err = nullptr;
  }

  cfg.passes = 4;
  st = boom_music_create(&cfg, &s, &err);
  check(st != BOOM_OK, "C API rejects passes=4");
  if (err) {
    boom_error_free(err);
    err = nullptr;
  }

  cfg = make_c_config(0);
  cfg.synthetic_smoke = 0;
  cfg.model_dir = nullptr;
  st = boom_music_create(&cfg, &s, &err);
  check(st != BOOM_OK, "C API rejects missing model_dir without synthetic");
  if (err) {
    boom_error_free(err);
    err = nullptr;
  }

  cfg = make_c_config(0);
  cfg.synthetic_smoke = 0;
  cfg.model_dir = "/nonexistent/ace-music";
  st = boom_music_create(&cfg, &s, &err);
  check(st != BOOM_OK, "C API rejects nonexistent model_dir");
  if (err) {
    boom_error_free(err);
    err = nullptr;
  }

  cfg = make_c_config(0);
  cfg.backend = 9;
  st = boom_music_create(&cfg, &s, &err);
  check(st != BOOM_OK, "C API rejects invalid backend selector");
  if (err) boom_error_free(err);
}

void test_capi_determinism(const std::filesystem::path& tmp) {
  struct BackendCase {
    const char* name;
    int32_t code;
    MusicAudioBackend backend;
  };
  const BackendCase cases[] = {
      {"cpu", 0, MusicAudioBackend::Cpu},
      {"cuda", 1, MusicAudioBackend::Cuda},
      {"vulkan", 2, MusicAudioBackend::Vulkan},
  };
  for (const auto& bc : cases) {
    if (!backend_available(bc.backend)) {
      std::cout << "skip: " << bc.name << " music backend unavailable\n";
      continue;
    }
    boom_music_config_t cfg = make_c_config(bc.code);
    boom_music_session_t* s = nullptr;
    boom_error* err = nullptr;
    boom_status st = boom_music_create(&cfg, &s, &err);
    check(st == BOOM_OK && s != nullptr,
          std::string("C API create ") + bc.name,
          err ? boom_error_message(err) : "");
    if (err) err = (boom_error_free(err), nullptr);
    if (st != BOOM_OK || !s) continue;

    boom_music_request_t req = make_c_request();
    const std::string w1 = (tmp / (std::string("capi-") + bc.name + "-1.wav")).string();
    const std::string w2 = (tmp / (std::string("capi-") + bc.name + "-2.wav")).string();
    st = boom_music_generate_wav(s, &req, w1.c_str(), &err);
    check(st == BOOM_OK, std::string("C API generate ") + bc.name,
          err ? boom_error_message(err) : "");
    if (err) err = (boom_error_free(err), nullptr);
    if (st != BOOM_OK) {
      boom_music_destroy(s);
      continue;
    }
    boom_music_stats_t stats;
    std::memset(&stats, 0, sizeof(stats));
    stats.struct_size = sizeof(stats);
    st = boom_music_get_stats(s, &stats, &err);
    check(st == BOOM_OK, std::string("C API get_stats ") + bc.name);
    if (err) err = (boom_error_free(err), nullptr);
    std::string sha1 = stats.wav_sha256;
    check(sha1.size() == 64, std::string("C API wav_sha256 ") + bc.name);
    check(stats.backend == bc.code,
          std::string("C API backend field ") + bc.name);
    check(stats.loop_passes == 2 && stats.effective_layers == 32 &&
              stats.physical_layers == 24,
          std::string("C API loop stats ") + bc.name);
    check(std::fabs(stats.audio_duration_s - 0.2) < 1e-9,
          std::string("C API audio duration ") + bc.name);
    check(std::fabs(stats.rtf - (stats.total_ms / 1000.0) /
                                 stats.audio_duration_s) < 1e-9,
          std::string("C API rtf ") + bc.name);

    st = boom_music_generate_wav(s, &req, w2.c_str(), &err);
    check(st == BOOM_OK, std::string("C API generate #2 ") + bc.name,
          err ? boom_error_message(err) : "");
    if (err) err = (boom_error_free(err), nullptr);
    boom_music_stats_t stats2;
    std::memset(&stats2, 0, sizeof(stats2));
    stats2.struct_size = sizeof(stats2);
    boom_music_get_stats(s, &stats2, &err);
    if (err) boom_error_free(err);
    std::string sha2 = stats2.wav_sha256;
    check(!sha1.empty() && sha1 == sha2,
          std::string("C API same-seed WAV SHA-256 identical on ") + bc.name);
    auto f1 = read_file(w1);
    auto f2 = read_file(w2);
    check(f1.size() == f2.size() && !f1.empty() && f1 == f2,
          std::string("C API same-seed WAV bytes identical on ") + bc.name);
    check_wav_header(f1, 5ull * kMusicSamplesPerFrame,
                     std::string("capi wav ") + bc.name);
    boom_music_destroy(s);
  }
}

void test_capi_stream(const std::filesystem::path& tmp) {
  boom_music_config_t cfg = make_c_config(0);
  boom_music_session_t* s = nullptr;
  boom_error* err = nullptr;
  boom_status st = boom_music_create(&cfg, &s, &err);
  check(st == BOOM_OK && s != nullptr, "C API stream create",
        err ? boom_error_message(err) : "");
  if (err) boom_error_free(err);
  if (st != BOOM_OK || !s) return;

  boom_music_request_t req = make_c_request();
  const std::string wav = (tmp / "capi-stream-ref.wav").string();
  st = boom_music_generate_wav(s, &req, wav.c_str(), &err);
  check(st == BOOM_OK, "C API stream reference wav",
        err ? boom_error_message(err) : "");
  if (err) err = (boom_error_free(err), nullptr);

  struct StreamCtx {
    std::vector<float> pcm;
    size_t frames = 0;
  } ctx;
  auto cb = [](const float* pcm, size_t frames, void* user) {
    auto* c = static_cast<StreamCtx*>(user);
    c->pcm.insert(c->pcm.end(), pcm, pcm + frames * 2);
    c->frames += frames;
  };
  st = boom_music_generate_stream(s, &req, cb, &ctx, &err);
  check(st == BOOM_OK, "C API generate_stream",
        err ? boom_error_message(err) : "");
  if (err) err = (boom_error_free(err), nullptr);
  auto ref = read_file(wav);
  check(ctx.frames == 5ull * kMusicSamplesPerFrame,
        "C API stream sample_frames");
  if (ctx.pcm.size() * 2 == ref.size() - 44 && ref.size() >= 44) {
    std::vector<uint8_t> q(ctx.pcm.size() * 2);
    for (size_t i = 0; i < ctx.pcm.size(); ++i) {
      int16_t v = quantize(ctx.pcm[i]);
      std::memcpy(q.data() + i * 2, &v, 2);
    }
    check(std::memcmp(q.data(), ref.data() + 44, q.size()) == 0,
          "C API stream PCM matches WAV writer bytes");
  }
  boom_music_stats_t stats;
  std::memset(&stats, 0, sizeof(stats));
  stats.struct_size = sizeof(stats);
  st = boom_music_get_stats(s, &stats, &err);
  if (err) boom_error_free(err);
  check(st == BOOM_OK && stats.wav_sha256[0] == '\0',
        "C API stats clear wav_sha256 after stream");
  boom_music_destroy(s);
}

}  // namespace

int main() {
  const std::filesystem::path tmp =
      std::filesystem::temp_directory_path() /
      ("sb-test-music-" + std::to_string(getpid()));
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  std::filesystem::create_directories(tmp, ec);

  test_external_loader(tmp);
  test_passes_and_effective_layers(tmp);
  test_streaming_and_determinism(tmp);
  test_overlap_windows(tmp);
  test_solvers_and_cfg(tmp);
  test_capi_invalid_configs();
  test_capi_determinism(tmp);
  test_capi_stream(tmp);

  std::filesystem::remove_all(tmp, ec);
  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "all music pipeline tests passed\n";
  return 0;
}
