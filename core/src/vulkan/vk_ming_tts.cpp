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

// Portable Vulkan Ming-3.0-TTS executor. Mirrors the CUDA backend host
// orchestration (Qwen2 LLM backbone, 10-step CFM/DiT flow head, aggregator,
// 44.1 kHz decoder with ISTFT) using the portable TTS/vocoder compute shaders.
// No Vulkan headers leak outside this translation unit.

#include "vk_ming_tts.h"

#include "vk_tts_ops.h"

#include "model/ming_tts_spk.h"

#include <sonicboom/safetensors/reader.h>
#include <sonicboom/vocab/vocab.h>

#include "../safetensors/json.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::vulkan {
namespace {

namespace fs = std::filesystem;
using sonicboom::safetensors::DType;
using sonicboom::safetensors::Reader;
using sonicboom::safetensors::TensorInfo;
using sonicboom::safetensors::detail::JsonValue;
using sonicboom::safetensors::detail::parse_json;
using sonicboom::model::MingTtsOptions;

constexpr int kMaxCacheLen = 512;
constexpr int kCfmSteps = 10;
constexpr float kEps = 1e-6f;
constexpr float kRopeTheta = 1e6f;
constexpr float kCfgScale = 2.0f;
constexpr float kAttentionScale = 0.125f;  // 1/sqrt(64)
constexpr int kSpeakerDim = 192;
constexpr int kHidden = 896;
constexpr int kLlmLayers = 24;
constexpr int kLlmHeads = 14;
constexpr int kLlmKvHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kKvDim = kLlmKvHeads * kHeadDim;
constexpr int kVocab = 151936;
constexpr int kDecoderLayers = 24;
constexpr int kDecoderWindow = 64;
constexpr int kDitHidden = 1024;
constexpr int kDitInter = 4096;
constexpr int kDitHeads = 16;
constexpr int kDitLayers = 8;
constexpr int kAggLayers = 8;
constexpr int kAggHeads = kDitHeads;
constexpr int kAggHidden = kDitHidden;
constexpr int kAggInter = kDitInter;
constexpr int kLatentDim = 64;
constexpr int kOutputDim = 882;
constexpr int kHeadDimModel = 1024;
constexpr int kSampleRate = 44100;

// Pinned Ming tokenizer contract (DENSE_TOKEN_IDS).
constexpr int32_t kIdEndOfText = 151643;
constexpr int32_t kIdImStart = 151644;
constexpr int32_t kIdImEnd = 151645;
constexpr int32_t kIdVisionStart = 151652;
constexpr int32_t kIdVisionEnd = 151653;
constexpr int32_t kIdVisionPad = 151654;
constexpr int32_t kIdAudioPatch = 151705;
constexpr int32_t kIdAudio = 151706;

const char* const kSystemPrefix =
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
const char* const kUserPrefix = "<|im_start|>user\n";
const char* const kUserSuffix = "<|im_end|>\n";
const char* const kAssistantPrefix = "<|im_start|>assistant\n";
const char* const kSpeakerStartTok = "<|vision_start|>";
const char* const kSpeakerPadTok = "<|vision_pad|>";
const char* const kSpeakerEndTok = "<|vision_end|>\n";
const char* const kInstructionEos = "<|im_end|>";
const char* const kTextInputPrefix = " Text input:\n";
const char* const kAudioStart = "<audio>";
const char* const kDefaultTtsPrompt =
    "Please generate speech based on the following description.\n";

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

inline float bf_to_f32_h(uint16_t h) {
  return TtsOps::bf16_bits_to_f32(h);
}
inline uint16_t f32_to_bf_h(float f) {
  return TtsOps::f32_to_bf16_bits(f);
}

struct BfEntry {
  TtsBuf* buf = nullptr;
  std::vector<uint64_t> shape;
};

struct QwenLayerW {
  VkDeviceBuffer* in_ln = nullptr;
  VkDeviceBuffer* post_ln = nullptr;
  VkDeviceBuffer* q_w = nullptr;
  VkDeviceBuffer* q_b = nullptr;
  VkDeviceBuffer* k_w = nullptr;
  VkDeviceBuffer* k_b = nullptr;
  VkDeviceBuffer* v_w = nullptr;
  VkDeviceBuffer* v_b = nullptr;
  VkDeviceBuffer* o_w = nullptr;
  VkDeviceBuffer* gate_w = nullptr;
  VkDeviceBuffer* up_w = nullptr;
  VkDeviceBuffer* down_w = nullptr;
};

struct QwenW {
  VkDeviceBuffer* embed = nullptr;
  VkDeviceBuffer* final_norm = nullptr;
  std::vector<QwenLayerW> l;
};

struct DitBlockW {
  VkDeviceBuffer* norm1 = nullptr;
  VkDeviceBuffer* norm2 = nullptr;
  VkDeviceBuffer* q_w = nullptr;
  VkDeviceBuffer* q_b = nullptr;
  VkDeviceBuffer* k_w = nullptr;
  VkDeviceBuffer* k_b = nullptr;
  VkDeviceBuffer* v_w = nullptr;
  VkDeviceBuffer* v_b = nullptr;
  VkDeviceBuffer* o_w = nullptr;
  VkDeviceBuffer* o_b = nullptr;
  VkDeviceBuffer* ff0_w = nullptr;
  VkDeviceBuffer* ff0_b = nullptr;
  VkDeviceBuffer* ff2_w = nullptr;
  VkDeviceBuffer* ff2_b = nullptr;
};

struct DitW {
  VkDeviceBuffer* x_w = nullptr;
  VkDeviceBuffer* x_b = nullptr;
  VkDeviceBuffer* c_w = nullptr;
  VkDeviceBuffer* c_b = nullptr;
  VkDeviceBuffer* t0_w = nullptr;
  VkDeviceBuffer* t0_b = nullptr;
  VkDeviceBuffer* t2_w = nullptr;
  VkDeviceBuffer* t2_b = nullptr;
  VkDeviceBuffer* final_norm = nullptr;
  VkDeviceBuffer* final_w = nullptr;
  VkDeviceBuffer* final_b = nullptr;
  VkDeviceBuffer* inv_freq = nullptr;
  std::vector<DitBlockW> l;
};

struct AggW {
  VkDeviceBuffer* word_embedder = nullptr;  // [1, 1024]
  VkDeviceBuffer* x_w = nullptr;
  VkDeviceBuffer* x_b = nullptr;
  VkDeviceBuffer* final_norm = nullptr;
  VkDeviceBuffer* final_w = nullptr;
  VkDeviceBuffer* final_b = nullptr;
  VkDeviceBuffer* inv_freq = nullptr;
  std::vector<DitBlockW> l;
};

struct Config {
  int sample_rate = kSampleRate;
  int audio_patch_size = 4;
  int latent_dim = kLatentDim;
  int output_dim = kOutputDim;

  int llm_hidden = kHidden;
  int llm_inter = 4864;
  int llm_layers = kLlmLayers;
  int llm_heads = kLlmHeads;
  int llm_kv_heads = kLlmKvHeads;
  int llm_head_dim = kHeadDim;
  float llm_eps = kEps;
  float llm_theta = kRopeTheta;

  int dec_hidden = kHidden;
  int dec_inter = 4864;
  int dec_layers = kDecoderLayers;
  int dec_heads = kLlmHeads;
  int dec_kv_heads = kLlmKvHeads;
  int dec_head_dim = kHeadDim;
  int dec_window = kDecoderWindow;
  float dec_eps = kEps;
  float dec_theta = kRopeTheta;

  int dit_depth = kDitLayers;
  int dit_hidden = kDitHidden;
  int dit_inter = kDitInter;
  int dit_heads = kDitHeads;
  int dit_patch_size = 1;
  int dit_history_patch_size = 1;

  int agg_depth = kAggLayers;
  int agg_hidden = kDitHidden;
  int agg_inter = kDitInter;
  int agg_heads = kDitHeads;
};

bool read_text_file(const fs::path& p, std::string* out, std::string* err) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return fail(err, "cannot open " + p.string());
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

const JsonValue* jget(const JsonValue* o, const char* k) {
  if (!o || o->type != JsonValue::Type::Object) return nullptr;
  return o->find(k);
}

bool jint(const JsonValue* o, const char* k, int64_t* out) {
  const JsonValue* v = jget(o, k);
  if (!v || v->type != JsonValue::Type::Number) return false;
  *out = v->is_integer ? v->integer
                       : static_cast<int64_t>(std::llround(v->number));
  return true;
}

bool jnum(const JsonValue* o, const char* k, double* out) {
  const JsonValue* v = jget(o, k);
  if (!v || v->type != JsonValue::Type::Number) return false;
  *out = v->number;
  return true;
}

bool jbool(const JsonValue* o, const char* k, bool* out) {
  const JsonValue* v = jget(o, k);
  if (!v || v->type != JsonValue::Type::Bool) return false;
  *out = v->boolean;
  return true;
}

bool jstr(const JsonValue* o, const char* k, std::string* out) {
  const JsonValue* v = jget(o, k);
  if (!v || v->type != JsonValue::Type::String) return false;
  *out = v->string;
  return true;
}

bool req_int(const JsonValue* o, const char* k, int64_t want,
             std::string* err, const char* where) {
  int64_t v = 0;
  if (!jint(o, k, &v))
    return fail(err, std::string("config.json: missing/invalid ") + where +
                         "." + k);
  if (v != want)
    return fail(err, std::string("ming-tts: unsupported ") + where + "." + k +
                         "=" + std::to_string(v) + " (expected " +
                         std::to_string(want) + ")");
  return true;
}

bool req_num(const JsonValue* o, const char* k, double want,
             std::string* err, const char* where) {
  double v = 0.0;
  if (!jnum(o, k, &v))
    return fail(err, std::string("config.json: missing/invalid ") + where +
                         "." + k);
  if (std::fabs(v - want) > 1e-12 * std::max(1.0, std::fabs(want)))
    return fail(err, std::string("ming-tts: unsupported ") + where + "." + k +
                         "=" + std::to_string(v));
  return true;
}

bool req_bool(const JsonValue* o, const char* k, bool want, std::string* err,
              const char* where) {
  bool v = false;
  if (!jbool(o, k, &v))
    return fail(err, std::string("config.json: missing/invalid ") + where +
                         "." + k);
  if (v != want)
    return fail(err, std::string("ming-tts: unsupported ") + where + "." + k);
  return true;
}

bool req_str(const JsonValue* o, const char* k, const char* want,
             std::string* err, const char* where) {
  std::string v;
  if (!jstr(o, k, &v))
    return fail(err, std::string("config.json: missing/invalid ") + where +
                         "." + k);
  if (v != want)
    return fail(err, std::string("ming-tts: unsupported ") + where + "." + k +
                         "=" + v);
  return true;
}

bool parse_config(const fs::path& dir, Config* cfg, std::string* err) {
  std::string text;
  if (!read_text_file(dir / "config.json", &text, err)) return false;
  std::string jerr;
  auto root_opt = parse_json(text, &jerr);
  if (!root_opt) return fail(err, "config.json: " + jerr);
  const JsonValue* root = &*root_opt;

  if (!req_str(root, "model_type", "dense", err, "root")) return false;
  if (!req_str(root, "torch_dtype", "bfloat16", err, "root")) return false;
  if (!req_int(root, "mlp_depth", 2, err, "root")) return false;
  const JsonValue* arch = jget(root, "architectures");
  if (!arch || arch->type != JsonValue::Type::Array)
    return fail(err, "config.json: missing architectures");
  bool arch_ok = false;
  for (const auto& v : arch->array) {
    if (v.type == JsonValue::Type::String &&
        v.string == "BailingMMNativeForConditionalGeneration")
      arch_ok = true;
  }
  if (!arch_ok)
    return fail(err,
                "config.json: architectures lacks "
                "BailingMMNativeForConditionalGeneration");

  const JsonValue* llm = jget(root, "llm_config");
  if (!llm || llm->type != JsonValue::Type::Object)
    return fail(err, "config.json: missing llm_config");
  if (!req_str(llm, "model_type", "qwen2", err, "llm_config") ||
      !req_str(llm, "hidden_act", "silu", err, "llm_config") ||
      !req_int(llm, "hidden_size", kHidden, err, "llm_config") ||
      !req_int(llm, "intermediate_size", 4864, err, "llm_config") ||
      !req_int(llm, "num_hidden_layers", kLlmLayers, err, "llm_config") ||
      !req_int(llm, "num_attention_heads", kLlmHeads, err, "llm_config") ||
      !req_int(llm, "num_key_value_heads", kLlmKvHeads, err, "llm_config") ||
      !req_int(llm, "vocab_size", kVocab, err, "llm_config") ||
      !req_num(llm, "rms_norm_eps", 1e-6, err, "llm_config") ||
      !req_num(llm, "rope_theta", 1e6, err, "llm_config") ||
      !req_bool(llm, "use_sliding_window", false, err, "llm_config") ||
      !req_bool(llm, "tie_word_embeddings", true, err, "llm_config"))
    return false;

  const JsonValue* tok = jget(root, "audio_tokenizer_config");
  if (!tok || tok->type != JsonValue::Type::Object)
    return fail(err, "config.json: missing audio_tokenizer_config");
  if (!req_int(tok, "sample_rate", kSampleRate, err, "audio_tokenizer_config") ||
      !req_int(tok, "patch_size", 4, err, "audio_tokenizer_config"))
    return false;
  const JsonValue* dec_kw = jget(tok, "dec_kwargs");
  if (!dec_kw || dec_kw->type != JsonValue::Type::Object)
    return fail(err, "config.json: missing dec_kwargs");
  if (!req_int(dec_kw, "latent_dim", kLatentDim, err, "dec_kwargs") ||
      !req_int(dec_kw, "output_dim", kOutputDim, err, "dec_kwargs"))
    return false;
  const JsonValue* dec_bb = jget(dec_kw, "backbone");
  if (!dec_bb || dec_bb->type != JsonValue::Type::Object)
    return fail(err, "config.json: missing dec_kwargs.backbone");
  if (!req_str(dec_bb, "model_type", "qwen2", err, "dec_kwargs.backbone") ||
      !req_str(dec_bb, "hidden_act", "silu", err, "dec_kwargs.backbone") ||
      !req_int(dec_bb, "hidden_size", kHidden, err, "dec_kwargs.backbone") ||
      !req_int(dec_bb, "intermediate_size", 4864, err,
               "dec_kwargs.backbone") ||
      !req_int(dec_bb, "num_hidden_layers", kDecoderLayers, err,
               "dec_kwargs.backbone") ||
      !req_int(dec_bb, "num_attention_heads", kLlmHeads, err,
               "dec_kwargs.backbone") ||
      !req_int(dec_bb, "num_key_value_heads", kLlmKvHeads, err,
               "dec_kwargs.backbone") ||
      !req_int(dec_bb, "vocab_size", 1, err, "dec_kwargs.backbone") ||
      !req_int(dec_bb, "sliding_window", kDecoderWindow, err,
               "dec_kwargs.backbone") ||
      !req_int(dec_bb, "max_window_layers", 0, err, "dec_kwargs.backbone") ||
      !req_bool(dec_bb, "use_sliding_window", true, err,
                "dec_kwargs.backbone") ||
      !req_bool(dec_bb, "use_cache", false, err, "dec_kwargs.backbone") ||
      !req_num(dec_bb, "rms_norm_eps", 1e-6, err, "dec_kwargs.backbone") ||
      !req_num(dec_bb, "rope_theta", 1e6, err, "dec_kwargs.backbone"))
    return false;

  const JsonValue* enc_kw = jget(tok, "enc_kwargs");
  if (enc_kw && enc_kw->type == JsonValue::Type::Object) {
    if (!req_int(enc_kw, "latent_dim", kLatentDim, err, "enc_kwargs") ||
        !req_int(enc_kw, "hop_size", 882, err, "enc_kwargs") ||
        !req_int(enc_kw, "input_dim", 882, err, "enc_kwargs"))
      return false;
  }

  const JsonValue* dit = jget(root, "ditar_config");
  if (!dit || dit->type != JsonValue::Type::Object)
    return fail(err, "config.json: missing ditar_config");
  if (!req_int(dit, "depth", kDitLayers, err, "ditar_config") ||
      !req_int(dit, "hidden_size", kDitHidden, err, "ditar_config") ||
      !req_int(dit, "num_heads", kDitHeads, err, "ditar_config") ||
      !req_num(dit, "mlp_ratio", 4, err, "ditar_config") ||
      !req_int(dit, "patch_size", 1, err, "ditar_config") ||
      !req_int(dit, "history_patch_size", 1, err, "ditar_config") ||
      !req_bool(dit, "attn_mask_enabled", false, err, "ditar_config") ||
      !req_num(dit, "dropout", 0.0, err, "ditar_config"))
    return false;

  const JsonValue* agg = jget(root, "aggregator_config");
  if (!agg || agg->type != JsonValue::Type::Object)
    return fail(err, "config.json: missing aggregator_config");
  if (!req_int(agg, "depth", kAggLayers, err, "aggregator_config") ||
      !req_int(agg, "hidden_size", kDitHidden, err, "aggregator_config") ||
      !req_int(agg, "num_heads", kDitHeads, err, "aggregator_config") ||
      !req_num(agg, "mlp_ratio", 4, err, "aggregator_config") ||
      !req_bool(agg, "attn_mask_enabled", false, err, "aggregator_config") ||
      !req_num(agg, "dropout", 0.0, err, "aggregator_config"))
    return false;

  cfg->sample_rate = kSampleRate;
  cfg->llm_hidden = kHidden;
  cfg->dec_hidden = kHidden;
  cfg->dit_hidden = kDitHidden;
  cfg->dit_inter = static_cast<int>(kDitHidden * 4);
  cfg->agg_hidden = kDitHidden;
  cfg->agg_inter = static_cast<int>(kDitHidden * 4);
  cfg->dit_patch_size = 1;
  cfg->dit_history_patch_size = 1;
  return true;
}

std::string trim_ws(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string build_tts_prompt(const std::string& target_language) {
  std::string lang = trim_ws(target_language);
  if (lang.empty()) return kDefaultTtsPrompt;
  std::string lower;
  lower.reserve(lang.size());
  for (char c : lang)
    lower.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(c))));
  std::string name = lang;
  if (lower == "zh" || lower == "zh-cn" || lower == "chinese" ||
      lower == "yue" || lower == "zh-yue" || lower == "cantonese")
    name = "Chinese";
  else if (lower == "en" || lower == "english")
    name = "English";
  else if (lower == "ja" || lower == "japanese")
    name = "Japanese";
  else if (lower == "ko" || lower == "korean")
    name = "Korean";
  else if (lower == "de" || lower == "german")
    name = "German";
  else if (lower == "fr" || lower == "french")
    name = "French";
  else if (lower == "es" || lower == "spanish")
    name = "Spanish";
  return std::string(kDefaultTtsPrompt) + "Target language: " + name + ".\n";
}

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() {
    return static_cast<double>(next() >> 11) *
           (1.0 / 9007199254740992.0);
  }
  uint16_t gaussian_bf16() {
    double u1 = uniform();
    if (u1 < 1e-300) u1 = 1e-300;
    double u2 = uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double v = r * std::cos(2.0 * 3.14159265358979323846 * u2);
    const float f = static_cast<float>(v);
    return f32_to_bf_h(f);
  }
};

struct LLMKvCache {
  TtsOps* ops = nullptr;
  int layers = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int cap = 0;
  std::vector<TtsBuf> k;
  std::vector<TtsBuf> v;

  bool init(int L, int h, int d, int c, std::string* err) {
    layers = L;
    kv_heads = h;
    head_dim = d;
    cap = c;
    k.clear();
    v.clear();
    k.resize(static_cast<size_t>(L));
    v.resize(static_cast<size_t>(L));
    const size_t row_bytes =
        static_cast<size_t>(h) * static_cast<size_t>(d) * 2;
    for (int i = 0; i < L; ++i) {
      k[static_cast<size_t>(i)].bind(ops);
      v[static_cast<size_t>(i)].bind(ops);
      if (!k[static_cast<size_t>(i)].reset(static_cast<size_t>(c) * row_bytes))
        return fail(err, "ming-tts: KV cache allocation failed");
      if (!v[static_cast<size_t>(i)].reset(static_cast<size_t>(c) * row_bytes))
        return fail(err, "ming-tts: KV cache allocation failed");
    }
    return true;
  }
  void release() {
    k.clear();
    v.clear();
    layers = 0;
    kv_heads = 0;
    head_dim = 0;
    cap = 0;
  }
};

struct Scratch {
  TtsOps* ops = nullptr;
  explicit Scratch(TtsOps* o = nullptr) : ops(o) {
    x_bf.bind(ops);
    norm.bind(ops);
    q.bind(ops);
    k.bind(ops);
    v.bind(ops);
    attn.bind(ops);
    this->o.bind(ops);
    gate.bind(ops);
    up.bind(ops);
    swiglu.bind(ops);
    final_bf.bind(ops);
    scores.bind(ops);
  }
  int rows = 0;
  int hidden = 0;
  int inter = 0;
  int qdim = 0;
  int kvdim = 0;
  TtsBuf x_bf, norm, q, k, v, attn, o, gate, up, swiglu, final_bf, scores;

  bool ensure(int R, int H, int I, int QD, int KD, std::string* err) {
    if (rows >= R && hidden == H && inter == I && qdim == QD && kvdim == KD)
      return true;
    rows = R;
    hidden = H;
    inter = I;
    qdim = QD;
    kvdim = KD;
    const size_t r = static_cast<size_t>(R);
    const bool ok =
        x_bf.reset(r * H * 2) && norm.reset(r * H * 2) &&
        q.reset(r * QD * 2) && k.reset(r * KD * 2) &&
        v.reset(r * KD * 2) && attn.reset(r * QD * 2) &&
        o.reset(r * H * 2) && gate.reset(r * I * 2) &&
        up.reset(r * I * 2) && swiglu.reset(r * I * 2) &&
        final_bf.reset(r * H * 2);
    if (!ok) return fail(err, "ming-tts: scratch allocation failed");
    return true;
  }
  bool ensure_scores(size_t n_floats, std::string* err) {
    if (!scores.reset(n_floats * sizeof(float)))
      return fail(err, "ming-tts: scratch allocation failed");
    return true;
  }
  void release() {
    rows = hidden = inter = qdim = kvdim = 0;
    x_bf.clear();
    norm.clear();
    q.clear();
    k.clear();
    v.clear();
    attn.clear();
    o.clear();
    gate.clear();
    up.clear();
    swiglu.clear();
    final_bf.clear();
    scores.clear();
  }
};

struct DitScratch {
  TtsOps* ops = nullptr;
  explicit DitScratch(TtsOps* o = nullptr) : ops(o) {
    norm.bind(ops);
    q.bind(ops);
    k.bind(ops);
    v.bind(ops);
    attn.bind(ops);
    this->o.bind(ops);
    gate.bind(ops);
    up.bind(ops);
    scores.bind(ops);
  }
  int rows = 0;
  int hidden = 0;
  int inter = 0;
  TtsBuf norm, q, k, v, attn, o, gate, up, scores;

  bool ensure(int R, int H, int I, std::string* err) {
    if (rows >= R && hidden == H && inter == I) return true;
    rows = R;
    hidden = H;
    inter = I;
    const size_t r = static_cast<size_t>(R);
    const bool ok =
        norm.reset(r * H * 2) && q.reset(r * H * 2) &&
        k.reset(r * H * 2) && v.reset(r * H * 2) &&
        attn.reset(r * H * 2) && o.reset(r * H * 2) &&
        gate.reset(r * I * 2) && up.reset(r * I * 2);
    if (!ok) return fail(err, "ming-tts: DiT scratch allocation failed");
    return true;
  }
  bool ensure_scores(size_t n_floats, std::string* err) {
    if (!scores.reset(n_floats * sizeof(float)))
      return fail(err, "ming-tts: DiT scratch allocation failed");
    return true;
  }
  void release() {
    rows = hidden = inter = 0;
    norm.clear();
    q.clear();
    k.clear();
    v.clear();
    attn.clear();
    o.clear();
    gate.clear();
    up.clear();
    scores.clear();
  }
};

std::vector<float> trim_trailing_silence(const std::vector<float>& speech,
                                         int sample_rate) {
  const int n = static_cast<int>(speech.size());
  if (n == 0) return speech;
  const int frame = static_cast<int>(sample_rate * 0.1);
  const int tail = static_cast<int>(sample_rate * 0.3);
  if (frame <= 0 || n < frame) {
    const int keep = std::min(n, tail);
    return std::vector<float>(speech.begin(), speech.begin() + keep);
  }
  const int num_frames = (n - frame) / frame + 1;
  const int truncated = num_frames * frame;
  std::vector<float> scores(static_cast<size_t>(num_frames), 0.0f);
  for (int f = 0; f < num_frames; ++f) {
    float sum = 0.0f;
    const float* p = speech.data() + static_cast<size_t>(f) * frame;
    for (int i = 0; i < frame; ++i) sum += std::fabs(p[i]);
    scores[static_cast<size_t>(f)] = sum / static_cast<float>(frame);
  }
  int index = num_frames - 1;
  const float threshold = 1e-3f;
  while (index >= 0 && scores[static_cast<size_t>(index)] <= threshold)
    --index;
  if (index < 0) {
    const int keep = std::min(truncated, tail);
    return std::vector<float>(speech.begin(), speech.begin() + keep);
  }
  const int out_len = std::min(truncated, index * frame + frame + tail);
  return std::vector<float>(speech.begin(), speech.begin() + out_len);
}

}  // namespace

struct VkMingTts::Impl {
  VkContext* ctx = nullptr;
  TtsOps ops;
  fs::path dir;
  Config cfg;
  sonicboom::vocab::Vocab vocab;

  std::vector<std::unique_ptr<TtsBuf>> owned;
  std::unordered_map<std::string, BfEntry> bf;
  QwenW llm;
  QwenW dec;
  DitW dit;
  AggW agg;
  VkDeviceBuffer* fc1_w = nullptr;
  VkDeviceBuffer* fc1_b = nullptr;
  VkDeviceBuffer* head_w = nullptr;
  VkDeviceBuffer* head_b = nullptr;
  VkDeviceBuffer* istft_window = nullptr;
  VkDeviceBuffer* spk_w = nullptr;
  VkDeviceBuffer* spk_b = nullptr;
  VkDeviceBuffer* stop_w = nullptr;
  VkDeviceBuffer* stop_b = nullptr;
  LLMKvCache kv;
  TtsBuf time_emb;
  TtsBuf twiddle;

  Impl() { ctx = &VkContext::get(); }

  bool ck(bool r, const char* what, std::string* err) {
    if (r) return true;
    if (err)
      *err = std::string("ming-tts: ") + what + " failed: " + ops.error();
    return false;
  }

  bool copy_words(VkDeviceBuffer* src, uint32_t src_word_off,
                  VkDeviceBuffer* dst, uint32_t dst_word_off,
                  uint32_t n_words) {
    return ops.copy_words(src, src_word_off, dst, dst_word_off, n_words);
  }
  bool zero_words(VkDeviceBuffer* dst, uint32_t word_off, uint32_t n_words) {
    return ops.zero_words(dst, word_off, n_words);
  }

  TtsBuf* new_buf(size_t bytes) {
    auto b = std::make_unique<TtsBuf>(&ops);
    if (!b->reset(bytes)) return nullptr;
    TtsBuf* raw = b.get();
    owned.push_back(std::move(b));
    return raw;
  }

  VkDeviceBuffer* bf_bind(const std::string& name,
                          std::initializer_list<int64_t> dims,
                          std::string* err) const {
    auto it = bf.find(name);
    if (it == bf.end())
      return fail(err, "ming-tts: missing tensor " + name), nullptr;
    if (it->second.shape.size() != dims.size())
      return fail(err, "ming-tts: shape mismatch for " + name), nullptr;
    size_t idx = 0;
    for (int64_t d : dims) {
      if (d < 0 || static_cast<uint64_t>(d) != it->second.shape[idx])
        return fail(err, "ming-tts: shape mismatch for " + name), nullptr;
      ++idx;
    }
    return it->second.buf->buf();
  }

  bool load_weights(const fs::path& path, std::string* err) {
    auto rd = Reader::load(path);
    if (!rd)
      return fail(err, "cannot read " + path.string() + ": " +
                           rd.error().message);
    const Reader& reader = *rd;
    for (const TensorInfo& t : reader.tensors()) {
      if (t.name.rfind("audio.encoder.", 0) == 0) continue;
      if (t.shape.empty())
        return fail(err, "ming-tts: scalar tensor unsupported " + t.name);
      auto sp = reader.tensor_data(t);
      if (!sp) return fail(err, "ming-tts: bad tensor data " + t.name);
      if (t.dtype == DType::BF16) {
        if (sp->size() != t.n_elements * 2)
          return fail(err, "ming-tts: bad tensor data " + t.name);
        TtsBuf* b = new_buf(sp->size());
        if (!b)
          return fail(err, "ming-tts: device allocation failed loading " +
                               t.name + ": " + ops.error());
        if (!ops.upload(b->buf(), sp->data(), sp->size()))
          return fail(err, "ming-tts: upload failed " + t.name + ": " +
                               ops.error());
        BfEntry e;
        e.buf = b;
        e.shape = t.shape;
        bf[t.name] = std::move(e);
      } else if (t.dtype == DType::F32 && t.name.size() >= 22 &&
                 t.name.compare(t.name.size() - 22, 22,
                                ".rotary_embed.inv_freq") == 0 &&
                 t.shape.size() == 1 && t.shape[0] == 32) {
        if (sp->size() != 32 * sizeof(float))
          return fail(err, "ming-tts: bad inv_freq data " + t.name);
        float f[32];
        std::memcpy(f, sp->data(), sizeof(f));
        uint16_t h[32];
        TtsOps::host_f32_to_bf16(f, h, 32);
        TtsBuf* b = new_buf(sizeof(h));
        if (!b)
          return fail(err, "ming-tts: device allocation failed loading " +
                               t.name);
        if (!ops.upload(b->buf(), h, sizeof(h)))
          return fail(err, "ming-tts: upload failed " + t.name + ": " +
                               ops.error());
        BfEntry e;
        e.buf = b;
        e.shape = t.shape;
        bf[t.name] = std::move(e);
      } else {
        return fail(err,
                    "ming-tts: unexpected tensor dtype/shape for " + t.name);
      }
    }
    return true;
  }

  bool bind_qwen(const std::string& prefix, int layers, QwenW* out,
                 std::string* err) const {
    out->final_norm = bf_bind(prefix + ".norm.weight", {kHidden}, err);
    if (!out->final_norm) return false;
    out->l.clear();
    out->l.resize(static_cast<size_t>(layers));
    for (int i = 0; i < layers; ++i) {
      const std::string p =
          prefix + ".layers." + std::to_string(i) + ".";
      QwenLayerW& w = out->l[static_cast<size_t>(i)];
      w.in_ln = bf_bind(p + "input_layernorm.weight", {kHidden}, err);
      w.post_ln =
          bf_bind(p + "post_attention_layernorm.weight", {kHidden}, err);
      w.q_w = bf_bind(p + "self_attn.q_proj.weight", {kHidden, kHidden}, err);
      w.q_b = bf_bind(p + "self_attn.q_proj.bias", {kHidden}, err);
      w.k_w = bf_bind(p + "self_attn.k_proj.weight", {kKvDim, kHidden}, err);
      w.k_b = bf_bind(p + "self_attn.k_proj.bias", {kKvDim}, err);
      w.v_w = bf_bind(p + "self_attn.v_proj.weight", {kKvDim, kHidden}, err);
      w.v_b = bf_bind(p + "self_attn.v_proj.bias", {kKvDim}, err);
      w.o_w = bf_bind(p + "self_attn.o_proj.weight", {kHidden, kHidden}, err);
      w.gate_w = bf_bind(p + "mlp.gate_proj.weight", {4864, kHidden}, err);
      w.up_w = bf_bind(p + "mlp.up_proj.weight", {4864, kHidden}, err);
      w.down_w = bf_bind(p + "mlp.down_proj.weight", {kHidden, 4864}, err);
      if (!w.in_ln || !w.post_ln || !w.q_w || !w.q_b || !w.k_w || !w.k_b ||
          !w.v_w || !w.v_b || !w.o_w || !w.gate_w || !w.up_w || !w.down_w)
        return false;
    }
    return true;
  }

  bool bind_blocks(const std::string& prefix, int layers,
                   std::vector<DitBlockW>* out, std::string* err) const {
    out->clear();
    out->resize(static_cast<size_t>(layers));
    for (int i = 0; i < layers; ++i) {
      const std::string p =
          prefix + ".blocks." + std::to_string(i) + ".";
      DitBlockW& b = (*out)[static_cast<size_t>(i)];
      b.norm1 = bf_bind(p + "norm1.weight", {kDitHidden}, err);
      b.norm2 = bf_bind(p + "norm2.weight", {kDitHidden}, err);
      b.q_w = bf_bind(p + "attn.to_q.weight", {kDitHidden, kDitHidden}, err);
      b.q_b = bf_bind(p + "attn.to_q.bias", {kDitHidden}, err);
      b.k_w = bf_bind(p + "attn.to_k.weight", {kDitHidden, kDitHidden}, err);
      b.k_b = bf_bind(p + "attn.to_k.bias", {kDitHidden}, err);
      b.v_w = bf_bind(p + "attn.to_v.weight", {kDitHidden, kDitHidden}, err);
      b.v_b = bf_bind(p + "attn.to_v.bias", {kDitHidden}, err);
      b.o_w =
          bf_bind(p + "attn.to_out.0.weight", {kDitHidden, kDitHidden}, err);
      b.o_b = bf_bind(p + "attn.to_out.0.bias", {kDitHidden}, err);
      b.ff0_w = bf_bind(p + "mlp.ff.0.0.weight", {kDitInter, kDitHidden}, err);
      b.ff0_b = bf_bind(p + "mlp.ff.0.0.bias", {kDitInter}, err);
      b.ff2_w = bf_bind(p + "mlp.ff.2.weight", {kDitHidden, kDitInter}, err);
      b.ff2_b = bf_bind(p + "mlp.ff.2.bias", {kDitHidden}, err);
      if (!b.norm1 || !b.norm2 || !b.q_w || !b.q_b || !b.k_w || !b.k_b ||
          !b.v_w || !b.v_b || !b.o_w || !b.o_b || !b.ff0_w || !b.ff0_b ||
          !b.ff2_w || !b.ff2_b)
        return false;
    }
    return true;
  }

  bool bind_weights(std::string* err) {
    llm.embed = bf_bind("model.model.embed_tokens.weight", {kVocab, kHidden},
                        err);
    if (!llm.embed) return false;
    if (!bind_qwen("model.model", kLlmLayers, &llm, err)) return false;
    if (!bind_qwen("audio.decoder.decoder", kDecoderLayers, &dec, err))
      return false;

    fc1_w = bf_bind("audio.decoder.fc1.weight", {kHidden, kLatentDim}, err);
    fc1_b = bf_bind("audio.decoder.fc1.bias", {kHidden}, err);
    head_w = bf_bind("audio.decoder.head.out.weight", {3530, kHidden}, err);
    head_b = bf_bind("audio.decoder.head.out.bias", {3530}, err);
    istft_window = bf_bind("audio.decoder.head.istft.window", {3528}, err);
    spk_w = bf_bind("spk_head.weight", {kHidden, kSpeakerDim}, err);
    spk_b = bf_bind("spk_head.bias", {kHidden}, err);
    stop_w = bf_bind("stop_head.weight", {2, kHidden}, err);
    stop_b = bf_bind("stop_head.bias", {2}, err);
    if (!fc1_w || !fc1_b || !head_w || !head_b || !istft_window || !spk_w ||
        !spk_b || !stop_w || !stop_b)
      return false;

    const std::string fp = "flowloss.cfm.model.";
    dit.x_w = bf_bind(fp + "x_embedder.weight", {kDitHidden, kLatentDim}, err);
    dit.x_b = bf_bind(fp + "x_embedder.bias", {kDitHidden}, err);
    dit.c_w = bf_bind(fp + "c_embedder.cond_embedder.weight",
                      {kDitHidden, kHidden}, err);
    dit.c_b = bf_bind(fp + "c_embedder.cond_embedder.bias", {kDitHidden}, err);
    dit.t0_w =
        bf_bind(fp + "t_embedder.time_mlp.0.weight", {kDitHidden, 256}, err);
    dit.t0_b = bf_bind(fp + "t_embedder.time_mlp.0.bias", {kDitHidden}, err);
    dit.t2_w = bf_bind(fp + "t_embedder.time_mlp.2.weight",
                       {kDitHidden, kDitHidden}, err);
    dit.t2_b = bf_bind(fp + "t_embedder.time_mlp.2.bias", {kDitHidden}, err);
    dit.final_norm =
        bf_bind(fp + "final_layer.norm_final.weight", {kDitHidden}, err);
    dit.final_w =
        bf_bind(fp + "final_layer.linear.weight", {kLatentDim, kDitHidden}, err);
    dit.final_b = bf_bind(fp + "final_layer.linear.bias", {kLatentDim}, err);
    dit.inv_freq = bf_bind(fp + "rotary_embed.inv_freq", {32}, err);
    if (!dit.x_w || !dit.x_b || !dit.c_w || !dit.c_b || !dit.t0_w ||
        !dit.t0_b || !dit.t2_w || !dit.t2_b || !dit.final_norm || !dit.final_w ||
        !dit.final_b || !dit.inv_freq)
      return false;
    if (!bind_blocks("flowloss.cfm.model", kDitLayers, &dit.l, err))
      return false;

    const std::string ap = "linear_proj_audio.";
    agg.word_embedder =
        bf_bind(ap + "word_embedder.weight", {1, kDitHidden}, err);
    agg.x_w =
        bf_bind(ap + "x_embedder.weight", {kDitHidden, kLatentDim}, err);
    agg.x_b = bf_bind(ap + "x_embedder.bias", {kDitHidden}, err);
    agg.final_norm =
        bf_bind(ap + "final_layer.norm_final.weight", {kDitHidden}, err);
    agg.final_w = bf_bind(ap + "final_layer.linear.weight",
                          {kHidden, kDitHidden}, err);
    agg.final_b = bf_bind(ap + "final_layer.linear.bias", {kHidden}, err);
    agg.inv_freq = bf_bind(ap + "rotary_embed.inv_freq", {32}, err);
    if (!agg.word_embedder || !agg.x_w || !agg.x_b || !agg.final_norm ||
        !agg.final_w || !agg.final_b || !agg.inv_freq)
      return false;
    if (!bind_blocks("linear_proj_audio", kAggLayers, &agg.l, err))
      return false;

    kv.ops = &ops;
    if (!kv.init(kLlmLayers, kLlmKvHeads, kHeadDim, kMaxCacheLen, err))
      return false;
    return true;
  }

  bool validate_tokenizer(std::string* err) const {
    static const std::pair<const char*, int32_t> pinned[] = {
        {"<|endoftext|>", kIdEndOfText},
        {"<|im_start|>", kIdImStart},
        {"<|im_end|>", kIdImEnd},
        {"<|vision_start|>", kIdVisionStart},
        {"<|vision_end|>", kIdVisionEnd},
        {"<|vision_pad|>", kIdVisionPad},
        {"<audioPatch>", kIdAudioPatch},
        {"<audio>", kIdAudio},
    };
    for (const auto& kvp : pinned) {
      auto it = vocab.token_to_id.find(kvp.first);
      if (it == vocab.token_to_id.end() || it->second != kvp.second)
        return fail(err, std::string("ming-tts: tokenizer id mismatch for ") +
                             kvp.first);
    }
    static const std::pair<const char*, int32_t> required[] = {
        {kAudioStart, kIdAudio},
        {"<audioPatch>", kIdAudioPatch},
        {kSpeakerStartTok, kIdVisionStart},
        {kSpeakerPadTok, kIdVisionPad},
        {kInstructionEos, kIdImEnd},
    };
    for (const auto& r : required) {
      auto ids = sonicboom::vocab::tokenize(vocab, r.first,
                                            /*parse_special=*/true,
                                            /*add_special=*/false);
      if (ids.size() != 1 || ids[0] != r.second)
        return fail(err, std::string("ming-tts: tokenizer does not encode ") +
                             r.first + " as one pinned token");
    }
    return true;
  }

  bool build_twiddle(std::string* err) {
    const int kTwComplex = 10633;
    const double kPi = 3.14159265358979323846;
    std::vector<float> tw(static_cast<size_t>(2 * kTwComplex), 0.0f);
    auto fill = [&](int base, int rows, int cols, int denom) {
      for (int n = 0; n < rows; ++n) {
        for (int m = 0; m < cols; ++m) {
          const double ang = 2.0 * kPi *
                             (static_cast<double>(n) * m / denom);
          const size_t idx = static_cast<size_t>(2 * (base + n * cols + m));
          tw[idx] = static_cast<float>(std::cos(ang));
          tw[idx + 1] = static_cast<float>(std::sin(ang));
        }
      }
    };
    fill(0, 56, 56, 56);       // TW56: n2*56 + m2, /56
    fill(3136, 63, 63, 63);    // TW63: n1*63 + m1, /63
    fill(7105, 56, 63, 3528);  // TWN: n2*63 + m1, /3528
    twiddle.bind(&ops);
    if (!twiddle.reset(tw.size() * sizeof(float)))
      return fail(err, "ming-tts: twiddle allocation failed");
    if (!ops.upload(twiddle.buf(), tw.data(), tw.size() * sizeof(float)))
      return fail(err, "ming-tts: twiddle upload failed: " + ops.error());
    return true;
  }

  bool build_time_embedding(std::string* err) {
    static const uint16_t sway_bits[11] = {
        0, 15232, 15520, 15664, 15768, 15916,
        16022, 16100, 16158, 16206, 16256};
    constexpr int kHalf = 128;
    constexpr int kFreqDim = 256;
    float base[kHalf];
    const double log_ratio = std::log(10000.0) / static_cast<double>(kHalf - 1);
    for (int k = 0; k < kHalf; ++k) {
      const float arg = static_cast<float>(k) * static_cast<float>(-log_ratio);
      base[k] = std::exp(arg);
    }
    std::vector<uint16_t> host_out(
        static_cast<size_t>(kCfmSteps) * 2 * kDitHidden);
    TtsBuf t_dev(&ops), h_dev(&ops), m_dev(&ops);
    if (!t_dev.reset(2 * kFreqDim * 2) || !h_dev.reset(2 * kDitHidden * 2) ||
        !m_dev.reset(2 * kDitHidden * 2))
      return fail(err, "ming-tts: timestep embedding allocation failed");
    for (int step = 0; step < kCfmSteps; ++step) {
      const float tval = bf_to_f32_h(sway_bits[step]);
      const uint16_t scaled_bf = f32_to_bf_h(tval * 1000.0f);
      const float sv = bf_to_f32_h(scaled_bf);
      uint16_t row[2 * kFreqDim];
      for (int k = 0; k < kHalf; ++k) {
        const float arg = sv * base[k];
        const float s = std::sin(arg);
        const float c = std::cos(arg);
        row[k] = f32_to_bf_h(s);
        row[kHalf + k] = f32_to_bf_h(c);
      }
      for (int b = 0; b < 2; ++b)
        std::memcpy(row + b * kFreqDim, row, kFreqDim * sizeof(uint16_t));
      if (!ops.upload(t_dev.buf(), row, sizeof(row)))
        return fail(err, "ming-tts: timestep upload failed: " + ops.error());
      if (!ck(ops.gemm_bf16(t_dev.buf(), 0, dit.t0_w, 0, dit.t0_b, 0,
                            h_dev.buf(), 0, 2, kDitHidden, kFreqDim),
              "time_mlp.0", err))
        return false;
      if (!ck(ops.silu_bf16(h_dev.buf(), h_dev.buf(), 2 * kDitHidden),
              "time_mlp silu", err))
        return false;
      if (!ck(ops.gemm_bf16(h_dev.buf(), 0, dit.t2_w, 0, dit.t2_b, 0,
                            m_dev.buf(), 0, 2, kDitHidden, kDitHidden),
              "time_mlp.2", err))
        return false;
      std::vector<uint16_t> got(2 * kDitHidden);
      if (!ops.download(m_dev.buf(), got.data(), got.size() * 2))
        return fail(err, "ming-tts: timestep download failed: " + ops.error());
      for (int b = 0; b < 2; ++b) {
        std::memcpy(host_out.data() +
                        (static_cast<size_t>(step) * 2 + b) * kDitHidden,
                    got.data() + static_cast<size_t>(b) * kDitHidden,
                    kDitHidden * sizeof(uint16_t));
      }
    }
    time_emb.bind(&ops);
    if (!time_emb.reset(host_out.size() * sizeof(uint16_t)))
      return fail(err, "ming-tts: timestep embedding allocation failed");
    if (!ops.upload(time_emb.buf(), host_out.data(),
                    host_out.size() * sizeof(uint16_t)))
      return fail(err, "ming-tts: timestep upload failed: " + ops.error());
    return true;
  }

  bool build_input_ids(const std::string& text, const std::string& prompt,
                       const std::string& instruction, bool has_speaker,
                       std::vector<int32_t>* ids, std::vector<int>* spk_pos,
                       std::string* err) const {
    auto enc = [&](const std::string& s) {
      return sonicboom::vocab::tokenize(vocab, s, /*parse_special=*/true,
                                        /*add_special=*/false);
    };
    std::vector<int32_t> out;
    auto append = [&](const std::vector<int32_t>& v) {
      out.insert(out.end(), v.begin(), v.end());
    };
    append(enc(kSystemPrefix));
    append(enc(kUserPrefix));
    append(enc(prompt));
    if (has_speaker) {
      append(enc("  speaker_1:"));
      append(enc(kSpeakerStartTok));
      append(enc(kSpeakerPadTok));
      append(enc(kSpeakerEndTok));
    }
    static const char* const kBgms[] = {"Genre: ", "Mood: ", "Instrument: ",
                                        "Theme: ", "Duration: "};
    bool all_bgm = true;
    for (const char* m : kBgms) {
      if (text.find(m) == std::string::npos) {
        all_bgm = false;
        break;
      }
    }
    if (!all_bgm) append(enc(kTextInputPrefix));
    append(enc(text));
    append(enc(kUserSuffix));
    append(enc(kAssistantPrefix));
    if (!instruction.empty()) {
      append(enc(instruction));
      append(enc(kInstructionEos));
    }
    append(enc(kAudioStart));

    spk_pos->clear();
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i] == kIdVisionStart) {
        const int pos = static_cast<int>(i) + 1;
        if (pos >= static_cast<int>(out.size()) ||
            out[pos] != kIdVisionPad)
          return fail(err,
                      "ming-tts: speaker slot is not followed by its pad");
        spk_pos->push_back(pos);
      }
    }
    const int want_speakers = has_speaker ? 1 : 0;
    if (static_cast<int>(spk_pos->size()) != want_speakers)
      return fail(err, "ming-tts: unexpected speaker slot count");
    *ids = std::move(out);
    return true;
  }

  bool qwen_forward(const QwenW& weights, VkDeviceBuffer* embeds,
                    uint32_t embeds_word_off, int tokens, int past,
                    VkDeviceBuffer* z_out, uint32_t z_word_off,
                    Scratch* scratch, LLMKvCache* cache, std::string* err) {
    if (tokens <= 0 || past < 0 || past + tokens > cache->cap)
      return fail(err, "ming-tts: KV cache overflow");
    if (!scratch->ensure(tokens, kHidden, 4864, kHidden, kKvDim, err))
      return false;
    if (!ck(ops.copy_words(embeds, embeds_word_off, scratch->x_bf.buf(), 0,
                           static_cast<uint32_t>(tokens * kHidden / 2)),
            "llm embed copy", err))
      return false;
    for (int li = 0; li < kLlmLayers; ++li) {
      const QwenLayerW& w = weights.l[static_cast<size_t>(li)];
      if (!ck(ops.rmsnorm_bf16(scratch->x_bf.buf(), w.in_ln,
                               scratch->norm.buf(), tokens, kHidden, 0, kEps),
              "llm input norm", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch->norm.buf(), 0, w.q_w, 0, w.q_b, 0,
                            scratch->q.buf(), 0, tokens, kHidden, kHidden),
              "llm q_proj", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch->norm.buf(), 0, w.k_w, 0, w.k_b, 0,
                            scratch->k.buf(), 0, tokens, kKvDim, kHidden),
              "llm k_proj", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch->norm.buf(), 0, w.v_w, 0, w.v_b, 0,
                            scratch->v.buf(), 0, tokens, kKvDim, kHidden),
              "llm v_proj", err))
        return false;
      if (!ck(ops.rope_bf16(scratch->q.buf(), nullptr, tokens, kLlmHeads,
                            kHeadDim, past, kRopeTheta, 0, 0, 0, 1),
              "llm q rope", err))
        return false;
      if (!ck(ops.rope_bf16(scratch->k.buf(), nullptr, tokens, kLlmKvHeads,
                            kHeadDim, past, kRopeTheta, 0, 0, 0, 1),
              "llm k rope", err))
        return false;
      const uint32_t kv_words =
          static_cast<uint32_t>(tokens * kLlmKvHeads * kHeadDim / 2);
      const uint32_t cache_word_off =
          static_cast<uint32_t>(past * kLlmKvHeads * kHeadDim / 2);
      if (!ck(ops.copy_words(scratch->k.buf(), 0,
                             cache->k[static_cast<size_t>(li)].buf(),
                             cache_word_off, kv_words),
              "llm kv_store", err))
        return false;
      if (!ck(ops.copy_words(scratch->v.buf(), 0,
                             cache->v[static_cast<size_t>(li)].buf(),
                             cache_word_off, kv_words),
              "llm kv_store", err))
        return false;
      if (!scratch->ensure_scores(
              static_cast<size_t>(tokens) * kLlmHeads * (past + tokens), err))
        return false;
      if (!ck(ops.attention_bf16(
                  scratch->q.buf(),
                  cache->k[static_cast<size_t>(li)].buf(),
                  cache->v[static_cast<size_t>(li)].buf(),
                  scratch->attn.buf(), scratch->scores.buf(), tokens,
                  kLlmHeads, kLlmKvHeads, kHeadDim, past, 1, 0, 1,
                  kAttentionScale, past + tokens, 0),
              "llm attention", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch->attn.buf(), 0, w.o_w, 0, nullptr, 0,
                            scratch->o.buf(), 0, tokens, kHidden, kHidden),
              "llm o_proj", err))
        return false;
      if (!ck(ops.add_bf16_inplace(scratch->x_bf.buf(), scratch->o.buf(),
                                   tokens * kHidden),
              "llm attn residual", err))
        return false;
      if (!ck(ops.rmsnorm_bf16(scratch->x_bf.buf(), w.post_ln,
                               scratch->norm.buf(), tokens, kHidden, 0, kEps),
              "llm post norm", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch->norm.buf(), 0, w.gate_w, 0, nullptr, 0,
                            scratch->gate.buf(), 0, tokens, 4864, kHidden),
              "llm gate_proj", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch->norm.buf(), 0, w.up_w, 0, nullptr, 0,
                            scratch->up.buf(), 0, tokens, 4864, kHidden),
              "llm up_proj", err))
        return false;
      if (!ck(ops.swiglu_bf16(scratch->gate.buf(), scratch->up.buf(),
                              scratch->swiglu.buf(), tokens * 4864),
              "llm swiglu", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch->swiglu.buf(), 0, w.down_w, 0, nullptr, 0,
                            scratch->o.buf(), 0, tokens, kHidden, 4864),
              "llm down_proj", err))
        return false;
      if (!ck(ops.add_bf16_inplace(scratch->x_bf.buf(), scratch->o.buf(),
                                   tokens * kHidden),
              "llm mlp residual", err))
        return false;
    }
    if (!ck(ops.rmsnorm_bf16(scratch->x_bf.buf(), weights.final_norm,
                             scratch->final_bf.buf(), tokens, kHidden, 0,
                             kEps),
            "llm final norm", err))
      return false;
    if (!ck(ops.copy_words(
                scratch->final_bf.buf(),
                static_cast<uint32_t>((tokens - 1) * kHidden / 2), z_out,
                z_word_off, kHidden / 2),
            "llm output copy", err))
      return false;
    return true;
  }

  bool dit_blocks_forward(const std::vector<DitBlockW>& blocks,
                          VkDeviceBuffer* inv_freq, int batch, int tokens,
                          int heads, int head_dim, int hidden, int inter,
                          VkDeviceBuffer* x_dev, DitScratch* ds,
                          std::string* err) {
    const int rows = batch * tokens;
    if (!ds->ensure(rows, hidden, inter, err)) return false;
    for (const DitBlockW& b : blocks) {
      if (!ck(ops.rmsnorm_bf16(x_dev, b.norm1, ds->norm.buf(), rows, hidden, 1,
                               kEps),
              "dit norm1", err))
        return false;
      if (!ck(ops.gemm_bf16(ds->norm.buf(), 0, b.q_w, 0, b.q_b, 0,
                            ds->q.buf(), 0, rows, hidden, hidden),
              "dit q", err))
        return false;
      if (!ck(ops.gemm_bf16(ds->norm.buf(), 0, b.k_w, 0, b.k_b, 0,
                            ds->k.buf(), 0, rows, hidden, hidden),
              "dit k", err))
        return false;
      if (!ck(ops.gemm_bf16(ds->norm.buf(), 0, b.v_w, 0, b.v_b, 0,
                            ds->v.buf(), 0, rows, hidden, hidden),
              "dit v", err))
        return false;
      if (!ck(ops.rope_bf16(ds->q.buf(), inv_freq, tokens, heads, head_dim, 0,
                            kRopeTheta, 3, 0, 0, batch),
              "dit q rope", err))
        return false;
      if (!ck(ops.rope_bf16(ds->k.buf(), inv_freq, tokens, heads, head_dim, 0,
                            kRopeTheta, 3, 0, 0, batch),
              "dit k rope", err))
        return false;
      if (!ds->ensure_scores(
              static_cast<size_t>(batch) * tokens * heads * tokens, err))
        return false;
      if (!ck(ops.attention_bf16(ds->q.buf(), ds->k.buf(), ds->v.buf(),
                                 ds->attn.buf(), ds->scores.buf(), tokens,
                                 heads, heads, head_dim, 0, batch, 0, 2,
                                 kAttentionScale, tokens, 0),
              "dit attention", err))
        return false;
      if (!ck(ops.gemm_bf16(ds->attn.buf(), 0, b.o_w, 0, b.o_b, 0,
                            ds->o.buf(), 0, rows, hidden, hidden),
              "dit out proj", err))
        return false;
      if (!ck(ops.add_bf16_inplace(x_dev, ds->o.buf(), rows * hidden),
              "dit attn residual", err))
        return false;
      if (!ck(ops.rmsnorm_bf16(x_dev, b.norm2, ds->norm.buf(), rows, hidden, 1,
                               kEps),
              "dit norm2", err))
        return false;
      if (!ck(ops.gemm_bf16(ds->norm.buf(), 0, b.ff0_w, 0, b.ff0_b, 0,
                            ds->gate.buf(), 0, rows, inter, hidden),
              "dit ff0", err))
        return false;
      if (!ck(ops.gelu_tanh_bf16(ds->gate.buf(), ds->up.buf(), rows * inter),
              "dit gelu", err))
        return false;
      if (!ck(ops.gemm_bf16(ds->up.buf(), 0, b.ff2_w, 0, b.ff2_b, 0,
                            ds->o.buf(), 0, rows, hidden, inter),
              "dit ff2", err))
        return false;
      if (!ck(ops.add_bf16_inplace(x_dev, ds->o.buf(), rows * hidden),
              "dit mlp residual", err))
        return false;
    }
    return true;
  }

  bool synthesize_impl(const MingTtsOptions& options, std::vector<float>* wav,
                       std::string* err) {
    using Clock = std::chrono::steady_clock;
    auto now = [] { return Clock::now(); };
    auto secs = [](Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration<double>(b - a).count();
    };
    const auto t_total_start = now();
    double llm_secs = 0.0;
    double flow_secs = 0.0;
    double voc_secs = 0.0;

    const std::string text = trim_ws(options.text);
    if (text.empty()) return fail(err, "ming-tts: text is empty");
    const std::string instruction = trim_ws(options.instruct);
    const bool has_speaker = !options.prompt_wav.empty();
    const std::string prompt = build_tts_prompt(options.language);

    std::vector<int32_t> ids;
    std::vector<int> spk_pos;
    if (!build_input_ids(text, prompt, instruction, has_speaker, &ids,
                         &spk_pos, err))
      return false;
    const int L = static_cast<int>(ids.size());
    if (L <= 0) return fail(err, "ming-tts: prompt produced no tokens");
    if (L >= kMaxCacheLen)
      return fail(err, "ming-tts: prompt too long for the 512-token cache");
    const int budget = (kMaxCacheLen - L) / cfg.dit_patch_size;
    if (budget <= 0)
      return fail(err, "ming-tts: no decode budget left after the prompt");
    int64_t req_steps = options.max_decode_steps;
    int limit = budget;
    if (req_steps > 0)
      limit = static_cast<int>(std::min<int64_t>(req_steps, budget));
    else
      limit = std::min(budget, 1000);
    if (limit <= 0) return fail(err, "ming-tts: empty decode budget");

    // Speaker conditioning (optional).
    TtsBuf spk_in(&ops), spk_out(&ops);
    if (has_speaker) {
      std::array<float, kSpeakerDim> emb;
      if (!sonicboom::model::ming_speaker_embedding(
              options.prompt_wav, (dir / "campplus.onnx").string(), &emb, err))
        return false;
      uint16_t emb_bf[kSpeakerDim];
      TtsOps::host_f32_to_bf16(emb.data(), emb_bf, kSpeakerDim);
      if (!spk_in.reset(sizeof(emb_bf)) || !spk_out.reset(kHidden * 2))
        return fail(err, "ming-tts: speaker projection allocation failed");
      if (!ops.upload(spk_in.buf(), emb_bf, sizeof(emb_bf)))
        return fail(err, "ming-tts: speaker upload failed: " + ops.error());
      if (!ck(ops.gemm_bf16(spk_in.buf(), 0, spk_w, 0, spk_b, 0, spk_out.buf(),
                            0, 1, kHidden, kSpeakerDim),
              "spk_head", err))
        return false;
    }

    TtsBuf ids_dev(&ops), prefill_emb(&ops);
    if (!ids_dev.reset(static_cast<size_t>(L) * sizeof(int32_t)) ||
        !prefill_emb.reset(static_cast<size_t>(L) * kHidden * 2))
      return fail(err, "ming-tts: input allocation failed");
    if (!ops.upload(ids_dev.buf(), ids.data(),
                    static_cast<size_t>(L) * sizeof(int32_t)))
      return fail(err, "ming-tts: id upload failed: " + ops.error());
    if (!ck(ops.embed_gather_bf16(llm.embed, 0, ids_dev.buf(), 0,
                                  prefill_emb.buf(), 0, L, kHidden),
            "embedding gather", err))
      return false;
    if (has_speaker) {
      const int pad_pos = spk_pos[0];
      if (!ops.copy_words(spk_out.buf(), 0, prefill_emb.buf(),
                          static_cast<uint32_t>(pad_pos) * (kHidden / 2),
                          kHidden / 2))
        return fail(err, "ming-tts: speaker row copy failed: " + ops.error());
    }

    Scratch scratch(&ops);
    DitScratch ds(&ops);
    TtsBuf z_dev(&ops), y_dev(&ops), lh_dev(&ops), sampled_all(&ops);
    TtsBuf c_in(&ops), c_emb(&ops), lh2(&ops), y2(&ops), x_hist(&ops),
        x_now(&ops), token0(&ops), x_dit(&ops), pred_null(&ops),
        head_tmp(&ops), agg_emb(&ops), agg_out(&ops), stop_logits(&ops);
    const size_t max_tokens = static_cast<size_t>(limit);
    const bool ok_alloc =
        z_dev.reset(kHidden * 2) && y_dev.reset(kLatentDim * 2) &&
        lh_dev.reset(kLatentDim * 2) &&
        sampled_all.reset(max_tokens * kLatentDim * 2) &&
        c_in.reset(2 * kHidden * 2) && c_emb.reset(2 * kDitHidden * 2) &&
        lh2.reset(2 * kLatentDim * 2) && y2.reset(2 * kLatentDim * 2) &&
        x_hist.reset(2 * kDitHidden * 2) &&
        x_now.reset(2 * kDitHidden * 2) &&
        token0.reset(2 * kDitHidden * 2) &&
        x_dit.reset(6 * kDitHidden * 2) &&
        pred_null.reset(2 * kLatentDim * 2) &&
        head_tmp.reset(2 * kHidden * 2) && agg_emb.reset(kDitHidden * 2) &&
        agg_out.reset(kHidden * 2) && stop_logits.reset(2 * 2);
    if (!ok_alloc)
      return fail(err, "ming-tts: working buffer allocation failed");

    if (!ops.zero_words(lh_dev.buf(), 0,
                        static_cast<uint32_t>(lh_dev.bytes() / 4)) ||
        !ops.zero_words(lh2.buf(), 0,
                        static_cast<uint32_t>(lh2.bytes() / 4)))
      return fail(err, "ming-tts: zero init failed: " + ops.error());

    // Prefill LLM.
    {
      const auto t0 = now();
      if (!qwen_forward(llm, prefill_emb.buf(), 0, L, 0, z_dev.buf(), 0,
                        &scratch, &kv, err))
        return false;
      if (!ck(ops.flush(), "llm prefill sync", err)) return false;
      llm_secs += secs(t0, now());
    }
    int cache_len = L;
    SplitMix64 rng(options.seed);

    // Swayed timesteps for the fixed 10-step schedule.
    static const uint16_t sway_bits[11] = {
        0, 15232, 15520, 15664, 15768, 15916,
        16022, 16100, 16158, 16206, 16256};
    float sway_f[11];
    for (int i = 0; i < 11; ++i) sway_f[i] = bf_to_f32_h(sway_bits[i]);
    float dt_f[kCfmSteps];
    for (int s = 0; s < kCfmSteps; ++s) {
      const float raw_dt = sway_f[s + 1] - sway_f[s];
      dt_f[s] = bf_to_f32_h(f32_to_bf_h(raw_dt));
    }

    const int max_steps = limit;
    int produced = 0;
    for (int step = 0; step < max_steps; ++step) {
      const auto t_flow = now();
      // Draw the noise and SDE buffers in the reference order.
      std::vector<uint16_t> noise(kLatentDim);
      std::vector<uint16_t> sde(static_cast<size_t>(kCfmSteps) * kLatentDim);
      for (int i = 0; i < kLatentDim; ++i) noise[i] = rng.gaussian_bf16();
      for (size_t i = 0; i < sde.size(); ++i) sde[i] = rng.gaussian_bf16();
      if (!ops.upload(y_dev.buf(), noise.data(), noise.size() * 2))
        return fail(err, "ming-tts: noise upload failed: " + ops.error());

      for (int sub = 0; sub < kCfmSteps; ++sub) {
        // c = [z, zeros]; embed condition.
        if (!ops.copy_words(z_dev.buf(), 0, c_in.buf(), 0, kHidden / 2) ||
            !ops.zero_words(c_in.buf(), kHidden / 2, kHidden / 2))
          return fail(err, "ming-tts: CFG condition prep failed");
        if (!ck(ops.gemm_bf16(c_in.buf(), 0, dit.c_w, 0, dit.c_b, 0,
                              c_emb.buf(), 0, 2, kDitHidden, kHidden),
                "dit cond embed", err))
          return false;
        // latent_history and x, duplicated for CFG.
        if (!ops.copy_words(lh_dev.buf(), 0, lh2.buf(), 0, kLatentDim / 2) ||
            !ops.copy_words(lh_dev.buf(), 0, lh2.buf(), kLatentDim / 2,
                            kLatentDim / 2) ||
            !ops.copy_words(y_dev.buf(), 0, y2.buf(), 0, kLatentDim / 2) ||
            !ops.copy_words(y_dev.buf(), 0, y2.buf(), kLatentDim / 2,
                            kLatentDim / 2))
          return fail(err, "ming-tts: CFG duplicate prep failed");
        if (!ck(ops.gemm_bf16(lh2.buf(), 0, dit.x_w, 0, dit.x_b, 0,
                              x_hist.buf(), 0, 2, kDitHidden, kLatentDim),
                "dit x_embed history", err))
          return false;
        if (!ck(ops.gemm_bf16(y2.buf(), 0, dit.x_w, 0, dit.x_b, 0,
                              x_now.buf(), 0, 2, kDitHidden, kLatentDim),
                "dit x_embed now", err))
          return false;
        if (!ck(ops.add_bf16_off(time_emb.buf(),
                                 static_cast<uint32_t>(sub) * 2 * kDitHidden,
                                 c_emb.buf(), 0, token0.buf(), 0,
                                 2 * kDitHidden),
                "dit timestep cond", err))
          return false;
        const uint32_t row_words = kDitHidden / 2;
        if (!ops.copy_words(token0.buf(), 0, x_dit.buf(), 0 * row_words,
                            row_words) ||
            !ops.copy_words(x_hist.buf(), 0, x_dit.buf(), 1 * row_words,
                            row_words) ||
            !ops.copy_words(x_now.buf(), 0, x_dit.buf(), 2 * row_words,
                            row_words) ||
            !ops.copy_words(token0.buf(), row_words, x_dit.buf(),
                            3 * row_words, row_words) ||
            !ops.copy_words(x_hist.buf(), row_words, x_dit.buf(),
                            4 * row_words, row_words) ||
            !ops.copy_words(x_now.buf(), row_words, x_dit.buf(),
                            5 * row_words, row_words))
          return fail(err, "ming-tts: DiT token assembly failed");
        if (!dit_blocks_forward(dit.l, dit.inv_freq, 2, 3, kDitHeads, kHeadDim,
                                kDitHidden, kDitInter, x_dit.buf(), &ds, err))
          return false;
        if (!ck(ops.rmsnorm_bf16(x_dit.buf(), dit.final_norm, ds.norm.buf(), 6,
                                 kDitHidden, 1, kEps),
                "dit final norm", err))
          return false;
        if (!ck(ops.gemm_bf16(ds.norm.buf(), 0, dit.final_w, 0, dit.final_b, 0,
                              head_tmp.buf(), 0, 6, kLatentDim, kDitHidden),
                "dit final linear", err))
          return false;
        if (!ops.copy_words(head_tmp.buf(), 2 * kLatentDim / 2, pred_null.buf(),
                            0, kLatentDim / 2) ||
            !ops.copy_words(head_tmp.buf(), 5 * kLatentDim / 2, pred_null.buf(),
                            kLatentDim / 2, kLatentDim / 2))
          return fail(err, "ming-tts: DiT output gather failed");
        if (!ck(ops.cfg_euler_update(pred_null.buf(), y_dev.buf(), kLatentDim,
                                     dt_f[sub], kCfgScale),
                "cfg euler update", err))
          return false;
      }

      // Store sampled latent.
      if (!ops.copy_words(y_dev.buf(), 0, sampled_all.buf(),
                          static_cast<uint32_t>(step) * (kLatentDim / 2),
                          kLatentDim / 2))
        return fail(err, "ming-tts: sampled token copy failed");
      produced = step + 1;

      // Stop head.
      if (!ck(ops.gemm_bf16(z_dev.buf(), 0, stop_w, 0, stop_b, 0,
                            stop_logits.buf(), 0, 1, 2, kHidden),
              "stop_head", err))
        return false;
      if (!ck(ops.flush(), "stop sync", err)) return false;
      uint16_t logits_bf[2];
      if (!ops.download(stop_logits.buf(), logits_bf, sizeof(logits_bf)))
        return fail(err, "ming-tts: stop logits download failed");
      float logits_f[2];
      TtsOps::host_bf16_to_f32(logits_bf, logits_f, 2);
      const float mx = std::max(logits_f[0], logits_f[1]);
      const float e0 = std::exp(logits_f[0] - mx);
      const float e1 = std::exp(logits_f[1] - mx);
      const float probs[2] = {e0 / (e0 + e1), e1 / (e0 + e1)};
      if (step > 3 && probs[1] > 0.5f) {
        flow_secs += secs(t_flow, now());
        break;
      }

      // Aggregator (runs on every non-stop step, including the last).
      if (!ck(ops.gemm_bf16(sampled_all.buf(),
                            static_cast<uint32_t>(step) * kLatentDim, agg.x_w,
                            0, agg.x_b, 0, agg_emb.buf(), 0, 1, kDitHidden,
                            kLatentDim),
              "agg x_embed", err))
        return false;
      const uint32_t row_words = kDitHidden / 2;
      if (!ops.copy_words(agg.word_embedder, 0, x_dit.buf(), 0, row_words) ||
          !ops.copy_words(agg_emb.buf(), 0, x_dit.buf(), row_words,
                          row_words))
        return fail(err, "ming-tts: aggregator token assembly failed");
      if (!dit_blocks_forward(agg.l, agg.inv_freq, 1, 2, kAggHeads, kHeadDim,
                              kAggHidden, kAggInter, x_dit.buf(), &ds, err))
        return false;
      if (!ck(ops.rmsnorm_bf16(x_dit.buf(), agg.final_norm, ds.norm.buf(), 2,
                               kAggHidden, 1, kEps),
              "agg final norm", err))
        return false;
      if (!ck(ops.gemm_bf16(ds.norm.buf(), 0, agg.final_w, 0, agg.final_b, 0,
                            head_tmp.buf(), 0, 2, kHidden, kAggHidden),
              "agg final linear", err))
        return false;
      if (!ops.copy_words(head_tmp.buf(), 0, agg_out.buf(), 0, kHidden / 2))
        return fail(err, "ming-tts: aggregator output copy failed");
      // latent_history <- sampled.
      if (!ops.copy_words(sampled_all.buf(),
                          static_cast<uint32_t>(step) * (kLatentDim / 2),
                          lh_dev.buf(), 0, kLatentDim / 2))
        return fail(err, "ming-tts: latent history update failed");
      if (!ck(ops.flush(), "flow sync", err)) return false;
      flow_secs += secs(t_flow, now());

      if (step + 1 < max_steps) {
        const auto t_llm = now();
        if (!qwen_forward(llm, agg_out.buf(), 0, 1, cache_len, z_dev.buf(), 0,
                          &scratch, &kv, err))
          return false;
        if (!ck(ops.flush(), "llm step sync", err)) return false;
        llm_secs += secs(t_llm, now());
        ++cache_len;
      }
    }

    // Decoder.
    const auto t_voc = now();
    const int S = produced;
    const int T = S * 4;
    TtsBuf fc1_out(&ops), hidden_f32(&ops), final_f32(&ops), final_bf(&ops),
        head_out(&ops), istft_out(&ops), spec(&ops), tmp(&ops), ifft(&ops);
    const bool dec_alloc =
        fc1_out.reset(static_cast<size_t>(S) * kHidden * 2) &&
        hidden_f32.reset(static_cast<size_t>(T) * kHidden * 4) &&
        final_f32.reset(static_cast<size_t>(T) * kHidden * 4) &&
        final_bf.reset(static_cast<size_t>(T) * kHidden * 2) &&
        head_out.reset(static_cast<size_t>(T) * 3530 * 2) &&
        istft_out.reset(static_cast<size_t>(T) * kOutputDim * 4) &&
        spec.reset(static_cast<size_t>(T) * 1765 * 2 * 4) &&
        tmp.reset(static_cast<size_t>(T) * 3528 * 2 * 4) &&
        ifft.reset(static_cast<size_t>(T) * 3528 * 4);
    if (!dec_alloc)
      return fail(err, "ming-tts: decoder allocation failed");
    if (!ck(ops.gemm_bf16(sampled_all.buf(), 0, fc1_w, 0, fc1_b, 0,
                          fc1_out.buf(), 0, S, kHidden, kLatentDim),
            "decoder fc1", err))
      return false;
    if (!ck(ops.upsample4_linear(fc1_out.buf(), hidden_f32.buf(), S, kHidden),
            "decoder upsample", err))
      return false;
    if (!scratch.ensure(T, kHidden, 4864, kHidden, kKvDim, err)) return false;
    for (int li = 0; li < kDecoderLayers; ++li) {
      const QwenLayerW& w = dec.l[static_cast<size_t>(li)];
      if (!ck(ops.rmsnorm_bf16(hidden_f32.buf(), w.in_ln, scratch.norm.buf(),
                               T, kHidden, 2, kEps),
              "decoder input norm", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch.norm.buf(), 0, w.q_w, 0, w.q_b, 0,
                            scratch.q.buf(), 0, T, kHidden, kHidden),
              "decoder q_proj", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch.norm.buf(), 0, w.k_w, 0, w.k_b, 0,
                            scratch.k.buf(), 0, T, kKvDim, kHidden),
              "decoder k_proj", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch.norm.buf(), 0, w.v_w, 0, w.v_b, 0,
                            scratch.v.buf(), 0, T, kKvDim, kHidden),
              "decoder v_proj", err))
        return false;
      if (!ck(ops.rope_bf16(scratch.q.buf(), nullptr, T, kLlmHeads, kHeadDim,
                            0, kRopeTheta, 2, 0, 0, 1),
              "decoder q rope", err))
        return false;
      if (!ck(ops.rope_bf16(scratch.k.buf(), nullptr, T, kLlmKvHeads, kHeadDim,
                            0, kRopeTheta, 2, 0, 0, 1),
              "decoder k rope", err))
        return false;
      const int max_keys = std::min(T, kDecoderWindow);
      if (!scratch.ensure_scores(
              static_cast<size_t>(T) * kLlmHeads * max_keys, err))
        return false;
      if (!ck(ops.attention_bf16(scratch.q.buf(), scratch.k.buf(),
                                 scratch.v.buf(), scratch.attn.buf(),
                                 scratch.scores.buf(), T, kLlmHeads,
                                 kLlmKvHeads, kHeadDim, 0, 1, kDecoderWindow,
                                 0, kAttentionScale, max_keys, 0),
              "decoder attention", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch.attn.buf(), 0, w.o_w, 0, nullptr, 0,
                            scratch.o.buf(), 0, T, kHidden, kHidden),
              "decoder o_proj", err))
        return false;
      if (!ck(ops.add_f32_bf16_inplace(hidden_f32.buf(), 0, scratch.o.buf(), 0,
                                       T * kHidden),
              "decoder attn residual", err))
        return false;
      if (!ck(ops.rmsnorm_bf16(hidden_f32.buf(), w.post_ln, scratch.norm.buf(),
                               T, kHidden, 2, kEps),
              "decoder post norm", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch.norm.buf(), 0, w.gate_w, 0, nullptr, 0,
                            scratch.gate.buf(), 0, T, 4864, kHidden),
              "decoder gate_proj", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch.norm.buf(), 0, w.up_w, 0, nullptr, 0,
                            scratch.up.buf(), 0, T, 4864, kHidden),
              "decoder up_proj", err))
        return false;
      if (!ck(ops.swiglu_bf16(scratch.gate.buf(), scratch.up.buf(),
                              scratch.swiglu.buf(), T * 4864),
              "decoder swiglu", err))
        return false;
      if (!ck(ops.gemm_bf16(scratch.swiglu.buf(), 0, w.down_w, 0, nullptr, 0,
                            scratch.o.buf(), 0, T, kHidden, 4864),
              "decoder down_proj", err))
        return false;
      if (!ck(ops.add_f32_bf16_inplace(hidden_f32.buf(), 0, scratch.o.buf(), 0,
                                       T * kHidden),
              "decoder mlp residual", err))
        return false;
    }
    if (!ck(ops.rmsnorm_bf16(hidden_f32.buf(), dec.final_norm, final_f32.buf(),
                             T, kHidden, 3, kEps),
            "decoder final norm", err))
      return false;
    if (!ck(ops.cast_f32_to_bf16(final_f32.buf(), 0, final_bf.buf(), 0,
                                 T * kHidden),
            "decoder cast", err))
      return false;
    if (!ck(ops.gemm_bf16(final_bf.buf(), 0, head_w, 0, head_b, 0,
                          head_out.buf(), 0, T, 3530, kHidden),
            "decoder head", err))
      return false;
    if (!ck(ops.head_spectrum(head_out.buf(), spec.buf(), T, 0, 0),
            "decoder spectrum", err))
      return false;
    if (!ck(ops.audio_head_fft(spec.buf(), tmp.buf(), ifft.buf(), twiddle.buf(),
                               T, 0, 0, 0, 0, 0),
            "decoder fft stage0", err))
      return false;
    if (!ck(ops.audio_head_fft(spec.buf(), tmp.buf(), ifft.buf(), twiddle.buf(),
                               T, 1, 0, 0, 0, 0),
            "decoder fft stage1", err))
      return false;
    if (!ck(ops.head_istft_fold(ifft.buf(), istft_window, istft_out.buf(), T, 0,
                                0, 0),
            "decoder istft", err))
      return false;
    if (!ck(ops.flush(), "decoder sync", err)) return false;
    std::vector<float> raw(static_cast<size_t>(T) * kOutputDim);
    if (!ops.download(istft_out.buf(), raw.data(), raw.size() * 4))
      return fail(err, "ming-tts: istft download failed: " + ops.error());
    voc_secs += secs(t_voc, now());
    if (ctx && ctx->profile_enabled()) {
      const double total_secs = secs(t_total_start, now());
      const VulkanMemoryStats ms = ctx->memory_stats();
      std::fprintf(stderr,
                   "[vulkan-profile] ming-tts total=%.3f s "
                   "llm_backbone=%.3f s flow_head=%.3f s vocoder=%.3f s "
                   "peak_vram_mib=%.1f uma=%d\n",
                   total_secs, llm_secs, flow_secs, voc_secs,
                   static_cast<double>(ms.peak_bytes) / (1024.0 * 1024.0),
                   ms.uma_active ? 1 : 0);
      ctx->dump_profile("ming-tts", true);
    }
    std::vector<float> trimmed = trim_trailing_silence(raw, kSampleRate);
    *wav = std::move(trimmed);
    return true;
  }
};

VkMingTts::VkMingTts(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VkMingTts::~VkMingTts() = default;

bool vk_is_ming_tts_model_dir(const std::string& model_dir) {
  const fs::path dir(model_dir);
  std::string text;
  if (!read_text_file(dir / "config.json", &text, nullptr)) return false;
  std::string jerr;
  auto root = parse_json(text, &jerr);
  if (!root) return false;
  const JsonValue* arch = jget(&*root, "architectures");
  bool ok = false;
  if (arch && arch->type == JsonValue::Type::Array) {
    for (const auto& v : arch->array) {
      if (v.type == JsonValue::Type::String &&
          v.string == "BailingMMNativeForConditionalGeneration")
        ok = true;
    }
  }
  if (!ok) return false;
  return fs::exists(dir / "model.safetensors") &&
         fs::exists(dir / "campplus.onnx") &&
         fs::exists(dir / "vocab.json") && fs::exists(dir / "merges.txt") &&
         fs::exists(dir / "tokenizer_config.json");
}

std::unique_ptr<VkMingTts> VkMingTts::load(const std::string& model_dir,
                                           std::string* error) {
  auto impl = std::make_unique<Impl>();
  const fs::path dir(model_dir);
  impl->dir = dir;
  if (!parse_config(dir, &impl->cfg, error)) return nullptr;
  auto vocab = sonicboom::vocab::load_gpt2_vocab_files(
      dir / "vocab.json", dir / "merges.txt", dir / "tokenizer_config.json");
  if (!vocab) return fail(error, "ming-tts tokenizer: " + vocab.error()), nullptr;
  impl->vocab = std::move(*vocab);
  if (!impl->validate_tokenizer(error)) return nullptr;
  if (!impl->ctx->ok())
    return fail(error, "ming-tts: no Vulkan device available" +
                           (impl->ctx->last_error().empty()
                                ? std::string()
                                : ": " + impl->ctx->last_error())),
           nullptr;
  if (!impl->ops.initialized())
    return fail(error, "ming-tts: Vulkan runtime unavailable: " +
                           impl->ops.error()),
           nullptr;
  if (!impl->load_weights(dir / "model.safetensors", error)) return nullptr;
  if (!impl->bind_weights(error)) return nullptr;
  if (!impl->build_twiddle(error)) return nullptr;
  if (!impl->build_time_embedding(error)) return nullptr;
  auto out = std::unique_ptr<VkMingTts>(new VkMingTts(std::move(impl)));
  out->sample_rate_ = kSampleRate;
  return out;
}

bool VkMingTts::synthesize(const sonicboom::model::MingTtsOptions& options,
                           std::vector<float>* wav, std::string* error) {
  if (!impl_) return fail(error, "ming-tts: model not loaded");
  if (!wav) return fail(error, "ming-tts: null wav output");
  return impl_->synthesize_impl(options, wav, error);
}

}  // namespace sonicboom::vulkan
