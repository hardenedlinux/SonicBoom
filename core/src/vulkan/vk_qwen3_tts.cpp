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

// Portable Vulkan Qwen3-TTS-12Hz CustomVoice executor. Mirrors the CUDA
// backend host orchestration (discrete multi-codebook talker LM in BF16,
// 5-layer code predictor, 12 Hz speech decoder in FP32 with sliding-window
// attention and residual vector quantizer) using the portable TTS/vocoder
// compute shaders. No Vulkan headers leak outside this translation unit.

#include "vk_qwen3_tts.h"

#include "vk_tts_ops.h"

#include <sonicboom/safetensors/reader.h>
#include <sonicboom/vocab/vocab.h>

#include "../safetensors/json.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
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
using sonicboom::model::Qwen3TtsOptions;

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

struct BfEntry {
  VkDeviceBuffer* buf = nullptr;
  std::vector<uint64_t> shape;
};

struct ConvW {
  VkDeviceBuffer* w = nullptr;
  VkDeviceBuffer* bias = nullptr;
  int cout = 0;
  int cin = 0;
  int K = 1;
};

struct TransW {
  VkDeviceBuffer* w = nullptr;
  VkDeviceBuffer* bias = nullptr;  // expanded [s*Cout]
  int cin = 0;
  int cout = 0;
  int s = 1;
  int M = 1;
  int K = 0;
};

struct LayerW {
  VkDeviceBuffer* in_ln = nullptr;
  VkDeviceBuffer* post_ln = nullptr;
  VkDeviceBuffer* q_w = nullptr;
  VkDeviceBuffer* k_w = nullptr;
  VkDeviceBuffer* v_w = nullptr;
  VkDeviceBuffer* o_w = nullptr;
  VkDeviceBuffer* q_norm = nullptr;
  VkDeviceBuffer* k_norm = nullptr;
  VkDeviceBuffer* gate_w = nullptr;
  VkDeviceBuffer* up_w = nullptr;
  VkDeviceBuffer* down_w = nullptr;
};

struct QwenW {
  int layers = 0;
  int hidden = 0;
  int inter = 0;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int q_dim = 0;
  int kv_dim = 0;
  float eps = 1e-6f;
  float theta = 1e6f;
  VkDeviceBuffer* final_norm = nullptr;
  std::vector<LayerW> l;
};

struct GenConfig {
  bool do_sample = true;
  float temperature = 0.9f;
  float top_p = 1.0f;
  int top_k = 50;
  float repetition_penalty = 1.05f;
  bool subtalker_do_sample = true;
  float subtalker_temperature = 0.9f;
  float subtalker_top_p = 1.0f;
  int subtalker_top_k = 50;
  int max_new_tokens = 8192;
};

struct Config {
  int64_t assistant_token_id = 77091;
  int64_t im_start_token_id = 151644;
  int64_t im_end_token_id = 151645;
  int64_t tts_bos_token_id = 151672;
  int64_t tts_eos_token_id = 151673;
  int64_t tts_pad_token_id = 151671;

  int hidden = 2048;
  int inter = 6144;
  int layers = 28;
  int heads = 16;
  int kv_heads = 8;
  int head_dim = 128;
  int vocab = 3072;
  int text_vocab = 151936;
  int num_code_groups = 16;
  float rms_eps = 1e-6f;
  float rope_theta = 1e6f;

  int codec_pad = 2148;
  int codec_bos = 2149;
  int codec_eos = 2150;
  int codec_think = 2154;
  int codec_nothink = 2155;
  int codec_think_bos = 2156;
  int codec_think_eos = 2157;
  std::unordered_map<std::string, int> codec_language_id;
  std::unordered_map<std::string, int> spk_id;
  std::unordered_map<std::string, std::string> spk_dialect;

  int p_hidden = 1024;
  int p_inter = 3072;
  int p_layers = 5;
  int p_heads = 16;
  int p_kv_heads = 8;
  int p_head_dim = 128;
  float p_eps = 1e-6f;
  float p_theta = 1e6f;

  int sample_rate = 24000;
  int decode_upsample_rate = 1920;
  int dec_hidden = 512;
  int dec_heads = 16;
  int dec_head_dim = 64;
  int dec_layers = 8;
  int dec_window = 72;
  float dec_rms_eps = 1e-5f;
  float dec_rope_theta = 10000.0f;
  std::array<int, 4> up_rates{8, 5, 4, 3};
  std::array<int, 2> up_ratios{2, 2};

  GenConfig gen;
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

bool parse_int_map(const JsonValue* o,
                   std::unordered_map<std::string, int>* out) {
  if (!o || o->type != JsonValue::Type::Object) return false;
  for (const auto& kv : o->object) {
    if (kv.second.type != JsonValue::Type::Number) return false;
    const int64_t v = kv.second.is_integer
                          ? kv.second.integer
                          : static_cast<int64_t>(std::llround(kv.second.number));
    (*out)[kv.first] = static_cast<int>(v);
  }
  return true;
}

bool parse_dialect_map(const JsonValue* o,
                       std::unordered_map<std::string, std::string>* out) {
  if (!o || o->type != JsonValue::Type::Object) return false;
  for (const auto& kv : o->object) {
    if (kv.second.type == JsonValue::Type::Bool) {
      if (!kv.second.boolean) continue;
      return false;
    }
    if (kv.second.type != JsonValue::Type::String) return false;
    if (kv.second.string.empty() || kv.second.string == "false") continue;
    (*out)[kv.first] = kv.second.string;
  }
  return true;
}

std::string lower_ascii(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return s;
}

bool parse_config(const fs::path& dir, Config* cfg, std::string* err) {
  std::string text;
  if (!read_text_file(dir / "config.json", &text, err)) return false;
  std::string jerr;
  auto root_opt = parse_json(text, &jerr);
  if (!root_opt) return fail(err, "config.json: " + jerr);
  const JsonValue* root = &*root_opt;

  std::string model_type, tts_model_type, tokenizer_type;
  if (!jstr(root, "model_type", &model_type) || model_type != "qwen3_tts")
    return fail(err, "config.json: unsupported model_type");
  if (!jstr(root, "tts_model_type", &tts_model_type) ||
      tts_model_type != "custom_voice")
    return fail(err, "config.json: only tts_model_type=custom_voice is supported");
  if (!jstr(root, "tokenizer_type", &tokenizer_type) ||
      tokenizer_type != "qwen3_tts_tokenizer_12hz")
    return fail(err, "config.json: unsupported tokenizer_type");

  auto need_int = [&](const JsonValue* o, const char* k, int64_t* out) {
    if (!jint(o, k, out)) {
      fail(err, std::string("config.json: missing/invalid ") + k);
      return false;
    }
    return true;
  };
  if (!need_int(root, "assistant_token_id", &cfg->assistant_token_id) ||
      !need_int(root, "im_start_token_id", &cfg->im_start_token_id) ||
      !need_int(root, "im_end_token_id", &cfg->im_end_token_id) ||
      !need_int(root, "tts_bos_token_id", &cfg->tts_bos_token_id) ||
      !need_int(root, "tts_eos_token_id", &cfg->tts_eos_token_id) ||
      !need_int(root, "tts_pad_token_id", &cfg->tts_pad_token_id))
    return false;

  const JsonValue* tc = jget(root, "talker_config");
  if (!tc || tc->type != JsonValue::Type::Object)
    return fail(err, "config.json: missing talker_config");

  bool attn_bias = false;
  if (jbool(tc, "attention_bias", &attn_bias) && attn_bias)
    return fail(err, "qwen3-tts: attention_bias=true is unsupported");
  bool use_sw = false;
  if (jbool(tc, "use_sliding_window", &use_sw) && use_sw)
    return fail(err, "qwen3-tts: talker sliding window is unsupported");

  const JsonValue* lt = jget(tc, "layer_types");
  if (lt && lt->type != JsonValue::Type::Null) {
    if (lt->type != JsonValue::Type::Array)
      return fail(err, "config.json: invalid talker layer_types");
    for (const auto& v : lt->array) {
      if (v.type != JsonValue::Type::String || v.string != "full_attention")
        return fail(err, "qwen3-tts: only full_attention talker layers supported");
    }
  }

  int64_t iv = 0;
  if (!need_int(tc, "hidden_size", &iv)) return false;
  cfg->hidden = static_cast<int>(iv);
  if (!need_int(tc, "intermediate_size", &iv)) return false;
  cfg->inter = static_cast<int>(iv);
  if (!need_int(tc, "num_hidden_layers", &iv)) return false;
  cfg->layers = static_cast<int>(iv);
  if (!need_int(tc, "num_attention_heads", &iv)) return false;
  cfg->heads = static_cast<int>(iv);
  if (!need_int(tc, "num_key_value_heads", &iv)) return false;
  cfg->kv_heads = static_cast<int>(iv);
  if (!need_int(tc, "head_dim", &iv)) return false;
  cfg->head_dim = static_cast<int>(iv);
  if (!need_int(tc, "vocab_size", &iv)) return false;
  cfg->vocab = static_cast<int>(iv);
  if (!need_int(tc, "text_vocab_size", &iv)) return false;
  cfg->text_vocab = static_cast<int>(iv);
  if (!need_int(tc, "num_code_groups", &iv)) return false;
  cfg->num_code_groups = static_cast<int>(iv);
  double dv = 0.0;
  if (!jnum(tc, "rms_norm_eps", &dv))
    return fail(err, "config.json: missing talker rms_norm_eps");
  cfg->rms_eps = static_cast<float>(dv);
  if (!jnum(tc, "rope_theta", &dv))
    return fail(err, "config.json: missing talker rope_theta");
  cfg->rope_theta = static_cast<float>(dv);
  if (!need_int(tc, "codec_pad_id", &iv)) return false;
  cfg->codec_pad = static_cast<int>(iv);
  if (!need_int(tc, "codec_bos_id", &iv)) return false;
  cfg->codec_bos = static_cast<int>(iv);
  if (!need_int(tc, "codec_eos_token_id", &iv)) return false;
  cfg->codec_eos = static_cast<int>(iv);
  if (!need_int(tc, "codec_think_id", &iv)) return false;
  cfg->codec_think = static_cast<int>(iv);
  if (!need_int(tc, "codec_nothink_id", &iv)) return false;
  cfg->codec_nothink = static_cast<int>(iv);
  if (!need_int(tc, "codec_think_bos_id", &iv)) return false;
  cfg->codec_think_bos = static_cast<int>(iv);
  if (!need_int(tc, "codec_think_eos_id", &iv)) return false;
  cfg->codec_think_eos = static_cast<int>(iv);
  if (!parse_int_map(jget(tc, "codec_language_id"), &cfg->codec_language_id))
    return fail(err, "config.json: invalid talker codec_language_id");
  if (!parse_int_map(jget(tc, "spk_id"), &cfg->spk_id))
    return fail(err, "config.json: invalid talker spk_id");
  if (!parse_dialect_map(jget(tc, "spk_is_dialect"), &cfg->spk_dialect))
    return fail(err, "config.json: invalid talker spk_is_dialect");

  const JsonValue* pc = jget(tc, "code_predictor_config");
  if (!pc || pc->type != JsonValue::Type::Object)
    return fail(err, "config.json: missing code_predictor_config");
  if (!need_int(pc, "hidden_size", &iv)) return false;
  cfg->p_hidden = static_cast<int>(iv);
  if (!need_int(pc, "intermediate_size", &iv)) return false;
  cfg->p_inter = static_cast<int>(iv);
  if (!need_int(pc, "num_hidden_layers", &iv)) return false;
  cfg->p_layers = static_cast<int>(iv);
  if (!need_int(pc, "num_attention_heads", &iv)) return false;
  cfg->p_heads = static_cast<int>(iv);
  if (!need_int(pc, "num_key_value_heads", &iv)) return false;
  cfg->p_kv_heads = static_cast<int>(iv);
  if (!need_int(pc, "head_dim", &iv)) return false;
  cfg->p_head_dim = static_cast<int>(iv);
  if (!jnum(pc, "rms_norm_eps", &dv))
    return fail(err, "config.json: missing predictor rms_norm_eps");
  cfg->p_eps = static_cast<float>(dv);
  if (!jnum(pc, "rope_theta", &dv))
    return fail(err, "config.json: missing predictor rope_theta");
  cfg->p_theta = static_cast<float>(dv);
  const JsonValue* plt = jget(pc, "layer_types");
  if (plt && plt->type == JsonValue::Type::Array) {
    for (const auto& v : plt->array) {
      if (v.type != JsonValue::Type::String || v.string != "full_attention")
        return fail(err, "qwen3-tts: only full_attention predictor layers supported");
    }
  }

  if (cfg->num_code_groups != 16)
    return fail(err, "qwen3-tts: only 16 code groups supported");

  // Speech tokenizer decoder config.
  std::string st_text;
  if (!read_text_file(dir / "speech_tokenizer" / "config.json", &st_text, err))
    return false;
  std::string sjerr;
  auto st_opt = parse_json(st_text, &sjerr);
  if (!st_opt) return fail(err, "speech_tokenizer/config.json: " + sjerr);
  const JsonValue* st = &*st_opt;
  if (!need_int(st, "output_sample_rate", &iv)) return false;
  cfg->sample_rate = static_cast<int>(iv);
  if (!need_int(st, "decode_upsample_rate", &iv)) return false;
  cfg->decode_upsample_rate = static_cast<int>(iv);
  const JsonValue* dc = jget(st, "decoder_config");
  if (!dc || dc->type != JsonValue::Type::Object)
    return fail(err, "speech_tokenizer/config.json: missing decoder_config");
  bool d_bias = false;
  if (jbool(dc, "attention_bias", &d_bias) && d_bias)
    return fail(err, "qwen3-tts: decoder attention_bias unsupported");
  if (!need_int(dc, "hidden_size", &iv)) return false;
  cfg->dec_hidden = static_cast<int>(iv);
  if (!need_int(dc, "num_attention_heads", &iv)) return false;
  cfg->dec_heads = static_cast<int>(iv);
  if (!need_int(dc, "head_dim", &iv)) return false;
  cfg->dec_head_dim = static_cast<int>(iv);
  if (!need_int(dc, "num_hidden_layers", &iv)) return false;
  cfg->dec_layers = static_cast<int>(iv);
  if (!need_int(dc, "sliding_window", &iv)) return false;
  cfg->dec_window = static_cast<int>(iv);
  if (!jnum(dc, "rms_norm_eps", &dv))
    return fail(err, "speech_tokenizer/config.json: missing decoder rms_norm_eps");
  cfg->dec_rms_eps = static_cast<float>(dv);
  if (!jnum(dc, "rope_theta", &dv))
    return fail(err, "speech_tokenizer/config.json: missing decoder rope_theta");
  cfg->dec_rope_theta = static_cast<float>(dv);
  if (cfg->dec_hidden != 512 || cfg->dec_heads != 16 || cfg->dec_head_dim != 64 ||
      cfg->dec_layers != 8 || cfg->dec_window != 72)
    return fail(err, "qwen3-tts: unexpected decoder transformer shape");

  int64_t nq = 0;
  if (!need_int(dc, "num_quantizers", &nq) || nq != 16)
    return fail(err, "qwen3-tts: decoder expects 16 quantizers");
  const JsonValue* ur = jget(dc, "upsample_rates");
  if (!ur || ur->type != JsonValue::Type::Array || ur->array.size() != 4)
    return fail(err, "qwen3-tts: decoder upsample_rates must have 4 entries");
  for (int i = 0; i < 4; ++i) {
    if (ur->array[i].type != JsonValue::Type::Number)
      return fail(err, "qwen3-tts: invalid decoder upsample_rates");
    cfg->up_rates[i] = static_cast<int>(ur->array[i].integer);
  }
  const JsonValue* urat = jget(dc, "upsampling_ratios");
  if (!urat || urat->type != JsonValue::Type::Array || urat->array.size() != 2)
    return fail(err, "qwen3-tts: decoder upsampling_ratios must have 2 entries");
  for (int i = 0; i < 2; ++i) {
    if (urat->array[i].type != JsonValue::Type::Number)
      return fail(err, "qwen3-tts: invalid decoder upsampling_ratios");
    cfg->up_ratios[i] = static_cast<int>(urat->array[i].integer);
  }
  if (cfg->up_rates != std::array<int, 4>{8, 5, 4, 3} ||
      cfg->up_ratios != std::array<int, 2>{2, 2})
    return fail(err, "qwen3-tts: unsupported decoder upsampling schedule");

  // generation_config.json
  std::string gtext;
  if (!read_text_file(dir / "generation_config.json", &gtext, err))
    return false;
  std::string gerr;
  auto g_opt = parse_json(gtext, &gerr);
  if (!g_opt) return fail(err, "generation_config.json: " + gerr);
  const JsonValue* g = &*g_opt;
  jbool(g, "do_sample", &cfg->gen.do_sample);
  jnum(g, "temperature", &dv);
  cfg->gen.temperature = static_cast<float>(dv);
  jnum(g, "top_p", &dv);
  cfg->gen.top_p = static_cast<float>(dv);
  if (jint(g, "top_k", &iv)) cfg->gen.top_k = static_cast<int>(iv);
  jnum(g, "repetition_penalty", &dv);
  cfg->gen.repetition_penalty = static_cast<float>(dv);
  jbool(g, "subtalker_dosample", &cfg->gen.subtalker_do_sample);
  jnum(g, "subtalker_temperature", &dv);
  cfg->gen.subtalker_temperature = static_cast<float>(dv);
  jnum(g, "subtalker_top_p", &dv);
  cfg->gen.subtalker_top_p = static_cast<float>(dv);
  if (jint(g, "subtalker_top_k", &iv))
    cfg->gen.subtalker_top_k = static_cast<int>(iv);
  if (jint(g, "max_new_tokens", &iv))
    cfg->gen.max_new_tokens = static_cast<int>(iv);
  return true;
}

struct SplitMix64 {
  uint64_t state = 0;
  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }
};

struct SampleParams {
  bool do_sample = true;
  float temperature = 0.9f;
  float top_k = 50.0f;
  float top_p = 1.0f;
  float repetition_penalty = 1.05f;
  int eos = -1;
  bool talker_rules = false;
  int suppress_begin = 2048;
  int suppress_end = 3072;
};

int sample_bf16(const uint16_t* logits_bf, int V,
                const std::vector<int32_t>& history, const SampleParams& sp,
                SplitMix64& rng) {
  std::vector<float> scores(static_cast<size_t>(V));
  TtsOps::host_bf16_to_f32(logits_bf, scores.data(), static_cast<size_t>(V));

  if (sp.talker_rules) {
    if (sp.repetition_penalty != 1.0f && !history.empty()) {
      std::vector<int32_t> uniq = history;
      std::sort(uniq.begin(), uniq.end());
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
      for (int32_t t : uniq) {
        if (t < 0 || t >= V) continue;
        const float s = scores[static_cast<size_t>(t)];
        if (s < 0.0f)
          scores[static_cast<size_t>(t)] = s * sp.repetition_penalty;
        else
          scores[static_cast<size_t>(t)] = s / sp.repetition_penalty;
      }
    }
    for (int i = sp.suppress_begin; i < sp.suppress_end && i < V; ++i)
      if (i != sp.eos) scores[static_cast<size_t>(i)] = -INFINITY;
    if (static_cast<int>(history.size()) < 2 && sp.eos >= 0 && sp.eos < V)
      scores[static_cast<size_t>(sp.eos)] = -INFINITY;
  }

  auto argmax = [&]() {
    int best = 0;
    for (int i = 1; i < V; ++i)
      if (scores[static_cast<size_t>(i)] >
          scores[static_cast<size_t>(best)])
        best = i;
    return best;
  };

  if (!sp.do_sample || !(sp.temperature > 0.0f)) return argmax();

  if (sp.temperature != 1.0f) {
    for (float& s : scores)
      if (std::isfinite(s)) s /= sp.temperature;
  }

  const int k = static_cast<int>(sp.top_k);
  if (k > 0 && k < V) {
    std::vector<float> sorted = scores;
    std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(),
                     std::greater<float>());
    const float threshold = sorted[static_cast<size_t>(k - 1)];
    for (float& s : scores)
      if (s < threshold) s = -INFINITY;
  }

  if (sp.top_p < 1.0f) {
    std::vector<int> ord(static_cast<size_t>(V));
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
      if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)])
        return scores[static_cast<size_t>(a)] >
               scores[static_cast<size_t>(b)];
      return a < b;
    });
    double m = -INFINITY;
    for (float s : scores)
      if (s > m) m = s;
    std::vector<double> p(static_cast<size_t>(V), 0.0);
    double sum = 0.0;
    for (int j = 0; j < V; ++j) {
      const float s = scores[static_cast<size_t>(ord[static_cast<size_t>(j)])];
      if (std::isfinite(s)) {
        const double e = std::exp(static_cast<double>(s) - m);
        p[static_cast<size_t>(j)] = e;
        sum += e;
      }
    }
    if (sum > 0.0) {
      double cum_before = 0.0;
      for (int j = 0; j < V; ++j) {
        if (j > 0 && (cum_before / sum) > static_cast<double>(sp.top_p))
          scores[static_cast<size_t>(ord[static_cast<size_t>(j)])] =
              -INFINITY;
        cum_before += p[static_cast<size_t>(j)];
      }
    }
  }

  double m = -INFINITY;
  for (float s : scores)
    if (std::isfinite(s) && s > m) m = s;
  if (m == -INFINITY) return 0;
  std::vector<double> probs(static_cast<size_t>(V), 0.0);
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    const float s = scores[static_cast<size_t>(i)];
    if (std::isfinite(s)) {
      const double e = std::exp(static_cast<double>(s) - m);
      probs[static_cast<size_t>(i)] = e;
      sum += e;
    }
  }
  if (!(sum > 0.0)) return argmax();
  const double r = rng.uniform();
  double acc = 0.0;
  int last = -1;
  for (int i = 0; i < V; ++i) {
    const double p = probs[static_cast<size_t>(i)];
    if (p <= 0.0) continue;
    last = i;
    acc += p / sum;
    if (r < acc) return i;
  }
  return last >= 0 ? last : 0;
}

struct KVCache {
  TtsOps* ops = nullptr;
  int layers = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int cap = 0;
  std::vector<TtsBuf> k;
  std::vector<TtsBuf> v;

  void init(int L, int h, int d) {
    release();
    layers = L;
    kv_heads = h;
    head_dim = d;
    k.resize(static_cast<size_t>(L));
    v.resize(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
      k[static_cast<size_t>(i)].bind(ops);
      v[static_cast<size_t>(i)].bind(ops);
    }
  }
  bool ensure(int need, int past) {
    if (need <= cap) return true;
    int newcap = cap > 0 ? cap : 256;
    while (newcap < need) newcap *= 2;
    const size_t row_bytes =
        static_cast<size_t>(kv_heads) * static_cast<size_t>(head_dim) * 2;
    const uint32_t row_words =
        static_cast<uint32_t>(static_cast<uint64_t>(kv_heads) *
                              static_cast<uint64_t>(head_dim) / 2);
    for (int i = 0; i < layers; ++i) {
      TtsBuf nk(ops);
      if (!nk.reset(static_cast<size_t>(newcap) * row_bytes)) return false;
      if (past > 0 && k[static_cast<size_t>(i)].valid()) {
        const uint32_t nwords =
            static_cast<uint32_t>(static_cast<uint64_t>(past) * row_words);
        if (!ops->copy_words(k[static_cast<size_t>(i)].buf(), 0, nk.buf(), 0,
                             nwords))
          return false;
      }
      k[static_cast<size_t>(i)] = std::move(nk);
      TtsBuf nv(ops);
      if (!nv.reset(static_cast<size_t>(newcap) * row_bytes)) return false;
      if (past > 0 && v[static_cast<size_t>(i)].valid()) {
        const uint32_t nwords =
            static_cast<uint32_t>(static_cast<uint64_t>(past) * row_words);
        if (!ops->copy_words(v[static_cast<size_t>(i)].buf(), 0, nv.buf(), 0,
                             nwords))
          return false;
      }
      v[static_cast<size_t>(i)] = std::move(nv);
    }
    cap = newcap;
    return true;
  }
  void release() {
    k.clear();
    v.clear();
    cap = 0;
    layers = 0;
    kv_heads = 0;
    head_dim = 0;
  }
};

struct Scratch {
  TtsOps* ops = nullptr;
  explicit Scratch(TtsOps* o = nullptr) : ops(o) {
    h.bind(ops);
    norm.bind(ops);
    q.bind(ops);
    k.bind(ops);
    v.bind(ops);
    attn.bind(ops);
    proj.bind(ops);
    gate.bind(ops);
    up.bind(ops);
    scores.bind(ops);
  }
  int rows = 0;
  int hidden = 0;
  int inter = 0;
  int qdim = 0;
  int kvdim = 0;
  TtsBuf h, norm, q, k, v, attn, proj, gate, up, scores;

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
        h.reset(r * H * 2) && norm.reset(r * H * 2) &&
        q.reset(r * QD * 2) && k.reset(r * KD * 2) &&
        v.reset(r * KD * 2) && attn.reset(r * QD * 2) &&
        proj.reset(r * H * 2) && gate.reset(r * I * 2) &&
        up.reset(r * I * 2);
    if (!ok)
      return fail(err, "qwen3-tts: scratch allocation failed: " + ops->error());
    return true;
  }
  bool ensure_scores(size_t n_floats, std::string* err) {
    if (!scores.reset(n_floats * sizeof(float)))
      return fail(err, "qwen3-tts: scratch allocation failed: " + ops->error());
    return true;
  }
  void release() {
    rows = hidden = inter = qdim = kvdim = 0;
    h.clear();
    norm.clear();
    q.clear();
    k.clear();
    v.clear();
    attn.clear();
    proj.clear();
    gate.clear();
    up.clear();
    scores.clear();
  }
};

}  // namespace

struct VkQwen3Tts::Impl {
  VkContext* ctx = nullptr;
  TtsOps ops;
  fs::path dir;
  Config cfg;
  sonicboom::vocab::Vocab vocab;

  std::vector<std::unique_ptr<TtsBuf>> owned;
  std::unordered_map<std::string, VkDeviceBuffer*> fptr;
  std::unordered_map<std::string, BfEntry> bf;
  std::unordered_map<std::string, ConvW> conv;
  std::unordered_map<std::string, TransW> trans;
  TransW trans_upsample[2];
  TransW trans_dec[4];
  ConvW conv_dec0;
  ConvW conv_dec6;
  ConvW quant_first_out;
  ConvW quant_rest_out;
  VkDeviceBuffer* codebooks = nullptr;

  struct TalkerW {
    QwenW q;
    VkDeviceBuffer* text_emb = nullptr;
    VkDeviceBuffer* codec_emb = nullptr;
    VkDeviceBuffer* codec_head = nullptr;
    VkDeviceBuffer* fc1_w = nullptr;
    VkDeviceBuffer* fc1_b = nullptr;
    VkDeviceBuffer* fc2_w = nullptr;
    VkDeviceBuffer* fc2_b = nullptr;
  } talker;
  struct PredW {
    QwenW q;
    VkDeviceBuffer* proj_w = nullptr;
    VkDeviceBuffer* proj_b = nullptr;
    VkDeviceBuffer* lm[15] = {};
    VkDeviceBuffer* emb[15] = {};
  } pred;

  KVCache talker_kv, pred_kv;
  Scratch tscratch, pscratch;
  TtsBuf talker_out, pred_out;
  TtsBuf pred_cat, pred_proj, pred_logits, pred_emb, id_dev;
  TtsBuf dec_col;

  Impl() : tscratch(&ops), pscratch(&ops) {
    ctx = &VkContext::get();
    talker_kv.ops = &ops;
    pred_kv.ops = &ops;
    talker_out.bind(&ops);
    pred_out.bind(&ops);
    pred_cat.bind(&ops);
    pred_proj.bind(&ops);
    pred_logits.bind(&ops);
    pred_emb.bind(&ops);
    id_dev.bind(&ops);
    dec_col.bind(&ops);
  }

  bool ck(bool r, const char* what, std::string* err) {
    if (r) return true;
    if (err)
      *err = std::string("qwen3-tts: ") + what + " failed: " + ops.error();
    return false;
  }

  VkDeviceBuffer* new_buf(size_t bytes) {
    auto b = std::make_unique<TtsBuf>(&ops);
    if (!b->reset(bytes)) return nullptr;
    VkDeviceBuffer* raw = b->buf();
    owned.push_back(std::move(b));
    return raw;
  }

  VkDeviceBuffer* get_f(const std::string& name) const {
    auto it = fptr.find(name);
    return it == fptr.end() ? nullptr : it->second;
  }
  bool require_f(const std::string& name, VkDeviceBuffer** out,
                 std::string* err) const {
    VkDeviceBuffer* p = get_f(name);
    if (!p) return fail(err, "qwen3-tts: missing tensor " + name);
    *out = p;
    return true;
  }
  VkDeviceBuffer* bf_bind(const std::string& name,
                          std::initializer_list<int64_t> dims,
                          std::string* err) const {
    auto it = bf.find(name);
    if (it == bf.end())
      return fail(err, "qwen3-tts: missing tensor " + name), nullptr;
    if (it->second.shape.size() != dims.size())
      return fail(err, "qwen3-tts: shape mismatch for " + name), nullptr;
    size_t idx = 0;
    for (int64_t d : dims) {
      if (d < 0 || static_cast<uint64_t>(d) != it->second.shape[idx])
        return fail(err, "qwen3-tts: shape mismatch for " + name), nullptr;
      ++idx;
    }
    return it->second.buf;
  }
  bool bind_qwen(const std::string& prefix, int layers, int hidden, int inter,
                 int heads, int kv_heads, int head_dim, float eps, float theta,
                 const std::string& norm_name, QwenW* out, std::string* err) {
    out->layers = layers;
    out->hidden = hidden;
    out->inter = inter;
    out->heads = heads;
    out->kv_heads = kv_heads;
    out->head_dim = head_dim;
    out->q_dim = heads * head_dim;
    out->kv_dim = kv_heads * head_dim;
    out->eps = eps;
    out->theta = theta;
    out->final_norm = bf_bind(norm_name, {hidden}, err);
    if (!out->final_norm) return false;
    out->l.clear();
    out->l.resize(static_cast<size_t>(layers));
    for (int i = 0; i < layers; ++i) {
      const std::string lp = prefix + std::to_string(i) + ".";
      LayerW& lw = out->l[static_cast<size_t>(i)];
      lw.in_ln = bf_bind(lp + "input_layernorm.weight", {hidden}, err);
      lw.post_ln =
          bf_bind(lp + "post_attention_layernorm.weight", {hidden}, err);
      lw.q_w = bf_bind(lp + "self_attn.q_proj.weight",
                       {out->q_dim, hidden}, err);
      lw.k_w = bf_bind(lp + "self_attn.k_proj.weight",
                       {out->kv_dim, hidden}, err);
      lw.v_w = bf_bind(lp + "self_attn.v_proj.weight",
                       {out->kv_dim, hidden}, err);
      lw.o_w = bf_bind(lp + "self_attn.o_proj.weight",
                       {hidden, out->q_dim}, err);
      lw.q_norm = bf_bind(lp + "self_attn.q_norm.weight", {head_dim}, err);
      lw.k_norm = bf_bind(lp + "self_attn.k_norm.weight", {head_dim}, err);
      lw.gate_w =
          bf_bind(lp + "mlp.gate_proj.weight", {inter, hidden}, err);
      lw.up_w = bf_bind(lp + "mlp.up_proj.weight", {inter, hidden}, err);
      lw.down_w =
          bf_bind(lp + "mlp.down_proj.weight", {hidden, inter}, err);
      if (!lw.in_ln || !lw.post_ln || !lw.q_w || !lw.k_w || !lw.v_w ||
          !lw.o_w || !lw.q_norm || !lw.k_norm || !lw.gate_w || !lw.up_w ||
          !lw.down_w)
        return false;
    }
    return true;
  }

  bool load_bf16_model(const fs::path& path, std::string* err) {
    auto rd = Reader::load(path);
    if (!rd)
      return fail(err, "cannot read " + path.string() + ": " + rd.error().message);
    const Reader& reader = *rd;
    for (const TensorInfo& t : reader.tensors()) {
      if (t.dtype != DType::BF16)
        return fail(err, "qwen3-tts: expected BF16 tensor " + t.name);
      if (t.shape.empty())
        return fail(err, "qwen3-tts: scalar tensor unsupported " + t.name);
      auto sp = reader.tensor_data(t);
      if (!sp || sp->size() != t.n_elements * 2)
        return fail(err, "qwen3-tts: bad tensor data " + t.name);
      VkDeviceBuffer* b = new_buf(sp->size());
      if (!b)
        return fail(err, "qwen3-tts: device allocation failed loading " + t.name +
                             ": " + ops.error());
      if (!ops.upload(b, sp->data(), sp->size()))
        return fail(err, "qwen3-tts: upload failed " + t.name + ": " +
                             ops.error());
      BfEntry e;
      e.buf = b;
      e.shape = t.shape;
      bf[t.name] = std::move(e);
    }
    return true;
  }

  bool load_decoder(const fs::path& path, std::string* err) {
    auto rd = Reader::load(path);
    if (!rd)
      return fail(err, "cannot read " + path.string() + ": " + rd.error().message);
    const Reader& reader = *rd;

    auto span_f32 = [](const std::span<const std::byte>& sp,
                       std::vector<float>* out) -> bool {
      if (sp.size() % 4) return false;
      const size_t n = sp.size() / 4;
      out->resize(n);
      if (n) std::memcpy(out->data(), sp.data(), sp.size());
      return true;
    };

    // Pass 1: rank <= 2 tensors (raw F32 upload / exp for SnakeBeta alpha,beta).
    std::vector<const TensorInfo*> rank3;
    for (const TensorInfo& t : reader.tensors()) {
      if (t.name.rfind("decoder.", 0) != 0) continue;
      if (t.dtype != DType::F32)
        return fail(err, "qwen3-tts: expected F32 tensor " + t.name);
      if (t.name.find("._codebook.") != std::string::npos) continue;
      if (t.shape.size() == 3) {
        rank3.push_back(&t);
        continue;
      }
      if (t.shape.size() > 3)
        return fail(err, "qwen3-tts: unsupported rank for " + t.name);
      auto sp = reader.tensor_data(t);
      if (!sp) return fail(err, "qwen3-tts: bad tensor data " + t.name);
      const size_t nbytes = sp->size();
      const bool is_snake =
          t.name.size() >= 6 &&
          (t.name.compare(t.name.size() - 6, 6, ".alpha") == 0 ||
           t.name.compare(t.name.size() - 5, 5, ".beta") == 0);
      if (is_snake) {
        std::vector<float> vals;
        if (!span_f32(*sp, &vals))
          return fail(err, "qwen3-tts: bad F32 data " + t.name);
        for (float& v : vals) v = std::exp(v);
        VkDeviceBuffer* b = new_buf(vals.size() * 4);
        if (!b) return fail(err, "qwen3-tts: device allocation failed");
        if (!ops.upload(b, vals.data(), vals.size() * 4))
          return fail(err, "qwen3-tts: upload failed: " + ops.error());
        fptr[t.name] = b;
      } else {
        VkDeviceBuffer* b = new_buf(nbytes);
        if (!b) return fail(err, "qwen3-tts: device allocation failed");
        if (!ops.upload(b, sp->data(), nbytes))
          return fail(err, "qwen3-tts: upload failed: " + ops.error());
        fptr[t.name] = b;
      }
    }

    // Quantizer codebooks (normalized embedding_sum / max(cluster_usage,1e-5)).
    {
      const size_t per = static_cast<size_t>(2048) * 256;
      std::vector<float> all(16 * per, 0.0f);
      for (int q = 0; q < 16; ++q) {
        const std::string base =
            q == 0 ? std::string("decoder.quantizer.rvq_first.vq.layers.0._codebook")
                   : (std::string("decoder.quantizer.rvq_rest.vq.layers.") +
                      std::to_string(q - 1) + "._codebook");
        const TensorInfo* ts = reader.tensor(base + ".embedding_sum");
        const TensorInfo* tu = reader.tensor(base + ".cluster_usage");
        if (!ts || !tu)
          return fail(err, "qwen3-tts: missing codebook " + base);
        if (ts->shape.size() != 2 || ts->shape[0] != 2048 ||
            ts->shape[1] != 256 || tu->shape.size() != 1 ||
            tu->shape[0] != 2048)
          return fail(err, "qwen3-tts: codebook shape mismatch " + base);
        auto sp_s = reader.tensor_data(*ts);
        auto sp_u = reader.tensor_data(*tu);
        if (!sp_s || !sp_u)
          return fail(err, "qwen3-tts: bad codebook data " + base);
        std::vector<float> es, usage;
        if (!span_f32(*sp_s, &es) || !span_f32(*sp_u, &usage))
          return fail(err, "qwen3-tts: bad codebook F32 data " + base);
        float* dst = all.data() + static_cast<size_t>(q) * per;
        for (int r = 0; r < 2048; ++r) {
          float denom = usage[static_cast<size_t>(r)];
          if (denom < 1e-5f) denom = 1e-5f;
          const float* src = es.data() + static_cast<size_t>(r) * 256;
          float* drow = dst + static_cast<size_t>(r) * 256;
          for (int d = 0; d < 256; ++d) drow[d] = src[d] / denom;
        }
      }
      VkDeviceBuffer* b = new_buf(all.size() * 4);
      if (!b) return fail(err, "qwen3-tts: device allocation failed for codebooks");
      if (!ops.upload(b, all.data(), all.size() * 4))
        return fail(err, "qwen3-tts: codebook upload failed: " + ops.error());
      codebooks = b;
    }

    // Pass 2: rank 3 tensors.
    for (const TensorInfo* tp : rank3) {
      const TensorInfo& t = *tp;
      if (t.shape.size() != 3)
        return fail(err, "qwen3-tts: expected rank 3 for " + t.name);
      auto sp = reader.tensor_data(t);
      if (!sp) return fail(err, "qwen3-tts: bad tensor data " + t.name);
      std::vector<float> src;
      if (!span_f32(*sp, &src))
        return fail(err, "qwen3-tts: bad F32 data " + t.name);

      int s = 0;
      if (t.name == "decoder.upsample.0.0.conv.weight" ||
          t.name == "decoder.upsample.1.0.conv.weight") {
        s = 2;
      } else if (t.name.rfind("decoder.decoder.", 0) == 0) {
        for (int b = 1; b <= 4; ++b) {
          const std::string nm =
              "decoder.decoder." + std::to_string(b) + ".block.1.conv.weight";
          if (t.name == nm) s = cfg.up_rates[static_cast<size_t>(b - 1)];
        }
      }

      if (s > 0) {
        const int64_t cin = static_cast<int64_t>(t.shape[0]);
        const int64_t cout = static_cast<int64_t>(t.shape[1]);
        const int64_t K = static_cast<int64_t>(t.shape[2]);
        const int64_t M = (K + s - 1) / s;
        const int64_t cols = M * cin;
        std::vector<float> packed(static_cast<size_t>(s * cout * cols), 0.0f);
        for (int64_t r = 0; r < s; ++r) {
          for (int64_t oc = 0; oc < cout; ++oc) {
            for (int64_t m = 0; m < M; ++m) {
              const int64_t k = r + m * s;
              if (k >= K) continue;
              float* dst = packed.data() +
                           static_cast<size_t>((r * cout + oc) * cols + m * cin);
              for (int64_t ic = 0; ic < cin; ++ic) {
                dst[ic] = src[static_cast<size_t>((ic * cout + oc) * K + k)];
              }
            }
          }
        }
        VkDeviceBuffer* wb = new_buf(packed.size() * 4);
        if (!wb) return fail(err, "qwen3-tts: device allocation failed for " + t.name);
        if (!ops.upload(wb, packed.data(), packed.size() * 4))
          return fail(err, "qwen3-tts: upload failed for " + t.name);

        VkDeviceBuffer* bias_ptr = nullptr;
        const std::string bname =
            t.name.substr(0, t.name.size() - 7) + ".bias";
        const TensorInfo* tb = reader.tensor(bname);
        if (tb) {
          auto sb = reader.tensor_data(*tb);
          if (!sb) return fail(err, "qwen3-tts: bad bias data " + bname);
          std::vector<float> bv;
          if (!span_f32(*sb, &bv) || static_cast<int64_t>(bv.size()) != cout)
            return fail(err, "qwen3-tts: bias shape mismatch " + bname);
          std::vector<float> rep(static_cast<size_t>(s * cout));
          for (int64_t r = 0; r < s; ++r)
            for (int64_t oc = 0; oc < cout; ++oc)
              rep[static_cast<size_t>(r * cout + oc)] =
                  bv[static_cast<size_t>(oc)];
          VkDeviceBuffer* bb = new_buf(rep.size() * 4);
          if (!bb)
            return fail(err, "qwen3-tts: device allocation failed for " + bname);
          if (!ops.upload(bb, rep.data(), rep.size() * 4))
            return fail(err, "qwen3-tts: upload failed for " + bname);
          bias_ptr = bb;
        }
        TransW tw;
        tw.w = wb;
        tw.bias = bias_ptr;
        tw.cin = static_cast<int>(cin);
        tw.cout = static_cast<int>(cout);
        tw.s = s;
        tw.M = static_cast<int>(M);
        tw.K = static_cast<int>(K);
        trans[t.name] = tw;
        continue;
      }

      if (t.name.find(".dwconv.") != std::string::npos) {
        VkDeviceBuffer* b = new_buf(sp->size());
        if (!b)
          return fail(err, "qwen3-tts: device allocation failed for " + t.name);
        if (!ops.upload(b, sp->data(), sp->size()))
          return fail(err, "qwen3-tts: upload failed for " + t.name);
        fptr[t.name] = b;
        continue;
      }

      // Standard Conv1d [Cout, Cin, K] -> [Cout, K*Cin].
      const int64_t cout = static_cast<int64_t>(t.shape[0]);
      const int64_t cin = static_cast<int64_t>(t.shape[1]);
      const int64_t K = static_cast<int64_t>(t.shape[2]);
      std::vector<float> packed(static_cast<size_t>(cout * K * cin));
      for (int64_t oc = 0; oc < cout; ++oc)
        for (int64_t kk = 0; kk < K; ++kk)
          for (int64_t ic = 0; ic < cin; ++ic)
            packed[static_cast<size_t>((oc * K + kk) * cin + ic)] =
                src[static_cast<size_t>((oc * cin + ic) * K + kk)];
      VkDeviceBuffer* wb = new_buf(packed.size() * 4);
      if (!wb)
        return fail(err, "qwen3-tts: device allocation failed for " + t.name);
      if (!ops.upload(wb, packed.data(), packed.size() * 4))
        return fail(err, "qwen3-tts: upload failed for " + t.name);
      const std::string bname =
          t.name.substr(0, t.name.size() - 7) + ".bias";
      ConvW cw;
      cw.w = wb;
      cw.bias = get_f(bname);
      cw.cout = static_cast<int>(cout);
      cw.cin = static_cast<int>(cin);
      cw.K = static_cast<int>(K);
      conv[t.name] = cw;
    }

    // Resolve convenience table entries.
    auto get_trans = [&](const std::string& n, TransW* out) -> bool {
      auto it = trans.find(n);
      if (it == trans.end())
        return fail(err, "qwen3-tts: missing weight " + n);
      *out = it->second;
      return true;
    };
    auto get_conv_ld = [&](const std::string& n, ConvW* out) -> bool {
      auto it = conv.find(n);
      if (it == conv.end())
        return fail(err, "qwen3-tts: missing weight " + n);
      *out = it->second;
      return true;
    };
    if (!get_trans("decoder.upsample.0.0.conv.weight", &trans_upsample[0]) ||
        !get_trans("decoder.upsample.1.0.conv.weight", &trans_upsample[1]) ||
        !get_trans("decoder.decoder.1.block.1.conv.weight", &trans_dec[0]) ||
        !get_trans("decoder.decoder.2.block.1.conv.weight", &trans_dec[1]) ||
        !get_trans("decoder.decoder.3.block.1.conv.weight", &trans_dec[2]) ||
        !get_trans("decoder.decoder.4.block.1.conv.weight", &trans_dec[3]) ||
        !get_conv_ld("decoder.decoder.0.conv.weight", &conv_dec0) ||
        !get_conv_ld("decoder.decoder.6.conv.weight", &conv_dec6) ||
        !get_conv_ld("decoder.quantizer.rvq_first.output_proj.weight",
                     &quant_first_out) ||
        !get_conv_ld("decoder.quantizer.rvq_rest.output_proj.weight",
                     &quant_rest_out))
      return false;
    return true;
  }

  bool bind_weights(std::string* err) {
    // Talker.
    talker.text_emb = bf_bind("talker.model.text_embedding.weight",
                              {cfg.text_vocab, cfg.hidden}, err);
    talker.codec_emb = bf_bind("talker.model.codec_embedding.weight",
                               {cfg.vocab, cfg.hidden}, err);
    talker.codec_head = bf_bind("talker.codec_head.weight",
                                {cfg.vocab, cfg.hidden}, err);
    talker.fc1_w = bf_bind("talker.text_projection.linear_fc1.weight",
                           {cfg.hidden, cfg.hidden}, err);
    talker.fc1_b = bf_bind("talker.text_projection.linear_fc1.bias",
                           {cfg.hidden}, err);
    talker.fc2_w = bf_bind("talker.text_projection.linear_fc2.weight",
                           {cfg.hidden, cfg.hidden}, err);
    talker.fc2_b = bf_bind("talker.text_projection.linear_fc2.bias",
                           {cfg.hidden}, err);
    if (!talker.text_emb || !talker.codec_emb || !talker.codec_head ||
        !talker.fc1_w || !talker.fc1_b || !talker.fc2_w || !talker.fc2_b)
      return false;
    if (!bind_qwen("talker.model.layers.", cfg.layers, cfg.hidden, cfg.inter,
                   cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rms_eps,
                   cfg.rope_theta, "talker.model.norm.weight", &talker.q, err))
      return false;

    // Predictor.
    pred.proj_w = bf_bind("talker.code_predictor.small_to_mtp_projection.weight",
                          {cfg.p_hidden, cfg.hidden}, err);
    pred.proj_b = bf_bind("talker.code_predictor.small_to_mtp_projection.bias",
                          {cfg.p_hidden}, err);
    if (!pred.proj_w || !pred.proj_b) return false;
    for (int i = 0; i < 15; ++i) {
      const std::string emb =
          "talker.code_predictor.model.codec_embedding." + std::to_string(i) +
          ".weight";
      const std::string lm =
          "talker.code_predictor.lm_head." + std::to_string(i) + ".weight";
      pred.emb[i] = bf_bind(emb, {2048, cfg.hidden}, err);
      pred.lm[i] = bf_bind(lm, {2048, cfg.p_hidden}, err);
      if (!pred.emb[i] || !pred.lm[i]) return false;
    }
    if (!bind_qwen("talker.code_predictor.model.layers.", cfg.p_layers,
                   cfg.p_hidden, cfg.p_inter, cfg.p_heads, cfg.p_kv_heads,
                   cfg.p_head_dim, cfg.p_eps, cfg.p_theta,
                   "talker.code_predictor.model.norm.weight", &pred.q, err))
      return false;
    return true;
  }

  bool qwen_forward(const QwenW& w, KVCache& kv, Scratch& sc,
                    VkDeviceBuffer* src_dev, int T, int past,
                    VkDeviceBuffer* out_dev, std::string* err) {
    const int H = w.hidden;
    const int I = w.inter;
    const int QD = w.q_dim;
    const int KD = w.kv_dim;
    if (!kv.ensure(past + T, past))
      return fail(err, "qwen3-tts: KV allocation failed: " + ops.error());
    if (!sc.ensure(T, H, I, QD, KD, err)) return false;
    if (!ck(ops.copy_words(src_dev, 0, sc.h.buf(), 0,
                           static_cast<uint32_t>(static_cast<uint64_t>(T) * H / 2)),
            "copy input", err))
      return false;
    const float scale =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(w.head_dim)));
    const uint32_t row_words = static_cast<uint32_t>(
        static_cast<uint64_t>(w.kv_heads) * w.head_dim / 2);
    for (int li = 0; li < w.layers; ++li) {
      const LayerW& lw = w.l[static_cast<size_t>(li)];
      if (!ck(ops.rmsnorm_bf16(sc.h.buf(), lw.in_ln, sc.norm.buf(), T, H, 0,
                               w.eps),
              "rmsnorm", err))
        return false;
      if (!ck(ops.gemm_bf16(sc.norm.buf(), 0, lw.q_w, 0, nullptr, 0,
                            sc.q.buf(), 0, T, QD, H),
              "q_proj", err) ||
          !ck(ops.gemm_bf16(sc.norm.buf(), 0, lw.k_w, 0, nullptr, 0,
                            sc.k.buf(), 0, T, KD, H),
              "k_proj", err) ||
          !ck(ops.gemm_bf16(sc.norm.buf(), 0, lw.v_w, 0, nullptr, 0,
                            sc.v.buf(), 0, T, KD, H),
              "v_proj", err))
        return false;
      if ((w.head_dim % 4u) == 0u) {
        if (!ck(ops.rmsnorm_rope_bf16(sc.q.buf(), lw.q_norm, sc.q.buf(), T,
                                      w.heads, w.head_dim, past, w.theta,
                                      w.eps),
                "q norm+rope", err) ||
            !ck(ops.rmsnorm_rope_bf16(sc.k.buf(), lw.k_norm, sc.k.buf(), T,
                                      w.kv_heads, w.head_dim, past, w.theta,
                                      w.eps),
                "k norm+rope", err))
          return false;
      } else {
        if (!ck(ops.rmsnorm_bf16(sc.q.buf(), lw.q_norm, sc.q.buf(),
                                 T * w.heads, w.head_dim, 0, w.eps),
                "q_norm", err) ||
            !ck(ops.rmsnorm_bf16(sc.k.buf(), lw.k_norm, sc.k.buf(),
                                 T * w.kv_heads, w.head_dim, 0, w.eps),
                "k_norm", err))
          return false;
        if (!ck(ops.rope_bf16(sc.q.buf(), nullptr, T, w.heads, w.head_dim,
                              past, w.theta, 1),
                "rope q", err) ||
            !ck(ops.rope_bf16(sc.k.buf(), nullptr, T, w.kv_heads, w.head_dim,
                              past, w.theta, 1),
                "rope k", err))
          return false;
      }
      if (!ck(ops.copy_words(sc.k.buf(), 0, kv.k[static_cast<size_t>(li)].buf(),
                             static_cast<uint32_t>(
                                 static_cast<uint64_t>(past) * row_words),
                             static_cast<uint32_t>(
                                 static_cast<uint64_t>(T) * row_words)),
              "kv_store", err) ||
          !ck(ops.copy_words(sc.v.buf(), 0, kv.v[static_cast<size_t>(li)].buf(),
                             static_cast<uint32_t>(
                                 static_cast<uint64_t>(past) * row_words),
                             static_cast<uint32_t>(
                                 static_cast<uint64_t>(T) * row_words)),
              "kv_store", err))
        return false;
      if (!sc.ensure_scores(static_cast<size_t>(T) * w.heads * (past + T),
                            err))
        return false;
      if (!ck(ops.attention_bf16(
                  sc.q.buf(), kv.k[static_cast<size_t>(li)].buf(),
                  kv.v[static_cast<size_t>(li)].buf(), sc.attn.buf(),
                  sc.scores.buf(), T, w.heads, w.kv_heads, w.head_dim, past, 1,
                  0, 5, scale, past + T, 0),
              "attention", err))
        return false;
      if (!ck(ops.gemm_bf16(sc.attn.buf(), 0, lw.o_w, 0, nullptr, 0,
                            sc.proj.buf(), 0, T, H, QD),
              "o_proj", err) ||
          !ck(ops.add_bf16_inplace(
                  sc.h.buf(), sc.proj.buf(),
                  static_cast<uint32_t>(static_cast<uint64_t>(T) * H)),
              "attn residual", err))
        return false;
      if (!ck(ops.rmsnorm_bf16(sc.h.buf(), lw.post_ln, sc.norm.buf(), T, H, 0,
                               w.eps),
              "post rmsnorm", err))
        return false;
      if (!ck(ops.gemm_bf16(sc.norm.buf(), 0, lw.gate_w, 0, nullptr, 0,
                            sc.gate.buf(), 0, T, I, H),
              "gate_proj", err) ||
          !ck(ops.gemm_bf16(sc.norm.buf(), 0, lw.up_w, 0, nullptr, 0,
                            sc.up.buf(), 0, T, I, H),
              "up_proj", err) ||
          !ck(ops.swiglu_bf16(sc.gate.buf(), sc.up.buf(), sc.gate.buf(),
                              static_cast<uint32_t>(
                                  static_cast<uint64_t>(T) * I)),
              "swiglu", err) ||
          !ck(ops.gemm_bf16(sc.gate.buf(), 0, lw.down_w, 0, nullptr, 0,
                            sc.proj.buf(), 0, T, H, I),
              "down_proj", err) ||
          !ck(ops.add_bf16_inplace(
                  sc.h.buf(), sc.proj.buf(),
                  static_cast<uint32_t>(static_cast<uint64_t>(T) * H)),
              "mlp residual", err))
        return false;
    }
    if (!ck(ops.rmsnorm_bf16(sc.h.buf(), w.final_norm, out_dev, T, H, 0,
                             w.eps),
            "final norm", err))
      return false;
    return true;
  }

  bool text_projection_rows(const std::vector<int32_t>& ids,
                            std::vector<uint16_t>* out_host,
                            std::string* err) {
    const int n = static_cast<int>(ids.size());
    out_host->clear();
    if (n == 0) return true;
    const int H = cfg.hidden;
    const uint32_t un = static_cast<uint32_t>(n);
    TtsBuf ids_dev(&ops), x_dev(&ops), h_dev(&ops), y_dev(&ops);
    if (!ids_dev.reset(static_cast<size_t>(n) * 4) ||
        !x_dev.reset(static_cast<size_t>(n) * H * 2) ||
        !h_dev.reset(static_cast<size_t>(n) * H * 2) ||
        !y_dev.reset(static_cast<size_t>(n) * H * 2))
      return fail(err, "qwen3-tts: device allocation failed");
    if (!ck(ops.upload(ids_dev.buf(), ids.data(), static_cast<size_t>(n) * 4),
            "upload ids", err))
      return false;
    if (!ck(ops.embed_gather_bf16(talker.text_emb, 0, ids_dev.buf(), 0,
                                  x_dev.buf(), 0, un, static_cast<uint32_t>(H)),
            "text embedding", err))
      return false;
    if (!ck(ops.gemm_bf16(x_dev.buf(), 0, talker.fc1_w, 0, talker.fc1_b, 0,
                          h_dev.buf(), 0, un, static_cast<uint32_t>(H),
                          static_cast<uint32_t>(H)),
            "text fc1", err))
      return false;
    if (!ck(ops.silu_bf16(h_dev.buf(), h_dev.buf(),
                          static_cast<uint32_t>(static_cast<uint64_t>(n) * H)),
            "text silu", err))
      return false;
    if (!ck(ops.gemm_bf16(h_dev.buf(), 0, talker.fc2_w, 0, talker.fc2_b, 0,
                          y_dev.buf(), 0, un, static_cast<uint32_t>(H),
                          static_cast<uint32_t>(H)),
            "text fc2", err))
      return false;
    out_host->resize(static_cast<size_t>(n) * H);
    if (!ck(ops.download(y_dev.buf(), out_host->data(),
                         static_cast<size_t>(n) * H * 2),
            "download text projection", err))
      return false;
    return true;
  }

  bool gather_codec_rows(const std::vector<int32_t>& ids,
                         std::vector<uint16_t>* out_host, std::string* err) {
    const int n = static_cast<int>(ids.size());
    const int H = cfg.hidden;
    TtsBuf ids_dev(&ops), out_dev(&ops);
    if (!ids_dev.reset(static_cast<size_t>(n) * 4) ||
        !out_dev.reset(static_cast<size_t>(n) * H * 2))
      return fail(err, "qwen3-tts: device allocation failed");
    if (!ck(ops.upload(ids_dev.buf(), ids.data(), static_cast<size_t>(n) * 4),
            "upload codec ids", err))
      return false;
    if (!ck(ops.embed_gather_bf16(talker.codec_emb, 0, ids_dev.buf(), 0,
                                  out_dev.buf(), 0, static_cast<uint32_t>(n),
                                  static_cast<uint32_t>(H)),
            "codec embedding", err))
      return false;
    out_host->resize(static_cast<size_t>(n) * H);
    if (!ck(ops.download(out_dev.buf(), out_host->data(),
                         static_cast<size_t>(n) * H * 2),
            "download codec embeddings", err))
      return false;
    return true;
  }

  bool conv1d_f32(VkDeviceBuffer* x, int64_t T, const ConvW& cw, int64_t dil,
                  TtsBuf& out, std::string* err) {
    if (!out.reset(static_cast<size_t>(T) * cw.cout * 4))
      return fail(err, "qwen3-tts: decoder allocation failed");
    if (cw.K == 1) {
      return ck(ops.gemm_f32(x, 0, cw.w, 0, cw.bias, 0, out.buf(), 0,
                             static_cast<uint32_t>(T),
                             static_cast<uint32_t>(cw.cout),
                             static_cast<uint32_t>(cw.cin)),
                "decoder conv1d k1", err);
    }
    const int64_t cap = 8000000;
    int64_t band = cap / (static_cast<int64_t>(cw.K) * cw.cin);
    if (band < 1) band = 1;
    if (band > T) band = T;
    const size_t colbytes =
        static_cast<size_t>(band) * cw.K * cw.cin * 4;
    if (!dec_col.reset(colbytes))
      return fail(err, "qwen3-tts: decoder col allocation failed: " +
                           ops.error());
    for (int64_t t0 = 0; t0 < T; t0 += band) {
      const int64_t b = std::min(band, T - t0);
      if (!ck(ops.conv_im2col(x, dec_col.buf(),
                              static_cast<uint32_t>(t0),
                              static_cast<uint32_t>(b),
                              static_cast<uint32_t>(T),
                              static_cast<uint32_t>(cw.cin),
                              static_cast<uint32_t>(cw.K),
                              static_cast<uint32_t>(dil)),
              "conv im2col", err))
        return false;
      if (!ck(ops.gemm_f32(
                  dec_col.buf(), 0, cw.w, 0, cw.bias, 0, out.buf(),
                  static_cast<uint32_t>(static_cast<uint64_t>(t0) * cw.cout),
                  static_cast<uint32_t>(b), static_cast<uint32_t>(cw.cout),
                  static_cast<uint32_t>(static_cast<int64_t>(cw.K) * cw.cin),
                  static_cast<uint32_t>(cw.cout)),
              "conv gemm", err))
        return false;
    }
    return true;
  }

  bool transconv_f32(VkDeviceBuffer* x, int64_t Tin, const TransW& tw,
                     TtsBuf& out, std::string* err) {
    const int64_t rows = Tin * tw.s;
    if (!out.reset(static_cast<size_t>(rows) * tw.cout * 4))
      return fail(err, "qwen3-tts: decoder transconv allocation failed");
    const int64_t K = static_cast<int64_t>(tw.M) * tw.cin;
    const int64_t cap = 8000000;
    int64_t band = cap / K;
    if (band < 1) band = 1;
    if (band > Tin) band = Tin;
    const size_t abytes = static_cast<size_t>(band) * K * 4;
    if (!dec_col.reset(abytes))
      return fail(err, "qwen3-tts: decoder transcol allocation failed: " +
                           ops.error());
    const int64_t N = static_cast<int64_t>(tw.s) * tw.cout;
    for (int64_t q0 = 0; q0 < Tin; q0 += band) {
      const int64_t b = std::min(band, Tin - q0);
      if (!ck(ops.transconv_prepare(x, dec_col.buf(),
                                    static_cast<uint32_t>(q0),
                                    static_cast<uint32_t>(b),
                                    static_cast<uint32_t>(Tin),
                                    static_cast<uint32_t>(tw.cin),
                                    static_cast<uint32_t>(tw.M)),
              "transconv prepare", err))
        return false;
      const uint32_t off =
          static_cast<uint32_t>(static_cast<uint64_t>(q0) * N);
      if (!ck(ops.gemm_f32(dec_col.buf(), 0, tw.w, 0, nullptr, 0, out.buf(),
                           off, static_cast<uint32_t>(b),
                           static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                           static_cast<uint32_t>(N)),
              "transconv gemm", err))
        return false;
      if (tw.bias) {
        if (!ck(ops.add_bias_rows_f32(out.buf(), tw.bias, out.buf(),
                                      static_cast<uint32_t>(b),
                                      static_cast<uint32_t>(N),
                                      static_cast<uint32_t>(N), off, 0, off),
                "transconv bias", err))
          return false;
      }
    }
    return true;
  }

  bool get_conv(const std::string& name, ConvW* out,
                std::string* err) const {
    auto it = conv.find(name);
    if (it == conv.end())
      return fail(err, "qwen3-tts: missing weight " + name);
    *out = it->second;
    return true;
  }

  bool decode_chunk(const std::vector<std::array<int32_t, 16>>& frames,
                    int64_t chunk_start, int64_t T, std::vector<float>* wav_out,
                    std::string* err) {
    // Quantizer: codes [16][T].
    std::vector<int32_t> codes_host(static_cast<size_t>(T) * 16);
    for (int q = 0; q < 16; ++q)
      for (int64_t t = 0; t < T; ++t)
        codes_host[static_cast<size_t>(q) * T + static_cast<size_t>(t)] =
            frames[static_cast<size_t>(chunk_start + t)]
                  [static_cast<size_t>(q)];
    TtsBuf codes_dev(&ops);
    if (!codes_dev.reset(static_cast<size_t>(T) * 16 * 4))
      return fail(err, "qwen3-tts: decoder codes allocation failed");
    if (!ck(ops.upload(codes_dev.buf(), codes_host.data(),
                       static_cast<size_t>(T) * 16 * 4),
            "upload codes", err))
      return false;

    TtsBuf sum_first(&ops), sum_rest(&ops);
    if (!sum_first.reset(static_cast<size_t>(T) * 256 * 4) ||
        !sum_rest.reset(static_cast<size_t>(T) * 256 * 4))
      return fail(err, "qwen3-tts: decoder quantizer allocation failed");
    if (!ck(ops.quantizer_sum(codebooks, codes_dev.buf(), sum_first.buf(),
                              sum_rest.buf(), static_cast<uint32_t>(T), 0, 0,
                              0),
            "quantizer_sum", err))
      return false;
    codes_dev.clear();

    TtsBuf hq_first(&ops), hq_rest(&ops), cur(&ops);
    if (!hq_first.reset(static_cast<size_t>(T) * 512 * 4) ||
        !hq_rest.reset(static_cast<size_t>(T) * 512 * 4) ||
        !cur.reset(static_cast<size_t>(T) * 512 * 4))
      return fail(err, "qwen3-tts: decoder quantizer output allocation failed");
    if (!ck(ops.gemm_f32(sum_first.buf(), 0, quant_first_out.w, 0, nullptr, 0,
                         hq_first.buf(), 0, static_cast<uint32_t>(T), 512, 256),
            "quant first proj", err) ||
        !ck(ops.gemm_f32(sum_rest.buf(), 0, quant_rest_out.w, 0, nullptr, 0,
                         hq_rest.buf(), 0, static_cast<uint32_t>(T), 512, 256),
            "quant rest proj", err))
      return false;
    sum_first.clear();
    sum_rest.clear();
    if (!ck(ops.add_f32(hq_first.buf(), hq_rest.buf(), cur.buf(),
                        static_cast<uint32_t>(
                            static_cast<uint64_t>(T) * 512)),
            "quant add", err))
      return false;
    hq_first.clear();
    hq_rest.clear();

    // pre_conv 512 -> 1024, K=3 causal.
    {
      ConvW cw;
      if (!get_conv("decoder.pre_conv.conv.weight", &cw, err)) return false;
      TtsBuf pre(&ops);
      if (!conv1d_f32(cur.buf(), T, cw, 1, pre, err)) return false;
      cur.clear();
      cur = std::move(pre);
    }

    // pre_transformer
    const int H = 512;
    const int NH = 16;
    const int HD = 64;
    const int INTER = 1024;
    {
      TtsBuf x0(&ops), x1(&ops), norm(&ops), norm2(&ops), ob(&ops),
          down(&ops), normed(&ops), scores(&ops);
      TtsBuf qb(&ops), kb(&ops), vb(&ops), attn(&ops), gate(&ops), up(&ops);
      const uint32_t uT = static_cast<uint32_t>(T);
      const uint32_t max_keys =
          static_cast<uint32_t>(std::min<int64_t>(T, cfg.dec_window));
      const bool alloc_ok =
          x0.reset(static_cast<size_t>(T) * H * 4) &&
          x1.reset(static_cast<size_t>(T) * H * 4) &&
          norm.reset(static_cast<size_t>(T) * H * 4) &&
          norm2.reset(static_cast<size_t>(T) * H * 4) &&
          ob.reset(static_cast<size_t>(T) * H * 4) &&
          down.reset(static_cast<size_t>(T) * H * 4) &&
          normed.reset(static_cast<size_t>(T) * H * 4) &&
          qb.reset(static_cast<size_t>(T) * 1024 * 4) &&
          kb.reset(static_cast<size_t>(T) * 1024 * 4) &&
          vb.reset(static_cast<size_t>(T) * 1024 * 4) &&
          attn.reset(static_cast<size_t>(T) * 1024 * 4) &&
          gate.reset(static_cast<size_t>(T) * INTER * 4) &&
          up.reset(static_cast<size_t>(T) * INTER * 4) &&
          scores.reset(static_cast<size_t>(T) * NH * max_keys * 4);
      if (!alloc_ok)
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      {
        VkDeviceBuffer* w = nullptr;
        VkDeviceBuffer* b = nullptr;
        if (!require_f("decoder.pre_transformer.input_proj.weight", &w, err) ||
            !require_f("decoder.pre_transformer.input_proj.bias", &b, err))
          return false;
        if (!ck(ops.gemm_f32(cur.buf(), 0, w, 0, b, 0, x0.buf(), 0, uT, H,
                             1024),
                "decoder input_proj", err))
          return false;
      }
      TtsBuf* xa = &x0;
      TtsBuf* xb = &x1;
      for (int li = 0; li < 8; ++li) {
        const std::string lp =
            "decoder.pre_transformer.layers." + std::to_string(li) + ".";
        VkDeviceBuffer *ln_w = nullptr, *qw = nullptr, *kw = nullptr,
                        *vw = nullptr, *ow = nullptr, *as = nullptr,
                        *post_w = nullptr, *gw = nullptr, *uw = nullptr,
                        *dw = nullptr, *ms = nullptr;
        if (!require_f(lp + "input_layernorm.weight", &ln_w, err) ||
            !require_f(lp + "self_attn.q_proj.weight", &qw, err) ||
            !require_f(lp + "self_attn.k_proj.weight", &kw, err) ||
            !require_f(lp + "self_attn.v_proj.weight", &vw, err) ||
            !require_f(lp + "self_attn.o_proj.weight", &ow, err) ||
            !require_f(lp + "self_attn_layer_scale.scale", &as, err) ||
            !require_f(lp + "post_attention_layernorm.weight", &post_w, err) ||
            !require_f(lp + "mlp.gate_proj.weight", &gw, err) ||
            !require_f(lp + "mlp.up_proj.weight", &uw, err) ||
            !require_f(lp + "mlp.down_proj.weight", &dw, err) ||
            !require_f(lp + "mlp_layer_scale.scale", &ms, err))
          return false;
        if (!ck(ops.rmsnorm_f32(xa->buf(), ln_w, norm.buf(), uT, H, 1e-5f),
                "decoder attn norm", err))
          return false;
        if (!ck(ops.gemm_f32(norm.buf(), 0, qw, 0, nullptr, 0, qb.buf(), 0,
                             uT, 1024, H),
                "decoder q_proj", err) ||
            !ck(ops.gemm_f32(norm.buf(), 0, kw, 0, nullptr, 0, kb.buf(), 0,
                             uT, 1024, H),
                "decoder k_proj", err) ||
            !ck(ops.gemm_f32(norm.buf(), 0, vw, 0, nullptr, 0, vb.buf(), 0,
                             uT, 1024, H),
                "decoder v_proj", err))
          return false;
        if (!ck(ops.rope_f32(qb.buf(), uT, NH, HD, 0, cfg.dec_rope_theta, 0),
                "decoder rope q", err) ||
            !ck(ops.rope_f32(kb.buf(), uT, NH, HD, 0, cfg.dec_rope_theta, 0),
                "decoder rope k", err))
          return false;
        if (!ck(ops.attention_f32(
                    qb.buf(), kb.buf(), vb.buf(), attn.buf(), scores.buf(), uT,
                    NH, HD, static_cast<uint32_t>(cfg.dec_window), 0.125f, 0, 0,
                    0, 0, 0, max_keys),
                "decoder attention", err))
          return false;
        if (!ck(ops.gemm_f32(attn.buf(), 0, ow, 0, nullptr, 0, ob.buf(), 0, uT,
                             H, 1024),
                "decoder o_proj", err))
          return false;
        if (!ck(ops.scale_add_f32(xa->buf(), ob.buf(), as, xb->buf(), uT, H,
                                  H),
                "decoder attn scale", err))
          return false;
        std::swap(xa, xb);
        if (!ck(ops.rmsnorm_f32(xa->buf(), post_w, norm2.buf(), uT, H, 1e-5f),
                "decoder post norm", err))
          return false;
        if (!ck(ops.gemm_f32(norm2.buf(), 0, gw, 0, nullptr, 0, gate.buf(), 0,
                             uT, INTER, H),
                "decoder gate", err) ||
            !ck(ops.gemm_f32(norm2.buf(), 0, uw, 0, nullptr, 0, up.buf(), 0,
                             uT, INTER, H),
                "decoder up", err))
          return false;
        if (!ck(ops.swiglu_f32(gate.buf(), up.buf(), gate.buf(),
                               static_cast<uint32_t>(
                                   static_cast<uint64_t>(T) * INTER)),
                "decoder swiglu", err))
          return false;
        if (!ck(ops.gemm_f32(gate.buf(), 0, dw, 0, nullptr, 0, down.buf(), 0,
                             uT, H, INTER),
                "decoder down", err))
          return false;
        if (!ck(ops.scale_add_f32(xa->buf(), down.buf(), ms, xb->buf(), uT, H,
                                  H),
                "decoder mlp scale", err))
          return false;
        std::swap(xa, xb);
      }
      {
        VkDeviceBuffer *nw = nullptr, *ow = nullptr, *ob2 = nullptr;
        if (!require_f("decoder.pre_transformer.norm.weight", &nw, err) ||
            !require_f("decoder.pre_transformer.output_proj.weight", &ow, err) ||
            !require_f("decoder.pre_transformer.output_proj.bias", &ob2, err))
          return false;
        if (!ck(ops.rmsnorm_f32(xa->buf(), nw, normed.buf(), uT, H, 1e-5f),
                "decoder final norm", err))
          return false;
        if (!ck(ops.gemm_f32(normed.buf(), 0, ow, 0, ob2, 0, cur.buf(), 0, uT,
                             1024, H),
                "decoder output_proj", err))
          return false;
      }
    }

    int64_t Tcur = T;
    // Upsample x2 blocks (transconv + ConvNeXt).
    for (int b = 0; b < 2; ++b) {
      const std::string pre =
          "decoder.upsample." + std::to_string(b) + ".1.";
      TtsBuf tc(&ops);
      if (!transconv_f32(cur.buf(), Tcur, trans_upsample[b], tc, err))
        return false;
      cur.clear();
      const int64_t T2 = Tcur * cfg.up_ratios[b];
      TtsBuf dw(&ops);
      if (!dw.reset(static_cast<size_t>(T2) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      VkDeviceBuffer *dww = nullptr, *dwb = nullptr, *nw = nullptr,
                      *nb = nullptr, *pw1 = nullptr, *pb1 = nullptr,
                      *pw2 = nullptr, *pb2 = nullptr, *gam = nullptr;
      if (!require_f(pre + "dwconv.conv.weight", &dww, err) ||
          !require_f(pre + "dwconv.conv.bias", &dwb, err) ||
          !require_f(pre + "norm.weight", &nw, err) ||
          !require_f(pre + "norm.bias", &nb, err) ||
          !require_f(pre + "pwconv1.weight", &pw1, err) ||
          !require_f(pre + "pwconv1.bias", &pb1, err) ||
          !require_f(pre + "pwconv2.weight", &pw2, err) ||
          !require_f(pre + "pwconv2.bias", &pb2, err) ||
          !require_f(pre + "gamma", &gam, err))
        return false;
      if (!ck(ops.conv_depthwise(tc.buf(), dww, dwb, dw.buf(),
                                 static_cast<uint32_t>(T2), 1024, 7),
              "decoder convnext dwconv", err))
        return false;
      TtsBuf ln(&ops);
      if (!ln.reset(static_cast<size_t>(T2) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      if (!ck(ops.layernorm(dw.buf(), nw, nb, ln.buf(),
                            static_cast<uint32_t>(T2), 1024, 1e-6f),
              "decoder convnext norm", err))
        return false;
      TtsBuf p1(&ops);
      if (!p1.reset(static_cast<size_t>(T2) * 4096 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      if (!ck(ops.gemm_f32(ln.buf(), 0, pw1, 0, pb1, 0, p1.buf(), 0,
                           static_cast<uint32_t>(T2), 4096, 1024),
              "decoder convnext pw1", err))
        return false;
      if (!ck(ops.gelu_f32(p1.buf(), p1.buf(),
                           static_cast<uint32_t>(
                               static_cast<uint64_t>(T2) * 4096)),
              "decoder convnext gelu", err))
        return false;
      TtsBuf p2(&ops);
      if (!p2.reset(static_cast<size_t>(T2) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      if (!ck(ops.gemm_f32(p1.buf(), 0, pw2, 0, pb2, 0, p2.buf(), 0,
                           static_cast<uint32_t>(T2), 1024, 4096),
              "decoder convnext pw2", err))
        return false;
      TtsBuf out(&ops);
      if (!out.reset(static_cast<size_t>(T2) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      if (!ck(ops.scale_add_f32(tc.buf(), p2.buf(), gam, out.buf(),
                                static_cast<uint32_t>(T2), 1024, 1024),
              "decoder convnext gamma", err))
        return false;
      cur = std::move(out);
      Tcur = T2;
    }

    // decoder.0: 1024 -> 1536, K=7 causal.
    {
      TtsBuf d0(&ops);
      if (!conv1d_f32(cur.buf(), Tcur, conv_dec0, 1, d0, err)) return false;
      cur.clear();
      cur = std::move(d0);
    }

    int dim = 1536;
    for (int b = 1; b <= 4; ++b) {
      const std::string base = "decoder.decoder." + std::to_string(b) + ".";
      const int in_dim = dim;
      const int out_dim = in_dim / 2;
      const int rate = cfg.up_rates[static_cast<size_t>(b - 1)];
      VkDeviceBuffer *a0 = nullptr, *b0 = nullptr;
      if (!require_f(base + "block.0.alpha", &a0, err) ||
          !require_f(base + "block.0.beta", &b0, err))
        return false;
      TtsBuf sn(&ops);
      if (!sn.reset(static_cast<size_t>(Tcur) * in_dim * 4))
        return fail(err, "qwen3-tts: decoder block allocation failed");
      if (!ck(ops.snake(cur.buf(), a0, b0, sn.buf(),
                        static_cast<uint32_t>(
                            static_cast<uint64_t>(Tcur) * in_dim),
                        static_cast<uint32_t>(in_dim)),
              "decoder snake", err))
        return false;
      TtsBuf tc(&ops);
      if (!transconv_f32(sn.buf(), Tcur, trans_dec[b - 1], tc, err))
        return false;
      sn.clear();
      cur.clear();
      cur = std::move(tc);
      Tcur *= rate;
      dim = out_dim;

      TtsBuf a1b(&ops), tmp(&ops);
      if (!a1b.reset(static_cast<size_t>(Tcur) * dim * 4) ||
          !tmp.reset(static_cast<size_t>(Tcur) * dim * 4))
        return fail(err, "qwen3-tts: decoder resunit allocation failed");
      for (int r = 2; r <= 4; ++r) {
        const std::string rp = base + "block." + std::to_string(r) + ".";
        const int64_t dil = (r == 2) ? 1 : (r == 3) ? 3 : 9;
        VkDeviceBuffer *a1 = nullptr, *b1 = nullptr, *a2 = nullptr,
                        *b2 = nullptr;
        if (!require_f(rp + "act1.alpha", &a1, err) ||
            !require_f(rp + "act1.beta", &b1, err) ||
            !require_f(rp + "act2.alpha", &a2, err) ||
            !require_f(rp + "act2.beta", &b2, err))
          return false;
        ConvW c1w, c2w;
        if (!get_conv(rp + "conv1.conv.weight", &c1w, err) ||
            !get_conv(rp + "conv2.conv.weight", &c2w, err))
          return false;
        const uint32_t n = static_cast<uint32_t>(
            static_cast<uint64_t>(Tcur) * dim);
        if (!ck(ops.snake(cur.buf(), a1, b1, a1b.buf(), n,
                          static_cast<uint32_t>(dim)),
                "decoder resunit act1", err))
          return false;
        if (!conv1d_f32(a1b.buf(), Tcur, c1w, dil, tmp, err)) return false;
        if (!ck(ops.snake(tmp.buf(), a2, b2, a1b.buf(), n,
                          static_cast<uint32_t>(dim)),
                "decoder resunit act2", err))
          return false;
        if (!conv1d_f32(a1b.buf(), Tcur, c2w, 1, tmp, err)) return false;
        if (!ck(ops.add_f32_inplace(cur.buf(), tmp.buf(), n),
                "decoder resunit residual", err))
          return false;
      }
    }

    // decoder.5 Snake 96, decoder.6 conv 96->1 K=7, clamp.
    {
      VkDeviceBuffer *a5 = nullptr, *b5 = nullptr;
      if (!require_f("decoder.decoder.5.alpha", &a5, err) ||
          !require_f("decoder.decoder.5.beta", &b5, err))
        return false;
      TtsBuf s5(&ops);
      if (!s5.reset(static_cast<size_t>(Tcur) * 96 * 4))
        return fail(err, "qwen3-tts: decoder final snake allocation failed");
      if (!ck(ops.snake(cur.buf(), a5, b5, s5.buf(),
                        static_cast<uint32_t>(
                            static_cast<uint64_t>(Tcur) * 96),
                        96),
              "decoder final snake", err))
        return false;
      cur.clear();
      TtsBuf wavt(&ops);
      if (!conv1d_f32(s5.buf(), Tcur, conv_dec6, 1, wavt, err)) return false;
      s5.clear();
      if (!ck(ops.clamp_f32(wavt.buf(), static_cast<uint32_t>(Tcur), 0, -1.0f,
                            1.0f),
              "decoder clamp", err))
        return false;
      wav_out->resize(static_cast<size_t>(Tcur));
      if (!ck(ops.download(wavt.buf(), wav_out->data(),
                           static_cast<size_t>(Tcur) * 4),
              "decoder download wav", err))
        return false;
    }
    return true;
  }

  bool decode_wav(const std::vector<std::array<int32_t, 16>>& frames,
                  std::vector<float>* wav, std::string* err) {
    wav->clear();
    const int64_t total = static_cast<int64_t>(frames.size());
    if (total == 0) return fail(err, "qwen3-tts: no speech frames generated");
    const int64_t chunk_size = 300;
    const int64_t left_context = 25;
    int64_t start = 0;
    while (start < total) {
      const int64_t end = std::min(start + chunk_size, total);
      const int64_t context =
          (start - left_context > 0) ? left_context : start;
      const int64_t chunk_start = start - context;
      const int64_t T = end - chunk_start;
      std::vector<float> chunk;
      if (!decode_chunk(frames, chunk_start, T, &chunk, err)) return false;
      const int64_t drop = context * cfg.decode_upsample_rate;
      const int64_t keep = T * cfg.decode_upsample_rate;
      if (keep < drop)
        return fail(err, "qwen3-tts: decoder chunk shorter than context");
      wav->insert(wav->end(), chunk.begin() + static_cast<size_t>(drop),
                  chunk.begin() + static_cast<size_t>(keep));
      start = end;
    }
    return true;
  }

  bool run_predictor(VkDeviceBuffer* past_hidden_buf,
                     uint32_t past_hidden_off_bf16, int32_t tok,
                     int32_t out_codes[15], const SampleParams& psp,
                     SplitMix64& rng, std::string* err) {
    const int th = cfg.hidden;
    const int ph = cfg.p_hidden;
    if (!pred_cat.reset(static_cast<size_t>(2) * th * 2) ||
        !pred_proj.reset(static_cast<size_t>(2) * ph * 2) ||
        !pred_logits.reset_host(2048 * 2) ||
        !pred_emb.reset(static_cast<size_t>(th) * 2) ||
        !id_dev.reset_host(4))
      return fail(err, "qwen3-tts: predictor buffer allocation failed");
    if (!pred_out.reset(static_cast<size_t>(2) * ph * 2))
      return fail(err, "qwen3-tts: predictor output allocation failed");
    int32_t id = tok;
    if (!ck(ops.upload(id_dev.buf(), &id, 4), "predictor id upload", err))
      return false;
    if (!ck(ops.copy_words(past_hidden_buf, past_hidden_off_bf16 / 2,
                           pred_cat.buf(), 0, static_cast<uint32_t>(th / 2)),
            "predictor past hidden copy", err) ||
        !ck(ops.embed_gather_bf16(talker.codec_emb, 0, id_dev.buf(), 0,
                                  pred_cat.buf(), static_cast<uint32_t>(th), 1,
                                  static_cast<uint32_t>(th)),
            "predictor token embed", err))
      return false;
    if (!ck(ops.gemm_bf16(pred_cat.buf(), 0, pred.proj_w, 0, pred.proj_b, 0,
                          pred_proj.buf(), 0, 2, static_cast<uint32_t>(ph),
                          static_cast<uint32_t>(th)),
            "predictor proj", err))
      return false;
    if (!qwen_forward(pred.q, pred_kv, pscratch, pred_proj.buf(), 2, 0,
                      pred_out.buf(), err))
      return false;
    if (!ck(ops.gemm_bf16(pred_out.buf(), static_cast<uint32_t>(ph),
                          pred.lm[0], 0, nullptr, 0, pred_logits.buf(), 0, 1,
                          2048, static_cast<uint32_t>(ph)),
            "predictor lm_head 0", err))
      return false;
    std::vector<uint16_t> logits_host(2048);
    std::vector<int32_t> empty_hist;
    if (!ck(ops.download(pred_logits.buf(), logits_host.data(), 2048 * 2),
            "predictor logits download", err))
      return false;
    out_codes[0] = sample_bf16(logits_host.data(), 2048, empty_hist, psp, rng);

    for (int g = 1; g <= 14; ++g) {
      id = out_codes[g - 1];
      if (!ck(ops.upload(id_dev.buf(), &id, 4), "predictor id upload", err) ||
          !ck(ops.embed_gather_bf16(pred.emb[g - 1], 0, id_dev.buf(), 0,
                                    pred_emb.buf(), 0, 1,
                                    static_cast<uint32_t>(th)),
              "predictor codec embed", err) ||
          !ck(ops.gemm_bf16(pred_emb.buf(), 0, pred.proj_w, 0, pred.proj_b, 0,
                            pred_proj.buf(), 0, 1,
                            static_cast<uint32_t>(ph),
                            static_cast<uint32_t>(th)),
              "predictor proj step", err))
        return false;
      if (!qwen_forward(pred.q, pred_kv, pscratch, pred_proj.buf(), 1, 1 + g,
                        pred_out.buf(), err))
        return false;
      if (!ck(ops.gemm_bf16(pred_out.buf(), 0, pred.lm[g], 0, nullptr, 0,
                            pred_logits.buf(), 0, 1, 2048,
                            static_cast<uint32_t>(ph)),
              "predictor lm_head", err))
        return false;
      if (!ck(ops.download(pred_logits.buf(), logits_host.data(), 2048 * 2),
              "predictor logits download", err))
        return false;
      out_codes[g] =
          sample_bf16(logits_host.data(), 2048, empty_hist, psp, rng);
    }
    return true;
  }

  bool build_and_prefill(const Qwen3TtsOptions& options,
                         std::vector<uint16_t>* prompt_host,
                         std::vector<int32_t>* assistant_ids_out,
                         std::vector<int32_t>* instruct_ids_out,
                         uint16_t* tts_pad_embed_host, int* P_out,
                         std::string* err) {
    const int H = cfg.hidden;
    std::string speaker = lower_ascii(options.speaker);
    if (speaker.empty())
      return fail(err, "qwen3-tts: speaker is required for custom_voice");
    auto spk_it = cfg.spk_id.find(speaker);
    if (spk_it == cfg.spk_id.end())
      return fail(err, "qwen3-tts: unknown speaker '" + options.speaker + "'");
    const int speaker_id = spk_it->second;

    std::string language = lower_ascii(options.language);
    int language_id = -1;
    if (language != "auto") {
      auto lit = cfg.codec_language_id.find(language);
      if (lit == cfg.codec_language_id.end())
        return fail(err, "qwen3-tts: unknown language '" + options.language + "'");
      language_id = lit->second;
    }
    if (language == "chinese" || language == "auto") {
      auto dit = cfg.spk_dialect.find(speaker);
      if (dit != cfg.spk_dialect.end()) {
        auto dl = cfg.codec_language_id.find(dit->second);
        if (dl == cfg.codec_language_id.end())
          return fail(err, "qwen3-tts: unknown dialect '" + dit->second + "'");
        language_id = dl->second;
      }
    }

    const std::string& text = options.text;
    if (text.empty()) return fail(err, "qwen3-tts: text is empty");
    std::vector<int32_t> text_ids =
        sonicboom::vocab::tokenize(vocab, text, false, true);
    if (text_ids.empty())
      return fail(err, "qwen3-tts: tokenizer produced no text tokens");
    std::vector<int32_t> instruct_ids;
    if (!options.instruct.empty()) {
      const std::string wrapped =
          "<|im_start|>user\n" + options.instruct + "<|im_end|>\n";
      instruct_ids =
          sonicboom::vocab::tokenize(vocab, wrapped, true, false);
    }
    std::vector<int32_t> assistant_ids;
    assistant_ids.reserve(text_ids.size() + 8);
    assistant_ids.push_back(static_cast<int32_t>(cfg.im_start_token_id));
    assistant_ids.push_back(static_cast<int32_t>(cfg.assistant_token_id));
    assistant_ids.push_back(198);
    for (int32_t t : text_ids) assistant_ids.push_back(t);
    assistant_ids.push_back(static_cast<int32_t>(cfg.im_end_token_id));
    assistant_ids.push_back(198);
    assistant_ids.push_back(static_cast<int32_t>(cfg.im_start_token_id));
    assistant_ids.push_back(static_cast<int32_t>(cfg.assistant_token_id));
    assistant_ids.push_back(198);
    if (assistant_ids_out) *assistant_ids_out = assistant_ids;
    if (instruct_ids_out) *instruct_ids_out = instruct_ids;

    std::vector<int32_t> role_ids{assistant_ids[0], assistant_ids[1],
                                  assistant_ids[2]};
    std::vector<int32_t> special_ids{
        static_cast<int32_t>(cfg.tts_bos_token_id),
        static_cast<int32_t>(cfg.tts_eos_token_id),
        static_cast<int32_t>(cfg.tts_pad_token_id)};

    std::vector<int32_t> codec_ids;
    if (language_id < 0) {
      codec_ids = {cfg.codec_nothink, cfg.codec_think_bos, cfg.codec_think_eos};
    } else {
      codec_ids = {cfg.codec_think, cfg.codec_think_bos, language_id,
                   cfg.codec_think_eos};
    }
    codec_ids.push_back(speaker_id);
    codec_ids.push_back(cfg.codec_pad);
    codec_ids.push_back(cfg.codec_bos);
    const int L = static_cast<int>(codec_ids.size());

    std::vector<uint16_t> instr_proj, special_proj, role_proj, body_proj;
    std::vector<uint16_t> codec_rows;
    if (!instruct_ids.empty() &&
        !text_projection_rows(instruct_ids, &instr_proj, err))
      return false;
    if (!text_projection_rows(special_ids, &special_proj, err) ||
        !text_projection_rows(role_ids, &role_proj, err) ||
        !text_projection_rows(text_ids, &body_proj, err) ||
        !gather_codec_rows(codec_ids, &codec_rows, err))
      return false;

    const uint16_t* bos_row = special_proj.data();
    const uint16_t* eos_row = special_proj.data() + H;
    const uint16_t* pad_row = special_proj.data() + 2 * H;
    for (int d = 0; d < H; ++d) tts_pad_embed_host[d] = pad_row[d];
    const uint16_t* codec_pad_row =
        codec_rows.data() + static_cast<size_t>(L - 2) * H;
    const uint16_t* codec_bos_row =
        codec_rows.data() + static_cast<size_t>(L - 1) * H;

    std::vector<uint16_t> prompt;
    const size_t T_text = text_ids.size();
    prompt.reserve((instruct_ids.size() + 3 + (L - 1) + (T_text + 1) + 1) *
                   static_cast<size_t>(H));
    auto append_row = [&](const uint16_t* row) {
      prompt.insert(prompt.end(), row, row + H);
    };
    if (!instruct_ids.empty()) {
      for (size_t i = 0; i < instruct_ids.size(); ++i)
        append_row(instr_proj.data() + i * H);
    }
    for (int i = 0; i < 3; ++i) append_row(role_proj.data() + i * H);
    for (int i = 0; i < L - 1; ++i) {
      const uint16_t* base = (i == L - 2) ? bos_row : pad_row;
      const uint16_t* crow = codec_rows.data() + static_cast<size_t>(i) * H;
      std::vector<uint16_t> row(static_cast<size_t>(H));
      for (int d = 0; d < H; ++d)
        row[static_cast<size_t>(d)] = TtsOps::bf16_add(base[d], crow[d]);
      append_row(row.data());
    }
    for (size_t i = 0; i < T_text; ++i) {
      const uint16_t* brow = body_proj.data() + i * H;
      std::vector<uint16_t> row(static_cast<size_t>(H));
      for (int d = 0; d < H; ++d)
        row[static_cast<size_t>(d)] =
            TtsOps::bf16_add(brow[d], codec_pad_row[d]);
      append_row(row.data());
    }
    {
      std::vector<uint16_t> row(static_cast<size_t>(H));
      for (int d = 0; d < H; ++d)
        row[static_cast<size_t>(d)] =
            TtsOps::bf16_add(eos_row[d], codec_pad_row[d]);
      append_row(row.data());
    }
    {
      std::vector<uint16_t> row(static_cast<size_t>(H));
      for (int d = 0; d < H; ++d)
        row[static_cast<size_t>(d)] =
            TtsOps::bf16_add(pad_row[d], codec_bos_row[d]);
      append_row(row.data());
    }

    const int P = static_cast<int>(prompt.size() / H);
    *P_out = P;
    *prompt_host = std::move(prompt);
    return true;
  }

  bool synthesize_impl(const Qwen3TtsOptions& options, std::vector<float>* wav,
                       std::string* err) {
    using clock_t = std::chrono::steady_clock;
    const auto t_total_start = clock_t::now();
    auto elapsed = [](const clock_t::time_point& a) {
      return std::chrono::duration<double>(clock_t::now() - a).count();
    };
    double llm_secs = 0.0, pred_secs = 0.0, dec_secs = 0.0;

    const int H = cfg.hidden;
    std::vector<uint16_t> prompt_host;
    std::vector<int32_t> assistant_ids, instruct_ids;
    std::vector<uint16_t> tts_pad_host(static_cast<size_t>(H));
    int P = 0;
    const auto t_llm0 = clock_t::now();
    if (!build_and_prefill(options, &prompt_host, &assistant_ids,
                           &instruct_ids, tts_pad_host.data(), &P, err))
      return false;

    TtsBuf prompt_dev(&ops), tts_pad_dev(&ops), logits_dev(&ops);
    if (!prompt_dev.reset(prompt_host.size() * 2) ||
        !tts_pad_dev.reset(static_cast<size_t>(H) * 2) ||
        !logits_dev.reset_host(static_cast<size_t>(cfg.vocab) * 2))
      return fail(err, "qwen3-tts: device allocation failed for prompt");
    if (!ck(ops.upload(prompt_dev.buf(), prompt_host.data(),
                       prompt_host.size() * 2),
            "upload prompt", err) ||
        !ck(ops.upload(tts_pad_dev.buf(), tts_pad_host.data(),
                       static_cast<size_t>(H) * 2),
            "upload tts pad", err))
      return false;

    // Combined codebook tables: 16 slots of cb_rows rows x H BF16.
    const int cb_rows = std::max(cfg.vocab, 2048);
    TtsBuf tables_dev(&ops);
    if (!tables_dev.reset(static_cast<size_t>(16) * cb_rows * H * 2))
      return fail(err, "qwen3-tts: device allocation failed for codebooks");
    const uint32_t slot_words =
        static_cast<uint32_t>(static_cast<uint64_t>(cb_rows) * H / 2);
    if (!ck(ops.copy_words(talker.codec_emb, 0, tables_dev.buf(), 0,
                           static_cast<uint32_t>(
                               static_cast<uint64_t>(cfg.vocab) * H / 2)),
            "codec table copy", err))
      return false;
    for (int g = 0; g < 15; ++g) {
      if (!ck(ops.copy_words(pred.emb[g], 0, tables_dev.buf(),
                             static_cast<uint32_t>(
                                 static_cast<uint64_t>(g + 1) * slot_words),
                             static_cast<uint32_t>(
                                 static_cast<uint64_t>(2048) * H / 2)),
              "codec table copy", err))
        return false;
    }

    talker_kv.init(cfg.layers, cfg.kv_heads, cfg.head_dim);
    pred_kv.init(cfg.p_layers, cfg.p_kv_heads, cfg.p_head_dim);
    if (!talker_out.reset(static_cast<size_t>(P) * H * 2))
      return fail(err, "qwen3-tts: talker output allocation failed");
    if (!qwen_forward(talker.q, talker_kv, tscratch, prompt_dev.buf(), P, 0,
                      talker_out.buf(), err))
      return false;
    prompt_dev.clear();

    VkDeviceBuffer* last_hidden_buf = talker_out.buf();
    uint32_t last_hidden_off = static_cast<uint32_t>(
        static_cast<uint64_t>(P - 1) * H);
    auto logits_from_hidden = [&](VkDeviceBuffer* hidden,
                                  uint32_t hidden_off_bf16,
                                  std::vector<uint16_t>* out_logits_bf)
        -> bool {
      if (!ck(ops.gemm_bf16(hidden, hidden_off_bf16, talker.codec_head, 0,
                            nullptr, 0, logits_dev.buf(), 0, 1,
                            static_cast<uint32_t>(cfg.vocab),
                            static_cast<uint32_t>(H)),
              "codec_head", err))
        return false;
      out_logits_bf->resize(static_cast<size_t>(cfg.vocab));
      return ck(ops.download(logits_dev.buf(), out_logits_bf->data(),
                             static_cast<size_t>(cfg.vocab) * 2),
                "download logits", err);
    };

    std::vector<uint16_t> logits_bf;
    if (!logits_from_hidden(last_hidden_buf, last_hidden_off, &logits_bf))
      return false;
    llm_secs += elapsed(t_llm0);

    std::vector<std::array<int32_t, 16>> frames;
    SampleParams tsp;
    tsp.do_sample = cfg.gen.do_sample;
    tsp.temperature = cfg.gen.temperature;
    tsp.top_k = static_cast<float>(cfg.gen.top_k);
    tsp.top_p = cfg.gen.top_p;
    tsp.repetition_penalty = cfg.gen.repetition_penalty;
    tsp.eos = cfg.codec_eos;
    tsp.talker_rules = true;
    SampleParams psp;
    psp.do_sample = cfg.gen.subtalker_do_sample;
    psp.temperature = cfg.gen.subtalker_temperature;
    psp.top_k = static_cast<float>(cfg.gen.subtalker_top_k);
    psp.top_p = cfg.gen.subtalker_top_p;
    psp.talker_rules = false;

    const int max_new = options.max_new_tokens > 0
                            ? static_cast<int>(options.max_new_tokens)
                            : cfg.gen.max_new_tokens;
    SplitMix64 rng{options.seed};
    std::vector<int32_t> history;
    int32_t tok = sample_bf16(logits_bf.data(), cfg.vocab, history, tsp, rng);
    history.push_back(tok);
    int generated = 1;

    TtsBuf frame_dev(&ops), sum_dev(&ops);
    if (!frame_dev.reset_host(64) || !sum_dev.reset(static_cast<size_t>(H) * 2))
      return fail(err, "qwen3-tts: talker decode buffer allocation failed");

    while (tok != cfg.codec_eos && generated < max_new) {
      const auto t_pred0 = clock_t::now();
      int32_t p[15];
      if (!run_predictor(last_hidden_buf, last_hidden_off, tok, p, psp, rng,
                         err))
        return false;
      pred_secs += elapsed(t_pred0);
      const auto t_step0 = clock_t::now();
      std::array<int32_t, 16> fr;
      fr[0] = tok;
      for (int i = 0; i < 15; ++i) {
        if (p[i] < 0 || p[i] >= 2048)
          return fail(err, "qwen3-tts: predictor produced invalid code");
        fr[static_cast<size_t>(i + 1)] = p[i];
      }
      frames.push_back(fr);
      if (!ck(ops.upload(frame_dev.buf(), fr.data(), 64),
              "frame codes upload", err) ||
          !ck(ops.codebook_lookup(tables_dev.buf(), frame_dev.buf(),
                                  tts_pad_dev.buf(), sum_dev.buf(), H, true, 0,
                                  0, 0, static_cast<uint32_t>(cb_rows)),
              "codec_sum", err))
        return false;
      const int past = P + static_cast<int>(frames.size()) - 1;
      if (!qwen_forward(talker.q, talker_kv, tscratch, sum_dev.buf(), 1, past,
                        talker_out.buf(), err))
        return false;
      last_hidden_buf = talker_out.buf();
      last_hidden_off = 0;
      if (!logits_from_hidden(last_hidden_buf, last_hidden_off, &logits_bf))
        return false;
      tok = sample_bf16(logits_bf.data(), cfg.vocab, history, tsp, rng);
      history.push_back(tok);
      ++generated;
      llm_secs += elapsed(t_step0);
    }

    // Decoder no longer needs the LM caches/scratch.
    talker_kv.release();
    pred_kv.release();
    tscratch.release();
    pscratch.release();
    talker_out.clear();
    pred_out.clear();
    pred_cat.clear();
    pred_proj.clear();
    pred_logits.clear();
    pred_emb.clear();
    id_dev.clear();
    prompt_dev.clear();
    tts_pad_dev.clear();
    logits_dev.clear();
    tables_dev.clear();
    frame_dev.clear();
    sum_dev.clear();

    const auto t_dec0 = clock_t::now();
    if (!decode_wav(frames, wav, err)) return false;
    dec_secs = elapsed(t_dec0);

    if (ctx && ctx->profile_enabled()) {
      const double total_secs = elapsed(t_total_start);
      const VulkanMemoryStats ms = ctx->memory_stats();
      std::fprintf(stderr,
                   "[vulkan-profile] qwen3-tts total=%.3f s "
                   "talker_lm=%.3f s code_predictor=%.3f s "
                   "decoder_vocoder=%.3f s peak_vram_mib=%.1f uma=%d\n",
                   total_secs, llm_secs, pred_secs, dec_secs,
                   static_cast<double>(ms.peak_bytes) / (1024.0 * 1024.0),
                   ms.uma_active ? 1 : 0);
      ctx->dump_profile("qwen3-tts", true);
    }
    return true;
  }
};

VkQwen3Tts::VkQwen3Tts(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VkQwen3Tts::~VkQwen3Tts() = default;

bool vk_is_qwen3_tts_model_dir(const std::string& model_dir) {
  const fs::path dir(model_dir);
  std::string text;
  if (!read_text_file(dir / "config.json", &text, nullptr)) return false;
  std::string jerr;
  auto root = parse_json(text, &jerr);
  if (!root) return false;
  const JsonValue* mt = jget(&*root, "model_type");
  bool ok = mt && mt->type == JsonValue::Type::String &&
            mt->string == "qwen3_tts";
  if (!ok) {
    const JsonValue* arch = jget(&*root, "architectures");
    if (arch && arch->type == JsonValue::Type::Array) {
      for (const auto& v : arch->array) {
        if (v.type == JsonValue::Type::String &&
            v.string == "Qwen3TTSForConditionalGeneration")
          ok = true;
      }
    }
  }
  if (!ok) return false;
  return fs::exists(dir / "model.safetensors") &&
         fs::exists(dir / "vocab.json") && fs::exists(dir / "merges.txt") &&
         fs::exists(dir / "tokenizer_config.json") &&
         fs::exists(dir / "speech_tokenizer" / "model.safetensors");
}

std::unique_ptr<VkQwen3Tts> VkQwen3Tts::load(const std::string& model_dir,
                                             std::string* error) {
  auto impl = std::make_unique<Impl>();
  const fs::path dir(model_dir);
  impl->dir = dir;
  if (!parse_config(dir, &impl->cfg, error)) return nullptr;
  auto vocab = sonicboom::vocab::load_gpt2_vocab_files(
      dir / "vocab.json", dir / "merges.txt", dir / "tokenizer_config.json");
  if (!vocab)
    return fail(error, "qwen3-tts tokenizer: " + vocab.error()), nullptr;
  impl->vocab = std::move(*vocab);
  if (!impl->ctx->ok())
    return fail(error, "qwen3-tts: no Vulkan device available" +
                           (impl->ctx->last_error().empty()
                                ? std::string()
                                : ": " + impl->ctx->last_error())),
           nullptr;
  if (!impl->ops.initialized())
    return fail(error, "qwen3-tts: Vulkan runtime unavailable: " +
                           impl->ops.error()),
           nullptr;
  if (!impl->load_bf16_model(dir / "model.safetensors", error)) return nullptr;
  if (!impl->load_decoder(dir / "speech_tokenizer" / "model.safetensors",
                          error))
    return nullptr;
  if (!impl->bind_weights(error)) return nullptr;
  auto out = std::unique_ptr<VkQwen3Tts>(new VkQwen3Tts(std::move(impl)));
  out->sample_rate_ = out->impl_->cfg.sample_rate;
  return out;
}

bool VkQwen3Tts::synthesize(const sonicboom::model::Qwen3TtsOptions& options,
                            std::vector<float>* wav, std::string* error) {
  if (!impl_) return fail(error, "qwen3-tts: model not loaded");
  if (!wav) return fail(error, "qwen3-tts: null wav output");
  return impl_->synthesize_impl(options, wav, error);
}

}  // namespace sonicboom::vulkan
