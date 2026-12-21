// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// Qwen3-TTS-12Hz CustomVoice native CUDA backend: BF16 talker LM (28 layers),
// 5-layer code predictor producing 16-codebook speech frames, and the
// non-DiT Qwen3-TTS-Tokenizer-12Hz F32 decoder (RVQ quantizer, 8-layer
// sliding-window pre-transformer, ConvNeXt upsamplers, SnakeBeta/ResidualUnit
// decoder). Host orchestration here; device kernels in qwen3_tts_kernels.cu.

#include "sonicboom/model/qwen3_tts.h"

#include "qwen3_tts_kernels.h"

#include <sonicboom/safetensors/reader.h>
#include <sonicboom/vocab/vocab.h>

#include "../safetensors/json.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonicboom::model {
namespace {

namespace qcuda = sonicboom::qwen3tts::cuda;
namespace fs = std::filesystem;
using sonicboom::safetensors::DType;
using sonicboom::safetensors::Reader;
using sonicboom::safetensors::TensorInfo;
using sonicboom::safetensors::detail::JsonValue;
using sonicboom::safetensors::detail::parse_json;

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

bool ck(bool r, const char* what, std::string* err) {
  if (r) return true;
  if (err)
    *err = std::string("qwen3-tts: ") + what + " failed: " + qcuda::last_error();
  return false;
}

struct DevBuf {
  void* p = nullptr;
  size_t bytes = 0;

  DevBuf() = default;
  explicit DevBuf(size_t n) { reset(n); }
  ~DevBuf() { clear(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) {
    o.p = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      clear();
      p = o.p;
      bytes = o.bytes;
      o.p = nullptr;
      o.bytes = 0;
    }
    return *this;
  }

  void clear() {
    if (p) qcuda::device_free(p);
    p = nullptr;
    bytes = 0;
  }
  bool reset(size_t n) {
    if (n == 0) {
      clear();
      return true;
    }
    if (p && bytes >= n) return true;
    clear();
    p = qcuda::device_alloc(n);
    if (!p) return false;
    bytes = n;
    return true;
  }
  bool ensure(size_t n) { return reset(n); }
  template <typename T>
  T* as() const {
    return static_cast<T*>(p);
  }
  float* f() const { return as<float>(); }
  uint16_t* u16() const { return as<uint16_t>(); }
  int32_t* i32() const { return as<int32_t>(); }
};

struct BfEntry {
  DevBuf* buf = nullptr;
  std::vector<uint64_t> shape;
};

struct ConvW {
  const float* w = nullptr;
  const float* bias = nullptr;
  int cout = 0;
  int cin = 0;
  int K = 1;
};

struct TransW {
  const float* w = nullptr;
  const float* bias = nullptr;  // expanded [s*Cout]
  int cin = 0;
  int cout = 0;
  int s = 1;
  int M = 1;
  int K = 0;
};

struct LayerW {
  const uint16_t* in_ln = nullptr;
  const uint16_t* post_ln = nullptr;
  const uint16_t* q_w = nullptr;
  const uint16_t* k_w = nullptr;
  const uint16_t* v_w = nullptr;
  const uint16_t* o_w = nullptr;
  const uint16_t* q_norm = nullptr;
  const uint16_t* k_norm = nullptr;
  const uint16_t* gate_w = nullptr;
  const uint16_t* up_w = nullptr;
  const uint16_t* down_w = nullptr;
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
  const uint16_t* final_norm = nullptr;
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
  qcuda::host_bf16_to_f32(logits_bf, scores.data(), static_cast<size_t>(V));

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

inline float bf_to_f32_h(uint16_t h) {
  float f;
  qcuda::host_bf16_to_f32(&h, &f, 1);
  return f;
}
inline uint16_t f32_to_bf_h(float f) {
  uint16_t h;
  qcuda::host_f32_to_bf16(&f, &h, 1);
  return h;
}
inline uint16_t bf_add_h(uint16_t a, uint16_t b) {
  return f32_to_bf_h(bf_to_f32_h(a) + bf_to_f32_h(b));
}

struct KVCache {
  int layers = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int cap = 0;
  std::vector<DevBuf> k;
  std::vector<DevBuf> v;

  void init(int L, int h, int d) {
    release();
    layers = L;
    kv_heads = h;
    head_dim = d;
    k.resize(static_cast<size_t>(L));
    v.resize(static_cast<size_t>(L));
  }
  bool ensure(int need, int past) {
    if (need <= cap) return true;
    int newcap = cap > 0 ? cap : 256;
    while (newcap < need) newcap *= 2;
    const size_t row_bytes =
        static_cast<size_t>(kv_heads) * static_cast<size_t>(head_dim) * 2;
    for (int i = 0; i < layers; ++i) {
      DevBuf nk;
      if (!nk.reset(static_cast<size_t>(newcap) * row_bytes)) return false;
      if (past > 0 && k[static_cast<size_t>(i)].p) {
        if (!qcuda::copy_dev(nk.p, k[static_cast<size_t>(i)].p,
                             static_cast<size_t>(past) * row_bytes))
          return false;
      }
      k[static_cast<size_t>(i)] = std::move(nk);
      DevBuf nv;
      if (!nv.reset(static_cast<size_t>(newcap) * row_bytes)) return false;
      if (past > 0 && v[static_cast<size_t>(i)].p) {
        if (!qcuda::copy_dev(nv.p, v[static_cast<size_t>(i)].p,
                             static_cast<size_t>(past) * row_bytes))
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
  int rows = 0;
  int hidden = 0;
  int inter = 0;
  int qdim = 0;
  int kvdim = 0;
  DevBuf h, norm, q, k, v, attn, proj, gate, up;

  bool ensure(int R, int H, int I, int QD, int KD) {
    if (rows >= R && hidden == H && inter == I && qdim == QD && kvdim == KD)
      return true;
    rows = R;
    hidden = H;
    inter = I;
    qdim = QD;
    kvdim = KD;
    const size_t r = static_cast<size_t>(R);
    return h.reset(r * H * 2) && norm.reset(r * H * 2) &&
           q.reset(r * QD * 2) && k.reset(r * KD * 2) &&
           v.reset(r * KD * 2) && attn.reset(r * QD * 2) &&
           proj.reset(r * H * 2) && gate.reset(r * I * 2) &&
           up.reset(r * I * 2);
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
  }
};

}  // namespace

struct Qwen3Tts::Impl {
  Config cfg;
  sonicboom::vocab::Vocab vocab;

  std::vector<std::unique_ptr<DevBuf>> owned;
  std::unordered_map<std::string, const float*> fptr;
  std::unordered_map<std::string, BfEntry> bf;
  std::unordered_map<std::string, ConvW> conv;
  std::unordered_map<std::string, TransW> trans;
  TransW trans_upsample[2];
  TransW trans_dec[4];
  ConvW conv_dec0;
  ConvW conv_dec6;
  ConvW quant_first_out;
  ConvW quant_rest_out;
  DevBuf* codebooks = nullptr;

  struct TalkerW {
    QwenW q;
    const uint16_t* text_emb = nullptr;
    const uint16_t* codec_emb = nullptr;
    const uint16_t* codec_head = nullptr;
    const uint16_t* fc1_w = nullptr;
    const uint16_t* fc1_b = nullptr;
    const uint16_t* fc2_w = nullptr;
    const uint16_t* fc2_b = nullptr;
    const uint16_t* bos_emb = nullptr;  // none; kept for clarity
  } talker;
  struct PredW {
    QwenW q;
    const uint16_t* proj_w = nullptr;
    const uint16_t* proj_b = nullptr;
    const uint16_t* lm[15] = {};
    const uint16_t* emb[15] = {};
  } pred;
  qcuda::CodecTables codec_tables;

  KVCache talker_kv, pred_kv;
  Scratch tscratch, pscratch;
  DevBuf talker_out, pred_out;
  DevBuf pred_cat, pred_proj, pred_logits, pred_emb, id_dev;
  DevBuf dec_col;

  // helpers
  DevBuf* new_buf(size_t bytes) {
    auto b = std::make_unique<DevBuf>();
    if (!b->reset(bytes)) return nullptr;
    DevBuf* raw = b.get();
    owned.push_back(std::move(b));
    return raw;
  }
  const float* get_f(const std::string& name) const {
    auto it = fptr.find(name);
    return it == fptr.end() ? nullptr : it->second;
  }
  bool require_f(const std::string& name, const float** out,
                 std::string* err) const {
    const float* p = get_f(name);
    if (!p) return fail(err, "qwen3-tts: missing tensor " + name);
    *out = p;
    return true;
  }
  const uint16_t* bf_bind(const std::string& name,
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
    return it->second.buf->u16();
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
      DevBuf* b = new_buf(sp->size());
      if (!b)
        return fail(err, "qwen3-tts: device allocation failed loading " + t.name +
                             ": " + qcuda::last_error());
      if (!qcuda::upload(b->p, sp->data(), sp->size()))
        return fail(err, "qwen3-tts: upload failed " + t.name + ": " +
                             qcuda::last_error());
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
        DevBuf* b = new_buf(vals.size() * 4);
        if (!b) return fail(err, "qwen3-tts: device allocation failed");
        if (!qcuda::upload(b->p, vals.data(), vals.size() * 4))
          return fail(err, "qwen3-tts: upload failed: " +
                               std::string(qcuda::last_error()));
        fptr[t.name] = b->f();
      } else {
        DevBuf* b = new_buf(nbytes);
        if (!b) return fail(err, "qwen3-tts: device allocation failed");
        if (!qcuda::upload(b->p, sp->data(), nbytes))
          return fail(err, "qwen3-tts: upload failed: " +
                               std::string(qcuda::last_error()));
        fptr[t.name] = b->f();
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
      DevBuf* b = new_buf(all.size() * 4);
      if (!b) return fail(err, "qwen3-tts: device allocation failed for codebooks");
      if (!qcuda::upload(b->p, all.data(), all.size() * 4))
        return fail(err, "qwen3-tts: codebook upload failed: " +
                             std::string(qcuda::last_error()));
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
        DevBuf* wb = new_buf(packed.size() * 4);
        if (!wb) return fail(err, "qwen3-tts: device allocation failed for " + t.name);
        if (!qcuda::upload(wb->p, packed.data(), packed.size() * 4))
          return fail(err, "qwen3-tts: upload failed for " + t.name);

        const float* bias_ptr = nullptr;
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
          DevBuf* bb = new_buf(rep.size() * 4);
          if (!bb)
            return fail(err, "qwen3-tts: device allocation failed for " + bname);
          if (!qcuda::upload(bb->p, rep.data(), rep.size() * 4))
            return fail(err, "qwen3-tts: upload failed for " + bname);
          bias_ptr = bb->f();
        }
        TransW tw;
        tw.w = wb->f();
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
        DevBuf* b = new_buf(sp->size());
        if (!b)
          return fail(err, "qwen3-tts: device allocation failed for " + t.name);
        if (!qcuda::upload(b->p, sp->data(), sp->size()))
          return fail(err, "qwen3-tts: upload failed for " + t.name);
        fptr[t.name] = b->f();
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
      DevBuf* wb = new_buf(packed.size() * 4);
      if (!wb)
        return fail(err, "qwen3-tts: device allocation failed for " + t.name);
      if (!qcuda::upload(wb->p, packed.data(), packed.size() * 4))
        return fail(err, "qwen3-tts: upload failed for " + t.name);
      const std::string bname =
          t.name.substr(0, t.name.size() - 7) + ".bias";
      ConvW cw;
      cw.w = wb->f();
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
    auto get_conv = [&](const std::string& n, ConvW* out) -> bool {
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
        !get_conv("decoder.decoder.0.conv.weight", &conv_dec0) ||
        !get_conv("decoder.decoder.6.conv.weight", &conv_dec6) ||
        !get_conv("decoder.quantizer.rvq_first.output_proj.weight",
                  &quant_first_out) ||
        !get_conv("decoder.quantizer.rvq_rest.output_proj.weight",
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

    codec_tables.t[0] = talker.codec_emb;
    for (int i = 0; i < 15; ++i) codec_tables.t[i + 1] = pred.emb[i];
    return true;
  }

  bool qwen_forward(const QwenW& w, KVCache& kv, Scratch& sc,
                    const uint16_t* src_dev, int T, int past, uint16_t* out_dev,
                    std::string* err) {
    const int H = w.hidden;
    const int I = w.inter;
    const int QD = w.q_dim;
    const int KD = w.kv_dim;
    if (!kv.ensure(past + T, past))
      return fail(err, "qwen3-tts: KV allocation failed: " +
                           std::string(qcuda::last_error()));
    if (!sc.ensure(T, H, I, QD, KD))
      return fail(err, "qwen3-tts: scratch allocation failed: " +
                           std::string(qcuda::last_error()));
    if (!ck(qcuda::copy_dev(sc.h.p, src_dev,
                            static_cast<size_t>(T) * H * 2),
            "copy input", err))
      return false;
    const float scale =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(w.head_dim)));
    for (int li = 0; li < w.layers; ++li) {
      const LayerW& lw = w.l[static_cast<size_t>(li)];
      if (!ck(qcuda::rmsnorm_bf16(sc.h.u16(), lw.in_ln, sc.norm.u16(), T, H,
                                  w.eps),
              "rmsnorm", err))
        return false;
      if (!ck(qcuda::gemm_bf16(sc.norm.u16(), lw.q_w, nullptr, sc.q.u16(), T,
                               H, QD),
              "q_proj", err) ||
          !ck(qcuda::gemm_bf16(sc.norm.u16(), lw.k_w, nullptr, sc.k.u16(), T,
                               H, KD),
              "k_proj", err) ||
          !ck(qcuda::gemm_bf16(sc.norm.u16(), lw.v_w, nullptr, sc.v.u16(), T,
                               H, KD),
              "v_proj", err))
        return false;
      if (!ck(qcuda::rmsnorm_bf16(sc.q.u16(), lw.q_norm, sc.q.u16(),
                                  T * w.heads, w.head_dim, w.eps),
              "q_norm", err) ||
          !ck(qcuda::rmsnorm_bf16(sc.k.u16(), lw.k_norm, sc.k.u16(),
                                  T * w.kv_heads, w.head_dim, w.eps),
              "k_norm", err))
        return false;
      if (!ck(qcuda::rope_bf16_inplace(sc.q.u16(), T, w.heads, w.head_dim, past,
                                       w.theta),
              "rope q", err) ||
          !ck(qcuda::rope_bf16_inplace(sc.k.u16(), T, w.kv_heads, w.head_dim,
                                       past, w.theta),
              "rope k", err))
        return false;
      if (!ck(qcuda::kv_store_bf16(kv.k[static_cast<size_t>(li)].u16(),
                                   kv.v[static_cast<size_t>(li)].u16(),
                                   sc.k.u16(), sc.v.u16(), T, w.kv_heads,
                                   w.head_dim, past, kv.cap),
              "kv_store", err))
        return false;
      if (!ck(qcuda::attention_bf16(
                  sc.q.u16(), kv.k[static_cast<size_t>(li)].u16(),
                  kv.v[static_cast<size_t>(li)].u16(), sc.attn.u16(), T,
                  w.heads, w.kv_heads, w.head_dim, past, scale),
              "attention", err))
        return false;
      if (!ck(qcuda::gemm_bf16(sc.attn.u16(), lw.o_w, nullptr, sc.proj.u16(),
                               T, QD, H),
              "o_proj", err) ||
          !ck(qcuda::add_bf16_inplace(sc.h.u16(), sc.proj.u16(),
                                      static_cast<size_t>(T) * H),
              "attn residual", err))
        return false;
      if (!ck(qcuda::rmsnorm_bf16(sc.h.u16(), lw.post_ln, sc.norm.u16(), T, H,
                                  w.eps),
              "post rmsnorm", err))
        return false;
      if (!ck(qcuda::gemm_bf16(sc.norm.u16(), lw.gate_w, nullptr,
                               sc.gate.u16(), T, H, I),
              "gate_proj", err) ||
          !ck(qcuda::gemm_bf16(sc.norm.u16(), lw.up_w, nullptr, sc.up.u16(), T,
                               H, I),
              "up_proj", err) ||
          !ck(qcuda::swiglu_bf16(sc.gate.u16(), sc.up.u16(), sc.gate.u16(),
                                 static_cast<size_t>(T) * I),
              "swiglu", err) ||
          !ck(qcuda::gemm_bf16(sc.gate.u16(), lw.down_w, nullptr,
                               sc.proj.u16(), T, I, H),
              "down_proj", err) ||
          !ck(qcuda::add_bf16_inplace(sc.h.u16(), sc.proj.u16(),
                                      static_cast<size_t>(T) * H),
              "mlp residual", err))
        return false;
    }
    if (!ck(qcuda::rmsnorm_bf16(sc.h.u16(), w.final_norm, out_dev, T, H,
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
    DevBuf ids_dev, x_dev, h_dev, y_dev;
    if (!ids_dev.reset(static_cast<size_t>(n) * 4) ||
        !x_dev.reset(static_cast<size_t>(n) * H * 2) ||
        !h_dev.reset(static_cast<size_t>(n) * H * 2) ||
        !y_dev.reset(static_cast<size_t>(n) * H * 2))
      return fail(err, "qwen3-tts: device allocation failed");
    if (!ck(qcuda::upload(ids_dev.p, ids.data(), static_cast<size_t>(n) * 4),
            "upload ids", err))
      return false;
    if (!ck(qcuda::embedding_gather_bf16(talker.text_emb, ids_dev.i32(),
                                         x_dev.u16(), n, H),
            "text embedding", err))
      return false;
    if (!ck(qcuda::gemm_bf16(x_dev.u16(), talker.fc1_w, talker.fc1_b,
                             h_dev.u16(), n, H, H),
            "text fc1", err))
      return false;
    if (!ck(qcuda::silu_bf16(h_dev.u16(), h_dev.u16(),
                             static_cast<size_t>(n) * H),
            "text silu", err))
      return false;
    if (!ck(qcuda::gemm_bf16(h_dev.u16(), talker.fc2_w, talker.fc2_b,
                             y_dev.u16(), n, H, H),
            "text fc2", err))
      return false;
    out_host->resize(static_cast<size_t>(n) * H);
    if (!ck(qcuda::download(out_host->data(), y_dev.u16(),
                            static_cast<size_t>(n) * H * 2),
            "download text projection", err))
      return false;
    return true;
  }

  bool gather_codec_rows(const std::vector<int32_t>& ids,
                         std::vector<uint16_t>* out_host, std::string* err) {
    const int n = static_cast<int>(ids.size());
    const int H = cfg.hidden;
    DevBuf ids_dev, out_dev;
    if (!ids_dev.reset(static_cast<size_t>(n) * 4) ||
        !out_dev.reset(static_cast<size_t>(n) * H * 2))
      return fail(err, "qwen3-tts: device allocation failed");
    if (!ck(qcuda::upload(ids_dev.p, ids.data(), static_cast<size_t>(n) * 4),
            "upload codec ids", err))
      return false;
    if (!ck(qcuda::embedding_gather_bf16(talker.codec_emb, ids_dev.i32(),
                                         out_dev.u16(), n, H),
            "codec embedding", err))
      return false;
    out_host->resize(static_cast<size_t>(n) * H);
    if (!ck(qcuda::download(out_host->data(), out_dev.u16(),
                            static_cast<size_t>(n) * H * 2),
            "download codec embeddings", err))
      return false;
    return true;
  }

  bool conv1d_f32(const float* x, int64_t T, const ConvW& cw, int64_t dil,
                  DevBuf& out, std::string* err) {
    if (!out.reset(static_cast<size_t>(T) * cw.cout * 4))
      return fail(err, "qwen3-tts: decoder allocation failed");
    if (cw.K == 1) {
      return ck(qcuda::gemm_f32(x, cw.w, cw.bias, out.f(), static_cast<int>(T),
                                cw.cin, cw.cout),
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
                           std::string(qcuda::last_error()));
    for (int64_t t0 = 0; t0 < T; t0 += band) {
      const int64_t b = std::min(band, T - t0);
      if (!ck(qcuda::conv_im2col_f32(x, dec_col.f(), t0, b, T, cw.cin, cw.K,
                                     dil),
              "conv im2col", err))
        return false;
      if (!ck(qcuda::gemm_f32(dec_col.f(), cw.w, cw.bias,
                              out.f() + static_cast<size_t>(t0) * cw.cout,
                              static_cast<int>(b),
                              static_cast<int>(static_cast<int64_t>(cw.K) *
                                               cw.cin),
                              cw.cout),
              "conv gemm", err))
        return false;
    }
    return true;
  }

  bool transconv_f32(const float* x, int64_t Tin, const TransW& tw,
                     DevBuf& out, std::string* err) {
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
                           std::string(qcuda::last_error()));
    const int64_t N = static_cast<int64_t>(tw.s) * tw.cout;
    for (int64_t q0 = 0; q0 < Tin; q0 += band) {
      const int64_t b = std::min(band, Tin - q0);
      if (!ck(qcuda::transconv_prepare_f32(x, dec_col.f(), q0, b, Tin, tw.cin,
                                           tw.M),
              "transconv prepare", err))
        return false;
      float* dst = out.f() + static_cast<size_t>(q0) * N;
      if (!ck(qcuda::gemm_f32_ldc(dec_col.f(), tw.w, dst, static_cast<int>(b),
                                  static_cast<int>(K), static_cast<int>(N),
                                  static_cast<int>(N)),
              "transconv gemm", err))
        return false;
      if (tw.bias) {
        if (!ck(qcuda::add_bias_f32_rows(dst, tw.bias, b, N, N),
                "transconv bias", err))
          return false;
      }
    }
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
    DevBuf codes_dev;
    if (!codes_dev.reset(static_cast<size_t>(T) * 16 * 4))
      return fail(err, "qwen3-tts: decoder codes allocation failed");
    if (!ck(qcuda::upload(codes_dev.p, codes_host.data(),
                          static_cast<size_t>(T) * 16 * 4),
            "upload codes", err))
      return false;

    DevBuf sum_first, sum_rest;
    if (!sum_first.reset(static_cast<size_t>(T) * 256 * 4) ||
        !sum_rest.reset(static_cast<size_t>(T) * 256 * 4))
      return fail(err, "qwen3-tts: decoder quantizer allocation failed");
    if (!ck(qcuda::quantizer_sum_f32(codebooks->f(), codes_dev.i32(),
                                     sum_first.f(), sum_rest.f(),
                                     static_cast<int>(T)),
            "quantizer_sum", err))
      return false;
    codes_dev.clear();

    DevBuf hq_first, hq_rest, cur;
    if (!hq_first.reset(static_cast<size_t>(T) * 512 * 4) ||
        !hq_rest.reset(static_cast<size_t>(T) * 512 * 4) ||
        !cur.reset(static_cast<size_t>(T) * 512 * 4))
      return fail(err, "qwen3-tts: decoder quantizer output allocation failed");
    if (!ck(qcuda::gemm_f32(sum_first.f(), quant_first_out.w, nullptr,
                            hq_first.f(), static_cast<int>(T), 256, 512),
            "quant first proj", err) ||
        !ck(qcuda::gemm_f32(sum_rest.f(), quant_rest_out.w, nullptr,
                            hq_rest.f(), static_cast<int>(T), 256, 512),
            "quant rest proj", err))
      return false;
    sum_first.clear();
    sum_rest.clear();
    if (!ck(qcuda::add_f32(hq_first.f(), hq_rest.f(), cur.f(),
                           static_cast<size_t>(T) * 512),
            "quant add", err))
      return false;
    hq_first.clear();
    hq_rest.clear();

    // pre_conv 512 -> 1024, K=3 causal.
    {
      ConvW cw;
      if (!get_conv("decoder.pre_conv.conv.weight", &cw, err)) return false;
      DevBuf pre;
      if (!conv1d_f32(cur.f(), T, cw, 1, pre, err)) return false;
      cur = std::move(pre);
    }

    // pre_transformer
    const int H = 512;
    const int NH = 16;
    const int HD = 64;
    const int INTER = 1024;
    DevBuf x512;
    if (!x512.reset(static_cast<size_t>(T) * H * 4))
      return fail(err, "qwen3-tts: decoder transformer allocation failed");
    {
      const float* w = nullptr;
      const float* b = nullptr;
      if (!require_f("decoder.pre_transformer.input_proj.weight", &w, err) ||
          !require_f("decoder.pre_transformer.input_proj.bias", &b, err))
        return false;
      if (!ck(qcuda::gemm_f32(cur.f(), w, b, x512.f(), static_cast<int>(T),
                              1024, H),
              "decoder input_proj", err))
        return false;
    }
    cur.clear();
    for (int li = 0; li < 8; ++li) {
      const std::string lp =
          "decoder.pre_transformer.layers." + std::to_string(li) + ".";
      DevBuf norm;
      if (!norm.reset(static_cast<size_t>(T) * H * 4))
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      const float *ln_w = nullptr, *qw = nullptr, *kw = nullptr, *vw = nullptr,
                  *ow = nullptr, *as = nullptr, *post_w = nullptr,
                  *gw = nullptr, *uw = nullptr, *dw = nullptr, *ms = nullptr;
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
      if (!ck(qcuda::rmsnorm_f32(x512.f(), ln_w, norm.f(), static_cast<int>(T),
                                 H, 1e-5f),
              "decoder attn norm", err))
        return false;
      DevBuf q, k, v, attn, o;
      if (!q.reset(static_cast<size_t>(T) * 1024 * 4) ||
          !k.reset(static_cast<size_t>(T) * 1024 * 4) ||
          !v.reset(static_cast<size_t>(T) * 1024 * 4) ||
          !attn.reset(static_cast<size_t>(T) * 1024 * 4) ||
          !o.reset(static_cast<size_t>(T) * H * 4))
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      if (!ck(qcuda::gemm_f32(norm.f(), qw, nullptr, q.f(),
                              static_cast<int>(T), H, 1024),
              "decoder q_proj", err) ||
          !ck(qcuda::gemm_f32(norm.f(), kw, nullptr, k.f(),
                              static_cast<int>(T), H, 1024),
              "decoder k_proj", err) ||
          !ck(qcuda::gemm_f32(norm.f(), vw, nullptr, v.f(),
                              static_cast<int>(T), H, 1024),
              "decoder v_proj", err))
        return false;
      norm.clear();
      if (!ck(qcuda::rope_f32_inplace(q.f(), static_cast<int>(T), NH, HD, 0,
                                      cfg.dec_rope_theta),
              "decoder rope q", err) ||
          !ck(qcuda::rope_f32_inplace(k.f(), static_cast<int>(T), NH, HD, 0,
                                      cfg.dec_rope_theta),
              "decoder rope k", err))
        return false;
      if (!ck(qcuda::attention_f32(q.f(), k.f(), v.f(), attn.f(),
                                   static_cast<int>(T), NH, HD, 0.125f,
                                   cfg.dec_window),
              "decoder attention", err))
        return false;
      q.clear();
      k.clear();
      v.clear();
      if (!ck(qcuda::gemm_f32(attn.f(), ow, nullptr, o.f(),
                              static_cast<int>(T), 1024, H),
              "decoder o_proj", err))
        return false;
      attn.clear();
      DevBuf cur2;
      if (!cur2.reset(static_cast<size_t>(T) * H * 4))
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      if (!ck(qcuda::scale_add_f32(x512.f(), o.f(), as, cur2.f(),
                                   static_cast<int64_t>(T), H),
              "decoder attn scale", err))
        return false;
      o.clear();
      x512 = std::move(cur2);

      DevBuf norm2;
      if (!norm2.reset(static_cast<size_t>(T) * H * 4))
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      if (!ck(qcuda::rmsnorm_f32(x512.f(), post_w, norm2.f(),
                                 static_cast<int>(T), H, 1e-5f),
              "decoder post norm", err))
        return false;
      DevBuf gate, up, down;
      if (!gate.reset(static_cast<size_t>(T) * INTER * 4) ||
          !up.reset(static_cast<size_t>(T) * INTER * 4) ||
          !down.reset(static_cast<size_t>(T) * H * 4))
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      if (!ck(qcuda::gemm_f32(norm2.f(), gw, nullptr, gate.f(),
                              static_cast<int>(T), H, INTER),
              "decoder gate", err) ||
          !ck(qcuda::gemm_f32(norm2.f(), uw, nullptr, up.f(),
                              static_cast<int>(T), H, INTER),
              "decoder up", err))
        return false;
      norm2.clear();
      if (!ck(qcuda::swiglu_f32(gate.f(), up.f(), gate.f(),
                                static_cast<size_t>(T) * INTER),
              "decoder swiglu", err))
        return false;
      up.clear();
      if (!ck(qcuda::gemm_f32(gate.f(), dw, nullptr, down.f(),
                              static_cast<int>(T), INTER, H),
              "decoder down", err))
        return false;
      gate.clear();
      DevBuf cur3;
      if (!cur3.reset(static_cast<size_t>(T) * H * 4))
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      if (!ck(qcuda::scale_add_f32(x512.f(), down.f(), ms, cur3.f(),
                                   static_cast<int64_t>(T), H),
              "decoder mlp scale", err))
        return false;
      x512 = std::move(cur3);
    }
    {
      const float *nw = nullptr, *ow = nullptr, *ob = nullptr;
      if (!require_f("decoder.pre_transformer.norm.weight", &nw, err) ||
          !require_f("decoder.pre_transformer.output_proj.weight", &ow, err) ||
          !require_f("decoder.pre_transformer.output_proj.bias", &ob, err))
        return false;
      DevBuf normed;
      if (!normed.reset(static_cast<size_t>(T) * H * 4))
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      if (!ck(qcuda::rmsnorm_f32(x512.f(), nw, normed.f(),
                                 static_cast<int>(T), H, 1e-5f),
              "decoder final norm", err))
        return false;
      x512.clear();
      if (!cur.reset(static_cast<size_t>(T) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder transformer allocation failed");
      if (!ck(qcuda::gemm_f32(normed.f(), ow, ob, cur.f(),
                              static_cast<int>(T), H, 1024),
              "decoder output_proj", err))
        return false;
    }

    int64_t Tcur = T;
    // Upsample x2 blocks (transconv + ConvNeXt).
    for (int b = 0; b < 2; ++b) {
      const std::string pre =
          "decoder.upsample." + std::to_string(b) + ".1.";
      DevBuf tc;
      if (!transconv_f32(cur.f(), Tcur, trans_upsample[b], tc, err))
        return false;
      cur.clear();
      const int64_t T2 = Tcur * cfg.up_ratios[b];
      DevBuf dw;
      if (!dw.reset(static_cast<size_t>(T2) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      const float *dww = nullptr, *dwb = nullptr, *nw = nullptr, *nb = nullptr,
                  *pw1 = nullptr, *pb1 = nullptr, *pw2 = nullptr,
                  *pb2 = nullptr, *gam = nullptr;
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
      if (!ck(qcuda::conv_depthwise_f32(tc.f(), dww, dwb, dw.f(), T2, 1024, 7),
              "decoder convnext dwconv", err))
        return false;
      DevBuf ln;
      if (!ln.reset(static_cast<size_t>(T2) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      if (!ck(qcuda::layernorm_f32(dw.f(), nw, nb, ln.f(), T2, 1024, 1e-6f),
              "decoder convnext norm", err))
        return false;
      dw.clear();
      DevBuf p1;
      if (!p1.reset(static_cast<size_t>(T2) * 4096 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      if (!ck(qcuda::gemm_f32(ln.f(), pw1, pb1, p1.f(), T2, 1024, 4096),
              "decoder convnext pw1", err))
        return false;
      ln.clear();
      if (!ck(qcuda::gelu_f32(p1.f(), p1.f(), static_cast<size_t>(T2) * 4096),
              "decoder convnext gelu", err))
        return false;
      DevBuf p2;
      if (!p2.reset(static_cast<size_t>(T2) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      if (!ck(qcuda::gemm_f32(p1.f(), pw2, pb2, p2.f(), T2, 4096, 1024),
              "decoder convnext pw2", err))
        return false;
      p1.clear();
      DevBuf out;
      if (!out.reset(static_cast<size_t>(T2) * 1024 * 4))
        return fail(err, "qwen3-tts: decoder upsample allocation failed");
      if (!ck(qcuda::scale_add_f32(tc.f(), p2.f(), gam, out.f(), T2, 1024),
              "decoder convnext gamma", err))
        return false;
      cur = std::move(out);
      Tcur = T2;
    }

    // decoder.0: 1024 -> 1536, K=7 causal.
    {
      DevBuf d0;
      if (!conv1d_f32(cur.f(), Tcur, conv_dec0, 1, d0, err)) return false;
      cur = std::move(d0);
    }

    int dim = 1536;
    for (int b = 1; b <= 4; ++b) {
      const std::string base = "decoder.decoder." + std::to_string(b) + ".";
      const int in_dim = dim;
      const int out_dim = in_dim / 2;
      const int rate = cfg.up_rates[static_cast<size_t>(b - 1)];
      const float *a0 = nullptr, *b0 = nullptr;
      if (!require_f(base + "block.0.alpha", &a0, err) ||
          !require_f(base + "block.0.beta", &b0, err))
        return false;
      DevBuf sn;
      if (!sn.reset(static_cast<size_t>(Tcur) * in_dim * 4))
        return fail(err, "qwen3-tts: decoder block allocation failed");
      if (!ck(qcuda::snake_f32(cur.f(), a0, b0, sn.f(), Tcur, in_dim),
              "decoder snake", err))
        return false;
      cur.clear();
      DevBuf tc;
      if (!transconv_f32(sn.f(), Tcur, trans_dec[b - 1], tc, err))
        return false;
      sn.clear();
      cur = std::move(tc);
      Tcur *= rate;
      dim = out_dim;

      for (int r = 2; r <= 4; ++r) {
        const std::string rp = base + "block." + std::to_string(r) + ".";
        const int64_t dil = (r == 2) ? 1 : (r == 3) ? 3 : 9;
        const float *a1 = nullptr, *b1 = nullptr, *a2 = nullptr,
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
        DevBuf a1b;
        if (!a1b.reset(static_cast<size_t>(Tcur) * dim * 4))
          return fail(err, "qwen3-tts: decoder resunit allocation failed");
        if (!ck(qcuda::snake_f32(cur.f(), a1, b1, a1b.f(), Tcur, dim),
                "decoder resunit act1", err))
          return false;
        DevBuf o1;
        if (!conv1d_f32(a1b.f(), Tcur, c1w, dil, o1, err)) return false;
        a1b.clear();
        DevBuf a2b;
        if (!a2b.reset(static_cast<size_t>(Tcur) * dim * 4))
          return fail(err, "qwen3-tts: decoder resunit allocation failed");
        if (!ck(qcuda::snake_f32(o1.f(), a2, b2, a2b.f(), Tcur, dim),
                "decoder resunit act2", err))
          return false;
        o1.clear();
        DevBuf o2;
        if (!conv1d_f32(a2b.f(), Tcur, c2w, 1, o2, err)) return false;
        a2b.clear();
        if (!ck(qcuda::add_f32_inplace(cur.f(), o2.f(),
                                       static_cast<size_t>(Tcur) * dim),
                "decoder resunit residual", err))
          return false;
      }
    }

    // decoder.5 Snake 96, decoder.6 conv 96->1 K=7, clamp.
    {
      const float *a5 = nullptr, *b5 = nullptr;
      if (!require_f("decoder.decoder.5.alpha", &a5, err) ||
          !require_f("decoder.decoder.5.beta", &b5, err))
        return false;
      DevBuf s5;
      if (!s5.reset(static_cast<size_t>(Tcur) * 96 * 4))
        return fail(err, "qwen3-tts: decoder final snake allocation failed");
      if (!ck(qcuda::snake_f32(cur.f(), a5, b5, s5.f(), Tcur, 96),
              "decoder final snake", err))
        return false;
      cur.clear();
      DevBuf wav;
      if (!conv1d_f32(s5.f(), Tcur, conv_dec6, 1, wav, err)) return false;
      s5.clear();
      if (!ck(qcuda::clamp_f32(wav.f(), static_cast<size_t>(Tcur), -1.0f,
                               1.0f),
              "decoder clamp", err))
        return false;
      wav_out->resize(static_cast<size_t>(Tcur));
      if (!ck(qcuda::download(wav_out->data(), wav.f(),
                              static_cast<size_t>(Tcur) * 4),
              "decoder download wav", err))
        return false;
    }
    return true;
  }

  bool get_conv(const std::string& name, ConvW* out, std::string* err) const {
    auto it = conv.find(name);
    if (it == conv.end()) return fail(err, "qwen3-tts: missing weight " + name);
    *out = it->second;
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

  bool run_predictor(const uint16_t* past_hidden_dev, int32_t tok,
                     int32_t out_codes[15], const SampleParams& psp,
                     SplitMix64& rng, std::string* err) {
    const int th = cfg.hidden;
    const int ph = cfg.p_hidden;
    if (!pred_cat.reset(static_cast<size_t>(2) * th * 2) ||
        !pred_proj.reset(static_cast<size_t>(2) * ph * 2) ||
        !pred_logits.reset(2048 * 2) ||
        !pred_emb.reset(static_cast<size_t>(th) * 2) ||
        !id_dev.reset(4))
      return fail(err, "qwen3-tts: predictor buffer allocation failed");
    if (!pred_out.reset(static_cast<size_t>(2) * ph * 2))
      return fail(err, "qwen3-tts: predictor output allocation failed");
    if (!ck(qcuda::copy_dev(pred_cat.p, past_hidden_dev,
                            static_cast<size_t>(th) * 2),
            "predictor past hidden copy", err))
      return false;
    int32_t id = tok;
    if (!ck(qcuda::upload(id_dev.p, &id, 4), "predictor id upload", err) ||
        !ck(qcuda::embedding_gather_bf16(talker.codec_emb, id_dev.i32(),
                                         pred_cat.u16() + th, 1, th),
            "predictor token embed", err))
      return false;
    if (!ck(qcuda::gemm_bf16(pred_cat.u16(), pred.proj_w, pred.proj_b,
                             pred_proj.u16(), 2, th, ph),
            "predictor proj", err))
      return false;
    if (!qwen_forward(pred.q, pred_kv, pscratch, pred_proj.u16(), 2, 0,
                      pred_out.u16(), err))
      return false;
    if (!ck(qcuda::gemm_bf16(pred_out.u16() + ph, pred.lm[0], nullptr,
                             pred_logits.u16(), 1, ph, 2048),
            "predictor lm_head 0", err))
      return false;
    std::vector<uint16_t> logits_host(2048);
    std::vector<int32_t> empty_hist;
    if (!ck(qcuda::download(logits_host.data(), pred_logits.u16(), 2048 * 2),
            "predictor logits download", err))
      return false;
    out_codes[0] = sample_bf16(logits_host.data(), 2048, empty_hist, psp, rng);

    for (int g = 1; g <= 14; ++g) {
      id = out_codes[g - 1];
      if (!ck(qcuda::upload(id_dev.p, &id, 4), "predictor id upload", err) ||
          !ck(qcuda::embedding_gather_bf16(pred.emb[g - 1], id_dev.i32(),
                                           pred_emb.u16(), 1, th),
              "predictor codec embed", err) ||
          !ck(qcuda::gemm_bf16(pred_emb.u16(), pred.proj_w, pred.proj_b,
                               pred_proj.u16(), 1, th, ph),
              "predictor proj step", err))
        return false;
      if (!qwen_forward(pred.q, pred_kv, pscratch, pred_proj.u16(), 1, 1 + g,
                        pred_out.u16(), err))
        return false;
      if (!ck(qcuda::gemm_bf16(pred_out.u16(), pred.lm[g], nullptr,
                               pred_logits.u16(), 1, ph, 2048),
              "predictor lm_head", err))
        return false;
      if (!ck(qcuda::download(logits_host.data(), pred_logits.u16(), 2048 * 2),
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
    if (text_ids.empty()) return fail(err, "qwen3-tts: tokenizer produced no text tokens");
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
      for (int d = 0; d < H; ++d) row[static_cast<size_t>(d)] = bf_add_h(base[d], crow[d]);
      append_row(row.data());
    }
    for (size_t i = 0; i < T_text; ++i) {
      const uint16_t* brow = body_proj.data() + i * H;
      std::vector<uint16_t> row(static_cast<size_t>(H));
      for (int d = 0; d < H; ++d)
        row[static_cast<size_t>(d)] = bf_add_h(brow[d], codec_pad_row[d]);
      append_row(row.data());
    }
    {
      std::vector<uint16_t> row(static_cast<size_t>(H));
      for (int d = 0; d < H; ++d)
        row[static_cast<size_t>(d)] = bf_add_h(eos_row[d], codec_pad_row[d]);
      append_row(row.data());
    }
    {
      std::vector<uint16_t> row(static_cast<size_t>(H));
      for (int d = 0; d < H; ++d)
        row[static_cast<size_t>(d)] = bf_add_h(pad_row[d], codec_bos_row[d]);
      append_row(row.data());
    }

    const int P = static_cast<int>(prompt.size() / H);
    *P_out = P;
    *prompt_host = std::move(prompt);
    return true;
  }

  bool synthesize(const Qwen3TtsOptions& options, std::vector<float>* wav,
                  std::string* err) {
    const int H = cfg.hidden;
    std::vector<uint16_t> prompt_host;
    std::vector<int32_t> assistant_ids, instruct_ids;
    std::vector<uint16_t> tts_pad_host(static_cast<size_t>(H));
    int P = 0;
    if (!build_and_prefill(options, &prompt_host, &assistant_ids,
                           &instruct_ids, tts_pad_host.data(), &P, err))
      return false;

    DevBuf prompt_dev, tts_pad_dev, logits_dev;
    if (!prompt_dev.reset(prompt_host.size() * 2) ||
        !tts_pad_dev.reset(static_cast<size_t>(H) * 2) ||
        !logits_dev.reset(static_cast<size_t>(cfg.vocab) * 2))
      return fail(err, "qwen3-tts: device allocation failed for prompt");
    if (!ck(qcuda::upload(prompt_dev.p, prompt_host.data(),
                          prompt_host.size() * 2),
            "upload prompt", err) ||
        !ck(qcuda::upload(tts_pad_dev.p, tts_pad_host.data(),
                          static_cast<size_t>(H) * 2),
            "upload tts pad", err))
      return false;

    talker_kv.init(cfg.layers, cfg.kv_heads, cfg.head_dim);
    pred_kv.init(cfg.p_layers, cfg.p_kv_heads, cfg.p_head_dim);
    if (!talker_out.reset(static_cast<size_t>(P) * H * 2))
      return fail(err, "qwen3-tts: talker output allocation failed");
    if (!qwen_forward(talker.q, talker_kv, tscratch, prompt_dev.u16(), P, 0,
                      talker_out.u16(), err))
      return false;
    prompt_dev.clear();

    const uint16_t* last_hidden = talker_out.u16() +
                                  static_cast<size_t>(P - 1) * H;
    std::vector<uint16_t> hidden0(static_cast<size_t>(H));
    if (!ck(qcuda::download(hidden0.data(), last_hidden,
                            static_cast<size_t>(H) * 2),
            "download hidden0", err))
      return false;
    auto logits_from_hidden = [&](const uint16_t* hidden,
                                  std::vector<uint16_t>* out_logits_bf) -> bool {
      if (!ck(qcuda::gemm_bf16(hidden, talker.codec_head, nullptr,
                               logits_dev.u16(), 1, H, cfg.vocab),
              "codec_head", err))
        return false;
      out_logits_bf->resize(static_cast<size_t>(cfg.vocab));
      return ck(qcuda::download(out_logits_bf->data(), logits_dev.u16(),
                                static_cast<size_t>(cfg.vocab) * 2),
                "download logits", err);
    };

    std::vector<uint16_t> logits_bf;
    if (!logits_from_hidden(last_hidden, &logits_bf)) return false;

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

    DevBuf frame_dev, sum_dev;
    if (!frame_dev.reset(64) || !sum_dev.reset(static_cast<size_t>(H) * 2))
      return fail(err, "qwen3-tts: talker decode buffer allocation failed");

    while (tok != cfg.codec_eos && generated < max_new) {
      int32_t p[15];
      if (!run_predictor(last_hidden, tok, p, psp, rng, err)) return false;
      std::array<int32_t, 16> fr;
      fr[0] = tok;
      for (int i = 0; i < 15; ++i) {
        if (p[i] < 0 || p[i] >= 2048)
          return fail(err, "qwen3-tts: predictor produced invalid code");
        fr[static_cast<size_t>(i + 1)] = p[i];
      }
      frames.push_back(fr);
      if (!ck(qcuda::upload(frame_dev.p, fr.data(), 64),
              "frame codes upload", err) ||
          !ck(qcuda::codec_sum_bf16(codec_tables, frame_dev.i32(),
                                    tts_pad_dev.u16(), sum_dev.u16(), H),
              "codec_sum", err))
        return false;
      const int past = P + static_cast<int>(frames.size()) - 1;
      if (!qwen_forward(talker.q, talker_kv, tscratch, sum_dev.u16(), 1,
                        past, talker_out.u16(), err))
        return false;
      last_hidden = talker_out.u16();
      if (!logits_from_hidden(last_hidden, &logits_bf)) return false;
      tok = sample_bf16(logits_bf.data(), cfg.vocab, history, tsp, rng);
      history.push_back(tok);
      ++generated;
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

    return decode_wav(frames, wav, err);
  }
};

Qwen3Tts::Qwen3Tts(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen3Tts::~Qwen3Tts() = default;

bool is_qwen3_tts_model_dir(const std::string& model_dir) {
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

std::unique_ptr<Qwen3Tts> Qwen3Tts::load(const std::string& model_dir,
                                         std::string* error) {
  auto impl = std::make_unique<Impl>();
  const fs::path dir(model_dir);
  if (!parse_config(dir, &impl->cfg, error)) return nullptr;
  auto vocab = sonicboom::vocab::load_gpt2_vocab_files(
      dir / "vocab.json", dir / "merges.txt", dir / "tokenizer_config.json");
  if (!vocab)
    return fail(error, "qwen3-tts tokenizer: " + vocab.error()), nullptr;
  impl->vocab = std::move(*vocab);
  if (!qcuda::device_available())
    return fail(error, "qwen3-tts: no CUDA device available"), nullptr;
  if (!impl->load_bf16_model(dir / "model.safetensors", error)) return nullptr;
  if (!impl->load_decoder(dir / "speech_tokenizer" / "model.safetensors",
                          error))
    return nullptr;
  if (!impl->bind_weights(error)) return nullptr;
  auto out = std::unique_ptr<Qwen3Tts>(new Qwen3Tts(std::move(impl)));
  out->sample_rate_ = out->impl_->cfg.sample_rate;
  return out;
}

bool Qwen3Tts::synthesize(const Qwen3TtsOptions& options,
                          std::vector<float>* wav, std::string* error) {
  if (!impl_) return fail(error, "qwen3-tts: model not loaded");
  if (!wav) return fail(error, "qwen3-tts: null wav output");
  if (!impl_->synthesize(options, wav, error)) return false;
  return true;
}

}  // namespace sonicboom::model
