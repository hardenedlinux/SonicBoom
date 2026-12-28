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

// Text-to-speech through the stable C ABI (boom_tts_*): the CosyVoice3
// pipeline (speech-token LM, Flow DiT solver, HiFT vocoder) over a model
// directory. The model definitions, flow weights map, tokenizer special-token
// list and builtin voice are compiled into the library from
// models_def/cosyvoice3/; the caller supplies only the model directory.
//
// The host drives three device graphs, exactly as the reference pipeline does:
//   1. lm.def    one forward per generated speech token (RAS sampling on the
//                host; hidden rows grow one at a time; bucket T = L0 + max_len)
//   2. flow.def  one estimator pass per Euler step (10 steps, cosine schedule,
//                CFG folded into the batch of two)
//   3. hift.def  the vocoder over the final mel and the SineGen2 noise buffer
//
// All randomness (RAS draws, flow starting noise, HiFT excitation noise) comes
// from one deterministic splitmix64 stream seeded by the caller's `seed`, so
// the same seed and inputs write a byte-identical WAV. The graphs are
// deterministic themselves, so the noise is the only source of variation.

#include <sonicboom/capi.h>

#ifndef BOOM_BUILD_CUDA_ENABLED
#define BOOM_BUILD_CUDA_ENABLED 0
#endif

#include <sonicboom/model/ming_tts.h>
#include <sonicboom/model/qwen3_tts.h>
#include <sonicboom/vocab/vocab.h>

#include "capi_private.h"
#include "safetensors/json.h"
#include "tts_embedded.h"

#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
#include "planner/vulkan_backend.h"
#include "vulkan/vk_ming_tts.h"
#include "vulkan/vk_qwen3_tts.h"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

namespace {

namespace fs = std::filesystem;

// CosyVoice3 speech-token vocabulary and geometry.
constexpr int64_t kHidden = 896;            // LM hidden size
constexpr int64_t kVocab = 6761;            // speech token vocabulary = decoder rows
constexpr int64_t kSpeechTokenSize = 6561;  // generated speech-token ids < this
constexpr int64_t kSos = 6561;              // first stop-token id, masked by ignore_eos
constexpr int64_t kTaskId = 6563;           // instruct2 task marker
constexpr int64_t kStopEnd = 6760;          // last stop-token id (inclusive)

constexpr int64_t kBatch = 2;               // CFG folded into the batch dimension
constexpr int64_t kSteps = 10;              // Euler steps
constexpr float kCfgRate = 0.7f;
constexpr float kPadMask = -1.0e9f;
constexpr int64_t kChannels = 80;           // mel bins
constexpr int64_t kPromptFrames = 174;      // builtin voice prompt mel frames
constexpr int64_t kSpkDim = 192;
constexpr int64_t kRopeDim = 64;
constexpr double kRopeTheta = 1.0e6;
constexpr int64_t kHarmonics = 9;
constexpr int64_t kHop = 480;               // 24 kHz / 50 Hz mel rate
constexpr int kSampleRate = 24000;

constexpr int64_t kRasTopK = 25;
constexpr double kRasTopP = 0.8;
constexpr size_t kRasWinSize = 10;
constexpr double kRasTauR = 0.1;

// Tokens the official silent filter drops when they repeat too often.
constexpr int32_t kSilentTokens[] = {1,   2,   28,  29,   55,   248,
                                     494, 2241, 2242, 2322, 2323};

bool is_silent_token(int32_t t) {
  for (int32_t s : kSilentTokens)
    if (s == t) return true;
  return false;
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (splitmix64 + Box-Muller). One stream per synthesis call:
// the LM sampler draws first, then the flow noise, then the HiFT noise.
// ---------------------------------------------------------------------------
struct Prng {
  uint64_t state;

  explicit Prng(uint64_t seed) : state(seed) {}

  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  // Uniform in [0, 1) with 53 random bits.
  double uniform() {
    return static_cast<double>(next_u64() >> 11) *
           (1.0 / 9007199254740992.0);
  }

  // Uniform in [0, 1) as float32 (never rounds up to 1.0f).
  float uniform_f32() {
    const double u = uniform();
    float v = static_cast<float>(u);
    if (v >= 1.0f) v = std::nextafter(1.0f, 0.0f);
    return v;
  }

  float gaussian() {
    double u1 = uniform();
    if (u1 < 1.0e-300) u1 = 1.0e-300;
    const double u2 = uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    return static_cast<float>(r * std::cos(2.0 * 3.14159265358979323846 * u2));
  }
};

// Draw one index proportional to w[] by inverse CDF.
template <typename WeightVec>
int draw_index(const WeightVec &w, size_t n, Prng &rng) {
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) total += w[i];
  const double r = rng.uniform() * total;
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    acc += w[i];
    if (r < acc) return static_cast<int>(i);
  }
  return static_cast<int>(n) - 1;
}

// Official CosyVoice3 RAS sampler (cosyvoice/utils/common.py):
//   nucleus_sampling(softmax(logits), top_p=0.8, top_k=25) -> candidate
//   if the candidate appears >= win_size*tau_r times in the last win_size
//   decoded tokens, mask it and resample over the full distribution.
// ignore_eos masks the first stop token (kSos) while i < min_len.
int32_t sample_ras(const float *logits, bool ignore_eos,
                   const std::vector<int32_t> &decoded, Prng &rng) {
  const size_t n = static_cast<size_t>(kVocab);
  std::vector<double> p(n);
  double max_l = static_cast<double>(logits[0]);
  for (size_t i = 1; i < n; ++i)
    if (static_cast<double>(logits[i]) > max_l)
      max_l = static_cast<double>(logits[i]);
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (ignore_eos && static_cast<int64_t>(i) == kSos) {
      p[i] = 0.0;
      continue;
    }
    p[i] = std::exp(static_cast<double>(logits[i]) - max_l);
    sum += p[i];
  }
  for (size_t i = 0; i < n; ++i) p[i] /= sum;

  std::vector<int> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = static_cast<int>(i);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return p[a] > p[b]; });

  // nucleus: collect while cum_prob < top_p and count < top_k.
  std::vector<double> probs;
  std::vector<int32_t> ids;
  double cum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!(cum < kRasTopP && static_cast<int64_t>(ids.size()) < kRasTopK))
      break;
    cum += p[order[i]];
    probs.push_back(p[order[i]]);
    ids.push_back(static_cast<int32_t>(order[i]));
  }
  int32_t top = ids[static_cast<size_t>(draw_index(probs, probs.size(), rng))];

  // Repetition check against the last win_size decoded tokens.
  size_t rep = 0;
  const size_t start =
      decoded.size() > kRasWinSize ? decoded.size() - kRasWinSize : 0;
  for (size_t k = start; k < decoded.size(); ++k)
    if (decoded[k] == top) ++rep;
  if (static_cast<double>(rep) >=
      static_cast<double>(kRasWinSize) * kRasTauR) {
    p[static_cast<size_t>(top)] = 0.0;
    return static_cast<int32_t>(draw_index(p, p.size(), rng));
  }
  return top;
}

// ---------------------------------------------------------------------------
// RAII handles around C API objects.
// ---------------------------------------------------------------------------
struct WeightsHandle {
  boom_weights *w = nullptr;
  ~WeightsHandle() {
    if (w) boom_weights_free(w);
  }
  WeightsHandle() = default;
  WeightsHandle(const WeightsHandle &) = delete;
  WeightsHandle &operator=(const WeightsHandle &) = delete;
};

struct ExecHandle {
  boom_executable *exe = nullptr;
  ~ExecHandle() {
    if (exe) boom_executable_free(exe);
  }
  ExecHandle() = default;
  ExecHandle(const ExecHandle &) = delete;
  ExecHandle &operator=(const ExecHandle &) = delete;
};

int64_t round_up(int64_t v, int64_t to) { return ((v + to - 1) / to) * to; }

}  // namespace

// One speaker reference: the LM prompt text plus the Flow prompt speech
// tokens, prompt mel [174, 80] and speaker embedding [192].
struct TtsVoice {
  std::vector<int32_t> prompt_text;
  std::vector<int32_t> prompt_speech_tokens;
  std::vector<float> prompt_speech_feat;
  std::vector<float> spk_embedding;
};

struct boom_tts_model {
  fs::path dir;
  // Model family selected at load time. Native neural TTS families (Qwen3-TTS,
  // Ming-3.0-TTS) run on whichever backend SONICBOOM_BACKEND selected at load:
  // 1 = CUDA, 2 = Vulkan; 0 = none (CosyVoice3 device-graph pipeline).
  bool is_qwen3 = false;
  bool is_ming = false;
  int native_backend = 0;
#if BOOM_BUILD_CUDA_ENABLED
  std::unique_ptr<sonicboom::model::Qwen3Tts> qwen3;
  std::unique_ptr<sonicboom::model::MingTts> ming;
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  std::unique_ptr<sonicboom::vulkan::VkQwen3Tts> vk_qwen3;
  std::unique_ptr<sonicboom::vulkan::VkMingTts> vk_ming;
#endif
  sonicboom::vocab::Vocab vocab;
  std::unique_ptr<WeightsHandle> flow_w;
  std::unique_ptr<WeightsHandle> hift_w;
  std::unique_ptr<WeightsHandle> llm_w;
  const float *embed_tokens = nullptr;  // llm.model.model.embed_tokens.weight
  int64_t embed_rows = 0;
  const float *speech_emb = nullptr;    // speech_embedding.weight [6761, 896]
  TtsVoice voice;                       // builtin voice builtin-zh-01

  // Caches of compiled device graphs, keyed by the bucket they were expanded
  // for. Guarded by mu: syntheses on the same handle are serialized.
  std::mutex mu;
  std::map<int64_t, std::unique_ptr<ExecHandle>> lm_execs;
  std::map<std::pair<int64_t, int64_t>, std::unique_ptr<ExecHandle>> flow_execs;
  std::map<int64_t, std::unique_ptr<ExecHandle>> hift_execs;

  // Handle lifetime guard (same discipline as the image/LLM handles).
  uint32_t refs = 0;
};

namespace {

int tts_native_sample_rate(const boom_tts_model *m) {
  if (!m) return 0;
#if BOOM_BUILD_CUDA_ENABLED
  if (m->native_backend == 1) {
    if (m->is_qwen3 && m->qwen3) return m->qwen3->sample_rate();
    if (m->is_ming && m->ming) return m->ming->sample_rate();
  }
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (m->native_backend == 2) {
    if (m->is_qwen3 && m->vk_qwen3) return m->vk_qwen3->sample_rate();
    if (m->is_ming && m->vk_ming) return m->vk_ming->sample_rate();
  }
#endif
  return kSampleRate;
}

bool tts_native_synthesize_qwen3([[maybe_unused]] boom_tts_model *m,
                                 [[maybe_unused]] const sonicboom::model::Qwen3TtsOptions &qo,
                                 [[maybe_unused]] std::vector<float> *wav,
                                 std::string *err) {
#if BOOM_BUILD_CUDA_ENABLED
  if (m->native_backend == 1 && m->qwen3)
    return m->qwen3->synthesize(qo, wav, err);
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (m->native_backend == 2 && m->vk_qwen3)
    return m->vk_qwen3->synthesize(qo, wav, err);
#endif
  if (err) *err = "no Qwen3-TTS backend loaded";
  return false;
}

bool tts_native_synthesize_ming([[maybe_unused]] boom_tts_model *m,
                                [[maybe_unused]] const sonicboom::model::MingTtsOptions &mo,
                                [[maybe_unused]] std::vector<float> *wav,
                                std::string *err) {
#if BOOM_BUILD_CUDA_ENABLED
  if (m->native_backend == 1 && m->ming)
    return m->ming->synthesize(mo, wav, err);
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  if (m->native_backend == 2 && m->vk_ming)
    return m->vk_ming->synthesize(mo, wav, err);
#endif
  if (err) *err = "no Ming-3.0-TTS backend loaded";
  return false;
}

std::mutex g_tts_models_mu;
std::condition_variable g_tts_models_cv;
std::unordered_set<boom_tts_model *> g_tts_models;

class TtsModelRef {
 public:
  explicit TtsModelRef(const boom_tts_model *h) {
    if (!h) return;
    std::lock_guard<std::mutex> lk(g_tts_models_mu);
    auto it = g_tts_models.find(const_cast<boom_tts_model *>(h));
    if (it == g_tts_models.end()) return;
    ++(*it)->refs;
    h_ = *it;
  }
  ~TtsModelRef() {
    if (!h_) return;
    std::lock_guard<std::mutex> lk(g_tts_models_mu);
    if (--h_->refs == 0) g_tts_models_cv.notify_all();
  }
  TtsModelRef(const TtsModelRef &) = delete;
  TtsModelRef &operator=(const TtsModelRef &) = delete;
  explicit operator bool() const { return h_ != nullptr; }

 private:
  boom_tts_model *h_ = nullptr;
};

boom_status fail_arg(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_INTERNAL, "invalid argument");
  return BOOM_ERR_INTERNAL;
}

boom_status fail_freed(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_INTERNAL, "tts model is freed");
  return BOOM_ERR_INTERNAL;
}

boom_status fail_unsupported(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_RUNTIME,
            "SonicBoom was built without CUDA; text-to-speech needs the CUDA "
            "build");
  return BOOM_ERR_UNSUPPORTED;
}

boom_status fail_runtime(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
  return BOOM_ERR_RUNTIME;
}

boom_status fail_binding(boom_error **err_out, const std::string &msg) {
  set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
  return BOOM_ERR_BINDING;
}

std::string read_text_file(const fs::path &path, bool *ok) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    *ok = false;
    return {};
  }
  std::string s((std::istreambuf_iterator<char>(f)),
                std::istreambuf_iterator<char>());
  *ok = true;
  return s;
}

// configuration.json is the authoritative model-kind signal: a TTS directory
// declares task "text-to-speech". Anything else (an LLM, an image model) is
// refused rather than guessed from file names.
bool check_tts_configuration(const fs::path &dir, std::string *why) {
  const fs::path cfg = dir / "configuration.json";
  std::error_code ec;
  if (!fs::is_regular_file(cfg, ec)) {
    *why = "missing " + cfg.string();
    return false;
  }
  bool ok = false;
  const std::string text = read_text_file(cfg, &ok);
  if (!ok) {
    *why = "cannot read " + cfg.string();
    return false;
  }
  std::string perr;
  auto j = sonicboom::safetensors::detail::parse_json(text, &perr);
  if (!j || j->type != sonicboom::safetensors::detail::JsonValue::Type::Object) {
    *why = cfg.string() + " is not a JSON object";
    return false;
  }
  const auto *task = j->find("task");
  if (!task ||
      task->type != sonicboom::safetensors::detail::JsonValue::Type::String) {
    *why = cfg.string() + " has no string \"task\" field";
    return false;
  }
  if (task->string != "text-to-speech") {
    *why = cfg.string() + " declares task \"" + task->string +
           "\", not \"text-to-speech\"";
    return false;
  }
  return true;
}

boom_status open_store(const fs::path &path, std::unique_ptr<WeightsHandle> *out,
                       boom_error **err_out, const std::string &hint = {}) {
  boom_weights *w = nullptr;
  const boom_status st =
      boom_weights_open(path.string().c_str(), BOOM_WEIGHT_FORMAT_AUTO, 0, &w,
                        err_out);
  if (st != BOOM_OK) {
    if (!hint.empty() && err_out && *err_out) {
      // Append the conversion hint to the weight error message.
      (*err_out)->message += " (" + hint + ")";
    }
    return st;
  }
  auto h = std::make_unique<WeightsHandle>();
  h->w = w;
  *out = std::move(h);
  return BOOM_OK;
}

boom_status fetch_f32(boom_weights *w, const char *name, const float **data,
                      uint64_t *bytes, boom_error **err_out) {
  const void *ptr = nullptr;
  const boom_status st = boom_weights_data_f32(w, name, &ptr, bytes, err_out);
  if (st != BOOM_OK) return st;
  *data = static_cast<const float *>(ptr);
  return BOOM_OK;
}

// Expand a .def, compile the inference device graph, capture on, bind weights.
boom_status compile_exec(const unsigned char *def, size_t def_len,
                         const char *map, size_t map_len,
                         const std::string &overrides, boom_weights *weights,
                         std::unique_ptr<ExecHandle> *out,
                         boom_error **err_out) {
  boom_document *doc = nullptr;
  boom_status st = boom_model_def_expand(
      reinterpret_cast<const char *>(def), def_len, map, map_len,
      overrides.c_str(), &doc, err_out);
  if (st != BOOM_OK) return st;
  boom_executable *exe = nullptr;
  st = boom_compile_device_ex(doc, /*inference=*/1, &exe, err_out);
  boom_document_free(doc);
  if (st != BOOM_OK) return st;
  std::unique_ptr<ExecHandle> h(new ExecHandle());
  h->exe = exe;
  st = boom_executable_set_capture(exe, 1, err_out);
  if (st != BOOM_OK) return st;
  st = boom_executable_bind_weights(exe, weights, err_out);
  if (st != BOOM_OK) return st;
  *out = std::move(h);
  return BOOM_OK;
}

std::string override_list(
    const std::vector<std::pair<std::string, int64_t>> &p) {
  std::string s = "(";
  for (const auto &[name, value] : p) {
    if (s.size() > 1) s += " ";
    s += "(" + name + " " + std::to_string(value) + ")";
  }
  s += ")";
  return s;
}

std::vector<float> read_f32_asset(const unsigned char *data, size_t bytes) {
  std::vector<float> v(bytes / sizeof(float));
  if (bytes) std::memcpy(v.data(), data, bytes);
  return v;
}

std::vector<int32_t> read_i32_asset(const unsigned char *data, size_t bytes) {
  std::vector<int32_t> v(bytes / sizeof(int32_t));
  if (bytes) std::memcpy(v.data(), data, bytes);
  return v;
}

std::string trim_ascii(const std::string &s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

fs::path pick_prompt_file(const fs::path &dir,
                          std::initializer_list<const char *> names) {
  std::error_code ec;
  for (const char *name : names) {
    const fs::path p = dir / name;
    if (fs::is_regular_file(p, ec)) return p;
  }
  return {};
}

// Load a speaker reference directory. Accepts the builtin voice file names
// and the shorter velum prompt directory names (prompt_tokens.i32,
// prompt_feat.f32). prompt_text is optional (instruct replaces it); the
// remaining assets are required and dimension-checked.
boom_status load_prompt_dir(const fs::path &dir,
                            const sonicboom::vocab::Vocab &vocab,
                            TtsVoice *out, bool *has_prompt_text,
                            boom_error **err_out) {
  std::error_code ec;
  *has_prompt_text = false;
  if (!fs::is_directory(dir, ec))
    return fail_binding(err_out,
                        "prompt_dir " + dir.string() + " is not a directory");

  const fs::path tok_path =
      pick_prompt_file(dir, {"prompt_speech_tokens.i32", "prompt_tokens.i32"});
  if (tok_path.empty())
    return fail_binding(err_out,
                        "prompt_dir " + dir.string() +
                            " is missing prompt_speech_tokens.i32 (or "
                            "prompt_tokens.i32)");
  bool ok = false;
  std::string bytes = read_text_file(tok_path, &ok);
  if (!ok)
    return fail_binding(err_out, "cannot read " + tok_path.string());
  if (bytes.empty() || bytes.size() % sizeof(int32_t) != 0)
    return fail_binding(err_out,
                        tok_path.string() + " is " + std::to_string(bytes.size()) +
                            " bytes, expected a non-empty multiple of 4 "
                            "(int32 prompt speech tokens)");
  out->prompt_speech_tokens.resize(bytes.size() / sizeof(int32_t));
  std::memcpy(out->prompt_speech_tokens.data(), bytes.data(), bytes.size());
  for (size_t i = 0; i < out->prompt_speech_tokens.size(); ++i) {
    const int32_t t = out->prompt_speech_tokens[i];
    if (t < 0 || t >= kSpeechTokenSize)
      return fail_binding(err_out,
                          tok_path.string() + " token " + std::to_string(i) +
                              " = " + std::to_string(t) +
                              " is outside the speech vocabulary [0, " +
                              std::to_string(kSpeechTokenSize) + ")");
  }

  const fs::path feat_path =
      pick_prompt_file(dir, {"prompt_speech_feat.f32", "prompt_feat.f32"});
  if (feat_path.empty())
    return fail_binding(err_out,
                        "prompt_dir " + dir.string() +
                            " is missing prompt_speech_feat.f32 (or "
                            "prompt_feat.f32)");
  bytes = read_text_file(feat_path, &ok);
  if (!ok)
    return fail_binding(err_out, "cannot read " + feat_path.string());
  const size_t expect_feat =
      static_cast<size_t>(kPromptFrames * kChannels) * sizeof(float);
  if (bytes.size() != expect_feat)
    return fail_binding(
        err_out, feat_path.string() + " is " + std::to_string(bytes.size()) +
                     " bytes, expected " + std::to_string(expect_feat) +
                     " (" + std::to_string(kPromptFrames) + " x " +
                     std::to_string(kChannels) + " float32 prompt mel)");
  out->prompt_speech_feat.resize(
      static_cast<size_t>(kPromptFrames * kChannels));
  std::memcpy(out->prompt_speech_feat.data(), bytes.data(), bytes.size());

  const fs::path spk_path = dir / "spk_embedding.f32";
  if (!fs::is_regular_file(spk_path, ec))
    return fail_binding(err_out,
                        "prompt_dir " + dir.string() +
                            " is missing spk_embedding.f32");
  bytes = read_text_file(spk_path, &ok);
  if (!ok)
    return fail_binding(err_out, "cannot read " + spk_path.string());
  const size_t expect_spk =
      static_cast<size_t>(kSpkDim) * sizeof(float);
  if (bytes.size() != expect_spk)
    return fail_binding(err_out,
                        spk_path.string() + " is " +
                            std::to_string(bytes.size()) + " bytes, expected " +
                            std::to_string(expect_spk) + " (" +
                            std::to_string(kSpkDim) + " float32)");
  out->spk_embedding.resize(static_cast<size_t>(kSpkDim));
  std::memcpy(out->spk_embedding.data(), bytes.data(), bytes.size());

  const fs::path text_i32 = dir / "prompt_text.i32";
  const fs::path text_txt = dir / "prompt_text.txt";
  if (fs::is_regular_file(text_i32, ec)) {
    bytes = read_text_file(text_i32, &ok);
    if (!ok)
      return fail_binding(err_out, "cannot read " + text_i32.string());
    if (bytes.empty() || bytes.size() % sizeof(int32_t) != 0)
      return fail_binding(err_out,
                          text_i32.string() + " is " +
                              std::to_string(bytes.size()) +
                              " bytes, expected a non-empty multiple of 4 "
                              "(int32 token ids)");
    out->prompt_text.resize(bytes.size() / sizeof(int32_t));
    std::memcpy(out->prompt_text.data(), bytes.data(), bytes.size());
    *has_prompt_text = true;
  } else if (fs::is_regular_file(text_txt, ec)) {
    bytes = read_text_file(text_txt, &ok);
    if (!ok)
      return fail_binding(err_out, "cannot read " + text_txt.string());
    const std::string text = trim_ascii(bytes);
    if (text.empty())
      return fail_binding(err_out,
                          text_txt.string() + " is empty");
    out->prompt_text = sonicboom::vocab::tokenize(
        vocab, text, /*parse_special=*/true, /*add_special=*/false);
    if (out->prompt_text.empty())
      return fail_binding(err_out,
                          text_txt.string() + " produced no tokens");
    *has_prompt_text = true;
  }
  return BOOM_OK;
}

// Write a 24 kHz mono 16-bit PCM WAV (same header/rounding as the HiFT test).
bool write_wav(const std::string &path, const std::vector<float> &x,
                int sample_rate) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  const uint32_t data_bytes = static_cast<uint32_t>(x.size() * 2);
  const uint32_t rate = static_cast<uint32_t>(sample_rate);
  const uint32_t byte_rate = rate * 2;
  auto u32 = [&](uint32_t v) {
    const char b[4] = {char(v & 0xff), char((v >> 8) & 0xff),
                       char((v >> 16) & 0xff), char((v >> 24) & 0xff)};
    f.write(b, 4);
  };
  auto u16 = [&](uint16_t v) {
    const char b[2] = {char(v & 0xff), char((v >> 8) & 0xff)};
    f.write(b, 2);
  };
  f.write("RIFF", 4);
  u32(36 + data_bytes);
  f.write("WAVEfmt ", 8);
  u32(16);
  u16(1);
  u16(1);
  u32(rate);
  u32(byte_rate);
  u16(2);
  u16(16);
  f.write("data", 4);
  u32(data_bytes);
  for (const float v : x) {
    const float c = std::max(-1.0f, std::min(1.0f, v));
    u16(static_cast<uint16_t>(
        static_cast<int16_t>(std::lrintf(c * 32767.0f))));
  }
  return static_cast<bool>(f);
}

// Run one executable over its inputs and check the written byte count.
boom_status run_multi(boom_executable *exe, const void *const *ins,
                      const size_t *in_bytes, size_t n_in, void *const *outs,
                      const size_t *out_caps, size_t n_out,
                      size_t expect_bytes, boom_error **err_out) {
  size_t written = 0;
  const boom_status st = boom_run_multi(exe, ins, in_bytes, n_in, outs,
                                        out_caps, n_out, &written, err_out);
  if (st != BOOM_OK) return st;
  if (written != expect_bytes)
    return fail_runtime(err_out, "run wrote " + std::to_string(written) +
                                     " of " + std::to_string(expect_bytes) +
                                     " bytes");
  return BOOM_OK;
}

// Cached graph lookups (caller holds model->mu).
boom_status get_lm_exec(boom_tts_model *m, int64_t T, ExecHandle **out,
                        boom_error **err_out) {
  auto &slot = m->lm_execs[T];
  if (!slot) {
    std::unique_ptr<ExecHandle> h;
    const boom_status st = compile_exec(
        sonicboom::tts::embedded::kLmDef, sonicboom::tts::embedded::kLmDefSize,
        nullptr, 0, override_list({{"T", T}}), m->llm_w->w, &h, err_out);
    if (st != BOOM_OK) return st;
    slot = std::move(h);
  }
  *out = slot.get();
  return BOOM_OK;
}

boom_status get_flow_exec(boom_tts_model *m, int64_t Bkt, int64_t NT,
                          ExecHandle **out, boom_error **err_out) {
  auto &slot = m->flow_execs[{Bkt, NT}];
  if (!slot) {
    std::unique_ptr<ExecHandle> h;
    const boom_status st = compile_exec(
        sonicboom::tts::embedded::kFlowDef,
        sonicboom::tts::embedded::kFlowDefSize,
        reinterpret_cast<const char *>(sonicboom::tts::embedded::kFlowMap),
        sonicboom::tts::embedded::kFlowMapSize,
        override_list({{"T", Bkt},
                       {"NT", NT},
                       {"TP", Bkt - 2 * NT},
                       {"TCP", Bkt - kPromptFrames}}),
        m->flow_w->w, &h, err_out);
    if (st != BOOM_OK) return st;
    slot = std::move(h);
  }
  *out = slot.get();
  return BOOM_OK;
}

boom_status get_hift_exec(boom_tts_model *m, int64_t T, int64_t L,
                          ExecHandle **out, boom_error **err_out) {
  auto &slot = m->hift_execs[T];
  if (!slot) {
    std::unique_ptr<ExecHandle> h;
    const boom_status st = compile_exec(
        sonicboom::tts::embedded::kHiftDef,
        sonicboom::tts::embedded::kHiftDefSize, nullptr, 0,
        override_list({{"T", T}, {"L", L}}), m->hift_w->w, &h, err_out);
    if (st != BOOM_OK) return st;
    slot = std::move(h);
  }
  *out = slot.get();
  return BOOM_OK;
}

// ---------------------------------------------------------------------------
// The synthesis stages.
// ---------------------------------------------------------------------------

// Stage 1: LM speech-token generation. Returns the silent-filtered flow
// tokens. The loop bound is the official max_len = 20 * text tokens.
// omit_prompt_speech selects the reference instruct2 LM layout: prompt text
// is the instruct tokens and the prompt speech-token embeddings are omitted.
boom_status run_lm(boom_tts_model *m, const TtsVoice &voice,
                   bool omit_prompt_speech,
                   const std::vector<int32_t> &text_tokens, Prng &rng,
                   std::vector<int32_t> *flow_tokens_out,
                   boom_error **err_out) {
  const std::vector<int32_t> no_speech;
  const std::vector<int32_t> &prompt_speech =
      omit_prompt_speech ? no_speech : voice.prompt_speech_tokens;
  const std::vector<int32_t> &prompt_text = voice.prompt_text;
  const int64_t prompt_len = static_cast<int64_t>(prompt_text.size());
  const int64_t text_len = static_cast<int64_t>(text_tokens.size());
  const int64_t min_len = 2 * text_len;
  const int64_t max_len = 20 * text_len;
  const int64_t speech_len = static_cast<int64_t>(prompt_speech.size());
  const int64_t L0 = 1 + prompt_len + text_len + 1 + speech_len;

  auto embed_row = [&](int32_t id) -> const float * {
    return m->embed_tokens + static_cast<size_t>(id) * kHidden;
  };
  for (int32_t id : prompt_text)
    if (id < 0 || id >= m->embed_rows)
      return fail_binding(err_out, "prompt token " + std::to_string(id) +
                                       " is outside the embedding table");
  for (int32_t id : text_tokens)
    if (id < 0 || id >= m->embed_rows)
      return fail_binding(err_out, "text token " + std::to_string(id) +
                                       " is outside the embedding table");
  for (int32_t id : prompt_speech)
    if (id < 0 || id >= kSpeechTokenSize)
      return fail_binding(err_out, "prompt speech token " +
                                       std::to_string(id) +
                                       " is outside the speech vocabulary");

  const int64_t bucket = round_up(std::max<int64_t>(L0 + max_len, 64), 64);

  std::vector<float> hidden(static_cast<size_t>(bucket) * kHidden, 0.0f);
  std::memcpy(hidden.data(), m->speech_emb + kSos * kHidden,
              kHidden * sizeof(float));
  for (int64_t i = 0; i < prompt_len; ++i)
    std::memcpy(hidden.data() + (1 + i) * kHidden,
                embed_row(prompt_text[static_cast<size_t>(i)]),
                kHidden * sizeof(float));
  for (int64_t i = 0; i < text_len; ++i)
    std::memcpy(hidden.data() + (1 + prompt_len + i) * kHidden,
                embed_row(text_tokens[static_cast<size_t>(i)]),
                kHidden * sizeof(float));
  std::memcpy(hidden.data() + (1 + prompt_len + text_len) * kHidden,
              m->speech_emb + kTaskId * kHidden, kHidden * sizeof(float));
  // Zero-shot voice prompting: the prompt wav's speech tokens follow task_id
  // in the LM input (CosyVoice3LM.inference, prompt_speech_token_len != 0).
  for (int64_t i = 0; i < speech_len; ++i)
    std::memcpy(hidden.data() + (1 + prompt_len + text_len + 1 + i) * kHidden,
                m->speech_emb +
                    static_cast<size_t>(
                        prompt_speech[static_cast<size_t>(i)]) *
                        kHidden,
                kHidden * sizeof(float));

  ExecHandle *lm = nullptr;
  boom_status st = get_lm_exec(m, bucket, &lm, err_out);
  if (st != BOOM_OK) return st;

  std::vector<float> mask(static_cast<size_t>(bucket) * bucket);
  std::vector<float> pos_cos(static_cast<size_t>(bucket) * kRopeDim);
  std::vector<float> pos_sin(static_cast<size_t>(bucket) * kRopeDim);
  std::vector<float> select(static_cast<size_t>(bucket));
  std::vector<float> logits(static_cast<size_t>(kVocab));
  for (int64_t p = 0; p < bucket; ++p) {
    for (int64_t i = 0; i < kRopeDim / 2; ++i) {
      const double inv =
          1.0 / std::pow(kRopeTheta, static_cast<double>(2 * i) /
                                       static_cast<double>(kRopeDim));
      const double f = static_cast<double>(p) * inv;
      const float c = static_cast<float>(std::cos(f));
      const float s = static_cast<float>(std::sin(f));
      pos_cos[static_cast<size_t>(p * kRopeDim + i)] = c;
      pos_cos[static_cast<size_t>(p * kRopeDim + 32 + i)] = c;
      pos_sin[static_cast<size_t>(p * kRopeDim + i)] = s;
      pos_sin[static_cast<size_t>(p * kRopeDim + 32 + i)] = s;
    }
  }

  const size_t in_bytes[5] = {
      hidden.size() * sizeof(float), mask.size() * sizeof(float),
      pos_cos.size() * sizeof(float), pos_sin.size() * sizeof(float),
      select.size() * sizeof(float)};
  const size_t out_cap[1] = {logits.size() * sizeof(float)};
  const size_t out_bytes = logits.size() * sizeof(float);

  std::vector<int32_t> decoded;
  decoded.reserve(static_cast<size_t>(max_len));
  int64_t L = L0;
  for (int64_t i = 0; i < max_len; ++i) {
    const int64_t T = bucket;
    for (int64_t r = 0; r < T; ++r)
      for (int64_t c = 0; c < T; ++c)
        mask[static_cast<size_t>(r * T + c)] =
            (c <= r && c < L) ? 0.0f : kPadMask;
    std::fill(select.begin(), select.end(), 0.0f);
    select[static_cast<size_t>(L - 1)] = 1.0f;

    const void *ins[5] = {hidden.data(), mask.data(), pos_cos.data(),
                          pos_sin.data(), select.data()};
    void *outs[1] = {logits.data()};
    st = run_multi(lm->exe, ins, in_bytes, 5, outs, out_cap, 1, out_bytes,
                   err_out);
    if (st != BOOM_OK) return st;

    const bool ignore_eos = i < min_len;
    const int32_t chosen = sample_ras(logits.data(), ignore_eos, decoded, rng);
    if (chosen >= kSos && chosen <= kStopEnd) break;
    decoded.push_back(chosen);
    if (L >= bucket) return fail_runtime(err_out, "LM sequence outgrew its bucket");
    std::memcpy(hidden.data() + static_cast<size_t>(L) * kHidden,
                m->speech_emb + static_cast<size_t>(chosen) * kHidden,
                kHidden * sizeof(float));
    ++L;
  }

  // Official silent filter: drop silent tokens repeated more than 5 times.
  flow_tokens_out->clear();
  size_t run = 0;
  for (int32_t t : decoded) {
    if (is_silent_token(t)) {
      ++run;
      if (run > 5) continue;
    } else {
      run = 0;
    }
    flow_tokens_out->push_back(t);
  }
  if (flow_tokens_out->empty())
    return fail_runtime(err_out, "LM produced no speech tokens");
  return BOOM_OK;
}

// Stage 2: Flow DiT, the 10-step Euler solver with CFG. Returns the final mel
// [80, T_mel] channel-major, T_mel = 2 * generated token count.
boom_status run_flow(boom_tts_model *m, const TtsVoice &voice,
                     const std::vector<int32_t> &flow_tokens, Prng &rng,
                     std::vector<float> *mel_out, boom_error **err_out) {
  const int64_t n_gen = static_cast<int64_t>(flow_tokens.size());
  const int64_t prompt_tokens =
      static_cast<int64_t>(voice.prompt_speech_tokens.size());
  const int64_t NT = prompt_tokens + n_gen;
  const int64_t T_true = 2 * NT;
  const int64_t T_mel = T_true - kPromptFrames;  // == 2 * n_gen
  const int64_t Bkt = round_up(std::max<int64_t>(384, T_true), 64);

  ExecHandle *flow = nullptr;
  const boom_status st = get_flow_exec(m, Bkt, NT, &flow, err_out);
  if (st != BOOM_OK) return st;

  // tokens [B, NT]: both rows carry the prompt tokens then generated tokens.
  std::vector<int32_t> tokens(static_cast<size_t>(kBatch * NT));
  for (int64_t r = 0; r < kBatch; ++r) {
    int32_t *row = tokens.data() + r * NT;
    std::memcpy(row, voice.prompt_speech_tokens.data(),
                static_cast<size_t>(prompt_tokens) * sizeof(int32_t));
    std::memcpy(row + prompt_tokens, flow_tokens.data(),
                static_cast<size_t>(n_gen) * sizeof(int32_t));
  }

  // Starting noise: Gaussian [80, T_true] channel-major.
  std::vector<float> state(static_cast<size_t>(kChannels * T_true));
  for (float &v : state) v = rng.gaussian();

  std::vector<float> x(static_cast<size_t>(kBatch * Bkt * kChannels));
  std::vector<float> t(static_cast<size_t>(kBatch));
  std::vector<float> prompt_feat(
      static_cast<size_t>(kBatch * kPromptFrames * kChannels));
  for (int64_t r = 0; r < kBatch; ++r)
    std::memcpy(prompt_feat.data() + r * kPromptFrames * kChannels,
                voice.prompt_speech_feat.data(),
                voice.prompt_speech_feat.size() * sizeof(float));
  std::vector<float> spk(static_cast<size_t>(kBatch * kSpkDim));
  for (int64_t r = 0; r < kBatch; ++r)
    std::memcpy(spk.data() + r * kSpkDim, voice.spk_embedding.data(),
                static_cast<size_t>(kSpkDim) * sizeof(float));
  std::vector<float> cfg = {1.0f, 0.0f};
  std::vector<float> mask(static_cast<size_t>(Bkt), 0.0f);
  for (int64_t f = T_true; f < Bkt; ++f)
    mask[static_cast<size_t>(f)] = kPadMask;
  std::vector<float> pos(static_cast<size_t>(Bkt));
  for (int64_t i = 0; i < Bkt; ++i)
    pos[static_cast<size_t>(i)] = static_cast<float>(i);
  std::vector<float> velocity(
      static_cast<size_t>(kBatch * kChannels * Bkt), 0.0f);

  const size_t in_bytes[8] = {
      tokens.size() * sizeof(int32_t),
      x.size() * sizeof(float),
      t.size() * sizeof(float),
      prompt_feat.size() * sizeof(float),
      spk.size() * sizeof(float),
      cfg.size() * sizeof(float),
      mask.size() * sizeof(float),
      pos.size() * sizeof(float)};
  const size_t out_cap[1] = {velocity.size() * sizeof(float)};
  const size_t out_bytes = velocity.size() * sizeof(float);

  auto set_x = [&]() {
    for (int64_t r = 0; r < kBatch; ++r) {
      float *row = x.data() + r * Bkt * kChannels;
      std::fill(row, row + Bkt * kChannels, 0.0f);
      for (int64_t ch = 0; ch < kChannels; ++ch)
        for (int64_t f = 0; f < T_true; ++f)
          row[f * kChannels + ch] = state[static_cast<size_t>(ch * T_true + f)];
    }
  };

  float ts[kSteps + 1];
  for (int i = 0; i <= kSteps; ++i) {
    const float lin = static_cast<float>(i) / static_cast<float>(kSteps);
    ts[i] = 1.0f - std::cos(lin * 0.5f * 3.14159265358979323846f);
  }
  float tcur = ts[0];
  float dt = ts[1] - ts[0];
  const float cond = 1.0f + kCfgRate;
  for (int step = 1; step <= kSteps; ++step) {
    set_x();
    t[0] = t[1] = tcur;
    const void *ins[8] = {tokens.data(), x.data(),    t.data(),
                          prompt_feat.data(), spk.data(), cfg.data(),
                          mask.data(),   pos.data()};
    void *outs[1] = {velocity.data()};
    const boom_status rst = run_multi(flow->exe, ins, in_bytes, 8, outs,
                                      out_cap, 1, out_bytes, err_out);
    if (rst != BOOM_OK) return rst;
    for (int64_t ch = 0; ch < kChannels; ++ch) {
      const float *v_cond = velocity.data() + ch * Bkt;
      const float *v_uncond = velocity.data() + (kChannels + ch) * Bkt;
      float *xs = state.data() + ch * T_true;
      for (int64_t f = 0; f < T_true; ++f) {
        const float dphi = cond * v_cond[f] - kCfgRate * v_uncond[f];
        xs[f] += dt * dphi;
      }
    }
    tcur += dt;
    if (step < kSteps) dt = ts[step + 1] - tcur;
  }

  mel_out->assign(static_cast<size_t>(kChannels * T_mel), 0.0f);
  for (int64_t ch = 0; ch < kChannels; ++ch)
    for (int64_t i = 0; i < T_mel; ++i)
      (*mel_out)[static_cast<size_t>(ch * T_mel + i)] =
          state[static_cast<size_t>(ch * T_true + kPromptFrames + i)];
  return BOOM_OK;
}

// Stage 3: HiFT vocoder over the mel and the SineGen2 excitation noise.
boom_status run_hift(boom_tts_model *m, const std::vector<float> &mel,
                     Prng &rng, std::vector<float> *wav_out,
                     boom_error **err_out) {
  const int64_t T = static_cast<int64_t>(mel.size() / kChannels);
  const int64_t L = kHop * T;

  ExecHandle *hift = nullptr;
  const boom_status st = get_hift_exec(m, T, L, &hift, err_out);
  if (st != BOOM_OK) return st;

  std::vector<float> noise(static_cast<size_t>(L * kHarmonics));
  for (float &v : noise) v = rng.uniform_f32();
  wav_out->assign(static_cast<size_t>(L), 0.0f);

  const void *ins[2] = {mel.data(), noise.data()};
  const size_t in_bytes[2] = {mel.size() * sizeof(float),
                              noise.size() * sizeof(float)};
  void *outs[1] = {wav_out->data()};
  const size_t out_cap[1] = {wav_out->size() * sizeof(float)};
  return run_multi(hift->exe, ins, in_bytes, 2, outs, out_cap, 1, out_cap[0],
                   err_out);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C ABI.
// ---------------------------------------------------------------------------

boom_status boom_tts_model_load(const char *model_dir,
                                boom_tts_model **model_out,
                                boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model_dir || !model_out) return fail_arg(err_out);
        *model_out = nullptr;

        const fs::path dir(model_dir);
        std::error_code ec;
        if (!fs::is_directory(dir, ec))
          return fail_binding(err_out,
                              std::string(model_dir) + " is not a directory");

        // Native neural TTS families: Qwen3-TTS and Ming-3.0-TTS.
        bool want_qwen3 = false;
        bool want_ming = false;
#if BOOM_BUILD_CUDA_ENABLED
        want_qwen3 =
            want_qwen3 || sonicboom::model::is_qwen3_tts_model_dir(model_dir);
        want_ming =
            want_ming || sonicboom::model::is_ming_tts_model_dir(model_dir);
#endif
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
        want_qwen3 = want_qwen3 ||
                     sonicboom::vulkan::vk_is_qwen3_tts_model_dir(model_dir);
        want_ming = want_ming ||
                    sonicboom::vulkan::vk_is_ming_tts_model_dir(model_dir);
#endif
        if (want_qwen3 || want_ming) {
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
          // Resolve SONICBOOM_BACKEND with the same rules as the LLM session:
          // auto -> CUDA -> Vulkan -> CPU, forced values fail loudly.
          sonicboom::vulkan::BackendChoice choice =
              sonicboom::vulkan::BackendChoice::Cpu;
          std::string berr;
          if (!sonicboom::vulkan::selected_backend(&choice, &berr))
            return fail_binding(err_out, berr);
          if (choice == sonicboom::vulkan::BackendChoice::Cpu)
            return fail_binding(
                err_out,
                std::string(want_qwen3 ? "Qwen3-TTS" : "Ming-3.0-TTS") +
                    " has no CPU execution path; select the CUDA or Vulkan "
                    "backend with SONICBOOM_BACKEND=auto|cuda|vulkan");
#if BOOM_BUILD_CUDA_ENABLED
          if (choice == sonicboom::vulkan::BackendChoice::Cuda) {
            auto model = std::make_unique<boom_tts_model>();
            model->dir = dir;
            model->native_backend = 1;
            if (want_qwen3) {
              model->is_qwen3 = true;
              std::string qerr;
              model->qwen3 =
                  sonicboom::model::Qwen3Tts::load(model_dir, &qerr);
              if (!model->qwen3)
                return fail_binding(err_out,
                                    "cannot load Qwen3-TTS model " +
                                        std::string(model_dir) +
                                        (qerr.empty() ? "" : ": " + qerr));
            } else {
              model->is_ming = true;
              std::string merr;
              model->ming = sonicboom::model::MingTts::load(model_dir, &merr);
              if (!model->ming)
                return fail_binding(err_out,
                                    "cannot load Ming-3.0-TTS model " +
                                        std::string(model_dir) +
                                        (merr.empty() ? "" : ": " + merr));
            }
            {
              std::lock_guard<std::mutex> lk(g_tts_models_mu);
              g_tts_models.insert(model.get());
            }
            *model_out = model.release();
            return BOOM_OK;
          }
#else
          if (choice == sonicboom::vulkan::BackendChoice::Cuda)
            return fail_binding(err_out,
                                "SONICBOOM_BACKEND selected CUDA, but "
                                "SonicBoom was built without CUDA");
#endif
          auto model = std::make_unique<boom_tts_model>();
          model->dir = dir;
          model->native_backend = 2;
          if (want_qwen3) {
            model->is_qwen3 = true;
            std::string qerr;
            model->vk_qwen3 =
                sonicboom::vulkan::VkQwen3Tts::load(model_dir, &qerr);
            if (!model->vk_qwen3)
              return fail_binding(err_out,
                                  "cannot load Qwen3-TTS model " +
                                      std::string(model_dir) +
                                      (qerr.empty() ? "" : ": " + qerr));
          } else {
            model->is_ming = true;
            std::string merr;
            model->vk_ming =
                sonicboom::vulkan::VkMingTts::load(model_dir, &merr);
            if (!model->vk_ming)
              return fail_binding(err_out,
                                  "cannot load Ming-3.0-TTS model " +
                                      std::string(model_dir) +
                                      (merr.empty() ? "" : ": " + merr));
          }
          {
            std::lock_guard<std::mutex> lk(g_tts_models_mu);
            g_tts_models.insert(model.get());
          }
          *model_out = model.release();
          return BOOM_OK;
#elif BOOM_BUILD_CUDA_ENABLED
          auto model = std::make_unique<boom_tts_model>();
          model->dir = dir;
          model->native_backend = 1;
          if (want_qwen3) {
            model->is_qwen3 = true;
            std::string qerr;
            model->qwen3 = sonicboom::model::Qwen3Tts::load(model_dir, &qerr);
            if (!model->qwen3)
              return fail_binding(err_out,
                                  "cannot load Qwen3-TTS model " +
                                      std::string(model_dir) +
                                      (qerr.empty() ? "" : ": " + qerr));
          } else {
            model->is_ming = true;
            std::string merr;
            model->ming = sonicboom::model::MingTts::load(model_dir, &merr);
            if (!model->ming)
              return fail_binding(err_out,
                                  "cannot load Ming-3.0-TTS model " +
                                      std::string(model_dir) +
                                      (merr.empty() ? "" : ": " + merr));
          }
          {
            std::lock_guard<std::mutex> lk(g_tts_models_mu);
            g_tts_models.insert(model.get());
          }
          *model_out = model.release();
          return BOOM_OK;
#endif
        }
        if (!BOOM_BUILD_CUDA_ENABLED) return fail_unsupported(err_out);
        std::string why;
        if (!check_tts_configuration(dir, &why))
          return fail_binding(err_out,
                              std::string(model_dir) +
                                  " is not a text-to-speech model directory: " +
                                  why);

        const fs::path llm_path = dir / "llm.safetensors";
        const fs::path flow_path = dir / "flow.safetensors";
        const fs::path hift_path = dir / "hift.safetensors";
        const fs::path tok_dir = dir / "CosyVoice-BlankEN";
        if (!fs::is_regular_file(flow_path, ec))
          return fail_binding(err_out, "missing " + flow_path.string());
        if (!fs::is_regular_file(hift_path, ec))
          return fail_binding(err_out, "missing " + hift_path.string());
        if (!fs::is_regular_file(llm_path, ec))
          return fail_binding(err_out,
                              "missing " + llm_path.string() +
                                  "; convert llm.pt with "
                                  "models_def/cosyvoice3/convert_llm_pt.py");
        for (const char *name :
             {"vocab.json", "merges.txt", "tokenizer_config.json"}) {
          if (!fs::is_regular_file(tok_dir / name, ec))
            return fail_binding(err_out,
                                "missing " + (tok_dir / name).string());
        }

        auto model = std::make_unique<boom_tts_model>();
        model->dir = dir;

        // Tokenizer.
        std::string specials_text(
            reinterpret_cast<const char *>(
                sonicboom::tts::embedded::kTokenizerSpecials),
            sonicboom::tts::embedded::kTokenizerSpecialsSize);
        std::vector<std::string> specials;
        size_t pos = 0;
        while (pos < specials_text.size()) {
          size_t nl = specials_text.find('\n', pos);
          if (nl == std::string::npos) nl = specials_text.size();
          std::string line = specials_text.substr(pos, nl - pos);
          if (!line.empty() && line.back() == '\r') line.pop_back();
          if (!line.empty()) specials.push_back(line);
          pos = nl + 1;
        }
        auto vocab = sonicboom::vocab::load_gpt2_vocab_files(
            tok_dir / "vocab.json", tok_dir / "merges.txt",
            tok_dir / "tokenizer_config.json", specials);
        if (!vocab)
          return fail_binding(err_out, "tokenizer: " + vocab.error());
        model->vocab = std::move(*vocab);

        // Weight stores.
        boom_status st = open_store(flow_path, &model->flow_w, err_out);
        if (st != BOOM_OK) return st;
        st = open_store(hift_path, &model->hift_w, err_out);
        if (st != BOOM_OK) return st;
        st = open_store(
            llm_path, &model->llm_w, err_out,
            "convert llm.pt with models_def/cosyvoice3/convert_llm_pt.py");
        if (st != BOOM_OK) return st;

        // Borrowed host tables: text embeddings (for the prompt) and speech
        // embeddings (sos/task-id and decode feedback).
        uint64_t embed_bytes = 0;
        st = fetch_f32(model->llm_w->w, "llm.model.model.embed_tokens.weight",
                       &model->embed_tokens, &embed_bytes, err_out);
        if (st != BOOM_OK) return st;
        uint64_t speech_bytes = 0;
        st = fetch_f32(model->llm_w->w, "speech_embedding.weight",
                       &model->speech_emb, &speech_bytes, err_out);
        if (st != BOOM_OK) return st;
        const uint64_t expect_speech =
            static_cast<uint64_t>(kVocab * kHidden) * sizeof(float);
        if (speech_bytes != expect_speech)
          return fail_binding(
              err_out, "speech_embedding.weight is " +
                           std::to_string(speech_bytes) + " bytes, expected " +
                           std::to_string(expect_speech));
        const uint64_t row_bytes =
            static_cast<uint64_t>(kHidden) * sizeof(float);
        if (embed_bytes % row_bytes != 0)
          return fail_binding(
              err_out, "llm.model.model.embed_tokens.weight is not a multiple "
                       "of " + std::to_string(row_bytes) + " bytes");
        model->embed_rows = static_cast<int64_t>(embed_bytes / row_bytes);
        if (model->embed_rows <
            static_cast<int64_t>(model->vocab.tokens.size()))
          return fail_binding(
              err_out, "embedding table has " +
                           std::to_string(model->embed_rows) +
                           " rows, fewer than the vocabulary's " +
                           std::to_string(model->vocab.tokens.size()) +
                           " tokens");

        // Builtin voice (compiled in from models_def/cosyvoice3/voice/).
        namespace emb = sonicboom::tts::embedded;
        if (emb::kVoicePromptTextSize != 22 * sizeof(int32_t) ||
            emb::kVoicePromptSpeechTokensSize != 87 * sizeof(int32_t) ||
            emb::kVoicePromptSpeechFeatSize !=
                static_cast<size_t>(kPromptFrames * kChannels) *
                    sizeof(float) ||
            emb::kVoiceSpkEmbeddingSize !=
                static_cast<size_t>(kSpkDim) * sizeof(float))
          return fail_binding(err_out,
                              "builtin voice assets in the library are "
                              "inconsistent");
        model->voice.prompt_text =
            read_i32_asset(emb::kVoicePromptText, emb::kVoicePromptTextSize);
        model->voice.prompt_speech_tokens = read_i32_asset(
            emb::kVoicePromptSpeechTokens, emb::kVoicePromptSpeechTokensSize);
        model->voice.prompt_speech_feat =
            read_f32_asset(emb::kVoicePromptSpeechFeat,
                           emb::kVoicePromptSpeechFeatSize);
        model->voice.spk_embedding = read_f32_asset(emb::kVoiceSpkEmbedding,
                                                    emb::kVoiceSpkEmbeddingSize);

        {
          std::lock_guard<std::mutex> lk(g_tts_models_mu);
          g_tts_models.insert(model.get());
        }
        *model_out = model.release();
        return BOOM_OK;
      },
      err_out);
}

void boom_tts_model_free(boom_tts_model *model) {
  if (!model) return;
  {
    std::unique_lock<std::mutex> lk(g_tts_models_mu);
    auto it = g_tts_models.find(model);
    if (it == g_tts_models.end()) return;
    g_tts_models.erase(it);
    g_tts_models_cv.wait(lk, [&] { return model->refs == 0; });
  }
  delete model;
}

boom_status boom_tts_synthesize_wav(boom_tts_model *model, const char *text,
                                    int64_t seed, const char *wav_path,
                                    size_t *samples_out,
                                    boom_error **err_out) {
  return boom_tts_synthesize_wav_ex(model, text, seed, wav_path, nullptr,
                                    samples_out, err_out);
}

boom_status boom_tts_synthesize_wav_ex(boom_tts_model *model, const char *text,
                                       int64_t seed, const char *wav_path,
                                       const boom_tts_options *options,
                                       size_t *samples_out,
                                       boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !text || !wav_path) return fail_arg(err_out);
        const char *instruct = nullptr;
        const char *prompt_dir = nullptr;
        const char *speaker = nullptr;
        const char *language = nullptr;
        const char *prompt_wav = nullptr;
        if (options != nullptr) {
          if (options->struct_size < sizeof(size_t))
            return fail_binding(err_out,
                                "boom_tts_options.struct_size is too small");
#define BOOM_TTS_OPT_READ(field)                                       \
  if (options->struct_size >=                                          \
      offsetof(boom_tts_options, field) + sizeof(const char *))        \
    field = options->field;
          BOOM_TTS_OPT_READ(instruct)
          BOOM_TTS_OPT_READ(prompt_dir)
          BOOM_TTS_OPT_READ(speaker)
          BOOM_TTS_OPT_READ(language)
          BOOM_TTS_OPT_READ(prompt_wav)
#undef BOOM_TTS_OPT_READ
        }
        TtsModelRef ref(model);
        if (!ref) return fail_freed(err_out);
        std::lock_guard<std::mutex> lk(model->mu);

        if (text[0] == '\0')
          return fail_runtime(err_out, "text is empty");

        if (model->is_qwen3) {
          if (prompt_wav != nullptr && prompt_wav[0] != '\0')
            return fail_binding(
                err_out,
                "prompt_wav is not supported by Qwen3-TTS; use speaker");
          sonicboom::model::Qwen3TtsOptions qo;
          qo.text = text;
          if (speaker != nullptr && speaker[0] != '\0') qo.speaker = speaker;
          if (language != nullptr && language[0] != '\0')
            qo.language = language;
          if (instruct != nullptr) qo.instruct = instruct;
          qo.seed = static_cast<uint64_t>(seed);
          std::vector<float> wav;
          std::string qerr;
          if (!tts_native_synthesize_qwen3(model, qo, &wav, &qerr))
            return fail_runtime(err_out, "Qwen3-TTS synthesis failed: " + qerr);
          if (!write_wav(wav_path, wav, tts_native_sample_rate(model)))
            return fail_runtime(err_out,
                                "cannot write " + std::string(wav_path));
          if (samples_out) *samples_out = wav.size();
          return BOOM_OK;
        }
        if (model->is_ming) {
          if (speaker != nullptr && speaker[0] != '\0')
            return fail_binding(
                err_out,
                "speaker is not supported by Ming-3.0-TTS; use prompt_wav");
          if (prompt_dir != nullptr && prompt_dir[0] != '\0')
            return fail_binding(
                err_out,
                "prompt_dir is not supported by Ming-3.0-TTS; use prompt_wav");
          sonicboom::model::MingTtsOptions mo;
          mo.text = text;
          if (instruct != nullptr) mo.instruct = instruct;
          if (prompt_wav != nullptr && prompt_wav[0] != '\0')
            mo.prompt_wav = prompt_wav;
          if (language != nullptr && language[0] != '\0')
            mo.language = language;
          mo.seed = static_cast<uint64_t>(seed);
          std::vector<float> wav;
          std::string merr;
          if (!tts_native_synthesize_ming(model, mo, &wav, &merr))
            return fail_runtime(err_out,
                                "Ming-3.0-TTS synthesis failed: " + merr);
          if (!write_wav(wav_path, wav, tts_native_sample_rate(model)))
            return fail_runtime(err_out,
                                "cannot write " + std::string(wav_path));
          if (samples_out) *samples_out = wav.size();
          return BOOM_OK;
        }
        if (!BOOM_BUILD_CUDA_ENABLED) return fail_unsupported(err_out);
        if ((speaker != nullptr && speaker[0] != '\0') ||
            (language != nullptr && language[0] != '\0') ||
            (prompt_wav != nullptr && prompt_wav[0] != '\0'))
          return fail_binding(
              err_out,
              "speaker, language and prompt_wav options are not supported "
              "by CosyVoice3; use instruct/prompt_dir");
        const std::vector<int32_t> text_tokens =
            sonicboom::vocab::tokenize(model->vocab, text,
                                       /*parse_special=*/false,
                                       /*add_special=*/false);
        if (text_tokens.empty())
          return fail_runtime(err_out, "text produced no tokens");

        // CosyVoice3 instruct2 instruction text: strip a caller-supplied
        // prefix/suffix, then rebuild the official wrapped form.
        bool has_instruct = false;
        std::vector<int32_t> instruct_tokens;
        if (instruct != nullptr) {
          static constexpr char kPrefix[] = "You are a helpful assistant.";
          static constexpr char kSuffix[] = "<|endofprompt|>";
          std::string body = trim_ascii(instruct);
          if (!body.empty()) {
            if (body.rfind(kPrefix, 0) == 0)
              body = trim_ascii(body.substr(std::strlen(kPrefix)));
            const size_t suffix_len = std::strlen(kSuffix);
            if (body.size() >= suffix_len &&
                body.compare(body.size() - suffix_len, suffix_len, kSuffix) ==
                    0)
              body = trim_ascii(body.substr(0, body.size() - suffix_len));
            if (body.empty())
              return fail_runtime(
                  err_out,
                  "instruct is empty after removing the CosyVoice3 prefix "
                  "and <|endofprompt|>");
            const std::string wrapped =
                std::string(kPrefix) + " " + body + kSuffix;
            instruct_tokens = sonicboom::vocab::tokenize(
                model->vocab, wrapped, /*parse_special=*/true,
                /*add_special=*/false);
            if (instruct_tokens.empty())
              return fail_runtime(err_out, "instruct produced no tokens");
            has_instruct = true;
          }
        }

        TtsVoice prompt_voice;
        const TtsVoice *voice = &model->voice;
        if (prompt_dir != nullptr && prompt_dir[0] != '\0') {
          bool has_prompt_text = false;
          const boom_status pst =
              load_prompt_dir(fs::path(prompt_dir), model->vocab,
                              &prompt_voice, &has_prompt_text, err_out);
          if (pst != BOOM_OK) return pst;
          if (!has_prompt_text && !has_instruct)
            return fail_binding(
                err_out,
                "prompt_dir " + std::string(prompt_dir) +
                    " has no prompt_text.i32 or prompt_text.txt; add one or "
                    "pass instruct");
          voice = &prompt_voice;
        }
        if (has_instruct) {
          if (voice == &model->voice) {
            prompt_voice = model->voice;
            voice = &prompt_voice;
          }
          prompt_voice.prompt_text = std::move(instruct_tokens);
        }

        Prng rng(static_cast<uint64_t>(seed));

        std::vector<int32_t> flow_tokens;
        boom_status st = run_lm(model, *voice, has_instruct, text_tokens, rng,
                                &flow_tokens, err_out);
        if (st != BOOM_OK) return st;

        std::vector<float> mel;
        st = run_flow(model, *voice, flow_tokens, rng, &mel, err_out);
        if (st != BOOM_OK) return st;

        std::vector<float> wav;
        st = run_hift(model, mel, rng, &wav, err_out);
        if (st != BOOM_OK) return st;

        if (!write_wav(wav_path, wav, kSampleRate))
          return fail_runtime(err_out,
                              "cannot write " + std::string(wav_path));
        if (samples_out) *samples_out = wav.size();
        return BOOM_OK;
      },
      err_out);
}

int boom_tts_model_sample_rate(const boom_tts_model *model) {
  if (!model) return 0;
  return tts_native_sample_rate(model);
}

boom_status boom_tts_synthesize_segments_wav(
    boom_tts_model *model, const char *segments_json, int64_t seed,
    const char *wav_path, const boom_tts_options *options,
    size_t *samples_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !segments_json || !wav_path) return fail_arg(err_out);
#if !BOOM_BUILD_CUDA_ENABLED
        if (!model->is_qwen3 && !model->is_ming) {
          (void)seed;
          (void)options;
          (void)samples_out;
          return fail_unsupported(err_out);
        }
#endif
        const char *instruct = nullptr;
        const char *prompt_dir = nullptr;
        const char *speaker = nullptr;
        const char *language = nullptr;
        const char *prompt_wav = nullptr;
        if (options != nullptr) {
          if (options->struct_size < sizeof(size_t))
            return fail_binding(err_out,
                                "boom_tts_options.struct_size is too small");
#define BOOM_TTS_OPT_READ(field)                                       \
  if (options->struct_size >=                                          \
      offsetof(boom_tts_options, field) + sizeof(const char *))        \
    field = options->field;
          BOOM_TTS_OPT_READ(instruct)
          BOOM_TTS_OPT_READ(prompt_dir)
          BOOM_TTS_OPT_READ(speaker)
          BOOM_TTS_OPT_READ(language)
          BOOM_TTS_OPT_READ(prompt_wav)
#undef BOOM_TTS_OPT_READ
        }
        (void)prompt_dir;
        TtsModelRef ref(model);
        if (!ref) return fail_freed(err_out);
        if (!model->is_qwen3 && !model->is_ming)
          return fail_binding(
              err_out,
              "segments-file synthesis is supported by Qwen3-TTS and "
              "Ming-3.0-TTS models");
        if (model->is_qwen3 && prompt_wav != nullptr &&
            prompt_wav[0] != '\0')
          return fail_binding(
              err_out, "prompt_wav is not supported by Qwen3-TTS; use speaker");
        if (model->is_ming) {
          if (speaker != nullptr && speaker[0] != '\0')
            return fail_binding(
                err_out,
                "speaker is not supported by Ming-3.0-TTS; use prompt_wav");
          if (prompt_dir != nullptr && prompt_dir[0] != '\0')
            return fail_binding(
                err_out,
                "prompt_dir is not supported by Ming-3.0-TTS; use prompt_wav");
        }
        std::string perr;
        auto root = sonicboom::safetensors::detail::parse_json(segments_json,
                                                               &perr);
        if (!root)
          return fail_binding(err_out,
                              "segments JSON is invalid: " + perr);
        using JV = sonicboom::safetensors::detail::JsonValue;
        const JV *arr = nullptr;
        if (root->type == JV::Type::Array) {
          arr = &*root;
        } else if (root->type == JV::Type::Object) {
          const JV *segs = root->find("segments");
          if (segs && segs->type == JV::Type::Array) arr = segs;
        }
        if (!arr)
          return fail_binding(
              err_out,
              "segments JSON must be an array or an object with a "
              "\"segments\" array");
        if (arr->array.empty())
          return fail_runtime(err_out, "segments file contains no segments");
        const std::string base_instruct = instruct ? instruct : "";
        const std::string base_speaker = speaker ? speaker : "";
        const std::string base_language = language ? language : "";
        const std::string base_prompt_wav = prompt_wav ? prompt_wav : "";
        const int rate = tts_native_sample_rate(model);
        std::lock_guard<std::mutex> lk(model->mu);
        std::vector<float> all;
        for (size_t i = 0; i < arr->array.size(); ++i) {
          const JV &seg = arr->array[i];
          std::string text;
          std::string seg_instruct = base_instruct;
          std::string seg_speaker = base_speaker;
          std::string seg_language = base_language;
          std::string seg_prompt_wav = base_prompt_wav;
          uint64_t seg_seed = static_cast<uint64_t>(seed);
          double pause_ms = 0.0;
          if (seg.type == JV::Type::String) {
            text = seg.string;
          } else if (seg.type == JV::Type::Object) {
            const JV *tv = seg.find("text");
            if (!tv || tv->type != JV::Type::String)
              return fail_binding(
                  err_out, "segment " + std::to_string(i) +
                               " has no string \"text\" field");
            text = tv->string;
            auto opt_str = [&](const char *key, std::string *dst) {
              const JV *v = seg.find(key);
              if (v && v->type == JV::Type::String) *dst = v->string;
            };
            opt_str("instruct", &seg_instruct);
            opt_str("speaker", &seg_speaker);
            opt_str("language", &seg_language);
            const JV *pv = seg.find("prompt_wav");
            if (pv && pv->type == JV::Type::String) {
              if (model->is_qwen3 && !pv->string.empty())
                return fail_binding(
                    err_out, "prompt_wav is not supported by Qwen3-TTS");
              if (model->is_ming) seg_prompt_wav = pv->string;
            }
            if (model->is_ming && !seg_speaker.empty())
              return fail_binding(
                  err_out,
                  "speaker is not supported by Ming-3.0-TTS; use prompt_wav");
            const JV *sv = seg.find("seed");
            if (sv) {
              if (sv->type != JV::Type::Number || !sv->is_integer)
                return fail_binding(err_out,
                                    "segment " + std::to_string(i) +
                                        " seed must be an integer");
              seg_seed = static_cast<uint64_t>(sv->integer);
            }
            const JV *pv_ms = seg.find("pause_ms");
            if (pv_ms) {
              if (pv_ms->type != JV::Type::Number || pv_ms->number < 0.0)
                return fail_binding(err_out,
                                    "segment " + std::to_string(i) +
                                        " pause_ms must be a number >= 0");
              pause_ms = pv_ms->number;
            }
          } else {
            return fail_binding(
                err_out, "segment " + std::to_string(i) +
                             " must be a string or an object");
          }
          std::vector<float> wav;
          if (model->is_ming) {
            sonicboom::model::MingTtsOptions mo;
            mo.text = text;
            mo.instruct = seg_instruct;
            if (!seg_prompt_wav.empty()) mo.prompt_wav = seg_prompt_wav;
            if (!seg_language.empty()) mo.language = seg_language;
            mo.seed = seg_seed;
            std::string merr;
            if (!tts_native_synthesize_ming(model, mo, &wav, &merr))
              return fail_runtime(err_out, "Ming-3.0-TTS synthesis failed: " +
                                               merr);
          } else {
            sonicboom::model::Qwen3TtsOptions qo;
            qo.text = text;
            if (!seg_speaker.empty()) qo.speaker = seg_speaker;
            if (!seg_language.empty()) qo.language = seg_language;
            qo.instruct = seg_instruct;
            qo.seed = seg_seed;
            std::string qerr;
            if (!tts_native_synthesize_qwen3(model, qo, &wav, &qerr))
              return fail_runtime(err_out, "Qwen3-TTS synthesis failed: " +
                                               qerr);
          }
          all.insert(all.end(), wav.begin(), wav.end());
          if (i + 1 < arr->array.size() && pause_ms > 0.0) {
            const size_t pad = static_cast<size_t>(
                std::llround(pause_ms * static_cast<double>(rate) / 1000.0));
            all.resize(all.size() + pad, 0.0f);
          }
        }
        if (!write_wav(wav_path, all, rate))
          return fail_runtime(err_out,
                              "cannot write " + std::string(wav_path));
        if (samples_out) *samples_out = all.size();
        return BOOM_OK;
      },
      err_out);
}
