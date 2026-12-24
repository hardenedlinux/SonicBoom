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

// Host side of the MOSS-Image CUDA DiT: weight loading (pread with two pinned
// staging buffers, or mmap fallback with madvise), quantization at load
// (Q8_0 for the small head/tail layers; Q8_0/Q4_K/Q4_0 for the 42 body blocks,
// selected by SONICBOOM_MOSS_QUANT), and the per-block forward orchestration.
// The kernels and the CUDA API live in moss_dit_kernels.cu (nvcc, C++20); this
// TU is C++23 like the rest of the core. Every projection goes through the
// shared quantized device matmul, whose device weight cache is populated here
// at load time.

#include <sonicboom/model/moss_dit_cuda.h>
#include <sonicboom/model/liteca.h>

#include <sonicboom/dtype.h>
#include <sonicboom/quant/quantized_matmul_cuda.h>
#include <sonicboom/quant/quantized_tensor.h>
#include <sonicboom/safetensors/reader.h>

#include <sonicboom/planner/device_glue.h>
#include <sonicboom/planner/graph.h>
#include <sonicboom/planner/op_kind.h>

#include "../planner/device_pool.h"
#include "../planner/memory_budget.h"
#include "../quant/cuda_resident.h"
#include "../quant/legacy_quants_q5_0_q8_0.h"
#include "../quant/quantize_q5_k.h"
#include "../safetensors/json.h"
#include "moss_dit_kernels.h"
#include "moss_dit_plan.h"
#include "weight_cache.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

// The cache lives in its own internal namespace; this TU reaches it by the
// bare name everywhere.
namespace weight_cache = sonicboom::model::weight_cache;

namespace sonicboom::moss {
namespace {

namespace cdit = cuda_dit;

constexpr float kRmsEps = 1e-6f;

std::string shape_string(std::span<const uint64_t> shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

std::expected<std::string, std::string> read_text(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return std::unexpected("cannot open " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof()) return std::unexpected("cannot read " + p.string());
  return ss.str();
}

bool env_is(const char* name, const char* value) {
  const char* got = std::getenv(name);
  return got != nullptr && std::strcmp(got, value) == 0;
}

// Cross-step LICM (Round 33 Part 3b-1): cache the step-invariant 4-axis RoPE
// tables and the text refinement output across denoising forwards. Default on;
// SONICBOOM_MOSS_LICM=0 (or off/false) disables both caches for A/B.
bool licm_enabled() {
  const char* env = std::getenv("SONICBOOM_MOSS_LICM");
  if (env == nullptr || *env == '\0') return true;
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
           std::strcmp(env, "false") == 0);
}

uint64_t text_hash(std::span<const float> text, int64_t text_len) {
  uint64_t h = 1469598103934665603ull;
  const auto* bytes = reinterpret_cast<const unsigned char*>(text.data());
  const size_t n = size_t(text_len) * sizeof(float);
  for (size_t i = 0; i < n; ++i) {
    h ^= uint64_t(bytes[i]);
    h *= 1099511628211ull;
  }
  return h;
}

// Body-quant format selected by SONICBOOM_MOSS_QUANT (Round 34 Part 2b):
// q8_0 (default), q4_k, or q4_0. Only the 42 DiT blocks' projections use it;
// the small/sensitive embedding, modulation, and head layers stay Q8_0.
quant::QuantType body_quant_from_env() {
  const char* env = std::getenv("SONICBOOM_MOSS_QUANT");
  if (env == nullptr || *env == '\0') return quant::QuantType::Q8_0;
  if (std::strcmp(env, "q4_k") == 0) return quant::QuantType::Q4_K;
  if (std::strcmp(env, "q4_0") == 0) return quant::QuantType::Q4_0;
  if (std::strcmp(env, "q8_0") != 0)
    std::fprintf(stderr,
                 "sonicboom: SONICBOOM_MOSS_QUANT=%s is not q8_0|q4_k|q4_0; "
                 "using q8_0\n",
                 env);
  return quant::QuantType::Q8_0;
}

// Serialized bytes of one quantized row (cols is a whole number of blocks).
uint64_t row_bytes_for(quant::QuantType qt, uint64_t cols) {
  const auto* info = quant::quant_type_info(qt);
  if (info == nullptr || info->block_size == 0) return 0;
  return (cols / info->block_size) * info->bytes_per_block;
}

// Weight-cache format tag isolating each quantized layout.
std::string_view cache_tag_for(quant::QuantType body) {
  switch (body) {
    case quant::QuantType::Q4_K:
      return "q4_k-v1";
    case quant::QuantType::Q4_0:
      return "q4_0-v1";
    default:
      return weight_cache::kFormatTag;
  }
}

// Convert a row range of a BF16 matrix to the task's quant format. Row ranges
// are disjoint, so conversion fans out across cores with no synchronization:
// this is the 15 s single-threaded phase of the load for Q8_0.
void convert_rows(quant::QuantType qt, const uint16_t* src, uint64_t cols,
                  std::byte* dst, uint64_t begin, uint64_t end) {
  const uint64_t row_bytes = row_bytes_for(qt, cols);
  std::vector<float> rowf(cols);
  for (uint64_t r = begin; r < end; ++r) {
    const uint16_t* in = src + r * cols;
    for (uint64_t i = 0; i < cols; ++i) rowf[i] = bf16_to_f32(in[i]);
    std::byte* out = dst + r * row_bytes;
    switch (qt) {
      case quant::QuantType::Q4_K:
        quant::quantize_f32_to_q4_k_into(
            rowf.data(), cols, reinterpret_cast<uint8_t*>(out));
        break;
      case quant::QuantType::Q4_0:
        quant::ggml_derived::quantize_q4_0(
            rowf.data(), cols,
            reinterpret_cast<quant::ggml_derived::block_q4_0*>(out));
        break;
      default:
        quant::ggml_derived::quantize_q8_0(
            rowf.data(), cols,
            reinterpret_cast<quant::ggml_derived::block_q8_0*>(out));
        break;
    }
  }
}

unsigned convert_threads() {
  const char* env = std::getenv("SONICBOOM_DIT_CONVERT_THREADS");
  if (env != nullptr && *env != '\0') {
    const long v = std::strtol(env, nullptr, 10);
    if (v >= 1 && v <= 64) return unsigned(v);
  }
  const unsigned hw = std::thread::hardware_concurrency();
  return std::clamp(hw == 0 ? 1u : hw, 1u, 8u);
}

// Boom IR / CLO lowering for the DiT (Round 33 Part 3b-2). Default on;
// SONICBOOM_MOSS_CLO=0 (or off/false) forces the hand-written C++ loop for
// A/B and numeric comparison.
bool clo_enabled() {
  const char* env = std::getenv("SONICBOOM_MOSS_CLO");
  if (env == nullptr || *env == '\0') return true;
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
           std::strcmp(env, "false") == 0);
}

// CFG cond+uncond batching (Round 34 Part 2a). Default on; set
// SONICBOOM_MOSS_CFG_BATCH=0 to force the two-forward path for A/B.
bool cfg_batch_enabled() {
  const char* env = std::getenv("SONICBOOM_MOSS_CFG_BATCH");
  if (env == nullptr || *env == '\0') return true;
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
           std::strcmp(env, "false") == 0);
}

// Cross-step residual cache (Round 34 Part 2c). SONICBOOM_MOSS_STEP_CACHE =
// off (default) | balanced | fast | liteca | liteca-fast. Middle steps whose
// cumulative relative L1 input change stays under the tier threshold reuse the
// last full step's 42-layer residual delta and run only the final head (norm +
// modulate + final_linear).
//
// liteca / liteca-fast add the LiteCa cache: one residual map plus K (default
// 4) AdaLN gate-weighted aggregate feature maps per anchor. Full-compute
// anchor steps accumulate the KxK ridge-regularized least-squares system (TTC)
// of the residual innovation against the gate-scaled cached features; skipped
// steps reconstruct the block-stack residual from the cached residual plus the
// TTC-weighted gate-scaled features. liteca-fast uses a looser threshold and a
// longer maximum skip age.
enum class StepCacheTier { Off, Balanced, Fast, Liteca, LitecaFast };

constexpr int kLitecaMaxK = 8;
constexpr double kLitecaRidgeRel = 1e-3;

StepCacheTier step_cache_tier() {
  const char* env = std::getenv("SONICBOOM_MOSS_STEP_CACHE");
  if (env == nullptr || *env == '\0') return StepCacheTier::Off;
  if (std::strcmp(env, "balanced") == 0) return StepCacheTier::Balanced;
  if (std::strcmp(env, "fast") == 0) return StepCacheTier::Fast;
  if (std::strcmp(env, "liteca") == 0) return StepCacheTier::Liteca;
  if (std::strcmp(env, "liteca-fast") == 0) return StepCacheTier::LitecaFast;
  if (std::strcmp(env, "off") != 0 && std::strcmp(env, "0") != 0)
    std::fprintf(stderr,
                 "sonicboom: SONICBOOM_MOSS_STEP_CACHE=%s is not "
                 "off|balanced|fast|liteca|liteca-fast; using off\n",
                 env);
  return StepCacheTier::Off;
}

double step_cache_threshold(StepCacheTier t) {
  switch (t) {
    case StepCacheTier::Balanced: return 0.04;
    case StepCacheTier::Fast: return 0.07;
    case StepCacheTier::Liteca: return 0.05;
    case StepCacheTier::LitecaFast: return 0.10;
    default: return 0.0;
  }
}

int64_t step_cache_max_age(StepCacheTier t) {
  switch (t) {
    case StepCacheTier::Liteca: return 2;
    case StepCacheTier::LitecaFast: return 4;
    default: return 1;
  }
}

bool step_cache_is_liteca(StepCacheTier t) {
  return t == StepCacheTier::Liteca || t == StepCacheTier::LitecaFast;
}

int64_t liteca_k_from_env() {
  const char* env = std::getenv("SONICBOOM_MOSS_LITECA_K");
  if (env == nullptr || *env == '\0') return 4;
  char* end = nullptr;
  const long v = std::strtol(env, &end, 10);
  if (end == env || (end != nullptr && *end != '\0'))
    return 4;
  return std::clamp<long>(v, 1, kLitecaMaxK);
}

bool node_attr_int(const planner::GraphNodeDesc& n, const char* name,
                   int64_t* out) {
  for (const sx::Attribute& a : n.attributes)
    if (a.name == name) {
      if (const auto* v = std::get_if<int64_t>(&a.value)) {
        *out = *v;
        return true;
      }
      return false;
    }
  return false;
}

bool node_attr_double(const planner::GraphNodeDesc& n, const char* name,
                      double* out) {
  for (const sx::Attribute& a : n.attributes)
    if (a.name == name) {
      if (const auto* v = std::get_if<double>(&a.value)) {
        *out = *v;
        return true;
      }
      if (const auto* v = std::get_if<int64_t>(&a.value)) {
        *out = double(*v);
        return true;
      }
      return false;
    }
  return false;
}

std::string node_attr_string(const planner::GraphNodeDesc& n, const char* name) {
  for (const sx::Attribute& a : n.attributes)
    if (a.name == name) {
      if (const auto* v = std::get_if<std::string>(&a.value)) return *v;
      return {};
    }
  return {};
}

uint64_t shape_elements(const std::vector<int64_t>& shape) {
  uint64_t n = 1;
  for (int64_t d : shape) n *= uint64_t(d > 0 ? d : 0);
  return n;
}

// One operand / result slot of a compiled DiT CLO node.
enum class CloKind {
  Buffer, X, Rcos, Rsin, Norm1, Norm2, Qn, Kn,
  Shift1, Scale1, Gate1, Shift2, Scale2, Gate2,
  FinalNorm, HeadShift, HeadScale,
};

struct CloLoc {
  CloKind kind = CloKind::Buffer;
  int64_t layer = -1;
  int cls = -1;
};

struct CloOutMeta {
  std::vector<int64_t> shape;
  uint64_t elements = 0;
};

struct CloNode {
  planner::OpKind op = planner::OpKind::Add;
  std::vector<CloLoc> ins;
  std::vector<CloLoc> outs;
  std::vector<uint64_t> in_elements;
  std::vector<CloOutMeta> out_meta;
  std::string region;
  std::string weight;
  int64_t layer = -1;
  int64_t heads = 0;
  int64_t head_dim = 0;
  int64_t ffn = 0;
  double eps = 0.0;
  double scale = 0.0;
  int64_t cfg_split = 0;
  bool mmq_q8 = false;
  // Activation scale layout the consuming MMQ matmul expects: true for the
  // half2 ds4 layout (Q4_K/Q5_K/Q4_0 weights), false for float d4 (Q8_0 etc).
  bool mmq_ds4 = false;
};

}  // namespace

struct CudaDiffusionTransformer::Impl {
  DitConfig cfg;
  std::unique_ptr<safetensors::ShardedReader> reader;
  int64_t weight_bytes = 0;

  // Optional runtime LoRA adapters; merged into the BF16 bytes before
  // quantization at load time. The converted-weight cache is bypassed when
  // any adapter has a nonzero effective scale.
  std::vector<MossLoraAdapter> loras;
  bool lora_active = false;

  struct QMat {
    std::vector<std::byte> bytes;  // permanent quantized storage (pageable)
    quant::QuantizedTensor tensor;
    uint64_t rows = 0, cols = 0;
    std::vector<float> bias;
    void* d_bias = nullptr;
    bool loaded = false;
  };

  struct VideoLayer {
    QMat q, k, v, o, ffn_up_gate, ffn_down;
    std::vector<float> norm1, norm2, q_norm, k_norm;
    void* d_norm1 = nullptr;
    void* d_norm2 = nullptr;
    void* d_qn = nullptr;
    void* d_kn = nullptr;
  };

  struct TextLayer {
    QMat qkv, proj, ffn_up, ffn_gate, ffn_down;
    std::vector<float> norm1, norm2, q_norm, k_norm;
    void* d_norm1 = nullptr;
    void* d_norm2 = nullptr;
    void* d_qn = nullptr;
    void* d_kn = nullptr;
  };

  QMat time0, time2, shared_mod, head_mod;
  QMat video_embedder, text_proj, final_linear;
  std::vector<float> final_norm;
  void* d_final_norm = nullptr;
  std::vector<VideoLayer> layers;
  std::vector<TextLayer> text_layers;
  std::vector<float> rope_bands;

  struct DevBuf {
    void* p = nullptr;
    size_t n = 0;
    bool ensure(size_t bytes) {
      if (n >= bytes) return true;
      cdit::device_free(p);
      p = cdit::device_alloc(bytes);
      n = p != nullptr ? bytes : 0;
      return p != nullptr;
    }
    void release() {
      cdit::device_free(p);
      p = nullptr;
      n = 0;
    }
    ~DevBuf() { cdit::device_free(p); }
  };
  DevBuf d_x, d_y, d_qkv, d_q, d_k, d_v, d_attn, d_proj, d_ug, d_act, d_tx,
      d_textin, d_hidden, d_out, d_mod, d_headmod, d_rcos, d_rsin;
  DevBuf d_liteca_tmp, d_liteca_w;
  const void* active_rcos = nullptr;
  const void* active_rsin = nullptr;

  // Step-invariant caches (Round 33 Part 3b-1). The RoPE tables live in the
  // existing d_rcos/d_rsin scratch; the key and pointer identity say whether
  // the resident copy still matches this forward. The text refinement cache
  // keeps up to two device outputs (cond and uncond under CFG).
  struct RopeCacheEntry {
    bool valid = false;
    int64_t h = 0, w = 0, text_len = 0, text_len2 = 0;
    void* rcos = nullptr;
    void* rsin = nullptr;
    size_t bytes = 0;
  };
  RopeCacheEntry rope_cache[2];
  int rope_cache_next = 0;
  void clear_rope_cache() {
    for (RopeCacheEntry& e : rope_cache) {
      cdit::device_free(e.rcos);
      cdit::device_free(e.rsin);
      e = RopeCacheEntry{};
    }
    rope_cache_next = 0;
    active_rcos = nullptr;
    active_rsin = nullptr;
  }
  struct TextCacheEntry {
    bool valid = false;
    uint64_t hash = 0;
    int64_t text_len = 0;
    int64_t rope_offset = 0;
    void* data = nullptr;
    size_t bytes = 0;
  };
  TextCacheEntry text_cache[2];
  int text_cache_next = 0;

  void clear_text_cache() {
    for (TextCacheEntry& e : text_cache) {
      cdit::device_free(e.data);
      e = TextCacheEntry{};
    }
    text_cache_next = 0;
  }

  // Device-resident weights hold ~5.4 GiB at Q8_0, which does not leave room
  // for the VAE decoder's peak at 512x512 on an 8 GiB part; at Q4_K/Q4_0 the
  // body is ~3.0 GiB and the workspace fits beside it. decode() in the
  // pipeline releases only when the budget check cannot keep the DiT; the next
  // forward re-uploads from the host mirror (no re-quantization), so the cost
  // is one H2D pass.
  bool weights_resident = true;

  bool upload_qmat(QMat& m) {
    const size_t bytes = m.bytes.size();
    void* d = cdit::device_alloc(bytes + 256);
    if (d == nullptr) return false;
    static const std::vector<std::byte> zeros(256, std::byte{0});
    if (!cdit::upload(static_cast<std::byte*>(d) + bytes, zeros.data(),
                      zeros.size()) ||
        !cdit::upload(d, m.bytes.data(), bytes) ||
        !quant::cuda::register_weight_device(m.tensor, d)) {
      cdit::device_free(d);
      return false;
    }
    m.loaded = true;
    return true;
  }

  // --- Boom IR / CLO executor state (Round 33 Part 3b-2) --------------------
  struct CloState {
    bool built = false;
    bool cfg_batch = false;
    int64_t h = 0, w = 0, text_len = 0;
    int64_t text_len2 = 0;  // uncond text length for a CFG-batched slot
    std::vector<int64_t> skips;
    // Per-slot layout inside the shared CLO activation arena. Only one slot
    // executes at a time, so the arena storage is reused across slots; each
    // slot keeps its own class offsets/sizes because CFG's two text lengths
    // have different activation shapes.
    std::vector<size_t> class_offsets;
    std::vector<size_t> class_sizes;
    std::vector<CloNode> nodes;
    int output_class = -1;
    // Step-cache split: nodes [0, final_begin) are the 42 DiT blocks and
    // mutate the residual stream into `residual_class`; nodes
    // [final_begin, end) are the final head (final_norm -> modulate ->
    // final_linear, plus the CFG row gather). final_begin == -1 when the split
    // point was not found (the step cache stays inactive for this graph).
    int final_begin = -1;
    int residual_class = -1;
    uint64_t residual_elements = 0;
    DitPlanStats stats;
  };
  // Up to four graphs, keyed by geometry and text lengths: CFG alternates the
  // positive and negative conditioning lengths within a sampling step, and the
  // batched CFG plan uses its own slot beside the single-condition slots.
  static constexpr int kCloSlots = 4;
  CloState clo_slots[kCloSlots];
  int clo_next = 0;
  void* clo_arena = nullptr;
  size_t clo_arena_bytes = 0;
  // Largest arena any built slot needs; survives release_workspace() so the
  // next forward can re-allocate the arena without rebuilding the plans.
  size_t clo_arena_high_water = 0;
  // Remembers a batched CFG plan rejected by the device memory budget so the
  // plan is not rebuilt (and the arena not retried) every denoising step.
  struct CfgDenied {
    bool set = false;
    int64_t h = 0, w = 0, cond_len = 0, uncond_len = 0;
    std::vector<int64_t> skips;
    uint64_t free_at = 0;
  };
  CfgDenied cfg_denied;

  // Cross-step residual cache (Round 34 Part 2c). Each slot holds one
  // conditioning branch's slice of the token stream: the batched CFG graph has
  // a cond slice (rows [0, cond_tokens)) and an uncond slice (rows
  // [cond_tokens, total)), while sequential forward() calls get one slot per
  // conditioning keyed by the text hash. A skipped step rebuilds
  // x_after = x_in + delta from the last full step and runs only the final
  // head; a full step refreshes delta = x_after_blocks - x_before_blocks.
  struct StepSlot {
    bool valid = false;
    bool cfg_batch = false;
    int64_t h = 0, w = 0, text_len = 0, text_len2 = 0;
    uint64_t text_key = 0;
    std::vector<int64_t> skips;
    int64_t row_offset = 0, rows = 0, dim = 0;
    std::vector<float> xin_prev;  // layer-0 input at the previous step
    std::vector<float> delta;     // residual delta from the last full step
    bool have_prev = false;
    bool have_delta = false;
    double acc = 0.0;  // cumulative relative L1 input change since last full
    // LiteCa state: host anchor cache plus the device mirror used by the
    // skipped-step residual reconstruction.
    LitecaAnchor liteca;
    void* d_liteca_residual = nullptr;
    void* d_liteca_feat[kLitecaMaxK] = {};
    size_t d_liteca_bytes = 0;
    int64_t d_liteca_k = 0;
    bool d_liteca_ready = false;
  };
  static constexpr int kStepSlots = 4;
  StepSlot step_slots[kStepSlots];
  int step_next = 0;
  std::vector<float> step_scratch_xin, step_scratch_xafter;
  // Set by the pipeline around the primary forward of each denoising step.
  // index < 0 disables the cache (secondary passes such as SLG skip layers).
  int64_t step_index = -1;
  int64_t step_total = 0;
  void release_liteca_device(StepSlot& s) {
    if (s.d_liteca_residual != nullptr)
      cdit::device_free(s.d_liteca_residual);
    s.d_liteca_residual = nullptr;
    for (int j = 0; j < kLitecaMaxK; ++j) {
      if (s.d_liteca_feat[j] != nullptr)
        cdit::device_free(s.d_liteca_feat[j]);
      s.d_liteca_feat[j] = nullptr;
    }
    s.d_liteca_bytes = 0;
    s.d_liteca_k = 0;
    s.d_liteca_ready = false;
  }
  void release_step_slot(StepSlot& s) {
    release_liteca_device(s);
    s = StepSlot{};
  }
  void reset_step_slots() {
    for (StepSlot& s : step_slots) release_step_slot(s);
    step_next = 0;
  }
  int64_t liteca_cache_bytes() const {
    int64_t total = 0;
    for (const StepSlot& s : step_slots) {
      if (s.d_liteca_ready && s.d_liteca_residual != nullptr) {
        int64_t maps = 1;
        for (int j = 0; j < s.d_liteca_k && j < kLitecaMaxK; ++j)
          if (s.d_liteca_feat[j] != nullptr) ++maps;
        total += int64_t(s.d_liteca_bytes) * maps;
      }
    }
    return total;
  }
  StepSlot* find_step_slot(bool cfg_batch, int64_t h, int64_t w, int64_t text_len,
                           int64_t text_len2, uint64_t text_key, int64_t dim,
                           int64_t row_offset, int64_t rows,
                           const std::vector<int64_t>& skips) {
    for (StepSlot& s : step_slots) {
      if (s.valid && s.cfg_batch == cfg_batch && s.h == h && s.w == w &&
          s.text_len == text_len && s.text_len2 == text_len2 &&
          s.text_key == text_key && s.dim == dim &&
          s.row_offset == row_offset && s.rows == rows && s.skips == skips)
        return &s;
    }
    StepSlot& s = step_slots[step_next];
    step_next = (step_next + 1) % kStepSlots;
    release_step_slot(s);
    s.valid = true;
    s.cfg_batch = cfg_batch;
    s.h = h;
    s.w = w;
    s.text_len = text_len;
    s.text_len2 = text_len2;
    s.text_key = text_key;
    s.dim = dim;
    s.row_offset = row_offset;
    s.rows = rows;
    s.skips = skips;
    return &s;
  }

  static void clo_release_slot(CloState& st) { st = CloState{}; }
  void clo_release() {
    for (CloState& st : clo_slots) clo_release_slot(st);
    cdit::device_free(clo_arena);
    clo_arena = nullptr;
    clo_arena_bytes = 0;
    clo_arena_high_water = 0;
    clo_next = 0;
    cfg_denied = CfgDenied{};
  }
  // Free the activation arena (the largest decode-time transient beside the
  // VAE workspace) while keeping the residual bus and the device-resident
  // weights. The next forward re-allocates the high-water size; the built slot
  // plans stay valid because buffer addresses are resolved per node.
  void release_workspace() {
    if (clo_arena == nullptr) return;
    cdit::device_free(clo_arena);
    clo_arena = nullptr;
    clo_arena_bytes = 0;
  }
  std::expected<void, std::string> ensure_workspace() {
    if (clo_arena != nullptr || clo_arena_high_water == 0) return {};
    void* p = cdit::device_alloc(clo_arena_high_water);
    if (p == nullptr)
      return std::unexpected("MOSS CLO arena re-allocation failed (" +
                             std::to_string(clo_arena_high_water) + " bytes)");
    clo_arena = p;
    clo_arena_bytes = clo_arena_high_water;
    return {};
  }
  void* clo_buf_ptr(const CloState& clo, int cls) const {
    if (clo_arena == nullptr || cls < 0 ||
        size_t(cls) >= clo.class_offsets.size())
      return nullptr;
    return static_cast<std::byte*>(clo_arena) + clo.class_offsets[size_t(cls)];
  }

  std::expected<void, std::string> clo_build_impl(
      CloState& clo, int64_t height, int64_t width, int64_t text_len,
      int64_t text_len2, bool cfg_batch,
      const std::vector<int64_t>& skip_layers, bool* budget_denied) {
    clo_release_slot(clo);
    std::vector<int64_t> skips;
    for (int64_t l : skip_layers)
      if (l >= 0 && l < cfg.num_layers &&
          std::find(skips.begin(), skips.end(), l) == skips.end())
        skips.push_back(l);
    std::sort(skips.begin(), skips.end());

    DitPlanConfig pc;
    pc.dim = cfg.dim;
    pc.ffn_dim = cfg.ffn_dim;
    pc.num_heads = cfg.num_heads;
    pc.head_dim = cfg.head_dim();
    pc.num_layers = cfg.num_layers;
    pc.latent_channels = cfg.latent_channels;
    pc.eps = double(kRmsEps);
    DitPlanStats stats;
    auto plan = cfg_batch
                    ? build_moss_dit_cfg_plan(pc, height, width, text_len,
                                              text_len2, skips, &stats)
                    : build_moss_dit_plan(pc, height, width, text_len, skips,
                                          &stats);
    if (!plan) return std::unexpected("MOSS CLO plan: " + plan.error());
    const planner::Graph& g = *plan;

    // Assign result buffer classes (same integer as BufferReusePass's buf
    // attributes; when the pass is disabled each result gets its own class).
    std::unordered_map<uint32_t, int64_t> cls_of;
    int64_t max_cls = -1;
    auto attr_cls = [&](const planner::GraphNodeDesc& n, size_t r,
                        int64_t* out) {
      const std::string name = r == 0 ? "buf" : "buf_" + std::to_string(r);
      return node_attr_int(n, name.c_str(), out) && *out >= 0;
    };
    for (const auto& n : g.nodes)
      for (size_t r = 0; r < n.outputs.size(); ++r) {
        int64_t c = -1;
        if (attr_cls(n, r, &c)) max_cls = std::max(max_cls, c);
      }
    int64_t next_cls = max_cls + 1;
    for (const auto& n : g.nodes)
      for (size_t r = 0; r < n.outputs.size(); ++r) {
        int64_t c = -1;
        if (!attr_cls(n, r, &c)) c = next_cls++;
        cls_of[n.outputs[r].value] = c;
      }

    std::vector<size_t> class_sizes(size_t(next_cls), 0);
    auto grow_class = [&](int64_t c, size_t bytes) {
      if (c < 0) return;
      if (size_t(c) >= class_sizes.size()) class_sizes.resize(size_t(c) + 1, 0);
      class_sizes[size_t(c)] = std::max(class_sizes[size_t(c)], bytes);
    };

    // Bind graph inputs by name to the current Impl device buffers.
    std::unordered_map<uint32_t, CloLoc> loc_of;
    for (const planner::TensorId id : g.inputs) {
      const planner::TensorDesc* td = g.find_tensor(id);
      if (!td) return std::unexpected("MOSS CLO plan: missing input tensor");
      const std::string& name = td->name;
      CloLoc loc;
      auto layer_norm = [&](const char* suffix, CloKind k) -> bool {
        if (name == suffix) {
          loc.kind = k;
          return true;
        }
        if (name.size() > 2 && name[0] == 'l') {
          size_t pos = 1;
          int64_t l = 0;
          bool digits = false;
          while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
            l = l * 10 + (name[pos] - '0');
            digits = true;
            ++pos;
          }
          if (digits && pos < name.size() && name[pos] == '.' &&
              name.compare(pos + 1, std::string::npos, suffix) == 0) {
            loc.kind = k;
            loc.layer = l;
            return true;
          }
        }
        return false;
      };
      bool ok = false;
      auto named = [&](const char* n, CloKind k) {
        if (name == n) {
          loc.kind = k;
          return true;
        }
        return false;
      };
      ok = named("x", CloKind::X) || named("rcos", CloKind::Rcos) ||
           named("rcos_cond", CloKind::Rcos) ||
           named("rsin", CloKind::Rsin) ||
           named("rsin_cond", CloKind::Rsin) ||
           named("final_norm", CloKind::FinalNorm) ||
           named("head_shift", CloKind::HeadShift) ||
           named("head_scale", CloKind::HeadScale) ||
           layer_norm("norm1", CloKind::Norm1) ||
           layer_norm("scale1", CloKind::Scale1) ||
           layer_norm("shift1", CloKind::Shift1) ||
           layer_norm("qn", CloKind::Qn) ||
           layer_norm("kn", CloKind::Kn) ||
           layer_norm("gate1", CloKind::Gate1) ||
           layer_norm("norm2", CloKind::Norm2) ||
           layer_norm("scale2", CloKind::Scale2) ||
           layer_norm("shift2", CloKind::Shift2) ||
           layer_norm("gate2", CloKind::Gate2);
      if (!ok)
        return std::unexpected("MOSS CLO plan: unbindable input '" + name + "'");
      loc_of[id.value] = loc;
    }

    // Build compiled nodes in graph order, resolving operand locations and
    // sizing classes (a Quantize output carries the mmq packed byte count).
    std::unordered_map<uint32_t, bool> q8_mmq;
    // Per-value activation scale layout required by an mmq QuantizedMatmulQ8
    // consumer (0 = unset, 1 = d4, 2 = ds4); a Quantize node reads it back.
    std::unordered_map<uint32_t, int> q8_ds;
    std::vector<uint32_t> q8_out_value;
    CloNode cn;
    std::vector<CloNode> nodes;
    for (const auto& n : g.nodes) {
      cn = CloNode{};
      cn.op = n.op;
      cn.region = node_attr_string(n, "fused_region");
      cn.weight = node_attr_string(n, "weight");
      int64_t iv = 0;
      if (node_attr_int(n, "layer", &iv)) cn.layer = iv;
      if (node_attr_int(n, "heads", &iv)) cn.heads = iv;
      if (node_attr_int(n, "head_dim", &iv)) cn.head_dim = iv;
      if (node_attr_int(n, "ffn", &iv)) cn.ffn = iv;
      double dv = 0.0;
      if (node_attr_double(n, "eps", &dv)) cn.eps = dv;
      if (node_attr_double(n, "scale", &dv)) cn.scale = dv;
      if (node_attr_int(n, "cfg_split", &iv)) cn.cfg_split = iv;

      for (const planner::TensorId id : n.inputs) {
        auto it = loc_of.find(id.value);
        if (it == loc_of.end())
          return std::unexpected("MOSS CLO plan: operand not bound");
        cn.ins.push_back(it->second);
        const planner::TensorDesc* td = g.find_tensor(id);
        cn.in_elements.push_back(td ? shape_elements(td->shape) : 0);
      }
      for (size_t r = 0; r < n.outputs.size(); ++r) {
        const planner::TensorId id = n.outputs[r];
        CloLoc loc;
        loc.kind = CloKind::Buffer;
        auto ci = cls_of.find(id.value);
        if (ci == cls_of.end())
          return std::unexpected("MOSS CLO plan: result has no class");
        loc.cls = int(ci->second);
        cn.outs.push_back(loc);
        loc_of[id.value] = loc;
        const planner::TensorDesc* td = g.find_tensor(id);
        if (!td) return std::unexpected("MOSS CLO plan: missing result tensor");
        CloOutMeta m;
        m.shape = td->shape;
        m.elements = shape_elements(td->shape);
        cn.out_meta.push_back(m);
      }

      if (n.op == planner::OpKind::Quantize && !cn.out_meta.empty()) {
        const auto& sh = cn.out_meta[0].shape;
        const int64_t dim = sh.empty() ? 0 : sh.back();
        const uint64_t nrows = dim > 0 ? cn.out_meta[0].elements / uint64_t(dim) : 0;
        cn.mmq_q8 = dim > 0 && dim % 128 == 0 && nrows > 0;
        q8_mmq[n.outputs[0].value] = cn.mmq_q8;
      } else if (n.op == planner::OpKind::QuantizedMatmulQ8 && !n.inputs.empty()) {
        auto q = q8_mmq.find(n.inputs[0].value);
        cn.mmq_q8 = q != q8_mmq.end() && q->second;
        if (cn.mmq_q8) {
          // The activation quantize layout must match the weight type: Q4_K,
          // Q5_K and Q4_0 MMQ read half2 ds4 scales, the rest float d4.
          const quant::QuantType wt =
              cn.layer >= 0 ? body_quant : quant::QuantType::Q8_0;
          const int ds =
              (wt == quant::QuantType::Q4_K || wt == quant::QuantType::Q5_K ||
               wt == quant::QuantType::Q4_0)
                  ? 2
                  : 1;
          int& slot = q8_ds[n.inputs[0].value];
          if (slot != 0 && slot != ds)
            return std::unexpected(
                "MOSS CLO plan: conflicting mmq activation scale layouts");
          slot = ds;
        }
      }

      for (size_t r = 0; r < n.outputs.size(); ++r) {
        const planner::TensorDesc* td = g.find_tensor(n.outputs[r]);
        size_t bytes = td ? size_t(td->size_bytes) : 0;
        if (n.op == planner::OpKind::Quantize && cn.mmq_q8 && r == 0) {
          const int64_t dim = cn.out_meta[0].shape.back();
          const uint64_t nrows = cn.out_meta[0].elements / uint64_t(dim);
          const int64_t planes0 = dim / 128;
          const int64_t planes = planes0 + (planes0 & 1);
          // mmq_q8_blocks: padded planes + J_max (128) tail guard blocks.
          bytes = size_t((uint64_t(planes) * nrows + 128) * 144);
        }
        grow_class(cls_of[n.outputs[r].value], bytes);
      }
      q8_out_value.push_back(n.outputs.empty() ? 0u : n.outputs[0].value);
      nodes.push_back(cn);
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (nodes[i].op != planner::OpKind::Quantize || !nodes[i].mmq_q8) continue;
      auto it = q8_ds.find(q8_out_value[i]);
      nodes[i].mmq_ds4 = it != q8_ds.end() && it->second == 2;
    }

    // Locate the step-cache split point: the final head begins at the CFG row
    // gather (batched graph) or directly at the final_norm rms_norm node; its
    // first operand is the residual stream the 42 blocks produce.
    int final_begin = -1;
    for (size_t i = 0; i < nodes.size(); ++i) {
      bool reads_final_norm = false;
      for (const CloLoc& loc : nodes[i].ins)
        if (loc.kind == CloKind::FinalNorm) reads_final_norm = true;
      if (reads_final_norm) {
        final_begin = int(i);
        break;
      }
    }
    if (final_begin > 0 &&
        nodes[size_t(final_begin) - 1].op == planner::OpKind::FusedRegion &&
        nodes[size_t(final_begin) - 1].region ==
            planner::device_glue::kMossGatherRows)
      --final_begin;
    int residual_class = -1;
    uint64_t residual_elements = 0;
    if (final_begin > 0 && !nodes[size_t(final_begin)].ins.empty() &&
        nodes[size_t(final_begin)].ins[0].kind == CloKind::Buffer) {
      residual_class = nodes[size_t(final_begin)].ins[0].cls;
      residual_elements = nodes[size_t(final_begin)].in_elements[0];
    } else {
      final_begin = -1;
    }

    std::vector<size_t> class_offsets(class_sizes.size(), 0);
    size_t arena_need = 0;
    for (size_t i = 0; i < class_sizes.size(); ++i) {
      if (class_sizes[i] == 0) continue;
      arena_need = (arena_need + 255) & ~size_t(255);
      class_offsets[i] = arena_need;
      arena_need += class_sizes[i];
    }
    if (arena_need == 0)
      return std::unexpected("MOSS CLO plan: no activation buffers");
    if (cfg_batch && (clo_arena == nullptr || arena_need > clo_arena_bytes)) {
      // Budget check before growing the device arena: the batched CFG
      // activation footprint is about twice a single forward's, and at large
      // latent grids it does not fit the 8 GiB part beside the DiT weights.
      uint64_t free_now = 0;
      const bool have_free = planner::device::free_bytes(&free_now);
      const uint64_t reclaim = clo_arena != nullptr ? clo_arena_bytes : 0;
      const uint64_t avail =
          have_free ? free_now + reclaim : 0;
      const uint64_t margin = planner::kMemorySafetyMargin;
      if (!have_free || avail < arena_need + margin) {
        std::fprintf(stderr,
                     "[moss.cfg_batch] fallback h=%lld w=%lld cond=%lld "
                     "uncond=%lld arena_bytes=%zu free_bytes=%llu "
                     "margin_bytes=%llu reason=budget\n",
                     (long long)height, (long long)width, (long long)text_len,
                     (long long)text_len2, arena_need,
                     (unsigned long long)free_now,
                     (unsigned long long)margin);
        if (budget_denied != nullptr) *budget_denied = true;
        return {};
      }
    }
    if (clo_arena == nullptr || arena_need > clo_arena_bytes) {
      // Grow-only: an existing slot's offsets remain valid in the larger
      // arena. Free before allocating so the peak stays at one arena.
      for (CloState& st : clo_slots) st.built = false;
      cdit::device_free(clo_arena);
      clo_arena = nullptr;
      clo_arena_bytes = 0;
      void* p = cdit::device_alloc(arena_need);
      if (p == nullptr)
        return std::unexpected("MOSS CLO buffer allocation failed (" +
                               std::to_string(arena_need) + " bytes)");
      clo_arena = p;
      clo_arena_bytes = arena_need;
      clo_arena_high_water = std::max(clo_arena_high_water, arena_need);
    }
    clo.class_offsets = std::move(class_offsets);
    clo.class_sizes = std::move(class_sizes);
    if (g.outputs.empty())
      return std::unexpected("MOSS CLO plan: graph has no output");
    auto oit = cls_of.find(g.outputs[0].value);
    if (oit == cls_of.end())
      return std::unexpected("MOSS CLO plan: output has no class");
    clo.output_class = int(oit->second);
    clo.final_begin = final_begin;
    clo.residual_class = residual_class;
    clo.residual_elements = residual_elements;
    clo.nodes = std::move(nodes);
    clo.stats = stats;
    clo.h = height;
    clo.w = width;
    clo.text_len = text_len;
    clo.text_len2 = text_len2;
    clo.cfg_batch = cfg_batch;
    clo.skips = std::move(skips);
    clo.built = true;
    if (cfg_batch) {
      uint64_t free_now = 0;
      (void)planner::device::free_bytes(&free_now);
      std::fprintf(stderr,
                   "[moss.cfg_batch] plan h=%lld w=%lld cond=%lld uncond=%lld "
                   "cond_only=%lld arena_bytes=%zu free_bytes=%llu "
                   "ir_nodes=%lld fused=%lld buffer_classes=%lld "
                   "act_bytes=%llu buf_bytes=%llu\n",
                   (long long)height, (long long)width, (long long)text_len,
                   (long long)text_len2, (long long)stats.cond_only_layers,
                   arena_need,
                   (unsigned long long)free_now, (long long)stats.ir_nodes,
                   (long long)stats.fused_regions,
                   (long long)stats.buffer_classes,
                   (unsigned long long)stats.activation_bytes,
                   (unsigned long long)stats.buffer_class_bytes);
    }
    std::fprintf(stderr,
                 "[moss.clo] plan h=%lld w=%lld text=%lld layers=%lld "
                 "ir_nodes=%lld fused=%lld quantize=%lld q8mm=%lld "
                 "mm=%lld buffer_classes=%lld act_bytes=%llu buf_bytes=%llu\n",
                 (long long)height, (long long)width, (long long)text_len,
                 (long long)stats.layers, (long long)stats.ir_nodes,
                 (long long)stats.fused_regions,
                 (long long)stats.quantize_nodes,
                 (long long)stats.quantized_matmul_q8,
                 (long long)stats.quantized_matmul,
                 (long long)stats.buffer_classes,
                 (unsigned long long)stats.activation_bytes,
                 (unsigned long long)stats.buffer_class_bytes);
    return {};
  }

  std::expected<void, std::string> clo_build(
      CloState& clo, int64_t height, int64_t width, int64_t text_len,
      const std::vector<int64_t>& skip_layers) {
    return clo_build_impl(clo, height, width, text_len, 0, false, skip_layers,
                          nullptr);
  }

  std::expected<void, std::string> clo_build_cfg(
      CloState& clo, int64_t height, int64_t width, int64_t cond_len,
      int64_t uncond_len, const std::vector<int64_t>& cond_only_layers,
      bool* budget_denied) {
    return clo_build_impl(clo, height, width, cond_len, uncond_len, true,
                          cond_only_layers, budget_denied);
  }

  const QMat* clo_weight(const CloNode& n) const {
    if (n.layer < 0 || size_t(n.layer) >= layers.size()) {
      if (n.weight == "final_linear") return &final_linear;
      return nullptr;
    }
    const VideoLayer& v = layers[size_t(n.layer)];
    if (n.weight == "q") return &v.q;
    if (n.weight == "k") return &v.k;
    if (n.weight == "v") return &v.v;
    if (n.weight == "o") return &v.o;
    if (n.weight == "ffn_up_gate") return &v.ffn_up_gate;
    if (n.weight == "ffn_down") return &v.ffn_down;
    return nullptr;
  }

  void* clo_ptr(CloState& clo, const CloLoc& loc) {
    const int64_t dim = cfg.dim;
    switch (loc.kind) {
      case CloKind::Buffer: return clo_buf_ptr(clo, loc.cls);
      case CloKind::X: return d_x.p;
      case CloKind::Rcos: return const_cast<void*>(active_rcos);
      case CloKind::Rsin: return const_cast<void*>(active_rsin);
      case CloKind::FinalNorm: return d_final_norm;
      case CloKind::HeadShift: return d_headmod.p;
      case CloKind::HeadScale:
        return static_cast<float*>(d_headmod.p) + dim;
      case CloKind::Norm1:
        return layers[size_t(loc.layer)].d_norm1;
      case CloKind::Norm2:
        return layers[size_t(loc.layer)].d_norm2;
      case CloKind::Qn: return layers[size_t(loc.layer)].d_qn;
      case CloKind::Kn: return layers[size_t(loc.layer)].d_kn;
      case CloKind::Shift1:
        return static_cast<float*>(d_mod.p) + 0 * dim;
      case CloKind::Scale1:
        return static_cast<float*>(d_mod.p) + 1 * dim;
      case CloKind::Gate1:
        return static_cast<float*>(d_mod.p) + 2 * dim;
      case CloKind::Shift2:
        return static_cast<float*>(d_mod.p) + 3 * dim;
      case CloKind::Scale2:
        return static_cast<float*>(d_mod.p) + 4 * dim;
      case CloKind::Gate2:
        return static_cast<float*>(d_mod.p) + 5 * dim;
    }
    return nullptr;
  }

  struct LitecaCapture {
    std::vector<int> node_indices;
    std::vector<std::vector<float>> snaps;
    int next = 0;
  };

  // Run the compiled node range [begin, end). The step cache runs the block
  // phase [0, final_begin) and the final head [final_begin, end) separately.
  // When `capture` is set, the residual stream is downloaded after each of
  // its scheduled anchor layers.
  std::expected<void, std::string> clo_forward_range(
      CloState& clo, size_t begin, size_t end, int64_t /*tokens*/,
      LitecaCapture* capture = nullptr) {
    using planner::OpKind;
    using namespace planner::device_glue;
    if (end > clo.nodes.size()) end = clo.nodes.size();
    for (size_t ni = begin; ni < end; ++ni) {
      const CloNode& node = clo.nodes[ni];
      void* in[8] = {};
      void* out[2] = {};
      if (node.ins.size() > 8 || node.outs.size() > 2)
        return std::unexpected("MOSS CLO: too many operands/results");
      for (size_t i = 0; i < node.ins.size(); ++i) in[i] = clo_ptr(clo, node.ins[i]);
      for (size_t i = 0; i < node.outs.size(); ++i) out[i] = clo_ptr(clo, node.outs[i]);
      const float* f0 = static_cast<const float*>(in[0]);
      const float* f1 = node.ins.size() > 1 ? static_cast<const float*>(in[1]) : nullptr;
      float* o0 = static_cast<float*>(out[0]);
      bool ok = false;
      switch (node.op) {
        case OpKind::Quantize: {
          const auto& sh = node.out_meta[0].shape;
          const int64_t dim = sh.empty() ? 0 : sh.back();
          const int64_t n = dim > 0 ? int64_t(node.out_meta[0].elements / uint64_t(dim)) : 0;
          if (dim <= 0 || n <= 0) return std::unexpected("MOSS CLO: bad quantize shape");
          if (node.mmq_q8) {
            ok = quant::cuda::quantize_mmq_q8_1_dev(
                f0, static_cast<quant::cuda::BlockQ8_1Mmq*>(out[0]),
                int(dim), int(n),
                node.mmq_ds4 ? quant::cuda::MmqDsDS4 : quant::cuda::MmqDsD4);
          } else {
            const uint64_t blocks = node.out_meta[0].elements / 32;
            if (node.out_meta[0].elements % 32 != 0) return std::unexpected("MOSS CLO: quantize width not multiple of 32");
            ok = quant::cuda::quantize_q8_1_dev(
                f0, static_cast<quant::cuda::BlockQ8_1*>(out[0]), int(blocks));
          }
          break;
        }
        case OpKind::QuantizedMatmulQ8: {
          const QMat* w = clo_weight(node);
          if (!w) return std::unexpected("MOSS CLO: unknown weight '" + node.weight + "'");
          const int64_t n = w->rows ? int64_t(node.out_meta[0].elements / w->rows) : 0;
          if (n <= 0) return std::unexpected("MOSS CLO: bad q8 matmul shape");
          if (node.mmq_q8) {
            ok = quant::cuda::matmul_mmq_q8_dev(
                w->tensor, static_cast<const quant::cuda::BlockQ8_1Mmq*>(in[0]),
                o0, int(n));
          } else {
            ok = quant::cuda::gemv_q8_1_batched_dev(
                w->tensor, static_cast<const quant::cuda::BlockQ8_1*>(in[0]),
                o0, int(n));
          }
          break;
        }
        case OpKind::QuantizedMatmul: {
          const QMat* w = clo_weight(node);
          if (!w) return std::unexpected("MOSS CLO: unknown weight '" + node.weight + "'");
          const int64_t n = w->rows ? int64_t(node.out_meta[0].elements / w->rows) : 0;
          if (n <= 0) return std::unexpected("MOSS CLO: bad matmul shape");
          ok = mm(*w, f0, o0, int(n));
          break;
        }
        case OpKind::RmsNorm: {
          const int64_t dim = node.out_meta[0].shape.back();
          const int64_t rows = int64_t(node.out_meta[0].elements / uint64_t(dim));
          ok = cdit::rms_norm_rows(f0, f1, float(node.eps), o0, int(dim),
                                   long(rows));
          break;
        }
        case OpKind::RmsNormHeads: {
          const int64_t hd = node.head_dim > 0 ? node.head_dim : cfg.head_dim();
          const int64_t rows_heads = int64_t(node.out_meta[0].elements / uint64_t(hd));
          if (out[0] != in[0]) {
            if (!cdit::copy_d2d(out[0], in[0], node.out_meta[0].elements * 4))
              return fail("MOSS CLO rms_norm_heads copy");
          }
          ok = cdit::rms_norm_heads(o0, f1, float(node.eps), int(hd),
                                    long(rows_heads));
          break;
        }
        case OpKind::Rope: {
          const int64_t heads = node.heads;
          const int64_t hd = node.head_dim;
          if (out[0] != in[0]) {
            if (!cdit::copy_d2d(out[0], in[0], node.out_meta[0].elements * 4))
              return fail("MOSS CLO rope copy");
          }
          const int64_t total = int64_t(node.out_meta[0].elements / 2);
          ok = cdit::rope_table(o0, static_cast<const float*>(in[1]),
                                static_cast<const float*>(in[2]), int(heads),
                                int(hd), long(total));
          break;
        }
        case OpKind::Mul:
        case OpKind::Add: {
          const uint64_t total = node.out_meta[0].elements;
          const float* x = f0;
          const float* b = f1;
          uint64_t width = total;
          if (node.in_elements.size() == 2) {
            const uint64_t e0 = node.in_elements[0], e1 = node.in_elements[1];
            if (e0 == total && e1 != total) {
              width = e1;
            } else if (e1 == total && e0 != total) {
              x = f1;
              b = f0;
              width = e0;
            }
          }
          if (width == 0) return std::unexpected("MOSS CLO: bad broadcast width");
          if (node.op == OpKind::Mul)
            ok = cdit::mul_broadcast(x, b, o0, int(width), long(total));
          else
            ok = cdit::add_broadcast(x, b, o0, int(width), long(total));
          break;
        }
        case OpKind::FusedRegion: {
          const int64_t elems = int64_t(node.out_meta[0].elements);
          const int64_t dim = node.out_meta[0].shape.back();
          if (node.region == kRmsModulate) {
            const int64_t rows = elems / dim;
            ok = cdit::rms_modulate(
                f0, f1, float(node.eps),
                static_cast<const float*>(in[3]),
                static_cast<const float*>(in[2]), o0, int(dim), long(rows));
          } else if (node.region == kGatedAddRmsModulate) {
            const int64_t rows = elems / dim;
            ok = cdit::gated_add_rms_modulate(
                f0, f1, static_cast<const float*>(in[2]),
                static_cast<const float*>(in[3]), float(node.eps),
                static_cast<const float*>(in[5]),
                static_cast<const float*>(in[4]), o0,
                static_cast<float*>(out[1]), int(dim), long(rows));
          } else if (node.region == kRmsRope) {
            const int64_t tokens_n =
                node.heads * node.head_dim > 0
                    ? elems / (node.heads * node.head_dim)
                    : 0;
            ok = cdit::rms_rope(
                f0, f1, static_cast<const float*>(in[2]),
                static_cast<const float*>(in[3]), float(node.eps), o0,
                int(node.heads), int(node.head_dim), long(tokens_n));
          } else if (node.region == kMossSdpa) {
            const int64_t total_rows = node.out_meta[0].shape[0];
            const int64_t row_dim = node.out_meta[0].shape.back();
            const float* vv = static_cast<const float*>(in[2]);
            if (node.cfg_split > 0 && node.cfg_split < total_rows) {
              const int64_t c_rows = node.cfg_split;
              const int64_t u_rows = total_rows - c_rows;
              const int64_t coff = c_rows * row_dim;
              ok = cdit::sdpa_full(f0, f1, vv, int(c_rows),
                                   int(node.heads), int(node.head_dim),
                                   float(node.scale), o0) &&
                   cdit::sdpa_full(f0 + coff, f1 + coff, vv + coff,
                                   int(u_rows), int(node.heads),
                                   int(node.head_dim), float(node.scale),
                                   o0 + coff);
            } else {
              ok = cdit::sdpa_full(
                  f0, f1, vv, int(total_rows), int(node.heads),
                  int(node.head_dim), float(node.scale), o0);
            }
          } else if (node.region == kMossSituGlu) {
            ok = cdit::situ_glu_fused(f0, o0, int(node.ffn), long(elems));
          } else if (node.region == kMossGatedAdd) {
            ok = cdit::gated_add_out(
                f0, f1, static_cast<const float*>(in[2]), o0, int(dim),
                long(elems));
          } else if (node.region == kMossCopyRows) {
            ok = cdit::copy_d2d(o0, f0, size_t(elems) * 4);
          } else if (node.region == kMossMergeRows) {
            const int64_t split = node.cfg_split;
            const int64_t rows = node.out_meta[0].shape[0];
            if (split > 0 && split < rows) {
              const int64_t tail = rows - split;
              ok = cdit::copy_d2d(o0, f0, size_t(split * dim) * 4) &&
                   cdit::copy_d2d(o0 + split * dim, f1 + split * dim,
                                  size_t(tail * dim) * 4);
            }
          } else if (node.region == kMossGatherRows) {
            const int64_t split = node.cfg_split;
            const int64_t rows = int64_t(node.out_meta[0].elements / uint64_t(dim));
            const int64_t hw_rows = rows / 2;
            if (split > 0 && rows % 2 == 0) {
              ok = cdit::copy_d2d(o0, f0, size_t(hw_rows * dim) * 4) &&
                   cdit::copy_d2d(o0 + hw_rows * dim, f0 + split * dim,
                                  size_t(hw_rows * dim) * 4);
            }
          } else {
            return std::unexpected("MOSS CLO: unknown fused_region '" +
                                   node.region + "'");
          }
          break;
        }
        default:
          return std::unexpected(std::string("MOSS CLO: unsupported op ") +
                                 planner::op_kind_name(node.op));
      }
      if (!ok)
        return fail(("MOSS CLO op " + std::string(planner::op_kind_name(node.op)) +
                     " failed").c_str());
      if (capture != nullptr &&
          capture->next < int(capture->node_indices.size()) &&
          ni == size_t(capture->node_indices[size_t(capture->next)])) {
        if (out[0] == nullptr || node.out_meta.empty())
          return std::unexpected("MOSS CLO liteca capture: missing output");
        auto& dst = capture->snaps[size_t(capture->next)];
        dst.resize(size_t(node.out_meta[0].elements));
        if (!cdit::download(dst.data(), out[0], dst.size() * 4))
          return fail("MOSS CLO liteca capture download");
        ++capture->next;
      }
    }
    return {};
  }

  std::expected<void, std::string> clo_forward(CloState& clo,
                                               int64_t tokens) {
    return clo_forward_range(clo, 0, clo.nodes.size(), tokens);
  }

  // Deterministic relative L1 difference of two equal-length host vectors.
  static double rel_l1(const float* cur, const float* prev, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double a = double(cur[i]);
      const double b = double(prev[i]);
      num += std::fabs(a - b);
      den += std::fabs(b);
    }
    return num / (den + 1e-12);
  }

  void set_step(int64_t index, int64_t total) {
    if (index == 0) reset_step_slots();
    step_index = index;
    step_total = total;
  }

  // ---- LiteCa step-cache helpers ------------------------------------------
  void liteca_gate_vector(const std::vector<float>& mod_host,
                          std::vector<float>& gate) const {
    const int64_t dim = cfg.dim;
    gate.resize(size_t(dim));
    const float* g1 = mod_host.data() + 2 * dim;
    const float* g2 = mod_host.data() + 5 * dim;
    for (int64_t d = 0; d < dim; ++d)
      gate[size_t(d)] = 0.5f * (g1[d] + g2[d]);
  }

  std::expected<void, std::string> prepare_liteca_capture(
      const CloState& clo, uint64_t residual_elements, int64_t k,
      LitecaCapture& cap) const {
    cap = LitecaCapture{};
    if (clo.final_begin <= 0 || residual_elements == 0 || k <= 0)
      return std::unexpected("liteca capture: no block residual split");
    std::vector<int> residual_nodes;
    for (int i = 0; i < clo.final_begin; ++i) {
      const CloNode& n = clo.nodes[size_t(i)];
      if (n.layer < 0 || n.op != planner::OpKind::FusedRegion) continue;
      const bool is_residual =
          n.region == planner::device_glue::kMossGatedAdd ||
          n.region == planner::device_glue::kMossMergeRows;
      if (!is_residual || n.out_meta.empty() || n.outs.empty()) continue;
      if (n.out_meta[0].elements != residual_elements) continue;
      residual_nodes.push_back(i);
    }
    if (int64_t(residual_nodes.size()) < k)
      return std::unexpected("liteca capture: too few block residual nodes");
    const int64_t n = int64_t(residual_nodes.size());
    cap.node_indices.resize(size_t(k));
    cap.snaps.resize(size_t(k));
    for (int64_t j = 0; j < k; ++j) {
      int64_t idx = ((j + 1) * n) / k - 1;
      idx = std::clamp<int64_t>(idx, 0, n - 1);
      cap.node_indices[size_t(j)] = residual_nodes[size_t(idx)];
    }
    return {};
  }

  bool ensure_liteca_device(StepSlot& s, int64_t k, size_t elems) {
    if (k <= 0 || k > kLitecaMaxK || elems == 0) return false;
    const size_t bytes = elems * sizeof(float);
    if (s.d_liteca_residual != nullptr && s.d_liteca_bytes == bytes &&
        s.d_liteca_k == k)
      return true;
    release_liteca_device(s);
    s.d_liteca_residual = cdit::device_alloc(bytes);
    if (s.d_liteca_residual == nullptr) return false;
    for (int64_t j = 0; j < k; ++j) {
      s.d_liteca_feat[size_t(j)] = cdit::device_alloc(bytes);
      if (s.d_liteca_feat[size_t(j)] == nullptr) {
        release_liteca_device(s);
        return false;
      }
    }
    s.d_liteca_bytes = bytes;
    s.d_liteca_k = k;
    s.d_liteca_ready = false;
    return true;
  }

  bool upload_liteca_device(StepSlot& s, const LitecaAnchor& a, size_t elems) {
    if (s.d_liteca_residual == nullptr || s.d_liteca_k <= 0 ||
        a.residual.size() != elems || a.feature.size() != size_t(s.d_liteca_k))
      return false;
    if (!cdit::upload(s.d_liteca_residual, a.residual.data(),
                      elems * sizeof(float)))
      return false;
    for (int64_t j = 0; j < s.d_liteca_k; ++j) {
      if (s.d_liteca_feat[size_t(j)] == nullptr ||
          a.feature[size_t(j)].size() != elems)
        return false;
      if (!cdit::upload(s.d_liteca_feat[size_t(j)],
                        a.feature[size_t(j)].data(), elems * sizeof(float)))
        return false;
    }
    return true;
  }

  bool commit_liteca_anchor(StepSlot& slot, const LitecaCapture& cap,
                            int64_t cap_offset, const float* xin,
                            int64_t elems, int64_t dim, const float* gate_cur,
                            int64_t k, const char* branch) {
    if (cap.snaps.size() != size_t(k) || xin == nullptr || elems <= 0 ||
        dim <= 0 || cap_offset < 0)
      return false;
    const size_t n_elems = size_t(elems);
    const size_t off = size_t(cap_offset);
    for (const auto& snap : cap.snaps)
      if (snap.size() < off + n_elems) return false;
    std::vector<float> residual(n_elems);
    const float* last = cap.snaps.back().data() + off;
    for (size_t i = 0; i < n_elems; ++i)
      residual[i] = last[i] - xin[i];
    std::vector<std::vector<float>> feats(
        static_cast<size_t>(k), std::vector<float>(n_elems));
    const float* prev = xin;
    for (int64_t j = 0; j < k; ++j) {
      const float* cur = cap.snaps[size_t(j)].data() + off;
      auto& f = feats[size_t(j)];
      for (size_t t = 0; t < n_elems; ++t)
        f[t] = gate_cur[t % size_t(dim)] * (cur[t] - prev[t]);
      prev = cur;
    }
    std::vector<const float*> ptrs;
    ptrs.reserve(size_t(k));
    for (int64_t j = 0; j < k; ++j)
      ptrs.push_back(feats[size_t(j)].data());
    if (slot.liteca.k != k) slot.liteca.reset(k);
    if (!slot.liteca.anchor_update(residual.data(), ptrs.data(), elems, dim,
                                   gate_cur, kLitecaRidgeRel)) {
      std::fprintf(stderr,
                   "sonicboom: moss.liteca anchor update rejected step=%lld "
                   "branch=%s\n",
                   (long long)step_index, branch);
      release_liteca_device(slot);
      return false;
    }
    if (!ensure_liteca_device(slot, k, n_elems) ||
        !upload_liteca_device(slot, slot.liteca, n_elems)) {
      std::fprintf(stderr,
                   "sonicboom: moss.liteca device cache upload failed "
                   "step=%lld branch=%s; cache disabled for this slot\n",
                   (long long)step_index, branch);
      release_liteca_device(slot);
      return false;
    }
    slot.d_liteca_ready = true;
    std::string alphas;
    for (int64_t j = 0; j < k; ++j) {
      if (j) alphas += ",";
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.6f",
                    slot.liteca.ttc.alpha[size_t(j)]);
      alphas += buf;
    }
    std::fprintf(stderr,
                 "[moss.liteca] step=%lld/%lld branch=%s action=anchor "
                 "k=%lld samples=%lld age=%lld cache_mib=%.2f alpha=[%s]\n",
                 (long long)step_index, (long long)step_total, branch,
                 (long long)k, (long long)slot.liteca.ttc.observations,
                 (long long)slot.liteca.age,
                 double(liteca_cache_bytes()) / (1024.0 * 1024.0),
                 alphas.c_str());
    return true;
  }

  bool reconstruct_liteca_device(StepSlot& s, const float* gate_cur,
                                 int64_t dim, void* residual_out,
                                 int64_t elems) {
    if (!s.d_liteca_ready || s.d_liteca_residual == nullptr ||
        s.d_liteca_k <= 0 || elems <= 0 || dim <= 0)
      return false;
    std::vector<float> weights(static_cast<size_t>(s.d_liteca_k * dim), 0.0f);
    if (!s.liteca.reconstruction_weights(gate_cur, dim, weights.data()))
      return false;
    if (!d_liteca_tmp.ensure(size_t(elems) * sizeof(float)) ||
        !d_liteca_w.ensure(size_t(dim) * sizeof(float)))
      return false;
    if (!cdit::copy_d2d(residual_out, s.d_liteca_residual,
                        size_t(elems) * sizeof(float)))
      return false;
    for (int64_t j = 0; j < s.d_liteca_k; ++j) {
      if (s.d_liteca_feat[size_t(j)] == nullptr) return false;
      if (!cdit::upload(d_liteca_w.p,
                        weights.data() + size_t(j * dim),
                        size_t(dim) * sizeof(float)))
        return false;
      if (!cdit::mul_broadcast(
              static_cast<const float*>(s.d_liteca_feat[size_t(j)]),
              static_cast<const float*>(d_liteca_w.p),
              static_cast<float*>(d_liteca_tmp.p), int(dim), long(elems)))
        return false;
      if (!cdit::add_broadcast(static_cast<const float*>(residual_out),
                               static_cast<const float*>(d_liteca_tmp.p),
                               static_cast<float*>(residual_out), int(elems),
                               long(elems)))
        return false;
    }
    return true;
  }

  void release_device() {
    reset_step_slots();
    step_index = -1;
    step_total = 0;
    clo_release();
    if (!weights_resident) return;
    for (Task& t : tasks) {
      if (t.dst->loaded) {
        quant::cuda::unregister_weight_device(t.dst->tensor);
        t.dst->loaded = false;
      }
    }
    for (DevBuf* b : {&d_x, &d_y, &d_qkv, &d_q, &d_k, &d_v, &d_attn,
                      &d_proj, &d_ug, &d_act, &d_tx, &d_textin, &d_hidden,
                      &d_out, &d_mod, &d_headmod, &d_rcos, &d_rsin,
                      &d_liteca_tmp, &d_liteca_w})
      b->release();
    cdit::sdpa_release_scratch();
    clear_text_cache();
    clear_rope_cache();
    weights_resident = false;
  }

  std::expected<void, std::string> ensure_resident() {
    if (weights_resident) return {};
    for (Task& t : tasks) {
      if (!upload_qmat(*t.dst)) return std::unexpected("re-upload failed for " +
                                                      t.name);
    }
    weights_resident = true;
    return {};
  }

  static std::unexpected<std::string> fail(const char* what) {
    const char* err = cdit::last_error();
    return std::unexpected(std::string(what) +
                           (err[0] ? std::string(": ") + err : std::string()));
  }

  // --- configuration -------------------------------------------------------

  std::expected<void, std::string> load_config(const std::filesystem::path& dir) {
    auto text = read_text(dir / "config.json");
    if (!text) return std::unexpected(text.error());
    std::string error;
    auto root = safetensors::detail::parse_json(*text, &error);
    if (!root) return std::unexpected("config.json: " + error);
    auto int_of = [&](const char* key) -> std::expected<int64_t, std::string> {
      const auto* v = root->find(key);
      if (!v || !v->is_integer) {
        return std::unexpected(std::string("config.json: ") + key +
                               " missing or not an integer");
      }
      return v->integer;
    };
    for (auto [key, dest] :
         {std::pair{"dim", &cfg.dim},
          std::pair{"ffn_dim", &cfg.ffn_dim},
          std::pair{"num_heads", &cfg.num_heads},
          std::pair{"num_layers", &cfg.num_layers},
          std::pair{"text_dim", &cfg.text_dim},
          std::pair{"freq_dim", &cfg.freq_dim},
          std::pair{"latent_channels", &cfg.latent_channels}}) {
      auto got = int_of(key);
      if (!got) return std::unexpected(got.error());
      *dest = *got;
    }
    const auto* base = root->find("rope_base");
    if (base && base->type == safetensors::detail::JsonValue::Type::Number) {
      cfg.rope_base = base->number;
    }
    // The tiled SDPA supports head_dim 32..256 in steps of 32; this checkpoint
    // uses 128 (3072/24).
    if (cfg.dim % cfg.num_heads != 0 || (cfg.head_dim() % 32) != 0 ||
        cfg.head_dim() > 256) {
      return std::unexpected("config.json: bad head geometry");
    }
    if (cfg.freq_dim % 2 != 0) return std::unexpected("config.json: odd freq_dim");
    return {};
  }

  // --- small weights -------------------------------------------------------

  std::expected<std::vector<float>, std::string> f32_tensor(const std::string& name,
                                                            uint64_t n) {
    auto t = reader->tensor(name);
    if (!t) return std::unexpected("missing tensor " + name);
    auto d = reader->tensor_data(name);
    if (!d) return std::unexpected("unreadable tensor " + name);
    if (t->info.dtype != safetensors::DType::BF16 || t->info.n_elements != n) {
      return std::unexpected(name + ": expected BF16 [" + std::to_string(n) + "]");
    }
    const auto* p = reinterpret_cast<const uint16_t*>(d->data());
    std::vector<float> out(n);
    for (uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    return out;
  }

  static void* upload_f32(const std::vector<float>& v) {
    if (v.empty()) return nullptr;
    void* p = cdit::device_alloc(v.size() * sizeof(float));
    if (p == nullptr) return nullptr;
    if (!cdit::upload(p, v.data(), v.size() * sizeof(float))) {
      cdit::device_free(p);
      return nullptr;
    }
    return p;
  }

  std::expected<void, std::string> load_bias(const std::string& name,
                                             uint64_t rows, QMat& m) {
    auto b = f32_tensor(name, rows);
    if (!b) return std::unexpected(b.error());
    m.bias = std::move(*b);
    m.d_bias = upload_f32(m.bias);
    if (m.d_bias == nullptr)
      return std::unexpected("bias upload failed for " + name);
    return {};
  }

  std::expected<void, std::string> load_norms() {
    const uint64_t d = uint64_t(cfg.dim), hd = uint64_t(cfg.head_dim());
    struct Field {
      const char* suffix;
      std::vector<float>* dst;
      void** device;
      uint64_t n;
    };
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      VideoLayer& v = layers[uint64_t(l)];
      for (Field fld : {Field{"norm1.weight", &v.norm1, &v.d_norm1, d},
                        Field{"norm2.weight", &v.norm2, &v.d_norm2, d},
                        Field{"q_norm.weight", &v.q_norm, &v.d_qn, hd},
                        Field{"k_norm.weight", &v.k_norm, &v.d_kn, hd}}) {
        auto got = f32_tensor(p + fld.suffix, fld.n);
        if (!got) return std::unexpected(got.error());
        *fld.dst = std::move(*got);
        *fld.device = upload_f32(*fld.dst);
        if (*fld.device == nullptr) return std::unexpected("norm upload failed");
      }
    }
    for (int b = 0; b < 2; ++b) {
      const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
      TextLayer& t = text_layers[uint64_t(b)];
      for (Field fld : {Field{"norm1.weight", &t.norm1, &t.d_norm1, d},
                        Field{"norm2.weight", &t.norm2, &t.d_norm2, d},
                        Field{"q_norm.weight", &t.q_norm, &t.d_qn, hd},
                        Field{"k_norm.weight", &t.k_norm, &t.d_kn, hd}}) {
        auto got = f32_tensor(p + fld.suffix, fld.n);
        if (!got) return std::unexpected(got.error());
        *fld.dst = std::move(*got);
        *fld.device = upload_f32(*fld.dst);
        if (*fld.device == nullptr)
          return std::unexpected("text norm upload failed");
      }
    }
    auto fn = f32_tensor("final_norm_video.weight", d);
    if (!fn) return std::unexpected(fn.error());
    final_norm = std::move(*fn);
    d_final_norm = upload_f32(final_norm);
    if (d_final_norm == nullptr)
      return std::unexpected("final norm upload failed");

    const int64_t bands = cfg.head_dim() / 8;
    rope_bands.resize(uint64_t(bands));
    for (int64_t j = 0; j < bands; ++j) {
      rope_bands[uint64_t(j)] =
          1.0f / float(std::pow(cfg.rope_base, double(j) / double(bands)));
    }
    return {};
  }

  // --- weight loading ------------------------------------------------------

  quant::QuantType body_quant = quant::QuantType::Q8_0;

  struct Task {
    std::string name;
    uint64_t rows = 0, cols = 0;
    QMat* dst = nullptr;
    std::string bias;
    bool has_bias = false;
    quant::QuantType quant = quant::QuantType::Q8_0;

    uint64_t expected_bytes() const {
      return rows * row_bytes_for(quant, cols);
    }
  };
  std::vector<Task> tasks;

  void add_task(std::string name, uint64_t rows, uint64_t cols, QMat& dst,
                std::string bias = {}, bool body = false) {
    Task t;
    t.name = std::move(name);
    t.rows = rows;
    t.cols = cols;
    t.dst = &dst;
    t.bias = std::move(bias);
    t.has_bias = !t.bias.empty();
    t.quant = body ? body_quant : quant::QuantType::Q8_0;
    tasks.push_back(std::move(t));
  }

  void plan_tasks() {
    body_quant = body_quant_from_env();
    const uint64_t d = uint64_t(cfg.dim), f = uint64_t(cfg.ffn_dim);
    const uint64_t td = uint64_t(cfg.text_dim), ch = uint64_t(cfg.latent_channels);
    const uint64_t freq = uint64_t(cfg.freq_dim);
    add_task("time_embedding.0.weight", d, freq, time0, "time_embedding.0.bias");
    add_task("time_embedding.2.weight", d, d, time2, "time_embedding.2.bias");
    add_task("shared_block_modulation.weight", 6 * d, d, shared_mod,
             "shared_block_modulation.bias");
    add_task("video_head_modulation.weight", 2 * d, d, head_mod,
             "video_head_modulation.bias");
    add_task("video_embedder.weight", d, ch, video_embedder, "video_embedder.bias");
    add_task("text_embedder.proj.weight", d, td, text_proj,
             "text_embedder.proj.bias");
    text_layers.resize(2);
    for (int b = 0; b < 2; ++b) {
      const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
      TextLayer& t = text_layers[uint64_t(b)];
      add_task(p + "qkv.weight", 3 * d, d, t.qkv, p + "qkv.bias");
      add_task(p + "proj.weight", d, d, t.proj, p + "proj.bias");
      add_task(p + "ffn_up.weight", f, d, t.ffn_up, p + "ffn_up.bias");
      add_task(p + "ffn_gate.weight", f, d, t.ffn_gate, p + "ffn_gate.bias");
      add_task(p + "ffn_down.weight", d, f, t.ffn_down, p + "ffn_down.bias");
    }
    layers.resize(uint64_t(cfg.num_layers));
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".proj.";
      VideoLayer& v = layers[uint64_t(l)];
      add_task(p + "q.weight", d, d, v.q, {}, true);
      add_task(p + "k.weight", d, d, v.k, {}, true);
      add_task(p + "v.weight", d, d, v.v, {}, true);
      add_task(p + "o.weight", d, d, v.o, {}, true);
      add_task(p + "ffn_up_gate.weight", 2 * f, d, v.ffn_up_gate, {}, true);
      add_task(p + "ffn_down.weight", d, f, v.ffn_down, {}, true);
    }
    add_task("final_linear_video.weight", ch, d, final_linear);
  }

  // Two pinned Q8 staging buffers: the async H2D copy out of one overlaps the
  // quantization of the next tensor into the other. A buffer is reused only
  // after the upload stream has drained (every other tensor), so an in-flight
  // copy never reads a buffer that is being overwritten.
  struct Q8Stage {
    void* buf[2] = {nullptr, nullptr};
    size_t cap[2] = {0, 0};
    int next = 0;
    int issued = 0;
    void* get(void* up, size_t bytes) {
      if (issued >= 2) {
        if (!cdit::stream_sync(up)) return nullptr;
        issued = 0;
      }
      const int idx = next;
      if (cap[idx] < bytes) {
        cdit::pinned_free(buf[idx]);
        buf[idx] = cdit::pinned_alloc(bytes);
        cap[idx] = buf[idx] != nullptr ? bytes : 0;
      }
      next ^= 1;
      return cap[idx] >= bytes ? buf[idx] : nullptr;
    }
    void note_issued() { ++issued; }
    ~Q8Stage() {
      cdit::pinned_free(buf[0]);
      cdit::pinned_free(buf[1]);
    }
  } q8_stage;

  std::expected<void, std::string> ingest_tensor(const uint16_t* src,
                                                 uint64_t elements, Task& task,
                                                 void* up) {
    QMat& m = *task.dst;
    if (elements != task.rows * task.cols)
      return std::unexpected(task.name + ": element count mismatch");
    const auto* qinfo = quant::quant_type_info(task.quant);
    if (qinfo == nullptr || task.cols % qinfo->block_size != 0)
      return std::unexpected(task.name + ": cols not a whole number of blocks");
    std::vector<uint16_t> lora_merged;
    const uint16_t* src_effective = src;
    if (lora_active) {
      std::vector<const MossLoraAdapter*> ptrs;
      ptrs.reserve(loras.size());
      for (const MossLoraAdapter& a : loras) ptrs.push_back(&a);
      auto r = merge_moss_lora_tensor(task.name, task.rows, task.cols, src,
                                      ptrs, lora_merged);
      if (!r) return std::unexpected(r.error());
      if (*r) src_effective = lora_merged.data();
    }
    const size_t bytes = size_t(task.expected_bytes());
    void* stage = q8_stage.get(up, bytes);
    if (stage == nullptr)
      return std::unexpected("pinned staging allocation for " + task.name);
    auto* dst = static_cast<std::byte*>(stage);
    const unsigned threads = convert_threads();
    std::vector<std::thread> workers;
    if (threads > 1 && task.rows > 1) {
      const uint64_t chunk = (task.rows + threads - 1) / threads;
      for (unsigned t = 1; t < threads; ++t) {
        const uint64_t begin = std::min(task.rows, uint64_t(t) * chunk);
        if (begin >= task.rows) break;
        const uint64_t end = std::min(task.rows, begin + chunk);
        workers.emplace_back(convert_rows, task.quant, src_effective, task.cols,
                             dst, begin, end);
      }
      convert_rows(task.quant, src_effective, task.cols, dst, 0,
                   std::min(task.rows, chunk));
      for (auto& w : workers) w.join();
    } else {
      convert_rows(task.quant, src_effective, task.cols, dst, 0, task.rows);
    }
    // Permanent host storage mirrors the staged bytes; the device copy is
    // taken from the pinned stage so it can proceed asynchronously.
    m.bytes.assign(static_cast<const std::byte*>(stage),
                   static_cast<const std::byte*>(stage) + bytes);
    m.rows = task.rows;
    m.cols = task.cols;
    m.tensor = quant::QuantizedTensor(task.quant, {task.cols, task.rows},
                                      m.bytes);
    if (!m.tensor.valid())
      return std::unexpected(task.name + ": invalid " + qinfo->name);
    // 256-byte zeroed tail: the MMQ kernel reads past the last row.
    void* d = cdit::device_alloc(bytes + 256);
    if (d == nullptr)
      return std::unexpected("device alloc failed for " + task.name);
    static const std::vector<std::byte> zeros(256, std::byte{0});
    if (!cdit::upload_async(static_cast<std::byte*>(d) + bytes, zeros.data(),
                            zeros.size(), up) ||
        !cdit::upload_async(d, stage, bytes, up)) {
      cdit::device_free(d);
      return std::unexpected("upload failed for " + task.name);
    }
    q8_stage.note_issued();
    if (!quant::cuda::register_weight_device(m.tensor, d)) {
      cdit::device_free(d);
      return std::unexpected("could not register " + task.name);
    }
    m.loaded = true;
    if (task.has_bias) {
      if (auto r = load_bias(task.bias, task.rows, m); !r)
        return std::unexpected(r.error());
    }
    return {};
  }

  std::expected<void, std::string> load_weights_pread(void* up) {
    // The converted bytes are device-independent: a cache hit replaces the
    // read-and-convert phases with a read of the cache file. Active LoRA
    // adapters change the BF16 weights before quantization, so the cache
    // (keyed only on the base checkpoint) is bypassed.
    if (!lora_active) {
      if (auto cached = load_weights_cache(up)) {
        if (*cached) {
          if (!cdit::stream_sync(up))
            return std::unexpected("weight upload stream failed");
          return {};
        }
      } else {
        return std::unexpected(cached.error());
      }
    }
    // A miss converts and then writes the cache. Hashing the checkpoint is a
    // full read of the same files the producer is reading; run it across the
    // conversion instead of adding it to the critical path.
    std::future<std::string> checkpoint_sha;
    if (!lora_active && weight_cache::directory())
      checkpoint_sha = std::async(std::launch::async, [this] {
        return weight_cache::checkpoint_sha256(shard_paths());
      });

    struct Entry {
      const safetensors::ShardedTensor* t;
      uint64_t offset;
      uint64_t bytes;
      Task* task;
    };
    std::vector<Entry> entries;
    entries.reserve(tasks.size());
    for (Task& task : tasks) {
      const safetensors::ShardedTensor* t = reader->tensor(task.name);
      if (!t) return std::unexpected("missing tensor " + task.name);
      if (t->info.dtype != safetensors::DType::BF16)
        return std::unexpected(task.name + ": expected BF16");
      if (t->info.shape.size() != 2 || t->info.shape[0] != task.rows ||
          t->info.shape[1] != task.cols) {
        return std::unexpected(task.name + ": shape " +
                               shape_string(t->info.shape) + " != [" +
                               std::to_string(task.rows) + ", " +
                               std::to_string(task.cols) + "]");
      }
      const auto& shard = reader->shards()[t->shard];
      entries.push_back(Entry{t, shard.file_offset(t->info),
                              t->info.n_elements * 2, &task});
    }

    std::vector<int> fds(reader->shards().size(), -1);
    for (size_t i = 0; i < fds.size(); ++i) {
      fds[i] = ::open(reader->shards()[i].path().c_str(), O_RDONLY | O_CLOEXEC);
      if (fds[i] < 0)
        return std::unexpected("open " + reader->shards()[i].path().string());
    }

    struct Stage {
      std::mutex m;
      std::condition_variable cv;
      int state[2] = {0, 0};  // 0 = producer may fill, 1 = consumer may read
      void* buf[2] = {nullptr, nullptr};
      size_t cap[2] = {0, 0};
      size_t bytes[2] = {0, 0};
      bool quit = false;
      std::string err;
    } stage;

    std::thread producer([&] {
      for (size_t i = 0; i < entries.size(); ++i) {
        const int idx = int(i & 1);
        {
          std::unique_lock<std::mutex> lk(stage.m);
          stage.cv.wait(lk, [&] { return stage.state[idx] == 0 || stage.quit; });
          if (stage.quit) return;
        }
        const Entry& e = entries[i];
        if (stage.cap[idx] < e.bytes) {
          cdit::pinned_free(stage.buf[idx]);
          stage.buf[idx] = cdit::pinned_alloc(e.bytes);
          stage.cap[idx] = stage.buf[idx] != nullptr ? e.bytes : 0;
          if (stage.buf[idx] == nullptr) {
            std::lock_guard<std::mutex> lk(stage.m);
            stage.err = "pinned allocation failed";
            stage.state[idx] = 1;
            stage.cv.notify_all();
            return;
          }
        }
        stage.bytes[idx] = e.bytes;
        const int fd = fds[e.t->shard];
        size_t done = 0;
        auto* dst = static_cast<std::byte*>(stage.buf[idx]);
        while (done < e.bytes) {
          const ssize_t got =
              ::pread(fd, dst + done, e.bytes - done, off_t(e.offset + done));
          if (got < 0) {
            if (errno == EINTR) continue;
            std::lock_guard<std::mutex> lk(stage.m);
            stage.err = "pread failed for " + e.task->name;
            stage.state[idx] = 1;
            stage.cv.notify_all();
            return;
          }
          if (got == 0) {
            std::lock_guard<std::mutex> lk(stage.m);
            stage.err = "short read for " + e.task->name;
            stage.state[idx] = 1;
            stage.cv.notify_all();
            return;
          }
          done += size_t(got);
        }
        {
          std::lock_guard<std::mutex> lk(stage.m);
          stage.state[idx] = 1;
        }
        stage.cv.notify_all();
      }
      std::lock_guard<std::mutex> lk(stage.m);
      stage.quit = true;
      stage.cv.notify_all();
    });

    for (size_t i = 0; i < entries.size(); ++i) {
      const int idx = int(i & 1);
      std::string stage_err;
      {
        std::unique_lock<std::mutex> lk(stage.m);
        stage.cv.wait(lk, [&] { return stage.state[idx] == 1; });
        stage_err = stage.err;
      }
      std::string err;
      if (!stage_err.empty()) {
        err = stage_err;
      } else {
        Entry& e = entries[i];
        const auto* src = static_cast<const uint16_t*>(stage.buf[idx]);
        if (auto r = ingest_tensor(src, e.bytes / 2, *e.task, up); !r)
          err = r.error();
      }
      if (!err.empty()) {
        {
          std::lock_guard<std::mutex> lk(stage.m);
          stage.quit = true;
        }
        stage.cv.notify_all();
        producer.join();
        return std::unexpected(err);
      }
      {
        std::lock_guard<std::mutex> lk(stage.m);
        stage.state[idx] = 0;
      }
      stage.cv.notify_all();
    }
    producer.join();
    for (int fd : fds) {
      if (fd >= 0) ::close(fd);
    }
    {
      std::lock_guard<std::mutex> lk(stage.m);
      if (!stage.err.empty()) return std::unexpected(stage.err);
    }
    for (void* p : stage.buf) cdit::pinned_free(p);
    if (!cdit::stream_sync(up)) return std::unexpected("weight upload stream failed");
    if (checkpoint_sha.valid()) write_weight_cache(checkpoint_sha.get());
    return {};
  }

  // Fallback: read through the reader's mapping, dropping pages as we go.
  std::expected<void, std::string> load_weights_mmap(void* up) {
    const long page = ::sysconf(_SC_PAGESIZE);
    const uintptr_t upage = uintptr_t(page);
    for (size_t i = 0; i < tasks.size(); ++i) {
      Task& task = tasks[i];
      if (i + 1 < tasks.size()) {
        if (auto next = reader->tensor_data(tasks[i + 1].name)) {
          const char* np = reinterpret_cast<const char*>(next->data());
          const uintptr_t noff =
              reinterpret_cast<uintptr_t>(np) % upage;
          void* na = const_cast<char*>(np - noff);
          ::madvise(na, next->size(), MADV_WILLNEED);
        }
      }
      auto data = reader->tensor_data(task.name);
      if (!data) return std::unexpected("unreadable tensor " + task.name);
      if (data->size() != task.rows * task.cols * 2)
        return std::unexpected(task.name + ": size mismatch");
      const auto* src = reinterpret_cast<const uint16_t*>(data->data());
      if (auto r = ingest_tensor(src, data->size() / 2, task, up); !r)
        return std::unexpected(r.error());
      const char* dp = reinterpret_cast<const char*>(data->data());
      const uintptr_t doff = reinterpret_cast<uintptr_t>(dp) % upage;
      void* aligned = const_cast<char*>(dp - doff);
      const size_t span =
          ((size_t(doff) + data->size() + size_t(page) - 1) / size_t(page)) *
          size_t(page);
      ::madvise(aligned, span, MADV_DONTNEED);
    }
    if (!cdit::stream_sync(up)) return std::unexpected("weight upload stream failed");
    return {};
  }

  // --- converted-weight cache ----------------------------------------------

  std::vector<std::filesystem::path> shard_paths() const {
    std::vector<std::filesystem::path> out;
    out.reserve(reader->shards().size());
    for (const auto& s : reader->shards()) out.push_back(s.path());
    return out;
  }

  std::expected<void, std::string> ingest_cached(
      const weight_cache::CacheFile& file,
      const weight_cache::TensorRecord& rec, Task& task, void* up) {
    QMat& m = *task.dst;
    const auto* qinfo = quant::quant_type_info(task.quant);
    if (qinfo == nullptr || rec.q8_bytes != task.expected_bytes())
      return std::unexpected(task.name + ": cache payload size mismatch");
    const size_t bytes = size_t(rec.q8_bytes);
    void* stage = q8_stage.get(up, bytes);
    if (stage == nullptr)
      return std::unexpected("pinned staging allocation for " + task.name);
    std::span<std::byte> staged(static_cast<std::byte*>(stage), bytes);
    m.bias.clear();
    if (!weight_cache::read_tensor(file, rec, staged,
                                   task.has_bias ? &m.bias : nullptr))
      return std::unexpected(task.name +
                             ": cache payload failed verification (remove " +
                             file.path.string() + " to rebuild)");
    m.bytes.assign(staged.begin(), staged.end());
    m.rows = task.rows;
    m.cols = task.cols;
    m.tensor = quant::QuantizedTensor(task.quant, {task.cols, task.rows},
                                      m.bytes);
    if (!m.tensor.valid())
      return std::unexpected(task.name + ": invalid " + qinfo->name);
    void* d = cdit::device_alloc(bytes + 256);
    if (d == nullptr)
      return std::unexpected("device alloc failed for " + task.name);
    static const std::vector<std::byte> zeros(256, std::byte{0});
    if (!cdit::upload_async(static_cast<std::byte*>(d) + bytes, zeros.data(),
                            zeros.size(), up) ||
        !cdit::upload_async(d, stage, bytes, up)) {
      cdit::device_free(d);
      return std::unexpected("upload failed for " + task.name);
    }
    q8_stage.note_issued();
    if (!quant::cuda::register_weight_device(m.tensor, d)) {
      cdit::device_free(d);
      return std::unexpected("could not register " + task.name);
    }
    m.loaded = true;
    if (task.has_bias) {
      m.d_bias = upload_f32(m.bias);
      if (m.d_bias == nullptr)
        return std::unexpected("bias upload failed for " + task.name);
    }
    return {};
  }

  // Try the converted-weight cache. Returns true when every matrix was loaded,
  // false when there is no usable cache (the conversion path then runs). A
  // non-empty error means a cache entry failed verification; that is reported
  // rather than silently re-converted.
  std::expected<bool, std::string> load_weights_cache(void* up) {
    if (!weight_cache::directory()) return false;
    const auto shards = shard_paths();
    auto file =
        weight_cache::open_existing(shards, cache_tag_for(body_quant));
    if (!file) return false;
    for (const Task& task : tasks) {
      const auto* rec = file->find(task.name);
      if (rec == nullptr || rec->rows != task.rows || rec->cols != task.cols ||
          rec->q8_bytes != task.expected_bytes() ||
          (task.has_bias && rec->bias_count != task.rows))
        return false;  // format or geometry mismatch: rebuild
    }
    for (Task& task : tasks) {
      const auto* rec = file->find(task.name);
      if (auto r = ingest_cached(*file, *rec, task, up); !r)
        return std::unexpected(r.error());
    }
    return true;
  }

  void write_weight_cache(const std::string& sha) {
    if (sha.size() != 64) return;
    const auto shards = shard_paths();
    std::vector<weight_cache::WriteTensor> tensors;
    tensors.reserve(tasks.size());
    for (const Task& task : tasks) {
      weight_cache::WriteTensor w;
      w.name = task.name;
      w.rows = task.rows;
      w.cols = task.cols;
      w.q8 = std::span<const std::byte>(task.dst->bytes);
      if (task.has_bias) w.bias = std::span<const float>(task.dst->bias);
      tensors.push_back(std::move(w));
    }
    auto r =
        weight_cache::store(shards, tensors, sha, cache_tag_for(body_quant));
    if (r)
      std::fprintf(stderr, "sonicboom: weight cache: %s\n", r->c_str());
    else
      std::fprintf(stderr, "sonicboom: weight cache not written: %s\n",
                   r.error().c_str());
  }

  // --- forward -------------------------------------------------------------

  bool mm(const QMat& w, const float* X, float* Y, int n) {
    return quant::cuda::matmul_f32_dev(w.tensor, X, Y, n);
  }

  bool add_bias(const QMat& w, float* y, int rows) {
    return cdit::bias_add(y, static_cast<const float*>(w.d_bias), int(w.rows),
                          long(rows) * long(w.rows));
  }

  bool ensure_buffers(int64_t tokens, int64_t text_len, int64_t hw) {
    const size_t d = size_t(cfg.dim), f = size_t(cfg.ffn_dim);
    const size_t tsz = size_t(tokens);
    if (clo_enabled()) {
      // The CLO graph owns the DiT block activations through BufferReusePass;
      // only the hand-written text refinement path, the input/embedding
      // handoff and the small modulation buffers stay outside the plan.
      const size_t tl = size_t(text_len);
      const size_t ch = size_t(cfg.latent_channels);
      const size_t hws = size_t(hw);
      const size_t y_floats = std::max(hws * ch, tl * d);
      return d_x.ensure(tsz * d * 4) && d_y.ensure(y_floats * 4) &&
             d_qkv.ensure(tl * 3 * d * 4) && d_q.ensure(tl * d * 4) &&
             d_k.ensure(tl * d * 4) && d_v.ensure(tl * d * 4) &&
             d_attn.ensure(tl * d * 4) && d_proj.ensure(tl * d * 4) &&
             d_ug.ensure(tl * 2 * f * 4) && d_act.ensure(tl * f * 4) &&
             d_tx.ensure(tl * d * 4) &&
             d_textin.ensure(tl * size_t(cfg.text_dim) * 4) &&
             d_hidden.ensure(hws * ch * 4) &&
             d_mod.ensure(6 * d * 4) && d_headmod.ensure(2 * d * 4);
    }
    return d_x.ensure(tsz * d * 4) && d_y.ensure(tsz * d * 4) &&
           d_qkv.ensure(tsz * 3 * d * 4) && d_q.ensure(tsz * d * 4) &&
           d_k.ensure(tsz * d * 4) && d_v.ensure(tsz * d * 4) &&
           d_attn.ensure(tsz * d * 4) &&
           d_proj.ensure(tsz * d * 4) && d_ug.ensure(tsz * 2 * f * 4) &&
           d_act.ensure(tsz * f * 4) &&
           d_tx.ensure(size_t(text_len) * d * 4) &&
           d_textin.ensure(size_t(text_len) * size_t(cfg.text_dim) * 4) &&
           d_hidden.ensure(tsz * size_t(cfg.latent_channels) * 4) &&
           d_out.ensure(tsz * size_t(cfg.latent_channels) * 4) &&
           d_mod.ensure(6 * d * 4) && d_headmod.ensure(2 * d * 4);
  }

  bool text_blocks(int64_t text_len, int64_t rope_offset) {
    const int d = int(cfg.dim), hd = int(cfg.head_dim());
    const int heads = int(cfg.num_heads), f = int(cfg.ffn_dim);
    const int n = int(text_len);
    const long total = long(n) * d;
    const float scale = 1.0f / std::sqrt(float(hd));
    float* qkv = static_cast<float*>(d_qkv.p);
    // The split writes three separate buffers: splitting in place over `qkv`
    // would let one thread's write race another thread's read of the source.
    float* q = static_cast<float*>(d_q.p);
    float* k = static_cast<float*>(d_k.p);
    float* v = static_cast<float*>(d_v.p);
    const float* rcos = static_cast<const float*>(active_rcos) + rope_offset * (hd / 2);
    const float* rsin = static_cast<const float*>(active_rsin) + rope_offset * (hd / 2);
    const long htotal = long(n) * heads;
    const long rtotal = long(n) * heads * (hd / 2);
    for (int b = 0; b < 2; ++b) {
      TextLayer& t = text_layers[uint64_t(b)];
      if (!cdit::rms_norm_rows(static_cast<const float*>(d_tx.p),
                               static_cast<const float*>(t.d_norm1), kRmsEps,
                               static_cast<float*>(d_y.p), d, n))
        return false;
      if (!mm(t.qkv, static_cast<const float*>(d_y.p), qkv, n)) return false;
      if (!add_bias(t.qkv, qkv, n)) return false;
      if (!cdit::qkv_split(qkv, q, k, v, d, total)) return false;
      if (!cdit::rms_norm_heads(q, static_cast<const float*>(t.d_qn), kRmsEps, hd,
                                htotal) ||
          !cdit::rms_norm_heads(k, static_cast<const float*>(t.d_kn), kRmsEps, hd,
                                htotal))
        return false;
      if (!cdit::rope_table(q, rcos, rsin, heads, hd, rtotal) ||
          !cdit::rope_table(k, rcos, rsin, heads, hd, rtotal))
        return false;
      if (!cdit::sdpa_full(q, k, v, n, heads, hd, scale,
                           static_cast<float*>(d_attn.p)))
        return false;
      if (!mm(t.proj, static_cast<const float*>(d_attn.p),
              static_cast<float*>(d_proj.p), n))
        return false;
      if (!add_bias(t.proj, static_cast<float*>(d_proj.p), n)) return false;
      if (!cdit::add(static_cast<float*>(d_tx.p),
                     static_cast<const float*>(d_proj.p), total))
        return false;

      if (!cdit::rms_norm_rows(static_cast<const float*>(d_tx.p),
                               static_cast<const float*>(t.d_norm2), kRmsEps,
                               static_cast<float*>(d_y.p), d, n))
        return false;
      if (!mm(t.ffn_up, static_cast<const float*>(d_y.p),
              static_cast<float*>(d_ug.p), n))
        return false;
      if (!add_bias(t.ffn_up, static_cast<float*>(d_ug.p), n)) return false;
      if (!mm(t.ffn_gate, static_cast<const float*>(d_y.p),
              static_cast<float*>(d_act.p), n))
        return false;
      if (!add_bias(t.ffn_gate, static_cast<float*>(d_act.p), n)) return false;
      if (!cdit::situ_glu_split(static_cast<const float*>(d_ug.p),
                                static_cast<const float*>(d_act.p),
                                static_cast<float*>(d_act.p), long(n) * f))
        return false;
      if (!mm(t.ffn_down, static_cast<const float*>(d_act.p),
              static_cast<float*>(d_proj.p), n))
        return false;
      if (!add_bias(t.ffn_down, static_cast<float*>(d_proj.p), n)) return false;
      if (!cdit::add(static_cast<float*>(d_tx.p),
                     static_cast<const float*>(d_proj.p), total))
        return false;
    }
    return true;
  }

  bool video_block(int64_t l, int64_t tokens) {
    const int d = int(cfg.dim), hd = int(cfg.head_dim());
    const int heads = int(cfg.num_heads), f = int(cfg.ffn_dim);
    const int n = int(tokens);
    const long total = long(n) * d;
    const float scale = 1.0f / std::sqrt(float(hd));
    VideoLayer& v = layers[uint64_t(l)];
    float* x = static_cast<float*>(d_x.p);
    float* y = static_cast<float*>(d_y.p);
    float* qkv = static_cast<float*>(d_qkv.p);
    float* q = qkv;
    float* k = qkv + long(n) * d;
    float* vv = k + long(n) * d;
    const float* mod = static_cast<const float*>(d_mod.p);
    const float* rcos = static_cast<const float*>(active_rcos);
    const float* rsin = static_cast<const float*>(active_rsin);
    const long htotal = long(n) * heads;
    const long rtotal = long(n) * heads * (hd / 2);

    if (!cdit::rms_norm_rows(x, static_cast<const float*>(v.d_norm1), kRmsEps, y,
                             d, n))
      return false;
    if (!cdit::modulate(y, mod, mod + d, d, total)) return false;
    if (!mm(v.q, y, q, n) || !mm(v.k, y, k, n) || !mm(v.v, y, vv, n))
      return false;
    if (!cdit::rms_norm_heads(q, static_cast<const float*>(v.d_qn), kRmsEps, hd,
                              htotal) ||
        !cdit::rms_norm_heads(k, static_cast<const float*>(v.d_kn), kRmsEps, hd,
                              htotal))
      return false;
    if (!cdit::rope_table(q, rcos, rsin, heads, hd, rtotal) ||
        !cdit::rope_table(k, rcos, rsin, heads, hd, rtotal))
      return false;
    if (!cdit::sdpa_full(q, k, vv, n, heads, hd, scale,
                         static_cast<float*>(d_attn.p)))
      return false;
    if (!mm(v.o, static_cast<const float*>(d_attn.p),
            static_cast<float*>(d_proj.p), n))
      return false;
    if (!cdit::gated_add(x, static_cast<const float*>(d_proj.p), mod + 2 * d, d,
                         total))
      return false;

    if (!cdit::rms_norm_rows(x, static_cast<const float*>(v.d_norm2), kRmsEps, y,
                             d, n))
      return false;
    if (!cdit::modulate(y, mod + 3 * d, mod + 4 * d, d, total)) return false;
    if (!mm(v.ffn_up_gate, y, static_cast<float*>(d_ug.p), n)) return false;
    if (!cdit::situ_glu_fused(static_cast<const float*>(d_ug.p),
                              static_cast<float*>(d_act.p), f, long(n) * f))
      return false;
    if (!mm(v.ffn_down, static_cast<const float*>(d_act.p),
            static_cast<float*>(d_proj.p), n))
      return false;
    return cdit::gated_add(x, static_cast<const float*>(d_proj.p), mod + 5 * d,
                           d, total);
  }

  // Time embedding: fp64 sinusoid, f32 MLP (Linear -> SiLU -> Linear), all on
  // the host: four tiny matvecs through the same weights.
  std::expected<void, std::string> prepare_modulation(
      float timestep, std::vector<float>& mod_host,
      std::vector<float>& headmod_host) {
    const int64_t dim = cfg.dim;
    const int64_t half = cfg.freq_dim / 2;
    std::vector<float> temb(size_t(cfg.freq_dim));
    for (int64_t i = 0; i < half; ++i) {
      const double freq = std::pow(10000.0, -double(i) / double(half));
      const double phase = double(timestep) * freq;
      temb[size_t(i)] = float(std::cos(phase));
      temb[size_t(half + i)] = float(std::sin(phase));
    }
    std::vector<float> t1(static_cast<size_t>(dim), 0.0f),
        t2(static_cast<size_t>(dim), 0.0f);
    mod_host.assign(size_t(6 * dim), 0.0f);
    headmod_host.assign(size_t(2 * dim), 0.0f);
    if (!quant::cuda::matvec_f32(time0.tensor, temb, t1))
      return std::unexpected("time_embedding.0 matvec failed");
    if (time0.d_bias != nullptr) {
      for (int64_t i = 0; i < dim; ++i) t1[size_t(i)] += time0.bias[size_t(i)];
    }
    for (int64_t i = 0; i < dim; ++i) {
      const float v = t1[size_t(i)];
      t1[size_t(i)] = v * (1.0f / (1.0f + std::exp(-v)));
    }
    if (!quant::cuda::matvec_f32(time2.tensor, t1, t2))
      return std::unexpected("time_embedding.2 matvec failed");
    if (time2.d_bias != nullptr) {
      for (int64_t i = 0; i < dim; ++i) t2[size_t(i)] += time2.bias[size_t(i)];
    }
    if (!quant::cuda::matvec_f32(shared_mod.tensor, t2, mod_host))
      return std::unexpected("shared_block_modulation matvec failed");
    if (shared_mod.d_bias != nullptr) {
      for (int64_t i = 0; i < 6 * dim; ++i)
        mod_host[size_t(i)] += shared_mod.bias[size_t(i)];
    }
    if (!quant::cuda::matvec_f32(head_mod.tensor, t2, headmod_host))
      return std::unexpected("video_head_modulation matvec failed");
    if (head_mod.d_bias != nullptr) {
      for (int64_t i = 0; i < 2 * dim; ++i)
        headmod_host[size_t(i)] += head_mod.bias[size_t(i)];
    }
    return {};
  }

  // 4-axis half-split RoPE tables, host fp64 -> f32, as the reference.
  // Step-invariant: the device copy is kept across forwards keyed by
  // (height, width, text_len, text_len2) and reused while the scratch pointers
  // and their capacity are unchanged. text_len2 > 0 builds the combined table
  // of a CFG-batched forward: the cond table (text_len) followed by the uncond
  // table (text_len2), each segment using its own text_len coordinate.
  std::expected<void, std::string> prepare_rope(int64_t height, int64_t width,
                                                int64_t text_len,
                                                int64_t text_len2) {
    const int64_t hd = cfg.head_dim();
    const int64_t hw = height * width;
    const int64_t cond_tokens = hw + text_len;
    const int64_t tokens =
        text_len2 > 0 ? cond_tokens + hw + text_len2 : cond_tokens;
    const int64_t bands = hd / 8;
    const int64_t stride = hd / 2;
    const size_t rope_bytes = size_t(tokens * stride) * 4;
    const bool licm = licm_enabled();
    RopeCacheEntry* rope_hit = nullptr;
    if (licm) {
      for (RopeCacheEntry& e : rope_cache)
        if (e.valid && e.h == height && e.w == width &&
            e.text_len == text_len && e.text_len2 == text_len2 &&
            e.bytes >= rope_bytes) {
          rope_hit = &e;
          break;
        }
    }
    if (rope_hit == nullptr) {
      RopeCacheEntry& e = rope_cache[rope_cache_next];
      rope_cache_next ^= 1;
      if (licm) {
        if (e.bytes < rope_bytes || e.rcos == nullptr) {
          cdit::device_free(e.rcos);
          cdit::device_free(e.rsin);
          e = RopeCacheEntry{};
          e.rcos = cdit::device_alloc(rope_bytes);
          e.rsin = cdit::device_alloc(rope_bytes);
          if (e.rcos != nullptr && e.rsin != nullptr) e.bytes = rope_bytes;
        }
        if (e.rcos == nullptr || e.rsin == nullptr)
          return fail("rope cache allocation");
      } else {
        if (!d_rcos.ensure(rope_bytes) || !d_rsin.ensure(rope_bytes))
          return fail("rope scratch allocation");
      }
      std::vector<float> rcos(size_t(tokens * stride)),
          rsin(size_t(tokens * stride));
      auto fill_segment = [&](int64_t row_base, int64_t seg_text_len,
                              int64_t seg_tokens) {
        for (int64_t t = 0; t < seg_tokens; ++t) {
          double coord[4] = {0.0, 0.0, 0.0, 0.0};
          if (t < hw) {
            const int64_t ih = t / width, iw = t % width;
            coord[1] = double(seg_text_len);
            coord[2] = double(ih) - double(height - 1) / 2.0;
            coord[3] = double(iw) - double(width - 1) / 2.0;
          } else {
            coord[1] = double(t - hw);
          }
          const int64_t row = row_base + t;
          for (int64_t axis = 0; axis < 4; ++axis) {
            for (int64_t j = 0; j < bands; ++j) {
              const double angle = coord[axis] * double(rope_bands[size_t(j)]);
              rcos[size_t(row * stride + axis * bands + j)] =
                  float(std::cos(angle));
              rsin[size_t(row * stride + axis * bands + j)] =
                  float(std::sin(angle));
            }
          }
        }
      };
      fill_segment(0, text_len, cond_tokens);
      if (text_len2 > 0)
        fill_segment(cond_tokens, text_len2, hw + text_len2);
      void* rp = licm ? e.rcos : d_rcos.p;
      void* sp = licm ? e.rsin : d_rsin.p;
      if (!cdit::upload(rp, rcos.data(), rcos.size() * 4) ||
          !cdit::upload(sp, rsin.data(), rsin.size() * 4))
        return fail("rope upload");
      if (licm) {
        e.valid = true;
        e.h = height;
        e.w = width;
        e.text_len = text_len;
        e.text_len2 = text_len2;
      }
      active_rcos = rp;
      active_rsin = sp;
    } else {
      active_rcos = rope_hit->rcos;
      active_rsin = rope_hit->rsin;
    }
    return {};
  }

  // Text refinement (proj -> bias -> 2 text blocks) is step-invariant for a
  // given conditioning and RoPE offset (the row offset into active_rcos/rsin).
  // Cache up to two device outputs keyed by (text hash, text_len, rope_offset)
  // and copy the result into d_x at `dest_row`.
  std::expected<void, std::string> embed_text_into_x(
      std::span<const float> text, int64_t text_len, int64_t rope_offset,
      int64_t dest_row, bool licm) {
    const int64_t dim = cfg.dim;
    const size_t text_bytes = size_t(text_len * dim) * 4;
    const uint64_t t_hash = licm ? text_hash(text, text_len) : 0;
    TextCacheEntry* hit = nullptr;
    if (licm) {
      for (TextCacheEntry& e : text_cache)
        if (e.valid && e.hash == t_hash && e.text_len == text_len &&
            e.rope_offset == rope_offset && e.bytes == text_bytes) {
          hit = &e;
          break;
        }
    }
    float* dest = static_cast<float*>(d_x.p) + dest_row * dim;
    if (hit != nullptr) {
      if (!cdit::copy_d2d(dest, hit->data, text_bytes))
        return fail("text token copy");
      return {};
    }
    if (!cdit::upload(d_textin.p, text.data(),
                      size_t(text_len * cfg.text_dim) * 4))
      return fail("text input upload");
    if (!mm(text_proj, static_cast<const float*>(d_textin.p),
            static_cast<float*>(d_tx.p), int(text_len)))
      return std::unexpected("text_embedder.proj matmul failed");
    if (!add_bias(text_proj, static_cast<float*>(d_tx.p), int(text_len)))
      return fail("text_embedder.proj bias");
    if (!text_blocks(text_len, rope_offset)) return fail("text blocks");
    if (!cdit::copy_d2d(dest, d_tx.p, text_bytes))
      return fail("text token copy");
    if (licm) {
      TextCacheEntry& e = text_cache[text_cache_next];
      text_cache_next ^= 1;
      if (e.bytes != text_bytes) {
        cdit::device_free(e.data);
        e.data = cdit::device_alloc(text_bytes);
        e.bytes = e.data != nullptr ? text_bytes : 0;
      }
      if (e.data != nullptr && cdit::copy_d2d(e.data, d_tx.p, text_bytes)) {
        e.valid = true;
        e.hash = t_hash;
        e.text_len = text_len;
        e.rope_offset = rope_offset;
      } else {
        e.valid = false;
      }
    }
    return {};
  }

  std::expected<DitSample, std::string> forward(
      std::span<const float> hidden, int64_t height, int64_t width,
      float timestep, std::span<const float> text, int64_t text_len,
      const std::vector<int64_t>& skip_layers) {
    const int64_t dim = cfg.dim;
    const int64_t channels = cfg.latent_channels;
    if (height <= 0 || width <= 0)
      return std::unexpected("forward: bad latent grid");
    if (text_len <= 0) return std::unexpected("forward: empty text sequence");
    const int64_t hw = height * width;
    const int64_t tokens = hw + text_len;
    if (hidden.size() < size_t(channels * hw))
      return std::unexpected("forward: hidden_states shorter than [C][H][W]");
    if (text.size() < size_t(text_len * cfg.text_dim))
      return std::unexpected("forward: encoder_hidden_states too short");
    for (int64_t l : skip_layers) {
      if (l < 0 || l >= cfg.num_layers)
        return std::unexpected("forward: skip_layers out of range");
    }
    if (auto r = ensure_resident(); !r) return std::unexpected(r.error());
    if (!ensure_buffers(tokens, text_len, hw))
      return fail("device scratch allocation");

    std::vector<float> mod_host, headmod_host;
    if (auto r = prepare_modulation(timestep, mod_host, headmod_host); !r)
      return std::unexpected(r.error());
    if (auto r = prepare_rope(height, width, text_len, 0); !r)
      return std::unexpected(r.error());
    const bool licm = licm_enabled();
    if (!cdit::upload(d_mod.p, mod_host.data(), mod_host.size() * 4) ||
        !cdit::upload(d_headmod.p, headmod_host.data(),
                      headmod_host.size() * 4) ||
        !cdit::upload(d_hidden.p, hidden.data(), size_t(channels * hw) * 4))
      return fail("input upload");

    // Video tokens [hw, channels] -> y[0:hw] (a separate buffer: the matmul
    // reads its input while writing x).
    if (!cdit::video_to_tokens(static_cast<const float*>(d_hidden.p),
                               static_cast<float*>(d_y.p), int(channels), int(hw)))
      return fail("video embed transpose");
    if (!mm(video_embedder, static_cast<const float*>(d_y.p),
            static_cast<float*>(d_x.p), int(hw)))
      return std::unexpected("video_embedder matmul failed");
    if (!add_bias(video_embedder, static_cast<float*>(d_x.p), int(hw)))
      return fail("video_embedder bias");

    if (auto r = embed_text_into_x(text, text_len, hw, hw, licm); !r)
      return std::unexpected(r.error());

    if (clo_enabled()) {
      std::vector<int64_t> skips;
      for (int64_t l : skip_layers)
        if (l >= 0 && l < cfg.num_layers &&
            std::find(skips.begin(), skips.end(), l) == skips.end())
          skips.push_back(l);
      std::sort(skips.begin(), skips.end());
      int slot = -1;
      for (int i = 0; i < kCloSlots; ++i) {
        CloState& c = clo_slots[i];
        if (c.built && !c.cfg_batch && c.h == height && c.w == width &&
            c.text_len == text_len && c.skips == skips) {
          slot = i;
          break;
        }
      }
      if (slot < 0) {
        slot = clo_next;
        clo_next = (clo_next + 1) % kCloSlots;
        if (auto r = clo_build(clo_slots[slot], height, width, text_len, skips);
            !r)
          return std::unexpected(r.error());
      }
      CloState& clo = clo_slots[slot];
      if (auto r = ensure_workspace(); !r) return std::unexpected(r.error());
      const StepCacheTier tier = step_cache_tier();
      const bool liteca_mode = step_cache_is_liteca(tier);
      const int64_t lk = liteca_k_from_env();
      const size_t residual_elements = size_t(clo.residual_elements);
      const bool cache_ctx =
          tier != StepCacheTier::Off && step_index >= 0 && step_total >= 1 &&
          clo.final_begin > 0 && clo.residual_class >= 0 &&
          residual_elements == size_t(tokens) * size_t(dim);
      std::vector<float> gate_cur;
      if (cache_ctx && liteca_mode) liteca_gate_vector(mod_host, gate_cur);
      bool step_skip = false;
      StepSlot* slotp = nullptr;
      if (cache_ctx) {
        slotp = find_step_slot(false, height, width, text_len, 0,
                               text_hash(text, text_len), dim, 0, tokens,
                               skips);
        step_scratch_xin.resize(residual_elements);
        if (!cdit::download(step_scratch_xin.data(), d_x.p,
                            residual_elements * 4))
          return fail("step cache input download");
        double rel = 0.0;
        if (slotp->have_prev && slotp->xin_prev.size() == residual_elements)
          rel = rel_l1(step_scratch_xin.data(), slotp->xin_prev.data(),
                       residual_elements);
        const double cand = slotp->acc + rel;
        const bool middle = step_index >= 2 && step_index < step_total - 2;
        const double thr = step_cache_threshold(tier);
        double rel_gate = 1.0;
        if (liteca_mode && slotp->liteca.have_anchor &&
            slotp->liteca.gate.size() == size_t(dim))
          rel_gate = rel_l1(gate_cur.data(), slotp->liteca.gate.data(),
                            size_t(dim));
        const int64_t max_age = step_cache_max_age(tier);
        const bool ready =
            liteca_mode
                ? (slotp->liteca.have_anchor && slotp->d_liteca_ready &&
                   slotp->d_liteca_k == lk)
                : (slotp->have_delta &&
                   slotp->delta.size() == residual_elements);
        const bool skip_ok =
            middle && ready && cand < thr &&
            (!liteca_mode ||
             (rel_gate < thr && slotp->liteca.age < max_age));
        if (skip_ok) {
          step_skip = true;
          slotp->acc = cand;
          if (liteca_mode) slotp->liteca.age += 1;
        } else {
          slotp->acc = 0.0;
        }
        std::fprintf(stderr,
                     "[moss.step_cache] step=%lld/%lld branch=cond "
                     "rel=%.6f acc=%.6f threshold=%.4f action=%s "
                     "rel_gate=%.6f age=%lld\n",
                     (long long)step_index, (long long)step_total, rel, cand,
                     thr, step_skip ? "skip" : "full", rel_gate,
                     liteca_mode ? (long long)slotp->liteca.age
                                 : (long long)0);
        slotp->xin_prev.swap(step_scratch_xin);
        slotp->have_prev = true;
      }
      if (liteca_mode && step_skip) {
        void* residual = clo_buf_ptr(clo, clo.residual_class);
        if (residual == nullptr)
          return std::unexpected("MOSS liteca: residual buffer missing");
        if (reconstruct_liteca_device(*slotp, gate_cur.data(), dim, residual,
                                      int64_t(residual_elements))) {
          if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                         clo.nodes.size(), tokens);
              !r)
            return std::unexpected(r.error());
        } else {
          std::fprintf(stderr,
                       "sonicboom: moss.liteca reconstruction failed step=%lld "
                       "branch=cond; running the full block stack\n",
                       (long long)step_index);
          LitecaCapture cap;
          auto cr = prepare_liteca_capture(clo, clo.residual_elements, lk, cap);
          if (cr) {
            if (auto r = clo_forward_range(clo, 0, size_t(clo.final_begin),
                                           tokens, &cap);
                !r)
              return std::unexpected(r.error());
            if (cap.next == int(lk))
              commit_liteca_anchor(*slotp, cap, 0, slotp->xin_prev.data(),
                                   int64_t(residual_elements), dim,
                                   gate_cur.data(), lk, "cond");
          } else {
            release_liteca_device(*slotp);
            slotp->liteca.reset(lk);
            if (auto r = clo_forward_range(clo, 0, size_t(clo.final_begin),
                                           tokens);
                !r)
              return std::unexpected(r.error());
          }
          if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                         clo.nodes.size(), tokens);
              !r)
            return std::unexpected(r.error());
        }
      } else if (liteca_mode && slotp != nullptr) {
        LitecaCapture cap;
        auto cr = prepare_liteca_capture(clo, clo.residual_elements, lk, cap);
        if (!cr) {
          std::fprintf(stderr,
                       "sonicboom: moss.liteca %s; step cache disabled\n",
                       cr.error().c_str());
          release_liteca_device(*slotp);
          slotp->liteca.reset(lk);
          if (auto r = clo_forward(clo, tokens); !r)
            return std::unexpected(r.error());
        } else {
          if (auto r = clo_forward_range(clo, 0, size_t(clo.final_begin),
                                         tokens, &cap);
              !r)
            return std::unexpected(r.error());
          if (cap.next == int(lk))
            commit_liteca_anchor(*slotp, cap, 0, slotp->xin_prev.data(),
                                 int64_t(residual_elements), dim,
                                 gate_cur.data(), lk, "cond");
          if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                         clo.nodes.size(), tokens);
              !r)
            return std::unexpected(r.error());
        }
      } else if (step_skip) {
        step_scratch_xafter.resize(residual_elements);
        for (size_t i = 0; i < residual_elements; ++i)
          step_scratch_xafter[i] = slotp->xin_prev[i] + slotp->delta[i];
        void* residual = clo_buf_ptr(clo, clo.residual_class);
        if (residual == nullptr)
          return std::unexpected("MOSS step cache: residual buffer missing");
        if (!cdit::upload(residual, step_scratch_xafter.data(),
                          residual_elements * 4))
          return fail("step cache residual upload");
        if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                       clo.nodes.size(), tokens);
            !r)
          return std::unexpected(r.error());
      } else if (slotp != nullptr) {
        if (auto r = clo_forward_range(clo, 0, size_t(clo.final_begin),
                                       tokens);
            !r)
          return std::unexpected(r.error());
        void* residual = clo_buf_ptr(clo, clo.residual_class);
        if (residual == nullptr)
          return std::unexpected("MOSS step cache: residual buffer missing");
        step_scratch_xafter.resize(residual_elements);
        if (!cdit::download(step_scratch_xafter.data(), residual,
                            residual_elements * 4))
          return fail("step cache residual download");
        slotp->delta.resize(residual_elements);
        for (size_t i = 0; i < residual_elements; ++i)
          slotp->delta[i] = step_scratch_xafter[i] - slotp->xin_prev[i];
        slotp->have_delta = true;
        if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                       clo.nodes.size(), tokens);
            !r)
          return std::unexpected(r.error());
      } else {
        if (auto r = clo_forward(clo, tokens); !r)
          return std::unexpected(r.error());
      }
      DitSample sample;
      sample.height = height;
      sample.width = width;
      sample.values.resize(size_t(channels * hw));
      if (!cdit::tokens_to_video(
              static_cast<const float*>(
                  clo_buf_ptr(clo, clo.output_class)),
              static_cast<float*>(d_hidden.p), int(channels), int(hw)))
        return fail("latent transpose");
      if (!cdit::download(sample.values.data(), d_hidden.p,
                          sample.values.size() * 4))
        return fail("latent download");
      return sample;
    }

    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const bool skip =
          std::find(skip_layers.begin(), skip_layers.end(), l) != skip_layers.end();
      if (!skip && !video_block(l, tokens)) return fail("video block");
    }

    if (!cdit::rms_norm_rows(static_cast<const float*>(d_x.p),
                             static_cast<const float*>(d_final_norm), kRmsEps,
                             static_cast<float*>(d_y.p), int(dim), hw))
      return fail("final norm");
    if (!cdit::modulate(static_cast<float*>(d_y.p),
                        static_cast<const float*>(d_headmod.p),
                        static_cast<const float*>(d_headmod.p) + dim, int(dim),
                        long(hw * dim)))
      return fail("final modulation");
    if (!mm(final_linear, static_cast<const float*>(d_y.p),
            static_cast<float*>(d_out.p), int(hw)))
      return std::unexpected("final_linear_video matmul failed");

    DitSample sample;
    sample.height = height;
    sample.width = width;
    sample.values.resize(size_t(channels * hw));
    if (!cdit::tokens_to_video(static_cast<const float*>(d_out.p),
                               static_cast<float*>(d_hidden.p), int(channels),
                               int(hw)))
      return fail("latent transpose");
    if (!cdit::download(sample.values.data(), d_hidden.p, sample.values.size() * 4))
      return fail("latent download");
    return sample;
  }

  std::expected<DitCfgSample, std::string> forward_cfg(
      std::span<const float> hidden, int64_t height, int64_t width,
      float timestep, std::span<const float> cond_text, int64_t cond_len,
      std::span<const float> uncond_text, int64_t uncond_len,
      const std::vector<int64_t>& uncond_skip_layers) {
    const int64_t dim = cfg.dim;
    const int64_t channels = cfg.latent_channels;
    if (height <= 0 || width <= 0)
      return std::unexpected("forward_cfg: bad latent grid");
    if (cond_len <= 0 || uncond_len <= 0)
      return std::unexpected("forward_cfg: empty text sequence");
    const int64_t hw = height * width;
    const int64_t cond_tokens = hw + cond_len;
    const int64_t uncond_tokens = hw + uncond_len;
    const int64_t total_tokens = cond_tokens + uncond_tokens;
    if (hidden.size() < size_t(channels * hw))
      return std::unexpected(
          "forward_cfg: hidden_states shorter than [C][H][W]");
    if (cond_text.size() < size_t(cond_len * cfg.text_dim) ||
        uncond_text.size() < size_t(uncond_len * cfg.text_dim))
      return std::unexpected("forward_cfg: encoder_hidden_states too short");
    std::vector<int64_t> skips;
    for (int64_t l : uncond_skip_layers) {
      if (l < 0 || l >= cfg.num_layers)
        return std::unexpected("forward_cfg: uncond_skip_layers out of range");
      if (std::find(skips.begin(), skips.end(), l) == skips.end())
        skips.push_back(l);
    }
    std::sort(skips.begin(), skips.end());
    static const std::vector<int64_t> kNoSkip;

    auto sequential = [&]() -> std::expected<DitCfgSample, std::string> {
      auto c = forward(hidden, height, width, timestep, cond_text, cond_len,
                       kNoSkip);
      if (!c) return std::unexpected(c.error());
      auto u = forward(hidden, height, width, timestep, uncond_text,
                       uncond_len, uncond_skip_layers);
      if (!u) return std::unexpected(u.error());
      DitCfgSample out;
      out.cond = std::move(*c);
      out.uncond = std::move(*u);
      out.batched = false;
      return out;
    };

    if (!cfg_batch_enabled() || !clo_enabled()) return sequential();
    if (cfg_denied.set && cfg_denied.h == height && cfg_denied.w == width &&
        cfg_denied.cond_len == cond_len &&
        cfg_denied.uncond_len == uncond_len && cfg_denied.skips == skips) {
      uint64_t free_now = 0;
      if (!planner::device::free_bytes(&free_now) ||
          free_now <= cfg_denied.free_at + (uint64_t(64) << 20))
        return sequential();
      cfg_denied = CfgDenied{};
    }

    if (auto r = ensure_resident(); !r) return std::unexpected(r.error());
    if (!ensure_buffers(total_tokens, std::max(cond_len, uncond_len), hw))
      return fail("device scratch allocation");

    std::vector<float> mod_host, headmod_host;
    if (auto r = prepare_modulation(timestep, mod_host, headmod_host); !r)
      return std::unexpected(r.error());
    if (auto r = prepare_rope(height, width, cond_len, uncond_len); !r)
      return std::unexpected(r.error());
    const bool licm = licm_enabled();
    if (!cdit::upload(d_mod.p, mod_host.data(), mod_host.size() * 4) ||
        !cdit::upload(d_headmod.p, headmod_host.data(),
                      headmod_host.size() * 4) ||
        !cdit::upload(d_hidden.p, hidden.data(), size_t(channels * hw) * 4))
      return fail("input upload");

    if (!cdit::video_to_tokens(static_cast<const float*>(d_hidden.p),
                               static_cast<float*>(d_y.p), int(channels), int(hw)))
      return fail("video embed transpose");
    float* x = static_cast<float*>(d_x.p);
    if (!mm(video_embedder, static_cast<const float*>(d_y.p), x, int(hw)) ||
        !add_bias(video_embedder, x, int(hw)) ||
        !mm(video_embedder, static_cast<const float*>(d_y.p),
            x + cond_tokens * dim, int(hw)) ||
        !add_bias(video_embedder, x + cond_tokens * dim, int(hw)))
      return std::unexpected("video_embedder matmul failed");

    if (auto r = embed_text_into_x(cond_text, cond_len, hw, hw, licm); !r)
      return std::unexpected(r.error());
    if (auto r = embed_text_into_x(uncond_text, uncond_len,
                                   cond_tokens + hw, cond_tokens + hw, licm);
        !r)
      return std::unexpected(r.error());

    int slot = -1;
    for (int i = 0; i < kCloSlots; ++i) {
      CloState& c = clo_slots[i];
      if (c.built && c.cfg_batch && c.h == height && c.w == width &&
          c.text_len == cond_len && c.text_len2 == uncond_len &&
          c.skips == skips) {
        slot = i;
        break;
      }
    }
    if (slot < 0) {
      slot = clo_next;
      clo_next = (clo_next + 1) % kCloSlots;
      bool denied = false;
      if (auto r = clo_build_cfg(clo_slots[slot], height, width, cond_len,
                                 uncond_len, skips, &denied);
          !r)
        return std::unexpected(r.error());
      if (denied) {
        uint64_t free_now = 0;
        (void)planner::device::free_bytes(&free_now);
        cfg_denied = CfgDenied{true, height, width, cond_len, uncond_len,
                               skips, free_now};
        return sequential();
      }
    }
    CloState& clo = clo_slots[slot];
    if (auto r = ensure_workspace(); !r) return std::unexpected(r.error());
    const StepCacheTier tier = step_cache_tier();
    const bool liteca_mode = step_cache_is_liteca(tier);
    const int64_t lk = liteca_k_from_env();
    const size_t total_elements = size_t(total_tokens) * size_t(dim);
    const size_t cond_elems = size_t(cond_tokens) * size_t(dim);
    const size_t uncond_elems = size_t(uncond_tokens) * size_t(dim);
    const bool cache_ctx =
        tier != StepCacheTier::Off && step_index >= 0 && step_total >= 1 &&
        clo.final_begin > 0 && clo.residual_class >= 0 &&
        clo.residual_elements == uint64_t(total_elements);
    std::vector<float> gate_cur;
    if (cache_ctx && liteca_mode) liteca_gate_vector(mod_host, gate_cur);
    bool step_skip = false;
    StepSlot* cond_slot = nullptr;
    StepSlot* uncond_slot = nullptr;
    if (cache_ctx) {
      cond_slot = find_step_slot(true, height, width, cond_len, uncond_len, 0,
                                 dim, 0, cond_tokens, skips);
      uncond_slot = find_step_slot(true, height, width, cond_len, uncond_len,
                                   0, dim, cond_tokens, uncond_tokens, skips);
      step_scratch_xin.resize(total_elements);
      if (!cdit::download(step_scratch_xin.data(), d_x.p,
                          total_elements * 4))
        return fail("step cache input download");
      double rel_c = 0.0, rel_u = 0.0;
      if (cond_slot->have_prev && cond_slot->xin_prev.size() == cond_elems)
        rel_c = rel_l1(step_scratch_xin.data(), cond_slot->xin_prev.data(),
                       cond_elems);
      if (uncond_slot->have_prev &&
          uncond_slot->xin_prev.size() == uncond_elems)
        rel_u = rel_l1(step_scratch_xin.data() + cond_elems,
                       uncond_slot->xin_prev.data(), uncond_elems);
      const double cand_c = cond_slot->acc + rel_c;
      const double cand_u = uncond_slot->acc + rel_u;
      const bool middle = step_index >= 2 && step_index < step_total - 2;
      const double thr = step_cache_threshold(tier);
      double rel_gate = 1.0;
      if (liteca_mode && cond_slot->liteca.have_anchor &&
          cond_slot->liteca.gate.size() == size_t(dim))
        rel_gate = rel_l1(gate_cur.data(), cond_slot->liteca.gate.data(),
                          size_t(dim));
      const int64_t max_age = step_cache_max_age(tier);
      const bool ready =
          liteca_mode
              ? (cond_slot->liteca.have_anchor && cond_slot->d_liteca_ready &&
                 cond_slot->d_liteca_k == lk &&
                 uncond_slot->liteca.have_anchor &&
                 uncond_slot->d_liteca_ready && uncond_slot->d_liteca_k == lk)
              : (cond_slot->have_delta &&
                 cond_slot->delta.size() == cond_elems &&
                 uncond_slot->have_delta &&
                 uncond_slot->delta.size() == uncond_elems);
      const bool skip_ok =
          middle && ready && cand_c < thr && cand_u < thr &&
          (!liteca_mode ||
           (rel_gate < thr && cond_slot->liteca.age < max_age &&
            uncond_slot->liteca.age < max_age));
      if (skip_ok) {
        step_skip = true;
        cond_slot->acc = cand_c;
        uncond_slot->acc = cand_u;
        if (liteca_mode) {
          cond_slot->liteca.age += 1;
          uncond_slot->liteca.age += 1;
        }
      } else {
        cond_slot->acc = 0.0;
        uncond_slot->acc = 0.0;
      }
      std::fprintf(stderr,
                   "[moss.step_cache] step=%lld/%lld branch=cfg "
                   "rel_cond=%.6f rel_uncond=%.6f acc_cond=%.6f "
                   "acc_uncond=%.6f threshold=%.4f action=%s "
                   "rel_gate=%.6f age=%lld\n",
                   (long long)step_index, (long long)step_total, rel_c, rel_u,
                   cand_c, cand_u, thr, step_skip ? "skip" : "full", rel_gate,
                   liteca_mode ? (long long)cond_slot->liteca.age : (long long)0);
      cond_slot->xin_prev.assign(step_scratch_xin.begin(),
                                 step_scratch_xin.begin() + cond_elems);
      uncond_slot->xin_prev.assign(step_scratch_xin.begin() + cond_elems,
                                   step_scratch_xin.end());
      cond_slot->have_prev = true;
      uncond_slot->have_prev = true;
    }
    bool liteca_skip_done = false;
    if (liteca_mode && step_skip) {
      void* residual = clo_buf_ptr(clo, clo.residual_class);
      if (residual == nullptr)
        return std::unexpected("MOSS liteca: residual buffer missing");
      const bool ok =
          reconstruct_liteca_device(*cond_slot, gate_cur.data(), dim, residual,
                                    int64_t(cond_elems)) &&
          reconstruct_liteca_device(*uncond_slot, gate_cur.data(), dim,
                                    static_cast<float*>(residual) + cond_elems,
                                    int64_t(uncond_elems));
      if (ok) {
        if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                       clo.nodes.size(), total_tokens);
            !r)
          return std::unexpected(r.error());
        liteca_skip_done = true;
      } else {
        std::fprintf(stderr,
                     "sonicboom: moss.liteca reconstruction failed step=%lld "
                     "branch=cfg; running the full block stack\n",
                     (long long)step_index);
      }
    }
    if (liteca_mode) {
      if (!liteca_skip_done) {
        if (cond_slot != nullptr) {
          LitecaCapture cap;
          auto cr = prepare_liteca_capture(clo, clo.residual_elements, lk, cap);
          if (!cr) {
            std::fprintf(stderr,
                         "sonicboom: moss.liteca %s; step cache disabled\n",
                         cr.error().c_str());
            release_liteca_device(*cond_slot);
            release_liteca_device(*uncond_slot);
            cond_slot->liteca.reset(lk);
            uncond_slot->liteca.reset(lk);
            if (auto r = clo_forward(clo, total_tokens); !r)
              return std::unexpected(r.error());
          } else {
            if (auto r = clo_forward_range(clo, 0, size_t(clo.final_begin),
                                           total_tokens, &cap);
                !r)
              return std::unexpected(r.error());
            if (cap.next == int(lk)) {
              commit_liteca_anchor(*cond_slot, cap, 0,
                                   cond_slot->xin_prev.data(),
                                   int64_t(cond_elems), dim, gate_cur.data(),
                                   lk, "cond");
              commit_liteca_anchor(*uncond_slot, cap, int64_t(cond_elems),
                                   uncond_slot->xin_prev.data(),
                                   int64_t(uncond_elems), dim,
                                   gate_cur.data(), lk, "uncond");
            }
            if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                           clo.nodes.size(), total_tokens);
                !r)
              return std::unexpected(r.error());
          }
        } else {
          if (auto r = clo_forward(clo, total_tokens); !r)
            return std::unexpected(r.error());
        }
      }
    } else if (step_skip) {
      step_scratch_xafter.resize(total_elements);
      for (size_t i = 0; i < cond_elems; ++i)
        step_scratch_xafter[i] = cond_slot->xin_prev[i] + cond_slot->delta[i];
      for (size_t i = 0; i < uncond_elems; ++i)
        step_scratch_xafter[cond_elems + i] =
            uncond_slot->xin_prev[i] + uncond_slot->delta[i];
      void* residual = clo_buf_ptr(clo, clo.residual_class);
      if (residual == nullptr)
        return std::unexpected("MOSS step cache: residual buffer missing");
      if (!cdit::upload(residual, step_scratch_xafter.data(),
                        total_elements * 4))
        return fail("step cache residual upload");
      if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                     clo.nodes.size(), total_tokens);
          !r)
        return std::unexpected(r.error());
    } else if (cond_slot != nullptr) {
      if (auto r = clo_forward_range(clo, 0, size_t(clo.final_begin),
                                     total_tokens);
          !r)
        return std::unexpected(r.error());
      void* residual = clo_buf_ptr(clo, clo.residual_class);
      if (residual == nullptr)
        return std::unexpected("MOSS step cache: residual buffer missing");
      step_scratch_xafter.resize(total_elements);
      if (!cdit::download(step_scratch_xafter.data(), residual,
                          total_elements * 4))
        return fail("step cache residual download");
      cond_slot->delta.resize(cond_elems);
      for (size_t i = 0; i < cond_elems; ++i)
        cond_slot->delta[i] =
            step_scratch_xafter[i] - cond_slot->xin_prev[i];
      uncond_slot->delta.resize(uncond_elems);
      for (size_t i = 0; i < uncond_elems; ++i)
        uncond_slot->delta[i] =
            step_scratch_xafter[cond_elems + i] - uncond_slot->xin_prev[i];
      cond_slot->have_delta = true;
      uncond_slot->have_delta = true;
      if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                     clo.nodes.size(), total_tokens);
          !r)
        return std::unexpected(r.error());
    } else {
      if (auto r = clo_forward(clo, total_tokens); !r)
        return std::unexpected(r.error());
    }
    const float* op =
        static_cast<const float*>(clo_buf_ptr(clo, clo.output_class));
    DitCfgSample out;
    out.cond.height = height;
    out.cond.width = width;
    out.cond.values.resize(size_t(channels * hw));
    out.uncond.height = height;
    out.uncond.width = width;
    out.uncond.values.resize(size_t(channels * hw));
    if (!cdit::tokens_to_video(op, static_cast<float*>(d_hidden.p),
                               int(channels), int(hw)))
      return fail("latent transpose");
    if (!cdit::download(out.cond.values.data(), d_hidden.p,
                        out.cond.values.size() * 4))
      return fail("latent download");
    if (!cdit::tokens_to_video(op + hw * channels,
                               static_cast<float*>(d_hidden.p), int(channels),
                               int(hw)))
      return fail("latent transpose");
    if (!cdit::download(out.uncond.values.data(), d_hidden.p,
                        out.uncond.values.size() * 4))
      return fail("latent download");
    out.batched = true;
    return out;
  }

  ~Impl() {
    reset_step_slots();
    clo_release();
    clear_text_cache();
    clear_rope_cache();
    for (Task& t : tasks) {
      if (t.dst->loaded) quant::cuda::unregister_weight_device(t.dst->tensor);
    }
    for (QMat* p : {&time0, &time2, &shared_mod, &head_mod, &video_embedder,
                    &text_proj, &final_linear}) {
      cdit::device_free(p->d_bias);
    }
    for (VideoLayer& v : layers) {
      for (QMat* p : {&v.q, &v.k, &v.v, &v.o, &v.ffn_up_gate, &v.ffn_down})
        cdit::device_free(p->d_bias);
      for (void* p : {v.d_norm1, v.d_norm2, v.d_qn, v.d_kn})
        cdit::device_free(p);
    }
    for (TextLayer& t : text_layers) {
      for (QMat* p : {&t.qkv, &t.proj, &t.ffn_up, &t.ffn_gate, &t.ffn_down})
        cdit::device_free(p->d_bias);
      for (void* p : {t.d_norm1, t.d_norm2, t.d_qn, t.d_kn})
        cdit::device_free(p);
    }
    cdit::device_free(d_final_norm);
  }
};

bool dit_cuda_available() noexcept { return cdit::device_available(); }

std::expected<std::unique_ptr<CudaDiffusionTransformer>, std::string>
CudaDiffusionTransformer::load(const std::filesystem::path& dir,
                               const std::vector<MossLoraSpec>& loras) {
  if (!dit_cuda_available()) return std::unexpected("CUDA is not available");
  auto impl = std::unique_ptr<Impl>(new Impl());
  if (auto r = impl->load_config(dir); !r) return std::unexpected(r.error());

  auto reader = safetensors::ShardedReader::load(
      dir / "diffusion_pytorch_model.safetensors.index.json");
  if (!reader) return std::unexpected("safetensors: " + reader.error().message);
  impl->reader = std::make_unique<safetensors::ShardedReader>(std::move(*reader));
  impl->plan_tasks();
  for (const MossLoraSpec& spec : loras) {
    auto adapter = load_moss_lora(spec.path, spec.scale, impl->cfg);
    if (!adapter) return std::unexpected(adapter.error());
    impl->loras.push_back(std::move(*adapter));
  }
  impl->lora_active = moss_lora_has_effect(impl->loras);
  // Report the quantized storage the object actually holds, not the
  // checkpoint's bf16 size: per-task block bytes plus f32 biases.
  for (const auto& t : impl->tasks) {
    impl->weight_bytes += int64_t(t.expected_bytes());
    if (t.has_bias) impl->weight_bytes += int64_t(t.rows * 4);
  }
  std::fprintf(stderr, "sonicboom: moss.dit quant=%s body_bytes=%.2f GiB\n",
               quant::quant_type_info(impl->body_quant)->name,
               double(impl->weight_bytes) / (1024.0 * 1024.0 * 1024.0));
  if (auto r = impl->load_norms(); !r) return std::unexpected(r.error());

  void* up = cdit::stream_create();
  if (up == nullptr) return std::unexpected("could not create upload stream");
  std::expected<void, std::string> r =
      env_is("SONICBOOM_MOSS_LOAD", "mmap") ? impl->load_weights_mmap(up)
                                           : impl->load_weights_pread(up);
  cdit::stream_destroy(up);
  if (!r) return std::unexpected(r.error());
  return std::unique_ptr<CudaDiffusionTransformer>(
      new CudaDiffusionTransformer(std::move(impl)));
}

CudaDiffusionTransformer::CudaDiffusionTransformer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CudaDiffusionTransformer::~CudaDiffusionTransformer() = default;

const DitConfig& CudaDiffusionTransformer::config() const noexcept {
  return impl_->cfg;
}

int64_t CudaDiffusionTransformer::weight_bytes() const noexcept {
  return impl_->weight_bytes;
}

void CudaDiffusionTransformer::release_device() { impl_->release_device(); }
void CudaDiffusionTransformer::release_workspace() {
  impl_->release_workspace();
}
bool CudaDiffusionTransformer::device_resident() const noexcept {
  return impl_->weights_resident;
}
std::expected<void, std::string>
CudaDiffusionTransformer::ensure_device_resident() {
  return impl_->ensure_resident();
}

std::expected<DitSample, std::string> CudaDiffusionTransformer::forward(
    std::span<const float> hidden, int64_t height, int64_t width, float timestep,
    std::span<const float> text, int64_t text_len,
    const std::vector<int64_t>& skip_layers) {
  return impl_->forward(hidden, height, width, timestep, text, text_len,
                        skip_layers);
}

std::expected<DitCfgSample, std::string> CudaDiffusionTransformer::forward_cfg(
    std::span<const float> hidden, int64_t height, int64_t width, float timestep,
    std::span<const float> cond_text, int64_t cond_len,
    std::span<const float> uncond_text, int64_t uncond_len,
    const std::vector<int64_t>& uncond_skip_layers) {
  return impl_->forward_cfg(hidden, height, width, timestep, cond_text,
                            cond_len, uncond_text, uncond_len,
                            uncond_skip_layers);
}

void CudaDiffusionTransformer::set_step(int64_t index, int64_t total_steps) {
  impl_->set_step(index, total_steps);
}

}  // namespace sonicboom::moss
