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

// Host side of the Wan2.2 TI2V-5B CUDA DiT: weight loading (F32 safetensors,
// pread with two pinned staging buffers or mmap), quantization at load (Q8_0
// for the small time/text/patch/head layers; Q8_0 or Q4_K for the 30 body
// blocks, selected by SONICBOOM_WAN_QUANT), and the forward orchestration.
//
// Two forward routes compute the same graph:
//   * Boom IR Forward plan (SONICBOOM_WAN_CLO=1, default): the Wan plan
//     (wan_dit_plan.cpp) executed by a small CLO interpreter over a shared
//     activation arena;
//   * hand-written C++ loop (SONICBOOM_WAN_CLO=0) for A/B and numeric checks.
// Cross-step LICM (SONICBOOM_WAN_LICM=0 disables) caches the 3D RoPE tables
// and the projected text conditioning across denoising steps.

#include <sonicboom/model/wan_dit_cuda.h>

#include <sonicboom/dtype.h>
#include <sonicboom/gguf/reader.h>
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
#include "wan_dit_kernels.h"
#include "wan_dit_plan.h"
#include "weight_cache.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace weight_cache = sonicboom::model::weight_cache;

namespace sonicboom::wan {
namespace {

namespace cdit = cuda_dit;

float f16_bits_to_f32(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int e = -14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3ffu;
      bits = sign | (uint32_t(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | (uint32_t(exp - 15 + 127) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

std::string shape_string(std::span<const uint64_t> shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(shape[i]);
  }
  s += "]";
  return s;
}

std::expected<std::string, std::string> read_text(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return std::unexpected("cannot open " + p.string());
  std::stringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof()) return std::unexpected("cannot read " + p.string());
  return ss.str();
}

bool env_is(const char* name, const char* value) {
  const char* got = std::getenv(name);
  return got != nullptr && std::strcmp(got, value) == 0;
}

bool licm_enabled() {
  const char* env = std::getenv("SONICBOOM_WAN_LICM");
  if (env == nullptr || *env == '\0') return true;
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
           std::strcmp(env, "false") == 0);
}

bool clo_enabled() {
  const char* env = std::getenv("SONICBOOM_WAN_CLO");
  if (env == nullptr || *env == '\0') return true;
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
           std::strcmp(env, "false") == 0);
}

// CFG batching (cond+uncond merged into one batch=2 forward). Default auto:
// requested unless disabled, and the batched plan falls back to sequential
// when the device budget cannot hold its arena.
bool cfg_batch_requested() {
  const char* env = std::getenv("SONICBOOM_WAN_CFG_BATCH");
  if (env == nullptr || *env == '\0') return true;
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
           std::strcmp(env, "false") == 0);
}

enum class StepCacheTier { Off, Balanced, Fast };

StepCacheTier step_cache_tier() {
  const char* env = std::getenv("SONICBOOM_WAN_STEP_CACHE");
  if (env == nullptr || *env == '\0') return StepCacheTier::Off;
  if (std::strcmp(env, "balanced") == 0) return StepCacheTier::Balanced;
  if (std::strcmp(env, "fast") == 0) return StepCacheTier::Fast;
  return StepCacheTier::Off;
}

double step_cache_threshold(StepCacheTier tier) {
  switch (tier) {
    case StepCacheTier::Balanced: return 0.20;
    case StepCacheTier::Fast: return 0.35;
    default: return 0.0;
  }
}

int64_t step_cache_max_age(StepCacheTier tier) {
  switch (tier) {
    case StepCacheTier::Balanced: return 1;
    case StepCacheTier::Fast: return 2;
    default: return 0;
  }
}

double rel_l1(const float* a, const float* b, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double x = double(a[i]);
    const double y = double(b[i]);
    num += std::fabs(x - y);
    den += std::fabs(y);
  }
  return den > 0.0 ? num / den : (num > 0.0 ? 1.0 : 0.0);
}

uint64_t floats_hash(std::span<const float> v, int64_t rows) {
  uint64_t h = 1469598103934665603ull;
  const auto* bytes = reinterpret_cast<const unsigned char*>(v.data());
  const size_t n = v.size() * sizeof(float);
  for (size_t i = 0; i < n; ++i) {
    h ^= uint64_t(bytes[i]);
    h *= 1099511628211ull;
  }
  h ^= uint64_t(rows);
  h *= 1099511628211ull;
  return h;
}

// Body-quant format selected by SONICBOOM_WAN_QUANT: q8_0 (default) or q4_k.
// Only the 30 DiT blocks' projections use it; the small/sensitive time, text,
// patch and head layers stay Q8_0.
quant::QuantType body_quant_from_env() {
  const char* env = std::getenv("SONICBOOM_WAN_QUANT");
  if (env == nullptr || *env == '\0') return quant::QuantType::Q8_0;
  if (std::strcmp(env, "q4_k") == 0) return quant::QuantType::Q4_K;
  if (std::strcmp(env, "q8_0") != 0)
    std::fprintf(stderr,
                 "sonicboom: SONICBOOM_WAN_QUANT=%s is not q8_0|q4_k; "
                 "using q8_0\n",
                 env);
  return quant::QuantType::Q8_0;
}

uint64_t row_bytes_for(quant::QuantType qt, uint64_t cols) {
  const auto* info = quant::quant_type_info(qt);
  if (info == nullptr || info->block_size == 0) return 0;
  return (cols / info->block_size) * info->bytes_per_block;
}

std::string_view cache_tag_for(quant::QuantType body) {
  switch (body) {
    case quant::QuantType::Q4_K:
      return "q4_k-v1";
    default:
      return weight_cache::kFormatTag;
  }
}

// Convert a row range of an F32 matrix to the task's quant format. Row ranges
// are disjoint, so conversion fans out across cores with no synchronization.
void convert_rows_f32(quant::QuantType qt, const float* src,
                      uint64_t src_cols, uint64_t cols, std::byte* dst,
                      uint64_t begin, uint64_t end) {
  const uint64_t row_bytes = row_bytes_for(qt, cols);
  std::vector<float> padded;
  if (src_cols != cols) padded.resize(size_t(cols), 0.0f);
  for (uint64_t r = begin; r < end; ++r) {
    const float* in = src + r * src_cols;
    if (src_cols != cols) {
      std::copy_n(in, size_t(src_cols), padded.data());
      in = padded.data();
    }
    std::byte* out = dst + r * row_bytes;
    switch (qt) {
      case quant::QuantType::Q4_K:
        quant::quantize_f32_to_q4_k_into(
            in, cols, reinterpret_cast<uint8_t*>(out));
        break;
      default:
        quant::ggml_derived::quantize_q8_0(
            in, cols,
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

// One operand / result slot of a compiled Wan DiT CLO node.
enum class CloKind {
  Buffer, X, Context, Rcos, Rsin,
  Qn, Kn, CaQn, CaKn, Norm3W, Norm3B,
  Shift1, Scale1, Gate1, Shift2, Scale2, Gate2,
  HeadShift, HeadScale,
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
  int64_t kv_rows = 0;
  int64_t groups = 0;
  int64_t group_split = 0;
  double eps = 0.0;
  double scale = 0.0;
  bool mmq_q8 = false;
  bool mmq_ds4 = false;
};

}  // namespace

struct CudaWanDiffusionTransformer::Impl {
  WanDitConfig cfg;
  std::unique_ptr<safetensors::ShardedReader> reader;
  const WanLoraAdapter* lora = nullptr;
  size_t lora_applied = 0;
  int64_t weight_bytes = 0;

  // --- A14B GGUF layer streaming ------------------------------------------
  bool streaming = false;
  std::unique_ptr<gguf::Reader> gguf_reader;
  static constexpr int kStreamW = 10;
  struct StreamW {
    quant::QuantizedTensor tensor;
    size_t bytes = 0;
    size_t stage_offset = 0;
    void* d_resident = nullptr;
  };
  struct LoraFactor {
    void* d_down = nullptr;
    void* d_up = nullptr;
    uint32_t rank = 0;
    double scale = 1.0;
    bool present() const noexcept {
      return d_down != nullptr && d_up != nullptr;
    }
  };
  struct StreamBlock {
    std::array<StreamW, kStreamW> w;
    std::array<LoraFactor, kStreamW> lora;
  };
  std::vector<StreamBlock> stream_blocks;
  // Runtime low-rank LoRA for the active GGUF expert: factors are FP16 on
  // device; `lora_spec` is kept so a stage release can re-upload them.
  std::optional<WanLoraSpec> lora_spec;
  std::string lora_expert;
  bool lora_loaded = false;
  int64_t lora_max_rank = 0;
  int64_t lora_device_bytes = 0;
  size_t stream_block_bytes = 0;
  struct StreamSlot {
    std::array<void*, kStreamW> d{};
    void* staging = nullptr;
    void* ev_loaded = nullptr;
    void* ev_done = nullptr;
    bool loaded_recorded = false;
    bool done_recorded = false;
  };
  StreamSlot stream_slots[2];
  void* stream_copy = nullptr;
  bool stream_slots_ready = false;
  // VRAM-adaptive residency plan (see plan_wan_residency).
  int64_t resid_free_mb = 0;
  int64_t resid_budget_mb = 0;
  int64_t resid_reserve_mb = 0;
  int64_t resid_block_mb = 0;
  int64_t resid_n = 0;
  const char* resid_mode = "stream";
  // Zero-repeat host cache: every streaming block copied once into a single
  // contiguous pageable buffer, so per-forward H2D uses no mapped file pages.
  std::string gguf_path_str;
  std::unique_ptr<std::byte[]> host_stream_cache;
  size_t host_stream_bytes = 0;
  bool host_cache_active = false;
  bool host_cache_decided = false;
  bool host_cache_unknown_logged = false;
  // File offsets of every streaming block tensor within the single GGUF file;
  // used by the background prefetcher to pread straight into pinned staging
  // without faulting the read-only mapping or a pageable cache.
  bool stream_file_index_ok = false;
  std::vector<uint64_t> stream_file_offsets;
  int stream_fd = -1;
  // Background prefetch worker: one dedicated thread reads block i+1 into the
  // double-buffered pinned staging slot and enqueues its async H2D on
  // stream_copy while the main thread runs block i on the default stream.
  bool async_prefetch = true;
  std::thread stream_worker;
  std::mutex stream_mu;
  std::condition_variable stream_cv;
  bool stream_worker_started = false;
  bool stream_worker_stop = false;
  bool stream_round_active = false;
  bool stream_round_abort = false;
  uint64_t stream_round_id = 0;
  int64_t stream_round_begin = 0;
  int64_t stream_round_end = 0;
  int64_t stream_prefetch_issued = 0;
  int64_t stream_main_done = 0;
  bool stream_worker_failed = false;
  std::string stream_worker_error;
  bool slot_h2d_pending[2] = {false, false};
  void* stream_ev_round = nullptr;

  struct QMat {
    std::vector<std::byte> bytes;  // permanent quantized storage (pageable)
    quant::QuantizedTensor tensor;
    uint64_t rows = 0, cols = 0;
    std::vector<float> bias;
    void* d_bias = nullptr;
    bool loaded = false;
  };

  struct WanLayer {
    QMat q, k, v, o, ca_q, ca_k, ca_v, ca_o, ffn0, ffn2;
    std::vector<float> qn, kn, ca_qn, ca_kn, norm3_w, norm3_b;
    std::vector<float> mod;  // [6, dim] host copy
    void* d_qn = nullptr;
    void* d_kn = nullptr;
    void* d_ca_qn = nullptr;
    void* d_ca_kn = nullptr;
    void* d_norm3_w = nullptr;
    void* d_norm3_b = nullptr;
  };

  QMat time0, time2, time_proj, text0, text2, patch_w, head_w;
  std::vector<float> head_mod;  // [2, dim] host copy
  std::vector<WanLayer> layers;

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
  // Buffers shared by both routes.
  DevBuf d_x, d_hidden, d_patch, d_text_in, d_tx, d_ctx, d_mod, d_head_mod,
      d_rcos, d_rsin;
  // Hand-written route scratch (allocated only when CLO is disabled).
  DevBuf d_y, d_q, d_k, d_v, d_attn, d_proj, d_ffn, d_ctx_k, d_ctx_v, d_head,
      d_lora_t;
  const void* active_rcos = nullptr;
  const void* active_rsin = nullptr;
  const void* active_context = nullptr;
  int64_t mod_groups = 1;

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

  // --- cross-step LICM caches ----------------------------------------------
  struct RopeCacheEntry {
    bool valid = false;
    int64_t f = 0, hp = 0, wp = 0;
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
    int64_t rows = 0;
    void* data = nullptr;
    size_t bytes = 0;
  };
  TextCacheEntry ctx_cache[2];
  int ctx_cache_next = 0;
  void clear_ctx_cache() {
    for (TextCacheEntry& e : ctx_cache) {
      cdit::device_free(e.data);
      e = TextCacheEntry{};
    }
    ctx_cache_next = 0;
    active_context = nullptr;
  }

  // --- Boom IR / CLO executor state ----------------------------------------
  struct CloState {
    bool built = false;
    int64_t f_lat = 0, h_lat = 0, w_lat = 0;
    int64_t text_len = 0, groups = 0, group_split = 0;
    int64_t batch = 1, base_tokens = 0;
    // Step-cache split point: nodes [0, final_begin) are the Transformer
    // blocks whose output accumulates into `residual_class`; nodes
    // [final_begin, end) are the final head.
    int final_begin = -1;
    int residual_class = -1;
    uint64_t residual_elements = 0;
    std::vector<size_t> class_offsets;
    std::vector<size_t> class_sizes;
    std::vector<CloNode> nodes;
    int output_class = -1;
    WanPlanStats stats;
  };
  static constexpr int kCloSlots = 4;
  CloState clo_slots[kCloSlots];
  int clo_next = 0;
  void* clo_arena = nullptr;
  size_t clo_arena_bytes = 0;
  size_t clo_arena_high_water = 0;

  // --- step-cache reuse state ----------------------------------------------
  struct StepSlot {
    bool valid = false;
    bool cfg_batch = false;
    int64_t branch = 0;
    int64_t f_lat = 0, h_lat = 0, w_lat = 0, text_len = 0;
    int64_t batch = 1, step_total = 0;
    bool have_prev = false;
    bool have_delta = false;
    bool have_rate = false;
    std::vector<float> xin_prev;
    std::vector<float> delta;
    int64_t delta_step = 0;
    int64_t skip_age = 0;
    double last_rate = 0.0;
  };
  static constexpr int kStepSlots = 4;
  StepSlot step_slots[kStepSlots];
  int step_next = 0;
  // Shared cond/uncond gate decision for the sequential (non-CFG-batch)
  // route, whose forward_impl runs branch 0 then branch 1 for one step.
  int64_t seq_dec_step = -1;
  int64_t seq_dec_total = 0;
  int64_t seq_dec_f = 0, seq_dec_h = 0, seq_dec_w = 0, seq_dec_text = 0;
  bool seq_dec_skip = false;
  std::vector<float> step_xin;
  std::vector<float> step_xafter;
  StepSlot* find_step_slot(bool cfg_batch, int64_t branch, int64_t f_lat,
                           int64_t h_lat, int64_t w_lat, int64_t text_len,
                           int64_t batch, int64_t step_total, bool reset) {
    for (int i = 0; i < kStepSlots; ++i) {
      StepSlot& s = step_slots[i];
      if (s.valid && s.cfg_batch == cfg_batch && s.branch == branch &&
          s.f_lat == f_lat && s.h_lat == h_lat && s.w_lat == w_lat &&
          s.text_len == text_len && s.batch == batch &&
          s.step_total == step_total) {
        if (reset) {
          s.have_prev = false;
          s.have_delta = false;
          s.have_rate = false;
          s.xin_prev.clear();
          s.delta.clear();
          s.delta_step = 0;
          s.skip_age = 0;
          s.last_rate = 0.0;
        }
        return &s;
      }
    }
    StepSlot& s = step_slots[step_next];
    step_next = (step_next + 1) % kStepSlots;
    s = StepSlot{};
    s.valid = true;
    s.cfg_batch = cfg_batch;
    s.branch = branch;
    s.f_lat = f_lat;
    s.h_lat = h_lat;
    s.w_lat = w_lat;
    s.text_len = text_len;
    s.batch = batch;
    s.step_total = step_total;
    return &s;
  }

  // Last CFG-batch plan rejected by the device memory budget (retried only if
  // free device memory grows meaningfully).
  struct CfgDenied {
    bool set = false;
    int64_t f_lat = 0, h_lat = 0, w_lat = 0, groups = 0, split = 0;
    uint64_t free_at = 0;
  } cfg_denied;

  static void clo_release_slot(CloState& st) { st = CloState{}; }
  void clo_release() {
    for (CloState& st : clo_slots) clo_release_slot(st);
    cdit::device_free(clo_arena);
    clo_arena = nullptr;
    clo_arena_bytes = 0;
    clo_arena_high_water = 0;
    clo_next = 0;
  }
  void release_workspace() {
    if (streaming) {
      for (DevBuf* b :
           {&d_x, &d_y, &d_q, &d_ffn, &d_ctx_k, &d_ctx_v, &d_hidden, &d_patch,
            &d_text_in, &d_tx, &d_mod, &d_head_mod, &d_rcos, &d_rsin, &d_ctx})
        b->release();
      clear_ctx_cache();
      clear_rope_cache();
      return;
    }
    if (clo_arena == nullptr) return;
    cdit::device_free(clo_arena);
    clo_arena = nullptr;
    clo_arena_bytes = 0;
  }
  std::expected<void, std::string> ensure_workspace() {
    if (clo_arena != nullptr || clo_arena_high_water == 0) return {};
    void* p = cdit::device_alloc(clo_arena_high_water);
    if (p == nullptr)
      return std::unexpected("Wan CLO arena re-allocation failed (" +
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
      CloState& clo, int64_t f_lat, int64_t h_lat, int64_t w_lat,
      int64_t text_len, int64_t groups, int64_t group_split,
      int64_t batch, bool* budget_denied = nullptr) {
    clo_release_slot(clo);
    WanPlanConfig pc;
    pc.dim = cfg.dim;
    pc.ffn_dim = cfg.ffn_dim;
    pc.num_heads = cfg.num_heads;
    pc.num_layers = cfg.num_layers;
    pc.out_dim = cfg.out_dim;
    pc.patch_t = cfg.patch_t;
    pc.patch_h = cfg.patch_h;
    pc.patch_w = cfg.patch_w;
    pc.eps = double(cfg.eps);
    WanPlanStats stats;
    auto plan = build_wan_dit_plan(pc, f_lat, h_lat, w_lat, text_len, groups,
                                   group_split, &stats, batch);
    if (!plan) return std::unexpected("Wan CLO plan: " + plan.error());
    const planner::Graph& g = *plan;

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

    std::unordered_map<uint32_t, CloLoc> loc_of;
    for (const planner::TensorId id : g.inputs) {
      const planner::TensorDesc* td = g.find_tensor(id);
      if (!td) return std::unexpected("Wan CLO plan: missing input tensor");
      const std::string& name = td->name;
      CloLoc loc;
      auto named = [&](const char* n, CloKind k) {
        if (name == n) {
          loc.kind = k;
          return true;
        }
        return false;
      };
      auto layer_norm = [&](const char* suffix, CloKind k) -> bool {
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
      bool ok = named("x", CloKind::X) || named("context", CloKind::Context) ||
                named("rcos", CloKind::Rcos) || named("rsin", CloKind::Rsin) ||
                named("head_shift", CloKind::HeadShift) ||
                named("head_scale", CloKind::HeadScale) ||
                layer_norm("qn", CloKind::Qn) ||
                layer_norm("kn", CloKind::Kn) ||
                layer_norm("ca_qn", CloKind::CaQn) ||
                layer_norm("ca_kn", CloKind::CaKn) ||
                layer_norm("norm3_w", CloKind::Norm3W) ||
                layer_norm("norm3_b", CloKind::Norm3B) ||
                layer_norm("shift1", CloKind::Shift1) ||
                layer_norm("scale1", CloKind::Scale1) ||
                layer_norm("gate1", CloKind::Gate1) ||
                layer_norm("shift2", CloKind::Shift2) ||
                layer_norm("scale2", CloKind::Scale2) ||
                layer_norm("gate2", CloKind::Gate2);
      if (!ok)
        return std::unexpected("Wan CLO plan: unbindable input '" + name + "'");
      loc_of[id.value] = loc;
    }

    std::unordered_map<uint32_t, bool> q8_mmq;
    std::unordered_map<uint32_t, int> q8_ds;
    std::vector<uint32_t> q8_out_value;
    std::vector<CloNode> nodes;
    for (const auto& n : g.nodes) {
      CloNode cn;
      cn.op = n.op;
      cn.region = node_attr_string(n, "fused_region");
      cn.weight = node_attr_string(n, "weight");
      int64_t iv = 0;
      if (node_attr_int(n, "layer", &iv)) cn.layer = iv;
      if (node_attr_int(n, "heads", &iv)) cn.heads = iv;
      if (node_attr_int(n, "head_dim", &iv)) cn.head_dim = iv;
      if (node_attr_int(n, "kv_rows", &iv)) cn.kv_rows = iv;
      if (node_attr_int(n, "groups", &iv)) cn.groups = iv;
      if (node_attr_int(n, "group_split", &iv)) cn.group_split = iv;
      double dv = 0.0;
      if (node_attr_double(n, "eps", &dv)) cn.eps = dv;
      if (node_attr_double(n, "scale", &dv)) cn.scale = dv;

      for (const planner::TensorId id : n.inputs) {
        auto it = loc_of.find(id.value);
        if (it == loc_of.end())
          return std::unexpected("Wan CLO plan: operand not bound");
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
          return std::unexpected("Wan CLO plan: result has no class");
        loc.cls = int(ci->second);
        cn.outs.push_back(loc);
        loc_of[id.value] = loc;
        const planner::TensorDesc* td = g.find_tensor(id);
        if (!td) return std::unexpected("Wan CLO plan: missing result tensor");
        CloOutMeta m;
        m.shape = td->shape;
        m.elements = shape_elements(td->shape);
        cn.out_meta.push_back(m);
      }

      if (n.op == planner::OpKind::Quantize && !cn.out_meta.empty()) {
        const auto& sh = cn.out_meta[0].shape;
        const int64_t dim = sh.empty() ? 0 : sh.back();
        const uint64_t nrows =
            dim > 0 ? cn.out_meta[0].elements / uint64_t(dim) : 0;
        cn.mmq_q8 = dim > 0 && dim % 128 == 0 && nrows > 0;
        q8_mmq[n.outputs[0].value] = cn.mmq_q8;
      } else if (n.op == planner::OpKind::QuantizedMatmulQ8 &&
                 !n.inputs.empty()) {
        auto q = q8_mmq.find(n.inputs[0].value);
        cn.mmq_q8 = q != q8_mmq.end() && q->second;
        if (cn.mmq_q8) {
          const quant::QuantType wt =
              cn.layer >= 0 ? body_quant : quant::QuantType::Q8_0;
          const int ds = (wt == quant::QuantType::Q4_K ||
                          wt == quant::QuantType::Q5_K ||
                          wt == quant::QuantType::Q4_0)
                             ? 2
                             : 1;
          int& slot = q8_ds[n.inputs[0].value];
          if (slot != 0 && slot != ds)
            return std::unexpected(
                "Wan CLO plan: conflicting mmq activation scale layouts");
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
          bytes = size_t((uint64_t(planes) * nrows + 128) * 144);
        }
        grow_class(cls_of[n.outputs[r].value], bytes);
      }
      q8_out_value.push_back(n.outputs.empty() ? 0u : n.outputs[0].value);
      nodes.push_back(std::move(cn));
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (nodes[i].op != planner::OpKind::Quantize || !nodes[i].mmq_q8)
        continue;
      auto it = q8_ds.find(q8_out_value[i]);
      nodes[i].mmq_ds4 = it != q8_ds.end() && it->second == 2;
    }

    // Step-cache split point: the final head starts at the node that reads
    // head_shift (the head LayerNorm+modulate); its first operand is the
    // residual stream the blocks produced.
    int final_begin = -1;
    for (size_t i = 0; i < nodes.size(); ++i) {
      bool reads_head = false;
      for (const CloLoc& loc : nodes[i].ins)
        if (loc.kind == CloKind::HeadShift) reads_head = true;
      if (reads_head) {
        final_begin = int(i);
        break;
      }
    }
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
      return std::unexpected("Wan CLO plan: no activation buffers");
    if (batch > 1 && (clo_arena == nullptr || arena_need > clo_arena_bytes)) {
      uint64_t free_now = 0;
      const bool have_free = planner::device::free_bytes(&free_now);
      const uint64_t reclaim = clo_arena != nullptr ? clo_arena_bytes : 0;
      const uint64_t avail = have_free ? free_now + reclaim : 0;
      const uint64_t margin = planner::kMemorySafetyMargin;
      if (!have_free || avail < arena_need + margin) {
        std::fprintf(stderr,
                     "[wan.cfg_batch] fallback f=%lld h=%lld w=%lld "
                     "arena_bytes=%zu free_bytes=%llu margin_bytes=%llu "
                     "reason=budget\n",
                     (long long)f_lat, (long long)h_lat, (long long)w_lat,
                     arena_need, (unsigned long long)free_now,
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
        return std::unexpected("Wan CLO buffer allocation failed (" +
                               std::to_string(arena_need) + " bytes)");
      clo_arena = p;
      clo_arena_bytes = arena_need;
      clo_arena_high_water = std::max(clo_arena_high_water, arena_need);
    }
    clo.class_offsets = std::move(class_offsets);
    clo.class_sizes = std::move(class_sizes);
    if (g.outputs.empty())
      return std::unexpected("Wan CLO plan: graph has no output");
    auto oit = cls_of.find(g.outputs[0].value);
    if (oit == cls_of.end())
      return std::unexpected("Wan CLO plan: output has no class");
    clo.output_class = int(oit->second);
    clo.nodes = std::move(nodes);
    clo.stats = stats;
    clo.f_lat = f_lat;
    clo.h_lat = h_lat;
    clo.w_lat = w_lat;
    clo.text_len = text_len;
    clo.groups = groups;
    clo.group_split = group_split;
    clo.batch = batch;
    clo.base_tokens = f_lat * (h_lat / cfg.patch_h) * (w_lat / cfg.patch_w);
    clo.final_begin = final_begin;
    clo.residual_class = residual_class;
    clo.residual_elements = residual_elements;
    clo.built = true;
    std::fprintf(stderr,
                 "[wan.clo] plan f=%lld h=%lld w=%lld text=%lld groups=%lld "
                 "split=%lld layers=%lld ir_nodes=%lld fused=%lld "
                 "quantize=%lld q8mm=%lld mm=%lld buffer_classes=%lld "
                 "arena_bytes=%zu act_bytes=%llu buf_bytes=%llu\n",
                 (long long)f_lat, (long long)h_lat, (long long)w_lat,
                 (long long)text_len, (long long)groups,
                 (long long)group_split, (long long)stats.layers,
                 (long long)stats.ir_nodes, (long long)stats.fused_regions,
                 (long long)stats.quantize_nodes,
                 (long long)stats.quantized_matmul_q8,
                 (long long)stats.quantized_matmul,
                 (long long)stats.buffer_classes, arena_need,
                 (unsigned long long)stats.activation_bytes,
                 (unsigned long long)stats.buffer_class_bytes);
    if (batch > 1) {
      uint64_t free_now = 0;
      (void)planner::device::free_bytes(&free_now);
      std::fprintf(stderr,
                   "[wan.cfg_batch] plan f=%lld h=%lld w=%lld batch=%lld "
                   "arena_bytes=%zu free_bytes=%llu final_begin=%d\n",
                   (long long)f_lat, (long long)h_lat, (long long)w_lat,
                   (long long)batch, arena_need,
                   (unsigned long long)free_now, final_begin);
    }
    return {};
  }

  const QMat* clo_weight(const CloNode& n) const {
    if (n.layer < 0 || size_t(n.layer) >= layers.size()) {
      if (n.weight == "head") return &head_w;
      return nullptr;
    }
    const WanLayer& v = layers[size_t(n.layer)];
    if (n.weight == "q") return &v.q;
    if (n.weight == "k") return &v.k;
    if (n.weight == "v") return &v.v;
    if (n.weight == "o") return &v.o;
    if (n.weight == "ca_q") return &v.ca_q;
    if (n.weight == "ca_k") return &v.ca_k;
    if (n.weight == "ca_v") return &v.ca_v;
    if (n.weight == "ca_o") return &v.ca_o;
    if (n.weight == "ffn0") return &v.ffn0;
    if (n.weight == "ffn2") return &v.ffn2;
    return nullptr;
  }

  void* clo_ptr(CloState& clo, const CloLoc& loc) {
    const int64_t dim = cfg.dim;
    auto mod_ptr = [&](int64_t k) {
      return static_cast<float*>(d_mod.p) +
             (size_t(loc.layer) * 6 + size_t(k)) * size_t(mod_groups) *
                 size_t(dim);
    };
    switch (loc.kind) {
      case CloKind::Buffer: return clo_buf_ptr(clo, loc.cls);
      case CloKind::X: return d_x.p;
      case CloKind::Context: return const_cast<void*>(active_context);
      case CloKind::Rcos: return const_cast<void*>(active_rcos);
      case CloKind::Rsin: return const_cast<void*>(active_rsin);
      case CloKind::HeadShift: return d_head_mod.p;
      case CloKind::HeadScale:
        return static_cast<float*>(d_head_mod.p) + mod_groups * dim;
      case CloKind::Qn: return layers[size_t(loc.layer)].d_qn;
      case CloKind::Kn: return layers[size_t(loc.layer)].d_kn;
      case CloKind::CaQn: return layers[size_t(loc.layer)].d_ca_qn;
      case CloKind::CaKn: return layers[size_t(loc.layer)].d_ca_kn;
      case CloKind::Norm3W: return layers[size_t(loc.layer)].d_norm3_w;
      case CloKind::Norm3B: return layers[size_t(loc.layer)].d_norm3_b;
      case CloKind::Shift1: return mod_ptr(0);
      case CloKind::Scale1: return mod_ptr(1);
      case CloKind::Gate1: return mod_ptr(2);
      case CloKind::Shift2: return mod_ptr(3);
      case CloKind::Scale2: return mod_ptr(4);
      case CloKind::Gate2: return mod_ptr(5);
    }
    return nullptr;
  }

  int64_t dispatch_count = 0;

  std::expected<void, std::string> clo_forward_range(CloState& clo, size_t begin,
                                                     size_t end) {
    using planner::OpKind;
    using namespace planner::device_glue;
    if (end > clo.nodes.size()) end = clo.nodes.size();
    for (size_t ni = begin; ni < end; ++ni) {
      const CloNode& node = clo.nodes[ni];
      void* in[8] = {};
      void* out[2] = {};
      if (node.ins.size() > 8 || node.outs.size() > 2)
        return std::unexpected("Wan CLO: too many operands/results");
      for (size_t i = 0; i < node.ins.size(); ++i)
        in[i] = clo_ptr(clo, node.ins[i]);
      for (size_t i = 0; i < node.outs.size(); ++i)
        out[i] = clo_ptr(clo, node.outs[i]);
      const float* f0 = static_cast<const float*>(in[0]);
      const float* f1 =
          node.ins.size() > 1 ? static_cast<const float*>(in[1]) : nullptr;
      float* o0 = static_cast<float*>(out[0]);
      bool ok = false;
      switch (node.op) {
        case OpKind::Quantize: {
          const auto& sh = node.out_meta[0].shape;
          const int64_t dim = sh.empty() ? 0 : sh.back();
          const int64_t n =
              dim > 0 ? int64_t(node.out_meta[0].elements / uint64_t(dim)) : 0;
          if (dim <= 0 || n <= 0)
            return std::unexpected("Wan CLO: bad quantize shape");
          if (node.mmq_q8) {
            ok = quant::cuda::quantize_mmq_q8_1_dev(
                f0, static_cast<quant::cuda::BlockQ8_1Mmq*>(out[0]), int(dim),
                int(n),
                node.mmq_ds4 ? quant::cuda::MmqDsDS4
                             : quant::cuda::MmqDsD4);
          } else {
            if (node.out_meta[0].elements % 32 != 0)
              return std::unexpected("Wan CLO: quantize width not multiple of 32");
            const uint64_t blocks = node.out_meta[0].elements / 32;
            ok = quant::cuda::quantize_q8_1_dev(
                f0, static_cast<quant::cuda::BlockQ8_1*>(out[0]), int(blocks));
          }
          break;
        }
        case OpKind::QuantizedMatmulQ8: {
          const QMat* w = clo_weight(node);
          if (!w)
            return std::unexpected("Wan CLO: unknown weight '" + node.weight + "'");
          const int64_t n =
              w->rows ? int64_t(node.out_meta[0].elements / w->rows) : 0;
          if (n <= 0) return std::unexpected("Wan CLO: bad q8 matmul shape");
          if (node.mmq_q8) {
            ok = quant::cuda::matmul_mmq_q8_dev(
                w->tensor, static_cast<const quant::cuda::BlockQ8_1Mmq*>(in[0]),
                o0, int(n));
          } else {
            ok = quant::cuda::gemv_q8_1_batched_dev(
                w->tensor, static_cast<const quant::cuda::BlockQ8_1*>(in[0]),
                o0, int(n));
          }
          if (ok && w->d_bias != nullptr) {
            ok = cdit::bias_add(o0, static_cast<const float*>(w->d_bias),
                                int(w->rows), long(n));
            if (ok) ++dispatch_count;
          }
          break;
        }
        case OpKind::QuantizedMatmul: {
          const QMat* w = clo_weight(node);
          if (!w)
            return std::unexpected("Wan CLO: unknown weight '" + node.weight + "'");
          const int64_t n =
              w->rows ? int64_t(node.out_meta[0].elements / w->rows) : 0;
          if (n <= 0) return std::unexpected("Wan CLO: bad matmul shape");
          ok = mm(*w, f0, o0, int(n));
          if (ok && w->d_bias != nullptr) {
            ok = cdit::bias_add(o0, static_cast<const float*>(w->d_bias),
                                int(w->rows), long(n));
            if (ok) ++dispatch_count;
          }
          break;
        }
        case OpKind::FusedRegion: {
          const int64_t elems = int64_t(node.out_meta[0].elements);
          const int64_t dim =
              node.out_meta[0].shape.empty() ? 0 : node.out_meta[0].shape.back();
          if (dim <= 0) return std::unexpected("Wan CLO: bad region shape");
          if (node.region == kWanLnModulate) {
            const int64_t rows = elems / dim;
            const int64_t period = clo.batch > 1 ? rows / clo.batch : 0;
            ok = cdit::ln_modulate(f0, f1, static_cast<const float*>(in[2]),
                                   float(node.eps), o0, int(dim), long(rows),
                                   int(node.groups), long(node.group_split),
                                   long(period));
          } else if (node.region == kWanLnAffine) {
            const int64_t rows = elems / dim;
            ok = cdit::ln_affine(f0, f1, static_cast<const float*>(in[2]),
                                 float(node.eps), o0, int(dim), long(rows));
          } else if (node.region == kWanRmsNorm) {
            const int64_t rows = elems / dim;
            ok = cdit::rms_norm(f0, f1, float(node.eps), o0, int(dim),
                                long(rows));
          } else if (node.region == kWanRmsRope) {
            const int64_t heads = node.heads, hd = node.head_dim;
            if (heads <= 0 || hd <= 0)
              return std::unexpected("Wan CLO: bad rms_rope geometry");
            const int64_t tokens = elems / (heads * hd);
            const int64_t period = clo.batch > 1 ? tokens / clo.batch : tokens;
            ok = cdit::rms_norm_rope(
                f0, f1, static_cast<const float*>(in[2]),
                static_cast<const float*>(in[3]), float(node.eps), o0,
                int(heads), int(hd), long(tokens), long(period));
          } else if (node.region == kWanSdpa) {
            const int64_t q_rows = node.out_meta[0].shape[0] / clo.batch;
            if (node.kv_rows <= 0 || q_rows <= 0)
              return std::unexpected("Wan CLO: bad sdpa kv_rows");
            ok = cdit::sdpa(f0, f1, static_cast<const float*>(in[2]),
                            long(q_rows), long(node.kv_rows), int(node.heads),
                            int(node.head_dim), float(node.scale), o0,
                            int(clo.batch));
          } else if (node.region == kWanGatedAdd) {
            const int64_t rows = elems / dim;
            const int64_t period = clo.batch > 1 ? rows / clo.batch : 0;
            ok = cdit::gated_add(f0, f1, static_cast<const float*>(in[2]), o0,
                                 int(dim), long(rows), int(node.groups),
                                 long(node.group_split), long(period));
          } else if (node.region == kWanAdd) {
            ok = cdit::add(f0, f1, o0, long(elems));
          } else if (node.region == kWanGelu) {
            ok = cdit::gelu_tanh(f0, o0, long(elems));
          } else {
            return std::unexpected("Wan CLO: unknown fused_region '" +
                                   node.region + "'");
          }
          break;
        }
        default:
          return std::unexpected(std::string("Wan CLO: unsupported op ") +
                                 planner::op_kind_name(node.op));
      }
      if (!ok)
        return fail(("Wan CLO op " +
                     std::string(planner::op_kind_name(node.op)) + " failed")
                        .c_str());
      ++dispatch_count;
    }
    return {};
  }

  static std::unexpected<std::string> fail(const char* what) {
    const char* err = cdit::last_error();
    return std::unexpected(std::string(what) +
                           (err[0] ? std::string(": ") + err : std::string()));
  }

  // --- configuration -------------------------------------------------------

  std::expected<void, std::string> load_config_file(
      const std::filesystem::path& file) {
    auto text = read_text(file);
    if (!text) return std::unexpected(text.error());
    std::string error;
    auto root = safetensors::detail::parse_json(*text, &error);
    if (!root) return std::unexpected("config.json: " + error);
    auto int_of = [&](const char* key) -> std::expected<int64_t, std::string> {
      const auto* v = root->find(key);
      if (!v || !v->is_integer)
        return std::unexpected(std::string("config.json: ") + key +
                               " missing or not an integer");
      return v->integer;
    };
    for (auto [key, dest] :
         {std::pair{"dim", &cfg.dim},
          std::pair{"ffn_dim", &cfg.ffn_dim},
          std::pair{"num_heads", &cfg.num_heads},
          std::pair{"num_layers", &cfg.num_layers},
          std::pair{"in_dim", &cfg.in_dim},
          std::pair{"out_dim", &cfg.out_dim},
          std::pair{"freq_dim", &cfg.freq_dim},
          std::pair{"text_len", &cfg.text_len}}) {
      auto got = int_of(key);
      if (!got) return std::unexpected(got.error());
      *dest = *got;
    }
    const auto* td = root->find("text_dim");
    if (td && td->is_integer) cfg.text_dim = td->integer;
    const auto* eps = root->find("eps");
    if (eps && eps->type == safetensors::detail::JsonValue::Type::Number)
      cfg.eps = static_cast<float>(eps->number);
    const auto* ps = root->find("patch_size");
    if (ps && ps->type == safetensors::detail::JsonValue::Type::Array &&
        ps->array.size() == 3) {
      cfg.patch_t = static_cast<int64_t>(ps->array[0].number);
      cfg.patch_h = static_cast<int64_t>(ps->array[1].number);
      cfg.patch_w = static_cast<int64_t>(ps->array[2].number);
    }
    if (cfg.dim <= 0 || cfg.ffn_dim <= 0 || cfg.num_heads <= 0 ||
        cfg.num_layers <= 0 || cfg.in_dim <= 0 || cfg.out_dim <= 0 ||
        cfg.freq_dim % 2 != 0 || cfg.text_dim <= 0 || cfg.text_len <= 0 ||
        cfg.dim % cfg.num_heads != 0)
      return std::unexpected("config.json: invalid Wan DiT geometry");
    const int64_t hd = cfg.head_dim();
    if ((hd % 2) != 0 || hd < 6)
      return std::unexpected(
          "config.json: head_dim must be even and at least 6");
    if (hd % 32 != 0 || hd > 256)
      return std::unexpected("config.json: tiled SDPA needs head_dim % 32 == 0");
    if (cfg.patch_t != 1 || cfg.patch_h <= 0 || cfg.patch_w <= 0)
      return std::unexpected("config.json: only patch_t=1 is supported");
    return {};
  }

  std::expected<void, std::string> load_config(const std::filesystem::path& dir) {
    return load_config_file(dir / "config.json");
  }

  // --- small weights -------------------------------------------------------

  std::expected<std::vector<float>, std::string> f32_tensor(const std::string& name,
                                                            uint64_t n) {
    auto t = reader->tensor(name);
    if (!t) return std::unexpected("missing tensor " + name);
    auto d = reader->tensor_data(name);
    if (!d) return std::unexpected("unreadable tensor " + name);
    if (t->info.dtype != safetensors::DType::F32 || t->info.n_elements != n)
      return std::unexpected(name + ": expected F32 [" + std::to_string(n) + "]");
    std::vector<float> out(n);
    std::memcpy(out.data(), d->data(), size_t(n) * sizeof(float));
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
    const uint64_t d = uint64_t(cfg.dim);
    struct Field {
      const char* suffix;
      std::vector<float>* dst;
      void** device;
    };
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "blocks." + std::to_string(l) + ".";
      WanLayer& v = layers[uint64_t(l)];
      for (Field fld :
           {Field{"self_attn.norm_q.weight", &v.qn, &v.d_qn},
            Field{"self_attn.norm_k.weight", &v.kn, &v.d_kn},
            Field{"cross_attn.norm_q.weight", &v.ca_qn, &v.d_ca_qn},
            Field{"cross_attn.norm_k.weight", &v.ca_kn, &v.d_ca_kn},
            Field{"norm3.weight", &v.norm3_w, &v.d_norm3_w},
            Field{"norm3.bias", &v.norm3_b, &v.d_norm3_b}}) {
        auto got = f32_tensor(p + fld.suffix, d);
        if (!got) return std::unexpected(got.error());
        *fld.dst = std::move(*got);
        *fld.device = upload_f32(*fld.dst);
        if (*fld.device == nullptr) return std::unexpected("norm upload failed");
      }
      auto mod = f32_tensor(p + "modulation", 6 * d);
      if (!mod) return std::unexpected(mod.error());
      v.mod = std::move(*mod);
    }
    auto hm = f32_tensor("head.modulation", 2 * d);
    if (!hm) return std::unexpected(hm.error());
    head_mod = std::move(*hm);
    return {};
  }

  // --- weight loading ------------------------------------------------------

  quant::QuantType body_quant = quant::QuantType::Q8_0;

  struct Task {
    std::string name;
    uint64_t rows = 0, cols = 0;
    // Source tensor width when the block-quantized destination pads columns;
    // 0 means the source width equals `cols`.
    uint64_t src_cols = 0;
    QMat* dst = nullptr;
    std::string bias;
    bool has_bias = false;
    quant::QuantType quant = quant::QuantType::Q8_0;

    uint64_t source_cols() const { return src_cols == 0 ? cols : src_cols; }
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

  void plan_small_tasks() {
    body_quant = body_quant_from_env();
    const uint64_t d = uint64_t(cfg.dim), f = uint64_t(cfg.ffn_dim);
    const uint64_t td = uint64_t(cfg.text_dim), freq = uint64_t(cfg.freq_dim);
    const uint64_t kern =
        uint64_t(cfg.in_dim) * uint64_t(cfg.patch_t) * uint64_t(cfg.patch_h) *
        uint64_t(cfg.patch_w);
    const uint64_t head_out =
        uint64_t(cfg.out_dim) * uint64_t(cfg.patch_t) * uint64_t(cfg.patch_h) *
        uint64_t(cfg.patch_w);
    (void)f;
    add_task("time_embedding.0.weight", d, freq, time0,
             "time_embedding.0.bias");
    add_task("time_embedding.2.weight", d, d, time2, "time_embedding.2.bias");
    add_task("time_projection.1.weight", 6 * d, d, time_proj,
             "time_projection.1.bias");
    add_task("text_embedding.0.weight", d, td, text0, "text_embedding.0.bias");
    add_task("text_embedding.2.weight", d, d, text2, "text_embedding.2.bias");
    uint64_t patch_cols = kern;
    {
      const auto* pinfo = quant::quant_type_info(quant::QuantType::Q8_0);
      const uint64_t block = pinfo != nullptr ? uint64_t(pinfo->block_size) : 1;
      if (block > 1 && patch_cols % block != 0)
        patch_cols = ((patch_cols + block - 1) / block) * block;
      add_task("patch_embedding.weight", d, patch_cols, patch_w,
               "patch_embedding.bias");
      tasks.back().src_cols = kern;
    }
    add_task("head.head.weight", head_out, d, head_w, "head.head.bias");
  }

  void plan_tasks() {
    plan_small_tasks();
    const uint64_t d = uint64_t(cfg.dim), f = uint64_t(cfg.ffn_dim);
    layers.resize(uint64_t(cfg.num_layers));
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "blocks." + std::to_string(l) + ".";
      WanLayer& v = layers[uint64_t(l)];
      add_task(p + "self_attn.q.weight", d, d, v.q, p + "self_attn.q.bias", true);
      add_task(p + "self_attn.k.weight", d, d, v.k, p + "self_attn.k.bias", true);
      add_task(p + "self_attn.v.weight", d, d, v.v, p + "self_attn.v.bias", true);
      add_task(p + "self_attn.o.weight", d, d, v.o, p + "self_attn.o.bias", true);
      add_task(p + "cross_attn.q.weight", d, d, v.ca_q, p + "cross_attn.q.bias",
               true);
      add_task(p + "cross_attn.k.weight", d, d, v.ca_k, p + "cross_attn.k.bias",
               true);
      add_task(p + "cross_attn.v.weight", d, d, v.ca_v, p + "cross_attn.v.bias",
               true);
      add_task(p + "cross_attn.o.weight", d, d, v.ca_o, p + "cross_attn.o.bias",
               true);
      add_task(p + "ffn.0.weight", f, d, v.ffn0, p + "ffn.0.bias", true);
      add_task(p + "ffn.2.weight", d, f, v.ffn2, p + "ffn.2.bias", true);
    }
  }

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

  std::expected<void, std::string> ingest_tensor(const float* src,
                                                 uint64_t elements, Task& task,
                                                 void* up) {
    QMat& m = *task.dst;
    const uint64_t src_cols = task.source_cols();
    if (elements != task.rows * src_cols)
      return std::unexpected(task.name + ": element count mismatch");
    std::vector<float> lora_merged;
    if (lora != nullptr) {
      auto it = lora->tensors.find(task.name);
      if (it != lora->tensors.end()) {
        const WanLoraTensor& lt = it->second;
        if (lt.rows != task.rows || lt.cols != src_cols)
          return std::unexpected(task.name + ": LoRA shape mismatch");
        lora_merged.assign(src, src + elements);
        wan_lora_apply(lt, lora_merged.data(), lt.rows, lt.cols);
        src = lora_merged.data();
        ++lora_applied;
      }
    }
    const auto* qinfo = quant::quant_type_info(task.quant);
    if (qinfo == nullptr || task.cols % qinfo->block_size != 0)
      return std::unexpected(task.name + ": cols not a whole number of blocks");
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
        workers.emplace_back(convert_rows_f32, task.quant, src, src_cols,
                             task.cols, dst, begin, end);
      }
      convert_rows_f32(task.quant, src, src_cols, task.cols, dst, 0,
                       std::min(task.rows, chunk));
      for (auto& w : workers) w.join();
    } else {
      convert_rows_f32(task.quant, src, src_cols, task.cols, dst, 0,
                       task.rows);
    }
    m.bytes.assign(static_cast<const std::byte*>(stage),
                   static_cast<const std::byte*>(stage) + bytes);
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
      if (auto r = load_bias(task.bias, task.rows, m); !r)
        return std::unexpected(r.error());
    }
    return {};
  }

  std::expected<void, std::string> load_weights_pread(void* up) {
    if (lora == nullptr) {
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
    std::future<std::string> checkpoint_sha;
    if (weight_cache::directory())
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
      if (t->info.dtype != safetensors::DType::F32)
        return std::unexpected(task.name + ": expected F32");
      uint64_t tail = 1;
      if (t->info.shape.size() >= 2)
        for (size_t k = 1; k < t->info.shape.size(); ++k)
          tail *= t->info.shape[k];
      const uint64_t src_cols = task.source_cols();
      if (t->info.shape.size() < 2 || t->info.shape[0] != task.rows ||
          tail != src_cols || t->info.n_elements != task.rows * src_cols) {
        return std::unexpected(task.name + ": shape " +
                               shape_string(t->info.shape) + " != [" +
                               std::to_string(task.rows) + ", " +
                               std::to_string(src_cols) + "]");
      }
      const auto& shard = reader->shards()[t->shard];
      entries.push_back(Entry{t, shard.file_offset(t->info),
                              t->info.n_elements * 4, &task});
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
      int state[2] = {0, 0};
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
        const auto* src = static_cast<const float*>(stage.buf[idx]);
        if (auto r = ingest_tensor(src, e.bytes / 4, *e.task, up); !r)
          err = r.error();
      }
      if (!err.empty()) {
        {
          std::lock_guard<std::mutex> lk(stage.m);
          stage.quit = true;
        }
        stage.cv.notify_all();
        producer.join();
        for (int fd : fds)
          if (fd >= 0) ::close(fd);
        for (void* p : stage.buf) cdit::pinned_free(p);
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
      if (!stage.err.empty()) {
        for (void* p : stage.buf) cdit::pinned_free(p);
        return std::unexpected(stage.err);
      }
    }
    for (void* p : stage.buf) cdit::pinned_free(p);
    if (!cdit::stream_sync(up))
      return std::unexpected("weight upload stream failed");
    if (checkpoint_sha.valid()) write_weight_cache(checkpoint_sha.get());
    return {};
  }

  std::expected<void, std::string> load_weights_mmap(void* up) {
    const long page = ::sysconf(_SC_PAGESIZE);
    for (size_t i = 0; i < tasks.size(); ++i) {
      Task& task = tasks[i];
      if (i + 1 < tasks.size()) {
        if (auto next = reader->tensor_data(tasks[i + 1].name)) {
          const uintptr_t nb = reinterpret_cast<uintptr_t>(next->data());
          void* na = reinterpret_cast<void*>(nb & ~uintptr_t(page - 1));
          ::madvise(na, next->size(), MADV_WILLNEED);
        }
      }
      auto data = reader->tensor_data(task.name);
      if (!data) return std::unexpected("unreadable tensor " + task.name);
      if (data->size() != task.rows * task.source_cols() * 4)
        return std::unexpected(task.name + ": size mismatch");
      const auto* src = reinterpret_cast<const float*>(data->data());
      if (auto r = ingest_tensor(src, data->size() / 4, task, up); !r)
        return std::unexpected(r.error());
      const uintptr_t base = reinterpret_cast<uintptr_t>(data->data());
      void* aligned = reinterpret_cast<void*>(base & ~uintptr_t(page - 1));
      size_t span = size_t(((base + data->size() + page - 1) &
                            ~uintptr_t(page - 1)) -
                           uintptr_t(aligned));
      ::madvise(aligned, span, MADV_DONTNEED);
    }
    if (!cdit::stream_sync(up))
      return std::unexpected("weight upload stream failed");
    return {};
  }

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

  std::expected<bool, std::string> load_weights_cache(void* up) {
    if (!weight_cache::directory()) return false;
    const auto shards = shard_paths();
    auto file = weight_cache::open_existing(shards, cache_tag_for(body_quant));
    if (!file) return false;
    for (const Task& task : tasks) {
      const auto* rec = file->find(task.name);
      if (rec == nullptr || rec->rows != task.rows || rec->cols != task.cols ||
          rec->q8_bytes != task.expected_bytes() ||
          (task.has_bias && rec->bias_count != task.rows))
        return false;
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
                          long(rows));
  }

  bool ensure_buffers(int64_t tokens, int64_t text_len, int64_t f_lat,
                      int64_t h_lat, int64_t w_lat) {
    const size_t d = size_t(cfg.dim), f = size_t(cfg.ffn_dim);
    const size_t tsz = size_t(tokens), tl = size_t(text_len);
    const size_t kern = std::max(
        size_t(cfg.in_dim) * size_t(cfg.patch_t) * size_t(cfg.patch_h) *
            size_t(cfg.patch_w),
        size_t(patch_w.cols != 0 ? patch_w.cols : 0));
    const size_t hid = size_t(std::max(cfg.in_dim, cfg.out_dim)) *
                       size_t(f_lat * h_lat * w_lat);
    const size_t layers_n = size_t(cfg.num_layers);
    bool ok = d_x.ensure(tsz * d * 4) && d_hidden.ensure(hid * 4) &&
              d_patch.ensure(tsz * kern * 4) &&
              d_text_in.ensure(tl * size_t(cfg.text_dim) * 4) &&
              d_tx.ensure(tl * d * 4) &&
              d_mod.ensure(layers_n * 6 * 2 * d * 4) &&
              d_head_mod.ensure(2 * 2 * d * 4);
    if (!ok) return false;
    if (!licm_enabled()) {
      if (!d_rcos.ensure(tsz * size_t(cfg.head_dim() / 2) * 4) ||
          !d_rsin.ensure(tsz * size_t(cfg.head_dim() / 2) * 4) ||
          !d_ctx.ensure(tl * d * 4))
        return false;
    }
    if (clo_enabled()) return true;
    return d_y.ensure(tsz * d * 4) && d_q.ensure(tsz * d * 4) &&
           d_k.ensure(tsz * d * 4) && d_v.ensure(tsz * d * 4) &&
           d_attn.ensure(tsz * d * 4) && d_proj.ensure(tsz * d * 4) &&
           d_ffn.ensure(tsz * f * 4) && d_ctx_k.ensure(tl * d * 4) &&
           d_ctx_v.ensure(tl * d * 4) &&
           d_head.ensure(tsz * kern * 4);
  }

  static void sinusoidal(double t, int64_t freq_dim, std::vector<float>& out) {
    const int64_t half = freq_dim / 2;
    out.resize(static_cast<size_t>(freq_dim));
    for (int64_t j = 0; j < half; ++j) {
      const double inv = std::pow(10000.0, -double(j) / double(half));
      const double arg = t * inv;
      out[static_cast<size_t>(j)] = static_cast<float>(std::cos(arg));
      out[static_cast<size_t>(half + j)] = static_cast<float>(std::sin(arg));
    }
  }

  std::expected<void, std::string> prepare_modulation(
      const int64_t groups, const float* ts_group, std::vector<float>& mod_host,
      std::vector<float>& headmod_host) {
    const int64_t dim = cfg.dim;
    const size_t per_group = size_t(6 * dim);
    std::vector<float> e_pre(size_t(groups * dim));
    std::vector<float> e0(size_t(groups) * per_group);
    std::vector<float> sinus, h1(static_cast<size_t>(dim)),
        tproj_in(static_cast<size_t>(dim));
    for (int64_t g = 0; g < groups; ++g) {
      sinusoidal(double(ts_group[g]), cfg.freq_dim, sinus);
      if (!quant::cuda::matvec_f32(time0.tensor, sinus, h1))
        return std::unexpected("time_embedding.0 matvec failed");
      ++dispatch_count;
      for (int64_t i = 0; i < dim; ++i) {
        const float v = h1[size_t(i)] + time0.bias[size_t(i)];
        h1[size_t(i)] = v * (1.0f / (1.0f + std::exp(-v)));
      }
      float* ep = e_pre.data() + size_t(g * dim);
      if (!quant::cuda::matvec_f32(time2.tensor, h1,
                                   std::span<float>(ep, size_t(dim))))
        return std::unexpected("time_embedding.2 matvec failed");
      ++dispatch_count;
      for (int64_t i = 0; i < dim; ++i) {
        ep[i] += time2.bias[size_t(i)];
        const float v = ep[i];
        tproj_in[size_t(i)] = v * (1.0f / (1.0f + std::exp(-v)));
      }
      float* dst = e0.data() + size_t(g) * per_group;
      if (!quant::cuda::matvec_f32(time_proj.tensor, tproj_in,
                                   std::span<float>(dst, per_group)))
        return std::unexpected("time_projection.1 matvec failed");
      ++dispatch_count;
      for (size_t i = 0; i < per_group; ++i)
        dst[i] += time_proj.bias[i];
    }
    const size_t mod_total =
        size_t(cfg.num_layers) * 6 * size_t(groups) * size_t(dim);
    mod_host.assign(mod_total, 0.0f);
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::vector<float>& bm = layers[size_t(l)].mod;
      for (int64_t k = 0; k < 6; ++k) {
        for (int64_t g = 0; g < groups; ++g) {
          const float* eg = e0.data() + size_t(g) * per_group + size_t(k * dim);
          float* dst = mod_host.data() +
                       (size_t(l) * 6 + size_t(k)) * size_t(groups) *
                           size_t(dim) +
                       size_t(g * dim);
          for (int64_t i = 0; i < dim; ++i)
            dst[i] = bm[size_t(k * dim + i)] + eg[i];
        }
      }
    }
    headmod_host.assign(size_t(2 * groups * dim), 0.0f);
    float* hs = headmod_host.data();
    float* hc = hs + size_t(groups * dim);
    for (int64_t g = 0; g < groups; ++g) {
      const float* ep = e_pre.data() + size_t(g * dim);
      for (int64_t i = 0; i < dim; ++i) {
        hs[size_t(g * dim + i)] = head_mod[size_t(i)] + ep[i];
        hc[size_t(g * dim + i)] = head_mod[size_t(dim + i)] + ep[i];
      }
    }
    return {};
  }

  std::expected<void, std::string> prepare_rope(int64_t f_lat, int64_t hp,
                                                int64_t wp) {
    const int64_t hd = cfg.head_dim();
    const int64_t pairs = hd / 2;
    const int64_t tokens = f_lat * hp * wp;
    const size_t rope_bytes = size_t(tokens * pairs) * 4;
    const bool licm = licm_enabled();
    RopeCacheEntry* hit = nullptr;
    if (licm) {
      for (RopeCacheEntry& e : rope_cache)
        if (e.valid && e.f == f_lat && e.hp == hp && e.wp == wp &&
            e.bytes >= rope_bytes) {
          hit = &e;
          break;
        }
    }
    if (hit != nullptr) {
      active_rcos = hit->rcos;
      active_rsin = hit->rsin;
      return {};
    }
    void* rp = nullptr;
    void* sp = nullptr;
    RopeCacheEntry* store = nullptr;
    if (licm) {
      store = &rope_cache[rope_cache_next];
      rope_cache_next ^= 1;
      if (store->bytes < rope_bytes || store->rcos == nullptr) {
        cdit::device_free(store->rcos);
        cdit::device_free(store->rsin);
        *store = RopeCacheEntry{};
        store->rcos = cdit::device_alloc(rope_bytes);
        store->rsin = cdit::device_alloc(rope_bytes);
        if (store->rcos != nullptr && store->rsin != nullptr)
          store->bytes = rope_bytes;
      }
      if (store->rcos == nullptr || store->rsin == nullptr)
        return fail("rope cache allocation");
      rp = store->rcos;
      sp = store->rsin;
    } else {
      if (!d_rcos.ensure(rope_bytes) || !d_rsin.ensure(rope_bytes))
        return fail("rope scratch allocation");
      rp = d_rcos.p;
      sp = d_rsin.p;
    }
    std::vector<float> rcos(size_t(tokens * pairs)),
        rsin(size_t(tokens * pairs));
    const int64_t n1 = pairs / 3;
    const int64_t n0 = pairs - 2 * n1;
    std::vector<double> inv0(static_cast<size_t>(n0));
    std::vector<double> inv1(static_cast<size_t>(n1));
    for (int64_t j = 0; j < n0; ++j)
      inv0[size_t(j)] = std::pow(10000.0, -double(j) / double(n0));
    for (int64_t j = 0; j < n1; ++j)
      inv1[size_t(j)] = std::pow(10000.0, -double(j) / double(n1));
    const int64_t hw = hp * wp;
    for (int64_t fi = 0; fi < f_lat; ++fi)
      for (int64_t hi = 0; hi < hp; ++hi)
        for (int64_t wi = 0; wi < wp; ++wi) {
          const int64_t tok = fi * hw + hi * wp + wi;
          float* cs = rcos.data() + tok * pairs;
          float* sn = rsin.data() + tok * pairs;
          for (int64_t j = 0; j < n0; ++j) {
            const double a = double(fi) * inv0[size_t(j)];
            cs[j] = float(std::cos(a));
            sn[j] = float(std::sin(a));
          }
          for (int64_t j = 0; j < n1; ++j) {
            const double ah = double(hi) * inv1[size_t(j)];
            cs[n0 + j] = float(std::cos(ah));
            sn[n0 + j] = float(std::sin(ah));
            const double aw = double(wi) * inv1[size_t(j)];
            cs[n0 + n1 + j] = float(std::cos(aw));
            sn[n0 + n1 + j] = float(std::sin(aw));
          }
        }
    if (!cdit::upload(rp, rcos.data(), rcos.size() * 4) ||
        !cdit::upload(sp, rsin.data(), rsin.size() * 4))
      return fail("rope upload");
    if (licm) {
      store->valid = true;
      store->f = f_lat;
      store->hp = hp;
      store->wp = wp;
    }
    active_rcos = rp;
    active_rsin = sp;
    return {};
  }

  // Text conditioning projection (pad raw states to text_len, text_embedding.0
  // -> GELU-tanh -> text_embedding.2). Step-invariant for a given text: cache
  // up to two device outputs keyed by a content hash.
  std::expected<void, std::string> prepare_context(
      std::span<const float> text, int64_t text_rows) {
    const int64_t dim = cfg.dim, text_len = cfg.text_len, td = cfg.text_dim;
    const size_t ctx_bytes = size_t(text_len * dim) * 4;
    const bool licm = licm_enabled();
    const uint64_t hash = licm ? floats_hash(text, text_rows) : 0;
    TextCacheEntry* hit = nullptr;
    if (licm) {
      for (TextCacheEntry& e : ctx_cache)
        if (e.valid && e.hash == hash && e.rows == text_rows &&
            e.bytes >= ctx_bytes) {
          hit = &e;
          break;
        }
    }
    if (hit != nullptr) {
      active_context = hit->data;
      return {};
    }
    std::vector<float> padded(size_t(text_len * td), 0.0f);
    std::memcpy(padded.data(), text.data(),
                size_t(text_rows * td) * sizeof(float));
    if (!cdit::upload(d_text_in.p, padded.data(), padded.size() * 4))
      return fail("text input upload");
    if (!mm(text0, static_cast<const float*>(d_text_in.p),
            static_cast<float*>(d_tx.p), int(text_len)))
      return std::unexpected("text_embedding.0 matmul failed");
    ++dispatch_count;
    if (!add_bias(text0, static_cast<float*>(d_tx.p), int(text_len)))
      return fail("text_embedding.0 bias");
    ++dispatch_count;
    if (!cdit::gelu_tanh(static_cast<const float*>(d_tx.p),
                         static_cast<float*>(d_tx.p),
                         long(text_len * dim)))
      return fail("text gelu");
    ++dispatch_count;
    void* target = nullptr;
    TextCacheEntry* store = nullptr;
    if (licm) {
      store = &ctx_cache[ctx_cache_next];
      ctx_cache_next ^= 1;
      if (store->bytes < ctx_bytes || store->data == nullptr) {
        cdit::device_free(store->data);
        *store = TextCacheEntry{};
        store->data = cdit::device_alloc(ctx_bytes);
        if (store->data != nullptr) store->bytes = ctx_bytes;
      }
      if (store->data == nullptr)
        return fail("text cache allocation");
      target = store->data;
    } else {
      if (!d_ctx.ensure(ctx_bytes)) return fail("text scratch allocation");
      target = d_ctx.p;
    }
    if (!mm(text2, static_cast<const float*>(d_tx.p),
            static_cast<float*>(target), int(text_len)))
      return std::unexpected("text_embedding.2 matmul failed");
    ++dispatch_count;
    if (!cdit::bias_add(static_cast<float*>(target),
                        static_cast<const float*>(text2.d_bias), int(dim),
                        long(text_len)))
      return fail("text_embedding.2 bias");
    ++dispatch_count;
    if (licm) {
      store->valid = true;
      store->hash = hash;
      store->rows = text_rows;
    }
    active_context = target;
    return {};
  }

  std::expected<void, std::string> hand_forward(int64_t f_lat, int64_t h_lat,
                                                int64_t w_lat, int64_t groups,
                                                int64_t split) {
    const int dim = int(cfg.dim), ffn = int(cfg.ffn_dim);
    const int heads = int(cfg.num_heads), hd = int(cfg.head_dim());
    const int pt = int(cfg.patch_t), ph = int(cfg.patch_h),
              pw = int(cfg.patch_w);
    const int64_t hp = h_lat / cfg.patch_h, wp = w_lat / cfg.patch_w;
    const int64_t tokens = f_lat * hp * wp;
    const int n = int(tokens);
    const long total = long(n) * dim;
    const float eps = cfg.eps;
    const float scale = 1.0f / std::sqrt(float(hd));
    const float* mod = static_cast<const float*>(d_mod.p);
    const float* rcos = static_cast<const float*>(active_rcos);
    const float* rsin = static_cast<const float*>(active_rsin);
    const float* ctx = static_cast<const float*>(active_context);
    const int64_t text_len = cfg.text_len;
    auto mod_at = [&](int64_t layer, int64_t k) {
      return mod + (size_t(layer) * 6 + size_t(k)) * size_t(groups) *
                       size_t(dim);
    };
    float* x = static_cast<float*>(d_x.p);
    float* y = static_cast<float*>(d_y.p);
    float* q = static_cast<float*>(d_q.p);
    float* k = static_cast<float*>(d_k.p);
    float* vv = static_cast<float*>(d_v.p);
    float* attn = static_cast<float*>(d_attn.p);
    float* proj = static_cast<float*>(d_proj.p);
    float* ffn_buf = static_cast<float*>(d_ffn.p);
    float* ctx_k = static_cast<float*>(d_ctx_k.p);
    float* ctx_v = static_cast<float*>(d_ctx_v.p);
    auto bump = [&](bool ok) {
      if (ok) ++dispatch_count;
      return ok;
    };
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      WanLayer& v = layers[size_t(l)];
      // self-attention
      if (!bump(cdit::ln_modulate(x, mod_at(l, 0), mod_at(l, 1), eps, y, dim,
                                  long(n), int(groups), long(split), 0)))
        return fail("wan self ln1");
      if (!bump(mm(v.q, y, q, n)) || !bump(add_bias(v.q, q, n)))
        return std::unexpected("wan self q matmul failed");
      if (!bump(mm(v.k, y, k, n)) || !bump(add_bias(v.k, k, n)))
        return std::unexpected("wan self k matmul failed");
      if (!bump(mm(v.v, y, vv, n)) || !bump(add_bias(v.v, vv, n)))
        return std::unexpected("wan self v matmul failed");
      if (!bump(cdit::rms_norm_rope(q, static_cast<const float*>(v.d_qn), rcos,
                                    rsin, eps, q, heads, hd, long(n), long(n))))
        return fail("wan self q norm+rope");
      if (!bump(cdit::rms_norm_rope(k, static_cast<const float*>(v.d_kn), rcos,
                                    rsin, eps, k, heads, hd, long(n), long(n))))
        return fail("wan self k norm+rope");
      if (!bump(cdit::sdpa(q, k, vv, long(n), long(n), heads, hd, scale,
                           attn, 1)))
        return fail("wan self sdpa");
      if (!bump(mm(v.o, attn, proj, n)) || !bump(add_bias(v.o, proj, n)))
        return std::unexpected("wan self o matmul failed");
      if (!bump(cdit::gated_add(x, proj, mod_at(l, 2), x, dim, long(n),
                                int(groups), long(split), 0)))
        return fail("wan self gate");
      // cross-attention
      if (!bump(cdit::ln_affine(x, static_cast<const float*>(v.d_norm3_w),
                                static_cast<const float*>(v.d_norm3_b), eps, y,
                                dim, long(n))))
        return fail("wan cross ln");
      if (!bump(mm(v.ca_q, y, q, n)) || !bump(add_bias(v.ca_q, q, n)))
        return std::unexpected("wan cross q matmul failed");
      if (!bump(cdit::rms_norm(q, static_cast<const float*>(v.d_ca_qn), eps, q,
                               dim, long(n))))
        return fail("wan cross q norm");
      if (!bump(mm(v.ca_k, ctx, ctx_k, int(text_len))) ||
          !bump(add_bias(v.ca_k, ctx_k, int(text_len))))
        return std::unexpected("wan cross k matmul failed");
      if (!bump(cdit::rms_norm(ctx_k, static_cast<const float*>(v.d_ca_kn), eps,
                               ctx_k, dim, long(text_len))))
        return fail("wan cross k norm");
      if (!bump(mm(v.ca_v, ctx, ctx_v, int(text_len))) ||
          !bump(add_bias(v.ca_v, ctx_v, int(text_len))))
        return std::unexpected("wan cross v matmul failed");
      if (!bump(cdit::sdpa(q, ctx_k, ctx_v, long(n), long(text_len), heads, hd,
                           scale, attn, 1)))
        return fail("wan cross sdpa");
      if (!bump(mm(v.ca_o, attn, proj, n)) || !bump(add_bias(v.ca_o, proj, n)))
        return std::unexpected("wan cross o matmul failed");
      if (!bump(cdit::add(x, proj, x, total))) return fail("wan cross add");
      // ffn
      if (!bump(cdit::ln_modulate(x, mod_at(l, 3), mod_at(l, 4), eps, y, dim,
                                  long(n), int(groups), long(split), 0)))
        return fail("wan ffn ln2");
      if (!bump(mm(v.ffn0, y, ffn_buf, n)) || !bump(add_bias(v.ffn0, ffn_buf, n)))
        return std::unexpected("wan ffn0 matmul failed");
      if (!bump(cdit::gelu_tanh(ffn_buf, ffn_buf, long(n) * ffn)))
        return fail("wan ffn gelu");
      if (!bump(mm(v.ffn2, ffn_buf, proj, n)) || !bump(add_bias(v.ffn2, proj, n)))
        return std::unexpected("wan ffn2 matmul failed");
      if (!bump(cdit::gated_add(x, proj, mod_at(l, 5), x, dim, long(n),
                                int(groups), long(split), 0)))
        return fail("wan ffn gate");
    }
    // head
    const float* head_modp = static_cast<const float*>(d_head_mod.p);
    const float* head_scale = head_modp + groups * dim;
    if (!bump(cdit::ln_modulate(x, head_modp, head_scale, eps, y, dim, long(n),
                                int(groups), long(split), 0)))
      return fail("wan head ln");
    float* head_out = static_cast<float*>(d_head.p);
    if (!bump(mm(head_w, y, head_out, n)) || !bump(add_bias(head_w, head_out, n)))
      return std::unexpected("wan head matmul failed");
    if (!bump(cdit::unpatchify(head_out, static_cast<float*>(d_hidden.p),
                               int(cfg.out_dim), long(f_lat), long(h_lat),
                               long(w_lat), pt, ph, pw)))
      return fail("wan unpatchify");
    return {};
  }

  std::expected<void, std::string> forward_impl(
      std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
      int64_t w_lat, std::span<const float> token_timesteps,
      std::span<const float> text, std::vector<float>& out,
      int64_t step_index = -1, int64_t step_total = 0, int64_t branch = 0) {
    dispatch_count = 0;
    const int64_t dim = cfg.dim;
    if (f_lat <= 0 || h_lat <= 0 || w_lat <= 0)
      return std::unexpected("wan dit: bad latent geometry");
    if (h_lat % cfg.patch_h != 0 || w_lat % cfg.patch_w != 0)
      return std::unexpected(
          "wan dit: latent grid must divide by the patch size");
    const int64_t hp = h_lat / cfg.patch_h, wp = w_lat / cfg.patch_w;
    const int64_t tokens = f_lat * hp * wp;
    if (hidden.size() !=
        size_t(cfg.in_dim * f_lat * h_lat * w_lat))
      return std::unexpected("wan dit: hidden size mismatch");
    if (token_timesteps.size() != size_t(tokens))
      return std::unexpected("wan dit: token_timesteps size mismatch");
    if (text.size() % size_t(cfg.text_dim) != 0)
      return std::unexpected("wan dit: text size mismatch");
    const int64_t text_rows = int64_t(text.size()) / cfg.text_dim;
    if (text_rows <= 0 || text_rows > cfg.text_len)
      return std::unexpected("wan dit: text rows out of range");

    // Per-token timestep groups: at most two distinct values in contiguous
    // runs, in first-appearance order (matching the reference's group ids and
    // the plan's group_split).
    const float ts0 = token_timesteps[0];
    int64_t split = tokens;
    for (int64_t t = 0; t < tokens; ++t) {
      if (token_timesteps[size_t(t)] != ts0) {
        split = t;
        break;
      }
    }
    int64_t groups = 1;
    float ts_group[2] = {ts0, ts0};
    if (split < tokens) {
      const float ts1 = token_timesteps[size_t(split)];
      for (int64_t t = split; t < tokens; ++t)
        if (token_timesteps[size_t(t)] != ts1)
          return std::unexpected(
              "wan dit: token timesteps must form at most two contiguous groups");
      groups = 2;
      ts_group[1] = ts1;
    }
    mod_groups = groups;

    if (streaming)
      return stream_forward_impl(hidden, f_lat, h_lat, w_lat, text, tokens,
                                 groups, split, ts_group, out, step_index,
                                 step_total, branch);

    if (auto r = ensure_resident(); !r) return std::unexpected(r.error());
    if (!ensure_buffers(tokens, cfg.text_len, f_lat, h_lat, w_lat))
      return fail("wan device scratch allocation");

    std::vector<float> mod_host, headmod_host;
    if (auto r = prepare_modulation(groups, ts_group, mod_host, headmod_host);
        !r)
      return std::unexpected(r.error());
    if (!cdit::upload(d_mod.p, mod_host.data(), mod_host.size() * 4) ||
        !cdit::upload(d_head_mod.p, headmod_host.data(),
                      headmod_host.size() * 4))
      return fail("modulation upload");
    if (auto r = prepare_rope(f_lat, hp, wp); !r)
      return std::unexpected(r.error());
    if (auto r = prepare_context(text, text_rows); !r)
      return std::unexpected(r.error());

    // Patch embedding: hidden -> patches -> x (through patch_w + bias).
    if (!cdit::upload(d_hidden.p, hidden.data(), hidden.size() * 4))
      return fail("input upload");
    if (!cdit::patchify_strided(
            static_cast<const float*>(d_hidden.p),
            static_cast<float*>(d_patch.p), int(cfg.in_dim), long(f_lat),
            long(h_lat), long(w_lat), int(cfg.patch_t), int(cfg.patch_h),
            int(cfg.patch_w), long(patch_w.cols)))
      return fail("wan patchify");
    ++dispatch_count;
    if (!mm(patch_w, static_cast<const float*>(d_patch.p),
            static_cast<float*>(d_x.p), int(tokens)))
      return std::unexpected("wan patch_embedding matmul failed");
    ++dispatch_count;
    if (!add_bias(patch_w, static_cast<float*>(d_x.p), int(tokens)))
      return fail("wan patch_embedding bias");
    ++dispatch_count;

    if (clo_enabled()) {
      int slot = -1;
      for (int i = 0; i < kCloSlots; ++i) {
        CloState& c = clo_slots[i];
        if (c.built && c.f_lat == f_lat && c.h_lat == h_lat &&
            c.w_lat == w_lat && c.text_len == cfg.text_len &&
            c.groups == groups && c.group_split == split) {
          slot = i;
          break;
        }
      }
      if (slot < 0) {
        slot = clo_next;
        clo_next = (clo_next + 1) % kCloSlots;
        if (auto r = clo_build_impl(clo_slots[slot], f_lat, h_lat, w_lat,
                                    cfg.text_len, groups, split, 1);
            !r)
          return std::unexpected(r.error());
      }
      CloState& clo = clo_slots[slot];
      if (auto r = ensure_workspace(); !r) return std::unexpected(r.error());
      const StepCacheTier tier = step_cache_tier();
      const size_t residual_elements = size_t(clo.residual_elements);
      const bool cache_ctx =
          tier != StepCacheTier::Off && step_index >= 0 && step_total >= 1 &&
          clo.final_begin > 0 && clo.residual_class >= 0 &&
          residual_elements == size_t(tokens) * size_t(dim);
      bool step_skip = false;
      StepSlot* slotp = nullptr;
      if (cache_ctx) {
        slotp = find_step_slot(false, branch, f_lat, h_lat, w_lat,
                               cfg.text_len, 1, step_total, step_index == 0);
        step_xin.resize(residual_elements);
        if (!cdit::download(step_xin.data(), d_x.p, residual_elements * 4))
          return fail("step cache input download");
        const bool middle = step_index >= 2 && step_index < step_total - 2;
        const double thr = step_cache_threshold(tier);
        const int64_t max_age = step_cache_max_age(tier);
        if (middle && slotp->have_delta &&
            slotp->delta.size() == residual_elements && slotp->have_rate &&
            slotp->last_rate <= thr && slotp->skip_age < max_age) {
          step_skip = true;
          ++slotp->skip_age;
        } else {
          slotp->skip_age = 0;
        }
        if (branch == 0) {
          seq_dec_step = step_index;
          seq_dec_total = step_total;
          seq_dec_f = f_lat;
          seq_dec_h = h_lat;
          seq_dec_w = w_lat;
          seq_dec_text = cfg.text_len;
          seq_dec_skip = step_skip;
        } else if (seq_dec_step == step_index &&
                   seq_dec_total == step_total &&
                   seq_dec_f == f_lat && seq_dec_h == h_lat &&
                   seq_dec_w == w_lat && seq_dec_text == cfg.text_len) {
          if (!seq_dec_skip) {
            step_skip = false;
            slotp->skip_age = 0;
          } else if (slotp->have_delta &&
                     slotp->delta.size() == residual_elements &&
                     !step_skip) {
            step_skip = true;
            ++slotp->skip_age;
          }
        }
        std::fprintf(stderr,
                     "[wan.step_cache] step=%lld/%lld branch=%lld "
                     "rate=%.6f age=%lld threshold=%.4f action=%s\n",
                     (long long)step_index, (long long)step_total,
                     (long long)branch, slotp->last_rate,
                     (long long)slotp->skip_age, thr,
                     step_skip ? "skip" : "full");
        slotp->xin_prev.swap(step_xin);
        slotp->have_prev = true;
      }
      if (step_skip) {
        step_xafter.resize(residual_elements);
        for (size_t i = 0; i < residual_elements; ++i)
          step_xafter[i] = slotp->xin_prev[i] + slotp->delta[i];
        void* residual = clo_buf_ptr(clo, clo.residual_class);
        if (residual == nullptr)
          return std::unexpected("Wan step cache: residual buffer missing");
        if (!cdit::upload(residual, step_xafter.data(),
                          residual_elements * 4))
          return fail("step cache residual upload");
        if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                       clo.nodes.size());
            !r)
          return std::unexpected(r.error());
      } else if (slotp != nullptr) {
        if (auto r = clo_forward_range(clo, 0, size_t(clo.final_begin)); !r)
          return std::unexpected(r.error());
        void* residual = clo_buf_ptr(clo, clo.residual_class);
        if (residual == nullptr)
          return std::unexpected("Wan step cache: residual buffer missing");
        step_xafter.resize(residual_elements);
        if (!cdit::download(step_xafter.data(), residual,
                            residual_elements * 4))
          return fail("step cache residual download");
        std::vector<float> new_delta(residual_elements);
        for (size_t i = 0; i < residual_elements; ++i)
          new_delta[i] = step_xafter[i] - slotp->xin_prev[i];
        if (slotp->have_delta && slotp->delta.size() == residual_elements &&
            slotp->delta_step < step_index) {
          slotp->last_rate =
              rel_l1(new_delta.data(), slotp->delta.data(),
                     residual_elements) /
              double(step_index - slotp->delta_step);
          slotp->have_rate = true;
        }
        slotp->delta.swap(new_delta);
        slotp->delta_step = step_index;
        slotp->have_delta = true;
        slotp->skip_age = 0;
        if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                       clo.nodes.size());
            !r)
          return std::unexpected(r.error());
      } else {
        if (auto r = clo_forward_range(clo, 0, clo.nodes.size()); !r)
          return std::unexpected(r.error());
      }
      const float* op =
          static_cast<const float*>(clo_buf_ptr(clo, clo.output_class));
      if (op == nullptr)
        return std::unexpected("Wan CLO: output buffer missing");
      if (!cdit::unpatchify(op, static_cast<float*>(d_hidden.p),
                            int(cfg.out_dim), long(f_lat), long(h_lat),
                            long(w_lat), int(cfg.patch_t), int(cfg.patch_h),
                            int(cfg.patch_w)))
        return fail("wan unpatchify");
      ++dispatch_count;
    } else {
      if (auto r = hand_forward(f_lat, h_lat, w_lat, groups, split); !r)
        return std::unexpected(r.error());
    }

    out.resize(size_t(cfg.out_dim * f_lat * h_lat * w_lat));
    if (!cdit::download(out.data(), d_hidden.p, out.size() * 4))
      return fail("wan output download");
    return {};
  }

  // Cond+uncond CFG forward merged into one batch=2 pass (shared timestep
  // modulation and RoPE, concatenated contexts and residual rows). Falls back
  // to two sequential forward_impl calls when disabled, on the hand route,
  // without LICM scratch reuse, or when the device budget rejects the arena.
  std::expected<void, std::string> forward_cfg_impl(
      std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
      int64_t w_lat, std::span<const float> token_timesteps,
      std::span<const float> text_cond, std::span<const float> text_uncond,
      std::vector<float>& out_cond, std::vector<float>& out_uncond,
      int64_t step_index, int64_t step_total, bool& batched) {
    batched = false;
    auto sequential = [&]() -> std::expected<void, std::string> {
      if (auto r = forward_impl(hidden, f_lat, h_lat, w_lat,
                                token_timesteps, text_cond, out_cond,
                                step_index, step_total, 0);
          !r)
        return r;
      return forward_impl(hidden, f_lat, h_lat, w_lat, token_timesteps,
                          text_uncond, out_uncond, step_index, step_total, 1);
    };
    if (streaming || !cfg_batch_requested() || !clo_enabled() ||
        !licm_enabled())
      return sequential();
    dispatch_count = 0;
    const int64_t dim = cfg.dim;
    if (f_lat <= 0 || h_lat <= 0 || w_lat <= 0)
      return std::unexpected("wan dit: bad latent geometry");
    if (h_lat % cfg.patch_h != 0 || w_lat % cfg.patch_w != 0)
      return std::unexpected(
          "wan dit: latent grid must divide by the patch size");
    const int64_t hp = h_lat / cfg.patch_h, wp = w_lat / cfg.patch_w;
    const int64_t tokens = f_lat * hp * wp;
    if (hidden.size() != size_t(cfg.in_dim * f_lat * h_lat * w_lat))
      return std::unexpected("wan dit: hidden size mismatch");
    if (token_timesteps.size() != size_t(tokens))
      return std::unexpected("wan dit: token_timesteps size mismatch");
    if (text_cond.size() % size_t(cfg.text_dim) != 0 ||
        text_uncond.size() % size_t(cfg.text_dim) != 0)
      return std::unexpected("wan dit: text size mismatch");
    const int64_t cond_rows = int64_t(text_cond.size()) / cfg.text_dim;
    const int64_t uncond_rows = int64_t(text_uncond.size()) / cfg.text_dim;
    if (cond_rows <= 0 || cond_rows > cfg.text_len || uncond_rows <= 0 ||
        uncond_rows > cfg.text_len)
      return std::unexpected("wan dit: text rows out of range");

    const float ts0 = token_timesteps[0];
    int64_t split = tokens;
    for (int64_t t = 0; t < tokens; ++t) {
      if (token_timesteps[size_t(t)] != ts0) {
        split = t;
        break;
      }
    }
    int64_t groups = 1;
    float ts_group[2] = {ts0, ts0};
    if (split < tokens) {
      const float ts1 = token_timesteps[size_t(split)];
      for (int64_t t = split; t < tokens; ++t)
        if (token_timesteps[size_t(t)] != ts1)
          return std::unexpected(
              "wan dit: token timesteps must form at most two contiguous groups");
      groups = 2;
      ts_group[1] = ts1;
    }
    mod_groups = groups;

    if (cfg_denied.set && cfg_denied.f_lat == f_lat &&
        cfg_denied.h_lat == h_lat && cfg_denied.w_lat == w_lat &&
        cfg_denied.groups == groups && cfg_denied.split == split) {
      uint64_t free_now = 0;
      if (!planner::device::free_bytes(&free_now) ||
          free_now < cfg_denied.free_at + 64ull * 1024 * 1024)
        return sequential();
    }

    if (auto r = ensure_resident(); !r) return std::unexpected(r.error());
    if (!ensure_buffers(tokens * 2, cfg.text_len, f_lat, h_lat, w_lat))
      return fail("wan device scratch allocation");
    if (!d_ctx.ensure(size_t(2 * cfg.text_len * dim) * 4))
      return fail("batched context allocation");

    std::vector<float> mod_host, headmod_host;
    if (auto r = prepare_modulation(groups, ts_group, mod_host, headmod_host);
        !r)
      return std::unexpected(r.error());
    if (!cdit::upload(d_mod.p, mod_host.data(), mod_host.size() * 4) ||
        !cdit::upload(d_head_mod.p, headmod_host.data(),
                      headmod_host.size() * 4))
      return fail("modulation upload");
    if (auto r = prepare_rope(f_lat, hp, wp); !r)
      return std::unexpected(r.error());
    if (auto r = prepare_context(text_cond, cond_rows); !r)
      return std::unexpected(r.error());
    const float* c_ctx = static_cast<const float*>(active_context);
    if (auto r = prepare_context(text_uncond, uncond_rows); !r)
      return std::unexpected(r.error());
    const float* u_ctx = static_cast<const float*>(active_context);
    if (c_ctx == nullptr || u_ctx == nullptr)
      return std::unexpected("wan dit: missing context");
    const size_t ctx_bytes = size_t(cfg.text_len * dim) * 4;
    if (!cdit::copy_d2d(d_ctx.p, c_ctx, ctx_bytes) ||
        !cdit::copy_d2d(static_cast<std::byte*>(d_ctx.p) + ctx_bytes, u_ctx,
                        ctx_bytes))
      return fail("batched context copy");
    active_context = d_ctx.p;

    // Patch embedding of both CFG halves into one [2*tokens, dim] residual.
    const size_t patch_f = size_t(tokens) * size_t(patch_w.cols);
    if (!cdit::upload(d_hidden.p, hidden.data(), hidden.size() * 4) ||
        !cdit::patchify_strided(
            static_cast<const float*>(d_hidden.p),
            static_cast<float*>(d_patch.p), int(cfg.in_dim), long(f_lat),
            long(h_lat), long(w_lat), int(cfg.patch_t), int(cfg.patch_h),
            int(cfg.patch_w), long(patch_w.cols)))
      return fail("wan patchify cond");
    if (!cdit::upload(d_hidden.p, hidden.data(), hidden.size() * 4) ||
        !cdit::patchify_strided(
            static_cast<const float*>(d_hidden.p),
            static_cast<float*>(d_patch.p) + patch_f, int(cfg.in_dim),
            long(f_lat), long(h_lat), long(w_lat), int(cfg.patch_t),
            int(cfg.patch_h), int(cfg.patch_w), long(patch_w.cols)))
      return fail("wan patchify uncond");
    ++dispatch_count;
    if (!mm(patch_w, static_cast<const float*>(d_patch.p),
            static_cast<float*>(d_x.p), int(tokens * 2)))
      return std::unexpected("wan patch_embedding matmul failed");
    ++dispatch_count;
    if (!add_bias(patch_w, static_cast<float*>(d_x.p), int(tokens * 2)))
      return fail("wan patch_embedding bias");
    ++dispatch_count;

    int slot = -1;
    for (int i = 0; i < kCloSlots; ++i) {
      CloState& c = clo_slots[i];
      if (c.built && c.batch == 2 && c.f_lat == f_lat && c.h_lat == h_lat &&
          c.w_lat == w_lat && c.text_len == cfg.text_len &&
          c.groups == groups && c.group_split == split) {
        slot = i;
        break;
      }
    }
    if (slot < 0) {
      slot = clo_next;
      clo_next = (clo_next + 1) % kCloSlots;
      bool denied = false;
      if (auto r = clo_build_impl(clo_slots[slot], f_lat, h_lat, w_lat,
                                  cfg.text_len, groups, split, 2, &denied);
          !r)
        return std::unexpected(r.error());
      if (denied) {
        uint64_t free_now = 0;
        (void)planner::device::free_bytes(&free_now);
        cfg_denied = CfgDenied{true, f_lat, h_lat, w_lat, groups, split,
                               free_now};
        return sequential();
      }
    }
    CloState& clo = clo_slots[slot];
    if (!clo.built) return sequential();
    if (auto r = ensure_workspace(); !r) return std::unexpected(r.error());

    const StepCacheTier tier = step_cache_tier();
    const size_t half_elems = size_t(tokens) * size_t(dim);
    const size_t residual_elements = size_t(clo.residual_elements);
    const bool cache_ctx =
        tier != StepCacheTier::Off && step_index >= 0 && step_total >= 1 &&
        clo.final_begin > 0 && clo.residual_class >= 0 &&
        residual_elements == 2 * half_elems;
    bool step_skip = false;
    StepSlot* cond_slot = nullptr;
    StepSlot* uncond_slot = nullptr;
    if (cache_ctx) {
      cond_slot = find_step_slot(true, 0, f_lat, h_lat, w_lat, cfg.text_len, 2,
                                 step_total, step_index == 0);
      uncond_slot = find_step_slot(true, 1, f_lat, h_lat, w_lat, cfg.text_len,
                                   2, step_total, step_index == 0);
      step_xin.resize(residual_elements);
      if (!cdit::download(step_xin.data(), d_x.p, residual_elements * 4))
        return fail("step cache input download");
      const bool middle = step_index >= 2 && step_index < step_total - 2;
      const double thr = step_cache_threshold(tier);
      const int64_t max_age = step_cache_max_age(tier);
      const bool have_both =
          cond_slot->have_delta && cond_slot->delta.size() == half_elems &&
          uncond_slot->have_delta && uncond_slot->delta.size() == half_elems;
      const bool stable_both =
          cond_slot->have_rate && uncond_slot->have_rate &&
          cond_slot->last_rate <= thr && uncond_slot->last_rate <= thr;
      if (have_both && middle && stable_both &&
          cond_slot->skip_age < max_age && uncond_slot->skip_age < max_age) {
        step_skip = true;
        ++cond_slot->skip_age;
        ++uncond_slot->skip_age;
      } else {
        cond_slot->skip_age = 0;
        uncond_slot->skip_age = 0;
      }
      std::fprintf(stderr,
                   "[wan.step_cache] step=%lld/%lld branch=cfg "
                   "rate_cond=%.6f rate_uncond=%.6f age=%lld "
                   "threshold=%.4f action=%s\n",
                   (long long)step_index, (long long)step_total,
                   cond_slot->last_rate, uncond_slot->last_rate,
                   (long long)cond_slot->skip_age, thr,
                   step_skip ? "skip" : "full");
      cond_slot->xin_prev.assign(step_xin.begin(),
                                 step_xin.begin() + long(half_elems));
      uncond_slot->xin_prev.assign(step_xin.begin() + long(half_elems),
                                   step_xin.end());
      cond_slot->have_prev = true;
      uncond_slot->have_prev = true;
    }
    if (step_skip) {
      step_xafter.resize(residual_elements);
      for (size_t i = 0; i < half_elems; ++i) {
        step_xafter[i] = cond_slot->xin_prev[i] + cond_slot->delta[i];
        step_xafter[half_elems + i] =
            uncond_slot->xin_prev[i] + uncond_slot->delta[i];
      }
      void* residual = clo_buf_ptr(clo, clo.residual_class);
      if (residual == nullptr)
        return std::unexpected("Wan step cache: residual buffer missing");
      if (!cdit::upload(residual, step_xafter.data(), residual_elements * 4))
        return fail("step cache residual upload");
      if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                     clo.nodes.size());
          !r)
        return std::unexpected(r.error());
    } else if (cond_slot != nullptr) {
      if (auto r = clo_forward_range(clo, 0, size_t(clo.final_begin)); !r)
        return std::unexpected(r.error());
      void* residual = clo_buf_ptr(clo, clo.residual_class);
      if (residual == nullptr)
        return std::unexpected("Wan step cache: residual buffer missing");
      step_xafter.resize(residual_elements);
      if (!cdit::download(step_xafter.data(), residual,
                          residual_elements * 4))
        return fail("step cache residual download");
      auto update_slot = [&](StepSlot* s, size_t off) {
        std::vector<float> new_delta(half_elems);
        for (size_t i = 0; i < half_elems; ++i)
          new_delta[i] = step_xafter[off + i] - s->xin_prev[i];
        if (s->have_delta && s->delta.size() == half_elems &&
            s->delta_step < step_index) {
          s->last_rate =
              rel_l1(new_delta.data(), s->delta.data(), half_elems) /
              double(step_index - s->delta_step);
          s->have_rate = true;
        }
        s->delta.swap(new_delta);
        s->delta_step = step_index;
        s->have_delta = true;
        s->skip_age = 0;
      };
      update_slot(cond_slot, 0);
      update_slot(uncond_slot, half_elems);
      if (auto r = clo_forward_range(clo, size_t(clo.final_begin),
                                     clo.nodes.size());
          !r)
        return std::unexpected(r.error());
    } else {
      if (auto r = clo_forward_range(clo, 0, clo.nodes.size()); !r)
        return std::unexpected(r.error());
    }

    const float* op =
        static_cast<const float*>(clo_buf_ptr(clo, clo.output_class));
    if (op == nullptr)
      return std::unexpected("Wan CLO: output buffer missing");
    const size_t out_half = size_t(tokens) * size_t(cfg.out_dim) *
                            size_t(cfg.patch_t) * size_t(cfg.patch_h) *
                            size_t(cfg.patch_w);
    const size_t out_size = size_t(cfg.out_dim * f_lat * h_lat * w_lat);
    out_cond.resize(out_size);
    out_uncond.resize(out_size);
    if (!cdit::unpatchify(op, static_cast<float*>(d_hidden.p), int(cfg.out_dim),
                          long(f_lat), long(h_lat), long(w_lat),
                          int(cfg.patch_t), int(cfg.patch_h),
                          int(cfg.patch_w)) ||
        !cdit::download(out_cond.data(), d_hidden.p, out_size * 4))
      return fail("wan unpatchify cond");
    if (!cdit::unpatchify(op + out_half, static_cast<float*>(d_hidden.p),
                          int(cfg.out_dim), long(f_lat), long(h_lat),
                          long(w_lat), int(cfg.patch_t), int(cfg.patch_h),
                          int(cfg.patch_w)) ||
        !cdit::download(out_uncond.data(), d_hidden.p, out_size * 4))
      return fail("wan unpatchify uncond");
    ++dispatch_count;
    batched = true;
    return {};
  }


  // --- A14B GGUF layer streaming -------------------------------------------

  struct StreamSpec {
    const char* suffix;
    uint64_t rows, cols;
  };
  std::array<StreamSpec, 10> stream_specs() const {
    const uint64_t d = uint64_t(cfg.dim), f = uint64_t(cfg.ffn_dim);
    return std::array<StreamSpec, 10>{
        StreamSpec{"self_attn.q.weight", d, d},
        StreamSpec{"self_attn.k.weight", d, d},
        StreamSpec{"self_attn.v.weight", d, d},
        StreamSpec{"self_attn.o.weight", d, d},
        StreamSpec{"cross_attn.q.weight", d, d},
        StreamSpec{"cross_attn.k.weight", d, d},
        StreamSpec{"cross_attn.v.weight", d, d},
        StreamSpec{"cross_attn.o.weight", d, d},
        StreamSpec{"ffn.0.weight", f, d},
        StreamSpec{"ffn.2.weight", d, f}};
  }

  std::expected<std::vector<float>, std::string> gguf_f32_tensor(
      const std::string& name, uint64_t n) {
    const gguf::TensorInfo* ti = gguf_reader->tensor(name);
    if (ti == nullptr)
      return std::unexpected("wan gguf: missing tensor " + name);
    if (ti->n_elements != n)
      return std::unexpected("wan gguf: " + name + " has " +
                             std::to_string(ti->n_elements) +
                             " elements, expected " + std::to_string(n));
    auto data = gguf_reader->tensor_data(*ti);
    if (!data)
      return std::unexpected("wan gguf: unreadable tensor " + name);
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    if (ti->type == 0) {  // F32
      if (data->size() != size_t(n) * 4)
        return std::unexpected("wan gguf: " + name + " bad F32 size");
      std::memcpy(out.data(), data->data(), size_t(n) * 4);
    } else if (ti->type == 1) {  // F16
      if (data->size() != size_t(n) * 2)
        return std::unexpected("wan gguf: " + name + " bad F16 size");
      const std::byte* raw = data->data();
      for (uint64_t i = 0; i < n; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, raw + size_t(i) * 2, 2);
        out[size_t(i)] = f16_bits_to_f32(h);
      }
    } else {
      return std::unexpected("wan gguf: " + name + " has type " +
                             std::string(gguf::ggml_type_name(ti->type)) +
                             ", expected F16/F32");
    }
    (void)gguf_reader->release(*data);
    return out;
  }

  std::expected<void, std::string> load_gguf_small_task(Task& task) {
    const gguf::TensorInfo* ti = gguf_reader->tensor(task.name);
    if (ti == nullptr)
      return std::unexpected("wan gguf: missing tensor " + task.name);
    const uint64_t src_cols = task.source_cols();
    if (ti->dims.size() < 2 || ti->dims.back() != task.rows)
      return std::unexpected("wan gguf: " + task.name + " shape mismatch");
    uint64_t prod = 1;
    for (size_t i = 0; i + 1 < ti->dims.size(); ++i) prod *= ti->dims[i];
    if (prod != src_cols)
      return std::unexpected("wan gguf: " + task.name +
                             " contiguous length mismatch");
    if (ti->n_elements != task.rows * src_cols)
      return std::unexpected("wan gguf: " + task.name +
                             " element count mismatch");
    auto flat = gguf_f32_tensor(task.name, task.rows * src_cols);
    if (!flat) return std::unexpected(flat.error());
    QMat& m = *task.dst;
    m.rows = task.rows;
    m.cols = task.cols;
    const quant::QuantType qt = task.quant;
    if (row_bytes_for(qt, task.cols) == 0 ||
        task.cols % quant::quant_type_info(qt)->block_size != 0)
      return std::unexpected("wan gguf: " + task.name +
                             " columns not divisible by quant block");
    m.bytes.resize(size_t(task.expected_bytes()));
    const unsigned threads = convert_threads();
    const uint64_t rows = task.rows;
    if (threads <= 1 || rows < 2) {
      convert_rows_f32(qt, flat->data(), src_cols, task.cols, m.bytes.data(), 0,
                       rows);
    } else {
      std::vector<std::thread> workers;
      const uint64_t nthreads = std::min<uint64_t>(threads, rows);
      for (uint64_t t = 0; t < nthreads; ++t) {
        const uint64_t begin = rows * t / nthreads;
        const uint64_t end = rows * (t + 1) / nthreads;
        workers.emplace_back(convert_rows_f32, qt, flat->data(), src_cols,
                             task.cols, m.bytes.data(), begin, end);
      }
      for (auto& w : workers) w.join();
    }
    m.tensor = quant::QuantizedTensor(qt, {task.cols, task.rows}, m.bytes);
    if (!m.tensor.valid())
      return std::unexpected("wan gguf: invalid quantized tensor " +
                             task.name);
    if (!upload_qmat(m))
      return std::unexpected("wan gguf: device upload failed for " +
                             task.name);
    if (task.has_bias) {
      auto b = gguf_f32_tensor(task.bias, task.rows);
      if (!b) return std::unexpected(b.error());
      m.bias = std::move(*b);
      m.d_bias = upload_f32(m.bias);
      if (m.d_bias == nullptr)
        return std::unexpected("wan gguf: bias upload failed for " +
                               task.bias);
    }
    return {};
  }

  std::expected<void, std::string> load_gguf_norms() {
    const uint64_t d = uint64_t(cfg.dim);
    struct Field {
      const char* suffix;
      std::vector<float>* dst;
      void** device;
    };
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "blocks." + std::to_string(l) + ".";
      WanLayer& v = layers[size_t(l)];
      for (Field fld :
           {Field{"self_attn.norm_q.weight", &v.qn, &v.d_qn},
            Field{"self_attn.norm_k.weight", &v.kn, &v.d_kn},
            Field{"cross_attn.norm_q.weight", &v.ca_qn, &v.d_ca_qn},
            Field{"cross_attn.norm_k.weight", &v.ca_kn, &v.d_ca_kn},
            Field{"norm3.weight", &v.norm3_w, &v.d_norm3_w},
            Field{"norm3.bias", &v.norm3_b, &v.d_norm3_b}}) {
        auto got = gguf_f32_tensor(p + fld.suffix, d);
        if (!got) return std::unexpected(got.error());
        *fld.dst = std::move(*got);
        *fld.device = upload_f32(*fld.dst);
        if (*fld.device == nullptr)
          return std::unexpected("wan gguf: norm upload failed");
      }
      auto mod = gguf_f32_tensor(p + "modulation", 6 * d);
      if (!mod) return std::unexpected(mod.error());
      v.mod = std::move(*mod);
    }
    auto hm = gguf_f32_tensor("head.modulation", 2 * d);
    if (!hm) return std::unexpected(hm.error());
    head_mod = std::move(*hm);
    return {};
  }

  std::expected<void, std::string> load_gguf_layer_biases() {
    const auto specs = stream_specs();
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "blocks." + std::to_string(l) + ".";
      WanLayer& v = layers[size_t(l)];
      QMat* qm[kStreamW] = {&v.q, &v.k, &v.v, &v.o, &v.ca_q,
                            &v.ca_k, &v.ca_v, &v.ca_o, &v.ffn0, &v.ffn2};
      for (int j = 0; j < kStreamW; ++j) {
        QMat& m = *qm[j];
        m.rows = specs[size_t(j)].rows;
        m.cols = specs[size_t(j)].cols;
        std::string suffix = specs[size_t(j)].suffix;
        const std::string bname =
            p + suffix.substr(0, suffix.size() - strlen(".weight")) + ".bias";
        auto b = gguf_f32_tensor(bname, m.rows);
        if (!b) return std::unexpected(b.error());
        m.bias = std::move(*b);
        m.d_bias = upload_f32(m.bias);
        if (m.d_bias == nullptr)
          return std::unexpected("wan gguf: bias upload failed for " + bname);
      }
    }
    return {};
  }

  std::expected<void, std::string> load_gguf_stream_blocks() {
    const auto specs = stream_specs();
    stream_blocks.clear();
    stream_blocks.resize(size_t(cfg.num_layers));
    stream_block_bytes = 0;
    stream_file_index_ok = gguf_reader->is_mapped() &&
                           !gguf_reader->is_split() &&
                           gguf_reader->storage().data() != nullptr;
    stream_file_offsets.assign(size_t(cfg.num_layers) * size_t(kStreamW), 0);
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "blocks." + std::to_string(l) + ".";
      StreamBlock& blk = stream_blocks[size_t(l)];
      size_t offset = 0;
      for (int j = 0; j < kStreamW; ++j) {
        const std::string name = p + specs[size_t(j)].suffix;
        const gguf::TensorInfo* ti = gguf_reader->tensor(name);
        if (ti == nullptr)
          return std::unexpected("wan gguf: missing tensor " + name);
        if (ti->dims.size() != 2 || ti->dims[0] != specs[size_t(j)].cols ||
            ti->dims[1] != specs[size_t(j)].rows ||
            ti->n_elements !=
                specs[size_t(j)].rows * specs[size_t(j)].cols)
          return std::unexpected("wan gguf: " + name + " shape mismatch");
        auto data = gguf_reader->tensor_data(*ti);
        if (!data)
          return std::unexpected("wan gguf: unreadable tensor " + name);
        if (!ti->byte_size || *ti->byte_size != data->size())
          return std::unexpected("wan gguf: " + name + " byte size mismatch");
        if (stream_file_index_ok) {
          if (ti->shard != 0) {
            stream_file_index_ok = false;
          } else {
            const auto* base = gguf_reader->storage().data();
            const auto* p0 = reinterpret_cast<const std::byte*>(data->data());
            stream_file_offsets[size_t(l) * size_t(kStreamW) + size_t(j)] =
                uint64_t(p0 - base);
          }
        }
        auto qt = quant::quantized_tensor_from_gguf(ti->type, ti->dims,
                                                    *data);
        if (!qt)
          return std::unexpected("wan gguf: " + name + " has unsupported type " +
                                 std::string(gguf::ggml_type_name(ti->type)));
        if (!qt->valid())
          return std::unexpected("wan gguf: " + name +
                                 " invalid quantized layout");
        qt->set_file_backed(gguf_reader->is_mapped());
        StreamW& w = blk.w[size_t(j)];
        w.tensor = std::move(*qt);
        w.bytes = data->size();
        w.stage_offset = offset;
        offset += w.bytes;
      }
      if (l == 0)
        stream_block_bytes = offset;
      else if (offset != stream_block_bytes)
        return std::unexpected("wan gguf: inconsistent block byte sizes");
    }
    return {};
  }

  static int64_t proc_meminfo_available_kb() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("MemAvailable:", 0) == 0) {
        long long kb = -1;
        if (std::sscanf(line.c_str(), "MemAvailable: %lld kB", &kb) == 1)
          return int64_t(kb);
      }
    }
    return -1;
  }

  static int64_t proc_self_rss_kb() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("VmRSS:", 0) == 0) {
        long long kb = -1;
        if (std::sscanf(line.c_str(), "VmRSS: %lld kB", &kb) == 1)
          return int64_t(kb);
      }
    }
    return -1;
  }

  // Decide and build the pageable host cache lazily at the first streaming
  // forward, when the total denoising step count is known.
  void maybe_build_host_stream_cache(int64_t steps) {
    if (host_cache_decided) return;
    host_cache_decided = true;
    const int64_t layers = cfg.num_layers;
    if (resid_n >= layers) {
      std::fprintf(stderr,
                   "[wan.stream] host_cache=off reason=all_resident steps=%lld\n",
                   (long long)steps);
      return;
    }
    const uint64_t total = uint64_t(stream_block_bytes) * uint64_t(layers);
    const int64_t rss_kb = proc_self_rss_kb();
    const int64_t avail_kb = proc_meminfo_available_kb();
    const uint64_t rss = rss_kb > 0 ? uint64_t(rss_kb) * 1024 : 0;
    const uint64_t avail = avail_kb > 0 ? uint64_t(avail_kb) * 1024 : 0;
    const char* env = std::getenv("SONICBOOM_WAN_HOST_CACHE");
    const bool forced =
        env != nullptr && (std::strcmp(env, "on") == 0 ||
                           std::strcmp(env, "off") == 0);
    const WanHostCachePolicy pol =
        plan_wan_host_cache(env, steps, total, avail, rss);
    if (!pol.enabled) {
      if (steps <= 0 && !forced) {
        // Step count not known yet: keep the decision open for the first
        // forward that carries an actual step_total.
        host_cache_decided = false;
        if (!host_cache_unknown_logged) {
          host_cache_unknown_logged = true;
          std::fprintf(stderr,
                       "[wan.stream] host_cache=off reason=%s steps=unknown "
                       "total_mb=%.0f vmrss_mb=%.0f memavail_mb=%.0f "
                       "mode=auto\n",
                       pol.reason, double(total) / (1024.0 * 1024.0),
                       double(rss) / (1024.0 * 1024.0),
                       double(avail) / (1024.0 * 1024.0));
        }
        return;
      }
      std::fprintf(stderr,
                   "[wan.stream] host_cache=off reason=%s steps=%lld "
                   "total_mb=%.0f vmrss_mb=%.0f memavail_mb=%.0f mode=%s\n",
                   pol.reason, (long long)steps,
                   double(total) / (1024.0 * 1024.0),
                   double(rss) / (1024.0 * 1024.0),
                   double(avail) / (1024.0 * 1024.0),
                   env != nullptr && *env != '\0' ? env : "auto");
      return;
    }
    build_host_stream_cache(std::filesystem::path(gguf_path_str), pol.reason);
  }

  void build_host_stream_cache(const std::filesystem::path& gguf_path,
                               const char* policy_reason) {
    const int64_t layers = cfg.num_layers;
    const uint64_t total = uint64_t(stream_block_bytes) * uint64_t(layers);
    const int64_t rss_kb = proc_self_rss_kb();
    const int64_t avail_kb = proc_meminfo_available_kb();
    const uint64_t rss = rss_kb > 0 ? uint64_t(rss_kb) * 1024 : 0;
    const uint64_t avail = avail_kb > 0 ? uint64_t(avail_kb) * 1024 : 0;
    const auto off_log = [&](const char* why) {
      std::fprintf(stderr,
                   "[wan.stream] host_cache=off reason=%s policy=%s total_mb=%.0f "
                   "vmrss_mb=%.0f memavail_mb=%.0f\n",
                   why, policy_reason, double(total) / (1024.0 * 1024.0),
                   double(rss) / (1024.0 * 1024.0),
                   double(avail) / (1024.0 * 1024.0));
    };

    // Gather (file offset, destination offset, bytes) for every streaming
    // tensor. Offsets are taken from the mmap span; no page is touched.
    struct Seg {
      uint64_t src;
      size_t dst;
      size_t bytes;
    };
    const auto specs = stream_specs();
    std::vector<Seg> segs;
    segs.reserve(size_t(layers) * size_t(kStreamW));
    const auto file_storage = gguf_reader->storage();
    if (!gguf_reader->is_mapped() || file_storage.data() == nullptr) {
      return off_log("not_mapped");
    }
    for (int64_t l = 0; l < layers; ++l) {
      const std::string prefix = "blocks." + std::to_string(l) + ".";
      const StreamBlock& blk = stream_blocks[size_t(l)];
      for (int j = 0; j < kStreamW; ++j) {
        const std::string name = prefix + specs[size_t(j)].suffix;
        const gguf::TensorInfo* ti = gguf_reader->tensor(name);
        if (ti == nullptr || ti->shard != 0) return off_log("split_gguf");
        auto data = gguf_reader->tensor_data(*ti);
        if (!data || data->size() != blk.w[size_t(j)].bytes)
          return off_log("tensor_span");
        const auto* p = reinterpret_cast<const std::byte*>(data->data());
        const uint64_t src =
            uint64_t(p - file_storage.data());
        segs.push_back({src,
                        size_t(l) * stream_block_bytes +
                            blk.w[size_t(j)].stage_offset,
                        data->size()});
      }
    }
    std::sort(segs.begin(), segs.end(),
              [](const Seg& a, const Seg& b) { return a.src < b.src; });
    const int fd = ::open(gguf_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return off_log("open_failed");
    std::unique_ptr<std::byte[]> buf(
        new (std::nothrow) std::byte[total]);
    if (!buf) {
      ::close(fd);
      return off_log("alloc_failed");
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    for (const Seg& seg : segs) {
      size_t done = 0;
      while (done < seg.bytes) {
        const ssize_t n =
            ::pread(fd, buf.get() + seg.dst + done, seg.bytes - done,
                    off_t(seg.src) + off_t(done));
        if (n < 0) {
          if (errno == EINTR) continue;
          ok = false;
          break;
        }
        if (n == 0) {
          ok = false;
          break;
        }
        done += size_t(n);
      }
      if (!ok) break;
    }
    ::close(fd);
    if (!ok) {
      buf.reset();
      return off_log("pread_failed");
    }
    const double ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    host_stream_cache = std::move(buf);
    host_stream_bytes = total;
    host_cache_active = true;
    const int64_t rss_after_kb = proc_self_rss_kb();
    std::fprintf(stderr,
                 "[wan.stream] host_cache=on policy=%s total_mb=%.0f "
                 "rss_mb=%.0f read_ms=%.1f chunks=%zu\n",
                 policy_reason, double(total) / (1024.0 * 1024.0),
                 double(rss_after_kb > 0 ? rss_after_kb * 1024 : 0) /
                     (1024.0 * 1024.0),
                 ms, segs.size());
  }

  const void* stream_weight_src(int64_t l, const StreamW& w) const {
    if (host_cache_active)
      return host_stream_cache.get() +
             size_t(l) * stream_block_bytes + w.stage_offset;
    return w.tensor.data().data();
  }

  std::expected<std::pair<int64_t, int>, std::string>
  match_stream_lora_target(std::string_view name) const {
    if (name.size() <= 7 || name.substr(0, 7) != "blocks.")
      return std::unexpected("wan lora: target weight not found: " +
                             std::string(name));
    size_t pos = 7;
    const size_t start = pos;
    int64_t layer = 0;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
      layer = layer * 10 + int64_t(name[pos] - '0');
      if (layer > 1000000)
        return std::unexpected("wan lora: invalid layer in " +
                               std::string(name));
      ++pos;
    }
    if (pos == start || pos >= name.size() || name[pos] != '.')
      return std::unexpected("wan lora: target weight not found: " +
                             std::string(name));
    if (layer < 0 || layer >= cfg.num_layers)
      return std::unexpected("wan lora: layer out of range in " +
                             std::string(name));
    const std::string_view suffix = name.substr(pos + 1);
    const auto specs = stream_specs();
    for (int j = 0; j < kStreamW; ++j)
      if (suffix == specs[size_t(j)].suffix)
        return std::make_pair(layer, j);
    return std::unexpected("wan lora: target weight not found: " +
                           std::string(name));
  }

  void free_stream_lora_factors() {
    for (StreamBlock& blk : stream_blocks) {
      for (LoraFactor& lf : blk.lora) {
        cdit::device_free(lf.d_down);
        cdit::device_free(lf.d_up);
        lf = LoraFactor{};
      }
    }
    lora_loaded = false;
  }

  std::expected<void, std::string> upload_stream_lora(
      const WanLoraSpec& spec, const std::string& expert, bool log) {
    free_stream_lora_factors();
    const auto specs = stream_specs();
    size_t matched = 0;
    int64_t rank_max = 0;
    int64_t device_bytes = 0;
    double first_scale = 1.0;
    bool have_scale = false;
    auto visited = visit_wan_lora_half(
        spec.path, spec.scale,
        [&](std::string_view name, uint64_t rows, uint64_t cols,
            uint32_t rank, double scale, std::span<const uint16_t> down,
            std::span<const uint16_t> up)
            -> std::expected<void, std::string> {
          auto target = match_stream_lora_target(name);
          if (!target) return std::unexpected(target.error());
          const int64_t l = target->first;
          const int j = target->second;
          const StreamSpec& sp = specs[size_t(j)];
          if (rows != sp.rows || cols != sp.cols)
            return std::unexpected(
                "wan lora: shape mismatch for " + std::string(name) +
                " (got " + std::to_string(rows) + "x" +
                std::to_string(cols) + ", expected " +
                std::to_string(sp.rows) + "x" +
                std::to_string(sp.cols) + ")");
          if (rank == 0 || down.size() != size_t(rank) * size_t(cols) ||
              up.size() != size_t(rows) * size_t(rank))
            return std::unexpected("wan lora: invalid factor size for " +
                                   std::string(name));
          StreamBlock& blk = stream_blocks[size_t(l)];
          LoraFactor& lf = blk.lora[size_t(j)];
          if (lf.present())
            return std::unexpected("wan lora: duplicate target " +
                                   std::string(name));
          const size_t down_bytes = down.size() * sizeof(uint16_t);
          const size_t up_bytes = up.size() * sizeof(uint16_t);
          void* d_down = cdit::device_alloc(down_bytes);
          void* d_up = cdit::device_alloc(up_bytes);
          if (d_down == nullptr || d_up == nullptr ||
              !cdit::upload(d_down, down.data(), down_bytes) ||
              !cdit::upload(d_up, up.data(), up_bytes)) {
            cdit::device_free(d_down);
            cdit::device_free(d_up);
            return std::unexpected("wan lora: device upload failed for " +
                                   std::string(name));
          }
          lf.d_down = d_down;
          lf.d_up = d_up;
          lf.rank = rank;
          lf.scale = scale;
          ++matched;
          rank_max = std::max<int64_t>(rank_max, int64_t(rank));
          device_bytes += int64_t(down_bytes + up_bytes);
          if (!have_scale) {
            first_scale = scale;
            have_scale = true;
          }
          return {};
        });
    if (!visited) {
      free_stream_lora_factors();
      return std::unexpected(visited.error());
    }
    lora_spec = spec;
    lora_expert = expert;
    lora_loaded = true;
    lora_max_rank = rank_max;
    lora_device_bytes = device_bytes;
    if (log) {
      std::fprintf(stderr,
                   "[wan.lora] expert=%s matched=%zu/%zu rank=%u scale=%.4f\n",
                   expert.c_str(), matched, *visited,
                   static_cast<unsigned>(rank_max), first_scale);
      std::fflush(stderr);
    }
    return {};
  }

  std::expected<void, std::string> ensure_lora_resident() {
    if (!lora_spec || lora_loaded) return {};
    return upload_stream_lora(*lora_spec, lora_expert, true);
  }

  std::expected<void, std::string> load_gguf_impl(
      const std::filesystem::path& config_path,
      const std::filesystem::path& gguf_path, const WanLoraSpec* stream_lora,
      const char* expert) {
    if (auto r = load_config_file(config_path); !r)
      return std::unexpected(r.error());
    auto rd = gguf::Reader::map(gguf_path);
    if (!rd)
      return std::unexpected("wan gguf: " + gguf_path.string() + ": " +
                             rd.error().message);
    gguf_reader = std::make_unique<gguf::Reader>(std::move(*rd));
    streaming = true;
    plan_small_tasks();
    layers.resize(size_t(cfg.num_layers));
    if (auto r = load_gguf_stream_blocks(); !r)
      return std::unexpected(r.error());
    if (auto r = load_gguf_norms(); !r) return std::unexpected(r.error());
    if (auto r = load_gguf_layer_biases(); !r)
      return std::unexpected(r.error());
    for (Task& t : tasks) {
      if (auto r = load_gguf_small_task(t); !r)
        return std::unexpected(r.error());
    }
    if (stream_lora != nullptr) {
      if (auto r = upload_stream_lora(
              *stream_lora, expert != nullptr ? expert : "high-noise", true);
          !r)
        return std::unexpected(r.error());
    }
    const uint64_t d = uint64_t(cfg.dim);
    const uint64_t f = uint64_t(cfg.ffn_dim);
    int64_t bytes = 0;
    for (const Task& t : tasks) {
      bytes += int64_t(t.expected_bytes());
      if (t.has_bias) bytes += int64_t(t.rows * 4);
    }
    bytes += cfg.num_layers * int64_t((9 * d + f) * 4 + 6 * d * 4);
    for (int j = 0; j < kStreamW; ++j)
      bytes += 2 * int64_t(stream_blocks[0].w[size_t(j)].bytes + 256);
    weight_bytes = bytes;
    weights_resident = true;
    gguf_path_str = gguf_path.string();
    int64_t free_mb = 0;
    uint64_t free_now = 0;
    if (planner::device::free_bytes(&free_now))
      free_mb = int64_t(free_now / (1024ull * 1024ull));
    int64_t budget_override_mb = 0;
    if (const char* env = std::getenv("SONICBOOM_WAN_VRAM_BUDGET_MB")) {
      char* end = nullptr;
      const long long v = std::strtoll(env, &end, 10);
      if (end != env && *end == '\0' && v > 0) budget_override_mb = v;
    }
    static constexpr int64_t kResidencyReserveMb = 8192;
    const WanResidencyPlan plan = plan_wan_residency(
        free_mb, budget_override_mb, int64_t(stream_block_bytes),
        kResidencyReserveMb, cfg.num_layers);
    resid_free_mb = plan.free_vram_mb;
    resid_budget_mb = plan.budget_mb;
    resid_reserve_mb = plan.reserve_mb;
    resid_block_mb = plan.block_mb;
    resid_n = plan.n_resident;
    resid_mode = plan.mode;
    std::fprintf(stderr,
                 "[wan.residency] free_vram_mb=%lld budget_mb=%lld "
                 "reserve_mb=%lld block_mb=%lld n_resident=%lld/%lld mode=%s\n",
                 (long long)resid_free_mb, (long long)resid_budget_mb,
                 (long long)resid_reserve_mb, (long long)resid_block_mb,
                 (long long)resid_n, (long long)cfg.num_layers, resid_mode);
    std::fprintf(stderr,
                 "sonicboom: wan.dit gguf streaming: %lld layers, "
                 "block=%.2f MiB, slots=%s, small=%.2f MiB\n",
                 (long long)cfg.num_layers,
                 double(stream_block_bytes) / (1024.0 * 1024.0),
                 resid_n >= cfg.num_layers ? "resident" : "2",
                 double(bytes - int64_t(2 * stream_block_bytes) -
                        int64_t(2 * kStreamW * 256)) /
                     (1024.0 * 1024.0));
    async_prefetch = !(env_is("SONICBOOM_WAN_PREFETCH", "off") ||
                       env_is("SONICBOOM_WAN_PREFETCH", "0"));
    return {};
  }

  void release_stream_slots() {
    stop_stream_worker();
    if (stream_ev_round != nullptr) {
      cdit::event_destroy(stream_ev_round);
      stream_ev_round = nullptr;
    }
    if (stream_fd >= 0) {
      ::close(stream_fd);
      stream_fd = -1;
    }
    if (stream_copy != nullptr || stream_slots_ready) (void)cdit::device_sync();
    free_stream_lora_factors();
    for (StreamBlock& blk : stream_blocks) {
      for (StreamW& w : blk.w) {
        cdit::device_free(w.d_resident);
        w.d_resident = nullptr;
      }
    }
    for (StreamSlot& sl : stream_slots) {
      for (void* d : sl.d) cdit::device_free(d);
      cdit::pinned_free(sl.staging);
      cdit::event_destroy(sl.ev_loaded);
      cdit::event_destroy(sl.ev_done);
      sl = StreamSlot{};
    }
    cdit::stream_destroy(stream_copy);
    stream_copy = nullptr;
    stream_slots_ready = false;
  }

  std::expected<void, std::string> ensure_stream_slots() {
    if (stream_slots_ready) return {};
    if (stream_block_bytes == 0)
      return std::unexpected("wan stream: empty block weight set");
    static const std::vector<std::byte> zeros(256, std::byte{0});
    // Resident prefix: uploaded once, never touched by the copy stream.
    for (int64_t l = 0; l < resid_n; ++l) {
      StreamBlock& blk = stream_blocks[size_t(l)];
      for (int j = 0; j < kStreamW; ++j) {
        StreamW& w = blk.w[size_t(j)];
        w.d_resident = cdit::device_alloc(w.bytes + 256);
        if (w.d_resident == nullptr ||
            !cdit::upload(static_cast<std::byte*>(w.d_resident) + w.bytes,
                          zeros.data(), zeros.size())) {
          release_stream_slots();
          return fail("wan resident block allocation");
        }
        if (!host_cache_active && w.tensor.data().size() != w.bytes) {
          release_stream_slots();
          return std::unexpected("wan resident: tensor byte mismatch");
        }
        const void* src = stream_weight_src(l, w);
        if (!cdit::upload(w.d_resident, src, w.bytes)) {
          release_stream_slots();
          return fail("wan resident block upload");
        }
        if (!host_cache_active) (void)gguf_reader->release(w.tensor.data());
      }
    }
    if (resid_n < cfg.num_layers) {
      stream_copy = cdit::stream_create();
      if (stream_copy == nullptr) return fail("wan stream copy stream");
      for (StreamSlot& sl : stream_slots) {
        sl.staging = cdit::pinned_alloc(stream_block_bytes);
        if (sl.staging == nullptr) {
          release_stream_slots();
          return fail("wan stream pinned staging allocation");
        }
        sl.ev_loaded = cdit::event_create();
        sl.ev_done = cdit::event_create();
        if (sl.ev_loaded == nullptr || sl.ev_done == nullptr) {
          release_stream_slots();
          return fail("wan stream event creation");
        }
        for (int j = 0; j < kStreamW; ++j) {
          const size_t bytes = stream_blocks[0].w[size_t(j)].bytes;
          sl.d[size_t(j)] = cdit::device_alloc(bytes + 256);
          if (sl.d[size_t(j)] == nullptr ||
              !cdit::upload(static_cast<std::byte*>(sl.d[size_t(j)]) + bytes,
                            zeros.data(), zeros.size())) {
            release_stream_slots();
            return fail("wan stream slot allocation");
          }
        }
      }
      if (async_prefetch) {
        stream_ev_round = cdit::event_create();
        if (stream_ev_round == nullptr) {
          release_stream_slots();
          return fail("wan stream round event creation");
        }
        if (stream_file_index_ok && stream_fd < 0)
          stream_fd = ::open(gguf_path_str.c_str(), O_RDONLY | O_CLOEXEC);
      }
    }
    if (!cdit::device_sync()) {
      release_stream_slots();
      return fail("wan stream slot init sync");
    }
    stream_slots_ready = true;
    if (resid_n < cfg.num_layers) {
      const char* src =
          host_cache_active
              ? "host_cache"
              : ((stream_fd >= 0 && stream_file_index_ok) ? "pread" : "mmap");
      std::fprintf(stderr, "[wan.stream] prefetch=%s source=%s slots=2\n",
                   async_prefetch ? "thread" : "serial", src);
      if (async_prefetch) start_stream_worker();
    }
    return {};
  }

  std::expected<void, std::string> prefetch_block(int64_t l) {
    if (!stream_slots_ready)
      return std::unexpected("wan stream: slots not initialized");
    if (l < resid_n) return {};
    StreamSlot& sl = stream_slots[size_t((l - resid_n) & 1)];
    const StreamBlock& blk = stream_blocks[size_t(l)];
    if (sl.loaded_recorded) {
      if (!cdit::event_sync(sl.ev_loaded))
        return fail("wan stream loaded event sync");
    }
    if (sl.done_recorded) {
      if (!cdit::stream_wait_event(stream_copy, sl.ev_done))
        return fail("wan stream reuse wait");
    }
    auto* st = static_cast<std::byte*>(sl.staging);
    for (int j = 0; j < kStreamW; ++j) {
      const StreamW& w = blk.w[size_t(j)];
      if (!host_cache_active && w.tensor.data().size() != w.bytes)
        return std::unexpected("wan stream: tensor byte mismatch");
      std::memcpy(st + w.stage_offset, stream_weight_src(l, w), w.bytes);
      if (!host_cache_active) (void)gguf_reader->release(w.tensor.data());
    }
    for (int j = 0; j < kStreamW; ++j) {
      const StreamW& w = blk.w[size_t(j)];
      if (!cdit::upload_async(sl.d[size_t(j)], st + w.stage_offset, w.bytes,
                              stream_copy))
        return fail("wan stream H2D");
    }
    if (!cdit::event_record(sl.ev_loaded, stream_copy))
      return fail("wan stream record loaded");
    sl.loaded_recorded = true;
    sl.done_recorded = false;
    return {};
  }

  // Fill `sl.staging` with block `l`'s tensors. Prefers pread straight into the
  // pinned buffer (no pageable intermediate copy); falls back to the host
  // cache / mapped copy when no single-file index is available.
  bool fill_stream_staging(int64_t l, StreamSlot& sl, std::string& err) {
    const StreamBlock& blk = stream_blocks[size_t(l)];
    auto* st = static_cast<std::byte*>(sl.staging);
    if (host_cache_active) {
      for (int j = 0; j < kStreamW; ++j) {
        const StreamW& w = blk.w[size_t(j)];
        std::memcpy(st + w.stage_offset, stream_weight_src(l, w), w.bytes);
      }
      return true;
    }
    if (stream_fd >= 0 && stream_file_index_ok &&
        stream_file_offsets.size() >= size_t(l + 1) * size_t(kStreamW)) {
      for (int j = 0; j < kStreamW; ++j) {
        const StreamW& w = blk.w[size_t(j)];
        const uint64_t foff =
            stream_file_offsets[size_t(l) * size_t(kStreamW) + size_t(j)];
        size_t done = 0;
        while (done < w.bytes) {
          const ssize_t n =
              ::pread(stream_fd, st + w.stage_offset + done, w.bytes - done,
                      off_t(foff + uint64_t(done)));
          if (n < 0) {
            if (errno == EINTR) continue;
            err = "wan stream pread failed for layer " +
                  std::to_string(l) + ": " + std::strerror(errno);
            return false;
          }
          if (n == 0) {
            err = "wan stream pread EOF at layer " + std::to_string(l);
            return false;
          }
          done += size_t(n);
        }
      }
      return true;
    }
    for (int j = 0; j < kStreamW; ++j) {
      const StreamW& w = blk.w[size_t(j)];
      if (!host_cache_active && w.tensor.data().size() != w.bytes) {
        err = "wan stream: tensor byte mismatch";
        return false;
      }
      std::memcpy(st + w.stage_offset, stream_weight_src(l, w), w.bytes);
      if (!host_cache_active) (void)gguf_reader->release(w.tensor.data());
    }
    return true;
  }

  void stream_worker_loop() {
    std::unique_lock<std::mutex> lk(stream_mu);
    for (;;) {
      stream_cv.wait(
          lk, [&] { return stream_worker_stop || stream_round_active; });
      if (stream_worker_stop) return;
      const uint64_t round = stream_round_id;
      const int64_t begin = stream_round_begin;
      const int64_t end = stream_round_end;
      lk.unlock();
      bool ok = true;
      std::string err;
      for (int64_t l = begin; l < end && ok; ++l) {
        const int64_t k = l - begin;
        StreamSlot& sl = stream_slots[size_t(k & 1)];
        {
          std::unique_lock<std::mutex> wl(stream_mu);
          if (k >= 2) {
            stream_cv.wait(wl, [&] {
              return stream_worker_stop || stream_round_abort ||
                     stream_round_id != round || stream_main_done >= k - 1;
            });
          }
          if (stream_worker_stop || stream_round_abort ||
              stream_round_id != round) {
            ok = false;
            break;
          }
        }
        // The previous H2D from this slot must finish reading staging before
        // the slot is refilled.
        if (slot_h2d_pending[k & 1]) {
          if (!cdit::event_sync(sl.ev_loaded)) {
            err = "wan stream worker loaded event sync";
            ok = false;
            break;
          }
          slot_h2d_pending[k & 1] = false;
        }
        if (!fill_stream_staging(l, sl, err)) {
          ok = false;
          break;
        }
        {
          std::lock_guard<std::mutex> chk(stream_mu);
          if (stream_worker_stop || stream_round_abort ||
              stream_round_id != round) {
            ok = false;
            break;
          }
        }
        // Slot device buffers are safe after the default-stream compute of
        // the previous occupant (k-2) recorded ev_done; first uses of a round
        // wait on the round-start fence instead.
        if (!cdit::stream_wait_event(stream_copy,
                                     k < 2 ? stream_ev_round : sl.ev_done)) {
          err = "wan stream worker reuse wait";
          ok = false;
          break;
        }
        auto* st = static_cast<std::byte*>(sl.staging);
        for (int j = 0; j < kStreamW; ++j) {
          const StreamW& w = stream_blocks[size_t(l)].w[size_t(j)];
          if (!cdit::upload_async(sl.d[size_t(j)], st + w.stage_offset,
                                  w.bytes, stream_copy)) {
            err = "wan stream worker H2D";
            ok = false;
            break;
          }
        }
        if (!ok) break;
        if (!cdit::event_record(sl.ev_loaded, stream_copy)) {
          err = "wan stream worker record loaded";
          ok = false;
          break;
        }
        slot_h2d_pending[k & 1] = true;
        {
          std::lock_guard<std::mutex> pub(stream_mu);
          if (stream_round_id == round && !stream_round_abort) {
            stream_prefetch_issued = k + 1;
            stream_cv.notify_all();
          }
        }
      }
      lk.lock();
      if (!ok && !stream_worker_stop && !stream_round_abort &&
          stream_round_id == round && !err.empty()) {
        stream_worker_failed = true;
        stream_worker_error = err;
      }
      if (stream_round_id == round) stream_round_active = false;
      stream_cv.notify_all();
    }
  }

  void start_stream_worker() {
    if (!async_prefetch || stream_worker_started) return;
    stream_worker_stop = false;
    stream_round_active = false;
    stream_round_abort = false;
    stream_worker_failed = false;
    stream_worker_error.clear();
    slot_h2d_pending[0] = slot_h2d_pending[1] = false;
    try {
      stream_worker = std::thread([this] { stream_worker_loop(); });
      stream_worker_started = true;
    } catch (...) {
      async_prefetch = false;
      std::fprintf(stderr,
                   "[wan.stream] prefetch=off reason=thread_create_failed\n");
    }
  }

  void stop_stream_worker() {
    if (stream_worker_started) {
      {
        std::lock_guard<std::mutex> lk(stream_mu);
        stream_worker_stop = true;
        stream_round_abort = true;
        ++stream_round_id;
        stream_cv.notify_all();
      }
      if (stream_worker.joinable()) stream_worker.join();
      stream_worker_started = false;
    }
    stream_worker_stop = false;
    stream_round_active = false;
    stream_round_abort = false;
    stream_prefetch_issued = 0;
    stream_main_done = 0;
    slot_h2d_pending[0] = slot_h2d_pending[1] = false;
  }

  std::expected<void, std::string> stream_begin_round(int64_t begin,
                                                      int64_t end) {
    if (stream_ev_round == nullptr || !cdit::event_record(stream_ev_round,
                                                          nullptr))
      return fail("wan stream round fence");
    std::unique_lock<std::mutex> lk(stream_mu);
    stream_cv.wait(lk, [&] { return !stream_round_active; });
    if (stream_worker_failed) {
      const std::string e = stream_worker_error;
      stream_worker_failed = false;
      stream_worker_error.clear();
      return std::unexpected("wan prefetch worker: " + e);
    }
    ++stream_round_id;
    stream_round_begin = begin;
    stream_round_end = end;
    stream_prefetch_issued = 0;
    stream_main_done = 0;
    stream_round_abort = false;
    stream_round_active = true;
    stream_cv.notify_all();
    return {};
  }

  std::expected<void, std::string> stream_await_block(int64_t k) {
    std::unique_lock<std::mutex> lk(stream_mu);
    stream_cv.wait(lk, [&] {
      return stream_prefetch_issued > k || stream_worker_failed ||
             !stream_round_active;
    });
    if (stream_prefetch_issued > k) return {};
    if (stream_worker_failed)
      return std::unexpected("wan prefetch worker: " + stream_worker_error);
    return std::unexpected("wan prefetch worker stopped before block");
  }

  void stream_mark_done(int64_t k) {
    {
      std::lock_guard<std::mutex> lk(stream_mu);
      if (stream_main_done < k + 1) stream_main_done = k + 1;
    }
    stream_cv.notify_all();
  }

  void stream_end_round() {
    std::unique_lock<std::mutex> lk(stream_mu);
    stream_round_abort = true;
    stream_cv.notify_all();
    stream_cv.wait(lk, [&] { return !stream_round_active; });
    stream_worker_failed = false;
    stream_worker_error.clear();
    stream_round_abort = false;
  }

  struct StreamRoundGuard {
    Impl* impl = nullptr;
    bool armed = false;
    ~StreamRoundGuard() {
      if (armed) impl->stream_end_round();
    }
  };

  // FFN rows are processed in bounded chunks so d_ffn never exceeds the
  // self-attention K/V footprint (2*n*dim) at long video lengths.
  static constexpr int64_t kFfnChunkRows = 16384;
  static size_t ffn_chunk_rows(size_t tokens) {
    return std::min(tokens, size_t(kFfnChunkRows));
  }
  bool ensure_stream_buffers(int64_t tokens, int64_t text_len, int64_t f_lat,
                             int64_t h_lat, int64_t w_lat) {
    const size_t d = size_t(cfg.dim), f = size_t(cfg.ffn_dim);
    const size_t tsz = size_t(tokens), tl = size_t(text_len);
    const size_t kern = std::max(
        size_t(cfg.in_dim) * size_t(cfg.patch_t) * size_t(cfg.patch_h) *
            size_t(cfg.patch_w),
        size_t(patch_w.cols != 0 ? patch_w.cols : 0));
    const size_t hid = size_t(std::max(cfg.in_dim, cfg.out_dim)) *
                       size_t(f_lat * h_lat * w_lat);
    const size_t head_out =
        size_t(cfg.out_dim) * size_t(cfg.patch_t) * size_t(cfg.patch_h) *
        size_t(cfg.patch_w);
    const size_t q_cols = std::max(d, head_out);
    const size_t layers_n = size_t(cfg.num_layers);
    const size_t chunk = ffn_chunk_rows(tsz);
    const size_t ffn_elems = std::max<size_t>(2 * tsz * d, chunk * f);
    bool ok = d_x.ensure(tsz * d * 4) && d_y.ensure(chunk * d * 4) &&
              d_q.ensure(chunk * q_cols * 4) &&
              d_ffn.ensure(ffn_elems * 4) &&
              d_ctx_k.ensure(tl * d * 4) && d_ctx_v.ensure(tl * d * 4) &&
              d_hidden.ensure(hid * 4) &&
              d_patch.ensure(tsz * kern * 4) &&
              d_text_in.ensure(tl * size_t(cfg.text_dim) * 4) &&
              d_tx.ensure(tl * d * 4) &&
              d_mod.ensure(layers_n * 6 * 2 * d * 4) &&
              d_head_mod.ensure(2 * 2 * d * 4);
    if (lora_max_rank > 0)
      ok = ok && d_lora_t.ensure(std::max(tsz, tl) *
                                 size_t(lora_max_rank) * 4);
    if (!ok) return false;
    if (!licm_enabled()) {
      if (!d_rcos.ensure(tsz * size_t(cfg.head_dim() / 2) * 4) ||
          !d_rsin.ensure(tsz * size_t(cfg.head_dim() / 2) * 4) ||
          !d_ctx.ensure(tl * d * 4))
        return false;
    }
    return true;
  }

  std::expected<void, std::string> stream_forward_impl(
      std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
      int64_t w_lat, std::span<const float> text, int64_t tokens,
      int64_t groups, int64_t split, const float* ts_group,
      std::vector<float>& out, int64_t step_index, int64_t step_total,
      int64_t branch) {
    const int dim = int(cfg.dim), ffn = int(cfg.ffn_dim);
    const int heads = int(cfg.num_heads), hd = int(cfg.head_dim());
    const int pt = int(cfg.patch_t), ph = int(cfg.patch_h),
              pw = int(cfg.patch_w);
    const int64_t hp = h_lat / cfg.patch_h, wp = w_lat / cfg.patch_w;
    const int n = int(tokens);
    const int64_t text_len = cfg.text_len;
    const int text_rows = int(int64_t(text.size()) / cfg.text_dim);
    const float eps = cfg.eps;
    const float scale = 1.0f / std::sqrt(float(hd));
    if (auto r = ensure_resident(); !r) return std::unexpected(r.error());
    if (auto r = ensure_lora_resident(); !r)
      return std::unexpected(r.error());
    maybe_build_host_stream_cache(step_total);
    if (!ensure_stream_buffers(tokens, text_len, f_lat, h_lat, w_lat))
      return fail("wan stream scratch allocation");
    if (auto r = ensure_stream_slots(); !r)
      return std::unexpected(r.error());

    std::vector<float> mod_host, headmod_host;
    if (auto r = prepare_modulation(groups, ts_group, mod_host, headmod_host);
        !r)
      return std::unexpected(r.error());
    if (!cdit::upload(d_mod.p, mod_host.data(), mod_host.size() * 4) ||
        !cdit::upload(d_head_mod.p, headmod_host.data(),
                      headmod_host.size() * 4))
      return fail("wan stream modulation upload");
    if (auto r = prepare_rope(f_lat, hp, wp); !r)
      return std::unexpected(r.error());
    if (auto r = prepare_context(text, text_rows); !r)
      return std::unexpected(r.error());

    if (!cdit::upload(d_hidden.p, hidden.data(), hidden.size() * 4))
      return fail("wan stream input upload");
    if (!cdit::patchify_strided(
            static_cast<const float*>(d_hidden.p),
            static_cast<float*>(d_patch.p), int(cfg.in_dim), long(f_lat),
            long(h_lat), long(w_lat), pt, ph, pw, long(patch_w.cols)))
      return fail("wan stream patchify");
    ++dispatch_count;
    if (!mm(patch_w, static_cast<const float*>(d_patch.p),
            static_cast<float*>(d_x.p), n))
      return std::unexpected("wan stream patch_embedding matmul failed");
    ++dispatch_count;
    if (!add_bias(patch_w, static_cast<float*>(d_x.p), n))
      return fail("wan stream patch_embedding bias");
    ++dispatch_count;

    const StepCacheTier tier = step_cache_tier();
    const size_t residual_elements = size_t(tokens) * size_t(dim);
    bool step_skip = false;
    StepSlot* slotp = nullptr;
    if (tier != StepCacheTier::Off && step_index >= 0 && step_total >= 1) {
      slotp = find_step_slot(false, branch, f_lat, h_lat, w_lat, cfg.text_len,
                             1, step_total, step_index == 0);
      step_xin.resize(residual_elements);
      if (!cdit::download(step_xin.data(), d_x.p, residual_elements * 4))
        return fail("wan stream step cache input download");
      const bool middle = step_index >= 2 && step_index < step_total - 2;
      const double thr = step_cache_threshold(tier);
      const int64_t max_age = step_cache_max_age(tier);
      if (middle && slotp->have_delta &&
          slotp->delta.size() == residual_elements && slotp->have_rate &&
          slotp->last_rate <= thr && slotp->skip_age < max_age) {
        step_skip = true;
        ++slotp->skip_age;
      } else {
        slotp->skip_age = 0;
      }
      if (branch == 0) {
        seq_dec_step = step_index;
        seq_dec_total = step_total;
        seq_dec_f = f_lat;
        seq_dec_h = h_lat;
        seq_dec_w = w_lat;
        seq_dec_text = cfg.text_len;
        seq_dec_skip = step_skip;
      } else if (seq_dec_step == step_index &&
                 seq_dec_total == step_total && seq_dec_f == f_lat &&
                 seq_dec_h == h_lat && seq_dec_w == w_lat &&
                 seq_dec_text == cfg.text_len) {
        if (!seq_dec_skip) {
          step_skip = false;
          slotp->skip_age = 0;
        } else if (slotp->have_delta &&
                   slotp->delta.size() == residual_elements && !step_skip) {
          step_skip = true;
          ++slotp->skip_age;
        }
      }
      std::fprintf(stderr,
                   "[wan.step_cache] step=%lld/%lld branch=%lld "
                   "rate=%.6f age=%lld threshold=%.4f action=%s\n",
                   (long long)step_index, (long long)step_total,
                   (long long)branch, slotp->last_rate,
                   (long long)slotp->skip_age, thr,
                   step_skip ? "skip" : "full");
      slotp->xin_prev.swap(step_xin);
      slotp->have_prev = true;
    }

    const float* mod = static_cast<const float*>(d_mod.p);
    const float* rcos = static_cast<const float*>(active_rcos);
    const float* rsin = static_cast<const float*>(active_rsin);
    const float* ctx = static_cast<const float*>(active_context);
    auto mod_at = [&](int64_t layer, int64_t k) {
      return mod + (size_t(layer) * 6 + size_t(k)) * size_t(groups) *
                       size_t(dim);
    };
    float* x = static_cast<float*>(d_x.p);
    float* y = static_cast<float*>(d_y.p);
    float* q = static_cast<float*>(d_q.p);
    float* ffn_buf = static_cast<float*>(d_ffn.p);
    float* kbuf = ffn_buf;                 // [n, dim], dead after self-attn
    float* vbuf = ffn_buf + size_t(n) * size_t(dim);
    float* ctx_k = static_cast<float*>(d_ctx_k.p);
    float* ctx_v = static_cast<float*>(d_ctx_v.p);
    const long total = long(n) * dim;
    auto bump = [&](bool ok) {
      if (ok) ++dispatch_count;
      return ok;
    };
    const auto stream_specs_now = stream_specs();
    if (step_skip) {
      step_xafter.resize(residual_elements);
      for (size_t i = 0; i < residual_elements; ++i)
        step_xafter[i] = slotp->xin_prev[i] + slotp->delta[i];
      if (!cdit::upload(d_x.p, step_xafter.data(), residual_elements * 4))
        return fail("wan stream step cache residual upload");
    } else {
    const bool streamed_layers = resid_n < cfg.num_layers;
    const bool worker_round = streamed_layers && async_prefetch &&
                              stream_worker_started;
    StreamRoundGuard round_guard;
    if (streamed_layers && !worker_round) {
      if (auto r = prefetch_block(resid_n); !r)
        return std::unexpected(r.error());
    }
    if (worker_round) {
      if (auto r = stream_begin_round(resid_n, cfg.num_layers); !r)
        return std::unexpected(r.error());
      round_guard.impl = this;
      round_guard.armed = true;
    }
    for (int64_t l = 0; l < cfg.num_layers; ++l) {
      WanLayer& v = layers[size_t(l)];
      const bool streamed = l >= resid_n;
      StreamSlot* slp = streamed
                            ? &stream_slots[size_t((l - resid_n) & 1)]
                            : nullptr;
      if (streamed) {
        if (worker_round) {
          if (auto r = stream_await_block(l - resid_n); !r)
            return std::unexpected(r.error());
        } else if (!slp->loaded_recorded) {
          return std::unexpected("wan stream: block not prefetched");
        }
        if (!cdit::stream_wait_event(nullptr, slp->ev_loaded))
          return fail("wan stream wait loaded");
      }
      auto smm = [&](int j, const float* X, float* Y, int rows) -> bool {
        const StreamBlock& blk = stream_blocks[size_t(l)];
        const StreamW& w = blk.w[size_t(j)];
        const void* dptr = streamed ? slp->d[size_t(j)] : w.d_resident;
        if (!quant::cuda::matmul_f32_dev_device_weight(w.tensor, dptr, X, Y,
                                                        rows))
          return false;
        const LoraFactor& lf = blk.lora[size_t(j)];
        if (lf.present()) {
          const StreamSpec& sp = stream_specs_now[size_t(j)];
          float* tmp = static_cast<float*>(d_lora_t.p);
          const int rank = int(lf.rank);
          if (tmp == nullptr ||
              !cdit::lora_down_f16(X,
                                   static_cast<const uint16_t*>(lf.d_down),
                                   tmp, long(rows), int(sp.cols), rank) ||
              !cdit::lora_up_add_f16(tmp,
                                     static_cast<const uint16_t*>(lf.d_up), Y,
                                     long(rows), int(sp.rows), rank,
                                     static_cast<float>(lf.scale)))
            return false;
        }
        return true;
      };
      const int64_t chunk = int64_t(ffn_chunk_rows(size_t(n)));
      auto split_local = [&](int64_t off, int64_t c) -> long {
        long sl = long(split - off);
        if (sl < 0) sl = 0;
        if (sl > long(c)) sl = long(c);
        return sl;
      };
      // self-attention: K/V are produced in full (attention streams them per
      // query tile); Q and the attention output are processed in token chunks
      // so the scratch stays bounded at long video lengths.
      for (int64_t off = 0; off < n; off += chunk) {
        const int64_t c = std::min<int64_t>(chunk, n - off);
        const long sl = split_local(off, c);
        if (!bump(cdit::ln_modulate(x + off * dim, mod_at(l, 0),
                                    mod_at(l, 1), eps, y, dim, long(c),
                                    int(groups), sl, 0)))
          return fail("wan stream self ln1");
        if (!bump(smm(1, y, kbuf + off * dim, int(c))) ||
            !bump(add_bias(v.k, kbuf + off * dim, int(c))))
          return std::unexpected("wan stream self k matmul failed");
        if (!bump(smm(2, y, vbuf + off * dim, int(c))) ||
            !bump(add_bias(v.v, vbuf + off * dim, int(c))))
          return std::unexpected("wan stream self v matmul failed");
      }
      if (!bump(cdit::rms_norm_rope(kbuf, static_cast<const float*>(v.d_kn),
                                    rcos, rsin, eps, kbuf, heads, hd, long(n),
                                    long(n))))
        return fail("wan stream self k norm+rope");
      const int64_t rope_pairs = int64_t(hd / 2);
      for (int64_t off = 0; off < n; off += chunk) {
        const int64_t c = std::min<int64_t>(chunk, n - off);
        const long sl = split_local(off, c);
        if (!bump(cdit::ln_modulate(x + off * dim, mod_at(l, 0),
                                    mod_at(l, 1), eps, y, dim, long(c),
                                    int(groups), sl, 0)))
          return fail("wan stream self ln1");
        if (!bump(smm(0, y, q, int(c))) ||
            !bump(add_bias(v.q, q, int(c))))
          return std::unexpected("wan stream self q matmul failed");
        if (!bump(cdit::rms_norm_rope(
                q, static_cast<const float*>(v.d_qn),
                rcos + off * rope_pairs, rsin + off * rope_pairs, eps, q,
                heads, hd, long(c), long(c))))
          return fail("wan stream self q norm+rope");
        if (!bump(cdit::sdpa(q, kbuf, vbuf, long(c), long(n), heads, hd,
                             scale, y, 1)))
          return fail("wan stream self sdpa");
        if (!bump(smm(3, y, q, int(c))) ||
            !bump(add_bias(v.o, q, int(c))))
          return std::unexpected("wan stream self o matmul failed");
        if (!bump(cdit::gated_add(x + off * dim, q, mod_at(l, 2),
                                  x + off * dim, dim, long(c), int(groups), sl,
                                  0)))
          return fail("wan stream self gate");
      }
      // cross-attention: context K/V once, then chunked queries
      if (!bump(smm(5, ctx, ctx_k, int(text_len))) ||
          !bump(add_bias(v.ca_k, ctx_k, int(text_len))))
        return std::unexpected("wan stream cross k matmul failed");
      if (!bump(cdit::rms_norm(ctx_k, static_cast<const float*>(v.d_ca_kn),
                               eps, ctx_k, dim, long(text_len))))
        return fail("wan stream cross k norm");
      if (!bump(smm(6, ctx, ctx_v, int(text_len))) ||
          !bump(add_bias(v.ca_v, ctx_v, int(text_len))))
        return std::unexpected("wan stream cross v matmul failed");
      for (int64_t off = 0; off < n; off += chunk) {
        const int64_t c = std::min<int64_t>(chunk, n - off);
        if (!bump(cdit::ln_affine(x + off * dim,
                                  static_cast<const float*>(v.d_norm3_w),
                                  static_cast<const float*>(v.d_norm3_b), eps,
                                  y, dim, long(c))))
          return fail("wan stream cross ln");
        if (!bump(smm(4, y, q, int(c))) ||
            !bump(add_bias(v.ca_q, q, int(c))))
          return std::unexpected("wan stream cross q matmul failed");
        if (!bump(cdit::rms_norm(q, static_cast<const float*>(v.d_ca_qn), eps,
                                 q, dim, long(c))))
          return fail("wan stream cross q norm");
        if (!bump(cdit::sdpa(q, ctx_k, ctx_v, long(c), long(text_len), heads,
                             hd, scale, y, 1)))
          return fail("wan stream cross sdpa");
        if (!bump(smm(7, y, q, int(c))) ||
            !bump(add_bias(v.ca_o, q, int(c))))
          return std::unexpected("wan stream cross o matmul failed");
        if (!bump(cdit::add(x + off * dim, q, x + off * dim,
                            long(c) * dim)))
          return fail("wan stream cross add");
      }
      // ffn (tile tokens so the FFN scratch stays within the K/V buffer)
      for (int64_t off = 0; off < n;) {
        int64_t end = std::min<int64_t>(n, off + chunk);
        if (groups > 1 && off < split && end > split) end = split;
        const int64_t c = end - off;
        const long sl = split_local(off, c);
        const float* gate =
            (groups > 1 && off >= split) ? mod_at(l, 5) + dim : mod_at(l, 5);
        if (!bump(cdit::ln_modulate(x + off * dim, mod_at(l, 3),
                                    mod_at(l, 4), eps, y, dim, long(c),
                                    int(groups), sl, 0)))
          return fail("wan stream ffn ln2");
        if (!bump(smm(8, y, ffn_buf, int(c))) ||
            !bump(add_bias(v.ffn0, ffn_buf, int(c))))
          return std::unexpected("wan stream ffn0 matmul failed");
        if (!bump(cdit::gelu_tanh(ffn_buf, ffn_buf, long(c) * ffn)))
          return fail("wan stream ffn gelu");
        if (!bump(smm(9, ffn_buf, q, int(c))) ||
            !bump(add_bias(v.ffn2, q, int(c))))
          return std::unexpected("wan stream ffn2 matmul failed");
        if (!bump(cdit::gated_add(x + off * dim, q, gate, x + off * dim, dim,
                                  long(c), 1, 0, 0)))
          return fail("wan stream ffn gate");
        off = end;
      }
      if (streamed) {
        if (!cdit::event_record(slp->ev_done, nullptr))
          return fail("wan stream record done");
        if (worker_round) {
          stream_mark_done(l - resid_n);
        } else {
          slp->done_recorded = true;
          if (l + 1 < cfg.num_layers) {
            if (auto r = prefetch_block(l + 1); !r)
              return std::unexpected(r.error());
          }
        }
      }
    }
    if (round_guard.armed) {
      stream_end_round();
      round_guard.armed = false;
    }
    if (slotp != nullptr) {
      step_xafter.resize(residual_elements);
      if (!cdit::download(step_xafter.data(), d_x.p, residual_elements * 4))
        return fail("wan stream step cache residual download");
      std::vector<float> new_delta(residual_elements);
      for (size_t i = 0; i < residual_elements; ++i)
        new_delta[i] = step_xafter[i] - slotp->xin_prev[i];
      if (slotp->have_delta && slotp->delta.size() == residual_elements &&
          slotp->delta_step < step_index) {
        slotp->last_rate =
            rel_l1(new_delta.data(), slotp->delta.data(), residual_elements) /
            double(step_index - slotp->delta_step);
        slotp->have_rate = true;
      }
      slotp->delta.swap(new_delta);
      slotp->delta_step = step_index;
      slotp->have_delta = true;
      slotp->skip_age = 0;
    }
    }
    // head (chunked to the query scratch)
    const float* head_modp = static_cast<const float*>(d_head_mod.p);
    const float* head_scale = head_modp + groups * dim;
    {
      const int64_t hchunk = int64_t(ffn_chunk_rows(size_t(n)));
      for (int64_t off = 0; off < n; off += hchunk) {
        const int64_t c = std::min<int64_t>(hchunk, n - off);
        long sl = long(split - off);
        if (sl < 0) sl = 0;
        if (sl > long(c)) sl = long(c);
        if (!bump(cdit::ln_modulate(x + off * dim, head_modp, head_scale, eps,
                                    y, dim, long(c), int(groups), sl, 0)))
          return fail("wan stream head ln");
        if (!bump(mm(head_w, y, q, int(c))) ||
            !bump(add_bias(head_w, q, int(c))))
          return std::unexpected("wan stream head matmul failed");
        if (!bump(cdit::unpatchify_range(q, static_cast<float*>(d_hidden.p),
                                         int(cfg.out_dim), long(f_lat),
                                         long(h_lat), long(w_lat), pt, ph, pw,
                                         off, c)))
          return fail("wan stream unpatchify");
      }
    }
    out.resize(size_t(cfg.out_dim * f_lat * h_lat * w_lat));
    if (!cdit::download(out.data(), d_hidden.p, out.size() * 4))
      return fail("wan stream output download");
    return {};
  }

  void clear_step_cache() {
    for (StepSlot& s : step_slots) s = StepSlot{};
    step_next = 0;
    seq_dec_step = -1;
    seq_dec_total = 0;
    seq_dec_f = seq_dec_h = seq_dec_w = seq_dec_text = 0;
    seq_dec_skip = false;
    step_xin.clear();
    step_xafter.clear();
  }

  bool step_cache_populated() const noexcept {
    if (seq_dec_step >= 0 || seq_dec_total != 0 || seq_dec_skip) return true;
    for (const StepSlot& s : step_slots) {
      if (s.valid || s.have_prev || s.have_delta || s.have_rate ||
          !s.xin_prev.empty() || !s.delta.empty())
        return true;
    }
    return false;
  }

  int64_t streaming_workspace_bytes(int64_t tokens) const noexcept {
    const int64_t d = cfg.dim, f = cfg.ffn_dim, tl = cfg.text_len;
    const int64_t raw_kern =
        cfg.in_dim * cfg.patch_t * cfg.patch_h * cfg.patch_w;
    const int64_t patch_block = 32;
    const int64_t kern =
        ((raw_kern + patch_block - 1) / patch_block) * patch_block;
    const int64_t head_out =
        cfg.out_dim * cfg.patch_t * cfg.patch_h * cfg.patch_w;
    const int64_t q_cols = std::max(d, head_out);
    const int64_t chunk = int64_t(ffn_chunk_rows(size_t(tokens)));
    const int64_t ffn_elems = std::max<int64_t>(2 * tokens * d, chunk * f);
    int64_t bytes =
        tokens * d * 4 + chunk * d * 4 + chunk * q_cols * 4 +
        ffn_elems * 4 + tl * d * 4 * 2 + tokens * kern * 4 +
        tl * int64_t(cfg.text_dim) * 4 + tl * d * 4 +
        int64_t(cfg.num_layers) * 6 * 2 * d * 4 + 4 * d * 4;
    if (!licm_enabled()) {
      bytes += tokens * int64_t(cfg.head_dim() / 2) * 4 * 2 + tl * d * 4;
    }
    if (lora_max_rank > 0)
      bytes += std::max(tokens, tl) * lora_max_rank * 4;
    return bytes;
  }

  void release_device() {
    clo_release();
    if (streaming) release_stream_slots();
    if (!weights_resident) return;
    for (Task& t : tasks) {
      if (t.dst->loaded) {
        quant::cuda::unregister_weight_device(t.dst->tensor);
        t.dst->loaded = false;
      }
    }
    for (DevBuf* b :
         {&d_x, &d_hidden, &d_patch, &d_text_in, &d_tx, &d_ctx, &d_mod,
          &d_head_mod, &d_rcos, &d_rsin, &d_y, &d_q, &d_k, &d_v, &d_attn,
          &d_proj, &d_ffn, &d_ctx_k, &d_ctx_v, &d_head, &d_lora_t})
      b->release();
    clear_ctx_cache();
    clear_rope_cache();
    active_context = nullptr;
    weights_resident = false;
  }

  std::expected<void, std::string> ensure_resident() {
    if (weights_resident) return {};
    for (Task& t : tasks) {
      if (!upload_qmat(*t.dst))
        return std::unexpected("re-upload failed for " + t.name);
    }
    weights_resident = true;
    return {};
  }

  ~Impl() {
    clo_release();
    if (streaming) release_stream_slots();
    clear_ctx_cache();
    clear_rope_cache();
    for (Task& t : tasks) {
      if (t.dst->loaded) quant::cuda::unregister_weight_device(t.dst->tensor);
    }
    auto free_qmat = [](QMat& q) {
      cdit::device_free(q.d_bias);
      q.d_bias = nullptr;
    };
    for (QMat* p : {&time0, &time2, &time_proj, &text0, &text2, &patch_w,
                    &head_w})
      free_qmat(*p);
    for (WanLayer& v : layers) {
      for (QMat* p : {&v.q, &v.k, &v.v, &v.o, &v.ca_q, &v.ca_k, &v.ca_v,
                      &v.ca_o, &v.ffn0, &v.ffn2})
        free_qmat(*p);
      for (void* p : {v.d_qn, v.d_kn, v.d_ca_qn, v.d_ca_kn, v.d_norm3_w,
                      v.d_norm3_b})
        cdit::device_free(p);
    }
  }
};

bool dit_cuda_available() noexcept { return cdit::device_available(); }

std::expected<std::unique_ptr<CudaWanDiffusionTransformer>, std::string>
CudaWanDiffusionTransformer::load(const std::filesystem::path& dir,
                                  const WanLoraAdapter* lora) {
  if (!dit_cuda_available()) return std::unexpected("CUDA is not available");
  auto impl = std::unique_ptr<Impl>(new Impl());
  impl->lora = lora;
  if (auto r = impl->load_config(dir); !r) return std::unexpected(r.error());

  auto reader = safetensors::ShardedReader::load(
      dir / "diffusion_pytorch_model.safetensors.index.json");
  if (!reader)
    return std::unexpected("safetensors: " + reader.error().message);
  impl->reader = std::make_unique<safetensors::ShardedReader>(std::move(*reader));
  impl->plan_tasks();
  for (const auto& t : impl->tasks) {
    impl->weight_bytes += int64_t(t.expected_bytes());
    if (t.has_bias) impl->weight_bytes += int64_t(t.rows * 4);
  }
  std::fprintf(stderr, "sonicboom: wan.dit quant=%s body_bytes=%.2f GiB\n",
               quant::quant_type_info(impl->body_quant)->name,
               double(impl->weight_bytes) / (1024.0 * 1024.0 * 1024.0));
  if (auto r = impl->load_norms(); !r) return std::unexpected(r.error());

  void* up = cdit::stream_create();
  if (up == nullptr) return std::unexpected("could not create upload stream");
  std::expected<void, std::string> r =
      env_is("SONICBOOM_WAN_LOAD", "mmap") ? impl->load_weights_mmap(up)
                                           : impl->load_weights_pread(up);
  cdit::stream_destroy(up);
  if (!r) return std::unexpected(r.error());
  if (lora != nullptr && impl->lora_applied != lora->tensors.size()) {
    std::string missing;
    for (const auto& [name, lt] : lora->tensors) {
      (void)lt;
      bool found = false;
      for (const auto& t : impl->tasks)
        if (t.name == name) found = true;
      if (!found) {
        if (!missing.empty()) missing += ", ";
        missing += name;
      }
    }
    return std::unexpected("wan lora: target weight not found: " + missing);
  }
  return std::unique_ptr<CudaWanDiffusionTransformer>(
      new CudaWanDiffusionTransformer(std::move(impl)));
}

std::expected<std::unique_ptr<CudaWanDiffusionTransformer>, std::string>
CudaWanDiffusionTransformer::load_gguf(
    const std::filesystem::path& config_path,
    const std::filesystem::path& gguf_path, const WanLoraSpec* lora,
    const char* expert) {
  if (!dit_cuda_available()) return std::unexpected("CUDA is not available");
  auto impl = std::unique_ptr<Impl>(new Impl());
  if (auto r = impl->load_gguf_impl(config_path, gguf_path, lora, expert); !r)
    return std::unexpected(r.error());
  return std::unique_ptr<CudaWanDiffusionTransformer>(
      new CudaWanDiffusionTransformer(std::move(impl)));
}

bool CudaWanDiffusionTransformer::streaming() const noexcept {
  return impl_->streaming;
}

void CudaWanDiffusionTransformer::clear_step_cache() {
  impl_->clear_step_cache();
}

bool CudaWanDiffusionTransformer::step_cache_populated() const noexcept {
  return impl_->step_cache_populated();
}

int64_t CudaWanDiffusionTransformer::streaming_workspace_bytes(
    int64_t tokens) const noexcept {
  if (!impl_->streaming) return 0;
  return impl_->streaming_workspace_bytes(tokens);
}

CudaWanDiffusionTransformer::CudaWanDiffusionTransformer(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CudaWanDiffusionTransformer::~CudaWanDiffusionTransformer() = default;

const WanDitConfig& CudaWanDiffusionTransformer::config() const noexcept {
  return impl_->cfg;
}

int64_t CudaWanDiffusionTransformer::weight_bytes() const noexcept {
  return impl_->weight_bytes;
}

void CudaWanDiffusionTransformer::release_device() { impl_->release_device(); }
void CudaWanDiffusionTransformer::release_workspace() {
  impl_->release_workspace();
}
bool CudaWanDiffusionTransformer::device_resident() const noexcept {
  return impl_->weights_resident;
}
std::expected<void, std::string>
CudaWanDiffusionTransformer::ensure_device_resident() {
  return impl_->ensure_resident();
}

std::expected<std::vector<float>, std::string>
CudaWanDiffusionTransformer::forward(std::span<const float> hidden,
                                     int64_t f_lat, int64_t h_lat,
                                     int64_t w_lat,
                                     std::span<const float> token_timesteps,
                                     std::span<const float> text,
                                     int64_t step_index, int64_t step_total,
                                     int64_t branch) {
  std::vector<float> out;
  if (auto r = impl_->forward_impl(hidden, f_lat, h_lat, w_lat,
                                   token_timesteps, text, out, step_index,
                                   step_total, branch);
      !r)
    return std::unexpected(r.error());
  return out;
}

std::expected<WanCfgForwardResult, std::string>
CudaWanDiffusionTransformer::forward_cfg(
    std::span<const float> hidden, int64_t f_lat, int64_t h_lat,
    int64_t w_lat, std::span<const float> token_timesteps,
    std::span<const float> text_cond, std::span<const float> text_uncond,
    int64_t step_index, int64_t step_total) {
  WanCfgForwardResult out;
  if (auto r = impl_->forward_cfg_impl(hidden, f_lat, h_lat, w_lat,
                                       token_timesteps, text_cond, text_uncond,
                                       out.cond, out.uncond, step_index,
                                       step_total, out.batched);
      !r)
    return std::unexpected(r.error());
  return out;
}

WanForwardStats CudaWanDiffusionTransformer::last_stats() const noexcept {
  WanForwardStats s;
  s.node_dispatches = impl_->dispatch_count;
  s.clo = impl_->streaming ? false : clo_enabled();
  return s;
}

WanResidencyPlan plan_wan_residency(int64_t free_vram_mb,
                                    int64_t budget_override_mb,
                                    int64_t block_bytes, int64_t reserve_mb,
                                    int64_t num_layers) {
  WanResidencyPlan p;
  p.free_vram_mb = std::max<int64_t>(0, free_vram_mb);
  p.reserve_mb = std::max<int64_t>(0, reserve_mb);
  p.num_layers = std::max<int64_t>(0, num_layers);
  constexpr int64_t kMiB = 1024 * 1024;
  p.block_mb = block_bytes > 0 ? (block_bytes + kMiB - 1) / kMiB : 0;
  p.budget_mb = budget_override_mb > 0 ? budget_override_mb : p.free_vram_mb;
  if (p.block_mb > 0 && p.num_layers > 0) {
    const int64_t avail_mb = std::max<int64_t>(0, p.budget_mb - p.reserve_mb);
    p.n_resident = std::min<int64_t>(p.num_layers, avail_mb / p.block_mb);
  }
  if (p.num_layers > 0 && p.n_resident >= p.num_layers)
    p.mode = "full";
  else if (p.n_resident > 0)
    p.mode = "hybrid";
  else
    p.mode = "stream";
  return p;
}

WanHostCachePolicy plan_wan_host_cache(const char* env_mode, int64_t steps,
                                       uint64_t total_bytes,
                                       uint64_t mem_available_bytes,
                                       uint64_t rss_bytes) {
  constexpr uint64_t kGiB = 1024ull * 1024 * 1024;
  WanHostCachePolicy p;
  const bool force_on = env_mode != nullptr &&
                        std::strcmp(env_mode, "on") == 0;
  const bool force_off = env_mode != nullptr &&
                         std::strcmp(env_mode, "off") == 0;
  if (force_on) {
    p.enabled = true;
    p.reason = "forced_on";
    return p;
  }
  if (force_off) {
    p.enabled = false;
    p.reason = "forced_off";
    return p;
  }
  if (steps <= 0) {
    p.reason = "auto_steps_unknown";
    return p;
  }
  if (steps < 10) {
    p.reason = "auto_few_steps";
    return p;
  }
  if (mem_available_bytes == 0 ||
      mem_available_bytes < total_bytes + 2 * kGiB) {
    p.reason = "auto_mem_available";
    return p;
  }
  if (rss_bytes + total_bytes + (256ull * 1024 * 1024) >= 18 * kGiB) {
    p.reason = "auto_rss_cap";
    return p;
  }
  p.enabled = true;
  p.reason = "auto";
  return p;
}

}  // namespace sonicboom::wan
