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

// SonicBoom stable C ABI implementation.
//
// A thin C-compatible facade over the SonicBoom core S-Expr pipeline. The
// opaque handles own C++ objects (sx::Document, sx::Executable) behind the
// boundary; no C++ type, MLIR/LLVM/ATen/c10 type, or exception crosses into
// the C interface. All C++ failures are folded into the boom_status/boom_error
// value-or-error convention below.

#include <sonicboom/capi.h>

#include <sonicboom/autograd.h>
#include <sonicboom/gguf/quantize.h>
#include <sonicboom/gguf/reader.h>
#include <sonicboom/model/config.h>
#include <sonicboom/model/loader.h>
#include <sonicboom/model/plan.h>
#include <sonicboom/nn/sampling.h>
#include <sonicboom/numerics.h>
#include <sonicboom/planner/kv_cache.h>
#include <sonicboom/quant/quantized_matmul.h>
#include <sonicboom/runtime.h>
#include <sonicboom/scalar_type.h>
#include <sonicboom/sx/exec.h>
#include <sonicboom/sx/ir.h>
#include <sonicboom/sx/model_def.h>
#include <sonicboom/sx/parser.h>
#include <sonicboom/tensor.h>
#include <sonicboom/training/clip_grad_norm.h>
#include <sonicboom/device/activation_arena.h>
#include <sonicboom/device/graph.h>
#include <sonicboom/training/param.h>
#include <sonicboom/vocab/grammar.h>
#include <sonicboom/vocab/vocab.h>

// core/src is a private include directory for this target (core/CMakeLists):
// the decision registry is internal runtime state, not a Layer 2 header.
#include "device/state_store.h"
#include "device/weight_store.h"
#include "planner/autotune.h"
#include "planner/decision_registry.h"
#include "planner/memory_budget.h"
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
#include "planner/vulkan_backend.h"
#include "vulkan/vk_llm.h"
#endif
// Private to this directory: boom_error's definition + the guard/set_error
// helpers shared with capi_image.cpp.
#include "capi_private.h"
#include "training/device_graph_kernels.h"
// Generated at build time (cmake/WriteBuildTag.cmake, a private include
// directory of this target): the revision the library was built from. It is
// rewritten only when the revision changes.
#include "boom_build_tag.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sx = sonicboom::sx;

// --- Opaque handle definitions (private to this translation unit) -----------

struct boom_document {
  sx::Document doc;
};

struct boom_executable {
  // Exactly one of the two is set: the CPU interpreter's executable
  // (boom_compile) or a compiled device training graph (boom_compile_device). The
  // introspection, bind, execute and retrieve entry points below are shared,
  // and so are the boom_run_multi semantics.
  //
  // The CPU executable is shared with parameter views, which must outlive
  // this handle; freeing it here only drops this reference.
  std::shared_ptr<sx::Executable> exe;
  std::unique_ptr<sonicboom::device::DeviceGraph> device;
  // The store an inference executable bound its weights from, and the store a
  // training executable bound its parameter/accumulator/moment inputs from.
  // Kept alive here so the device buffers stay valid whatever order the two
  // handles are freed.
  std::shared_ptr<sonicboom::device::WeightStore> weights_store;
  std::shared_ptr<sonicboom::device::StateStore> state_store;
  bool input_bound = false;
  sx::Bytes input;    // copied at bind time
  sx::Bytes output;   // retained after execute
  bool has_output = false;

  bool is_device() const { return device != nullptr; }
  std::size_t input_count() const;
  std::size_t output_count() const;
  void input_info(std::size_t index, boom_dtype *dtype_out, int64_t *rank_out,
                  const int64_t **dims_out, uint64_t *num_bytes_out) const;
  void output_info(std::size_t index, boom_dtype *dtype_out, int64_t *rank_out,
                   const int64_t **dims_out, uint64_t *num_bytes_out) const;
  uint64_t input_num_bytes(std::size_t index) const;
  uint64_t output_num_bytes(std::size_t index) const;
  // Tensor names in binding order; nullptr for the CPU interpreter, whose
  // executable does not retain value names.
  const char *input_name(std::size_t index) const;
  const char *output_name(std::size_t index) const;
};

struct boom_tensor {
  nt::Tensor t;
};

struct boom_weights {
  std::shared_ptr<sonicboom::device::WeightStore> store;
};

struct boom_activation_arena {
  std::shared_ptr<sonicboom::device::ActivationArena> arena;
};

struct boom_state_store {
  std::shared_ptr<sonicboom::device::StateStore> store;
};

// A read-only host view of one executable parameter. The shared owner keeps
// the executable implementation — and therefore the parameter's bytes — alive
// independently of the public boom_executable handle.
struct boom_storage {
  std::shared_ptr<sx::Executable> owner;
  std::size_t index = 0;
};

struct boom_tape {
  sonicboom::Tape tape;
};

struct boom_param {
  std::unique_ptr<sonicboom::training::Param> p;
};

namespace model = sonicboom::model;
namespace nn = sonicboom::nn;
namespace gguf = sonicboom::gguf;
namespace planner = sonicboom::planner;
namespace quant = sonicboom::quant;
namespace tune = sonicboom::tune;
namespace vocab = sonicboom::vocab;

// The GGUF reader owns the byte buffer every Gemma4Model weight span borrows
// from, so the model and its reader travel together in one heap object. Both
// the model handle and every session hold a shared_ptr to this bundle, so the
// buffer outlives the last consumer regardless of free order (a garbage-
// collected binding frees in no guaranteed order).
struct boom_llm_bundle {
  // gguf::Reader is move-only with a private default constructor, so the
  // bundle takes the reader in and owns it for the model's lifetime.
  explicit boom_llm_bundle(gguf::Reader&& r) : reader(std::move(r)) {}
  // The bundle's last reference is the model's last reference (every session
  // holds one), so this is the one point where the model's device memory can
  // go back to the driver: block by block, the pool's free list would keep it
  // for the next model. Runs before the members are destroyed, so the reader's
  // weight buffer (and the pinned mapping into it) is still valid.
  ~boom_llm_bundle() { model::release_device_owner(owner); }
  gguf::Reader reader;
  model::Gemma4Model model;
  vocab::Vocab vocab;  // loaded from tokenizer.ggml.* on model load
  // Device-resource owner id (0 without CUDA). Everything this model's load
  // and sessions allocate on the device is tagged with it.
  uint64_t owner = model::device_owner_create();
};

struct boom_llm_model {
  std::shared_ptr<boom_llm_bundle> bundle;
  // Handle lifetime guard, the model-level counterpart of the session's. Every
  // call that reads the model takes a ModelRef; model_free removes the handle
  // from the live set and waits for these to drain before deleting it. The
  // bundle is untouched: a session holding it keeps the weights alive.
  uint32_t refs = 0;
};

struct boom_llm_session {
  std::shared_ptr<boom_llm_bundle> bundle;
  uint64_t n_ctx = 0;
  std::vector<boom_token> prompt;       // current prompt (decode continues from it)
  std::vector<boom_token> prev_prompt;  // previous prompt, for reuse reporting

  // CUDA fast-path session state (item 2 rewire): the device KV cache persists
  // in `kv` across prefill/decode calls, so decode continues token-by-token
  // without re-running the prefill. Unused on the CPU fallback.
  planner::KvCacheSession kv;         // persistent KV cache + token history
  uint64_t token = 0;                 // current decode token (CUDA path)
  uint64_t pos = 0;                   // next decode position (CUDA path)
  int64_t pending = -1;               // first token from prefill, awaiting emit
  bool prefill_done = false;          // a CUDA prefill has run
  // Resolved backend for this session. use_cuda keeps the CUDA/CPU dispatch
  // below independent of the machine's GPU once SONICBOOM_BACKEND selected it.
  bool use_cuda = false;
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  // Vulkan dense executor and the final prompt logits kept for the first
  // sampled decode token.
  std::unique_ptr<sonicboom::vulkan::VkLlmSession> vk;
  std::vector<float> vk_logits;
#endif

  // Constrained decoding (optional): the grammar every sampled token must keep
  // acceptable. `grammar_mask` is the allowed-token bitmap recomputed from the
  // grammar's state before each step; reset at every prefill (a new turn).
  // `grammar_text` is the GBNF the installed grammar was built from, so the
  // same constraint installed again can keep the compiled grammar (and its
  // per-state masks) instead of rebuilding the vocabulary trie.
  std::unique_ptr<vocab::Grammar> grammar;
  std::string grammar_text;
  std::vector<uint8_t> grammar_mask;
  bool grammar_done = false;  // a stop token finished the grammar

  // Sampled decode (temperature > 0) reuses the same session path: the prefill
  // above fills the persistent KV cache and hands its final-position logits to
  // `sampled` (device-resident), so the first sampled token is a device select
  // over those logits and each further step replays the captured sampled decode
  // graph on the same cache. `sampled_started` distinguishes the first draw
  // (from the stored prefill logits, at position = prompt length) from the
  // decode steps that follow it.
  model::SampledState *sampled = nullptr;
  bool sampled_started = false;

  // Handle lifetime guard. Every API call that touches a session takes a
  // SessionRef; session_free removes the handle from the live set and waits for
  // the outstanding references to drain before tearing anything down. A call
  // that arrives after the removal is refused instead of touching freed memory,
  // so a concurrent decode/free cannot become a use-after-free.
  uint32_t refs = 0;
  // The history a sampled decode penalizes: the prompt plus every token this
  // session has emitted since the last prefill. Kept across decode calls so a
  // second call without a new prefill continues the same penalty history.
  std::vector<int64_t> sampled_history;

  // The seed of the last boom_llm_decode (0 for greedy), for
  // boom_llm_session_last_seed: a caller showing "seed N" next to a reply
  // reads it from the session it just decoded on.
  uint64_t last_seed = 0;

  // The optional batched token callback (boom_llm_session_set_token_batch_callback).
  // While set, decode delivers each step's tokens through it once instead of
  // calling the per-call per-token callback for every token.
  boom_llm_token_batch_cb batch_cb = nullptr;
  void *batch_user = nullptr;
};

namespace {

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;

// Live-model registry for the handle lifetime guard (see boom_llm_model). The
// mutex orders "is this handle still live" against model_free's removal, so a
// model call is only ever taken on a handle that free has not started tearing
// down. It protects the handle, not the weights: sessions hold the bundle.
std::mutex g_models_mu;
std::condition_variable g_models_cv;
std::unordered_set<boom_llm_model *> g_models;

class ModelRef {
 public:
  explicit ModelRef(const boom_llm_model *h) {
    if (!h) return;
    std::lock_guard<std::mutex> lk(g_models_mu);
    auto it = g_models.find(const_cast<boom_llm_model *>(h));
    if (it == g_models.end()) return;
    ++(*it)->refs;
    h_ = *it;
  }
  ~ModelRef() {
    if (!h_) return;
    std::lock_guard<std::mutex> lk(g_models_mu);
    if (--h_->refs == 0) g_models_cv.notify_all();
  }
  ModelRef(const ModelRef &) = delete;
  ModelRef &operator=(const ModelRef &) = delete;
  explicit operator bool() const { return h_ != nullptr; }

 private:
  boom_llm_model *h_ = nullptr;
};

// Live-session registry for the handle lifetime guard (see boom_llm_session). The
// mutex orders "is this handle still live" against session_free's removal, so a
// reference is only ever taken on a handle that free has not started tearing
// down. It protects the handle itself, not session execution: the core's
// execution lock serializes the device work.
std::mutex g_sessions_mu;
std::condition_variable g_sessions_cv;
std::unordered_set<boom_llm_session *> g_sessions;

class SessionRef {
 public:
  explicit SessionRef(boom_llm_session *h) {
    if (!h) return;
    std::lock_guard<std::mutex> lk(g_sessions_mu);
    if (g_sessions.count(h) == 0) return;
    ++h->refs;
    h_ = h;
    // Every session call that can allocate runs under the session's model
    // owner, so the block it allocates is returned when that model goes. The
    // scope is per call (the thread may serve several models in turn) and
    // nests with the ones the core installs internally.
    scope_.emplace(h->bundle->owner);
  }
  ~SessionRef() {
    if (!h_) return;
    std::lock_guard<std::mutex> lk(g_sessions_mu);
    if (--h_->refs == 0) g_sessions_cv.notify_all();
  }
  SessionRef(const SessionRef &) = delete;
  SessionRef &operator=(const SessionRef &) = delete;
  explicit operator bool() const { return h_ != nullptr; }

 private:
  boom_llm_session *h_ = nullptr;
  // Destroyed after the reference counts down: either order is safe (the
  // owner tag is the session state's, not this call's).
  std::optional<model::DeviceOwnerScope> scope_;
};

// Deliver one token through whichever channel the session holds: the batched
// callback (as a batch of one) or the per-call per-token callback. Returns
// true when the caller asked the decode to stop before this token.
bool emit_one_token(boom_llm_session &session, boom_llm_token_cb cb, void *user,
                    int64_t tok) {
  if (session.batch_cb) {
    const boom_token t = static_cast<boom_token>(tok);
    return session.batch_cb(session.batch_user, &t, 1) < 1;
  }
  return cb && cb(user, static_cast<boom_token>(tok));
}

// Deliver the tokens of one decode step through the batched callback in one
// call; returns how many leading tokens the caller took.
size_t emit_token_batch(boom_llm_session &session, const int64_t *toks,
                        size_t count) {
  std::vector<boom_token> tokens(count);
  for (size_t i = 0; i < count; ++i)
    tokens[i] = static_cast<boom_token>(toks[i]);
  const size_t took = session.batch_cb(session.batch_user, tokens.data(), count);
  return took < count ? took : count;
}

boom_status fail_arg(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_INTERNAL, "invalid argument");
  return BOOM_ERR_INTERNAL;
}

// A non-null handle that SessionRef did not accept: boom_llm_session_free has
// removed it from the live set (or it was never one). The call is well-formed;
// the session is gone, so it is reported as such instead of as a bad argument.
boom_status fail_freed(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_INTERNAL, "session is freed");
  return BOOM_ERR_INTERNAL;
}

// A non-null model handle that ModelRef did not accept: it was freed (or
// unloaded) already. Reported instead of touching the freed wrapper.
boom_status fail_freed_model(boom_error **err_out) {
  set_error(err_out, BOOM_ERRKIND_INTERNAL, "model is freed");
  return BOOM_ERR_INTERNAL;
}

boom_dtype map_dtype(sx::DType d) {
  switch (d) {
  case sx::DType::Float32:  return BOOM_DTYPE_FLOAT32;
  case sx::DType::Float16:  return BOOM_DTYPE_FLOAT16;
  case sx::DType::BFloat16: return BOOM_DTYPE_BFLOAT16;
  case sx::DType::Float64:  return BOOM_DTYPE_FLOAT64;
  case sx::DType::Int8:     return BOOM_DTYPE_INT8;
  case sx::DType::UInt8:    return BOOM_DTYPE_UINT8;
  case sx::DType::Int16:    return BOOM_DTYPE_INT16;
  case sx::DType::Int32:    return BOOM_DTYPE_INT32;
  case sx::DType::Int64:    return BOOM_DTYPE_INT64;
  case sx::DType::Bool:     return BOOM_DTYPE_BOOL;
  }
  return BOOM_DTYPE_FLOAT32;  // unreachable
}

boom_error_kind parse_errkind(sx::ErrorCategory c) {
  switch (c) {
  case sx::ErrorCategory::Lexical:     return BOOM_ERRKIND_PARSE_LEXICAL;
  case sx::ErrorCategory::Syntax:      return BOOM_ERRKIND_PARSE_SYNTAX;
  case sx::ErrorCategory::Semantic:    return BOOM_ERRKIND_PARSE_SEMANTIC;
  case sx::ErrorCategory::Unsupported: return BOOM_ERRKIND_PARSE_UNSUPPORTED;
  }
  return BOOM_ERRKIND_INTERNAL;
}

boom_error_kind exec_errkind(sx::ExecErrorKind k) {
  switch (k) {
  case sx::ExecErrorKind::Weight:   return BOOM_ERRKIND_WEIGHT;
  case sx::ExecErrorKind::Compile:  return BOOM_ERRKIND_COMPILE;
  case sx::ExecErrorKind::Binding:  return BOOM_ERRKIND_BINDING;
  case sx::ExecErrorKind::Runtime:  return BOOM_ERRKIND_RUNTIME;
  }
  return BOOM_ERRKIND_INTERNAL;
}

boom_status exec_status(sx::ExecErrorKind k) {
  switch (k) {
  case sx::ExecErrorKind::Weight:   return BOOM_ERR_WEIGHT;
  case sx::ExecErrorKind::Compile:  return BOOM_ERR_COMPILE;
  case sx::ExecErrorKind::Binding:  return BOOM_ERR_BINDING;
  case sx::ExecErrorKind::Runtime:  return BOOM_ERR_RUNTIME;
  }
  return BOOM_ERR_INTERNAL;
}

uint64_t tensor_num_bytes(const sx::TensorType &t) {
  // Byte size via checked arithmetic; 0 on element-count/byte-count overflow or
  // an unknown dtype. A successfully compiled Executable has already had its
  // sizes validated by Executable::compile, so 0 here is unreachable for any
  // executable this function is asked to describe.
  return static_cast<uint64_t>(sx::tensor_byte_size(t).value_or(0));
}

} // namespace

// --- Build info -------------------------------------------------------------

// The BOOM_BUILD_* macros are defined by capi/CMakeLists.txt. The revision comes
// from the generated boom_build_tag.h, written at build time so it follows the
// checkout instead of the last configure; the rest are resolved at configure
// time in the top-level CMakeLists.txt. The fallbacks keep the file compilable
// on its own (e.g. a syntax-only check) — a library built that way reports the
// truth about its own ignorance rather than a plausible guess.

#ifndef BOOM_BUILD_GIT
#define BOOM_BUILD_GIT "unknown"
#endif
#ifndef BOOM_BUILD_GIT_TAG
#define BOOM_BUILD_GIT_TAG "unknown"
#endif
#ifndef BOOM_BUILD_TYPE
#define BOOM_BUILD_TYPE ""
#endif
#ifndef BOOM_BUILD_CUDA_ENABLED
#define BOOM_BUILD_CUDA_ENABLED 0
#endif
#ifndef BOOM_BUILD_CUDA_ARCHS
#define BOOM_BUILD_CUDA_ARCHS ""
#endif
#ifndef BOOM_BUILD_CUDA_TOOLKIT
#define BOOM_BUILD_CUDA_TOOLKIT ""
#endif
#ifndef BOOM_BUILD_LLVM_VERSION
#define BOOM_BUILD_LLVM_VERSION "none"
#endif
#ifndef BOOM_BUILD_LLVM_MAJOR
#define BOOM_BUILD_LLVM_MAJOR 0
#endif
#ifndef BOOM_BUILD_LLVM_ORIGIN
#define BOOM_BUILD_LLVM_ORIGIN "none"
#endif
#ifndef BOOM_BUILD_PLATFORM
#define BOOM_BUILD_PLATFORM "unknown"
#endif

namespace {

// Append `"…"` with the characters JSON requires escaped. The build strings come
// from CMake (a compiler's version, a path-derived origin) — none of them should
// contain a quote or a control character, but a stray one must not produce a
// document the caller's parser rejects.
void append_json_string(std::string &out, const char *s) {
  out.push_back('"');
  for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s);
       p && *p; ++p) {
    switch (*p) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (*p < 0x20) {
          const char *hex = "0123456789abcdef";
          out += "\\u00";
          out.push_back(hex[*p >> 4]);
          out.push_back(hex[*p & 0xf]);
        } else {
          out.push_back(static_cast<char>(*p));
        }
    }
  }
  out.push_back('"');
}

// Comma-separated "80,86" → a JSON array of strings. Empty → [].
void append_json_arch_array(std::string &out, const char *csv) {
  out.push_back('[');
  if (csv && *csv) {
    bool first = true;
    std::string token;
    for (const char *p = csv;; ++p) {
      if (*p == ',' || *p == '\0') {
        if (!first) out.push_back(',');
        append_json_string(out, token.c_str());
        first = false;
        token.clear();
        if (*p == '\0') break;
      } else {
        token.push_back(*p);
      }
    }
  }
  out.push_back(']');
}

std::string make_build_info() {
  std::string out;
  out.reserve(256);
  out += "{\"git_commit\":";
  append_json_string(out, BOOM_BUILD_GIT);
  out += ",\"git_tag\":";
  append_json_string(out, BOOM_BUILD_GIT_TAG);
  out += ",\"build_type\":";
  append_json_string(out, BOOM_BUILD_TYPE);

  out += ",\"cuda\":{\"enabled\":";
  out += BOOM_BUILD_CUDA_ENABLED ? "true" : "false";
  out += ",\"archs\":";
  if (BOOM_BUILD_CUDA_ENABLED) {
    append_json_arch_array(out, BOOM_BUILD_CUDA_ARCHS);
  } else {
    out += "[]";
  }
  out += ",\"toolkit\":";
  append_json_string(out, BOOM_BUILD_CUDA_ENABLED ? BOOM_BUILD_CUDA_TOOLKIT : "");

  out += "},\"llvm\":{\"version\":";
  append_json_string(out, BOOM_BUILD_LLVM_VERSION);
  out += ",\"major\":";
  out += std::to_string(BOOM_BUILD_LLVM_MAJOR);
  out += ",\"origin\":";
  append_json_string(out, BOOM_BUILD_LLVM_ORIGIN);

  out += "},\"platform\":";
  append_json_string(out, BOOM_BUILD_PLATFORM);
  out += "}";
  return out;
}

} // namespace

const char *boom_build_info(void) {
  // Function-local static: built on first call, thread-safe since C++11, and
  // valid for the rest of the process. No exception can escape — every input is
  // a string literal baked in at configure time, so the allocation is the only
  // thing that could throw, and returning the same stable pointer afterwards
  // means a caller that retried would still get a usable string.
  static const std::string info = make_build_info();
  return info.c_str();
}

namespace {

// FNV-1a 64 over bytes, continuing from H.
uint64_t fnv1a(uint64_t h, const void *data, size_t len) {
  const auto *p = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  return h;
}

// The tune-table digest: each table's archive name, a NUL, its bytes (or a
// fixed marker when the file does not exist), and a NUL, folded in the
// library's own table order. Hashes tables only — never the append-only logs.
std::string make_tune_digest() {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (const auto &table : sonicboom::tune::table_files()) {
    h = fnv1a(h, table.name.data(), table.name.size());
    h = fnv1a(h, "\0", 1);
    std::ifstream in(table.path, std::ios::binary);
    if (!in) {
      static constexpr char kMissing[] = "<missing>";
      h = fnv1a(h, kMissing, sizeof(kMissing) - 1);
    } else {
      char buf[65536];
      while (in.read(buf, sizeof(buf)) || in.gcount() > 0)
        h = fnv1a(h, buf, static_cast<size_t>(in.gcount()));
    }
    h = fnv1a(h, "\0", 1);
  }
  char out[17];
  std::snprintf(out, sizeof(out), "%016llx",
                static_cast<unsigned long long>(h));
  return out;
}

}  // namespace

const char *boom_tune_digest(void) {
  // Computed on first call and stable afterwards, like boom_build_info: a
  // server's fingerprint is taken before its first reply, and a digest that
  // moved as tables were written later would name a scope it no longer
  // describes. A C ABI function must not let an allocation failure escape.
  static const std::string digest = [] {
    try {
      return make_tune_digest();
    } catch (...) {
      return std::string("unavailable");
    }
  }();
  return digest.c_str();
}

// --- Error inspection -------------------------------------------------------

const char *boom_error_message(const boom_error *err) {
  return err ? err->message.c_str() : "";
}

boom_error_kind boom_error_get_kind(const boom_error *err) {
  return err ? err->kind : BOOM_ERRKIND_NONE;
}

void boom_error_free(boom_error *err) { delete err; }

// --- Parse ------------------------------------------------------------------

boom_status boom_parse(const char *text, size_t len, boom_document **doc_out,
                   boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!text || !doc_out)
          return fail_arg(err_out);
        *doc_out = nullptr;

        auto res = sx::parse_document(std::string_view(text, len));
        if (!res) {
          set_error(err_out, parse_errkind(res.error().category),
                    res.error().message.c_str());
          return BOOM_ERR_PARSE;
        }

        auto *doc = new boom_document();
        doc->doc = std::move(*res);
        *doc_out = doc;
        return BOOM_OK;
      },
      err_out);
}

// --- Compile ----------------------------------------------------------------

boom_status boom_compile(const boom_document *doc, const char *base_dir,
                     boom_executable **exe_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!doc || !exe_out)
          return fail_arg(err_out);
        *exe_out = nullptr;
#if defined(SONICBOOM_EMBEDDED_RUNTIME) && SONICBOOM_EMBEDDED_RUNTIME
        set_error(err_out, BOOM_ERRKIND_RUNTIME,
                  "boom_compile: the S-Expr CPU compiler (Boom IR/MLIR) is "
                  "unavailable in this embedded runtime build "
                  "(SONICBOOM_EMBEDDED_RUNTIME=ON)");
        return BOOM_ERR_UNSUPPORTED;
#else
        auto weights =
            sx::load_external_weights(doc->doc, base_dir ? base_dir : "");
        if (!weights) {
          set_error(err_out, exec_errkind(weights.error().kind),
                    weights.error().message.c_str());
          return exec_status(weights.error().kind);
        }

        auto exe = sx::Executable::compile(doc->doc, *weights);
        if (!exe) {
          set_error(err_out, exec_errkind(exe.error().kind),
                    exe.error().message.c_str());
          return exec_status(exe.error().kind);
        }

        auto *out = new boom_executable();
        // shared, not unique: a parameter view keeps the implementation alive
        // after boom_executable_free drops this handle.
        out->exe = std::shared_ptr<sx::Executable>(std::move(*exe));
        *exe_out = out;
        return BOOM_OK;
#endif
      },
      err_out);
}

namespace {

boom_status compile_device_mode(
    const boom_document *doc, bool inference,
    sonicboom::device::DeviceGraph::Precision precision,
    boom_executable **exe_out, boom_error **err_out,
    std::shared_ptr<sonicboom::device::ActivationArena> arena = nullptr) {
  return guard(
      [&]() -> boom_status {
        if (!doc || !exe_out)
          return fail_arg(err_out);
        *exe_out = nullptr;
#if defined(SONICBOOM_EMBEDDED_RUNTIME) && SONICBOOM_EMBEDDED_RUNTIME
        set_error(err_out, BOOM_ERRKIND_RUNTIME,
                  "device graph compilation is unavailable in this embedded "
                  "runtime build (SONICBOOM_EMBEDDED_RUNTIME=ON)");
        return BOOM_ERR_UNSUPPORTED;
#else
        auto graph = sonicboom::device::DeviceGraph::compile(
            doc->doc, inference ? sonicboom::device::DeviceGraph::Mode::Inference
                                : sonicboom::device::DeviceGraph::Mode::Training,
            precision, std::move(arena));
        if (!graph) {
          set_error(err_out, BOOM_ERRKIND_COMPILE, graph.error().c_str());
          return BOOM_ERR_COMPILE;
        }

        auto *out = new boom_executable();
        out->device = std::move(*graph);
        *exe_out = out;
        return BOOM_OK;
#endif
      },
      err_out);
}

} // namespace

boom_status boom_compile_device(const boom_document *doc, boom_executable **exe_out,
                            boom_error **err_out) {
  return compile_device_mode(
      doc, /*inference=*/false,
      sonicboom::device::DeviceGraph::Precision::Strict, exe_out, err_out);
}

boom_status boom_compile_device_ex(const boom_document *doc, int inference,
                                   boom_executable **exe_out,
                                   boom_error **err_out) {
  return compile_device_mode(
      doc, inference != 0, sonicboom::device::DeviceGraph::Precision::Strict,
      exe_out, err_out);
}

boom_status boom_compile_device_prec(const boom_document *doc, int inference,
                                     int precision,
                                     boom_executable **exe_out,
                                     boom_error **err_out) {
  if (precision != 0 && precision != 1)
    return guard([&]() { return fail_arg(err_out); }, err_out);
  return compile_device_mode(
      doc, inference != 0,
      precision == 1 ? sonicboom::device::DeviceGraph::Precision::Tf32
                     : sonicboom::device::DeviceGraph::Precision::Strict,
      exe_out, err_out);
}

// --- Shared activation arena (training) -------------------------------------

boom_status boom_activation_arena_create(boom_activation_arena **arena_out,
                                         boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!arena_out) return fail_arg(err_out);
        *arena_out = nullptr;
        auto *out = new boom_activation_arena();
        out->arena = std::make_shared<sonicboom::device::ActivationArena>();
        *arena_out = out;
        return BOOM_OK;
      },
      err_out);
}

void boom_activation_arena_free(boom_activation_arena *arena) { delete arena; }

boom_status boom_activation_arena_info(const boom_activation_arena *arena,
                                       uint64_t *capacity_out,
                                       uint64_t *peak_need_out,
                                       boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!arena || !arena->arena || !capacity_out || !peak_need_out)
          return fail_arg(err_out);
        *capacity_out = arena->arena->capacity();
        *peak_need_out = arena->arena->peak_need();
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_compile_device_arena(const boom_document *doc, int inference,
                                      int precision,
                                      boom_activation_arena *arena,
                                      boom_executable **exe_out,
                                      boom_error **err_out) {
  if (precision != 0 && precision != 1)
    return guard([&]() { return fail_arg(err_out); }, err_out);
  return guard(
      [&]() -> boom_status {
        if (!arena || !arena->arena) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "boom_compile_device_arena: the arena is null");
          return BOOM_ERR_BINDING;
        }
        return compile_device_mode(
            doc, inference != 0,
            precision == 1 ? sonicboom::device::DeviceGraph::Precision::Tf32
                           : sonicboom::device::DeviceGraph::Precision::Strict,
            exe_out, err_out, arena->arena);
      },
      err_out);
}

boom_status boom_device_memory_info(uint64_t *free_out, uint64_t *total_out,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!free_out || !total_out) return fail_arg(err_out);
        std::uint64_t free_bytes = 0, total_bytes = 0;
        if (!sonicboom::training::detail::dev_memory_info(&free_bytes,
                                                          &total_bytes)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "boom_device_memory_info: the device's memory is not "
                    "queryable (a build without CUDA?)");
          return BOOM_ERR_UNSUPPORTED;
        }
        *free_out = free_bytes;
        *total_out = total_bytes;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_train_kept_blocks(int free_known, uint64_t free_bytes,
                                   int override_known, uint64_t override_bytes,
                                   uint64_t weights_bytes,
                                   uint64_t persistent_bytes,
                                   uint64_t boundaries_bytes,
                                   uint64_t per_block_bytes, uint32_t n_layers,
                                   uint32_t *keep_out, int *all_out,
                                   double *budget_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!keep_out || !all_out || per_block_bytes == 0)
          return fail_arg(err_out);
        const planner::TrainMemoryPlan p = planner::plan_train_memory(
            free_known != 0, free_bytes, override_known != 0, override_bytes,
            weights_bytes, persistent_bytes, boundaries_bytes, per_block_bytes,
            n_layers);
        *keep_out = static_cast<uint32_t>(p.keep_blocks);
        *all_out = p.all ? 1 : 0;
        if (budget_out) {
          *budget_out = override_known ? static_cast<double>(override_bytes)
                       : free_known   ? static_cast<double>(free_bytes) * 0.95
                                      : 0.0;
        }
        return BOOM_OK;
      },
      err_out);
}

// --- Weight store (inference) -----------------------------------------------

boom_status boom_weights_open(const char *path, boom_weight_format format,
                              int convert_to_f32, boom_weights **weights_out,
                              boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!path || !weights_out)
          return fail_arg(err_out);
        *weights_out = nullptr;

        sonicboom::device::WeightStoreOptions options;
        switch (format) {
        case BOOM_WEIGHT_FORMAT_AUTO:
          options.format = sonicboom::device::WeightFormat::Auto;
          break;
        case BOOM_WEIGHT_FORMAT_SAFETENSORS:
          options.format = sonicboom::device::WeightFormat::Safetensors;
          break;
        case BOOM_WEIGHT_FORMAT_GGUF:
          options.format = sonicboom::device::WeightFormat::Gguf;
          break;
        default:
          return fail_arg(err_out);
        }
        options.convert_to_f32 = convert_to_f32 != 0;

        auto store = sonicboom::device::WeightStore::open(path, options);
        if (!store) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, store.error().c_str());
          return BOOM_ERR_WEIGHT;
        }

        auto *out = new boom_weights();
        out->store = std::move(*store);
        *weights_out = out;
        return BOOM_OK;
      },
      err_out);
}

void boom_weights_free(boom_weights *weights) { delete weights; }

boom_status boom_weights_data_f32(boom_weights *weights, const char *name,
                                  const void **data_out, uint64_t *bytes_out,
                                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!weights || !weights->store || !name || !data_out || !bytes_out)
          return fail_arg(err_out);
        std::string msg;
        if (!weights->store->host_f32(name, data_out, bytes_out, &msg)) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, msg.c_str());
          return BOOM_ERR_WEIGHT;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_weights_resident_bytes(const boom_weights *weights,
                                        uint64_t *bytes_out,
                                        boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!weights || !weights->store || !bytes_out)
          return fail_arg(err_out);
        *bytes_out = weights->store->resident_bytes();
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_weights_tensor_info(const boom_weights *weights, const char *name,
                                     const char **dtype_name_out, int64_t *rank_out,
                                     const int64_t **dims_out,
                                     uint64_t *num_bytes_out,
                                     boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!weights || !weights->store || !name)
          return fail_arg(err_out);
        const auto& store = *weights->store;
        if (!store.has(name)) {
          const std::string msg = "weight '" + std::string(name) + "' is not in '" +
                                  store.path().string() + "'";
          set_error(err_out, BOOM_ERRKIND_WEIGHT, msg.c_str());
          return BOOM_ERR_WEIGHT;
        }
        const auto info = store.entry_info(name);
        if (!info)
          return fail_arg(err_out);
        if (dtype_name_out)
          *dtype_name_out = info->type_name->c_str();
        if (rank_out)
          *rank_out = static_cast<int64_t>(info->shape->size());
        if (dims_out)
          *dims_out = info->shape->data();
        if (num_bytes_out)
          *num_bytes_out = info->num_bytes;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_executable_bind_weights(boom_executable *exe,
                                         boom_weights *weights,
                                         boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !weights || !weights->store)
          return fail_arg(err_out);
        if (!exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "a CPU executable (boom_compile) has no device weights");
          return BOOM_ERR_UNSUPPORTED;
        }

        const auto &info = exe->device->weights();
        const char *f32_env = std::getenv("SONICBOOM_INFERENCE_WEIGHT_F32");
        const bool keep_f32 =
            f32_env && *f32_env && !(f32_env[0] == '0' && f32_env[1] == '\0');
        for (std::size_t i = 0; i < info.size(); ++i) {
          std::string msg;
          // The document's `(data :bound ...)` name is the store key; the
          // graph's own value name is only for diagnostics.
          sx::DType storage_dtype = info[i].dtype;
          if (!keep_f32 && storage_dtype == sx::DType::Float32 &&
              exe->device->weight_supports_storage_bf16(i)) {
            const auto stored = weights->store->dtype_of(info[i].bound_name);
            if (stored && *stored == sx::DType::BFloat16)
              storage_dtype = sx::DType::BFloat16;
          }
          const std::uint64_t buffer = weights->store->device_buffer(
              info[i].bound_name, storage_dtype, info[i].shape, &msg);
          if (buffer == 0 ||
              !exe->device->bind_weight(i, buffer, storage_dtype, &msg)) {
            set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
            return BOOM_ERR_BINDING;
          }
        }
        // Hold the store: the bound buffers are its memory.
        exe->weights_store = weights->store;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_executable_set_capture(boom_executable *exe, int on,
                                        boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe)
          return fail_arg(err_out);
        if (!exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "a CPU executable (boom_compile) has no node launches to "
                    "capture");
          return BOOM_ERR_UNSUPPORTED;
        }
        exe->device->set_capture(on != 0);
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_executable_pin_input(boom_executable *exe, size_t index,
                                      boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe)
          return fail_arg(err_out);
        if (!exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "a CPU executable (boom_compile) has no device buffers to "
                    "pin");
          return BOOM_ERR_UNSUPPORTED;
        }
        std::string msg;
        if (!exe->device->pin_input(index, &msg)) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, msg.c_str());
          return BOOM_ERR_INTERNAL;
        }
        return BOOM_OK;
      },
      err_out);
}

namespace {
// SONICBOOM_TRAIN_WEIGHT_F32=1 keeps every frozen base weight in float32 on
// the device even when the store holds it bf16. The bf16 storage path widens
// it to exactly the float32 values, so it is the identity test's ablation
// switch: the same run must produce byte-identical tokens with it set. Read
// per call so a test can drive both forms from one process.
bool train_weight_f32() {
  const char *e = std::getenv("SONICBOOM_TRAIN_WEIGHT_F32");
  return e && *e && !(e[0] == '0' && e[1] == '\0');
}
} // namespace

boom_status boom_executable_bind_input_weight(boom_executable *exe, size_t index,
                                              boom_weights *weights,
                                              const char *name,
                                              boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !weights || !weights->store || !name)
          return fail_arg(err_out);
        if (!exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "a CPU executable (boom_compile) has no device inputs to "
                    "bind");
          return BOOM_ERR_UNSUPPORTED;
        }
        const auto &ins = exe->device->inputs();
        if (index >= ins.size()) {
          const std::string msg =
              "input index " + std::to_string(index) + " is out of range (" +
              std::to_string(ins.size()) + " input(s))";
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        if (exe->device->input_is_resident(index)) {
          const std::string msg =
              "input " + std::to_string(index) + " ('" +
              exe->device->inputs()[index].name +
              "') is resident (the graph writes its next value); a weight "
              "is a frozen operand";
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        std::string msg;
        // A frozen weight the graph reads only as a contraction operand or an
        // embedding table stays in the store's bf16 form when it was stored
        // bf16: the kernels widen it on read, which is exact, so the step's
        // numerics are unchanged at half the weight memory. Every other input
        // takes the float32 form the graph was traced in.
        sx::DType storage_dtype = ins[index].dtype;
        const auto stored = weights->store->dtype_of(name);
        if (!train_weight_f32() &&
            exe->device->input_supports_storage_bf16(index) && stored &&
            *stored == sx::DType::BFloat16)
          storage_dtype = sx::DType::BFloat16;
        const std::uint64_t buffer = weights->store->device_buffer(
            name, storage_dtype, ins[index].shape, &msg);
        if (buffer == 0 || !exe->device->bind_input(index, buffer,
                                                    storage_dtype, &msg)) {
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        // Hold the store: the bound buffer is its memory.
        exe->weights_store = weights->store;
        return BOOM_OK;
      },
      err_out);
}

// --- Training state store ----------------------------------------------------

boom_status boom_state_store_create(boom_state_store **store_out,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!store_out) return fail_arg(err_out);
        auto *handle = new boom_state_store();
        handle->store = std::make_shared<sonicboom::device::StateStore>();
        *store_out = handle;
        return BOOM_OK;
      },
      err_out);
}

void boom_state_store_free(boom_state_store *store) { delete store; }

boom_status boom_state_store_add(boom_state_store *store, const char *name,
                                 const int64_t *shape, size_t rank,
                                 boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!store || !store->store || !name) return fail_arg(err_out);
        if (rank != 0 && !shape) return fail_arg(err_out);
        std::vector<std::int64_t> dims;
        if (rank != 0) dims.assign(shape, shape + rank);
        std::string msg;
        if (!store->store->add(name, dims, &msg)) {
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_state_store_write(boom_state_store *store, const char *name,
                                   const void *data, size_t bytes,
                                   boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!store || !store->store || !name || (bytes != 0 && !data))
          return fail_arg(err_out);
        std::string msg;
        if (!store->store->upload(name, data, bytes, &msg)) {
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_state_store_read(boom_state_store *store, const char *name,
                                  void *data, size_t bytes, size_t *bytes_out,
                                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!store || !store->store || !name || !data || !bytes_out)
          return fail_arg(err_out);
        const std::uint64_t need = store->store->bytes_of(name);
        if (need == 0) {
          const std::string msg = "state entry '" + std::string(name) +
                                  "' does not exist";
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        if (bytes < need) {
          const std::string msg =
              "state entry '" + std::string(name) + "' is " +
              std::to_string(need) + " bytes, the buffer has " +
              std::to_string(bytes);
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        std::string msg;
        if (!store->store->download(name, data, need, &msg)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
          return BOOM_ERR_RUNTIME;
        }
        *bytes_out = static_cast<size_t>(need);
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_state_store_device_bytes(const boom_state_store *store,
                                          uint64_t *bytes_out,
                                          boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!store || !store->store || !bytes_out) return fail_arg(err_out);
        *bytes_out = store->store->resident_bytes();
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_state_store_pack(boom_state_store *store, const char *prefix,
                                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!store || !store->store || !prefix || !*prefix)
          return fail_arg(err_out);
        std::string msg;
        if (!store->store->pack(prefix, &msg)) {
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_state_store_adamw_packed(boom_state_store *store,
                                          const char *params,
                                          const char *grads, const char *m1s,
                                          const char *m2s, int32_t step,
                                          float lr, float beta1, float beta2,
                                          float eps, float weight_decay,
                                          float inv, float max_norm,
                                          float *grad_norm_out,
                                          boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!store || !store->store || !params || !grads || !m1s || !m2s)
          return fail_arg(err_out);
        std::string msg;
        if (!store->store->adamw_packed(params, grads, m1s, m2s, step, lr,
                                        beta1, beta2, eps, weight_decay, inv,
                                        max_norm, grad_norm_out, &msg)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, msg.c_str());
          return BOOM_ERR_RUNTIME;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_executable_bind_input_state(boom_executable *exe, size_t index,
                                             boom_state_store *store,
                                             const char *name,
                                             boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !store || !store->store || !name) return fail_arg(err_out);
        if (!exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "a CPU executable (boom_compile) has no device inputs to "
                    "bind");
          return BOOM_ERR_UNSUPPORTED;
        }
        const auto &ins = exe->device->inputs();
        if (index >= ins.size()) {
          const std::string msg =
              "input index " + std::to_string(index) + " is out of range (" +
              std::to_string(ins.size()) + " input(s))";
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        std::string msg;
        const std::uint64_t buffer = store->store->device_buffer(
            name, ins[index].dtype, ins[index].shape, &msg);
        if (buffer == 0 || !exe->device->bind_input(index, buffer, &msg)) {
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        // Hold the store: the bound buffer is its memory.
        exe->state_store = store->store;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_executable_bind_output_state(boom_executable *exe,
                                              size_t index,
                                              boom_state_store *store,
                                              const char *name,
                                              boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !store || !store->store || !name) return fail_arg(err_out);
        if (!exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "a CPU executable (boom_compile) has no device outputs to "
                    "bind");
          return BOOM_ERR_UNSUPPORTED;
        }
        const auto &outs = exe->device->outputs();
        if (index >= outs.size()) {
          const std::string msg =
              "output index " + std::to_string(index) + " is out of range (" +
              std::to_string(outs.size()) + " output(s))";
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        std::string msg;
        const std::uint64_t buffer = store->store->device_buffer(
            name, outs[index].dtype, outs[index].shape, &msg);
        if (buffer == 0 ||
            !exe->device->bind_output_state(index, buffer, &msg)) {
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        // Hold the store: the bound buffer is its memory.
        exe->state_store = store->store;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_executable_memory_stats(const boom_executable *exe,
                                         boom_memory_stats *stats_out,
                                         boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !stats_out)
          return fail_arg(err_out);
        boom_memory_stats stats{};
        if (exe->is_device()) {
          const auto m = exe->device->memory_stats();
          stats.activation_bytes = m.activation_bytes;
          stats.weight_bytes = m.weight_bytes;
          stats.scratch_bytes = m.scratch_bytes;
          stats.total_bytes = m.total_bytes;
        }
        *stats_out = stats;
        return BOOM_OK;
      },
      err_out);
}

// --- I/O introspection (bind) -----------------------------------------------

namespace {

void fill_tensor_info(const sx::TensorType &t, boom_dtype *dtype_out,
                      int64_t *rank_out, const int64_t **dims_out,
                      uint64_t *num_bytes_out) {
  if (dtype_out)
    *dtype_out = map_dtype(t.dtype);
  if (rank_out)
    *rank_out = static_cast<int64_t>(t.shape.dims.size());
  if (dims_out)
    *dims_out = t.shape.dims.data();
  if (num_bytes_out)
    *num_bytes_out = tensor_num_bytes(t);
}

using DeviceInfo = sonicboom::device::DeviceTensorInfo;

void fill_device_info(const DeviceInfo &t, boom_dtype *dtype_out,
                      int64_t *rank_out, const int64_t **dims_out,
                      uint64_t *num_bytes_out) {
  if (dtype_out)
    *dtype_out = map_dtype(t.dtype);
  if (rank_out)
    *rank_out = static_cast<int64_t>(t.shape.size());
  if (dims_out)
    *dims_out = t.shape.data();
  if (num_bytes_out)
    *num_bytes_out = t.num_bytes;
}

} // namespace

std::size_t boom_executable::input_count() const {
  return is_device() ? device->inputs().size() : exe->input_types().size();
}

std::size_t boom_executable::output_count() const {
  return is_device() ? device->outputs().size() : exe->output_types().size();
}

void boom_executable::input_info(std::size_t index, boom_dtype *dtype_out,
                               int64_t *rank_out, const int64_t **dims_out,
                               uint64_t *num_bytes_out) const {
  if (is_device())
    fill_device_info(device->inputs()[index], dtype_out, rank_out, dims_out,
                     num_bytes_out);
  else
    fill_tensor_info(exe->input_types()[index], dtype_out, rank_out, dims_out,
                     num_bytes_out);
}

void boom_executable::output_info(std::size_t index, boom_dtype *dtype_out,
                                int64_t *rank_out, const int64_t **dims_out,
                                uint64_t *num_bytes_out) const {
  if (is_device())
    fill_device_info(device->outputs()[index], dtype_out, rank_out, dims_out,
                     num_bytes_out);
  else
    fill_tensor_info(exe->output_types()[index], dtype_out, rank_out, dims_out,
                     num_bytes_out);
}

uint64_t boom_executable::input_num_bytes(std::size_t index) const {
  return is_device() ? device->inputs()[index].num_bytes
                     : tensor_num_bytes(exe->input_types()[index]);
}

uint64_t boom_executable::output_num_bytes(std::size_t index) const {
  return is_device() ? device->outputs()[index].num_bytes
                     : tensor_num_bytes(exe->output_types()[index]);
}

const char *boom_executable::input_name(std::size_t index) const {
  return is_device() ? device->inputs()[index].name.c_str() : nullptr;
}

const char *boom_executable::output_name(std::size_t index) const {
  return is_device() ? device->outputs()[index].name.c_str() : nullptr;
}

boom_status boom_input_info(const boom_executable *exe, boom_dtype *dtype_out,
                        int64_t *rank_out, const int64_t **dims_out,
                        uint64_t *num_bytes_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || exe->input_count() == 0)
          return fail_arg(nullptr);
        exe->input_info(0, dtype_out, rank_out, dims_out, num_bytes_out);
        return BOOM_OK;
      },
      nullptr);
}

boom_status boom_output_info(const boom_executable *exe, boom_dtype *dtype_out,
                         int64_t *rank_out, const int64_t **dims_out,
                         uint64_t *num_bytes_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || exe->output_count() == 0)
          return fail_arg(nullptr);
        exe->output_info(0, dtype_out, rank_out, dims_out, num_bytes_out);
        return BOOM_OK;
      },
      nullptr);
}

boom_status boom_input_count(const boom_executable *exe, size_t *count_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !count_out)
          return fail_arg(nullptr);
        *count_out = exe->input_count();
        return BOOM_OK;
      },
      nullptr);
}

boom_status boom_output_count(const boom_executable *exe, size_t *count_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !count_out)
          return fail_arg(nullptr);
        *count_out = exe->output_count();
        return BOOM_OK;
      },
      nullptr);
}

boom_status boom_input_info_at(const boom_executable *exe, size_t index,
                           boom_dtype *dtype_out, int64_t *rank_out,
                           const int64_t **dims_out, uint64_t *num_bytes_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || index >= exe->input_count())
          return fail_arg(nullptr);
        exe->input_info(index, dtype_out, rank_out, dims_out, num_bytes_out);
        return BOOM_OK;
      },
      nullptr);
}

boom_status boom_output_info_at(const boom_executable *exe, size_t index,
                            boom_dtype *dtype_out, int64_t *rank_out,
                            const int64_t **dims_out,
                            uint64_t *num_bytes_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || index >= exe->output_count())
          return fail_arg(nullptr);
        exe->output_info(index, dtype_out, rank_out, dims_out, num_bytes_out);
        return BOOM_OK;
      },
      nullptr);
}

boom_status boom_input_name_at(const boom_executable *exe, size_t index,
                           const char **name_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !name_out || index >= exe->input_count())
          return fail_arg(nullptr);
        *name_out = exe->input_name(index);
        return BOOM_OK;
      },
      nullptr);
}

boom_status boom_output_name_at(const boom_executable *exe, size_t index,
                            const char **name_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !name_out || index >= exe->output_count())
          return fail_arg(nullptr);
        *name_out = exe->output_name(index);
        return BOOM_OK;
      },
      nullptr);
}

// --- Execute / retrieve -----------------------------------------------------

boom_status boom_bind_input(boom_executable *exe, const void *data, size_t len,
                        boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !data || exe->input_count() == 0)
          return fail_arg(err_out);

        uint64_t expected = exe->input_num_bytes(0);
        if (static_cast<uint64_t>(len) != expected) {
          std::string msg = "input buffer is " + std::to_string(len) +
                            " bytes, expected " + std::to_string(expected);
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }

        exe->input.assign(static_cast<const std::byte *>(data),
                          static_cast<const std::byte *>(data) + len);
        exe->input_bound = true;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_run_multi(boom_executable *exe, const void *const *input_data,
                       const size_t *input_lens, size_t num_inputs,
                       void *const *output_data, const size_t *output_caps,
                       size_t num_outputs, size_t *output_lens,
                       boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !input_data || !input_lens || !output_data ||
            !output_caps)
          return fail_arg(err_out);

        const std::size_t in_count = exe->input_count();
        const std::size_t out_count = exe->output_count();
        if (num_inputs != in_count) {
          std::string msg =
              "graph takes " + std::to_string(in_count) +
              " inputs, boom_run_multi got " + std::to_string(num_inputs);
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        if (num_outputs != out_count) {
          std::string msg =
              "graph has " + std::to_string(out_count) +
              " outputs, boom_run_multi got " + std::to_string(num_outputs);
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }

        // Validate every buffer before running: a binding error must leave
        // the output buffers untouched.
        std::vector<sx::Bytes> ins;
        ins.reserve(num_inputs);
        for (size_t i = 0; i < num_inputs; ++i) {
          uint64_t need = exe->input_num_bytes(i);
          if (input_lens[i] != need) {
            std::string msg = "input " + std::to_string(i) + " is " +
                              std::to_string(input_lens[i]) +
                              " bytes, expected " + std::to_string(need);
            set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
            return BOOM_ERR_BINDING;
          }
          if (need == 0) {
            ins.emplace_back();
            continue;
          }
          if (!input_data[i])
            return fail_arg(err_out);
          const auto *p = static_cast<const std::byte *>(input_data[i]);
          ins.emplace_back(p, p + need);
        }
        for (size_t i = 0; i < num_outputs; ++i) {
          uint64_t need = exe->output_num_bytes(i);
          if (!output_data[i] || output_caps[i] < need) {
            std::string msg = "output " + std::to_string(i) + " has capacity " +
                              std::to_string(output_caps[i]) +
                              " bytes, expected " + std::to_string(need);
            set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
            return BOOM_ERR_BINDING;
          }
        }

        std::vector<sx::Bytes> outs;
        if (exe->is_device()) {
          std::vector<const std::byte *> ptrs(num_inputs);
          for (size_t i = 0; i < num_inputs; ++i)
            ptrs[i] = static_cast<const std::byte *>(input_data[i]);
          std::vector<std::vector<std::byte>> device_outs;
          std::string device_error;
          if (!exe->device->run(ptrs.data(), input_lens, &device_outs,
                                &device_error)) {
            set_error(err_out, BOOM_ERRKIND_RUNTIME, device_error.c_str());
            return BOOM_ERR_RUNTIME;
          }
          outs.resize(device_outs.size());
          for (size_t i = 0; i < device_outs.size(); ++i)
            outs[i] = std::move(device_outs[i]);
        } else {
          auto res = exe->exe->run(ins, outs);
          if (!res) {
            set_error(err_out, exec_errkind(res.error().kind),
                      res.error().message.c_str());
            return exec_status(res.error().kind);
          }
        }

        for (size_t i = 0; i < num_outputs; ++i) {
          std::memcpy(output_data[i], outs[i].data(), outs[i].size());
          if (output_lens)
            output_lens[i] = outs[i].size();
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_run_resident(boom_executable *exe, const void *const *input_data,
                          const size_t *input_lens, size_t num_inputs,
                          const size_t *output_indices, size_t num_outputs,
                          void *const *output_data, const size_t *output_caps,
                          size_t *output_lens, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !input_data || !input_lens || !output_data ||
            !output_caps || (num_outputs != 0 && !output_indices))
          return fail_arg(err_out);
        if (!exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "resident execution needs a device training graph");
          return BOOM_ERR_BINDING;
        }

        const std::size_t in_count = exe->input_count();
        if (num_inputs != in_count) {
          std::string msg =
              "graph takes " + std::to_string(in_count) +
              " inputs, boom_run_resident got " + std::to_string(num_inputs);
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }

        for (size_t j = 0; j < num_outputs; ++j) {
          const size_t i = output_indices[j];
          if (i >= exe->output_count()) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      ("output index " + std::to_string(i) +
                       " is out of range").c_str());
            return BOOM_ERR_BINDING;
          }
          uint64_t need = exe->output_num_bytes(i);
          if (!output_data[j] || output_caps[j] < need) {
            std::string msg = "output " + std::to_string(i) +
                              " has capacity " + std::to_string(output_caps[j]) +
                              " bytes, expected " + std::to_string(need);
            set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
            return BOOM_ERR_BINDING;
          }
        }

        std::vector<const std::byte *> ptrs(num_inputs, nullptr);
        for (size_t i = 0; i < num_inputs; ++i) {
          uint64_t need = exe->input_num_bytes(i);
          if (input_lens[i] != need) {
            std::string msg = "input " + std::to_string(i) + " is " +
                              std::to_string(input_lens[i]) +
                              " bytes, expected " + std::to_string(need);
            set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
            return BOOM_ERR_BINDING;
          }
          ptrs[i] = static_cast<const std::byte *>(input_data[i]);
        }

        std::vector<std::vector<std::byte>> outs;
        std::string device_error;
        if (!exe->device->run_resident(ptrs.data(), input_lens,
                                       output_indices, num_outputs, &outs,
                                       &device_error)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, device_error.c_str());
          return BOOM_ERR_RUNTIME;
        }
        for (size_t j = 0; j < num_outputs; ++j) {
          std::memcpy(output_data[j], outs[j].data(), outs[j].size());
          if (output_lens)
            output_lens[j] = outs[j].size();
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_input_is_resident(const boom_executable *exe, size_t index,
                               int *resident_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !resident_out) return fail_arg(err_out);
        if (!exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "residency is a property of a device training graph");
          return BOOM_ERR_BINDING;
        }
        if (index >= exe->input_count()) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "input index out of range");
          return BOOM_ERR_BINDING;
        }
        *resident_out = exe->device->input_is_resident(index) ? 1 : 0;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_execute(boom_executable *exe, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe)
          return fail_arg(err_out);
        if (!exe->input_bound) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "input not bound (call boom_bind_input)");
          return BOOM_ERR_BINDING;
        }
        size_t n_out = exe->output_count();
        if (n_out != 1) {
          std::string msg =
              "graph has " + std::to_string(n_out) +
              " outputs; boom_execute is the 1-in/1-out wrapper, use boom_run_multi";
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          exe->has_output = false;
          return BOOM_ERR_BINDING;
        }

        exe->output.resize(exe->output_num_bytes(0));
        const void *in_ptr = exe->input.data();
        size_t in_len = exe->input.size();
        void *out_ptr = exe->output.data();
        size_t out_cap = exe->output.size();
        size_t written = 0;
        boom_status s = boom_run_multi(exe, &in_ptr, &in_len, 1, &out_ptr,
                                   &out_cap, 1, &written, err_out);
        exe->has_output = (s == BOOM_OK);
        return s;
      },
      err_out);
}

boom_status boom_retrieve_output(boom_executable *exe, void *out, size_t cap,
                             size_t *written_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !out)
          return fail_arg(err_out);
        if (!exe->has_output) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "no output available (call boom_execute first)");
          return BOOM_ERR_BINDING;
        }

        if (cap < exe->output.size()) {
          std::string msg = "output buffer is " + std::to_string(cap) +
                            " bytes, expected " +
                            std::to_string(exe->output.size());
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }

        std::memcpy(out, exe->output.data(), exe->output.size());
        if (written_out)
          *written_out = exe->output.size();
        return BOOM_OK;
      },
      err_out);
}

// --- Parameters and read-only storage views ---------------------------------

namespace {

// Resolve parameter INDEX or report why it cannot be described. Returns
// nullptr with *err_out set and the failure status in *status_out.
const sx::Executable::ParameterInfo *parameter_at(const boom_executable *exe,
                                                  std::size_t index,
                                                  boom_status *status_out,
                                                  boom_error **err_out) {
  if (exe->is_device()) {
    set_error(err_out, BOOM_ERRKIND_INTERNAL,
              "device training graphs have no host parameter block");
    *status_out = BOOM_ERR_UNSUPPORTED;
    return nullptr;
  }
  const sx::Executable::ParameterInfo *p =
      exe->exe ? exe->exe->parameter(index) : nullptr;
  if (!p) {
    set_error(err_out, BOOM_ERRKIND_INTERNAL,
              ("parameter index " + std::to_string(index) +
               " is out of range")
                  .c_str());
    *status_out = BOOM_ERR_INTERNAL;
    return nullptr;
  }
  return p;
}

// Fill a caller-provided descriptor. The caller sets struct_size to its own
// struct size; it must cover this library's struct. On success struct_size is
// set to sizeof(boom_tensor_desc) so a caller built against a later header knows
// which fields are meaningful.
boom_status write_desc(const sx::Executable::ParameterInfo &p,
                     boom_tensor_desc *desc, boom_error **err_out) {
  if (!desc)
    return fail_arg(err_out);
  if (desc->struct_size < sizeof(boom_tensor_desc)) {
    set_error(err_out, BOOM_ERRKIND_INTERNAL,
              "boom_tensor_desc.struct_size is smaller than boom_tensor_desc");
    return BOOM_ERR_INTERNAL;
  }
  desc->dtype = map_dtype(p.type.dtype);
  desc->rank = static_cast<int64_t>(p.type.shape.dims.size());
  desc->dims = p.type.shape.dims.empty() ? nullptr : p.type.shape.dims.data();
  desc->num_bytes = p.size_bytes;
  desc->flags = BOOM_TF_READ_ONLY;
  desc->quant = BOOM_QUANT_NONE;
  desc->quant_block = 0;
  desc->name = p.name.c_str();
  desc->struct_size = sizeof(boom_tensor_desc);
  return BOOM_OK;
}

} // namespace

uint32_t boom_api_version(void) { return BOOM_API_VERSION; }

boom_status boom_executable_parameter_count(const boom_executable *exe,
                                        size_t *count_out,
                                        boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !count_out)
          return fail_arg(err_out);
        if (exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "device training graphs have no host parameter block");
          return BOOM_ERR_UNSUPPORTED;
        }
        *count_out = exe->exe ? exe->exe->parameter_count() : 0;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_executable_parameter_name_at(const boom_executable *exe,
                                          size_t index,
                                          const char **name_out,
                                          boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !name_out)
          return fail_arg(err_out);
        *name_out = nullptr;
        boom_status status = BOOM_OK;
        const sx::Executable::ParameterInfo *p =
            parameter_at(exe, index, &status, err_out);
        if (!p)
          return status;
        *name_out = p->name.c_str();
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_executable_parameter_desc(const boom_executable *exe, size_t index,
                                       boom_tensor_desc *desc_out,
                                       boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !desc_out)
          return fail_arg(err_out);
        boom_status status = BOOM_OK;
        const sx::Executable::ParameterInfo *p =
            parameter_at(exe, index, &status, err_out);
        if (!p)
          return status;
        return write_desc(*p, desc_out, err_out);
      },
      err_out);
}

boom_status boom_executable_parameter_view(const boom_executable *exe, size_t index,
                                       boom_storage **view_out,
                                       boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !view_out)
          return fail_arg(err_out);
        *view_out = nullptr;
        boom_status status = BOOM_OK;
        const sx::Executable::ParameterInfo *p =
            parameter_at(exe, index, &status, err_out);
        if (!p)
          return status;
        auto *view = new (std::nothrow) boom_storage();
        if (!view) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "out of memory");
          return BOOM_ERR_INTERNAL;
        }
        view->owner = exe->exe;  // pins the implementation past the handle
        view->index = index;
        *view_out = view;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_storage_data(const boom_storage *view, const void **data_out,
                          uint64_t *bytes_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!view)
          return fail_arg(err_out);
        const sx::Executable::ParameterInfo *p =
            view->owner ? view->owner->parameter(view->index) : nullptr;
        if (!p) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "storage view is stale");
          return BOOM_ERR_INTERNAL;
        }
        if (data_out)
          *data_out = p->data;
        if (bytes_out)
          *bytes_out = p->size_bytes;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_storage_desc(const boom_storage *view, boom_tensor_desc *desc_out,
                          boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!view || !desc_out)
          return fail_arg(err_out);
        const sx::Executable::ParameterInfo *p =
            view->owner ? view->owner->parameter(view->index) : nullptr;
        if (!p) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "storage view is stale");
          return BOOM_ERR_INTERNAL;
        }
        return write_desc(*p, desc_out, err_out);
      },
      err_out);
}

void boom_storage_release(boom_storage *view) { delete view; }

boom_status boom_bind_parameter(boom_executable *exe, const char *name,
                            const void *data, size_t len, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !name || !data)
          return fail_arg(err_out);
        if (exe->is_device()) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "device training graphs have no host parameter block");
          return BOOM_ERR_UNSUPPORTED;
        }
        if (!exe->exe) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "executable is not compiled");
          return BOOM_ERR_INTERNAL;
        }
        auto result = exe->exe->bind_parameter(
            name, static_cast<const std::byte *>(data), len);
        if (!result) {
          set_error(err_out, exec_errkind(result.error().kind),
                    result.error().message.c_str());
          return exec_status(result.error().kind);
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_bindings_complete(const boom_executable *exe, int *complete_out,
                               boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!exe || !complete_out)
          return fail_arg(err_out);
        *complete_out =
            (!exe->exe || exe->exe->bindings_complete()) ? 1 : 0;
        return BOOM_OK;
      },
      err_out);
}

// --- Release ----------------------------------------------------------------

void boom_document_free(boom_document *doc) { delete doc; }

void boom_executable_free(boom_executable *exe) { delete exe; }

// --- Training (minimal autograd) ---------------------------------------------

namespace {

// All training tensors are float32: byte size is numel * 4.
size_t f32_bytes(int64_t numel) {
  return static_cast<size_t>(numel) * 4;
}

// Allocate a fresh tensor handle for `t` (or fail under memory pressure).
boom_status make_tensor(nt::Tensor t, boom_tensor **out, boom_error **err_out) {
  auto *h = new (std::nothrow) boom_tensor();
  if (!h) {
    set_error(err_out, BOOM_ERRKIND_INTERNAL, "out of memory");
    return BOOM_ERR_INTERNAL;
  }
  h->t = std::move(t);
  *out = h;
  return BOOM_OK;
}

} // namespace

boom_status boom_tensor_from_f32(const int64_t *dims, int64_t rank, const void *data,
                             size_t len, boom_tensor **out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (rank < 0 || !out)
          return fail_arg(err_out);
        *out = nullptr;

        std::vector<int64_t> shape;
        int64_t numel = 1;
        for (int64_t i = 0; i < rank; ++i) {
          if (dims[i] < 0)
            return fail_arg(err_out);
          shape.push_back(dims[i]);
          numel *= dims[i];
        }
        if (len != f32_bytes(numel)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "tensor byte count does not match shape");
          return BOOM_ERR_BINDING;
        }

        nt::Tensor t = nt::empty(shape, nt::ScalarType::Float);
        if (numel > 0 && data)
          std::memcpy(t.data_ptr(), data, len);
        return make_tensor(std::move(t), out, err_out);
      },
      err_out);
}

boom_status boom_tensor_bytes(const boom_tensor *t, void *out, size_t cap,
                          size_t *written_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!t || !out)
          return fail_arg(err_out);
        size_t n = f32_bytes(t->t.numel());
        if (cap < n) {
          set_error(err_out, BOOM_ERRKIND_BINDING, "output buffer too small");
          return BOOM_ERR_BINDING;
        }
        if (n > 0)
          std::memcpy(out, t->t.data_ptr(), n);
        if (written_out)
          *written_out = n;
        return BOOM_OK;
      },
      err_out);
}

void boom_tensor_free(boom_tensor *t) { delete t; }

// --- Training: parameter + fused AdamW --------------------------------------

namespace {

// Element count of a row-major shape, rejecting a negative dimension, a zero
// extent (a parameter with no elements has no update) and uint64 overflow.
bool param_numel(const int64_t *dims, int64_t rank, uint64_t &numel) {
  if (!dims || rank <= 0)
    return false;
  numel = 1;
  for (int64_t i = 0; i < rank; ++i) {
    if (dims[i] <= 0)
      return false;
    if (numel > UINT64_MAX / static_cast<uint64_t>(dims[i]))
      return false;
    numel *= static_cast<uint64_t>(dims[i]);
  }
  return true;
}

} // namespace

boom_status boom_param_create(const int64_t *dims, int64_t rank, const void *init,
                          size_t len, boom_param **out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!out || !init)
          return fail_arg(err_out);
        *out = nullptr;

        uint64_t numel = 0;
        if (!param_numel(dims, rank, numel))
          return fail_arg(err_out);
        if (numel > UINT64_MAX / sizeof(float) ||
            len != static_cast<size_t>(numel * sizeof(float))) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "parameter byte count does not match shape");
          return BOOM_ERR_BINDING;
        }

        std::vector<float> values(static_cast<size_t>(numel));
        std::memcpy(values.data(), init, len);
        auto p = sonicboom::training::Param::create(values);
        if (!p) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, p.error().c_str());
          return BOOM_ERR_INTERNAL;
        }
        *out = new boom_param{std::move(*p)};
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_param_numel(const boom_param *p, size_t *numel_out) {
  return guard(
      [&]() -> boom_status {
        if (!p || !numel_out)
          return fail_arg(nullptr);
        *numel_out = p->p->size();
        return BOOM_OK;
      },
      nullptr);
}

int boom_param_on_device(const boom_param *p) {
  return p && p->p->on_device() ? 1 : 0;
}

uint64_t boom_param_step_count(const boom_param *p) {
  return p ? p->p->step_count() : 0;
}

boom_status boom_param_zero_grad(boom_param *p, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!p)
          return fail_arg(err_out);
        p->p->zero_grad();
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_param_set_grad(boom_param *p, const void *grad, size_t len,
                            boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!p || !grad)
          return fail_arg(err_out);
        const size_t want = p->p->size() * sizeof(float);
        if (len != want) {
          std::string msg = "gradient buffer is " + std::to_string(len) +
                            " bytes, expected " + std::to_string(want);
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        std::vector<float> values(p->p->size());
        std::memcpy(values.data(), grad, len);
        if (!p->p->set_grad(values)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, "gradient upload failed");
          return BOOM_ERR_RUNTIME;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_param_step(boom_param *p, float lr, float beta1, float beta2,
                        float eps, float weight_decay, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!p)
          return fail_arg(err_out);
        sonicboom::training::AdamWConfig cfg;
        cfg.lr = lr;
        cfg.beta1 = beta1;
        cfg.beta2 = beta2;
        cfg.eps = eps;
        cfg.weight_decay = weight_decay;
        if (!p->p->step(cfg)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, "AdamW update failed");
          return BOOM_ERR_RUNTIME;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_param_step_lr(boom_param *p, const boom_tensor *lr, float beta1,
                           float beta2, float eps, float weight_decay,
                           boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!p || !lr)
          return fail_arg(err_out);
        if (lr->t.numel() != 1 || lr->t.dtype() != nt::ScalarType::Float) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "the learning rate must be a one-element float32 tensor");
          return BOOM_ERR_BINDING;
        }
        sonicboom::training::AdamWConfig cfg;
        cfg.lr = *static_cast<const float*>(lr->t.data_ptr());
        cfg.beta1 = beta1;
        cfg.beta2 = beta2;
        cfg.eps = eps;
        cfg.weight_decay = weight_decay;
        if (!p->p->step(cfg)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, "AdamW update failed");
          return BOOM_ERR_RUNTIME;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_param_read(const boom_param *p, void *out, size_t cap,
                        size_t *written_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!p || !out)
          return fail_arg(err_out);
        const size_t n = p->p->size() * sizeof(float);
        if (cap < n) {
          std::string msg = "output buffer is " + std::to_string(cap) +
                            " bytes, expected " + std::to_string(n);
          set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
          return BOOM_ERR_BINDING;
        }
        std::vector<float> values(p->p->size());
        if (!p->p->read_param(values)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, "parameter read failed");
          return BOOM_ERR_RUNTIME;
        }
        std::memcpy(out, values.data(), n);
        if (written_out)
          *written_out = n;
        return BOOM_OK;
      },
      err_out);
}

void boom_param_free(boom_param *p) { delete p; }

boom_status boom_tape_new(boom_tape **out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!out)
          return fail_arg(err_out);
        *out = nullptr;
        auto *t = new (std::nothrow) boom_tape();
        if (!t) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "out of memory");
          return BOOM_ERR_INTERNAL;
        }
        *out = t;
        return BOOM_OK;
      },
      err_out);
}

void boom_tape_free(boom_tape *tape) { delete tape; }

void boom_tape_zero_grad(boom_tape *tape) {
  if (tape)
    tape->tape.zero_grad();
}

boom_status boom_linear(const boom_tensor *x, const boom_tensor *w, const boom_tensor *b,
                    boom_tape *tape, boom_tensor **out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!x || !w || !b || !tape || !out)
          return fail_arg(err_out);
        *out = nullptr;
        nt::Tensor y = sonicboom::linear(x->t, w->t, b->t, tape->tape);
        return make_tensor(std::move(y), out, err_out);
      },
      err_out);
}

boom_status boom_relu(const boom_tensor *x, boom_tape *tape, boom_tensor **out,
                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!x || !tape || !out)
          return fail_arg(err_out);
        *out = nullptr;
        nt::Tensor y = sonicboom::relu(x->t, tape->tape);
        return make_tensor(std::move(y), out, err_out);
      },
      err_out);
}

boom_status boom_mse_loss(const boom_tensor *pred, const boom_tensor *target,
                      boom_tape *tape, boom_tensor **out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!pred || !target || !tape || !out)
          return fail_arg(err_out);
        *out = nullptr;
        nt::Tensor y = sonicboom::mse_loss(pred->t, target->t, tape->tape);
        return make_tensor(std::move(y), out, err_out);
      },
      err_out);
}

boom_status boom_backward(const boom_tensor *loss, boom_tape *tape, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!loss || !tape)
          return fail_arg(err_out);
        sonicboom::backward(loss->t, tape->tape);
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_sgd_step(boom_tape *tape, boom_tensor *param, double lr,
                      boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!tape || !param)
          return fail_arg(err_out);
        nt::Tensor g = tape->tape.grad(param->t);
        if (!g.defined()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "no gradient accumulated for parameter");
          return BOOM_ERR_RUNTIME;
        }
        sonicboom::sgd_step(param->t, g, lr);
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_grad(const boom_tape *tape, const boom_tensor *param, boom_tensor **out,
                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!tape || !param || !out)
          return fail_arg(err_out);
        *out = nullptr;
        nt::Tensor g = tape->tape.grad(param->t);
        if (!g.defined()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "no gradient accumulated for parameter");
          return BOOM_ERR_RUNTIME;
        }
        return make_tensor(std::move(g), out, err_out);
      },
      err_out);
}

boom_status boom_clip_grad_norm(boom_tensor *const *grads, int count, float max_norm,
                            float *norm_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (count < 0 || (count > 0 && !grads)) return fail_arg(err_out);
        if (!std::isfinite(max_norm) || max_norm < 0.0f)
          return fail_arg(err_out);
        if (norm_out) *norm_out = 0.0f;
        // The host reference reads and writes each gradient's storage in
        // place, which is exactly the tape's gradient buffer: the next
        // optimizer step sees the clipped values.
        std::vector<float *> ptrs;
        std::vector<std::size_t> sizes;
        ptrs.reserve(static_cast<std::size_t>(count));
        sizes.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
          const boom_tensor *t = grads[i];
          if (!t || !t->t.defined()) return fail_arg(err_out);
          if (t->t.dtype() != nt::ScalarType::Float) {
            const std::string msg =
                "gradient " + std::to_string(i) + " is not float32";
            set_error(err_out, BOOM_ERRKIND_INTERNAL, msg.c_str());
            return BOOM_ERR_INTERNAL;
          }
          if (t->t.device().type != nt::DeviceType::CPU) {
            const std::string msg =
                "gradient " + std::to_string(i) +
                " is not on the CPU; use the device training graph "
                "for GPU gradients";
            set_error(err_out, BOOM_ERRKIND_INTERNAL, msg.c_str());
            return BOOM_ERR_INTERNAL;
          }
          ptrs.push_back(static_cast<float *>(t->t.data_ptr()));
          sizes.push_back(static_cast<std::size_t>(t->t.numel()));
        }
        const double norm = sonicboom::training::clip_grad_norm_inplace(
            std::span<float *const>(ptrs.data(), ptrs.size()),
            std::span<const std::size_t>(sizes.data(), sizes.size()),
            static_cast<double>(max_norm));
        if (norm_out) *norm_out = static_cast<float>(norm);
        return BOOM_OK;
      },
      err_out);
}

// --- Export -----------------------------------------------------------------

boom_status boom_export_model(const char *sx_text, size_t sx_len,
                          const char *const *names, const boom_tensor *const *params,
                          size_t count, const char *dir, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!sx_text || !dir)
          return fail_arg(err_out);
        if (count > 0 && (!names || !params))
          return fail_arg(err_out);

        auto res = sx::parse_document(std::string_view(sx_text, sx_len));
        if (!res) {
          set_error(err_out, parse_errkind(res.error().category),
                    res.error().message.c_str());
          return BOOM_ERR_PARSE;
        }

        // Marshal the trained float32 tensors into the name → bytes map the
        // exporter consumes. Byte counts are validated against each parameter's
        // declared shape inside export_model (BOOM_ERR_INTERNAL on mismatch).
        std::unordered_map<std::string, sx::Bytes> map;
        map.reserve(count);
        for (size_t i = 0; i < count; ++i) {
          if (!names[i] || !params[i])
            return fail_arg(err_out);
          const nt::Tensor &t = params[i]->t;
          size_t n = f32_bytes(t.numel());
          sx::Bytes bytes(n);
          if (n > 0)
            std::memcpy(bytes.data(), t.data_ptr(), n);
          map.emplace(std::string(names[i]), std::move(bytes));
        }

        auto r = sonicboom::export_model(*res, map, dir);
        if (!r) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    ("export: " + r.error().message).c_str());
          return BOOM_ERR_INTERNAL;
        }
        return BOOM_OK;
      },
      err_out);
}

// --- Checkpoints -------------------------------------------------------------

namespace {

// The canonical checkpoint magic. Bump the version character, never reuse it,
// when the entry layout changes.
constexpr char kCheckpointMagic[8] = {'S', 'B', 'C', 'K', 'P', 'T', '1', '\n'};
constexpr uint32_t kCheckpointMaxRank = 16;
constexpr uint32_t kCheckpointMaxName = 4096;

void write_le(std::ofstream &out, uint64_t v, int bytes) {
  char buf[8];
  for (int i = 0; i < bytes; ++i)
    buf[i] = static_cast<char>((v >> (8 * i)) & 0xff);
  out.write(buf, bytes);
}

// Bounds-checked little-endian cursor over the whole checkpoint buffer.
class CheckpointReader {
 public:
  CheckpointReader(const std::uint8_t *data, std::size_t size)
      : data_(data), size_(size) {}

  bool take(void *dst, std::size_t n) {
    if (n > size_ - pos_)
      return false;
    if (n > 0)
      std::memcpy(dst, data_ + pos_, n);
    pos_ += n;
    return true;
  }

  bool u8(std::uint8_t &v) { return take(&v, 1); }

  bool u32(std::uint32_t &v) {
    std::uint8_t b[4];
    if (!take(b, 4))
      return false;
    v = static_cast<std::uint32_t>(b[0]) |
        (static_cast<std::uint32_t>(b[1]) << 8) |
        (static_cast<std::uint32_t>(b[2]) << 16) |
        (static_cast<std::uint32_t>(b[3]) << 24);
    return true;
  }

  bool u64(std::uint64_t &v) {
    std::uint8_t b[8];
    if (!take(b, 8))
      return false;
    v = 0;
    for (int i = 7; i >= 0; --i)
      v = (v << 8) | b[i];
    return true;
  }

  bool i64(std::int64_t &v) {
    std::uint64_t u = 0;
    if (!u64(u))
      return false;
    v = static_cast<std::int64_t>(u);
    return true;
  }

  bool skip(std::size_t n) {
    if (n > size_ - pos_)
      return false;
    pos_ += n;
    return true;
  }

  std::size_t remaining() const { return size_ - pos_; }
  const std::uint8_t *here() const { return data_ + pos_; }

 private:
  const std::uint8_t *data_;
  std::size_t size_;
  std::size_t pos_ = 0;
};

// Row-major element count; rejects a negative dimension and uint64 overflow.
bool checkpoint_numel(const std::vector<int64_t> &dims, uint64_t &numel) {
  numel = 1;
  for (int64_t d : dims) {
    if (d < 0)
      return false;
    const uint64_t du = static_cast<uint64_t>(d);
    if (du != 0 && numel > UINT64_MAX / du)
      return false;
    numel *= du;
  }
  return true;
}

bool read_whole_file(const char *path, std::vector<std::uint8_t> &bytes,
                     std::string &why) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    why = "cannot open checkpoint file";
    return false;
  }
  in.seekg(0, std::ios::end);
  std::streamoff size = in.tellg();
  if (size < 0) {
    why = "cannot size checkpoint file";
    return false;
  }
  in.seekg(0, std::ios::beg);
  bytes.resize(static_cast<std::size_t>(size));
  if (!bytes.empty())
    in.read(reinterpret_cast<char *>(bytes.data()), size);
  if (!in) {
    why = "cannot read checkpoint file";
    return false;
  }
  return true;
}

} // namespace

boom_status boom_save_params(const char *path, const char *const *names,
                         const boom_tensor *const *params, size_t count,
                         boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!path)
          return fail_arg(err_out);
        if (count > 0 && (!names || !params))
          return fail_arg(err_out);

        // Validate everything before touching the file: a rejected save must
        // not truncate an existing checkpoint.
        std::unordered_set<std::string> seen;
        seen.reserve(count);
        for (size_t i = 0; i < count; ++i) {
          if (!names[i] || !params[i])
            return fail_arg(err_out);
          std::string name(names[i]);
          if (name.empty() || name.size() > kCheckpointMaxName) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "checkpoint entry name is empty or too long");
            return BOOM_ERR_BINDING;
          }
          if (!seen.insert(name).second) {
            const std::string msg = "duplicate checkpoint entry '" + name + "'";
            set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
            return BOOM_ERR_BINDING;
          }
          const nt::Tensor &t = params[i]->t;
          if (t.dtype() != nt::ScalarType::Float) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "checkpoints only store float32 tensors");
            return BOOM_ERR_BINDING;
          }
          if (t.dim() < 0 ||
              static_cast<uint64_t>(t.dim()) > kCheckpointMaxRank) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "checkpoint tensor rank is out of range");
            return BOOM_ERR_BINDING;
          }
        }

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, "cannot create checkpoint file");
          return BOOM_ERR_WEIGHT;
        }
        out.write(kCheckpointMagic, sizeof(kCheckpointMagic));
        write_le(out, static_cast<uint64_t>(count), 8);
        for (size_t i = 0; i < count; ++i) {
          const std::string name(names[i]);
          const nt::Tensor &t = params[i]->t;
          write_le(out, static_cast<uint64_t>(name.size()), 4);
          out.write(name.data(), static_cast<std::streamsize>(name.size()));
          write_le(out, static_cast<uint64_t>(BOOM_DTYPE_FLOAT32), 1);
          write_le(out, static_cast<uint64_t>(t.dim()), 4);
          for (int64_t d = 0; d < t.dim(); ++d)
            write_le(out, static_cast<uint64_t>(t.size(d)), 8);
          const size_t n = f32_bytes(t.numel());
          write_le(out, static_cast<uint64_t>(n), 8);
          if (n > 0)
            out.write(static_cast<const char *>(t.data_ptr()),
                      static_cast<std::streamsize>(n));
        }
        out.flush();
        if (!out) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, "cannot write checkpoint file");
          return BOOM_ERR_WEIGHT;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_load_params(const char *path, const char *const *names,
                         boom_tensor *const *params, size_t count,
                         boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!path)
          return fail_arg(err_out);
        if (count > 0 && (!names || !params))
          return fail_arg(err_out);

        std::unordered_map<std::string, size_t> target;
        target.reserve(count);
        for (size_t i = 0; i < count; ++i) {
          if (!names[i] || !params[i])
            return fail_arg(err_out);
          std::string name(names[i]);
          if (!target.emplace(std::move(name), i).second) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "duplicate requested checkpoint entry");
            return BOOM_ERR_BINDING;
          }
        }

        std::vector<std::uint8_t> bytes;
        std::string why;
        if (!read_whole_file(path, bytes, why)) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, why.c_str());
          return BOOM_ERR_WEIGHT;
        }
        CheckpointReader rd(bytes.data(), bytes.size());

        char magic[sizeof(kCheckpointMagic)];
        if (!rd.take(magic, sizeof(magic)) ||
            std::memcmp(magic, kCheckpointMagic, sizeof(magic)) != 0) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT,
                    "not a SonicBoom checkpoint file");
          return BOOM_ERR_WEIGHT;
        }
        uint64_t entries = 0;
        if (!rd.u64(entries)) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, "truncated checkpoint header");
          return BOOM_ERR_WEIGHT;
        }
        // Every entry has a header larger than 16 bytes, so a count that
        // cannot possibly fit in the remaining bytes is corruption.
        if (entries > rd.remaining() / 16) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, "truncated checkpoint");
          return BOOM_ERR_WEIGHT;
        }

        std::vector<char> matched(count, 0);
        std::vector<std::vector<std::uint8_t>> staged(count);
        std::unordered_set<std::string> seen;

        for (uint64_t e = 0; e < entries; ++e) {
          uint32_t name_len = 0;
          if (!rd.u32(name_len) || name_len == 0 ||
              name_len > kCheckpointMaxName || name_len > rd.remaining()) {
            set_error(err_out, BOOM_ERRKIND_WEIGHT, "malformed checkpoint entry");
            return BOOM_ERR_WEIGHT;
          }
          std::string name(reinterpret_cast<const char *>(rd.here()), name_len);
          rd.skip(name_len);

          uint8_t dtype = 0;
          uint32_t rank = 0;
          if (!rd.u8(dtype) || !rd.u32(rank) || rank > kCheckpointMaxRank) {
            set_error(err_out, BOOM_ERRKIND_WEIGHT, "malformed checkpoint entry");
            return BOOM_ERR_WEIGHT;
          }
          std::vector<int64_t> dims(rank);
          for (uint32_t d = 0; d < rank; ++d) {
            if (!rd.i64(dims[d])) {
              set_error(err_out, BOOM_ERRKIND_WEIGHT,
                        "truncated checkpoint entry");
              return BOOM_ERR_WEIGHT;
            }
          }
          uint64_t n = 0;
          uint64_t numel = 0;
          if (!rd.u64(n) || !checkpoint_numel(dims, numel) ||
              numel > UINT64_MAX / sizeof(float)) {
            set_error(err_out, BOOM_ERRKIND_WEIGHT, "malformed checkpoint entry");
            return BOOM_ERR_WEIGHT;
          }
          if (dtype != BOOM_DTYPE_FLOAT32 ||
              n != numel * static_cast<uint64_t>(sizeof(float))) {
            set_error(err_out, BOOM_ERRKIND_WEIGHT,
                      "checkpoint entry dtype or byte count is invalid");
            return BOOM_ERR_WEIGHT;
          }
          if (!seen.insert(name).second) {
            set_error(err_out, BOOM_ERRKIND_WEIGHT,
                      "checkpoint contains a duplicate entry name");
            return BOOM_ERR_WEIGHT;
          }

          auto it = target.find(name);
          if (it != target.end()) {
            const size_t idx = it->second;
            const nt::Tensor &t = params[idx]->t;
            if (t.dtype() != nt::ScalarType::Float ||
                t.sizes() != dims) {
              const std::string msg =
                  "checkpoint entry '" + name +
                  "' does not match the target tensor's dtype/shape";
              set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
              return BOOM_ERR_BINDING;
            }
            staged[idx].assign(rd.here(), rd.here() + n);
            matched[idx] = 1;
          }
          if (!rd.skip(static_cast<std::size_t>(n))) {
            set_error(err_out, BOOM_ERRKIND_WEIGHT, "truncated checkpoint entry");
            return BOOM_ERR_WEIGHT;
          }
        }
        if (rd.remaining() != 0) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT,
                    "checkpoint has trailing bytes");
          return BOOM_ERR_WEIGHT;
        }
        for (size_t i = 0; i < count; ++i) {
          if (!matched[i]) {
            const std::string msg =
                "checkpoint has no entry named '" + std::string(names[i]) + "'";
            set_error(err_out, BOOM_ERRKIND_BINDING, msg.c_str());
            return BOOM_ERR_BINDING;
          }
        }

        // Fully validated: commit every target.
        for (size_t i = 0; i < count; ++i) {
          if (!staged[i].empty())
            std::memcpy(params[i]->t.data_ptr(), staged[i].data(),
                        staged[i].size());
        }
        return BOOM_OK;
      },
      err_out);
}

// --- Numerics profile -------------------------------------------------------

boom_status boom_set_numerics_profile(boom_numerics_profile profile,
                                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        sonicboom::NumericsProfile p;
        switch (profile) {
        case BOOM_NUMERICS_STRICT:
          p = sonicboom::NumericsProfile::Strict;
          break;
        case BOOM_NUMERICS_STANDARD:
          p = sonicboom::NumericsProfile::Standard;
          break;
        default:
          return fail_arg(err_out);
        }
        std::string error;
        if (!sonicboom::set_numerics_profile(p, &error)) {
          set_error(err_out, BOOM_ERRKIND_BINDING, error.c_str());
          return BOOM_ERR_UNSUPPORTED;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_get_numerics_profile(boom_numerics_profile *profile_out,
                                  boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!profile_out)
          return fail_arg(err_out);
        *profile_out =
            sonicboom::numerics_profile() == sonicboom::NumericsProfile::Strict
                ? BOOM_NUMERICS_STRICT
                : BOOM_NUMERICS_STANDARD;
        return BOOM_OK;
      },
      err_out);
}

// --- Inference (minimal LLM surface) ----------------------------------------

boom_status boom_llm_model_load(const char *gguf_path, boom_llm_model **model_out,
                            boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!gguf_path || !model_out)
          return fail_arg(err_out);
        *model_out = nullptr;

        // Map the file instead of reading it into memory: the routed experts
        // are the bulk of a mixture model and the pool only touches the ones
        // it streams, so the resident set should be the working set, not the
        // whole file. A file the kernel will not map is read instead (same
        // bytes, anonymous, and the pool's ring streams them the same way).
        auto reader = gguf::Reader::map(std::string(gguf_path));
        if (!reader) reader = gguf::Reader::load(std::string(gguf_path));
        if (!reader) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, reader.error().message.c_str());
          return BOOM_ERR_WEIGHT;
        }

        // Move the reader into a heap bundle first (its buffer address is then
        // stable), then bind the model against it so every weight span borrows
        // the bundle's buffer.
        auto bundle = std::make_shared<boom_llm_bundle>(std::move(*reader));
        // The device comes up below (ensure_device_ready uploads any weight
        // the loader left on the host); everything it allocates is tagged with
        // this model's owner, so a later boom_llm_model_free returns it.
        model::DeviceOwnerScope owner_scope(bundle->owner);

        // The architectures SonicBoom models (Gemma 4, Qwen2) load through the
        // same arch-generic loader; `detect_arch` rejects anything else, so the
        // check here is "does SonicBoom know this architecture at all", not a
        // family list. `general.architecture` stays readable through
        // boom_llm_model_arch for a caller that has to format prompts per family.
        auto arch = model::detect_arch(bundle->reader);
        if (!arch) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, arch.error().c_str());
          return BOOM_ERR_UNSUPPORTED;
        }

        auto m = model::load_gemma4(bundle->reader);
        if (!m) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, m.error().c_str());
          return BOOM_ERR_WEIGHT;
        }
        // The loader is host-side only; the device comes up here, in the
        // process that will serve, so the C API load keeps its "ready to
        // serve" behaviour. Every runtime below reads the sealed table rather
        // than measuring inside a request.
        bundle->model = std::move(*m);
        if (!model::ensure_device_ready(bundle->model)) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "device initialization failed at model load");
          return BOOM_ERR_INTERNAL;
        }

        auto v = vocab::load_vocab(bundle->reader);
        if (!v) {
          set_error(err_out, BOOM_ERRKIND_WEIGHT, v.error().c_str());
          return BOOM_ERR_WEIGHT;
        }
        bundle->vocab = std::move(*v);

        auto *h = new (std::nothrow) boom_llm_model();
        if (!h) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "out of memory");
          return BOOM_ERR_INTERNAL;
        }
        h->bundle = std::move(bundle);
        {
          std::lock_guard<std::mutex> lk(g_models_mu);
          g_models.insert(h);
        }
        *model_out = h;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_model_load_ex(const char *gguf_path, uint32_t flags,
                               boom_llm_model **model_out,
                               boom_error **err_out) {
  if ((flags & ~uint32_t(BOOM_LLM_LOAD_CANONICAL | BOOM_LLM_LOAD_CONTINUE_REPLAY)) !=
      0)
    return fail_arg(err_out);
  if ((flags & BOOM_LLM_LOAD_CANONICAL) != 0) tune::set_canonical(true);
  if ((flags & BOOM_LLM_LOAD_CONTINUE_REPLAY) != 0)
    model::set_repro_continue_replay(true);
  return boom_llm_model_load(gguf_path, model_out, err_out);
}

void boom_llm_model_free(boom_llm_model *model) {
  if (!model) return;
  {
    // Removing the handle first makes every later ModelRef refuse it; then
    // wait out the in-flight calls that still hold a reference. A session is
    // unaffected: it owns a reference to the bundle, not to this wrapper.
    std::unique_lock<std::mutex> lk(g_models_mu);
    auto it = g_models.find(model);
    if (it == g_models.end()) return;  // already freed
    g_models.erase(it);
    g_models_cv.wait(lk, [&] { return model->refs == 0; });
  }
  delete model;
}

boom_status boom_llm_model_unload(boom_llm_model *model, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model) return BOOM_OK;  // idempotent: nothing to unload
        {
          std::unique_lock<std::mutex> lk(g_models_mu);
          auto it = g_models.find(model);
          if (it == g_models.end()) return BOOM_OK;  // already unloaded
          // No new model call can start after the removal. Waiting for the
          // in-flight ones also waits out a session_new that has not yet
          // published its session, so the live-session check below is exact.
          g_models.erase(it);
          g_models_cv.wait(lk, [&] { return model->refs == 0; });
        }
        // A session keeps the bundle (and every weight) alive. Unloading with
        // one would report success while the memory stayed resident, so the
        // handle goes back into the live set and the caller frees it first.
        size_t live_sessions = 0;
        {
          std::lock_guard<std::mutex> lk(g_sessions_mu);
          for (const boom_llm_session *s : g_sessions)
            if (s->bundle.get() == model->bundle.get()) ++live_sessions;
        }
        if (live_sessions != 0) {
          {
            std::lock_guard<std::mutex> lk(g_models_mu);
            g_models.insert(model);
          }
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "cannot unload the model: it still has a live session");
          return BOOM_ERR_RUNTIME;
        }
        // Last reference: the bundle's destructor releases the device owner
        // inline, so when delete returns the host buffer, the pins and the
        // device blocks are back with the OS/driver.
        delete model;
        return BOOM_OK;
      },
      err_out);
}

void boom_device_trim(void) { model::device_trim(); }

boom_status boom_llm_model_embedding(const boom_llm_model *model,
                                     uint64_t *width_out,
                                     boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !width_out) return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);
        *width_out = model->bundle->model.config.embedding_length;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_model_arch(const boom_llm_model *model, char *out, size_t cap,
                            size_t *len_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !len_out)
          return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);
        const gguf::Value *v = model->bundle->reader.find("general.architecture");
        const std::string s =
            (v && v->type == gguf::ValueType::String) ? v->s : std::string();
        *len_out = s.size();
        if (cap <= s.size())
          return BOOM_ERR_BINDING;  // two-call sizing: *len_out holds the length
        if (!s.empty())
          std::memcpy(out, s.data(), s.size());
        out[s.size()] = '\0';
        return BOOM_OK;
      },
      err_out);
}

// The model's EOS ids as its GGUF declares them: `tokenizer.ggml.eos_token_id`
// is the single id most models declare, `tokenizer.ggml.eos_token_ids` the
// array form for a model with several. A model that declares neither has none.
namespace {
std::vector<int32_t> model_eos_ids(const boom_llm_bundle &b) {
  std::vector<int32_t> eos;
  auto push = [&](const gguf::Value &v) {
    if (v.type == gguf::ValueType::Array) {
      if (v.elem_type == gguf::ValueType::Int32 ||
          v.elem_type == gguf::ValueType::UInt32)
        for (const auto &e : v.elems)
          eos.push_back(
              int32_t(e.type == gguf::ValueType::UInt32 ? e.u : uint64_t(e.i)));
    } else if (v.type == gguf::ValueType::Int32 ||
               v.type == gguf::ValueType::UInt32) {
      eos.push_back(
          int32_t(v.type == gguf::ValueType::UInt32 ? v.u : uint64_t(v.i)));
    }
  };
  if (const gguf::Value *v = b.reader.find("tokenizer.ggml.eos_token_id"))
    push(*v);
  if (const gguf::Value *v = b.reader.find("tokenizer.ggml.eos_token_ids"))
    push(*v);
  return eos;
}
}  // namespace

boom_status boom_llm_model_eos(const boom_llm_model *model, boom_token *out, size_t cap,
                           size_t *n_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !n_out)
          return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);

        const std::vector<int32_t> eos = model_eos_ids(*model->bundle);

        *n_out = eos.size();
        if (cap < eos.size())
          return BOOM_ERR_BINDING;  // two-call sizing: *n_out holds the count
        if (!eos.empty())
          std::memcpy(out, eos.data(), eos.size() * sizeof(boom_token));
        return BOOM_OK;
      },
      err_out);
}

// --- Model info -------------------------------------------------------------

namespace {

void append_json_number(std::string &out, uint64_t n) {
  out += std::to_string(n);
}

// An unsigned integer metadata value; false for another type or a negative
// integer (every count it is used for is non-negative).
bool metadata_u64(const gguf::Value *v, uint64_t &out) {
  if (v == nullptr) return false;
  switch (v->type) {
    case gguf::ValueType::UInt8:
    case gguf::ValueType::UInt16:
    case gguf::ValueType::UInt32:
    case gguf::ValueType::UInt64:
      out = v->u;
      return true;
    case gguf::ValueType::Int8:
    case gguf::ValueType::Int16:
    case gguf::ValueType::Int32:
    case gguf::ValueType::Int64:
      if (v->i < 0) return false;
      out = static_cast<uint64_t>(v->i);
      return true;
    default:
      return false;
  }
}

std::string llm_model_info_json(const boom_llm_bundle &bundle) {
  const gguf::Reader &reader = bundle.reader;

  std::string arch;
  if (const gguf::Value *v = reader.find("general.architecture");
      v != nullptr && v->type == gguf::ValueType::String)
    arch = v->s;

  struct TypeTotals {
    uint64_t tensors = 0;
    uint64_t weights = 0;
    uint64_t bytes = 0;
  };
  std::map<std::string_view, TypeTotals> quant;
  uint64_t params = 0;
  uint64_t tensors = 0;
  bool vision = false;
  for (const gguf::TensorInfo &t : reader.tensors()) {
    ++tensors;
    params += t.n_elements;
    TypeTotals &totals = quant[gguf::ggml_type_name(t.type)];
    ++totals.tensors;
    totals.weights += t.n_elements;
    totals.bytes += t.byte_size.value_or(0);
    if (t.name.starts_with("v.") || t.name.starts_with("vision.") ||
        t.name.starts_with("mm."))
      vision = true;
  }
  if (const gguf::Value *v = reader.find("clip.has_vision_encoder");
      v != nullptr && v->type == gguf::ValueType::Bool)
    vision = vision || v->b;

  uint64_t context_length = 0;
  if (!arch.empty())
    metadata_u64(reader.find(arch + ".context_length"), context_length);

  // A chat template that branches on tools is the file's own statement that
  // the model can be asked to call them.
  bool tool_template = false;
  if (const gguf::Value *v = reader.find("tokenizer.chat_template");
      v != nullptr && v->type == gguf::ValueType::String)
    tool_template = v->s.find("tools") != std::string::npos ||
                    v->s.find("tool_call") != std::string::npos;

  std::string out = "{\"arch\": ";
  sonicboom::capi_private::append_json_string(out, arch);
  out += ", \"params\": ";
  append_json_number(out, params);
  out += ", \"context_length\": ";
  append_json_number(out, context_length);
  out += ", \"vocab_size\": ";
  append_json_number(out, bundle.vocab.tokens.size());
  out += ", \"has_vision\": ";
  out += vision ? "true" : "false";
  out += ", \"has_tool_template\": ";
  out += tool_template ? "true" : "false";
  out += ", \"tensors\": ";
  append_json_number(out, tensors);
  out += ", \"quant\": [";
  bool first = true;
  for (const auto &[name, totals] : quant) {
    if (!first) out += ", ";
    first = false;
    out += "{\"type\": ";
    sonicboom::capi_private::append_json_string(out, name);
    out += ", \"tensors\": ";
    append_json_number(out, totals.tensors);
    out += ", \"weights\": ";
    append_json_number(out, totals.weights);
    out += ", \"bytes\": ";
    append_json_number(out, totals.bytes);
    out += '}';
  }
  out += "]}";
  return out;
}

}  // namespace

boom_status boom_llm_model_info(const boom_llm_model *model, char *out, size_t cap,
                            size_t *len_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr) return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);
        return sonicboom::capi_private::copy_json_document(
            llm_model_info_json(*model->bundle), out, cap, len_out, err_out,
            "boom_llm_model_info");
      },
      err_out);
}

boom_status boom_llm_model_memory_plan(const boom_llm_model *model,
                                   uint64_t n_ctx, int free_bytes_known,
                                   uint64_t free_bytes, char *out, size_t cap,
                                   size_t *len_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (model == nullptr || len_out == nullptr) return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);
        const std::string text = model::memory_plan_text(
            model->bundle->model, n_ctx, free_bytes_known != 0, free_bytes);
        if (text.empty()) {
#if defined(SONICBOOM_EMBEDDED_RUNTIME) && SONICBOOM_EMBEDDED_RUNTIME
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "boom_llm_model_memory_plan is unavailable in this "
                    "embedded runtime build (SONICBOOM_EMBEDDED_RUNTIME=ON)");
#else
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "no device memory figure; pass free_bytes_known with a "
                    "free-bytes value");
#endif
          return BOOM_ERR_UNSUPPORTED;
        }
        return sonicboom::capi_private::copy_json_document(
            text, out, cap, len_out, err_out, "boom_llm_model_memory_plan");
      },
      err_out);
}

boom_status boom_llm_tokenize_ex(const boom_llm_model *model, const char *text, size_t len,
                             int flags, boom_token *out, size_t cap,
                             size_t *n_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !text || !n_out)
          return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);

        const std::vector<int32_t> toks = vocab::tokenize(
            model->bundle->vocab, std::string_view(text, len),
            (flags & BOOM_TOKENIZE_PARSE_SPECIAL) != 0,
            (flags & BOOM_TOKENIZE_ADD_SPECIAL) != 0);

        *n_out = toks.size();
        if (cap < toks.size())
          return BOOM_ERR_BINDING;  // two-call sizing: *n_out holds the needed count
        if (!toks.empty())
          std::memcpy(out, toks.data(), toks.size() * sizeof(boom_token));
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_tokenize(const boom_llm_model *model, const char *text, size_t len,
                          boom_token *out, size_t cap, size_t *n_out,
                          boom_error **err_out) {
  // Text only: a control marker inside `text` stays text.
  return boom_llm_tokenize_ex(model, text, len, BOOM_TOKENIZE_ADD_SPECIAL, out, cap,
                            n_out, err_out);
}

boom_status boom_llm_detokenize(const boom_llm_model *model, const boom_token *tokens,
                            size_t n, char *out, size_t cap, size_t *len_out,
                            boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !len_out)
          return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);
        if (n > 0 && !tokens)
          return fail_arg(err_out);

        const std::string s = vocab::detokenize(model->bundle->vocab, tokens, n);

        // cap must hold the text plus a NUL terminator.
        *len_out = s.size();
        if (cap <= s.size())
          return BOOM_ERR_BINDING;
        if (!s.empty())
          std::memcpy(out, s.data(), s.size());
        out[s.size()] = '\0';
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_token_piece(const boom_llm_model *model, boom_token token,
                             char *out, size_t cap, size_t *len_out,
                             boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !len_out) return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);
        const std::string s = vocab::token_piece(model->bundle->vocab, token);
        *len_out = s.size();
        if (cap <= s.size()) return BOOM_ERR_BINDING;
        if (!s.empty()) std::memcpy(out, s.data(), s.size());
        out[s.size()] = '\0';
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_vocab_flags(const boom_llm_model *model, int *flags_out,
                             boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !flags_out) return fail_arg(err_out);
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);
        const vocab::Vocab &v = model->bundle->vocab;
        int flags = 0;
        if (v.clean_spaces) flags |= BOOM_VOCAB_CLEAN_SPACES;
        if (v.add_space_prefix) flags |= BOOM_VOCAB_ADD_SPACE_PREFIX;
        *flags_out = flags;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_session_new(boom_llm_model *model, uint64_t n_ctx,
                             boom_llm_session **session_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || !session_out)
          return fail_arg(err_out);
        *session_out = nullptr;
        // Held until this function returns, so a concurrent model_free waits
        // for this session to be published in g_sessions before deleting the
        // handle; boom_llm_model_unload's live-session check then sees it.
        ModelRef ref(model);
        if (!ref) return fail_freed_model(err_out);
        // Reckless verification through the prefill kernels is not the strict
        // profile's decode reference; refuse the combination at the boundary
        // rather than run a path that breaks the promise.
        if (model::spec_reckless_unsupported()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "SONICBOOM_SPEC=reckless is unsupported under the strict "
                    "numerics profile");
          return BOOM_ERR_UNSUPPORTED;
        }

        auto *h = new (std::nothrow) boom_llm_session();
        if (!h) {
          set_error(err_out, BOOM_ERRKIND_INTERNAL, "out of memory");
          return BOOM_ERR_INTERNAL;
        }
        h->bundle = model->bundle;  // keep the model (and its buffer) alive
        h->n_ctx = n_ctx;
        // The KV cache and the warmed decode runtime allocate device blocks;
        // they belong to the model, so the model's free returns them.
        model::DeviceOwnerScope owner_scope(h->bundle->owner);
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
        sonicboom::vulkan::BackendChoice choice =
            sonicboom::vulkan::BackendChoice::Cpu;
        std::string backend_err;
        if (!sonicboom::vulkan::selected_backend(&choice, &backend_err)) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME, backend_err.c_str());
          delete h;
          return BOOM_ERR_UNSUPPORTED;
        }
        h->use_cuda = choice == sonicboom::vulkan::BackendChoice::Cuda;
        if (choice == sonicboom::vulkan::BackendChoice::Vulkan) {
          h->vk = std::make_unique<sonicboom::vulkan::VkLlmSession>();
          std::string verr;
          if (!h->vk || !h->vk->init(model->bundle->model, n_ctx, &verr)) {
            const std::string msg =
                "cannot initialize the Vulkan LLM session" +
                (verr.empty() ? std::string() : ": " + verr);
            set_error(err_out, BOOM_ERRKIND_INTERNAL, msg.c_str());
            h->vk.reset();
            delete h;
            return BOOM_ERR_INTERNAL;
          }
        }
#else
        h->use_cuda = quant::cuda_available();
#endif
        // The session owns its KV cache exclusively, allocated at construction
        // so every runtime built for it can bind the cache from the start. A
        // failure leaves no half-initialized session: the handle is discarded
        // and the error returned. n_ctx == 0 keeps its meaning (the cache is
        // sized by the first prefill); the CPU path never allocates one.
        if (h->use_cuda && n_ctx != 0) {
          const model::Gemma4Model &m = model->bundle->model;
          if (!model::kv_session_allocate(m, h->kv, n_ctx)) {
            set_error(err_out, BOOM_ERRKIND_INTERNAL,
                      "cannot allocate the session KV cache");
            delete h;
            return BOOM_ERR_INTERNAL;
          }
          // Pay the one-time decode/sampled runtime construction (graph + plan
          // + capture, ~1 s) here rather than inside the first request. Both
          // runtimes are bound to this session's cache from construction and
          // cached under (model, n_ctx, cache_id); they are the exact ones the
          // first prefill and decode use.
          (void)model::warmup_spine_cuda(m, n_ctx, &h->kv);
        }
        {
          std::lock_guard<std::mutex> lk(g_sessions_mu);
          g_sessions.insert(h);
        }
        *session_out = h;
        return BOOM_OK;
      },
      err_out);
}

void boom_llm_session_free(boom_llm_session *session) {
  if (!session) return;
  {
    // Block new operations: removing the handle first makes every later
    // SessionRef refuse it. Then wait for the in-flight ones to drop their
    // references, so nothing is still reading the session's state below.
    std::unique_lock<std::mutex> lk(g_sessions_mu);
    auto it = g_sessions.find(session);
    if (it == g_sessions.end()) return;  // already freed
    g_sessions.erase(it);
    g_sessions_cv.wait(lk, [&] { return session->refs == 0; });
  }
  // The runtimes hold captures bound to this session's KV and a reference to
  // its cache set; release them (taking the execution lock, which waits out any
  // operation still inside the core) before dropping the cache. Then the
  // session's own state goes, and only then the handle.
  const auto &m = session->bundle->model;
  model::release_session_runtimes(m, session->n_ctx, session->kv.cache_id);
  model::sampled_state_free(session->sampled);
  session->sampled = nullptr;
  session->kv.filled_tokens.clear();
  // Explicit order: runtimes (above), then the owner, then the set. The
  // owner's destructor releases the same id again — release is idempotent —
  // and dropping it here keeps the teardown deterministic instead of relying
  // on member destruction order.
  session->kv.runtime_owner.reset();
  session->kv.caches.reset();
  session->kv.cache_id = 0;
  session->kv.n_ctx = 0;
  session->kv.capacity = 0;
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
  session->vk.reset();
#endif
  delete session;
}

boom_status boom_llm_prefill(boom_llm_session *session, const boom_token *tokens,
                         size_t n, uint64_t *n_reused_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session)
          return fail_arg(err_out);
        SessionRef ref(session);
        if (!ref) return fail_freed(err_out);
        // The whole call — prompt bookkeeping, grammar reset, device prefill and
        // the stored first token — is one mutation of the session. The core's
        // spine entry points take this lock again internally (it is recursive),
        // but they do not cover the state this function writes around them.
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        if (n > 0 && !tokens)
          return fail_arg(err_out);
        // A strict profile set after the session was created must be refused
        // here too: the mode decision is process-wide and read lazily.
        if (model::spec_reckless_unsupported()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "SONICBOOM_SPEC=reckless is unsupported under the strict "
                    "numerics profile");
          return BOOM_ERR_UNSUPPORTED;
        }

        // Longest common prefix with the previous prompt (informational).
        const size_t common =
            [&]() -> size_t {
          size_t k = 0;
          const size_t lim =
              n < session->prev_prompt.size() ? n : session->prev_prompt.size();
          while (k < lim && session->prev_prompt[k] == tokens[k])
            ++k;
          return k;
        }();
        // The last prompt token is always (re)processed: its activation is what
        // produces the next-token logits, so even a prompt the session holds in
        // full can reuse at most n-1 tokens. This is the count for the CPU path,
        // which re-prefills everything; the CUDA path below overwrites it with
        // the prefix it actually kept.
        uint64_t reused = static_cast<uint64_t>(common);
        if (n > 0 && reused == n) reused = n - 1;
        if (n_reused_out) *n_reused_out = reused;

        // The auto policy's evidence records this session's recent accept
        // pattern. It carries over a prefill that continues the session's
        // history (the previous prompt plus the tokens generated since) and
        // decays when the new prompt is not a continuation, so one
        // conversation's evidence does not steer an unrelated request. The
        // evidence only affects how many drafts are proposed and when; it
        // never changes the emitted tokens. On the CUDA path the prefill
        // function itself owns this decision (it is also called directly by
        // harnesses), so the decay here is only for the CPU fallback that never
        // reaches it.
        if (!session->use_cuda) {
          const std::vector<uint64_t>& history = session->kv.filled_tokens;
          const bool continuation =
              !history.empty() && n >= history.size() &&
              std::equal(history.begin(), history.end(), tokens);
          if (!continuation) model::spec_session_decay(session->kv);
        }

        // Update the stored prompt first, then remember it as the previous
        // prompt: prev_prompt must hold the prompt that was *just* prefilled so
        // the next call compares against it (not the one before last).
        session->prompt.assign(tokens, tokens + n);
        session->prev_prompt = session->prompt;

        // A prefill starts a new constrained turn: the grammar (when set)
        // restarts from its first position. The first token sampled at the end
        // of the prefill is subject to it like any decode step.
        if (session->grammar) {
          session->grammar->reset();
          session->grammar_done = false;
        }

        // CUDA fast path: prefill the prompt device-resident (chunked prefill +
        // prefix reuse via the persistent KvCacheSession), sampling only the
        // first continuation token; boom_llm_decode then continues token-by-token
        // over the same cache without re-running the prefill. The CPU path
        // (no device) defers all compute to boom_llm_decode as before.
        session->prefill_done = false;
        session->pending = -1;
        session->sampled_started = false;
        session->sampled_history.assign(session->prompt.begin(),
                                        session->prompt.end());
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
        if (session->vk && n > 0) {
          if (n_reused_out) *n_reused_out = 0;
          const model::Gemma4Model &m = session->bundle->model;
          std::vector<uint32_t> ids;
          ids.reserve(n);
          for (size_t i = 0; i < n; ++i) {
            if (tokens[i] < 0 ||
                static_cast<uint64_t>(tokens[i]) >= m.config.vocab_size) {
              set_error(err_out, BOOM_ERRKIND_BINDING,
                        "prefill token id out of range");
              return BOOM_ERR_BINDING;
            }
            ids.push_back(static_cast<uint32_t>(tokens[i]));
          }
          session->vk->reset();
          session->vk_logits.clear();
          if (!session->vk->prefill(std::span<const uint32_t>(ids))) {
            const std::string msg =
                "Vulkan prefill failed: " + session->vk->last_error();
            set_error(err_out, BOOM_ERRKIND_INTERNAL, msg.c_str());
            return BOOM_ERR_INTERNAL;
          }
          session->vk_logits = session->vk->logits();
          std::span<const uint8_t> mask;
          if (session->grammar) {
            session->grammar_mask = session->grammar->mask();
            mask = session->grammar_mask;
          }
          nn::SamplingParams greedy;
          const int64_t first = nn::sample_token(
              session->vk_logits, greedy, static_cast<uint64_t>(n), {}, mask);
          if (first < 0 ||
              static_cast<uint64_t>(first) >= m.config.vocab_size) {
            set_error(err_out, BOOM_ERRKIND_INTERNAL,
                      "Vulkan prefill produced no token");
            return BOOM_ERR_INTERNAL;
          }
          if (session->grammar) {
            if (!session->grammar->accept(int32_t(first))) {
              set_error(err_out, BOOM_ERRKIND_INTERNAL,
                        "grammar rejected the prefill token");
              return BOOM_ERR_INTERNAL;
            }
            if (session->grammar->finished()) {
              session->grammar_done = true;
              session->token = static_cast<uint64_t>(first);
              session->pos = n;
              session->prefill_done = true;
              return BOOM_OK;
            }
          }
          session->token = static_cast<uint64_t>(first);
          session->pos = n;
          session->pending = first;
          session->prefill_done = true;
          return BOOM_OK;
        }
#endif
        if (session->use_cuda && n > 0) {
          const model::Gemma4Model &m = session->bundle->model;
          std::vector<uint64_t> prompt(tokens, tokens + n);
          std::vector<int64_t> first(1, -1);
          // The last prompt position's (softcapped) logits: the greedy path
          // argmaxes them now, and a later sampled decode draws its first token
          // from them, so the sampled turn never re-runs the prompt.
          std::vector<float> logits(static_cast<size_t>(m.config.vocab_size));
          if (session->grammar)
            session->grammar_mask = session->grammar->mask();
          const uint64_t done = model::generate_prefill_spine_cuda_prefix(
              m, prompt, /*start_pos=*/0, first, session->kv,
              /*use_prefill=*/true, &reused, session->grammar_mask, logits);
          if (done == 0 || first[0] < 0) {
            set_error(err_out, BOOM_ERRKIND_INTERNAL, "CUDA prefill failed");
            return BOOM_ERR_INTERNAL;
          }
          if (!session->sampled)
            session->sampled = model::sampled_state_new();
          if (!session->sampled ||
              !model::sampled_state_store_logits(*session->sampled, logits)) {
            set_error(err_out, BOOM_ERRKIND_INTERNAL,
                      "CUDA prefill: cannot retain the final logits");
            return BOOM_ERR_INTERNAL;
          }
          if (session->grammar) {
            if (!session->grammar->accept(int32_t(first[0]))) {
              set_error(err_out, BOOM_ERRKIND_INTERNAL,
                        "grammar rejected the prefill token");
              return BOOM_ERR_INTERNAL;
            }
            if (session->grammar->finished()) {
              // The first token was a stop token: the constrained output is
              // complete and empty, so nothing is pending.
              session->grammar_done = true;
              session->token = static_cast<uint64_t>(first[0]);
              session->pos = n;
              session->prefill_done = true;
              return BOOM_OK;
            }
          }
          session->token = static_cast<uint64_t>(first[0]);
          session->pos = n;
          session->pending = first[0];
          session->prefill_done = true;
        }
        return BOOM_OK;
      },
      err_out);
}

namespace {

// --- forced-token runs ------------------------------------------------------
//
// When the grammar allows exactly one next token, the constraint alone fixes
// it: no model computation is needed to choose it, only the KV rows the
// equivalent decode steps would write. A run of forced tokens is therefore
// fed through the verify step as one batch instead of one decode step each.
// The batch writes the same rows (the verify step is bit-identical to the
// decode steps), so the cache and every later selection are unchanged.
// SONICBOOM_GRAMMAR_JUMP=0 disables the batch and keeps the per-token loop.

bool grammar_jump_enabled() {
  static const bool v = [] {
    const char *e = std::getenv("SONICBOOM_GRAMMAR_JUMP");
    return !(e && std::string_view(e) == "0");
  }();
  return v;
}

// SONICBOOM_GRAMMAR_DIAG: one line per forced batch, next to the per-step
// "[grammar]" lines the decode path already prints. Measurement only.
bool grammar_jump_diag() {
  static const bool v = std::getenv("SONICBOOM_GRAMMAR_DIAG") != nullptr;
  return v;
}

// The one id an allowed bitmap admits; false when it admits none or two.
bool mask_only_token(const std::vector<uint8_t> &mask, int32_t *id) {
  int32_t found = -1;
  for (size_t b = 0; b < mask.size(); ++b) {
    unsigned v = mask[b];
    while (v != 0) {
      const int32_t t = int32_t(b * 8 + unsigned(__builtin_ctz(v)));
      if (found >= 0) return false;  // a second set bit
      found = t;
      v &= v - 1;
    }
  }
  if (found < 0) return false;
  *id = found;
  return true;
}

struct ForcedRun {
  std::vector<int32_t> tokens;  // produced tokens, in order
  bool stop = false;            // the last token finished the grammar
};

// Accept forced tokens for at most `cap` steps. The grammar advances exactly
// as the per-token loop would advance it, so a caller that uses only part of
// the run still holds a consistent grammar state.
ForcedRun build_forced_run(vocab::Grammar &g, size_t cap) {
  ForcedRun run;
  while (run.tokens.size() < cap) {
    int32_t only = -1;
    if (!mask_only_token(g.mask(), &only)) break;
    if (!g.accept(only)) break;
    run.tokens.push_back(only);
    if (g.finished()) {
      run.stop = true;
      break;
    }
  }
  return run;
}

// The longest run a jump may take: at most 15 tokens (one below the verify
// row cap, its argmax rows being ignored), no more than the caller still
// wants, and no more than the session cache has room for.
size_t grammar_jump_cap(uint32_t remaining, uint64_t pos, uint64_t n_ctx) {
  size_t cap = 15;
  if (cap > remaining) cap = remaining;
  if (pos >= n_ctx) return 0;
  const uint64_t room = n_ctx - pos;
  if (cap > room) cap = size_t(room);
  return cap;
}

// Run a forced batch of k = run.tokens.size() (>= 2) rows: the session's
// current token followed by the run's first k-1 tokens. The cache is left
// exactly as k decode steps would leave it, and the session's next token is
// the run's last one.
bool run_forced_batch(const model::Gemma4Model &m, boom_llm_session *session,
                      const ForcedRun &run) {
  const size_t k = run.tokens.size();
  if (k < 2) return false;
  std::vector<uint64_t> feed(k);
  feed[0] = session->token;
  for (size_t i = 1; i < k; ++i) feed[i] = uint64_t(run.tokens[i - 1]);
  std::vector<int64_t> row_argmax(k, -1);
  if (!model::verify_step_forced_cuda(m, feed, session->pos, session->kv,
                                      row_argmax))
    return false;
  for (uint64_t t : feed) session->kv.filled_tokens.push_back(t);
  session->pos += k;
  session->token = uint64_t(run.tokens[k - 1]);
  return true;
}

}  // namespace

boom_status boom_llm_decode(boom_llm_session *session, const boom_llm_sampling *sampling,
                        boom_llm_token_cb cb, void *user, uint32_t *n_out,
                        boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session || !sampling || !n_out)
          return fail_arg(err_out);
        SessionRef ref(session);
        if (!ref) return fail_freed(err_out);
        // One mutation: the decode loop writes the session's token/position,
        // grammar state, sampled history and KV cache; a second call must not
        // observe it half-done.
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        *n_out = 0;
        session->last_seed = sampling->seed;
        // One delivery channel per call: a registered batch callback owns it.
        if (session->batch_cb && cb) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "decode: cb must be NULL while a token batch callback is "
                    "installed on the session");
          return BOOM_ERR_BINDING;
        }

        if (session->prompt.empty()) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "no prompt (call boom_llm_prefill first)");
          return BOOM_ERR_BINDING;
        }

        // Fields appended after max_tokens are read only when struct_size
        // covers them; otherwise their neutral defaults apply.
        auto has_field = [&](size_t offset, size_t size) {
          return sampling->struct_size >= offset + size;
        };
        const float min_p =
            has_field(offsetof(boom_llm_sampling, min_p), sizeof(float))
                ? sampling->min_p
                : 0.0f;
        const float repeat_penalty_field =
            has_field(offsetof(boom_llm_sampling, repeat_penalty), sizeof(float))
                ? sampling->repeat_penalty
                : 1.0f;
        const uint32_t repeat_last_n =
            has_field(offsetof(boom_llm_sampling, repeat_last_n), sizeof(uint32_t))
                ? sampling->repeat_last_n
                : 64u;
        const float presence_penalty =
            has_field(offsetof(boom_llm_sampling, presence_penalty), sizeof(float))
                ? sampling->presence_penalty
                : 0.0f;
        const float frequency_penalty =
            has_field(offsetof(boom_llm_sampling, frequency_penalty), sizeof(float))
                ? sampling->frequency_penalty
                : 0.0f;

        // Range validation names the offending field.
        if (!(sampling->temperature >= 0.0f)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "temperature must be >= 0");
          return BOOM_ERR_BINDING;
        }
        if (!(sampling->top_p >= 0.0f && sampling->top_p <= 1.0f)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "top_p must be in [0, 1]");
          return BOOM_ERR_BINDING;
        }
        if (!(min_p >= 0.0f && min_p <= 1.0f)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "min_p must be in [0, 1]");
          return BOOM_ERR_BINDING;
        }
        // Zero means "off" for the appended fields, so a zero-initialized
        // boom_llm_sampling is plain greedy: repeat_penalty 0 is read as 1 (no
        // penalty) and repeat_last_n 0 leaves an empty penalty window. Only a
        // negative penalty is a caller error.
        if (!(repeat_penalty_field >= 0.0f)) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "repeat_penalty must be >= 0");
          return BOOM_ERR_BINDING;
        }
        const float repeat_penalty =
            repeat_penalty_field == 0.0f ? 1.0f : repeat_penalty_field;

        nn::SamplingParams sp;
        sp.temperature = sampling->temperature;
        sp.top_k = sampling->top_k;
        sp.top_p = sampling->top_p;
        sp.min_p = min_p;
        sp.seed = sampling->seed;
        sp.repeat_penalty = repeat_penalty;
        sp.repeat_last_n = repeat_last_n;
        sp.presence_penalty = presence_penalty;
        sp.frequency_penalty = frequency_penalty;
        const bool sampling_mode = sp.temperature > 0.0f;

        // Speculative decoding verifies a draft greedily; a sampled stream
        // cannot use it. The sampled path below is the plain per-token loop.
        if (sampling_mode)
          planner::decisions::record("spec.disabled_by_sampling", "decode",
                                     "plain", planner::decisions::Source::Application);

        // A sampled decode recomputes every token from the prompt, including
        // the prefill's first token (which the greedy prefill may already have
        // consumed into the grammar). Restart the grammar at the prompt's end —
        // but only for the turn's first decode call: a continuing call must
        // keep the grammar state it has already advanced.
        if (sampling_mode && !session->sampled_started && session->grammar) {
          session->grammar->reset();
          session->grammar_done = false;
          session->grammar_mask.clear();
        }

        const uint32_t max_tokens = sampling->max_tokens;
        if (max_tokens == 0)
          return BOOM_OK;

        const model::Gemma4Model &m = session->bundle->model;

        // Sampled CUDA decode on the session path. The prefill above ran once
        // and filled the persistent KV cache (prefix reuse included); its final
        // prompt-position logits live on the device. The first token is a device
        // select over those logits at position = prompt length; each further
        // step replays the captured sampled decode graph (reduction + softcap +
        // SampleSelect on the device) on the same cache, so the prompt is never
        // re-run and the [vocab] vector never reaches the host. The host draws
        // from the 256 downloaded candidates with the token's absolute
        // position, so a given (seed, position, history) always yields the same
        // token, independently of KV capacity or prefix reuse.
        if (sampling_mode && session->use_cuda && session->prefill_done) {
          // The device penalty window is int32[1024]
          // (nn::cuda::kSampleSelectMaxWindow), the most a sampled step can
          // apply; a larger window is a caller error on this path.
          if (repeat_last_n > 1024) {
            set_error(err_out, BOOM_ERRKIND_BINDING,
                      "repeat_last_n must be <= 1024 on the CUDA sampled path");
            return BOOM_ERR_BINDING;
          }
          const size_t prompt_len = session->prompt.size();
          // The session's penalty history: the prompt as of the last prefill
          // plus every token emitted since, including earlier decode calls.
          std::vector<int64_t> &history = session->sampled_history;
          uint32_t n = 0;
          if (session->grammar && session->grammar_done) {
            *n_out = 0;  // the constrained output already ended
            return BOOM_OK;
          }
          if (!session->sampled_started) {
            if (!session->sampled) {
              set_error(err_out, BOOM_ERRKIND_INTERNAL,
                        "sampled decode state is not allocated");
              return BOOM_ERR_INTERNAL;
            }
            std::span<const uint8_t> mask;
            if (session->grammar) {
              session->grammar_mask = session->grammar->mask();
              if (session->grammar_mask.empty()) {
                *n_out = 0;
                return BOOM_OK;
              }
              mask = session->grammar_mask;
            }
            const int64_t first = model::sampled_first_token_cuda(
                m, *session->sampled, session->kv, prompt_len, sp, history, mask);
            if (first < 0 || uint64_t(first) >= m.config.vocab_size) {
              set_error(err_out, BOOM_ERRKIND_INTERNAL,
                        "CUDA sampled first token failed");
              return BOOM_ERR_INTERNAL;
            }
            session->token = static_cast<uint64_t>(first);
            session->pos = prompt_len;
            session->pending = -1;
            session->sampled_started = true;
            if (session->grammar) {
              if (!session->grammar->accept(int32_t(first))) {
                set_error(err_out, BOOM_ERRKIND_INTERNAL,
                          "grammar rejected the sampled token");
                return BOOM_ERR_INTERNAL;
              }
              if (session->grammar->finished()) {
                session->grammar_done = true;  // a stop token is not emitted
                *n_out = 0;
                return BOOM_OK;
              }
            }
            if (emit_one_token(*session, cb, user, first)) {
              *n_out = 0;  // aborted before the first token
              return BOOM_OK;
            }
            history.push_back(first);
            n = 1;
          }
          while (n < max_tokens) {
            std::span<const uint8_t> mask;
            if (session->grammar) {
              session->grammar_mask = session->grammar->mask();
              if (session->grammar_mask.empty()) break;
              mask = session->grammar_mask;
            }
            // A forced run is produced by the constraint, not by the model:
            // feed it through the verify step as one batch.
            bool pre_accepted = false;
            if (session->grammar && grammar_jump_enabled()) {
              const size_t cap = grammar_jump_cap(max_tokens - n, session->pos,
                                                  session->n_ctx);
              if (cap >= 2) {
                std::vector<uint8_t> pre_mask = session->grammar_mask;
                const ForcedRun run = build_forced_run(*session->grammar, cap);
                const size_t k = run.tokens.size();
                if (k >= 2) {
                  if (!run_forced_batch(m, session, run)) {
                    set_error(err_out, BOOM_ERRKIND_INTERNAL,
                              "grammar jump: verify batch failed");
                    return BOOM_ERR_INTERNAL;
                  }
                  if (grammar_jump_diag())
                    std::fprintf(stderr, "[grammar] jump=%zu\n", k);
                  for (size_t i = 0; i < k; ++i) {
                    if (run.stop && i + 1 == k) break;  // a stop is not text
                    if (emit_one_token(*session, cb, user, run.tokens[i])) {
                      *n_out = n;  // aborted before run.tokens[i]
                      return BOOM_OK;
                    }
                    history.push_back(run.tokens[i]);
                    ++n;
                  }
                  if (run.stop) {
                    session->grammar_done = true;
                    break;
                  }
                  continue;
                }
                // One forced token: the plain step below produces it under the
                // pre-accept mask, and the accept is skipped.
                session->grammar_mask = std::move(pre_mask);
                mask = session->grammar_mask;
                pre_accepted = k == 1;
              }
            }
            const uint64_t fed = session->token;  // this step writes fed's KV
            const int64_t next = model::sampled_step_cuda(
                m, fed, session->pos, session->kv, sp, history, mask);
            if (next < 0 || uint64_t(next) >= m.config.vocab_size) {
              std::fprintf(stderr,
                           "[sampled] decode step stopped at position %llu "
                           "after %u token(s): sampled_step_cuda returned %lld "
                           "(vocab %u)\n",
                           static_cast<unsigned long long>(session->pos), n,
                           static_cast<long long>(next),
                           static_cast<unsigned>(m.config.vocab_size));
              break;
            }
            // The step wrote `fed`'s KV at session->pos, so a later prefill can
            // reuse this generation like any greedy one.
            session->kv.filled_tokens.push_back(fed);
            session->token = static_cast<uint64_t>(next);
            ++session->pos;
            if (session->grammar) {
              if (!pre_accepted && !session->grammar->accept(int32_t(next)))
                break;
              if (session->grammar->finished()) {
                session->grammar_done = true;
                break;  // a stop token ends the constrained output; not emitted
              }
            }
            if (emit_one_token(*session, cb, user, next)) {
              *n_out = n;  // aborted before next; report n produced
              return BOOM_OK;
            }
            history.push_back(next);
            ++n;
          }
          *n_out = n;
          return BOOM_OK;
        }

#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
        // Sampled Vulkan decode: the prefill ran once into the session's Vulkan
        // KV cache and kept the final prompt logits for the first draw. Every
        // later step feeds one token through the same cache and samples on the
        // host from the returned logits.
        if (sampling_mode && session->vk && session->prefill_done) {
          const size_t prompt_len = session->prompt.size();
          std::vector<int64_t> &history = session->sampled_history;
          uint32_t n = 0;
          if (session->grammar && session->grammar_done) {
            *n_out = 0;
            return BOOM_OK;
          }
          if (!session->sampled_started) {
            if (session->vk_logits.size() != m.config.vocab_size) {
              set_error(err_out, BOOM_ERRKIND_INTERNAL,
                        "Vulkan sampled decode: prompt logits unavailable");
              return BOOM_ERR_INTERNAL;
            }
            session->grammar_mask.clear();
            std::span<const uint8_t> mask;
            if (session->grammar) {
              session->grammar_mask = session->grammar->mask();
              if (session->grammar_mask.empty()) {
                *n_out = 0;
                return BOOM_OK;
              }
              mask = session->grammar_mask;
            }
            const int64_t first =
                nn::sample_token(session->vk_logits, sp, prompt_len, history,
                                 mask);
            if (first < 0 ||
                static_cast<uint64_t>(first) >= m.config.vocab_size) {
              set_error(err_out, BOOM_ERRKIND_INTERNAL,
                        "Vulkan sampled first token failed");
              return BOOM_ERR_INTERNAL;
            }
            session->token = static_cast<uint64_t>(first);
            session->pos = prompt_len;
            session->pending = -1;
            session->sampled_started = true;
            if (session->grammar) {
              if (!session->grammar->accept(int32_t(first))) {
                set_error(err_out, BOOM_ERRKIND_INTERNAL,
                          "grammar rejected the sampled token");
                return BOOM_ERR_INTERNAL;
              }
              if (session->grammar->finished()) {
                session->grammar_done = true;
                *n_out = 0;
                return BOOM_OK;
              }
            }
            if (emit_one_token(*session, cb, user, first)) {
              *n_out = 0;
              return BOOM_OK;
            }
            history.push_back(first);
            n = 1;
          }
          while (n < max_tokens) {
            session->grammar_mask.clear();
            std::span<const uint8_t> mask;
            if (session->grammar) {
              session->grammar_mask = session->grammar->mask();
              if (session->grammar_mask.empty()) break;
              mask = session->grammar_mask;
            }
            const uint64_t fed = session->token;
            if (!session->vk->decode_step(static_cast<uint32_t>(fed))) break;
            session->kv.filled_tokens.push_back(fed);
            ++session->pos;
            const int64_t next = nn::sample_token(
                session->vk->logits(), sp, session->pos, history, mask);
            if (next < 0 ||
                static_cast<uint64_t>(next) >= m.config.vocab_size)
              break;
            session->token = static_cast<uint64_t>(next);
            if (session->grammar) {
              if (!session->grammar->accept(int32_t(next))) break;
              if (session->grammar->finished()) {
                session->grammar_done = true;
                break;
              }
            }
            if (emit_one_token(*session, cb, user, next)) {
              *n_out = n;
              return BOOM_OK;
            }
            history.push_back(next);
            ++n;
          }
          *n_out = n;
          return BOOM_OK;
        }

        // Greedy Vulkan decode: the persistent Vulkan KV cache already holds the
        // prompt. Emit the prefill's first token, then feed one token per step.
        if (!sampling_mode && session->vk && session->prefill_done) {
          uint32_t n = 0;
          if (session->grammar && session->grammar_done) {
            *n_out = 0;
            return BOOM_OK;
          }
          if (session->pending >= 0) {
            if (emit_one_token(*session, cb, user, session->pending)) {
              *n_out = 0;
              return BOOM_OK;
            }
            session->sampled_history.push_back(session->pending);
            session->pending = -1;
            n = 1;
          }
          nn::SamplingParams greedy;
          while (n < max_tokens) {
            session->grammar_mask.clear();
            std::span<const uint8_t> mask;
            if (session->grammar) {
              session->grammar_mask = session->grammar->mask();
              if (session->grammar_mask.empty()) break;
              mask = session->grammar_mask;
            }
            const uint64_t fed = session->token;
            int64_t next = -1;
            if (mask.empty()) {
              uint32_t am = 0u;
              if (!session->vk->decode_step_argmax(static_cast<uint32_t>(fed),
                                                   &am))
                break;
              next = static_cast<int64_t>(am);
            } else {
              if (!session->vk->decode_step(static_cast<uint32_t>(fed))) break;
              next = nn::sample_token(session->vk->logits(), greedy,
                                      session->pos, {}, mask);
            }
            session->kv.filled_tokens.push_back(fed);
            ++session->pos;
            if (next < 0 ||
                static_cast<uint64_t>(next) >= m.config.vocab_size)
              break;
            session->token = static_cast<uint64_t>(next);
            if (session->grammar) {
              if (!session->grammar->accept(int32_t(next))) break;
              if (session->grammar->finished()) {
                session->grammar_done = true;
                break;
              }
            }
            if (emit_one_token(*session, cb, user, next)) {
              *n_out = n;
              return BOOM_OK;
            }
            session->sampled_history.push_back(next);
            ++n;
          }
          *n_out = n;
          return BOOM_OK;
        }
#endif

        // CUDA fast path: the prefill already filled the persistent KV cache and
        // sampled the first token. Emit it, then decode the rest one step at a
        // time — each step advances the same persistent cache, so this never
        // re-runs the prefill or the whole generation.
        if (!sampling_mode && session->prefill_done && session->use_cuda) {
          const uint64_t n_ctx = session->n_ctx;
          uint32_t n = 0;
          // The grammar finished on the prefill token (a stop token): the
          // constrained output is complete and there is nothing to emit.
          if (session->grammar && session->grammar_done) {
            *n_out = 0;
            return BOOM_OK;
          }
          if (session->pending >= 0) {
            if (emit_one_token(*session, cb, user, session->pending)) {
              *n_out = 0;  // aborted before the first token
              return BOOM_OK;
            }
            session->pending = -1;
            n = 1;
          }
          // Greedy decode without a session grammar: one core call over the
          // whole remaining reply, so the speculative program can verify a
          // draft batch per iteration instead of one token per call. The hook
          // applies this path's per-token bookkeeping in emission order (the
          // session's token history, the KV row record, the reported count,
          // the callback), so the session state and the callback order are the
          // per-token loop's. A grammar, a sampled request and the CPU paths
          // keep their per-token loops below.
          //
          // The greedy CUDA path stops only when a step fails or the callback
          // aborts; there is no implicit EOS stop here (the caller checks the
          // model's stop tokens, as the per-token loop did). A callback abort
          // at a token returns the tokens before it, so the core commits those
          // and stops exactly where the per-token loop returned.
          if (!session->grammar && n < max_tokens) {
            std::vector<int64_t> tail(max_tokens - n, -1);
            uint32_t produced = 0;
            bool aborted = false;
            const model::EmitHook on_emit =
                [&](const int64_t* toks, size_t count) -> size_t {
              if (session->batch_cb) {
                // One callback per step. The tokens it took are committed in
                // order; a shorter return stops the run exactly where a
                // per-token callback's non-zero return at that index does
                // (the stopping token's bookkeeping done, not reported).
                const size_t took = emit_token_batch(*session, toks, count);
                for (size_t i = 0; i < took; ++i) {
                  const uint64_t fed = session->token;
                  session->kv.filled_tokens.push_back(fed);
                  session->token = static_cast<uint64_t>(toks[i]);
                  ++session->pos;
                  ++produced;
                }
                if (took < count) {
                  const uint64_t fed = session->token;
                  session->kv.filled_tokens.push_back(fed);
                  session->token = static_cast<uint64_t>(toks[took]);
                  ++session->pos;
                  aborted = true;
                }
                return aborted ? took : count;
              }
              size_t took = 0;
              for (; took < count; ++took) {
                const uint64_t fed = session->token;  // this step writes fed's KV
                session->kv.filled_tokens.push_back(fed);
                session->token = static_cast<uint64_t>(toks[took]);
                ++session->pos;
                if (cb && cb(user, static_cast<boom_token>(toks[took]))) {
                  // The aborted token's bookkeeping is done (the session
                  // advanced past it) but it is not reported; the run stops
                  // before it, which is the count returned here.
                  aborted = true;
                  break;
                }
                ++produced;
              }
              return aborted ? took : count;
            };
            (void)model::generate_spine_cuda(
                m, session->token, session->pos, tail, n_ctx, {}, &session->kv,
                &on_emit);
            *n_out = n + produced;
            return BOOM_OK;
          }
          while (n < max_tokens) {
            std::vector<int64_t> one(1, -1);
            const uint64_t fed = session->token;  // this step writes fed's KV
            // Constrained decoding: the allowed-token bitmap for this position,
            // computed from the text accepted so far. An empty mask means the
            // grammar has finished; there is nothing more it can accept.
            if (session->grammar) {
              session->grammar_mask = session->grammar->mask();
              if (session->grammar_mask.empty()) break;
            }
            // A forced run is produced by the constraint, not by the model:
            // feed it through the verify step as one batch.
            bool pre_accepted = false;
            if (session->grammar && grammar_jump_enabled()) {
              const size_t cap =
                  grammar_jump_cap(max_tokens - n, session->pos, n_ctx);
              if (cap >= 2) {
                std::vector<uint8_t> pre_mask = session->grammar_mask;
                const ForcedRun run = build_forced_run(*session->grammar, cap);
                const size_t k = run.tokens.size();
                if (k >= 2) {
                  if (!run_forced_batch(m, session, run)) {
                    set_error(err_out, BOOM_ERRKIND_INTERNAL,
                              "grammar jump: verify batch failed");
                    return BOOM_ERR_INTERNAL;
                  }
                  if (grammar_jump_diag())
                    std::fprintf(stderr, "[grammar] jump=%zu\n", k);
                  for (size_t i = 0; i < k; ++i) {
                    if (run.stop && i + 1 == k) break;  // a stop is not text
                    if (emit_one_token(*session, cb, user, run.tokens[i])) {
                      *n_out = n;  // aborted before run.tokens[i]
                      return BOOM_OK;
                    }
                    ++n;
                  }
                  if (run.stop) {
                    session->grammar_done = true;
                    break;
                  }
                  continue;
                }
                // A one-token run is not worth a batch; the token is already
                // accepted, so the plain step below runs under the pre-accept
                // mask and skips the accept.
                session->grammar_mask = std::move(pre_mask);
                pre_accepted = k == 1;
              }
            }
            const uint64_t done = model::generate_spine_cuda(
                m, session->token, session->pos, one, n_ctx,
                session->grammar_mask, &session->kv);
            if (done == 0 || one[0] < 0)
              break;  // decode step failed, or the mask allowed nothing
            // The step wrote `fed`'s KV at session->pos: the session owns one
            // more history position, so a later prefill on this session reuses
            // the generation instead of re-prefilling it.
            session->kv.filled_tokens.push_back(fed);
            session->token = static_cast<uint64_t>(one[0]);
            ++session->pos;
            if (session->grammar) {
              if (!pre_accepted && !session->grammar->accept(int32_t(one[0])))
                break;  // the sampler returned a token the grammar forbids
              if (session->grammar->finished()) {
                // A stop token ends the constrained output; it is not text, so
                // it is not emitted.
                session->grammar_done = true;
                break;
              }
            }
            if (emit_one_token(*session, cb, user, one[0])) {
              *n_out = n;  // aborted before one[0]; report n produced
              return BOOM_OK;
            }
            ++n;
          }
          *n_out = n;
          return BOOM_OK;
        }

        // CPU fallback (no CUDA device, or a prefill that did not run the CUDA
        // path): the original full-generation loop over the CPU spine.
        const planner::KvGcConfig* cpu_gc_cfg =
            session->kv.kv_gc_cfg_explicit ? &session->kv.kv_gc_cfg : nullptr;
        model::CpuSpineReport cpu_report;
        std::vector<int64_t> tokens(max_tokens);
        uint64_t produced = 0;
        if (session->grammar) {
          // Constrained decoding recomputes the mask from the accepted text, so
          // the CPU spine cannot batch the loop: each token is a prefill of the
          // full history plus one masked sample. O(n^2) work, which is the CPU
          // reference path's price, not the performance target.
          std::vector<uint64_t> hist(session->prompt.begin(), session->prompt.end());
          while (produced < max_tokens) {
            session->grammar_mask = session->grammar->mask();
            if (session->grammar_mask.empty()) break;
            int64_t one[1] = {-1};
            uint64_t n_ctx = session->n_ctx;
            if (n_ctx < hist.size() + 1) n_ctx = hist.size() + 1;
            const uint64_t got = model::generate_prefill_spine(
                m, hist, 0, std::span<int64_t>(one, 1), n_ctx, true,
                session->grammar_mask, sampling_mode ? &sp : nullptr,
                cpu_gc_cfg, &cpu_report);
            if (got == 0 || one[0] < 0) break;
            if (!session->grammar->accept(int32_t(one[0]))) break;
            if (session->grammar->finished()) {
              session->grammar_done = true;
              break;  // a stop token is not text: not emitted
            }
            tokens[produced++] = one[0];
            hist.push_back(uint64_t(one[0]));
          }
        } else if (session->prompt.size() == 1) {
          // A single-token prompt is a seed: decode directly (the exact path the
          // golden-token test exercises).
          produced = model::generate_spine(
              m, uint64_t(session->prompt[0]), 0, tokens, session->n_ctx, {},
              sampling_mode ? &sp : nullptr, cpu_gc_cfg, &cpu_report);
        } else {
          std::vector<uint64_t> prompt(session->prompt.begin(),
                                       session->prompt.end());
          produced = model::generate_prefill_spine(
              m, prompt, 0, tokens, session->n_ctx, true, {},
              sampling_mode ? &sp : nullptr, cpu_gc_cfg, &cpu_report);
        }
        session->kv.kv_gc_stats = cpu_report.kv_gc_stats;
        session->kv.kv_len = cpu_report.kv_len;

        uint32_t n = static_cast<uint32_t>(produced);
        if (n > max_tokens)
          n = max_tokens;
        if (session->batch_cb) {
          // The generation is already complete, so the whole reply is one
          // batch; a shorter return reports only that prefix.
          if (n > 0)
            n = static_cast<uint32_t>(
                emit_token_batch(*session, tokens.data(), n));
        } else if (cb) {
          for (uint32_t i = 0; i < n; ++i) {
            if (cb(user, static_cast<boom_token>(tokens[i]))) {
              n = i;  // aborted before tokens[i]; report i produced
              break;
            }
          }
        }
        *n_out = n;
        return BOOM_OK;
      },
      err_out);
}

// --- Constrained decoding (session grammar) --------------------------------

namespace {

// Install `gbnf` as the session's grammar, replacing any previous one. The
// model's EOS ids are the grammar's stop tokens: they are not text and may only
// be sampled where the grammar can end.
//
// Installing the grammar that is already installed (a server applying one
// response_format turn after turn) keeps the compiled one and only resets its
// position: the vocabulary trie and the mask of every state it has visited
// stay warm, and the first visit to a permissive state costs a walk over the
// whole trie (tens of milliseconds on a large vocabulary).
boom_status install_grammar(boom_llm_session &session, std::string_view gbnf,
                          boom_error **err_out) {
  if (session.grammar && session.grammar_text == gbnf) {
    session.grammar->reset();
    session.grammar_done = false;
    session.grammar_mask.clear();
    return BOOM_OK;
  }
  const std::vector<int32_t> eos = model_eos_ids(*session.bundle);
  auto parsed =
      vocab::Grammar::parse(gbnf, session.bundle->vocab, eos);
  if (!parsed) {
    const std::string msg = "grammar rejected: " + parsed.error();
    set_error(err_out, BOOM_ERRKIND_INTERNAL, msg.c_str());
    return BOOM_ERR_INTERNAL;
  }
  session.grammar = std::move(*parsed);
  session.grammar_text.assign(gbnf);
  session.grammar_done = false;
  session.grammar_mask.clear();
  return BOOM_OK;
}

}  // namespace

boom_status boom_llm_session_set_grammar(boom_llm_session *session, const char *gbnf,
                                     boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session || !gbnf)
          return fail_arg(err_out);
        SessionRef ref(session);
        if (!ref) return fail_freed(err_out);
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        return install_grammar(*session, gbnf, err_out);
      },
      err_out);
}

boom_status boom_llm_json_schema_to_gbnf(const char *schema_json,
                                     const char *prefix, const char *suffix,
                                     char *out, size_t cap, size_t *len_out,
                                     boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!schema_json || !len_out)
          return fail_arg(err_out);
        auto gbnf = vocab::json_schema_to_gbnf(
            schema_json, prefix ? std::string_view(prefix) : std::string_view(),
            suffix ? std::string_view(suffix) : std::string_view());
        if (!gbnf) {
          const std::string msg = "JSON schema rejected: " + gbnf.error();
          set_error(err_out, BOOM_ERRKIND_INTERNAL, msg.c_str());
          return BOOM_ERR_INTERNAL;
        }
        *len_out = gbnf->size();
        if (cap <= gbnf->size())
          return BOOM_ERR_BINDING;  // two-call sizing: *len_out holds the length
        std::memcpy(out, gbnf->data(), gbnf->size());
        out[gbnf->size()] = '\0';
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_session_set_json_schema(boom_llm_session *session,
                                         const char *schema_json,
                                         boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session || !schema_json)
          return fail_arg(err_out);
        SessionRef ref(session);
        if (!ref) return fail_freed(err_out);
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        auto gbnf = vocab::json_schema_to_gbnf(schema_json);
        if (!gbnf) {
          const std::string msg = "JSON schema rejected: " + gbnf.error();
          set_error(err_out, BOOM_ERRKIND_INTERNAL, msg.c_str());
          return BOOM_ERR_INTERNAL;
        }
        return install_grammar(*session, *gbnf, err_out);
      },
      err_out);
}

void boom_llm_session_clear_grammar(boom_llm_session *session) {
  if (!session)
    return;
  SessionRef ref(session);
  if (!ref) return;
  // void, so it has no error channel: a freed handle is a no-op like a null
  // one. The lock still makes the clear one mutation against prefill/decode.
  std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
  session->grammar.reset();
  session->grammar_text.clear();
  session->grammar_mask.clear();
  session->grammar_done = false;
}

boom_status boom_llm_session_constraint_state(const boom_llm_session *session,
                                          int *active_out, int *complete_out,
                                          boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session || !active_out || !complete_out)
          return fail_arg(err_out);
        SessionRef ref(const_cast<boom_llm_session *>(session));
        if (!ref) return fail_freed(err_out);
        // The grammar state is written by prefill/decode; read it as one
        // mutation of the session, not a torn snapshot.
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        *active_out = session->grammar ? 1 : 0;
        *complete_out =
            (session->grammar &&
             (session->grammar->finished() || session->grammar->accepting()))
                ? 1
                : 0;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_session_last_seed(const boom_llm_session *session,
                                   uint64_t *seed_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session || !seed_out) return fail_arg(err_out);
        SessionRef ref(const_cast<boom_llm_session *>(session));
        if (!ref) return fail_freed(err_out);
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        *seed_out = session->last_seed;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_session_set_token_batch_callback(
    boom_llm_session *session, boom_llm_token_batch_cb cb, void *user,
    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session) return fail_arg(err_out);
        SessionRef ref(session);
        if (!ref) return fail_freed(err_out);
        // A registration change takes the same lock a decode takes, so a
        // decode cannot observe it half-changed (and a setter racing a decode
        // lands before or after that call, like a prefill).
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        session->batch_cb = cb;
        session->batch_user = cb ? user : nullptr;
        return BOOM_OK;
      },
      err_out);
}

// --- Style steering ---------------------------------------------------------

namespace {

// A steering change (set or clear) retires the session's prompt state: the KV
// rows and the recurrent state were written by the old graph, so the next
// prefill must start from position 0. The cache itself stays allocated (runtimes
// keyed by the new digest bind it); only the history is dropped. Callers hold
// the execution lock.
void invalidate_session_prefix(boom_llm_session &s) {
  s.kv.filled_tokens.clear();
  s.prefill_done = false;
  s.pending = -1;
  s.token = 0;
  s.pos = 0;
  s.sampled_started = false;
  s.sampled_history.clear();
  // The stored first-token logits belong to the abandoned prompt; the next
  // prefill overwrites them, and decode refuses to run before that prefill.
  s.prompt.clear();
  s.prev_prompt.clear();
}

}  // namespace

boom_status boom_llm_session_set_steering(boom_llm_session *session,
                                          int32_t layer, const float *vector,
                                          size_t n, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session || !vector || n == 0) return fail_arg(err_out);
        SessionRef ref(session);
        if (!ref) return fail_freed(err_out);
        std::lock_guard<std::recursive_mutex> exec_lock(
            model::execution_mutex());
        const auto &m = session->bundle->model;
        const uint64_t d = m.config.embedding_length;
        if (uint64_t(n) != d) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "steering vector length does not match the model's "
                    "embedding length (see boom_llm_model_embedding)");
          return BOOM_ERR_BINDING;
        }
        if (layer < 0 || uint64_t(layer) >= m.weights.blocks.size()) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "steering layer is outside the model's blocks");
          return BOOM_ERR_UNSUPPORTED;
        }
        // The same steering the session already holds changes nothing, so the
        // prompt prefix it has computed stays valid: repeated requests under
        // one style keep their reuse.
        if (session->kv.style_layer == layer &&
            session->kv.style_vector.size() == n &&
            std::equal(session->kv.style_vector.begin(),
                       session->kv.style_vector.end(), vector)) {
          return BOOM_OK;
        }
        session->kv.style_layer = layer;
        session->kv.style_vector.assign(vector, vector + n);
        session->kv.style_digest = planner::KvCacheSession::style_digest_of(
            layer, std::span<const float>(session->kv.style_vector));
        invalidate_session_prefix(*session);
        return BOOM_OK;
      },
      err_out);
}

void boom_llm_session_clear_steering(boom_llm_session *session) {
  if (!session) return;
  SessionRef ref(session);
  if (!ref) return;
  std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
  if (session->kv.style_layer < 0 && session->kv.style_vector.empty()) return;
  session->kv.style_layer = -1;
  session->kv.style_vector.clear();
  session->kv.style_digest = 0;
  invalidate_session_prefix(*session);
}

boom_status boom_llm_session_set_kv_gc(boom_llm_session *session,
                                       const boom_kv_gc_config *cfg,
                                       boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session || !cfg) return fail_arg(err_out);
        SessionRef ref(session);
        if (!ref) return fail_freed(err_out);
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        const auto &m = session->bundle->model;
        // Compose the explicit config from the caller's fields. A 0 field keeps
        // the policy default, then the whole config is clamped to its valid
        // ranges (the same clamps the environment parser applies).
        planner::KvGcConfig c;
        c.enabled = cfg->enabled != 0;
        if (cfg->budget != 0) c.budget = cfg->budget;
        if (cfg->n_sink != 0) c.n_sink = cfg->n_sink;
        if (cfg->n_young != 0) c.n_young = cfg->n_young;
        if (cfg->obs_window != 0) c.obs_window = cfg->obs_window;
        if (cfg->keep_old_ratio != 0.0f) c.keep_old_ratio = cfg->keep_old_ratio;
        planner::kv_gc_sanitize(c);
        // The exact config the session already holds changes nothing: the
        // prompt prefix it computed stays valid (repeated calls under one
        // config keep their reuse).
        if (session->kv.kv_gc_cfg_explicit &&
            session->kv.kv_gc_cfg.enabled == c.enabled &&
            session->kv.kv_gc_cfg.budget == c.budget &&
            session->kv.kv_gc_cfg.n_sink == c.n_sink &&
            session->kv.kv_gc_cfg.n_young == c.n_young &&
            session->kv.kv_gc_cfg.obs_window == c.obs_window &&
            session->kv.kv_gc_cfg.keep_old_ratio == c.keep_old_ratio) {
          return BOOM_OK;
        }
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
        if (!session->use_cuda && session->vk) {
          // Vulkan session: apply the config to the executor, which
          // reallocates bounded global caches and resets the sequence when the
          // config changes. A failure leaves the session's old config live.
          session->vk->set_kv_gc(c);
          const std::string &verr = session->vk->last_error();
          if (!verr.empty()) {
            set_error(err_out, BOOM_ERRKIND_INTERNAL, verr.c_str());
            return BOOM_ERR_INTERNAL;
          }
          session->vk_logits.clear();
          session->kv.kv_gc_cfg = c;
          session->kv.kv_gc_cfg_explicit = true;
          invalidate_session_prefix(*session);
          return BOOM_OK;
        }
#endif
        if (!session->use_cuda) {
          // Native CPU session: the spine rebuilds its SonicBackend per
          // request and reads the explicit config from the session, so no
          // device cache needs reallocating. Drop the cached prefix so the
          // next request runs under the new config.
          session->kv.kv_gc_cfg = c;
          session->kv.kv_gc_cfg_explicit = true;
          session->kv.kv_gc_stats = planner::KvGcStats{};
          session->kv.kv_len = 0;
          invalidate_session_prefix(*session);
          return BOOM_OK;
        }
        session->kv.kv_gc_cfg = c;
        session->kv.kv_gc_cfg_explicit = true;
        // A GC change alters the cache's shape: the budget caps global slots at
        // allocation, so toggling (or re-budgeting) must reallocate the set.
        // Drop the runtimes bound to the old identity (their captures bake the
        // old set's pointers), then allocate the new set against this config;
        // the old set stays live until the allocation succeeds, so a failure
        // leaves the session unchanged.
        model::release_session_runtimes(m, 0, session->kv.cache_id);
        session->kv.runtime_owner.reset();
        if (!model::kv_session_allocate_capacity(
                m, session->kv, session->kv.n_ctx != 0 ? session->kv.n_ctx
                                                       : m.config.context_length,
                /*capacity=*/0)) {
          // Restore the previous explicit config: the session still owns its
          // old set, and nothing about its behavior changed.
          session->kv.kv_gc_cfg_explicit = false;
          set_error(err_out, BOOM_ERRKIND_INTERNAL,
                    "cannot reallocate the session KV cache under the GC config");
          return BOOM_ERR_INTERNAL;
        }
        invalidate_session_prefix(*session);
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_session_kv_gc_stats(const boom_llm_session *session,
                                         boom_kv_gc_stats *stats_out,
                                         boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!session || !stats_out) return fail_arg(err_out);
        SessionRef ref(const_cast<boom_llm_session *>(session));
        if (!ref) return fail_freed(err_out);
        std::lock_guard<std::recursive_mutex> exec_lock(model::execution_mutex());
        // The live counters live on the backend's shared GC state; the session
        // carries a copy published at the last request boundary. Reading the
        // session's copy under the lock is a consistent snapshot. The Vulkan
        // executor keeps its own synchronous counters.
        planner::KvGcStats st = session->kv.kv_gc_stats;
#if defined(SONICBOOM_USE_VULKAN) && SONICBOOM_USE_VULKAN
        if (session->vk) st = session->vk->kv_gc_stats();
#endif
        stats_out->gc_cycles = st.gc_cycles;
        stats_out->evicted_tokens = st.evicted_tokens;
        stats_out->current_kv_len = st.current_kv_len;
        stats_out->logical_pos = st.logical_pos;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_llm_residual_capture(const boom_llm_model *model,
                                      const boom_token *tokens, size_t n,
                                      int32_t layer, float *out, size_t cap,
                                      size_t *n_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!model || (n > 0 && !tokens) || !n_out) return fail_arg(err_out);
        const auto &m = model->bundle->model;
        const size_t need = n * size_t(m.config.embedding_length);
        *n_out = need;
        if (out == nullptr || cap < need) {
          set_error(err_out, BOOM_ERRKIND_BINDING,
                    "boom_llm_residual_capture: buffer too small (see *n_out)");
          return BOOM_ERR_BINDING;
        }
        std::vector<uint64_t> ids(tokens, tokens + n);
        if (!model::capture_residual_spine_cuda(m, ids, layer,
                                                std::span<float>(out, need))) {
          set_error(err_out, BOOM_ERRKIND_RUNTIME,
                    "residual capture failed (no device, empty model, layer "
                    "outside the model, or a prompt past one prefill segment)");
          return BOOM_ERR_INTERNAL;
        }
        return BOOM_OK;
      },
      err_out);
}

// --- Decision registry -----------------------------------------------------

namespace {

// The shared buffer contract of the two explain calls: *len_out always gets
// the needed byte count (including the NUL), so a caller with a NULL buffer or
// a short one can size and retry from the same status.
boom_status copy_explain_text(const std::string &text, char *buf, size_t cap,
                            size_t *len_out, boom_error **err_out) {
  if (len_out == nullptr) return fail_arg(err_out);
  const size_t need = text.size() + 1;
  *len_out = need;
  if (buf == nullptr || cap < need) {
    set_error(err_out, BOOM_ERRKIND_BINDING,
              "boom_explain: buffer too small (see *len_out)");
    return BOOM_ERR_BINDING;
  }
  std::memcpy(buf, text.c_str(), need);
  return BOOM_OK;
}

} // namespace

boom_status boom_explain_table(char *buf, size_t cap, size_t *len_out,
                           boom_error **err_out) {
  return guard(
      [&] {
        planner::decisions::seed_static_knobs();
        return copy_explain_text(planner::decisions::dump_text(), buf, cap,
                                 len_out, err_out);
      },
      err_out);
}

boom_status boom_explain_json(char *buf, size_t cap, size_t *len_out,
                          boom_error **err_out) {
  return guard(
      [&] {
        planner::decisions::seed_static_knobs();
        return copy_explain_text(planner::decisions::dump_json(), buf, cap,
                                 len_out, err_out);
      },
      err_out);
}

// --- Language-neutral model definitions (.def) ------------------------------

boom_status boom_model_def_expand(const char *def_text, size_t def_len,
                              const char *weights_map_text, size_t map_len,
                              const char *param_overrides,
                              boom_document **doc_out, boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!def_text || !doc_out)
          return fail_arg(err_out);
        *doc_out = nullptr;
        if (!weights_map_text && map_len != 0)
          return fail_arg(err_out);

        const std::string_view def_view(def_text, def_len);
        const std::string_view map_view =
            weights_map_text ? std::string_view(weights_map_text, map_len)
                             : std::string_view();
        const std::string_view overrides_view =
            param_overrides ? std::string_view(param_overrides)
                            : std::string_view();

        auto res =
            sx::model_def_expand(def_view, overrides_view, map_view);
        if (!res) {
          set_error(err_out, parse_errkind(res.error().category),
                    res.error().message.c_str());
          return BOOM_ERR_PARSE;
        }

        auto *doc = new boom_document();
        doc->doc = std::move(*res);
        *doc_out = doc;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_model_def_canonicalize(const char *def_text, size_t def_len,
                                    char *out, size_t cap, size_t *len_out,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!def_text || !len_out)
          return fail_arg(err_out);

        auto res = sx::model_def_canonicalize(
            std::string_view(def_text, def_len));
        if (!res) {
          set_error(err_out, parse_errkind(res.error().category),
                    res.error().message.c_str());
          return BOOM_ERR_PARSE;
        }
        const std::string &s = *res;

        // cap must hold the text plus a NUL terminator.
        *len_out = s.size();
        if (cap <= s.size())
          return BOOM_ERR_BINDING;
        if (!s.empty())
          std::memcpy(out, s.data(), s.size());
        out[s.size()] = '\0';
        return BOOM_OK;
      },
      err_out);
}

// --- bfloat16 rounding ------------------------------------------------------

boom_status boom_f32_to_bf16(const float *in, uint16_t *out, size_t count,
                             boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if ((!in || !out) && count != 0) return fail_arg(err_out);
        for (size_t i = 0; i < count; ++i) {
          uint32_t bits;
          std::memcpy(&bits, in + i, sizeof bits);
          const uint32_t lsb = (bits >> 16) & 1u;
          bits += 0x7fffu + lsb;  // round to nearest, ties to even
          out[i] = static_cast<uint16_t>(bits >> 16);
        }
        return BOOM_OK;
      },
      err_out);
}

// --- Model quantization (safetensors -> GGUF) -------------------------------

boom_status boom_gguf_quantize(const char *safetensors_path,
                               const char *template_gguf,
                               const char *quant_type,
                               const char *out_gguf,
                               boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!safetensors_path || !template_gguf || !quant_type || !out_gguf)
          return fail_arg(err_out);
        auto res = gguf::quantize_model(safetensors_path, template_gguf,
                                        quant_type, out_gguf);
        if (!res) {
          set_error(err_out,
                    res.error().category == gguf::ErrorCategory::Io
                        ? BOOM_ERRKIND_WEIGHT
                        : BOOM_ERRKIND_BINDING,
                    res.error().message.c_str());
          return res.error().category == gguf::ErrorCategory::Io
                     ? BOOM_ERR_WEIGHT
                     : BOOM_ERR_BINDING;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_gguf_quantize_remap(const char *safetensors_path,
                                     const char *template_gguf,
                                     const char *quant_type,
                                     const char *out_gguf,
                                     const char *vocab_remap_json,
                                     boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!safetensors_path || !template_gguf || !quant_type || !out_gguf ||
            !vocab_remap_json)
          return fail_arg(err_out);
        auto res = gguf::quantize_model(safetensors_path, template_gguf,
                                        quant_type, out_gguf, vocab_remap_json);
        if (!res) {
          set_error(err_out,
                    res.error().category == gguf::ErrorCategory::Io
                        ? BOOM_ERRKIND_WEIGHT
                        : BOOM_ERRKIND_BINDING,
                    res.error().message.c_str());
          return res.error().category == gguf::ErrorCategory::Io
                     ? BOOM_ERR_WEIGHT
                     : BOOM_ERR_BINDING;
        }
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_gguf_quantize_classifier(const char *classifier_dir,
                                          const char *quant_type,
                                          int quant_embed,
                                          const char *out_dir,
                                          boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (!classifier_dir || !quant_type || !out_dir)
          return fail_arg(err_out);
        auto res = gguf::quantize_classifier(classifier_dir, quant_type,
                                             quant_embed != 0, out_dir);
        if (!res) {
          set_error(err_out,
                    res.error().category == gguf::ErrorCategory::Io
                        ? BOOM_ERRKIND_WEIGHT
                        : BOOM_ERRKIND_BINDING,
                    res.error().message.c_str());
          return res.error().category == gguf::ErrorCategory::Io
                     ? BOOM_ERR_WEIGHT
                     : BOOM_ERR_BINDING;
        }
        return BOOM_OK;
      },
      err_out);
}
