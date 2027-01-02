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

// Round 70 gkvgc unit tests: pure-CPU keep-map selection and env parsing,
// plus CUDA kernel checks (observation ring, scoring vs CPU reference,
// bit-exact compaction across F16/F32/Q8) when the build has CUDA and a device
// is present. The suite is quick;cpu: the GPU half self-skips without a
// device.

#include <sonicboom/nn/cuda_kv_gc.h>
#include <sonicboom/planner/graph.h>
#include <sonicboom/planner/kv_gc.h>
#include <sonicboom/planner/sonic_backend.h>
#include <sonicboom/planner/task.h>
#include <sonicboom/sx/exec.h>

#ifdef BOOM_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <span>
#include <string>
#include <vector>

using sonicboom::planner::KvDtype;
using sonicboom::planner::KvGcConfig;
using sonicboom::planner::kv_gc_config_from_env;
using sonicboom::planner::kv_gc_sanitize;
using sonicboom::planner::kv_gc_select_keep_indices;

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

bool strictly_ascending(const std::vector<uint32_t>& v) {
  for (size_t i = 1; i < v.size(); ++i)
    if (v[i] <= v[i - 1]) return false;
  return true;
}

uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

float rand_unit(uint64_t& s) {
  return float(int64_t(splitmix(s) >> 40) - (int64_t(1) << 23)) /
         float(int64_t(1) << 23);
}

// ---------------------------------------------------------------------------
// Policy tests (CPU)
// ---------------------------------------------------------------------------
void test_keep_selection_basic() {
  KvGcConfig cfg;
  cfg.enabled = true;
  cfg.budget = 64;
  cfg.n_sink = 4;
  cfg.n_young = 8;
  cfg.keep_old_ratio = 0.5f;

  const uint64_t kv_len = 64;
  const uint64_t old_len = kv_len - cfg.n_sink - cfg.n_young;  // 52
  std::vector<float> scores(old_len);
  for (uint64_t i = 0; i < old_len; ++i)
    scores[i] = static_cast<float>(i % 7) + (i == 3 ? 100.0f : 0.0f) +
                (i == 40 ? 50.0f : 0.0f);
  const auto keep = kv_gc_select_keep_indices(kv_len, scores, cfg);
  const uint64_t k = static_cast<uint64_t>(std::floor(0.5 * old_len));  // 26
  check(keep.size() == cfg.n_sink + k + cfg.n_young,
        "basic: keep count = sink + topK + young");
  check(strictly_ascending(keep), "basic: strictly ascending");

  // Sinks at the front.
  for (uint64_t i = 0; i < cfg.n_sink; ++i)
    check(keep[i] == i, "basic: sink slot kept");
  // Young at the tail.
  for (uint64_t i = 0; i < cfg.n_young; ++i)
    check(keep[keep.size() - 1 - i] == kv_len - 1 - i,
          "basic: young slot kept");
  // Highest two old scores must be present.
  auto has = [&](uint32_t v) {
    return std::find(keep.begin(), keep.end(), v) != keep.end();
  };
  check(has(static_cast<uint32_t>(cfg.n_sink + 3)),
        "basic: top old score kept");
  check(has(static_cast<uint32_t>(cfg.n_sink + 40)),
        "basic: second old score kept");
  check(!has(static_cast<uint32_t>(cfg.n_sink + 0)),
        "basic: lowest old score evicted");

  // Every old slot is either in its index score set or evicted by ranking.
  std::set<uint32_t> kept(keep.begin(), keep.end());
  check(kept.size() == keep.size(), "basic: no duplicates");
}

void test_keep_selection_ties_and_determinism() {
  KvGcConfig cfg;
  cfg.n_sink = 2;
  cfg.n_young = 2;
  cfg.keep_old_ratio = 0.5f;
  const uint64_t kv_len = 16;  // old_len = 12, k = 6
  std::vector<float> scores(12, 1.0f);  // all tied
  const auto keep = kv_gc_select_keep_indices(kv_len, scores, cfg);
  check(keep.size() == 10, "ties: keep count");
  check(strictly_ascending(keep), "ties: ascending");
  // Top-K with ties broken by smaller index: old indices 0..5 kept.
  check(keep[0] == 0 && keep[1] == 1, "ties: sinks");
  for (uint64_t i = 0; i < 6; ++i)
    check(keep[2 + i] == cfg.n_sink + i,
          "ties: smaller old index wins the tie");
  check(keep[8] == 14 && keep[9] == 15, "ties: young");
  // Same inputs -> identical output.
  const auto keep2 = kv_gc_select_keep_indices(kv_len, scores, cfg);
  check(keep == keep2, "ties: deterministic");

  // NaN scores sort to the bottom, finite scores win.
  std::vector<float> nan_scores(12, NAN);
  nan_scores[11] = 0.5f;
  nan_scores[7] = 0.25f;
  const auto keep_nan = kv_gc_select_keep_indices(kv_len, nan_scores, cfg);
  auto has = [&](uint32_t v) {
    return std::find(keep_nan.begin(), keep_nan.end(), v) != keep_nan.end();
  };
  check(keep_nan.size() == 10, "nan: keep count");
  check(has(cfg.n_sink + 11) && has(cfg.n_sink + 7),
        "nan: finite scores preferred over NaN");
  check(strictly_ascending(keep_nan), "nan: ascending");
}

void test_keep_selection_edges() {
  KvGcConfig cfg;
  cfg.n_sink = 4;
  cfg.n_young = 8;
  std::vector<float> scores(64, 0.0f);

  check(kv_gc_select_keep_indices(12, std::span<const float>(scores).first(0),
                                  cfg)
            .empty(),
        "edge: kv_len == sink + young -> empty");
  check(kv_gc_select_keep_indices(13, std::span<const float>(scores).first(0),
                                  cfg)
            .empty(),
        "edge: kv_len == sink + young + 1 -> empty");
  // kv_len = sink + young + 2 -> old_len = 2, k = 1.
  scores[0] = 0.0f;
  scores[1] = 1.0f;
  const auto keep =
      kv_gc_select_keep_indices(14, std::span<const float>(scores).first(2), cfg);
  check(keep.size() == cfg.n_sink + 1 + cfg.n_young, "edge: minimal keep");
  check(strictly_ascending(keep), "edge: minimal ascending");
  check(keep[cfg.n_sink] == cfg.n_sink + 1,
        "edge: minimal keeps higher-scoring old slot");

  // Short old_scores span returns empty.
  check(kv_gc_select_keep_indices(64, std::span<const float>(scores).first(3),
                                  cfg)
            .empty(),
        "edge: short score span -> empty");

  // keep_old_ratio clamped to [0.1, 0.9].
  cfg.keep_old_ratio = 0.0f;
  const uint64_t kv_len = 104;  // old_len = 92
  std::vector<float> s(92, 0.0f);
  auto keep_low = kv_gc_select_keep_indices(kv_len, s, cfg);
  check(keep_low.size() == cfg.n_sink + 9 + cfg.n_young,
        "edge: ratio clamps to 0.1 (floor(0.1*92)=9)");
  cfg.keep_old_ratio = 5.0f;
  auto keep_high = kv_gc_select_keep_indices(kv_len, s, cfg);
  const uint64_t k_high = static_cast<uint64_t>(
      std::floor(static_cast<double>(0.9f) * 92.0));
  check(keep_high.size() == cfg.n_sink + k_high + cfg.n_young,
        "edge: ratio clamps to 0.9");

  // Zero sink/young allowed.
  KvGcConfig z;
  z.n_sink = 0;
  z.n_young = 0;
  z.keep_old_ratio = 0.5f;
  std::vector<float> zs(10);
  for (int i = 0; i < 10; ++i) zs[i] = float(i);
  const auto zk = kv_gc_select_keep_indices(10, zs, z);
  check(zk.size() == 5, "edge: zero sink/young keep count");
  check(strictly_ascending(zk), "edge: zero sink/young ascending");
  check(zk.back() == 9 && zk.front() == 5, "edge: zero sink/young top-5");
}

void test_sanitize_and_env() {
  KvGcConfig cfg;
  cfg.n_sink = 4;
  cfg.n_young = 256;
  cfg.budget = 10;
  kv_gc_sanitize(cfg);
  check(cfg.budget == 4 + 256 + 16, "sanitize: budget floor");
  cfg.keep_old_ratio = 0.01f;
  kv_gc_sanitize(cfg);
  check(cfg.keep_old_ratio >= 0.1f - 1e-6f, "sanitize: ratio low clamp");
  cfg.keep_old_ratio = 2.0f;
  kv_gc_sanitize(cfg);
  check(cfg.keep_old_ratio <= 0.9f + 1e-6f, "sanitize: ratio high clamp");
  cfg.obs_window = 0;
  kv_gc_sanitize(cfg);
  check(cfg.obs_window == 1, "sanitize: obs zero clamp");

  // Clean environment -> disabled defaults.
  for (const char* n :
       {"SONICBOOM_KV_GC", "SONICBOOM_KV_GC_BUDGET", "SONICBOOM_KV_GC_SINK",
        "SONICBOOM_KV_GC_YOUNG", "SONICBOOM_KV_GC_OBS", "SONICBOOM_KV_GC_KEEP"})
    unsetenv(n);
  KvGcConfig d = kv_gc_config_from_env();
  check(!d.enabled, "env: disabled by default");
  check(d.budget == 1024 && d.n_sink == 4 && d.n_young == 256 &&
            d.obs_window == 32 && std::fabs(d.keep_old_ratio - 0.5f) < 1e-6f,
        "env: default values");

  setenv("SONICBOOM_KV_GC", "true", 1);
  setenv("SONICBOOM_KV_GC_BUDGET", "2048", 1);
  setenv("SONICBOOM_KV_GC_SINK", "8", 1);
  setenv("SONICBOOM_KV_GC_YOUNG", "128", 1);
  setenv("SONICBOOM_KV_GC_OBS", "16", 1);
  setenv("SONICBOOM_KV_GC_KEEP", "0.7", 1);
  KvGcConfig e = kv_gc_config_from_env();
  check(e.enabled, "env: true enables");
  check(e.budget == 2048 && e.n_sink == 8 && e.n_young == 128 &&
            e.obs_window == 16 && std::fabs(e.keep_old_ratio - 0.7f) < 1e-5f,
        "env: parsed values");

  setenv("SONICBOOM_KV_GC", "ON", 1);
  setenv("SONICBOOM_KV_GC_KEEP", "9", 1);
  setenv("SONICBOOM_KV_GC_BUDGET", "12", 1);
  KvGcConfig c = kv_gc_config_from_env();
  check(c.enabled, "env: ON enables");
  check(c.keep_old_ratio <= 0.9f + 1e-6f, "env: keep high clamp");
  check(c.budget == 8 + 128 + 16, "env: budget floor after parse");

  setenv("SONICBOOM_KV_GC", "off", 1);
  setenv("SONICBOOM_KV_GC_BUDGET", "banana", 1);
  KvGcConfig b = kv_gc_config_from_env();
  check(!b.enabled, "env: off disables");
  check(b.budget == 1024, "env: invalid budget keeps default");

  for (const char* n :
       {"SONICBOOM_KV_GC", "SONICBOOM_KV_GC_BUDGET", "SONICBOOM_KV_GC_SINK",
        "SONICBOOM_KV_GC_YOUNG", "SONICBOOM_KV_GC_OBS", "SONICBOOM_KV_GC_KEEP"})
    unsetenv(n);
}

// ---------------------------------------------------------------------------
// CPU SonicBackend gkvgc tests
// ---------------------------------------------------------------------------
namespace sbplanner = sonicboom::planner;
namespace sbmodel = sonicboom::model;
namespace sx = sonicboom::sx;

sbmodel::Gemma4Model make_cpu_model(uint32_t layers, uint32_t nq, uint32_t nkv,
                                    uint32_t hd, uint64_t swa,
                                    float rope_base,
                                    std::vector<bool> pattern = {}) {
  sbmodel::Gemma4Model m;
  m.config.block_count = layers;
  m.config.shared_kv_layers = 0;
  m.config.head_count = nq;
  m.config.head_count_kv = nkv;
  m.config.head_dim_global = hd;
  m.config.head_dim_swa = hd;
  m.config.sliding_window = swa;
  m.config.rope_base = rope_base;
  m.config.rope_base_swa = rope_base;
  m.config.sliding_window_pattern = std::move(pattern);
  return m;
}

sx::Attribute attr_i(const char* name, int64_t v) {
  return sx::Attribute{name, v};
}

sx::Bytes fbytes(const std::vector<float>& v) {
  sx::Bytes b(v.size() * sizeof(float));
  if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
  return b;
}

sx::Bytes i64bytes(int64_t v) {
  sx::Bytes b(sizeof(int64_t));
  std::memcpy(b.data(), &v, sizeof(int64_t));
  return b;
}

std::vector<float> read_floats(const sx::Bytes& b) {
  std::vector<float> v(b.size() / sizeof(float));
  if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
  return v;
}

bool run_node_bytes(sbplanner::SonicBackend& backend,
                    const sbplanner::Graph& g, uint32_t node_index,
                    const std::vector<sx::Bytes>& ins,
                    std::vector<sx::Bytes>& outs, const std::string& label) {
  const auto& node = g.nodes[node_index];
  sbplanner::TaskDesc task;
  task.id = sbplanner::TaskId{node_index};
  task.kind = sbplanner::TaskKind::Compute;
  task.inputs = node.inputs;
  const bool is_append = node.op == sbplanner::OpKind::KvAppend;
  if (!is_append) task.outputs = node.outputs;
  sbplanner::ComputeTaskDesc compute;
  compute.op = node.op;
  compute.graph_nodes = {node.id};
  task.payload = compute;
  std::vector<sbplanner::TensorValue> in;
  in.reserve(ins.size());
  for (const auto& b : ins) in.push_back(sbplanner::TensorValue::from_host(b));
  auto res = backend.execute(task, in);
  if (!res) {
    check(false, label + ": execute failed: " + res.error().message);
    return false;
  }
  outs.clear();
  if (is_append) {
    if (!res->empty()) {
      check(false, label + ": KvAppend returned outputs");
      return false;
    }
    return true;
  }
  if (res->empty()) {
    check(false, label + ": no output");
    return false;
  }
  for (const auto& v : *res) outs.push_back(v.host);
  return true;
}

sbplanner::Graph make_decode_graph(uint32_t nq, uint32_t nkv, uint32_t hd) {
  const uint64_t width = uint64_t(nq) * hd;
  const uint64_t row = uint64_t(nkv) * hd;
  sbplanner::Graph g;
  g.name = "cpu-gc-decode";
  auto tensor = [&](uint32_t id, std::vector<int64_t> shape, sx::DType dt,
                    uint64_t bytes, bool input, bool output,
                    const char* name) {
    sbplanner::TensorDesc t;
    t.id = sbplanner::TensorId{id};
    t.shape = std::move(shape);
    t.dtype = dt;
    t.size_bytes = bytes;
    t.is_graph_input = input;
    t.is_graph_output = output;
    t.name = name;
    g.tensors.push_back(std::move(t));
  };
  tensor(0, {int64_t(width)}, sx::DType::Float32, width * 4, true, false, "q");
  tensor(1, {int64_t(row)}, sx::DType::Float32, row * 4, true, false, "kc");
  tensor(2, {int64_t(row)}, sx::DType::Float32, row * 4, true, false, "vc");
  tensor(3, {1}, sx::DType::Int64, 8, true, false, "pos");
  tensor(4, {int64_t(width)}, sx::DType::Float32, width * 4, false, true,
         "qout");
  tensor(5, {int64_t(width)}, sx::DType::Float32, width * 4, true, false,
         "rope_x");
  tensor(6, {int64_t(width)}, sx::DType::Float32, width * 4, false, true,
         "rope_out");
  g.inputs = {sbplanner::TensorId{0}, sbplanner::TensorId{1},
              sbplanner::TensorId{2}, sbplanner::TensorId{3},
              sbplanner::TensorId{5}};
  g.outputs = {sbplanner::TensorId{4}, sbplanner::TensorId{6}};

  auto node = [&](uint32_t id, sbplanner::OpKind op, std::vector<uint32_t> in,
                  uint32_t out, std::vector<sx::Attribute> attrs,
                  const char* name) {
    sbplanner::GraphNodeDesc n;
    n.id = sbplanner::GraphNodeId{id};
    n.op = op;
    for (uint32_t i : in) n.inputs.push_back(sbplanner::TensorId{i});
    n.outputs.push_back(sbplanner::TensorId{out});
    n.attributes = std::move(attrs);
    n.name = name;
    g.nodes.push_back(std::move(n));
  };
  node(0, sbplanner::OpKind::Rope, {5, 3}, 6, {attr_i("layer", 0)}, "rope0");
  node(1, sbplanner::OpKind::Attention, {0, 1, 2, 3}, 4,
       {attr_i("layer", 0)}, "attn0");
  return g;
}

sbplanner::Graph make_prefill_graph(uint32_t nq, uint32_t nkv, uint32_t hd,
                                    uint64_t n) {
  const uint64_t width = uint64_t(nq) * hd;
  const uint64_t row = uint64_t(nkv) * hd;
  sbplanner::Graph g;
  g.name = "cpu-gc-prefill";
  auto tensor = [&](uint32_t id, std::vector<int64_t> shape, sx::DType dt,
                    uint64_t bytes, bool input, bool output,
                    const char* name) {
    sbplanner::TensorDesc t;
    t.id = sbplanner::TensorId{id};
    t.shape = std::move(shape);
    t.dtype = dt;
    t.size_bytes = bytes;
    t.is_graph_input = input;
    t.is_graph_output = output;
    t.name = name;
    g.tensors.push_back(std::move(t));
  };
  tensor(0, {int64_t(n), int64_t(width)}, sx::DType::Float32, n * width * 4,
         true, false, "fq");
  tensor(1, {int64_t(n), int64_t(row)}, sx::DType::Float32, n * row * 4, true,
         false, "fk");
  tensor(2, {int64_t(n), int64_t(row)}, sx::DType::Float32, n * row * 4, true,
         false, "fv");
  tensor(3, {1}, sx::DType::Int64, 8, true, false, "start");
  tensor(4, {int64_t(n), int64_t(width)}, sx::DType::Float32, n * width * 4,
         false, true, "fout");
  tensor(5, {1}, sx::DType::Float32, 4, false, true, "kv_dummy");
  g.inputs = {sbplanner::TensorId{0}, sbplanner::TensorId{1},
              sbplanner::TensorId{2}, sbplanner::TensorId{3}};
  g.outputs = {sbplanner::TensorId{4}};

  auto node = [&](uint32_t id, sbplanner::OpKind op, std::vector<uint32_t> in,
                  uint32_t out, std::vector<sx::Attribute> attrs,
                  const char* name) {
    sbplanner::GraphNodeDesc n;
    n.id = sbplanner::GraphNodeId{id};
    n.op = op;
    for (uint32_t i : in) n.inputs.push_back(sbplanner::TensorId{i});
    n.outputs.push_back(sbplanner::TensorId{out});
    n.attributes = std::move(attrs);
    n.name = name;
    g.nodes.push_back(std::move(n));
  };
  node(0, sbplanner::OpKind::FlashAttention, {0, 1, 2, 3}, 4,
       {attr_i("layer", 0), attr_i("batch", int64_t(n)),
        attr_i("kv_source_layer", 0)},
       "fattn0");
  node(1, sbplanner::OpKind::KvAppend, {1, 2, 3}, 5,
       {attr_i("layer", 0), attr_i("batch", int64_t(n))}, "kv_append0");
  return g;
}

void test_cpu_backend_gc_cache_bounds_and_strict() {
  auto m = make_cpu_model(2, 2, 1, 4, 8, 10000.0f, {false, true});
  sbplanner::Graph g;
  KvGcConfig strict_cfg;  // enabled == false: strict mode
  sbplanner::SonicBackend strict(m, g, 64, &strict_cfg);
  check(!strict.kv_gc_enabled(), "cpu strict: disabled");
  check(strict.kv_cache_slots(0) == 64, "cpu strict: global slots = n_ctx");
  check(strict.kv_cache_slots(1) == 8, "cpu strict: swa slots = window");
  const uint64_t strict_bytes = (64 + 8) * 2 * 1 * 4 * sizeof(float);
  check(strict.kv_cache_bytes() == strict_bytes,
        "cpu strict: cache bytes exact");
  check(strict.kv_gc_stats().gc_cycles == 0 &&
            strict.kv_gc_stats().current_kv_len == 0 &&
            strict.kv_gc_kv_len() == 0 && strict.kv_gc_total_ms() == 0.0,
        "cpu strict: zero gc stats");
  check(strict.kv_gc_begin(123, 1), "cpu strict: begin is no-op true");
  strict.kv_gc_commit_rows(1, 124);
  check(strict.kv_gc_kv_len() == 0 &&
            strict.kv_gc_stats().logical_pos == 0,
        "cpu strict: commit is no-op");

  KvGcConfig gc;
  gc.enabled = true;
  gc.budget = 32;
  gc.n_sink = 4;
  gc.n_young = 4;
  gc.obs_window = 2;
  gc.keep_old_ratio = 0.5f;
  sbplanner::SonicBackend bounded(m, g, 64, &gc);
  check(bounded.kv_gc_enabled(), "cpu gc: enabled");
  check(bounded.kv_cache_slots(0) == 32,
        "cpu gc: global slots capped to budget");
  check(bounded.kv_cache_slots(1) == 8, "cpu gc: swa slots unchanged");
  check(bounded.kv_gc_config().enabled && bounded.kv_gc_config().budget == 32,
        "cpu gc: sanitized config reported");
  const uint64_t gc_bytes = (32 + 8) * 2 * 1 * 4 * sizeof(float);
  check(bounded.kv_cache_bytes() == gc_bytes,
        "cpu gc: bounded cache bytes");
  check(bounded.kv_cache_bytes() < strict.kv_cache_bytes(),
        "cpu gc: cache smaller than strict");

  sbplanner::SonicBackend small(m, g, 16, &gc);
  check(small.kv_cache_slots(0) == 16,
        "cpu gc: n_ctx below budget bounds slots");

  bounded.set_kv_gc(strict_cfg);
  check(!bounded.kv_gc_enabled(), "cpu set_kv_gc: disabled clears state");
  check(bounded.kv_cache_slots(0) == 64,
        "cpu set_kv_gc: strict rebuilds n_ctx slots");
}

void test_cpu_backend_gc_compaction_and_rope() {
  const uint32_t nq = 2, nkv = 1, hd = 4;
  const uint64_t width = uint64_t(nq) * hd;
  const uint64_t row = uint64_t(nkv) * hd;
  auto m = make_cpu_model(1, nq, nkv, hd, 0, 10000.0f);
  auto g = make_decode_graph(nq, nkv, hd);
  KvGcConfig cfg;
  cfg.enabled = true;
  cfg.budget = 32;
  cfg.n_sink = 4;
  cfg.n_young = 4;
  cfg.obs_window = 2;
  cfg.keep_old_ratio = 0.5f;
  sbplanner::SonicBackend b(m, g, 64, &cfg);
  check(b.kv_cache_slots(0) == 32, "cpu gc decode: bounded slots");

  std::vector<sx::Bytes> outs;
  bool all_ok = true;
  auto make_q = [&]() {
    std::vector<float> q(width, 0.0f);
    q[0] = 1.0f;  // head 0 e0; head 1 zero
    return q;
  };
  for (int t = 0; t < 32; ++t) {
    if (!b.kv_gc_begin(uint64_t(t), 1)) {
      check(false, "cpu gc decode: begin before budget");
      all_ok = false;
      break;
    }
    std::vector<float> kv(row, 0.0f), vv(row, 0.0f);
    kv[0] = float(t);
    for (uint32_t d = 0; d < row; ++d) vv[d] = float(100 * (d + 1) + t);
    if (!run_node_bytes(b, g, 1,
                        {fbytes(make_q()), fbytes(kv), fbytes(vv),
                         i64bytes(t)},
                        outs, "cpu gc decode step")) {
      all_ok = false;
      break;
    }
    b.kv_gc_commit_rows(1, uint64_t(t) + 1);
  }
  check(all_ok, "cpu gc decode: 32 steps executed");
  check(b.kv_gc_stats().gc_cycles == 0, "cpu gc decode: no GC before budget");
  check(b.kv_gc_kv_len() == 32 && b.kv_gc_stats().current_kv_len == 32 &&
            b.kv_gc_stats().logical_pos == 32,
        "cpu gc decode: kv_len 32 logical 32");

  const auto pre_k =
      std::vector<float>(b.kv_cache_k(0).begin(), b.kv_cache_k(0).end());
  const auto pre_v =
      std::vector<float>(b.kv_cache_v(0).begin(), b.kv_cache_v(0).end());
  check(pre_k.size() == 32 * row && pre_v.size() == 32 * row,
        "cpu gc decode: cache size");
  bool pre_exact = true;
  for (int t = 0; t < 32; ++t) {
    for (uint32_t d = 0; d < row; ++d) {
      if (pre_k[size_t(t) * row + d] != (d == 0 ? float(t) : 0.0f))
        pre_exact = false;
      if (pre_v[size_t(t) * row + d] != float(100 * (d + 1) + t))
        pre_exact = false;
    }
  }
  check(pre_exact, "cpu gc decode: appended rows match inputs");

  // Step 32 fills the budget: collection runs before the step, keeping sinks
  // 0..3, top-12 old slots 16..27 (monotonic recent-query attention mass) and
  // young 28..31.
  check(b.kv_gc_begin(32, 1), "cpu gc decode: begin at budget triggers GC");
  check(b.kv_gc_stats().gc_cycles == 1, "cpu gc decode: one gc cycle");
  check(b.kv_gc_stats().evicted_tokens == 12,
        "cpu gc decode: evicted 12 tokens");
  check(b.kv_gc_kv_len() == 20 && b.kv_gc_stats().current_kv_len == 20,
        "cpu gc decode: compacted kv_len 20");
  check(b.kv_gc_stats().logical_pos == 32,
        "cpu gc decode: logical pos stays 32");
  std::vector<uint32_t> keep = {0, 1, 2, 3};
  for (uint32_t i = 16; i <= 27; ++i) keep.push_back(i);
  for (uint32_t i = 28; i < 32; ++i) keep.push_back(i);
  check(keep.size() == 20, "cpu gc decode: expected keep map size");
  const auto post_k = b.kv_cache_k(0);
  const auto post_v = b.kv_cache_v(0);
  bool compact_exact = true;
  for (size_t i = 0; i < keep.size(); ++i) {
    for (uint32_t d = 0; d < row; ++d) {
      if (post_k[i * row + d] != pre_k[size_t(keep[i]) * row + d])
        compact_exact = false;
      if (post_v[i * row + d] != pre_v[size_t(keep[i]) * row + d])
        compact_exact = false;
    }
  }
  check(compact_exact, "cpu gc decode: in-place compaction exact");
  check(std::isfinite(b.kv_gc_total_ms()) && b.kv_gc_total_ms() >= 0.0,
        "cpu gc decode: gc timing recorded");

  // Logical position 32 while kv_len is 20: append lands at physical row 20,
  // not at 32 % 32 == 0 (the sink row).
  {
    std::vector<float> kv(row, 0.0f), vv(row, 0.0f);
    kv[0] = 32.0f;
    for (uint32_t d = 0; d < row; ++d) vv[d] = float(100 * (d + 1) + 32);
    check(run_node_bytes(b, g, 1,
                         {fbytes(make_q()), fbytes(kv), fbytes(vv),
                          i64bytes(32)},
                         outs, "cpu gc decode step32"),
          "cpu gc decode: step 32 executes");
    b.kv_gc_commit_rows(1, 33);
  }
  check(b.kv_gc_kv_len() == 21 &&
            b.kv_gc_stats().current_kv_len == 21 &&
            b.kv_gc_stats().logical_pos == 33,
        "cpu gc decode: commit advances physical kv_len to 21");
  bool slot_ok = true;
  for (uint32_t d = 0; d < row; ++d) {
    if (b.kv_cache_k(0)[d] != (d == 0 ? 0.0f : 0.0f)) slot_ok = false;
    if (b.kv_cache_v(0)[d] != float(100 * (d + 1) + 0)) slot_ok = false;
    if (b.kv_cache_k(0)[20 * row + d] != (d == 0 ? 32.0f : 0.0f))
      slot_ok = false;
    if (b.kv_cache_v(0)[20 * row + d] != float(100 * (d + 1) + 32))
      slot_ok = false;
  }
  check(slot_ok, "cpu gc decode: physical append preserves sink row");

  // RoPE still rotates by the logical position (33), independent of kv_len.
  {
    std::vector<float> rx(width, 0.0f);
    for (uint32_t h = 0; h < nq; ++h) {
      rx[h * hd + 0] = 1.0f;
      rx[h * hd + 1] = 1.0f;
    }
    check(run_node_bytes(b, g, 0, {fbytes(rx), i64bytes(33)}, outs,
                         "cpu gc rope"),
          "cpu gc: rope node executes");
    const auto r = read_floats(outs[0]);
    const double th0 = 33.0;
    const double th1 = 33.0 * std::exp(-0.5 * std::log(10000.0));
    bool rope_ok = r.size() == width;
    for (uint32_t h = 0; h < nq && rope_ok; ++h) {
      rope_ok = rope_ok &&
                std::fabs(r[h * hd + 0] - float(std::cos(th0))) < 1e-5f &&
                std::fabs(r[h * hd + 1] - float(std::cos(th1))) < 1e-5f &&
                std::fabs(r[h * hd + 2] - float(std::sin(th0))) < 1e-5f &&
                std::fabs(r[h * hd + 3] - float(std::sin(th1))) < 1e-5f;
    }
    check(rope_ok, "cpu gc: RoPE uses logical pos independent of kv_len");
  }

  b.kv_gc_reset_request();
  check(b.kv_gc_kv_len() == 0 && b.kv_gc_stats().gc_cycles == 0 &&
            b.kv_gc_stats().evicted_tokens == 0 &&
            b.kv_gc_stats().logical_pos == 0 && b.kv_gc_total_ms() == 0.0,
        "cpu gc: reset_request clears state");
}

void test_cpu_backend_gc_prefill_chunks() {
  const uint32_t nq = 2, nkv = 1, hd = 4;
  const uint64_t width = uint64_t(nq) * hd;
  const uint64_t row = uint64_t(nkv) * hd;
  auto m = make_cpu_model(1, nq, nkv, hd, 0, 10000.0f);

  auto make_inputs = [&](uint64_t first, uint64_t n,
                         std::vector<sx::Bytes>& in) {
    std::vector<float> q(n * width, 0.0f), k(n * row, 0.0f),
        v(n * row, 0.0f);
    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t pos = first + r;
      for (uint32_t h = 0; h < nq; ++h)
        for (uint32_t d = 0; d < hd; ++d)
          q[r * width + h * hd + d] = 0.2f * float((pos + 1) * (h + 1)) -
                                      0.05f * float(d);
      for (uint32_t d = 0; d < row; ++d) {
        k[r * row + d] = 0.1f * float((pos + 2) * (d + 1)) - 0.2f;
        v[r * row + d] = 0.3f * float((pos + 1) * (d + 2)) - 0.1f;
      }
    }
    in.clear();
    in.push_back(fbytes(q));
    in.push_back(fbytes(k));
    in.push_back(fbytes(v));
  };

  // Strict reference: one 4-row FlashAttention over the full prompt.
  std::vector<sx::Bytes> full_in;
  make_inputs(0, 4, full_in);
  sbplanner::Graph gfull = make_prefill_graph(nq, nkv, hd, 4);
  KvGcConfig strict_cfg;
  sbplanner::SonicBackend strict(m, gfull, 64, &strict_cfg);
  std::vector<sx::Bytes> outs;
  check(run_node_bytes(strict, gfull, 0,
                       {full_in[0], full_in[1], full_in[2], i64bytes(0)},
                       outs, "cpu gc prefill strict reference"),
        "cpu gc prefill: strict reference executes");
  const auto ref = read_floats(outs[0]);
  check(ref.size() == 4 * width, "cpu gc prefill: reference size");

  // GC backend: two 2-row chunks with deferred KvAppend between them.
  KvGcConfig cfg;
  cfg.enabled = true;
  cfg.budget = 32;
  cfg.n_sink = 4;
  cfg.n_young = 4;
  cfg.obs_window = 2;
  cfg.keep_old_ratio = 0.5f;
  sbplanner::Graph g2 = make_prefill_graph(nq, nkv, hd, 2);
  sbplanner::SonicBackend gc(m, g2, 64, &cfg);
  std::vector<float> got(4 * width, 0.0f);
  bool ok = true;
  for (uint64_t chunk = 0; chunk < 2 && ok; ++chunk) {
    const uint64_t first = chunk * 2;
    std::vector<sx::Bytes> in;
    make_inputs(first, 2, in);
    if (!gc.kv_gc_begin(first, 2)) {
      check(false, "cpu gc prefill: begin");
      ok = false;
      break;
    }
    std::vector<sx::Bytes> fo;
    if (!run_node_bytes(gc, g2, 0,
                        {in[0], in[1], in[2], i64bytes(int64_t(first))}, fo,
                        "cpu gc prefill flash")) {
      ok = false;
      break;
    }
    const auto part = read_floats(fo[0]);
    if (part.size() != 2 * width) {
      check(false, "cpu gc prefill: chunk output size");
      ok = false;
      break;
    }
    std::copy(part.begin(), part.end(), got.begin() + first * width);
    if (!run_node_bytes(gc, g2, 1,
                        {in[1], in[2], i64bytes(int64_t(first))}, outs,
                        "cpu gc prefill append")) {
      ok = false;
      break;
    }
    gc.kv_gc_commit_rows(2, first + 2);
  }
  check(ok, "cpu gc prefill: chunked execution succeeds");
  check(gc.kv_gc_kv_len() == 4 && gc.kv_gc_stats().logical_pos == 4 &&
            gc.kv_gc_stats().gc_cycles == 0,
        "cpu gc prefill: packed cache and logical pos");
  float max_err = 0.0f;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i)
    max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
  check(max_err < 1e-6f,
        "cpu gc prefill: prior-cache + chunk attention matches full SDPA "
        "(max_err " +
            std::to_string(max_err) + ")");
}

#ifdef BOOM_TEST_CUDA

// ---------------------------------------------------------------------------
// CUDA kernel tests
// ---------------------------------------------------------------------------
float half_bits_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1f;
  const uint32_t man = h & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (man != 0) {
      uint32_t m = man;
      int e = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3ffu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    } else {
      out = sign;
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (man << 13);
  } else {
    out = sign | ((exp + 112) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

struct DtypeLayout {
  uint64_t head_dim = 0;
  uint64_t n_heads_kv = 0;
  KvDtype dtype = KvDtype::F32;
  uint64_t head_row_bytes = 0;
  uint64_t slot_bytes = 0;
};

DtypeLayout make_layout(KvDtype dtype, uint64_t head_dim, uint64_t n_heads_kv) {
  DtypeLayout l;
  l.dtype = dtype;
  l.head_dim = head_dim;
  l.n_heads_kv = n_heads_kv;
  l.head_row_bytes = sonicboom::planner::kv_row_bytes(dtype, head_dim);
  l.slot_bytes = l.head_row_bytes * n_heads_kv;
  return l;
}

float k_value(const DtypeLayout& l, const uint8_t* base, uint64_t s, uint64_t h,
              uint64_t d) {
  const uint8_t* row = base + s * l.slot_bytes + h * l.head_row_bytes;
  switch (l.dtype) {
    case KvDtype::F32: {
      float v;
      std::memcpy(&v, row + d * 4, 4);
      return v;
    }
    case KvDtype::F16: {
      uint16_t hb;
      std::memcpy(&hb, row + d * 2, 2);
      return half_bits_to_float(hb);
    }
    case KvDtype::Q8: {
      const int8_t q = static_cast<int8_t>(row[d]);
      float scale;
      std::memcpy(&scale, row + l.head_dim, 4);
      return static_cast<float>(q) * scale;
    }
  }
  return 0.0f;
}

std::vector<float> cpu_scores(const DtypeLayout& l,
                              const std::vector<uint8_t>& k_bytes,
                              const std::vector<float>& obs, uint64_t kv_len,
                              uint64_t n_sink, uint64_t n_young, uint32_t n_obs,
                              uint32_t n_heads_q, float scale) {
  const uint64_t old_len = kv_len - n_sink - n_young;
  std::vector<double> acc(old_len, 0.0);
  const uint32_t group = n_heads_q / static_cast<uint32_t>(l.n_heads_kv);
  for (uint32_t w = 0; w < n_obs; ++w) {
    for (uint32_t hq = 0; hq < n_heads_q; ++hq) {
      const uint32_t hkv = hq / group;
      const float* q = obs.data() + (uint64_t(w) * n_heads_q + hq) * l.head_dim;
      std::vector<double> logits(kv_len, 0.0);
      double m = -1e300;
      for (uint64_t s = 0; s < kv_len; ++s) {
        double dot = 0.0;
        for (uint64_t d = 0; d < l.head_dim; ++d)
          dot += double(q[d]) * double(k_value(l, k_bytes.data(), s, hkv, d));
        logits[s] = dot * double(scale);
        m = std::max(m, logits[s]);
      }
      double denom = 0.0;
      for (uint64_t s = 0; s < kv_len; ++s)
        denom += std::exp(logits[s] - m);
      for (uint64_t s = n_sink; s < kv_len - n_young; ++s) {
        acc[s - n_sink] += std::exp(logits[s] - m) / denom;
      }
    }
  }
  std::vector<float> out(old_len);
  for (uint64_t i = 0; i < old_len; ++i) out[i] = static_cast<float>(acc[i]);
  return out;
}

void run_score_test(KvDtype dtype, const char* name) {
  const uint64_t head_dim = 32;
  const uint32_t n_heads_q = 4;
  const uint64_t n_heads_kv = 2;
  const uint64_t kv_len = 32;
  const uint64_t n_sink = 2;
  const uint64_t n_young = 4;
  const uint32_t n_obs = 3;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const DtypeLayout l = make_layout(dtype, head_dim, n_heads_kv);

  uint64_t seed = 0x1234 + static_cast<uint64_t>(dtype);
  std::vector<uint8_t> k_bytes(kv_len * l.slot_bytes, 0);
  for (uint64_t s = 0; s < kv_len; ++s) {
    for (uint64_t h = 0; h < n_heads_kv; ++h) {
      uint8_t* row = k_bytes.data() + s * l.slot_bytes + h * l.head_row_bytes;
      if (dtype == KvDtype::F32) {
        for (uint64_t d = 0; d < head_dim; ++d) {
          float v = rand_unit(seed);
          std::memcpy(row + d * 4, &v, 4);
        }
      } else if (dtype == KvDtype::F16) {
        for (uint64_t d = 0; d < head_dim; ++d) {
          uint16_t hb = static_cast<uint16_t>(splitmix(seed) & 0xffffu);
          hb = static_cast<uint16_t>((hb & 0x83ffu) | ((8 + (hb % 14)) << 10));
          std::memcpy(row + d * 2, &hb, 2);
        }
      } else {
        float vals[32];
        float maxv = 0.0f;
        for (uint64_t d = 0; d < head_dim; ++d) {
          vals[d] = rand_unit(seed);
          maxv = std::max(maxv, std::fabs(vals[d]));
        }
        const float ks = maxv > 0 ? maxv / 127.0f : 1.0f;
        for (uint64_t d = 0; d < head_dim; ++d) {
          long qi = std::lround(vals[d] / ks);
          qi = std::clamp<long>(qi, -127, 127);
          row[d] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
        std::memcpy(row + head_dim, &ks, 4);
      }
    }
  }

  std::vector<float> obs(n_obs * n_heads_q * head_dim);
  for (float& v : obs) v = rand_unit(seed);
  const uint64_t old_len = kv_len - n_sink - n_young;
  auto ref = cpu_scores(l, k_bytes, obs, kv_len, n_sink, n_young, n_obs,
                        n_heads_q, scale);

  // Device allocation.
  void* d_k = nullptr;
  float *d_obs = nullptr, *d_scores = nullptr, *d_part = nullptr;
  const size_t part_floats =
      static_cast<size_t>(n_obs) * n_heads_q * (kv_len + old_len);
  check(cudaMalloc(&d_k, k_bytes.size()) == cudaSuccess, "cudaMalloc k");
  check(cudaMalloc(&d_obs, obs.size() * sizeof(float)) == cudaSuccess,
        "cudaMalloc obs");
  check(cudaMalloc(&d_scores, old_len * sizeof(float)) == cudaSuccess,
        "cudaMalloc scores");
  check(cudaMalloc(&d_part, part_floats * sizeof(float)) == cudaSuccess,
        "cudaMalloc partial");
  cudaMemcpy(d_k, k_bytes.data(), k_bytes.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_obs, obs.data(), obs.size() * sizeof(float),
             cudaMemcpyHostToDevice);

  const bool ok = sonicboom::nn::cuda::kv_gc_score_old_dev(
      d_obs, d_k, dtype, kv_len, kv_len, n_sink, n_young, n_obs, n_heads_q,
      static_cast<uint32_t>(n_heads_kv), static_cast<uint32_t>(head_dim), scale,
      d_scores, d_part, nullptr);
  check(ok, std::string("score ") + name + ": kernel ok");
  std::vector<float> got(old_len);
  cudaMemcpy(got.data(), d_scores, old_len * sizeof(float),
             cudaMemcpyDeviceToHost);
  std::vector<float> got2(old_len);
  check(sonicboom::nn::cuda::kv_gc_score_old_dev(
            d_obs, d_k, dtype, kv_len, kv_len, n_sink, n_young, n_obs,
            n_heads_q, static_cast<uint32_t>(n_heads_kv),
            static_cast<uint32_t>(head_dim), scale, d_scores, d_part, nullptr),
        std::string("score ") + name + ": repeat ok");
  cudaMemcpy(got2.data(), d_scores, old_len * sizeof(float),
             cudaMemcpyDeviceToHost);
  check(got == got2, std::string("score ") + name + ": deterministic");

  float max_err = 0.0f;
  for (uint64_t i = 0; i < old_len; ++i)
    max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
  check(max_err < 1e-3f, std::string("score ") + name +
                             ": max_abs_err < 1e-3 (got " +
                             std::to_string(max_err) + ")");

  cudaFree(d_k);
  cudaFree(d_obs);
  cudaFree(d_scores);
  cudaFree(d_part);
}

void run_compact_test(KvDtype dtype, uint64_t n_heads_kv, const char* name) {
  const uint64_t head_dim = 32;
  const uint64_t n_slots = 16;
  const uint64_t new_len = 7;
  const DtypeLayout l = make_layout(dtype, head_dim, n_heads_kv);

  uint64_t seed = 0x777 + static_cast<uint64_t>(dtype) + n_heads_kv;
  std::vector<uint8_t> src(n_slots * l.slot_bytes);
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = static_cast<uint8_t>(splitmix(seed) & 0xffu);
  const std::vector<uint32_t> keep = {0, 2, 3, 5, 9, 12, 15};

  void *d_buf = nullptr, *d_scratch = nullptr;
  uint32_t* d_keep = nullptr;
  check(cudaMalloc(&d_buf, src.size()) == cudaSuccess, "compact cudaMalloc");
  check(cudaMalloc(&d_scratch, src.size()) == cudaSuccess,
        "compact cudaMalloc scratch");
  check(cudaMalloc(&d_keep, keep.size() * sizeof(uint32_t)) == cudaSuccess,
        "compact cudaMalloc keep");
  cudaMemcpy(d_buf, src.data(), src.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_keep, keep.data(), keep.size() * sizeof(uint32_t),
             cudaMemcpyHostToDevice);
  const bool ok = sonicboom::nn::cuda::kv_gc_compact_rows_dev(
      d_buf, d_scratch, d_keep, new_len, l.slot_bytes, nullptr);
  check(ok, std::string("compact ") + name + ": kernel ok");
  std::vector<uint8_t> got(src.size(), 0);
  cudaMemcpy(got.data(), d_buf, got.size(), cudaMemcpyDeviceToHost);

  bool exact = true;
  for (uint64_t r = 0; r < new_len; ++r) {
    const uint8_t* want = src.data() + keep[r] * l.slot_bytes;
    const uint8_t* have = got.data() + r * l.slot_bytes;
    if (std::memcmp(want, have, l.slot_bytes) != 0) exact = false;
  }
  check(exact, std::string("compact ") + name + ": bit-exact");
  cudaFree(d_buf);
  cudaFree(d_scratch);
  cudaFree(d_keep);
}

void run_record_test() {
  const uint32_t obs_window = 8;
  const uint32_t row_elems = 16;
  const uint32_t rows = 5;
  std::vector<float> q(rows * row_elems);
  for (uint32_t i = 0; i < q.size(); ++i)
    q[i] = static_cast<float>(i) + 0.5f;
  std::vector<float> obs_init(obs_window * row_elems, -1.0f);

  float* d_obs = nullptr;
  float* d_q = nullptr;
  uint64_t* d_pos = nullptr;
  const uint64_t start_pos = 30;  // 30 % 8 = 6, wraps
  check(cudaMalloc(&d_obs, obs_init.size() * sizeof(float)) == cudaSuccess,
        "record cudaMalloc obs");
  check(cudaMalloc(&d_q, q.size() * sizeof(float)) == cudaSuccess,
        "record cudaMalloc q");
  check(cudaMalloc(&d_pos, sizeof(uint64_t)) == cudaSuccess,
        "record cudaMalloc pos");
  cudaMemcpy(d_obs, obs_init.data(), obs_init.size() * sizeof(float),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_pos, &start_pos, sizeof(uint64_t), cudaMemcpyHostToDevice);
  const bool ok = sonicboom::nn::cuda::kv_gc_record_q_rows_dev(
      d_obs, d_q, d_pos, rows, obs_window, row_elems, nullptr);
  check(ok, "record q rows: kernel ok");
  std::vector<float> got(obs_init.size());
  cudaMemcpy(got.data(), d_obs, got.size() * sizeof(float),
             cudaMemcpyDeviceToHost);
  bool exact = true;
  for (uint32_t r = 0; r < rows; ++r) {
    const uint64_t slot = (start_pos + r) % obs_window;
    for (uint32_t c = 0; c < row_elems; ++c) {
      if (got[slot * row_elems + c] != q[r * row_elems + c]) exact = false;
    }
  }
  check(exact, "record q rows: ring slots and wrap");
  cudaFree(d_obs);
  cudaFree(d_q);
  cudaFree(d_pos);
}

void test_cuda_kernels() {
  int devs = 0;
  if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) {
    std::printf("gkvgc: no CUDA device, GPU subtests skipped\n");
    return;
  }
  run_record_test();
  run_score_test(KvDtype::F32, "f32");
  run_score_test(KvDtype::F16, "f16");
  run_score_test(KvDtype::Q8, "q8");
  run_compact_test(KvDtype::F32, 2, "f32");
  run_compact_test(KvDtype::F16, 2, "f16");
  run_compact_test(KvDtype::Q8, 4, "q8-vec");
  run_compact_test(KvDtype::Q8, 1, "q8-byte");
}

#endif  // BOOM_TEST_CUDA

}  // namespace

int main() {
  test_keep_selection_basic();
  test_keep_selection_ties_and_determinism();
  test_keep_selection_edges();
  test_sanitize_and_env();
  test_cpu_backend_gc_cache_bounds_and_strict();
  test_cpu_backend_gc_compaction_and_rope();
  test_cpu_backend_gc_prefill_chunks();
#ifdef BOOM_TEST_CUDA
  test_cuda_kernels();
#else
  std::printf("gkvgc: built without CUDA, GPU subtests skipped\n");
#endif
  std::printf("test_gkvgc: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
