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

#include "decision_registry.h"

#include "reduce_mode.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <utility>

namespace sonicboom::planner::decisions {

namespace {

using Key = std::pair<std::string, std::string>;

std::mutex& registry_mutex() {
  static std::mutex m;
  return m;
}

std::map<Key, Entry>& registry() {
  static std::map<Key, Entry> r;
  return r;
}

std::size_t& conflicts() {
  static std::size_t c = 0;
  return c;
}

bool& loaded() {
  static bool l = false;
  return l;
}

std::string json_escape(std::string_view in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (const char c : in) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      case '\r': out += "\\r"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

bool field_string(std::string_view line, std::string_view key,
                  std::string& out) {
  const std::string pattern = "\"" + std::string(key) + "\":\"";
  const std::size_t start = line.find(pattern);
  if (start == std::string_view::npos) return false;
  std::size_t pos = start + pattern.size();
  std::string value;
  while (pos < line.size()) {
    const char c = line[pos++];
    if (c == '\\' && pos < line.size()) {
      const char next = line[pos++];
      switch (next) {
        case 'n': value.push_back('\n'); break;
        case 't': value.push_back('\t'); break;
        case 'r': value.push_back('\r'); break;
        default: value.push_back(next); break;
      }
    } else if (c == '"') {
      out = std::move(value);
      return true;
    } else {
      value.push_back(c);
    }
  }
  return false;
}

bool field_int(std::string_view line, std::string_view key, int64_t& out) {
  const std::string pattern = "\"" + std::string(key) + "\":";
  std::size_t pos = line.find(pattern);
  if (pos == std::string_view::npos) return false;
  pos += pattern.size();
  while (pos < line.size() && line[pos] == ' ') ++pos;
  const std::string text(line.substr(pos));
  char* tail = nullptr;
  const long long value = std::strtoll(text.c_str(), &tail, 10);
  if (tail == nullptr || tail == text.c_str()) return false;
  out = int64_t(value);
  return true;
}

std::string object_json(const Entry& entry) {
  std::ostringstream os;
  os << "{\"name\":\"" << json_escape(entry.name) << "\",\"scope\":\""
     << json_escape(entry.scope) << "\",\"value\":\""
     << json_escape(entry.value) << "\",\"source\":\""
     << source_name(entry.source) << "\",\"env\":\"" << json_escape(entry.env)
     << "\",\"inputs\":\"" << json_escape(entry.inputs)
     << "\",\"candidates\":\"" << json_escape(entry.candidates)
     << "\",\"reason\":\"" << json_escape(entry.reason)
     << "\",\"numerics\":\"" << json_escape(entry.numerics)
     << "\",\"vram_bytes\":" << entry.vram_bytes
     << ",\"tuning_ms\":" << entry.tuning_ms << "}";
  return os.str();
}

std::string registry_path() {
  return (std::filesystem::path(decision_cache_root()) / device_identity() /
          "decisions.jsonl")
      .string();
}

void persist_locked() {
  const std::string file = registry_path();
  std::error_code ec;
  std::filesystem::create_directories(
      std::filesystem::path(file).parent_path(), ec);
  if (ec) return;
  std::ostringstream os;
  os << "{\"version\":1,\"device\":\"" << json_escape(device_identity())
     << "\"}\n";
  for (const auto& [key, entry] : registry()) os << object_json(entry) << '\n';
  const std::string tmp = file + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return;
    out << os.str();
    if (!out) return;
  }
  std::filesystem::rename(tmp, file, ec);
  if (ec) {
    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
  }
}

Source parse_source(std::string_view name) {
  if (name == "env") return Source::Env;
  if (name == "cached") return Source::Cached;
  if (name == "measured") return Source::Measured;
  if (name == "verdict") return Source::Verdict;
  if (name == "skipped") return Source::Skipped;
  if (name == "application") return Source::Application;
  return Source::Default;
}

void load_persisted_locked() {
  if (loaded()) return;
  loaded() = true;
  std::ifstream in(registry_path());
  if (!in) return;
  std::string line;
  while (std::getline(in, line)) {
    Entry entry;
    if (!field_string(line, "name", entry.name) || entry.name.empty())
      continue;  // the header line
    if (!field_string(line, "scope", entry.scope)) continue;
    if (!field_string(line, "value", entry.value)) continue;
    std::string source;
    if (field_string(line, "source", source))
      entry.source = parse_source(source);
    field_string(line, "env", entry.env);
    field_string(line, "inputs", entry.inputs);
    field_string(line, "candidates", entry.candidates);
    field_string(line, "reason", entry.reason);
    field_string(line, "numerics", entry.numerics);
    field_int(line, "vram_bytes", entry.vram_bytes);
    field_int(line, "tuning_ms", entry.tuning_ms);
    entry.current = false;
    registry().emplace(Key{entry.name, entry.scope}, std::move(entry));
  }
}

void ensure_loaded_locked() { load_persisted_locked(); }

} // namespace

std::string_view source_name(Source source) {
  switch (source) {
    case Source::Default: return "default";
    case Source::Env: return "env";
    case Source::Cached: return "cached";
    case Source::Measured: return "measured";
    case Source::Verdict: return "verdict";
    case Source::Skipped: return "skipped";
    case Source::Application: return "application";
  }
  return "unknown";
}

bool record(std::string_view name, std::string_view scope,
            std::string_view value, Source source, std::string_view env) {
  Entry entry;
  entry.name = std::string(name);
  entry.scope = std::string(scope);
  entry.value = std::string(value);
  entry.source = source;
  entry.env = std::string(env);
  return record(entry);
}

bool record(const Entry& entry) {
  std::lock_guard<std::mutex> lock(registry_mutex());
  ensure_loaded_locked();
  const Key key{entry.name, entry.scope};
  const auto it = registry().find(key);
  Entry next = entry;
  next.current = true;
  if (it != registry().end()) {
    if (it->second.current) {
      if (it->second.value == next.value &&
          it->second.source == next.source &&
          it->second.env == next.env)
        return true;
      if (it->second.value == next.value) {
        // Same value, richer metadata: keep the first record (the first
        // decision wins), so the metadata that explained it is stable.
        return true;
      }
      ++conflicts();
      return false;
    }
    // A persisted entry: this process decided again and replaces it.
    it->second = std::move(next);
    persist_locked();
    return true;
  }
  registry().emplace(key, std::move(next));
  persist_locked();
  return true;
}

std::vector<Entry> snapshot() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  ensure_loaded_locked();
  std::vector<Entry> out;
  out.reserve(registry().size());
  for (const auto& [key, entry] : registry()) out.push_back(entry);
  return out;
}

std::size_t conflict_count() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  return conflicts();
}

uint64_t fingerprint() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  ensure_loaded_locked();
  if (registry().empty()) return 0;
  uint64_t h = 1469598103934665603ull;
  for (const auto& [key, entry] : registry()) {
    for (std::string_view field : {std::string_view(entry.name),
                                   std::string_view(entry.scope),
                                   std::string_view(entry.value)}) {
      for (const char c : field) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ull;
      }
      h ^= 0xff;  // field separator
      h *= 1099511628211ull;
    }
  }
  return h;
}

std::string dump_text() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  ensure_loaded_locked();
  std::ostringstream os;
  for (const auto& [key, entry] : registry()) {
    os << entry.name << ' ' << entry.scope << " = " << entry.value << " ["
       << source_name(entry.source) << ']';
    if (!entry.env.empty()) os << " env=" << entry.env;
    if (!entry.inputs.empty()) os << " inputs=\"" << entry.inputs << '"';
    if (!entry.candidates.empty())
      os << " candidates=\"" << entry.candidates << '"';
    if (!entry.reason.empty()) os << " reason=\"" << entry.reason << '"';
    if (!entry.numerics.empty()) os << " numerics=\"" << entry.numerics << '"';
    if (entry.vram_bytes > 0) os << " vram_bytes=" << entry.vram_bytes;
    if (entry.tuning_ms > 0) os << " tuning_ms=" << entry.tuning_ms;
    if (!entry.current) os << " (persisted)";
    os << '\n';
  }
  if (conflicts() > 0)
    os << conflicts() << " conflicting record(s) dropped\n";
  return os.str();
}

std::string dump_json() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  ensure_loaded_locked();
  std::ostringstream os;
  os << "{\n  \"version\": 1,\n  \"device\": \"" << json_escape(device_identity())
     << "\",\n  \"decisions\": [\n";
  bool first = true;
  for (const auto& [key, entry] : registry()) {
    if (!first) os << ",\n";
    first = false;
    os << "    " << object_json(entry);
  }
  os << "\n  ]\n}\n";
  return os.str();
}

namespace {

// One row of the T0b knob table (docs/decision-registry.md). `fallback` is
// the value the runtime uses with the variable unset; the extra text is what
// sb-explain shows next to the decision.
struct KnobRow {
  const char* name;
  const char* var;
  const char* fallback;
  const char* candidates;
  const char* reason;
  const char* numerics;
  int64_t vram_bytes;
  int64_t tuning_ms;
};

constexpr KnobRow kKnobRows[] = {
    {"autotune.service", "SONICBOOM_AUTOTUNE", "on", "on|off|force",
     "tuning service; force retimes every class", "bit-identical gate in the JIT tuner", 0, 0},
    {"autotune.jit", "SONICBOOM_AUTOTUNE_JIT", "on", "on|off",
     "JIT candidate tuner; off = static geometry", "bit-identical gate", 0, 0},
    {"autotune.budget-ms", "SONICBOOM_AUTOTUNE_BUDGET_MS", "10000", "",
     "process-wide cold-tuning budget; <=0 unlimited", "none (timing only)", 0, 0},
    {"autotune.quiet-check", "SONICBOOM_TUNE_QUIET", "on", "on|off",
     "timing records measured while the machine is busy stay in the process "
     "(/proc/stat CPU delta; 64 MiB device-copy probe against probe.json)",
     "none (timing only: a deferred record never changes a result)", 0, 0},
    {"cuda-graph.decode", "SONICBOOM_CUDA_GRAPHS", "on", "on|off",
     "capture/replay one decode step", "bit-identical to the launch path", 0, 0},
    {"cuda-graph.prefill", "SONICBOOM_CUDA_GRAPHS", "on", "on|off",
     "capture/replay the prefill segment", "bit-identical to the launch path", 0, 0},
    {"cuda-graph.capture-reuse", "SONICBOOM_CAPTURE_REUSE", "on", "on|off",
     "reuse a cached prefill capture", "bit-identical", 0, 0},
    {"split-kv", "SONICBOOM_SPLIT_KV", "on", "on|off",
     "decode attention split-KV", "split order fixed per class (R1)", 0, 0},
    {"plan-cache", "SONICBOOM_PLAN_CACHE", "on", "on|off",
     "cache prefill segment plans", "none (no arithmetic change)", 0, 0},
    {"symbolic-prefill", "", "on", "on|off",
     "symbolic prefill lowering", "bit-identical to concrete plans", 0, 0},
    {"q8_1-dispatch", "SONICBOOM_GEMV_F32", "on", "on|off",
     "q8_1 activation quant + dp4a/MMQ", "project's own quantized path", 0, 0},
    {"buffer-reuse", "SONICBOOM_BUFFER_REUSE", "on", "on|off",
     "return an activation buffer at last read", "none (memory only)", 0, 0},
    {"warmup", "SONICBOOM_WARMUP", "on", "on|off",
     "one-time decode warm-up before timing", "none (timing only)", 0, 0},
    {"glue-codegen", "", "on", "on|off",
     "generated glue regions", "bit-identical gate per region", 0, 0},
    {"quant.cublas", "SONICBOOM_CUBLAS", "on", "on|off",
     "cuBLAS fp16 path for the quant GEMMs", "same operands, different kernel", 0, 0},
    {"gemv.q6k-epilogue", "SONICBOOM_GEMV_Q6K_EPILOGUE", "on", "on|off",
     "Q6_K gemv epilogue form", "same arithmetic per element", 0, 0},
    {"gemv.sibling-kquant", "SONICBOOM_GEMV_SIBLING_KQUANT", "on", "on|off",
     "K-quant sibling-block gemv", "same arithmetic per element", 0, 0},
    {"mmq.tc", "SONICBOOM_MMQ_TC", "off (auto would need the VRAM budget)",
     "on|off|auto", "MMQ1 generated tensor-core matmul", "fp64-ref gate",
     0, 0},
    {"mmq.tc-max-mb", "SONICBOOM_MMQ_TC_MAX_MB", "2048", "MiB",
     "q8_1 weight-copy budget for the tensor-core path", "none (VRAM only)",
     2048LL * 1024 * 1024, 0},
    {"async.vram-threshold-mb", "SONICBOOM_VRAM_THRESHOLD_MB", "6000", "MiB",
     "prefetch only above this VRAM threshold", "none (VRAM only)", 0, 0},
    {"glue.cache", "SONICBOOM_GLUE_CACHE", "on", "on|off",
     "cache generated glue kernels on disk", "none (rebuild only)", 0, 0},
    {"mmq.enabled", "SONICBOOM_MMQ", "on", "mmq|cublas-fp16",
     "MMQ measured faster than cuBLAS fp16 at every n", "project's own quantized path", 0, 0},
    {"mmq.min-n", "SONICBOOM_MMQ_MIN_N", "2", "1|2|...",
     "n stays below 2 only for the single-column matvec", "batch-independent MMQ columns", 0, 0},
    {"mmq.j", "SONICBOOM_MMQ_J", "tuner", "8|16|...|128",
     "J tile: tuner when not pinned", "J does not change summation order", 0, 0},
    {"mmq.decomp", "SONICBOOM_MMQ_DECOMP", "auto (tiled policy)", "tiled|stream_k",
     "class-wide decomposition choice", "decomposition changes order; class-wide", 0, 0},
    {"mmq.group", "SONICBOOM_MMQ_GROUP", "measured per n bucket",
     "grouped|separate",
     "one group launch vs the members' separate launches, timed once per build",
     "bit-identical columns (test_mmq_group_neutral)", 0, 0},
    {"mmq.group-cfg", "SONICBOOM_MMQ_GROUP_CFG", "2 when n<=4", "0|1|...|6",
     "at the minimum J the narrower small-n tile spreads the row tiles over "
     "more blocks; measured faster at n<=4 on the decode matvecs",
     "bit-identical columns (test_mmq_group_cfg_neutral)", 0, 0},
    {"gemv.coop-min-bpr", "SONICBOOM_GEMV_COOP_MIN_BPR", "20", "blocks per row",
     "cooperative gemv blocks-per-row floor", "same arithmetic per element", 0, 0},
    {"attention.impl", "SONICBOOM_ATTN_IMPL", "auto (generated decode)",
     "auto|own", "decode attention pair only; prefill is boom_fattn",
     "token-identical per class", 0, 0},
    {"attention.decode", "SONICBOOM_ATTN_DECODE", "auto (codegen when supported)",
     "auto|own|codegen", "codegen matches the own pair's rounding",
     "token-identical per class", 0, 0},
    {"attention.decode-chunk", "SONICBOOM_ATTN_DECODE_CHUNK",
     "class default (16 causal; SWA-derived)", "1..256",
     "tuned per class on synthetic KV at 1K/4K/16K/capacity, weighted to long "
     "context; the chunk is an op attribute (decode_chunk/decode_combine)",
     "position-only: absolute chunk boundaries, partials merged by chunk index",
     0, 0},
    {"attention.exp2", "SONICBOOM_ATTN_EXP2", "off", "off|on",
     "exp2-based decode softmax arm (ablation)", "changes rounding; ablation only", 0, 0},
    {"dense.cublas", "SONICBOOM_DENSE_CUBLAS", "on", "on|off",
     "dense GEMM via cuBLAS", "fixed-width blocking keeps n-independence", 0, 0},
    {"dense.cublas-min-n", "SONICBOOM_DENSE_CUBLAS_MIN_N", "1", "1|...",
     "cuBLAS crossover", "fixed-width blocking", 0, 0},
    {"dense.lt", "SONICBOOM_DENSE_LT", "on", "on|off",
     "cuBLASLt heuristic for the dense GEMM", "algorithm choice only", 0, 0},
    {"dense.gemm", "SONICBOOM_DENSE_GEMM", "on", "on|off",
     "SonicBoom dense GEMM vs cuBLASLt", "fp64-ref gate per class", 0, 0},
    {"spec.mode", "SONICBOOM_SPEC", "probe", "off|on|auto",
     "probe compares one plain step to one verify step", "verify is exact (greedy)", 0, 0},
    {"spec.bootstrap", "SONICBOOM_SPEC_BOOTSTRAP", "50", "0..",
     "forced k=1 iterations while the EMA warms up", "greedy stream unchanged", 0, 0},
    {"spec.bootstrap-abort", "SONICBOOM_SPEC_BOOTSTRAP_ABORT", "5", "0..",
     "consecutive zero-accept bootstraps end the bootstrap", "greedy stream unchanged", 0, 0},
    {"spec.probe-ms", "SONICBOOM_SPEC_PROBE_MS", "measured", "<plain>,<verify>",
     "test seam: injected probe pair", "measurement only", 0, 0},
    {"spec.draft-model", "SONICBOOM_DRAFT_MODEL", "ngram", "ngram|path",
     "drafter selection", "accept rule is drafter-agnostic", 0, 0},
    {"spec.verify-batch", "SONICBOOM_SPEC_VERIFY_BATCH", "batched", "batched|single",
     "one batched mmvq per projection", "bit-identical launch shapes", 0, 0},
    {"spec.max-drafts", "SONICBOOM_SPEC_MAX_DRAFTS", "15", "0..63",
     "ceiling on drafts per verify", "a shorter verify runs the same kernels", 0, 0},
    {"spec.gate-margin", "SONICBOOM_SPEC_GATE_MARGIN", "0.05", "0.0..1.0",
     "a verify must beat the plain step by this fraction of expected tokens",
     "orders verifies only; the greedy stream is identical", 0, 0},
    {"spec.stoploss-window", "SONICBOOM_SPEC_STOPLOSS_WINDOW", "8", "2..64",
     "realized gains averaged before the stop loss closes the gate",
     "tuning only; the realized-gain arithmetic is unchanged", 0, 0},
    {"prefix.align", "SONICBOOM_PREFIX_ALIGN", "on", "on|off",
     "hold the reuse boundary on a prefill chunk", "restores identical reuse", 0, 0},
    {"repro.continue", "SONICBOOM_REPRO_CONTINUE", "live", "live|replay",
     "a session with recurrent state continues from the state after its whole "
     "recorded history (live), or resumes only at a state checkpoint and "
     "recomputes up to one prefill segment (replay)",
     "same recurrent state at the start of the suffix in both modes", 0, 0},
    {"train.graph", "SONICBOOM_TRAIN_GRAPH", "on", "on|off",
     "capture the training step", "bit-identical launches", 0, 0},
    {"train.aten", "SONICBOOM_TRAIN_ATEN", "off", "off|on",
     "native-torch kernels directly in training", "same kernels, different glue", 0, 0},
    {"train.adamw-lr-attr", "SONICBOOM_ADAMW_LR_ATTR", "off", "off|on",
     "lr from the node attribute (ablation)", "same arithmetic", 0, 0},
    {"async.prefetch", "SONICBOOM_ASYNC_PREFETCH", "off", "on|off",
     "prefill prefetch markers", "no arithmetic change", 0, 0},
    {"expert-pool.mb", "SONICBOOM_EXPERT_POOL_MB",
     "auto (free VRAM - non-expert weights - 1024 MB)", "MiB",
     "bounded device pool of routed experts, one slot per (block, expert)",
     "residency cannot change the arithmetic", 0, 0},
    {"expert-stats", "SONICBOOM_EXPERT_STATS", "off", "on|off",
     "print the expert pool counters at the end of the run",
     "none (reporting only)", 0, 0},
    {"expert-pool.grow", "SONICBOOM_EXPERT_POOL_GROW", "on", "on|off",
     "start an auto-sized expert pool at its floor and grow it in 64-slot "
     "blocks at request boundaries (a named SONICBOOM_EXPERT_POOL_MB is taken "
     "whole)",
     "residency cannot change the arithmetic", 0, 0},
    {"expert-pool.init-frac", "SONICBOOM_EXPERT_POOL_INIT_FRAC", "0.75",
     "(0, 1]",
     "share of an auto-sized streaming expert pool's budget allocated at "
     "creation, aligned down to 64-slot blocks and clamped to the block floor; "
     "rebalance() grows the rest",
     "residency cannot change the arithmetic", 0, 0},
    {"expert-pool.evict", "SONICBOOM_EXPERT_EVICT", "protected",
     "protected|lfu",
     "expert pool victim policy: protected keeps a deterministic protected-hot "
     "region (promoted after repeated hits) beside a probation admission "
     "region; lfu is the round-33 aging-LFU rule",
     "residency cannot change the arithmetic", 0, 0},
    {"kv.pages", "SONICBOOM_KV_PAGES", "on", "on|off",
     "allocate a session's global KV layers in 256-position pages sized to "
     "the request and grow them at request boundaries",
     "a position below capacity lands in the slot a full set would use", 0, 0},
    {"expert-pin-frac", "SONICBOOM_EXPERT_PIN_FRAC", "0.0", "0.0..1.0",
     "share of the expert pool reserved for the hottest experts, chosen from "
     "the use counts at each request boundary",
     "residency cannot change the arithmetic", 0, 0},
    {"mem-ledger", "SONICBOOM_MEM_LEDGER", "off", "on|off",
     "print every device allocation by owner at the session phases",
     "none (reporting only)", 0, 0},
    {"clo.demand-moe", "SONICBOOM_CLO_DEMAND_MOE", "on", "on|off",
     "demand analysis carries a row set through boom.moe_route, "
     "boom.moe_experts and boom.expert_fetch, so a prefill's last-layer "
     "mixture runs only for the rows whose logits are read",
     "pruning removes rows nothing reads; the demanded rows compute the same "
     "numbers in the same order", 0, 0},
    {"clo.layer-major", "SONICBOOM_CLO_LAYER_MAJOR", "on", "on|off",
     "prefill a multi-chunk prompt one block at a time (every chunk of layer "
     "l before layer l+1), so a layer's routed experts are fetched once",
     "the residual stream passes losslessly; the same numbers as chunk-major",
     0, 0},
    {"clo.expert-fetch", "SONICBOOM_CLO_EXPERT_FETCH", "on", "on|off",
     "name a routed block's movement as its own boom.expert_fetch node; off "
     "keeps round 19's graph, where the experts node selects in the runtime",
     "the fetch selects where the runtime already did; same kernel shapes and "
     "uploaded bytes", 0, 0},
    {"clo.draft-prefetch", "SONICBOOM_CLO_DRAFT_PREFETCH", "off", "on|off",
     "route a verify's rows for block 0 on the host as soon as the drafts "
     "exist and start the pool's upload of those experts on its prefetch "
     "pipeline, ahead of the verify's own fetch",
     "uploads are advisory: a slot's contents never change a result, and an "
     "unused prefetch only leaves the pool as it was", 0, 0},
    {"prefill.chunk-moe", "SONICBOOM_PREFILL_CHUNK_MOE", "planned",
     "positive token count",
     "device prefill segment for a window-less mixture-of-experts model: it "
     "sizes the prefill graph's token buffer and the prompt tokens one batched "
     "segment carries. Unset, the memory plan picks the largest of "
     "4096/2048/1024/512 whose workspace fits after the non-expert weights, "
     "the KV set and one expert block; a named value replaces that choice",
     "none (the segment only groups tokens: existing identity tests show the "
     "token stream does not move with the chunk size)",
     0, 0},
    {"debug.dump-nodes", "SONICBOOM_DUMP_NODES", "off", "prefix[,prefix...]",
     "write the first output of every matching node, per graph execution",
     "none (reporting only)", 0, 0},
    {"debug.dump-dir", "SONICBOOM_DUMP_DIR", "off", "directory",
     "directory the node dump writes to; both variables must be set",
     "none (reporting only)", 0, 0},
    {"debug.dump-demand", "SONICBOOM_DUMP_DEMAND", "off", "path|1",
     "write the demand analysis's fact for every node of each resolved unit "
     "(observation, index set per dimension, rows, weight rows)",
     "none (reporting only)", 0, 0},
};

}  // namespace

void seed_static_knobs() {
  static std::once_flag once;
  std::call_once(once, [] {
    for (const KnobRow& row : kKnobRows) {
      const char* env = (row.var != nullptr && *row.var != '\0')
                          ? std::getenv(row.var)
                          : nullptr;
      const bool set = env != nullptr && *env != '\0';
      Entry entry;
      entry.name = row.name;
      entry.scope = "device";
      entry.value = set ? env : row.fallback;
      entry.source = set ? Source::Env : Source::Default;
      entry.env = row.var != nullptr ? row.var : "";
      entry.inputs = "device=" + device_identity();
      entry.candidates = row.candidates;
      entry.reason = row.reason;
      entry.numerics = row.numerics;
      entry.vram_bytes = row.vram_bytes;
      entry.tuning_ms = row.tuning_ms;
      record(entry);
    }
  });
}

std::string path() { return registry_path(); }

void forget_for_test(std::string_view name, std::string_view scope) {
  std::lock_guard<std::mutex> lock(registry_mutex());
  registry().erase(Key{std::string(name), std::string(scope)});
}

void reset_for_test() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  registry().clear();
  conflicts() = 0;
  loaded() = false;
  // The tests reset to a clean *registry*, so the persisted file goes too;
  // otherwise the next call would load exactly what was just dropped. Tests
  // point the decision root at a temporary directory.
  std::error_code ec;
  std::filesystem::remove(registry_path(), ec);
}

void drop_memory_for_test() {
  std::lock_guard<std::mutex> lock(registry_mutex());
  registry().clear();
  conflicts() = 0;
  loaded() = false;
}

} // namespace sonicboom::planner::decisions
