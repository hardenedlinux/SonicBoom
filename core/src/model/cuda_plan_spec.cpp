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


#include "cuda_plan_internal.h"

namespace sonicboom::model {


// B6: the accept/emit decision (plan.h). Model- and device-independent, so it
// lives outside the CUDA section and is unit-tested directly.
SpecAccept spec_accept_run(std::span<const uint64_t> drafts,
                           std::span<const int64_t> row_argmax,
                           std::span<const int64_t> eos_tokens,
                           uint64_t emitted_before, uint64_t limit,
                           std::span<uint64_t> out) {
  SpecAccept r;
  if (drafts.empty() || row_argmax.size() < drafts.size() + 1 ||
      out.size() < drafts.size() + 1)
    return r;
  while (r.accepted < drafts.size() &&
         row_argmax[size_t(r.accepted)] == int64_t(drafts[size_t(r.accepted)]))
    ++r.accepted;
  for (uint64_t i = 0; i <= r.accepted && emitted_before + i < limit; ++i) {
    const uint64_t t =
        i < r.accepted ? drafts[size_t(i)] : uint64_t(row_argmax[size_t(r.accepted)]);
    out[size_t(r.emitted++)] = t;
    if (std::find(eos_tokens.begin(), eos_tokens.end(), int64_t(t)) !=
        eos_tokens.end()) {
      r.stopped = true;
      break;
    }
  }
  return r;
}


// The ceiling a fixed-length process uses when SONICBOOM_SPEC_MAX_DRAFTS is
// unset: the loop verifies at one length, so its default is the length the
// policy's cost curve anchors at. A policy-driven mode reaches the whole
// envelope instead.
constexpr int64_t kSpecDefaultDrafts = 15;


// The parsed SONICBOOM_SPEC_MAX_DRAFTS, or -1 when it is unset or unusable.
static int64_t spec_env_max_drafts() {
  static const int64_t v = []() -> int64_t {
    const char* e = std::getenv("SONICBOOM_SPEC_MAX_DRAFTS");
    if (!e || !*e) return -1;
    char* end = nullptr;
    const long n = std::strtol(e, &end, 10);
    if (end == e || *end || n < 0) {
      std::cerr << "[spec] ignoring SONICBOOM_SPEC_MAX_DRAFTS='" << e
                << "' (expected 0.." << kSpecMaxDrafts << ")\n";
      return -1;
    }
    return std::min<long>(n, kSpecMaxDrafts);
  }();
  return v;
}


// The draft ceiling this process uses. SONICBOOM_SPEC_MAX_DRAFTS, when set,
// is the ceiling for every mode; it never raises the envelope above
// kSpecMaxDrafts. When unset, a fixed-length loop uses kSpecDefaultDrafts and
// a policy-driven one (`adaptive`: auto, reckless, or an undecided mode the
// probe may resolve to auto) may choose any length up to the envelope.
int64_t spec_max_drafts(bool adaptive) {
  const int64_t e = spec_env_max_drafts();
  if (e >= 0) return e;
  return adaptive ? kSpecMaxDrafts : kSpecDefaultDrafts;
}


// B7 v2: the bursty-acceptance model (plan.h). A per-token acceptance rate is
// the wrong statistic for prompt lookup: a copy is accepted as a block, so a
// stream whose per-draft alpha is 0.41 can still emit three tokens per verify
// (measured: Qwen 7B chat). The estimate is therefore built from per-position
// conditional hazards P(accepted >= j | proposed >= j), which keep the block
// structure: E[A_k] = sum_j prod_{i<=j} p_i, emitted = 1 + E[A_k].
//
// The hazard prior is one pseudo-opportunity with half a pseudo-acceptance, so
// a position with no observation is neutral (0.5) and one with observations
// converges to the observed rate. A deeper position that was never verified
// (the budget never reached it) inherits the last observed hazard: a copy that
// was accepted at position j usually continues, so the prior that a match
// survives deeper is the local one, not the global neutral one. The window the
// loop feeds is bounded (64 observations), so the estimate follows a workload
// whose behaviour changes and old data cannot pin it forever.
double spec_expected_run(std::span<const uint32_t> proposed,
                         std::span<const uint32_t> accepted, int64_t k) {
  const int64_t n = std::clamp<int64_t>(k, 0, kSpecMaxDrafts);
  const size_t obs = std::min(proposed.size(), accepted.size());
  double run = 0.0;
  double last = 0.5;  // no position observed yet: the neutral prior
  double ceiling = 1.0;  // reach cannot exceed the previous position's
  for (int64_t j = 1; j <= n; ++j) {
    uint64_t opportunities = 0;
    uint64_t accepted_here = 0;
    for (size_t i = 0; i < obs; ++i) {
      if (proposed[i] < uint32_t(j)) continue;
      ++opportunities;
      if (accepted[i] >= uint32_t(j)) ++accepted_here;
    }
    // Estimate the reach of position j directly, P(accepted >= j | proposed
    // >= j), with one Beta-style weak prior. Estimating the conditional
    // hazards P(A>=j | A>=j-1) and multiplying them compounds one prior per
    // position, which understates deep reach whenever the observations at
    // deep positions are few (the common case: every round that proposed k
    // supplies one sample at each position <= k, but a policy that settles on
    // a short k stops supplying deep samples at all). Reach is non-increasing
    // in j — accepting j+1 implies accepting j — so an unobserved position
    // carries the previous position's estimate forward and a noisier deep
    // estimate is clipped to it.
    double reach =
        opportunities == 0
            ? last
            : (double(accepted_here) + 0.5) / (double(opportunities) + 1.0);
    reach = std::min(reach, ceiling);
    last = reach;
    ceiling = reach;
    run += reach;
  }
  return 1.0 + run;
}


// B7 v2: the budget choice (plan.h). With c(k)/c0 the measured iteration cost
// relative to a plain step and d(k)/c0 the drafter's CPU cost, the score is
// emitted tokens per plain-step-equivalent:
//
//   S(k) = (1 + E[A_k]) / (c(k)/c0 + d(k)/c0)
//
// and S(0) = 1 (a plain step emits exactly one token for one plain step). The
// n-gram proposal cost is measured too, even though it is negligible: a future
// draft model's cost belongs in the same place, so the model has no special
// case for it.
int64_t spec_choose_budget(std::span<const double> cost_us,
                           std::span<const double> draft_us,
                           std::span<const double> expected_run,
                           int64_t max_k, int64_t current_k, double margin) {
  if (max_k < 0) return 0;
  const size_t n =
      std::min<size_t>(size_t(max_k) + 1, cost_us.size());
  bool any = false;
  for (size_t k = 0; k < n; ++k)
    if (cost_us[k] > 0.0) { any = true; break; }
  // No cost model (autotune disabled, or no warm-up yet): the fixed cap,
  // which is `on`'s behavior.
  if (!any || !(cost_us[0] > 0.0)) return max_k;
  const auto score = [&](size_t k) -> double {
    if (k >= cost_us.size() || !(cost_us[k] > 0.0)) return -1.0;
    const double draft =
        k < draft_us.size() ? std::max(0.0, draft_us[k]) : 0.0;
    const double e = k < expected_run.size() && expected_run[k] > 0.0
                         ? expected_run[k]
                         : 1.0;
    return e * cost_us[0] / (cost_us[k] + draft);
  };
  int64_t best = 0;
  double best_score = score(0);
  for (size_t k = 1; k < n; ++k) {
    const double s = score(k);
    if (s > best_score) {
      best = int64_t(k);
      best_score = s;
    }
  }
  if (current_k < 0 || current_k > max_k) {
    // The shadow gate: with no length in hand, a verify runs only when its
    // estimated tokens per plain-step-equivalent beat the plain step (score 1)
    // by more than the margin. The first decision is the one made on the least
    // evidence; a verify that merely breaks even spends a step's latency on an
    // estimate and teaches the gate nothing the plain step could not.
    return best_score > 1.0 + margin ? best : 0;
  }
  const double current = score(size_t(current_k));
  if (best == current_k && current > 1.0 + margin) return current_k;
  if (current <= 1.0 + margin) {
    // A length that no longer clears the shadow threshold does not stay
    // chosen on hysteresis. The margin exists to avoid switching on noise,
    // not to license a verify that merely breaks even: without this, a
    // marginal length is kept until its score falls below 1 - margin, and
    // every iteration in that band spends more than the plain step it
    // replaces. (Measured on a mixture-of-experts recipe: the policy sat on a
    // k = 1 verify priced at 1.01 while each such verify cost ~1.5x a plain
    // step for one token.)
    return best_score > 1.0 + margin ? best : 0;
  }
  return best_score > current * (1.0 + margin) ? best : current_k;
}


// Part 1b: the live cost model and gate (plan.h). The load anchors are a prior;
// every real step's device time and the experts it moved keep them current.
double spec_ewma(double avg, double sample, double alpha) {
  if (!(sample > 0.0)) return avg;
  return avg > 0.0 ? (1.0 - alpha) * avg + alpha * sample : sample;
}


void spec_live_costs(std::span<const double> anchor_us,
                     std::span<const double> move_bytes, double bw,
                     std::span<const double> ratio,
                     std::span<double> out) {
  const size_t n = std::min({anchor_us.size(), move_bytes.size(),
                             ratio.size(), out.size()});
  for (size_t i = 0; i < n; ++i) {
    double us = anchor_us[i];
    if (!(us > 0.0)) {
      out[i] = 0.0;
      continue;
    }
    // The movement term is seconds (bytes / bytes-per-second); the curve is in
    // microseconds. Without a measured bandwidth it is skipped: the ratio then
    // corrects whatever movement the anchor did or did not include.
    const double m = move_bytes[i];
    if (m > 0.0 && bw > 0.0) us += 1e6 * m / bw;
    const double r = ratio[i] > 0.0 ? std::clamp(ratio[i], 0.5, 8.0) : 1.0;
    out[i] = us * r;
  }
}


int64_t spec_live_choose(std::span<const double> cost_us,
                         std::span<const double> expected_run, double plain_us,
                         int64_t max_k, int64_t current_k, double margin) {
  if (max_k < 0) return 0;
  const size_t n = std::min<size_t>(size_t(max_k) + 1, cost_us.size());
  if (!(plain_us > 0.0)) return 0;
  const auto gain = [&](size_t k) -> double {
    if (k >= cost_us.size() || !(cost_us[k] > 0.0)) return 0.0;
    const double e = k < expected_run.size() && expected_run[k] > 0.0
                         ? expected_run[k]
                         : 1.0;
    return e * plain_us / cost_us[k];
  };
  int64_t best = 0;
  double best_gain = 1.0;  // the plain step's own gain
  bool priced = false;
  for (size_t k = 1; k < n; ++k) {
    if (!(cost_us[k] > 0.0)) continue;
    priced = true;
    const double g = gain(k);
    if (g > best_gain) {
      best = int64_t(k);
      best_gain = g;
    }
  }
  // Nothing measured: the policy has no price to gate on, so it degrades to
  // speculative decoding at the fixed cap (the pre-gate behavior) rather than
  // sit permanently plain with no verify feeding it a measurement.
  if (!priced) return max_k;
  if (best_gain <= 1.0 + margin) return 0;
  if (current_k > 0 && current_k <= max_k) {
    const double cur = gain(size_t(current_k));
    if (cur > 1.0 + margin && best_gain <= cur * (1.0 + margin))
      return current_k;
  }
  return best;
}


// Part 2: the break-even gate (plan.h). A verify's price is compared with the
// plain step it replaces, and the difference is what the verify's accepted
// tokens have to pay for. This is the same trade spec_live_choose scores as a
// ratio; stating it as an excess makes the closed gate's opening condition a
// sign test on a measured quantity (does the proposal add more than it costs?)
// rather than a margin on a ratio whose denominator moves.
double spec_break_even(std::span<const double> cost_us, double plain_us,
                       int64_t k) {
  if (k <= 0 || size_t(k) >= cost_us.size()) return 0.0;
  const double c = cost_us[size_t(k)];
  if (!(plain_us > 0.0) || !(c > 0.0)) return -1.0;
  return std::max(0.0, c / plain_us - 1.0);
}


// The advantage of verifying k drafts: the accepted tokens the proposal is
// expected to add, less the break-even they must beat with the margin. A
// length without a price has no advantage (it is never chosen).
static double spec_gate_advantage(std::span<const double> cost_us,
                           std::span<const double> expected_run,
                           double plain_us, size_t k, double margin) {
  if (k >= cost_us.size() || !(cost_us[k] > 0.0)) {
    return -std::numeric_limits<double>::infinity();
  }
  // Expected tokens emitted per plain-step-equivalent: E[accepted + 1] over
  // the relative verify cost c(k)/c(0). The gate opens only when this clears
  // 1 + margin; a length whose price is below the plain step still gains only
  // by emitting more than one token per step.
  const double e = k < expected_run.size() && expected_run[k] > 0.0
                       ? expected_run[k]
                       : 1.0;
  const double r = cost_us[k] / plain_us;
  return e / r - (1.0 + margin);
}


int64_t spec_gate_choose(std::span<const double> cost_us,
                         std::span<const double> expected_run, double plain_us,
                         int64_t max_k, int64_t current_k, double margin) {
  if (max_k < 0 || !(plain_us > 0.0)) return 0;
  const size_t n = std::min<size_t>(size_t(max_k) + 1, cost_us.size());
  int64_t best = 0;
  double best_adv = 0.0;
  bool priced = false;
  for (size_t k = 1; k < n; ++k) {
    if (!(cost_us[k] > 0.0)) continue;
    priced = true;
    const double adv = spec_gate_advantage(cost_us, expected_run, plain_us, k,
                                           margin);
    if (adv > best_adv) {
      best = int64_t(k);
      best_adv = adv;
    }
  }
  if (!priced || best == 0) return 0;
  if (current_k > 0 && size_t(current_k) < n &&
      current_k <= max_k) {
    const double cur = spec_gate_advantage(cost_us, expected_run, plain_us,
                                           size_t(current_k), margin);
    if (cur > 0.0 && best_adv <= cur * (1.0 + margin)) return current_k;
  }
  return best;
}


double spec_break_even_near(std::span<const double> cost_us,
                            std::span<const double> expected_run,
                            double plain_us, int64_t max_k, double margin) {
  if (max_k < 0 || !(plain_us > 0.0)) return 0.0;
  const size_t n = std::min<size_t>(size_t(max_k) + 1, cost_us.size());
  double best = 0.0;
  for (size_t k = 1; k < n; ++k) {
    if (!(cost_us[k] > 0.0)) continue;
    const double e = k < expected_run.size() && expected_run[k] > 0.0
                         ? expected_run[k] - 1.0
                         : 0.0;
    if (!(e > 0.0)) continue;
    const double l = std::max(0.0, cost_us[k] / plain_us - 1.0);
    const double need = (1.0 + margin) * l;
    if (!(need > 0.0))
      return std::numeric_limits<double>::infinity();
    best = std::max(best, e / need);
  }
  return best;
}


bool SpecStopLoss::observe(double g) {
  if (!(g > 0.0)) return false;
  const size_t w = std::clamp<size_t>(window, 1, kMaxN);
  gain[next] = g;
  next = (next + 1) % w;
  if (n < w) ++n;
  if (n < w) return false;
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += gain[i];
  const double mean = sum / double(n);
  if (mean < kCloseBelow) {
    closed_left = budget;
    ++streak;
    budget = std::min(kBudgetMax, budget * 2);
    clear_window();
    return true;
  }
  if (mean >= kKeepAbove) {
    streak = 0;
    budget = kBudgetStart;
    clear_window();
  }
  return false;
}


bool SpecStopLoss::consume() {
  if (closed_left == 0) return false;
  --closed_left;
  return true;
}


void SpecStopLoss::clear_window() {
  n = 0;
  next = 0;
}



// P0: the cost-model schema version. Bump when the shape of a record or the
// meaning of its values changes; the key carries it, so old records are simply
// never looked up (the tune file is append-or-rewrite, not migrated).
// Schema 4: the record always holds all 64 lengths (c0..c63), measured at
// load and interpolated where the measurement budget did not reach; schema 3
// held c0..c15 only (schema 2 stored only the lengths the in-request warm-up
// happened to run).
constexpr int kSpecCostSchema = 4;


static const char* spec_ctx_class(uint64_t n_ctx) {
  return n_ctx <= 1024 ? "s" : n_ctx <= 4096 ? "m" : "l";
}


// The verify-cost fingerprint: the record schema and the tune build
// fingerprint. It is a build identity and nothing else — every process of one
// build prices the same model the same way, so the cost records are written
// once and every later process reads them; and two builds of the same sources
// agree, as with every other tune record. Per-process switches are not part
// of it: a price is a timing estimate, not a kernel selection, and the curve
// covers the whole draft-length envelope this build can reach.
std::string spec_kernel_fingerprint() {
  uint64_t h = 0xcbf29ce484222325ull;
  const auto add = [&h](std::string_view s) {
    for (unsigned char c : s) {
      h ^= c;
      h *= 0x100000001b3ull;
    }
    h ^= 0xff;
    h *= 0x100000001b3ull;
  };
  add("spec-cost");
  add(std::to_string(kSpecCostSchema));
#ifdef SONICBOOM_VERSION_STRING
  add(SONICBOOM_VERSION_STRING);
#else
  add("dev");
#endif
  add(::sonicboom::tune::build_fingerprint());
  char buf[24];
  std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
  return buf;
}



std::string spec_cost_cache_key(const char* arch, int64_t embedding_length,
                                uint64_t n_ctx) {
  return std::string("v3|") + (arch ? arch : "unknown") + "|e" +
         std::to_string(embedding_length) + "|ctx=" + spec_ctx_class(n_ctx) +
         "|k=" + spec_kernel_fingerprint();
}


// The spec-length table's key pattern, for the build fingerprint. The prices
// select a dispatch length, never an arithmetic.
[[maybe_unused]] const bool spec_key_pattern_registered = [] {
  ::sonicboom::tune::register_key_pattern(
      {"spec-length.json", "v3|<arch>|e<embedding>|ctx=<s|m|l>|k=<kernel>",
       false});
  return true;
}();


bool spec_cost_record_valid(std::span<const double> cost_us) {
  if (cost_us.empty() || !(cost_us[0] > 0.0)) return false;
  // A decode step is tens of microseconds to a few hundred milliseconds. A
  // value outside that range is a unit error or a corrupt record, not a price
  // worth keeping.
  if (cost_us[0] < 100.0 || cost_us[0] > 6.0e7) return false;
  for (size_t k = 1; k < cost_us.size(); ++k) {
    if (!(cost_us[k] > 0.0)) continue;
    // A longer verify priced above the whole range is corrupt too. A dip
    // between measured lengths is noise (the medians are independent samples),
    // not corruption: spec_costs_isotonic repairs it before the curve is used.
    if (cost_us[k] / cost_us[0] > 64.0) return false;
  }
  return true;
}


void spec_costs_isotonic(std::span<double> cost_us) {
  // Pool adjacent violators over the measured (positive) entries, in index
  // order: push each value as its own block, then merge backwards while the
  // previous block's mean exceeds the current one. Equal blocks are the
  // least-squares non-decreasing fit, so an isolated noisy dip is averaged
  // into its neighbours instead of being overwritten by a hard clamp.
  struct Block {
    size_t first;  // first position in the measured sequence
    size_t count;
    double sum;
  };
  std::vector<size_t> pos;  // measured positions, in index order
  pos.reserve(cost_us.size());
  for (size_t k = 0; k < cost_us.size(); ++k)
    if (cost_us[k] > 0.0) pos.push_back(k);
  if (pos.size() < 2) return;
  std::vector<Block> blocks;
  blocks.reserve(pos.size());
  for (size_t i = 0; i < pos.size(); ++i) {
    blocks.push_back(Block{i, 1, cost_us[pos[i]]});
    while (blocks.size() >= 2) {
      const Block& prev = blocks[blocks.size() - 2];
      const Block& cur = blocks.back();
      if (prev.sum / double(prev.count) <= cur.sum / double(cur.count)) break;
      Block merged{prev.first, prev.count + cur.count, prev.sum + cur.sum};
      blocks.pop_back();
      blocks.back() = merged;
    }
  }
  for (const Block& b : blocks) {
    const double mean = b.sum / double(b.count);
    for (size_t i = 0; i < b.count; ++i) cost_us[pos[b.first + i]] = mean;
  }
}


SpecCounters g_spec_counters;


SpecCounters spec_counters() { return g_spec_counters; }

void spec_counters_reset() { g_spec_counters = SpecCounters{}; }


// ---------------------------------------------------------------------------
// S4: per-step speculative diagnostics. SONICBOOM_SPEC_DIAG=1 records every
// iteration of a speculative generation call into a 1024-entry ring — the
// iteration's position, the proposal length k, how many drafts the verifier
// accepted, how many tokens were emitted, and the n-gram length that produced
// the proposal (0 for a miss, the forced bootstrap/warm-up steps and the
// repeat-drafter seam) — plus a histogram of the call's emitted tokens, and
// dumps both to stderr when the call returns. Recording is off by default and
// allocates nothing; when on it is a handful of integer stores per iteration,
// and the histogram is the only allocation (diagnostic runs are short).
//
// The point is the diagnosis the policy cannot make from its counters alone:
// did the drafter miss (match_length 0), hit a short n-gram, or hit a long one
// the policy chose not to verify? The token entropy separates a copy-heavy
// stream (low entropy: the same few tokens recur, prompt lookup should hit) from
// free-form text (high entropy: no repetition to look up).
enum class SpecDiagKind : uint8_t {
  Plain = 0,      // k == 0: the captured single-token decode step
  Bootstrap,      // B7 v2: evidence bootstrap (real drafter proposals)
  Warm,           // B7 cost warm-up (forced k)
  Policy,         // the adaptive policy chose k
  Fixed,          // spec=on: the drafter's fixed cap chose k
  Explore,        // B7 v2: a k = 0 iteration spent its exploration credit
  Probe,          // B7 v2: a fully accepted run probed the full depth
};


struct SpecDiagEntry {
  uint64_t step, pos;
  uint32_t k, accepted, emitted;
  uint8_t ngram;  // the n-gram length that hit (2..4), 0 = no proposal
  uint8_t kind;
  uint32_t alpha_milli;  // the policy's acceptance EMA at decision time
  uint64_t dt_us;        // wall time of this iteration (propose + step)
};


constexpr size_t kSpecDiagRing = 1024;


struct SpecDiagState {
  bool init = false;
  bool enabled = false;
  uint64_t total = 0;    // entries recorded this call (the ring keeps the last
  uint64_t calls = 0;    // kSpecDiagRing of them)
  SpecDiagEntry ring[kSpecDiagRing]{};
  std::map<uint64_t, uint64_t> hist;  // emitted-token counts, this call
};


SpecDiagState& spec_diag() {
  static SpecDiagState d;
  return d;
}


bool spec_diag_enabled() {
  SpecDiagState& d = spec_diag();
  if (!d.init) {
    const char* e = std::getenv("SONICBOOM_SPEC_DIAG");
    d.enabled = e != nullptr && std::string_view(e) == "1";
    d.init = true;
  }
  return d.enabled;
}


static void spec_diag_record(uint64_t step, uint64_t pos, size_t k,
                             size_t accepted, size_t emitted, size_t ngram,
                             SpecDiagKind kind, double alpha,
                             std::chrono::steady_clock::time_point iter_start) {
  SpecDiagState& d = spec_diag();
  SpecDiagEntry& e = d.ring[size_t(d.total % kSpecDiagRing)];
  const double a = std::clamp(alpha, 0.0, 1.0);
  const uint64_t dt_us = uint64_t(std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() -
                                      iter_start)
                                      .count());
  e = SpecDiagEntry{step, pos, uint32_t(k), uint32_t(accepted),
                    uint32_t(emitted), uint8_t(ngram), uint8_t(kind),
                    uint32_t(std::lround(a * 1000.0)), dt_us};
  ++d.total;
}


static void spec_diag_emit(uint64_t token) {
  ++spec_diag().hist[token];
}


// Dump this call's ring (oldest first) and summary. The entropy is Shannon
// entropy in bits over the call's emitted token ids.
static void spec_diag_dump(const char* strategy) {
  SpecDiagState& d = spec_diag();
  if (!d.enabled) return;
  const char* kinds[] = {"plain", "bootstrap", "warm", "policy", "fixed",
                         "explore", "probe"};
  const uint64_t shown = std::min<uint64_t>(d.total, kSpecDiagRing);
  const uint64_t first = d.total - shown;
  std::fprintf(stderr, "[spec-diag] call=%llu strategy=%s steps=%llu shown=%llu\n",
               (unsigned long long)++d.calls, strategy,
               (unsigned long long)d.total, (unsigned long long)shown);
  for (uint64_t i = first; i < d.total; ++i) {
    const SpecDiagEntry& e = d.ring[size_t(i % kSpecDiagRing)];
    std::fprintf(stderr,
                 "[spec-diag] step=%llu pos=%llu k=%u acc=%u emit=%u n=%u "
                 "alpha=%.3f dt_us=%llu kind=%s\n",
                 (unsigned long long)e.step, (unsigned long long)e.pos, e.k,
                 e.accepted, e.emitted, unsigned(e.ngram),
                 double(e.alpha_milli) / 1000.0, (unsigned long long)e.dt_us,
                 kinds[e.kind]);
  }
  uint64_t tokens = 0;
  for (const auto& [id, count] : d.hist) tokens += count;
  double entropy = 0.0;
  if (tokens > 0) {
    for (const auto& [id, count] : d.hist) {
      const double p = double(count) / double(tokens);
      entropy -= p * std::log2(p);
    }
  }
  std::fprintf(stderr,
               "[spec-diag] summary tokens=%llu distinct=%zu entropy_bits=%.3f "
               "dropped=%llu\n",
               (unsigned long long)tokens, d.hist.size(), entropy,
               (unsigned long long)(d.total - shown));
  d.total = 0;
  d.hist.clear();
}


// The explicit environment choice. Undecided means "no override": the probe
// decides, once, and stores the result in g_spec_mode.
SpecMode env_spec_mode() {
  static const SpecMode mode = [] {
    const char* e = std::getenv("SONICBOOM_SPEC");
    if (!e || !*e) return SpecMode::Undecided;
    if (std::string_view(e) == "off") return SpecMode::Off;
    if (std::string_view(e) == "on") return SpecMode::On;
    if (std::string_view(e) == "auto") return SpecMode::Auto;
    if (std::string_view(e) == "reckless") return SpecMode::Reckless;
    std::cerr << "[spec] unknown SONICBOOM_SPEC='" << e
              << "' (expected off|on|auto|reckless); using off\n";
    return SpecMode::Off;
  }();
  return mode;
}


// V2's resolved choice (see spec_resolve_probe). Only read after the
// environment left the mode undecided.
SpecMode g_spec_mode = SpecMode::Undecided;


SpecMode spec_mode() {
  const SpecMode env = env_spec_mode();
  return env != SpecMode::Undecided ? env : g_spec_mode;
}


// Whether the mode's verify length is chosen by the policy rather than fixed.
// Off and a fixed "on" never reach a length the policy picked; auto, reckless,
// and an undecided mode (the probe may resolve to auto) do.
bool spec_adaptive() {
  const SpecMode m = spec_mode();
  return m == SpecMode::Auto || m == SpecMode::Reckless ||
         m == SpecMode::Undecided;
}


// Reckless verify rows run through the batch prefill kernels, whose arithmetic
// is not the decode step's. The strict numerics profile is a promise that the
// decode path is a fixed reference, so the combination is refused instead of
// silently picking one contract over the other. The C ABI applies the same
// check in every build, so this lives outside the CUDA-only section.
bool spec_reckless_unsupported() {
  return spec_mode() == SpecMode::Reckless &&
         numerics_profile() == NumericsProfile::Strict;
}

#ifdef SONICBOOM_USE_CUDA

uint64_t run_spec_program_steps(
    const Gemma4Model& m, DecodeRuntime& rt, const GreedyProgramDesc& p,
    uint64_t token, uint64_t pos, std::span<int64_t> tokens, uint64_t step,
    planner::KvCacheSession& session, std::span<const uint64_t> history,
    std::chrono::steady_clock::time_point* first_out,
    const char* strategy_override, const EmitHook* on_emit) {
  // First-use counters move only while this scope is live (see
  // spec_diag_counters.h); the values are printed, as a per-call delta, at the
  // end of the call below.
  diag::SpecDiagRequestScope diag_scope;
  const bool diag_on = spec_diag_enabled();
  const diag::SpecDiagSnapshot diag_entry =
      diag_on ? diag::spec_diag_snapshot() : diag::SpecDiagSnapshot{};
  struct VerifyWall {
    size_t iter = 0;
    size_t k = 0;
    double wall_ms = 0.0;
    diag::SpecDiagSnapshot before;
    diag::SpecDiagSnapshot after;
  };
  std::vector<VerifyWall> verify_walls;
  const uint64_t limit = p.max_tokens > 0
                             ? std::min<uint64_t>(uint64_t(p.max_tokens),
                                                  tokens.size())
                             : tokens.size();
  const size_t cap =
      size_t(std::min<int64_t>({p.max_drafts, kSpecMaxDrafts,
                                spec_max_drafts(spec_adaptive())}));
  if (cap == 0 || !session.caches || session.n_ctx == 0) {
    std::cerr << "[spec] the speculative loop needs a drafter cap and a "
                 "session cache\n";
    return step;
  }
  // The k == 0 path replays the captured single decode step. That capture is
  // usable only while the resources it recorded still have their identities;
  // otherwise the same step runs as an executor dispatch (same graph, same
  // kernels).
  const uint64_t cache_id = session.cache_id;
  const bool replay_ok = rt.prog && rt.cuda->capture_resources_ok(cache_id);
  if (rt.prog && !replay_ok)
    log_capture_refusal("spec", m, session.n_ctx, cache_id);
  // "ngram" is the program's prompt-lookup drafter; "repeat" is the test seam's
  // always-proposing drafter (the last token, cap times). Either way the
  // verifier decides, so the accepted stream is the plain greedy stream.
  // Own the string: the ternary between a const char* and a std::string
  // materializes a temporary, so a string_view here would dangle as soon as the
  // declaration ends. (The old code only read it in the next two lines, which
  // hid the bug; the S4 diagnostic dump reads it at function end.)
  const std::string strategy =
      strategy_override ? strategy_override : p.draft_strategy;
  const bool repeat = strategy == "repeat";
  if (!repeat && strategy != "ngram") {
    std::cerr << "[spec] unknown draft strategy '" << strategy << "'\n";
    return step;
  }
  // Drafter selection: the long-match n-gram drafter by default (the original
  // 2..4-gram drafter with SONICBOOM_SPEC_DRAFTER=legacy), or the model-backed
  // drafter named by SONICBOOM_DRAFT_MODEL (SD1). Everything below is
  // drafter-agnostic: the verify graph, the accept rule and the emitted stream
  // depend only on the proposals, so a different drafter plugs in here with the
  // verification path reused unchanged. LlmDraftModel still throws
  // "LlmDraftModel not yet implemented" from its constructor, so asking for it
  // fails loudly instead of silently running n-gram.
  std::unique_ptr<planner::DraftModel> drafter =
      planner::make_draft_model(cap);
  drafter->push(history);
  // SONICBOOM_SPEC=auto picks k per iteration (B7). The forced-strategy seam
  // keeps the fixed cap so a test can pin every iteration's shape. A recipe
  // with recurrent state resolves to auto when its mode is undecided
  // (spec_mode_for).
  const bool adaptive =
      !strategy_override && (spec_mode_for(m) == SpecMode::Auto ||
                             spec_mode_for(m) == SpecMode::Reckless);
  SpecLengthPolicy policy;
  policy.loss.window = spec_stoploss_window();
  if (adaptive) {
    spec_policy_init(m, session.n_ctx, policy);
    // Evidence from an earlier call on this session replaces the bootstrap:
    // the policy starts this call with the hazards this session already
    // measured. A fresh session learns its own.
    policy.bootstrap_left =
        spec_evidence_load(session, policy) ? 0 : spec_bootstrap_steps();
    // No bootstrap where the shadow gate decides. The bootstrap spends its
    // verifies to identify a workload that repeats; on a recipe with recurrent
    // state the load already priced every length and the gate compares each
    // verify against the plain step, so an exploration round buys information
    // the gate measures directly from any verify it orders, at that verify's
    // own cost. The first verify is still an exploration of its length by the
    // accept evidence it leaves behind. A forced-closed run spends no verify
    // at all: it is the plain-path cell of the gate's measurement.
    if (model_has_recurrent_state(m) || spec_force_closed())
      policy.bootstrap_left = 0;
  }
  // The valid KV length: everything before `pos` the caller prefilled is
  // resident, and every later step appends exactly the tokens it feeds.
  uint64_t L = pos;
  uint64_t drafts[kSpecMaxDrafts];
  std::vector<uint64_t> feed;
  std::vector<int64_t> rows;
  if (spec_diag_enabled()) {
    spec_diag().total = 0;
    spec_diag().hist.clear();
  }
  const uint64_t first_step = step;
  // A plain step's argmax leaves the sampled token in the device token slot the
  // next step's embedding reads, so a plain step that follows a plain step has
  // its token already staged. A verify writes one row per position and the
  // first iteration starts from whatever the caller left in the slot, so those
  // still stage the token here.
  bool prev_plain = false;
  // Part 1b: the live gate's deferred plain-step timing. A plain step's event
  // pair is read on the following iteration, after that step's own token
  // readback (and any verify's sync) has drained the stream, so reading never
  // waits. A sample that is still not ready is dropped; the next one covers it.
  hal::StepProgram* pending_plain_timed = nullptr;
  size_t pending_plain_band = 0;
  const auto drain_plain_timing = [&] {
    hal::StepProgram* sp = pending_plain_timed;
    if (!sp) return;
    pending_plain_timed = nullptr;
    if (!adaptive) return;
    double ms = 0.0;
    if (!sp->timing_read(&ms) || !(ms > 0.0)) return;
    double& t = policy.t_plain_us[pending_plain_band];
    t = spec_ewma(t, ms * 1000.0, 0.25);
    // The same sample also refines the persisted c(0) ring, which is what a
    // later process starts from (the live gate still prices from the band).
    spec_note_step_ms(m, session.n_ctx, 0, ms);
    spec_refine_cost(m, session.n_ctx, policy, 0);
  };
  // A verify that cannot execute (its buffers do not fit the device pool)
  // costs the call its speculation, not its tokens: from then on the loop
  // takes the plain step and never orders another verify. The failed verify
  // had already pushed the fed token into the drafter's index, so the next
  // iteration must not push the same token twice.
  bool verify_unavailable = false;
  bool push_skip = false;

  while (step < limit) {
    ++g_spec_counters.iterations;
    // The previous plain step's device time, read now that its readback (or a
    // verify's sync) has completed the stream. Never waits: a pair that is
    // still not ready is dropped.
    drain_plain_timing();
    const auto iter_start = std::chrono::steady_clock::now();
    // A page-sized set stops at its capacity, a full one at n_ctx.
    const uint64_t pos_limit = kv_position_limit(session);
    if (L + 1 > pos_limit) {
      std::cerr << "[spec] the session cache is full at position " << L << "\n";
      break;
    }
    // The drafter may propose at most what the cache can verify in one step:
    // k+1 rows at positions L..L+k must fit.
    //
    // The drafter learns the fed token once per iteration, but the update is
    // deferred: an iteration that proposes flushes it first (the proposal must
    // see it), and a plain step — which proposes nothing — runs it after the
    // launch, overlapping the GPU. A k = 0 iteration therefore costs exactly
    // the spec-off one-decode-step function plus the n-gram index write the
    // next proposal needs, never host table work in front of a launch.
    bool pushed = push_skip;
    push_skip = false;
    const auto ensure_pushed = [&] {
      if (!pushed) {
        drafter->push(token);
        pushed = true;
      }
    };
    // A verify with k drafts runs the smallest row bucket >= k+1 at positions
    // L..L+bucket-1, padding included, so the cache must hold the bucket and
    // not just the k+1 positions the drafts occupy.
    const uint64_t max_rows = std::min<uint64_t>(
        pos_limit - L, uint64_t(planner::kMaxVerifyRows));
    // The cache's room and the set's servable limit both bound the bucket: a
    // set trimmed under memory pressure has no runtime above its limit, and a
    // verify there would fail inside the request.
    int usable_bucket = verify_bucket_at_most(int(max_rows));
    const int width_limit = verify_width_limit(m, session.n_ctx, session);
    if (width_limit > 0 && width_limit < usable_bucket)
      usable_bucket = verify_bucket_at_most(width_limit);
    // A width is usable only if its verify can run now. A captured width has
    // its buffers resident and is always usable. A recipe with no captured
    // step builds the width inside the verify, at the width the proposal needs;
    // with the device below the warm headroom that build cannot succeed, so the
    // loop prices the width unusable here and takes the plain step instead —
    // its floor — rather than attempting a verify (and a build) that must fail.
    // A width the set already holds needs no headroom: its buffers are claimed,
    // and the warm-up that priced the curve built them for exactly this use.
    // A width that was built and discarded once is not attempted again here.
    // The availability a new build may draw on includes the bytes the pool has
    // parked: growing or reallocating a session's cache parks the old runtimes'
    // buffers, and acquire() hands them back when a request does not fit.
    while (usable_bucket >= 2) {
      if (verify_capturable(m)) {
        if (verify_priceable(m, session.n_ctx, usable_bucket, session)) break;
      } else if (verify_resident(m, session.n_ctx, usable_bucket, session)) {
        break;
      } else if (verify_trimmed(m, session.n_ctx, usable_bucket, session)) {
        // Stepped over: see the width it falls back to.
      } else {
        uint64_t avail_b = 0;
        const bool ok = planner::device::available_bytes(&avail_b);
        if (!ok || avail_b >= kVerifyWarmHeadroomBytes) break;
      }
      usable_bucket = verify_bucket_at_most(usable_bucket - 1);
    }
    const uint64_t room =
        usable_bucket >= 2
            ? std::min<uint64_t>(uint64_t(cap), uint64_t(usable_bucket - 1))
            : 0;
    size_t k = 0;
    bool warm = false;         // a warm-up iteration (forced k drafts)
    bool measure = false;      // ... whose time is c(k) (its second pass)
    bool finish_warm = false;  // the last measurement: persist after timing
    bool bootstrap_iter = false;  // a bootstrap verify (evidence input)
    bool loss_plain = false;      // a plain step ordered by the stop loss
    bool closed_iter = false;     // a plain step decided with the gate closed
    size_t match_n = 0;        // S4: n-gram length behind this proposal
    SpecDiagKind diag_kind = SpecDiagKind::Fixed;
    // Ask the drafter for at most `budget` drafts and price the lookup. The
    // CPU cost is measured so the objective charges proposal work explicitly
    // (today it is negligible; a draft model's cost belongs in the same slot).
    const auto propose_with = [&](size_t budget) -> size_t {
      ensure_pushed();
      const auto t0 = std::chrono::steady_clock::now();
      const size_t got = drafter->propose(std::span<uint64_t>(drafts, budget),
                                          &match_n);
      if (adaptive && got > 0 && got <= size_t(SpecLengthPolicy::kMax)) {
        const double dt = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        double& avg = policy.draft_us[got];
        avg = avg > 0.0 ? 0.7 * avg + 0.3 * dt : dt;
      }
      return got;
    };
    if (repeat) {
      k = size_t(room);
      for (uint64_t i = 0; i < room; ++i) drafts[i] = token;
    } else if (adaptive) {
      if (policy.warm_next >= 0) {
        if (uint64_t(policy.warm_next) <= room) {
          // Warm-up: force k drafts so the iteration's cost is c(k). Each k is
          // run twice: the first pass absorbs the one-time cost of building and
          // capturing that row-count's verify runtime, the second is timed.
          // Forced drafts are proposals only; the verifier decides the run.
          if (policy.warm_next == 0 && !policy.warm_primed)
            tune::trace_event("measure", "spec-length", policy.key,
                              spec_kernel_fingerprint(),
                              __builtin_FUNCTION());
          k = size_t(policy.warm_next);
          warm = true;
          diag_kind = SpecDiagKind::Warm;
          measure = policy.warm_primed;
          if (policy.warm_primed) {
            policy.warm_primed = false;
            const int64_t next = spec_warm_step(policy.warm_next);
            if (next < 0)
              finish_warm = true;
            else
              policy.warm_next = next;
          } else {
            policy.warm_primed = true;
          }
          for (size_t i = 0; i < k; ++i) drafts[i] = token;
        } else {
          // No room left for the next length: finish with what is measured.
          spec_policy_store(policy);
          policy.warm_next = -1;
        }
      }
      if (!warm) {
        const uint64_t max_k = std::min<uint64_t>(uint64_t(cap), room);
        if (adaptive && policy.loss.closed()) {
          // The realized-gain stop loss closed the gate: a plain step spending
          // one of the closure's budget. The cooldown is a plain stretch, not
          // exploration — no proposal, no verify — so it costs nothing beyond
          // the plain step it is. The closed-gate shadow resumes when the
          // budget runs out, with a fresh evidence period.
          ++g_spec_counters.shadow_steps;
          ++policy.shadow_steps;
          ++policy.shadow_decisions;
          policy.loss.consume();
          loss_plain = true;
          closed_iter = true;
          policy.current_k = 0;
          k = 0;
          diag_kind = SpecDiagKind::Plain;
        } else if (adaptive && step == first_step) {
          // The first generated token must not wait on a verify: an adaptive
          // call starts with one plain step (exactly the spec-off step), so a
          // request's time to first token does not depend on the policy's
          // choice. The bootstrap and the exploration start at the second
          // iteration, where their cost is amortized over the decode.
          k = 0;
        } else if (policy.bootstrap_left > 0) {
          // B7 v2 bootstrap: real drafter proposals at the affordable depth.
          // No synthetic last-token draft — that probe measured the drafter's
          // rejection, not its availability. A proposal verifies (and teaches
          // the per-position hazards); a miss costs only the lookup, so it
          // spends no verification budget and starts no rejection streak — the
          // first match of a code-edit turn arrives at step 6..17, after a
          // fixed-size iteration budget would already have expired. The
          // bootstrap ends after kSpecBootstrapObs real verifications or the
          // abort streak; a call that never matches within the shadow's dense
          // look window hands over to the closed gate.
          ++g_spec_counters.bootstrap_steps;
          bootstrap_iter = true;
          diag_kind = SpecDiagKind::Bootstrap;
          k = max_k > 0 ? propose_with(size_t(max_k)) : 0;
          if (k == 0) {
            ++g_spec_counters.proposal_misses;
            if (++policy.bootstrap_looks >= kShadowSteps)
              policy.bootstrap_left = 0;
          } else {
            ++g_spec_counters.bootstrap_verifies;
            --policy.bootstrap_left;
          }
        } else if (!policy.gate_open) {
          // Part 2: the gate starts closed and opens only on a measurement.
          // A proposal is shadow-scored — its drafts compared with the tokens
          // the plain path emits — and its expected accepted tokens are priced
          // against the live break-even L*(k) = c(k)/c(0) - 1. When they clear
          // that bar with the margin, the gate opens and this iteration
          // verifies the proposal. Until then the plain step runs.
          // After kShadowSteps closed iterations with no proposal within half
          // of opening, the shadow drafts sparsely (every kShadowSparseEvery-th
          // step) until a sample reaches three quarters; a workload with no
          // repetitions then pays one table read per eight steps.
          ++g_spec_counters.shadow_steps;
          ++g_spec_counters.policy_steps;
          ++policy.shadow_steps;
          ++policy.shadow_decisions;
          closed_iter = true;
          const bool forced = spec_force_closed();
          const bool due = !forced && max_k > 0 &&
                           (!policy.shadow_sparse ||
                            policy.shadow_steps % kShadowSparseEvery == 0);
          // A round in flight is being scored against the plain tokens this
          // step emits; a second proposal now would throw its evidence away.
          // Wait for it to end, then look again on the next due step.
          const bool look = due && !policy.sh_pending;
          size_t got = 0;
          int64_t chosen = 0;
          double c0 = 0.0;
          std::array<double, SpecLengthPolicy::kMax + 1> prices{};
          std::array<double, SpecLengthPolicy::kMax + 1> e_b{};
          if (look) {
            ++policy.shadow_looks;
            const auto t_draft = std::chrono::steady_clock::now();
            got = propose_with(size_t(max_k));
            const double draft_us =
                std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t_draft)
                    .count();
            policy.shadow_draft_us += draft_us;
            policy.shadow_draft_us_total += draft_us;
            if (spec_diag_enabled())
              std::fprintf(stderr,
                           "[spec-look] L=%llu max_k=%llu got=%zu match_n=%zu "
                           "pending=%d\n",
                           (unsigned long long)L,
                           (unsigned long long)max_k, got, match_n,
                           policy.sh_pending ? 1 : 0);
          }
          if (got > 0) {
            ++policy.shadow_hits;
            // Hold the proposal for scoring: the plain path's next emissions
            // decide its accepted prefix, and that prefix is the observation
            // the gate's next decision reads (Part 2b). The comparison is one
            // integer per emitted token after the token is in hand, so the
            // shadow never adds work in front of a launch.
            policy.sh_pending = true;
            policy.sh_base = L;
            policy.sh_bucket = spec_bucket_of(match_n);
            policy.sh_len = uint32_t(got);
            policy.sh_pos = 0;
            for (size_t i = 0; i < got; ++i)
              policy.sh_drafts[i] = drafts[i];
            // Price only a proposal. A shadow iteration with nothing to
            // decide must cost the plain step and the drafter's table read,
            // not the price table: the closed cell's overhead is what decides
            // whether `auto` generalizes (Part 2b). A forced-closed run never
            // proposes, so it pays nothing here either.
            spec_policy_refresh_live(m, policy);
            spec_policy_prices(m, policy, spec_band_of(L), int64_t(max_k),
                               &prices);
            policy.live_cost = prices;
            const double plain_us = spec_plain_us(policy, L);
            // c(0) is the same priced curve's plain step, so L* is defined
            // against the price the lengths are priced by.
            c0 = prices[0] > 0.0 ? prices[0] : plain_us;
            // The proposal's match length picks the confidence bucket the
            // open gate's veto prices with, so both paths score a proposal
            // by the same evidence.
            const size_t b = spec_bucket_of(match_n);
            for (int64_t kk = 0; kk <= int64_t(got); ++kk)
              e_b[size_t(kk)] = spec_bucket_expected(policy, kk, b);
            chosen = spec_gate_choose(
                std::span<const double>(prices.data(), got + 1),
                std::span<const double>(e_b.data(), got + 1), c0,
                int64_t(got), -1, spec_gate_margin());
            // No evidence at all: learn shallow, exactly as the open path
            // does, so the opening verify cannot buy a deep price for a
            // shallow lesson.
            if (chosen > 0 && policy.obs_count < kSpecBucketMin)
              chosen = std::min<int64_t>(chosen, kSpecFirstDepth);
            // A curve with no real verify sample prices every length above it
            // from the synthetic anchors, whose slope under-prices a real
            // draft's expert movement on the guarded expert recipes. The first
            // verify is the slope lesson: any length measures it, so it is
            // taken at the shortest length rather than at a depth only the
            // unvalidated anchors license. (Measured on the qwen3.6 novel: one
            // blind k=5 opening verify cost 435 ms for two tokens, ~1% of the
            // run, against anchors that had promised 123 ms.)
            if (chosen > 0 && !(policy.ratio_all > 0.0))
              chosen = std::min<int64_t>(chosen, 1);
            const double near = spec_break_even_near(
                std::span<const double>(prices.data(), got + 1),
                std::span<const double>(e_b.data(), got + 1), c0,
                int64_t(got), spec_gate_margin());
            policy.shadow_near_max = std::max(policy.shadow_near_max, near);
            if (policy.shadow_sparse && near >= kShadowDenseAbove) {
              policy.shadow_sparse = false;
              if (spec_diag_enabled())
                std::fprintf(stderr,
                             "[spec-shadow] sparse=0 steps=%llu near=%.2f\n",
                             (unsigned long long)policy.shadow_steps, near);
            }
          } else if (look) {
            ++g_spec_counters.proposal_misses;
          }
          if (chosen > 0) {
            // The gate opens on this iteration's verify: the scored round it
            // would otherwise start is superseded by the real one.
            policy.sh_pending = false;
            const uint64_t closed_for = policy.shadow_steps;
            policy.gate_open = true;
            policy.shadow_sparse = false;
            policy.shadow_steps = 0;
            policy.shadow_near_max = 0.0;
            policy.shadow_draft_us = 0.0;
            policy.shadow_emitted = 0;
            // A reopened gate starts its stop loss from a fresh window. The
            // budget and the consecutive-close streak are not reset: they are
            // what escalates a workload that keeps oscillating (a close, a
            // reopen, another close doubles the next plain stretch).
            policy.loss.clear_window();
            k = std::min<size_t>(size_t(chosen), got);
            policy.current_k = int64_t(k);
            ++g_spec_counters.gate_opens;
            diag_kind = SpecDiagKind::Policy;
            if (spec_diag_enabled())
              std::fprintf(stderr,
                           "[spec-gate] open k=%lld got=%zu c0=%.0f c=%.0f "
                           "L*=%.2f E=%.2f closed_steps=%llu\n",
                           (long long)k, got, c0, prices[k],
                           c0 > 0 ? prices[k] / c0 - 1.0 : 0.0, e_b[k],
                           (unsigned long long)closed_for);
          } else {
            if (!policy.shadow_sparse && !forced &&
                policy.shadow_steps >= kShadowSteps &&
                policy.shadow_near_max < kShadowSparseBelow) {
              policy.shadow_sparse = true;
              if (spec_diag_enabled())
                std::fprintf(stderr,
                             "[spec-shadow] sparse=1 steps=%llu near_max=%.2f\n",
                             (unsigned long long)policy.shadow_steps,
                             policy.shadow_near_max);
            }
            policy.current_k = 0;
            k = 0;
            diag_kind = SpecDiagKind::Plain;
          }
        } else {
          // Part 1b: the live gate. Prices come from the refined curve plus
          // this recipe's expected expert movement at the measured upload
          // bandwidth, corrected by the measured-over-predicted ratio; the
          // reference is this depth band's measured plain-step time, not the
          // load anchor.
          spec_policy_refresh_live(m, policy);
          std::array<double, SpecLengthPolicy::kMax + 1> prices{};
          spec_policy_prices(m, policy, spec_band_of(L), int64_t(max_k),
                             &prices);
          policy.live_cost = prices;
          const double plain_us = spec_plain_us(policy, L);
          const double c0 = prices[0] > 0.0 ? prices[0] : plain_us;
          ++g_spec_counters.gate_open_steps;
          std::array<double, SpecLengthPolicy::kMax + 1> e{};
          for (int64_t kk = 0; kk <= int64_t(max_k); ++kk)
            e[size_t(kk)] = spec_policy_expected(policy, kk);
          const int64_t current_before = policy.current_k;
          int64_t chosen = spec_gate_choose(
              std::span<const double>(prices.data(), size_t(max_k) + 1),
              std::span<const double>(e.data(), size_t(max_k) + 1), c0,
              int64_t(max_k), policy.current_k, spec_gate_margin());
          // No evidence at all: learn shallow (kSpecFirstDepth). Every bucket
          // is empty here, so no bucket's own hazards could license a deep
          // length either; only the neutral prior could.
          if (chosen > 0 && policy.obs_count < kSpecBucketMin)
            chosen = std::min<int64_t>(chosen, kSpecFirstDepth);
          // The first verify of a curve with no real sample is the slope
          // lesson (see the closed-gate path): take it at the shortest length.
          if (chosen > 0 && !(policy.ratio_all > 0.0))
            chosen = std::min<int64_t>(chosen, 1);
          bool probe = false;
          // Deep-probe: the policy is verifying and has not seen a rejection in
          // a while, but rounds at k < max_k only supply evidence at positions
          // <= k. Refresh the deep reach by verifying at the full allowed depth
          // once per cadence.
          if (chosen > 0 && policy.current_k > 0 &&
              policy.current_k < int64_t(max_k) &&
              policy.full_run >= kSpecProbeRun &&
              policy.since_probe >= kSpecProbeEvery) {
            chosen = int64_t(max_k);
            probe = true;
          }
          ++g_spec_counters.policy_steps;
          diag_kind = probe ? SpecDiagKind::Probe : SpecDiagKind::Policy;
          if (probe) {
            policy.since_probe = 0;
            ++g_spec_counters.probe_verifies;
          }
          if (chosen > 0) {
            k = propose_with(size_t(chosen));
            if (k == 0) {
              ++g_spec_counters.proposal_misses;
              policy.current_k = 0;
            } else {
              // The match length buckets this proposal's confidence: a bucket
              // in which matches this long have survived less often than the
              // window at large re-prices the lengths actually drafted, and a
              // cheaper shorter length may survive the veto the chosen one
              // does not. The veto applies to deep probes too: a probe is
              // evidence gathering, and the evidence a bucket already holds
              // says whether this proposal's match is worth the deep price.
              const size_t b = spec_bucket_of(match_n);
              std::array<double, SpecLengthPolicy::kMax + 1> e_b{};
              for (int64_t kk = 0; kk <= int64_t(k); ++kk)
                e_b[size_t(kk)] = spec_bucket_expected(policy, kk, b);
              const int64_t again = spec_gate_choose(
                  std::span<const double>(prices.data(), size_t(k) + 1),
                  std::span<const double>(e_b.data(), size_t(k) + 1), c0,
                  int64_t(k), policy.current_k, spec_gate_margin());
              if (spec_diag_enabled())
                std::fprintf(stderr,
                             "[spec-veto] n=%zu b=%zu rounds=%zu gain=%.2f/%llu "
                             "a=%.2f r=%.2f q=%.4f b_a=%.2f b_r=%.2f "
                             "b_q=%.4f chosen=%lld got=%lld E_b=%.2f c=%.0f "
                             "again=%lld\n",
                             match_n, b, policy.b_count[b],
                             policy.bucket_gain[b],
                             (unsigned long long)policy.bucket_gain_n[b],
                             policy.censor.a, policy.censor.r, policy.censor.q(),
                             policy.b_censor[b].a, policy.b_censor[b].r,
                             policy.b_censor[b].q(), (long long)chosen,
                             (long long)k, e_b[size_t(k)],
                             prices[size_t(k)], (long long)again);
              if (again > 0) {
                policy.current_k = again;
                k = size_t(again);
              } else {
                policy.current_k = 0;
                k = 0;
                diag_kind = SpecDiagKind::Plain;
              }
            }
          } else {
            policy.current_k = 0;
            if (max_k > 0 && policy.since_explore >= kSpecExploreSpacing) {
              // k = 0 but the recovery lookup is due: ask the drafter, at the
              // cheapest verify depth, whether this workload has started to
              // repeat. The lookup is a table read and costs nothing; only a
              // match *and* a full credit unit spends a verify, so a
              // non-repetitive workload never pays for the recovery path.
              const uint64_t depth = std::min<uint64_t>(
                  uint64_t(kSpecExploreDepth), max_k);
              const size_t got = propose_with(size_t(depth));
              policy.since_explore = 0;
              if (got > 0) {
                if (policy.explore_credit >= kSpecExploreCreditMilli) {
                  k = got;
                  policy.explore_credit = 0;
                  ++g_spec_counters.explore_verifies;
                  diag_kind = SpecDiagKind::Explore;
                }
              } else {
                ++g_spec_counters.proposal_misses;
              }
            }
          }
          spec_diag_live_choice(int64_t(max_k), chosen, current_before,
                                plain_us, policy, prices, e);
        }
        // A k = 0 policy iteration earns explore credit (rate-limited), and a
        // plain iteration advances the spacing counter. A stop-loss step earns
        // nothing: the cooldown is a plain stretch, not exploration.
        if (k == 0 && !bootstrap_iter && !loss_plain) {
          policy.explore_credit = std::min(
              kSpecExploreCreditMilli,
              policy.explore_credit + kSpecExploreRateMilli);
          ++policy.since_explore;
        }
      }
    } else {
      ensure_pushed();
      k = drafter->propose(std::span<uint64_t>(drafts, size_t(room)),
                           &match_n);
    }

    // S4: when the policy chooses k = 0 it never asks the drafter, which leaves
    // "the tables had no match" and "a match existed but was not worth a
    // verify" indistinguishable in the record. Probe anyway: propose reads the
    // tables and does not mutate them, so the shadow lookup changes nothing.
    if (spec_diag_enabled() && k == 0 && !repeat) {
      ensure_pushed();
      uint64_t probe[kSpecMaxDrafts];
      const size_t probe_room =
          size_t(std::min<uint64_t>(uint64_t(cap), room));
      (void)drafter->propose(std::span<uint64_t>(probe, probe_room),
                             &match_n);
    }

    if (spec_diag_enabled() && adaptive)
      policy.dec_us += std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - iter_start)
                           .count();
    // spec-r3: force every adaptive iteration to the plain path.
    if (adaptive && spec_force_plain()) {
      k = 0;
      warm = false;
      measure = false;
      finish_warm = false;
      bootstrap_iter = false;
    }
    // A verify that failed to execute is not retried under the same memory
    // pressure: the plain step is the floor this loop can always run.
    if (verify_unavailable) {
      k = 0;
      warm = false;
      measure = false;
      finish_warm = false;
      bootstrap_iter = false;
      if (adaptive) policy.warm_next = -1;
    }

    if (k == 0) {
      // The plain step is exactly the spec-off loop's one-decode-step
      // function. The fed token is seeded into the device slot unless the
      // previous iteration was also a plain step: its argmax wrote exactly
      // this token into the slot the embedding reads, so the upload would be
      // the same value again. The drafter's index update rides the launch.
      const bool staged = prev_plain && rt.cuda->decode_chunk() == 1;
      if (!staged && !rt.cuda->seed_token(token)) {
        std::cerr << "[spec] the k == 0 decode step failed to stage the token "
                     "at position " << L << "\n";
        break;
      }
      prev_plain = true;
      // Every adaptive plain step records its own event pair; the pair is read
      // on the next iteration (drain_plain_timing), so no step waits for it.
      const bool time_step = adaptive && spec_time_steps() && rt.prog != nullptr;
      pending_plain_band = spec_band_of(L);
      const int64_t next = greedy_step(rt, token, L, replay_ok, ensure_pushed,
                                       nullptr, time_step,
                                       time_step ? &pending_plain_timed
                                                 : nullptr);
      if (next < 0) {
        std::cerr << "[spec] the k == 0 decode step failed at position " << L
                  << "\n";
        break;
      }
      // Every real plain step feeds the host-wall reference the realized-gain
      // ledger divides by (Part 2a), and its depth band's live plain time —
      // the only plain-step time the policy prices with; the device event pair
      // is diagnostic. It is measured around the launch and the token
      // readback, so it includes the host side the device time leaves out.
      // The same sample refines the persisted c(0) ring a later process
      // starts from.
      if (adaptive && !warm) {
        const double wall_us = std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - iter_start)
                                   .count();
        if (wall_us > 0.0) {
          policy.w_plain_us = spec_ewma(policy.w_plain_us, wall_us, 0.25);
          double& t = policy.t_plain_us[spec_band_of(L)];
          t = spec_ewma(t, wall_us, 0.25);
          spec_note_step_ms(m, session.n_ctx, 0, wall_us / 1000.0);
          spec_refine_cost(m, session.n_ctx, policy, 0);
        }
      }
      // S4: a plain step is a proposal of length 0 (the drafter missed or the
      // policy chose k = 0) that emits the verifier's own token.
      if (spec_diag_enabled()) {
        spec_diag_record(step, L, /*k=*/0, /*accepted=*/0, /*emitted=*/1,
                         match_n,
                         diag_kind == SpecDiagKind::Explore
                             ? SpecDiagKind::Explore
                             : SpecDiagKind::Plain,
                         policy.alpha, iter_start);
        spec_diag_emit(uint64_t(next));
      }
      // A bootstrap iteration the drafter had nothing for never reaches here:
      // it took the plain step above without spending budget or streak (the
      // branch counted its look). Only a rejected proposal is a rejection.
      // The emit hook sees the token before it is committed. A plain step
      // commits as one token or not at all, so a take of 0 stops the run with
      // the session exactly where the step found it.
      if (emit_take(on_emit, &next, 1) == 0) break;
      // Part 2b shadow scoring: the token the plain path just emitted is the
      // verifier's own answer at this position, so comparing the held
      // proposal's draft here measures exactly what verifying it would have.
      // The round ends at the first miss — its accepted prefix is then known
      // — or when every draft matched; either way the observation is recorded
      // for the gate's next decision and for the bucket the proposal came
      // from. A position that passed without a plain emission (a verify took
      // over) ends the round unscored rather than guessing.
      // The draft indexes the token following its preceding position: the
      // proposal was made with the fed token at sh_base, so its drafts[0] is
      // the token this very step samples (the verifier's row 0, the same
      // comparison its accept loop makes), drafts[1] the next step's, and so
      // on.
      if (policy.sh_pending) {
        const bool expected = L == policy.sh_base + policy.sh_pos;
        if (expected && policy.sh_pos < policy.sh_len &&
            policy.sh_drafts[policy.sh_pos] == uint64_t(next)) {
          // Score only the first kShadowEvalCap positions: a prefix that
          // matches all of them is a right-censored full run (the continuation
          // reached at least that far), recorded as (cap, cap) — not a run that
          // ended in a rejection.
          const uint32_t target =
              std::min<uint32_t>(policy.sh_len, kShadowEvalCap);
          if (++policy.sh_pos >= target) {
            spec_shadow_observe(policy, policy.sh_bucket, policy.sh_pos,
                                policy.sh_pos);
            policy.sh_pending = false;
          }
        } else if (expected) {
          // A miss inside the scored horizon: accepted < k is an uncensored
          // rejection, recorded against the same k the full-run branch would
          // have used.
          spec_shadow_observe(policy, policy.sh_bucket,
                              std::min<uint32_t>(policy.sh_len, kShadowEvalCap),
                              policy.sh_pos);
          policy.sh_pending = false;
        } else if (L > policy.sh_base + policy.sh_pos) {
          // The round's positions passed without plain steps to score them
          // (a verify took over); it is not evidence.
          policy.sh_pending = false;
        }
      }
      // The closed gate's host ledger: the drafter CPU this period spent per
      // emitted token. A forced-closed run never drafts, so its ratio is 0.
      if (closed_iter) {
        ++policy.shadow_emitted;
        ++policy.shadow_emitted_total;
      }
      // The fed token is now resident; the sampled one is emitted but not fed.
      ++L;
      tokens[step] = next;
      if (first_out && step == 1)
        *first_out = std::chrono::steady_clock::now();
      const bool stop = program_stop(p, next, step);
      token = static_cast<uint64_t>(next);
      ++step;
      ++g_spec_counters.plain_steps;
      ++g_spec_counters.k_hist[0];
      ++g_spec_counters.emitted_tokens;
      if (measure) {
        policy.cost_us[0] = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - iter_start).count();
        if (finish_warm) {
          policy.warm_next = -1;
          spec_policy_store(policy);
          spec_log_breakeven(policy);
        }
      }
      if (stop) break;
      continue;
    }

    // A verify writes one token per row, so the next iteration stages its own.
    prev_plain = false;
    // verify: [last token, drafts...] at L..L+k, one row per position.
    feed.assign(size_t(k) + 1, 0);
    feed[0] = token;
    std::copy_n(drafts, k, feed.begin() + 1);
    rows.assign(size_t(k) + 1, -1);
    // 2g: lead the verify's layer-0 fetch with the drafts' predicted experts.
    // Before the launch, so the uploads overlap the verify's own GPU work; the
    // verify's fetch then finds the slots resident. Advisory only (see
    // draft_prefetch_layer0).
    if (k > 0)
      draft_prefetch_layer0(m, std::span<const uint64_t>(feed.data(),
                                                         feed.size()));
    const diag::SpecDiagSnapshot diag_before =
        diag_on ? diag::spec_diag_snapshot() : diag::SpecDiagSnapshot{};
    const bool verify_ok = verify_step_spine_cuda(m, feed, L, session, rows);
    if (!verify_ok) {
      std::cerr << "[spec] the verify step failed at position " << L
                << "; falling back to plain steps\n";
      // A failed verify may have left some scans tentative; drop them so the
      // session's states are back at their committed position. The rows it
      // did write lie at and past L, where the plain steps that follow
      // overwrite them in order (the same rollback rejected drafts take).
      if (model_has_recurrent_state(m)) verify_resolve_states(m, session, 0);
      // A buffer the device pool could not serve (e.g. under a pool that has
      // taken all free VRAM) latches CUDA's last error; the GGML-derived
      // kernels return the previous error from cudaFuncSetAttribute and would
      // abort on it. The failure is handled here, so consume the error before
      // the next launch.
      clear_cuda_oom();
      verify_unavailable = true;
      push_skip = pushed;
      continue;
    }
    if (diag_on) {
      VerifyWall w;
      w.iter = size_t(g_spec_counters.iterations);
      w.k = k;
      w.wall_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - iter_start)
                      .count();
      w.before = diag_before;
      w.after = diag::spec_diag_snapshot();
      verify_walls.push_back(w);
    }

    // accept + emit: the run is the accepted drafts plus the verifier's token,
    // truncated at a stop token or the caller's bound (spec_accept_run). The
    // valid KV length advances by the emitted count: the verify appended k+1
    // rows, but only `token` and the emitted run's fed tokens are live (the
    // last emitted token is sampled, not fed). Rows past them are dead entries
    // no later attention extent reaches (an extent at p reads only positions
    // <= p) and the next steps overwrite in order — the same rollback the
    // rejected drafts take.
    uint64_t run[kSpecMaxDrafts + 1];
    const SpecAccept decision =
        spec_accept_run(std::span<const uint64_t>(drafts, k),
                        std::span<const int64_t>(rows.data(), rows.size()),
                        p.eos_tokens, step, limit,
                        std::span<uint64_t>(run, size_t(k) + 1));
    if (spec_diag_enabled()) {
      spec_diag_record(step, L, k, decision.accepted, decision.emitted,
                       match_n, diag_kind, policy.alpha, iter_start);
      for (size_t i = 0; i < decision.emitted; ++i) spec_diag_emit(run[i]);
    }
    ++g_spec_counters.verify_steps;
    ++g_spec_counters.k_hist[size_t(k)];
    g_spec_counters.draft_tokens += k;
    g_spec_counters.accepted_tokens += decision.accepted;
    g_spec_counters.emitted_tokens += decision.emitted;
    // B7 v2 bookkeeping: a warm-up iteration prices c(k); every other one is
    // real evidence and feeds the bounded (proposed, accepted) window
    // (warm-up drafts are forced, so their acceptance says nothing).
    if (measure) {
      policy.cost_us[k] = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - iter_start).count();
      if (finish_warm) {
        policy.warm_next = -1;
        spec_policy_store(policy);
        spec_log_breakeven(policy);
      }
    } else if (adaptive && !warm) {
      spec_policy_observe(policy, k, decision.accepted);
      ++policy.since_explore;
      if (bootstrap_iter) {
        ++policy.bootstrap_obs;
        const uint64_t abort_after = spec_bootstrap_abort();
        policy.bootstrap_streak =
            decision.accepted == 0 ? policy.bootstrap_streak + 1 : 0;
        // Handover: enough real verifications to choose, or the workload is
        // not matching (a run of empty/zero-accept proposals).
        if (policy.bootstrap_obs >= kSpecBootstrapObs ||
            (abort_after > 0 && policy.bootstrap_streak >= abort_after))
          policy.bootstrap_left = 0;
      }
    }
    if (decision.emitted == 0) {  // the bound was already reached
      if (model_has_recurrent_state(m)) verify_resolve_states(m, session, 0);
      break;
    }
    // The emit hook sees the run in order before it is committed. A stop
    // inside the batch commits only the tokens it took; the verify rows past
    // them are dead (the same rollback a rejected draft takes), so the
    // session stops at exactly the token the caller stopped on.
    size_t emit_n = size_t(decision.emitted);
    if (on_emit) {
      const std::vector<int64_t> batch(run, run + decision.emitted);
      emit_n = emit_take(on_emit, batch.data(), batch.size());
      if (emit_n < decision.emitted)
        g_spec_counters.emitted_tokens -= decision.emitted - emit_n;
    }
    // Resolve the verify's tentative recurrent scans: exactly the rows this
    // run keeps are committed (the same kernel over the journaled inputs, so
    // the state matches plain decoding them) and the rest are dropped.
    if (model_has_recurrent_state(m) &&
        !verify_resolve_states(m, session, uint64_t(emit_n)))
      break;
    if (emit_n == 0) break;
    // Realized gain (Part 1b): the tokens this verify emitted times this depth
    // band's plain step, over the verify's own device time, charged after the
    // resolve so a recurrent commit is on the verify's side of the ledger. The
    // stop loss closes the gate once the mean of the last eight is under 1.0.
    // The same round feeds the drafter-confidence bucket of its match length.
    if (adaptive && !warm) {
      const size_t b = spec_bucket_of(match_n);
      if (k > 0) {
        spec_bucket_observe(policy, b, k, decision.accepted);
        const double r = double(decision.accepted) / double(k);
        ++policy.bucket_n[b];
        policy.bucket_rate[b] =
            policy.bucket_n[b] > 1
                ? 0.75 * policy.bucket_rate[b] + 0.25 * r
                : r;
      }
      // Part 2: the realized gain is host wall on both sides. A verify that
      // the device counters price under its host cost (the round-20 finding)
      // must not keep the gate open on the device number alone: the verify
      // iteration's own wall — proposal, launch, readback and the recurrent
      // resolve — is what the plain steps it replaced would have paid.
      const double iter_wall_us = std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() -
                                      iter_start)
                                      .count();
      if (iter_wall_us > 0.0)
        policy.w_verify_us[k] =
            spec_ewma(policy.w_verify_us[k], iter_wall_us, 0.25);
      // The live price of this verify is the same whole-iteration wall the
      // realized gain is measured with (Part 2a): a verify step's proposal,
      // launch, readback, recurrent resolve and emission are all work the
      // plain steps it replaced would have paid, and the plain step's own
      // price is measured over its whole iteration too. Pricing the verify
      // kernel's call alone leaves the resolve and the host bookkeeping out
      // of the curve the gate buys at — on the mixture-of-experts guarded
      // recipe that resolve is tens of ms, enough to make a break-even length
      // look profitable (the qwen36 novel cell opened and lost ~1%). The
      // band's measured verify time and the ratio against the predicted
      // anchors are correction terms to the same curve, so they take the same
      // basis. The ratio is clamped where it is used, not where stored.
      if (iter_wall_us > 0.0) {
        spec_note_step_ms(m, session.n_ctx, int(k), iter_wall_us / 1000.0);
        spec_refine_cost(m, session.n_ctx, policy, int(k));
        const size_t vband = spec_band_of(L);
        policy.t_verify_us[size_t(k)][vband] =
            spec_ewma(policy.t_verify_us[size_t(k)][vband], iter_wall_us, 0.25);
        spec_policy_refresh_live(m, policy);
        std::array<double, SpecLengthPolicy::kMax + 1> pred{};
        spec_policy_prices(m, policy, vband, int64_t(k), &pred,
                          /*apply_ratio=*/false);
        if (pred[size_t(k)] > 0.0) {
          const double r = policy.t_verify_us[size_t(k)][vband] /
                           pred[size_t(k)];
          policy.ratio[k] = spec_ewma(policy.ratio[k], r, 0.25);
          policy.ratio_all = spec_ewma(policy.ratio_all, r, 0.25);
        }
      }
      if (iter_wall_us > 0.0 && policy.w_plain_us > 0.0) {
        const double gain =
            double(decision.accepted + 1) * policy.w_plain_us / iter_wall_us;
        // The bucket's own ledger: what a verify of a proposal this well
        // matched actually paid. It is the same quantity the stop loss
        // watches, bucketed by drafter confidence rather than averaged over
        // all of them — a copy-heavy bucket that pays must not be closed along
        // with a short-match bucket that does not.
        if (k > 0) {
          ++policy.bucket_gain_n[b];
          policy.bucket_gain[b] =
              policy.bucket_gain_n[b] > 1
                  ? 0.75 * policy.bucket_gain[b] + 0.25 * gain
                  : gain;
        }
        if (policy.loss.observe(gain)) {
          policy.gate_open = false;
          policy.shadow_steps = 0;
          policy.shadow_sparse = false;
          policy.shadow_near_max = 0.0;
          policy.shadow_draft_us = 0.0;
          policy.shadow_emitted = 0;
          ++g_spec_counters.gate_closes;
          if (spec_diag_enabled())
            std::fprintf(stderr,
                         "[spec-loss] realized=%.3f plain=%.0f verify=%.0f "
                         "closed=%llu budget=%llu streak=%llu\n",
                         gain, policy.w_plain_us, iter_wall_us,
                         (unsigned long long)policy.loss.closed_left,
                         (unsigned long long)policy.loss.budget,
                         (unsigned long long)policy.loss.streak);
        }
      }
    }
    for (size_t i = 0; i < emit_n; ++i) {
      tokens[step + i] = int64_t(run[i]);
      if (first_out && step + i == 1)
        *first_out = std::chrono::steady_clock::now();
    }
    step += emit_n;
    L += emit_n;
    for (size_t i = 0; i + 1 < emit_n; ++i) drafter->push(run[i]);
    token = run[emit_n - 1];
    if (decision.stopped || emit_n < decision.emitted) break;
  }
  // A shadow round the call ended inside is evidence too: the plain path
  // confirmed the round's first sh_pos drafts in order — a miss would have
  // ended the round — so a verify of the same proposal would have accepted at
  // least that many. It is right-censored at sh_pos, so record (sh_pos,
  // sh_pos): a full run of sh_pos, not a rejection of sh_len. Recording the
  // lower bound carries the call's measurement to the next call instead of
  // discarding it; a round cut short is not a mis-measurement, it is an
  // unfinished one.
  if (adaptive && policy.sh_pending && policy.sh_pos > 0) {
    spec_shadow_observe(policy, policy.sh_bucket, policy.sh_pos, policy.sh_pos);
    policy.sh_pending = false;
  }
  // A run that ended before the warm-up finished stores what it measured; the
  // policy then compares only the lengths it has prices for.
  if (adaptive && policy.warm_next >= 0) spec_policy_store(policy);
  if (adaptive) spec_evidence_store(session, policy);
  if (spec_diag_enabled() && adaptive) {
    // The policy's end-of-call view: what it priced, what it observed, and
    // what it believed each length would emit. The per-decision scores are in
    // the [spec-choice] lines; this pins the state at the end of the call.
    const double shadow_us_per_token =
        policy.shadow_emitted_total > 0
            ? policy.shadow_draft_us_total /
                  double(policy.shadow_emitted_total)
            : 0.0;
    std::fprintf(stderr,
                 "[spec-policy] obs=%llu alpha=%.3f warm_next=%lld "
                 "bootstrap_obs=%llu gate=%d opens=%llu closes=%llu "
                 "open_steps=%llu shadow_steps=%llu sparse=%d "
                 "shadow_us_per_token=%.2f looks=%llu hits=%llu rounds=%llu "
                 "call_steps=%llu dec_us=%.0f E=",
                 (unsigned long long)policy.obs_count, policy.alpha,
                 (long long)policy.warm_next,
                 (unsigned long long)policy.bootstrap_obs,
                 policy.gate_open ? 1 : 0,
                 (unsigned long long)g_spec_counters.gate_opens,
                 (unsigned long long)g_spec_counters.gate_closes,
                 (unsigned long long)g_spec_counters.gate_open_steps,
                 (unsigned long long)g_spec_counters.shadow_steps,
                 policy.shadow_sparse ? 1 : 0, shadow_us_per_token,
                 (unsigned long long)policy.shadow_looks,
                 (unsigned long long)policy.shadow_hits,
                 (unsigned long long)policy.shadow_rounds,
                 (unsigned long long)policy.shadow_steps,
                 policy.dec_us);
    for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
      std::fprintf(stderr, "%s%.2f", k ? "," : "",
                   spec_policy_expected(policy, k));
    std::fprintf(stderr, " c=");
    for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
      std::fprintf(stderr, "%s%.0f", k ? "," : "",
                   policy.cost_us[size_t(k)]);
    std::fprintf(stderr, " d=");
    for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
      std::fprintf(stderr, "%s%.2f", k ? "," : "",
                   policy.draft_us[size_t(k)]);
    std::fprintf(stderr, "\n");
  }
  if (diag_on) {
    // One line for the whole call: what first-use work moved while the request
    // ran, and which verify iterations were outliers against their own median.
    const diag::SpecDiagSnapshot diag_exit = diag::spec_diag_snapshot();
    std::fprintf(stderr,
                 "[spec-diag] runtime_builds=%llu graph_captures=%llu "
                 "jit_compiles=%llu jit_loads=%llu",
                 (unsigned long long)diag_exit.d_runtime(diag_entry),
                 (unsigned long long)diag_exit.d_captures(diag_entry),
                 (unsigned long long)diag_exit.d_compiles(diag_entry),
                 (unsigned long long)diag_exit.d_loads(diag_entry));
    if (verify_walls.empty()) {
      std::fprintf(stderr, " verify_ms_median=na slow=none\n");
    } else {
      std::vector<double> walls;
      walls.reserve(verify_walls.size());
      for (const VerifyWall& w : verify_walls) walls.push_back(w.wall_ms);
      std::sort(walls.begin(), walls.end());
      const double median = walls[walls.size() / 2];
      std::fprintf(stderr, " verify_ms_median=%.3f slow=", median);
      bool first = true;
      for (const VerifyWall& w : verify_walls) {
        if (!(w.wall_ms > 5.0 * median)) continue;
        std::fprintf(stderr, "%s{iter=%zu k=%zu wall_ms=%.3f moved=",
                     first ? "" : ";", w.iter, w.k, w.wall_ms);
        first = false;
        bool moved = false;
        const auto add = [&](const char* name, uint64_t n) {
          if (n == 0) return;
          std::fprintf(stderr, "%s%s+%llu", moved ? "," : "", name,
                       (unsigned long long)n);
          moved = true;
        };
        add("runtime_builds", w.after.d_runtime(w.before));
        add("graph_captures", w.after.d_captures(w.before));
        add("jit_compiles", w.after.d_compiles(w.before));
        add("jit_loads", w.after.d_loads(w.before));
        if (!moved) std::fprintf(stderr, "none");
        std::fprintf(stderr, "}");
      }
      if (first) std::fprintf(stderr, "none");
      std::fprintf(stderr, "\n");
    }
  }
  spec_diag_dump(strategy.c_str());
  return step;
}


bool spec_step_spine_cuda(const Gemma4Model& m, uint64_t last_token,
                          std::span<const uint64_t> drafts,
                          planner::KvCacheSession& session,
                          std::span<int64_t> out, uint64_t* accepted_out) {
  auto fail = [](const char* why) {
    std::cerr << "[spec] spec_step: " << why << "\n";
    return false;
  };
  if (drafts.empty() || drafts.size() + 1 > size_t(planner::kMaxVerifyRows))
    return fail("bad draft length");
  if (out.size() < drafts.size() + 1) return fail("output too small");
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  if (session.n_ctx == 0 || !session.caches) return fail("session has no cache");
  // The valid length: the history is exactly the tokens whose KV is resident,
  // so the token the previous step sampled (last_token) goes at start_pos and
  // the drafts at start_pos+1 .. start_pos+k.
  const uint64_t start_pos = uint64_t(session.filled_tokens.size());
  const size_t rows = drafts.size() + 1;
  if (start_pos + rows > kv_position_limit(session))
    return fail("positions exceed the session cache");

  // Row i's context ends at drafts[i-1] (row 0 at last_token), so its argmax is
  // the plain-decode greedy token at position start_pos+i+1.
  std::vector<uint64_t> feed(rows);
  feed[0] = last_token;
  for (size_t i = 0; i < drafts.size(); ++i) feed[i + 1] = drafts[i];
  std::vector<int64_t> row_argmax(rows, -1);
  if (!verify_step_spine_cuda(m, feed, start_pos, session, row_argmax)) {
    if (model_has_recurrent_state(m)) verify_resolve_states(m, session, 0);
    return fail("verify step failed");
  }

  uint64_t accepted = 0;
  while (accepted < drafts.size() &&
         row_argmax[size_t(accepted)] == int64_t(drafts[size_t(accepted)]))
    ++accepted;
  // The committed run is the fed rows 0..accepted (last_token plus the
  // accepted drafts); the verifier's own token is sampled, not fed.
  if (model_has_recurrent_state(m) &&
      !verify_resolve_states(m, session, accepted + 1))
    return fail("state commit failed");
  for (uint64_t i = 0; i < accepted; ++i) out[i] = int64_t(drafts[size_t(i)]);
  out[accepted] = row_argmax[size_t(accepted)];
  if (accepted_out) *accepted_out = accepted;

  // Rollback: the verify wrote all rows, but only start_pos .. start_pos+accepted
  // belong to the accepted run. The rest are dead entries past the valid length:
  // no later attention extent reaches them (an extent at position p reads only
  // positions <= p), and the next steps overwrite them in order. The session
  // history records the accepted tokens only, so a later prefix match cannot
  // reuse a KV row computed from a rejected draft.
  session.filled_tokens.push_back(last_token);
  for (uint64_t i = 0; i < accepted; ++i)
    session.filled_tokens.push_back(drafts[size_t(i)]);
  return true;
}


uint64_t spec_generate_spine_cuda(const Gemma4Model& m, uint64_t start_token,
                                  uint64_t start_pos, std::span<int64_t> tokens,
                                  uint64_t n_ctx, const char* draft_strategy,
                                  planner::KvCacheSession* session) {
  const LedgerTurn ledger_turn(session);
  if (m.weights.blocks.empty() || start_token >= m.config.vocab_size) return 0;
  if (n_ctx == 0) n_ctx = start_pos + tokens.size();
  rebalance_pool_at_request(m, session, start_pos);
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  DecodeRuntime* rt = get_decode_runtime(m, n_ctx, session);
  if (!rt || !rt->program.valid || !rt->program.speculative) return 0;
  rt->cuda->seed_token(start_token);
  planner::KvCacheSession local;
  planner::KvCacheSession* kv = session;
  if (!kv) {
    rt->cuda->publish_cache(local);
    kv = &local;
  }
  return run_spec_program_steps(m, *rt, rt->program, start_token, start_pos,
                                tokens, 0, *kv, {}, nullptr,
                                draft_strategy);
}

#endif


}  // namespace sonicboom::model
