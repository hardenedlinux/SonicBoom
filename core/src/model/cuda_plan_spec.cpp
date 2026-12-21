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
static int64_t spec_max_drafts(bool adaptive) {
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


static SpecCounters g_spec_counters;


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


static bool spec_diag_enabled() {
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
static SpecMode g_spec_mode = SpecMode::Undecided;


SpecMode spec_mode() {
  const SpecMode env = env_spec_mode();
  return env != SpecMode::Undecided ? env : g_spec_mode;
}


// Whether the mode's verify length is chosen by the policy rather than fixed.
// Off and a fixed "on" never reach a length the policy picked; auto, reckless,
// and an undecided mode (the probe may resolve to auto) do.
static bool spec_adaptive() {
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


// The mode a particular model runs under. A recipe with recurrent state has no
// load-time probe (spec_resolve_probe), so its undecided mode resolves to auto
// here: the loop's shadow gate prices every draft length from measured verifies
// and keeps k = 0 whenever a verify does not beat the plain step. Resolving per
// model, not into g_spec_mode, keeps the process-wide resolved mode of one
// model from deciding another model's loop shape.
static SpecMode spec_mode_for(const Gemma4Model& m) {
  // A recipe with PLE or QSA state commits those states in place, so a
  // tentative verify could not be rewound to its accepted prefix: speculation
  // stays off for it whatever the requested mode.
  if (has_extended_state(recipe_for(m))) return SpecMode::Off;
  const SpecMode mode = spec_mode();
  if (mode == SpecMode::Undecided && model_has_recurrent_state(m))
    return SpecMode::Auto;
  return mode;
}


bool spec_enabled_for(const Gemma4Model& m) {
  const SpecMode mode = spec_mode_for(m);
  return mode == SpecMode::On || mode == SpecMode::Auto ||
         mode == SpecMode::Reckless;
}


// B7 v2: state of the adaptive draft-length policy for one generation call.
// `cost_us[k]` is the measured cost of an iteration that verifies k drafts
// (0 = unmeasured), `draft_us[k]` the measured CPU cost of proposing k drafts,
// and `warm_next` the next draft length the warm-up still has to measure
// (negative when it is done). Without a cost cache (autotune disabled) every
// cost stays unmeasured and the policy reduces to the fixed cap, i.e. `on`'s
// behavior.
//
// Acceptance is recorded as bounded (proposed, accepted) pairs rather than a
// scalar rate: `spec_expected_run` reads per-position hazards from the window,
// which is what keeps a copy block (accept 3 of 3, then reject) from pricing
// like independent coin flips. The window is a ring of 64, so the estimate
// follows a workload whose behaviour changes.
struct SpecLengthPolicy {
  static constexpr int kMax = int(kSpecMaxDrafts);
  static constexpr size_t kWindow = 64;
  std::string key;
  std::array<double, kMax + 1> cost_us{};
  // MTP's cost curve is whole-iteration (trunk + draft tower + catch-up), so
  // it already carries the tower overhead that the base spec curve lacks.
  bool mtp_curve_whole = false;
  // No tuned record and no base n-gram curve: the prior is a dimensionless
  // shape, priced from the measured plain step plus the expert-union misses
  // of the k additional rows rather than from absolute anchor microseconds.
  bool mtp_prior_generic = false;
  std::array<double, kMax + 1> draft_us{};
  std::array<uint32_t, kWindow> proposed{};
  std::array<uint32_t, kWindow> accepted{};
  size_t obs_count = 0;
  size_t obs_next = 0;
  double alpha = 0.5;          // diagnostics only: accepted/drafted EMA
  // Censoring-aware continuation estimate (plan.h: SpecCensorEst). A full run
  // (accepted == k) is right-censored, not a sample of length k, so the gate
  // must not price deep lengths from the window mean. This session-wide
  // estimate replaces the reach curve's window-mean cap. The per-bucket array
  // below answers proposals of one match length from their own rounds.
  SpecCensorEst censor;
  int64_t warm_next = -1;      // next k to warm up, < 0 when done
  bool warm_primed = false;    // the first pass at warm_next has run
  // B7 v2 bootstrap: real drafter proposals (at the affordable depth) until
  // enough evidence exists to choose a budget, or until the workload shows it
  // has nothing to match. The old synthetic last-token probe is gone: it
  // measured the drafter's rejection, not its availability, and steered the
  // policy to k = 0 for whole calls on copy-heavy workloads.
  uint64_t bootstrap_left = 0;   // verifications the bootstrap may still spend
  uint64_t bootstrap_obs = 0;    // real-proposal verifications observed
  uint64_t bootstrap_looks = 0;  // iterations the drafter had nothing for
  uint64_t bootstrap_streak = 0; // consecutive verifications that accepted nothing
  // k = 0 recovery: a workload can start repetitive later (code edit: prose
  // then a patch). Credit accrues every k = 0 iteration (in thousandths, so
  // the decision is integer-exact); spending one unit proposes for real and,
  // if the drafter has a match, verifies at a shallow depth. Bounded and
  // deterministic, so it cannot oscillate.
  uint64_t explore_credit = 0;
  uint64_t since_explore = 0;
  int64_t current_k = -1;  // the last verified length (hysteresis reference)
  // Deep-probe evidence: a run of fully accepted rounds at current_k means the
  // policy has not seen a rejection there, but it has also not sampled deeper
  // positions (a round proposing k only supplies evidence at positions <= k).
  // After kSpecProbeRun such rounds, one round every kSpecProbeEvery verifies
  // at the full allowed depth so reach at deep positions is refreshed rather
  // than carried forward forever.
  uint64_t full_run = 0;    // consecutive rounds with accepted == k (k > 0)
  uint64_t since_probe = 0; // policy iterations since the last deep probe
  // Part 1b: the live gate's state. Timings are EWMAs (alpha 0.25) of the
  // device time each step's own event pair reports, per 1024-token depth band;
  // `ratio[k]` is measured/predicted for a verify of length k (0 unmeasured);
  // `bw_live`/`expert_bytes` come from the expert pool (0 for a dense recipe);
  // `live_cost[k]` is the price the gate used for its last decision.
  static constexpr size_t kBands = 8;
  static constexpr uint64_t kBandTokens = 1024;
  std::array<double, kBands> t_plain_us{};
  std::array<std::array<double, kBands>, size_t(kMax) + 1> t_verify_us{};
  std::array<double, size_t(kMax) + 1> ratio{};
  // The session-wide measured-over-predicted ratio: every verify's sample,
  // whatever its length, against the movement model. The load anchors are
  // measured with synthetic drafts (one token repeated), whose rows route to a
  // handful of experts; a real draft's rows route to more, so the anchor curve
  // under-prices a real verify — by about 2x on the mixture-of-experts chat
  // trace — and the error is a slope error, not an offset. r[k] alone corrects
  // only the lengths the gate actually revisits, and a gate that wanders never
  // revisits any length often enough. r_all carries the same correction to
  // every length until that length has a sample of its own.
  double ratio_all = 0.0;
  std::array<double, size_t(kMax) + 1> live_cost{};
  double bw_live = 0.0;
  double expert_bytes = 0.0;
  double hit_rate = 0.0;
  // u(w): the EWMAs of distinct experts selected by the newest w plain-decode
  // rows, for w = 1, 2, 4, 8, 16 (the pool's routing summary), and how many
  // routed blocks the per-layer movement is summed over.
  std::array<double, 5> distinct{};
  uint32_t moe_blocks = 0;
  // Drafter-confidence buckets by match length (0, 1-2, 3-4, 5-8, 9-16, 17+):
  // each real verify is recorded in the bucket of its match, and a bucket with
  // enough rounds answers for proposals like it from its own hazards. A short
  // n-gram match that extrapolates a long continuation and a long copied block
  // are different drafts; one hazard window over both mixes them, and a scalar
  // rescale of that window cannot separate them (the rounds that always fail
  // give a zero rate, and a rate of zero is exactly the evidence a rescale
  // cannot express: the whole reach must collapse, not halve).
  static constexpr size_t kBuckets = 6;
  static constexpr size_t kBucketWindow = 16;
  std::array<double, kBuckets> bucket_rate{};  // diagnostics only
  std::array<uint64_t, kBuckets> bucket_n{};
  std::array<std::array<uint32_t, kBucketWindow>, kBuckets> b_proposed{};
  std::array<std::array<uint32_t, kBucketWindow>, kBuckets> b_accepted{};
  std::array<size_t, kBuckets> b_count{};
  // Per-bucket censoring-aware estimates: a bucket with enough observations
  // answers proposals like it from its own accepted/rejected rounds, the same
  // way b_proposed/b_accepted do for the reach curve.
  std::array<SpecCensorEst, kBuckets> b_censor{};
  // Each bucket's realized gain: the tokens its verifies emitted times this
  // band's plain step, over the verify's own time, EWMA'd. The hazards say
  // whether a proposal's positions are accepted; the gain says whether
  // ordering the verify was worth the plain steps it cost — on a mixture of
  // experts a short match can be accepted and still not pay for the movement.
  std::array<double, kBuckets> bucket_gain{};
  std::array<uint64_t, kBuckets> bucket_gain_n{};
  // The realized-gain stop loss and its shadowed decisions while closed.
  SpecStopLoss loss;
  uint64_t shadow_decisions = 0;
  uint64_t shadow_verify = 0;
  // Part 2: the gate's host-wall ledger and the closed-gate shadow. A verify's
  // realized gain is host wall — the tokens it emitted times the plain step's
  // host wall over the verify iteration's own host wall — so the stop loss sees
  // the CPU the device counters leave out (the round-20 gate compared device
  // time and kept a verify whose host side did not pay).
  double w_plain_us = 0.0;
  std::array<double, size_t(kMax) + 1> w_verify_us{};
  // The gate starts closed every call: it opens only when a shadow proposal's
  // expected accepted tokens clear the live break-even with the margin. Once
  // open it chooses with spec_gate_choose; the stop loss closes it again.
  bool gate_open = false;
  // Closed-gate shadow: iterations since this closed period began, whether the
  // drafting is sparse (every kShadowSparseEvery-th step), the best near-ratio
  // this period has seen, and the drafter CPU spent per token measured during
  // it.
  uint64_t shadow_steps = 0;
  bool shadow_sparse = false;
  double shadow_near_max = 0.0;
  double shadow_draft_us = 0.0;
  uint64_t shadow_emitted = 0;
  // Call-level totals for the host-CPU-per-token report. The period counters
  // above reset when the gate opens (their cadence is per closed period);
  // these never reset, so the end-of-call line covers the whole call.
  double shadow_draft_us_total = 0.0;
  uint64_t shadow_emitted_total = 0;
  // Part 2b shadow scoring: the proposal the closed gate holds against the
  // tokens the plain path emits. A round ends at its first miss (or when all
  // its drafts matched), and its accepted prefix is a real observation —
  // exactly what a verify of the same proposal would have recorded — so the
  // gate opens on measured availability without spending a pre-gate verify.
  // One round in flight at a time; its drafts are the proposal's own.
  bool sh_pending = false;
  uint64_t sh_base = 0;   // proposal-time position: drafts predict L+1..
  size_t sh_bucket = 0;   // the proposal's drafter-confidence bucket
  uint32_t sh_len = 0;
  uint32_t sh_pos = 0;
  std::array<uint64_t, size_t(kMax)> sh_drafts{};
  // Diagnostics: looks made while the gate was closed, proposals found, and
  // rounds scored (an observation's worth of evidence each).
  uint64_t shadow_looks = 0;
  uint64_t shadow_hits = 0;
  uint64_t shadow_rounds = 0;
  double dec_us = 0.0;  // diagnostics: decision-section wall, whole call
};


// The depth band a position falls in, and the drafter-confidence bucket a match
// length falls in.
static size_t spec_band_of(uint64_t L) {
  return std::min<size_t>(size_t(L / SpecLengthPolicy::kBandTokens),
                          SpecLengthPolicy::kBands - 1);
}


static size_t spec_bucket_of(size_t match_n) {
  if (match_n == 0) return 0;
  if (match_n <= 2) return 1;
  if (match_n <= 4) return 2;
  if (match_n <= 8) return 3;
  if (match_n <= 16) return 4;
  return 5;
}


// The plain-step time the gate divides a verify's price by: this depth band's
// live EWMA, the nearest band with a measurement, then the anchor c(0).
static double spec_plain_us(const SpecLengthPolicy& p, uint64_t L) {
  const size_t band = spec_band_of(L);
  if (p.t_plain_us[band] > 0.0) return p.t_plain_us[band];
  for (size_t d = 1; d < SpecLengthPolicy::kBands; ++d) {
    if (band >= d && p.t_plain_us[band - d] > 0.0)
      return p.t_plain_us[band - d];
    if (band + d < SpecLengthPolicy::kBands && p.t_plain_us[band + d] > 0.0)
      return p.t_plain_us[band + d];
  }
  return p.cost_us[0];
}


// Refresh the pool facts the byte term prices from (a no-op for a dense
// recipe). `max_k` bounds the curve; callers price lengths through it.
static void spec_policy_refresh_live(const Gemma4Model& m, SpecLengthPolicy& p) {
  if (!model_has_routed_experts(m)) return;
  const planner::PoolRouting pr = planner::routing_for(m.weights);
  if (!pr.valid) return;
  p.bw_live = pr.routing.upload_bw;
  p.expert_bytes = double(pr.expert_bytes);
  p.hit_rate = std::clamp(pr.routing.hit_rate, 0.0, 1.0);
  p.distinct = pr.routing.distinct;
  p.moe_blocks = pr.routing.blocks;
}


// u(rows): the expected distinct experts `rows` consecutive decode positions
// select, interpolated over the pool's trailing-window EWMAs (w = 1, 2, 4, 8,
// 16) and extrapolated linearly past the measured window. Before any plain
// decode node has run there is no history, and every row's `used` experts are
// priced separately (the no-dedup upper bound).
static double spec_distinct_rows(const SpecLengthPolicy& p, uint64_t rows,
                                 double used) {
  const double r = double(std::max<uint64_t>(rows, 1));
  const std::array<double, 5>& d = p.distinct;
  double u;
  if (!(d[0] > 0.0)) {
    u = r * used;
  } else if (r <= 1.0) {
    u = d[0];
  } else if (r <= 2.0) {
    u = d[0] + (d[1] - d[0]) * (r - 1.0);
  } else if (r <= 4.0) {
    u = d[1] + (d[2] - d[1]) * (r - 2.0) / 2.0;
  } else if (r <= 8.0) {
    u = d[2] + (d[3] - d[2]) * (r - 4.0) / 4.0;
  } else if (r <= 16.0) {
    u = d[3] + (d[4] - d[3]) * (r - 8.0) / 8.0;
  } else {
    u = d[4] * r / 16.0;
  }
  return std::clamp(u, 0.0, r * used);
}


// The verify price from this session's own measurements: a least-squares line
// through the (length, iteration time) samples this depth band has recorded.
// The stored anchors are measured with synthetic drafts (one token repeated),
// whose rows route to a single expert set; a real draft's rows route to more,
// so the anchor curve's slope under-prices a real verify — about 2x on the
// mixture-of-experts chat trace — and no movement term the anchors did not see
// can recover it. A real verify's own time carries the movement it paid.
// Returns false until two distinct lengths have been sampled.
static bool spec_measured_fit(const SpecLengthPolicy& p, size_t band,
                              double* out_a, double* out_b) {
  double n = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
  size_t sampled = 0;
  for (size_t i = 0; i <= size_t(SpecLengthPolicy::kMax); ++i) {
    const double t = p.t_verify_us[i][band];
    if (!(t > 0.0)) continue;
    const double x = double(i);
    ++sampled;
    n += 1.0;
    sx += x;
    sy += t;
    sxx += x * x;
    sxy += x * t;
  }
  if (sampled < 2) return false;
  const double den = n * sxx - sx * sx;
  if (!(den > 0.0)) return false;
  *out_b = std::max(0.0, (n * sxy - sx * sy) / den);
  *out_a = (sy - *out_b * sx) / n;
  return true;
}


// The live price of each length up to max_k, and the plain-step time it is
// compared with. The movement term prices a verify's expected expert uploads:
// (k+1) rows times the experts each row uses, less the resident fraction.
static void spec_policy_prices(const Gemma4Model& m, const SpecLengthPolicy& p,
                               size_t band, int64_t max_k,
                               std::array<double, size_t(SpecLengthPolicy::kMax) + 1>* cost,
                               bool apply_ratio = true) {
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> move{};
  const double used = double(std::max<uint32_t>(1, m.config.n_expert_used));
  const double blocks = double(std::max<uint32_t>(1, p.moe_blocks));
  if (p.expert_bytes > 0.0) {
    // A k-draft verify runs k+1 rows. Per routed block the pool uploads the
    // union of the experts those rows select (u(k+1), measured on plain
    // decode), less the resident fraction, and the union sums over blocks:
    // E[upload_bytes] = blocks * u(k+1) * slot_bytes * (1 - h). With no block
    // count (no pool summary yet) the per-row no-dedup bound is priced.
    const bool summed = p.moe_blocks > 0;
    for (int64_t k = 0; k <= max_k && k <= SpecLengthPolicy::kMax; ++k) {
      const double u = spec_distinct_rows(p, uint64_t(k) + 1, used);
      move[size_t(k)] = u * p.expert_bytes * (1.0 - p.hit_rate) *
                        (summed ? blocks : 1.0);
    }
  }
  // c_pred(k) (anchors + movement) is the predicted cost r[k] is defined
  // against: a verify's measured time divided by a price that already carried
  // r[k] would fold the correction into itself and converge to its square
  // root.
  static const std::array<double, size_t(SpecLengthPolicy::kMax) + 1> kOnes = [] {
    std::array<double, size_t(SpecLengthPolicy::kMax) + 1> a{};
    a.fill(1.0);
    return a;
  }();
  // A length with no sample of its own inherits the session-wide ratio: the
  // anchor curve's error is a slope error (real drafts route to more experts
  // than the synthetic warm-up drafts did), so one sample at any length
  // corrects every length's price better than the uncorrected anchor does.
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> r{};
  for (size_t i = 0; i < r.size(); ++i)
    r[i] = p.ratio[i] > 0.0 ? p.ratio[i] : p.ratio_all;
  if (!apply_ratio) r.fill(1.0);
  // The plain step is not a verify: its anchor is a measured plain-iteration
  // wall that already includes that row's own expert movement, and it is what
  // every length's break-even is divided by (L*(k) = c(k)/c(0) - 1). The
  // ratio corrects a *verify's* price against the synthetic-draft anchors, so
  // applying it (or the movement term again) to k = 0 multiplies the gate's
  // denominator by the verify's slope error and collapses the bar: measured
  // on the qwen36 novel, c0 was priced at 155 ms against an 86 ms plain step,
  // so L*(3) read 1.0 instead of 2.6 and the gate reopened at a losing
  // length.
  r[0] = 1.0;
  move[0] = 0.0;
  spec_live_costs(
      std::span<const double>(p.cost_us.data(), p.cost_us.size()),
      std::span<const double>(move.data(), move.size()), p.bw_live,
      std::span<const double>(r.data(), r.size()),
      std::span<double>(cost->data(), cost->size()));
  // Once this band has measured two lengths, its own line prices every length
  // (the measured movement, the real union of experts the anchors could not
  // see). The anchor price stays the prior until then, and is the quantity
  // the ratio is defined against: computing the ratio from a measured price
  // would make the correction measure itself.
  if (!apply_ratio) return;
  double a = 0.0, b = 0.0;
  if (!spec_measured_fit(p, band, &a, &b)) return;
  // Only the verify lengths take the fitted line: the samples are verify
  // iterations, and the line's intercept is not a plain step. k = 0 keeps its
  // own measured price, the denominator every break-even is stated against.
  for (int64_t k = 1; k <= max_k && k <= int64_t(SpecLengthPolicy::kMax); ++k) {
    const double t = a + b * double(k);
    if (t > 0.0) (*cost)[size_t(k)] = t;
  }
}


// SONICBOOM_SPEC_BOOTSTRAP (default 0): the most verifications the evidence
// bootstrap may spend after the cost warm-up; 0 disables it. Part 2b replaced
// it as the way evidence is gathered: the closed gate's proposals are scored
// against the plain path's own emissions, so a proposal's accepted prefix is
// measured without a verify and the gate opens on that measurement. A
// non-zero value here is an experiment knob only — pre-gate verifies are real
// speculative steps, and on a workload that does not repeat they are pure
// cost (measured: Gemma novel −3.6% with 9 bootstrap verifies and no open).
// SONICBOOM_SPEC_BOOTSTRAP_ABORT (default 5, 0 disables): consecutive real
// verifications whose proposal was rejected entirely before the bootstrap
// gives up and the policy takes over.
static uint64_t spec_bootstrap_steps() {
  static const uint64_t n = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_BOOTSTRAP");
    if (!e || !*e) return uint64_t(0);
    const long v = std::strtol(e, nullptr, 10);
    return v > 0 ? uint64_t(v) : uint64_t(0);
  }();
  return n;
}


// Observations after which the bootstrap hands over to the policy: the hazard
// estimate needs a few real verifications, not a fixed iteration count.
constexpr uint64_t kSpecBootstrapObs = 3;


// SONICBOOM_SPEC_BOOTSTRAP_ABORT (default 5, 0 disables): consecutive
// bootstrap verifications that accept nothing before the bootstrap gives up
// and the policy takes over (it will choose k = 0). An iteration that
// proposes nothing is not a rejection: it is not counted here.
static uint64_t spec_bootstrap_abort() {
  static const uint64_t n = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_BOOTSTRAP_ABORT");
    if (!e || !*e) return uint64_t(5);
    const long v = std::strtol(e, nullptr, 10);
    return v > 0 ? uint64_t(v) : uint64_t(0);
  }();
  return n;
}


// Exploration cadence: 20 thousandths of credit per k = 0 iteration (one
// lookup per 50 iterations once the credit is full), spent only after at least
// 8 iterations without one. A match is verified at no more than
// kSpecExploreDepth drafts (the cheapest verify that can accept a block); a
// miss costs only the drafter lookup, no verify.
constexpr uint64_t kSpecExploreRateMilli = 20;

constexpr uint64_t kSpecExploreCreditMilli = 1000;

constexpr uint64_t kSpecExploreSpacing = 8;

constexpr int64_t kSpecExploreDepth = 2;


// Deep-probe cadence: after kSpecProbeRun consecutive fully accepted rounds,
// one round every kSpecProbeEvery verifies at the full allowed depth. A round
// that proposes k only informs positions 1..k, so a policy that settles on a
// short k stops learning whether deeper drafts are still accepted; the probe
// refreshes that evidence. It is a real verify (its drafts can be accepted),
// requires a run with no rejection at all, and fires at k < max_k only, so a
// workload the policy already runs at full depth never pays it.
constexpr uint64_t kSpecProbeRun = 8;

constexpr uint64_t kSpecProbeEvery = 32;


// The live gate's switching margin: a verify runs only when its expected
// emitted tokens per plain-step-equivalent beat the plain step by this fraction
// (Part 1b; 0.05 by default, SONICBOOM_SPEC_GATE_MARGIN overrides for the
// round's tuning pass). The margin tunes only when a verify is ordered; the
// greedy stream is identical at any value.
static double spec_gate_margin() {
  static const double v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_GATE_MARGIN");
    if (e && *e) {
      char* end = nullptr;
      const double d = std::strtod(e, &end);
      if (end != e && d >= 0.0 && d <= 1.0) return d;
    }
    return 0.05;
  }();
  return v;
}


// The stop loss's window (gains averaged before the gate may close):
// SONICBOOM_SPEC_STOPLOSS_WINDOW, 2..64, default 8. Tuning knob only; the
// realized gain it averages is unchanged.
static size_t spec_stoploss_window() {
  static const size_t v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_STOPLOSS_WINDOW");
    if (e && *e) {
      const long n = std::strtol(e, nullptr, 10);
      if (n >= 2 && n <= long(SpecStopLoss::kMaxN)) return size_t(n);
    }
    return SpecStopLoss::kDefaultN;
  }();
  return v;
}


// Part 2: the closed gate's shadow cadence. Every closed iteration asks the
// drafter and scores the proposal, which is a host table read in front of the
// plain step; a workload whose proposals are nowhere near the break-even pays
// that read for nothing. After kShadowSteps iterations without reaching
// kShadowSparseBelow of the opening threshold, the shadow asks only every
// kShadowSparseEvery-th step, and returns to asking every step as soon as a
// sampled proposal reaches kShadowDenseAbove (three quarters of the way to
// opening). A forced-closed measurement run skips the shadow entirely, so its
// cell is the plain path.
constexpr uint64_t kShadowSteps = 256;

constexpr uint64_t kShadowSparseEvery = 8;

constexpr double kShadowSparseBelow = 0.5;

constexpr double kShadowDenseAbove = 0.75;


// The closed gate scores a held proposal against the plain path's own emitted
// tokens, one position per plain step. A long proposal (up to the full cap)
// would hold the round open for that many steps and record a call-end
// cut-short, so only the first kShadowEvalCap positions are scored: a prefix
// that matches all of them is a right-censored full run of kShadowEvalCap (the
// continuation reached at least that far), recorded as (cap, cap). This bounds
// the shadow horizon without biasing the estimate — the censoring-aware
// estimator reads a full run as "at least this long", not "rejected here".
constexpr uint32_t kShadowEvalCap = 8;


// SONICBOOM_SPEC_FORCE_CLOSED=1 (test seam): keep the gate closed for the whole
// process and take the plain step. The cell must equal `off` within noise; the
// shadow is skipped (no proposal, no price, no device timing), so a
// forced-closed run pays nothing for the policy.
static bool spec_force_closed() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_FORCE_CLOSED");
    return e != nullptr && std::string_view(e) == "1";
  }();
  return v;
}


// The realized-gain stop loss is SpecStopLoss (plan.h): the mean of the last
// eight verifies' measured gain closes the gate for B plain steps (32, doubling
// per consecutive close to 1024), and a window at or above 1.1 reopens it on
// the 32-step budget. The gate also never prices from load-time anchors alone:
// every step's own device time and the pool's movement keep the curve current.

// Cross-call evidence is capped to the most recent verified rounds: enough to
// carry a workload's hazards from one turn to the next, small enough that a
// different workload in the same process (a coding request followed by chat)
// is corrected within a few verifies instead of only after the whole 64-round
// window has turned over.
constexpr size_t kSpecEvidenceCarry = 16;


// The first rounds of a session verify shallow. With no observation at all
// the gate has only the neutral hazard prior (every position half a token),
// which on a mixture-of-experts recipe prices the deepest length as the best
// buy; the first verify then pays the deepest price to learn a lesson that a
// shallow verify teaches as well (whether these proposals survive, and what a
// verify really costs against the movement model). Once three rounds exist
// the drafter-confidence buckets price the lengths they know.
constexpr int64_t kSpecFirstDepth = 5;


// Online refinement of the verify cost curve.
//
// The load anchors price five lengths once; every real step then contributes a
// measured device time for its own k. A reading is taken with events recorded
// around the captured replay on the program's own stream and read back without
// waiting — the step's own token readback has already drained it — so
// refinement adds no synchronization. Readings are kept per cost-record
// identity (model shape, context class, verify kernel build) in a ring of the
// last 16; once a ring holds three observations its median replaces the anchor
// for that k, and the medians are written back to the cost record when the
// session is freed.
struct SpecCostRing {
  static constexpr int kN = 16;
  std::array<double, kN> v{};
  int n = 0;
  int next = 0;
  void push(double ms) {
    v[size_t(next)] = ms;
    next = (next + 1) % kN;
    if (n < kN) ++n;
  }
  bool median(double* out) const {
    if (n < 3) return false;
    std::array<double, kN> c = v;
    std::sort(c.begin(), c.begin() + n);
    *out = c[size_t(n / 2)];
    return true;
  }
};


static std::mutex g_spec_cost_mutex;

// Keyed by the cost record's identity, so a refined median is applied to
// exactly the record (and the calls) it was measured for.
static std::map<std::string,
                std::array<SpecCostRing, size_t(SpecLengthPolicy::kMax) + 1>>
    g_spec_cost_rings;


static std::string spec_cost_identity(const Gemma4Model& m, uint64_t n_ctx,
                                      bool mtp = false) {
  std::string key = spec_cost_cache_key(
      m.config.arch == ModelArch::Gemma4 ? "gemma4" : "qwen2",
      m.config.embedding_length, n_ctx);
  // The verify path is part of what a price means: reckless prices the prefill
  // kernels, every other mode the decode-dealt verify set, and MTP carries its
  // draft tower on every verify step (so its c(k) includes k draft-tower rows
  // as well as the trunk rows). Sharing one record would price one path from
  // another's timings, so the path is in the key.
  if (mtp) key += "|mtp";
  if (spec_mode() == SpecMode::Reckless) key += "|vm=reckless";
  return key;
}


// One observed step time (ms) for length k.
static void spec_note_step_ms(const Gemma4Model& m, uint64_t n_ctx, int k,
                              double ms, bool mtp = false) {
  if (!(ms > 0.0) || k < 0 || k > SpecLengthPolicy::kMax) return;
  std::lock_guard<std::mutex> lk(g_spec_cost_mutex);
  g_spec_cost_rings[spec_cost_identity(m, n_ctx, mtp)][size_t(k)].push(ms);
}


// The refined median for k in µs, when the ring holds enough observations.
static bool spec_refined_cost_us(const Gemma4Model& m, uint64_t n_ctx, int k,
                                 double* us, bool mtp = false) {
  std::lock_guard<std::mutex> lk(g_spec_cost_mutex);
  const auto it = g_spec_cost_rings.find(spec_cost_identity(m, n_ctx, mtp));
  if (it == g_spec_cost_rings.end()) return false;
  double ms = 0.0;
  if (!it->second[size_t(k)].median(&ms)) return false;
  *us = ms * 1000.0;
  return true;
}


// Replace k's anchor/interpolated price with the refined median, if any, for
// one length (called after each real step it prices).
static void spec_refine_cost(const Gemma4Model& m, uint64_t n_ctx,
                             SpecLengthPolicy& p, int k, bool mtp = false) {
  double us = 0.0;
  if (spec_refined_cost_us(m, n_ctx, k, &us, mtp)) p.cost_us[size_t(k)] = us;
  // One freshly measured point, one re-projection: the live curve the policy
  // prices from is always non-decreasing.
  spec_costs_isotonic(p.cost_us);
}


// Fold every refined median into a whole curve (call start).
static void spec_apply_refined_costs(
    const Gemma4Model& m, uint64_t n_ctx,
    std::array<double, size_t(SpecLengthPolicy::kMax) + 1>& cost_us,
    bool mtp = false) {
  for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
    double us = 0.0;
    if (spec_refined_cost_us(m, n_ctx, k, &us, mtp)) cost_us[size_t(k)] = us;
  }
  // Medians are independent samples; the merged curve must still be
  // non-decreasing before the policy prices lengths from it.
  spec_costs_isotonic(cost_us);
}


// The warm-up measures c(k) once per (model shape, context class, verify
// kernel identity) on this GPU: k = 0..min(7, room) in turn, each iteration
// timed whole (the second pass at each k: the first absorbs that row count's
// runtime construction and capture). The costs are cached in the autotune cache
// under "spec-length"; later runs load them and skip the warm-up. The key
// carries the context class and the kernel/dispatch fingerprint, so a record is
// only reused by the same verify implementation at the same KV scale; a
// structurally invalid record (unit error, corrupt) is discarded instead of
// priced, while a noisy dip inside an otherwise plausible record is projected
// onto the monotone cone instead of discarding the whole measurement.
// Part 2: the load-time break-even table, one diagnostic line per curve. The
// numbers are c(k)/c(0) - 1: the accepted tokens each length must add before
// it pays for itself. They are what the closed gate's opening is measured
// against, so a diagnostic run can read the bar the workload had to clear.
static void spec_log_breakeven(const SpecLengthPolicy& p) {
  if (!spec_diag_enabled() || !(p.cost_us[0] > 0.0)) return;
  std::fprintf(stderr, "[spec-breakeven] c0=%.0f", p.cost_us[0]);
  for (int k = 1; k <= SpecLengthPolicy::kMax; ++k) {
    if (!(p.cost_us[size_t(k)] > 0.0)) continue;
    std::fprintf(stderr, " L%d=%.2f", k,
                 spec_break_even(std::span<const double>(p.cost_us.data(),
                                                        p.cost_us.size()),
                                 p.cost_us[0], k));
  }
  std::fprintf(stderr, "\n");
}


// Defined with the set below (fill the lengths a budget did not reach).
std::array<double, size_t(SpecLengthPolicy::kMax) + 1> spec_interpolate_costs(
    const std::array<double, size_t(SpecLengthPolicy::kMax) + 1>& known);


static void spec_policy_init(const Gemma4Model& m, uint64_t n_ctx,
                             SpecLengthPolicy& p) {
  if (!tune::enabled()) return;
  p.key = spec_cost_identity(m, n_ctx);
  const std::map<std::string, int> cached =
      tune::lookup("spec-length", p.key, tune::build_fingerprint_key());
  std::array<double, SpecLengthPolicy::kMax + 1> read{};
  size_t measured = 0;
  for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
    const auto it = cached.find("c" + std::to_string(k));
    if (it != cached.end() && it->second > 0) {
      read[size_t(k)] = double(it->second);
      ++measured;
    }
  }
  // A record written by a call that ran out of room holds only the anchors
  // its warm-up reached. The store interpolates the curve before writing, but
  // an older record predates that, and the write-once rule then refuses to
  // complete it — so the complete-record test here re-measured the band on
  // every call from such a record. Two measured anchors are as much as the
  // store itself needs to price every length (linear between anchors, the
  // last segment's slope past the deepest), so the record is used as it
  // stands; only a record that cannot form a curve, or one whose curve is
  // implausible (unit error, corrupt), is measured again.
  std::array<double, SpecLengthPolicy::kMax + 1> curve =
      spec_interpolate_costs(read);
  if (measured < 2 || !(read[0] > 0.0) || !spec_cost_record_valid(curve)) {
    p.warm_next = 0;
    return;
  }
  p.cost_us = curve;
  if (measured < size_t(SpecLengthPolicy::kMax) + 1 && spec_diag_enabled())
    std::fprintf(stderr, "[spec-cost] anchors=%zu of %zu (interpolated)\n",
                 measured, size_t(SpecLengthPolicy::kMax) + 1);
  // Measurements this process already refined override their anchors.
  spec_apply_refined_costs(m, n_ctx, p.cost_us);
  spec_log_breakeven(p);
}


static void spec_policy_store(const SpecLengthPolicy& p) {
  std::map<std::string, int> values;
  // The warm-up measures the anchor band only; the lengths between anchors are
  // filled by interpolation and the whole curve projected onto the monotone
  // cone, so the stored record is complete on its measured anchors. A run that
  // ended mid warm-up stores what it reached the same way. (The live policy
  // keeps refining its measured anchors from each request's own verifies —
  // spec_refine_cost — so a stored anchor is a starting point, not a verdict.)
  auto cost_us = spec_interpolate_costs(p.cost_us);
  if (!(cost_us[0] > 0.0)) return;
  for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
    if (cost_us[size_t(k)] > 0.0) {
      values["c" + std::to_string(k)] =
          std::max(1, int(std::lround(cost_us[size_t(k)])));
    }
  }
  if (values.empty()) return;
  const long long fp = tune::build_fingerprint_key();
  values["k"] = int(fp);
  tune::store("spec-length", p.key, values, fp);
}


// Fold the process's refined medians into the stored cost records. Called
// when a session is freed, so the next process starts from the curve this one
// measured. The record identity carries the kernel fingerprint, so a rebuilt
// verify kernel never inherits a price; every context class of this model shape
// is flushed (the refined value exists only where this process really ran that
// length at that class).
void spec_flush_refined_costs(const Gemma4Model& m) {
  if (!tune::enabled()) return;
  const std::string prefix =
      std::string("v3|") +
      (m.config.arch == ModelArch::Gemma4 ? "gemma4" : "qwen2") + "|e" +
      std::to_string(m.config.embedding_length) + "|ctx=";
  std::vector<std::pair<std::string,
                        std::array<double, size_t(SpecLengthPolicy::kMax) + 1>>>
      ready;
  {
    std::lock_guard<std::mutex> lk(g_spec_cost_mutex);
    for (const auto& [key, rings] : g_spec_cost_rings) {
      if (key.compare(0, prefix.size(), prefix) != 0) continue;
      std::array<double, size_t(SpecLengthPolicy::kMax) + 1> us{};
      bool any = false;
      for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
        double ms = 0.0;
        if (rings[size_t(k)].median(&ms)) {
          us[size_t(k)] = ms * 1000.0;
          any = true;
        }
      }
      if (any) ready.emplace_back(key, us);
    }
  }
  for (const auto& [key, us] : ready) {
    const std::map<std::string, int> cached =
        tune::lookup("spec-length", key, tune::build_fingerprint_key());
    std::array<double, size_t(SpecLengthPolicy::kMax) + 1> curve{};
    bool any = false;
    for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
      double v = us[size_t(k)];
      if (!(v > 0.0)) {
        const auto it = cached.find("c" + std::to_string(k));
        if (it != cached.end() && it->second > 0) v = double(it->second);
      }
      if (v > 0.0) {
        curve[size_t(k)] = v;
        any = true;
      }
    }
    if (!any) continue;
    // Refined medians and the record's own anchors are independent samples:
    // project the merged curve before it becomes the next process's anchor.
    spec_costs_isotonic(curve);
    std::map<std::string, int> values;
    for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
      if (curve[size_t(k)] > 0.0)
        values["c" + std::to_string(k)] =
            std::max(1, int(std::lround(curve[size_t(k)])));
    }
    if (values.empty()) continue;
    // Refinement never replaces the build's first record: the file the first
    // process wrote is the record every later process reads.
    const long long fp = tune::build_fingerprint_key();
    values["k"] = int(fp);
    tune::store("spec-length", key, values, fp);
  }
}


// 4b: the load-time cost curve.
//
// The curve used to be measured inside the first generation call: every draft
// length it prices cost two timed iterations at the head of the stream, so the
// first request's first token carried the whole warm-up and its early iterations
// ran forced drafts. It is measured here instead — at load, on synthetic rows,
// before any request — and stored under the same "spec-length" record the
// policy already reads, so a generation call starts with every length priced.
//
// One iteration is timed whole (staging, launch, sync, readback), exactly the
// span the policy's own measurement covers. Each length gets kWarmCostReps
// untimed passes (the first absorbs the row count's graph build and capture)
// and kWarmTimedReps timed ones; the median is the price. The whole measurement
// runs inside the load budget (a length is not entered when its repetitions
// cannot fit), so the lengths it does not reach are interpolated (see
// spec_interpolate_costs) — which is why the order below matters: a budget stop
// must leave a curve that is usable at both ends, not one anchored where the
// measurement happened to stop.
constexpr int kWarmCostReps = 1;

constexpr int kWarmTimedReps = 3;

constexpr double kSpecCostLoadBudgetMs = 4000.0;

// A routed-expert verify streams the union of the experts its rows select, so
// c(k) grows toward 10-25x a plain step and the band's deep knots cost far more
// than a dense recipe's. Those are exactly the prices the gate weighs against
// the plain-step cost, so a routed recipe's measurement gets a larger budget
// and is priced through the range where a deep verify could still pay; the
// record is cached per build, so this is a once-per-build cost, never a
// per-request one. (Measured on Qwen3.6 35B-A3B, pool 2048 MB: the full band
// needs ~15 s, the decision-relevant part through k = 31 ~7.7 s.)
constexpr double kSpecCostLoadBudgetMoeMs = 8000.0;

// The verify set's share of that budget: its graph builds and its
// warm-ups/captures are paid within this share, the rest belongs to the cost
// curve. Every row count the verify step can reach (2..kMaxVerifyRows) is
// warmed and captured here, so no build and no capture can move into a request.
constexpr double kSpecVerifySetBudgetMs = 4000.0;

// The load anchors: one plain step and the widths that put a knot at the head,
// at both ends of the useful range, and on every verify row bucket the policy
// can reach. The lengths between anchors are interpolated here and refined
// online from real steps (spec_note_step_ms), so the load measurement pays for
// shape, not coverage.
//   - 0 and 1 anchor the head. A 2-row verify costs more than twice a plain
//     step (the fixed per-verify cost dominates), so interpolating the head
//     from c(0) underprices k = 1 and makes the policy spend verifies that
//     cannot pay.
//   - 3 sits on the head's flat stretch, 7 on the linear part, 15 at the first
//     bucket boundary.
//   - 23, 31, 47 and 63 end the 24/32/48/64-row buckets. Verify cost is not
//     linear across the bucket boundaries (the 24-row bucket costs more than
//     the 7..15 slope extrapolates), so the tail is measured rather than
//     extrapolated.
constexpr int64_t kSpecCostBand[] = {0, 1, 3, 7, 15, 23, 31, 47, 63};


// The next anchor length the request-side warm-up still has to measure, or -1
// when the band is done. The warm-up measures the anchors and interpolation
// prices the lengths between them: measuring every integer length put 64
// builds and 128 verify iterations in one request — more than a request's
// token budget — so on a mixture-of-experts recipe the warm-up never finished,
// its partial record never read as complete, and every call paid it again at
// 10-25 plain steps per verify (Part 1a, measured).
static int64_t spec_warm_step(int64_t k) {
  for (int64_t b : kSpecCostBand)
    if (b > k) return b;
  return -1;
}

// Allowance for a length whose row count has not been built yet: the first
// pass builds the graph and captures it before it can be timed.
constexpr double kSpecCostCaptureMs = 300.0;

// The device memory the load's verify-set warm-up leaves free. Warming every
// width claims pooled buffers for the life of the process; with a large session
// cache resident (e.g. a 32k-token prefill) the whole envelope can leave less
// free memory than one prefill segment needs, and the prefill then fails to
// allocate its own scratch. The warm stops at this floor, and a price pass that
// would execute an unwarmed width waits for a later call instead.
constexpr uint64_t kVerifyWarmHeadroomBytes = 512ull << 20;


// The highest position the session's set can hold. A pruned set (storage
// pruning: `capacity` pages) stops below n_ctx; a full set reaches it. Writes
// are bounded here; the launches and capture keys stay on n_ctx, so a position
// below the limit lands in the same slot a full set would use.
uint64_t kv_position_limit(const planner::KvCacheSession& session) {
  return session.capacity == 0
             ? session.n_ctx
             : std::min(session.n_ctx, session.capacity);
}


// The row buckets and the two bucket lookups are defined with the verify
// runtime below; the cost curve and the speculative loop ask which bucket a
// length's launch takes before that definition is in scope.
static int verify_bucket_of(int rows);

static int verify_bucket_at_most(int rows);

// The widest width the session's verify set will serve (0 when no set exists).
// Defined with the set below; the pricing loop and the speculative loop read it
// so neither asks for a width the load had to trim under memory pressure.
static int verify_width_limit(const Gemma4Model& m, uint64_t n_ctx,
                              const planner::KvCacheSession& session);

// Whether the session's set already holds a width's runtime (no build).
static bool verify_resident(const Gemma4Model& m, uint64_t n_ctx, int rows,
                            const planner::KvCacheSession& session);

// Whether a width was built and discarded for lack of headroom (no rebuild).
static bool verify_trimmed(const Gemma4Model& m, uint64_t n_ctx, int rows,
                           const planner::KvCacheSession& session);

// Whether a price pass may execute a step of `rows` rows right now: true when
// the load warmed its runtime (a replay allocates nothing) or the device has
// the headroom an unwarmed runtime would claim.
static bool verify_priceable(const Gemma4Model& m, uint64_t n_ctx, int rows,
                             const planner::KvCacheSession& session);

// Whether this recipe's verify widths are warmed and captured at load (see the
// definition with the set below). A recipe that cannot be warmed builds each
// width lazily, when a verify first reaches it.
static bool verify_capturable(const Gemma4Model& m);


// Fill the lengths the budget did not reach from the ones it did: linear
// between measured points, and past the deepest measured point the last
// segment's slope. Verify cost is close to linear in row count (every row
// repeats the same weight read), so an extrapolated tail is a good estimate
// rather than a guess. The filled curve is then projected onto the monotone
// cone: a noisy median must not price a longer verify below a shorter one.
std::array<double, size_t(SpecLengthPolicy::kMax) + 1> spec_interpolate_costs(
    const std::array<double, size_t(SpecLengthPolicy::kMax) + 1>& known) {
  constexpr int n = int(SpecLengthPolicy::kMax) + 1;
  auto c = known;
  std::vector<int> idx;
  idx.reserve(size_t(n));
  for (int k = 0; k < n; ++k)
    if (known[size_t(k)] > 0.0) idx.push_back(k);
  if (idx.size() >= 2) {
    size_t lo = 0;
    for (int k = 0; k < n; ++k) {
      if (known[size_t(k)] > 0.0) continue;
      while (lo + 1 < idx.size() && idx[lo + 1] < k) ++lo;
      if (idx[lo] > k) {
        c[size_t(k)] = known[size_t(idx[lo])];  // below the first measured
      } else if (lo + 1 == idx.size()) {
        const int a2 = idx[idx.size() - 2];
        const int a1 = idx[idx.size() - 1];
        const double slope =
            (known[size_t(a1)] - known[size_t(a2)]) / double(a1 - a2);
        c[size_t(k)] = known[size_t(a1)] + slope * double(k - a1);
      } else {
        const int a = idx[lo];
        const int b = idx[lo + 1];
        const double t = double(k - a) / double(b - a);
        c[size_t(k)] = known[size_t(a)] + t * (known[size_t(b)] - known[size_t(a)]);
      }
    }
  }
  // The independent medians at the knots are noisy in both directions; the
  // projection makes the whole curve non-decreasing without moving a point
  // that already is.
  spec_costs_isotonic(c);
  return c;
}


// The curve is measured from the verify runtimes, which are otherwise built
// only for modes that verify. Pricing sets this for the duration of the
// measurement, so a process whose mode never verifies can still seed the
// record: the curve is written once per build and every later process, of any
// mode, reads it as is.
static thread_local bool g_spec_pricing = false;

void warm_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                            const planner::KvCacheSession& session);


// Measure c(k) for k = 0..kSpecMaxDrafts on synthetic rows and store the curve.
// Reckless verifies through the prefill path, so it is never priced here. Every
// other mode prices an incomplete record, including the off mode, whose verify
// runtimes exist only for the measurement: the record belongs to the build, so
// it must not matter which process happens to write it first. A complete,
// structurally valid record is reused as-is, but the runtime warm-up below
// runs either way: it is what keeps the first request free of a first-use
// graph build, not part of pricing.
void spec_measure_cost_curve(const Gemma4Model& m, uint64_t n_ctx,
                                    DecodeRuntime& rt,
                                    planner::KvCacheSession& session) {
  if (!tune::enabled()) return;
  // Reckless verifies through the prefill path, whose price is a different
  // measurement; the decode-dealt curve is not used there.
  if (spec_mode() == SpecMode::Reckless) return;
  if (!session.caches || session.cache_id == 0) return;

  // A recipe with recurrent state is priced too, and nothing it prices may
  // advance the state: a verify runs tentatively and is resolved (dropped)
  // after each pass, and every k = 0 pass snapshots the committed state first
  // and restores it after, so a price leaves the session where it found it.
  const bool recurrent = model_has_recurrent_state(m);
  std::shared_ptr<planner::StateSetDev> price_states;
  std::vector<planner::GdnStateSnapshot> price_snap;
  if (recurrent) {
    price_states = rt.cuda->states();
    if (!price_states || price_states->size() == 0) return;
  }

  // The depth the curve is measured at: bounded, so the whole curve fits the
  // load budget. What the policy compares across lengths is the curve's shape,
  // and the attention term grows with depth for c(0) and c(k) alike. The rows
  // the measurement writes are rows the first prefill overwrites before any
  // attention extent reaches them (the same argument as the V2 probe's rows).
  // A recurrent verify scans from its state's committed position, so that is
  // where the curve is measured; at load it is the prompt's boundary.
  uint64_t pos =
      n_ctx > uint64_t(planner::kMaxVerifyRows)
          ? std::min<uint64_t>(n_ctx - uint64_t(planner::kMaxVerifyRows), 512)
          : 0;
  if (recurrent) pos = price_states->pos();
  // A real verify feeds distinct tokens, and on a mixture-of-experts recipe the
  // union of the experts those rows route to — not the row count alone — is
  // what its weight streaming pays for. Identical rows would route every row
  // to the same experts and price c(k) far below what the first real verify
  // costs (measured: a 46-row verify priced at 1.9x the plain step cost 70x
  // it). The synthetic rows are spread deterministically over the vocabulary
  // so the union grows with k, the way an accepted draft run's does.
  std::vector<uint64_t> feed(size_t(planner::kMaxVerifyRows));
  {
    const uint64_t span =
        m.config.vocab_size > 2 ? uint64_t(m.config.vocab_size) - 1 : 1;
    for (size_t i = 0; i < feed.size(); ++i)
      feed[i] = 1 + (uint64_t(i) * 997 + 13) % span;
  }
  std::vector<int64_t> out(size_t(planner::kMaxVerifyRows), -1);

  // Warm-up: build every verify row count the policy can reach and capture the
  // anchors, so the first request's bootstrap and any later length choice find
  // their graph already built. Paying that in a request would put 100-300 ms of
  // graph work inside decode steps (the bootstrap's verify runs before the
  // first token). Load owns that one-time cost instead; the set is keyed by the
  // session cache, so later calls at the same context size reuse it.

  SpecLengthPolicy p;
  p.key = spec_cost_identity(m, n_ctx);
  const std::map<std::string, int> cached =
      tune::lookup("spec-length", p.key, tune::build_fingerprint_key());
  bool complete = true;
  for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
    const auto it = cached.find("c" + std::to_string(k));
    if (it != cached.end() && it->second > 0)
      p.cost_us[size_t(k)] = double(it->second);
    else
      complete = false;
  }
  if (complete && spec_cost_record_valid(p.cost_us)) return;

  struct PricingScope {
    bool prev = g_spec_pricing;
    PricingScope() { g_spec_pricing = true; }
    ~PricingScope() { g_spec_pricing = prev; }
  } pricing_scope;
  tune::trace_event("measure", "spec-length", p.key,
                    spec_kernel_fingerprint(), __builtin_FUNCTION());

  // Build the verify runtimes the curve is measured on outside the cost budget,
  // exactly as a verifying mode's load does. In the verifying modes the load
  // warm-up has already built them (a no-op here); this call covers the off
  // mode, whose set exists only because the record has to be priced once per
  // build, and any caller that did not warm. It is a one-time session cost, not
  // a curve measurement: inside the budget below, a mixture-of-experts recipe's
  // ~19 graph builds spend most of it and the tail is priced by extrapolation
  // from a two-point curve.
  //
  // A recipe whose widths are built lazily (routed experts, recurrent state,
  // decode graph disabled) is not priced here at all: building the envelope at
  // load costs device memory this load cannot give back, and the policy prices
  // those widths from the verifies a request actually runs.
  const bool capturable = verify_capturable(m);
  if (capturable)
    (void)verify_priceable(m, n_ctx, int(SpecLengthPolicy::kMax) + 1, session);

  const bool replay_ok =
      rt.prog && rt.cuda->capture_resources_ok(session.cache_id);
  const auto plain_us = [&]() -> double {
    // A plain step commits a recurrent state; the price must not, so the
    // committed states are saved first and restored after (outside the timer).
    if (recurrent) {
      price_snap.clear();
      for (size_t i = 0; i < price_states->size(); ++i)
        price_snap.push_back(price_states->save_slot(i));
    }
    // The embedding reads its token from the persistent device slot (not the
    // host graph input), and a runtime without a captured graph has not seeded
    // that slot yet: a fresh runtime's slot is fresh zeroed memory, a rebuilt
    // session's is recycled pool memory. Seed it before the step so the price
    // feeds the same first token on every session.
    if (!rt.cuda->seed_token(feed[0])) return -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    double us = -1.0;
    // The plain step is priced on the same first token the verify's first row
    // feeds, so the two prices route to the same expert set.
    if (greedy_step(rt, feed[0], pos, replay_ok, [] {}) >= 0)
      us = std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - t0)
               .count();
    if (recurrent) {
      for (size_t i = 0; i < price_states->size(); ++i)
        if (!price_states->restore_slot(i, price_snap[i])) return -1.0;
    }
    return us;
  };
  // The decode runtime builds some of its machinery on the first step; pay that
  // once here, before the clock, so the budget measures prices. The step writes
  // one KV row at `pos`, which is a row the prefill overwrites (same argument
  // as `pos` above), and a recurrent state is restored around it.
  (void)plain_us();

  const double budget_ms = model_has_routed_experts(m)
                               ? kSpecCostLoadBudgetMoeMs
                               : kSpecCostLoadBudgetMs;
  const auto t_load = std::chrono::steady_clock::now();
  const auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t_load)
        .count();
  };
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> known{};
  int measured = 0;
  double last_us = 0.0;  // the previous knot's median (projection input)
  for (int64_t k : kSpecCostBand) {
    if (k > int64_t(SpecLengthPolicy::kMax)) continue;
    // The whole envelope is priced, not only the lengths this process's cap
    // can reach: the record belongs to the build, and a later process with a
    // different cap must read it rather than price the lengths it adds.
    // No room for this length's bucket (its rows plus the padding the graph
    // writes).
    const int bucket = verify_bucket_of(int(k) + 1);
    if (bucket == 0 || pos + uint64_t(bucket) > n_ctx) continue;
    // A length whose runtime the load did not warm allocates its buffers on
    // this pass. When the warm stopped at the memory floor, that is exactly
    // the allocation that must not happen: leave the knot to interpolation.
    // A recipe whose widths are built lazily is not priced past k = 0 here.
    if (k != 0 &&
        (!capturable || !verify_priceable(m, n_ctx, int(k) + 1, session)))
      continue;
    // The budget is checked before a length is started and before its timed
    // passes: a length whose build would overrun it is abandoned rather than
    // priced from a partial sample. The projection stops a whole length from
    // being entered when its repetitions cannot fit; the in-loop check below
    // covers the case where the estimate was too optimistic.
    if (measured >= 2) {
      const double est_ms =
          double(kWarmCostReps + kWarmTimedReps) * last_us / 1000.0 +
          kSpecCostCaptureMs;
      if (elapsed_ms() + est_ms > budget_ms) break;
    }
    const size_t rows = size_t(k) + 1;
    std::vector<double> samples;
    samples.reserve(size_t(kWarmTimedReps));
    bool ok = true;
    for (int i = 0; i < kWarmCostReps + kWarmTimedReps; ++i) {
      if (i == kWarmCostReps && measured >= 2 &&
          elapsed_ms() >= budget_ms) {
        ok = false;
        break;
      }
      double us = -1.0;
      if (k == 0) {
        us = plain_us();
      } else {
        const auto t0 = std::chrono::steady_clock::now();
        if (verify_step_spine_cuda(
                m, std::span<const uint64_t>(feed.data(), rows), pos, session,
                std::span<int64_t>(out.data(), rows)))
          us = std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
        // A price is a repeat of the same rows at the same position: the
        // tentative recurrent scans are dropped, never committed.
        if (model_has_recurrent_state(m)) verify_resolve_states(m, session, 0);
      }
      if (us < 0.0) {
        ok = false;
        break;
      }
      if (i >= kWarmCostReps) samples.push_back(us);
    }
    if (!ok) continue;  // this length cannot run: leave it to interpolation
    std::sort(samples.begin(), samples.end());
    known[size_t(k)] = samples[samples.size() / 2];
    last_us = known[size_t(k)];
    ++measured;
    if (spec_diag_enabled())
      std::fprintf(stderr, "[spec-cost] knot k=%lld us=%.0f elapsed=%.0fms\n",
                   (long long)k, known[size_t(k)], elapsed_ms());
  }
  if (spec_diag_enabled()) {
    // The measured points and the budget they consumed, so a diagnostic run can
    // tell a priced length from an interpolated one.
    std::fprintf(stderr, "[spec-cost] n=%d load=%.0fms budget=%.0fms",
                 measured, elapsed_ms(), budget_ms);
    for (int k = 0; k <= SpecLengthPolicy::kMax; ++k)
      if (known[size_t(k)] > 0.0)
        std::fprintf(stderr, " c%d=%.0f", k, known[size_t(k)]);
    std::fprintf(stderr, "\n");
  }
  if (measured < 2) return;  // nothing to anchor a curve on: warm up as before
  p.cost_us = spec_interpolate_costs(known);
  if (!spec_cost_record_valid(p.cost_us)) return;
  spec_policy_store(p);
}


// Per-session evidence store. The cost model is cached per (model shape,
// context class, verify kernel identity); the acceptance evidence is a
// property of one conversation's workload, so it lives on the session that
// measured it. Every generation call on the same session then starts from the
// hazards that session already observed instead of paying the bootstrap again
// (on a multi-turn trace that is three extra verifies per turn), while a
// different session — a concurrent conversation — is never steered by another
// conversation's acceptance. The store keeps the same bounded window the
// policy uses and only holds rounds this session actually verified.
struct SpecEvidenceSlot {
  std::array<uint32_t, SpecLengthPolicy::kWindow> proposed{};
  std::array<uint32_t, SpecLengthPolicy::kWindow> accepted{};
  size_t next = 0;
  size_t count = 0;
  // The rest of what the live gate learned on this session: the per-bucket
  // hazard windows, the measured-over-predicted cost ratios, the per-band
  // plain and verify timings, and the realized-gain stop loss. A turn verifies
  // a handful of times, so a stop loss that reset every call could never see
  // its eight-sample window; carried on the session it watches the requests
  // the way the cache and the hazards already do. The plain/verify timings are
  // measurements of this conversation's own steps at this depth, not the
  // stored anchors, so carrying them carries no load-time price.
  std::array<std::array<uint32_t, SpecLengthPolicy::kBucketWindow>,
             SpecLengthPolicy::kBuckets> b_proposed{};
  std::array<std::array<uint32_t, SpecLengthPolicy::kBucketWindow>,
             SpecLengthPolicy::kBuckets> b_accepted{};
  std::array<size_t, SpecLengthPolicy::kBuckets> b_count{};
  std::array<double, SpecLengthPolicy::kBuckets> bucket_gain{};
  std::array<uint64_t, SpecLengthPolicy::kBuckets> bucket_gain_n{};
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> ratio{};
  double ratio_all = 0.0;
  std::array<double, SpecLengthPolicy::kBands> t_plain_us{};
  std::array<std::array<double, SpecLengthPolicy::kBands>,
             size_t(SpecLengthPolicy::kMax) + 1> t_verify_us{};
  // Part 2's host-wall ledger: the plain-step wall a verify's gain is measured
  // against and the per-length verify walls. Measurements of this
  // conversation's own steps, so they carry like the band timings.
  double w_plain_us = 0.0;
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> w_verify_us{};
  SpecStopLoss loss;
  // The censoring-aware continuation evidence and the gate's open state. Carried
  // so a reused KV slot serves consecutive stateless turns (code-edit) without
  // re-paying cold start; decayed, not dropped, on a non-continuing request.
  SpecCensorEst censor;
  std::array<SpecCensorEst, SpecLengthPolicy::kBuckets> b_censor{};
  bool gate_open = false;
};


// The session's slot, created on first use.
static SpecEvidenceSlot& spec_evidence_slot(planner::KvCacheSession& session) {
  if (!session.spec_evidence)
    session.spec_evidence = std::make_shared<SpecEvidenceSlot>();
  return *static_cast<SpecEvidenceSlot*>(session.spec_evidence.get());
}


// Load this session's observations from earlier calls. Returns true when the
// window already holds enough verified rounds to skip the bootstrap.
static bool spec_evidence_load(planner::KvCacheSession& session,
                               SpecLengthPolicy& p) {
  if (!session.spec_evidence) return false;
  const SpecEvidenceSlot& s =
      *static_cast<const SpecEvidenceSlot*>(session.spec_evidence.get());
  // Copy the most recent rounds in chronological order, capped.
  const size_t n = std::min(s.count, kSpecEvidenceCarry);
  const size_t begin =
      (s.next + SpecLengthPolicy::kWindow - n) % SpecLengthPolicy::kWindow;
  p.obs_count = 0;
  p.obs_next = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t idx = (begin + i) % SpecLengthPolicy::kWindow;
    p.proposed[p.obs_next] = s.proposed[idx];
    p.accepted[p.obs_next] = s.accepted[idx];
    p.obs_next = (p.obs_next + 1) % SpecLengthPolicy::kWindow;
  }
  p.obs_count = n;
  p.b_proposed = s.b_proposed;
  p.b_accepted = s.b_accepted;
  p.b_count = s.b_count;
  p.bucket_gain = s.bucket_gain;
  p.bucket_gain_n = s.bucket_gain_n;
  p.ratio = s.ratio;
  p.ratio_all = s.ratio_all;
  p.t_plain_us = s.t_plain_us;
  p.t_verify_us = s.t_verify_us;
  p.w_plain_us = s.w_plain_us;
  p.w_verify_us = s.w_verify_us;
  p.censor = s.censor;
  p.b_censor = s.b_censor;
  // The stop-loss window is the session's; its tuning (the window length) is
  // this process's.
  const size_t window = p.loss.window;
  p.loss = s.loss;
  p.loss.window = window;
  // The gate's open state carries only while the stop loss is not closed and
  // the forced-closed knob is off.
  p.gate_open = s.gate_open && !p.loss.closed() && !spec_force_closed();
  return s.count >= kSpecBootstrapObs || s.censor.obs >= kSpecBootstrapObs;
}


static void spec_evidence_store(planner::KvCacheSession& session,
                                const SpecLengthPolicy& p) {
  SpecEvidenceSlot& s = spec_evidence_slot(session);
  s.proposed = p.proposed;
  s.accepted = p.accepted;
  s.next = p.obs_next;
  s.count = p.obs_count;
  s.b_proposed = p.b_proposed;
  s.b_accepted = p.b_accepted;
  s.b_count = p.b_count;
  s.bucket_gain = p.bucket_gain;
  s.bucket_gain_n = p.bucket_gain_n;
  s.ratio = p.ratio;
  s.ratio_all = p.ratio_all;
  s.t_plain_us = p.t_plain_us;
  s.t_verify_us = p.t_verify_us;
  s.w_plain_us = p.w_plain_us;
  s.w_verify_us = p.w_verify_us;
  s.loss = p.loss;
  s.censor = p.censor;
  s.b_censor = p.b_censor;
  s.gate_open = p.gate_open && !p.loss.closed();
}


// Decay a KV session's speculative acceptance evidence on a non-continuing
// request (topic/file change on a reused KV slot), without discarding its
// measured step timings or forcing a full cold start. The continuation
// estimate halves, the per-bucket estimates halve with their sample counts,
// and the stop-loss window clears. `gate_open` survives unless the stop loss
// has closed, so a reused slot serves consecutive stateless code-edit turns
// without re-paying cold start while old-topic evidence fades.
void spec_session_decay(planner::KvCacheSession& session) {
  if (!session.spec_evidence) return;
  auto& s = *static_cast<SpecEvidenceSlot*>(session.spec_evidence.get());
  s.censor.decay(0.5);
  for (size_t b = 0; b < SpecLengthPolicy::kBuckets; ++b) {
    s.b_censor[b].decay(0.5);
    s.bucket_gain_n[b] /= 2;
  }
  s.loss.clear_window();
  if (s.loss.closed()) s.gate_open = false;
  // Keep s.gate_open (when not closed by stop-loss), s.ratio, s.ratio_all,
  // s.t_plain_us, s.t_verify_us, s.w_plain_us, s.w_verify_us intact: timings
  // belong to the model/device shape, and keeping gate_open lets a reused KV
  // slot serve consecutive stateless code-edit turns without re-paying cold
  // start while halving old topic evidence (a, r).
}


// Window forgetting constants for the censoring-aware estimate, sized to match
// the existing windows: the session-wide estimate forgets over the 64-round
// ring (kWindow), a bucket over its 16-round ring (kBucketWindow).
constexpr double kSpecCensorForget = 63.0 / 64.0;

constexpr double kSpecBucketForget = 15.0 / 16.0;


// Record one proposal's proposal/accept outcome into the bounded window and
// refresh the diagnostic EMA. The outcome is a real verify's, or a closed
// gate's shadow round scored against the plain path's own emissions — the
// same proposal checked against the same verifier.
static void spec_policy_observe(SpecLengthPolicy& p, size_t k, size_t accepted) {
  p.proposed[p.obs_next] = uint32_t(k);
  p.accepted[p.obs_next] = uint32_t(accepted);
  p.obs_next = (p.obs_next + 1) % SpecLengthPolicy::kWindow;
  if (p.obs_count < SpecLengthPolicy::kWindow) ++p.obs_count;
  if (k > 0) {
    p.alpha = 0.5 * p.alpha + 0.5 * (double(accepted) / double(k));
  }
  p.current_k = int64_t(k);
  // A fully accepted round extends the run that earns a deep probe; any
  // rejection (or a plain step, which never reaches here) ends it.
  if (k > 0 && accepted == k)
    ++p.full_run;
  else
    p.full_run = 0;
  ++p.since_probe;
  p.censor.observe(k, accepted, kSpecCensorForget);
}


// The expected emitted tokens at draft length k: the censoring-aware
// continuation estimate (plan.h: SpecCensorEst). A fully accepted short run is
// right-censored — it says the continuation reached at least k — and the old
// window mean read it as a sample of length k, so the gate could never learn
// that a deeper verify pays (round 22: all 32 k=3 verifies were full runs and
// the veto priced k=63 at E=4).
static double spec_policy_expected(const SpecLengthPolicy& p, int64_t k) {
  return p.censor.expected_run(k);
}


// The drafter-confidence window: a bucket with enough rounds answers for a
// proposal whose match is this long from its own rounds. The hazards are
// computed over exactly those rounds, so a bucket in which matches never
// survive yields the plain step's one token (no verify) while a bucket of
// copied blocks reaches as deep as the copy did — the mixed window's reach
// curve is used only until a bucket has evidence of its own.
static constexpr size_t kSpecBucketMin = 3;


static double spec_bucket_expected(const SpecLengthPolicy& p, int64_t k,
                                   size_t bucket) {
  const double e = spec_policy_expected(p, k);
  if (k <= 0 || bucket >= SpecLengthPolicy::kBuckets) return e;
  // A bucket whose own verifies have not paid the gate's margin keeps the
  // plain step's value: with E = 1 no length prices above breaking even, so
  // the bucket is closed even when its hazards look deep. The explore path
  // still asks the drafter at the cheapest depth, so a workload that starts
  // repeating again reopens the bucket by measuring it.
  if (p.bucket_gain_n[bucket] >= kSpecBucketMin &&
      p.bucket_gain[bucket] < 1.0 + spec_gate_margin())
    return 1.0;
  if (p.b_censor[bucket].obs < kSpecBucketMin) return e;
  return p.b_censor[bucket].expected_run(k);
}


// Record one proposal (a real verify, or a shadow-scored round) in its
// match-length bucket's window.
static void spec_bucket_observe(SpecLengthPolicy& p, size_t bucket, size_t k,
                                size_t accepted) {
  if (bucket >= SpecLengthPolicy::kBuckets) return;
  const size_t slot = p.b_count[bucket] % SpecLengthPolicy::kBucketWindow;
  p.b_proposed[bucket][slot] = uint32_t(k);
  p.b_accepted[bucket][slot] = uint32_t(accepted);
  ++p.b_count[bucket];
  p.b_censor[bucket].observe(k, accepted, kSpecBucketForget);
}


// A closed gate's scored round is evidence like a verify's, but it chose no
// length: the open gate's hysteresis must start from a plain step, not from
// the proposal's own length.
static void spec_shadow_observe(SpecLengthPolicy& p, size_t bucket, size_t k,
                                size_t accepted) {
  spec_policy_observe(p, k, accepted);
  spec_bucket_observe(p, bucket, k, accepted);
  p.current_k = 0;
  ++p.shadow_rounds;
}


// S4: one line per live-gate decision, so a diagnostic run can say what was
// priced and why the gate chose what it chose.
static void spec_diag_live_choice(int64_t max_k, int64_t chosen,
                                  int64_t current, double plain_us,
                                  const SpecLengthPolicy& p,
                                  std::span<const double> prices,
                                  std::span<const double> expected) {
  if (!spec_diag_enabled()) return;
  std::fprintf(stderr,
               "[spec-choice] max_k=%lld chosen=%lld current=%lld obs=%zu "
               "full_run=%llu a=%.2f r=%.2f q=%.4f t_plain=%.0f bw=%.0f "
               "hit=%.3f closed=%llu E=",
               (long long)max_k, (long long)chosen, (long long)current,
               p.obs_count, (unsigned long long)p.full_run, p.censor.a,
               p.censor.r, p.censor.q(), plain_us, p.bw_live, p.hit_rate,
               (unsigned long long)p.loss.closed_left);
  for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
    std::fprintf(stderr, "%s%.2f", k ? "," : "", expected[size_t(k)]);
  std::fprintf(stderr, " c=");
  for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
    std::fprintf(stderr, "%s%.0f", k ? "," : "", prices[size_t(k)]);
  std::fprintf(stderr, " r=");
  for (int64_t k = 0; k <= kSpecMaxDrafts; ++k)
    std::fprintf(stderr, "%s%.2f", k ? "," : "", p.ratio[size_t(k)]);
  std::fprintf(stderr, "\n");
}


// Execute the program's speculative loop from (token, pos, step). One
// iteration is the program body: draft up to max_drafts tokens from the
// accepted history, then either replay the captured single decode step (the
// drafter proposed nothing) or run the row-invariant verify step over
// [last token, drafts...]; accept keeps the longest draft prefix that matches
// the verifier's per-row argmax plus the verifier's own next token; emit writes
// the accepted run, truncated at the first stop token exactly as the plain
// loop truncates; the position advances by the run's length.
//
// The sequence is bit-identical to the plain loop: by the verify step's row
// invariance, row i's argmax is the token the plain decode step at position
// L+i+1 produces, so the accepted run is the plain continuation and a rejected
// draft only discards work. `history` is the accepted token history known to
// the caller (the prompt, or empty when the prefill was not seen here); it
// seeds the drafter, and the drafter only ever proposes — acceptance is the
// verifier's decision. In `auto` mode the policy above chooses each
// iteration's draft length.
// spec-r3 measurement knobs. Both are read once; unset keeps today's
// behaviour, so neither changes the engine unless explicitly set.
static bool spec_force_plain() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_FORCE_PLAIN");
    return e != nullptr && std::string_view(e) == "1";
  }();
  return v;
}


// Part 2a prices the policy from host wall time; the device event pair is a
// diagnostic input only, so no pair is recorded unless a diagnostic run asks
// for one. Unset keeps the diagnostic off.
static bool spec_time_steps() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_TIME_STEPS");
    return e != nullptr && std::string_view(e) == "1";
  }();
  return v;
}


// A device buffer the pool could not serve latches CUDA's last error. The
// GGML-derived kernels return the previous error from cudaFuncSetAttribute and
// abort on it, so after a handled out-of-memory failure the error is consumed
// here. Any other error stays latched: a real fault must still be reported by
// the launch that hits it.
static void clear_cuda_oom() {
  if (cudaPeekAtLastError() == cudaErrorMemoryAllocation)
    (void)cudaGetLastError();
}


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


// ---------------------------------------------------------------------------
// B3: the row-invariant verify step. One verify graph per row count: the decode
// graph emitted with `rows` query positions, run through the verify phase's
// passes (decode fusions, KV append left on attention), planned and captured as
// its own graph. Sharing the decode runtime's cache is the point: the verify
// appends rows at pos..pos+rows-1 exactly as `rows` plain decode steps would, so
// the cache after a verify is the cache a chained decode would have written.
//
// The graphs are held in one set per (model, n_ctx, cache identity). The load
// warm-up builds and captures every row count the policy can reach, so no
// request pays graph construction or capture; the set shares the session's KV
// cache and the process-wide device-resident weights, and each runtime's
// staging buffers are sized for the widest row set (planner::kMaxVerifyRows).
// ---------------------------------------------------------------------------
// The row buckets a verify step runs in. Counts 2..16 are each their own
// bucket; above that the buckets widen to 24, 32, 48 and 64. A step with r
// rows runs the smallest bucket >= r, so the set holds one captured graph per
// bucket (19) rather than one per reachable width (63), while every width in
// 2..64 stays reachable. The rows a step adds past its own feed repeat the
// last draft token: their logits are ignored and their KV entries lie beyond
// the accepted length, where the next steps overwrite them in order.
constexpr int kVerifyBuckets[] = {2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                                  12, 13, 14, 15, 16, 24, 32, 48, 64};


// The smallest bucket that can serve `rows` rows, or 0 above the envelope.
static int verify_bucket_of(int rows) {
  for (int b : kVerifyBuckets)
    if (b >= rows) return b;
  return 0;
}


// The largest bucket that fits in `rows` positions, or 0 when none does. This
// is the widest step whose whole launch (its own rows plus the bucket's
// padding) stays inside the requested span.
static int verify_bucket_at_most(int rows) {
  int b = 0;
  for (int x : kVerifyBuckets)
    if (x <= rows) b = x;
  return b;
}


std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<VerifySet>>
    g_verify_runtimes;


std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<MtpRuntime>>
    g_mtp_runtimes;


// The widest verify the current mode can run. "on" verifies at one fixed cap,
// so only that row count is reachable; "auto" and an undecided mode (the probe
// may still select auto) can verify every length the policy proposes, up to
// the envelope unless the environment shortens the cap. The cost measurement
// prices every knot of its band, and the deepest knot is the 64-row bucket, so
// the pricing path builds the whole envelope whatever the mode's own cap is:
// the record belongs to the build, and a process of any mode may be the one
// that prices it. The record still covers every length (the ones between
// knots are interpolated).
static int verify_row_limit() {
  const SpecMode mode = spec_mode();
  const int cap =
      int(std::min<int64_t>(kSpecMaxDrafts, spec_max_drafts(spec_adaptive())));
  if (g_spec_pricing) return verify_bucket_of(int(kSpecMaxDrafts) + 1);
  if (mode == SpecMode::Off) return 1;
  return verify_bucket_of(cap + 1);
}


// Whether this recipe's verify widths are warmed and captured at load. A recipe
// with routed experts or recurrent state cannot be warmed (§10), and with the
// decode graph disabled nothing can be captured; for those, building the whole
// envelope at load buys no capture, and each width's backend holds device
// memory for the life of the process (measured: ~55 MB per width on the 35B
// MoE), so the widths are built one at a time when a verify first reaches
// them, under the same headroom rule.
static bool verify_capturable(const Gemma4Model& m) {
  return cuda_graph_decode_enabled() && !model_has_routed_experts(m) &&
         !model_has_recurrent_state(m);
}


// Warm one row count and, when `capture`, record its step. The warm-up run
// allocates every pooled buffer and uploads the weights the capture pass then
// only records. Its KV stores are suppressed: the rows it would append land on
// the cache's ring at positions past the session's live length, which a
// sliding-window ring maps onto live slots. The ids and position are
// placeholders, every real call stages its own before replay. The capture reads
// the token ids from `tokens_buf_` and the base position from `pos_buf_`, both
// restaged before every replay, so one capture per row count serves every call
// at any depth. Returns whether the runtime ended up captured.
static bool warm_verify_runtime(VerifyRuntime& rt, uint64_t n_ctx, int rows,
                                bool capture) {
  const uint64_t warm_pos = n_ctx > uint64_t(rows) ? n_ctx - uint64_t(rows) : 0;
  const std::vector<uint64_t> warm(size_t(rows), 0);
  std::vector<sx::Bytes> warm_in{encode_i64(0), encode_i64(warm_pos)};
  rt.add_steer(warm_in);
  auto warm_run = [&]() {
    return bool(rt.exec->execute(rt.plan, rt.snap, warm_in));
  };
  std::vector<sx::Bytes> in{encode_i64(0), encode_i64(0)};
  rt.add_steer(in);
  auto run = [&]() {
    return bool(rt.exec->execute(rt.plan, rt.snap, in));
  };
  rt.cuda->set_kv_write_suppressed(true);
  const bool warmed = rt.cuda->set_prefill_tokens(warm) &&
                      rt.cuda->set_verify_pos(warm_pos, rows) && warm_run();
  rt.cuda->set_kv_write_suppressed(false);
  if (!warmed) return false;
  rt.cuda->synchronize();
  rt.warmed = true;
  if (!capture) return true;
  // Capture records the launches without executing them, so the graph bakes the
  // session's pointers while no kernel writes a row of it.
  if (rt.cuda->set_prefill_tokens(warm) && rt.cuda->set_verify_pos(0, rows))
    rt.prog = rt.cuda->record_step(run);
  return bool(rt.prog);
}


// Build every row count the mode can reach, bound to `session`'s cache, and
// capture them here at load. Each row count is its own shape-specialized graph
// (the verify attribute scales every node), so "one runtime" is the set, not a
// re-planned graph: the cache, the device-resident weights and the process-wide
// scratch allocator are shared. A build failure for one row count leaves that
// slot empty; a verify at that width then fails cleanly instead of silently
// running another graph.
static std::unique_ptr<VerifySet> build_verify_set(
    const Gemma4Model& m, uint64_t n_ctx,
    const planner::KvCacheSession& session, int limit_override = 0) {
  auto set = std::make_unique<VerifySet>();
  set->cache = session.caches;
  set->cache_id = session.cache_id;
  const int limit =
      std::min<int>(planner::kMaxVerifyRows,
                    limit_override > 0 ? limit_override : verify_row_limit());
  if (limit < 2) return nullptr;
  // Only the bucket widths are built; every row count up to `limit` rounds up
  // to one of them.
  const int build_upto = verify_bucket_at_most(limit);
  if (build_upto < 2) return nullptr;
  // Each bucket's warm-up executes a verify step on the session; a recipe with
  // routed experts or recurrent state is neither warmed nor captured (§10).
  const bool graphs = verify_capturable(m);
  // A recipe that is not warmed claims no device memory here: its runtimes run
  // through the executor and allocate their working set on first use. On a
  // device already below the warm headroom those allocations cannot be served,
  // so the set is not built at all; every width then prices as unusable and
  // the loop takes the plain step (the same behaviour as a mode that never
  // verifies). A dense recipe is covered by the memory floor in the warm loop
  // below, which measures the same headroom before each warm.
  uint64_t free_before = 0;
  (void)planner::device::free_bytes(&free_before);
  if (!graphs && free_before != 0 && free_before < kVerifyWarmHeadroomBytes)
    return nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  const auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };
  int built = 0;
  for (int rows : kVerifyBuckets) {
    if (rows > build_upto) break;
    auto rt = build_verify_runtime(m, n_ctx, rows, session);
    if (!rt) continue;
    set->rows[size_t(rows)] = std::move(rt);
    ++built;
  }

  // Warm and capture. The four anchor widths are paid first: they carry the
  // load cost curve's knots and include the probe's k = 1, so a request's first
  // bootstrap and the policy's first decision find their graphs captured.
  // The widest reachable width is paid next (the evidence bootstrap verifies
  // there). With the budget spent, the remaining widths stay built but
  // uncaptured: they run the same graph and kernels through the set's executor
  // without a graph launch, and no build or capture moves into a request.
  int order[planner::kMaxVerifyRows + 1];
  int n_order = 0;
  bool queued[planner::kMaxVerifyRows + 1] = {};
  bool anchor_row[planner::kMaxVerifyRows + 1] = {};
  auto enqueue = [&](int rows, bool anchor) {
    if (rows < 2 || rows > build_upto) return;
    if (anchor) anchor_row[rows] = true;
    if (queued[rows]) return;
    queued[rows] = true;
    order[n_order++] = rows;
  };
  for (int rows : {2, 4, 8, 16}) enqueue(rows, /*anchor=*/true);
  enqueue(build_upto, /*anchor=*/true);
  for (int rows : kVerifyBuckets) enqueue(rows, /*anchor=*/false);

  int captured = 0, warmed = 0;
  bool warmed_bucket[planner::kMaxVerifyRows + 1] = {};
  int limit_rows = build_upto;
  bool memory_stop = false;
  for (int i = 0; graphs && i < n_order; ++i) {
    const int rows = order[i];
    VerifyRuntime* rt = set->rows[size_t(rows)].get();
    if (!rt) continue;
    // The anchors are always paid; the rest only while the set's share of the
    // load budget lasts (the curve measures in the rest of it). A budget stop
    // leaves those widths built and usable through the executor (a later call
    // allocates them), so it does not shrink the envelope.
    if (!anchor_row[rows] && elapsed_ms() >= kSpecVerifySetBudgetMs) break;
    // The memory floor: a warm claims device memory for the rest of the
    // process, and a later prefill needs its own working set. Stop paying
    // (and claiming) once the next warm could push the device under it, and
    // shrink the envelope to the widths that did warm (below).
    uint64_t free_b = 0;
    const bool have_free = planner::device::free_bytes(&free_b);
    if (have_free && free_b < kVerifyWarmHeadroomBytes) {
      memory_stop = true;
      break;
    }
    if (warm_verify_runtime(*rt, n_ctx, rows, /*capture=*/true)) {
      ++warmed;
      warmed_bucket[rows] = true;
      if (rt->prog) ++captured;
      continue;
    }
    // A failed warm under memory pressure means this width cannot run here:
    // release it so its partial buffers return to the pool. A capture failure
    // without pressure leaves the runtime in place: it runs the same graph
    // through the executor.
    if (have_free) {
      uint64_t after_b = 0;
      if (planner::device::free_bytes(&after_b) &&
          after_b >= kVerifyWarmHeadroomBytes)
        continue;
    }
    memory_stop = true;
    set->rows[size_t(rows)].reset();
    limit_rows = std::min(limit_rows, rows - 1);
    --built;
  }
  // Under memory pressure the envelope is the largest bucket whose whole run
  // warmed: the warm order pays anchors out of order, so "the widest warmed"
  // can sit above an unaffordable gap, and a width in that gap would allocate
  // its runtime inside a request. A width past the gap would be reachable only
  // by stepping over it, which the bucket lookup never does.
  if (memory_stop) {
    int contiguous = 1;
    for (int rows : kVerifyBuckets) {
      if (rows > build_upto) break;
      if (!warmed_bucket[rows] || !set->rows[size_t(rows)]) break;
      contiguous = rows;
    }
    limit_rows = std::min(limit_rows, contiguous);
  }
  // Widths above the servable limit are released too: the policy is clamped to
  // the limit, so nothing can reach them, and their host plans are dead weight.
  for (int rows : kVerifyBuckets) {
    if (rows <= limit_rows) continue;
    if (set->rows[size_t(rows)]) {
      set->rows[size_t(rows)].reset();
      --built;
    }
  }
  set->limit = verify_bucket_at_most(limit_rows);
  if (spec_diag_enabled()) {
    uint64_t free_b = 0;
    (void)planner::device::free_bytes(&free_b);
    std::fprintf(stderr,
                 "[spec-cost] verify set rows=2..%d (buckets) built=%d "
                 "warmed=%d captured=%d %.0fms budget=%.0fms free=%llu->%llu\n",
                 build_upto, built, warmed, captured, elapsed_ms(),
                 kSpecVerifySetBudgetMs, (unsigned long long)free_before,
                 (unsigned long long)free_b);
  }
  return built > 0 ? std::move(set) : nullptr;
}


// Build (or fetch) the verify set bound to `session`'s cache. Keyed by the
// cache identity as well as the shape: a capture is only replayable against the
// set it was recorded with, and a second session must not evict the first
// session's captures. Returns nullptr when the mode never verifies (except
// under the cost measurement, which needs the runtimes to price them) or on a
// build/plan failure.
static VerifySet* get_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                                 const planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (!session.caches || session.cache_id == 0) return nullptr;
  // The decode-dealt verify set exists only for modes that run it; reckless
  // verifies through the prefill path (verify_step_reckless).
  if (spec_mode() == SpecMode::Reckless) return nullptr;
  if (spec_mode() == SpecMode::Off && !g_spec_pricing) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_verify_runtimes.find(key);
    if (it != g_verify_runtimes.end()) return it->second.get();
  }

  // A recipe that cannot be warmed or captured builds no width here: the set
  // is registered empty and get_verify_runtime builds each width on first use.
  // Building the envelope at load would hold one backend's device memory per
  // width (see verify_capturable) with no capture to amortize it.
  if (!verify_capturable(m)) {
    auto set = std::make_unique<VerifySet>();
    set->cache = session.caches;
    set->cache_id = session.cache_id;
    set->limit = 0;  // no built limit: each width is priced when reached
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_verify_runtimes.find(key);
    if (it != g_verify_runtimes.end()) return it->second.get();
    VerifySet* raw = set.get();
    g_verify_runtimes.emplace(key, std::move(set));
    return raw;
  }

  auto set = build_verify_set(m, n_ctx, session);
  if (!set) return nullptr;
  if (tune_resolution_failed("verify set")) return nullptr;

  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_verify_runtimes.find(key);
  if (it != g_verify_runtimes.end()) return it->second.get();
  VerifySet* raw = set.get();
  g_verify_runtimes.emplace(key, std::move(set));
  return raw;
}


void warm_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                            const planner::KvCacheSession& session) {
  // §10: no warm (or captured) run is executed for a recipe with recurrent
  // state or routed experts — the former would advance its state, the latter
  // would stream expert weights. Such a recipe builds no width at load at all:
  // this call only registers the session's (empty) set, and each width is
  // built when a verify first reaches it (get_verify_runtime).
  (void)get_verify_set(m, n_ctx, session);
}


// Detach the session's verify set from its cache identity so a KV growth can
// rebind it to the grown set instead of releasing every width and rebuilding
// the envelope inside a decode step (measured: 1.7-2.2 s of graph builds and
// captures per grown identity, all of it inside the first verify of the new
// identity). The set keeps the old cache set alive until rebind drops it.
std::unique_ptr<VerifySet> take_verify_set(
    const Gemma4Model& m, uint64_t n_ctx, uint64_t cache_id,
    uint64_t style_id) {
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it =
      g_verify_runtimes.find(std::make_tuple(&m, n_ctx, cache_id, style_id));
  if (it == g_verify_runtimes.end()) return nullptr;
  auto set = std::move(it->second);
  g_verify_runtimes.erase(it);
  return set;
}


// Point a detached set at the session's new cache identity. Every width's
// backend adopts the new set (and, for a recurrent recipe, the state set the
// session published). A recording is dropped: the growth changed the cache
// buffers' device pointers and the slot count their launches carried, so the
// recorded graph cannot be replayed. The graph, the plan and the warmed
// buffers stay; run_verify_step re-records the step from them at its next
// call, which costs a capture rather than a rebuild-and-warm of the width.
void rebind_verify_set(VerifySet& set,
                              const planner::KvCacheSession& session) {
  set.cache = session.caches;
  set.cache_id = session.cache_id;
  for (auto& slot : set.rows) {
    VerifyRuntime* rt = slot.get();
    if (!rt) continue;
    rt->cuda->share_caches(session);
    rt->cache = session.caches;
    rt->cache_id = session.cache_id;
    if (rt->prog) {
      rt->prog.reset();
      rt->recapture = true;
      rt->capture_failed = false;
    }
  }
}


// Register a detached set under the session's current identity. First insert
// wins, as in get_verify_set: a set built concurrently for the same identity
// keeps its place and this one is dropped.
void register_verify_set(const Gemma4Model& m, uint64_t n_ctx,
                                const planner::KvCacheSession& session,
                                std::unique_ptr<VerifySet> set) {
  if (!set) return;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  if (g_verify_runtimes.find(key) != g_verify_runtimes.end()) return;
  g_verify_runtimes.emplace(key, std::move(set));
}


// The verify graph for one width, from the session's set. A capturable
// recipe's widths were built by the load warm-up (see build_verify_set); a
// recipe that cannot be captured builds the one width here, on first use, and
// keeps it only if the device still has the warm headroom afterwards.
static VerifyRuntime* get_verify_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                         int rows,
                                         const planner::KvCacheSession& session) {
  if (rows < 2 || rows > planner::kMaxVerifyRows) return nullptr;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return nullptr;
  VerifySet* set = get_verify_set(m, n_ctx, session);
  if (!set) return nullptr;
  if (VerifyRuntime* rt = set->rows[size_t(bucket)].get()) return rt;
  // A capturable set was built whole at load; a null slot there means the
  // width was trimmed for memory and must not be rebuilt inside a request.
  if (verify_capturable(m)) return nullptr;
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    if (set->failed[size_t(bucket)]) return nullptr;
  }
  // What the build may draw on, not what the driver happens to hold: the
  // blocks the pool parked (a previous turn's verify widths, a grown cache's
  // old extent) are handed back to the driver when a request does not fit.
  uint64_t avail_b = 0;
  if (planner::device::available_bytes(&avail_b) &&
      avail_b < kVerifyWarmHeadroomBytes)
    return nullptr;
  auto built = build_verify_runtime(m, n_ctx, bucket, session);
  if (!built) return nullptr;
  // The build claims a backend's buffers for the life of the process. Keep it
  // only when the device still has the headroom a later prefill needs; the
  // discarded runtime's buffers are parked in the pool, so trim them back to
  // the driver rather than leaving the device that short, and record the
  // width so this request does not rebuild it just to discard it again.
  if (planner::device::available_bytes(&avail_b) &&
      avail_b < kVerifyWarmHeadroomBytes) {
    built.reset();
    planner::device::trim();
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    set->failed[size_t(bucket)] = true;
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto& slot = set->rows[size_t(bucket)];
  if (!slot) slot = std::move(built);
  return slot.get();
}


// The widest width the session's set will serve, without building it. 0 when
// no set exists: a mode that never verifies, or one whose load has not run.
static int verify_width_limit(const Gemma4Model& m, uint64_t n_ctx,
                              const planner::KvCacheSession& session) {
  if (!session.caches || session.cache_id == 0) return 0;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto it = g_verify_runtimes.find(key);
  return it == g_verify_runtimes.end() ? 0 : it->second->limit;
}


// Whether the session's set already holds this width's runtime, without
// building anything. A resident runtime has claimed its buffers: running it
// asks the device for nothing, so the warm headroom below is a build-time
// requirement, not a standing one. (A lazy set's widths are built by the
// warm-up that prices the curve; checking the free bytes alone would then
// price every measured width unusable and the gate would starve itself.)
static bool verify_resident(const Gemma4Model& m, uint64_t n_ctx, int rows,
                            const planner::KvCacheSession& session) {
  if (!session.caches || session.cache_id == 0) return false;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return false;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto it = g_verify_runtimes.find(key);
  return it != g_verify_runtimes.end() &&
         it->second->rows[size_t(bucket)] != nullptr;
}


// Whether this width was built once and discarded for lack of headroom. Such a
// width is not rebuilt inside the same request (another attempt would be
// discarded the same way); a narrower width is offered instead.
static bool verify_trimmed(const Gemma4Model& m, uint64_t n_ctx, int rows,
                           const planner::KvCacheSession& session) {
  if (!session.caches || session.cache_id == 0) return false;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return false;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  const auto it = g_verify_runtimes.find(key);
  return it != g_verify_runtimes.end() && it->second->failed[size_t(bucket)];
}


static bool verify_priceable(const Gemma4Model& m, uint64_t n_ctx, int rows,
                             const planner::KvCacheSession& session) {
  VerifyRuntime* rt = get_verify_runtime(m, n_ctx, rows, session);
  if (!rt) return false;
  if (rt->prog) return true;
  // A width that was already built needs no headroom to run; only a width
  // this call just built did (get_verify_runtime enforced it there).
  if (verify_resident(m, n_ctx, rows, session)) return true;
  uint64_t free_b = 0;
  return !planner::device::free_bytes(&free_b) ||
         free_b >= kVerifyWarmHeadroomBytes;
}


// The same row-invariant graph for the opt-in prefill path
// (SONICBOOM_REPRO_PREFILL=decode). The spec verify set is mode-gated — it is
// built only when speculation runs — but prefix-reuse identity holds regardless
// of the spec mode, so this path keeps its own set, keyed the same way and
// built lazily for the widths it actually visits (16 rows and a remainder).
std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t, int>,
                std::unique_ptr<VerifyRuntime>>
    g_repro_verify_runtimes;


// The non-greedy one-row runtime the repro prefill's last prompt token runs
// through. Built once per session cache and reused across requests; unlike the
// verify set it has no capture, so each call stages its own token and position.
// Keeping it here rather than building one per prefill keeps the pp number a
// measurement of the arithmetic, not of a graph build.
std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<DecodeRuntime>>
    g_repro_eval_runtimes;


VerifyRuntime* get_repro_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (rows < 2 || rows > planner::kMaxVerifyRows) return nullptr;
  if (!session.caches || session.cache_id == 0) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session), rows);
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_repro_verify_runtimes.find(key);
    if (it != g_repro_verify_runtimes.end()) return it->second.get();
  }
  auto rt = build_verify_runtime(m, n_ctx, rows, session);
  if (!rt) return nullptr;
  if (tune_resolution_failed("repro verify runtime")) return nullptr;
  // Warm and capture like the spec set. The warm-up's KV writes are suppressed,
  // so no live row of the session cache is touched before the first chunk. A
  // recipe with recurrent state pays no warm run (§10) — it would advance the
  // state — and its runtime is left uncaptured; the first real batch allocates
  // its buffers. Routed experts are warmed but never captured.
  if (!model_has_recurrent_state(m))
    (void)warm_verify_runtime(*rt, n_ctx, rows,
                              cuda_graph_decode_enabled() &&
                                  !model_has_routed_experts(m));
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_repro_verify_runtimes.find(key);
  if (it != g_repro_verify_runtimes.end()) return it->second.get();
  VerifyRuntime* raw = rt.get();
  g_repro_verify_runtimes.emplace(key, std::move(rt));
  return raw;
}


// Forced-token runs: a grammar step with exactly one allowed token runs as one
// verify batch, whose row i is the plain decode at position start_pos+i. The
// spec set exists only for modes that speculate, and a forced run is
// grammar-driven and independent of speculation, so this set is its own, keyed
// like the others and built for every reachable width on first use (the first
// batch pays the replay, not the build).
std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, uint64_t>,
                std::unique_ptr<VerifySet>>
    g_forced_verify_runtimes;


static VerifyRuntime* get_forced_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (rows < 2 || rows > planner::kMaxVerifyRows) return nullptr;
  if (!session.caches || session.cache_id == 0) return nullptr;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id,
                                   session_style_id(&session));
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_forced_verify_runtimes.find(key);
    if (it != g_forced_verify_runtimes.end())
      return it->second->rows[size_t(bucket)].get();
  }
  auto built = build_verify_set(m, n_ctx, session, planner::kMaxVerifyRows);
  if (!built) return nullptr;
  if (tune_resolution_failed("forced verify set")) return nullptr;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_forced_verify_runtimes.find(key);
  if (it != g_forced_verify_runtimes.end())
    return it->second->rows[size_t(bucket)].get();
  VerifySet* raw = built.get();
  g_forced_verify_runtimes.emplace(key, std::move(built));
  return raw->rows[size_t(bucket)].get();
}


// V2: the startup probe behind an unset SONICBOOM_SPEC. One plain decode step
// and one k=1 verify step are timed on this GPU (after untimed warm replays);
// their ratio decides the generation loop, because it is the price of a verify
// row relative to a plain step. A k=1 iteration emits at most 2 tokens
// (E(1,a) = 1 + a) for `ratio` plain steps, so even perfect acceptance is
// unprofitable once the ratio exceeds 2. The probe only rules out the GPU
// where speculation cannot pay at any workload; which workload pays is the
// length policy's decision, made from measured acceptance, not from the
// startup probe. A ratio below kSpecProbeAutoRatio therefore selects auto.
//
// The result is cached per SM in the Q1 autotune file under
// ("spec_verify_ratio", "decode"), so only the first process on a GPU pays the
// probe. SONICBOOM_SPEC_PROBE_MS="<plain_ms>,<verify_ms>" replaces the measured
// pair (the test seam; measurement only, no kernel changes).
constexpr double kSpecProbeAutoRatio = 2.0;


// The probe measures whole replays: the captured plain step (position staging,
// graph replay, token readback) against the captured 2-row verify step (token
// + position staging, replay, sync). Both include the same host round-trip, so
// the ratio compares the device work, not the launch overhead.
static bool spec_probe_measure(const Gemma4Model& m, DecodeRuntime* rt,
                               uint64_t n_ctx, uint64_t pos,
                               const planner::KvCacheSession* session,
                               uint64_t& verify_cache_id, double& plain_ms,
                               double& verify_ms) {
  // §10: the probe replays a plain step and a verify step on the live cache;
  // a recipe with recurrent state is never measured.
  if (model_has_recurrent_state(m)) return false;
  if (!cuda_graph_decode_enabled() || !rt || !rt->prog) return false;
  if (pos + 2 > n_ctx) return false;  // the k=1 verify appends 2 rows
  // The probe's verify runtime is bound to the same cache as the decode runtime
  // it measures: the caller's session cache when there is one, otherwise the
  // anonymous runtime's own (published into a local identity).
  planner::KvCacheSession local;
  const planner::KvCacheSession* kv = session;
  if (!kv || !kv->caches || kv->cache_id == 0) {
    rt->cuda->publish_cache(local);
    kv = &local;
  }
  if (!kv->caches || kv->cache_id == 0) return false;
  verify_cache_id = kv->cache_id;
  VerifyRuntime* vrt = get_verify_runtime(m, n_ctx, 2, *kv);
  if (!vrt || !vrt->prog) return false;
  // Built after the verify runtime: its construction may have grown the global
  // scratch, and the plain step's capture must still be replayable.
  if (!rt->cuda->capture_resources_ok(kv->cache_id)) return false;

  auto ms_since = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
  };
  auto plain = [&](uint64_t p) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    float tok = -1.0f;
    hal::StepProgram* step_prog = rt->step_at(p);
    if (!step_prog || !rt->cuda->set_pos(p) || !step_prog->replay() ||
        !rt->cuda->read_token(&tok))
      return -1.0;
    return ms_since(t0);
  };
  const uint64_t ids[2] = {1, 1};
  auto verify = [&](uint64_t p) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    if (!vrt->cuda->stage_prefill_tokens(
            *vrt->prog, std::span<const uint64_t>(ids, 2)) ||
        !vrt->cuda->stage_verify_pos(*vrt->prog, p, 2) ||
        !vrt->prog->replay() || !vrt->prog->sync())
      return -1.0;
    return ms_since(t0);
  };
  // Warm both replays untimed (the verify capture's first replay included),
  // then time one of each at the same position. The rows the probe writes are
  // rows the caller is about to overwrite: prefill/decode writes every
  // position before any attention extent can read it.
  if (plain(pos) < 0.0 || verify(pos) < 0.0) return false;
  const double p_ms = plain(pos);
  const double v_ms = verify(pos);
  if (!(p_ms > 0.0) || !(v_ms > 0.0)) return false;
  plain_ms = p_ms;
  verify_ms = v_ms;
  return true;
}


static bool spec_probe_injected(double& plain_ms, double& verify_ms) {
  const char* e = std::getenv("SONICBOOM_SPEC_PROBE_MS");
  if (!e || !*e) return false;
  char* end = nullptr;
  const double p = std::strtod(e, &end);
  if (end == e || *end != ',') return false;
  const char* v = end + 1;
  char* end2 = nullptr;
  const double q = std::strtod(v, &end2);
  if (end2 == v || *end2 != '\0' || !(p > 0.0) || !(q > 0.0)) return false;
  plain_ms = p;
  verify_ms = q;
  return true;
}


// Resolve the mode when SONICBOOM_SPEC was unset: load the cached ratio, or
// measure it once and store it. Returns the runtime to decode with — always
// `rt` itself: runtimes built under an undecided mode already carry the
// speculative program, and the loop dispatch only runs it when spec_enabled()
// is true, so the decision is a process-wide flag rather than a rebuild of the
// runtimes other sessions already hold.
DecodeRuntime* spec_resolve_probe(
    const Gemma4Model& m, DecodeRuntime* rt, uint64_t n_ctx, uint64_t pos,
    const planner::KvCacheSession* session) {
  // A recipe with recurrent state has no load-time probe: the probe measures
  // by decoding on the live session, which a recurrent state cannot repeat.
  // Its undecided mode resolves per model to auto instead (spec_mode_for): the
  // loop's shadow gate prices each length from measured verifies and keeps
  // k = 0 whenever a verify does not beat the plain step. Resolving per model
  // rather than into g_spec_mode keeps a dense model in the same process free
  // to probe.
  if (model_has_recurrent_state(m)) return rt;
  if (!rt || env_spec_mode() != SpecMode::Undecided ||
      g_spec_mode != SpecMode::Undecided)
    return rt;
  double ratio = 0.0;
  bool measured = false;
  uint64_t verify_cache_id = 0;
  // P0: the probe's ratio is as much a property of the verify kernel as c(k)
  // is, so its key carries the same kernel/dispatch fingerprint. A rebuild or a
  // dispatch switch no longer reuses a ratio measured before it.
  const std::string ratio_key = std::string("decode/") + spec_kernel_fingerprint();
  if (const auto cached =
          mlir_tune::lookup_ratio("spec_verify_ratio", ratio_key)) {
    ratio = *cached;
  } else {
    double plain_ms = 0.0, verify_ms = 0.0;
    if (spec_probe_injected(plain_ms, verify_ms)) {
      ratio = verify_ms / plain_ms;
    } else {
      if (!spec_probe_measure(m, rt, n_ctx, pos, session, verify_cache_id,
                              plain_ms, verify_ms))
        return rt;  // no captured step (or no room): stay greedy, retry later
      ratio = ::sonicboom::tune::jitter_measured_ms(verify_ms) /
              ::sonicboom::tune::jitter_measured_ms(plain_ms);
      measured = true;
    }
    (void)mlir_tune::store_ratio("spec_verify_ratio", ratio_key, ratio);
  }
  const SpecMode mode = ratio < kSpecProbeAutoRatio ? SpecMode::Auto
                                                    : SpecMode::Off;
  g_spec_mode = mode;
  char line[80];
  std::snprintf(line, sizeof(line), "spec probe: ratio=%.2f → %s\n", ratio,
                mode == SpecMode::Auto ? "auto" : "off");
  std::cerr << line;
  if (measured) {
    // The probe's verify set is only a measurement; drop it so a decision for
    // off does not keep a second set of device buffers alive.
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    g_verify_runtimes.erase(std::make_tuple(&m, n_ctx, verify_cache_id,
                                            session_style_id(session)));
  }
  // No runtime is rebuilt here. Runtimes built while the mode was undecided
  // already carry the speculative program (build_decode_runtime), and the
  // dispatch gate decides whether it runs speculatively, so resolving auto
  // applies to every session — including one already bound to another cache —
  // without rebuilding anything it owns.
  return rt;
}


std::map<std::tuple<const Gemma4Model*, uint64_t, uint64_t, int>,
                std::unique_ptr<RecklessVerifyRuntime>>
    g_reckless_verify_runtimes;


static RecklessVerifyRuntime* get_reckless_verify_runtime(
    const Gemma4Model& m, uint64_t n_ctx, int rows,
    const planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (!session.caches || session.cache_id == 0) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id, rows);
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_reckless_verify_runtimes.find(key);
    if (it != g_reckless_verify_runtimes.end()) return it->second.get();
  }
  auto rt = build_reckless_verify_runtime(m, n_ctx, rows, session);
  if (!rt) return nullptr;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_reckless_verify_runtimes.find(key);
  if (it != g_reckless_verify_runtimes.end()) return it->second.get();
  RecklessVerifyRuntime* raw = rt.get();
  g_reckless_verify_runtimes.emplace(key, std::move(rt));
  return raw;
}


static bool verify_step_reckless(const Gemma4Model& m,
                                 std::span<const uint64_t> tokens,
                                 uint64_t start_pos,
                                 planner::KvCacheSession& session,
                                 std::span<int64_t> out) {
  const int rows = int(tokens.size());
  // A batch segment must be a wrap-free run inside the sliding-window ring
  // (generation's prefill splits there). A verify that would straddle a ring
  // boundary runs the plain decode steps instead: same rows, same positions,
  // the strict path's arithmetic. A steered session likewise stays on the
  // strict path: the reckless prefill graph carries no Steer node (and its
  // runtime registry is not keyed by the steering digest), while the decode
  // graph the strict steps run is.
  const uint64_t chunk = m.config.sliding_window > 0
                             ? m.config.sliding_window
                             : kDefaultPrefillChunk;
  if (session.style_layer >= 0 && !session.style_vector.empty())
    return decode_steps_spine_cuda(m, tokens, start_pos, session, out);
  if (m.config.sliding_window > 0 &&
      (start_pos % chunk) + uint64_t(rows) > chunk)
    return decode_steps_spine_cuda(m, tokens, start_pos, session, out);

  RecklessVerifyRuntime* rt =
      get_reckless_verify_runtime(m, session.n_ctx, rows, session);
  if (!rt) return false;
  if (!rt->cuda->set_prefill_tokens(tokens) ||
      !rt->cuda->set_pos(start_pos))
    return false;
  const std::vector<sx::Bytes> in{encode_tokens(tokens),
                                  encode_i64(start_pos)};
  auto res = rt->exec->execute(rt->plan, rt->snap, in);
  if (!res || res->outputs.empty()) return false;
  const uint64_t d = m.config.embedding_length;
  const sx::Bytes& hidden_b = res->outputs[0];
  if (hidden_b.size() < uint64_t(d) * uint64_t(rows) * sizeof(float))
    return false;
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true))
    std::cerr << "[spec] reckless mode: output may differ between speculative "
                 "and plain decoding\n";
  const float* hf = reinterpret_cast<const float*>(hidden_b.data());
  const quant::QuantizedTensor& lm =
      m.weights.output.numel() == 0 ? m.weights.token_embd : m.weights.output;
  std::vector<float> h(d);
  std::vector<float> logits(m.config.vocab_size);
  for (int i = 0; i < rows; ++i) {
    const std::span<const float> row(hf + size_t(i) * d, d);
    // lm_head without its final softcap: the softcap is monotone, so the
    // argmax is unchanged, and its [vocab] tanh pass would dominate a row.
#ifdef SONICBOOM_USE_CUDA
    if (!nn::cuda::rms_norm(row, m.weights.output_norm,
                            m.config.rms_epsilon, h) ||
        !quant::matvec(lm, h, logits, quant::MatmulBackend::Cuda))
      return false;
#else
    if (!lm_head(m, row, logits, quant::MatmulBackend::CpuQ8K)) return false;
#endif
    out[size_t(i)] = int64_t(nn::argmax(logits));
  }
  return true;
}


// One verify width, run against an already-resolved runtime: replay the
// capture when it is still bound to this session's resources, otherwise run
// the same graph through the uncaptured executor, then read the per-row argmax
// back. `tag` prefixes the diagnostic, so a failure names the caller's path.
static bool run_verify_step(const Gemma4Model& m,
                            planner::KvCacheSession& session,
                            std::span<const uint64_t> tokens,
                            uint64_t start_pos, VerifyRuntime* rt,
                            std::span<int64_t> out, const char* tag,
                            bool tentative_states = false) {
  auto fail = [tag](const char* why) {
    std::cerr << tag << why << "\n";
    return false;
  };
  const int rows = int(tokens.size());
  const int capacity = rt->rows_capacity;
  if (capacity < rows) return fail("runtime is narrower than the feed");
  // Pad the feed up to the bucket the graph was built for: the extra rows
  // repeat the last draft token. Their logits are read back and discarded,
  // and their KV entries lie past the accepted length, where the next steps
  // overwrite them in order (the same rollback rejected drafts take).
  std::vector<uint64_t> padded;
  std::span<const uint64_t> staged = tokens;
  if (capacity > rows) {
    padded.assign(tokens.begin(), tokens.end());
    padded.resize(size_t(capacity), tokens.empty() ? 0 : tokens.back());
    staged = padded;
  }
  // A cache rebind (KV growth) dropped this width's recording: take it again
  // now, from the runtime's warmed buffers, so the width replays as it did
  // before the growth. The warm run is not repeated — its pooled buffers and
  // uploaded weights are still the runtime's. A tentative verify never
  // records: a recording bakes the commit form of a GdnScan.
  if (!tentative_states && rt->recapture && rt->warmed && !rt->capture_failed) {
    std::vector<uint64_t> warm(size_t(capacity), 0);
    std::vector<sx::Bytes> in{encode_i64(0), encode_i64(0)};
    rt->add_steer(in);
    auto run = [&]() {
      return bool(rt->exec->execute(rt->plan, rt->snap, in));
    };
    rt->cuda->synchronize();
    if (!rt->cuda->set_prefill_tokens(warm) ||
        !rt->cuda->set_verify_pos(0, capacity) ||
        !(rt->prog = rt->cuda->record_step(run)))
      rt->capture_failed = true;
    rt->recapture = false;
  }
  // Replay only while the capture's recorded resources are still this
  // session's; otherwise run the same graph through the uncaptured executor.
  // A tentative-state verify never replays: a capture records the commit form
  // of a GdnScan, and the flag cannot change what a recorded graph does.
  const bool replay_ok =
      !tentative_states && rt->prog &&
      rt->cuda->capture_resources_ok(session.cache_id);
  if (rt->prog && !replay_ok)
    log_capture_refusal("verify", m, session.n_ctx, session.cache_id);
  if (replay_ok) {
    // Stage the row token ids and the base position on the captured graph's
    // stream, then one replay: the whole verify step is one graph launch.
    if (!rt->cuda->stage_prefill_tokens(*rt->prog, staged) ||
        !rt->cuda->stage_verify_pos(*rt->prog, start_pos, capacity))
      return fail("staging failed");
    // The replay is async on the graph stream; the token readback must see the
    // completed step (the readback copy orders against the graph's stream).
    // The timing events bracket only the replay, so the curve prices device
    // work, not the staging or the host round-trip.
    (void)rt->prog->timing_begin();
    const bool replayed = rt->prog->replay();
    (void)rt->prog->timing_end();
    if (!replayed || !rt->prog->sync())
      return fail("graph replay failed");
  } else {
    // A tentative verify scans the session's recurrent state set. The set
    // belongs to the decode runtime the session's prefill/decode steps
    // advanced; a session caller never had it published into
    // KvCacheSession::states, so take it from the decode runtime (already
    // built by the steps that led here). A verify backend built without it
    // would scan a fresh zeroed state at position 0. Captures are never
    // replayed for a tentative verify, so adopting cannot disturb a recorded
    // graph.
    if (tentative_states) {
      kv_session_publish_states(m, session);
      const bool states_diff = session.states &&
          rt->cuda->states().get() != session.states.get();
      const bool hidden_diff = session.mtp_hidden &&
          rt->cuda->mtp_hidden().get() != session.mtp_hidden.get();
      if (states_diff || hidden_diff) rt->cuda->share_caches(session);
    }
    if (!rt->cuda->set_prefill_tokens(staged) ||
        !rt->cuda->set_verify_pos(start_pos, capacity))
      return fail("staging failed");
    std::vector<sx::Bytes> in{encode_i64(0), encode_i64(start_pos)};
    rt->add_steer(in);
    rt->cuda->set_recurrent_tentative(tentative_states);
    auto res = rt->exec->execute(rt->plan, rt->snap, in);
    rt->cuda->set_recurrent_tentative(false);
    if (!res) {
      std::cerr << tag << "execute failed: " << res.error().message << "\n";
      // A failed allocation has latched an out-of-memory error; the caller
      // handles the failure, so do not leave it for the next launch to abort
      // on (a real device fault stays latched).
      clear_cuda_oom();
      return false;
    }
  }
  float host[planner::kMaxVerifyRows];
  if (!rt->cuda->read_verify_tokens(host, capacity))
    return fail("token readback failed");
  for (int i = 0; i < rows; ++i) out[i] = int64_t(host[i]);
  return true;
}


bool verify_step_spine_cuda(const Gemma4Model& m,
                            std::span<const uint64_t> tokens,
                            uint64_t start_pos,
                            planner::KvCacheSession& session,
                            std::span<int64_t> out) {
  auto fail = [](const char* why) {
    std::cerr << "[spec] verify: " << why << "\n";
    return false;
  };
  const int rows = int(tokens.size());
  if (rows <= 0 || rows > planner::kMaxVerifyRows || out.size() < tokens.size())
    return fail("bad row count");
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  if (session.n_ctx == 0 || !session.caches) return fail("session has no cache");
  if (start_pos + uint64_t(rows) > kv_position_limit(session))
    return fail("positions exceed the session cache");
  if (spec_reckless_unsupported())
    return fail("reckless mode is unsupported under the strict numerics "
                "profile");
  // Reckless verifies through the prefill path instead of the decode-dealt
  // verify set; the per-row argmax is the prefill graph's hidden state
  // projected through the lm-head.
  if (spec_mode() == SpecMode::Reckless) {
    // The reckless path's GdnScan commits every row of the batch. A recurrent
    // model needs the tentative form and a rollback after the draft decision,
    // which only the decode-dealt verify set provides.
    if (model_has_recurrent_state(m))
      return fail("reckless verify needs the tentative state path, which the "
                  "prefill graph does not carry");
    if (!verify_step_reckless(m, tokens, start_pos, session, out))
      return fail("reckless prefill verify failed");
    return true;
  }
  VerifyRuntime* rt = get_verify_runtime(m, session.n_ctx, rows, session);
  if (!rt) return fail("verify runtime build failed");
  // The whole bucket's rows are written, padding included, so the cache must
  // hold the bucket, not just the feed.
  if (start_pos + uint64_t(rt->rows_capacity) > kv_position_limit(session))
    return fail("the verify bucket exceeds the session cache");
  // A recurrent model's verify scans each GdnScan node tentatively: the
  // committed state stands until the caller resolves the batch with
  // verify_resolve_states (or discards it).
  return run_verify_step(m, session, tokens, start_pos, rt, out,
                         "[spec] verify: ", model_has_recurrent_state(m));
}


bool verify_resolve_states(const Gemma4Model& m,
                           planner::KvCacheSession& session, uint64_t keep) {
  if (!model_has_recurrent_state(m) || !session.states) return true;
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  auto* set = static_cast<planner::StateSetDev*>(session.states.get());
  for (size_t i = 0; i < set->size(); ++i) {
    if (set->pending(i) == 0) continue;
    if (keep == 0) {
      set->discard(i);
      continue;
    }
    auto r = set->accept(i, keep);
    if (!r) {
      std::cerr << "[spec] state commit: " << r.error() << "\n";
      return false;
    }
  }
  return true;
}


MtpRuntime* get_mtp_runtime(const Gemma4Model& m, uint64_t n_ctx,
                                   planner::KvCacheSession& session) {
  if (!ensure_device_ready(m)) return nullptr;
  if (!mtp_enabled(m) || !mtp_cfg_ok(m)) return nullptr;
  if (!session.caches || session.cache_id == 0 || session.n_ctx == 0)
    return nullptr;
  if (!kv_session_publish_states(m, session)) return nullptr;
  if (!session.states || !session.mtp_hidden) return nullptr;
  const auto key = std::make_tuple(&m, n_ctx, session.cache_id, uint64_t(0));
  {
    std::lock_guard<std::mutex> lk(g_registry_mutex);
    auto it = g_mtp_runtimes.find(key);
    if (it != g_mtp_runtimes.end()) return it->second.get();
  }
  auto rt = std::make_unique<MtpRuntime>();
  {
    planner::Graph draft = lower_mtp_draft_graph(m);
    rt->draft = build_mtp_step_runtime(m, n_ctx, session, std::move(draft));
    if (!rt->draft) {
      std::cerr << "[mtp] draft runtime build failed\n";
      return nullptr;
    }
  }
  {
    // The one-token trunk capture: the full decode graph with hidden capture,
    // run once when the session has no pending hidden row yet.
    DecodeGraphSpec spec = device_decode_spec(DecodeConsumer::Argmax, 1);
    spec.capture_hidden = true;
    planner::Graph g = build_decode_graph(m, spec);
    rt->capture1 = build_mtp_step_runtime(m, n_ctx, session, std::move(g));
    if (!rt->capture1) {
      std::cerr << "[mtp] capture runtime build failed\n";
      return nullptr;
    }
  }
  if (tune_resolution_failed("mtp runtime")) return nullptr;
  rt->cache = session.caches;
  rt->cache_id = session.cache_id;
  std::lock_guard<std::mutex> lk(g_registry_mutex);
  auto it = g_mtp_runtimes.find(key);
  if (it != g_mtp_runtimes.end()) return it->second.get();
  MtpRuntime* raw = rt.get();
  g_mtp_runtimes.emplace(key, std::move(rt));
  return raw;
}


static MtpStepRuntime* get_mtp_batch_runtime(MtpRuntime& mtp,
                                             const Gemma4Model& m,
                                             uint64_t n_ctx,
                                             planner::KvCacheSession& session,
                                             uint64_t rows) {
  if (rows == 0) return nullptr;
  const PlannerEnv env_now = planner_env();
  if (!mtp.batch_env_set || !(mtp.batch_env == env_now)) {
    mtp.batches.clear();
    mtp.batch_env = env_now;
    mtp.batch_env_set = true;
  }
  auto it = mtp.batches.find(rows);
  if (it != mtp.batches.end()) return it->second.get();
  planner::Graph g = lower_mtp_batch_graph(m, rows);
  auto rt = build_mtp_step_runtime(m, n_ctx, session, std::move(g));
  if (!rt || tune_resolution_failed("mtp batch runtime")) {
    std::cerr << "[mtp] batch runtime build failed (rows=" << rows << ")\n";
    return nullptr;
  }
  MtpStepRuntime* raw = rt.get();
  mtp.batches.emplace(rows, std::move(rt));
  return raw;
}


static VerifyRuntime* get_mtp_verify(MtpRuntime& mtp, const Gemma4Model& m,
                                     uint64_t n_ctx,
                                     planner::KvCacheSession& session,
                                     int rows) {
  if (rows < 2 || rows > planner::kMaxVerifyRows) return nullptr;
  const int bucket = verify_bucket_of(rows);
  if (bucket == 0) return nullptr;
  auto it = mtp.verifies.find(bucket);
  if (it != mtp.verifies.end()) return it->second.get();
  auto rt = build_verify_runtime(m, n_ctx, bucket, session,
                                 /*capture_hidden=*/true);
  if (!rt || tune_resolution_failed("mtp verify runtime")) {
    std::cerr << "[mtp] verify runtime build failed (rows=" << bucket << ")\n";
    mtp.verifies.emplace(bucket, nullptr);
    return nullptr;
  }
  VerifyRuntime* raw = rt.get();
  mtp.verifies.emplace(bucket, std::move(rt));
  return raw;
}


// One single-row tower step (capture1 or draft): seed the token and position
// slots, execute, and read the float result.
static bool mtp_exec1(MtpStepRuntime& rt, uint64_t token, uint64_t pos,
                      float* out, const char* tag) {
  if (!rt.cuda->seed_token(token) || !rt.cuda->set_pos(pos)) {
    std::cerr << tag << "staging failed\n";
    return false;
  }
  std::vector<sx::Bytes> in{encode_i64(token), encode_i64(pos)};
  auto res = rt.exec->execute(rt.plan, rt.snap, in);
  if (!res) {
    std::cerr << tag << "execute failed: " << res.error().message << "\n";
    clear_cuda_oom();
    return false;
  }
  if (res->outputs.empty() || res->outputs[0].size() < sizeof(float)) {
    std::cerr << tag << "no outputs\n";
    return false;
  }
  *out = *reinterpret_cast<const float*>(res->outputs[0].data());
  return true;
}


// Run the tower's hidden batch over `feed` at `start_pos`: advances the
// tower's KV/QSA and captures the tower's residual rows into hcap.
static bool mtp_run_batch(const Gemma4Model& m, planner::KvCacheSession& session,
                          MtpRuntime& mtp, uint64_t n_ctx,
                          std::span<const uint64_t> feed, uint64_t start_pos,
                          const char* tag) {
  const uint64_t rows = feed.size();
  if (rows == 0) return true;
  MtpStepRuntime* rt =
      get_mtp_batch_runtime(mtp, m, n_ctx, session, rows);
  if (!rt) {
    std::cerr << tag << "no runtime (rows=" << rows << ")\n";
    return false;
  }
  if (!rt->cuda->set_prefill_tokens(feed) || !rt->cuda->set_pos(start_pos)) {
    std::cerr << tag << "staging failed\n";
    return false;
  }
  std::vector<sx::Bytes> in{encode_tokens(feed), encode_i64(start_pos)};
  auto res = rt->exec->execute(rt->plan, rt->snap, in,
                               /*segment_extent=*/rows);
  if (!res) {
    std::cerr << tag << "execute failed: " << res.error().message << "\n";
    clear_cuda_oom();
    return false;
  }
  return true;
}


// Advance the tower through one prompt segment's captured trunk hidden rows.
// The hidden-buffer invariant of the tower: row r of the tower's KV pairs H_r
// (the trunk hidden at position r) with the embedding of token r+1, so a
// segment ending at `pos + nseg` with the trunk now standing there leaves the
// tower at `pos + nseg - 1` with the segment's last trunk hidden pending.
bool mtp_prompt_catchup(const Gemma4Model& m,
                               planner::KvCacheSession& session,
                               MtpRuntime& mtp, uint64_t n_ctx,
                               std::span<const uint64_t> prompt, uint64_t off,
                               uint64_t nseg, uint64_t pos) {
  if (!session.mtp_hidden) {
    std::cerr << "[mtp] catch-up: no hidden buffers\n";
    return false;
  }
  auto* hid = static_cast<planner::MtpHiddenDev*>(session.mtp_hidden.get());
  auto copy_err = [](const char* what,
                     const std::expected<void, std::string>& r) {
    if (r) return true;
    std::cerr << "[mtp] catch-up copy failed (" << what << "): " << r.error()
              << "\n";
    return false;
  };
  const bool first_segment = (pos == 0 && off == 0);
  if (first_segment) {
    // Positions 0..nseg-1 were captured into hcap rows 0..nseg-1 by the trunk
    // segment. The tower consumes pairs (H_r, t_{r+1}) for r = 0..nseg-2; row
    // nseg-1 stays pending for the next step.
    const uint64_t rows = nseg > 1 ? nseg - 1 : 0;
    if (rows > 0 &&
        !copy_err("hcap->hin", hid->copy_hcap_to_hin(0, 0, rows)))
      return false;
    if (!copy_err("hcap->pending",
                  hid->copy_hcap_to_pending(nseg - 1)))
      return false;
    if (rows > 0 &&
        !mtp_run_batch(m, session, mtp, n_ctx,
                       prompt.subspan(off + 1, rows), /*start_pos=*/0,
                       "[mtp] prompt batch: "))
      return false;
    return true;
  }
  // A later segment continues from the pending row (H_{pos-1}) and the rows
  // the trunk segment just captured into hcap[0..nseg-1].
  if (!copy_err("pending->hin", hid->copy_pending_to_hin())) return false;
  if (nseg > 1 && !copy_err("hcap->hin", hid->copy_hcap_to_hin(1, 0, nseg - 1)))
    return false;
  if (!copy_err("hcap->pending", hid->copy_hcap_to_pending(nseg - 1)))
    return false;
  if (!mtp_run_batch(m, session, mtp, n_ctx, prompt.subspan(off, nseg),
                     pos - 1, "[mtp] prompt batch: "))
    return false;
  return true;
}


// The MTP gate uses the same shadow-scored policy as the n-gram path, but its
// drafter is a real tower that costs device time on every look, so the closed
// gate samples it on a schedule instead of every plain step. The schedule is
// tunable per device/workload (default every eighth step).
static uint64_t mtp_shadow_every() {
  static const uint64_t v = [] {
    const char* e = std::getenv("SONICBOOM_MTP_SHADOW_EVERY");
    if (!e || !*e) return uint64_t(kShadowSparseEvery);
    const long n = std::strtol(e, nullptr, 10);
    if (n >= 1 && n <= 1024) return uint64_t(n);
    return uint64_t(kShadowSparseEvery);
  }();
  return v;
}


// MTP's own cost record, keyed like the n-gram curve plus "|mtp". The live
// gate prices c(k) from the same tune cache and refines it from this process's
// timings; a device with no MTP record yet starts from the base spec curve (or
// a generic monotone prior) and learns c(k) from real iterations.
static void mtp_policy_init(const Gemma4Model& m, uint64_t n_ctx,
                            SpecLengthPolicy& p) {
  p.loss.window = spec_stoploss_window();
  p.key = spec_cost_identity(m, n_ctx, true);
  p.warm_next = -1;
  bool have = false;
  if (tune::enabled()) {
    const std::map<std::string, int> cached =
        tune::lookup("spec-length", p.key, tune::build_fingerprint_key());
    std::array<double, SpecLengthPolicy::kMax + 1> read{};
    size_t measured = 0;
    for (int k = 0; k <= SpecLengthPolicy::kMax; ++k) {
      const auto it = cached.find("c" + std::to_string(k));
      if (it != cached.end() && it->second > 0) {
        read[size_t(k)] = double(it->second);
        ++measured;
      }
    }
    const auto curve = spec_interpolate_costs(read);
    if (measured >= 2 && read[0] > 0.0 &&
        spec_cost_record_valid(curve)) {
      p.cost_us = curve;
      p.mtp_curve_whole = true;
      have = true;
    }
    if (!have) {
      SpecLengthPolicy base;
      spec_policy_init(m, n_ctx, base);
      if (base.cost_us[0] > 0.0 &&
          spec_cost_record_valid(base.cost_us)) {
        p.cost_us = base.cost_us;
        have = true;
      }
    }
  }
  if (!have) {
    // Generic prior: one plain step plus a monotone draft/catch-up cost per
    // additional row. It is replaced by measured iterations as they arrive.
    p.mtp_prior_generic = true;
    for (int k = 0; k <= SpecLengthPolicy::kMax; ++k)
      p.cost_us[size_t(k)] = 1000.0 * (1.0 + 0.5 * double(k));
  }
  if (tune::enabled())
    spec_apply_refined_costs(m, n_ctx, p.cost_us, true);
  spec_costs_isotonic(std::span<double>(p.cost_us.data(), p.cost_us.size()));
  p.warm_next = -1;
}


// MTP's live price curve. c(0) is the measured whole plain MTP iteration in
// this depth band (falling back to the curve prior); c(k) is the measured
// whole verify iteration when this band has one, else the fitted line through
// the sampled lengths, else the prior curve plus the measured draft work.
// Every price is whole-iteration wall, the same basis as the realized gain.
static void mtp_policy_prices(const Gemma4Model& m, const SpecLengthPolicy& p,
                              uint64_t pos, int64_t max_k,
                              std::array<double, size_t(SpecLengthPolicy::kMax) + 1>* cost,
                              double* plain_out) {
  const size_t band = spec_band_of(pos);
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> prior{};
  if (p.mtp_curve_whole) {
    // A stored MTP curve was measured whole-iteration on this path, so its
    // expert movement is already in the sample; only the measured plain step
    // rescales it to the current session (adding movement again would price
    // the union twice).
    for (int64_t k = 0; k <= max_k && k <= SpecLengthPolicy::kMax; ++k)
      prior[size_t(k)] = p.cost_us[size_t(k)];
  } else {
    spec_policy_prices(m, p, band, max_k, &prior);
  }
  double plain = 0.0;
  if (band < p.t_plain_us.size() && p.t_plain_us[band] > 0.0)
    plain = p.t_plain_us[band];
  if (!(plain > 0.0) && p.w_plain_us > 0.0) plain = p.w_plain_us;
  if (!(plain > 0.0) && prior[0] > 0.0) plain = prior[0];
  if (!(plain > 0.0)) plain = 1000.0;
  (*cost)[0] = plain;
  if (plain_out) *plain_out = plain;
  const double base0 = prior[0] > 0.0 ? prior[0] : plain;
  const double tower_extra = std::max(0.0, plain - base0);
  const double draft1 =
      p.draft_us[1] > 0.0 ? p.draft_us[1] : plain * 0.35;
  double fa = 0.0, fb = 0.0;
  const bool fit = spec_measured_fit(p, band, &fa, &fb);
  const double used = double(std::max<uint32_t>(1, m.config.n_expert_used));
  const double blocks = double(std::max<uint32_t>(1, p.moe_blocks));
  auto move_us = [&](int64_t k) -> double {
    if (!(p.expert_bytes > 0.0) || !(p.bw_live > 0.0)) return 0.0;
    const double u = spec_distinct_rows(p, uint64_t(k) + 1, used);
    return 1e6 * u * p.expert_bytes * (1.0 - p.hit_rate) * blocks / p.bw_live;
  };
  const double move0 = p.mtp_prior_generic ? move_us(0) : 0.0;
  for (int64_t k = 1; k <= max_k && k <= SpecLengthPolicy::kMax; ++k) {
    double c = 0.0;
    if (p.t_verify_us[size_t(k)][band] > 0.0) {
      c = p.t_verify_us[size_t(k)][band];
    } else if (fit) {
      const double t = fa + fb * double(k);
      if (t > 0.0) c = t;
    }
    if (!(c > 0.0) && p.mtp_prior_generic) {
      // The measured plain step is in absolute microseconds and already
      // carries one row's expert movement. Scale only its non-movement part
      // by the dimensionless row prior, then add the union movement of the
      // k additional rows priced at the current residency.
      const double fixed = std::max(0.0, plain - move0);
      c = plain + 0.5 * double(k) * fixed +
          std::max(0.0, move_us(k) - move0);
    } else if (!(c > 0.0)) {
      const double anchor =
          prior[size_t(k)] > 0.0
              ? prior[size_t(k)]
              : (prior[1] > 0.0 ? prior[1] * double(k)
                                : plain * 0.5 * double(k));
      if (p.mtp_curve_whole) {
        c = anchor * (base0 > 0.0 ? plain / base0 : 1.0);
      } else {
        const double dk =
            p.draft_us[size_t(k)] > 0.0
                ? p.draft_us[size_t(k)]
                : draft1 * double(k);
        c = anchor + dk + tower_extra * double(k);
      }
    }
    if (!(c > 0.0)) c = plain * (1.0 + 0.5 * double(k));
    (*cost)[size_t(k)] = c;
  }
  // An adaptive curve must stay monotone before spec_gate_choose prices it.
  std::array<double, size_t(SpecLengthPolicy::kMax) + 1> trimmed{};
  const int64_t nk = std::min<int64_t>(max_k, SpecLengthPolicy::kMax);
  for (int64_t k = 0; k <= nk; ++k) trimmed[size_t(k)] = (*cost)[size_t(k)];
  spec_costs_isotonic(
      std::span<double>(trimmed.data(), trimmed.size()));
  for (int64_t k = 0; k <= nk; ++k) (*cost)[size_t(k)] = trimmed[size_t(k)];
}


// Greedy MTP decode loop. `token` is the next input at position `pos`, and
// `step` tokens have already been emitted; the loop emits into `tokens` until
// full. Returns the number of tokens emitted.
uint64_t run_mtp_greedy_steps(const Gemma4Model& m,
                                     planner::KvCacheSession& session,
                                     MtpRuntime& mtp, uint64_t n_ctx,
                                     uint64_t token, uint64_t pos,
                                     std::span<int64_t> tokens, uint64_t step,
                                     const EmitHook* on_emit,
                                     std::chrono::steady_clock::time_point*
                                         t_first) {
  if (!session.states || !session.mtp_hidden) return step;
  auto* set = static_cast<planner::StateSetDev*>(session.states.get());
  auto* hid = static_cast<planner::MtpHiddenDev*>(session.mtp_hidden.get());
  const uint32_t mtp_layer = uint32_t(recipe_for(m).blocks.size());
  const uint32_t k_max = mtp_draft_count();
  const uint64_t limit = kv_position_limit(session);
  uint64_t steps = 0, emitted = 0, drafts_n = 0, accepted_n = 0;
  using Clock = std::chrono::steady_clock;
  auto fail = [](const char* what, const std::string& err) {
    std::cerr << "[mtp] " << what << ": " << err << "\n";
    return false;
  };
  // The MTP loop shares the shadow-scored gate policy with the n-gram path.
  // The gate starts closed; a sparse draft proposal is scored against the
  // plain emissions and opens the gate only when its expected emitted tokens
  // per relative cost clear the margin. Once open, every step is priced and
  // verified at the chosen length; the stop loss closes the gate on realized
  // losses. All timing/pricing is live wall time in the current depth band,
  // with the tuned curve reused from the autotune cache.
  SpecLengthPolicy policy;
  mtp_policy_init(m, n_ctx, policy);
  spec_policy_refresh_live(m, policy);
  spec_evidence_load(session, policy);
  if (spec_force_closed()) policy.gate_open = false;
  bool fatal_qsa = false;

  auto max_k_fits = [&]() -> uint32_t {
    uint32_t kk = k_max;
    while (kk > 0) {
      const int bucket = verify_bucket_of(int(kk) + 1);
      if (bucket == 0 || pos + uint64_t(bucket) > limit) {
        --kk;
        continue;
      }
      if (mtp.verifies.count(bucket) && !mtp.verifies[bucket]) {
        --kk;
        continue;
      }
      break;
    }
    return kk;
  };
  auto find_verify = [&](uint32_t want, uint32_t* out_k,
                         double* build_us) -> VerifyRuntime* {
    uint32_t kk = want;
    while (kk > 0) {
      const int bucket = verify_bucket_of(int(kk) + 1);
      if (bucket == 0 || pos + uint64_t(bucket) > limit ||
          (mtp.verifies.count(bucket) && !mtp.verifies[bucket])) {
        --kk;
        continue;
      }
      const bool existed = mtp.verifies.count(bucket) > 0;
      const auto bt0 = Clock::now();
      VerifyRuntime* r = get_mtp_verify(mtp, m, n_ctx, session, int(kk) + 1);
      if (r) {
        *out_k = kk;
        if (!existed && build_us)
          *build_us = std::chrono::duration<double, std::micro>(
                          Clock::now() - bt0)
                          .count();
        return r;
      }
      --kk;
    }
    *out_k = 0;
    return nullptr;
  };
  // Draft one proposal through the MTP tower. QSA state is marked before the
  // draft and always rewound: the draft mutates the tower's recurrent state
  // and writes KV rows ahead of the trunk position, which later plain/prompt
  // batches overwrite in order. The hidden rows it captures are likewise
  // overwritten by the next copy_pending_to_hin.
  auto draft_proposal = [&](uint32_t want, std::vector<int64_t>* out,
                            double* us_out) -> bool {
    if (want == 0 || !mtp.draft) return false;
    planner::QsaStateDev& qs =
        set->qsa(std::get<SelfAttention>(recipe_for(m).mtp->block.mixer)
                     .indexer->state);
    auto mr = qs.mark(mtp_layer);
    if (!mr) {
      fail("mark failed", mr.error());
      fatal_qsa = true;
      return false;
    }
    bool marked = true;
    auto rw = [&]() -> bool {
      if (!marked) return true;
      marked = false;
      auto r = qs.rewind(mtp_layer, 0);
      if (!r) {
        fail("rewind failed", r.error());
        fatal_qsa = true;
        return false;
      }
      return true;
    };
    auto cr = hid->copy_pending_to_hin();
    if (!cr) {
      fail("pending->hin failed", cr.error());
      rw();
      return false;
    }
    const auto t0 = Clock::now();
    uint64_t cur = token;
    out->clear();
    out->reserve(want);
    bool ok = true;
    for (uint32_t j = 0; j < want; ++j) {
      float d_f = -1.0f;
      if (!mtp_exec1(*mtp.draft, cur, pos - 1 + j, &d_f,
                     "[mtp] draft: ")) {
        ok = false;
        break;
      }
      if (d_f < 0.0f) {
        ok = false;
        break;
      }
      const int64_t d = int64_t(d_f);
      out->push_back(d);
      cur = uint64_t(d);
    }
    if (us_out)
      *us_out = std::chrono::duration<double, std::micro>(
                    Clock::now() - t0)
                    .count();
    if (!rw()) return false;
    if (!ok || out->size() != want) {
      clear_cuda_oom();
      out->clear();
      return false;
    }
    return true;
  };

  while (step < tokens.size()) {
    ++g_spec_counters.iterations;
    // Boot (no prompt): one trunk capture at position 0 produces the first
    // token and the first trunk hidden row, which becomes the pending row.
    if (pos == 0 && step == 0) {
      if (!mtp.capture1) break;
      float next_f = -1.0f;
      if (!mtp_exec1(*mtp.capture1, token, 0, &next_f, "[mtp] capture: "))
        break;
      if (next_f < 0.0f) break;
      const int64_t next = int64_t(next_f);
      auto cr = hid->copy_hcap_to_pending(0);
      if (!cr) {
        fail("boot pending copy failed", cr.error());
        break;
      }
      const size_t took = emit_take(on_emit, &next, 1);
      if (took == 0) break;
      if (t_first && step == 0) *t_first = Clock::now();
      tokens[step] = next;
      token = uint64_t(next);
      pos = 1;
      step += 1;
      emitted += 1;
      ++steps;
      ++g_spec_counters.plain_steps;
      ++g_spec_counters.k_hist[0];
      ++g_spec_counters.emitted_tokens;
      continue;
    }
    if (!mtp_session_ready(m, session, pos, pos - 1)) {
      std::cerr << "[mtp] tower state out of step (pos=" << pos
                << "); stopping\n";
      break;
    }
    const uint64_t L = pos;
    const size_t band = spec_band_of(L);
    const auto iter_start = Clock::now();
    uint32_t k = 0;
    VerifyRuntime* vrt = nullptr;
    std::vector<int64_t> drafts;
    bool closed_iter = false;
    double iter_build_us = 0.0;

    if (!policy.gate_open && policy.loss.closed()) {
      // Stop-loss cooldown: a plain stretch, no shadow drafting until the
      // budget is consumed.
      closed_iter = true;
      policy.loss.consume();
      ++g_spec_counters.shadow_steps;
      ++g_spec_counters.policy_steps;
      ++policy.shadow_steps;
      ++policy.shadow_decisions;
    } else if (!policy.gate_open) {
      ++g_spec_counters.shadow_steps;
      ++g_spec_counters.policy_steps;
      ++policy.shadow_steps;
      ++policy.shadow_decisions;
      closed_iter = true;
      const bool forced = spec_force_closed();
      const uint32_t mk = max_k_fits();
      const uint64_t every = mtp_shadow_every();
      const bool due = !forced && mk > 0 && !policy.sh_pending &&
                       (policy.shadow_steps % every == 0);
      if (due) {
        ++policy.shadow_looks;
        std::vector<int64_t> sd;
        double dus = 0.0;
        const bool ok = draft_proposal(mk, &sd, &dus);
        if (fatal_qsa) break;
        if (ok && !sd.empty()) {
          ++policy.shadow_hits;
          const size_t got = sd.size();
          policy.draft_us[got] =
              policy.draft_us[got] > 0.0
                  ? spec_ewma(policy.draft_us[got], dus, 0.25)
                  : dus;
          policy.shadow_draft_us += dus;
          policy.shadow_draft_us_total += dus;
          policy.sh_pending = true;
          policy.sh_base = L;
          policy.sh_bucket = spec_bucket_of(got);
          policy.sh_len = uint32_t(got);
          policy.sh_pos = 0;
          for (size_t i = 0; i < got; ++i)
            policy.sh_drafts[i] = uint64_t(sd[i]);
          spec_policy_refresh_live(m, policy);
          std::array<double, size_t(SpecLengthPolicy::kMax) + 1> prices{};
          std::array<double, size_t(SpecLengthPolicy::kMax) + 1> e_b{};
          double plain_us = 0.0;
          mtp_policy_prices(m, policy, L, int64_t(got), &prices, &plain_us);
          policy.live_cost = prices;
          const size_t b = policy.sh_bucket;
          for (int64_t kk = 0; kk <= int64_t(got); ++kk)
            e_b[size_t(kk)] = spec_bucket_expected(policy, kk, b);
          int64_t chosen = spec_gate_choose(
              std::span<const double>(prices.data(), got + 1),
              std::span<const double>(e_b.data(), got + 1), prices[0],
              int64_t(got), -1, spec_gate_margin());
          if (chosen > 0 && policy.obs_count < kSpecBucketMin)
            chosen = std::min<int64_t>(chosen, kSpecFirstDepth);
          if (spec_diag_enabled())
            std::fprintf(stderr,
                         "[mtp-shadow] L=%llu got=%zu p0=%.0f pk=%.0f "
                         "E=%.2f chosen=%lld steps=%llu\n",
                         (unsigned long long)L, got, prices[0],
                         prices[got], e_b[got], (long long)chosen,
                         (unsigned long long)policy.shadow_steps);
          if (chosen > 0) {
            uint32_t actual = 0;
            VerifyRuntime* rv = find_verify(
                uint32_t(std::min<int64_t>(chosen, int64_t(got))), &actual,
                &iter_build_us);
            if (rv && actual > 0) {
              drafts.assign(sd.begin(), sd.begin() + actual);
              k = actual;
              vrt = rv;
              const uint64_t closed_for = policy.shadow_steps;
              policy.sh_pending = false;
              policy.gate_open = true;
              policy.shadow_steps = 0;
              policy.shadow_sparse = false;
              policy.shadow_near_max = 0.0;
              policy.shadow_draft_us = 0.0;
              policy.shadow_emitted = 0;
              policy.loss.clear_window();
              policy.current_k = int64_t(k);
              ++g_spec_counters.gate_opens;
              if (spec_diag_enabled())
                std::fprintf(stderr,
                             "[mtp-gate] open k=%u got=%zu c0=%.0f c=%.0f "
                             "E=%.2f closed_steps=%llu\n",
                             k, got, prices[0], prices[k], e_b[k],
                             (unsigned long long)closed_for);
            }
          }
        } else {
          ++g_spec_counters.proposal_misses;
        }
      }
    } else {
      // Open gate: price every allowed length and choose the profitable
      // depth; when no length clears the margin, close the gate so closed
      // steps sample again rather than paying a plain no-op lock forever.
      ++g_spec_counters.gate_open_steps;
      ++g_spec_counters.policy_steps;
      const uint32_t mk = max_k_fits();
      int64_t chosen = 0;
      std::array<double, size_t(SpecLengthPolicy::kMax) + 1> prices{};
      double plain_us = 0.0;
      if (mk > 0) {
        spec_policy_refresh_live(m, policy);
        std::array<double, size_t(SpecLengthPolicy::kMax) + 1> e{};
        mtp_policy_prices(m, policy, L, int64_t(mk), &prices, &plain_us);
        policy.live_cost = prices;
        for (int64_t kk = 0; kk <= int64_t(mk); ++kk)
          e[size_t(kk)] = spec_policy_expected(policy, kk);
        chosen = spec_gate_choose(
            std::span<const double>(prices.data(), size_t(mk) + 1),
            std::span<const double>(e.data(), size_t(mk) + 1), prices[0],
            int64_t(mk), policy.current_k, spec_gate_margin());
        if (chosen > 0 && policy.obs_count < kSpecBucketMin)
          chosen = std::min<int64_t>(chosen, kSpecFirstDepth);
        if (chosen > 0) {
          uint32_t actual = 0;
          VerifyRuntime* rv =
              find_verify(uint32_t(chosen), &actual, &iter_build_us);
          if (rv && actual > 0) {
            k = actual;
            vrt = rv;
            std::vector<int64_t> fd;
            double dus = 0.0;
            const bool ok = draft_proposal(k, &fd, &dus);
            if (fatal_qsa) break;
            if (ok && fd.size() == k) {
              drafts = std::move(fd);
              policy.draft_us[k] =
                  policy.draft_us[k] > 0.0
                      ? spec_ewma(policy.draft_us[k], dus, 0.25)
                      : dus;
            } else {
              k = 0;
              vrt = nullptr;
              drafts.clear();
              ++g_spec_counters.proposal_misses;
            }
          }
        }
        if (spec_diag_enabled())
          std::fprintf(stderr,
                       "[mtp-choice] L=%llu max_k=%llu chosen=%lld c0=%.0f "
                       "ck=%.0f E=%.2f\n",
                       (unsigned long long)L, (unsigned long long)mk,
                       (long long)chosen, prices[0],
                       chosen > 0 ? prices[size_t(chosen)] : 0.0,
                       chosen > 0 ? e[size_t(chosen)] : 1.0);
      }
      if (k == 0) {
        policy.gate_open = false;
        policy.shadow_steps = 0;
        policy.shadow_sparse = false;
        policy.shadow_near_max = 0.0;
        policy.shadow_draft_us = 0.0;
        policy.shadow_emitted = 0;
        policy.current_k = 0;
        ++g_spec_counters.gate_closes;
      }
    }

    if (k == 0) {
      // Single plain step: capture the trunk hidden row, advance the tower
      // through the one pending pair, emit the token.
      if (!mtp.capture1) break;
      float next_f = -1.0f;
      if (!mtp_exec1(*mtp.capture1, token, pos, &next_f, "[mtp] step: "))
        break;
      if (next_f < 0.0f) break;
      const int64_t next = int64_t(next_f);
      auto cr = hid->copy_pending_to_hin();
      if (!cr) {
        fail("pending->hin failed", cr.error());
        break;
      }
      cr = hid->copy_hcap_to_pending(0);
      if (!cr) {
        fail("hcap->pending failed", cr.error());
        break;
      }
      const uint64_t feed1 = token;
      if (!mtp_run_batch(m, session, mtp, n_ctx,
                         std::span<const uint64_t>(&feed1, 1), pos - 1,
                         "[mtp] step batch: "))
        break;
      if (emit_take(on_emit, &next, 1) == 0) break;
      if (t_first && step == 0) *t_first = Clock::now();
      const double wall_us =
          std::chrono::duration<double, std::micro>(Clock::now() - iter_start)
              .count();
      if (wall_us > 0.0) {
        policy.w_plain_us = spec_ewma(policy.w_plain_us, wall_us, 0.25);
        double& t = policy.t_plain_us[band];
        t = spec_ewma(t, wall_us, 0.25);
        spec_note_step_ms(m, session.n_ctx, 0, wall_us / 1000.0, true);
        spec_refine_cost(m, session.n_ctx, policy, 0, true);
      }
      if (policy.sh_pending) {
        const bool expected = L == policy.sh_base + policy.sh_pos;
        if (expected && policy.sh_pos < policy.sh_len &&
            policy.sh_drafts[policy.sh_pos] == uint64_t(next)) {
          const uint32_t target =
              std::min<uint32_t>(policy.sh_len, kShadowEvalCap);
          if (++policy.sh_pos >= target) {
            spec_shadow_observe(policy, policy.sh_bucket, policy.sh_pos,
                                policy.sh_pos);
            policy.sh_pending = false;
          }
        } else if (expected) {
          spec_shadow_observe(policy, policy.sh_bucket,
                              std::min<uint32_t>(policy.sh_len, kShadowEvalCap),
                              policy.sh_pos);
          policy.sh_pending = false;
        } else if (L > policy.sh_base + policy.sh_pos) {
          policy.sh_pending = false;
        }
      }
      if (closed_iter) {
        ++policy.shadow_emitted;
        ++policy.shadow_emitted_total;
      }
      tokens[step] = next;
      token = uint64_t(next);
      pos += 1;
      step += 1;
      emitted += 1;
      ++steps;
      ++g_spec_counters.plain_steps;
      ++g_spec_counters.k_hist[0];
      ++g_spec_counters.emitted_tokens;
      continue;
    }

    // Verify the feed [token, drafts...] through the trunk, tentatively.
    std::vector<uint64_t> feed(k + 1);
    feed[0] = token;
    for (uint32_t j = 0; j < k; ++j) feed[1 + j] = uint64_t(drafts[j]);
    std::vector<int64_t> out_v(k + 1, -1);
    if (!run_verify_step(m, session, feed, pos, vrt, out_v,
                         "[mtp] verify: ", /*tentative_states=*/true)) {
      (void)verify_resolve_states(m, session, 0);
      clear_cuda_oom();
      break;
    }
    uint32_t a = 0;
    while (a < k && out_v[a] == drafts[a]) ++a;
    if (a > 0) accepted_n += a;
    if (mtp_diag_enabled()) {
      std::fprintf(stderr, "[mtp] step pos=%llu step=%llu k=%u a=%u drafts=",
                   (unsigned long long)pos, (unsigned long long)step,
                   unsigned(k), unsigned(a));
      for (uint32_t j = 0; j < drafts.size(); ++j)
        std::fprintf(stderr, "%s%lld", j ? "," : "", (long long)drafts[j]);
      std::fprintf(stderr, " out=");
      for (uint32_t j = 0; j < out_v.size(); ++j)
        std::fprintf(stderr, "%s%lld", j ? "," : "", (long long)out_v[j]);
      std::fprintf(stderr, "\n");
    }
    std::vector<int64_t> E;
    E.reserve(a + 1);
    for (uint32_t j = 0; j < a; ++j) E.push_back(drafts[j]);
    E.push_back(out_v[a]);
    const uint64_t remaining = tokens.size() - step;
    const size_t e = size_t(std::min<uint64_t>(a + 1, remaining));
    const size_t m_emit = emit_take(on_emit, E.data(), e);
    // The trunk state must stand where the last emitted token is pending:
    // `m_emit` rows consumed from the verify feed.
    const uint64_t rows_keep = uint64_t(m_emit);
    if (!verify_resolve_states(m, session, rows_keep)) break;
    for (size_t j = 0; j < m_emit; ++j) tokens[step + j] = E[j];
    if (m_emit > 0 && t_first && step == 0)
      *t_first = Clock::now();
    if (rows_keep == 0) break;
    // Catch the tower up through the accepted rows: row 0 uses the previous
    // pending hidden, rows 1.. use the verify's captured trunk hidden rows.
    auto cr = hid->copy_pending_to_hin();
    if (!cr) {
      fail("pending->hin failed", cr.error());
      break;
    }
    if (rows_keep > 1) {
      cr = hid->copy_hcap_to_hin(1, 0, rows_keep - 1);
      if (!cr) {
        fail("hcap->hin failed", cr.error());
        break;
      }
    }
    cr = hid->copy_hcap_to_pending(rows_keep - 1);
    if (!cr) {
      fail("hcap->pending failed", cr.error());
      break;
    }
    if (!mtp_run_batch(m, session, mtp, n_ctx,
                       std::span<const uint64_t>(feed.data(), rows_keep),
                       pos - 1, "[mtp] catch-up: "))
      break;
    token = uint64_t(E[rows_keep - 1]);
    pos += rows_keep;
    step += m_emit;
    emitted += m_emit;
    ++steps;
    drafts_n += k;
    ++g_spec_counters.verify_steps;
    ++g_spec_counters.k_hist[k];
    g_spec_counters.draft_tokens += k;
    g_spec_counters.accepted_tokens += a;
    g_spec_counters.emitted_tokens += m_emit;
    const double iter_wall_us =
        std::chrono::duration<double, std::micro>(Clock::now() - iter_start)
            .count();
    // A first-use verify runtime build is a one-time cost, not the price of a
    // verify iteration; exclude it from the measured curve and the stop loss.
    const double priced_wall_us =
        std::max(0.0, iter_wall_us - iter_build_us);
    const double plain_ref =
        policy.t_plain_us[band] > 0.0
            ? policy.t_plain_us[band]
            : (policy.w_plain_us > 0.0
                   ? policy.w_plain_us
                   : (policy.live_cost[0] > 0.0 ? policy.live_cost[0]
                                                : 1000.0));
    if (priced_wall_us > 0.0) {
      policy.w_verify_us[k] =
          spec_ewma(policy.w_verify_us[k], priced_wall_us, 0.25);
      policy.t_verify_us[k][band] =
          spec_ewma(policy.t_verify_us[k][band], priced_wall_us, 0.25);
      spec_note_step_ms(m, session.n_ctx, int(k),
                        priced_wall_us / 1000.0, true);
      spec_refine_cost(m, session.n_ctx, policy, int(k), true);
    }
    spec_policy_observe(policy, k, a);
    if (k > 0) {
      const size_t b = spec_bucket_of(k);
      spec_bucket_observe(policy, b, k, a);
      if (priced_wall_us > 0.0 && plain_ref > 0.0) {
        const double gain =
            double(a + 1) * plain_ref / priced_wall_us;
        ++policy.bucket_gain_n[b];
        policy.bucket_gain[b] =
            policy.bucket_gain_n[b] > 1
                ? 0.75 * policy.bucket_gain[b] + 0.25 * gain
                : gain;
        if (policy.loss.observe(gain)) {
          policy.gate_open = false;
          policy.shadow_steps = 0;
          policy.shadow_sparse = false;
          policy.shadow_near_max = 0.0;
          policy.shadow_draft_us = 0.0;
          policy.shadow_emitted = 0;
          policy.current_k = 0;
          ++g_spec_counters.gate_closes;
          if (spec_diag_enabled())
            std::fprintf(stderr,
                         "[mtp-loss] realized=%.3f plain=%.0f verify=%.0f "
                         "closed=%llu budget=%llu streak=%llu\n",
                         gain, plain_ref, priced_wall_us,
                         (unsigned long long)policy.loss.closed_left,
                         (unsigned long long)policy.loss.budget,
                         (unsigned long long)policy.loss.streak);
        }
      }
    }
    if (m_emit < e) break;
  }
  if (policy.sh_pending && policy.sh_pos > 0) {
    spec_shadow_observe(policy, policy.sh_bucket, policy.sh_pos, policy.sh_pos);
    policy.sh_pending = false;
  }
  spec_evidence_store(session, policy);
  if (mtp_diag_enabled()) {
    std::fprintf(stderr,
                 "[mtp] steps=%llu emitted=%llu drafts=%llu accepted=%llu "
                 "avg_emit_per_step=%.3f avg_accept=%.3f\n",
                 (unsigned long long)steps, (unsigned long long)emitted,
                 (unsigned long long)drafts_n,
                 (unsigned long long)accepted_n,
                 steps ? double(emitted) / double(steps) : 0.0,
                 drafts_n ? double(accepted_n) / double(drafts_n) : 0.0);
  }
  return step;
}

// One batch of forced tokens: rows 2..15, the same per-row arithmetic as plain
// decode, through the set that does not depend on the speculation mode.
bool verify_step_forced_cuda(const Gemma4Model& m,
                             std::span<const uint64_t> tokens,
                             uint64_t start_pos,
                             planner::KvCacheSession& session,
                             std::span<int64_t> out) {
  auto fail = [](const char* why) {
    std::cerr << "[grammar] verify: " << why << "\n";
    return false;
  };
  const int rows = int(tokens.size());
  if (rows < 2 || rows > planner::kMaxVerifyRows || out.size() < tokens.size())
    return fail("bad row count");
  std::lock_guard<std::recursive_mutex> exec_lock(g_exec_mutex);
  if (session.n_ctx == 0 || !session.caches) return fail("session has no cache");
  if (start_pos + uint64_t(rows) > kv_position_limit(session))
    return fail("positions exceed the session cache");
  if (spec_reckless_unsupported())
    return fail("reckless mode is unsupported under the strict numerics "
                "profile");
  VerifyRuntime* rt =
      get_forced_verify_runtime(m, session.n_ctx, rows, session);
  if (!rt) return fail("verify runtime build failed");
  if (start_pos + uint64_t(rt->rows_capacity) > kv_position_limit(session))
    return fail("the verify bucket exceeds the session cache");
  // The caller takes every fed row of a forced batch, so the batch commits
  // whole; a recurrent model still scans tentatively so the padding rows the
  // bucket writes past the feed are dropped, not committed.
  const bool tentative = model_has_recurrent_state(m);
  if (!run_verify_step(m, session, tokens, start_pos, rt, out,
                       "[grammar] verify: ", tentative))
    return false;
  if (tentative && !verify_resolve_states(m, session, uint64_t(rows)))
    return fail("state commit failed");
  return true;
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
