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

#ifdef SONICBOOM_USE_CUDA

// The mode a particular model runs under. A recipe with recurrent state has no
// load-time probe (spec_resolve_probe), so its undecided mode resolves to auto
// here: the loop's shadow gate prices every draft length from measured verifies
// and keeps k = 0 whenever a verify does not beat the plain step. Resolving per
// model, not into g_spec_mode, keeps the process-wide resolved mode of one
// model from deciding another model's loop shape.
SpecMode spec_mode_for(const Gemma4Model& m) {
  // gkvgc compacts the physical KV cache between steps, which a tentative
  // verify or speculative draft cannot address: speculation stays off.
  if (planner::kv_gc_config_from_env().enabled) return SpecMode::Off;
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




// The depth band a position falls in, and the drafter-confidence bucket a match
// length falls in.
size_t spec_band_of(uint64_t L) {
  return std::min<size_t>(size_t(L / SpecLengthPolicy::kBandTokens),
                          SpecLengthPolicy::kBands - 1);
}


size_t spec_bucket_of(size_t match_n) {
  if (match_n == 0) return 0;
  if (match_n <= 2) return 1;
  if (match_n <= 4) return 2;
  if (match_n <= 8) return 3;
  if (match_n <= 16) return 4;
  return 5;
}


// The plain-step time the gate divides a verify's price by: this depth band's
// live EWMA, the nearest band with a measurement, then the anchor c(0).
double spec_plain_us(const SpecLengthPolicy& p, uint64_t L) {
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
void spec_policy_refresh_live(const Gemma4Model& m, SpecLengthPolicy& p) {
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
void spec_policy_prices(const Gemma4Model& m, const SpecLengthPolicy& p,
                               size_t band, int64_t max_k,
                               std::array<double, size_t(SpecLengthPolicy::kMax) + 1>* cost,
                               bool apply_ratio) {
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
uint64_t spec_bootstrap_steps() {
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


// SONICBOOM_SPEC_BOOTSTRAP_ABORT (default 5, 0 disables): consecutive
// bootstrap verifications that accept nothing before the bootstrap gives up
// and the policy takes over (it will choose k = 0). An iteration that
// proposes nothing is not a rejection: it is not counted here.
uint64_t spec_bootstrap_abort() {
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





// Deep-probe cadence: after kSpecProbeRun consecutive fully accepted rounds,
// one round every kSpecProbeEvery verifies at the full allowed depth. A round
// that proposes k only informs positions 1..k, so a policy that settles on a
// short k stops learning whether deeper drafts are still accepted; the probe
// refreshes that evidence. It is a real verify (its drafts can be accepted),
// requires a run with no rejection at all, and fires at k < max_k only, so a
// workload the policy already runs at full depth never pays it.



// The live gate's switching margin: a verify runs only when its expected
// emitted tokens per plain-step-equivalent beat the plain step by this fraction
// (Part 1b; 0.05 by default, SONICBOOM_SPEC_GATE_MARGIN overrides for the
// round's tuning pass). The margin tunes only when a verify is ordered; the
// greedy stream is identical at any value.
double spec_gate_margin() {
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
size_t spec_stoploss_window() {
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





// The closed gate scores a held proposal against the plain path's own emitted
// tokens, one position per plain step. A long proposal (up to the full cap)
// would hold the round open for that many steps and record a call-end
// cut-short, so only the first kShadowEvalCap positions are scored: a prefix
// that matches all of them is a right-censored full run of kShadowEvalCap (the
// continuation reached at least that far), recorded as (cap, cap). This bounds
// the shadow horizon without biasing the estimate — the censoring-aware
// estimator reads a full run as "at least this long", not "rejected here".


// SONICBOOM_SPEC_FORCE_CLOSED=1 (test seam): keep the gate closed for the whole
// process and take the plain step. The cell must equal `off` within noise; the
// shadow is skipped (no proposal, no price, no device timing), so a
// forced-closed run pays nothing for the policy.
bool spec_force_closed() {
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
void spec_note_step_ms(const Gemma4Model& m, uint64_t n_ctx, int k,
                              double ms, bool mtp) {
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
void spec_refine_cost(const Gemma4Model& m, uint64_t n_ctx,
                             SpecLengthPolicy& p, int k, bool mtp) {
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
void spec_log_breakeven(const SpecLengthPolicy& p) {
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


void spec_policy_init(const Gemma4Model& m, uint64_t n_ctx,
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


void spec_policy_store(const SpecLengthPolicy& p) {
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
int64_t spec_warm_step(int64_t k) {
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
int verify_bucket_of(int rows);

int verify_bucket_at_most(int rows);

// The widest width the session's verify set will serve (0 when no set exists).
// Defined with the set below; the pricing loop and the speculative loop read it
// so neither asks for a width the load had to trim under memory pressure.
int verify_width_limit(const Gemma4Model& m, uint64_t n_ctx,
                              const planner::KvCacheSession& session);

// Whether the session's set already holds a width's runtime (no build).
bool verify_resident(const Gemma4Model& m, uint64_t n_ctx, int rows,
                            const planner::KvCacheSession& session);

// Whether a width was built and discarded for lack of headroom (no rebuild).
bool verify_trimmed(const Gemma4Model& m, uint64_t n_ctx, int rows,
                           const planner::KvCacheSession& session);

// Whether a price pass may execute a step of `rows` rows right now: true when
// the load warmed its runtime (a replay allocates nothing) or the device has
// the headroom an unwarmed runtime would claim.
bool verify_priceable(const Gemma4Model& m, uint64_t n_ctx, int rows,
                             const planner::KvCacheSession& session);

// Whether this recipe's verify widths are warmed and captured at load (see the
// definition with the set below). A recipe that cannot be warmed builds each
// width lazily, when a verify first reaches it.
bool verify_capturable(const Gemma4Model& m);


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
thread_local bool g_spec_pricing = false;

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
bool spec_evidence_load(planner::KvCacheSession& session,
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


void spec_evidence_store(planner::KvCacheSession& session,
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
void spec_policy_observe(SpecLengthPolicy& p, size_t k, size_t accepted) {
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
double spec_policy_expected(const SpecLengthPolicy& p, int64_t k) {
  return p.censor.expected_run(k);
}


// The drafter-confidence window: a bucket with enough rounds answers for a
// proposal whose match is this long from its own rounds. The hazards are
// computed over exactly those rounds, so a bucket in which matches never
// survive yields the plain step's one token (no verify) while a bucket of
// copied blocks reaches as deep as the copy did — the mixed window's reach
// curve is used only until a bucket has evidence of its own.


double spec_bucket_expected(const SpecLengthPolicy& p, int64_t k,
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
void spec_bucket_observe(SpecLengthPolicy& p, size_t bucket, size_t k,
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
void spec_shadow_observe(SpecLengthPolicy& p, size_t bucket, size_t k,
                                size_t accepted) {
  spec_policy_observe(p, k, accepted);
  spec_bucket_observe(p, bucket, k, accepted);
  p.current_k = 0;
  ++p.shadow_rounds;
}


// S4: one line per live-gate decision, so a diagnostic run can say what was
// priced and why the gate chose what it chose.
void spec_diag_live_choice(int64_t max_k, int64_t chosen,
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
bool spec_force_plain() {
  static const bool v = [] {
    const char* e = std::getenv("SONICBOOM_SPEC_FORCE_PLAIN");
    return e != nullptr && std::string_view(e) == "1";
  }();
  return v;
}


// Part 2a prices the policy from host wall time; the device event pair is a
// diagnostic input only, so no pair is recorded unless a diagnostic run asks
// for one. Unset keeps the diagnostic off.
bool spec_time_steps() {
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
void clear_cuda_oom() {
  if (cudaPeekAtLastError() == cudaErrorMemoryAllocation)
    (void)cudaGetLastError();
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

#endif


}  // namespace sonicboom::model
