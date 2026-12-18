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

// Per-sequence state of a recurrent block (planner/gdn_state.h).

#include <sonicboom/planner/gdn_state.h>

#include <algorithm>
#include <string>
#include <utility>

namespace sonicboom::planner {

namespace {

uint64_t channels(const nn::GdnDims& dims) {
  return 2 * uint64_t(dims.heads_k) * dims.dim + uint64_t(dims.heads_v) * dims.dim;
}

uint64_t value_dim(const nn::GdnDims& dims) {
  return uint64_t(dims.heads_v) * dims.dim;
}

std::string rejected(uint32_t layer, const char* what) {
  return "gdn_scan: layer " + std::to_string(layer) +
         " received spans that do not match its geometry (" + what + ")";
}

} // namespace

GdnState::GdnState(const nn::GdnDims& dims) : dims_(dims) {
  const uint64_t C = channels(dims);
  hist_.assign(dims.kernel > 0 ? uint64_t(dims.kernel - 1) * C : 0, 0.0f);
  mem_.assign(value_dim(dims) * dims.dim, 0.0f);
}

std::expected<void, std::string> GdnState::position_error(uint32_t layer,
                                                          uint64_t pos) const {
  return std::unexpected("gdn_scan: layer " + std::to_string(layer) +
                         " scans from position " + std::to_string(pos) +
                         ", but its state is at position " +
                         std::to_string(pos_));
}

std::expected<void, std::string> GdnState::commit(
    uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
    std::span<const float> qkv, std::span<const float> bl,
    std::span<const float> al, std::span<float> out) {
  if (pending_ != 0)
    return std::unexpected("gdn_scan: layer " + std::to_string(layer) +
                           " commits while a tentative scan of " +
                           std::to_string(pending_) + " row(s) is pending");
  if (pos != pos_) return position_error(layer, pos);
  const uint64_t C = channels(dims_);
  if (C == 0 || qkv.size() % C != 0)
    return std::unexpected(rejected(layer, "qkv rows"));
  if (!nn::gdn_scan(dims_, weights, qkv, bl, al, hist_, mem_, out))
    return std::unexpected(rejected(layer, "input, state or output size"));
  pos_ += qkv.size() / C;
  return {};
}

std::expected<void, std::string> GdnState::tentative(
    uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
    std::span<const float> qkv, std::span<const float> bl,
    std::span<const float> al, std::span<float> out) {
  if (pending_ != 0)
    return std::unexpected("gdn_scan: layer " + std::to_string(layer) +
                           " starts a tentative scan while a tentative scan "
                           "of " +
                           std::to_string(pending_) + " row(s) is pending");
  if (pos != pos_) return position_error(layer, pos);

  // The tentative scan reads the committed state and writes scratch.
  scratch_hist_ = hist_;
  scratch_mem_ = mem_;
  if (!nn::gdn_scan(dims_, weights, qkv, bl, al, scratch_hist_, scratch_mem_,
                    out))
    return std::unexpected(rejected(layer, "input, state or output size"));

  journal_qkv_.assign(qkv.begin(), qkv.end());
  journal_bl_.assign(bl.begin(), bl.end());
  journal_al_.assign(al.begin(), al.end());
  journal_weights_ = weights;
  journal_pos_ = pos_;
  journal_layer_ = layer;
  pending_ = qkv.size() / channels(dims_);
  return {};
}

std::expected<void, std::string> GdnState::accept(uint32_t layer,
                                                  uint64_t keep) {
  if (pending_ == 0)
    return std::unexpected("gdn_accept: layer " + std::to_string(layer) +
                           " has no pending tentative scan");
  if (keep == 0 || keep > pending_)
    return std::unexpected("gdn_accept: layer " + std::to_string(layer) +
                           " accepts " + std::to_string(keep) +
                           " row(s) of a tentative scan of " +
                           std::to_string(pending_));

  if (keep == pending_) {
    // The whole batch is accepted: the scratch state is the state after it.
    std::swap(hist_, scratch_hist_);
    std::swap(mem_, scratch_mem_);
  } else {
    // Perform the accepted prefix again from the same committed state. The
    // kernel runs row by row, so the first `keep` rows produce exactly what
    // the tentative scan produced for them.
    const uint64_t C = channels(dims_);
    const uint64_t hv = dims_.heads_v;
    std::vector<float> unused(keep * value_dim(dims_));
    const std::span<const float> qkv(journal_qkv_.data(), keep * C);
    const std::span<const float> bl(journal_bl_.data(), keep * hv);
    const std::span<const float> al(journal_al_.data(), keep * hv);
    if (!nn::gdn_scan(dims_, journal_weights_, qkv, bl, al, hist_, mem_,
                      unused))
      return std::unexpected(rejected(layer, "journal rows"));
  }
  pos_ = journal_pos_ + keep;
  pending_ = 0;
  return {};
}

void GdnState::discard() noexcept { pending_ = 0; }

void GdnState::reset() noexcept {
  std::fill(hist_.begin(), hist_.end(), 0.0f);
  std::fill(mem_.begin(), mem_.end(), 0.0f);
  pos_ = 0;
  pending_ = 0;
}

GdnStateSnapshot GdnState::save() const {
  GdnStateSnapshot snapshot;
  snapshot.hist = hist_;
  snapshot.mem = mem_;
  snapshot.pos = pos_;
  return snapshot;
}

std::expected<void, std::string> GdnState::restore(
    const GdnStateSnapshot& snapshot) {
  if (snapshot.hist.size() != hist_.size() ||
      snapshot.mem.size() != mem_.size())
    return std::unexpected(
        "gdn_restore: snapshot size does not match the state's geometry (" +
        std::to_string(snapshot.hist.size()) + " histogram and " +
        std::to_string(snapshot.mem.size()) + " memory floats, expected " +
        std::to_string(hist_.size()) + " and " + std::to_string(mem_.size()) +
        ")");
  hist_ = snapshot.hist;
  mem_ = snapshot.mem;
  pos_ = snapshot.pos;
  pending_ = 0;
  return {};
}

PleState::PleState(const PleDims& dims) : dims_(dims) {
  hist_.assign(uint64_t(dims.hist_rows()) * dims.channels, 0.0f);
  ids_.assign(dims.prev_ids, static_cast<uint32_t>(dims.eos));
}

std::expected<void, std::string> PleState::commit(uint32_t layer, uint64_t pos,
                                                  uint64_t rows) {
  if (pos != pos_)
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " runs from position " + std::to_string(pos) +
                           ", but its state is at position " +
                           std::to_string(pos_));
  pos_ += rows;
  return {};
}

std::expected<void, std::string> PleState::accept(uint32_t layer,
                                                  uint64_t) {
  return std::unexpected("ple_state: layer " + std::to_string(layer) +
                         " has no tentative PLE path");
}

void PleState::reset() noexcept {
  std::fill(hist_.begin(), hist_.end(), 0.0f);
  std::fill(ids_.begin(), ids_.end(), static_cast<uint32_t>(dims_.eos));
  pos_ = 0;
}

GdnStateSnapshot PleState::save() const {
  GdnStateSnapshot snapshot;
  snapshot.pos = pos_;
  snapshot.ple_hist = hist_;
  snapshot.ple_ids.assign(ids_.begin(), ids_.end());
  return snapshot;
}

std::expected<void, std::string> PleState::restore(
    const GdnStateSnapshot& snapshot) {
  if (snapshot.ple_hist.size() != hist_.size() ||
      snapshot.ple_ids.size() != ids_.size())
    return std::unexpected(
        "ple_restore: snapshot size does not match the state's geometry (" +
        std::to_string(snapshot.ple_hist.size()) + " history floats and " +
        std::to_string(snapshot.ple_ids.size()) + " ids, expected " +
        std::to_string(hist_.size()) + " and " + std::to_string(ids_.size()) +
        ")");
  hist_ = snapshot.ple_hist;
  for (size_t i = 0; i < ids_.size(); ++i)
    ids_[i] = static_cast<uint32_t>(snapshot.ple_ids[i]);
  pos_ = snapshot.pos;
  return {};
}

QsaState::QsaState(const QsaDims& dims) : dims_(dims) {
  pooled_.assign(uint64_t(dims.max_pools()) * dims.key_length, 0.0f);
  raw_.assign(uint64_t(dims.pool) * dims.key_length, 0.0f);
}

std::expected<void, std::string> QsaState::commit(uint32_t layer, uint64_t pos,
                                                  uint64_t rows) {
  if (pos != pos_)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " runs from position " + std::to_string(pos) +
                           ", but its state is at position " +
                           std::to_string(pos_));
  pos_ += rows;
  return {};
}

std::expected<void, std::string> QsaState::accept(uint32_t layer,
                                                  uint64_t) {
  return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                         " has no tentative QSA path");
}

void QsaState::reset() noexcept {
  std::fill(pooled_.begin(), pooled_.end(), 0.0f);
  std::fill(raw_.begin(), raw_.end(), 0.0f);
  pos_ = 0;
}

GdnStateSnapshot QsaState::save() const {
  GdnStateSnapshot snapshot;
  snapshot.pos = pos_;
  const uint64_t kl = dims_.key_length;
  const uint64_t n_pool_done = dims_.pool > 0 ? pos_ / dims_.pool : 0;
  if (dims_.pool > 0) {
    const uint64_t pending = pos_ % dims_.pool;
    const uint64_t pool_rows = std::min<uint64_t>(n_pool_done,
                                                  dims_.max_pools());
    snapshot.qsa_pooled.assign(pooled_.begin(),
                               pooled_.begin() + pool_rows * kl);
    snapshot.qsa_raw.assign(raw_.begin(), raw_.begin() + pending * kl);
  }
  return snapshot;
}

std::expected<void, std::string> QsaState::restore(
    const GdnStateSnapshot& snapshot) {
  const uint64_t kl = dims_.key_length;
  if (dims_.pool == 0)
    return std::unexpected("qsa_restore: the state has no pool geometry");
  const uint64_t n_pool_done =
      std::min<uint64_t>(snapshot.pos / dims_.pool, dims_.max_pools());
  const uint64_t pending = snapshot.pos % dims_.pool;
  if (snapshot.qsa_pooled.size() != n_pool_done * kl ||
      snapshot.qsa_raw.size() != pending * kl)
    return std::unexpected(
        "qsa_restore: snapshot size does not match the state's position (" +
        std::to_string(snapshot.qsa_pooled.size()) + " pooled and " +
        std::to_string(snapshot.qsa_raw.size()) + " raw floats, expected " +
        std::to_string(n_pool_done * kl) + " and " +
        std::to_string(pending * kl) + ")");
  std::fill(pooled_.begin(), pooled_.end(), 0.0f);
  std::fill(raw_.begin(), raw_.end(), 0.0f);
  std::copy(snapshot.qsa_pooled.begin(), snapshot.qsa_pooled.end(),
            pooled_.begin());
  std::copy(snapshot.qsa_raw.begin(), snapshot.qsa_raw.end(), raw_.begin());
  pos_ = snapshot.pos;
  return {};
}

std::vector<StateDims> state_dims_for_config(const model::Gemma4Config& mc,
                                             uint64_t n_ctx) {
  std::vector<StateDims> out;
  const nn::GdnDims gdn_dims{mc.ssm_group_count, mc.ssm_time_step_rank,
                             mc.ssm_state_size, mc.ssm_conv_kernel,
                             mc.rms_epsilon};
  const bool has_indexer =
      mc.indexer_head_count > 0 && mc.indexer_key_length > 0;
  // The MTP tower's layers follow the trunk: full attention + QSA indexer, so
  // each appends one QSA state slot after the trunk's states.
  const uint32_t total_layers = mc.block_count + mc.n_layer_nextn;
  for (uint32_t l = 0; l < total_layers; ++l) {
    if (l < mc.ple_layers.size() && mc.ple_layers[l] &&
        mc.ple_conv_kernel > 0 && mc.ple_ngram_size >= 2) {
      StateDims sd;
      sd.kind = StateKind::Ple;
      sd.ple.channels = mc.hc_mult * mc.embedding_length;
      sd.ple.kernel = mc.ple_conv_kernel;
      sd.ple.dilation = mc.ple_ngram_size;
      sd.ple.prev_ids = mc.ple_ngram_size - 1;
      sd.ple.eos = mc.ple_eos_token_id;
      out.push_back(sd);
    }
    const bool recurrent =
        l < mc.recurrent_layers.size() && mc.recurrent_layers[l];
    if (recurrent) {
      StateDims sd;
      sd.kind = StateKind::Gdn;
      sd.gdn = gdn_dims;
      out.push_back(sd);
    } else if (has_indexer) {
      StateDims sd;
      sd.kind = StateKind::Qsa;
      sd.qsa.cells = n_ctx;
      sd.qsa.key_length = mc.indexer_key_length;
      sd.qsa.heads = mc.indexer_head_count;
      sd.qsa.pool = l < mc.compress_ratios.size() ? mc.compress_ratios[l] : 0;
      out.push_back(sd);
    }
  }
  return out;
}

StateSet::StateSet(const std::vector<StateDims>& dims) {
  slots_.reserve(dims.size());
  for (const StateDims& d : dims) {
    Slot slot;
    slot.kind = d.kind;
    if (d.kind == StateKind::Gdn) slot.gdn = GdnState(d.gdn);
    else if (d.kind == StateKind::Ple) slot.ple = PleState(d.ple);
    else slot.qsa = QsaState(d.qsa);
    slots_.push_back(std::move(slot));
  }
}

uint64_t StateSet::pos(size_t index) const noexcept {
  const Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.pos();
  if (s.kind == StateKind::Ple) return s.ple.pos();
  return s.qsa.pos();
}

uint64_t StateSet::pos() const noexcept {
  return slots_.empty() ? 0 : pos(0);
}

uint64_t StateSet::pending(size_t index) const noexcept {
  const Slot& s = slots_[index];
  return s.kind == StateKind::Gdn ? s.gdn.pending() : 0;
}

std::expected<void, std::string> StateSet::commit(
    size_t index, uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
    std::span<const float> qkv, std::span<const float> bl,
    std::span<const float> al, std::span<float> out) {
  Slot& s = slots_[index];
  if (s.kind != StateKind::Gdn)
    return std::unexpected("gdn_scan: state slot " + std::to_string(index) +
                           " is not a GDN state");
  return s.gdn.commit(layer, pos, weights, qkv, bl, al, out);
}

std::expected<void, std::string> StateSet::tentative(
    size_t index, uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
    std::span<const float> qkv, std::span<const float> bl,
    std::span<const float> al, std::span<float> out) {
  Slot& s = slots_[index];
  if (s.kind != StateKind::Gdn)
    return std::unexpected("gdn_scan: state slot " + std::to_string(index) +
                           " is not a GDN state");
  return s.gdn.tentative(layer, pos, weights, qkv, bl, al, out);
}

std::expected<void, std::string> StateSet::accept(size_t index,
                                                  uint32_t layer,
                                                  uint64_t keep) {
  Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.accept(layer, keep);
  if (s.kind == StateKind::Ple) return s.ple.accept(layer, keep);
  return s.qsa.accept(layer, keep);
}

std::expected<void, std::string> StateSet::accept(size_t index, uint64_t keep) {
  Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.accept(keep);
  if (s.kind == StateKind::Ple) return s.ple.accept(keep);
  return s.qsa.accept(keep);
}

void StateSet::discard(size_t index) {
  Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) s.gdn.discard();
  else if (s.kind == StateKind::Ple) s.ple.discard();
  else s.qsa.discard();
}

void StateSet::reset() {
  for (Slot& s : slots_) {
    if (s.kind == StateKind::Gdn) s.gdn.reset();
    else if (s.kind == StateKind::Ple) s.ple.reset();
    else s.qsa.reset();
  }
}

GdnStateSnapshot StateSet::save_one(size_t index) const {
  const Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.save();
  if (s.kind == StateKind::Ple) return s.ple.save();
  return s.qsa.save();
}

std::expected<void, std::string> StateSet::restore_slot(
    size_t index, const GdnStateSnapshot& snapshot) {
  Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.restore(snapshot);
  if (s.kind == StateKind::Ple) return s.ple.restore(snapshot);
  return s.qsa.restore(snapshot);
}

std::vector<GdnStateSnapshot> StateSet::save() const {
  std::vector<GdnStateSnapshot> out;
  out.reserve(slots_.size());
  for (size_t i = 0; i < slots_.size(); ++i) out.push_back(save_one(i));
  return out;
}

std::expected<void, std::string> StateSet::restore(
    const std::vector<GdnStateSnapshot>& snapshot) {
  if (snapshot.size() != slots_.size())
    return std::unexpected(
        "gdn_restore: snapshot holds " + std::to_string(snapshot.size()) +
        " state(s), the state set holds " + std::to_string(slots_.size()));
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (auto r = restore_slot(i, snapshot[i]); !r) return r;
  }
  return {};
}

} // namespace sonicboom::planner
