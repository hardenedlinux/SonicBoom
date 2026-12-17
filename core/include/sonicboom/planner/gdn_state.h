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

#pragma once

// The per-sequence state of a block that carries one. Three kinds exist:
//
//   Gdn  the gated DeltaNet convolution histogram and memory;
//   Ple  the Qwen4 PLE dilated-convolution history and predecessor tokens;
//   Qsa  the Qwen4 QSA indexer pooled-key cache and pending raw keys.
//
// A StateSet is one state per slot, indexed the way a recipe's state numbers
// them (stack order: a block's PLE state before its mixer's).
//
// The GDN state is where the session lives for a recurrent block — there are no
// rows to inspect — so every scan states the absolute position of its first row
// and a state that disagrees refuses the update, naming the layer and both
// positions.
//
// Commit updates the committed buffers in place. Tentative reads them and
// writes scratch instead, keeping the scan's inputs in a journal; accept(k)
// either swaps the two (k == the whole batch) or re-runs the kernel over the
// first k journal rows from the same committed state, which performs exactly
// the operations the tentative scan performed for those rows and yields the
// same bits. Nothing is snapshotted on the accept path. Only the GDN state has
// a tentative path; the PLE and QSA states commit their rows in place.

#include <sonicboom/model/config.h>
#include <sonicboom/nn/gdn.h>

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace sonicboom::planner {

enum class StateKind : uint8_t { Gdn, Ple, Qsa };

struct PleDims {
  uint32_t channels = 0;  // hc_mult * embedding_length
  uint32_t kernel = 0;    // convolution taps K
  uint32_t dilation = 0;  // n-gram size
  uint32_t prev_ids = 0;  // predecessor tokens kept (n-gram size - 1)
  uint64_t eos = 0;
  uint32_t hist_rows() const noexcept {
    return kernel > 0 && dilation > 0 ? (kernel - 1) * dilation : 0;
  }
};

struct QsaDims {
  uint64_t cells = 0;       // KV cells the cache can hold (the context length)
  uint32_t key_length = 0;  // indexer key/query length
  uint32_t heads = 0;       // indexer query heads
  uint32_t pool = 0;        // compress ratio
  uint64_t max_pools() const noexcept {
    return pool > 0 ? cells / pool + 1 : 0;
  }
};

struct StateDims {
  StateKind kind = StateKind::Gdn;
  nn::GdnDims gdn{};
  PleDims ple{};
  QsaDims qsa{};
};

// The state slots of a model, in the order the recipe numbers them: per block,
// the PLE state (when the block runs PLE), then the mixer's state (a GDN state
// for a recurrent block, a QSA state for an attention block with an indexer).
// `n_ctx` bounds the QSA key cache.
std::vector<StateDims> state_dims_for_config(const model::Gemma4Config& mc,
                                             uint64_t n_ctx);

// A host copy of one slot's committed state.
struct GdnStateSnapshot {
  std::vector<float> hist;
  std::vector<float> mem;
  uint64_t pos = 0;
  // PLE slot: the convolution history rows and the raw predecessor tokens.
  std::vector<float> ple_hist;
  std::vector<uint64_t> ple_ids;
  // QSA slot: the complete pooled keys (prefix up to pos/pool) and the raw
  // keys of the pending pool members (rows 0..pos%pool-1 of the ring).
  std::vector<float> qsa_pooled;
  std::vector<float> qsa_raw;
};

class GdnState {
 public:
  GdnState() = default;
  explicit GdnState(const nn::GdnDims& dims);

  const nn::GdnDims& dims() const noexcept { return dims_; }
  std::span<const float> hist() const noexcept { return hist_; }
  std::span<const float> mem() const noexcept { return mem_; }
  uint64_t pos() const noexcept { return pos_; }
  // Rows of a tentative scan whose accept is still pending; 0 when none.
  uint64_t pending() const noexcept { return pending_; }

  // Scan n rows with the position of the first one, updating the committed
  // state in place. `out` receives the rows' outputs.
  std::expected<void, std::string> commit(
      uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
      std::span<const float> qkv, std::span<const float> bl,
      std::span<const float> al, std::span<float> out);

  // Scan n rows into scratch, leaving the committed state untouched.
  std::expected<void, std::string> tentative(
      uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
      std::span<const float> qkv, std::span<const float> bl,
      std::span<const float> al, std::span<float> out);

  // Accept the first `keep` rows of the pending tentative scan (the accepted
  // drafts plus one; 1 <= keep <= pending rows).
  std::expected<void, std::string> accept(uint32_t layer, uint64_t keep);
  // The same, naming the layer the pending scan recorded: a caller that
  // commits a whole state set after a verify has no per-state layer at hand.
  std::expected<void, std::string> accept(uint64_t keep) {
    return accept(journal_layer_, keep);
  }

  // Drop the pending tentative scan; the committed state is unchanged.
  void discard() noexcept;

  // Zero the state.
  void reset() noexcept;

  GdnStateSnapshot save() const;
  std::expected<void, std::string> restore(const GdnStateSnapshot& snapshot);

 private:
  std::expected<void, std::string> position_error(uint32_t layer,
                                                  uint64_t pos) const;

  nn::GdnDims dims_{};
  std::vector<float> hist_;
  std::vector<float> mem_;
  uint64_t pos_ = 0;

  // Allocated on the first tentative scan.
  std::vector<float> scratch_hist_;
  std::vector<float> scratch_mem_;
  // The pending tentative scan: its inputs, weights and position.
  std::vector<float> journal_qkv_;
  std::vector<float> journal_bl_;
  std::vector<float> journal_al_;
  nn::GdnWeights journal_weights_{};
  uint64_t journal_pos_ = 0;
  uint32_t journal_layer_ = 0;

  uint64_t pending_ = 0;
};

// The host PLE state: the dilated-convolution history (hist_rows rows of
// `channels` floats, oldest first) and the preceding token ids (oldest first,
// `eos` for the positions before the sequence start).
class PleState {
 public:
  PleState() = default;
  explicit PleState(const PleDims& dims);

  const PleDims& dims() const noexcept { return dims_; }
  std::span<const float> hist() const noexcept { return hist_; }
  std::span<float> hist_mut() noexcept { return hist_; }
  std::span<const uint32_t> ids() const noexcept { return ids_; }
  std::span<uint32_t> ids_mut() noexcept { return ids_; }
  uint64_t pos() const noexcept { return pos_; }
  uint64_t pending() const noexcept { return 0; }

  // The block's PLE kernel updated the committed buffers in place for `rows`
  // rows starting at `pos`; advance the position.
  std::expected<void, std::string> commit(uint32_t layer, uint64_t pos,
                                          uint64_t rows);
  std::expected<void, std::string> accept(uint32_t layer, uint64_t keep);
  std::expected<void, std::string> accept(uint64_t keep) {
    return accept(0, keep);
  }
  void discard() noexcept {}

  void reset() noexcept;

  GdnStateSnapshot save() const;
  std::expected<void, std::string> restore(const GdnStateSnapshot& snapshot);

 private:
  PleDims dims_{};
  std::vector<float> hist_;
  std::vector<uint32_t> ids_;
  uint64_t pos_ = 0;
};

// The host QSA state: the pooled indexer keys of every complete pool, and the
// raw indexer keys of the pending pool members in a ring of `pool` cells
// (position p's raw key lives in slot p % pool; pending rows always occupy
// slots 0..pos%pool-1).
class QsaState {
 public:
  QsaState() = default;
  explicit QsaState(const QsaDims& dims);

  const QsaDims& dims() const noexcept { return dims_; }
  std::span<const float> pooled() const noexcept { return pooled_; }
  std::span<float> pooled_mut() noexcept { return pooled_; }
  std::span<const float> raw() const noexcept { return raw_; }
  std::span<float> raw_mut() noexcept { return raw_; }
  uint64_t pos() const noexcept { return pos_; }
  uint64_t pending() const noexcept { return 0; }

  // The block's QSA kernel updated the committed buffers in place for `rows`
  // rows starting at `pos`; advance the position.
  std::expected<void, std::string> commit(uint32_t layer, uint64_t pos,
                                          uint64_t rows);
  std::expected<void, std::string> accept(uint32_t layer, uint64_t keep);
  std::expected<void, std::string> accept(uint64_t keep) {
    return accept(0, keep);
  }
  void discard() noexcept {}

  void reset() noexcept;

  GdnStateSnapshot save() const;
  std::expected<void, std::string> restore(const GdnStateSnapshot& snapshot);

 private:
  QsaDims dims_{};
  std::vector<float> pooled_;
  std::vector<float> raw_;
  uint64_t pos_ = 0;
};

// One state per slot, in the order the recipe numbers them.
class StateSet {
 public:
  StateSet() = default;
  explicit StateSet(const std::vector<StateDims>& dims);

  size_t size() const noexcept { return slots_.size(); }
  StateKind kind(size_t index) const noexcept { return slots_[index].kind; }
  GdnState& state(size_t index) { return slots_[index].gdn; }
  const GdnState& state(size_t index) const { return slots_[index].gdn; }
  PleState& ple(size_t index) { return slots_[index].ple; }
  const PleState& ple(size_t index) const { return slots_[index].ple; }
  QsaState& qsa(size_t index) { return slots_[index].qsa; }
  const QsaState& qsa(size_t index) const { return slots_[index].qsa; }

  uint64_t pos(size_t index) const noexcept;
  // The committed position of the whole set (all slots advance together); 0
  // for an empty set.
  uint64_t pos() const noexcept;
  uint64_t pending(size_t index) const noexcept;

  std::expected<void, std::string> commit(
      size_t index, uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
      std::span<const float> qkv, std::span<const float> bl,
      std::span<const float> al, std::span<float> out);
  std::expected<void, std::string> tentative(
      size_t index, uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
      std::span<const float> qkv, std::span<const float> bl,
      std::span<const float> al, std::span<float> out);
  std::expected<void, std::string> accept(size_t index, uint32_t layer,
                                          uint64_t keep);
  std::expected<void, std::string> accept(size_t index, uint64_t keep);
  void discard(size_t index);
  void reset();

  std::vector<GdnStateSnapshot> save() const;
  std::expected<void, std::string> restore(
      const std::vector<GdnStateSnapshot>& snapshot);
  GdnStateSnapshot save_slot(size_t index) const { return save_one(index); }
  std::expected<void, std::string> restore_slot(
      size_t index, const GdnStateSnapshot& snapshot);

 private:
  struct Slot {
    StateKind kind = StateKind::Gdn;
    GdnState gdn;
    PleState ple;
    QsaState qsa;
  };
  GdnStateSnapshot save_one(size_t index) const;

  std::vector<Slot> slots_;
};

} // namespace sonicboom::planner
