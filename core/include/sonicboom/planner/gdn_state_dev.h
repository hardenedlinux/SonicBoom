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

// The device-resident variant of planner/gdn_state.h: the same states, the same
// operations and the same meanings, with the committed buffers in device
// buffers. Every GDN scan runs the CUDA kernel (nn/cuda_gdn.h); the PLE and QSA
// kernels read and update their committed buffers in place. Scratch and journal
// buffers are allocated on the first tentative scan. save()/restore() are whole
// copies between the device and the host.
//
// This header names only Layer 2 types plus opaque HAL buffers, so it carries no
// CUDA type; the implementation lives in core/src/planner/gdn_state_dev.cpp and
// is compiled only when the build is configured with SONICBOOM_USE_CUDA=ON.
//
// A state owns its device buffers, so it is movable but not copyable. A copy of
// a state is a GdnStateSnapshot (save()/restore()).

#include <sonicboom/hal/buffer.h>
#include <sonicboom/nn/gdn.h>
#include <sonicboom/planner/gdn_state.h>

#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::planner {

class GdnStateDev {
 public:
  GdnStateDev() = default;
  explicit GdnStateDev(const nn::GdnDims& dims);
  ~GdnStateDev();

  GdnStateDev(GdnStateDev&& other) noexcept { swap(other); }
  GdnStateDev& operator=(GdnStateDev&& other) noexcept {
    swap(other);
    return *this;
  }
  GdnStateDev(const GdnStateDev&) = delete;
  GdnStateDev& operator=(const GdnStateDev&) = delete;

  void swap(GdnStateDev& other) noexcept;

  const nn::GdnDims& dims() const noexcept { return dims_; }
  uint64_t pos() const noexcept { return pos_; }
  // Rows of a tentative scan whose accept is still pending; 0 when none.
  uint64_t pending() const noexcept { return pending_; }
  // True once the committed device buffers were allocated.
  bool valid() const noexcept {
    return (hist_floats_ == 0 || static_cast<bool>(hist_)) &&
           (mem_floats_ == 0 || static_cast<bool>(mem_));
  }
  const hal::Buffer& hist_buf() const noexcept { return hist_; }
  const hal::Buffer& mem_buf() const noexcept { return mem_; }
  // A captured decode graph advances the committed device buffers on replay
  // without running the host commit() that owns the position bookkeeping, so
  // the decode loop reports the replayed rows here.
  void advance_replayed(uint64_t rows) noexcept {
    if (pending_ == 0) pos_ += rows;
  }

  // Scan `rows` rows of device memory with the position of the first one,
  // updating the committed state in place. `out` receives the rows' outputs.
  std::expected<void, std::string> commit(
      uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
      const float* qkv, const float* bl, const float* al, int rows, float* out);

  // Scan `rows` rows into scratch, leaving the committed state untouched; the
  // inputs are journaled for a later partial accept.
  std::expected<void, std::string> tentative(
      uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
      const float* qkv, const float* bl, const float* al, int rows, float* out);

  // Accept the first `keep` rows of the pending tentative scan (1 <= keep <=
  // pending rows).
  std::expected<void, std::string> accept(uint32_t layer, uint64_t keep);
  // The same, naming the layer the pending scan recorded: a caller that
  // commits a whole state set after a verify has no per-state layer at hand.
  std::expected<void, std::string> accept(uint64_t keep) {
    return accept(journal_layer_, keep);
  }

  // Drop the pending tentative scan; the committed state is unchanged.
  void discard() noexcept;

  // Zero the state.
  void reset();

  // Whole copies between the device and the host.
  GdnStateSnapshot save() const;
  std::expected<void, std::string> restore(const GdnStateSnapshot& snapshot);

 private:
  std::expected<void, std::string> position_error(uint32_t layer,
                                                  uint64_t pos) const;
  // Grow the journal to this many rows (no-op when it already holds them).
  bool ensure_journal(uint64_t rows);

  // The device allocator behind every buffer (the process-wide pool).
  std::shared_ptr<hal::Allocator> alloc_;
  nn::GdnDims dims_{};
  hal::Buffer hist_;
  hal::Buffer mem_;
  uint64_t hist_floats_ = 0;
  uint64_t mem_floats_ = 0;
  uint64_t pos_ = 0;

  // Allocated on the first tentative scan.
  hal::Buffer scratch_hist_;
  hal::Buffer scratch_mem_;
  hal::Buffer journal_qkv_;
  hal::Buffer journal_bl_;
  hal::Buffer journal_al_;
  hal::Buffer scratch_out_;
  uint64_t journal_rows_ = 0;
  // The pending tentative scan: its weights, position and block.
  nn::GdnWeights journal_weights_{};
  uint64_t journal_pos_ = 0;
  uint32_t journal_layer_ = 0;

  uint64_t pending_ = 0;
};

// The device PLE state: the convolution history (hist_rows * channels floats)
// and the predecessor token ids (prev_ids uint32, eos for missing positions).
class PleStateDev {
 public:
  PleStateDev() = default;
  explicit PleStateDev(const PleDims& dims);
  ~PleStateDev();

  PleStateDev(PleStateDev&& other) noexcept { swap(other); }
  PleStateDev& operator=(PleStateDev&& other) noexcept {
    swap(other);
    return *this;
  }
  PleStateDev(const PleStateDev&) = delete;
  PleStateDev& operator=(const PleStateDev&) = delete;

  void swap(PleStateDev& other) noexcept;

  const PleDims& dims() const noexcept { return dims_; }
  uint64_t pos() const noexcept { return pos_; }
  // Rows of a tentative batch whose accept is still pending; 0 when none.
  uint64_t pending() const noexcept { return pending_; }
  bool valid() const noexcept {
    return (hist_floats_ == 0 || static_cast<bool>(hist_)) &&
           (ids_count_ == 0 || static_cast<bool>(ids_));
  }
  void advance_replayed(uint64_t rows) noexcept {
    if (pending_ == 0) pos_ += rows;
  }
  hal::Buffer& hist_buf() noexcept { return hist_; }
  const hal::Buffer& hist_buf() const noexcept { return hist_; }
  hal::Buffer& ids_buf() noexcept { return ids_; }
  const hal::Buffer& ids_buf() const noexcept { return ids_; }
  uint64_t hist_floats() const noexcept { return hist_floats_; }
  uint64_t ids_count() const noexcept { return ids_count_; }

  // The PLE kernel updated the committed buffers in place for `rows` rows.
  std::expected<void, std::string> commit(uint32_t layer, uint64_t pos,
                                          uint64_t rows);
  // Begin a tentative batch: back up the committed history and predecessor ids
  // (the kernels then update them in place, as a commit would).
  std::expected<void, std::string> begin_tentative(uint32_t layer, uint64_t pos,
                                                   uint64_t rows);
  // Record the batch's normalized rows (device pointer, [rows, channels]) and
  // host tokens, so a partial accept can replay the history and ids update.
  std::expected<void, std::string> journal(uint32_t layer, uint64_t pos,
                                           uint64_t rows,
                                           const float* normalized_device,
                                           const uint64_t* tokens_host);
  std::expected<void, std::string> accept(uint32_t layer, uint64_t keep);
  std::expected<void, std::string> accept(uint64_t keep) {
    return accept(journal_layer_, keep);
  }
  void discard() noexcept;

  // Zero the history and reset the predecessor ids to eos.
  void reset();

  GdnStateSnapshot save() const;
  std::expected<void, std::string> restore(const GdnStateSnapshot& snapshot);

 private:
  std::shared_ptr<hal::Allocator> alloc_;
  PleDims dims_{};
  hal::Buffer hist_;
  hal::Buffer ids_;
  uint64_t hist_floats_ = 0;
  uint64_t ids_count_ = 0;
  uint64_t pos_ = 0;

  // Backups and journal for a tentative batch.
  hal::Buffer saved_hist_;
  std::vector<uint32_t> saved_ids_host_;
  hal::Buffer journal_norm_;
  uint64_t journal_rows_ = 0;
  std::vector<uint32_t> journal_tokens_;
  uint64_t journal_pos_ = 0;
  uint32_t journal_layer_ = 0;
  uint64_t pending_ = 0;
};

// The device QSA state: the pooled indexer keys and the raw-key ring.
class QsaStateDev {
 public:
  QsaStateDev() = default;
  explicit QsaStateDev(const QsaDims& dims);
  ~QsaStateDev();

  QsaStateDev(QsaStateDev&& other) noexcept { swap(other); }
  QsaStateDev& operator=(QsaStateDev&& other) noexcept {
    swap(other);
    return *this;
  }
  QsaStateDev(const QsaStateDev&) = delete;
  QsaStateDev& operator=(const QsaStateDev&) = delete;

  void swap(QsaStateDev& other) noexcept;

  const QsaDims& dims() const noexcept { return dims_; }
  uint64_t pos() const noexcept { return pos_; }
  // Rows of a tentative batch whose accept is still pending; 0 when none.
  uint64_t pending() const noexcept { return pending_; }
  bool valid() const noexcept {
    return (pooled_floats_ == 0 || static_cast<bool>(pooled_)) &&
           (raw_floats_ == 0 || static_cast<bool>(raw_));
  }
  void advance_replayed(uint64_t rows) noexcept {
    if (pending_ == 0) pos_ += rows;
  }
  hal::Buffer& pooled_buf() noexcept { return pooled_; }
  const hal::Buffer& pooled_buf() const noexcept { return pooled_; }
  hal::Buffer& raw_buf() noexcept { return raw_; }
  const hal::Buffer& raw_buf() const noexcept { return raw_; }
  uint64_t pooled_floats() const noexcept { return pooled_floats_; }
  uint64_t raw_floats() const noexcept { return raw_floats_; }

  // The QSA kernel updated the committed buffers in place for `rows` rows.
  std::expected<void, std::string> commit(uint32_t layer, uint64_t pos,
                                          uint64_t rows);
  // Begin a tentative batch: back up the committed raw-key ring (the pool
  // update then writes it in place, as a commit would).
  std::expected<void, std::string> begin_tentative(uint32_t layer, uint64_t pos,
                                                   uint64_t rows);
  // Record the batch's raw indexer keys (device pointer, [rows, key_length])
  // and the pool update's parameters, so a partial accept can replay it.
  std::expected<void, std::string> journal(uint32_t layer, uint64_t pos,
                                           uint64_t rows,
                                           const float* k_raw_device,
                                           std::span<const float> k_norm,
                                           float eps, float rope_base,
                                           int rot_dims);
  std::expected<void, std::string> accept(uint32_t layer, uint64_t keep);
  std::expected<void, std::string> accept(uint64_t keep) {
    return accept(journal_layer_, keep);
  }
  void discard() noexcept;

  // MTP drafts advance the committed state; mark saves the raw ring and
  // rewind restores it exactly (pooled entries past the mark position are
  // never selected, and the next process pass rewrites the active pool slot).
  std::expected<void, std::string> mark(uint32_t layer);
  std::expected<void, std::string> rewind(uint32_t layer, uint64_t keep);

  // Zero the pooled keys and the raw ring.
  void reset();

  GdnStateSnapshot save() const;
  std::expected<void, std::string> restore(const GdnStateSnapshot& snapshot);

 private:
  std::shared_ptr<hal::Allocator> alloc_;
  QsaDims dims_{};
  hal::Buffer pooled_;
  hal::Buffer raw_;
  uint64_t pooled_floats_ = 0;
  uint64_t raw_floats_ = 0;
  uint64_t pos_ = 0;

  // Backup and journal for a tentative batch.
  hal::Buffer saved_raw_;
  hal::Buffer journal_kraw_;
  uint64_t journal_rows_ = 0;
  std::vector<float> journal_k_norm_;
  float journal_eps_ = 0.0f;
  float journal_rope_base_ = 0.0f;
  int journal_rot_dims_ = 0;
  uint64_t journal_pos_ = 0;
  uint32_t journal_layer_ = 0;
  uint64_t pending_ = 0;
  bool marked_ = false;
  uint64_t mark_pos_ = 0;
};

// The MTP tower's device hidden buffers: `pending` holds the last trunk hidden
// row (1 x hc_dim), `hin` the draft-input rows and `hcap` the captured trunk
// hidden rows (both capacity x hc_dim). All three are taken fresh from the
// device pool (never a reused free-list block), because a captured step bakes
// their addresses; the capacity is fixed at construction. Movable, not
// copyable; the last owner frees the buffers.
class MtpHiddenDev {
 public:
  MtpHiddenDev() = default;
  MtpHiddenDev(uint64_t hc_dim, uint64_t capacity);
  ~MtpHiddenDev();

  MtpHiddenDev(MtpHiddenDev&& other) noexcept { swap(other); }
  MtpHiddenDev& operator=(MtpHiddenDev&& other) noexcept {
    swap(other);
    return *this;
  }
  MtpHiddenDev(const MtpHiddenDev&) = delete;
  MtpHiddenDev& operator=(const MtpHiddenDev&) = delete;

  void swap(MtpHiddenDev& other) noexcept;

  bool valid() const noexcept {
    return hc_dim_ != 0 && pending_ && hin_ && hcap_;
  }
  uint64_t hc_dim() const noexcept { return hc_dim_; }
  uint64_t capacity() const noexcept { return capacity_; }
  hal::Buffer& pending_buf() noexcept { return pending_; }
  const hal::Buffer& pending_buf() const noexcept { return pending_; }
  hal::Buffer& hin_buf() noexcept { return hin_; }
  const hal::Buffer& hin_buf() const noexcept { return hin_; }
  hal::Buffer& hcap_buf() noexcept { return hcap_; }
  const hal::Buffer& hcap_buf() const noexcept { return hcap_; }

  // Device copies on the current stream (capturable).
  // pending -> hin row 0.
  std::expected<void, std::string> copy_pending_to_hin();
  // hcap rows [src_row, src_row + rows) -> hin rows [dst_row, ...).
  std::expected<void, std::string> copy_hcap_to_hin(uint64_t dst_row,
                                                    uint64_t src_row,
                                                    uint64_t rows);
  // hcap row `src_row` -> pending.
  std::expected<void, std::string> copy_hcap_to_pending(uint64_t src_row);
  // Device [rows, hc_dim] -> hcap rows [dst_row, ...).
  std::expected<void, std::string> copy_device_to_hcap(uint64_t dst_row,
                                                       const float* src_device,
                                                       uint64_t rows);
  // Device [rows, hc_dim] -> hin rows [dst_row, ...).
  std::expected<void, std::string> copy_device_to_hin(uint64_t dst_row,
                                                      const float* src_device,
                                                      uint64_t rows);
  // Device [hc_dim] -> pending.
  std::expected<void, std::string> copy_device_to_pending(
      const float* src_device);

  // Zero every buffer.
  void zero();

 private:
  std::expected<void, std::string> copy_rows(hal::Buffer& dst,
                                             uint64_t dst_row,
                                             const float* src_device,
                                             uint64_t rows);

  uint64_t hc_dim_ = 0;
  uint64_t capacity_ = 0;
  uint64_t row_bytes_ = 0;
  uint64_t rows_bytes_ = 0;
  hal::Buffer pending_;
  hal::Buffer hin_;
  hal::Buffer hcap_;
};

// One device state per slot, in the order the recipe numbers them.
class StateSetDev {
 public:
  StateSetDev() = default;
  explicit StateSetDev(std::vector<StateDims> dims);
  // Every slot a GDN state, in the order given.
  explicit StateSetDev(std::vector<nn::GdnDims> dims);

  size_t size() const noexcept { return slots_.size(); }
  StateKind kind(size_t index) const noexcept { return slots_[index].kind; }
  GdnStateDev& state(size_t index) { return slots_[index].gdn; }
  const GdnStateDev& state(size_t index) const { return slots_[index].gdn; }
  PleStateDev& ple(size_t index) { return slots_[index].ple; }
  const PleStateDev& ple(size_t index) const { return slots_[index].ple; }
  QsaStateDev& qsa(size_t index) { return slots_[index].qsa; }
  const QsaStateDev& qsa(size_t index) const { return slots_[index].qsa; }
  // The committed position every state in the set stands at (the set advances
  // as one); 0 for an empty set. A prefix-reuse caller reads it to tell a live
  // continuation from a history the caller has rewound.
  uint64_t pos() const noexcept;
  bool valid() const noexcept;  // every state's committed buffers exist
  uint64_t pending(size_t index) const noexcept;
  // Identity of the committed device buffers (the handles a captured graph
  // bakes in). False/moved when the set is replaced or a buffer reallocates.
  uint64_t device_signature() const noexcept;
  // Report rows a replayed captured graph advanced in the committed device
  // buffers; the host position twin follows without another device launch.
  void advance_replayed_rows(uint64_t rows) noexcept;

  std::expected<void, std::string> commit(
      size_t index, uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
      const float* qkv, const float* bl, const float* al, int rows,
      float* out);
  std::expected<void, std::string> tentative(
      size_t index, uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
      const float* qkv, const float* bl, const float* al, int rows,
      float* out);
  std::expected<void, std::string> accept(size_t index, uint32_t layer,
                                          uint64_t keep);
  std::expected<void, std::string> accept(size_t index, uint64_t keep);
  void discard(size_t index);
  void reset();

  std::vector<GdnStateSnapshot> save() const;
  std::expected<void, std::string> restore(
      const std::vector<GdnStateSnapshot>& snapshot);
  GdnStateSnapshot save_slot(size_t index) const;
  std::expected<void, std::string> restore_slot(
      size_t index, const GdnStateSnapshot& snapshot);

 private:
  struct Slot {
    StateKind kind = StateKind::Gdn;
    GdnStateDev gdn;
    PleStateDev ple;
    QsaStateDev qsa;
  };
  std::vector<Slot> slots_;
};

// Host checkpoints of a recurrent state set, keyed by the position they follow
// (the design doc's section 11). The store belongs to a session (next to its
// `states`), not to the state set: the device backend may replace the state set
// it runs with, while the checkpoints outlive that. checkpoint() copies the
// committed device state to the host; the store holds what
// SONICBOOM_STATE_CKPT_MB (MiB, default 1024; <= 0 disables) allows, dropping
// the lowest position when a new one does not fit. A position already stored is
// replaced. The rest of the API reads the store: the highest position at or
// below a bound, every position, and the removal of the positions above a bound
// (the abandoned continuation).
class StateCheckpointStoreDev {
 public:
  StateCheckpointStoreDev();

  void checkpoint(const StateSetDev& states, uint64_t position);
  // The same, for a snapshot whose states were copied one block at a time (the
  // layer-major prefill saves each recurrent block's state at a chunk boundary
  // as that block reaches it and assembles the boundary once every block has
  // one). A snapshot already held at the position is replaced.
  void checkpoint_snapshots(std::vector<GdnStateSnapshot> snapshot,
                            uint64_t position);
  void drop_checkpoints_above(uint64_t position);
  bool checkpoint_below(uint64_t bound, uint64_t& position,
                        const std::vector<GdnStateSnapshot>*& snapshot) const;
  std::vector<uint64_t> checkpoint_positions() const;

 private:
  std::map<uint64_t, std::vector<GdnStateSnapshot>> checkpoints_;
  uint64_t checkpoint_bytes_ = 0;
  uint64_t checkpoint_budget_ = 0;
};

} // namespace sonicboom::planner
