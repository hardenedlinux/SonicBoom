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

// The device-resident per-sequence state of a recurrent block
// (planner/gdn_state_dev.h): the host twin's operations over device buffers.

#include <sonicboom/planner/gdn_state_dev.h>

#include "device_allocator.h"
#include "device_pool.h"

#include <sonicboom/nn/cuda_gdn.h>
#include <sonicboom/nn/cuda_qwen4.h>

#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <limits>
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

const float* dev(const hal::Buffer& buf) {
  return reinterpret_cast<const float*>(buf.id);
}

float* dev_mut(const hal::Buffer& buf) {
  return reinterpret_cast<float*>(buf.id);
}

// A HAL view of a device pointer the caller owns; only the id is read.
hal::Buffer view(const float* p, uint64_t bytes) {
  return hal::Buffer{reinterpret_cast<uint64_t>(p), bytes, hal::DeviceId{},
                     hal::MemoryKind::DeviceLocal};
}

// The host checkpoint budget: SONICBOOM_STATE_CKPT_MB in MiB, default 1024.
// <= 0 disables checkpoints; an unparsable value keeps the default.
uint64_t state_ckpt_budget_bytes() {
  constexpr uint64_t kDefaultMiB = 1024;
  const char* e = std::getenv("SONICBOOM_STATE_CKPT_MB");
  if (!e || !*e) return kDefaultMiB << 20;
  char* end = nullptr;
  const long long mib = std::strtoll(e, &end, 10);
  if (end == e || *end != '\0') return kDefaultMiB << 20;
  if (mib <= 0) return 0;
  return uint64_t(mib) << 20;
}

// The host bytes a snapshot holds.
uint64_t snapshot_bytes(const std::vector<GdnStateSnapshot>& snap) {
  uint64_t bytes = 0;
  for (const GdnStateSnapshot& s : snap)
    bytes += (s.hist.size() + s.mem.size() + s.ple_hist.size() +
              s.qsa_pooled.size() + s.qsa_raw.size()) *
                 sizeof(float) +
             s.ple_ids.size() * sizeof(uint64_t);
  return bytes;
}

} // namespace

GdnStateDev::GdnStateDev(const nn::GdnDims& dims) : dims_(dims) {
  alloc_ = std::make_shared<hal::DeviceAllocator>();
  // Recurrent state and its journal, named for the memory ledger.
  device::PurposeScope purpose("gdn");
  const uint64_t C = channels(dims);
  hist_floats_ = dims.kernel > 0 ? uint64_t(dims.kernel - 1) * C : 0;
  mem_floats_ = value_dim(dims) * dims.dim;
  if (hist_floats_ != 0) {
    hist_ = alloc_->allocate(hist_floats_ * sizeof(float));
    if (hist_) alloc_->fill(hist_, 0, hist_floats_ * sizeof(float));
  }
  if (mem_floats_ != 0) {
    mem_ = alloc_->allocate(mem_floats_ * sizeof(float));
    if (mem_) alloc_->fill(mem_, 0, mem_floats_ * sizeof(float));
  }
}

GdnStateDev::~GdnStateDev() {
  if (!alloc_) return;
  for (hal::Buffer* buf : {&hist_, &mem_, &scratch_hist_, &scratch_mem_,
                           &journal_qkv_, &journal_bl_, &journal_al_,
                           &scratch_out_}) {
    if (*buf) alloc_->deallocate(*buf);
    *buf = {};
  }
}

void GdnStateDev::swap(GdnStateDev& other) noexcept {
  std::swap(alloc_, other.alloc_);
  std::swap(dims_, other.dims_);
  std::swap(hist_, other.hist_);
  std::swap(mem_, other.mem_);
  std::swap(hist_floats_, other.hist_floats_);
  std::swap(mem_floats_, other.mem_floats_);
  std::swap(pos_, other.pos_);
  std::swap(scratch_hist_, other.scratch_hist_);
  std::swap(scratch_mem_, other.scratch_mem_);
  std::swap(journal_qkv_, other.journal_qkv_);
  std::swap(journal_bl_, other.journal_bl_);
  std::swap(journal_al_, other.journal_al_);
  std::swap(scratch_out_, other.scratch_out_);
  std::swap(journal_rows_, other.journal_rows_);
  std::swap(journal_weights_, other.journal_weights_);
  std::swap(journal_pos_, other.journal_pos_);
  std::swap(journal_layer_, other.journal_layer_);
  std::swap(pending_, other.pending_);
}

std::expected<void, std::string> GdnStateDev::position_error(
    uint32_t layer, uint64_t pos) const {
  return std::unexpected("gdn_scan: layer " + std::to_string(layer) +
                         " scans from position " + std::to_string(pos) +
                         ", but its state is at position " +
                         std::to_string(pos_));
}

std::expected<void, std::string> GdnStateDev::commit(
    uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
    const float* qkv, const float* bl, const float* al, int rows,
    float* out) {
  if (!valid())
    return std::unexpected("gdn_scan: layer " + std::to_string(layer) +
                           " has no device state (allocation failed)");
  if (pending_ != 0)
    return std::unexpected("gdn_scan: layer " + std::to_string(layer) +
                           " commits while a tentative scan of " +
                           std::to_string(pending_) + " row(s) is pending");
  if (pos != pos_) return position_error(layer, pos);
  if (rows < 0) return std::unexpected(rejected(layer, "row count"));
  if (rows == 0) return {};
  if (!nn::cuda::gdn_scan_dev(dims_, weights, qkv, bl, al, rows, dev(hist_),
                              dev_mut(hist_), dev(mem_), dev_mut(mem_), out))
    return std::unexpected(rejected(layer, "input, state or output size"));
  pos_ += uint64_t(rows);
  return {};
}

bool GdnStateDev::ensure_journal(uint64_t rows) {
  if (journal_rows_ >= rows && journal_qkv_ && journal_bl_ && journal_al_ &&
      scratch_out_)
    return true;
  for (hal::Buffer* buf : {&journal_qkv_, &journal_bl_, &journal_al_,
                           &scratch_out_}) {
    if (*buf) alloc_->deallocate(*buf);
    *buf = {};
  }
  journal_rows_ = 0;
  device::PurposeScope purpose("gdn");
  const uint64_t C = channels(dims_);
  const uint64_t hv = dims_.heads_v;
  journal_qkv_ = alloc_->allocate(rows * C * sizeof(float));
  journal_bl_ = alloc_->allocate(rows * hv * sizeof(float));
  journal_al_ = alloc_->allocate(rows * hv * sizeof(float));
  scratch_out_ = alloc_->allocate(rows * value_dim(dims_) * sizeof(float));
  if (!journal_qkv_ || !journal_bl_ || !journal_al_ || !scratch_out_) {
    for (hal::Buffer* buf : {&journal_qkv_, &journal_bl_, &journal_al_,
                             &scratch_out_}) {
      if (*buf) alloc_->deallocate(*buf);
      *buf = {};
    }
    return false;
  }
  journal_rows_ = rows;
  return true;
}

std::expected<void, std::string> GdnStateDev::tentative(
    uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
    const float* qkv, const float* bl, const float* al, int rows, float* out) {
  if (!valid())
    return std::unexpected("gdn_scan: layer " + std::to_string(layer) +
                           " has no device state (allocation failed)");
  if (pending_ != 0)
    return std::unexpected("gdn_scan: layer " + std::to_string(layer) +
                           " starts a tentative scan while a tentative scan "
                           "of " +
                           std::to_string(pending_) + " row(s) is pending");
  if (pos != pos_) return position_error(layer, pos);
  if (rows < 0) return std::unexpected(rejected(layer, "row count"));
  if (rows == 0) return {};

  // The tentative scan reads the committed state and writes scratch.
  device::PurposeScope purpose("gdn");
  const uint64_t hist_bytes = hist_floats_ * sizeof(float);
  const uint64_t mem_bytes = mem_floats_ * sizeof(float);
  if (!scratch_hist_)
    scratch_hist_ = alloc_->allocate(hist_bytes);
  if (!scratch_mem_) scratch_mem_ = alloc_->allocate(mem_bytes);
  if ((hist_bytes != 0 && !scratch_hist_) ||
      (mem_bytes != 0 && !scratch_mem_))
    return std::unexpected(rejected(layer, "scratch allocation"));
  if ((hist_bytes != 0 &&
       !alloc_->device_copy(scratch_hist_, hist_, hist_bytes)) ||
      (mem_bytes != 0 && !alloc_->device_copy(scratch_mem_, mem_, mem_bytes)))
    return std::unexpected(rejected(layer, "scratch copy"));

  const uint64_t C = channels(dims_);
  const uint64_t hv = dims_.heads_v;
  if (!ensure_journal(uint64_t(rows)))
    return std::unexpected(rejected(layer, "journal allocation"));
  if (!alloc_->device_copy(journal_qkv_, view(qkv, rows * C * sizeof(float)),
                           rows * C * sizeof(float)) ||
      !alloc_->device_copy(journal_bl_, view(bl, rows * hv * sizeof(float)),
                           rows * hv * sizeof(float)) ||
      !alloc_->device_copy(journal_al_, view(al, rows * hv * sizeof(float)),
                           rows * hv * sizeof(float)))
    return std::unexpected(rejected(layer, "journal copy"));

  if (!nn::cuda::gdn_scan_dev(dims_, weights, qkv, bl, al, rows, dev(hist_),
                              dev_mut(scratch_hist_), dev(mem_),
                              dev_mut(scratch_mem_), out))
    return std::unexpected(rejected(layer, "input, state or output size"));

  journal_weights_ = weights;
  journal_pos_ = pos_;
  journal_layer_ = layer;
  pending_ = uint64_t(rows);
  return {};
}

std::expected<void, std::string> GdnStateDev::accept(uint32_t layer,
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
    const int n = int(keep);
    if (!nn::cuda::gdn_scan_dev(dims_, journal_weights_, dev(journal_qkv_),
                                dev(journal_bl_), dev(journal_al_), n,
                                dev(hist_), dev_mut(hist_), dev(mem_),
                                dev_mut(mem_), dev_mut(scratch_out_)))
      return std::unexpected(rejected(layer, "journal rows"));
  }
  pos_ = journal_pos_ + keep;
  pending_ = 0;
  return {};
}

void GdnStateDev::discard() noexcept { pending_ = 0; }

void GdnStateDev::reset() {
  pending_ = 0;
  pos_ = 0;
  if (!valid() || !alloc_) return;
  alloc_->fill(hist_, 0, hist_floats_ * sizeof(float));
  alloc_->fill(mem_, 0, mem_floats_ * sizeof(float));
}

GdnStateSnapshot GdnStateDev::save() const {
  GdnStateSnapshot snapshot;
  snapshot.pos = pos_;
  if (!valid() || !alloc_) return snapshot;
  snapshot.hist.resize(hist_floats_);
  snapshot.mem.resize(mem_floats_);
  if (hist_floats_ != 0 &&
      !alloc_->copy_from_device(snapshot.hist.data(), hist_,
                                hist_floats_ * sizeof(float))) {
    snapshot.hist.clear();
    snapshot.mem.clear();
    return snapshot;
  }
  if (mem_floats_ != 0 &&
      !alloc_->copy_from_device(snapshot.mem.data(), mem_,
                                mem_floats_ * sizeof(float))) {
    snapshot.hist.clear();
    snapshot.mem.clear();
  }
  return snapshot;
}

std::expected<void, std::string> GdnStateDev::restore(
    const GdnStateSnapshot& snapshot) {
  if (snapshot.hist.size() != hist_floats_ ||
      snapshot.mem.size() != mem_floats_)
    return std::unexpected(
        "gdn_restore: snapshot size does not match the state's geometry (" +
        std::to_string(snapshot.hist.size()) + " histogram and " +
        std::to_string(snapshot.mem.size()) + " memory floats, expected " +
        std::to_string(hist_floats_) + " and " + std::to_string(mem_floats_) +
        ")");
  if (!valid() || !alloc_)
    return std::unexpected(
        "gdn_restore: the device state has no buffers (allocation failed)");
  if ((hist_floats_ != 0 &&
       !alloc_->copy_to_device(hist_, snapshot.hist.data(),
                               hist_floats_ * sizeof(float))) ||
      (mem_floats_ != 0 &&
       !alloc_->copy_to_device(mem_, snapshot.mem.data(),
                               mem_floats_ * sizeof(float))))
    return std::unexpected("gdn_restore: the copy to the device failed");
  pos_ = snapshot.pos;
  pending_ = 0;
  return {};
}

PleStateDev::PleStateDev(const PleDims& dims) : dims_(dims) {
  alloc_ = std::make_shared<hal::DeviceAllocator>();
  device::PurposeScope purpose("ple");
  hist_floats_ = uint64_t(dims.hist_rows()) * dims.channels;
  ids_count_ = dims.prev_ids;
  if (hist_floats_ != 0) {
    hist_ = alloc_->allocate(hist_floats_ * sizeof(float));
    if (hist_) alloc_->fill(hist_, 0, hist_floats_ * sizeof(float));
  }
  if (ids_count_ != 0) {
    ids_ = alloc_->allocate(ids_count_ * sizeof(uint32_t));
    if (ids_) {
      std::vector<uint32_t> eos(ids_count_, static_cast<uint32_t>(dims.eos));
      alloc_->copy_to_device(ids_, eos.data(), ids_count_ * sizeof(uint32_t));
    }
  }
}

PleStateDev::~PleStateDev() {
  if (!alloc_) return;
  for (hal::Buffer* buf : {&hist_, &ids_, &saved_hist_, &journal_norm_}) {
    if (*buf) alloc_->deallocate(*buf);
    *buf = {};
  }
}

void PleStateDev::swap(PleStateDev& other) noexcept {
  std::swap(alloc_, other.alloc_);
  std::swap(dims_, other.dims_);
  std::swap(hist_, other.hist_);
  std::swap(ids_, other.ids_);
  std::swap(hist_floats_, other.hist_floats_);
  std::swap(ids_count_, other.ids_count_);
  std::swap(pos_, other.pos_);
  std::swap(saved_hist_, other.saved_hist_);
  std::swap(saved_ids_host_, other.saved_ids_host_);
  std::swap(journal_norm_, other.journal_norm_);
  std::swap(journal_rows_, other.journal_rows_);
  std::swap(journal_tokens_, other.journal_tokens_);
  std::swap(journal_pos_, other.journal_pos_);
  std::swap(journal_layer_, other.journal_layer_);
  std::swap(pending_, other.pending_);
}

std::expected<void, std::string> PleStateDev::commit(uint32_t layer,
                                                     uint64_t pos,
                                                     uint64_t rows) {
  if (!valid())
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " has no device state (allocation failed)");
  if (pos != pos_)
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " runs from position " + std::to_string(pos) +
                           ", but its state is at position " +
                           std::to_string(pos_));
  pos_ += rows;
  return {};
}

std::expected<void, std::string> PleStateDev::begin_tentative(
    uint32_t layer, uint64_t pos, uint64_t rows) {
  if (!valid())
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " has no device state (allocation failed)");
  if (pending_ != 0)
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " starts a tentative batch while a batch of " +
                           std::to_string(pending_) + " row(s) is pending");
  if (pos != pos_)
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " runs from position " + std::to_string(pos) +
                           ", but its state is at position " +
                           std::to_string(pos_));
  if (rows == 0) return {};
  if (hist_floats_ != 0) {
    device::PurposeScope purpose("ple");
    if (!saved_hist_) saved_hist_ = alloc_->allocate(hist_floats_ * sizeof(float));
    if (!saved_hist_ ||
        !alloc_->device_copy(saved_hist_, hist_,
                             hist_floats_ * sizeof(float)))
      return std::unexpected("ple_state: layer " + std::to_string(layer) +
                             " could not back up its history");
  }
  if (ids_count_ != 0) {
    saved_ids_host_.resize(ids_count_);
    if (!alloc_->copy_from_device(saved_ids_host_.data(), ids_,
                                  ids_count_ * sizeof(uint32_t)))
      return std::unexpected("ple_state: layer " + std::to_string(layer) +
                             " could not back up its ids");
  }
  journal_layer_ = layer;
  journal_pos_ = pos_;
  pending_ = rows;
  return {};
}

std::expected<void, std::string> PleStateDev::journal(
    uint32_t layer, uint64_t pos, uint64_t rows,
    const float* normalized_device, const uint64_t* tokens_host) {
  if (pending_ == 0 || pos != journal_pos_ || rows != pending_)
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " journal does not match its pending batch");
  if (!normalized_device || !tokens_host)
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " journal has no rows");
  const uint64_t norm_floats = rows * dims_.channels;
  if (hist_floats_ != 0) {
    if (journal_rows_ < rows || !journal_norm_) {
      if (journal_norm_) alloc_->deallocate(journal_norm_);
      journal_norm_ = {};
      journal_rows_ = 0;
      device::PurposeScope purpose("ple");
      journal_norm_ = alloc_->allocate(norm_floats * sizeof(float));
      if (!journal_norm_)
        return std::unexpected("ple_state: layer " + std::to_string(layer) +
                               " journal allocation failed");
      journal_rows_ = rows;
    }
    if (!alloc_->device_copy(journal_norm_,
                             view(normalized_device,
                                  norm_floats * sizeof(float)),
                             norm_floats * sizeof(float)))
      return std::unexpected("ple_state: layer " + std::to_string(layer) +
                             " journal copy failed");
  }
  journal_tokens_.resize(rows);
  for (uint64_t r = 0; r < rows; ++r)
    journal_tokens_[r] = static_cast<uint32_t>(tokens_host[r]);
  return {};
}

std::expected<void, std::string> PleStateDev::accept(uint32_t layer,
                                                     uint64_t keep) {
  if (pending_ == 0)
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " has no pending tentative batch");
  if (keep == 0 || keep > pending_)
    return std::unexpected("ple_state: layer " + std::to_string(layer) +
                           " accepts " + std::to_string(keep) +
                           " row(s) of a tentative batch of " +
                           std::to_string(pending_));
  if (keep != pending_) {
    // The committed buffers hold the whole batch: restore the backup, then
    // replay the accepted prefix (the kernel's result for a prefix is the same
    // as the in-place update's first `keep` rows).
    if (hist_floats_ != 0) {
      if (!saved_hist_ ||
          !alloc_->device_copy(hist_, saved_hist_,
                               hist_floats_ * sizeof(float)) ||
          !nn::cuda::ple_hist_update_dev(
              dev_mut(hist_), dev(journal_norm_), int(keep),
              int(dims_.hist_rows()), int(dims_.channels)))
        return std::unexpected("ple_state: layer " + std::to_string(layer) +
                               " could not replay its history update");
    }
    if (ids_count_ != 0) {
      // The predecessor ids after the accepted prefix: the last prev_ids of
      // (saved ids ++ accepted tokens).
      std::vector<uint32_t> next(ids_count_);
      for (uint64_t i = 0; i < ids_count_; ++i) {
        const uint64_t src = i + keep;
        next[size_t(i)] = src < ids_count_
                              ? saved_ids_host_[size_t(src)]
                              : journal_tokens_[size_t(src - ids_count_)];
      }
      if (!alloc_->copy_to_device(ids_, next.data(),
                                  ids_count_ * sizeof(uint32_t)))
        return std::unexpected("ple_state: layer " + std::to_string(layer) +
                               " could not replay its predecessor ids");
    }
  }
  pos_ = journal_pos_ + keep;
  pending_ = 0;
  return {};
}

void PleStateDev::discard() noexcept {
  if (pending_ == 0) return;
  if (alloc_ && hist_floats_ != 0 && saved_hist_)
    alloc_->device_copy(hist_, saved_hist_, hist_floats_ * sizeof(float));
  if (alloc_ && ids_count_ != 0 && saved_ids_host_.size() == ids_count_)
    alloc_->copy_to_device(ids_, saved_ids_host_.data(),
                           ids_count_ * sizeof(uint32_t));
  pending_ = 0;
}

void PleStateDev::reset() {
  pending_ = 0;
  pos_ = 0;
  if (!alloc_) return;
  if (hist_floats_ != 0) alloc_->fill(hist_, 0, hist_floats_ * sizeof(float));
  if (ids_count_ != 0) {
    std::vector<uint32_t> eos(ids_count_, static_cast<uint32_t>(dims_.eos));
    alloc_->copy_to_device(ids_, eos.data(), ids_count_ * sizeof(uint32_t));
  }
}

GdnStateSnapshot PleStateDev::save() const {
  GdnStateSnapshot snapshot;
  snapshot.pos = pos_;
  if (!valid() || !alloc_) return snapshot;
  snapshot.ple_hist.resize(hist_floats_);
  snapshot.ple_ids.resize(ids_count_);
  if (hist_floats_ != 0 &&
      !alloc_->copy_from_device(snapshot.ple_hist.data(), hist_,
                                hist_floats_ * sizeof(float))) {
    snapshot.ple_hist.clear();
    snapshot.ple_ids.clear();
    return snapshot;
  }
  if (ids_count_ != 0) {
    std::vector<uint32_t> ids(ids_count_);
    if (!alloc_->copy_from_device(ids.data(), ids_,
                                  ids_count_ * sizeof(uint32_t))) {
      snapshot.ple_hist.clear();
      snapshot.ple_ids.clear();
      return snapshot;
    }
    for (size_t i = 0; i < ids.size(); ++i) snapshot.ple_ids[i] = ids[i];
  }
  return snapshot;
}

std::expected<void, std::string> PleStateDev::restore(
    const GdnStateSnapshot& snapshot) {
  if (snapshot.ple_hist.size() != hist_floats_ ||
      snapshot.ple_ids.size() != ids_count_)
    return std::unexpected(
        "ple_restore: snapshot size does not match the state's geometry (" +
        std::to_string(snapshot.ple_hist.size()) + " history floats and " +
        std::to_string(snapshot.ple_ids.size()) + " ids, expected " +
        std::to_string(hist_floats_) + " and " + std::to_string(ids_count_) +
        ")");
  if (!valid() || !alloc_)
    return std::unexpected(
        "ple_restore: the device state has no buffers (allocation failed)");
  std::vector<uint32_t> ids(ids_count_);
  for (size_t i = 0; i < ids.size(); ++i)
    ids[i] = static_cast<uint32_t>(snapshot.ple_ids[i]);
  if ((hist_floats_ != 0 &&
       !alloc_->copy_to_device(hist_, snapshot.ple_hist.data(),
                               hist_floats_ * sizeof(float))) ||
      (ids_count_ != 0 &&
       !alloc_->copy_to_device(ids_, ids.data(),
                               ids_count_ * sizeof(uint32_t))))
    return std::unexpected("ple_restore: the copy to the device failed");
  pos_ = snapshot.pos;
  pending_ = 0;
  return {};
}

QsaStateDev::QsaStateDev(const QsaDims& dims) : dims_(dims) {
  alloc_ = std::make_shared<hal::DeviceAllocator>();
  device::PurposeScope purpose("qsa");
  pooled_floats_ = dims.max_pools() * dims.key_length;
  raw_floats_ = uint64_t(dims.pool) * dims.key_length;
  if (pooled_floats_ != 0) {
    pooled_ = alloc_->allocate(pooled_floats_ * sizeof(float));
    if (pooled_) alloc_->fill(pooled_, 0, pooled_floats_ * sizeof(float));
  }
  if (raw_floats_ != 0) {
    raw_ = alloc_->allocate(raw_floats_ * sizeof(float));
    if (raw_) alloc_->fill(raw_, 0, raw_floats_ * sizeof(float));
  }
}

QsaStateDev::~QsaStateDev() {
  if (!alloc_) return;
  for (hal::Buffer* buf : {&pooled_, &raw_, &saved_raw_, &journal_kraw_}) {
    if (*buf) alloc_->deallocate(*buf);
    *buf = {};
  }
}

void QsaStateDev::swap(QsaStateDev& other) noexcept {
  std::swap(alloc_, other.alloc_);
  std::swap(dims_, other.dims_);
  std::swap(pooled_, other.pooled_);
  std::swap(raw_, other.raw_);
  std::swap(pooled_floats_, other.pooled_floats_);
  std::swap(raw_floats_, other.raw_floats_);
  std::swap(pos_, other.pos_);
  std::swap(saved_raw_, other.saved_raw_);
  std::swap(journal_kraw_, other.journal_kraw_);
  std::swap(journal_rows_, other.journal_rows_);
  std::swap(journal_k_norm_, other.journal_k_norm_);
  std::swap(journal_eps_, other.journal_eps_);
  std::swap(journal_rope_base_, other.journal_rope_base_);
  std::swap(journal_rot_dims_, other.journal_rot_dims_);
  std::swap(journal_pos_, other.journal_pos_);
  std::swap(journal_layer_, other.journal_layer_);
  std::swap(pending_, other.pending_);
  std::swap(marked_, other.marked_);
  std::swap(mark_pos_, other.mark_pos_);
}

std::expected<void, std::string> QsaStateDev::commit(uint32_t layer,
                                                     uint64_t pos,
                                                     uint64_t rows) {
  if (!valid())
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " has no device state (allocation failed)");
  if (pos != pos_)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " runs from position " + std::to_string(pos) +
                           ", but its state is at position " +
                           std::to_string(pos_));
  pos_ += rows;
  return {};
}

std::expected<void, std::string> QsaStateDev::begin_tentative(
    uint32_t layer, uint64_t pos, uint64_t rows) {
  if (!valid())
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " has no device state (allocation failed)");
  if (pending_ != 0)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " starts a tentative batch while a batch of " +
                           std::to_string(pending_) + " row(s) is pending");
  if (pos != pos_)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " runs from position " + std::to_string(pos) +
                           ", but its state is at position " +
                           std::to_string(pos_));
  if (rows == 0) return {};
  if (raw_floats_ != 0) {
    device::PurposeScope purpose("qsa");
    if (!saved_raw_) saved_raw_ = alloc_->allocate(raw_floats_ * sizeof(float));
    if (!saved_raw_ ||
        !alloc_->device_copy(saved_raw_, raw_, raw_floats_ * sizeof(float)))
      return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                             " could not back up its raw ring");
  }
  journal_layer_ = layer;
  journal_pos_ = pos_;
  pending_ = rows;
  return {};
}

std::expected<void, std::string> QsaStateDev::journal(
    uint32_t layer, uint64_t pos, uint64_t rows, const float* k_raw_device,
    std::span<const float> k_norm, float eps, float rope_base, int rot_dims) {
  if (pending_ == 0 || pos != journal_pos_ || rows != pending_)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " journal does not match its pending batch");
  const uint64_t kl = dims_.key_length;
  if (!k_raw_device || k_norm.size() < kl)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " journal inputs are incomplete");
  const uint64_t bytes = rows * kl * sizeof(float);
  if (journal_rows_ < rows || !journal_kraw_) {
    if (journal_kraw_) alloc_->deallocate(journal_kraw_);
    journal_kraw_ = {};
    journal_rows_ = 0;
    device::PurposeScope purpose("qsa");
    journal_kraw_ = alloc_->allocate(bytes);
    if (!journal_kraw_)
      return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                             " journal allocation failed");
    journal_rows_ = rows;
  }
  if (!alloc_->device_copy(journal_kraw_, view(k_raw_device, bytes), bytes))
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " journal copy failed");
  journal_k_norm_.assign(k_norm.begin(), k_norm.begin() + ptrdiff_t(kl));
  journal_eps_ = eps;
  journal_rope_base_ = rope_base;
  journal_rot_dims_ = rot_dims;
  return {};
}

std::expected<void, std::string> QsaStateDev::accept(uint32_t layer,
                                                     uint64_t keep) {
  if (pending_ == 0)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " has no pending tentative batch");
  if (keep == 0 || keep > pending_)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " accepts " + std::to_string(keep) +
                           " row(s) of a tentative batch of " +
                           std::to_string(pending_));
  if (keep != pending_) {
    // The committed buffers hold the whole batch: restore the raw ring, then
    // replay the pool update over the accepted prefix. The pooled entries past
    // the new position are never selected (selection bounds by position).
    if (raw_floats_ != 0 &&
        (!saved_raw_ ||
         !alloc_->device_copy(raw_, saved_raw_, raw_floats_ * sizeof(float))))
      return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                             " could not restore its raw ring");
    if (!nn::cuda::qsa_pool_update_dev(
            dev(journal_kraw_), dev_mut(raw_), dev_mut(pooled_),
            std::span<const float>(journal_k_norm_), journal_eps_,
            journal_pos_, int(keep), int(dims_.key_length), int(dims_.pool),
            int(dims_.max_pools()), journal_rope_base_, journal_rot_dims_))
      return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                             " could not replay its pool update");
  }
  pos_ = journal_pos_ + keep;
  pending_ = 0;
  return {};
}

void QsaStateDev::discard() noexcept {
  if (pending_ == 0) return;
  if (alloc_ && raw_floats_ != 0 && saved_raw_)
    alloc_->device_copy(raw_, saved_raw_, raw_floats_ * sizeof(float));
  pending_ = 0;
}

std::expected<void, std::string> QsaStateDev::mark(uint32_t layer) {
  if (!valid())
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " has no device state (allocation failed)");
  if (pending_ != 0)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " marks while a batch of " +
                           std::to_string(pending_) + " row(s) is pending");
  if (marked_)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " is already marked at position " +
                           std::to_string(mark_pos_));
  if (raw_floats_ != 0) {
    device::PurposeScope purpose("qsa");
    if (!saved_raw_) saved_raw_ = alloc_->allocate(raw_floats_ * sizeof(float));
    if (!saved_raw_ ||
        !alloc_->device_copy(saved_raw_, raw_, raw_floats_ * sizeof(float)))
      return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                             " could not back up its raw ring");
  }
  mark_pos_ = pos_;
  marked_ = true;
  return {};
}

std::expected<void, std::string> QsaStateDev::rewind(uint32_t layer,
                                                     uint64_t keep) {
  if (!valid())
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " has no device state (allocation failed)");
  if (!marked_)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " rewinds without a mark");
  if (keep != 0)
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " rewinds to the mark only (keep=" +
                           std::to_string(keep) + ")");
  if (raw_floats_ != 0 &&
      (!saved_raw_ ||
       !alloc_->device_copy(raw_, saved_raw_, raw_floats_ * sizeof(float))))
    return std::unexpected("qsa_state: layer " + std::to_string(layer) +
                           " could not restore its raw ring");
  pos_ = mark_pos_;
  marked_ = false;
  return {};
}

void QsaStateDev::reset() {
  pending_ = 0;
  pos_ = 0;
  marked_ = false;
  mark_pos_ = 0;
  if (!alloc_) return;
  if (pooled_floats_ != 0)
    alloc_->fill(pooled_, 0, pooled_floats_ * sizeof(float));
  if (raw_floats_ != 0) alloc_->fill(raw_, 0, raw_floats_ * sizeof(float));
}

GdnStateSnapshot QsaStateDev::save() const {
  GdnStateSnapshot snapshot;
  snapshot.pos = pos_;
  if (!valid() || !alloc_ || dims_.pool == 0) return snapshot;
  const uint64_t kl = dims_.key_length;
  const uint64_t pool_rows =
      std::min<uint64_t>(pos_ / dims_.pool, dims_.max_pools());
  const uint64_t pending = pos_ % dims_.pool;
  const uint64_t pooled_n = pool_rows * kl;
  const uint64_t raw_n = pending * kl;
  snapshot.qsa_pooled.resize(pooled_n);
  snapshot.qsa_raw.resize(raw_n);
  if (pooled_n != 0 &&
      !alloc_->copy_from_device(snapshot.qsa_pooled.data(), pooled_,
                                pooled_n * sizeof(float))) {
    snapshot.qsa_pooled.clear();
    snapshot.qsa_raw.clear();
    return snapshot;
  }
  if (raw_n != 0 &&
      !alloc_->copy_from_device(snapshot.qsa_raw.data(), raw_,
                                raw_n * sizeof(float))) {
    snapshot.qsa_pooled.clear();
    snapshot.qsa_raw.clear();
  }
  return snapshot;
}

std::expected<void, std::string> QsaStateDev::restore(
    const GdnStateSnapshot& snapshot) {
  if (dims_.pool == 0)
    return std::unexpected("qsa_restore: the state has no pool geometry");
  const uint64_t kl = dims_.key_length;
  const uint64_t pool_rows =
      std::min<uint64_t>(snapshot.pos / dims_.pool, dims_.max_pools());
  const uint64_t pending = snapshot.pos % dims_.pool;
  if (snapshot.qsa_pooled.size() != pool_rows * kl ||
      snapshot.qsa_raw.size() != pending * kl)
    return std::unexpected(
        "qsa_restore: snapshot size does not match the state's position (" +
        std::to_string(snapshot.qsa_pooled.size()) + " pooled and " +
        std::to_string(snapshot.qsa_raw.size()) + " raw floats, expected " +
        std::to_string(pool_rows * kl) + " and " +
        std::to_string(pending * kl) + ")");
  if (!valid() || !alloc_)
    return std::unexpected(
        "qsa_restore: the device state has no buffers (allocation failed)");
  if (pooled_floats_ != 0) alloc_->fill(pooled_, 0, pooled_floats_ * sizeof(float));
  if (raw_floats_ != 0) alloc_->fill(raw_, 0, raw_floats_ * sizeof(float));
  if ((!snapshot.qsa_pooled.empty() &&
       !alloc_->copy_to_device(pooled_, snapshot.qsa_pooled.data(),
                               snapshot.qsa_pooled.size() * sizeof(float))) ||
      (!snapshot.qsa_raw.empty() &&
       !alloc_->copy_to_device(raw_, snapshot.qsa_raw.data(),
                               snapshot.qsa_raw.size() * sizeof(float))))
    return std::unexpected("qsa_restore: the copy to the device failed");
  pos_ = snapshot.pos;
  pending_ = 0;
  marked_ = false;
  mark_pos_ = 0;
  return {};
}

MtpHiddenDev::MtpHiddenDev(uint64_t hc_dim, uint64_t capacity) {
  if (hc_dim == 0 || capacity == 0) return;
  hc_dim_ = hc_dim;
  capacity_ = capacity;
  row_bytes_ = hc_dim * sizeof(float);
  rows_bytes_ = capacity * row_bytes_;
  device::PurposeScope purpose("mtp");
  const uint64_t p = device::acquire_fresh(row_bytes_);
  const uint64_t h = device::acquire_fresh(rows_bytes_);
  const uint64_t c = device::acquire_fresh(rows_bytes_);
  if (p)
    pending_ = hal::Buffer{p, row_bytes_, hal::DeviceId{0},
                           hal::MemoryKind::DeviceLocal};
  if (h)
    hin_ = hal::Buffer{h, rows_bytes_, hal::DeviceId{0},
                       hal::MemoryKind::DeviceLocal};
  if (c)
    hcap_ = hal::Buffer{c, rows_bytes_, hal::DeviceId{0},
                        hal::MemoryKind::DeviceLocal};
  if (!valid()) {
    if (p) device::release(p, row_bytes_);
    if (h) device::release(h, rows_bytes_);
    if (c) device::release(c, rows_bytes_);
    pending_ = {};
    hin_ = {};
    hcap_ = {};
    hc_dim_ = 0;
    capacity_ = 0;
    row_bytes_ = 0;
    rows_bytes_ = 0;
    return;
  }
  zero();
}

MtpHiddenDev::~MtpHiddenDev() {
  if (!hc_dim_) return;
  if (pending_) device::release(pending_.id, row_bytes_);
  if (hin_) device::release(hin_.id, rows_bytes_);
  if (hcap_) device::release(hcap_.id, rows_bytes_);
  pending_ = {};
  hin_ = {};
  hcap_ = {};
}

void MtpHiddenDev::swap(MtpHiddenDev& other) noexcept {
  std::swap(hc_dim_, other.hc_dim_);
  std::swap(capacity_, other.capacity_);
  std::swap(row_bytes_, other.row_bytes_);
  std::swap(rows_bytes_, other.rows_bytes_);
  std::swap(pending_, other.pending_);
  std::swap(hin_, other.hin_);
  std::swap(hcap_, other.hcap_);
}

void MtpHiddenDev::zero() {
  if (!valid()) return;
  device::memset_device(pending_.id, 0, row_bytes_);
  device::memset_device(hin_.id, 0, rows_bytes_);
  device::memset_device(hcap_.id, 0, rows_bytes_);
}

std::expected<void, std::string> MtpHiddenDev::copy_rows(
    hal::Buffer& dst, uint64_t dst_row, const float* src_device,
    uint64_t rows) {
  if (!valid() || !src_device)
    return std::unexpected("mtp_hidden: the device buffers are not allocated");
  if (rows == 0) return {};
  if (dst_row > capacity_ || rows > capacity_ - dst_row)
    return std::unexpected("mtp_hidden: row range out of bounds");
  const uint64_t bytes = rows * row_bytes_;
  if (!device::device_copy(reinterpret_cast<uint64_t>(src_device),
                           dst.id + dst_row * row_bytes_, bytes))
    return std::unexpected("mtp_hidden: the device copy failed");
  return {};
}

std::expected<void, std::string> MtpHiddenDev::copy_pending_to_hin() {
  if (!valid())
    return std::unexpected("mtp_hidden: the device buffers are not allocated");
  if (!device::device_copy(pending_.id, hin_.id, row_bytes_))
    return std::unexpected("mtp_hidden: the device copy failed");
  return {};
}

std::expected<void, std::string> MtpHiddenDev::copy_hcap_to_hin(
    uint64_t dst_row, uint64_t src_row, uint64_t rows) {
  if (!valid())
    return std::unexpected("mtp_hidden: the device buffers are not allocated");
  if (rows == 0) return {};
  if (src_row > capacity_ || rows > capacity_ - src_row ||
      dst_row > capacity_ || rows > capacity_ - dst_row)
    return std::unexpected("mtp_hidden: row range out of bounds");
  const uint64_t bytes = rows * row_bytes_;
  if (!device::device_copy(hcap_.id + src_row * row_bytes_,
                           hin_.id + dst_row * row_bytes_, bytes))
    return std::unexpected("mtp_hidden: the device copy failed");
  return {};
}

std::expected<void, std::string> MtpHiddenDev::copy_hcap_to_pending(
    uint64_t src_row) {
  if (!valid())
    return std::unexpected("mtp_hidden: the device buffers are not allocated");
  if (src_row >= capacity_)
    return std::unexpected("mtp_hidden: row range out of bounds");
  if (!device::device_copy(hcap_.id + src_row * row_bytes_, pending_.id,
                           row_bytes_))
    return std::unexpected("mtp_hidden: the device copy failed");
  return {};
}

std::expected<void, std::string> MtpHiddenDev::copy_device_to_hcap(
    uint64_t dst_row, const float* src_device, uint64_t rows) {
  return copy_rows(hcap_, dst_row, src_device, rows);
}

std::expected<void, std::string> MtpHiddenDev::copy_device_to_hin(
    uint64_t dst_row, const float* src_device, uint64_t rows) {
  return copy_rows(hin_, dst_row, src_device, rows);
}

std::expected<void, std::string> MtpHiddenDev::copy_device_to_pending(
    const float* src_device) {
  if (!valid() || !src_device)
    return std::unexpected("mtp_hidden: the device buffers are not allocated");
  if (!device::device_copy(reinterpret_cast<uint64_t>(src_device),
                           pending_.id, row_bytes_))
    return std::unexpected("mtp_hidden: the device copy failed");
  return {};
}

StateSetDev::StateSetDev(std::vector<nn::GdnDims> dims) {
  slots_.reserve(dims.size());
  for (const nn::GdnDims& d : dims) {
    Slot slot;
    slot.kind = StateKind::Gdn;
    slot.gdn = GdnStateDev(d);
    slots_.push_back(std::move(slot));
  }
}

StateSetDev::StateSetDev(std::vector<StateDims> dims) {
  slots_.reserve(dims.size());
  for (const StateDims& d : dims) {
    Slot slot;
    slot.kind = d.kind;
    if (d.kind == StateKind::Gdn) slot.gdn = GdnStateDev(d.gdn);
    else if (d.kind == StateKind::Ple) slot.ple = PleStateDev(d.ple);
    else slot.qsa = QsaStateDev(d.qsa);
    slots_.push_back(std::move(slot));
  }
}

uint64_t StateSetDev::pos() const noexcept {
  if (slots_.empty()) return 0;
  const Slot& s = slots_.front();
  if (s.kind == StateKind::Gdn) return s.gdn.pos();
  if (s.kind == StateKind::Ple) return s.ple.pos();
  return s.qsa.pos();
}

bool StateSetDev::valid() const noexcept {
  for (const Slot& s : slots_) {
    if (s.kind == StateKind::Gdn) {
      if (!s.gdn.valid()) return false;
    } else if (s.kind == StateKind::Ple) {
      if (!s.ple.valid()) return false;
    } else if (!s.qsa.valid()) {
      return false;
    }
  }
  return true;
}

uint64_t StateSetDev::pending(size_t index) const noexcept {
  const Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.pending();
  if (s.kind == StateKind::Ple) return s.ple.pending();
  return s.qsa.pending();
}

uint64_t StateSetDev::device_signature() const noexcept {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&h](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  mix(slots_.size());
  for (const Slot& s : slots_) {
    if (s.kind == StateKind::Gdn) {
      mix(1);
      mix(s.gdn.dims().heads_k);
      mix(s.gdn.dims().heads_v);
      mix(s.gdn.dims().dim);
      mix(s.gdn.dims().kernel);
      mix(s.gdn.hist_buf().id);
      mix(s.gdn.mem_buf().id);
    } else if (s.kind == StateKind::Ple) {
      mix(2);
      mix(s.ple.hist_buf().id);
      mix(s.ple.ids_buf().id);
      mix(s.ple.hist_floats());
      mix(s.ple.ids_count());
    } else {
      mix(3);
      mix(s.qsa.pooled_buf().id);
      mix(s.qsa.raw_buf().id);
      mix(s.qsa.pooled_floats());
      mix(s.qsa.raw_floats());
    }
  }
  return h;
}

void StateSetDev::advance_replayed_rows(uint64_t rows) noexcept {
  for (Slot& s : slots_) {
    if (s.kind == StateKind::Gdn) s.gdn.advance_replayed(rows);
    else if (s.kind == StateKind::Ple) s.ple.advance_replayed(rows);
    else s.qsa.advance_replayed(rows);
  }
}

std::expected<void, std::string> StateSetDev::commit(
    size_t index, uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
    const float* qkv, const float* bl, const float* al, int rows,
    float* out) {
  Slot& s = slots_[index];
  if (s.kind != StateKind::Gdn)
    return std::unexpected("gdn_scan: state slot " + std::to_string(index) +
                           " is not a GDN state");
  return s.gdn.commit(layer, pos, weights, qkv, bl, al, rows, out);
}

std::expected<void, std::string> StateSetDev::tentative(
    size_t index, uint32_t layer, uint64_t pos, const nn::GdnWeights& weights,
    const float* qkv, const float* bl, const float* al, int rows, float* out) {
  Slot& s = slots_[index];
  if (s.kind != StateKind::Gdn)
    return std::unexpected("gdn_scan: state slot " + std::to_string(index) +
                           " is not a GDN state");
  return s.gdn.tentative(layer, pos, weights, qkv, bl, al, rows, out);
}

std::expected<void, std::string> StateSetDev::accept(size_t index,
                                                     uint32_t layer,
                                                     uint64_t keep) {
  Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.accept(layer, keep);
  if (s.kind == StateKind::Ple) return s.ple.accept(layer, keep);
  return s.qsa.accept(layer, keep);
}

std::expected<void, std::string> StateSetDev::accept(size_t index,
                                                     uint64_t keep) {
  Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.accept(keep);
  if (s.kind == StateKind::Ple) return s.ple.accept(keep);
  return s.qsa.accept(keep);
}

void StateSetDev::discard(size_t index) {
  Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) s.gdn.discard();
  else if (s.kind == StateKind::Ple) s.ple.discard();
  else s.qsa.discard();
}

void StateSetDev::reset() {
  for (Slot& s : slots_) {
    if (s.kind == StateKind::Gdn) s.gdn.reset();
    else if (s.kind == StateKind::Ple) s.ple.reset();
    else s.qsa.reset();
  }
}

GdnStateSnapshot StateSetDev::save_slot(size_t index) const {
  const Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.save();
  if (s.kind == StateKind::Ple) return s.ple.save();
  return s.qsa.save();
}

std::expected<void, std::string> StateSetDev::restore_slot(
    size_t index, const GdnStateSnapshot& snapshot) {
  Slot& s = slots_[index];
  if (s.kind == StateKind::Gdn) return s.gdn.restore(snapshot);
  if (s.kind == StateKind::Ple) return s.ple.restore(snapshot);
  return s.qsa.restore(snapshot);
}

std::vector<GdnStateSnapshot> StateSetDev::save() const {
  std::vector<GdnStateSnapshot> out;
  out.reserve(slots_.size());
  for (size_t i = 0; i < slots_.size(); ++i) out.push_back(save_slot(i));
  return out;
}

std::expected<void, std::string> StateSetDev::restore(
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

StateCheckpointStoreDev::StateCheckpointStoreDev()
    : checkpoint_budget_(state_ckpt_budget_bytes()) {}

void StateCheckpointStoreDev::checkpoint(const StateSetDev& states,
                                         uint64_t position) {
  if (checkpoint_budget_ == 0 || states.size() == 0) return;
  checkpoint_snapshots(states.save(), position);
}

void StateCheckpointStoreDev::checkpoint_snapshots(
    std::vector<GdnStateSnapshot> snapshot, uint64_t position) {
  if (checkpoint_budget_ == 0 || snapshot.empty()) return;
  const uint64_t bytes = snapshot_bytes(snapshot);
  // Nothing was allocated (or the copy failed): there is no state to keep.
  if (bytes == 0) return;
  auto it = checkpoints_.find(position);
  if (it != checkpoints_.end()) {
    // The same boundary recomputed: keep the newer copy.
    checkpoint_bytes_ -= snapshot_bytes(it->second);
    it->second = std::move(snapshot);
    checkpoint_bytes_ += bytes;
    return;
  }
  // Make room by dropping the lowest position. A checkpoint larger than the
  // whole budget is not kept at all.
  while (!checkpoints_.empty() &&
         checkpoint_bytes_ + bytes > checkpoint_budget_) {
    auto lowest = checkpoints_.begin();
    checkpoint_bytes_ -= snapshot_bytes(lowest->second);
    checkpoints_.erase(lowest);
  }
  if (bytes > checkpoint_budget_) return;
  checkpoints_.emplace(position, std::move(snapshot));
  checkpoint_bytes_ += bytes;
}

void StateCheckpointStoreDev::drop_checkpoints_above(uint64_t position) {
  auto it = checkpoints_.upper_bound(position);
  while (it != checkpoints_.end()) {
    checkpoint_bytes_ -= snapshot_bytes(it->second);
    it = checkpoints_.erase(it);
  }
}

bool StateCheckpointStoreDev::checkpoint_below(
    uint64_t bound, uint64_t& position,
    const std::vector<GdnStateSnapshot>*& snapshot) const {
  auto it = checkpoints_.upper_bound(bound);
  if (it == checkpoints_.begin()) return false;
  --it;
  position = it->first;
  snapshot = &it->second;
  return true;
}

std::vector<uint64_t> StateCheckpointStoreDev::checkpoint_positions() const {
  std::vector<uint64_t> out;
  out.reserve(checkpoints_.size());
  for (const auto& [position, snapshot] : checkpoints_) out.push_back(position);
  return out;
}

} // namespace sonicboom::planner
