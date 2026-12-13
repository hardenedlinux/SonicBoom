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

// The training state store: named float32 device buffers shared by every
// graph of one training run.
//
// A traced training step re-uploads its parameter leaves, accumulators and
// optimizer moments on every call and downloads them again afterwards. That
// round trip is what a step graph cannot avoid on its own: the leaves are the
// caller's host state. The store moves that state into one resident buffer per
// leaf, and the executable binds its corresponding inputs to those buffers
// instead of the private copies it allocated at compile. The wraparound is
// then explicit and rare: the driver writes the initial values once, reads
// them back for a checkpoint or an export, and the device owns them in
// between.
//
// The store owns its buffers and holds no lock: a training driver runs its
// graphs one at a time on one thread. An executable keeps the store alive for
// as long as it is bound (the C API retains the handle), so freeing the store
// handle early cannot dangle a bound input.

#include <sonicboom/sx/ir.h>

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace sonicboom::device {

class StateStore {
public:
  StateStore() = default;
  ~StateStore();
  StateStore(const StateStore&) = delete;
  StateStore& operator=(const StateStore&) = delete;

  // Add NAME as a float32 buffer of SHAPE, allocated and zeroed on the
  // device. A duplicate name is an error, not a resize. Returns false with a
  // diagnostic when the name exists, the shape has no storage, or the device
  // cannot allocate it.
  bool add(std::string_view name, const std::vector<std::int64_t>& shape,
           std::string* error);

  bool has(std::string_view name) const;
  std::uint64_t bytes_of(std::string_view name) const;
  std::vector<std::int64_t> shape_of(std::string_view name) const;

  // Write NAME's bytes from the host (the initial state, or a restored
  // checkpoint) and wait for the upload to complete, so any later graph run on
  // its own stream observes them. BYTES must be the entry's exact size.
  bool upload(std::string_view name, const void* data, std::uint64_t bytes,
              std::string* error);

  // Read NAME's bytes back into the host (a checkpoint, an export). The
  // caller's last graph run has already synchronized, so the device copy is
  // complete; the download is waited for before returning.
  bool download(std::string_view name, void* data, std::uint64_t bytes,
                std::string* error);

  // The device buffer holding NAME. The buffer stays owned by this store and
  // must outlive every executable bound to it. Returns 0 with a diagnostic
  // when the name is absent or WANT_DTYPE/WANT_SHAPE do not match the entry.
  std::uint64_t device_buffer(std::string_view name, sx::DType want_dtype,
                              const std::vector<std::int64_t>& want_shape,
                              std::string* error);

  // Lay every entry named PREFIX.<k> out in one contiguous buffer, in numeric
  // k order, and point the entries into it. The optimizer reads a group as
  // one packed array, so one kernel pass covers every parameter of the
  // group. Pack before any executable binds an entry: the buffers move.
  bool pack(std::string_view prefix, std::string* error);

  // The byte size of PREFIX's packed region (0 when it is not packed).
  std::uint64_t packed_bytes(std::string_view prefix) const;

  // The AdamW update over four packed groups (parameters, gradient
  // accumulators, first moments, second moments), all with the same packed
  // layout. INV is the reciprocal labelled-token count of the macro-batch, so
  // the accumulator times INV is the mean gradient. The gradient norm, the
  // clip decision and the elementwise update are computed on the device; the
  // norm is returned only when GRAD_NORM_OUT is non-null (the call then
  // synchronizes).
  bool adamw_packed(std::string_view params, std::string_view grads,
                    std::string_view m1s, std::string_view m2s,
                    std::int32_t step, float lr, float beta1, float beta2,
                    float eps, float weight_decay, float inv, float max_norm,
                    float* grad_norm_out, std::string* error);

  std::size_t entry_count() const noexcept { return entries_.size(); }
  std::uint64_t resident_bytes() const noexcept { return resident_bytes_; }

private:
  struct Entry {
    std::vector<std::int64_t> shape;
    std::uint64_t bytes = 0;
    std::uint64_t buffer = 0;
    bool view = false; // points into a packed region; the region owns it
  };

  // One packed group: the base allocation and, in k order, each entry with
  // the offset its bytes sit at. Two groups are compatible when their layouts
  // match byte for byte.
  struct PackedRegion {
    std::uint64_t base = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> layout; // offset, bytes
  };

  std::map<std::string, Entry, std::less<>> entries_;
  std::map<std::string, PackedRegion, std::less<>> packed_;
  std::uint64_t scratch_ = 0; // two floats: the squared norm and the scale
  std::uint64_t resident_bytes_ = 0;
};

} // namespace sonicboom::device
