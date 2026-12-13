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

// The training state store (state_store.h).

#include "state_store.h"

#include "../training/device_graph_kernels.h"

#include <algorithm>
#include <string>
#include <utility>

namespace sonicboom::device {

namespace {

std::string join_shape(const std::vector<std::int64_t>& shape) {
  std::string s = "(";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) s += ", ";
    s += std::to_string(shape[i]);
  }
  return s + ")";
}

std::uint64_t numel_of(const std::vector<std::int64_t>& shape) {
  std::uint64_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::uint64_t>(d);
  return n;
}

// PREFIX.<k> with a decimal k: the packed groups are the optimizer's named
// parameter series, ordered by their index.
bool parse_group_name(std::string_view name, std::string_view prefix,
                      long* out) {
  if (name.size() <= prefix.size() + 1) return false;
  if (name.compare(0, prefix.size(), prefix) != 0) return false;
  if (name[prefix.size()] != '.') return false;
  std::string_view digits = name.substr(prefix.size() + 1);
  long v = 0;
  for (char c : digits) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + (c - '0');
    if (v > 100000000) return false;
  }
  *out = v;
  return true;
}

} // namespace

StateStore::~StateStore() {
#ifdef SONICBOOM_USE_CUDA
  for (auto& [name, e] : entries_) {
    (void)name;
    if (!e.view && e.buffer != 0) training::detail::dev_free(e.buffer);
  }
  for (auto& [prefix, r] : packed_) {
    (void)prefix;
    if (r.base != 0) training::detail::dev_free(r.base);
  }
  if (scratch_ != 0) training::detail::dev_free(scratch_);
#endif
}

bool StateStore::add(std::string_view name, const std::vector<std::int64_t>& shape,
                     std::string* error) {
  if (entries_.find(name) != entries_.end()) {
    if (error)
      *error = "state entry '" + std::string(name) + "' already exists";
    return false;
  }
  for (std::int64_t d : shape) {
    if (d <= 0) {
      if (error)
        *error = "state entry '" + std::string(name) + "' has shape " +
                 join_shape(shape);
      return false;
    }
  }
#ifndef SONICBOOM_USE_CUDA
  if (error)
    *error = "SonicBoom was built without CUDA; training state lives on the "
             "device";
  return false;
#else
  const std::uint64_t bytes = numel_of(shape) * sizeof(float);
  const std::uint64_t buf = training::detail::dev_alloc(bytes);
  if (buf == 0) {
    if (error)
      *error = "cannot allocate " + std::to_string(bytes) +
               " device bytes for state '" + std::string(name) + "'";
    return false;
  }
  if (!training::detail::dev_zero(buf, bytes) || !training::detail::dev_sync()) {
    training::detail::dev_free(buf);
    if (error)
      *error = "cannot zero state '" + std::string(name) + "'";
    return false;
  }
  Entry e;
  e.shape = shape;
  e.bytes = bytes;
  e.buffer = buf;
  entries_.emplace(std::string(name), std::move(e));
  resident_bytes_ += bytes;
  return true;
#endif
}

bool StateStore::has(std::string_view name) const {
  return entries_.find(name) != entries_.end();
}

std::uint64_t StateStore::bytes_of(std::string_view name) const {
  auto it = entries_.find(name);
  return it == entries_.end() ? 0 : it->second.bytes;
}

std::vector<std::int64_t> StateStore::shape_of(std::string_view name) const {
  auto it = entries_.find(name);
  return it == entries_.end() ? std::vector<std::int64_t>{}
                              : it->second.shape;
}

bool StateStore::upload(std::string_view name, const void* data,
                        std::uint64_t bytes, std::string* error) {
  auto it = entries_.find(name);
  if (it == entries_.end()) {
    if (error) *error = "state entry '" + std::string(name) + "' does not exist";
    return false;
  }
  if (bytes != it->second.bytes) {
    if (error)
      *error = "state entry '" + std::string(name) + "' is " +
               std::to_string(it->second.bytes) + " bytes, got " +
               std::to_string(bytes);
    return false;
  }
#ifndef SONICBOOM_USE_CUDA
  (void)data;
  if (error) *error = "SonicBoom was built without CUDA";
  return false;
#else
  if (!training::detail::dev_upload(it->second.buffer, data, bytes) ||
      !training::detail::dev_sync()) {
    if (error)
      *error = "cannot upload state '" + std::string(name) + "' to the device";
    return false;
  }
  return true;
#endif
}

bool StateStore::download(std::string_view name, void* data, std::uint64_t bytes,
                          std::string* error) {
  auto it = entries_.find(name);
  if (it == entries_.end()) {
    if (error) *error = "state entry '" + std::string(name) + "' does not exist";
    return false;
  }
  if (bytes != it->second.bytes) {
    if (error)
      *error = "state entry '" + std::string(name) + "' is " +
               std::to_string(it->second.bytes) + " bytes, got " +
               std::to_string(bytes);
    return false;
  }
#ifndef SONICBOOM_USE_CUDA
  (void)data;
  if (error) *error = "SonicBoom was built without CUDA";
  return false;
#else
  if (!training::detail::dev_download(it->second.buffer, data, bytes) ||
      !training::detail::dev_sync()) {
    if (error)
      *error = "cannot download state '" + std::string(name) + "'";
    return false;
  }
  return true;
#endif
}

std::uint64_t StateStore::device_buffer(
    std::string_view name, sx::DType want_dtype,
    const std::vector<std::int64_t>& want_shape, std::string* error) {
  auto it = entries_.find(name);
  if (it == entries_.end()) {
    if (error) *error = "state entry '" + std::string(name) + "' does not exist";
    return 0;
  }
  if (want_dtype != sx::DType::Float32) {
    if (error)
      *error = "state entry '" + std::string(name) + "' is float32, but the "
               "graph input is " + sx::dtype_name(want_dtype);
    return 0;
  }
  if (want_shape != it->second.shape) {
    if (error)
      *error = "state entry '" + std::string(name) + "' has shape " +
               join_shape(it->second.shape) + ", the graph input expects " +
               join_shape(want_shape);
    return 0;
  }
  return it->second.buffer;
}

bool StateStore::pack(std::string_view prefix, std::string* error) {
#ifdef SONICBOOM_USE_CUDA
  const std::string pfx(prefix);
  if (packed_.find(pfx) != packed_.end()) {
    if (error) *error = "group '" + pfx + "' is already packed";
    return false;
  }
  std::vector<std::pair<long, std::string>> members;
  for (const auto& [name, e] : entries_) {
    (void)e;
    long k = 0;
    if (parse_group_name(name, prefix, &k)) members.emplace_back(k, name);
  }
  if (members.empty()) {
    if (error) *error = "no entries named '" + pfx + ".<k>' to pack";
    return false;
  }
  std::sort(members.begin(), members.end());
  std::uint64_t total = 0;
  for (const auto& [k, name] : members) {
    (void)k;
    total += entries_.at(name).bytes;
  }
  const std::uint64_t base = training::detail::dev_alloc(total);
  if (base == 0) {
    if (error)
      *error = "cannot allocate " + std::to_string(total) +
               " device bytes for group '" + pfx + "'";
    return false;
  }
  PackedRegion region;
  region.base = base;
  std::uint64_t off = 0;
  bool ok = true;
  for (const auto& [k, name] : members) {
    (void)k;
    const Entry& e = entries_.at(name);
    if (!training::detail::dev_copy(base + off, e.buffer,
                                    static_cast<std::int64_t>(e.bytes / 4))) {
      ok = false;
      break;
    }
    region.layout.emplace_back(off, e.bytes);
    off += e.bytes;
  }
  if (!ok || !training::detail::dev_sync()) {
    training::detail::dev_free(base);
    if (error) *error = "cannot copy group '" + pfx + "' into one buffer";
    return false;
  }
  // The entries now address the packed copy; the per-entry allocations the
  // graphs would otherwise bind are released.
  off = 0;
  for (const auto& [k, name] : members) {
    (void)k;
    Entry& e = entries_.at(name);
    training::detail::dev_free(e.buffer);
    e.buffer = base + off;
    e.view = true;
    off += e.bytes;
  }
  packed_.emplace(pfx, std::move(region));
  return true;
#else
  (void)prefix;
  if (error) *error = "SonicBoom was built without CUDA; state lives on the device";
  return false;
#endif
}

std::uint64_t StateStore::packed_bytes(std::string_view prefix) const {
  auto it = packed_.find(prefix);
  if (it == packed_.end()) return 0;
  std::uint64_t bytes = 0;
  for (const auto& [off, b] : it->second.layout) {
    (void)off;
    bytes += b;
  }
  return bytes;
}

bool StateStore::adamw_packed(std::string_view params, std::string_view grads,
                              std::string_view m1s, std::string_view m2s,
                              std::int32_t step, float lr, float beta1,
                              float beta2, float eps, float weight_decay,
                              float inv, float max_norm,
                              float* grad_norm_out, std::string* error) {
#ifdef SONICBOOM_USE_CUDA
  const std::string_view names[4] = {params, grads, m1s, m2s};
  const char* roles[4] = {"parameters", "gradients", "first moments",
                          "second moments"};
  const PackedRegion* regions[4] = {nullptr, nullptr, nullptr, nullptr};
  for (int i = 0; i < 4; ++i) {
    auto it = packed_.find(names[i]);
    if (it == packed_.end()) {
      if (error)
        *error = "the " + std::string(roles[i]) + " group '" +
                 std::string(names[i]) + "' is not packed";
      return false;
    }
    regions[i] = &it->second;
  }
  for (int i = 1; i < 4; ++i) {
    if (regions[i]->layout != regions[0]->layout) {
      if (error)
        *error = "the " + std::string(roles[i]) + " group '" +
                 std::string(names[i]) + "' is not laid out like the " +
                 std::string(roles[0]) + " group '" + std::string(names[0]) +
                 "'";
      return false;
    }
  }
  std::uint64_t n = 0;
  for (const auto& [off, b] : regions[0]->layout) {
    (void)off;
    n += b / 4;
  }
  if (n == 0) {
    if (error) *error = "the packed groups hold no elements";
    return false;
  }
  if (scratch_ == 0) scratch_ = training::detail::dev_alloc(2 * sizeof(float));
  if (scratch_ == 0) {
    if (error) *error = "cannot allocate the optimizer scratch";
    return false;
  }
  if (!training::detail::packed_adamw(
          regions[0]->base, regions[1]->base, regions[2]->base,
          regions[3]->base, static_cast<std::int64_t>(n), step, lr, beta1,
          beta2, eps, weight_decay, inv, max_norm, scratch_, grad_norm_out)) {
    if (error) *error = "the packed AdamW kernels failed to launch";
    return false;
  }
  return true;
#else
  (void)params;
  (void)grads;
  (void)m1s;
  (void)m2s;
  (void)step;
  (void)lr;
  (void)beta1;
  (void)beta2;
  (void)eps;
  (void)weight_decay;
  (void)inv;
  (void)max_norm;
  (void)grad_norm_out;
  if (error) *error = "SonicBoom was built without CUDA; state lives on the device";
  return false;
#endif
}

} // namespace sonicboom::device
