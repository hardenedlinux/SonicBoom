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

#include <sonicboom/device/activation_arena.h>

#include "../training/device_graph_kernels.h"

#include <algorithm>

namespace sonicboom::device {

namespace {

// Keep growth coarse: a 2 MiB granule avoids a reallocation for a graph that
// exceeds the current capacity by a few slots.
constexpr std::uint64_t kGrowGranule = std::uint64_t{2} << 20;

std::uint64_t round_up(std::uint64_t v, std::uint64_t g) {
  return (v + g - 1) / g * g;
}

} // namespace

struct ActivationArena::Impl {
  std::uint64_t base = 0;
  std::uint64_t capacity = 0;
  std::uint64_t peak_need = 0;
  std::uint64_t generation = 0;

  ~Impl() {
#ifdef SONICBOOM_USE_CUDA
    if (base != 0) training::detail::dev_free(base);
#endif
  }
};

ActivationArena::ActivationArena() : impl_(std::make_unique<Impl>()) {}
ActivationArena::~ActivationArena() = default;

bool ActivationArena::reserve(std::uint64_t need, std::string* error) {
  Impl& s = *impl_;
  s.peak_need = std::max(s.peak_need, need);
  if (need <= s.capacity) return true;

#ifdef SONICBOOM_USE_CUDA
  const std::uint64_t want = round_up(need, kGrowGranule);
  // Leave no copy of an earlier graph's slots in flight on another stream
  // before the old allocation is released.
  training::detail::dev_sync();
  const training::detail::DevBuf fresh = training::detail::dev_alloc(want);
  if (fresh == 0) {
    if (error)
      *error = "activation arena: cannot allocate " + std::to_string(want) +
               " device bytes for the shared activation plan";
    return false;
  }
  if (s.base != 0) training::detail::dev_free(s.base);
  s.base = fresh;
  s.capacity = want;
  ++s.generation;
  return true;
#else
  (void)round_up;
  (void)kGrowGranule;
  if (error)
    *error = "activation arena: SonicBoom was built without CUDA";
  return false;
#endif
}

std::uint64_t ActivationArena::base() const noexcept { return impl_->base; }

std::uint64_t ActivationArena::capacity() const noexcept {
  return impl_->capacity;
}

std::uint64_t ActivationArena::peak_need() const noexcept {
  return impl_->peak_need;
}

std::uint64_t ActivationArena::generation() const noexcept {
  return impl_->generation;
}

} // namespace sonicboom::device

#ifndef SONICBOOM_USE_CUDA
// A build without CUDA compiles no device graph, so the arena is never asked
// for capacity; the C API's memory query still links against this stub.
bool sonicboom::training::detail::dev_memory_info(std::uint64_t*,
                                                  std::uint64_t*) {
  return false;
}
#endif
