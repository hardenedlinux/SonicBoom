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

// One device allocation shared by the training graphs of a model.
//
// A training driver keeps several graphs alive at once -- the step, a
// validation forward, export checks -- and runs one at a time. Their
// activation and workspace slots need not coexist: every graph addresses its
// slots from offset 0 of this arena, so the resident cost is the largest
// graph's need instead of the sum. Persistent state is allocated outside it:
// a graph's own inputs and outputs (adapter parameters, gradients, moments,
// validation logits) are never arena views.
//
// The arena grows when a graph with a larger need is compiled. Its base
// address moves only then; each executable refreshes its slot addresses at
// the start of the next run and drops any captured launch sequence that
// baked the old addresses. `reserve` must not be called while another thread
// runs a graph; the training driver compiles and runs sequentially.

#include <cstdint>
#include <memory>
#include <string>

namespace sonicboom::device {

class ActivationArena {
public:
  ActivationArena();
  ~ActivationArena();
  ActivationArena(const ActivationArena&) = delete;
  ActivationArena& operator=(const ActivationArena&) = delete;

  // Make room for NEED bytes of activation/workspace slots. Returns false
  // with a diagnostic when the device allocation fails; the previous
  // capacity stays usable.
  bool reserve(std::uint64_t need, std::string* error);

  std::uint64_t base() const noexcept;
  std::uint64_t capacity() const noexcept;
  // The largest reserve() request seen, i.e. the size the shared plan needs.
  std::uint64_t peak_need() const noexcept;
  // Bumped by every growth. A graph whose slots were resolved for an older
  // generation must refresh them before its next run.
  std::uint64_t generation() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace sonicboom::device
