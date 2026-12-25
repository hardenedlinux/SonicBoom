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

#include "../adapter/adapter.h"

namespace nt {

RegistrationHandle::RegistrationHandle() = default;
RegistrationHandle::RegistrationHandle(
    std::shared_ptr<detail::RegistrationState> state)
    : state_(std::move(state)) {}
RegistrationHandle::RegistrationHandle(RegistrationHandle&&) noexcept = default;
RegistrationHandle& RegistrationHandle::operator=(RegistrationHandle&&) noexcept =
    default;
RegistrationHandle::~RegistrationHandle() = default;

bool RegistrationHandle::valid() const { return state_ != nullptr; }
void RegistrationHandle::release() { state_.reset(); }

RegistrationHandle define_operator(const OperatorSchema& schema) {
  auto entry = detail::define_entry(schema);
  return RegistrationHandle(std::make_shared<detail::RegistrationState>(
      detail::RegistrationState{std::move(entry)}));
}

RegistrationHandle register_kernel(const OperatorName& name,
                                   BackendId backend,
                                   Functionality functionality,
                                   KernelFn kernel) {
  auto entry = detail::add_kernel(name, backend, functionality, kernel);
  return RegistrationHandle(std::make_shared<detail::RegistrationState>(
      detail::RegistrationState{std::move(entry)}));
}

} // namespace nt
