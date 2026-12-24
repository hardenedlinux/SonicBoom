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

#include "adapter.h"

#include <stdexcept>

namespace nt {

namespace detail {

std::string operator_key(const std::string& name, const std::string& overload) {
  std::string key = name;
  key.push_back('\x1f');
  key += overload;
  return key;
}

OperatorRegistry& operator_registry() {
  static OperatorRegistry reg;
  static const bool initialized = [] {
    register_builtin_operators(reg);
    return true;
  }();
  (void)initialized;
  return reg;
}

std::shared_ptr<OperatorEntry> find_entry(const OperatorName& name) {
  auto& reg = operator_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  auto it = reg.entries.find(operator_key(name.name, name.overload_name));
  if (it == reg.entries.end()) return nullptr;
  return it->second;
}

std::shared_ptr<OperatorEntry> define_entry(const OperatorSchema& schema) {
  auto& reg = operator_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  const std::string key = operator_key(schema.name(), schema.overload_name());
  auto it = reg.entries.find(key);
  if (it == reg.entries.end()) {
    auto entry = std::make_shared<OperatorEntry>();
    entry->schema = schema;
    entry->has_schema = true;
    reg.entries.emplace(key, entry);
    return entry;
  }
  it->second->schema = schema;
  it->second->has_schema = true;
  return it->second;
}

std::shared_ptr<OperatorEntry> add_kernel(const OperatorName& name,
                                          BackendId backend,
                                          Functionality functionality,
                                          KernelFn fn) {
  if (fn == nullptr)
    throw std::runtime_error("register_kernel: null kernel function");
  auto& reg = operator_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  auto it = reg.entries.find(operator_key(name.name, name.overload_name));
  if (it == reg.entries.end())
    throw std::runtime_error("register_kernel: operator '" + name.name +
                             "' is not defined");
  auto& kernels = it->second->kernels;
  for (auto& k : kernels) {
    if (k.backend == backend && k.functionality == functionality) {
      k.fn = fn;
      return it->second;
    }
  }
  kernels.push_back(KernelEntry{backend, functionality, fn});
  return it->second;
}

} // namespace detail

OperatorHandle::OperatorHandle() = default;
OperatorHandle::OperatorHandle(std::shared_ptr<detail::OperatorHandleImpl> impl)
    : impl_(std::move(impl)) {}

bool OperatorHandle::defined() const {
  return impl_ && impl_->entry && impl_->entry->has_schema;
}

std::string OperatorHandle::name() const {
  if (!defined())
    throw std::runtime_error("OperatorHandle::name: undefined operator");
  return impl_->entry->schema.name();
}

OperatorSchema OperatorHandle::schema() const {
  if (!defined())
    throw std::runtime_error("OperatorHandle::schema: undefined operator");
  return impl_->entry->schema;
}

ResultList OperatorHandle::call(const ArgumentList& args) const {
  if (!defined())
    throw std::runtime_error("OperatorHandle::call: undefined operator");

  // Pick the backend from the tensor arguments; scalar-only operators fall
  // back to CPU (the v0 default backend).
  BackendId backend = BackendId::cpu();
  for (const auto& v : args.values()) {
    if (v.isTensor() && v.toTensor().defined()) {
      const Device d = detail::impl_or_throw(v.toTensor(), "OperatorHandle::call")
                           .device;
      if (d.type == DeviceType::CUDA) backend = BackendId::cuda();
      break;
    }
  }

  const auto& entry = impl_->entry;
  for (const auto& k : entry->kernels) {
    if (k.backend == backend && k.functionality == Functionality::Dense &&
        k.fn != nullptr) {
      return k.fn(args);
    }
  }
  throw std::runtime_error("operator '" + entry->schema.name() +
                           (entry->schema.overload_name().empty()
                                ? ""
                                : "." + entry->schema.overload_name()) +
                           "' has no CPU/CUDA dense kernel");
}

OperatorHandle find_operator(const OperatorName& name) {
  auto entry = detail::find_entry(name);
  if (!entry || !entry->has_schema)
    throw std::runtime_error("find_operator: unknown operator '" + name.name +
                             "'");
  auto impl = std::make_shared<detail::OperatorHandleImpl>();
  impl->entry = std::move(entry);
  return OperatorHandle(std::move(impl));
}

} // namespace nt
