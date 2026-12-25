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

// Layer 1 adapter internal header. NOT public — included only by adapter .cpp
// files under core/layer1/. Pure C++23: it owns the minimal tensor storage,
// the process-lifetime operator registry, and the built-in aten:: kernels
// behind the Layer 2 (nt::) API.

#include <sonicboom/sonicboom.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nt {
namespace detail {

// --- opaque impls referenced by the public Layer 2 headers ---

struct StorageImpl {
  void* data = nullptr;
  std::size_t nbytes = 0;
  DeviceType device = DeviceType::CPU;
  void (*deleter)(void*) = nullptr;

  StorageImpl() = default;
  StorageImpl(void* d, std::size_t n, DeviceType dev, void (*del)(void*))
      : data(d), nbytes(n), device(dev), deleter(del) {}
  ~StorageImpl() {
    if (data != nullptr && deleter != nullptr) deleter(data);
  }
  StorageImpl(const StorageImpl&) = delete;
  StorageImpl& operator=(const StorageImpl&) = delete;
};

struct TensorImpl {
  std::shared_ptr<StorageImpl> storage;
  ScalarType dtype = ScalarType::Float;
  Device device{DeviceType::CPU, 0};
  Layout layout = Layout::Strided;
  std::vector<int64_t> sizes;
  bool defined = false;
};

struct KernelEntry {
  BackendId backend = BackendId::cpu();
  Functionality functionality = Functionality::Dense;
  KernelFn fn = nullptr;
};

struct OperatorEntry {
  OperatorSchema schema;
  bool has_schema = false;
  std::vector<KernelEntry> kernels;
};

struct OperatorHandleImpl {
  std::shared_ptr<OperatorEntry> entry;
};

struct RegistrationState {
  std::shared_ptr<OperatorEntry> entry;
};

struct OperatorRegistry {
  std::mutex mu;
  std::unordered_map<std::string, std::shared_ptr<OperatorEntry>> entries;
};

// --- friend access point for Tensor (declared friend in tensor.h) ---

struct Adapter {
  static const std::shared_ptr<TensorImpl>& impl_of(const Tensor& t) {
    return t.impl_;
  }
  static Tensor from_impl(std::shared_ptr<TensorImpl> impl) {
    return Tensor(std::move(impl));
  }
};

// --- tensor helpers ---

// Size in bytes of one element of `t`.
std::size_t scalar_itemsize(ScalarType t);

// Allocate a contiguous tensor on `device`; storage is owned by the tensor.
Tensor make_tensor(const std::vector<int64_t>& sizes, ScalarType dtype,
                   Device device);

// Checked impl accessors (throw std::runtime_error on an undefined tensor).
const TensorImpl& impl_or_throw(const Tensor& t, const char* what);
TensorImpl& mutable_impl_or_throw(const Tensor& t, const char* what);

// --- operator registry ---

std::string operator_key(const std::string& name, const std::string& overload);
OperatorRegistry& operator_registry();

// Registry mutations (throw std::runtime_error on invalid requests).
std::shared_ptr<OperatorEntry> find_entry(const OperatorName& name);
std::shared_ptr<OperatorEntry> define_entry(const OperatorSchema& schema);
std::shared_ptr<OperatorEntry> add_kernel(const OperatorName& name,
                                          BackendId backend,
                                          Functionality functionality,
                                          KernelFn fn);

// Fills the registry with the built-in aten:: operators. Called once from
// operator_registry()'s first initialization.
void register_builtin_operators(OperatorRegistry& reg);

} // namespace detail
} // namespace nt
