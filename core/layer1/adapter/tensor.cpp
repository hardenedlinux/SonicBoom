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

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef SONICBOOM_USE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace nt {

namespace {

void cpu_free(void* p) { std::free(p); }

#ifdef SONICBOOM_USE_CUDA
void cuda_free(void* p) { (void)cudaFree(p); }
#endif

std::size_t checked_numel(const std::vector<int64_t>& sizes) {
  std::size_t numel = 1;
  for (int64_t s : sizes) {
    if (s < 0)
      throw std::runtime_error("nt::empty: negative tensor dimension");
    if (s != 0 && numel > SIZE_MAX / static_cast<std::size_t>(s))
      throw std::runtime_error("nt::empty: tensor element count overflow");
    numel *= static_cast<std::size_t>(s);
  }
  return numel;
}

} // namespace

Tensor::Tensor() = default;
Tensor::Tensor(std::shared_ptr<detail::TensorImpl> impl) : impl_(std::move(impl)) {}

bool Tensor::defined() const { return impl_ && impl_->defined; }

ScalarType Tensor::dtype() const {
  return detail::impl_or_throw(*this, "Tensor::dtype").dtype;
}

Device Tensor::device() const {
  return detail::impl_or_throw(*this, "Tensor::device").device;
}

Layout Tensor::layout() const {
  return detail::impl_or_throw(*this, "Tensor::layout").layout;
}

int64_t Tensor::dim() const {
  return static_cast<int64_t>(
      detail::impl_or_throw(*this, "Tensor::dim").sizes.size());
}

int64_t Tensor::size(int64_t d) const {
  const auto& impl = detail::impl_or_throw(*this, "Tensor::size");
  const int64_t rank = static_cast<int64_t>(impl.sizes.size());
  if (d < 0) d += rank;
  if (d < 0 || d >= rank)
    throw std::runtime_error("Tensor::size: dimension out of range");
  return impl.sizes[static_cast<std::size_t>(d)];
}

std::vector<int64_t> Tensor::sizes() const {
  return detail::impl_or_throw(*this, "Tensor::sizes").sizes;
}

int64_t Tensor::numel() const {
  const auto& impl = detail::impl_or_throw(*this, "Tensor::numel");
  int64_t n = 1;
  for (int64_t s : impl.sizes) n *= s;
  return n;
}

void* Tensor::data_ptr() const {
  const auto& impl = detail::impl_or_throw(*this, "Tensor::data_ptr");
  return impl.storage ? impl.storage->data : nullptr;
}

Tensor empty(const std::vector<int64_t>& sizes, ScalarType dtype) {
  return detail::make_tensor(sizes, dtype, Device::cpu());
}

Tensor empty(const std::vector<int64_t>& sizes, ScalarType dtype, Device device) {
  return detail::make_tensor(sizes, dtype, device);
}

Tensor to_device(const Tensor& t, Device device) {
  const auto& impl = detail::impl_or_throw(t, "nt::to_device");
  const bool same = impl.device.type == device.type &&
                    (device.type == DeviceType::CPU ||
                     impl.device.index == device.index);
  if (same) return t;
  Tensor out = detail::make_tensor(impl.sizes, impl.dtype, device);
  const std::size_t nbytes =
      static_cast<std::size_t>(t.numel()) * detail::scalar_itemsize(impl.dtype);
  if (nbytes > 0) {
#ifdef SONICBOOM_USE_CUDA
    cudaError_t err = cudaMemcpy(out.data_ptr(), t.data_ptr(), nbytes,
                                 cudaMemcpyDefault);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("nt::to_device: copy failed: ") +
                               cudaGetErrorString(err));
#else
    std::memcpy(out.data_ptr(), t.data_ptr(), nbytes);
#endif
  }
  return out;
}

bool cuda_available() {
#ifdef SONICBOOM_USE_CUDA
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
#else
  return false;
#endif
}

namespace detail {

std::size_t scalar_itemsize(ScalarType t) {
  switch (t) {
    case ScalarType::Byte:
    case ScalarType::Char:
    case ScalarType::Bool:
      return 1;
    case ScalarType::Short:
    case ScalarType::Half:
    case ScalarType::BFloat16:
      return 2;
    case ScalarType::Int:
    case ScalarType::Float:
      return 4;
    case ScalarType::Long:
    case ScalarType::Double:
    case ScalarType::ComplexFloat:
      return 8;
    case ScalarType::ComplexDouble:
      return 16;
  }
  throw std::runtime_error("unsupported nt::ScalarType");
}

Tensor make_tensor(const std::vector<int64_t>& sizes, ScalarType dtype,
                   Device device) {
  const std::size_t numel = checked_numel(sizes);
  const std::size_t nbytes = numel * scalar_itemsize(dtype);
  // Always allocate at least one byte so data_ptr() is non-null even for a
  // zero-element tensor.
  const std::size_t alloc_bytes = nbytes == 0 ? 1 : nbytes;
  void* data = nullptr;
  void (*deleter)(void*) = nullptr;
  if (device.type == DeviceType::CPU) {
    data = std::malloc(alloc_bytes);
    if (data == nullptr) throw std::runtime_error("nt::empty: out of memory");
    deleter = &cpu_free;
  } else {
#ifdef SONICBOOM_USE_CUDA
    if (device.index < 0)
      throw std::runtime_error("nt::empty: invalid CUDA device index");
    cudaError_t err = cudaMalloc(&data, alloc_bytes);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("nt::empty: cudaMalloc failed: ") +
                               cudaGetErrorString(err));
    deleter = &cuda_free;
#else
    throw std::runtime_error(
        "nt::empty: CUDA device requested in a CPU-only build");
#endif
  }
  auto impl = std::make_shared<TensorImpl>();
  impl->storage = std::shared_ptr<StorageImpl>(
      new StorageImpl(data, nbytes, device.type, deleter));
  impl->dtype = dtype;
  impl->device = device;
  impl->layout = Layout::Strided;
  impl->sizes = sizes;
  impl->defined = true;
  return Adapter::from_impl(std::move(impl));
}

const TensorImpl& impl_or_throw(const Tensor& t, const char* what) {
  if (!t.defined())
    throw std::runtime_error(std::string(what) + ": undefined tensor");
  const auto& impl = Adapter::impl_of(t);
  if (!impl)
    throw std::runtime_error(std::string(what) + ": undefined tensor");
  return *impl;
}

TensorImpl& mutable_impl_or_throw(const Tensor& t, const char* what) {
  return const_cast<TensorImpl&>(impl_or_throw(t, what));
}

} // namespace detail
} // namespace nt
