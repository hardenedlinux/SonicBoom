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

// Native C++23 implementations of the built-in aten:: operators exposed
// through the Layer 2 boxed operator interface. Contiguous row-major storage;
// no device or third-party tensor types.

#include "adapter.h"

#ifdef SONICBOOM_USE_CUDA
#include "ops_aten_cuda.cuh"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace nt {
namespace detail {
namespace {

[[noreturn]] void fail(const char* op, const std::string& msg) {
  throw std::runtime_error(std::string(op) + ": " + msg);
}

// --- scalar element conversion ---

uint16_t float_to_half_bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t raw_exp = static_cast<int32_t>((x >> 23) & 0xffu);
  const uint32_t mant = x & 0x7fffffu;
  if (raw_exp == 0xff) {
    return static_cast<uint16_t>(sign | 0x7c00u |
                                 (mant ? 0x0200u : 0u)); // inf / nan
  }
  const int32_t exp = raw_exp - 127;
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
  if (exp >= -14) {
    return static_cast<uint16_t>(sign |
                                 (static_cast<uint32_t>(exp + 15) << 10) |
                                 (mant >> 13));
  }
  if (exp >= -24) {
    const uint32_t full = mant | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(-exp - 1);
    return static_cast<uint16_t>(sign | (full >> shift));
  }
  return static_cast<uint16_t>(sign);
}

float half_bits_to_float(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int32_t e = -14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3ffu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

uint16_t float_to_bf16_bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  if ((x & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((x >> 16) | 0x40u);
  const uint32_t lsb = (x >> 16) & 1u;
  x += 0x7fffu + lsb;
  return static_cast<uint16_t>(x >> 16);
}

float bf16_bits_to_float(uint16_t b) {
  const uint32_t x = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &x, sizeof(f));
  return f;
}

double load_scalar(const void* data, ScalarType t, int64_t i) {
  switch (t) {
    case ScalarType::Byte:
      return static_cast<double>(static_cast<const uint8_t*>(data)[i]);
    case ScalarType::Char:
      return static_cast<double>(static_cast<const int8_t*>(data)[i]);
    case ScalarType::Short:
      return static_cast<double>(static_cast<const int16_t*>(data)[i]);
    case ScalarType::Int:
      return static_cast<double>(static_cast<const int32_t*>(data)[i]);
    case ScalarType::Long:
      return static_cast<double>(static_cast<const int64_t*>(data)[i]);
    case ScalarType::Half:
      return static_cast<double>(
          half_bits_to_float(static_cast<const uint16_t*>(data)[i]));
    case ScalarType::Float:
      return static_cast<double>(static_cast<const float*>(data)[i]);
    case ScalarType::Double:
      return static_cast<const double*>(data)[i];
    case ScalarType::Bool:
      return static_cast<const uint8_t*>(data)[i] ? 1.0 : 0.0;
    case ScalarType::BFloat16:
      return static_cast<double>(
          bf16_bits_to_float(static_cast<const uint16_t*>(data)[i]));
    case ScalarType::ComplexFloat:
    case ScalarType::ComplexDouble:
      break;
  }
  throw std::runtime_error("unsupported complex dtype in scalar kernel");
}

void store_scalar(void* data, ScalarType t, int64_t i, double v) {
  switch (t) {
    case ScalarType::Byte:
      static_cast<uint8_t*>(data)[i] = static_cast<uint8_t>(v);
      return;
    case ScalarType::Char:
      static_cast<int8_t*>(data)[i] = static_cast<int8_t>(v);
      return;
    case ScalarType::Short:
      static_cast<int16_t*>(data)[i] = static_cast<int16_t>(v);
      return;
    case ScalarType::Int:
      static_cast<int32_t*>(data)[i] = static_cast<int32_t>(v);
      return;
    case ScalarType::Long:
      static_cast<int64_t*>(data)[i] = static_cast<int64_t>(v);
      return;
    case ScalarType::Half:
      static_cast<uint16_t*>(data)[i] =
          float_to_half_bits(static_cast<float>(v));
      return;
    case ScalarType::Float:
      static_cast<float*>(data)[i] = static_cast<float>(v);
      return;
    case ScalarType::Double:
      static_cast<double*>(data)[i] = v;
      return;
    case ScalarType::Bool:
      static_cast<uint8_t*>(data)[i] = v != 0.0 ? 1u : 0u;
      return;
    case ScalarType::BFloat16:
      static_cast<uint16_t*>(data)[i] =
          float_to_bf16_bits(static_cast<float>(v));
      return;
    case ScalarType::ComplexFloat:
    case ScalarType::ComplexDouble:
      break;
  }
  throw std::runtime_error("unsupported complex dtype in scalar kernel");
}

// --- argument accessors ---

const TensorImpl& tensor_arg(const ArgumentList& args, size_t i, const char* op) {
  if (i >= args.size() || !args[i].isTensor())
    fail(op, "expected a tensor argument at index " + std::to_string(i));
  return impl_or_throw(args[i].toTensor(), op);
}

int64_t int_arg(const ArgumentList& args, size_t i, const char* op) {
  if (i >= args.size()) fail(op, "missing int argument");
  const Value& v = args[i];
  if (v.isInt()) return v.toInt();
  if (v.isScalar()) {
    const Scalar& s = v.toScalar();
    if (s.isInt()) return s.toInt();
    if (s.isBool()) return s.toBool() ? 1 : 0;
  }
  fail(op, "expected an int argument at index " + std::to_string(i));
}

double double_arg(const ArgumentList& args, size_t i, const char* op) {
  if (i >= args.size()) fail(op, "missing numeric argument");
  const Value& v = args[i];
  if (v.isScalar()) {
    const Scalar& s = v.toScalar();
    if (s.isDouble()) return s.toDouble();
    if (s.isInt()) return static_cast<double>(s.toInt());
    return s.toBool() ? 1.0 : 0.0;
  }
  if (v.isFloat()) return v.toFloat();
  if (v.isInt()) return static_cast<double>(v.toInt());
  if (v.isBool()) return v.toBool() ? 1.0 : 0.0;
  fail(op, "expected a numeric argument at index " + std::to_string(i));
}

bool bool_arg(const ArgumentList& args, size_t i, bool fallback, const char* op) {
  if (i >= args.size() || args[i].isNone()) return fallback;
  const Value& v = args[i];
  if (v.isBool()) return v.toBool();
  if (v.isInt()) return v.toInt() != 0;
  fail(op, "expected a bool argument at index " + std::to_string(i));
}

ScalarType scalar_type_arg(const ArgumentList& args, size_t i, const char* op) {
  if (i >= args.size()) fail(op, "missing ScalarType argument");
  const Value& v = args[i];
  if (v.isScalarType()) return v.toScalarType();
  if (v.isInt()) {
    const int64_t raw = v.toInt();
    if (raw >= 0 && raw <= static_cast<int64_t>(ScalarType::BFloat16))
      return static_cast<ScalarType>(raw);
  }
  fail(op, "expected a ScalarType argument at index " + std::to_string(i));
}

std::vector<int64_t> int_list_arg(const ArgumentList& args, size_t i,
                                  const char* op) {
  if (i >= args.size()) fail(op, "missing int list argument");
  const Value& v = args[i];
  if (v.isIntList()) return v.toIntList();
  if (v.isInt()) return {v.toInt()};
  fail(op, "expected an int list argument at index " + std::to_string(i));
}

ResultList single_tensor_result(Tensor t) {
  return ResultList(std::vector<Value>{Value(std::move(t))});
}

// --- shape helpers ---

int64_t numel_of(const std::vector<int64_t>& sizes) {
  int64_t n = 1;
  for (int64_t s : sizes) n *= s;
  return n;
}

std::vector<int64_t> broadcast_shape(const std::vector<int64_t>& a,
                                     const std::vector<int64_t>& b,
                                     const char* op) {
  const size_t rank = std::max(a.size(), b.size());
  std::vector<int64_t> out(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
    const int64_t db = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (da != db && da != 1 && db != 1)
      fail(op, "input shapes are not broadcastable");
    out[rank - 1 - i] = (da == 0 || db == 0) ? 0 : std::max(da, db);
  }
  return out;
}

void linear_to_coords(int64_t idx, const std::vector<int64_t>& sizes,
                      std::vector<int64_t>& coords) {
  coords.assign(sizes.size(), 0);
  for (size_t d = sizes.size(); d-- > 0;) {
    const int64_t sz = sizes[d];
    if (sz == 0) {
      coords[d] = 0;
      continue;
    }
    coords[d] = idx % sz;
    idx /= sz;
  }
}

int64_t broadcast_offset(const std::vector<int64_t>& in_sizes,
                         const std::vector<int64_t>& out_coords) {
  int64_t offset = 0;
  int64_t stride = 1;
  for (size_t k = 0; k < in_sizes.size(); ++k) {
    const size_t in_d = in_sizes.size() - 1 - k;
    const size_t out_d = out_coords.size() - 1 - k;
    const int64_t sz = in_sizes[in_d];
    const int64_t coord = (sz == 1) ? 0 : out_coords[out_d];
    offset += coord * stride;
    stride *= sz;
  }
  return offset;
}

// --- elementwise kernels ---

enum class BinaryKind { Add, Sub, Mul };

ResultList binary_elementwise(const ArgumentList& args, const char* op,
                              BinaryKind kind, double alpha) {
  const TensorImpl& a = tensor_arg(args, 0, op);
  const TensorImpl& b = tensor_arg(args, 1, op);
  if (a.dtype != b.dtype) fail(op, "input dtype mismatch");
  if (a.device != b.device) fail(op, "input device mismatch");
  const std::vector<int64_t> out_sizes = broadcast_shape(a.sizes, b.sizes, op);
  Tensor out = make_tensor(out_sizes, a.dtype, a.device);
  const TensorImpl& oi = impl_or_throw(out, op);
  const int64_t n = numel_of(out_sizes);
  if (n == 0) return single_tensor_result(std::move(out));
#ifdef SONICBOOM_USE_CUDA
  if (a.device.type == DeviceType::CUDA) {
    if (a.sizes == out_sizes && b.sizes == out_sizes) {
      const int rc = cuda_dense_binary(
          static_cast<int>(kind), n, a.dtype, alpha, a.storage->data,
          b.storage->data, oi.storage->data);
      if (rc != static_cast<int>(cudaSuccess))
        fail(op, "CUDA elementwise kernel failed");
      return single_tensor_result(std::move(out));
    }
    // Broadcast shapes: stage through host buffers and reuse the scalar loop.
    const size_t abytes = static_cast<size_t>(numel_of(a.sizes)) *
                          scalar_itemsize(a.dtype);
    const size_t bbytes = static_cast<size_t>(numel_of(b.sizes)) *
                          scalar_itemsize(b.dtype);
    const size_t obytes = static_cast<size_t>(n) * scalar_itemsize(oi.dtype);
    std::vector<unsigned char> ha(abytes), hb(bbytes), ho(obytes);
    if (cudaMemcpy(ha.data(), a.storage->data, abytes,
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hb.data(), b.storage->data, bbytes,
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      fail(op, "CUDA elementwise staging failed");
    std::vector<int64_t> coords;
    for (int64_t i = 0; i < n; ++i) {
      linear_to_coords(i, out_sizes, coords);
      const double av = load_scalar(
          ha.data(), a.dtype, broadcast_offset(a.sizes, coords));
      const double bv = load_scalar(
          hb.data(), b.dtype, broadcast_offset(b.sizes, coords));
      double v = 0.0;
      switch (kind) {
        case BinaryKind::Add:
          v = av + alpha * bv;
          break;
        case BinaryKind::Sub:
          v = av - alpha * bv;
          break;
        case BinaryKind::Mul:
          v = av * bv;
          break;
      }
      store_scalar(ho.data(), oi.dtype, i, v);
    }
    if (cudaMemcpy(oi.storage->data, ho.data(), obytes,
                   cudaMemcpyHostToDevice) != cudaSuccess)
      fail(op, "CUDA elementwise staging failed");
    return single_tensor_result(std::move(out));
  }
#endif
  std::vector<int64_t> coords;
  for (int64_t i = 0; i < n; ++i) {
    linear_to_coords(i, out_sizes, coords);
    const double av =
        load_scalar(a.storage->data, a.dtype, broadcast_offset(a.sizes, coords));
    const double bv =
        load_scalar(b.storage->data, b.dtype, broadcast_offset(b.sizes, coords));
    double v = 0.0;
    switch (kind) {
      case BinaryKind::Add:
        v = av + alpha * bv;
        break;
      case BinaryKind::Sub:
        v = av - alpha * bv;
        break;
      case BinaryKind::Mul:
        v = av * bv;
        break;
    }
    store_scalar(oi.storage->data, oi.dtype, i, v);
  }
  return single_tensor_result(std::move(out));
}

ResultList add_tensor_kernel(const ArgumentList& args) {
  const double alpha =
      args.size() > 2 && !args[2].isNone() ? double_arg(args, 2, "aten::add") : 1.0;
  return binary_elementwise(args, "aten::add", BinaryKind::Add, alpha);
}

ResultList sub_tensor_kernel(const ArgumentList& args) {
  const double alpha =
      args.size() > 2 && !args[2].isNone() ? double_arg(args, 2, "aten::sub") : 1.0;
  return binary_elementwise(args, "aten::sub", BinaryKind::Sub, alpha);
}

ResultList mul_tensor_kernel(const ArgumentList& args) {
  return binary_elementwise(args, "aten::mul", BinaryKind::Mul, 1.0);
}

ResultList mul_scalar_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::mul");
  if (x.dtype == ScalarType::ComplexFloat ||
      x.dtype == ScalarType::ComplexDouble)
    fail("aten::mul", "complex dtype is not supported");
  const double s = double_arg(args, 1, "aten::mul");
  Tensor out = make_tensor(x.sizes, x.dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::mul");
  const int64_t n = numel_of(x.sizes);
  for (int64_t i = 0; i < n; ++i)
    store_scalar(oi.storage->data, oi.dtype, i,
                 load_scalar(x.storage->data, x.dtype, i) * s);
  return single_tensor_result(std::move(out));
}

ResultList relu_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::relu");
  Tensor out = make_tensor(x.sizes, x.dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::relu");
  const int64_t n = numel_of(x.sizes);
  for (int64_t i = 0; i < n; ++i) {
    const double v = load_scalar(x.storage->data, x.dtype, i);
    store_scalar(oi.storage->data, oi.dtype, i, v > 0.0 ? v : 0.0);
  }
  return single_tensor_result(std::move(out));
}

ResultList gt_scalar_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::gt");
  const double s = double_arg(args, 1, "aten::gt");
  Tensor out = make_tensor(x.sizes, ScalarType::Bool, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::gt");
  const int64_t n = numel_of(x.sizes);
  for (int64_t i = 0; i < n; ++i) {
    const bool v = load_scalar(x.storage->data, x.dtype, i) > s;
    static_cast<uint8_t*>(oi.storage->data)[i] = v ? 1u : 0u;
  }
  return single_tensor_result(std::move(out));
}

ResultList to_dtype_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::to");
  const ScalarType target = scalar_type_arg(args, 1, "aten::to");
  Tensor out = make_tensor(x.sizes, target, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::to");
  const int64_t n = numel_of(x.sizes);
  for (int64_t i = 0; i < n; ++i)
    store_scalar(oi.storage->data, target, i,
                 load_scalar(x.storage->data, x.dtype, i));
  return single_tensor_result(std::move(out));
}

// --- linear algebra kernels ---

ResultList transpose_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::t");
  if (x.sizes.size() != 2) fail("aten::t", "expected a 2-D tensor");
  const int64_t r = x.sizes[0];
  const int64_t c = x.sizes[1];
  Tensor out = make_tensor({c, r}, x.dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::t");
  for (int64_t i = 0; i < r; ++i)
    for (int64_t j = 0; j < c; ++j)
      store_scalar(oi.storage->data, oi.dtype, j * r + i,
                   load_scalar(x.storage->data, x.dtype, i * c + j));
  return single_tensor_result(std::move(out));
}

ResultList mm_kernel(const ArgumentList& args) {
  const TensorImpl& a = tensor_arg(args, 0, "aten::mm");
  const TensorImpl& b = tensor_arg(args, 1, "aten::mm");
  if (a.sizes.size() != 2 || b.sizes.size() != 2)
    fail("aten::mm", "expected 2-D operands");
  if (a.dtype != b.dtype) fail("aten::mm", "operand dtype mismatch");
  if (a.device != b.device) fail("aten::mm", "operand device mismatch");
  const int64_t m = a.sizes[0];
  const int64_t k = a.sizes[1];
  const int64_t n = b.sizes[1];
  if (b.sizes[0] != k) fail("aten::mm", "inner dimensions do not match");
  Tensor out = make_tensor({m, n}, a.dtype, a.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::mm");
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (int64_t p = 0; p < k; ++p)
        acc += load_scalar(a.storage->data, a.dtype, i * k + p) *
               load_scalar(b.storage->data, b.dtype, p * n + j);
      store_scalar(oi.storage->data, oi.dtype, i * n + j, acc);
    }
  }
  return single_tensor_result(std::move(out));
}

ResultList softmax_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::_softmax");
  const int64_t dim_arg = int_arg(args, 1, "aten::_softmax");
  const int64_t rank = static_cast<int64_t>(x.sizes.size());
  if (rank == 0) fail("aten::_softmax", "expected at least a 1-D tensor");
  int64_t dim = dim_arg < 0 ? dim_arg + rank : dim_arg;
  if (dim < 0 || dim >= rank) fail("aten::_softmax", "dim out of range");
  const int64_t dim_size = x.sizes[static_cast<size_t>(dim)];
  if (dim_size <= 0) fail("aten::_softmax", "softmax on an empty dimension");
  int64_t outer = 1;
  int64_t inner = 1;
  for (int64_t d = 0; d < dim; ++d) outer *= x.sizes[static_cast<size_t>(d)];
  for (int64_t d = dim + 1; d < rank; ++d)
    inner *= x.sizes[static_cast<size_t>(d)];
  Tensor out = make_tensor(x.sizes, x.dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::_softmax");
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t in = 0; in < inner; ++in) {
      double mx = -std::numeric_limits<double>::infinity();
      for (int64_t j = 0; j < dim_size; ++j) {
        const int64_t idx = (o * dim_size + j) * inner + in;
        mx = std::max(mx, load_scalar(x.storage->data, x.dtype, idx));
      }
      double sum = 0.0;
      for (int64_t j = 0; j < dim_size; ++j) {
        const int64_t idx = (o * dim_size + j) * inner + in;
        sum += std::exp(load_scalar(x.storage->data, x.dtype, idx) - mx);
      }
      for (int64_t j = 0; j < dim_size; ++j) {
        const int64_t idx = (o * dim_size + j) * inner + in;
        const double e =
            std::exp(load_scalar(x.storage->data, x.dtype, idx) - mx);
        store_scalar(oi.storage->data, oi.dtype, idx, e / sum);
      }
    }
  }
  return single_tensor_result(std::move(out));
}

ResultList max_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::max");
  const int64_t n = numel_of(x.sizes);
  if (n <= 0) fail("aten::max", "max over an empty tensor");
  double mx = load_scalar(x.storage->data, x.dtype, 0);
  for (int64_t i = 1; i < n; ++i)
    mx = std::max(mx, load_scalar(x.storage->data, x.dtype, i));
  Tensor out = make_tensor({}, x.dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::max");
  store_scalar(oi.storage->data, oi.dtype, 0, mx);
  return single_tensor_result(std::move(out));
}

ResultList index_select_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::index_select");
  const int64_t dim_arg = int_arg(args, 1, "aten::index_select");
  const TensorImpl& idx = tensor_arg(args, 2, "aten::index_select");
  if (idx.dtype != ScalarType::Long && idx.dtype != ScalarType::Int)
    fail("aten::index_select", "index tensor must be int64 or int32");
  if (idx.sizes.size() != 1)
    fail("aten::index_select", "index tensor must be 1-D");
  const int64_t rank = static_cast<int64_t>(x.sizes.size());
  if (rank == 0) fail("aten::index_select", "expected at least a 1-D tensor");
  int64_t dim = dim_arg < 0 ? dim_arg + rank : dim_arg;
  if (dim < 0 || dim >= rank)
    fail("aten::index_select", "dim out of range");
  const int64_t dim_size = x.sizes[static_cast<size_t>(dim)];
  int64_t outer = 1;
  int64_t inner = 1;
  for (int64_t d = 0; d < dim; ++d) outer *= x.sizes[static_cast<size_t>(d)];
  for (int64_t d = dim + 1; d < rank; ++d)
    inner *= x.sizes[static_cast<size_t>(d)];
  const int64_t idx_len = idx.sizes[0];
  std::vector<int64_t> out_sizes = x.sizes;
  out_sizes[static_cast<size_t>(dim)] = idx_len;
  Tensor out = make_tensor(out_sizes, x.dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::index_select");
  const size_t es = scalar_itemsize(x.dtype);
  const auto* src = static_cast<const char*>(x.storage->data);
  auto* dst = static_cast<char*>(oi.storage->data);
  const int64_t row_bytes = inner * static_cast<int64_t>(es);
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t k = 0; k < idx_len; ++k) {
      int64_t sel = 0;
      if (idx.dtype == ScalarType::Long)
        sel = static_cast<const int64_t*>(idx.storage->data)[k];
      else
        sel = static_cast<const int32_t*>(idx.storage->data)[k];
      if (sel < 0 || sel >= dim_size)
        fail("aten::index_select", "index out of range");
      const char* srow = src + (o * dim_size + sel) * row_bytes;
      char* drow = dst + (o * idx_len + k) * row_bytes;
      if (row_bytes > 0) std::memcpy(drow, srow, static_cast<size_t>(row_bytes));
    }
  }
  return single_tensor_result(std::move(out));
}

std::pair<int64_t, int64_t> pair_arg(const ArgumentList& args, size_t i,
                                     const char* op, const char* name) {
  std::vector<int64_t> v = int_list_arg(args, i, op);
  if (v.size() == 1) v.push_back(v[0]);
  if (v.size() != 2)
    fail(op, std::string(name) + " must have 1 or 2 elements");
  return {v[0], v[1]};
}

ResultList conv2d_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::conv2d");
  const TensorImpl& w = tensor_arg(args, 1, "aten::conv2d");
  if (x.sizes.size() != 4) fail("aten::conv2d", "input must be 4-D (NCHW)");
  if (w.sizes.size() != 4)
    fail("aten::conv2d", "weight must be 4-D (OIHW)");
  if (x.dtype != w.dtype) fail("aten::conv2d", "dtype mismatch");
  if (x.device != w.device) fail("aten::conv2d", "device mismatch");
  const auto [sh, sw] = pair_arg(args, 3, "aten::conv2d", "stride");
  const auto [ph, pw] = pair_arg(args, 4, "aten::conv2d", "padding");
  const auto [dh, dw] = pair_arg(args, 5, "aten::conv2d", "dilation");
  const int64_t groups = int_arg(args, 6, "aten::conv2d");
  if (sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || groups <= 0)
    fail("aten::conv2d", "stride, dilation, and groups must be positive");
  const int64_t N = x.sizes[0], C = x.sizes[1], H = x.sizes[2], W = x.sizes[3];
  const int64_t O = w.sizes[0], Cg = w.sizes[1], KH = w.sizes[2], KW = w.sizes[3];
  if (C % groups != 0 || O % groups != 0 || Cg != C / groups)
    fail("aten::conv2d", "channel/group dimensions do not match");
  const int64_t OH = (H + 2 * ph - dh * (KH - 1) - 1) / sh + 1;
  const int64_t OW = (W + 2 * pw - dw * (KW - 1) - 1) / sw + 1;
  if (OH <= 0 || OW <= 0)
    fail("aten::conv2d", "output spatial dimensions must be positive");

  const TensorImpl* bias = nullptr;
  if (args.size() > 2 && !args[2].isNone()) {
    bias = &tensor_arg(args, 2, "aten::conv2d");
    if (bias->dtype != x.dtype) fail("aten::conv2d", "bias dtype mismatch");
    if (numel_of(bias->sizes) != O)
      fail("aten::conv2d", "bias must have one element per output channel");
  }

  Tensor out = make_tensor({N, O, OH, OW}, x.dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::conv2d");
  const int64_t ogroup = O / groups;
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t o = 0; o < O; ++o) {
      const int64_t g = o / ogroup;
      const int64_t c_base = g * Cg;
      const double b = bias != nullptr
                           ? load_scalar(bias->storage->data, x.dtype, o)
                           : 0.0;
      for (int64_t oy = 0; oy < OH; ++oy) {
        for (int64_t ox = 0; ox < OW; ++ox) {
          double acc = b;
          for (int64_t c = 0; c < Cg; ++c) {
            const int64_t xc = c_base + c;
            for (int64_t ky = 0; ky < KH; ++ky) {
              const int64_t iy = oy * sh + ky * dh - ph;
              if (iy < 0 || iy >= H) continue;
              for (int64_t kx = 0; kx < KW; ++kx) {
                const int64_t ix = ox * sw + kx * dw - pw;
                if (ix < 0 || ix >= W) continue;
                const int64_t xi = ((n * C + xc) * H + iy) * W + ix;
                const int64_t wi = ((o * Cg + c) * KH + ky) * KW + kx;
                acc += load_scalar(x.storage->data, x.dtype, xi) *
                       load_scalar(w.storage->data, w.dtype, wi);
              }
            }
          }
          const int64_t o_flat = ((n * O + o) * OH + oy) * OW + ox;
          store_scalar(oi.storage->data, oi.dtype, o_flat, acc);
        }
      }
    }
  }
  return single_tensor_result(std::move(out));
}

// --- reductions ---

ResultList sum_dim_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::sum");
  std::vector<int64_t> dims = int_list_arg(args, 1, "aten::sum");
  const bool keepdim = bool_arg(args, 2, false, "aten::sum");
  ScalarType out_dtype = x.dtype;
  if (args.size() > 3 && args[3].isScalarType())
    out_dtype = args[3].toScalarType();

  const size_t rank = x.sizes.size();
  std::vector<bool> reduce(rank, false);
  if (dims.empty()) {
    for (size_t d = 0; d < rank; ++d) reduce[d] = true;
  } else {
    for (int64_t raw : dims) {
      int64_t d = raw < 0 ? raw + static_cast<int64_t>(rank) : raw;
      if (d < 0 || d >= static_cast<int64_t>(rank))
        fail("aten::sum", "dim out of range");
      reduce[static_cast<size_t>(d)] = true;
    }
  }
  std::vector<int64_t> out_sizes;
  for (size_t d = 0; d < rank; ++d) {
    if (reduce[d]) {
      if (keepdim) out_sizes.push_back(1);
    } else {
      out_sizes.push_back(x.sizes[d]);
    }
  }
  std::vector<int64_t> out_strides(out_sizes.size(), 1);
  for (size_t d = out_sizes.size(); d-- > 1;)
    out_strides[d - 1] = out_strides[d] * out_sizes[d];
  std::vector<int> dim_map(rank, -1);
  size_t next_out = 0;
  for (size_t d = 0; d < rank; ++d) {
    if (reduce[d]) {
      if (keepdim) ++next_out;
    } else {
      dim_map[d] = static_cast<int>(next_out++);
    }
  }
  const int64_t out_n = numel_of(out_sizes);
  std::vector<double> acc(static_cast<size_t>(out_n), 0.0);
  const int64_t n = numel_of(x.sizes);
  std::vector<int64_t> coords;
  for (int64_t i = 0; i < n; ++i) {
    linear_to_coords(i, x.sizes, coords);
    int64_t out_idx = 0;
    for (size_t d = 0; d < rank; ++d) {
      if (dim_map[d] >= 0)
        out_idx += coords[d] * out_strides[static_cast<size_t>(dim_map[d])];
    }
    acc[static_cast<size_t>(out_idx)] +=
        load_scalar(x.storage->data, x.dtype, i);
  }
  Tensor out = make_tensor(out_sizes, out_dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::sum");
  for (int64_t i = 0; i < out_n; ++i)
    store_scalar(oi.storage->data, out_dtype, i, acc[static_cast<size_t>(i)]);
  return single_tensor_result(std::move(out));
}

ResultList mean_kernel(const ArgumentList& args) {
  const TensorImpl& x = tensor_arg(args, 0, "aten::mean");
  ScalarType out_dtype = x.dtype;
  if (args.size() > 1 && args[1].isScalarType())
    out_dtype = args[1].toScalarType();
  const int64_t n = numel_of(x.sizes);
  double sum = 0.0;
  for (int64_t i = 0; i < n; ++i)
    sum += load_scalar(x.storage->data, x.dtype, i);
  const double mean = n > 0 ? sum / static_cast<double>(n) : 0.0;
  Tensor out = make_tensor({}, out_dtype, x.device);
  const TensorImpl& oi = impl_or_throw(out, "aten::mean");
  store_scalar(oi.storage->data, out_dtype, 0, mean);
  return single_tensor_result(std::move(out));
}

} // namespace

void register_builtin_operators(OperatorRegistry& reg) {
  auto add = [&](const std::string& name, const std::string& overload,
                 std::vector<Argument> args, KernelFn fn,
                 [[maybe_unused]] bool cuda_kernel = false) {
    const std::string key = operator_key(name, overload);
    std::shared_ptr<OperatorEntry> entry;
    auto it = reg.entries.find(key);
    if (it == reg.entries.end()) {
      entry = std::make_shared<OperatorEntry>();
      reg.entries.emplace(key, entry);
    } else {
      entry = it->second;
    }
    entry->schema = OperatorSchema(name, overload, std::move(args),
                                   {Argument("0", ArgKind::Tensor)});
    entry->has_schema = true;
    if (fn != nullptr) {
      entry->kernels.push_back(
          KernelEntry{BackendId::cpu(), Functionality::Dense, fn});
#ifdef SONICBOOM_USE_CUDA
      if (cuda_kernel)
        entry->kernels.push_back(
            KernelEntry{BackendId::cuda(), Functionality::Dense, fn});
#endif
    }
  };

  add("aten::mm", "",
      {Argument("self", ArgKind::Tensor), Argument("mat2", ArgKind::Tensor)},
      &mm_kernel);
  add("aten::t", "", {Argument("self", ArgKind::Tensor)}, &transpose_kernel);
  add("aten::_softmax", "",
      {Argument("self", ArgKind::Tensor), Argument("dim", ArgKind::Int),
       Argument("half_to_float", ArgKind::Bool)},
      &softmax_kernel);
  add("aten::max", "", {Argument("self", ArgKind::Tensor)}, &max_kernel);
  add("aten::index_select", "",
      {Argument("self", ArgKind::Tensor), Argument("dim", ArgKind::Int),
       Argument("index", ArgKind::Tensor)},
      &index_select_kernel);
  add("aten::conv2d", "",
      {Argument("self", ArgKind::Tensor), Argument("weight", ArgKind::Tensor),
       Argument("bias", ArgKind::OptionalTensor),
       Argument("stride", ArgKind::IntList),
       Argument("padding", ArgKind::IntList),
       Argument("dilation", ArgKind::IntList),
       Argument("groups", ArgKind::Int)},
      &conv2d_kernel);
  // Schema-only error-path operator: no CPU kernel, so calling it throws.
  add("aten::cudnn_convolution", "",
      {Argument("self", ArgKind::Tensor), Argument("weight", ArgKind::Tensor),
       Argument("padding", ArgKind::IntList),
       Argument("stride", ArgKind::IntList),
       Argument("dilation", ArgKind::IntList),
       Argument("groups", ArgKind::Int),
       Argument("benchmark", ArgKind::Bool),
       Argument("deterministic", ArgKind::Bool),
       Argument("allow_tf32", ArgKind::Bool)},
      nullptr);

  add("aten::add", "Tensor",
      {Argument("self", ArgKind::Tensor), Argument("other", ArgKind::Tensor),
       Argument("alpha", ArgKind::Scalar)},
      &add_tensor_kernel, true);
  add("aten::sub", "Tensor",
      {Argument("self", ArgKind::Tensor), Argument("other", ArgKind::Tensor),
       Argument("alpha", ArgKind::Scalar)},
      &sub_tensor_kernel, true);
  add("aten::mul", "Tensor",
      {Argument("self", ArgKind::Tensor), Argument("other", ArgKind::Tensor)},
      &mul_tensor_kernel, true);
  add("aten::mul", "Scalar",
      {Argument("self", ArgKind::Tensor), Argument("other", ArgKind::Scalar)},
      &mul_scalar_kernel);
  add("aten::relu", "", {Argument("self", ArgKind::Tensor)}, &relu_kernel);
  add("aten::gt", "Scalar",
      {Argument("self", ArgKind::Tensor), Argument("other", ArgKind::Scalar)},
      &gt_scalar_kernel);
  add("aten::to", "dtype",
      {Argument("self", ArgKind::Tensor), Argument("dtype", ArgKind::ScalarType),
       Argument("non_blocking", ArgKind::Bool),
       Argument("copy", ArgKind::Bool),
       Argument("memory_format", ArgKind::MemoryFormat)},
      &to_dtype_kernel);
  add("aten::sum", "dim_IntList",
      {Argument("self", ArgKind::Tensor), Argument("dim", ArgKind::IntList),
       Argument("keepdim", ArgKind::Bool),
       Argument("dtype", ArgKind::ScalarType)},
      &sum_dim_kernel);
  add("aten::mean", "",
      {Argument("self", ArgKind::Tensor),
       Argument("dtype", ArgKind::ScalarType)},
      &mean_kernel);
}

} // namespace detail
} // namespace nt
