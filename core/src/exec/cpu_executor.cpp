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

// The CPU Boom executor: the CPU peer of device::DeviceGraph.
//
// A Blade (S-Expr) document is lowered to Boom IR (compiler::bladeToBoom), run
// through the same semantic-neutral pass phase the device executor uses
// (BufferReusePass), and handed back as a planner::Graph (boomToGraph). Every
// tensor then gets one host buffer (class sharing from the pass is honoured),
// constants are materialized once, and a run is: copy the bound inputs in, run
// the nodes in order, copy the outputs out.
//
// Node kernels are, in order of preference:
//   - the existing SonicBoom CPU kernels (nn::* / training::*),
//   - native-torch CPU kernels through the direct-call adapter in
//     core/layer1/adapter/aten_cpu.{h,cpp} (non-owning views, `_out` kernels,
//     no dispatcher) where no SonicBoom kernel exists (conv2d, max_pool2d,
//     dense matmul/bmm),
//   - small inline loops for pure data movement (reshape, permute, broadcast,
//     reduction, gather).
//
// This replaces the retired S-Expr → MLIR/linalg → LLVM JIT CPU path: the
// executable facade (sx::Executable) is unchanged, the lowering behind it is
// Bloom IR.

#include <sonicboom/sx/exec.h>

#include "sonicboom/compiler/BladeToBoom.h"
#include "sonicboom/compiler/BoomConversion.h"
#include "sonicboom/compiler/BoomPasses.h"
#include "sonicboom/compiler/BoomStage.h"
#include "sonicboom/nn/activation.h"
#include "sonicboom/nn/elementwise.h"
#include "sonicboom/nn/norm.h"
#include "sonicboom/nn/rope.h"
#include "sonicboom/nn/softmax.h"
#include "sonicboom/planner/device_glue.h"
#include "sonicboom/planner/graph.h"
#include "sonicboom/planner/ir_passes.h"
#include "sonicboom/planner/op_kind.h"
#include "sonicboom/training/adamw.h"
#include "sonicboom/training/backward.h"
#include "sonicboom/training/clip_grad_norm.h"

#include "../../layer1/adapter/aten_cpu.h"

#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/MLIRContext.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sonicboom::sx {

namespace {

using planner::GraphNodeDesc;
using planner::OpKind;
using planner::TensorDesc;
using planner::TensorId;

// --- shape helpers ----------------------------------------------------------

std::int64_t numel_of(const std::vector<std::int64_t>& shape) {
  std::int64_t n = 1;
  for (std::int64_t d : shape) n *= d;
  return n;
}

std::vector<std::int64_t> row_major_strides(
    const std::vector<std::int64_t>& shape) {
  std::vector<std::int64_t> s(shape.size(), 1);
  for (std::size_t i = shape.size(); i-- > 1;)
    s[i - 1] = s[i] * shape[i];
  return s;
}

// The source's stride along each output axis: right-aligned, 0 where the
// source has a 1 that the output expands (numpy broadcasting).
std::vector<std::int64_t> broadcast_strides(
    const std::vector<std::int64_t>& out_shape,
    const std::vector<std::int64_t>& src_shape) {
  std::vector<std::int64_t> out(out_shape.size(), 0);
  if (src_shape.size() > out_shape.size()) return out;
  const auto src = row_major_strides(src_shape);
  const std::size_t lead = out_shape.size() - src_shape.size();
  for (std::size_t i = 0; i < src_shape.size(); ++i) {
    const std::size_t oi = lead + i;
    out[oi] = src_shape[i] == 1 && out_shape[oi] != 1 ? 0 : src[i];
  }
  return out;
}

// --- node attributes --------------------------------------------------------

const Attribute* find_attr(const GraphNodeDesc& node, std::string_view name) {
  for (const Attribute& a : node.attributes)
    if (a.name == name) return &a;
  return nullptr;
}

std::int64_t int_attr(const GraphNodeDesc& node, std::string_view name,
                      std::int64_t fallback) {
  const Attribute* a = find_attr(node, name);
  if (a == nullptr) return fallback;
  if (const auto* v = std::get_if<std::int64_t>(&a->value)) return *v;
  if (const auto* v = std::get_if<double>(&a->value))
    return static_cast<std::int64_t>(*v);
  if (const auto* v = std::get_if<bool>(&a->value)) return *v ? 1 : 0;
  return fallback;
}

float float_attr(const GraphNodeDesc& node, std::string_view name,
                 float fallback) {
  const Attribute* a = find_attr(node, name);
  if (a == nullptr) return fallback;
  if (const auto* v = std::get_if<double>(&a->value))
    return static_cast<float>(*v);
  if (const auto* v = std::get_if<std::int64_t>(&a->value))
    return static_cast<float>(*v);
  return fallback;
}

std::vector<std::int64_t> ints_attr(const GraphNodeDesc& node,
                                    std::string_view name) {
  const Attribute* a = find_attr(node, name);
  if (a == nullptr) return {};
  if (const auto* v = std::get_if<std::vector<std::int64_t>>(&a->value))
    return *v;
  if (const auto* v = std::get_if<std::int64_t>(&a->value)) return {*v};
  return {};
}

std::vector<std::int64_t> ints_attr_or(const GraphNodeDesc& node,
                                       std::string_view name,
                                       std::vector<std::int64_t> fallback) {
  const Attribute* a = find_attr(node, name);
  if (a == nullptr) return fallback;
  if (const auto* v = std::get_if<std::vector<std::int64_t>>(&a->value))
    return *v;
  if (const auto* v = std::get_if<std::int64_t>(&a->value)) return {*v};
  return fallback;
}

// A spatial attribute: either a single integer applied to both axes or a
// two-integer `(H W)` list.
std::pair<std::int64_t, std::int64_t>
int_pair_attr(const GraphNodeDesc& node, std::string_view name,
              std::int64_t fallback_h, std::int64_t fallback_w) {
  const auto v = ints_attr(node, name);
  if (v.empty()) return {fallback_h, fallback_w};
  if (v.size() == 1) return {v[0], v[0]};
  if (v.size() == 2) return {v[0], v[1]};
  return {fallback_h, fallback_w};
}

std::string node_text(const GraphNodeDesc& node) {
  return "node #" + std::to_string(node.id.value) + " '" + node.name + "' (" +
         planner::op_kind_name(node.op) + ")";
}

// --- constants --------------------------------------------------------------

// Host bytes of a parameter. An inline parameter is converted from its values;
// an external one takes the bytes load_external_weights already resolved.
bool parameter_bytes(const Parameter& p,
                     const std::unordered_map<std::string, Bytes>& weights,
                     std::vector<std::byte>* out, std::string* error) {
  const std::int64_t n = numel(p.type);
  if (const auto* external = std::get_if<ExternalData>(&p.data)) {
    (void)external;
    auto it = weights.find(p.name);
    if (it == weights.end()) {
      *error = "parameter '" + p.name +
               "' is external data but no sidecar bytes were supplied";
      return false;
    }
    const std::uint64_t expected =
        static_cast<std::uint64_t>(n) * dtype_size(p.type.dtype);
    if (it->second.size() != expected) {
      *error = "parameter '" + p.name + "' holds " +
               std::to_string(it->second.size()) + " bytes but its type has " +
               std::to_string(expected);
      return false;
    }
    *out = it->second;
    return true;
  }
  const auto* values = std::get_if<ValuesData>(&p.data);
  if (values == nullptr) {
    *error = "parameter '" + p.name + "' has no data";
    return false;
  }
  if (static_cast<std::int64_t>(values->values.size()) != n) {
    *error = "parameter '" + p.name + "' holds " +
             std::to_string(values->values.size()) + " values but its type has " +
             std::to_string(n);
    return false;
  }

  switch (p.type.dtype) {
  case DType::Float32: {
    out->resize(static_cast<std::size_t>(n) * sizeof(float));
    auto* dst = reinterpret_cast<float*>(out->data());
    for (std::int64_t i = 0; i < n; ++i) {
      if (const auto* d = std::get_if<double>(&values->values[i]))
        dst[i] = static_cast<float>(*d);
      else
        dst[i] =
            static_cast<float>(std::get<std::int64_t>(values->values[i]));
    }
    return true;
  }
  case DType::Int32: {
    out->resize(static_cast<std::size_t>(n) * sizeof(std::int32_t));
    auto* dst = reinterpret_cast<std::int32_t*>(out->data());
    for (std::int64_t i = 0; i < n; ++i) {
      if (const auto* v = std::get_if<std::int64_t>(&values->values[i]))
        dst[i] = static_cast<std::int32_t>(*v);
      else
        dst[i] =
            static_cast<std::int32_t>(std::get<double>(values->values[i]));
    }
    return true;
  }
  case DType::Int64: {
    out->resize(static_cast<std::size_t>(n) * sizeof(std::int64_t));
    auto* dst = reinterpret_cast<std::int64_t*>(out->data());
    for (std::int64_t i = 0; i < n; ++i) {
      if (const auto* v = std::get_if<std::int64_t>(&values->values[i]))
        dst[i] = *v;
      else
        dst[i] = static_cast<std::int64_t>(
            std::get<double>(values->values[i]));
    }
    return true;
  }
  default:
    *error = "parameter '" + p.name + "' has dtype " +
             std::string(dtype_name(p.type.dtype)) +
             ", which the CPU executor cannot materialize from values";
    return false;
  }
}

// --- inline kernels (data movement and simple elementwise) ------------------

void add_broadcast_kernel(const float* a, const float* b, float* out,
                          const std::int64_t* dims,
                          const std::int64_t* sa, const std::int64_t* sb,
                          int64_t rank, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) {
    std::int64_t rem = i, oa = 0, ob = 0;
    for (int64_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % dims[d];
      rem /= dims[d];
      oa += c * sa[d];
      ob += c * sb[d];
    }
    out[i] = a[oa] + b[ob];
  }
}

void mul_broadcast_kernel(const float* a, const float* b, float* out,
                          const std::int64_t* dims,
                          const std::int64_t* sa, const std::int64_t* sb,
                          int64_t rank, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) {
    std::int64_t rem = i, oa = 0, ob = 0;
    for (int64_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % dims[d];
      rem /= dims[d];
      oa += c * sa[d];
      ob += c * sb[d];
    }
    out[i] = a[oa] * b[ob];
  }
}

void relu_kernel(const float* x, float* out, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i)
    out[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

// Sum over the axes whose bit is set in MASK, into the row-major output. With
// keepdims the output keeps the input rank (size-1 reduced axes), so surviving
// input axis d is output axis d; without it they are compacted to the left.
void reduce_sum_kernel(const float* x, float* out,
                       const std::vector<std::int64_t>& in_shape,
                       const std::vector<std::int64_t>& out_shape,
                       std::uint64_t mask, std::int64_t n_in,
                       bool mean) {
  const std::size_t rank = in_shape.size();
  const auto out_strides = row_major_strides(out_shape);
  const std::int64_t n_out = numel_of(out_shape);
  for (std::int64_t i = 0; i < n_out; ++i) out[i] = 0.0f;
  const bool keepdims = out_shape.size() == in_shape.size();
  std::vector<std::size_t> out_axis_of(rank, 0);
  std::size_t oi = 0;
  std::int64_t count = 1;
  for (std::size_t d = 0; d < rank; ++d) {
    if ((mask >> d) & 1u) {
      count *= in_shape[d];
    } else {
      out_axis_of[d] = keepdims ? d : oi++;
    }
  }
  for (std::int64_t i = 0; i < n_in; ++i) {
    std::int64_t rem = i, idx = 0;
    for (std::size_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % in_shape[d];
      rem /= in_shape[d];
      if (!((mask >> d) & 1u)) idx += c * out_strides[out_axis_of[d]];
    }
    out[idx] += x[i];
  }
  if (mean && count > 1) {
    const float inv = 1.0f / static_cast<float>(count);
    for (std::int64_t i = 0; i < n_out; ++i) out[i] *= inv;
  }
}

// Row gather from a [rows, dim] table with int32 indices.
void gather_rows_kernel(const float* table, const std::int32_t* ids,
                        float* out, std::int64_t rows, std::int64_t dim) {
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::int32_t id = ids[r];
    if (id < 0) continue;
    std::memcpy(out + r * dim, table + static_cast<std::int64_t>(id) * dim,
                static_cast<std::size_t>(dim) * sizeof(float));
  }
}

// out[dst_strides] = x[src_strides] over the output's shape (permute).
void permute_kernel(const float* x, float* out,
                    const std::vector<std::int64_t>& out_shape,
                    const std::vector<std::int64_t>& src_strides,
                    std::int64_t n) {
  const std::size_t rank = out_shape.size();
  for (std::int64_t i = 0; i < n; ++i) {
    std::int64_t rem = i, src = 0;
    for (std::size_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % out_shape[d];
      rem /= out_shape[d];
      src += c * src_strides[d];
    }
    out[i] = x[src];
  }
}

// NCHW pad copy: FILL outside the source, source contents inside. The
// destination is [N, C, H + pad_t + pad_b, W + pad_l + pad_r].
void pad_nchw_kernel(float* dst, const float* src, std::int64_t N,
                     std::int64_t C, std::int64_t H, std::int64_t W,
                     std::int64_t pad_t, std::int64_t pad_l,
                     std::int64_t pad_b, std::int64_t pad_r, float fill) {
  const std::int64_t hp = H + pad_t + pad_b;
  const std::int64_t wp = W + pad_l + pad_r;
  const std::int64_t plane = hp * wp;
  for (std::int64_t nc = 0; nc < N * C; ++nc) {
    float* d = dst + nc * plane;
    std::fill(d, d + plane, fill);
    const float* s = src + nc * (H * W);
    for (std::int64_t y = 0; y < H; ++y)
      std::memcpy(d + (y + pad_t) * wp + pad_l, s + y * W,
                  static_cast<std::size_t>(W) * sizeof(float));
  }
}

// --- forward-mode primitives (round 25) -------------------------------------
//
// The `.def` operator catalog's forward-only primitives: grouped 1-D
// convolution, constant padding, repeat-interleave, chunk, general slicing,
// concatenation, layer normalisation, L2 normalisation and the activation
// functions. They are the vocabulary a flow/diffusion estimator is written in.
// Every kernel runs in a fixed index order with double accumulators, so the
// values are reproducible and match the device kernels to near-ulp.

enum class UnaryFn {
  Sin,
  Cos,
  Tanh,
  Exp,
  Sqrt,
  Mish,
  GeluExact,
  GeluTanh,
  Sigmoid,
  Silu,
  Elu,
};

float unary_value(UnaryFn fn, float xin) {
  const double v = static_cast<double>(xin);
  switch (fn) {
  case UnaryFn::Sin:
    return static_cast<float>(std::sin(v));
  case UnaryFn::Cos:
    return static_cast<float>(std::cos(v));
  case UnaryFn::Tanh:
    return static_cast<float>(std::tanh(v));
  case UnaryFn::Exp:
    return static_cast<float>(std::exp(v));
  case UnaryFn::Sqrt:
    return static_cast<float>(std::sqrt(v));
  case UnaryFn::Mish: {
    // softplus with PyTorch's threshold: above 20 the exp/log loses all
    // precision and softplus(x) is x.
    const double sp = v > 20.0 ? v : std::log1p(std::exp(v));
    return static_cast<float>(v * std::tanh(sp));
  }
  case UnaryFn::GeluExact:
    return static_cast<float>(0.5 * v * (1.0 + std::erf(v * 0.7071067811865476)));
  case UnaryFn::GeluTanh:
    return static_cast<float>(
        0.5 * v *
        (1.0 + std::tanh(0.7978845608028654 *
                         (v + 0.044715 * v * v * v))));
  case UnaryFn::Sigmoid:
    return static_cast<float>(1.0 / (1.0 + std::exp(-v)));
  case UnaryFn::Silu:
    return static_cast<float>(v / (1.0 + std::exp(-v)));
  case UnaryFn::Elu:
    return static_cast<float>(v > 0.0 ? v : std::expm1(v));
  }
  return 0.0f;
}

void unary_kernel(const float* x, float* out, std::int64_t n, UnaryFn fn) {
  for (std::int64_t i = 0; i < n; ++i) out[i] = unary_value(fn, x[i]);
}

// out[out_index] = x[sum_d (out_index[d] + starts[d]) * src_strides[d]].
// This is a rank-preserving slice: `starts[d]` is the first source index on
// output axis d, and `src_strides` the source's stride along it (so the legacy
// last-axis offset/length/stride form is starts.back() = offset with
// src_strides.back() = stride).
void slice_copy_kernel(const float* x, float* out,
                       const std::vector<std::int64_t>& out_dims,
                       const std::vector<std::int64_t>& src_strides,
                       const std::vector<std::int64_t>& starts,
                       std::int64_t n_out) {
  const std::size_t rank = out_dims.size();
  for (std::int64_t i = 0; i < n_out; ++i) {
    std::int64_t rem = i, src = 0;
    for (std::size_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % out_dims[d];
      rem /= out_dims[d];
      src += (c + starts[d]) * src_strides[d];
    }
    out[i] = x[src];
  }
}

// Constant padding: `begins[d]`/`ends[d]` were validated non-negative by the
// shape rule; out-of-source positions hold `value`.
void pad_kernel(const float* x, float* out,
                const std::vector<std::int64_t>& out_dims,
                const std::vector<std::int64_t>& in_dims,
                const std::vector<std::int64_t>& begins, float value,
                std::int64_t n_out) {
  const std::size_t rank = out_dims.size();
  const auto in_strides = row_major_strides(in_dims);
  for (std::int64_t i = 0; i < n_out; ++i) {
    std::int64_t rem = i, src = 0;
    bool inside = true;
    for (std::size_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % out_dims[d];
      rem /= out_dims[d];
      const std::int64_t s = c - begins[d];
      if (s < 0 || s >= in_dims[d]) {
        inside = false;
        break;
      }
      src += s * in_strides[d];
    }
    out[i] = inside ? x[src] : value;
  }
}

void repeat_interleave_kernel(const float* x, float* out,
                              const std::vector<std::int64_t>& out_dims,
                              const std::vector<std::int64_t>& in_dims,
                              std::size_t axis, std::int64_t repeats,
                              std::int64_t n_out) {
  const std::size_t rank = out_dims.size();
  const auto in_strides = row_major_strides(in_dims);
  for (std::int64_t i = 0; i < n_out; ++i) {
    std::int64_t rem = i, src = 0;
    for (std::size_t d = rank; d-- > 0;) {
      std::int64_t c = rem % out_dims[d];
      rem /= out_dims[d];
      if (d == axis) c /= repeats;
      src += c * in_strides[d];
    }
    out[i] = x[src];
  }
}

// Grouped 1-D convolution, NCL layout. The inner accumulation order is fixed
// (group channel, then kernel tap), and a padded tap contributes nothing.
void conv1d_kernel(const float* x, const float* w, const float* bias,
                   float* out, std::int64_t B, std::int64_t C, std::int64_t L,
                   std::int64_t O, std::int64_t K, std::int64_t Lout,
                   std::int64_t stride, std::int64_t padding,
                   std::int64_t dilation, std::int64_t groups) {
  const std::int64_t cpg = C / groups;
  const std::int64_t opg = O / groups;
  for (std::int64_t b = 0; b < B; ++b) {
    for (std::int64_t o = 0; o < O; ++o) {
      const std::int64_t c0 = (o / opg) * cpg;
      for (std::int64_t l = 0; l < Lout; ++l) {
        double acc = 0.0;
        for (std::int64_t c = 0; c < cpg; ++c) {
          const float* xr = x + (b * C + c0 + c) * L;
          const float* wr = w + (o * cpg + c) * K;
          for (std::int64_t k = 0; k < K; ++k) {
            const std::int64_t pos = l * stride - padding + k * dilation;
            if (pos >= 0 && pos < L)
              acc += static_cast<double>(xr[pos]) * static_cast<double>(wr[k]);
          }
        }
        if (bias != nullptr) acc += static_cast<double>(bias[o]);
        out[(b * O + o) * Lout + l] = static_cast<float>(acc);
      }
    }
  }
}

// Grouped 2-D convolution (cross-correlation), NCHW layout, weight
// [O, C/groups, kH, kW]. Accumulation is double in fixed (channel, kh, kw)
// order and padded taps contribute nothing.
void conv2d_kernel(const float* x, const float* w, const float* bias,
                   float* out, std::int64_t B, std::int64_t C,
                   std::int64_t H, std::int64_t W, std::int64_t O,
                   std::int64_t kH, std::int64_t kW, std::int64_t Hout,
                   std::int64_t Wout, std::int64_t sH, std::int64_t sW,
                   std::int64_t pH, std::int64_t pW, std::int64_t dH,
                   std::int64_t dW, std::int64_t groups) {
  const std::int64_t cpg = C / groups;
  const std::int64_t opg = O / groups;
  for (std::int64_t b = 0; b < B; ++b) {
    for (std::int64_t o = 0; o < O; ++o) {
      const std::int64_t c0 = (o / opg) * cpg;
      for (std::int64_t oh = 0; oh < Hout; ++oh) {
        for (std::int64_t ow = 0; ow < Wout; ++ow) {
          double acc = 0.0;
          for (std::int64_t c = 0; c < cpg; ++c) {
            const float* xr = x + ((b * C + c0 + c) * H) * W;
            const float* wr = w + ((o * cpg + c) * kH) * kW;
            for (std::int64_t kh = 0; kh < kH; ++kh) {
              const std::int64_t ih = oh * sH - pH + kh * dH;
              if (ih < 0 || ih >= H) continue;
              for (std::int64_t kw = 0; kw < kW; ++kw) {
                const std::int64_t iw = ow * sW - pW + kw * dW;
                if (iw < 0 || iw >= W) continue;
                acc += static_cast<double>(xr[ih * W + iw]) *
                       static_cast<double>(wr[kh * kW + kw]);
              }
            }
          }
          if (bias != nullptr) acc += static_cast<double>(bias[o]);
          out[((b * O + o) * Hout + oh) * Wout + ow] =
              static_cast<float>(acc);
        }
      }
    }
  }
}

// Grouped transposed 2-D convolution, NCHW layout, weight
// [C, O/groups, kH, kW], dilation 1. Output-gather formulation so every output
// element accumulates in a fixed (channel, kh, kw) order.
void conv_transpose2d_kernel(const float* x, const float* w,
                             const float* bias, float* out, std::int64_t B,
                             std::int64_t C, std::int64_t H, std::int64_t W,
                             std::int64_t O, std::int64_t kH, std::int64_t kW,
                             std::int64_t Hout, std::int64_t Wout,
                             std::int64_t sH, std::int64_t sW,
                             std::int64_t pH, std::int64_t pW,
                             std::int64_t groups) {
  const std::int64_t ipg = C / groups;
  const std::int64_t opg = O / groups;
  for (std::int64_t b = 0; b < B; ++b) {
    for (std::int64_t oc = 0; oc < O; ++oc) {
      const std::int64_t g = oc / opg;
      const std::int64_t ocg = oc % opg;
      for (std::int64_t oh = 0; oh < Hout; ++oh) {
        for (std::int64_t ow = 0; ow < Wout; ++ow) {
          double acc = 0.0;
          for (std::int64_t icl = 0; icl < ipg; ++icl) {
            const std::int64_t ic = g * ipg + icl;
            const float* xr = x + ((b * C + ic) * H) * W;
            const float* wr = w + ((ic * opg + ocg) * kH) * kW;
            for (std::int64_t kh = 0; kh < kH; ++kh) {
              const std::int64_t t = oh + pH - kh;
              if (t < 0 || t % sH != 0) continue;
              const std::int64_t ih = t / sH;
              if (ih >= H) continue;
              for (std::int64_t kw = 0; kw < kW; ++kw) {
                const std::int64_t u = ow + pW - kw;
                if (u < 0 || u % sW != 0) continue;
                const std::int64_t iw = u / sW;
                if (iw >= W) continue;
                acc += static_cast<double>(xr[ih * W + iw]) *
                       static_cast<double>(wr[kh * kW + kw]);
              }
            }
          }
          if (bias != nullptr) acc += static_cast<double>(bias[oc]);
          out[((b * O + oc) * Hout + oh) * Wout + ow] =
              static_cast<float>(acc);
        }
      }
    }
  }
}

void greater_broadcast_kernel(const float* a, const float* b, float* out,
                              const std::int64_t* dims,
                              const std::int64_t* sa,
                              const std::int64_t* sb, int64_t rank,
                              std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) {
    std::int64_t rem = i, oa = 0, ob = 0;
    for (int64_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % dims[d];
      rem /= dims[d];
      oa += c * sa[d];
      ob += c * sb[d];
    }
    out[i] = a[oa] > b[ob] ? 1.0f : 0.0f;
  }
}

void remainder_broadcast_kernel(const float* a, const float* b, float* out,
                                const std::int64_t* dims,
                                const std::int64_t* sa,
                                const std::int64_t* sb, int64_t rank,
                                std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) {
    std::int64_t rem = i, oa = 0, ob = 0;
    for (int64_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % dims[d];
      rem /= dims[d];
      oa += c * sa[d];
      ob += c * sb[d];
    }
    const double x = a[oa], y = b[ob];
    double r = std::fmod(x, y);
    if (r != 0.0 && ((r < 0.0) != (y < 0.0))) r += y;
    out[i] = static_cast<float>(r);
  }
}

template <bool kDivide>
void sub_div_broadcast_kernel(const float* a, const float* b, float* out,
                              const std::int64_t* dims,
                              const std::int64_t* sa,
                              const std::int64_t* sb, int64_t rank,
                              std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) {
    std::int64_t rem = i, oa = 0, ob = 0;
    for (int64_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % dims[d];
      rem /= dims[d];
      oa += c * sa[d];
      ob += c * sb[d];
    }
    out[i] = kDivide ? a[oa] / b[ob] : a[oa] - b[ob];
  }
}

void clamp_kernel(const float* in, float* out, std::int64_t n, float lo,
                  float hi) {
  for (std::int64_t i = 0; i < n; ++i) {
    float v = in[i];
    if (v < lo) v = lo;
    else if (v > hi) v = hi;
    out[i] = v;
  }
}

void cumsum_kernel(const float* in, float* out, std::int64_t outer,
                   std::int64_t dim, std::int64_t inner) {
  for (std::int64_t o = 0; o < outer; ++o)
    for (std::int64_t c = 0; c < inner; ++c) {
      double acc = 0.0;
      for (std::int64_t d = 0; d < dim; ++d) {
        acc += static_cast<double>(in[(o * dim + d) * inner + c]);
        out[(o * dim + d) * inner + c] = static_cast<float>(acc);
      }
    }
}

// torch.stft centre mode: reflect padding by n_fft/2, frames at t*hop.
void stft_kernel(const float* x, const float* basis, float* out,
                 std::int64_t B, std::int64_t L, std::int64_t n_fft,
                 std::int64_t hop, std::int64_t frames, std::int64_t rows) {
  const std::int64_t centre = n_fft / 2;
  for (std::int64_t b = 0; b < B; ++b) {
    const float* xr = x + b * L;
    for (std::int64_t r = 0; r < rows; ++r) {
      const float* br = basis + r * n_fft;
      for (std::int64_t t = 0; t < frames; ++t) {
        double acc = 0.0;
        for (std::int64_t n = 0; n < n_fft; ++n) {
          std::int64_t pos = t * hop + n - centre;
          if (pos < 0)
            pos = -pos;
          else if (pos >= L)
            pos = 2 * (L - 1) - pos;
          acc += static_cast<double>(xr[pos]) * static_cast<double>(br[n]);
        }
        out[(b * rows + r) * frames + t] = static_cast<float>(acc);
      }
    }
  }
}

// torch.istft centre mode: full-length overlap-add, then trim n/2.
void overlap_add_kernel(const float* frames, const float* window, float* out,
                        std::int64_t B, std::int64_t TT, std::int64_t n,
                        std::int64_t hop, std::int64_t out_len) {
  const std::int64_t centre = n / 2;
  for (std::int64_t b = 0; b < B; ++b) {
    const float* fr = frames + b * TT * n;
    for (std::int64_t t = 0; t < out_len; ++t) {
      const std::int64_t u = t + centre;
      double acc = 0.0, env = 0.0;
      for (std::int64_t f = 0; f < TT; ++f) {
        const std::int64_t m = u - f * hop;
        if (m < 0) break;
        if (m < n) {
          acc += static_cast<double>(window[m]) *
                 static_cast<double>(fr[f * n + m]);
          env += static_cast<double>(window[m]) * static_cast<double>(window[m]);
        }
      }
      out[b * out_len + t] = env > 0.0 ? static_cast<float>(acc / env) : 0.0f;
    }
  }
}

// One concatenation operand: every element of SRC moves to its place in OUT,
// which is offset along `axis` by `axis_offset`.
void concat_part_kernel(const float* src, float* out,
                        const std::vector<std::int64_t>& in_dims,
                        const std::vector<std::int64_t>& out_dims,
                        std::size_t axis, std::int64_t axis_offset,
                        std::int64_t n_in) {
  const std::size_t rank = in_dims.size();
  const auto out_strides = row_major_strides(out_dims);
  for (std::int64_t i = 0; i < n_in; ++i) {
    std::int64_t rem = i, dst = 0;
    for (std::size_t d = rank; d-- > 0;) {
      const std::int64_t c = rem % in_dims[d];
      rem /= in_dims[d];
      const std::int64_t oc = d == axis ? c + axis_offset : c;
      dst += oc * out_strides[d];
    }
    out[dst] = src[i];
  }
}

// Layer normalisation over the trailing `dim` elements of each contiguous row
// (axis = the first normalised axis; the trailing axes are contiguous in a
// row-major tensor). Optional affine: W/B may be null.
void layer_norm_kernel(const float* x, const float* w, const float* b,
                       float* out, std::int64_t rows, std::int64_t dim,
                       float eps) {
  for (std::int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * dim;
    double mean = 0.0;
    for (std::int64_t d = 0; d < dim; ++d) mean += static_cast<double>(xr[d]);
    mean /= static_cast<double>(dim);
    double var = 0.0;
    for (std::int64_t d = 0; d < dim; ++d) {
      const double t = static_cast<double>(xr[d]) - mean;
      var += t * t;
    }
    var /= static_cast<double>(dim);
    const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
    for (std::int64_t d = 0; d < dim; ++d) {
      double y = (static_cast<double>(xr[d]) - mean) * inv;
      if (w != nullptr) y *= static_cast<double>(w[d]);
      if (b != nullptr) y += static_cast<double>(b[d]);
      out[r * dim + d] = static_cast<float>(y);
    }
  }
}

std::int64_t glue_offset(std::int64_t o, const std::int64_t* dims,
                         const std::int64_t* strides, std::int64_t rank) {
  std::int64_t off = 0;
  std::int64_t rem = o;
  for (std::int64_t d = rank; d-- > 0;) {
    const std::int64_t c = rem % dims[d];
    rem /= dims[d];
    off += c * strides[d];
  }
  return off;
}

// CosyVoice3 HiFT Snake: y = x + sin(x * a)^2 * ai.
void snake_kernel(const float* x, const float* a, const float* ai, float* out,
                  const std::int64_t* dims, const std::int64_t* sx,
                  const std::int64_t* sa, const std::int64_t* sai,
                  std::int64_t rank, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t ox = glue_offset(i, dims, sx, rank);
    const std::int64_t oa = glue_offset(i, dims, sa, rank);
    const std::int64_t oai = glue_offset(i, dims, sai, rank);
    const float t = x[ox] * a[oa];
    const float sn = unary_value(UnaryFn::Sin, t);
    const float ss = sn * sn;
    const float m = ss * ai[oai];
    out[i] = x[ox] + m;
  }
}

// CosyVoice3 Flow fused add + non-affine LayerNorm + AdaLN modulate:
//   sum = a + b
//   n   = layer_norm(sum, axis, epsilon)
//   y   = (n * (scale + one)) + shift
void add_layer_norm_modulate_kernel(
    const float* a, const float* b, const float* scale, const float* one,
    const float* shift, float* out, float* sum_out,
    const std::int64_t* dims, const std::int64_t* sa, const std::int64_t* sb,
    const std::int64_t* sscale, const std::int64_t* sone,
    const std::int64_t* sshift, std::int64_t rank, std::int64_t rows,
    std::int64_t dim, float eps) {
  std::vector<float> sum(static_cast<std::size_t>(dim));
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::int64_t base = r * dim;
    for (std::int64_t d = 0; d < dim; ++d) {
      const std::int64_t o = base + d;
      const float v =
          a[glue_offset(o, dims, sa, rank)] +
          b[glue_offset(o, dims, sb, rank)];
      sum[static_cast<std::size_t>(d)] = v;
      if (sum_out != nullptr) sum_out[o] = v;
    }
    double mean = 0.0;
    for (std::int64_t d = 0; d < dim; ++d)
      mean += static_cast<double>(sum[static_cast<std::size_t>(d)]);
    mean /= static_cast<double>(dim);
    double var = 0.0;
    for (std::int64_t d = 0; d < dim; ++d) {
      const double t =
          static_cast<double>(sum[static_cast<std::size_t>(d)]) - mean;
      var += t * t;
    }
    var /= static_cast<double>(dim);
    const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
    for (std::int64_t d = 0; d < dim; ++d) {
      const std::int64_t o = base + d;
      const double y =
          (static_cast<double>(sum[static_cast<std::size_t>(d)]) - mean) * inv;
      const float nrm = static_cast<float>(y);
      const float sp = scale[glue_offset(o, dims, sscale, rank)] +
                       one[glue_offset(o, dims, sone, rank)];
      const float prod = nrm * sp;
      out[o] = prod + shift[glue_offset(o, dims, sshift, rank)];
    }
  }
}

// L2 normalisation over one axis: every strided vector along `axis` is divided
// by max(||v||_2, epsilon).
void l2_normalize_kernel(const float* x, float* out,
                         const std::vector<std::int64_t>& dims,
                         std::size_t axis, float eps) {
  const auto strides = row_major_strides(dims);
  const std::int64_t dim = dims[axis];
  const std::int64_t inner = strides[axis];
  std::int64_t outer = 1;
  for (std::size_t d = 0; d < axis; ++d) outer *= dims[d];
  for (std::int64_t o = 0; o < outer; ++o) {
    for (std::int64_t i = 0; i < inner; ++i) {
      const std::int64_t base = o * dim * inner + i;
      double ss = 0.0;
      for (std::int64_t k = 0; k < dim; ++k) {
        const double v = static_cast<double>(x[base + k * inner]);
        ss += v * v;
      }
      const double denom =
          std::max(std::sqrt(ss), static_cast<double>(eps));
      for (std::int64_t k = 0; k < dim; ++k)
        out[base + k * inner] = static_cast<float>(
            static_cast<double>(x[base + k * inner]) / denom);
    }
  }
}

std::string string_attr(const GraphNodeDesc& node, std::string_view name,
                        std::string fallback) {
  const Attribute* a = find_attr(node, name);
  if (a == nullptr) return fallback;
  if (const auto* v = std::get_if<std::string>(&a->value)) return *v;
  return fallback;
}

// Cross-entropy forward: mean over rows of -log softmax(logits)[target].
float cross_entropy_loss(const float* logits, const std::int32_t* targets,
                         std::int64_t rows, std::int64_t cols) {
  // A negative target is ignore_index (-100); an out-of-range one is treated
  // the same way. Ignored rows add no loss and are left out of the mean's
  // denominator (at least one, so an all-ignored batch yields 0). With every
  // row labelled the result is the plain mean over rows, as before.
  std::int64_t valid = 0;
  for (std::int64_t r = 0; r < rows; ++r)
    if (targets[r] >= 0 && targets[r] < cols) ++valid;
  if (valid == 0) return 0.0f;
  double total = 0.0;
  for (std::int64_t r = 0; r < rows; ++r) {
    const float* x = logits + r * cols;
    const std::int64_t t = targets[r];
    if (t < 0 || t >= cols) continue;
    double max = -std::numeric_limits<double>::infinity();
    for (std::int64_t c = 0; c < cols; ++c)
      max = std::max(max, static_cast<double>(x[c]));
    double sum = 0.0;
    for (std::int64_t c = 0; c < cols; ++c)
      sum += std::exp(static_cast<double>(x[c]) - max);
    total += -(static_cast<double>(x[t]) - max - std::log(sum));
  }
  return static_cast<float>(total / static_cast<double>(valid));
}

// Chunked LM-head loss: logits for at most CHUNK_T rows exist at once, so a
// long sequence never materializes the full [rows, vocab] table. Targets
// outside [0, vocab) are ignored and excluded from the mean's denominator.
void lm_head_loss_f32(const float* hidden, const float* emb,
                      const std::int32_t* targets, std::int64_t rows,
                      std::int64_t hidden_dim, std::int64_t vocab,
                      std::int64_t chunk_t, float* loss_out) {
  if (chunk_t < 1) chunk_t = 1;
  const std::int64_t step = std::min(rows, chunk_t);
  std::vector<float> logits(static_cast<std::size_t>(step * vocab));
  std::int64_t valid = 0;
  for (std::int64_t r = 0; r < rows; ++r)
    if (targets[r] >= 0 && targets[r] < vocab) ++valid;
  if (valid == 0) {
    *loss_out = 0.0f;
    return;
  }
  double total = 0.0;
  for (std::int64_t r0 = 0; r0 < rows; r0 += step) {
    const std::int64_t rc = std::min(step, rows - r0);
    for (std::int64_t i = 0; i < rc; ++i) {
      const float* h = hidden + (r0 + i) * hidden_dim;
      float* out = logits.data() + i * vocab;
      for (std::int64_t v = 0; v < vocab; ++v) {
        const float* e = emb + v * hidden_dim;
        double acc = 0.0;
        for (std::int64_t k = 0; k < hidden_dim; ++k)
          acc += static_cast<double>(h[k]) * static_cast<double>(e[k]);
        out[v] = static_cast<float>(acc);
      }
    }
    for (std::int64_t i = 0; i < rc; ++i) {
      const std::int64_t t = targets[r0 + i];
      if (t < 0 || t >= vocab) continue;
      const float* x = logits.data() + i * vocab;
      double mx = -std::numeric_limits<double>::infinity();
      for (std::int64_t v = 0; v < vocab; ++v)
        mx = std::max(mx, static_cast<double>(x[v]));
      double sum = 0.0;
      for (std::int64_t v = 0; v < vocab; ++v)
        sum += std::exp(static_cast<double>(x[v]) - mx);
      total += -(static_cast<double>(x[t]) - mx - std::log(sum));
    }
  }
  *loss_out = static_cast<float>(total / static_cast<double>(valid));
}

void lm_head_loss_bwd_f32(const float* hidden, const float* emb,
                          const std::int32_t* targets, const float* seed,
                          std::int64_t rows, std::int64_t hidden_dim,
                          std::int64_t vocab, std::int64_t chunk_t,
                          float* d_hidden) {
  if (chunk_t < 1) chunk_t = 1;
  std::int64_t valid = 0;
  for (std::int64_t r = 0; r < rows; ++r)
    if (targets[r] >= 0 && targets[r] < vocab) ++valid;
  const double denom = static_cast<double>(valid > 0 ? valid : 1);
  const double scale = static_cast<double>(*seed) / denom;
  const std::int64_t step = std::min(rows, chunk_t);
  std::vector<double> logits(static_cast<std::size_t>(step * vocab));
  std::vector<double> dlogits(static_cast<std::size_t>(step * vocab));
  for (std::int64_t r0 = 0; r0 < rows; r0 += step) {
    const std::int64_t rc = std::min(step, rows - r0);
    for (std::int64_t i = 0; i < rc; ++i) {
      const float* h = hidden + (r0 + i) * hidden_dim;
      double* out = logits.data() + i * vocab;
      for (std::int64_t v = 0; v < vocab; ++v) {
        const float* e = emb + v * hidden_dim;
        double acc = 0.0;
        for (std::int64_t k = 0; k < hidden_dim; ++k)
          acc += static_cast<double>(h[k]) * static_cast<double>(e[k]);
        out[v] = acc;
      }
    }
    for (std::int64_t i = 0; i < rc; ++i) {
      const std::int64_t t = targets[r0 + i];
      double* dl = dlogits.data() + i * vocab;
      float* dh = d_hidden + (r0 + i) * hidden_dim;
      if (t < 0 || t >= vocab) {
        std::fill(dl, dl + vocab, 0.0);
        std::fill(dh, dh + hidden_dim, 0.0f);
        continue;
      }
      const double* x = logits.data() + i * vocab;
      double mx = -std::numeric_limits<double>::infinity();
      for (std::int64_t v = 0; v < vocab; ++v) mx = std::max(mx, x[v]);
      double sum = 0.0;
      for (std::int64_t v = 0; v < vocab; ++v)
        sum += std::exp(x[v] - mx);
      for (std::int64_t v = 0; v < vocab; ++v)
        dl[v] = (std::exp(x[v] - mx) / sum - (v == t ? 1.0 : 0.0)) * scale;
    }
    for (std::int64_t i = 0; i < rc; ++i) {
      const std::int64_t t = targets[r0 + i];
      if (t < 0 || t >= vocab) continue;
      const double* dl = dlogits.data() + i * vocab;
      float* dh = d_hidden + (r0 + i) * hidden_dim;
      for (std::int64_t k = 0; k < hidden_dim; ++k) {
        double acc = 0.0;
        for (std::int64_t v = 0; v < vocab; ++v)
          acc += dl[v] * static_cast<double>(emb[v * hidden_dim + k]);
        dh[k] = static_cast<float>(acc);
      }
    }
  }
}

// --- node dispatch ----------------------------------------------------------

// What a node launch reads: the graph (shapes, dtypes), one host buffer per
// tensor id, and the compile-time scratch.
struct NodeContext {
  const planner::Graph& graph;
  const std::vector<std::byte*>& buffers;
  std::byte* pad_scratch = nullptr;
  std::uint64_t pad_scratch_bytes = 0;
  std::int64_t* index_scratch = nullptr;
  std::uint64_t index_scratch_entries = 0;
  std::byte* gemm_scratch = nullptr;
  std::uint64_t gemm_scratch_bytes = 0;
  // ReduceMean: the axes constant, resolved at compile for each node.
  const std::vector<std::int64_t>* reduce_axes = nullptr;
};

bool dispatch_node(const NodeContext& s, const GraphNodeDesc& n,
                   std::string* error) {
  auto f32 = [&](TensorId id) {
    return reinterpret_cast<float*>(s.buffers[id.value]);
  };
  auto f32c = [&](TensorId id) {
    return reinterpret_cast<const float*>(s.buffers[id.value]);
  };
  auto i32c = [&](TensorId id) {
    return reinterpret_cast<const std::int32_t*>(s.buffers[id.value]);
  };
  auto shape = [&](TensorId id) { return s.graph.tensors[id.value].shape; };
  auto numel = [&](TensorId id) { return numel_of(shape(id)); };
  auto bytes = [&](TensorId id) { return s.graph.tensors[id.value].size_bytes; };
  auto fail = [&](const std::string& why) {
    *error = node_text(n) + ": " + why;
    return false;
  };
  auto arity = [&](std::size_t in, std::size_t out) {
    if (n.inputs.size() != in || n.outputs.size() != out)
      return fail("expected " + std::to_string(in) + " input(s) and " +
                  std::to_string(out) + " result(s), got " +
                  std::to_string(n.inputs.size()) + " and " +
                  std::to_string(n.outputs.size()));
    return true;
  };

  switch (n.op) {
  // --- training forward vocabulary ----------------------------------------
  case OpKind::Matmul: {
    if (!arity(2, 1)) return false;
    const auto a = shape(n.inputs[0]);
    const auto b = shape(n.inputs[1]);
    if (!cpu::detail::aten_cpu_mm(f32(n.outputs[0]), f32c(n.inputs[0]),
                                  f32c(n.inputs[1]), a[0], a[1], b[1]))
      return fail("matmul kernel failed");
    return true;
  }
  case OpKind::Bmm: {
    if (!arity(2, 1)) return false;
    const auto a = shape(n.inputs[0]);
    const auto b = shape(n.inputs[1]);
    if (!cpu::detail::aten_cpu_bmm(f32(n.outputs[0]), f32c(n.inputs[0]),
                                   f32c(n.inputs[1]), a[0], a[1], a[2], b[2]))
      return fail("bmm kernel failed");
    return true;
  }
  case OpKind::Permute: {
    if (!arity(1, 1)) return false;
    const auto dims = ints_attr(n, "dims");
    const auto in = shape(n.inputs[0]);
    const auto out = shape(n.outputs[0]);
    const auto src = row_major_strides(in);
    std::vector<std::int64_t> src_strides;
    for (std::int64_t d : dims) src_strides.push_back(src[d]);
    permute_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), out, src_strides,
                   numel(n.outputs[0]));
    return true;
  }
  case OpKind::IndexSelect: {
    if (!arity(2, 1)) return false;
    const auto table = shape(n.inputs[0]);
    const auto ids = shape(n.inputs[1]);
    gather_rows_kernel(f32c(n.inputs[0]), i32c(n.inputs[1]),
                       f32(n.outputs[0]), ids[0], table[1]);
    return true;
  }
  case OpKind::Embedding: {
    if (!arity(2, 1)) return false;
    const auto table = shape(n.inputs[1]);
    gather_rows_kernel(f32c(n.inputs[1]), i32c(n.inputs[0]),
                       f32(n.outputs[0]), numel(n.inputs[0]), table[1]);
    return true;
  }
  case OpKind::ReduceSum: {
    if (!arity(1, 1)) return false;
    const auto in = shape(n.inputs[0]);
    std::uint64_t mask = 0;
    for (std::int64_t a : ints_attr(n, "axes")) {
      if (a < 0) a += static_cast<std::int64_t>(in.size());
      mask |= std::uint64_t(1) << static_cast<unsigned>(a);
    }
    reduce_sum_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), in,
                      shape(n.outputs[0]), mask, numel(n.inputs[0]), false);
    return true;
  }
  case OpKind::Reshape: {
    if (!arity(1, 1)) return false;
    if (numel(n.inputs[0]) != numel(n.outputs[0]))
      return fail("element count differs");
    std::memcpy(s.buffers[n.outputs[0].value], s.buffers[n.inputs[0].value],
                static_cast<std::size_t>(bytes(n.inputs[0])));
    return true;
  }
  case OpKind::Add:
  case OpKind::Mul: {
    if (!arity(2, 1)) return false;
    const auto out = shape(n.outputs[0]);
    const auto sa = broadcast_strides(out, shape(n.inputs[0]));
    const auto sb = broadcast_strides(out, shape(n.inputs[1]));
    const std::int64_t n_out = numel(n.outputs[0]);
    const std::int64_t rank = static_cast<std::int64_t>(out.size());
    if (n.op == OpKind::Add)
      add_broadcast_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]),
                           f32(n.outputs[0]), out.data(), sa.data(),
                           sb.data(), rank, n_out);
    else
      mul_broadcast_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]),
                           f32(n.outputs[0]), out.data(), sa.data(),
                           sb.data(), rank, n_out);
    return true;
  }
  case OpKind::Softmax: {
    if (!arity(1, 1)) return false;
    const auto in = shape(n.inputs[0]);
    // Softmax along one axis (the ONNX `axis` attribute, aten::_softmax's
    // single-dim semantics — not the opset<13 flatten-at-axis form). Default
    // -1 is the last axis, which is also the CM training graphs' layout.
    const std::int64_t rank = static_cast<std::int64_t>(in.size());
    std::int64_t axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += rank;
    if (rank == 0) {
      if (axis != 0 && axis != -1) return fail("softmax axis out of range");
      axis = 0;
    }
    if (axis < 0 || axis >= rank)
      return fail("softmax axis out of range for rank " +
                  std::to_string(rank));
    const std::int64_t cols = in[static_cast<std::size_t>(axis)];
    std::int64_t inner = 1;
    for (std::int64_t d = axis + 1; d < rank; ++d)
      inner *= in[static_cast<std::size_t>(d)];
    const std::int64_t rows = numel(n.inputs[0]) / cols;
    const float* x = f32c(n.inputs[0]);
    float* y = f32(n.outputs[0]);
    // nn::softmax rejects a row whose maximum is -inf (every entry masked, or
    // non-finite input). The device kernel has no such rejection: it computes
    // exp(x - max) with max = -inf and propagates NaN. The executor matches the
    // device, so a diverged training graph fails the numerical comparison
    // identically on both backends instead of erroring here alone.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    if (inner == 1) {
      for (std::int64_t r = 0; r < rows; ++r) {
        if (!nn::softmax(std::span<const float>(x + r * cols, cols),
                         std::span<float>(y + r * cols, cols)))
          std::fill_n(y + r * cols, cols, nan);
      }
    } else {
      // Non-innermost axis: gather each strided slice, softmax it, scatter it
      // back. `outer` counts the elements before the axis.
      const std::int64_t outer_rows = rows / inner;
      std::vector<float> row(static_cast<std::size_t>(cols));
      for (std::int64_t o = 0; o < outer_rows; ++o) {
        for (std::int64_t i = 0; i < inner; ++i) {
          float* dst = y + o * cols * inner + i;
          const float* src = x + o * cols * inner + i;
          for (std::int64_t k = 0; k < cols; ++k)
            row[static_cast<std::size_t>(k)] = src[k * inner];
          if (!nn::softmax(std::span<const float>(row),
                           std::span<float>(row)))
            std::fill(row.begin(), row.end(), nan);
          for (std::int64_t k = 0; k < cols; ++k)
            dst[k * inner] = row[static_cast<std::size_t>(k)];
        }
      }
    }
    return true;
  }
  case OpKind::RmsNorm: {
    if (!arity(2, 1)) return false;
    const auto x = shape(n.inputs[0]);
    const std::int64_t dim = x.empty() ? 1 : x.back();
    const std::int64_t rows = numel(n.inputs[0]) / dim;
    const float* in = f32c(n.inputs[0]);
    const float* w = f32c(n.inputs[1]);
    float* out = f32(n.outputs[0]);
    const float eps = float_attr(n, "eps", 1e-6f);
    for (std::int64_t r = 0; r < rows; ++r)
      if (!nn::rms_norm(std::span<const float>(in + r * dim, dim),
                        std::span<const float>(w, dim), eps,
                        std::span<float>(out + r * dim, dim)))
        return fail("rms_norm kernel failed");
    return true;
  }
  case OpKind::Rope: {
    if (!arity(1, 1)) return false;
    const auto x = shape(n.inputs[0]);
    const std::int64_t head_dim = int_attr(n, "head_dim", 0);
    const std::int64_t rows = numel(n.inputs[0]) / x.back();
    std::memcpy(s.buffers[n.outputs[0].value], s.buffers[n.inputs[0].value],
                static_cast<std::size_t>(bytes(n.inputs[0])));
    float* out = f32(n.outputs[0]);
    const std::uint64_t pos0 =
        static_cast<std::uint64_t>(int_attr(n, "pos0", 0));
    const float theta = float_attr(n, "theta_base", 10000.0f);
    const float freq_scale = float_attr(n, "freq_scale", 1.0f);
    // 0 = the whole head (every model before Qwen3.6); non-zero rotates only the
    // leading values of each head.
    const std::uint64_t rot_dims =
        static_cast<std::uint64_t>(int_attr(n, "rot_dims", 0));
    for (std::int64_t r = 0; r < rows; ++r)
      if (!nn::rope_neox_heads(
              std::span<float>(out + r * x.back(), x.back()),
              static_cast<std::uint64_t>(head_dim),
              pos0 + static_cast<std::uint64_t>(r), theta, freq_scale, {},
              rot_dims))
        return fail("rope kernel failed");
    return true;
  }
  case OpKind::SiluMul: {
    if (!arity(2, 1)) return false;
    const std::int64_t n_elem = numel(n.outputs[0]);
    float* out = f32(n.outputs[0]);
    if (!nn::silu(std::span<const float>(f32c(n.inputs[0]), n_elem),
                  std::span<float>(out, n_elem)))
      return fail("silu kernel failed");
    if (!nn::mul(std::span<const float>(out, n_elem),
                 std::span<const float>(f32c(n.inputs[1]), n_elem),
                 std::span<float>(out, n_elem)))
      return fail("mul kernel failed");
    return true;
  }
  case OpKind::CrossEntropy: {
    if (!arity(2, 1)) return false;
    const auto logits = shape(n.inputs[0]);
    f32(n.outputs[0])[0] = cross_entropy_loss(f32c(n.inputs[0]),
                                              i32c(n.inputs[1]), logits[0],
                                              logits[1]);
    return true;
  }
  case OpKind::LmHeadLoss: {
    if (!arity(3, 1)) return false;
    const auto hidden = shape(n.inputs[0]);
    const auto emb = shape(n.inputs[1]);
    if (hidden.size() != 2 || emb.size() != 2)
      return fail("expects [rows, hidden] hidden and [vocab, hidden] emb");
    if (hidden[1] != emb[1]) return fail("hidden and emb differ in width");
    const std::int64_t chunk_t = int_attr(n, "chunk_t", 64);
    lm_head_loss_f32(f32c(n.inputs[0]), f32c(n.inputs[1]),
                     i32c(n.inputs[2]), hidden[0], hidden[1], emb[0],
                     chunk_t, f32(n.outputs[0]));
    return true;
  }
  case OpKind::LmHeadLossBwd: {
    if (!arity(4, 1)) return false;
    const auto hidden = shape(n.inputs[0]);
    const auto emb = shape(n.inputs[1]);
    if (hidden.size() != 2 || emb.size() != 2)
      return fail("expects [rows, hidden] hidden and [vocab, hidden] emb");
    if (hidden[1] != emb[1]) return fail("hidden and emb differ in width");
    const std::int64_t chunk_t = int_attr(n, "chunk_t", 64);
    lm_head_loss_bwd_f32(f32c(n.inputs[0]), f32c(n.inputs[1]),
                         i32c(n.inputs[2]), f32c(n.inputs[3]), hidden[0],
                         hidden[1], emb[0], chunk_t, f32(n.outputs[0]));
    return true;
  }
  case OpKind::AdamW: {
    const std::size_t n_in = n.inputs.size();
    if (n.outputs.size() != 3 || (n_in != 5 && n_in != 6))
      return fail("expected 5 or 6 inputs and 3 results");
    const std::int64_t n_elem = numel(n.inputs[0]);
    std::memcpy(s.buffers[n.outputs[0].value], s.buffers[n.inputs[0].value],
                static_cast<std::size_t>(bytes(n.inputs[0])));
    std::memcpy(s.buffers[n.outputs[1].value], s.buffers[n.inputs[2].value],
                static_cast<std::size_t>(bytes(n.inputs[2])));
    std::memcpy(s.buffers[n.outputs[2].value], s.buffers[n.inputs[3].value],
                static_cast<std::size_t>(bytes(n.inputs[3])));
    training::AdamWConfig cfg;
    cfg.lr = n_in == 6 ? f32c(n.inputs[5])[0] : float_attr(n, "lr", 1e-3f);
    cfg.beta1 = float_attr(n, "beta1", 0.9f);
    cfg.beta2 = float_attr(n, "beta2", 0.999f);
    cfg.eps = float_attr(n, "eps", 1e-8f);
    cfg.weight_decay = float_attr(n, "weight_decay", 0.01f);
    const std::uint64_t step =
        static_cast<std::uint64_t>(i32c(n.inputs[4])[0]);
    training::adamw_f32(f32(n.outputs[0]), f32c(n.inputs[1]),
                        f32(n.outputs[1]), f32(n.outputs[2]),
                        static_cast<std::size_t>(n_elem), cfg, step);
    return true;
  }
  case OpKind::ClipGradNorm: {
    if (n.inputs.empty() || n.outputs.size() != n.inputs.size())
      return fail("expects one result per gradient operand");
    std::vector<float*> grads;
    std::vector<std::size_t> sizes;
    for (TensorId in : n.inputs) {
      grads.push_back(f32(in));
      sizes.push_back(static_cast<std::size_t>(numel(in)));
    }
    const double max_norm = double(float_attr(n, "max_norm", 1.0f));
    const double norm = training::grad_global_norm(grads, sizes);
    const double scale =
        norm > max_norm ? max_norm / (norm + 1e-6) : 1.0;
    for (std::size_t i = 0; i < n.inputs.size(); ++i) {
      const float* src = f32c(n.inputs[i]);
      float* dst = f32(n.outputs[i]);
      const std::size_t count = sizes[i];
      for (std::size_t j = 0; j < count; ++j)
        dst[j] = static_cast<float>(static_cast<double>(src[j]) * scale);
    }
    return true;
  }

  // --- fused adjoints ------------------------------------------------------
  case OpKind::MatmulBwd: {
    if (!arity(3, 2)) return false;
    const auto a = shape(n.inputs[0]);
    const auto b = shape(n.inputs[1]);
    training::matmul_bwd_f32(f32c(n.inputs[0]), f32c(n.inputs[1]),
                             f32c(n.inputs[2]), a[0], a[1], b[1],
                             f32(n.outputs[0]), f32(n.outputs[1]));
    return true;
  }
  case OpKind::SoftmaxBwd: {
    if (!arity(2, 1)) return false;
    const auto y = shape(n.inputs[0]);
    const std::int64_t cols = y.empty() ? 1 : y.back();
    training::softmax_bwd_f32(f32c(n.inputs[0]), f32c(n.inputs[1]),
                              numel(n.inputs[0]) / cols, cols,
                              f32(n.outputs[0]));
    return true;
  }
  case OpKind::CrossEntropyBwd: {
    if (!arity(2, 2)) return false;
    const auto logits = shape(n.inputs[0]);
    f32(n.outputs[0])[0] = training::cross_entropy_bwd_f32(
        f32c(n.inputs[0]), i32c(n.inputs[1]), logits[0], logits[1],
        f32(n.outputs[1]));
    return true;
  }
  case OpKind::RmsNormBwd: {
    if (!arity(3, 2)) return false;
    const auto x = shape(n.inputs[0]);
    const std::int64_t dim = x.empty() ? 1 : x.back();
    training::rmsnorm_bwd_f32(f32c(n.inputs[0]), f32c(n.inputs[1]),
                              f32c(n.inputs[2]), numel(n.inputs[0]) / dim,
                              dim, float_attr(n, "eps", 1e-6f),
                              f32(n.outputs[0]), f32(n.outputs[1]));
    return true;
  }
  case OpKind::RopeBwd: {
    if (!arity(1, 1)) return false;
    const auto x = shape(n.inputs[0]);
    const std::int64_t head_dim = int_attr(n, "head_dim", 0);
    const std::int64_t heads = x.back() / head_dim;
    const std::int64_t rows = numel(n.inputs[0]) / x.back();
    training::rope_bwd_f32(
        f32c(n.inputs[0]), rows, heads, head_dim,
        static_cast<std::uint64_t>(int_attr(n, "pos0", 0)),
        float_attr(n, "theta_base", 10000.0f),
        float_attr(n, "freq_scale", 1.0f), f32(n.outputs[0]),
        int_attr(n, "rot_dims", 0));
    return true;
  }
  case OpKind::Conv1dBwd: {
    if (!arity(3, 1)) return false;
    const auto x = shape(n.inputs[0]);
    const auto w = shape(n.inputs[1]);
    const auto dy = shape(n.inputs[2]);
    training::conv1d_bwd_f32(
        f32c(n.inputs[0]), f32c(n.inputs[1]), f32c(n.inputs[2]), x[0], x[1],
        x[2], w[0], w[2], int_attr(n, "stride", 1),
        int_attr(n, "padding", 0), int_attr(n, "dilation", 1),
        int_attr(n, "groups", 1), dy[2], f32(n.outputs[0]));
    return true;
  }
  case OpKind::L2NormBwd: {
    if (!arity(2, 1)) return false;
    const auto in = shape(n.inputs[0]);
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    std::int64_t outer = 1, inner = 1;
    for (std::int64_t d = 0; d < axis; ++d) outer *= in[d];
    for (std::size_t d = static_cast<std::size_t>(axis) + 1; d < in.size();
         ++d)
      inner *= in[d];
    training::l2norm_bwd_f32(f32c(n.inputs[0]), f32c(n.inputs[1]), outer,
                             in[axis], inner, float_attr(n, "epsilon", 1e-12f),
                             f32(n.outputs[0]));
    return true;
  }
  case OpKind::GdnRecurrence: {
    if (!arity(7, 1)) return false;
    const auto qn = shape(n.inputs[0]);
    const auto v = shape(n.inputs[2]);
    training::gdn_recurrence_f32(
        f32c(n.inputs[0]), f32c(n.inputs[1]), f32c(n.inputs[2]),
        f32c(n.inputs[3]), f32c(n.inputs[4]), f32c(n.inputs[5]),
        f32c(n.inputs[6]), qn[0], int_attr(n, "key_heads", 0),
        int_attr(n, "value_heads", 0), int_attr(n, "key_dim", 0),
        v[1] / int_attr(n, "value_heads", 1), f32(n.outputs[0]));
    return true;
  }
  case OpKind::GdnRecurrenceBwd: {
    if (!arity(8, 5)) return false;
    const auto qn = shape(n.inputs[0]);
    const auto v = shape(n.inputs[2]);
    training::gdn_recurrence_bwd_f32(
        f32c(n.inputs[0]), f32c(n.inputs[1]), f32c(n.inputs[2]),
        f32c(n.inputs[3]), f32c(n.inputs[4]), f32c(n.inputs[5]),
        f32c(n.inputs[6]), f32c(n.inputs[7]), qn[0],
        int_attr(n, "key_heads", 0), int_attr(n, "value_heads", 0),
        int_attr(n, "key_dim", 0),
        v[1] / int_attr(n, "value_heads", 1), f32(n.outputs[0]),
        f32(n.outputs[1]), f32(n.outputs[2]), f32(n.outputs[3]),
        f32(n.outputs[4]));
    return true;
  }
  case OpKind::SiluMulBwd: {
    if (!arity(3, 2)) return false;
    training::silu_mul_bwd_f32(f32c(n.inputs[0]), f32c(n.inputs[1]),
                               f32c(n.inputs[2]), numel(n.inputs[0]),
                               f32(n.outputs[0]), f32(n.outputs[1]));
    return true;
  }
  case OpKind::EmbeddingBwd: {
    if (!arity(2, 1)) return false;
    const auto dy = shape(n.inputs[1]);
    training::embedding_bwd_f32(i32c(n.inputs[0]), f32c(n.inputs[1]), dy[0],
                                dy[1], int_attr(n, "vocab", 0),
                                f32(n.outputs[0]));
    return true;
  }

  // --- frozen S-Expr v0.1 CNN vocabulary ----------------------------------
  case OpKind::Relu: {
    if (!arity(1, 1)) return false;
    relu_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), numel(n.outputs[0]));
    return true;
  }
  case OpKind::Conv: {
    if (!arity(3, 1)) return false;
    const auto x = shape(n.inputs[0]);
    const auto w = shape(n.inputs[1]);
    const auto out = shape(n.outputs[0]);
    const auto pads = ints_attr_or(n, "pads", {0, 0, 0, 0});
    const auto strides = ints_attr_or(n, "strides", {1, 1});
    const std::int64_t pt = pads[0], pl = pads[1], pb = pads[2], pr = pads[3];
    const std::int64_t sh = strides[0], sw = strides[1];
    const float* src = f32c(n.inputs[0]);
    std::int64_t ih = x[2], iw = x[3];
    const std::int64_t padded_bytes =
        static_cast<std::int64_t>(x[0] * x[1] * (x[2] + pt + pb) *
                                  (x[3] + pl + pr)) *
        static_cast<std::int64_t>(sizeof(float));
    if (padded_bytes > static_cast<std::int64_t>(s.pad_scratch_bytes))
      return fail("padded input exceeds the compile-time scratch");
    if (pt || pl || pb || pr) {
      pad_nchw_kernel(reinterpret_cast<float*>(s.pad_scratch), src, x[0], x[1],
                      x[2], x[3], pt, pl, pb, pr, 0.0f);
      src = reinterpret_cast<const float*>(s.pad_scratch);
      ih += pt + pb;
      iw += pl + pr;
    }
    if (!cpu::detail::aten_cpu_conv2d(
            f32(n.outputs[0]), src, f32c(n.inputs[1]), f32c(n.inputs[2]), x[0],
            x[1], ih, iw, w[0], w[2], w[3], sh, sw, out[2], out[3]))
      return fail("conv2d kernel failed");
    return true;
  }
  case OpKind::MaxPool: {
    if (!arity(1, 1)) return false;
    const auto x = shape(n.inputs[0]);
    const auto out = shape(n.outputs[0]);
    const auto kernel = ints_attr(n, "kernel_shape");
    const auto pads = ints_attr_or(n, "pads", {0, 0, 0, 0});
    const auto strides = ints_attr_or(n, "strides", {1, 1});
    const std::int64_t pt = pads[0], pl = pads[1], pb = pads[2], pr = pads[3];
    const float* src = f32c(n.inputs[0]);
    std::int64_t ih = x[2], iw = x[3];
    const std::int64_t padded_bytes =
        static_cast<std::int64_t>(x[0] * x[1] * (x[2] + pt + pb) *
                                  (x[3] + pl + pr)) *
        static_cast<std::int64_t>(sizeof(float));
    if (padded_bytes > static_cast<std::int64_t>(s.pad_scratch_bytes))
      return fail("padded input exceeds the compile-time scratch");
    if (pt || pl || pb || pr) {
      pad_nchw_kernel(reinterpret_cast<float*>(s.pad_scratch), src, x[0], x[1],
                      x[2], x[3], pt, pl, pb, pr,
                      -std::numeric_limits<float>::infinity());
      src = reinterpret_cast<const float*>(s.pad_scratch);
      ih += pt + pb;
      iw += pl + pr;
    }
    const std::int64_t out_elems = out[0] * out[1] * out[2] * out[3];
    if (out_elems < 0 ||
        static_cast<std::uint64_t>(out_elems) > s.index_scratch_entries)
      return fail("pooling output exceeds the compile-time index scratch");
    if (!cpu::detail::aten_cpu_max_pool2d(
            f32(n.outputs[0]), s.index_scratch, src, x[0], x[1], ih, iw,
            kernel[0], kernel[1], strides[0], strides[1], out[2], out[3]))
      return fail("max_pool kernel failed");
    return true;
  }
  case OpKind::ReduceMean: {
    if (n.inputs.size() < 2 || n.outputs.size() != 1)
      return fail("expects an input, an axes input and one result");
    if (s.reduce_axes == nullptr) return fail("axes were not resolved");
    const auto in = shape(n.inputs[0]);
    std::uint64_t mask = 0;
    for (std::int64_t a : *s.reduce_axes) {
      if (a < 0) a += static_cast<std::int64_t>(in.size());
      mask |= std::uint64_t(1) << static_cast<unsigned>(a);
    }
    reduce_sum_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), in,
                      shape(n.outputs[0]), mask, numel(n.inputs[0]), true);
    return true;
  }
  case OpKind::Gemm: {
    if (n.inputs.size() < 2 || n.inputs.size() > 3)
      return fail("gemm expects 2 or 3 inputs");
    const auto out = shape(n.outputs[0]);
    const auto a = shape(n.inputs[0]);
    const auto b = shape(n.inputs[1]);
    const bool trans_a = int_attr(n, "transA", 0) != 0;
    const bool trans_b = int_attr(n, "transB", 0) != 0;
    const std::int64_t M = out[0], N = out[1];
    const std::int64_t K = trans_a ? a[0] : a[1];
    const float* a_ptr = f32c(n.inputs[0]);
    const float* b_ptr = f32c(n.inputs[1]);
    float* a_scratch = nullptr;
    float* b_scratch = nullptr;
    if (trans_a) {
      if (static_cast<std::uint64_t>(M * K) * sizeof(float) >
          s.gemm_scratch_bytes)
        return fail("transposed A exceeds the compile-time scratch");
      a_scratch = reinterpret_cast<float*>(s.gemm_scratch);
      for (std::int64_t k = 0; k < K; ++k)
        for (std::int64_t m = 0; m < M; ++m)
          a_scratch[m * K + k] = a_ptr[k * M + m];
      a_ptr = a_scratch;
    }
    if (trans_b) {
      const std::uint64_t a_bytes =
          trans_a ? static_cast<std::uint64_t>(M * K) * sizeof(float) : 0u;
      if (a_bytes + static_cast<std::uint64_t>(K * N) * sizeof(float) >
          s.gemm_scratch_bytes)
        return fail("transposed B exceeds the compile-time scratch");
      b_scratch = reinterpret_cast<float*>(s.gemm_scratch + a_bytes);
      for (std::int64_t m = 0; m < N; ++m)
        for (std::int64_t k = 0; k < K; ++k)
          b_scratch[k * N + m] = b_ptr[m * K + k];
      b_ptr = b_scratch;
    }
    if (!cpu::detail::aten_cpu_mm(f32(n.outputs[0]), a_ptr, b_ptr, M, K, N))
      return fail("gemm kernel failed");
    const double alpha = double(float_attr(n, "alpha", 1.0f));
    const double beta = double(float_attr(n, "beta", 1.0f));
    float* out_ptr = f32(n.outputs[0]);
    if (n.inputs.size() == 3) {
      const float* bias = f32c(n.inputs[2]);
      const std::int64_t bias_n = numel(n.inputs[2]);
      if (bias_n != N && bias_n != M * N)
        return fail("gemm bias must broadcast along the trailing axis");
      for (std::int64_t i = 0; i < M * N; ++i) {
        const std::int64_t b = bias_n == N ? i % N : i;
        out_ptr[i] = static_cast<float>(
            alpha * static_cast<double>(out_ptr[i]) +
            beta * static_cast<double>(bias[b]));
      }
    } else if (alpha != 1.0) {
      for (std::int64_t i = 0; i < M * N; ++i)
        out_ptr[i] = static_cast<float>(alpha * double(out_ptr[i]));
    }
    return true;
  }

  // --- forward-mode primitives (round 25) ---------------------------------
  case OpKind::Conv1d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv1d expects 2 or 3 inputs");
    if (n.outputs.size() != 1) return fail("conv1d expects one result");
    const auto x = shape(n.inputs[0]);
    const auto w = shape(n.inputs[1]);
    const auto out = shape(n.outputs[0]);
    const std::int64_t groups = int_attr(n, "groups", 1);
    conv1d_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]),
                  n.inputs.size() == 3 ? f32c(n.inputs[2]) : nullptr,
                  f32(n.outputs[0]), x[0], x[1], x[2], out[1], w[2], out[2],
                  int_attr(n, "stride", 1), int_attr(n, "padding", 0),
                  int_attr(n, "dilation", 1), groups);
    return true;
  }
  case OpKind::Conv2d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv2d expects 2 or 3 inputs");
    if (n.outputs.size() != 1) return fail("conv2d expects one result");
    const auto x = shape(n.inputs[0]);
    const auto w = shape(n.inputs[1]);
    const auto out = shape(n.outputs[0]);
    const auto s = int_pair_attr(n, "stride", 1, 1);
    const auto p = int_pair_attr(n, "padding", 0, 0);
    const auto d = int_pair_attr(n, "dilation", 1, 1);
    conv2d_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]),
                  n.inputs.size() == 3 ? f32c(n.inputs[2]) : nullptr,
                  f32(n.outputs[0]), x[0], x[1], x[2], x[3], out[1], w[2],
                  w[3], out[2], out[3], s.first, s.second, p.first, p.second,
                  d.first, d.second, int_attr(n, "groups", 1));
    return true;
  }
  case OpKind::ConvTranspose2d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv_transpose2d expects 2 or 3 inputs");
    if (n.outputs.size() != 1)
      return fail("conv_transpose2d expects one result");
    const auto x = shape(n.inputs[0]);
    const auto w = shape(n.inputs[1]);
    const auto out = shape(n.outputs[0]);
    const auto s = int_pair_attr(n, "stride", 1, 1);
    const auto p = int_pair_attr(n, "padding", 0, 0);
    conv_transpose2d_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]),
                            n.inputs.size() == 3 ? f32c(n.inputs[2]) : nullptr,
                            f32(n.outputs[0]), x[0], x[1], x[2], x[3],
                            out[1], w[2], w[3], out[2], out[3], s.first,
                            s.second, p.first, p.second,
                            int_attr(n, "groups", 1));
    return true;
  }
  case OpKind::Cumsum: {
    if (!arity(1, 1)) return false;
    const auto in = shape(n.inputs[0]);
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    std::int64_t outer = 1, inner = 1;
    for (std::int64_t d = 0; d < axis; ++d) outer *= in[d];
    for (std::size_t d = axis + 1; d < in.size(); ++d) inner *= in[d];
    cumsum_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), outer, in[axis],
                  inner);
    return true;
  }
  case OpKind::Greater: {
    if (!arity(2, 1)) return false;
    const auto out = shape(n.outputs[0]);
    const auto sa = broadcast_strides(out, shape(n.inputs[0]));
    const auto sb = broadcast_strides(out, shape(n.inputs[1]));
    greater_broadcast_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]),
                             f32(n.outputs[0]), out.data(), sa.data(),
                             sb.data(),
                             static_cast<std::int64_t>(out.size()),
                             numel(n.outputs[0]));
    return true;
  }
  case OpKind::Remainder: {
    if (!arity(2, 1)) return false;
    const auto out = shape(n.outputs[0]);
    const auto sa = broadcast_strides(out, shape(n.inputs[0]));
    const auto sb = broadcast_strides(out, shape(n.inputs[1]));
    remainder_broadcast_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]),
                               f32(n.outputs[0]), out.data(), sa.data(),
                               sb.data(),
                               static_cast<std::int64_t>(out.size()),
                               numel(n.outputs[0]));
    return true;
  }
  case OpKind::Sub:
  case OpKind::Div: {
    if (!arity(2, 1)) return false;
    const auto out = shape(n.outputs[0]);
    const auto sa = broadcast_strides(out, shape(n.inputs[0]));
    const auto sb = broadcast_strides(out, shape(n.inputs[1]));
    if (n.op == OpKind::Div)
      sub_div_broadcast_kernel<true>(
          f32c(n.inputs[0]), f32c(n.inputs[1]), f32(n.outputs[0]),
          out.data(), sa.data(), sb.data(),
          static_cast<std::int64_t>(out.size()), numel(n.outputs[0]));
    else
      sub_div_broadcast_kernel<false>(
          f32c(n.inputs[0]), f32c(n.inputs[1]), f32(n.outputs[0]),
          out.data(), sa.data(), sb.data(),
          static_cast<std::int64_t>(out.size()), numel(n.outputs[0]));
    return true;
  }
  case OpKind::Clamp: {
    if (!arity(1, 1)) return false;
    clamp_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), numel(n.outputs[0]),
                 float_attr(n, "min", -1e38f), float_attr(n, "max", 1e38f));
    return true;
  }
  case OpKind::Stft: {
    if (!arity(2, 1)) return false;
    const auto x = shape(n.inputs[0]);
    const auto out = shape(n.outputs[0]);
    const std::int64_t n_fft = int_attr(n, "n_fft", 0);
    stft_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]), f32(n.outputs[0]),
                x[0], x[1], n_fft, int_attr(n, "hop", 1), out[2],
                n_fft + 2);
    return true;
  }
  case OpKind::OverlapAdd: {
    if (!arity(2, 1)) return false;
    const auto fr = shape(n.inputs[0]);
    const auto win = shape(n.inputs[1]);
    const auto out = shape(n.outputs[0]);
    overlap_add_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]),
                       f32(n.outputs[0]), fr[0], fr[1], win[0],
                       int_attr(n, "hop", 0), out[2]);
    return true;
  }
  case OpKind::Pad: {
    if (!arity(1, 1)) return false;
    const auto in = shape(n.inputs[0]);
    const auto out = shape(n.outputs[0]);
    const auto pads = ints_attr(n, "pads");
    std::vector<std::int64_t> begins(in.size(), 0);
    for (std::size_t d = 0; d < in.size(); ++d) begins[d] = pads[d];
    pad_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), out, in, begins,
               float_attr(n, "value", 0.0f), numel(n.outputs[0]));
    return true;
  }
  case OpKind::RepeatInterleave: {
    if (!arity(1, 1)) return false;
    const auto in = shape(n.inputs[0]);
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    repeat_interleave_kernel(f32c(n.inputs[0]), f32(n.outputs[0]),
                             shape(n.outputs[0]), in,
                             static_cast<std::size_t>(axis),
                             int_attr(n, "repeats", 1), numel(n.outputs[0]));
    return true;
  }
  case OpKind::Chunk: {
    if (!arity(1, 1)) return false;
    const auto in = shape(n.inputs[0]);
    const auto out = shape(n.outputs[0]);
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    const std::int64_t chunks = int_attr(n, "chunks", 1);
    const std::int64_t per = (in[axis] + chunks - 1) / chunks;
    std::vector<std::int64_t> starts(in.size(), 0);
    starts[axis] = int_attr(n, "index", 0) * per;
    slice_copy_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), out,
                      row_major_strides(in), starts, numel(n.outputs[0]));
    return true;
  }
  case OpKind::Slice: {
    if (!arity(1, 1)) return false;
    const auto in = shape(n.inputs[0]);
    const auto out = shape(n.outputs[0]);
    const auto src = row_major_strides(in);
    std::vector<std::int64_t> starts(in.size(), 0);
    std::vector<std::int64_t> strides(src);
    if (find_attr(n, "starts") != nullptr) {
      // ONNX-style: `starts`/`ends`/`axes` describe the sub-span per axis.
      const auto axes_attr = ints_attr(n, "axes");
      const auto s_attr = ints_attr(n, "starts");
      std::vector<std::int64_t> axes;
      if (find_attr(n, "axes") != nullptr) {
        axes = axes_attr;
      } else {
        for (std::size_t k = 0; k < s_attr.size(); ++k)
          axes.push_back(static_cast<std::int64_t>(k));
      }
      for (std::size_t k = 0; k < axes.size(); ++k) {
        std::int64_t a = axes[k];
        if (a < 0) a += static_cast<std::int64_t>(in.size());
        std::int64_t s = s_attr[k];
        if (s < 0) s += in[a];
        starts[a] = s;
      }
    } else if (find_attr(n, "start") != nullptr) {
      // Guile form: the `start`/`end` sub-span of one `axis`, step 1.
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      starts[static_cast<std::size_t>(axis)] = int_attr(n, "start", 0);
    } else {
      // Legacy last-axis sub-span: offset with an optional stride.
      starts.back() = int_attr(n, "offset", 0);
      strides.back() = int_attr(n, "stride", 1);
    }
    slice_copy_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), out, strides,
                      starts, numel(n.outputs[0]));
    return true;
  }
  case OpKind::Concat: {
    if (n.inputs.empty() || n.outputs.size() != 1)
      return fail("concat expects at least one operand and one result");
    const auto out = shape(n.outputs[0]);
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(out.size());
    std::int64_t offset = 0;
    for (TensorId id : n.inputs) {
      const auto in = shape(id);
      concat_part_kernel(f32c(id), f32(n.outputs[0]), in, out,
                         static_cast<std::size_t>(axis), offset,
                         numel_of(in));
      offset += in[axis];
    }
    return true;
  }
  case OpKind::LayerNorm: {
    if (n.inputs.empty() || n.inputs.size() > 3)
      return fail("layer_norm expects 1 to 3 inputs");
    if (n.outputs.size() != 1) return fail("layer_norm expects one result");
    const auto in = shape(n.inputs[0]);
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    std::int64_t dim = 1;
    for (std::size_t d = static_cast<std::size_t>(axis); d < in.size(); ++d)
      dim *= in[d];
    const std::int64_t rows = numel(n.inputs[0]) / dim;
    const float eps = find_attr(n, "epsilon") != nullptr
                          ? float_attr(n, "epsilon", 1e-5f)
                          : float_attr(n, "eps", 1e-5f);
    layer_norm_kernel(f32c(n.inputs[0]),
                      n.inputs.size() > 1 ? f32c(n.inputs[1]) : nullptr,
                      n.inputs.size() > 2 ? f32c(n.inputs[2]) : nullptr,
                      f32(n.outputs[0]), rows, dim, eps);
    return true;
  }
  case OpKind::L2Normalize: {
    if (!arity(1, 1)) return false;
    const auto in = shape(n.inputs[0]);
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    l2_normalize_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), in,
                        static_cast<std::size_t>(axis),
                        float_attr(n, "epsilon", 1e-12f));
    return true;
  }
  case OpKind::Sin:
  case OpKind::Cos:
  case OpKind::Tanh:
  case OpKind::Exp:
  case OpKind::Sqrt:
  case OpKind::Mish:
  case OpKind::Gelu:
  case OpKind::Sigmoid:
  case OpKind::Silu:
  case OpKind::Elu: {
    if (!arity(1, 1)) return false;
    UnaryFn fn = UnaryFn::Sin;
    switch (n.op) {
    case OpKind::Sin: fn = UnaryFn::Sin; break;
    case OpKind::Cos: fn = UnaryFn::Cos; break;
    case OpKind::Tanh: fn = UnaryFn::Tanh; break;
    case OpKind::Exp: fn = UnaryFn::Exp; break;
    case OpKind::Sqrt: fn = UnaryFn::Sqrt; break;
    case OpKind::Mish: fn = UnaryFn::Mish; break;
    case OpKind::Sigmoid: fn = UnaryFn::Sigmoid; break;
    case OpKind::Silu: fn = UnaryFn::Silu; break;
    case OpKind::Elu: fn = UnaryFn::Elu; break;
    case OpKind::Gelu: {
      bool tanh_approx = false;
      if (const Attribute* a = find_attr(n, "approximate")) {
        if (const auto* v = std::get_if<std::string>(&a->value))
          tanh_approx = *v == "tanh";
        else if (const auto* v = std::get_if<bool>(&a->value))
          tanh_approx = *v;
      }
      fn = tanh_approx ? UnaryFn::GeluTanh : UnaryFn::GeluExact;
      break;
    }
    default: break;
    }
    unary_kernel(f32c(n.inputs[0]), f32(n.outputs[0]), numel(n.outputs[0]),
                 fn);
    return true;
  }

  case OpKind::FusedRegion: {
    using namespace planner::device_glue;
    const auto region = string_attr(n, "fused_region", "");
    if (region.empty())
      return fail("fused_region node has no `fused_region` attribute");
    if (region == kAddRmsNorm) {
      if (n.inputs.size() != 3 || n.outputs.empty() || n.outputs.size() > 2)
        return fail("add_rms_norm expects 3 inputs and 1 or 2 results");
      const auto out_shape = shape(n.outputs[0]);
      if (out_shape.empty())
        return fail("add_rms_norm expects a ranked result");
      const std::int64_t dim = out_shape.back();
      const std::int64_t rows = numel(n.outputs[0]) / dim;
      const auto sa = broadcast_strides(out_shape, shape(n.inputs[0]));
      const auto sb = broadcast_strides(out_shape, shape(n.inputs[1]));
      std::vector<float> sum(static_cast<std::size_t>(rows * dim));
      add_broadcast_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]), sum.data(),
                           out_shape.data(), sa.data(), sb.data(),
                           static_cast<std::int64_t>(out_shape.size()),
                           rows * dim);
      if (n.outputs.size() > 1)
        std::memcpy(f32(n.outputs[1]), sum.data(),
                    sum.size() * sizeof(float));
      const float* w = f32c(n.inputs[2]);
      float* out = f32(n.outputs[0]);
      const float eps = float_attr(n, "eps", 1e-6f);
      for (std::int64_t r = 0; r < rows; ++r)
        if (!nn::rms_norm(
                std::span<const float>(sum.data() + r * dim, dim),
                std::span<const float>(w, dim), eps,
                std::span<float>(out + r * dim, dim)))
          return fail("rms_norm kernel failed");
      return true;
    }
    if (region == kAddLayerNorm) {
      if (n.inputs.size() < 2 || n.inputs.size() > 4 || n.outputs.empty() ||
          n.outputs.size() > 2)
        return fail("add_layer_norm expects 2 to 4 inputs and 1 or 2 results");
      const auto out_shape = shape(n.outputs[0]);
      if (out_shape.empty())
        return fail("add_layer_norm expects a ranked result");
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(out_shape.size());
      std::int64_t dim = 1;
      for (std::size_t d = static_cast<std::size_t>(axis);
           d < out_shape.size(); ++d)
        dim *= out_shape[d];
      const std::int64_t rows = numel(n.outputs[0]) / dim;
      const auto sa = broadcast_strides(out_shape, shape(n.inputs[0]));
      const auto sb = broadcast_strides(out_shape, shape(n.inputs[1]));
      std::vector<float> sum(static_cast<std::size_t>(rows * dim));
      add_broadcast_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]), sum.data(),
                           out_shape.data(), sa.data(), sb.data(),
                           static_cast<std::int64_t>(out_shape.size()),
                           rows * dim);
      if (n.outputs.size() > 1)
        std::memcpy(f32(n.outputs[1]), sum.data(),
                    sum.size() * sizeof(float));
      const float eps = find_attr(n, "epsilon") != nullptr
                            ? float_attr(n, "epsilon", 1e-5f)
                            : float_attr(n, "eps", 1e-5f);
      layer_norm_kernel(
          sum.data(), n.inputs.size() > 2 ? f32c(n.inputs[2]) : nullptr,
          n.inputs.size() > 3 ? f32c(n.inputs[3]) : nullptr,
          f32(n.outputs[0]), rows, dim, eps);
      return true;
    }
    if (region == kElementwiseChain) {
      if (n.outputs.size() != 1)
        return fail("elementwise_chain expects one result");
      if (n.inputs.empty() || n.inputs.size() > kMaxOperands)
        return fail("elementwise_chain expects 1..kMaxOperands operands");
      const auto chain = ints_attr(n, "chain");
      if (chain.empty() || chain.size() % 3 != 0)
        return fail("elementwise_chain has a malformed `chain` program");
      const std::int64_t n_instr =
          static_cast<std::int64_t>(chain.size() / 3);
      if (n_instr > kMaxInstructions)
        return fail("elementwise_chain exceeds kMaxInstructions");
      const auto out_shape = shape(n.outputs[0]);
      const std::int64_t out_n = numel(n.outputs[0]);
      const std::int64_t rank =
          static_cast<std::int64_t>(out_shape.size());
      std::vector<std::int64_t> strides;
      strides.reserve(n.inputs.size() * out_shape.size());
      for (TensorId id : n.inputs) {
        const auto st = broadcast_strides(out_shape, shape(id));
        strides.insert(strides.end(), st.begin(), st.end());
      }
      float* out = f32(n.outputs[0]);
      for (std::int64_t o = 0; o < out_n; ++o) {
        float leaves[kMaxOperands];
        float vals[kMaxInstructions];
        std::int64_t offs[kMaxOperands];
        for (std::size_t i = 0; i < n.inputs.size(); ++i) offs[i] = 0;
        std::int64_t rem = o;
        for (std::int64_t d = rank; d-- > 0;) {
          const std::int64_t c = rem % out_shape[static_cast<std::size_t>(d)];
          rem /= out_shape[static_cast<std::size_t>(d)];
          for (std::size_t i = 0; i < n.inputs.size(); ++i)
            offs[i] += c * strides[i * static_cast<std::size_t>(rank) +
                                      static_cast<std::size_t>(d)];
        }
        for (std::size_t i = 0; i < n.inputs.size(); ++i)
          leaves[i] = f32c(n.inputs[i])[offs[i]];
        for (std::int64_t i = 0; i < n_instr; ++i) {
          const std::int32_t op =
              static_cast<std::int32_t>(chain[static_cast<std::size_t>(i * 3)]);
          const std::int64_t lr = chain[static_cast<std::size_t>(i * 3 + 1)];
          const std::int64_t rr = chain[static_cast<std::size_t>(i * 3 + 2)];
          const float lv =
              lr >= 0 ? leaves[static_cast<std::size_t>(lr)]
                      : vals[static_cast<std::size_t>(-lr - 1)];
          float v;
          if (op == kOpAdd) {
            const float rv = rr >= 0 ? leaves[static_cast<std::size_t>(rr)]
                                     : vals[static_cast<std::size_t>(-rr - 1)];
            v = lv + rv;
          } else if (op == kOpMul) {
            const float rv = rr >= 0 ? leaves[static_cast<std::size_t>(rr)]
                                     : vals[static_cast<std::size_t>(-rr - 1)];
            v = lv * rv;
          } else if (op == kOpSub) {
            const float rv = rr >= 0 ? leaves[static_cast<std::size_t>(rr)]
                                     : vals[static_cast<std::size_t>(-rr - 1)];
            v = lv - rv;
          } else if (op == kOpDiv) {
            const float rv = rr >= 0 ? leaves[static_cast<std::size_t>(rr)]
                                     : vals[static_cast<std::size_t>(-rr - 1)];
            v = lv / rv;
          } else if (op == kOpRelu) {
            v = lv > 0.0f ? lv : 0.0f;
          } else {
            v = unary_value(static_cast<UnaryFn>(op - kOpSin), lv);
          }
          vals[static_cast<std::size_t>(i)] = v;
        }
        out[o] = vals[static_cast<std::size_t>(n_instr - 1)];
      }
      return true;
    }
    if (region == kSnake) {
      if (n.inputs.size() != 3 || n.outputs.size() != 1)
        return fail("snake expects 3 inputs and 1 result");
      const auto out_shape = shape(n.outputs[0]);
      if (out_shape.empty())
        return fail("snake expects a ranked result");
      const std::int64_t rank =
          static_cast<std::int64_t>(out_shape.size());
      const auto sx = broadcast_strides(out_shape, shape(n.inputs[0]));
      const auto sa = broadcast_strides(out_shape, shape(n.inputs[1]));
      const auto sai = broadcast_strides(out_shape, shape(n.inputs[2]));
      snake_kernel(f32c(n.inputs[0]), f32c(n.inputs[1]), f32c(n.inputs[2]),
                   f32(n.outputs[0]), out_shape.data(), sx.data(), sa.data(),
                   sai.data(), rank, numel(n.outputs[0]));
      return true;
    }
    if (region == kAddLayerNormModulate) {
      if (n.inputs.size() != 5 || n.outputs.empty() || n.outputs.size() > 2)
        return fail("add_layer_norm_modulate expects 5 inputs and 1 or 2 results");
      const auto out_shape = shape(n.outputs[0]);
      if (out_shape.empty())
        return fail("add_layer_norm_modulate expects a ranked result");
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(out_shape.size());
      std::int64_t dim = 1;
      for (std::size_t d = static_cast<std::size_t>(axis);
           d < out_shape.size(); ++d)
        dim *= out_shape[d];
      const std::int64_t rows = numel(n.outputs[0]) / dim;
      const float eps = find_attr(n, "epsilon") != nullptr
                            ? float_attr(n, "epsilon", 1e-5f)
                            : float_attr(n, "eps", 1e-5f);
      const auto sa = broadcast_strides(out_shape, shape(n.inputs[0]));
      const auto sb = broadcast_strides(out_shape, shape(n.inputs[1]));
      const auto ss = broadcast_strides(out_shape, shape(n.inputs[2]));
      const auto so = broadcast_strides(out_shape, shape(n.inputs[3]));
      const auto sh = broadcast_strides(out_shape, shape(n.inputs[4]));
      add_layer_norm_modulate_kernel(
          f32c(n.inputs[0]), f32c(n.inputs[1]), f32c(n.inputs[2]),
          f32c(n.inputs[3]), f32c(n.inputs[4]), f32(n.outputs[0]),
          n.outputs.size() > 1 ? f32(n.outputs[1]) : nullptr,
          out_shape.data(), sa.data(), sb.data(), ss.data(), so.data(),
          sh.data(), static_cast<std::int64_t>(out_shape.size()), rows, dim,
          eps);
      return true;
    }
    return fail("unknown fused_region kind '" + region + "'");
  }


  default:
    *error = node_text(n) + ": not supported by the CPU Boom executor";
    return false;
  }
}

// The graph-level half of a node's checks: what the executor supports at all,
// and the property of shapes, attributes and dtypes its kernels assume. These
// are facts about the compiled graph, so they are rejected at compile time.
bool validate_node(const planner::Graph& g, const GraphNodeDesc& n, std::string* error) {
  auto shape = [&](TensorId id) -> const std::vector<std::int64_t>& {
    return g.tensors[id.value].shape;
  };
  auto dtype = [&](TensorId id) { return g.tensors[id.value].dtype; };
  auto fail = [&](const std::string& why) {
    *error = node_text(n) + ": " + why;
    return false;
  };
  auto arity = [&](std::size_t in, std::size_t out) {
    if (n.inputs.size() != in || n.outputs.size() != out)
      return fail("expected " + std::to_string(in) + " input(s) and " +
                  std::to_string(out) + " result(s), got " +
                  std::to_string(n.inputs.size()) + " and " +
                  std::to_string(n.outputs.size()));
    return true;
  };
  auto f32_in = [&](TensorId id) {
    return dtype(id) == DType::Float32
               ? true
               : fail("operand '" + g.tensors[id.value].name +
                      "' must be float32");
  };

  switch (n.op) {
  case OpKind::Matmul:
  case OpKind::MatmulBwd: {
    if (!arity(n.op == OpKind::Matmul ? 2 : 3,
               n.op == OpKind::Matmul ? 1 : 2))
      return false;
    if (shape(n.inputs[0]).size() != 2 || shape(n.inputs[1]).size() != 2)
      return fail("expects rank-2 operands");
    return true;
  }
  case OpKind::Bmm:
    return arity(2, 1) &&
           (shape(n.inputs[0]).size() == 3 && shape(n.inputs[1]).size() == 3
                ? true
                : fail("expects rank-3 operands"));
  case OpKind::Permute: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    const auto dims = ints_attr(n, "dims");
    if (dims.size() != in.size())
      return fail("`dims` does not describe a permutation of the operand");
    for (std::int64_t d : dims)
      if (d < 0 || static_cast<std::size_t>(d) >= in.size())
        return fail("`dims` axis out of range");
    return true;
  }
  case OpKind::IndexSelect:
    if (!arity(2, 1)) return false;
    if (int_attr(n, "axis", 0) != 0)
      return fail("only axis 0 is supported");
    if (shape(n.inputs[0]).size() != 2 || shape(n.inputs[1]).size() != 1)
      return fail("expects a [rows, dim] table and 1-D indices");
    if (dtype(n.inputs[1]) != DType::Int32)
      return fail("indices must be int32");
    return true;
  case OpKind::Embedding:
    if (!arity(2, 1)) return false;
    if (dtype(n.inputs[0]) != DType::Int32)
      return fail("indices must be int32");
    if (shape(n.inputs[1]).size() != 2)
      return fail("expects a [rows, dim] table");
    if (!f32_in(n.inputs[1]) || !f32_in(n.outputs[0])) return false;
    if (shape(n.outputs[0]).size() != shape(n.inputs[0]).size() + 1 ||
        shape(n.outputs[0]).back() != shape(n.inputs[1]).back())
      return fail("output must extend the indices' shape with the table dim");
    return true;
  case OpKind::ReduceSum: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    for (std::int64_t a : ints_attr(n, "axes")) {
      if (a < 0) a += static_cast<std::int64_t>(in.size());
      if (a < 0 || static_cast<std::size_t>(a) >= in.size())
        return fail("`axes` out of range");
    }
    return true;
  }
  case OpKind::Reshape:
    if (!arity(1, 1)) return false;
    return numel_of(shape(n.inputs[0])) == numel_of(shape(n.outputs[0]))
               ? true
               : fail("element count differs");
  case OpKind::Add:
  case OpKind::Mul:
    return arity(2, 1);
  case OpKind::Softmax:
    if (!arity(1, 1)) return false;
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  case OpKind::RmsNorm:
    if (!arity(2, 1)) return false;
    if (shape(n.inputs[0]).empty()) return fail("expects a non-scalar input");
    if (!f32_in(n.inputs[0]) || !f32_in(n.inputs[1])) return false;
    return shape(n.inputs[1]).size() == 1 &&
                   shape(n.inputs[1])[0] == shape(n.inputs[0]).back()
               ? true
               : fail("the weight must be one vector of the last dimension");
  case OpKind::Rope:
  case OpKind::RopeBwd: {
    if (!arity(1, 1)) return false;
    const auto& x = shape(n.inputs[0]);
    const std::int64_t head_dim = int_attr(n, "head_dim", 0);
    if (head_dim <= 0) return fail("`head_dim` is missing");
    if (x.empty() || x.back() % head_dim != 0)
      return fail("`head_dim` does not divide the last dimension");
    const std::int64_t rot_dims = int_attr(n, "rot_dims", 0);
    if (rot_dims < 0 || rot_dims > head_dim || (rot_dims != 0 && rot_dims % 2))
      return fail("`rot_dims` must be even, non-negative and <= head_dim");
    return true;
  }
  case OpKind::SiluMul:
  case OpKind::SiluMulBwd:
    return arity(n.op == OpKind::SiluMul ? 2 : 3,
                 n.op == OpKind::SiluMul ? 1 : 2);
  case OpKind::CrossEntropy:
    if (!arity(2, 1)) return false;
    if (shape(n.inputs[0]).size() != 2) return fail("expects [rows, cols] logits");
    if (dtype(n.inputs[1]) != DType::Int32) return fail("targets must be int32");
    return true;
  case OpKind::LmHeadLoss:
  case OpKind::LmHeadLossBwd: {
    if (!arity(n.op == OpKind::LmHeadLoss ? 3 : 4, 1)) return false;
    const auto& hidden = shape(n.inputs[0]);
    const auto& emb = shape(n.inputs[1]);
    if (hidden.size() != 2 || emb.size() != 2)
      return fail("expects [rows, hidden] hidden and [vocab, hidden] emb");
    if (hidden[1] != emb[1]) return fail("hidden and emb differ in width");
    if (dtype(n.inputs[2]) != DType::Int32)
      return fail("targets must be int32");
    if (numel_of(shape(n.inputs[2])) != hidden[0])
      return fail("targets must have one entry per hidden row");
    if (n.op == OpKind::LmHeadLossBwd &&
        (numel_of(shape(n.inputs[3])) != 1 ||
         dtype(n.inputs[3]) != DType::Float32))
      return fail("seed must be a one-element float32 tensor");
    return true;
  }
  case OpKind::SoftmaxBwd:
    if (!arity(2, 1)) return false;
    if (shape(n.inputs[0]).empty()) return fail("expects a non-scalar input");
    if (shape(n.inputs[1]) != shape(n.inputs[0]))
      return fail("dY must match the softmax output shape");
    return true;
  case OpKind::CrossEntropyBwd:
    if (!arity(2, 2)) return false;
    if (shape(n.inputs[0]).size() != 2) return fail("expects [rows, cols] logits");
    if (dtype(n.inputs[1]) != DType::Int32) return fail("targets must be int32");
    return true;
  case OpKind::RmsNormBwd:
    if (!arity(3, 2)) return false;
    if (shape(n.inputs[0]).empty()) return fail("expects a non-scalar input");
    return true;
  case OpKind::EmbeddingBwd:
    if (!arity(2, 1)) return false;
    if (dtype(n.inputs[0]) != DType::Int32) return fail("token ids must be int32");
    if (shape(n.inputs[1]).size() != 2)
      return fail("expects [rows, dim] gradients");
    if (int_attr(n, "vocab", 0) <= 0) return fail("`vocab` must be positive");
    return true;
  case OpKind::AdamW:
    if (n.outputs.size() != 3 ||
        (n.inputs.size() != 5 && n.inputs.size() != 6))
      return fail("expected 5 or 6 inputs and 3 results");
    if (dtype(n.inputs[4]) != DType::Int32)
      return fail("the step counter must be int32");
    return true;
  case OpKind::ClipGradNorm:
    return n.inputs.empty() || n.outputs.size() != n.inputs.size()
               ? fail("expects one result per gradient operand")
               : true;
  case OpKind::Relu:
    return arity(1, 1);
  case OpKind::Conv: {
    if (!arity(3, 1)) return false;
    if (shape(n.inputs[0]).size() != 4 || shape(n.inputs[1]).size() != 4)
      return fail("expects rank-4 NCHW input and OIHW weight");
    if (int_attr(n, "group", 1) != 1)
      return fail("conv with group != 1 is unsupported");
    const auto dilations = ints_attr_or(n, "dilations", {1, 1});
    if (dilations.size() != 2 || dilations[0] != 1 || dilations[1] != 1)
      return fail("conv with dilations != 1 is unsupported");
    if (ints_attr_or(n, "pads", {0, 0, 0, 0}).size() != 4)
      return fail("conv pads must have 4 entries");
    if (ints_attr_or(n, "strides", {1, 1}).size() != 2)
      return fail("conv strides must have 2 entries");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) && f32_in(n.inputs[2]);
  }
  case OpKind::MaxPool: {
    if (!arity(1, 1)) return false;
    if (shape(n.inputs[0]).size() != 4)
      return fail("expects a rank-4 NCHW input");
    if (int_attr(n, "ceil_mode", 0) != 0)
      return fail("max_pool with ceil_mode != 0 is unsupported");
    const auto dilations = ints_attr_or(n, "dilations", {1, 1});
    if (dilations.size() != 2 || dilations[0] != 1 || dilations[1] != 1)
      return fail("max_pool with dilations != 1 is unsupported");
    if (ints_attr(n, "kernel_shape").size() != 2)
      return fail("max_pool requires a 2-entry kernel_shape");
    if (ints_attr_or(n, "pads", {0, 0, 0, 0}).size() != 4)
      return fail("max_pool pads must have 4 entries");
    if (ints_attr_or(n, "strides", {1, 1}).size() != 2)
      return fail("max_pool strides must have 2 entries");
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }
  case OpKind::ReduceMean:
    if (n.outputs.size() != 1) return fail("expects exactly one result");
    if (n.inputs.size() < 2) return fail("expects an explicit axes input");
    return f32_in(n.inputs[0]);
  case OpKind::Gemm: {
    if (n.inputs.size() < 2 || n.inputs.size() > 3)
      return fail("gemm expects 2 or 3 inputs");
    if (shape(n.inputs[0]).size() != 2 || shape(n.inputs[1]).size() != 2)
      return fail("gemm requires rank-2 A and B");
    // Dispatch derives M, K and N from the declared shapes and indexes B with
    // them, so an inconsistent operand or result shape would read outside B.
    // Reject it here (a model whose input shape does not match its weights
    // reaches this check instead of the kernel).
    const auto &a = shape(n.inputs[0]);
    const auto &b = shape(n.inputs[1]);
    const bool trans_a = int_attr(n, "transA", 0) != 0;
    const bool trans_b = int_attr(n, "transB", 0) != 0;
    const std::int64_t M = trans_a ? a[1] : a[0];
    const std::int64_t K = trans_a ? a[0] : a[1];
    if (K != (trans_b ? b[1] : b[0]))
      return fail("gemm inner dimensions do not match");
    const std::int64_t N = trans_b ? b[0] : b[1];
    const auto &out = shape(n.outputs[0]);
    if (out.size() != 2 || out[0] != M || out[1] != N)
      return fail("gemm output shape does not match A x B");
    if (n.inputs.size() == 3) {
      const std::int64_t bias = numel_of(shape(n.inputs[2]));
      if (bias != N && bias != M * N)
        return fail("gemm bias must broadcast along the trailing axis");
    }
    return true;
  }

  // --- forward-mode primitives (round 25) ---------------------------------
  case OpKind::Conv1d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv1d expects 2 or 3 inputs");
    if (n.outputs.size() != 1) return fail("conv1d expects one result");
    const auto& x = shape(n.inputs[0]);
    const auto& w = shape(n.inputs[1]);
    if (x.size() != 3 || w.size() != 3)
      return fail("conv1d expects [B, C, L] input and [O, C/groups, K] weight");
    const std::int64_t stride = int_attr(n, "stride", 1);
    const std::int64_t padding = int_attr(n, "padding", 0);
    const std::int64_t dilation = int_attr(n, "dilation", 1);
    const std::int64_t groups = int_attr(n, "groups", 1);
    if (stride <= 0 || dilation <= 0 || groups <= 0 || padding < 0)
      return fail("conv1d stride/dilation/groups must be positive, padding "
                  "non-negative");
    if (w[0] % groups != 0 || x[1] % groups != 0 || w[1] * groups != x[1])
      return fail("conv1d groups do not divide the channels");
    const std::int64_t lout =
        (x[2] + 2 * padding - dilation * (w[2] - 1) - 1) / stride + 1;
    if (lout <= 0) return fail("conv1d kernel is larger than the input");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != 3 || out[0] != x[0] || out[1] != w[0] || out[2] != lout)
      return fail("conv1d result shape does not match the convolution");
    if (n.inputs.size() == 3)
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != w[0])
        return fail("conv1d bias must be one vector of the output channels");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) && f32_in(n.outputs[0]);
  }
  case OpKind::Conv2d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv2d expects 2 or 3 inputs");
    if (n.outputs.size() != 1) return fail("conv2d expects one result");
    const auto& x = shape(n.inputs[0]);
    const auto& w = shape(n.inputs[1]);
    if (x.size() != 4 || w.size() != 4)
      return fail("conv2d expects [B, C, H, W] input and [O, C/groups, kH, kW] "
                  "weight");
    for (const char* name : {"stride", "padding", "dilation"}) {
      const auto v = ints_attr(n, name);
      if (!v.empty() && v.size() != 1 && v.size() != 2)
        return fail("conv2d spatial attributes must be integers or (H W) "
                    "pairs");
    }
    const auto s = int_pair_attr(n, "stride", 1, 1);
    const auto p = int_pair_attr(n, "padding", 0, 0);
    const auto d = int_pair_attr(n, "dilation", 1, 1);
    const std::int64_t groups = int_attr(n, "groups", 1);
    if (s.first <= 0 || s.second <= 0 || d.first <= 0 || d.second <= 0 ||
        groups <= 0 || p.first < 0 || p.second < 0)
      return fail("conv2d stride/dilation/groups must be positive, padding "
                  "non-negative");
    if (w[0] % groups != 0 || x[1] != w[1] * groups)
      return fail("conv2d groups do not match the channels");
    const std::int64_t hout =
        (x[2] + 2 * p.first - d.first * (w[2] - 1) - 1) / s.first + 1;
    const std::int64_t wout =
        (x[3] + 2 * p.second - d.second * (w[3] - 1) - 1) / s.second + 1;
    if (hout <= 0 || wout <= 0)
      return fail("conv2d kernel is larger than the input");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != 4 || out[0] != x[0] || out[1] != w[0] ||
        out[2] != hout || out[3] != wout)
      return fail("conv2d result shape does not match the convolution");
    if (n.inputs.size() == 3)
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != w[0])
        return fail("conv2d bias must be one vector of the output channels");
    if (!f32_in(n.inputs[0]) || !f32_in(n.inputs[1]) || !f32_in(n.outputs[0]))
      return false;
    return n.inputs.size() != 3 || f32_in(n.inputs[2]);
  }
  case OpKind::ConvTranspose2d: {
    if (n.inputs.size() != 2 && n.inputs.size() != 3)
      return fail("conv_transpose2d expects 2 or 3 inputs");
    if (n.outputs.size() != 1)
      return fail("conv_transpose2d expects one result");
    const auto& x = shape(n.inputs[0]);
    const auto& w = shape(n.inputs[1]);
    if (x.size() != 4 || w.size() != 4)
      return fail("conv_transpose2d expects [B, C, H, W] input and "
                  "[C, O/groups, kH, kW] weight");
    for (const char* name : {"stride", "padding", "output_padding"}) {
      const auto v = ints_attr(n, name);
      if (!v.empty() && v.size() != 1 && v.size() != 2)
        return fail("conv_transpose2d spatial attributes must be integers or "
                    "(H W) pairs");
    }
    const auto s = int_pair_attr(n, "stride", 1, 1);
    const auto p = int_pair_attr(n, "padding", 0, 0);
    const auto op = int_pair_attr(n, "output_padding", 0, 0);
    const std::int64_t groups = int_attr(n, "groups", 1);
    if (s.first <= 0 || s.second <= 0 || groups <= 0 || p.first < 0 ||
        p.second < 0 || op.first < 0 || op.second < 0)
      return fail("conv_transpose2d stride/groups must be positive, padding "
                  "non-negative");
    if (op.first >= s.first || op.second >= s.second)
      return fail("conv_transpose2d output_padding must be smaller than "
                  "stride");
    if (w[0] != x[1] || x[1] % groups != 0)
      return fail("conv_transpose2d groups do not match the channels");
    const std::int64_t cout = w[1] * groups;
    const std::int64_t hout =
        (x[2] - 1) * s.first - 2 * p.first + (w[2] - 1) + op.first + 1;
    const std::int64_t wout =
        (x[3] - 1) * s.second - 2 * p.second + (w[3] - 1) + op.second + 1;
    if (hout <= 0 || wout <= 0)
      return fail("conv_transpose2d output spatial dims are not positive");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != 4 || out[0] != x[0] || out[1] != cout ||
        out[2] != hout || out[3] != wout)
      return fail("conv_transpose2d result shape does not match the "
                  "convolution");
    if (n.inputs.size() == 3)
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != cout)
        return fail("conv_transpose2d bias must be one vector of the output "
                    "channels");
    if (!f32_in(n.inputs[0]) || !f32_in(n.inputs[1]) || !f32_in(n.outputs[0]))
      return false;
    return n.inputs.size() != 3 || f32_in(n.inputs[2]);
  }
  case OpKind::Cumsum: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("cumsum expects a ranked tensor");
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("cumsum `axis` out of range");
    if (shape(n.outputs[0]) != in)
      return fail("cumsum keeps the operand shape");
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }
  case OpKind::Greater: {
    if (!arity(2, 1)) return false;
    const auto& out = shape(n.outputs[0]);
    if (shape(n.inputs[0]).size() > out.size() ||
        shape(n.inputs[1]).size() > out.size())
      return fail("operand rank exceeds the result rank");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) && f32_in(n.outputs[0]);
  }
  case OpKind::Remainder: {
    if (!arity(2, 1)) return false;
    const auto& out = shape(n.outputs[0]);
    if (shape(n.inputs[0]).size() > out.size() ||
        shape(n.inputs[1]).size() > out.size())
      return fail("operand rank exceeds the result rank");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) && f32_in(n.outputs[0]);
  }
  case OpKind::Sub:
  case OpKind::Div: {
    if (!arity(2, 1)) return false;
    const auto& out = shape(n.outputs[0]);
    if (shape(n.inputs[0]).size() > out.size() ||
        shape(n.inputs[1]).size() > out.size())
      return fail("operand rank exceeds the result rank");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) && f32_in(n.outputs[0]);
  }
  case OpKind::Clamp: {
    if (!arity(1, 1)) return false;
    if (shape(n.outputs[0]) != shape(n.inputs[0]))
      return fail("clamp keeps the operand shape");
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }
  case OpKind::Stft: {
    if (!arity(2, 1)) return false;
    const auto& x = shape(n.inputs[0]);
    const auto& basis = shape(n.inputs[1]);
    const auto& out = shape(n.outputs[0]);
    const std::int64_t n_fft = int_attr(n, "n_fft", 0);
    const std::int64_t hop = int_attr(n, "hop", 0);
    if (x.size() != 2 || basis.size() != 2 || out.size() != 3)
      return fail("stft expects a [B, L] signal, a [2F, n_fft] basis and a "
                  "[B, 2F, frames] result");
    if (n_fft < 2 || n_fft % 2 != 0 || hop <= 0)
      return fail("stft needs an even `n_fft` >= 2 and a positive `hop`");
    if (basis[0] != n_fft + 2 || basis[1] != n_fft)
      return fail("the stft basis must be [n_fft + 2, n_fft]");
    if (out[0] != x[0] || out[1] != basis[0] || out[2] != 1 + x[1] / hop)
      return fail("stft result shape does not match the transform");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) && f32_in(n.outputs[0]);
  }
  case OpKind::OverlapAdd: {
    if (!arity(2, 1)) return false;
    const auto& fr = shape(n.inputs[0]);
    const auto& win = shape(n.inputs[1]);
    const auto& out = shape(n.outputs[0]);
    const std::int64_t hop = int_attr(n, "hop", 0);
    if (fr.size() != 3 || win.size() != 1 || out.size() != 3)
      return fail("overlap_add expects [B, TT, n] frames, an [n] window and "
                  "a [B, 1, hop*(TT-1)] result");
    if (hop <= 0 || fr[1] < 1 || fr[2] < 2 || win[0] != fr[2])
      return fail("overlap_add needs positive `hop`, TT >= 1, n >= 2 and a "
                  "window of n taps");
    if (out[0] != fr[0] || out[1] != 1 || out[2] != hop * (fr[1] - 1))
      return fail("overlap_add result shape does not match the geometry");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) && f32_in(n.outputs[0]);
  }
  case OpKind::Pad: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("pad expects a non-scalar input");
    if (in.size() > 8) return fail("pad supports at most rank 8");
    const auto pads = ints_attr(n, "pads");
    if (pads.size() != 2 * in.size())
      return fail("`pads` must hold a begin and an end per axis");
    for (std::int64_t p : pads)
      if (p < 0) return fail("only non-negative constant padding is supported");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != in.size()) return fail("pad kept the rank but not the shape");
    for (std::size_t d = 0; d < in.size(); ++d)
      if (out[d] != in[d] + pads[d] + pads[d + in.size()])
        return fail("pad result shape does not match `pads`");
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }
  case OpKind::RepeatInterleave: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("repeat_interleave expects a non-scalar input");
    if (in.size() > 8) return fail("repeat_interleave supports at most rank 8");
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    const std::int64_t repeats = int_attr(n, "repeats", 1);
    if (repeats <= 0) return fail("`repeats` must be positive");
    const auto& out = shape(n.outputs[0]);
    if (out.size() != in.size() || out[axis] != in[axis] * repeats)
      return fail("repeat_interleave result shape does not match `repeats`");
    for (std::size_t d = 0; d < in.size(); ++d)
      if (d != static_cast<std::size_t>(axis) && out[d] != in[d])
        return fail("repeat_interleave changed an unselected axis");
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }
  case OpKind::Chunk: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("chunk expects a non-scalar input");
    if (in.size() > 8) return fail("chunk supports at most rank 8");
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    const std::int64_t chunks = int_attr(n, "chunks", 0);
    const std::int64_t index = int_attr(n, "index", 0);
    if (chunks <= 0) return fail("`chunks` must be positive");
    if (index < 0 || index >= chunks) return fail("`index` out of range");
    const std::int64_t per = (in[axis] + chunks - 1) / chunks;
    const std::int64_t want =
        std::min(per, std::max<std::int64_t>(in[axis] - index * per, 0));
    const auto& out = shape(n.outputs[0]);
    if (out.size() != in.size() || out[axis] != want)
      return fail("chunk result shape does not match the split");
    for (std::size_t d = 0; d < in.size(); ++d)
      if (d != static_cast<std::size_t>(axis) && out[d] != in[d])
        return fail("chunk changed an unsplit axis");
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }
  case OpKind::Slice: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    const auto& out = shape(n.outputs[0]);
    if (in.empty() || out.size() != in.size())
      return fail("slice expects a non-scalar input and a same-rank result");
    if (in.size() > 8) return fail("slice supports at most rank 8");
    if (find_attr(n, "starts") != nullptr) {
      const auto starts = ints_attr(n, "starts");
      const auto ends = ints_attr(n, "ends");
      if (starts.size() != ends.size())
        return fail("`starts` and `ends` must have the same length");
      const auto axes_attr = ints_attr(n, "axes");
      const bool has_axes = find_attr(n, "axes") != nullptr;
      if (has_axes && axes_attr.size() != starts.size())
        return fail("`axes` must have the same length as `starts`");
      for (std::size_t k = 0; k < starts.size(); ++k) {
        std::int64_t a = has_axes ? axes_attr[k] : static_cast<std::int64_t>(k);
        if (a < 0) a += static_cast<std::int64_t>(in.size());
        if (a < 0 || static_cast<std::size_t>(a) >= in.size())
          return fail("`axes` out of range");
        std::int64_t s = starts[k];
        std::int64_t e = ends[k];
        if (s < 0) s += in[a];
        if (e < 0) e += in[a];
        if (s < 0 || e < s || e > in[a])
          return fail("slice bounds out of range");
        if (out[a] != e - s)
          return fail("slice result length does not match the bounds");
      }
      for (std::size_t d = 0; d < in.size(); ++d) {
        bool touched = false;
        for (std::size_t k = 0; k < starts.size(); ++k) {
          std::int64_t a = has_axes ? axes_attr[k] : static_cast<std::int64_t>(k);
          if (a < 0) a += static_cast<std::int64_t>(in.size());
          if (static_cast<std::size_t>(a) == d) touched = true;
        }
        if (!touched && out[d] != in[d])
          return fail("slice changed an unlisted axis");
      }
    } else if (find_attr(n, "start") != nullptr) {
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(in.size());
      if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
        return fail("`axis` out of range");
      std::int64_t s = int_attr(n, "start", 0);
      std::int64_t e = int_attr(n, "end", in[static_cast<std::size_t>(axis)]);
      if (s < 0) s += in[static_cast<std::size_t>(axis)];
      if (e < 0) e += in[static_cast<std::size_t>(axis)];
      if (s < 0 || e < s || e > in[static_cast<std::size_t>(axis)])
        return fail("slice bounds out of range");
      if (out[static_cast<std::size_t>(axis)] != e - s)
        return fail("slice result length does not match the bounds");
      for (std::size_t d = 0; d < in.size(); ++d)
        if (d != static_cast<std::size_t>(axis) && out[d] != in[d])
          return fail("slice changed an unlisted axis");
    } else {
      const std::int64_t offset = int_attr(n, "offset", 0);
      const std::int64_t length = int_attr(n, "length", 0);
      const std::int64_t stride = int_attr(n, "stride", 1);
      if (offset < 0 || length < 0 || stride <= 0)
        return fail("slice offset/length/stride out of range");
      const std::int64_t last =
          length == 0 ? offset : offset + (length - 1) * stride;
      if (length == 0 ? offset > in.back() : last >= in.back())
        return fail("slice span leaves the last axis");
      if (out.back() != length)
        return fail("slice result length does not match `length`");
      for (std::size_t d = 0; d + 1 < in.size(); ++d)
        if (out[d] != in[d])
          return fail("slice changed a leading axis");
    }
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }
  case OpKind::Concat: {
    if (n.inputs.empty()) return fail("concat expects at least one operand");
    if (n.outputs.size() != 1) return fail("concat expects one result");
    const auto& out = shape(n.outputs[0]);
    if (out.empty() || out.size() > 8)
      return fail("concat supports ranks 1 to 8");
    auto axis = int_attr(n, "axis", 0);
    if (axis < 0) axis += static_cast<std::int64_t>(out.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= out.size())
      return fail("`axis` out of range");
    std::int64_t sum = 0;
    for (TensorId id : n.inputs) {
      const auto& in = shape(id);
      if (in.size() != out.size())
        return fail("concat operands must share the result's rank");
      for (std::size_t d = 0; d < in.size(); ++d)
        if (d != static_cast<std::size_t>(axis) && in[d] != out[d])
          return fail("concat operands differ on a non-concatenated axis");
      sum += in[axis];
      if (!f32_in(id)) return false;
    }
    if (sum != out[axis])
      return fail("concat result length does not match the operands");
    return f32_in(n.outputs[0]);
  }
  case OpKind::LayerNorm: {
    if (n.inputs.empty() || n.inputs.size() > 3)
      return fail("layer_norm expects 1 to 3 inputs");
    if (n.outputs.size() != 1) return fail("layer_norm expects one result");
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("layer_norm expects a non-scalar input");
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    std::int64_t dim = 1;
    for (std::size_t d = static_cast<std::size_t>(axis); d < in.size(); ++d)
      dim *= in[d];
    if (shape(n.outputs[0]) != in)
      return fail("layer_norm keeps the operand shape");
    if (n.inputs.size() > 1)
      if (shape(n.inputs[1]).size() != 1 || shape(n.inputs[1])[0] != dim)
        return fail("layer_norm weight must be one vector of the normalised span");
    if (n.inputs.size() > 2)
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != dim)
        return fail("layer_norm bias must be one vector of the normalised span");
    if (!f32_in(n.inputs[0]) || !f32_in(n.outputs[0])) return false;
    for (std::size_t i = 1; i < n.inputs.size(); ++i)
      if (!f32_in(n.inputs[i])) return false;
    return true;
  }
  case OpKind::L2Normalize: {
    if (!arity(1, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("l2_normalize expects a non-scalar input");
    if (in.size() > 8) return fail("l2_normalize supports at most rank 8");
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    if (shape(n.outputs[0]) != in) return fail("l2_normalize keeps the shape");
    if (float_attr(n, "epsilon", 1e-12f) < 0.0f)
      return fail("`epsilon` must be non-negative");
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }
  case OpKind::Conv1dBwd: {
    if (!arity(3, 1)) return false;
    const auto& x = shape(n.inputs[0]);
    const auto& w = shape(n.inputs[1]);
    const auto& dy = shape(n.inputs[2]);
    if (x.size() != 3 || w.size() != 3 || dy.size() != 3)
      return fail("conv1d_bwd expects x/w/dY with rank 3");
    const std::int64_t stride = int_attr(n, "stride", 1);
    const std::int64_t padding = int_attr(n, "padding", 0);
    const std::int64_t dilation = int_attr(n, "dilation", 1);
    const std::int64_t groups = int_attr(n, "groups", 1);
    if (stride <= 0 || dilation <= 0 || groups <= 0 || padding < 0)
      return fail("conv1d_bwd stride/dilation/groups must be positive");
    if (w[0] % groups != 0 || x[1] % groups != 0 || w[1] * groups != x[1])
      return fail("conv1d_bwd groups do not divide the channels");
    if (dy[0] != x[0] || dy[1] != w[0])
      return fail("conv1d_bwd dY batch/channel mismatch");
    if (shape(n.outputs[0]) != x)
      return fail("conv1d_bwd result must have the input shape");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) &&
           f32_in(n.inputs[2]) && f32_in(n.outputs[0]);
  }
  case OpKind::L2NormBwd: {
    if (!arity(2, 1)) return false;
    const auto& in = shape(n.inputs[0]);
    if (in.empty()) return fail("l2norm_bwd expects a non-scalar input");
    auto axis = int_attr(n, "axis", -1);
    if (axis < 0) axis += static_cast<std::int64_t>(in.size());
    if (axis < 0 || static_cast<std::size_t>(axis) >= in.size())
      return fail("`axis` out of range");
    if (shape(n.inputs[1]) != in || shape(n.outputs[0]) != in)
      return fail("l2norm_bwd keeps the shape");
    if (float_attr(n, "epsilon", 1e-12f) < 0.0f)
      return fail("`epsilon` must be non-negative");
    return f32_in(n.inputs[0]) && f32_in(n.inputs[1]) &&
           f32_in(n.outputs[0]);
  }
  case OpKind::GdnRecurrence: {
    if (!arity(7, 1)) return false;
    const auto& qn = shape(n.inputs[0]);
    const auto& kn = shape(n.inputs[1]);
    const auto& v = shape(n.inputs[2]);
    const auto& br = shape(n.inputs[3]);
    const auto& ar = shape(n.inputs[4]);
    const auto& al = shape(n.inputs[5]);
    const auto& db = shape(n.inputs[6]);
    const auto& out = shape(n.outputs[0]);
    const std::int64_t hk = int_attr(n, "key_heads", 0);
    const std::int64_t hv = int_attr(n, "value_heads", 0);
    const std::int64_t dk = int_attr(n, "key_dim", 0);
    const std::int64_t dv = int_attr(n, "value_dim", 0);
    if (hk <= 0 || hv <= 0 || dk <= 0 || dv <= 0 || hv % hk != 0)
      return fail("gdn_recurrence head attributes are invalid");
    if (qn.size() != 2 || kn.size() != 2 || v.size() != 2 || br.size() != 2 ||
        ar.size() != 2 || al.size() != 1 || db.size() != 1 || out.size() != 2)
      return fail("gdn_recurrence rank mismatch");
    const std::int64_t T = qn[0];
    if (T <= 0 || qn[1] != hk * dk || kn[0] != T || kn[1] != hk * dk ||
        v[0] != T || v[1] != hv * dv || br[0] != T || br[1] != hv ||
        ar[0] != T || ar[1] != hv || al[0] != hv || db[0] != hv ||
        out[0] != T || out[1] != hv * dv)
      return fail("gdn_recurrence shape mismatch");
    for (const auto& in : n.inputs)
      if (!f32_in(in)) return false;
    return f32_in(n.outputs[0]);
  }
  case OpKind::GdnRecurrenceBwd: {
    if (!arity(8, 5)) return false;
    const auto& qn = shape(n.inputs[0]);
    const auto& kn = shape(n.inputs[1]);
    const auto& v = shape(n.inputs[2]);
    const auto& br = shape(n.inputs[3]);
    const auto& ar = shape(n.inputs[4]);
    const auto& al = shape(n.inputs[5]);
    const auto& db = shape(n.inputs[6]);
    const auto& dO = shape(n.inputs[7]);
    const std::int64_t hk = int_attr(n, "key_heads", 0);
    const std::int64_t hv = int_attr(n, "value_heads", 0);
    const std::int64_t dk = int_attr(n, "key_dim", 0);
    const std::int64_t dv = int_attr(n, "value_dim", 0);
    if (hk <= 0 || hv <= 0 || dk <= 0 || dv <= 0 || hv % hk != 0)
      return fail("gdn_recurrence_bwd head attributes are invalid");
    if (qn.size() != 2 || kn.size() != 2 || v.size() != 2 || br.size() != 2 ||
        ar.size() != 2 || al.size() != 1 || db.size() != 1 || dO.size() != 2)
      return fail("gdn_recurrence_bwd rank mismatch");
    const std::int64_t T = qn[0];
    if (T <= 0 || qn[1] != hk * dk || kn[0] != T || kn[1] != hk * dk ||
        v[0] != T || v[1] != hv * dv || br[0] != T || br[1] != hv ||
        ar[0] != T || ar[1] != hv || al[0] != hv || db[0] != hv ||
        dO[0] != T || dO[1] != hv * dv)
      return fail("gdn_recurrence_bwd shape mismatch");
    if (shape(n.outputs[0]) != qn || shape(n.outputs[1]) != kn ||
        shape(n.outputs[2]) != v || shape(n.outputs[3]) != br ||
        shape(n.outputs[4]) != ar)
      return fail("gdn_recurrence_bwd result shape mismatch");
    for (const auto& in : n.inputs)
      if (!f32_in(in)) return false;
    for (const auto& out : n.outputs)
      if (!f32_in(out)) return false;
    return true;
  }
  case OpKind::Sin:
  case OpKind::Cos:
  case OpKind::Tanh:
  case OpKind::Exp:
  case OpKind::Sqrt:
  case OpKind::Mish:
  case OpKind::Gelu:
  case OpKind::Sigmoid:
  case OpKind::Silu: {
    if (!arity(1, 1)) return false;
    if (shape(n.outputs[0]) != shape(n.inputs[0]))
      return fail("an elementwise activation keeps the operand shape");
    if (n.op == OpKind::Gelu) {
      if (const Attribute* a = find_attr(n, "approximate")) {
        if (const auto* v = std::get_if<std::string>(&a->value)) {
          if (*v != "none" && *v != "tanh")
            return fail("`approximate` must be \"none\" or \"tanh\"");
        } else if (std::get_if<bool>(&a->value) == nullptr) {
          return fail("`approximate` must be a string or a boolean");
        }
      }
    }
    return f32_in(n.inputs[0]) && f32_in(n.outputs[0]);
  }

  case OpKind::FusedRegion: {
    using namespace planner::device_glue;
    const auto region = string_attr(n, "fused_region", "");
    if (region.empty())
      return fail("fused_region node has no `fused_region` attribute");
    auto static_positive = [&](const std::vector<std::int64_t>& sh) {
      if (sh.size() > static_cast<std::size_t>(kMaxRank)) return false;
      for (std::int64_t d : sh)
        if (d <= 0) return false;
      return true;
    };
    auto broadcasts_to = [&](const std::vector<std::int64_t>& src,
                             const std::vector<std::int64_t>& out) {
      if (src.size() > out.size()) return false;
      const std::size_t lead = out.size() - src.size();
      for (std::size_t i = 0; i < src.size(); ++i)
        if (src[i] != 1 && src[i] != out[lead + i]) return false;
      return true;
    };
    if (region == kAddRmsNorm) {
      if (n.inputs.size() != 3 || n.outputs.empty() || n.outputs.size() > 2)
        return fail("add_rms_norm expects 3 inputs and 1 or 2 results");
      for (TensorId id : n.inputs)
        if (!f32_in(id)) return false;
      for (TensorId id : n.outputs)
        if (!f32_in(id)) return false;
      const auto& out = shape(n.outputs[0]);
      if (out.empty()) return fail("add_rms_norm expects a ranked result");
      if (!static_positive(out)) return fail("shape dimensions must be positive");
      for (TensorId id : n.inputs)
        if (!static_positive(shape(id)))
          return fail("shape dimensions must be positive");
      if (!broadcasts_to(shape(n.inputs[0]), out) ||
          !broadcasts_to(shape(n.inputs[1]), out))
        return fail("add operands do not broadcast to the result shape");
      if (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != out.back())
        return fail("add_rms_norm weight must be one vector of the last axis");
      if (n.outputs.size() > 1 && shape(n.outputs[1]) != out)
        return fail("add_rms_norm sum must keep the result shape");
      return float_attr(n, "eps", 1e-6f) >= 0.0f
                 ? true
                 : fail("`eps` must be non-negative");
    }
    if (region == kAddLayerNorm) {
      if (n.inputs.size() < 2 || n.inputs.size() > 4 || n.outputs.empty() ||
          n.outputs.size() > 2)
        return fail("add_layer_norm expects 2 to 4 inputs and 1 or 2 results");
      for (TensorId id : n.inputs)
        if (!f32_in(id)) return false;
      for (TensorId id : n.outputs)
        if (!f32_in(id)) return false;
      const auto& out = shape(n.outputs[0]);
      if (out.empty()) return fail("add_layer_norm expects a non-scalar result");
      if (!static_positive(out)) return fail("shape dimensions must be positive");
      for (TensorId id : n.inputs)
        if (!static_positive(shape(id)))
          return fail("shape dimensions must be positive");
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(out.size());
      if (axis < 0 || static_cast<std::size_t>(axis) >= out.size())
        return fail("`axis` out of range");
      std::int64_t dim = 1;
      for (std::size_t d = static_cast<std::size_t>(axis); d < out.size(); ++d)
        dim *= out[d];
      if (!broadcasts_to(shape(n.inputs[0]), out) ||
          !broadcasts_to(shape(n.inputs[1]), out))
        return fail("add operands do not broadcast to the result shape");
      if (n.inputs.size() > 2 &&
          (shape(n.inputs[2]).size() != 1 || shape(n.inputs[2])[0] != dim))
        return fail("add_layer_norm weight must be one vector of the normalised span");
      if (n.inputs.size() > 3 &&
          (shape(n.inputs[3]).size() != 1 || shape(n.inputs[3])[0] != dim))
        return fail("add_layer_norm bias must be one vector of the normalised span");
      if (n.outputs.size() > 1 && shape(n.outputs[1]) != out)
        return fail("add_layer_norm sum must keep the result shape");
      const float eps = find_attr(n, "epsilon") != nullptr
                            ? float_attr(n, "epsilon", 1e-5f)
                            : float_attr(n, "eps", 1e-5f);
      return eps >= 0.0f ? true : fail("`epsilon` must be non-negative");
    }
    if (region == kElementwiseChain) {
      if (n.outputs.size() != 1)
        return fail("elementwise_chain expects one result");
      if (n.inputs.empty() || n.inputs.size() > kMaxOperands)
        return fail("elementwise_chain expects 1..kMaxOperands operands");
      const auto chain = ints_attr(n, "chain");
      if (chain.empty() || chain.size() % 3 != 0)
        return fail("elementwise_chain has a malformed `chain` program");
      const std::int64_t n_instr = static_cast<std::int64_t>(chain.size() / 3);
      if (n_instr > kMaxInstructions)
        return fail("elementwise_chain exceeds kMaxInstructions");
      for (TensorId id : n.inputs)
        if (!f32_in(id)) return false;
      if (!f32_in(n.outputs[0])) return false;
      const auto& out = shape(n.outputs[0]);
      if (!static_positive(out))
        return fail("elementwise_chain result shape must be static positive "
                    "of rank at most kMaxRank");
      for (TensorId id : n.inputs)
        if (!static_positive(shape(id)) || !broadcasts_to(shape(id), out))
          return fail("elementwise_chain operand does not broadcast to the result shape");
      auto ref_ok = [&](int64_t ref, std::int64_t instr) {
        if (ref >= 0) return ref < static_cast<int64_t>(n.inputs.size());
        const std::int64_t target = -ref - 1;
        return target >= 0 && target < instr;
      };
      for (std::int64_t i = 0; i < n_instr; ++i) {
        const int64_t opcode = chain[static_cast<std::size_t>(i * 3)];
        const int64_t lhs = chain[static_cast<std::size_t>(i * 3 + 1)];
        const int64_t rhs = chain[static_cast<std::size_t>(i * 3 + 2)];
        if (!validOpcode(static_cast<int32_t>(opcode)))
          return fail("elementwise_chain instruction has an invalid opcode");
        if (!ref_ok(lhs, i))
          return fail("elementwise_chain lhs reference is out of range");
        if (isBinaryOpcode(static_cast<int32_t>(opcode))) {
          if (!ref_ok(rhs, i))
            return fail("elementwise_chain rhs reference is out of range");
        } else if (isUnaryOpcode(static_cast<int32_t>(opcode))) {
          if (rhs != 0)
            return fail("elementwise_chain unary instruction has a rhs reference");
        } else {
          return fail("elementwise_chain instruction has an invalid opcode");
        }
      }
      return true;
    }
    if (region == kSnake) {
      if (n.inputs.size() != 3 || n.outputs.size() != 1)
        return fail("snake expects 3 inputs and 1 result");
      for (TensorId id : n.inputs)
        if (!f32_in(id)) return false;
      if (!f32_in(n.outputs[0])) return false;
      const auto& out = shape(n.outputs[0]);
      if (!static_positive(out) || out.empty())
        return fail("snake result shape must be static positive of rank at "
                    "most kMaxRank");
      for (TensorId id : n.inputs)
        if (!static_positive(shape(id)) || !broadcasts_to(shape(id), out))
          return fail("snake operand does not broadcast to the result shape");
      return true;
    }
    if (region == kAddLayerNormModulate) {
      if (n.inputs.size() != 5 || n.outputs.empty() || n.outputs.size() > 2)
        return fail("add_layer_norm_modulate expects 5 inputs and 1 or 2 results");
      for (TensorId id : n.inputs)
        if (!f32_in(id)) return false;
      for (TensorId id : n.outputs)
        if (!f32_in(id)) return false;
      const auto& out = shape(n.outputs[0]);
      if (out.empty() || !static_positive(out))
        return fail("add_layer_norm_modulate result shape must be static "
                    "positive of rank at most kMaxRank");
      for (TensorId id : n.inputs)
        if (!static_positive(shape(id)) || !broadcasts_to(shape(id), out))
          return fail("add_layer_norm_modulate operand does not broadcast to "
                      "the result shape");
      auto axis = int_attr(n, "axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(out.size());
      if (axis < 0 || static_cast<std::size_t>(axis) >= out.size())
        return fail("`axis` out of range");
      if (n.outputs.size() > 1 && shape(n.outputs[1]) != out)
        return fail("add_layer_norm_modulate sum must keep the result shape");
      const float eps = find_attr(n, "epsilon") != nullptr
                            ? float_attr(n, "epsilon", 1e-5f)
                            : float_attr(n, "eps", 1e-5f);
      return eps >= 0.0f ? true : fail("`epsilon` must be non-negative");
    }
    return fail("unknown fused_region kind '" + region + "'");
  }
  default:
    *error = node_text(n) + ": not supported by the CPU Boom executor";
    return false;
  }
}

// The axis operand of a ReduceMean is a constant int64 vector; read it once at
// compile so dispatch does not depend on the buffers being initialized.
bool reduce_mean_axes(const planner::Graph& g, const GraphNodeDesc& n,
                      const std::vector<std::byte*>& buffers,
                      std::vector<std::int64_t>* axes, std::string* error) {
  if (n.inputs.size() < 2) {
    *error = "reduce_mean requires an explicit axes input in v0";
    return false;
  }
  const TensorDesc& t = g.tensors[n.inputs[1].value];
  if (!t.is_constant) {
    *error = "reduce_mean axes must be a constant";
    return false;
  }
  const std::byte* bytes = buffers[t.id.value];
  if (!bytes) {
    *error = "reduce_mean axes constant has no storage";
    return false;
  }
  const std::int64_t n_axes = numel_of(t.shape);
  axes->clear();
  if (t.dtype == DType::Int64) {
    if (t.size_bytes < static_cast<std::uint64_t>(n_axes) * sizeof(std::int64_t)) {
      *error = "reduce_mean axes constant is too small";
      return false;
    }
    const auto* p = reinterpret_cast<const std::int64_t*>(bytes);
    axes->assign(p, p + n_axes);
  } else if (t.dtype == DType::Int32) {
    if (t.size_bytes < static_cast<std::uint64_t>(n_axes) * sizeof(std::int32_t)) {
      *error = "reduce_mean axes constant is too small";
      return false;
    }
    const auto* p = reinterpret_cast<const std::int32_t*>(bytes);
    for (std::int64_t i = 0; i < n_axes; ++i) axes->push_back(p[i]);
  } else {
    *error = "reduce_mean axes must be int32 or int64";
    return false;
  }
  // Normalize negative axes and reject an out-of-range or duplicated one: a
  // duplicate would count the same dimension twice in the divisor.
  const std::int64_t rank =
      static_cast<std::int64_t>(g.tensors[n.inputs[0].value].shape.size());
  for (std::size_t i = 0; i < axes->size(); ++i) {
    std::int64_t& a = (*axes)[i];
    if (a < 0) a += rank;
    if (a < 0 || a >= rank) {
      *error = "reduce_mean axis out of range for rank " + std::to_string(rank);
      return false;
    }
    for (std::size_t j = 0; j < i; ++j)
      if ((*axes)[j] == a) {
        *error = "reduce_mean has duplicate axes";
        return false;
      }
  }
  return true;
}

} // namespace

// --- the compiled graph -----------------------------------------------------

struct Executable::Impl {
  planner::Graph graph;
  // One allocation per buffer slot (BufferReusePass classes share a slot).
  // Class slots whose static arena offset was recorded by BoomArena are carved
  // out of `arena` (classes with disjoint live intervals share arena bytes);
  // all other slots keep their own `slot_bytes` allocation.
  std::vector<std::vector<std::byte>> slot_bytes;
  std::vector<std::byte> arena;
  std::vector<std::int64_t> slot_of;  // by tensor id
  std::vector<std::byte*> buffers;    // by tensor id, into slot_bytes/arena
  std::vector<TensorId> input_ids;
  std::vector<TensorId> output_ids;
  std::vector<TensorType> input_types;
  std::vector<TensorType> output_types;
  // Graph constants, in graph tensor order; `data` points into slot_bytes and
  // is never written by run().
  std::vector<ParameterInfo> parameters;
  // (data :bound ...) slots, in document parameter order. Each targets its
  // constant's buffer; bind_parameter copies into it.
  struct BoundSlot {
    std::string name;   // binding name from the document
    std::byte* target;  // the constant's buffer (zero until bound)
    std::uint64_t size_bytes = 0;
    bool bound = false;
  };
  std::vector<BoundSlot> bound;
  // Set by the first successful run; binding afterwards is rejected.
  mutable bool has_run = false;

  // Compile-time scratch: padded NCHW input (conv/max_pool), pooling indices,
  // transposed gemm operands. Sized from the graph so a run allocates nothing.
  // A run writes through them, so they are mutable on a const Impl.
  mutable std::vector<std::byte> scratch_pad;
  mutable std::vector<std::int64_t> scratch_index;
  mutable std::vector<std::byte> scratch_gemm;
  // ReduceMean axes, per graph node (resolved at compile).
  std::vector<std::vector<std::int64_t>> reduce_axes;

  bool run(const std::vector<Bytes>& inputs, std::vector<Bytes>& outputs,
           ExecError* error) const {
    for (const BoundSlot& b : bound) {
      if (!b.bound) {
        *error = {ExecErrorKind::Binding,
                  "parameter '" + b.name +
                      "' is declared :bound but no bytes were bound"};
        return false;
      }
    }
    if (inputs.size() != input_ids.size()) {
      *error = {ExecErrorKind::Binding,
                "expected " + std::to_string(input_ids.size()) +
                    " input buffer(s), got " + std::to_string(inputs.size())};
      return false;
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const TensorDesc& t = graph.tensors[input_ids[i].value];
      if (inputs[i].size() != t.size_bytes) {
        *error = {ExecErrorKind::Binding,
                  "input " + std::to_string(i) + " (" + t.name + ") is " +
                      std::to_string(inputs[i].size()) + " bytes, expected " +
                      std::to_string(t.size_bytes)};
        return false;
      }
    }
    for (std::size_t i = 0; i < inputs.size(); ++i)
      std::memcpy(buffers[input_ids[i].value], inputs[i].data(),
                  inputs[i].size());

    NodeContext ctx{graph, buffers, nullptr, 0, nullptr, 0, nullptr, 0,
                    nullptr};
    if (!scratch_pad.empty()) {
      ctx.pad_scratch = scratch_pad.data();
      ctx.pad_scratch_bytes = scratch_pad.size();
    }
    if (!scratch_index.empty()) {
      ctx.index_scratch = scratch_index.data();
      ctx.index_scratch_entries =
          static_cast<std::uint64_t>(scratch_index.size());
    }
    if (!scratch_gemm.empty()) {
      ctx.gemm_scratch = scratch_gemm.data();
      ctx.gemm_scratch_bytes = scratch_gemm.size();
    }
    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
      const GraphNodeDesc& node = graph.nodes[i];
      if (node.op == OpKind::ReduceMean) ctx.reduce_axes = &reduce_axes[i];
      std::string why;
      if (!dispatch_node(ctx, node, &why)) {
        *error = {ExecErrorKind::Runtime, why};
        return false;
      }
    }
    outputs.resize(output_ids.size());
    for (std::size_t i = 0; i < output_ids.size(); ++i) {
      const TensorDesc& t = graph.tensors[output_ids[i].value];
      outputs[i].resize(t.size_bytes);
      std::memcpy(outputs[i].data(), buffers[output_ids[i].value],
                  t.size_bytes);
    }
    has_run = true;
    return true;
  }
};

// --- compile ----------------------------------------------------------------

std::expected<std::unique_ptr<Executable>, ExecError> Executable::compile(
    const Document& doc, const std::unordered_map<std::string, Bytes>& weights) {
  // Lower and pass first: a graph the IR rejects must be rejected for that
  // reason, not for a kernel's. The lowering reports its reason as an MLIR
  // diagnostic; capture it into the returned error (the caller has no other
  // channel for it — the frontends are MLIR-free).
  mlir::MLIRContext context;
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler capture(&context, [&diagnostic](
                                                    mlir::Diagnostic& d) {
    if (d.getSeverity() != mlir::DiagnosticSeverity::Error) return;
    if (!diagnostic.empty()) diagnostic += "; ";
    llvm::raw_string_ostream os(diagnostic);
    d.print(os);
    os.flush();
    while (!diagnostic.empty() &&
           (diagnostic.back() == '\n' || diagnostic.back() == ' '))
      diagnostic.pop_back();
  });
  auto compile_error = [&diagnostic](const char* what) {
    return std::unexpected(ExecError{
        ExecErrorKind::Compile,
        diagnostic.empty() ? std::string(what)
                           : std::string(what) + ": " + diagnostic});
  };

  auto module = compiler::bladeToBoom(doc, &context);
  if (!module) return compile_error("Blade -> Boom lowering failed");
  // The planner's front half: demand-driven consumer resolution (no declared
  // consumer, so the whole graph is observed exact), stage facts, then the
  // training phase passes, then finish any declared consumer.
  if (!compiler::resolveConsumer(*module))
    return compile_error("Boom IR consumer resolution failed");
  (void)compiler::recordStages(*module);
  if (!compiler::runBoomPasses(*module, planner::IrPassPhase::Training))
    return compile_error("Boom IR passes failed");
  if (!compiler::finishConsumer(*module))
    return compile_error("Boom IR consumer finish failed");
  auto lowered = compiler::boomToGraph(*module);
  if (!lowered) return compile_error("Boom IR -> graph lowering failed");

  std::unique_ptr<Executable> out(new Executable());
  Impl& s = *out->impl_;
  s.graph = std::move(*lowered);
  const planner::Graph& g = s.graph;

  std::map<std::string, const Parameter*> params;
  for (const Parameter& p : doc.graph.parameters) params[p.name] = &p;

  // --- buffer slots ---------------------------------------------------------
  //
  // BufferReusePass marks each single-result node's result with the class it
  // belongs to (`buf`) and whether it may overwrite operand 0 (`inplace`).
  // Class members are never live at the same time, so they share one
  // allocation. The in-place mark is deliberately not honoured: the executor
  // always writes results into their own class (or their own slot), which is
  // the correct fallback the pass documents.
  std::vector<std::int64_t> slot_of(g.tensors.size(), -1);
  std::vector<std::uint64_t> slot_sizes;
  std::vector<std::int64_t> slot_class;  // -1 for a standalone slot
  auto new_slot = [&](std::uint64_t bytes, std::int64_t cls) {
    slot_sizes.push_back(bytes);
    slot_class.push_back(cls);
    return static_cast<std::int64_t>(slot_sizes.size()) - 1;
  };
  std::map<std::int64_t, std::int64_t> class_slot;
  // Static arena offset per buffer class, from BoomArena via `buf_offset`.
  // A class whose members disagree (or that has no offset attr) is left as its
  // own slot allocation; otherwise the slot lives inside the shared arena.
  struct ClassOffsetState {
    bool seen = false;
    bool conflict = false;
    std::uint64_t offset = 0;
  };
  std::map<std::int64_t, ClassOffsetState> class_offset;

  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    const GraphNodeDesc& n = g.nodes[i];
    if (n.outputs.size() != 1) continue;  // a multi-result node: own buffers
    const TensorId rid = n.outputs[0];
    const std::uint64_t bytes = g.tensors[rid.value].size_bytes;
    if (bytes == 0) {
      return std::unexpected(
          ExecError{ExecErrorKind::Compile,
                    "tensor '" + g.tensors[rid.value].name +
                        "' has no storage"});
    }
    int64_t slot = -1;
    const int64_t cls = int_attr(n, "buf", -1);
    if (cls >= 0) {
      auto it = class_slot.find(cls);
      if (it == class_slot.end())
        it = class_slot.emplace(cls, new_slot(bytes, cls)).first;
      slot = it->second;
      const int64_t off = int_attr(n, "buf_offset", -1);
      ClassOffsetState& state = class_offset[cls];
      if (off < 0) {
        state.conflict = true;
      } else if (!state.seen) {
        state.seen = true;
        state.offset = static_cast<std::uint64_t>(off);
      } else if (state.offset != static_cast<std::uint64_t>(off)) {
        state.conflict = true;
      }
    }
    if (slot < 0) slot = new_slot(bytes, -1);
    slot_of[rid.value] = slot;
    slot_sizes[slot] = std::max(slot_sizes[slot], bytes);
  }
  for (std::size_t t = 0; t < g.tensors.size(); ++t) {
    if (slot_of[t] >= 0) continue;
    if (g.tensors[t].size_bytes == 0) {
      return std::unexpected(
          ExecError{ExecErrorKind::Compile,
                    "tensor '" + g.tensors[t].name + "' has no storage"});
    }
    slot_of[t] = new_slot(g.tensors[t].size_bytes, -1);
  }

  // Coalesce class slots into one static-offset arena. The packer never places
  // two overlapping-lifetime classes at colliding ranges, so the shared bytes
  // are safe to alias the same way the executor already aliases a class's own
  // members.
  std::vector<std::uint64_t> slot_arena_offset(slot_sizes.size(), 0);
  std::vector<bool> slot_in_arena(slot_sizes.size(), false);
  std::uint64_t arena_bytes = 0;
  for (std::size_t i = 0; i < slot_sizes.size(); ++i) {
    if (slot_class[i] < 0) continue;
    auto it = class_offset.find(slot_class[i]);
    if (it == class_offset.end() || !it->second.seen || it->second.conflict)
      continue;
    if (it->second.offset > UINT64_MAX - slot_sizes[i]) {
      return std::unexpected(
          ExecError{ExecErrorKind::Compile, "activation arena extent overflow"});
    }
    slot_in_arena[i] = true;
    slot_arena_offset[i] = it->second.offset;
    arena_bytes = std::max(arena_bytes, it->second.offset + slot_sizes[i]);
  }
  s.arena.resize(static_cast<std::size_t>(arena_bytes));
  s.slot_bytes.resize(slot_sizes.size());
  for (std::size_t i = 0; i < slot_sizes.size(); ++i)
    if (!slot_in_arena[i])
      s.slot_bytes[i].resize(static_cast<std::size_t>(slot_sizes[i]));
  s.slot_of = slot_of;
  s.buffers.assign(g.tensors.size(), nullptr);
  for (std::size_t t = 0; t < g.tensors.size(); ++t) {
    const std::size_t six = static_cast<std::size_t>(slot_of[t]);
    s.buffers[t] = slot_in_arena[six]
                       ? s.arena.data() + slot_arena_offset[six]
                       : s.slot_bytes[six].data();
  }

  // Constants are materialized into their buffers once.
  for (const TensorDesc& t : g.tensors) {
    if (!t.is_constant) continue;
    auto it = params.find(t.name);
    if (it == params.end()) {
      return std::unexpected(
          ExecError{ExecErrorKind::Compile,
                    "constant tensor '" + t.name +
                        "' has no parameter in the document"});
    }
    if (const auto* bound = std::get_if<BoundData>(&it->second->data)) {
      // Deferred binding: no bytes are loaded here. The slot is already
      // allocated and zero-initialized; bind_parameter fills it before the
      // first run.
      for (const Impl::BoundSlot& b : s.bound) {
        if (b.name == bound->name) {
          return std::unexpected(
              ExecError{ExecErrorKind::Compile,
                        "binding name '" + bound->name +
                            "' is used by more than one :bound parameter"});
        }
      }
      s.bound.push_back(Impl::BoundSlot{bound->name, s.buffers[t.id.value],
                                        t.size_bytes, false});
    } else {
      std::vector<std::byte> bytes;
      std::string error;
      if (!parameter_bytes(*it->second, weights, &bytes, &error)) {
        return std::unexpected(
            ExecError{ExecErrorKind::Weight, std::move(error)});
      }
      if (bytes.size() != t.size_bytes) {
        return std::unexpected(
            ExecError{ExecErrorKind::Weight,
                      "constant tensor '" + t.name + "' is " +
                          std::to_string(t.size_bytes) + " bytes but its "
                          "parameter holds " + std::to_string(bytes.size())});
      }
      std::memcpy(s.buffers[t.id.value], bytes.data(), bytes.size());
    }
    // The constant now lives in its own slot (assigned above), which no node
    // writes; the pointer is stable for the executable's lifetime.
    s.parameters.push_back(ParameterInfo{
        t.name, TensorType{t.dtype, Shape{t.shape}}, t.size_bytes,
        s.buffers[t.id.value]});
  }

  // Compile-time scratch.
  std::uint64_t pad_bytes = 0, index_entries = 0, gemm_bytes = 0;
  for (const GraphNodeDesc& n : g.nodes) {
    if (n.op == OpKind::Conv || n.op == OpKind::MaxPool) {
      const auto& x = g.tensors[n.inputs[0].value].shape;
      const auto pads = ints_attr_or(n, "pads", {0, 0, 0, 0});
      const std::uint64_t b =
          static_cast<std::uint64_t>(x[0] * x[1] *
                                     (x[2] + pads[0] + pads[2]) *
                                     (x[3] + pads[1] + pads[3])) *
          sizeof(float);
      pad_bytes = std::max(pad_bytes, b);
    }
    if (n.op == OpKind::MaxPool) {
      const auto& o = g.tensors[n.outputs[0].value].shape;
      index_entries = std::max(
          index_entries,
          static_cast<std::uint64_t>(o[0] * o[1] * o[2] * o[3]));
    }
    if (n.op == OpKind::Gemm) {
      const std::uint64_t ab = numel_of(g.tensors[n.inputs[0].value].shape) *
                               sizeof(float);
      const std::uint64_t bb = numel_of(g.tensors[n.inputs[1].value].shape) *
                               sizeof(float);
      gemm_bytes = std::max(gemm_bytes, ab + bb);
    }
  }
  s.scratch_pad.resize(static_cast<std::size_t>(pad_bytes));
  s.scratch_index.resize(static_cast<std::size_t>(index_entries));
  s.scratch_gemm.resize(static_cast<std::size_t>(gemm_bytes));

  auto type_of = [&](TensorId id) {
    const TensorDesc& t = g.tensors[id.value];
    return TensorType{t.dtype, Shape{t.shape}};
  };
  s.input_ids = g.inputs;
  s.output_ids = g.outputs;
  for (TensorId id : g.inputs) s.input_types.push_back(type_of(id));
  for (TensorId id : g.outputs) s.output_types.push_back(type_of(id));

  // Every node must be one this executor runs, with the shapes and dtypes its
  // kernels read; checked once here so a run never fails for a graph property.
  s.reduce_axes.resize(g.nodes.size());
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    const GraphNodeDesc& n = g.nodes[i];
    std::string error;
    if (!validate_node(g, n, &error)) {
      return std::unexpected(
          ExecError{ExecErrorKind::Compile, std::move(error)});
    }
    if (n.op == OpKind::ReduceMean) {
      std::string why;
      if (!reduce_mean_axes(g, n, s.buffers, &s.reduce_axes[i], &why)) {
        return std::unexpected(
            ExecError{ExecErrorKind::Compile,
                      node_text(n) + ": " + why});
      }
    }
  }

  return std::expected<std::unique_ptr<Executable>, ExecError>(std::move(out));
}

// --- the facade -------------------------------------------------------------

Executable::Executable() : impl_(std::make_unique<Impl>()) {}
Executable::~Executable() = default;
Executable::Executable(Executable&&) noexcept = default;
Executable& Executable::operator=(Executable&&) noexcept = default;

const TensorType& Executable::input_type() const {
  static const TensorType empty{};
  return impl_->input_types.empty() ? empty : impl_->input_types.front();
}

const TensorType& Executable::output_type() const {
  static const TensorType empty{};
  return impl_->output_types.empty() ? empty : impl_->output_types.front();
}

const std::vector<TensorType>& Executable::input_types() const {
  return impl_->input_types;
}

const std::vector<TensorType>& Executable::output_types() const {
  return impl_->output_types;
}

std::size_t Executable::parameter_count() const {
  return impl_->parameters.size();
}

const Executable::ParameterInfo* Executable::parameter(
    std::size_t index) const {
  return index < impl_->parameters.size() ? &impl_->parameters[index]
                                          : nullptr;
}

std::expected<void, ExecError> Executable::bind_parameter(
    const std::string& name, const std::byte* data, std::size_t len) {
  if (impl_->has_run) {
    return std::unexpected(
        ExecError{ExecErrorKind::Binding,
                  "parameter '" + name +
                      "' cannot be bound after the first successful run"});
  }
  for (Impl::BoundSlot& b : impl_->bound) {
    if (b.name != name) continue;
    if (data == nullptr || len != b.size_bytes) {
      return std::unexpected(
          ExecError{ExecErrorKind::Binding,
                    "parameter '" + name + "' takes " +
                        std::to_string(b.size_bytes) + " bytes, got " +
                        std::to_string(len)});
    }
    std::memcpy(b.target, data, len);
    b.bound = true;
    return {};
  }
  return std::unexpected(
      ExecError{ExecErrorKind::Binding,
                "no parameter is declared (:bound \"" + name + "\")"});
}

bool Executable::bindings_complete() const {
  for (const Impl::BoundSlot& b : impl_->bound) {
    if (!b.bound) return false;
  }
  return true;
}

std::expected<void, ExecError> Executable::run(
    const std::vector<Bytes>& inputs, std::vector<Bytes>& outputs) const {
  ExecError error{};
  if (!impl_->run(inputs, outputs, &error))
    return std::unexpected(std::move(error));
  return {};
}

std::expected<void, ExecError> Executable::run(const Bytes& input,
                                               Bytes& output) const {
  std::vector<Bytes> inputs{input};
  std::vector<Bytes> outputs;
  auto result = run(inputs, outputs);
  if (!result) return result;
  if (outputs.size() != 1)
    return std::unexpected(
        ExecError{ExecErrorKind::Runtime,
                  "the graph has " + std::to_string(outputs.size()) +
                      " outputs; the single-output form needs exactly one"});
  output = std::move(outputs.front());
  return {};
}

// --- external weights -------------------------------------------------------

std::expected<std::unordered_map<std::string, Bytes>, ExecError>
load_external_weights(const Document& doc, const std::string& base_dir) {
  std::unordered_map<std::string, Bytes> out;
  for (const Parameter& p : doc.graph.parameters) {
    const auto* external = std::get_if<ExternalData>(&p.data);
    if (external == nullptr) continue;

    std::string path = external->file;
    if (!path.empty() && path.front() != '/')
      path = base_dir.empty() ? path : base_dir + "/" + path;

    const std::int64_t expected =
        numel(p.type) * static_cast<std::int64_t>(dtype_size(p.type.dtype));
    if (external->length < 0 || external->length != expected) {
      return std::unexpected(
          ExecError{ExecErrorKind::Weight,
                    "parameter '" + p.name + "' declares " +
                        std::to_string(external->length) + " bytes but its "
                        "type needs " + std::to_string(expected)});
    }

    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
      return std::unexpected(
          ExecError{ExecErrorKind::Weight,
                    "cannot open weight sidecar '" + path + "' for parameter '" +
                        p.name + "'"});
    }
    Bytes bytes(static_cast<std::size_t>(expected));
    bool ok = true;
    if (std::fseek(f, static_cast<long>(external->offset), SEEK_SET) != 0)
      ok = false;
    if (ok && expected > 0 &&
        std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size())
      ok = false;
    std::fclose(f);
    if (!ok) {
      return std::unexpected(
          ExecError{ExecErrorKind::Weight,
                    "cannot read " + std::to_string(expected) + " bytes at " +
                        std::to_string(external->offset) + " from '" + path +
                        "'"});
    }
    out.emplace(p.name, std::move(bytes));
  }
  return out;
}

} // namespace sonicboom::sx
