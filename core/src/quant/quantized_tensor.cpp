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

#include <sonicboom/quant/quantized_tensor.h>

#include <limits>

namespace sonicboom::quant {

// Supported block-quantized formats. Geometry mirrors the ggml type table: the
// K-quants use a 256-element super-block (110/144/176/210 bytes per block), the
// legacy Q5_0/Q8_0 formats a 32-element block (2 + 4 + 16 and 2 + 32 bytes).
static constexpr QuantTypeInfo kTypeInfo[] = {
    {"q3_K", 11, 256, 110, QuantType::Q3_K},
    {"q4_K", 12, 256, 144, QuantType::Q4_K},
    {"q5_K", 13, 256, 176, QuantType::Q5_K},
    {"q6_K", 14, 256, 210, QuantType::Q6_K},
    {"q5_0", 6, 32, 22, QuantType::Q5_0},
    {"q8_0", 8, 32, 34, QuantType::Q8_0},
    {"q4_0", 2, 32, 18, QuantType::Q4_0},
    // The IQ formats use 256-element super-blocks: iq3_xxs = 98 bytes,
    // iq3_s = 110 bytes, iq2_s = 82 bytes (d + qs[64] + qh[8] + scales[8]).
    {"iq3_xxs", 18, 256, 98, QuantType::IQ3_XXS},
    {"iq3_s", 21, 256, 110, QuantType::IQ3_S},
    {"iq2_s", 22, 256, 82, QuantType::IQ2_S},
    // iq4_nl is a 32-element block: fp16 d + 16 packed nibble bytes (18 B).
    {"iq4_nl", 20, 32, 18, QuantType::IQ4_NL},
};

const QuantTypeInfo* quant_type_info(QuantType type) {
  for (const auto& e : kTypeInfo)
    if (e.type == type) return &e;
  return nullptr;
}

std::optional<QuantType> quant_type_from_ggml(uint32_t ggml_type_id) {
  for (const auto& e : kTypeInfo)
    if (e.ggml_type_id == ggml_type_id) return e.type;
  return std::nullopt;
}

QuantizedTensor::QuantizedTensor(QuantType type, std::vector<uint64_t> dims,
                                 std::span<const std::byte> data,
                                 const void* extent, uint64_t extent_bytes)
    : type_(type), dims_(std::move(dims)), data_(data) {
  extent_base_ = extent && extent_bytes > 0 ? extent : data_.data();
  extent_size_ = extent && extent_bytes > 0 ? extent_bytes : data_.size();
  numel_ = 1;
  for (uint64_t d : dims_) {
    if (d != 0 && numel_ > std::numeric_limits<uint64_t>::max() / d) {
      // Overflow: saturate so valid() fails (byte count can never match).
      numel_ = std::numeric_limits<uint64_t>::max();
      return;
    }
    numel_ *= d;
  }
}

uint32_t QuantizedTensor::block_size() const noexcept {
  const QuantTypeInfo* info = quant_type_info(type_);
  return info ? info->block_size : 0;
}

uint32_t QuantizedTensor::bytes_per_block() const noexcept {
  const QuantTypeInfo* info = quant_type_info(type_);
  return info ? info->bytes_per_block : 0;
}

uint64_t QuantizedTensor::num_blocks() const noexcept {
  const uint32_t bs = block_size();
  if (bs == 0) return 0;
  return numel_ / bs + (numel_ % bs != 0 ? 1 : 0);
}

bool QuantizedTensor::valid() const noexcept {
  const QuantTypeInfo* info = quant_type_info(type_);
  if (!info) return false;
  if (numel_ == std::numeric_limits<uint64_t>::max()) return false;  // overflow
  // The packed block layout requires the contiguous (fastest-moving) dim to be
  // a whole number of blocks; ggml asserts the same when quantizing. This also
  // guarantees numel() is a multiple of block_size(), so the dequantizers emit
  // exactly numel() floats and the flat block count equals the per-row count.
  if (dims_.empty()) return false;
  if (dims_[0] % info->block_size != 0) return false;
  const uint64_t expected = num_blocks() * uint64_t(info->bytes_per_block);
  return data_.size() == expected;
}

std::optional<QuantizedTensor> quantized_tensor_from_gguf(
    uint32_t ggml_type_id, std::vector<uint64_t> dims,
    std::span<const std::byte> data) {
  const auto type = quant_type_from_ggml(ggml_type_id);
  if (!type) return std::nullopt;
  return QuantizedTensor(*type, std::move(dims), data);
}

} // namespace sonicboom::quant
