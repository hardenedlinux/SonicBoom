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

#include <sonicboom/gguf/writer.h>

#include <cstring>
#include <fstream>
#include <limits>
#include <string>

namespace sonicboom::gguf {
namespace {

using Bytes = std::vector<std::byte>;

void put_u8(Bytes& b, uint8_t v) {
  b.push_back(static_cast<std::byte>(v));
}

void put_u16(Bytes& b, uint16_t v) {
  put_u8(b, uint8_t(v & 0xff));
  put_u8(b, uint8_t(v >> 8));
}

void put_u32(Bytes& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) put_u8(b, uint8_t((v >> (8 * i)) & 0xff));
}

void put_u64(Bytes& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) put_u8(b, uint8_t((v >> (8 * i)) & 0xff));
}

void put_f32(Bytes& b, float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  put_u32(b, bits);
}

void put_f64(Bytes& b, double v) {
  uint64_t bits;
  std::memcpy(&bits, &v, 8);
  put_u64(b, bits);
}

void put_string(Bytes& b, const std::string& s) {
  put_u64(b, s.size());
  for (char c : s) put_u8(b, uint8_t(c));
}

std::expected<void, Error> put_value(Bytes& b, const Value& v);

std::expected<void, Error> put_scalar(Bytes& b, ValueType t, const Value& v) {
  switch (t) {
    case ValueType::UInt8:
      put_u8(b, uint8_t(v.u));
      return {};
    case ValueType::Int8:
      put_u8(b, uint8_t(v.i));
      return {};
    case ValueType::UInt16:
      put_u16(b, uint16_t(v.u));
      return {};
    case ValueType::Int16:
      put_u16(b, uint16_t(v.i));
      return {};
    case ValueType::UInt32:
      put_u32(b, uint32_t(v.u));
      return {};
    case ValueType::Int32:
      put_u32(b, uint32_t(v.i));
      return {};
    case ValueType::Float32:
      put_f32(b, float(v.f));
      return {};
    case ValueType::Bool:
      put_u8(b, v.b ? 1 : 0);
      return {};
    case ValueType::String:
      put_string(b, v.s);
      return {};
    case ValueType::UInt64:
      put_u64(b, v.u);
      return {};
    case ValueType::Int64:
      put_u64(b, uint64_t(v.i));
      return {};
    case ValueType::Float64:
      put_f64(b, v.f);
      return {};
    case ValueType::Array:
      break;
  }
  return std::unexpected(
      Error{ErrorCategory::Format, "cannot serialize a scalar as an array", std::nullopt});
}

std::expected<void, Error> put_value(Bytes& b, const Value& v) {
  put_u32(b, uint32_t(v.type));
  if (v.type != ValueType::Array) return put_scalar(b, v.type, v);
  put_u32(b, uint32_t(v.elem_type));
  put_u64(b, v.elems.size());
  for (const Value& e : v.elems) {
    auto r = put_scalar(b, v.elem_type, e);
    if (!r) return r;
  }
  return {};
}

uint64_t align_up(uint64_t x, uint64_t a) {
  const uint64_t r = x % a;
  return r == 0 ? x : x + (a - r);
}

} // namespace

std::expected<void, Error> write_file(
    const std::filesystem::path& path, uint32_t version, uint64_t alignment,
    const std::vector<std::pair<std::string, Value>>& metadata,
    const std::vector<TensorSpec>& tensors,
    const TensorProducer& produce) {
  if (version != 3)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "GGUF writer supports version 3 only",
                                 std::nullopt});
  if (alignment == 0 || (alignment & (alignment - 1)) != 0)
    return std::unexpected(Error{ErrorCategory::Format,
                                 "tensor alignment must be a power of two",
                                 std::nullopt});

  // --- offsets --------------------------------------------------------------
  std::vector<uint64_t> offsets(tensors.size());
  uint64_t data_size = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    if (t.name.empty() || t.dims.empty())
      return std::unexpected(Error{ErrorCategory::Format,
                                   "tensor with an empty name or rank",
                                   std::nullopt});
    if (t.byte_size == 0)
      return std::unexpected(Error{ErrorCategory::Format,
                                   "tensor '" + t.name + "' has zero size",
                                   std::nullopt});
    const uint64_t off = align_up(data_size, alignment);
    offsets[i] = off;
    if (off > std::numeric_limits<uint64_t>::max() - t.byte_size)
      return std::unexpected(Error{ErrorCategory::Format, "data section overflow",
                                   std::nullopt});
    data_size = off + t.byte_size;
  }

  // --- header ---------------------------------------------------------------
  Bytes header;
  put_u32(header, 0x46554747u);  // "GGUF"
  put_u32(header, version);
  put_u64(header, tensors.size());
  put_u64(header, metadata.size());
  for (const auto& [key, value] : metadata) {
    put_string(header, key);
    auto r = put_value(header, value);
    if (!r) return r;
  }
  for (size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    put_string(header, t.name);
    put_u32(header, uint32_t(t.dims.size()));
    for (uint64_t d : t.dims) put_u64(header, d);
    put_u32(header, t.type);
    put_u64(header, offsets[i]);
  }
  const uint64_t data_start = align_up(header.size(), alignment);

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out)
    return std::unexpected(Error{ErrorCategory::Io,
                                 "cannot open file for writing: " + path.string(),
                                 std::nullopt});

  auto write_bytes = [&](const std::byte* p, uint64_t n) -> bool {
    out.write(reinterpret_cast<const char*>(p), std::streamsize(n));
    return bool(out);
  };
  auto write_zeros = [&](uint64_t n) -> bool {
    static const std::byte kZero[4096]{};
    while (n > 0) {
      const uint64_t chunk = n < sizeof(kZero) ? n : sizeof(kZero);
      if (!write_bytes(kZero, chunk)) return false;
      n -= chunk;
    }
    return true;
  };

  if (!write_bytes(header.data(), header.size()) ||
      !write_zeros(data_start - header.size()))
    return std::unexpected(Error{ErrorCategory::Io,
                                 "write error: " + path.string(), std::nullopt});

  uint64_t written = data_start;
  for (size_t i = 0; i < tensors.size(); ++i) {
    auto produced = produce(i);
    if (!produced)
      return std::unexpected(Error{ErrorCategory::Format,
                                   "tensor '" + tensors[i].name +
                                       "': " + produced.error(),
                                   std::nullopt});
    if (produced->size() != tensors[i].byte_size)
      return std::unexpected(Error{
          ErrorCategory::Format,
          "tensor '" + tensors[i].name + "': producer returned " +
              std::to_string(produced->size()) + " bytes, expected " +
              std::to_string(tensors[i].byte_size),
          std::nullopt});
    if (!write_bytes(produced->data(), produced->size()))
      return std::unexpected(Error{ErrorCategory::Io,
                                   "write error: " + path.string(), std::nullopt});
    written = offsets[i] + tensors[i].byte_size;
    const uint64_t padded = align_up(written, alignment);
    if (padded > written && !write_zeros(padded - written))
      return std::unexpected(Error{ErrorCategory::Io,
                                   "write error: " + path.string(), std::nullopt});
  }
  out.flush();
  if (!out)
    return std::unexpected(Error{ErrorCategory::Io,
                                 "write error: " + path.string(), std::nullopt});
  return {};
}

} // namespace sonicboom::gguf
