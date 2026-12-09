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

// GGUF v3 file writer.
//
// The inverse of reader.h for the subset the quantizer needs: header, typed
// key/value metadata, tensor directory and 32-byte-aligned tensor data. It
// mirrors the on-disk format only; it performs no quantization itself.
//
// Tensor bytes are produced one tensor at a time by a callback, so a model
// larger than memory can be written without holding every serialized tensor:
// the offsets are known from the declared byte sizes before any data is
// produced. The writer writes the tensors in the order given and fails when a
// producer returns the wrong number of bytes.

#include <sonicboom/gguf/reader.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::gguf {

struct TensorSpec {
  std::string name;
  std::vector<uint64_t> dims;  // GGUF order (fastest-moving first)
  uint32_t type = 0;           // ggml type id
  uint64_t byte_size = 0;      // exact serialized size of the tensor data
};

// Serialized bytes for tensor `index`, or an error message.
using TensorProducer =
    std::function<std::expected<std::vector<std::byte>, std::string>(size_t index)>;

// Write a complete GGUF file. `metadata` is written verbatim in the given
// order; each tensor's offset is the next `alignment`-aligned position after
// the previous tensor. `version` must be 3.
std::expected<void, Error> write_file(
    const std::filesystem::path& path, uint32_t version, uint64_t alignment,
    const std::vector<std::pair<std::string, Value>>& metadata,
    const std::vector<TensorSpec>& tensors,
    const TensorProducer& produce);

} // namespace sonicboom::gguf
