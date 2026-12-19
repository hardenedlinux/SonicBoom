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

// Reader for the PyTorch .pth checkpoints shipped with Wan2.2-TI2V-5B (the
// VAE and the UMT5-XXL text encoder). The files are torch zip archives:
// stored (uncompressed) entries `PREFIX/data/<key>` plus a protocol-2
// `data.pkl` that maps tensor names to (storage key, storage offset, shape,
// stride). The archive is mmap'd; tensor views point straight into the
// mapping, so no tensor bytes are copied.
//
// Only what those two checkpoints use is supported: stored entries, ZIP64,
// Float32/BFloat16 storage, and the protocol-2 opcode set emit by
// torch.save. Anything else is rejected with an error that names the
// unsupported construct.
//
// Layer 2: plain C++ types only.

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sonicboom::wan {

enum class PthDType { Float32, BFloat16, Unknown };

struct PthTensor {
  std::string name;
  std::vector<int64_t> shape;
  PthDType dtype = PthDType::Unknown;
  uint64_t data_offset = 0;  // byte offset from the start of the file
  uint64_t byte_size = 0;
  int64_t numel = 0;
};

class PthArchive {
 public:
  // Open and mmap `path`, parse its zip directory and data.pkl.
  static std::expected<std::unique_ptr<PthArchive>, std::string> open(
      const std::filesystem::path& path);

  PthArchive(const PthArchive&) = delete;
  PthArchive& operator=(const PthArchive&) = delete;
  ~PthArchive();

  // nullptr when absent.
  const PthTensor* find(std::string_view name) const noexcept;

  const std::vector<PthTensor>& tensors() const noexcept { return tensors_; }

  // Raw bytes of `t` (mapped file memory; never owned).
  const void* bytes(const PthTensor& t) const noexcept {
    return base_ + t.data_offset;
  }

  uint64_t file_size() const noexcept { return size_; }

  // Drop resident pages of the mapping (MADV_DONTNEED); bytes remain valid
  // and re-fault from the file on next access.
  void release_pages() const noexcept;

 private:
  PthArchive() = default;

  const uint8_t* base_ = nullptr;
  uint64_t size_ = 0;
  std::string path_;
  std::vector<PthTensor> tensors_;
  std::unordered_map<std::string, size_t> index_;
};

}  // namespace sonicboom::wan
