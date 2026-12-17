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

#include <sonicboom/gguf/reader.h>

#include <bit>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sonicboom::gguf {

// ---------------------------------------------------------------------------
// ggml type table
// ---------------------------------------------------------------------------

std::optional<GgmlTypeInfo> ggml_type_info(uint32_t id) {
  // Format reference only (ggml/docs/gguf.md + ggml type traits): name and the
  // (block size, bytes per block) pair used to compute a tensor's byte size.
  // This mirrors the on-disk layout, never the dequantization kernels.
  struct Entry {
    const char* name;
    uint64_t bytes_per_block;
    uint32_t id;
    uint32_t block_size;
  };
  static constexpr Entry kTable[] = {
      {"f32", 4, 0, 1},          {"f16", 2, 1, 1},
      {"q4_0", 18, 2, 32},       {"q4_1", 20, 3, 32},
      {"q4_2", 16, 4, 32},       {"q4_3", 18, 5, 32},
      {"q5_0", 22, 6, 32},       {"q5_1", 24, 7, 32},
      {"q8_0", 34, 8, 32},       {"q8_1", 36, 9, 32},
      {"q2_K", 84, 10, 256},     {"q3_K", 110, 11, 256},
      {"q4_K", 144, 12, 256},    {"q5_K", 176, 13, 256},
      {"q6_K", 210, 14, 256},    {"q8_K", 292, 15, 256},
      {"iq2_xxs", 66, 16, 256},  {"iq2_xs", 74, 17, 256},
      {"iq3_xxs", 98, 18, 256},  {"iq1_s", 66, 19, 256},
      {"iq4_nl", 18, 20, 32},    {"iq3_s", 110, 21, 256},
      {"iq2_s", 82, 22, 256},    {"iq4_xs", 136, 23, 256},
      {"i8", 1, 24, 1},          {"i16", 2, 25, 1},
      {"i32", 4, 26, 1},         {"i64", 8, 27, 1},
      {"f64", 8, 28, 1},         {"iq1_m", 66, 29, 256},
      {"bf16", 2, 30, 1},
  };
  for (const auto& e : kTable)
    if (e.id == id)
      return GgmlTypeInfo{id, e.name, e.block_size, e.bytes_per_block};
  return std::nullopt;
}

std::string_view ggml_type_name(uint32_t id) {
  auto info = ggml_type_info(id);
  return info ? info->name : std::string_view("unknown");
}

std::optional<uint64_t> ggml_type_size(uint32_t id, uint64_t n_elements) {
  auto info = ggml_type_info(id);
  if (!info || info->block_size == 0)
    return std::nullopt;
  uint64_t blocks = n_elements / info->block_size +
                    (n_elements % info->block_size != 0 ? 1 : 0);
  if (info->bytes_per_block != 0 &&
      blocks > std::numeric_limits<uint64_t>::max() / info->bytes_per_block)
    return std::nullopt;  // byte size overflows uint64
  return blocks * info->bytes_per_block;
}

// ---------------------------------------------------------------------------
// Bounds-checked little-endian cursor
// ---------------------------------------------------------------------------

namespace {

struct Cursor {
  const std::byte* base;
  size_t size;
  size_t pos = 0;

  Error err(ErrorCategory c, std::string msg) const {
    return Error{c, std::move(msg), uint64_t(pos)};
  }

  std::expected<uint8_t, Error> u8() {
    if (pos + 1 > size) return std::unexpected(err(ErrorCategory::Truncated, "u8 past end"));
    uint8_t v;
    std::memcpy(&v, base + pos, 1);
    pos += 1;
    return v;
  }

  std::expected<uint16_t, Error> u16() {
    if (pos + 2 > size) return std::unexpected(err(ErrorCategory::Truncated, "u16 past end"));
    uint16_t v;
    std::memcpy(&v, base + pos, 2);
    pos += 2;
    return v;
  }

  std::expected<uint32_t, Error> u32() {
    if (pos + 4 > size) return std::unexpected(err(ErrorCategory::Truncated, "u32 past end"));
    uint32_t v;
    std::memcpy(&v, base + pos, 4);
    pos += 4;
    return v;
  }

  std::expected<uint64_t, Error> u64() {
    if (pos + 8 > size) return std::unexpected(err(ErrorCategory::Truncated, "u64 past end"));
    uint64_t v;
    std::memcpy(&v, base + pos, 8);
    pos += 8;
    return v;
  }

  std::expected<std::string, Error> str() {
    auto len = u64();
    if (!len) return std::unexpected(len.error());
    if (*len > size - pos) return std::unexpected(err(ErrorCategory::Truncated, "string past end"));
    std::string s(reinterpret_cast<const char*>(base + pos), size_t(*len));
    pos += size_t(*len);
    return s;
  }
};

// Read one metadata value (recursive for arrays).
std::expected<Value, Error> read_value(Cursor& c, uint32_t vtype) {
  Value v;
  v.type = static_cast<ValueType>(vtype);
  switch (vtype) {
    case 0: {  // uint8
      auto x = c.u8();
      if (!x) return std::unexpected(x.error());
      v.u = *x;
      break;
    }
    case 1: {  // int8
      auto x = c.u8();
      if (!x) return std::unexpected(x.error());
      // The on-disk byte is a two's-complement int8.
      v.i = static_cast<int8_t>(*x);  // NOLINT(bugprone-signed-char-misuse)
      break;
    }
    case 2: {  // uint16
      auto x = c.u16();
      if (!x) return std::unexpected(x.error());
      v.u = *x;
      break;
    }
    case 3: {  // int16
      auto x = c.u16();
      if (!x) return std::unexpected(x.error());
      v.i = static_cast<int16_t>(*x);
      break;
    }
    case 4: {  // uint32
      auto x = c.u32();
      if (!x) return std::unexpected(x.error());
      v.u = *x;
      break;
    }
    case 5: {  // int32
      auto x = c.u32();
      if (!x) return std::unexpected(x.error());
      v.i = static_cast<int32_t>(*x);
      break;
    }
    case 6: {  // float32
      auto x = c.u32();
      if (!x) return std::unexpected(x.error());
      float f;
      std::memcpy(&f, &*x, 4);
      v.f = f;
      break;
    }
    case 7: {  // bool
      auto x = c.u8();
      if (!x) return std::unexpected(x.error());
      v.b = *x != 0;
      break;
    }
    case 8: {  // string
      auto s = c.str();
      if (!s) return std::unexpected(s.error());
      v.s = std::move(*s);
      break;
    }
    case 9: {  // array
      auto et = c.u32();
      if (!et) return std::unexpected(et.error());
      auto len = c.u64();
      if (!len) return std::unexpected(len.error());
      // Every element is >= 1 byte (uint8/int8/bool), so a length larger than
      // the remaining bytes is guaranteed truncated — bounds the reserve below.
      if (*len > c.size - c.pos)
        return std::unexpected(c.err(ErrorCategory::Truncated, "array length past end"));
      v.elem_type = static_cast<ValueType>(*et);
      v.elems.reserve(size_t(*len));
      for (uint64_t i = 0; i < *len; ++i) {
        auto ev = read_value(c, *et);
        if (!ev) return std::unexpected(ev.error());
        v.elems.push_back(std::move(*ev));
      }
      break;
    }
    case 10: {  // uint64
      auto x = c.u64();
      if (!x) return std::unexpected(x.error());
      v.u = *x;
      break;
    }
    case 11: {  // int64
      auto x = c.u64();
      if (!x) return std::unexpected(x.error());
      v.i = static_cast<int64_t>(*x);
      break;
    }
    case 12: {  // float64
      auto x = c.u64();
      if (!x) return std::unexpected(x.error());
      double d;
      std::memcpy(&d, &*x, 8);
      v.f = d;
      break;
    }
    default:
      return std::unexpected(
          c.err(ErrorCategory::Format, "unknown metadata value type " + std::to_string(vtype)));
  }
  return v;
}

uint64_t align_up(uint64_t x, uint64_t a) {
  // a is non-zero by caller contract.
  uint64_t r = x % a;
  return r == 0 ? x : x + (a - r);
}

} // namespace

std::expected<Reader, Error> Reader::parse(std::span<const std::byte> data) {
  Reader r;
  r.data_ = data;
  Cursor c{data.data(), data.size()};

  // --- header: magic + version + n_tensors + n_kv --------------------------
  auto magic = c.u32();
  if (!magic) return std::unexpected(magic.error());
  if (*magic != 0x46554747u)  // "GGUF" little-endian
    return std::unexpected(Error{ErrorCategory::Format, "bad magic: not a GGUF file", 0});

  auto version = c.u32();
  if (!version) return std::unexpected(version.error());
  if (*version != 3)
    return std::unexpected(
        Error{ErrorCategory::Format, "unsupported GGUF version " + std::to_string(*version), 4});
  r.version_ = *version;

  auto n_tensors = c.u64();
  if (!n_tensors) return std::unexpected(n_tensors.error());
  auto n_kv = c.u64();
  if (!n_kv) return std::unexpected(n_kv.error());

  // --- key/value metadata ---------------------------------------------------
  for (uint64_t i = 0; i < *n_kv; ++i) {
    auto key = c.str();
    if (!key) return std::unexpected(key.error());
    auto vtype = c.u32();
    if (!vtype) return std::unexpected(vtype.error());
    auto val = read_value(c, *vtype);
    if (!val) return std::unexpected(val.error());
    r.metadata_.emplace_back(std::move(*key), std::move(*val));
  }

  // --- tensor directory -----------------------------------------------------
  for (uint64_t i = 0; i < *n_tensors; ++i) {
    auto name = c.str();
    if (!name) return std::unexpected(name.error());

    auto ndims = c.u32();
    if (!ndims) return std::unexpected(ndims.error());
    if (*ndims == 0)
      return std::unexpected(c.err(ErrorCategory::Format, "tensor with zero dimensions"));
    if (uint64_t(*ndims) > (c.size - c.pos) / 8)
      return std::unexpected(c.err(ErrorCategory::Truncated, "dimension list past end"));

    TensorInfo t;
    t.name = std::move(*name);
    t.dims.reserve(*ndims);
    uint64_t nelem = 1;
    for (uint32_t d = 0; d < *ndims; ++d) {
      auto dim = c.u64();
      if (!dim) return std::unexpected(dim.error());
      t.dims.push_back(*dim);
      if (*dim != 0 && nelem > std::numeric_limits<uint64_t>::max() / *dim)
        return std::unexpected(c.err(ErrorCategory::Format, "tensor element count overflow"));
      nelem *= *dim;
    }
    t.n_elements = nelem;

    auto type = c.u32();
    if (!type) return std::unexpected(type.error());
    t.type = *type;

    auto off = c.u64();
    if (!off) return std::unexpected(off.error());
    t.offset = *off;

    t.byte_size = ggml_type_size(*type, nelem);  // nullopt for unknown types
    r.tensors_.push_back(std::move(t));
  }

  // --- alignment + data section start ---------------------------------------
  r.alignment_ = 32;
  if (const Value* a = r.find("general.alignment")) {
    if (a->type == ValueType::UInt32 || a->type == ValueType::UInt64)
      r.alignment_ = a->u;
  }
  if (r.alignment_ == 0)
    r.alignment_ = 32;  // malformed → spec default

  r.data_section_offset_ = align_up(c.pos, r.alignment_);
  return r;
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

std::expected<Reader, Error> Reader::load_one(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return std::unexpected(Error{ErrorCategory::Io,
                                 "cannot open file: " + path.string(),
                                 std::nullopt});
  f.seekg(0, std::ios::end);
  std::streamoff sz = f.tellg();
  if (sz < 0)
    return std::unexpected(
        Error{ErrorCategory::Io,
              "cannot determine file size: " + path.string(), std::nullopt});
  f.seekg(0, std::ios::beg);

  std::vector<std::byte> buf(static_cast<size_t>(sz));
  if (sz > 0) {
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    if (!f)
      return std::unexpected(Error{ErrorCategory::Io,
                                   "read error: " + path.string(),
                                   std::nullopt});
  }

  auto r = parse(buf);
  if (!r) return std::unexpected(r.error());
  r->owned_ = std::move(buf);  // take ownership; data_ already points into buf's heap
  return r;
}

std::expected<Reader, Error> Reader::load(const std::filesystem::path& path) {
  auto r = load_one(path);
  if (!r) return r;
  if (auto merged = merge_shards(*r, path, false); !merged)
    return std::unexpected(merged.error());
  return r;
}

Reader::Mapping::~Mapping() {
#if defined(__linux__)
  if (base && bytes) ::munmap(base, size_t(bytes));
#endif
}

std::expected<Reader, Error> Reader::map_one(const std::filesystem::path& path) {
#if defined(__linux__)
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    return std::unexpected(Error{ErrorCategory::Io,
                                 "cannot open file: " + path.string(),
                                 std::nullopt});
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return std::unexpected(Error{ErrorCategory::Io,
                                 "cannot map file (size): " + path.string(),
                                 std::nullopt});
  }
  const uint64_t size = uint64_t(st.st_size);
  void* p = ::mmap(nullptr, size_t(size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);  // the mapping survives the descriptor
  if (p == MAP_FAILED)
    return std::unexpected(Error{ErrorCategory::Io,
                                 "cannot map file: " + path.string(),
                                 std::nullopt});
  auto r = parse(std::span<const std::byte>(
      static_cast<const std::byte*>(p), size_t(size)));
  if (!r) {
    ::munmap(p, size_t(size));
    return std::unexpected(r.error());
  }
  r->mapping_ = std::make_unique<Mapping>();
  r->mapping_->base = p;
  r->mapping_->bytes = size;
  return r;
#else
  (void)path;
  return std::unexpected(
      Error{ErrorCategory::Io, "memory mapping is unsupported on this platform",
            std::nullopt});
#endif
}

std::expected<Reader, Error> Reader::map(const std::filesystem::path& path) {
  auto r = map_one(path);
  if (!r) return r;
  if (auto merged = merge_shards(*r, path, true); !merged)
    return std::unexpected(merged.error());
  return r;
}

namespace {

// Split GGUF shard numbering: `<base>-00001-of-00002.gguf`. Parses the shard
// number and count out of `filename` and returns the path prefix before the
// number; false when the filename does not follow the convention.
bool split_filename(const std::string& filename, std::string& base,
                    uint32_t& no, uint32_t& count) {
  const std::string marker = "-of-";
  const size_t pos = filename.rfind(marker);
  if (pos == std::string::npos || pos < 6) return false;
  if (filename.size() < pos + marker.size() + 5 + 5) return false;
  const size_t tail = pos + marker.size();
  if (filename.compare(tail + 5, 5, ".gguf") != 0) return false;
  // `-ddddd-of-ddddd.gguf`
  if (filename[pos - 6] != '-') return false;
  auto digits = [&](size_t at, uint32_t& out) {
    uint32_t v = 0;
    for (size_t i = 0; i < 5; ++i) {
      const char ch = filename[at + i];
      if (ch < '0' || ch > '9') return false;
      v = v * 10 + uint32_t(ch - '0');
    }
    out = v;
    return true;
  };
  if (!digits(pos - 5, no) || !digits(tail, count)) return false;
  base = filename.substr(0, pos - 6);
  return count > 0 && no >= 1 && no <= count;
}

}  // namespace

std::expected<void, Error> Reader::merge_shards(Reader& r,
                                                const std::filesystem::path& path,
                                                bool use_map) {
  uint32_t count = 0;
  if (const Value* sc = r.find("split.count")) {
    if (sc->type == ValueType::UInt16 || sc->type == ValueType::UInt32 ||
        sc->type == ValueType::UInt64)
      count = uint32_t(sc->u);
    else if (sc->type == ValueType::Int16 || sc->type == ValueType::Int32 ||
             sc->type == ValueType::Int64)
      count = uint32_t(sc->i);
  }
  std::string base;
  uint32_t name_no = 0, name_count = 0;
  const std::string filename = path.filename().string();
  const bool named = split_filename(filename, base, name_no, name_count);
  if (count <= 1) count = named ? name_count : 0;
  if (count <= 1) return {};
  uint32_t self = named ? name_no - 1 : 0;
  if (const Value* sn = r.find("split.no")) {
    if (sn->type == ValueType::UInt16 || sn->type == ValueType::UInt32 ||
        sn->type == ValueType::UInt64)
      self = uint32_t(sn->u);
    else if (sn->type == ValueType::Int16 || sn->type == ValueType::Int32 ||
             sn->type == ValueType::Int64)
      self = uint32_t(sn->i);
  }
  if (self >= count) self = 0;
  if (!named) {
    // Metadata declares a split but the file is not named in the convention;
    // there is no way to locate the siblings.
    return std::unexpected(Error{ErrorCategory::Io,
                                 "split GGUF without shard numbering: " +
                                     path.string(),
                                 std::nullopt});
  }
  const std::filesystem::path dir = path.parent_path();
  for (uint32_t i = 0; i < count; ++i) {
    if (i == self) continue;
    char suffix[64];
    std::snprintf(suffix, sizeof(suffix), "-%05u-of-%05u.gguf", i + 1, count);
    const std::filesystem::path sib = dir / (base + suffix);
    auto s = use_map ? map_one(sib) : load_one(sib);
    if (!s)
      return std::unexpected(Error{ErrorCategory::Io,
                                   "cannot open split shard " + sib.string() +
                                       ": " + s.error().message,
                                   std::nullopt});
    const uint32_t shard_index = uint32_t(r.extra_shards_.size()) + 1;
    ExtraShard es;
    es.data = s->data_;
    es.data_section_offset = s->data_section_offset_;
    es.mapping = std::move(s->mapping_);
    es.owned = std::move(s->owned_);
    for (TensorInfo& t : s->tensors_) {
      t.shard = shard_index;
      r.tensors_.push_back(std::move(t));
    }
    r.extra_shards_.push_back(std::move(es));
  }
  return {};
}

bool Reader::advise(std::span<const std::byte> bytes, int advice) const noexcept {
#if defined(__linux__)
  if (bytes.empty()) return false;
  const uintptr_t lo = reinterpret_cast<uintptr_t>(bytes.data());
  const uintptr_t hi = lo + bytes.size();
  bool mapped = false;
  auto within = [&](const Mapping* m) {
    if (!m || !m->base) return false;
    const uintptr_t b = reinterpret_cast<uintptr_t>(m->base);
    return lo >= b && hi <= b + m->bytes;
  };
  if (within(mapping_.get())) {
    mapped = true;
  } else {
    for (const auto& s : extra_shards_)
      if (within(s.mapping.get())) {
        mapped = true;
        break;
      }
  }
  if (!mapped) return false;
  const long pg = ::sysconf(_SC_PAGESIZE);
  if (pg <= 0) return false;
  const uintptr_t first = lo & ~(uintptr_t(pg) - 1);
  const uintptr_t last = (hi + uintptr_t(pg) - 1) & ~(uintptr_t(pg) - 1);
  if (last <= first) return false;
  return ::madvise(std::bit_cast<void*>(first), last - first, advice) == 0;
#else
  (void)bytes;
  (void)advice;
  return false;
#endif
}

bool Reader::preload(std::span<const std::byte> bytes) const noexcept {
#if defined(__linux__)
  return advise(bytes, MADV_WILLNEED);
#else
  return advise(bytes, 0);
#endif
}

bool Reader::sequential(std::span<const std::byte> bytes) const noexcept {
#if defined(__linux__)
  return advise(bytes, MADV_SEQUENTIAL);
#else
  return advise(bytes, 0);
#endif
}

bool Reader::release(std::span<const std::byte> bytes) const noexcept {
#if defined(__linux__)
  return advise(bytes, MADV_DONTNEED);
#else
  return advise(bytes, 0);
#endif
}

std::expected<Reader, Error> Reader::from_bytes(std::span<const std::byte> data) {
  return Reader::parse(data);
}

std::expected<Reader, Error> Reader::from_bytes(const void* data, size_t size) {
  return Reader::parse(std::span<const std::byte>(static_cast<const std::byte*>(data), size));
}

const Value* Reader::find(std::string_view key) const {
  for (const auto& [k, v] : metadata_)
    if (k == key) return &v;
  return nullptr;
}

const TensorInfo* Reader::tensor(std::string_view name) const {
  for (const auto& t : tensors_)
    if (t.name == name) return &t;
  return nullptr;
}

std::optional<std::span<const std::byte>> Reader::tensor_data(const TensorInfo& t) const {
  if (!t.byte_size.has_value()) return std::nullopt;
  std::span<const std::byte> data = data_;
  uint64_t data_offset = data_section_offset_;
  if (t.shard != 0) {
    if (t.shard > extra_shards_.size()) return std::nullopt;
    data = extra_shards_[t.shard - 1].data;
    data_offset = extra_shards_[t.shard - 1].data_section_offset;
  }
  uint64_t start = data_offset + t.offset;
  if (start > data.size()) return std::nullopt;
  uint64_t remaining = data.size() - start;
  if (*t.byte_size > remaining) return std::nullopt;
  return std::span<const std::byte>(data.data() + start, size_t(*t.byte_size));
}

std::span<const std::byte> Reader::storage(const TensorInfo& t) const noexcept {
  if (t.shard == 0) return data_;
  if (t.shard > extra_shards_.size()) return {};
  return extra_shards_[t.shard - 1].data;
}

std::optional<std::span<const std::byte>> Reader::tensor_data(std::string_view name) const {
  const TensorInfo* t = tensor(name);
  return t ? tensor_data(*t) : std::nullopt;
}

std::span<const std::byte> Reader::data_section() const noexcept {
  if (data_section_offset_ >= data_.size()) return {};
  return std::span<const std::byte>(data_.data() + data_section_offset_,
                                    data_.size() - data_section_offset_);
}

} // namespace sonicboom::gguf
