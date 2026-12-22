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

// Torch .pth reader; see wan_pth.h for the contract.

#include <sonicboom/model/wan_pth.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sonicboom::wan {
namespace {

uint16_t le16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t le32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t le64(const uint8_t* p) {
  return static_cast<uint64_t>(le32(p)) |
         (static_cast<uint64_t>(le32(p + 4)) << 32);
}

// --- zip directory ---------------------------------------------------------

struct ZipEntry {
  std::string name;
  uint64_t local_offset = 0;
  uint64_t size = 0;
  uint16_t method = 0;
};

struct Zip64Extra {
  bool has_uncomp = false, has_comp = false, has_offset = false;
  uint64_t uncomp = 0, comp = 0, offset = 0;
};

// Parses a zip central directory from the mmap'd file. Returns the entries
// and, by reference, the entry holding the torch pickle.
std::expected<std::vector<ZipEntry>, std::string> read_zip_directory(
    const uint8_t* base, uint64_t size, const std::string& path) {
  if (size < 22) return std::unexpected(path + ": file too small for zip");
  // End of central directory: scan back over the (at most 64 KiB) comment.
  const uint64_t scan = std::min<uint64_t>(size, 22 + 65535);
  uint64_t eocd = UINT64_MAX;
  for (uint64_t i = size - 22;; --i) {
    if (le32(base + i) == 0x06054b50u) {
      const uint16_t comment_len = le16(base + i + 20);
      if (i + 22 + comment_len == size) {
        eocd = i;
        break;
      }
    }
    if (i == size - scan) break;
  }
  if (eocd == UINT64_MAX) return std::unexpected(path + ": no zip EOCD");

  uint64_t entries = le16(base + eocd + 10);
  uint64_t cd_size = le32(base + eocd + 12);
  uint64_t cd_offset = le32(base + eocd + 16);
  if (entries == 0xffff || cd_size == 0xffffffffu || cd_offset == 0xffffffffu) {
    if (eocd < 20 || le32(base + eocd - 20) != 0x07064b50u) {
      return std::unexpected(path + ": zip64 locator missing");
    }
    const uint64_t z64 = le64(base + eocd - 20 + 8);
    if (z64 + 56 > size || le32(base + z64) != 0x06064b50u) {
      return std::unexpected(path + ": zip64 EOCD missing");
    }
    entries = le64(base + z64 + 32);
    cd_size = le64(base + z64 + 40);
    cd_offset = le64(base + z64 + 48);
  }
  if (cd_offset + cd_size > size) {
    return std::unexpected(path + ": central directory out of range");
  }

  std::vector<ZipEntry> out;
  out.reserve(static_cast<size_t>(entries));
  uint64_t p = cd_offset;
  for (uint64_t i = 0; i < entries; ++i) {
    if (p + 46 > size || le32(base + p) != 0x02014b50u) {
      return std::unexpected(path + ": bad central directory entry");
    }
    const uint16_t method = le16(base + p + 10);
    uint64_t comp_size = le32(base + p + 20);
    uint64_t uncomp_size = le32(base + p + 24);
    const uint16_t name_len = le16(base + p + 28);
    const uint16_t extra_len = le16(base + p + 30);
    const uint16_t comment_len = le16(base + p + 32);
    uint64_t local_offset = le32(base + p + 42);
    if (p + 46 + name_len + extra_len + comment_len > size) {
      return std::unexpected(path + ": central directory entry truncated");
    }
    ZipEntry e;
    e.name.assign(reinterpret_cast<const char*>(base + p + 46), name_len);
    e.method = method;
    e.local_offset = local_offset;

    const uint8_t* extra = base + p + 46 + name_len;
    uint64_t ep = 0;
    bool have_uncomp = uncomp_size != 0xffffffffu;
    bool have_comp = comp_size != 0xffffffffu;
    bool have_offset = local_offset != 0xffffffffu;
    while (ep + 4 <= extra_len) {
      const uint16_t id = le16(extra + ep);
      const uint16_t len = le16(extra + ep + 2);
      if (ep + 4 + len > extra_len) break;
      if (id == 0x0001) {
        const uint8_t* d = extra + ep + 4;
        uint64_t dp = 0;
        auto take = [&](uint64_t& v, bool& have) -> bool {
          if (dp + 8 > len) return false;
          if (!have) {
            v = le64(d + dp);
            dp += 8;
            have = true;
          }
          return true;
        };
        if (!take(uncomp_size, have_uncomp)) return std::unexpected(path + ": bad zip64 extra");
        if (!take(comp_size, have_comp)) return std::unexpected(path + ": bad zip64 extra");
        if (!take(local_offset, have_offset)) return std::unexpected(path + ": bad zip64 extra");
      }
      ep += 4 + len;
    }
    if (!have_uncomp || !have_comp || !have_offset) {
      return std::unexpected(path + ": zip64 extra incomplete for " + e.name);
    }
    if (method != 0) {
      return std::unexpected(path + ": compressed entry unsupported: " + e.name);
    }
    if (comp_size != uncomp_size) {
      return std::unexpected(path + ": stored entry size mismatch: " + e.name);
    }
    e.size = uncomp_size;

    // Resolve the local header to get the data offset.
    if (local_offset + 30 > size || le32(base + local_offset) != 0x04034b50u) {
      return std::unexpected(path + ": bad local header for " + e.name);
    }
    const uint16_t l_name = le16(base + local_offset + 26);
    const uint16_t l_extra = le16(base + local_offset + 28);
    const uint64_t data_off = local_offset + 30 + l_name + l_extra;
    if (data_off + e.size > size) {
      return std::unexpected(path + ": entry data out of range: " + e.name);
    }
    // Remember the resolved data offset in local_offset (name is kept).
    e.local_offset = data_off;
    out.push_back(std::move(e));
    p += 46 + name_len + extra_len + comment_len;
  }
  return out;
}

// --- minimal protocol-2 pickle reader --------------------------------------

struct PVal {
  enum class Kind : uint8_t {
    None, Bool, Int, Float, Str, Tuple, List, Dict, Global, Storage, Tensor, Other
  };
  Kind kind = Kind::None;
  bool b = false;
  int64_t i = 0;    // int value, storage offset, or storage numel
  double f = 0.0;
  std::string s;    // string / global name / dtype name / storage key
  std::string s2;   // global module
  std::vector<PVal> items;
  std::vector<std::pair<std::string, PVal>> dict;
  std::vector<int64_t> shape;
  std::vector<int64_t> stride;

  // Declared here and defined below so the recursive vector members are
  // instantiated only once PVal is complete (Clang rejects the implicit
  // special members otherwise).
  PVal();
  PVal(const PVal&);
  PVal(PVal&&) noexcept;
  PVal& operator=(const PVal&);
  PVal& operator=(PVal&&) noexcept;
  ~PVal();
};

PVal::PVal() = default;
PVal::PVal(const PVal&) = default;
PVal::PVal(PVal&&) noexcept = default;
PVal& PVal::operator=(const PVal&) = default;
PVal& PVal::operator=(PVal&&) noexcept = default;
PVal::~PVal() = default;

struct Mark {};

class Pickle {
 public:
  Pickle(const uint8_t* data, size_t size, std::string path)
      : d_(data), n_(size), path_(std::move(path)) {}

  std::expected<PVal, std::string> parse() {
    auto r = run();
    if (!r) return std::unexpected(r.error());
    return result_;
  }

 private:
  const uint8_t* d_;
  size_t n_;
  size_t pos_ = 0;
  std::string path_;
  PVal result_;

  [[noreturn]] void fail(const std::string& msg) const {
    throw std::runtime_error(path_ + ": pickle: " + msg + " at " +
                             std::to_string(pos_));
  }
  void need(size_t k) const {
    if (pos_ + k > n_) fail("truncated");
  }
  uint8_t u8() {
    need(1);
    return d_[pos_++];
  }
  uint16_t u16() {
    need(2);
    uint16_t v = le16(d_ + pos_);
    pos_ += 2;
    return v;
  }
  int32_t i32() {
    need(4);
    int32_t v = static_cast<int32_t>(le32(d_ + pos_));
    pos_ += 4;
    return v;
  }
  std::string read_str(size_t len) {
    need(len);
    std::string s(reinterpret_cast<const char*>(d_ + pos_), len);
    pos_ += len;
    return s;
  }

  std::vector<PVal> stack_;
  std::unordered_map<int, PVal> memo_;

  // Extracts everything above the topmost mark and pops the mark.
  std::vector<PVal> pop_mark() {
    std::vector<PVal> out;
    while (!stack_.empty()) {
      // A mark is represented as a PVal of Kind None with b == false and an
      // out-of-band tag via i == INT64_MIN; simpler: use a parallel tag.
      if (is_mark(stack_.back())) {
        stack_.pop_back();
        std::reverse(out.begin(), out.end());
        return out;
      }
      out.push_back(std::move(stack_.back()));
      stack_.pop_back();
    }
    fail("mark not found");
  }
  static bool is_mark(const PVal& v) {
    return v.kind == PVal::Kind::Other && v.s == "\x01" && v.s2.empty();
  }
  PVal make_mark() {
    PVal v;
    v.kind = PVal::Kind::Other;
    v.s = "\x01";
    return v;
  }
  void push(PVal v) { stack_.push_back(std::move(v)); }

  static int64_t to_int(const PVal& v) {
    if (v.kind == PVal::Kind::Int) return v.i;
    return 0;
  }

  PVal reduce(const PVal& callable, std::vector<PVal>& args) {
    if (callable.kind == PVal::Kind::Global) {
      if (callable.s2 == "collections" && callable.s == "OrderedDict") {
        PVal v;
        v.kind = PVal::Kind::Dict;
        return v;
      }
      if (callable.s2 == "torch._utils" &&
          callable.s == "_rebuild_tensor_v2") {
        if (args.size() < 4 || args[0].kind != PVal::Kind::Storage) {
          fail("unexpected _rebuild_tensor_v2 arguments");
        }
        PVal t;
        t.kind = PVal::Kind::Tensor;
        t.s = args[0].s;   // dtype name (FloatStorage / BFloat16Storage)
        t.s2 = args[0].s2; // storage key
        t.i = to_int(args[1]);
        if (args[2].kind != PVal::Kind::Tuple ||
            args[3].kind != PVal::Kind::Tuple) {
          fail("tensor size/stride is not a tuple");
        }
        for (const PVal& e : args[2].items) t.shape.push_back(to_int(e));
        for (const PVal& e : args[3].items) t.stride.push_back(to_int(e));
        return t;
      }
    }
    PVal v;
    v.kind = PVal::Kind::Other;
    return v;
  }

  std::expected<void, std::string> run() {
    try {
      bool stop = false;
      while (!stop && pos_ < n_) {
        const uint8_t op = u8();
        switch (op) {
          case 0x80:  // PROTO
            need(1);
            ++pos_;
            break;
          case 0x95:  // FRAME
            need(8);
            pos_ += 8;
            break;
          case '(':  // MARK
            push(make_mark());
            break;
          case ')': {  // EMPTY_TUPLE
            PVal v;
            v.kind = PVal::Kind::Tuple;
            push(std::move(v));
            break;
          }
          case ']': {  // EMPTY_LIST
            PVal v;
            v.kind = PVal::Kind::List;
            push(std::move(v));
            break;
          }
          case '}': {  // EMPTY_DICT
            PVal v;
            v.kind = PVal::Kind::Dict;
            push(std::move(v));
            break;
          }
          case 'N': {  // NONE
            PVal v;
            v.kind = PVal::Kind::None;
            push(std::move(v));
            break;
          }
          case 0x89: {  // NEWFALSE
            PVal v;
            v.kind = PVal::Kind::Bool;
            v.b = false;
            push(std::move(v));
            break;
          }
          case 0x88: {  // NEWTRUE
            PVal v;
            v.kind = PVal::Kind::Bool;
            v.b = true;
            push(std::move(v));
            break;
          }
          case 'K': {  // BININT1
            PVal v;
            v.kind = PVal::Kind::Int;
            v.i = u8();
            push(std::move(v));
            break;
          }
          case 'M': {  // BININT2
            PVal v;
            v.kind = PVal::Kind::Int;
            v.i = u16();
            push(std::move(v));
            break;
          }
          case 'J': {  // BININT
            PVal v;
            v.kind = PVal::Kind::Int;
            v.i = i32();
            push(std::move(v));
            break;
          }
          case 0x8a: {  // LONG1
            const uint8_t len = u8();
            need(len);
            int64_t val = 0;
            for (int b = static_cast<int>(len) - 1; b >= 0; --b) {
              if (b >= 8) {
                // Only low 64 bits are meaningful here (shapes/offsets).
                continue;
              }
              val = (val << 8) | d_[pos_ + b];
            }
            if (len > 0 && len <= 8 && (d_[pos_ + len - 1] & 0x80)) {
              if (len < 8) val |= ~((int64_t(1) << (len * 8)) - 1);
            }
            pos_ += len;
            PVal v;
            v.kind = PVal::Kind::Int;
            v.i = val;
            push(std::move(v));
            break;
          }
          case 'G': {  // BINFLOAT (big-endian IEEE 754)
            need(8);
            uint64_t bits = 0;
            for (int k = 0; k < 8; ++k) bits = (bits << 8) | d_[pos_ + k];
            pos_ += 8;
            PVal v;
            v.kind = PVal::Kind::Float;
            v.f = std::bit_cast<double>(bits);
            push(std::move(v));
            break;
          }
          case 'X': {  // BINUNICODE
            const uint32_t len = le32((need(4), d_ + pos_));
            pos_ += 4;
            PVal v;
            v.kind = PVal::Kind::Str;
            v.s = read_str(len);
            push(std::move(v));
            break;
          }
          case 0x8c: {  // SHORT_BINUNICODE
            const uint8_t len = u8();
            PVal v;
            v.kind = PVal::Kind::Str;
            v.s = read_str(len);
            push(std::move(v));
            break;
          }
          case 0x8d: {  // BINUNICODE8
            need(8);
            const uint64_t len = le64(d_ + pos_);
            pos_ += 8;
            PVal v;
            v.kind = PVal::Kind::Str;
            v.s = read_str(static_cast<size_t>(len));
            push(std::move(v));
            break;
          }
          case 'c': {  // GLOBAL: mod\nname\n
            std::string mod, name;
            for (;;) {
              need(1);
              const char c = static_cast<char>(d_[pos_++]);
              if (c == '\n') break;
              mod += c;
            }
            for (;;) {
              need(1);
              const char c = static_cast<char>(d_[pos_++]);
              if (c == '\n') break;
              name += c;
            }
            PVal v;
            v.kind = PVal::Kind::Global;
            v.s2 = mod;
            v.s = name;
            push(std::move(v));
            break;
          }
          case 0x71: {  // BINPUT
            const int id = u8();
            if (!stack_.empty() && !is_mark(stack_.back()))
              memo_[id] = stack_.back();
            break;
          }
          case 0x72: {  // LONG_BINPUT
            const int id = i32();
            if (!stack_.empty() && !is_mark(stack_.back()))
              memo_[id] = stack_.back();
            break;
          }
          case 0x94: {  // MEMOIZE
            const int id = static_cast<int>(memo_.size());
            if (!stack_.empty() && !is_mark(stack_.back()))
              memo_[id] = stack_.back();
            break;
          }
          case 'h': {  // BINGET
            const int id = u8();
            auto it = memo_.find(id);
            if (it == memo_.end()) fail("bad memo id");
            push(it->second);
            break;
          }
          case 'j': {  // LONG_BINGET
            const int id = i32();
            auto it = memo_.find(id);
            if (it == memo_.end()) fail("bad memo id");
            push(it->second);
            break;
          }
          case 'Q': {  // BINPERSID
            if (stack_.empty()) fail("empty stack on BINPERSID");
            PVal pid = std::move(stack_.back());
            stack_.pop_back();
            if (pid.kind != PVal::Kind::Tuple || pid.items.size() < 5 ||
                pid.items[0].s != "storage") {
              fail("unexpected persistent id");
            }
            PVal st;
            st.kind = PVal::Kind::Storage;
            st.s = pid.items[1].s;   // FloatStorage / BFloat16Storage
            st.s2 = pid.items[2].s;  // storage key
            st.i = pid.items[4].i;   // numel
            push(std::move(st));
            break;
          }
          case 'R': {  // REDUCE
            if (stack_.size() < 2) fail("stack underflow on REDUCE");
            PVal args = std::move(stack_.back());
            stack_.pop_back();
            PVal callable = std::move(stack_.back());
            stack_.pop_back();
            if (args.kind != PVal::Kind::Tuple) fail("REDUCE args not tuple");
            push(reduce(callable, args.items));
            break;
          }
          case 'b': {  // BUILD (state): drop the state, keep the object
            if (stack_.size() < 2) fail("stack underflow on BUILD");
            stack_.pop_back();
            break;
          }
          case 0x85: {  // TUPLE1
            if (stack_.empty()) fail("underflow");
            PVal v;
            v.kind = PVal::Kind::Tuple;
            v.items.push_back(std::move(stack_.back()));
            stack_.pop_back();
            push(std::move(v));
            break;
          }
          case 0x86: {  // TUPLE2
            if (stack_.size() < 2) fail("underflow");
            PVal v;
            v.kind = PVal::Kind::Tuple;
            PVal b = std::move(stack_.back());
            stack_.pop_back();
            PVal a = std::move(stack_.back());
            stack_.pop_back();
            v.items.push_back(std::move(a));
            v.items.push_back(std::move(b));
            push(std::move(v));
            break;
          }
          case 0x87: {  // TUPLE3
            if (stack_.size() < 3) fail("underflow");
            PVal v;
            v.kind = PVal::Kind::Tuple;
            PVal c = std::move(stack_.back());
            stack_.pop_back();
            PVal b = std::move(stack_.back());
            stack_.pop_back();
            PVal a = std::move(stack_.back());
            stack_.pop_back();
            v.items.push_back(std::move(a));
            v.items.push_back(std::move(b));
            v.items.push_back(std::move(c));
            push(std::move(v));
            break;
          }
          case 't': {  // TUPLE
            auto items = pop_mark();
            PVal v;
            v.kind = PVal::Kind::Tuple;
            v.items = std::move(items);
            push(std::move(v));
            break;
          }
          case 'l': {  // LIST
            auto items = pop_mark();
            PVal v;
            v.kind = PVal::Kind::List;
            v.items = std::move(items);
            push(std::move(v));
            break;
          }
          case 'a': {  // APPEND
            if (stack_.size() < 2) fail("underflow");
            PVal item = std::move(stack_.back());
            stack_.pop_back();
            if (stack_.back().kind != PVal::Kind::List) fail("APPEND target");
            stack_.back().items.push_back(std::move(item));
            break;
          }
          case 'e': {  // APPENDS
            if (stack_.empty()) fail("underflow");
            auto items = pop_mark();
            if (stack_.empty() || stack_.back().kind != PVal::Kind::List)
              fail("APPENDS target");
            auto& dst = stack_.back().items;
            for (auto& it : items) dst.push_back(std::move(it));
            break;
          }
          case 'd': {  // DICT
            auto items = pop_mark();
            if (items.size() % 2 != 0) fail("odd DICT");
            PVal v;
            v.kind = PVal::Kind::Dict;
            for (size_t k = 0; k + 1 < items.size(); k += 2)
              v.dict.emplace_back(items[k].s, std::move(items[k + 1]));
            push(std::move(v));
            break;
          }
          case 's': {  // SETITEM
            if (stack_.size() < 3) fail("underflow");
            PVal val = std::move(stack_.back());
            stack_.pop_back();
            PVal key = std::move(stack_.back());
            stack_.pop_back();
            if (stack_.back().kind != PVal::Kind::Dict) fail("SETITEM target");
            stack_.back().dict.emplace_back(key.s, std::move(val));
            break;
          }
          case 'u': {  // SETITEMS
            if (stack_.empty()) fail("underflow");
            auto items = pop_mark();
            if (items.size() % 2 != 0) fail("odd SETITEMS");
            if (stack_.empty() || stack_.back().kind != PVal::Kind::Dict)
              fail("SETITEMS target");
            auto& dst = stack_.back().dict;
            for (size_t k = 0; k + 1 < items.size(); k += 2)
              dst.emplace_back(items[k].s, std::move(items[k + 1]));
            break;
          }
          case '.':  // STOP
            if (stack_.empty()) fail("empty result");
            result_ = std::move(stack_.back());
            stop = true;
            break;
          case 0x50:  // PERSID (text form) - not used by torch.save proto 2
          default:
            fail("unsupported opcode " + std::to_string(static_cast<int>(op)));
        }
      }
      if (!stop) fail("missing STOP");
    } catch (const std::exception& e) {
      return std::unexpected(std::string(e.what()));
    }
    return {};
  }
};

}  // namespace

std::expected<std::unique_ptr<PthArchive>, std::string> PthArchive::open(
    const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return std::unexpected("cannot open " + path.string() + ": " +
                           std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    return std::unexpected("cannot stat " + path.string() + ": " +
                           std::strerror(err));
  }
  if (st.st_size <= 0) {
    ::close(fd);
    return std::unexpected(path.string() + ": empty file");
  }
  void* map = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ,
                     MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map == MAP_FAILED) {
    return std::unexpected("cannot mmap " + path.string() + ": " +
                           std::strerror(errno));
  }
  std::unique_ptr<PthArchive> archive(new PthArchive());
  archive->base_ = static_cast<const uint8_t*>(map);
  archive->size_ = static_cast<uint64_t>(st.st_size);
  archive->path_ = path.string();

  // Keep the mmap alive even if parsing fails.
  auto unmap = [&] {
    ::munmap(const_cast<uint8_t*>(archive->base_), archive->size_);
    archive->base_ = nullptr;
  };

  auto entries = read_zip_directory(archive->base_, archive->size_,
                                    archive->path_);
  if (!entries) {
    unmap();
    return std::unexpected(entries.error());
  }

  // Locate data.pkl and every data/<key> entry.
  std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> storages;
  const ZipEntry* pkl = nullptr;
  for (const ZipEntry& e : *entries) {
    if (e.name.size() >= 8 &&
        e.name.compare(e.name.size() - 8, 8, "data.pkl") == 0) {
      pkl = &e;
      continue;
    }
    const std::string marker = "/data/";
    const size_t at = e.name.rfind(marker);
    if (at != std::string::npos) {
      const std::string key = e.name.substr(at + marker.size());
      storages[key] = {e.local_offset, e.size};
    }
  }
  if (!pkl) {
    unmap();
    return std::unexpected(archive->path_ + ": no data.pkl in archive");
  }
  std::vector<uint8_t> pkl_bytes(
      archive->base_ + pkl->local_offset,
      archive->base_ + pkl->local_offset + pkl->size);
  Pickle pickle(pkl_bytes.data(), pkl_bytes.size(), archive->path_);
  auto root = pickle.parse();
  if (!root) {
    unmap();
    return std::unexpected(root.error());
  }
  if (root->kind != PVal::Kind::Dict) {
    unmap();
    return std::unexpected(archive->path_ + ": root pickle object is not a dict");
  }

  // Flatten nested state_dict dicts into dotted names ("generator.conv_pre.
  // weight_v"), preserving the top-level tensor set. Non-tensor leaves (e.g.
  // config scalars) are skipped.
  std::function<std::expected<void, std::string>(const PVal&, const std::string&)>
      collect = [&](const PVal& val, const std::string& name)
      -> std::expected<void, std::string> {
    if (val.kind == PVal::Kind::Dict) {
      for (const auto& [key, child] : val.dict) {
        auto res = collect(child, name + key + ".");
        if (!res) return res;
      }
      return {};
    }
    if (val.kind != PVal::Kind::Tensor) return {};
    const std::string key = name.empty() || name.back() != '.'
                                ? name
                                : name.substr(0, name.size() - 1);
    uint64_t elem_size = 0;
    PthDType dtype = PthDType::Unknown;
    if (val.s == "FloatStorage") {
      elem_size = 4;
      dtype = PthDType::Float32;
    } else if (val.s == "BFloat16Storage") {
      elem_size = 2;
      dtype = PthDType::BFloat16;
    } else {
      return std::unexpected(archive->path_ + ": unsupported tensor dtype " +
                             val.s + " for " + key);
    }
    auto st_it = storages.find(val.s2);
    if (st_it == storages.end()) {
      return std::unexpected(archive->path_ + ": missing storage " + val.s2 +
                             " for " + key);
    }
    int64_t numel = 1;
    for (int64_t dim : val.shape) {
      if (dim < 0) {
        return std::unexpected(archive->path_ + ": negative dim for " + key);
      }
      numel *= dim;
    }
    const uint64_t off = static_cast<uint64_t>(val.i);
    const uint64_t bytes = static_cast<uint64_t>(numel) * elem_size;
    const auto& [data_off, entry_size] = st_it->second;
    if ((off + static_cast<uint64_t>(numel)) * elem_size > entry_size) {
      return std::unexpected(archive->path_ + ": tensor " + key +
                             " exceeds its storage");
    }
    PthTensor t;
    t.name = key;
    t.shape = val.shape;
    t.dtype = dtype;
    t.data_offset = data_off + off * elem_size;
    t.byte_size = bytes;
    t.numel = numel;
    archive->index_[key] = archive->tensors_.size();
    archive->tensors_.push_back(std::move(t));
    return {};
  };
  for (const auto& [name, val] : root->dict) {
    auto res = collect(val, name + ".");
    if (!res) {
      unmap();
      return std::unexpected(res.error());
    }
  }
  return archive;
}

PthArchive::~PthArchive() {
  if (base_) ::munmap(const_cast<uint8_t*>(base_), size_);
}

void PthArchive::release_pages() const noexcept {
  if (base_ != nullptr && size_ != 0) {
    (void)::madvise(const_cast<uint8_t*>(base_), static_cast<size_t>(size_),
                    MADV_DONTNEED);
  }
}

const PthTensor* PthArchive::find(std::string_view name) const noexcept {
  auto it = index_.find(std::string(name));
  if (it == index_.end()) return nullptr;
  return &tensors_[it->second];
}

}  // namespace sonicboom::wan
