// ACE-Music-V1-Flash C API: model_def execution backend.
//
// The language model, flow-matching DiT and audio decoder are the declarative
// models_def/ace-music-v1-flash graphs (lm.def, dit.def, decoder.def) compiled
// through the generic core compile_exec path. This file is orchestration only:
// sampling, conditioning, flow integration, window timeline and WAV output.
//
// SPDX-License-Identifier: Apache-2.0

#include <sonicboom/capi.h>
#include <sonicboom/vocab/vocab.h>

#include "capi_private.h"
#include "model/weight_cache.h"
#include "music_embedded.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef BOOM_BUILD_CUDA_ENABLED
#define BOOM_BUILD_CUDA_ENABLED 0
#endif
#ifndef BOOM_BUILD_VULKAN_ENABLED
#define BOOM_BUILD_VULKAN_ENABLED 0
#endif

using sonicboom::capi_private::guard;
using sonicboom::capi_private::set_error;
namespace sbv = sonicboom::vocab;
namespace emb = sonicboom::music::embedded;

static_assert(offsetof(boom_music_config_t, synthetic_seed) == 16);
static_assert(offsetof(boom_music_config_t, backend) == 24);
static_assert(offsetof(boom_music_config_t, synthetic_smoke) == 28);
static_assert(offsetof(boom_music_config_t, passes) == 32);
static_assert(offsetof(boom_music_config_t, steps) == 36);
static_assert(offsetof(boom_music_config_t, cfg_strength) == 40);
static_assert(offsetof(boom_music_config_t, solver) == 44);
static_assert(offsetof(boom_music_config_t, real_shape) == 48);
static_assert(offsetof(boom_music_config_t, reserved) == 52);
static_assert(sizeof(boom_music_config_t) == 56);

static_assert(offsetof(boom_music_request_t, duration_sec) == 40);
static_assert(offsetof(boom_music_request_t, seed) == 48);
static_assert(offsetof(boom_music_request_t, steps) == 56);
static_assert(offsetof(boom_music_request_t, cfg_strength) == 60);
static_assert(offsetof(boom_music_request_t, solver) == 64);
static_assert(offsetof(boom_music_request_t, reserved) == 68);
static_assert(sizeof(boom_music_request_t) == 72);

static_assert(offsetof(boom_music_stats_t, ttfa_ms) == 8);
static_assert(offsetof(boom_music_stats_t, total_ms) == 16);
static_assert(offsetof(boom_music_stats_t, audio_duration_s) == 24);
static_assert(offsetof(boom_music_stats_t, rtf) == 32);
static_assert(offsetof(boom_music_stats_t, peak_vram_bytes) == 40);
static_assert(offsetof(boom_music_stats_t, sample_frames) == 48);
static_assert(offsetof(boom_music_stats_t, loop_passes) == 56);
static_assert(offsetof(boom_music_stats_t, effective_layers) == 60);
static_assert(offsetof(boom_music_stats_t, physical_layers) == 64);
static_assert(offsetof(boom_music_stats_t, sample_rate) == 68);
static_assert(offsetof(boom_music_stats_t, channels) == 72);
static_assert(offsetof(boom_music_stats_t, backend) == 76);
static_assert(offsetof(boom_music_stats_t, wav_sha256) == 80);
static_assert(offsetof(boom_music_stats_t, reserved) == 145);
static_assert(sizeof(boom_music_stats_t) == 152);

namespace sonicboom::music {

enum class MusicAudioBackend : int32_t { Cpu = 0, Cuda = 1, Vulkan = 2 };
enum class MusicOdeSolver : int32_t { Euler = 0, Midpoint = 1 };

struct MusicGenStats {
  double ttfa_ms = 0.0;
  double total_ms = 0.0;
  double audio_duration_s = 0.0;
  double rtf = 0.0;
  uint64_t peak_vram_bytes = 0;
  uint64_t sample_frames = 0;
  uint32_t loop_passes = 2;
  uint32_t effective_layers = 24;
  uint32_t physical_layers = 24;
  uint32_t sample_rate = 48000;
  uint32_t channels = 2;
  int32_t backend = 0;
};

struct MusicRequest {
  std::string prompt;
  std::string lyrics;
  std::string abc;
  std::string negative_prompt;
  double duration_sec = 30.72;
  int64_t seed = 42;
  int32_t steps = 0;
  float cfg_strength = -1.0f;
  int32_t solver = 0;  // 0 default, 1 euler, 2 midpoint
};

}  // namespace sonicboom::music

using sonicboom::music::MusicAudioBackend;
using sonicboom::music::MusicGenStats;
using sonicboom::music::MusicOdeSolver;
using sonicboom::music::MusicRequest;

struct boom_music_session {
  mutable std::mutex mu;
  std::string model_dir;
  bool synthetic = false;
  uint64_t synthetic_seed = 0x6d75736963506970ull;
  int32_t backend = 0;
  int32_t passes = 2;
  int32_t steps = 16;
  float cfg_strength = 1.0f;
  MusicOdeSolver default_solver = MusicOdeSolver::Midpoint;
  bool has_vocab = false;
  sbv::Vocab lm_vocab;
  sbv::Vocab dit_vocab;
  MusicGenStats last;
  std::string wav_sha256;
  bool has_stats = false;
};

namespace {

constexpr int kSampleRate = 48000;
constexpr int kFrameRate = 25;
constexpr int kSamplesPerFrame = 1920;
constexpr int kChunkFrames = 128;
constexpr int kChunkOverlap = 32;
constexpr int kChunkHop = 96;
constexpr int kChunkMargin = (kChunkOverlap / 2) * kSamplesPerFrame;
constexpr int kLatentDim = 128;
constexpr int kContext = 256;
constexpr int kHop = 512;
constexpr int kWindowFrames = 768;
constexpr int kRedo = 16;
constexpr int kLmWidth = 24576;
constexpr int kLmVocab = 280845;
constexpr int kLmMaxContext = 24576;
constexpr int kPlanLimit = 1024;
constexpr int kFirstMusicToken = 248077;
constexpr int kLastMusicToken = 280844;
constexpr int kEosToken = 248044;
constexpr int kImEndToken = 248046;
constexpr int kThinkCloseToken = 248069;
constexpr float kNegInf = -1e30f;

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool has_field(size_t sz, size_t off, size_t size) { return sz >= off + size; }

boom_status fail_arg(boom_error **err, const char *m) {
  set_error(err, BOOM_ERRKIND_INTERNAL, m);
  return BOOM_ERR_INTERNAL;
}
boom_status fail_binding(boom_error **err, const std::string &m) {
  set_error(err, BOOM_ERRKIND_BINDING, m.c_str());
  return BOOM_ERR_BINDING;
}
boom_status fail_weight(boom_error **err, const std::string &m) {
  set_error(err, BOOM_ERRKIND_WEIGHT, m.c_str());
  return BOOM_ERR_WEIGHT;
}
boom_status fail_runtime(boom_error **err, const std::string &m) {
  set_error(err, BOOM_ERRKIND_RUNTIME, m.c_str());
  return BOOM_ERR_RUNTIME;
}
boom_status fail_unsupported(boom_error **err, const std::string &m) {
  set_error(err, BOOM_ERRKIND_RUNTIME, m.c_str());
  return BOOM_ERR_UNSUPPORTED;
}

boom_status fail_from(boom_error **err, boom_status st, boom_error *e,
                      const char *fallback) {
  std::string msg = (e && e->message.size()) ? e->message : std::string(fallback);
  if (e) boom_error_free(e);
  boom_error_kind kind = BOOM_ERRKIND_INTERNAL;
  switch (st) {
    case BOOM_ERR_PARSE: kind = BOOM_ERRKIND_PARSE_SEMANTIC; break;
    case BOOM_ERR_WEIGHT: kind = BOOM_ERRKIND_WEIGHT; break;
    case BOOM_ERR_COMPILE: kind = BOOM_ERRKIND_COMPILE; break;
    case BOOM_ERR_BINDING: kind = BOOM_ERRKIND_BINDING; break;
    case BOOM_ERR_RUNTIME: kind = BOOM_ERRKIND_RUNTIME; break;
    case BOOM_ERR_UNSUPPORTED: kind = BOOM_ERRKIND_RUNTIME; break;
    default: kind = BOOM_ERRKIND_INTERNAL; break;
  }
  set_error(err, kind, msg.c_str());
  return st;
}

// ---------------------------------------------------------------------------
// RNG, hashing, formatting, UTF-8 helpers
// ---------------------------------------------------------------------------

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  float next_signed(float scale) {
    double u = (double)(next() >> 11) * (1.0 / 9007199254740992.0);
    return (float)((u * 2.0 - 1.0) * scale);
  }
};

std::string format_g15(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.15g", v);
  return std::string(buf);
}

// Python-compatible str() for YAML scalars used in condition metadata.
std::string format_py_float(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  char buf[64];
  auto res = std::to_chars(buf, buf + sizeof(buf), v);
  std::string s(buf, res.ptr);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos)
    s += ".0";
  return s;
}

std::string to_lower(std::string s) {
  for (char &c : s)
    if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
  return s;
}

std::string strip_ws(std::string_view s) {
  size_t a = 0, b = s.size();
  auto ws = [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
  };
  while (a < b && ws(s[a])) ++a;
  while (b > a && ws(s[b - 1])) --b;
  return std::string(s.substr(a, b - a));
}

// Strip leading UTF-8 BOM and whitespace.
std::string lstrip_bom(std::string_view s) {
  size_t a = 0;
  if (s.size() >= 3 && (unsigned char)s[0] == 0xEF &&
      (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF)
    a = 3;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' ||
                          s[a] == '\r' || s[a] == '\f' || s[a] == '\v'))
    ++a;
  return std::string(s.substr(a));
}

bool is_marks_codepoint(std::string_view s, size_t &len) {
  static const char *marks[] = {"\xEF\xBB\xBF", "\xE2\x80\x8B", "\xE2\x80\x8C",
                                "\xE2\x80\x8D", "\xE2\x80\x8E", "\xE2\x80\x8F",
                                "\xD8\x9C",     "\xE2\x80\xAA", "\xE2\x80\xAB",
                                "\xE2\x80\xAC", "\xE2\x80\xAD", "\xE2\x80\xAE",
                                "\xE2\x81\xA6", "\xE2\x81\xA7", "\xE2\x81\xA8",
                                "\xE2\x81\xA9"};
  static const size_t lens[] = {3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3};
  for (size_t k = 0; k < sizeof(lens) / sizeof(lens[0]); ++k) {
    if (s.size() >= lens[k] && s.substr(0, lens[k]) == marks[k]) {
      len = lens[k];
      return true;
    }
  }
  return false;
}

std::string strip_line_marks(std::string_view line) {
  std::string t = strip_ws(line);
  for (;;) {
    size_t l = 0;
    if (!is_marks_codepoint(t, l)) break;
    t = strip_ws(std::string_view(t).substr(l));
  }
  for (;;) {
    size_t l = 0;
    // trailing mark: check at end by scanning simple UTF-8 suffix
    bool cut = false;
    for (size_t k = 2; k <= 3 && k <= t.size(); ++k) {
      std::string_view suf(t.data() + t.size() - k, k);
      if (is_marks_codepoint(suf, l) && l == k) {
        t = strip_ws(std::string_view(t).substr(0, t.size() - k));
        cut = true;
        break;
      }
    }
    if (!cut) break;
  }
  return t;
}

bool is_instrumental_lyric(const std::string &lyric) {
  std::string text = lyric;
  // Split on \n, \r\n, \r via simple scan (lines semantics).
  if (strip_line_marks(text).empty()) return true;
  size_t i = 0;
  while (i <= text.size()) {
    size_t j = i;
    while (j < text.size() && text[j] != '\n' && text[j] != '\r') ++j;
    std::string line = strip_line_marks(std::string_view(text).substr(i, j - i));
    if (!line.empty()) {
      // [ * ] pattern
      if (line.size() >= 3 && line.front() == '[' && line.back() == ']') {
        std::string inner = strip_ws(std::string_view(line).substr(1, line.size() - 2));
        if (inner == "*") {
          // continue
        } else {
          // timestamps then tags: (?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+
          size_t p = 0;
          bool ok_ts = true;
          while (p < line.size() && line[p] == '[') {
            size_t q = p + 1;
            // digits 1-2, colon, 2 digits, ]
            size_t d1 = 0;
            while (q < line.size() && line[q] >= '0' && line[q] <= '9' && d1 < 3) {
              ++q; ++d1;
            }
            if (d1 < 1 || d1 > 2 || q >= line.size() || line[q] != ':') { ok_ts = false; break; }
            ++q;
            if (q + 2 >= line.size() || !(line[q] >= '0' && line[q] <= '9') ||
                !(line[q + 1] >= '0' && line[q + 1] <= '9') || line[q + 2] != ']') {
              ok_ts = false; break;
            }
            q += 3;
            while (q < line.size() && (line[q] == ' ' || line[q] == '\t')) ++q;
            p = q;
          }
          (void)ok_ts;
          // then one or more [tag] groups covering the rest
          size_t r = 0;
          bool ok = true, any = false;
          while (r < line.size()) {
            while (r < line.size() && (line[r] == ' ' || line[r] == '\t')) ++r;
            if (r >= line.size()) break;
            if (line[r] != '[') { ok = false; break; }
            size_t e = r + 1;
            while (e < line.size() && line[e] != ']') ++e;
            if (e >= line.size() || e == r + 1) { ok = false; break; }
            r = e + 1;
            any = true;
          }
          if (!(ok && any)) return false;
        }
      } else {
        return false;
      }
    }
    if (j >= text.size()) break;
    if (text[j] == '\r' && j + 1 < text.size() && text[j + 1] == '\n') i = j + 2;
    else i = j + 1;
  }
  return true;
}

std::string truncate_utf8_bytes(std::string s, size_t max_bytes) {
  size_t n = 0;
  for (size_t i = 0; i < s.size();) {
    unsigned char c = (unsigned char)s[i];
    size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : 4;
    if (i + len > s.size()) len = 1;
    if (n + len > max_bytes) break;
    n += len;
    i += len;
  }
  s.resize(n);
  return s;
}

// contract.prepare_user_prompt(caption, lyrics, strict=False)
std::string prepare_user_prompt(const std::string &caption, const std::string &lyrics,
                                bool &ok, std::string &err) {
  ok = true;
  std::string cap = lstrip_bom(caption);
  // lstrip then strip (lstrip_bom strips leading ws; strip trailing)
  auto isws = [](char c) { return c==' '||c=='\t'||c=='\n'||c=='\r'||c=='\f'||c=='\v'; };
  while (!cap.empty() && isws(cap.back())) cap.pop_back();
  if (cap.empty()) {
    ok = false; err = "LM caption cannot be empty"; return {};
  }
  std::string norm;
  {
    // strip BOM only at start
    size_t a = 0;
    if (lyrics.size() >= 3 && (unsigned char)lyrics[0] == 0xEF &&
        (unsigned char)lyrics[1] == 0xBB && (unsigned char)lyrics[2] == 0xBF) a = 3;
    std::string l = lyrics.substr(a);
    // normalize \r\n and \r to \n
    std::string n;
    n.reserve(l.size());
    for (size_t i = 0; i < l.size(); ++i) {
      if (l[i] == '\r') {
        n.push_back('\n');
        if (i + 1 < l.size() && l[i + 1] == '\n') ++i;
      } else n.push_back(l[i]);
    }
    // splitlines then strip each line then join
    bool trailing_nl = !n.empty() && n.back() == '\n';
    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos <= n.size()) {
      size_t e = n.find('\n', pos);
      if (e == std::string::npos) {
        if (pos < n.size() || !trailing_nl)
          lines.push_back(strip_ws(std::string_view(n).substr(pos)));
        break;
      }
      lines.push_back(strip_ws(std::string_view(n).substr(pos, e - pos)));
      if (e == n.size() - 1) break;  // splitlines drops final empty after trailing \n
      pos = e + 1;
    }
    // Python: "\n".join(line.strip() for line in value.splitlines())
    // splitlines() on "" yields []; our loop for empty n pushes "" -> handle
    if (n.empty()) lines.clear();
    for (size_t k = 0; k < lines.size(); ++k) {
      if (k) norm.push_back('\n');
      norm += lines[k];
    }
  }
  if (is_instrumental_lyric(norm)) norm = "[Instrumental]";
  std::string prompt = "# Caption\n" + cap + "\n\n# Lyric\n" + norm + "\n";
  if (prompt.size() > 4096) prompt = truncate_utf8_bytes(prompt, 4096);
  return prompt;
}

const char *kSystemPrompt =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
std::string build_chat_prompt(const std::string &user) {
  // system_prompt.rstrip() strips trailing whitespace/newlines
  std::string sys = kSystemPrompt;
  while (!sys.empty() && (sys.back()=='\n'||sys.back()=='\r'||sys.back()==' '||sys.back()=='\t'))
    sys.pop_back();
  return "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n" + user +
         "<|im_end|>\n<|im_start|>assistant\n";
}

std::string raw_decode(const sbv::Vocab &v, const std::vector<int32_t> &ids) {
  std::string out;
  for (int32_t t : ids) {
    if (t < 0 || t >= (int32_t)v.tokens.size()) continue;
    auto ty = v.type[t];
    if (ty == sbv::TokenType::Control || ty == sbv::TokenType::Unknown ||
        ty == sbv::TokenType::UserDefined || ty == sbv::TokenType::Unused)
      out += v.tokens[t];
    else
      out += sbv::token_piece(v, t);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Minimal YAML subset parser for the CoT metadata block
// ---------------------------------------------------------------------------

struct YamlVal {
  enum Kind { Null, Bool, Int, Double, String, List, Map } kind = Null;
  std::string s;
  double num = 0.0;
  bool b = false;
  std::vector<YamlVal> list;
  std::map<std::string, YamlVal> map;
};

bool parse_yaml_plain(const std::string &raw, YamlVal &out);

bool parse_yaml_flow_list(const std::string &s, YamlVal &out) {
  out = YamlVal();
  out.kind = YamlVal::List;
  std::string inner = strip_ws(std::string_view(s).substr(1, s.size() - 2));
  if (inner.empty()) return true;
  size_t pos = 0;
  while (pos <= inner.size()) {
    int depth = 0; char q = 0;
    size_t e = pos;
    for (; e < inner.size(); ++e) {
      char c = inner[e];
      if (q) {
        if (c == '\\' && q == '"') { ++e; continue; }
        if (c == q) q = 0;
        continue;
      }
      if (c == '"' || c == '\'') { q = c; continue; }
      if (c == '[' || c == '{') ++depth;
      else if (c == ']' || c == '}') --depth;
      else if (c == ',' && depth == 0) break;
    }
    std::string item = strip_ws(std::string_view(inner).substr(pos, e - pos));
    if (item.empty()) { /* trailing */ }
    else {
      YamlVal v;
      if (!parse_yaml_plain(item, v)) return false;
      out.list.push_back(std::move(v));
    }
    if (e >= inner.size()) break;
    pos = e + 1;
  }
  return true;
}

bool parse_yaml_flow_map(const std::string &s, YamlVal &out) {
  out = YamlVal();
  out.kind = YamlVal::Map;
  std::string inner = strip_ws(std::string_view(s).substr(1, s.size() - 2));
  if (inner.empty()) return true;
  size_t pos = 0;
  while (pos <= inner.size()) {
    int depth = 0; char q = 0;
    size_t e = pos;
    for (; e < inner.size(); ++e) {
      char c = inner[e];
      if (q) {
        if (c == '\\' && q == '"') { ++e; continue; }
        if (c == q) q = 0;
        continue;
      }
      if (c == '"' || c == '\'') { q = c; continue; }
      if (c == '[' || c == '{') ++depth;
      else if (c == ']' || c == '}') --depth;
      else if (c == ',' && depth == 0) break;
    }
    std::string item = strip_ws(std::string_view(inner).substr(pos, e - pos));
    if (!item.empty()) {
      size_t c = item.find(':');
      if (c == std::string::npos) return false;
      std::string k = strip_ws(std::string_view(item).substr(0, c));
      std::string val = strip_ws(std::string_view(item).substr(c + 1));
      if (k.size() >= 2 && ((k.front() == '"' && k.back() == '"') ||
                            (k.front() == '\'' && k.back() == '\''))) {
        YamlVal kv;
        if (!parse_yaml_plain(k, kv)) return false;
        k = kv.s;
      }
      YamlVal v;
      if (!parse_yaml_plain(val, v)) return false;
      out.map[k] = std::move(v);
    }
    if (e >= inner.size()) break;
    pos = e + 1;
  }
  return true;
}

bool parse_yaml_number(const std::string &s, YamlVal &out, bool &is_num) {
  is_num = false;
  if (s.empty()) return true;
  std::string t = s;
  std::string low = to_lower(t);
  if (low == ".inf" || low == "+.inf") { out.kind = YamlVal::Double; out.num = INFINITY; is_num = true; return true; }
  if (low == "-.inf") { out.kind = YamlVal::Double; out.num = -INFINITY; is_num = true; return true; }
  if (low == ".nan") { out.kind = YamlVal::Double; out.num = NAN; is_num = true; return true; }
  // integer
  size_t i = 0;
  if (t[i] == '+' || t[i] == '-') ++i;
  if (i >= t.size()) return false;
  bool digits = false, all_digits = true;
  for (size_t k = i; k < t.size(); ++k) {
    if (t[k] >= '0' && t[k] <= '9') digits = true;
    else { all_digits = false; break; }
  }
  if (all_digits && digits) {
    // strip '+'
    std::string u = t[0] == '+' ? t.substr(1) : t;
    errno = 0;
    char *end = nullptr;
    long long v = std::strtoll(u.c_str(), &end, 10);
    if (errno == 0 && end && *end == 0) {
      out.kind = YamlVal::Int; out.num = (double)v; out.s = u; is_num = true;
      // normalize -0? Python int str fine
      return true;
    }
  }
  // float: digits . digits, .digits, digits., exponent
  bool looks_float = t.find('.') != std::string::npos || low.find('e') != std::string::npos;
  if (!looks_float) return false;
  // validate characters
  for (char c : t) {
    if (!(c >= '0' && c <= '9') && c != '.' && c != 'e' && c != 'E' &&
        c != '+' && c != '-')
      return false;
  }
  char *end = nullptr;
  errno = 0;
  double v = std::strtod(t.c_str(), &end);
  if (end && *end == 0 && end != t.c_str()) {
    out.kind = YamlVal::Double; out.num = v; is_num = true;
    return true;
  }
  return false;
}

bool parse_yaml_plain(const std::string &raw, YamlVal &out) {
  std::string s = strip_ws(raw);
  out = YamlVal();
  if (s.empty()) { out.kind = YamlVal::Null; return true; }
  if (s[0] == '[') {
    if (s.back() != ']') return false;
    return parse_yaml_flow_list(s, out);
  }
  if (s[0] == '{') {
    if (s.back() != '}') return false;
    return parse_yaml_flow_map(s, out);
  }
  if (s[0] == '"' || s[0] == '\'') {
    char q = s[0];
    if (s.size() < 2 || s.back() != q) return false;
    std::string inner = s.substr(1, s.size() - 2);
    std::string r;
    if (q == '"') {
      for (size_t i = 0; i < inner.size(); ++i) {
        char c = inner[i];
        if (c == '\\' && i + 1 < inner.size()) {
          char n = inner[++i];
          switch (n) {
            case 'n': r.push_back('\n'); break;
            case 't': r.push_back('\t'); break;
            case 'r': r.push_back('\r'); break;
            case '"': r.push_back('"'); break;
            case '\\': r.push_back('\\'); break;
            case '/': r.push_back('/'); break;
            case '0': r.push_back('\0'); break;
            default: r.push_back(n); break;
          }
        } else r.push_back(c);
      }
    } else {
      for (size_t i = 0; i < inner.size(); ++i) {
        if (inner[i] == '\'' && i + 1 < inner.size() && inner[i + 1] == '\'') {
          r.push_back('\''); ++i;
        } else r.push_back(inner[i]);
      }
    }
    out.kind = YamlVal::String;
    out.s = r;
    return true;
  }
  // remove inline comment for plain scalars
  size_t cpos = std::string::npos;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '#' && (i == 0 || s[i - 1] == ' ' || s[i - 1] == '\t')) { cpos = i; break; }
  }
  if (cpos != std::string::npos) s = strip_ws(std::string_view(s).substr(0, cpos));
  if (s.empty()) { out.kind = YamlVal::Null; return true; }
  std::string low = to_lower(s);
  if (low == "null" || low == "~") { out.kind = YamlVal::Null; return true; }
  if (low == "true" || low == "yes" || low == "on") {
    out.kind = YamlVal::Bool; out.b = true; return true;
  }
  if (low == "false" || low == "no" || low == "off") {
    out.kind = YamlVal::Bool; out.b = false; return true;
  }
  bool is_num = false;
  if (parse_yaml_number(s, out, is_num) && is_num) return true;
  out = YamlVal();
  out.kind = YamlVal::String;
  out.s = s;
  return true;
}

std::string yaml_py_str(const YamlVal &v) {
  switch (v.kind) {
    case YamlVal::Null: return "None";
    case YamlVal::Bool: return v.b ? "True" : "False";
    case YamlVal::Int: return v.s;
    case YamlVal::Double: return format_py_float(v.num);
    case YamlVal::String: return v.s;
    case YamlVal::List: {
      std::string r = "[";
      for (size_t i = 0; i < v.list.size(); ++i) {
        if (i) r += ", ";
        r += yaml_py_str(v.list[i]);
      }
      return r + "]";
    }
    case YamlVal::Map: {
      std::string r = "{";
      bool first = true;
      for (auto &kv : v.map) {
        if (!first) r += ", ";
        first = false;
        r += "'" + kv.first + "': " + yaml_py_str(kv.second);
      }
      return r + "}";
    }
  }
  return "";
}

struct YamlLine {
  std::string raw;
  size_t indent;
  std::string trimmed;
};

std::vector<YamlLine> split_yaml_lines(const std::string &text) {
  std::vector<YamlLine> out;
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t e = text.find('\n', pos);
    std::string line = e == std::string::npos ? text.substr(pos)
                                              : text.substr(pos, e - pos);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t ind = 0;
    while (ind < line.size() && line[ind] == ' ') ++ind;
    out.push_back({line, ind, strip_ws(std::string_view(line).substr(ind))});
    if (e == std::string::npos) break;
    pos = e + 1;
  }
  return out;
}

bool parse_yaml_block(const std::vector<YamlLine> &lines, size_t &i, size_t indent,
                      YamlVal &out, std::string &err);

bool parse_yaml_block(const std::vector<YamlLine> &lines, size_t &i, size_t indent,
                      YamlVal &out, std::string &err) {
  // skip blank / comment lines
  while (i < lines.size() && (lines[i].trimmed.empty() || lines[i].trimmed[0] == '#'))
    ++i;
  if (i >= lines.size()) { out = YamlVal(); return true; }
  if (lines[i].indent < indent) { out = YamlVal(); return true; }
  const YamlLine &first = lines[i];
  bool is_seq = first.trimmed == "-" || first.trimmed.rfind("- ", 0) == 0;
  size_t base = first.indent;
  if (is_seq) {
    out = YamlVal();
    out.kind = YamlVal::List;
    while (i < lines.size()) {
      if (lines[i].trimmed.empty() || lines[i].trimmed[0] == '#') { ++i; continue; }
      if (lines[i].indent < base) break;
      if (lines[i].indent > base) { err = "unexpected indentation"; return false; }
      if (!(lines[i].trimmed == "-" || lines[i].trimmed.rfind("- ", 0) == 0)) break;
      std::string rest = lines[i].trimmed == "-" ? "" : strip_ws(std::string_view(lines[i].trimmed).substr(2));
      ++i;
      if (rest.empty()) {
        YamlVal item;
        if (!parse_yaml_block(lines, i, base + 1, item, err)) return false;
        out.list.push_back(std::move(item));
      } else {
        // nested inline mapping item ("- key: value") not needed; parse scalar
        YamlVal item;
        if (!parse_yaml_plain(rest, item)) { err = "bad sequence item"; return false; }
        out.list.push_back(std::move(item));
      }
    }
    return true;
  }
  out = YamlVal();
  out.kind = YamlVal::Map;
  while (i < lines.size()) {
    if (lines[i].trimmed.empty() || lines[i].trimmed[0] == '#') { ++i; continue; }
    if (lines[i].indent < base) break;
    if (lines[i].indent > base) { err = "unexpected indentation"; return false; }
    if (lines[i].trimmed.rfind("- ", 0) == 0 || lines[i].trimmed == "-") break;
    const std::string &line = lines[i].raw;
    size_t col = line.find(':', base);
    if (col == std::string::npos) { err = "expected key: value"; return false; }
    std::string key = strip_ws(std::string_view(line).substr(base, col - base));
    if (key.empty()) { err = "empty key"; return false; }
    // key must be simple; strip quotes if quoted
    if (key.size() >= 2 && ((key.front() == '"' && key.back() == '"') ||
                            (key.front() == '\'' && key.back() == '\''))) {
      YamlVal kv;
      if (!parse_yaml_plain(key, kv)) { err = "bad key"; return false; }
      key = kv.s;
    }
    ++i;
    std::string rest = col + 1 < line.size() ? strip_ws(std::string_view(line).substr(col + 1)) : "";
    // strip inline comment for structural checks only when rest is plain later
    YamlVal val;
    if (!rest.empty() && (rest[0] == '|' || rest[0] == '>')) {
      char style = rest[0];
      bool strip_nl = rest.find('-') != std::string::npos;
      bool keep_nl = rest.find('+') != std::string::npos;
      // collect block lines with indent > base (or blank)
      std::vector<std::string> blines;
      size_t block_indent = std::string::npos;
      while (i < lines.size()) {
        const YamlLine &l = lines[i];
        if (l.trimmed.empty()) {
          blines.push_back("");
          ++i;
          continue;
        }
        if (l.indent <= base) break;
        if (block_indent == std::string::npos) block_indent = l.indent;
        size_t cut = std::min(block_indent, l.raw.size());
        blines.push_back(l.raw.substr(cut));
        ++i;
      }
      while (!blines.empty() && blines.back().empty()) blines.pop_back();
      std::string content;
      if (style == '|') {
        for (size_t k = 0; k < blines.size(); ++k) {
          if (k) content.push_back('\n');
          content += blines[k];
        }
        if (!strip_nl) content.push_back('\n');
        if (keep_nl) content.push_back('\n');
      } else {
        // folded
        bool prev_empty = false;
        for (size_t k = 0; k < blines.size(); ++k) {
          if (blines[k].empty()) { content.push_back('\n'); prev_empty = true; }
          else {
            if (k && !prev_empty) content.push_back(' ');
            content += blines[k];
            prev_empty = false;
          }
        }
        if (!strip_nl) content.push_back('\n');
        if (keep_nl) content.push_back('\n');
      }
      val.kind = YamlVal::String;
      val.s = content;
    } else if (rest.empty()) {
      // nested block (or null)
      YamlVal nested;
      if (!parse_yaml_block(lines, i, base + 1, nested, err)) return false;
      val = std::move(nested);
    } else {
      if (!parse_yaml_plain(rest, val)) { err = "bad scalar"; return false; }
      // plain scalar continuation lines with greater indent
      if (val.kind == YamlVal::String) {
        while (i < lines.size()) {
          const YamlLine &l = lines[i];
          if (l.trimmed.empty()) break;
          if (l.indent <= base) break;
          if (l.trimmed.rfind("- ", 0) == 0) break;
          if (l.trimmed.find(": ") != std::string::npos) break;
          val.s += " " + l.trimmed;
          ++i;
        }
      }
    }
    out.map[key] = std::move(val);
  }
  return true;
}

bool parse_yaml_map(const std::string &text, YamlVal &out, std::string &err) {
  auto lines = split_yaml_lines(text);
  size_t i = 0;
  while (i < lines.size() && lines[i].trimmed.empty()) ++i;
  if (i >= lines.size()) {
    out = YamlVal();
    out.kind = YamlVal::Map;
    return true;
  }
  size_t base = lines[i].indent;
  if (!parse_yaml_block(lines, i, base, out, err)) return false;
  while (i < lines.size()) {
    if (!lines[i].trimmed.empty() && lines[i].trimmed[0] != '#') {
      err = "trailing content";
      return false;
    }
    ++i;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Original ACE-Music contract helpers
// ---------------------------------------------------------------------------

struct Meta {
  bool has_caption = false;
  std::string caption;
  YamlVal bpm, timesignature, keyscale, duration, language;
};

bool usable_caption(const YamlVal &v, std::string &out) {
  if (v.kind != YamlVal::String) return false;
  std::string t = strip_ws(v.s);
  if (t.empty()) return false;
  std::string low = to_lower(t);
  if (low == "n/a" || low == "none" || low == "null") return false;
  out = t;
  return true;
}

bool parse_cot_metadata(const std::string &cot, Meta &meta, std::string &err) {
  std::string body;
  {
    // remove all "<think>" and "</think>"
    size_t pos = 0;
    while (pos < cot.size()) {
      if (cot.compare(pos, 7, "<think>") == 0) { pos += 7; continue; }
      if (cot.compare(pos, 8, "</think>") == 0) { pos += 8; continue; }
      body.push_back(cot[pos++]);
    }
    body = strip_ws(body);
  }
  YamlVal root;
  std::string perr;
  if (!parse_yaml_map(body, root, perr)) {
    err = "CoT is not valid YAML: " + perr;
    return false;
  }
  if (root.kind != YamlVal::Map) {
    err = "CoT YAML is not a mapping";
    return false;
  }
  meta = Meta();
  auto get = [&](const char *k) -> const YamlVal * {
    auto it = root.map.find(k);
    return it == root.map.end() ? nullptr : &it->second;
  };
  if (auto *v = get("caption")) {
    std::string c;
    if (usable_caption(*v, c)) { meta.has_caption = true; meta.caption = c; }
  }
  auto skip = [](const YamlVal &v) {
    if (v.kind == YamlVal::Null) return true;
    if (v.kind == YamlVal::String && (v.s.empty() || v.s == "N/A")) return true;
    return false;
  };
  if (auto *v = get("bpm")) if (!skip(*v)) meta.bpm = *v;
  if (auto *v = get("timesignature")) if (!skip(*v)) {
    meta.timesignature = YamlVal(); meta.timesignature.kind = YamlVal::String;
    meta.timesignature.s = yaml_py_str(*v);
  }
  if (auto *v = get("keyscale")) if (!skip(*v)) meta.keyscale = *v;
  if (auto *v = get("duration")) if (!skip(*v)) meta.duration = *v;
  if (auto *v = get("language")) if (!skip(*v)) meta.language = *v;
  return true;
}

bool inferred_duration_seconds(const YamlVal &v, double &out, std::string &err) {
  if (v.kind == YamlVal::Null) {
    // Python float(None) raises TypeError -> caught as ValueError message here
    err = "CoT duration must be a finite number";
    return false;
  }
  if (v.kind == YamlVal::Bool) {
    err = "CoT duration must be a finite number";
    return false;
  }
  double d = 0;
  if (v.kind == YamlVal::Int || v.kind == YamlVal::Double) d = v.num;
  else if (v.kind == YamlVal::String) {
    try {
      std::string s = strip_ws(v.s);
      if (s.empty()) { err = "CoT duration must be a finite number"; return false; }
      size_t used = 0;
      d = std::stod(s, &used);
      if (used != s.size()) { err = "CoT duration must be a finite number"; return false; }
    } catch (...) { err = "CoT duration must be a finite number"; return false; }
  } else {
    err = "CoT duration must be a finite number";
    return false;
  }
  if (!std::isfinite(d)) { err = "CoT duration must be a finite number"; return false; }
  out = d;
  return true;
}

bool code_generation_budget(double d, int64_t &budget, std::string &err) {
  const int64_t kMax = 15000;
  if (!std::isfinite(d) || !(d > 0.0 && d <= 600.0)) {
    err = "duration_seconds must be a finite value in (0, 600]";
    return false;
  }
  int64_t b = (int64_t)std::floor(d * 25.0);
  if (b < 2) { err = "duration_seconds must allow at least one music-token pair"; return false; }
  if (b > kMax) { err = "duration_seconds exceeds the token budget"; return false; }
  budget = b;
  return true;
}

std::string rstrip_ws(const std::string &s) {
  size_t b = s.size();
  while (b > 0) {
    char c = s[b - 1];
    if (c==' '||c=='\t'||c=='\n'||c=='\r'||c=='\f'||c=='\v') --b;
    else break;
  }
  return s.substr(0, b);
}

bool replace_cot_field(const std::string &cot, const std::string &key,
                       const std::string &value, std::string &out,
                       std::string &err) {
  size_t start = cot.find("<think>");
  if (start == std::string::npos) { err = "CoT is not valid YAML: missing <think>"; return false; }
  start += 7;
  size_t end = cot.find("</think>", start);
  if (end == std::string::npos) { err = "CoT is not valid YAML: missing </think>"; return false; }
  size_t pos = start;
  int matches = 0;
  size_t mline_start = 0, mline_end = 0;
  while (pos < end) {
    size_t le = cot.find('\n', pos);
    if (le == std::string::npos || le > end) le = end;
    std::string line = cot.substr(pos, le - pos);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind(key + ":", 0) == 0 &&
        (line.size() == key.size() + 1 || line[key.size() + 1] == ' ' ||
         line[key.size() + 1] == '\t')) {
      ++matches;
      mline_start = pos;
      mline_end = le;
    }
    if (le >= end) break;
    pos = le + 1;
  }
  if (matches > 1) {
    err = "CoT YAML has duplicate " + key + " fields";
    return false;
  }
  if (matches == 0) {
    std::string prefix = rstrip_ws(cot.substr(0, end));
    out = prefix + "\n" + key + ": " + value + "\n" + cot.substr(end);
    return true;
  }
  out = cot.substr(0, mline_start) + key + ": " + value +
        cot.substr(mline_end);
  return true;
}

const char *kPlanFields[6] = {"bpm", "caption", "duration", "keyscale",
                              "language", "timesignature"};

bool given_plan_prefix(const std::string &text,
                       const std::vector<std::pair<std::string, std::string>> &given,
                       std::optional<std::string> &out) {
  struct Field { size_t start; std::string key; std::string value; };
  std::vector<Field> fields;
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t e = text.find('\n', pos);
    std::string line = e == std::string::npos ? text.substr(pos) : text.substr(pos, e - pos);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t c = line.find(':');
    if (c != std::string::npos && c > 0) {
      std::string key = line.substr(0, c);
      bool ok = true;
      for (char ch : key)
        if (!((ch >= 'a' && ch <= 'z') || ch == '_')) { ok = false; break; }
      if (ok) fields.push_back({pos, key, strip_ws(std::string_view(line).substr(c + 1))});
    }
    if (e == std::string::npos) break;
    pos = e + 1;
  }
  for (const char *pk : kPlanFields) {
    std::string key = pk;
    auto git = std::find_if(given.begin(), given.end(),
                            [&](auto &p) { return p.first == key; });
    if (git == given.end()) continue;
    const Field *written = nullptr;
    for (auto &f : fields)
      if (f.key == key) { written = &f; break; }
    if (written && written->value == git->second) continue;
    size_t cut;
    if (written) cut = written->start;
    else {
      size_t key_index = 0;
      for (int k = 0; k < 6; ++k)
        if (key == kPlanFields[k]) key_index = (size_t)k;
      bool found = false;
      size_t best = std::string::npos;
      for (auto &f : fields) {
        size_t fi = 100;
        for (int k = 0; k < 6; ++k)
          if (f.key == kPlanFields[k]) fi = (size_t)k;
        if (fi < 100 && fi > key_index) {
          best = std::min(best, f.start);
          found = true;
        }
      }
      if (found) cut = best;
      else {
        size_t t = text.find("</think>");
        cut = t == std::string::npos ? text.size() : t;
      }
    }
    out = text.substr(0, cut) + key + ": " + git->second + "\n";
    return true;
  }
  out.reset();
  return true;
}

// ---------------------------------------------------------------------------
// Condition formatting (conditions.py)
// ---------------------------------------------------------------------------

std::string meta_text(const YamlVal &v) {
  if (v.kind == YamlVal::Null) return "N/A";
  if (v.kind == YamlVal::Double && std::isnan(v.num)) return "N/A";
  std::string t = strip_ws(yaml_py_str(v));
  if (t.empty() || t == "-1" || t == "None" || t == "none" || t == "null" ||
      t == "N/A")
    return "N/A";
  return t;
}

std::string dit_language(const YamlVal &planned, const std::string &lyrics) {
  std::string words;
  // re.sub(r"\[[^\]]*\]", " ", lyrics)
  for (size_t i = 0; i < lyrics.size();) {
    if (lyrics[i] == '[') {
      size_t e = lyrics.find(']', i + 1);
      if (e != std::string::npos) {
        words.push_back(' ');
        i = e + 1;
        continue;
      }
    }
    words.push_back(lyrics[i++]);
  }
  if (strip_ws(words).empty()) return "zxx";
  std::string planned_str = planned.kind == YamlVal::Null ? "None" : yaml_py_str(planned);
  if (planned_str.empty()) planned_str = "None";
  size_t comma = planned_str.find(',');
  std::string first = strip_ws(std::string_view(planned_str).substr(0, comma));
  if (!first.empty() && first != "unknown" && first != "und" && first != "zxx" &&
      first != "None" && first != "none" && first != "null" && first != "N/A")
    return first;
  // py3langid fallback: English default.
  return "en";
}

std::string strip_all(std::string s, const std::string &needle) {
  if (needle.empty()) return s;
  std::string r;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t f = s.find(needle, pos);
    if (f == std::string::npos) { r += s.substr(pos); break; }
    r += s.substr(pos, f - pos);
    pos = f + needle.size();
  }
  return r;
}

void format_condition(const Meta &meta, const std::string &caption,
                      const std::string &lyrics, double duration_seconds,
                      std::string &prompt_text, std::string &lyric_text) {
  std::string ts = meta_text(meta.timesignature);
  if (ts != "N/A") {
    ts = strip_ws(strip_all(ts, "time signature"));
    if (ts.empty()) ts = "N/A";
  }
  auto ceil_str = [](double d) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.0f", std::ceil(d));
    return std::string(buf);
  };
  std::string metadata = "- bpm: " + meta_text(meta.bpm) + "\n" +
                         "- timesignature: " + ts + "\n" +
                         "- keyscale: " + meta_text(meta.keyscale) + "\n" +
                         "- duration: " + ceil_str(duration_seconds) + " seconds\n";
  const char *instr = "Generate audio semantic tokens based on the given conditions:";
  prompt_text = "# Instruction\n" + std::string(instr) + "\n\n# Caption\n" + caption +
                "\n\n# Metas\n" + metadata + "<|endoftext|>\n";
  std::string lang = dit_language(meta.language, lyrics);
  lyric_text = "# Languages\n" + lang + "\n\n# Lyric\n" + lyrics + "<|endoftext|>\n";
}

// ---------------------------------------------------------------------------
// Threefry2x32-20 noise (MLX) + float32 erfinv normal transform
// ---------------------------------------------------------------------------

double dit_erfinv(double x) {
  if (x == 0.0) return 0.0;
  double r;
  if (std::fabs(x) <= 0.7) {
    const double a[4] = {0.886226899, -1.645349621, 0.914624893, -0.140543331};
    const double b[4] = {-2.118377725, 1.442710462, -0.329097515, 0.012229801};
    double y = x * x;
    r = x * (((a[3] * y + a[2]) * y + a[1]) * y + a[0]) /
        ((((b[3] * y + b[2]) * y + b[1]) * y + b[0]) * y + 1.0);
  } else {
    const double c[4] = {-1.970840454, -1.624906493, 3.429567803, 1.641345311};
    const double d[2] = {3.543889200, 1.637067800};
    double z = std::sqrt(-std::log((1.0 - std::fabs(x)) / 2.0));
    r = (((c[3] * z + c[2]) * z + c[1]) * z + c[0]) /
        ((d[1] * z + d[0]) * z + 1.0);
    if (x < 0) r = -r;
  }
  const double kTwoOverSqrtPi = 2.0 / std::sqrt(3.14159265358979323846);
  for (int i = 0; i < 2; ++i) {
    double err = std::erf(r) - x;
    r -= err / (kTwoOverSqrtPi * std::exp(-r * r));
  }
  return r;
}

// First `frames` rows (each 128 floats) of MLX seeded_noise(WINDOW_FRAMES, seed).
std::vector<float> dit_seeded_noise(int frames, uint64_t seed) {
  const int rows = kWindowFrames;  // reference always generates a full window
  const size_t half = (size_t)rows * kLatentDim / 2;
  uint32_t key_hi = (uint32_t)((seed >> 32) & 0xFFFFFFFFull);
  uint32_t key_lo = (uint32_t)(seed & 0xFFFFFFFFull);
  uint32_t keys[3] = {key_hi, key_lo, (uint32_t)(key_hi ^ key_lo ^ 0x1BD11BDAu)};
  std::vector<uint32_t> left(half), right(half);
  for (size_t i = 0; i < half; ++i) {
    left[i] = (uint32_t)i + key_hi;
    right[i] = (uint32_t)(half + i) + key_lo;
  }
  static const int rotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
  for (int block = 0; block < 5; ++block) {
    for (int r = 0; r < 4; ++r) {
      int shift = rotations[block % 2][r];
      for (size_t i = 0; i < half; ++i) {
        left[i] += right[i];
        uint32_t rr = right[i];
        uint32_t rot = (rr << shift) | (rr >> (32 - shift));
        right[i] = left[i] ^ rot;
      }
    }
    uint32_t k1 = keys[(block + 1) % 3];
    uint32_t k2 = (uint32_t)(keys[(block + 2) % 3] + (uint32_t)block + 1u);
    for (size_t i = 0; i < half; ++i) {
      left[i] += k1;
      right[i] += k2;
    }
  }
  std::vector<float> out((size_t)frames * kLatentDim);
  const float upper = std::nextafter(1.0f, 0.0f);
  const float sqrt2 = std::sqrt(2.0f);
  const size_t total = (size_t)frames * kLatentDim;
  for (size_t idx = 0; idx < total; ++idx) {
    uint32_t u = idx < half ? left[idx] : right[idx - half];
    float f = (float)u * 5.9604644775390625e-08f;  // 2^-24? no: 2^-32
    // 2^-32 as float: 2.3283064365386963e-10f
    f = (float)u * 2.3283064365386963e-10f;
    if (f > upper) f = upper;
    f = f * 2.0f - upper;
    out[idx] = (float)(dit_erfinv((double)f) * (double)sqrt2);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Flow solver times + timeline + WAV/stream sinks
// ---------------------------------------------------------------------------

std::vector<float> flow_times(int intervals, float shift = 1.0f) {
  std::vector<float> u(intervals + 1);
  float step = (0.0f - 1.0f) / (float)intervals;
  int half = (intervals + 1) / 2;
  for (int i = 0; i <= intervals; ++i)
    u[i] = i < half ? 1.0f + step * (float)i : 0.0f - step * (float)(intervals - i);
  std::vector<float> times(intervals + 1);
  for (int i = 0; i <= intervals; ++i) {
    double x = (double)u[i];
    times[i] = (float)((double)shift * x / (1.0 + ((double)shift - 1.0) * x));
  }
  return times;
}

struct Window {
  int start = 0, end = 0, overlap = 0, redo = 0;
  bool final = false;
  int locked() const { return overlap - redo; }
  int64_t stable_pcm_end() const {
    int64_t stable_frames = final ? end : std::max(0, end - kContext);
    return stable_frames * kSamplesPerFrame;
  }
  int length() const { return end - start; }
};

struct Timeline {
  std::vector<float> latent;  // rows x kLatentDim
  int64_t committed = 0;
  std::vector<float> pending;  // stereo interleaved
  bool have_window = false;

  // std::optional<Window> next_window(int available, bool closed)
  bool next_window(int available, bool closed, Window &out) {
    int previous = (int)(latent.size() / kLatentDim);
    if (available <= previous) return false;
    int overlap = std::min(previous, kContext);
    int target = previous ? previous + kHop : kContext;
    if (!closed && available < target) return false;
    int end = std::min(available, target);
    int redo = std::min(overlap, kRedo);
    out.start = previous - overlap;
    out.end = end;
    out.overlap = overlap;
    out.redo = redo;
    out.final = closed && end == available;
    return true;
  }

  std::vector<float> reference(const Window &w) const {
    std::vector<float> ref((size_t)w.overlap * kLatentDim);
    if (w.overlap > 0)
      std::memcpy(ref.data(), latent.data() + (size_t)w.start * kLatentDim,
                  ref.size() * sizeof(float));
    return ref;
  }

  // Returns emitted interleaved samples via `emit(out, frames)`; pcm is
  // interleaved stereo starting at absolute sample pcm_start.
  bool accept(const Window &w, const std::vector<float> &win_latent,
              const std::vector<float> &pcm, int64_t pcm_start, int64_t codec_tail,
              std::string &err, std::vector<float> &emitted) {
    int previous = (int)(latent.size() / kLatentDim);
    if (previous != w.start + w.overlap) {
      err = "stale DiT window";
      return false;
    }
    int length = w.end - w.start;
    int64_t expected = (int64_t)length * kSamplesPerFrame - codec_tail;
    if (codec_tail != 0 && codec_tail != 480) { err = "invalid codec tail"; return false; }
    if (pcm_start < 0 || pcm_start > expected ||
        win_latent.size() != (size_t)length * kLatentDim ||
        pcm.size() != (size_t)(expected - pcm_start) * 2) {
      err = "invalid latent or decoded sample range";
      return false;
    }
    for (float v : win_latent) if (!std::isfinite(v)) { err = "non-finite latent"; return false; }
    for (float v : pcm) if (!std::isfinite(v)) { err = "non-finite PCM"; return false; }
    int locked = w.locked();
    if (locked > 0) {
      auto ref = reference(w);
      for (size_t i = 0; i < (size_t)locked * kLatentDim; ++i)
        if (win_latent[i] != ref[i]) { err = "locked prefix changed"; return false; }
    }
    int64_t offset = committed - (int64_t)w.start * kSamplesPerFrame - pcm_start;
    int64_t plen = (int64_t)pcm.size() / 2;
    if (offset < 0 || offset > plen) {
      err = "decoded window does not cover next PCM sample";
      return false;
    }
    std::vector<float> continuation(pcm.begin() + (size_t)offset * 2, pcm.end());
    int64_t clen = (int64_t)continuation.size() / 2;
    int64_t pending_frames = (int64_t)pending.size() / 2;
    int64_t fade = std::min(pending_frames, clen);
    if (fade > 0) {
      std::vector<float> weight(fade);
      if (fade == 1) weight[0] = 0.0f;  // np.linspace(0,1,1) = [0.]
      else {
        double delta = 1.0 / (double)(fade - 1);
        for (int64_t i = 0; i < fade; ++i) weight[i] = (float)((double)i * delta);
        weight[fade - 1] = 1.0f;
      }
      for (int64_t i = 0; i < fade; ++i) {
        float wgt = weight[i];
        for (int c = 0; c < 2; ++c) {
          size_t idx = (size_t)(i * 2 + c);
          continuation[idx] = (1.0f - wgt) * pending[idx] + wgt * continuation[idx];
        }
      }
    }
    int64_t count = std::min(clen, std::max<int64_t>(0, w.stable_pcm_end() - committed));
    emitted.assign(continuation.begin(), continuation.begin() + (size_t)count * 2);
    committed += count;
    pending.assign(continuation.begin() + (size_t)count * 2, continuation.end());
    // latent = concat(latent[:start], win_latent)
    std::vector<float> next((size_t)w.start * kLatentDim + win_latent.size());
    if (w.start > 0)
      std::memcpy(next.data(), latent.data(), (size_t)w.start * kLatentDim * sizeof(float));
    std::memcpy(next.data() + (size_t)w.start * kLatentDim, win_latent.data(),
                win_latent.size() * sizeof(float));
    latent.swap(next);
    return true;
  }

  void finish(std::string &, std::vector<float> &emitted) {
    emitted = pending;
    committed += (int64_t)pending.size() / 2;
    pending.clear();
  }
};

struct PcmSink {
  virtual ~PcmSink() = default;
  virtual bool emit(const float *stereo, size_t frames, std::string &err) = 0;
  virtual bool close(std::string &err) { (void)err; return true; }
};

struct StreamSink : PcmSink {
  boom_music_pcm_cb_t cb;
  void *user;
  StreamSink(boom_music_pcm_cb_t c, void *u) : cb(c), user(u) {}
  bool emit(const float *stereo, size_t frames, std::string &) override {
    if (cb && frames) cb(stereo, frames, user);
    return true;
  }
};

struct WavSink : PcmSink {
  std::ofstream out;
  std::string path;
  uint64_t expected_frames = 0;
  uint64_t written_frames = 0;
  bool failed = false;
  bool open(const std::string &p, uint64_t frames, std::string &err) {
    path = p;
    expected_frames = frames;
    uint64_t data_bytes = frames * 4ull;
    if (data_bytes > 0xFFFFFFFFull - 36ull) {
      err = "music wav: file too large for RIFF";
      return false;
    }
    out.open(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      err = "music wav: cannot open " + path;
      return false;
    }
    unsigned char h[44] = {0};
    uint32_t total = (uint32_t)(36ull + data_bytes);
    uint32_t data = (uint32_t)data_bytes;
    std::memcpy(h + 0, "RIFF", 4);
    std::memcpy(h + 4, &total, 4);
    std::memcpy(h + 8, "WAVE", 4);
    std::memcpy(h + 12, "fmt ", 4);
    uint32_t fmt_size = 16;
    uint16_t audio_fmt = 1, channels = 2, block_align = 4, bits = 16;
    uint32_t rate = kSampleRate, byte_rate = kSampleRate * 4;
    std::memcpy(h + 16, &fmt_size, 4);
    std::memcpy(h + 20, &audio_fmt, 2);
    std::memcpy(h + 22, &channels, 2);
    std::memcpy(h + 24, &rate, 4);
    std::memcpy(h + 28, &byte_rate, 4);
    std::memcpy(h + 32, &block_align, 2);
    std::memcpy(h + 34, &bits, 2);
    std::memcpy(h + 36, "data", 4);
    std::memcpy(h + 40, &data, 4);
    out.write((const char *)h, 44);
    if (!out) { err = "music wav: write failed for " + path; failed = true; return false; }
    return true;
  }
  bool emit(const float *stereo, size_t frames, std::string &err) override {
    if (failed) return false;
    if (written_frames + frames > expected_frames) {
      err = "music wav: sample count exceeds expected duration";
      failed = true;
      return false;
    }
    std::vector<int16_t> pcm(frames * 2);
    for (size_t i = 0; i < frames * 2; ++i) {
      float v = stereo[i];
      if (!std::isfinite(v)) v = 0.0f;
      if (v > 1.0f) v = 1.0f;
      if (v < -1.0f) v = -1.0f;
      long s = std::lrintf(v * 32767.0f);
      if (s > 32767) s = 32767;
      if (s < -32768) s = -32768;
      pcm[i] = (int16_t)s;
    }
    out.write((const char *)pcm.data(), (std::streamsize)(frames * 2 * sizeof(int16_t)));
    if (!out) { err = "music wav: write failed for " + path; failed = true; return false; }
    written_frames += frames;
    return true;
  }
  bool close(std::string &err) override {
    if (failed) return false;
    if (written_frames != expected_frames) {
      err = "music wav: short write for " + path;
      failed = true;
      return false;
    }
    out.flush();
    out.close();
    if (!out) { err = "music wav: short write for " + path; failed = true; return false; }
    return true;
  }
};

// ---------------------------------------------------------------------------
// Generic .def compile helpers + device memory tracking
// ---------------------------------------------------------------------------

struct WeightsHandle {
  boom_weights *p = nullptr;
  ~WeightsHandle() { boom_weights_free(p); }
  WeightsHandle() = default;
  WeightsHandle(const WeightsHandle &) = delete;
  WeightsHandle &operator=(const WeightsHandle &) = delete;
};
struct ExecHandle {
  boom_executable *p = nullptr;
  ~ExecHandle() { boom_executable_free(p); }
  ExecHandle() = default;
  ExecHandle(const ExecHandle &) = delete;
  ExecHandle &operator=(const ExecHandle &) = delete;
};
struct DocHandle {
  boom_document *p = nullptr;
  ~DocHandle() { boom_document_free(p); }
  DocHandle() = default;
  DocHandle(const DocHandle &) = delete;
  DocHandle &operator=(const DocHandle &) = delete;
};
struct StateStoreHandle {
  boom_state_store *p = nullptr;
  ~StateStoreHandle() { boom_state_store_free(p); }
  StateStoreHandle() = default;
  StateStoreHandle(const StateStoreHandle &) = delete;
  StateStoreHandle &operator=(const StateStoreHandle &) = delete;
};

struct MemTracker {
  uint64_t peak = 0;
  void observe(uint64_t bytes) {
    if (bytes > peak) peak = bytes;
  }
};

boom_status open_weights(const std::string &path, WeightsHandle &out,
                         boom_error **err) {
  boom_error *e = nullptr;
  boom_status st = boom_weights_open(path.c_str(), BOOM_WEIGHT_FORMAT_AUTO, 1,
                                     &out.p, &e);
  if (st != BOOM_OK) return fail_from(err, st, e, "music: cannot open weight store");
  return BOOM_OK;
}

boom_status compile_def_inference(const unsigned char *def, size_t def_len,
                                  const char *map_text, size_t map_len,
                                  const std::string &overrides,
                                  boom_weights *weights, ExecHandle &out,
                                  boom_error **err) {
  DocHandle doc;
  boom_error *e = nullptr;
  boom_status st = boom_model_def_expand(
      (const char *)def, def_len, map_text, map_len,
      overrides.empty() ? nullptr : overrides.c_str(), &doc.p, &e);
  if (st != BOOM_OK) return fail_from(err, st, e, "music: model_def expand failed");
  st = boom_compile_device_ex(doc.p, 1, &out.p, &e);
  if (st != BOOM_OK) return fail_from(err, st, e, "music: device compile failed");
  if (doc.p) { boom_document_free(doc.p); doc.p = nullptr; }
  st = boom_executable_set_capture(out.p, 1, &e);
  if (st != BOOM_OK) return fail_from(err, st, e, "music: set_capture failed");
  st = boom_executable_bind_weights(out.p, weights, &e);
  if (st != BOOM_OK) return fail_from(err, st, e, "music: bind_weights failed");
  return BOOM_OK;
}

std::vector<int32_t> tokenize_text(const sbv::Vocab &v, const std::string &text) {
  return sbv::tokenize(v, text, true, false);
}

void observe_exec_mem(const boom_executable *exe, uint64_t extra, MemTracker *mem) {
  if (!mem) return;
  boom_memory_stats ms{};
  if (boom_executable_memory_stats(exe, &ms, nullptr) == BOOM_OK) {
    mem->observe(ms.total_bytes + extra);
  }
  if (extra) mem->observe(extra);
}

// ---------------------------------------------------------------------------
// Language model engine (looped transformer graph with device state store)
// ---------------------------------------------------------------------------

// Context width for the looped transformer. The KV caches are
// 4 * 2 * W * 1024 FP32 bytes (805 MiB at W=24576) and are attended over in
// full on every token, so the width is sized to the request: 25 Hz music
// tokens plus prompt/plan headroom. Rounded up to 8192 / 24576 when a request
// needs more than the duration-derived width.
static int64_t choose_lm_width(double duration_sec, int64_t required_tokens) {
  // 25 Hz music tokens + prompt/plan headroom (~600 tokens)
  int64_t width = kLmWidth;
  if (duration_sec <= 30.0) width = 2048;
  else if (duration_sec <= 120.0) width = 4096;
  else if (duration_sec <= 240.0) width = 8192;
  if (required_tokens > width)
    width = required_tokens <= 8192 ? 8192 : 24576;
  if (width > kLmWidth) width = kLmWidth;
  return width;
}

struct LmEngine {
  StateStoreHandle store;
  WeightsHandle weights;
  ExecHandle exe;
  ExecHandle exe_prefill;  // lm_prefill.def: same body, no LM-head gemm
  int passes = 2;
  int64_t lm_width = kLmWidth;
  int64_t next_pos = 0;
  std::vector<float> mask;
  std::vector<float> zeros;
  std::vector<size_t> state_bytes;
  uint64_t store_bytes = 0;
  MemTracker *mem = nullptr;

  static constexpr int kNumStates = 9;
  static constexpr const char *kNames[kNumStates] = {
      "g_pre", "c_pre", "kv_pre", "g_core", "c_core",
      "kv_core", "g_suf", "c_suf", "kv_suf"};

  void add_state(const std::vector<int64_t> &shape, size_t index,
                 boom_error **err, boom_status &st) {
    if (st != BOOM_OK) return;
    boom_error *e = nullptr;
    st = boom_state_store_add(store.p, kNames[index], shape.data(), shape.size(), &e);
    if (st != BOOM_OK) { fail_from(err, st, e, "music: state store add failed"); return; }
    uint64_t count = 1;
    for (int64_t d : shape) count *= (uint64_t)d;
    state_bytes[index] = (size_t)count * sizeof(float);
  }

  boom_status init(const std::string &model_dir, int loop_passes,
                   double duration_sec, int64_t required_tokens,
                   MemTracker *mem_tracker, boom_error **err) {
    mem = mem_tracker;
    passes = loop_passes;
    lm_width = choose_lm_width(duration_sec, required_tokens);
    std::string path = model_dir + "/lm.safetensors";
    boom_status st = open_weights(path, weights, err);
    if (st != BOOM_OK) return st;
    std::string overrides = "((W " + std::to_string(lm_width) + ") (R " +
                            std::to_string(passes) + "))";
    st = compile_def_inference(emb::kLmDef, emb::kLmDefSize,
                               (const char *)emb::kWeightsMap, emb::kWeightsMapSize,
                               overrides, weights.p, exe, err);
    if (st != BOOM_OK) return st;
    st = compile_def_inference(emb::kLmPrefillDef, emb::kLmPrefillDefSize,
                               (const char *)emb::kWeightsMap, emb::kWeightsMapSize,
                               overrides, weights.p, exe_prefill, err);
    if (st != BOOM_OK) return st;
    size_t nin = 0, nout = 0;
    boom_input_count(exe.p, &nin);
    boom_output_count(exe.p, &nout);
    if (nin != 14 || nout != 10)
      return fail_binding(err, "music: lm graph interface mismatch");
    size_t nin_p = 0, nout_p = 0;
    boom_input_count(exe_prefill.p, &nin_p);
    boom_output_count(exe_prefill.p, &nout_p);
    if (nin_p != 14 || nout_p != (size_t)kNumStates)
      return fail_binding(err, "music: lm prefill graph interface mismatch");
    boom_error *e = nullptr;
    st = boom_state_store_create(&store.p, &e);
    if (st != BOOM_OK) return fail_from(err, st, e, "music: state store create failed");
    state_bytes.assign(kNumStates, 0);
    const int64_t R = passes;
    const int64_t W = lm_width;
    add_state({6, 16, 128, 128}, 0, err, st);
    add_state({6, 1, 6144, 3}, 1, err, st);
    add_state({2, W, 1024}, 2, err, st);
    add_state({R, 6, 16, 128, 128}, 3, err, st);
    add_state({R, 6, 1, 6144, 3}, 4, err, st);
    add_state({R, 2, W, 1024}, 5, err, st);
    add_state({6, 16, 128, 128}, 6, err, st);
    add_state({6, 1, 6144, 3}, 7, err, st);
    add_state({2, W, 1024}, 8, err, st);
    if (st != BOOM_OK) return st;
    for (int i = 0; i < kNumStates; ++i) {
      st = boom_executable_bind_input_state(exe.p, (size_t)(5 + i), store.p,
                                            kNames[i], &e);
      if (st != BOOM_OK) return fail_from(err, st, e, "music: lm bind input state failed");
      st = boom_executable_bind_output_state(exe.p, (size_t)(1 + i), store.p,
                                             kNames[i], &e);
      if (st != BOOM_OK) return fail_from(err, st, e, "music: lm bind output state failed");
      st = boom_executable_bind_input_state(exe_prefill.p, (size_t)(5 + i),
                                            store.p, kNames[i], &e);
      if (st != BOOM_OK)
        return fail_from(err, st, e, "music: lm prefill bind input state failed");
      st = boom_executable_bind_output_state(exe_prefill.p, (size_t)i, store.p,
                                             kNames[i], &e);
      if (st != BOOM_OK)
        return fail_from(err, st, e, "music: lm prefill bind output state failed");
    }
    st = boom_state_store_device_bytes(store.p, &store_bytes, &e);
    if (st != BOOM_OK) return fail_from(err, st, e, "music: state store size failed");
    size_t max_bytes = 0;
    for (size_t b : state_bytes) max_bytes = std::max(max_bytes, b);
    zeros.assign(max_bytes / sizeof(float), 0.0f);
    mask.assign((size_t)lm_width, kNegInf);
    next_pos = 0;
    // Both graphs share the weight store's device buffers; the peak is the
    // larger of the two (the prefill graph drops the LM-head gemm).
    observe_exec_mem(exe.p, 0, mem);
    return BOOM_OK;
  }

  boom_status reset(boom_error **err) {
    std::fill(mask.begin(), mask.end(), kNegInf);
    next_pos = 0;
    boom_error *e = nullptr;
    for (int i = 0; i < kNumStates; ++i) {
      boom_status st = boom_state_store_write(store.p, kNames[i], zeros.data(),
                                              state_bytes[i], &e);
      if (st != BOOM_OK)
        return fail_from(err, st, e, "music: state store reset failed");
    }
    return BOOM_OK;
  }

  boom_status step_graph(ExecHandle &graph, int32_t token,
                         std::vector<float> *logits, boom_error **err) {
    int32_t tok = token;
    int32_t pos = (int32_t)next_pos;
    float cosine[32], sine[32];
    for (int j = 0; j < 32; ++j) {
      double inv = std::pow(1e7, -(double)j / 32.0);
      double ang = (double)pos * inv;
      cosine[j] = (float)std::cos(ang);
      sine[j] = (float)std::sin(ang);
    }
    if (next_pos < lm_width)
      mask[(size_t)(lm_width - 1 - next_pos)] = 0.0f;
    const void *inputs[14] = {nullptr};
    size_t lens[14] = {0};
    inputs[0] = &tok;
    lens[0] = sizeof(int32_t);
    inputs[1] = &pos;
    lens[1] = sizeof(int32_t);
    inputs[2] = cosine;
    lens[2] = sizeof(cosine);
    inputs[3] = sine;
    lens[3] = sizeof(sine);
    inputs[4] = mask.data();
    lens[4] = mask.size() * sizeof(float);
    for (int i = 0; i < kNumStates; ++i) {
      inputs[5 + i] = nullptr;
      lens[5 + i] = state_bytes[i];
    }
    std::vector<float> out_logits;
    size_t out_indices[1] = {0};
    void *outputs[1] = {nullptr};
    size_t caps[1] = {0};
    size_t out_lens[1] = {0};
    size_t nout = 0;
    if (logits) {
      out_logits.assign((size_t)kLmVocab, 0.0f);
      outputs[0] = out_logits.data();
      caps[0] = out_logits.size() * sizeof(float);
      nout = 1;
    }
    boom_error *e = nullptr;
    boom_status st = boom_run_resident(
        graph.p, inputs, lens, 14, out_indices, nout, outputs, caps, out_lens,
        &e);
    if (st != BOOM_OK) return fail_from(err, st, e, "music: lm graph run failed");
    if (logits) logits->swap(out_logits);
    next_pos++;
    observe_exec_mem(graph.p, 0, mem);
    return BOOM_OK;
  }

  boom_status feed(int32_t token, std::vector<float> &logits,
                   boom_error **err) {
    return step_graph(exe, token, &logits, err);
  }

  // Prefill / prompt token whose logits are discarded: runs the body without
  // the LM-head gemm and copies no logits.
  boom_status feed_no_logits(int32_t token, boom_error **err) {
    return step_graph(exe_prefill, token, nullptr, err);
  }

  boom_status prefill(const std::vector<int32_t> &ids,
                      std::vector<float> &logits, boom_error **err) {
    for (size_t i = 0; i < ids.size(); ++i) {
      boom_status st = (i + 1 < ids.size())
                           ? feed_no_logits(ids[i], err)
                           : feed(ids[i], logits, err);
      if (st != BOOM_OK) return st;
    }
    return BOOM_OK;
  }
};

constexpr const char *LmEngine::kNames[LmEngine::kNumStates];

// ---------------------------------------------------------------------------
// Stage vocabulary + exact reference sampler (window penalty + top-k/top-p)
// ---------------------------------------------------------------------------

struct StageVocab {
  std::vector<int32_t> ids;
  std::vector<int32_t> to_index;  // token id -> stage index (-1 absent)
  void build_plan() {
    ids.resize((size_t)kFirstMusicToken);
    for (int32_t i = 0; i < kFirstMusicToken; ++i) ids[(size_t)i] = i;
    to_index.assign((size_t)kLmVocab, -1);
    for (size_t i = 0; i < ids.size(); ++i) to_index[(size_t)ids[i]] = (int32_t)i;
  }
  void build_music() {
    ids.clear();
    ids.push_back(kEosToken);
    ids.push_back(kImEndToken);
    for (int32_t t = kFirstMusicToken; t <= kLastMusicToken; ++t) ids.push_back(t);
    to_index.assign((size_t)kLmVocab, -1);
    for (size_t i = 0; i < ids.size(); ++i) to_index[(size_t)ids[i]] = (int32_t)i;
  }
};

void softmax_scores(std::vector<float> &scores, float temperature) {
  float mx = scores.empty() ? 0.0f : scores[0];
  for (float v : scores) mx = std::max(mx, v);
  double sum = 0.0;
  float inv_t = 1.0f / temperature;
  for (float &v : scores) {
    float e = std::exp((v - mx) * inv_t);
    v = e;
    sum += (double)e;
  }
  if (sum <= 0.0 || !std::isfinite(sum)) {
    float inv = scores.empty() ? 0.0f : 1.0f / (float)scores.size();
    for (float &v : scores) v = inv;
    return;
  }
  for (float &v : scores) v = (float)((double)v / sum);
}

// `probs` are indexed by stage vocabulary position in ascending token-id order.
int32_t truncate_and_sample(const std::vector<float> &probs,
                            const std::vector<int32_t> &ids, float top_p,
                            int top_k, SplitMix64 &rng) {
  size_t n = probs.size();
  std::vector<std::pair<float, int32_t>> top;
  top.reserve(n);
  for (size_t i = 0; i < n; ++i) top.push_back({probs[i], (int32_t)i});
  bool limited = top_k > 0 && (size_t)top_k < n;
  auto cmp = [](const std::pair<float, int32_t> &a,
                const std::pair<float, int32_t> &b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  };
  if (limited) {
    std::partial_sort(top.begin(), top.begin() + top_k, top.end(), cmp);
    top.resize((size_t)top_k);
  } else {
    std::sort(top.begin(), top.end(), cmp);
  }
  double sum_ordered = 0.0;
  for (auto &pr : top) sum_ordered += (double)pr.first;
  size_t taken = 0;
  if (top_p < 1.0f) {
    double before = 0.0;
    double threshold = (double)top_p * sum_ordered;
    for (size_t i = 0; i < top.size(); ++i) {
      if (before < threshold) {
        taken = i + 1;
        before += (double)top[i].first;
      } else {
        break;
      }
    }
  } else {
    taken = top.size();
  }
  float cutoff = taken ? top[taken - 1].first : 0.0f;
  size_t greater = 0;
  for (size_t i = 0; i < taken; ++i)
    if (top[i].first > cutoff) ++greater;
  size_t budget = taken - greater;
  double mass = 0.0;
  for (size_t i = 0; i < taken; ++i) mass += (double)top[i].first;
  double denom = std::max(mass, 1e-12);
  std::vector<float> keep(n, 0.0f);
  size_t tied_rank = 0;
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    float p = probs[i];
    bool want = false;
    if (p > cutoff) {
      want = true;
    } else if (p == cutoff) {
      ++tied_rank;
      want = tied_rank <= budget;
    }
    if (want) {
      float q = (float)((double)p / denom);
      keep[i] = q;
      total += (double)q;
    }
  }
  // Draw u in [0,1) from the SplitMix64 stream.
  double u = (double)(rng.next() >> 11) * (1.0 / 9007199254740992.0);
  double target = u * total;
  double acc = 0.0;
  int32_t chosen = -1;
  for (size_t i = 0; i < n; ++i) {
    if (keep[i] <= 0.0f) continue;
    chosen = (int32_t)i;
    acc += (double)keep[i];
    if (acc > target) break;
  }
  if (chosen < 0) {
    for (size_t i = 0; i < n; ++i)
      if (keep[i] > 0.0f) chosen = (int32_t)i;
  }
  return ids[(size_t)chosen];
}

int32_t sample_token(const std::vector<float> &logits,
                     const StageVocab &vocab,
                     const std::vector<int32_t> &history, int penalty_window,
                     float penalty, float temperature, int top_k, float top_p,
                     SplitMix64 &rng) {
  std::vector<float> scores(vocab.ids.size());
  for (size_t i = 0; i < vocab.ids.size(); ++i)
    scores[i] = logits[(size_t)vocab.ids[i]];
  if (penalty != 1.0f && penalty_window > 0 && !history.empty()) {
    size_t begin = history.size() > (size_t)penalty_window
                       ? history.size() - (size_t)penalty_window
                       : 0;
    std::unordered_map<int32_t, int> counts;
    for (size_t i = begin; i < history.size(); ++i) counts[history[i]]++;
    for (auto &kv : counts) {
      if (kv.first < 0 || kv.first >= kLmVocab) continue;
      int32_t idx = vocab.to_index[(size_t)kv.first];
      if (idx < 0) continue;
      float factor = std::pow(penalty, (float)kv.second);
      float v = scores[(size_t)idx];
      scores[(size_t)idx] = v < 0.0f ? v * factor : v / factor;
    }
  }
  softmax_scores(scores, temperature);
  return truncate_and_sample(scores, vocab.ids, top_p, top_k, rng);
}

// ---------------------------------------------------------------------------
// Plan stage
// ---------------------------------------------------------------------------

struct PlanSample {
  std::vector<int32_t> ids;
  bool has_marker = false;
  int32_t stop_token = -1;
  bool exhausted = false;
};

boom_status lm_sample_plan(LmEngine &eng, const sbv::Vocab &vocab,
                           const std::vector<int32_t> &prefix,
                           const std::vector<int32_t> &init_ids,
                           uint64_t seed, int limit, PlanSample &out,
                           boom_error **err) {
  out = PlanSample{};
  out.ids = init_ids;
  boom_status st = eng.reset(err);
  if (st != BOOM_OK) return st;
  std::vector<int32_t> all = prefix;
  all.insert(all.end(), init_ids.begin(), init_ids.end());
  if (all.empty()) return fail_runtime(err, "music: empty plan prompt");
  std::vector<float> logits;
  st = eng.prefill(all, logits, err);
  if (st != BOOM_OK) return st;
  StageVocab vocab_plan;
  vocab_plan.build_plan();
  SplitMix64 rng(seed);
  while (true) {
    int64_t remaining = std::min(
        (int64_t)limit - (int64_t)out.ids.size(),
        eng.lm_width - (int64_t)(prefix.size() + out.ids.size()));
    if (remaining <= 0) {
      out.exhausted = true;
      break;
    }
    int32_t token = sample_token(logits, vocab_plan, {}, 0, 1.0f, 1.0f, 30,
                                 0.9f, rng);
    out.ids.push_back(token);
    std::string decoded = raw_decode(vocab, out.ids);
    if (decoded.find("</think>") != std::string::npos) {
      out.has_marker = true;
      break;
    }
    if (token == kEosToken || token == kImEndToken) {
      out.stop_token = token;
      break;
    }
    st = eng.feed(token, logits, err);
    if (st != BOOM_OK) return st;
  }
  return BOOM_OK;
}

struct PlanResult {
  std::string chat;
  std::string plan;
  Meta meta;
  double duration_seconds = 30.72;
  std::string condition_prompt;  // caption
  std::string condition_lyrics;
  std::string cond_prompt_text;
  std::string cond_lyric_text;
};

boom_status build_plan(LmEngine &eng, const sbv::Vocab &vocab,
                       const MusicRequest &req, PlanResult &out,
                       boom_error **err) {
  bool ok = false;
  std::string perr;
  std::string user = prepare_user_prompt(req.prompt, req.lyrics, ok, perr);
  if (!ok) return fail_runtime(err, "music: " + perr);
  std::string chat = build_chat_prompt(
      user + "\n\n# Reference\nnone\nuse_abc: false");
  std::vector<int32_t> prefix = tokenize_text(vocab, chat);
  double given_duration = std::min(req.duration_sec + 0.0, 600.0);
  std::vector<std::pair<std::string, std::string>> given = {
      {"duration", format_g15(given_duration)}};
  const uint64_t seed = (uint64_t)req.seed;
  std::vector<int32_t> state_ids;
  int attempt = 0;
  int plan_corrections = 0;
  while (true) {
    uint64_t sample_seed = seed + (uint64_t)attempt * 1000003ull;
    PlanSample sample;
    boom_status st = lm_sample_plan(eng, vocab, prefix, state_ids, sample_seed,
                                    kPlanLimit, sample, err);
    if (st != BOOM_OK) return st;
    state_ids = sample.ids;
    if (sample.stop_token == kThinkCloseToken &&
        (state_ids.empty() || state_ids.back() != kThinkCloseToken))
      state_ids.push_back(kThinkCloseToken);
    std::string decoded = raw_decode(vocab, state_ids);
    std::string plan;
    bool complete = false;
    {
      size_t pos = decoded.find("</think>");
      if (pos != std::string::npos) {
        plan = decoded.substr(0, pos + 8);
        complete = true;
      } else {
        plan = decoded;
      }
    }
    bool retry = false;
    std::string failure;
    if (!complete) {
      retry = true;
      failure = "The language model did not close the plan";
    } else {
      std::optional<std::string> forced;
      given_plan_prefix(plan, given, forced);
      if (forced.has_value()) {
        plan_corrections++;
        if (plan_corrections > (int)given.size())
          return fail_runtime(err,
                              "music: The model did not retain the requested plan fields");
        state_ids = tokenize_text(vocab, *forced);
        continue;
      }
      Meta meta;
      if (!parse_cot_metadata(plan, meta, failure)) {
        retry = true;
      } else {
        double duration = 0.0;
        if (!inferred_duration_seconds(meta.duration, duration, failure)) {
          retry = true;
        } else {
          duration = std::min(duration, 600.0);
          double current = 0.0;
          inferred_duration_seconds(meta.duration, current, failure);
          if (duration != current) {
            std::string replaced;
            if (!replace_cot_field(plan, "duration", format_g15(duration),
                                   replaced, failure)) {
              retry = true;
            } else {
              plan = replaced;
              if (!parse_cot_metadata(plan, meta, failure)) retry = true;
            }
          }
          if (!retry) {
            out.chat = chat;
            out.plan = plan;
            out.meta = meta;
            out.duration_seconds = duration;
            out.condition_prompt = meta.has_caption ? meta.caption : req.prompt;
            out.condition_lyrics = req.lyrics;
            format_condition(meta, out.condition_prompt, out.condition_lyrics,
                             duration, out.cond_prompt_text, out.cond_lyric_text);
            return BOOM_OK;
          }
        }
      }
    }
    if (retry) {
      attempt++;
      if (attempt >= 5) return fail_runtime(err, "music: " + failure);
      plan_corrections = 0;
      state_ids.clear();
      continue;
    }
  }
}

// ---------------------------------------------------------------------------
// Music token stage (repeat guard + recoveries)
// ---------------------------------------------------------------------------

boom_status lm_music_stage(LmEngine &eng, const sbv::Vocab &vocab,
                           const std::string &chat, const std::string &plan,
                           int64_t budget, int64_t seed,
                           std::vector<int32_t> &music_tokens,
                           boom_error **err) {
  std::string prefix_text = chat + plan + "\n\n";
  std::vector<int32_t> prefix = tokenize_text(vocab, prefix_text);
  StageVocab stage;
  stage.build_music();
  std::vector<int32_t> state_ids;
  music_tokens.clear();
  int recoveries = 0;
  const int repeat_limit = 16;
  while (true) {
    bool ended_before = !state_ids.empty() &&
                        (state_ids.back() == kEosToken ||
                         state_ids.back() == kImEndToken);
    if (!ended_before) {
      boom_status st = eng.reset(err);
      if (st != BOOM_OK) return st;
      std::vector<int32_t> all = prefix;
      all.insert(all.end(), state_ids.begin(), state_ids.end());
      if (all.empty()) return fail_runtime(err, "music: empty music prompt");
      std::vector<float> logits;
      st = eng.prefill(all, logits, err);
      if (st != BOOM_OK) return st;
      uint64_t sample_seed = (uint64_t)(seed + 1 + recoveries);
      SplitMix64 rng(sample_seed);
      size_t emitted = state_ids.size();
      std::vector<int32_t> held;
      bool tripped = false;
      while (true) {
        int64_t remaining = std::min(
            budget - (int64_t)state_ids.size(),
            eng.lm_width - (int64_t)(prefix.size() + state_ids.size()));
        if (remaining <= 0) break;
        int32_t token = sample_token(logits, stage, state_ids, 50, 1.2f, 1.0f,
                                     100, 0.95f, rng);
        state_ids.push_back(token);
        if (token >= kFirstMusicToken && token <= kLastMusicToken)
          music_tokens.push_back(token - kFirstMusicToken);
        if (!held.empty() && token != held.back()) {
          emitted += held.size();
          held.clear();
        }
        held.push_back(token);
        if ((int)held.size() >= repeat_limit) {
          tripped = true;
          break;
        }
        if (token == kEosToken || token == kImEndToken) break;
        st = eng.feed(token, logits, err);
        if (st != BOOM_OK) return st;
      }
      if (tripped) {
        std::vector<int32_t> dropped(state_ids.begin() + (long)emitted, state_ids.end());
        int codes = 0;
        for (int32_t t : dropped)
          if (t >= kFirstMusicToken && t <= kLastMusicToken) ++codes;
        state_ids.resize(emitted);
        if (codes > 0) music_tokens.resize(music_tokens.size() - (size_t)codes);
        int32_t tok = held.back();
        int cnt = (int)held.size();
        std::string message =
            "The language model wrote token " + std::to_string(tok) + " " +
            std::to_string(cnt) + " times in a row after " +
            std::to_string(state_ids.size()) + " music-stage tokens";
        if (recoveries >= 3)
          return fail_runtime(err, "music: " + message +
                                       ", " + std::to_string(recoveries + 1) +
                                       " times in this song. Restarting the music stage did not help");
        recoveries++;
        continue;
      }
    }
    if (music_tokens.empty())
      return fail_runtime(err, "music: The language model emitted no music tokens");
    return BOOM_OK;
  }
}

// ---------------------------------------------------------------------------
// Flow-matching DiT stage (declarative dit.def graph)
// ---------------------------------------------------------------------------

struct DitEngine {
  WeightsHandle weights;
  ExecHandle exe;
  int last_A = -1;
  int steps = 16;
  MusicOdeSolver solver = MusicOdeSolver::Midpoint;
  MemTracker *mem = nullptr;

  int P = 0, L = 0;
  std::vector<int32_t> prompt_ids, lyric_ids;
  std::vector<float> pmask, lmask, pcos, psin, lcos, lsin;
  std::vector<float> silence;  // first kWindowFrames rows of silence_latents[0]

  static void rope_table(int rows, std::vector<float> &cosine,
                         std::vector<float> &sine) {
    cosine.resize((size_t)rows * 32);
    sine.resize((size_t)rows * 32);
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < 32; ++j) {
        double inv = std::pow(1e7, -(double)j / 32.0);
        double ang = (double)i * inv;
        cosine[(size_t)i * 32 + j] = (float)std::cos(ang);
        sine[(size_t)i * 32 + j] = (float)std::sin(ang);
      }
    }
  }

  static void causal_mask(int rows, std::vector<float> &mask) {
    mask.assign((size_t)rows * rows, kNegInf);
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j <= i; ++j) mask[(size_t)i * rows + j] = 0.0f;
  }

  boom_status init(const std::string &model_dir, const MusicRequest &req,
                   int song_steps, MusicOdeSolver ode, const PlanResult &plan,
                   const sbv::Vocab &dit_vocab, MemTracker *mem_tracker,
                   boom_error **err) {
    (void)req;
    mem = mem_tracker;
    steps = song_steps;
    solver = ode;
    boom_status st = open_weights(model_dir + "/dit.safetensors", weights, err);
    if (st != BOOM_OK) return st;

    const void *sil = nullptr;
    uint64_t sil_bytes = 0;
    boom_error *e = nullptr;
    st = boom_weights_data_f32(weights.p, "silence_latents", &sil, &sil_bytes, &e);
    if (st != BOOM_OK)
      return fail_from(err, st, e, "music: cannot read silence_latents");
    if (sil_bytes < (uint64_t)kWindowFrames * kLatentDim * sizeof(float))
      return fail_weight(err, "music: silence_latents is too small");
    silence.assign((const float *)sil,
                   (const float *)sil + (size_t)kWindowFrames * kLatentDim);

    prompt_ids = tokenize_text(dit_vocab, plan.cond_prompt_text);
    if (prompt_ids.size() > 512) prompt_ids.resize(512);
    lyric_ids = tokenize_text(dit_vocab, plan.cond_lyric_text);
    if (lyric_ids.size() > 2048) lyric_ids.resize(2048);
    if (prompt_ids.empty() || lyric_ids.empty())
      return fail_runtime(err, "music: DiT condition tokenized to empty");
    P = (int)prompt_ids.size();
    L = (int)lyric_ids.size();
    causal_mask(P, pmask);
    causal_mask(L, lmask);
    rope_table(P, pcos, psin);
    rope_table(L, lcos, lsin);
    return BOOM_OK;
  }

  boom_status ensure_exec(int A, boom_error **err) {
    if (exe.p && last_A == A) return BOOM_OK;
    if (exe.p) { boom_executable_free(exe.p); exe.p = nullptr; }
    last_A = -1;
    int PFX = P + L + 2;
    int TOT = PFX + A;
    std::string overrides = "((P " + std::to_string(P) + ")(L " +
                            std::to_string(L) + ")(A " + std::to_string(A) +
                            ")(TOT " + std::to_string(TOT) + ")(PFX " +
                            std::to_string(PFX) + "))";
    boom_status st = compile_def_inference(
        emb::kDitDef, emb::kDitDefSize, (const char *)emb::kWeightsMap,
        emb::kWeightsMapSize, overrides, weights.p, exe, err);
    if (st != BOOM_OK) return st;
    size_t nin = 0, nout = 0;
    boom_input_count(exe.p, &nin);
    boom_output_count(exe.p, &nout);
    if (nin != 17 || nout != 1)
      return fail_binding(err, "music: dit graph interface mismatch");
    last_A = A;
    observe_exec_mem(exe.p, 0, mem);
    return BOOM_OK;
  }

  boom_status velocity_once(int A, int TOT, const std::vector<int32_t> &bcos_ids,
                            std::vector<float> &bcos, std::vector<float> &bsin,
                            std::vector<int32_t> &rev_ids,
                            const std::vector<float> &base_source,
                            const std::vector<int32_t> &mask_ids,
                            const std::vector<int32_t> &marks,
                            const std::vector<int32_t> &codes,
                            const float *wave, const std::vector<float> &x,
                            std::vector<float> &out, boom_error **err) {
    (void)bcos_ids;
    (void)TOT;
    const void *inputs[17];
    size_t lens[17];
    inputs[0] = prompt_ids.data();
    lens[0] = prompt_ids.size() * sizeof(int32_t);
    inputs[1] = lyric_ids.data();
    lens[1] = lyric_ids.size() * sizeof(int32_t);
    inputs[2] = pmask.data();
    lens[2] = pmask.size() * sizeof(float);
    inputs[3] = lmask.data();
    lens[3] = lmask.size() * sizeof(float);
    inputs[4] = pcos.data();
    lens[4] = pcos.size() * sizeof(float);
    inputs[5] = psin.data();
    lens[5] = psin.size() * sizeof(float);
    inputs[6] = lcos.data();
    lens[6] = lcos.size() * sizeof(float);
    inputs[7] = lsin.data();
    lens[7] = lsin.size() * sizeof(float);
    inputs[8] = bcos.data();
    lens[8] = bcos.size() * sizeof(float);
    inputs[9] = bsin.data();
    lens[9] = bsin.size() * sizeof(float);
    inputs[10] = x.data();
    lens[10] = x.size() * sizeof(float);
    inputs[11] = base_source.data();
    lens[11] = base_source.size() * sizeof(float);
    inputs[12] = mask_ids.data();
    lens[12] = mask_ids.size() * sizeof(int32_t);
    inputs[13] = marks.data();
    lens[13] = marks.size() * sizeof(int32_t);
    inputs[14] = codes.data();
    lens[14] = codes.size() * sizeof(int32_t);
    inputs[15] = wave;
    lens[15] = 256 * sizeof(float);
    inputs[16] = rev_ids.data();
    lens[16] = rev_ids.size() * sizeof(int32_t);
    out.assign((size_t)A * kLatentDim, 0.0f);
    void *outputs[1] = {out.data()};
    size_t caps[1] = {out.size() * sizeof(float)};
    size_t out_lens[1] = {0};
    boom_error *e = nullptr;
    boom_status st = boom_run_multi(exe.p, inputs, lens, 17, outputs, caps, 1,
                                    out_lens, &e);
    if (st != BOOM_OK) return fail_from(err, st, e, "music: dit graph run failed");
    observe_exec_mem(exe.p, 0, mem);
    return BOOM_OK;
  }

  boom_status solve_window(const Window &w,
                           const std::vector<float> &ref_latent,
                           uint64_t seed,
                           const std::vector<int32_t> &win_tokens,
                           std::vector<float> &result, boom_error **err) {
    const int A = w.length();
    const int overlap = w.overlap;
    const int locked = overlap - w.redo;
    const int PFX = P + L + 2;
    const int TOT = PFX + A;
    boom_status st = ensure_exec(A, err);
    if (st != BOOM_OK) return st;

    std::vector<float> noise = dit_seeded_noise(A, seed);
    std::vector<float> bcos, bsin;
    rope_table(TOT, bcos, bsin);
    std::vector<int32_t> rev_ids((size_t)TOT);
    for (int i = 0; i < TOT; ++i) rev_ids[(size_t)i] = TOT - 1 - i;
    std::vector<float> source(silence.begin(), silence.begin() + (size_t)A * kLatentDim);
    std::vector<int32_t> mask_ids((size_t)A, 1);
    std::vector<int32_t> marks((size_t)A);
    for (int i = 0; i < A; ++i) marks[(size_t)i] = (i % 5 == 0) ? (i / 5 + 1) : 0;
    std::vector<int32_t> codes(win_tokens.begin(), win_tokens.end());
    if ((int)codes.size() != A)
      return fail_runtime(err, "music: DiT window token count mismatch");
    auto eval_velocity = [&](const std::vector<float> &x, float t,
                             std::vector<float> &pred) -> boom_status {
      float wave[256];
      for (int i = 0; i < 128; ++i) {
        double freq = std::exp(-std::log(10000.0) * (double)i / 128.0);
        double theta = (double)t * freq;
        wave[i] = (float)std::cos(theta);
        wave[128 + i] = (float)std::sin(theta);
      }
      std::vector<float> xin = x;
      if (locked > 0) {
        float one_minus = 1.0f - t;
        for (int r = 0; r < locked; ++r) {
          size_t off = (size_t)r * kLatentDim;
          for (int c = 0; c < kLatentDim; ++c)
            xin[off + c] = one_minus * ref_latent[off + c] + t * noise[off + c];
        }
      }
      return velocity_once(A, TOT, {}, bcos, bsin, rev_ids, source, mask_ids,
                           marks, codes, wave, xin, pred, err);
    };

    std::vector<float> state = noise;
    std::vector<float> grid = flow_times(steps, 1.0f);
    std::vector<float> first, vel;
    for (int i = 0; i < steps; ++i) {
      float start = grid[(size_t)i];
      float end = grid[(size_t)i + 1];
      float h = start - end;
      if (solver == MusicOdeSolver::Euler) {
        st = eval_velocity(state, start, vel);
        if (st != BOOM_OK) return st;
        for (size_t k = 0; k < state.size(); ++k) state[k] -= h * vel[k];
      } else {
        st = eval_velocity(state, start, first);
        if (st != BOOM_OK) return st;
        std::vector<float> middle(state.size());
        float half_h = h * 0.5f;
        for (size_t k = 0; k < state.size(); ++k)
          middle[k] = state[k] - half_h * first[k];
        st = eval_velocity(middle, start - h * 0.5f, vel);
        if (st != BOOM_OK) return st;
        for (size_t k = 0; k < state.size(); ++k) state[k] -= h * vel[k];
      }
    }

    result.assign((size_t)A * kLatentDim, 0.0f);
    if (w.redo > 0) {
      for (int r = 0; r < locked; ++r)
        std::memcpy(&result[(size_t)r * kLatentDim],
                    &ref_latent[(size_t)r * kLatentDim],
                    (size_t)kLatentDim * sizeof(float));
      double delta = w.redo > 1 ? 1.0 / (double)(w.redo - 1) : 0.0;
      for (int r = locked; r < overlap; ++r) {
        float blend = w.redo > 1 ? (float)((double)(r - locked) * delta) : 0.0f;
        if (r - locked == w.redo - 1) blend = 1.0f;
        size_t off = (size_t)r * kLatentDim;
        for (int c = 0; c < kLatentDim; ++c)
          result[off + c] = ref_latent[off + c] * (1.0f - blend) +
                            state[off + c] * blend;
      }
      for (int r = overlap; r < A; ++r) {
        size_t off = (size_t)r * kLatentDim;
        std::memcpy(&result[off], &state[off],
                    (size_t)kLatentDim * sizeof(float));
      }
    } else {
      for (int r = 0; r < overlap; ++r)
        std::memcpy(&result[(size_t)r * kLatentDim],
                    &ref_latent[(size_t)r * kLatentDim],
                    (size_t)kLatentDim * sizeof(float));
      for (int r = overlap; r < A; ++r) {
        size_t off = (size_t)r * kLatentDim;
        std::memcpy(&result[off], &state[off],
                    (size_t)kLatentDim * sizeof(float));
      }
    }
    return BOOM_OK;
  }
};

struct DitWindowLatent {
  Window w;
  std::vector<float> latent;
};

boom_status run_dit_windows(const std::string &model_dir,
                            const MusicRequest &req, int song_steps,
                            MusicOdeSolver ode, const PlanResult &plan,
                            const sbv::Vocab &dit_vocab,
                            const std::vector<int32_t> &music_tokens,
                            std::vector<DitWindowLatent> &out, MemTracker *mem,
                            boom_error **err) {
  DitEngine eng;
  boom_status st = eng.init(model_dir, req, song_steps, ode, plan, dit_vocab,
                            mem, err);
  if (st != BOOM_OK) return st;
  Timeline tl;  // latent-only timeline: next_window + reference + latent update
  int available = (int)music_tokens.size();
  uint64_t seed = (uint64_t)req.seed;
  out.clear();
  Window w;
  while (tl.next_window(available, true, w)) {
    std::vector<float> ref = tl.reference(w);
    std::vector<int32_t> toks(music_tokens.begin() + w.start,
                              music_tokens.begin() + w.end);
    std::vector<float> wl;
    st = eng.solve_window(w, ref, seed, toks, wl, err);
    if (st != BOOM_OK) return st;
    out.push_back({w, wl});
    // latent = concat(latent[:start], wl)
    std::vector<float> next((size_t)w.start * kLatentDim + wl.size());
    if (w.start > 0)
      std::memcpy(next.data(), tl.latent.data(),
                  (size_t)w.start * kLatentDim * sizeof(float));
    std::memcpy(next.data() + (size_t)w.start * kLatentDim, wl.data(),
                wl.size() * sizeof(float));
    tl.latent.swap(next);
  }
  if (out.empty()) return fail_runtime(err, "music: no DiT windows produced");
  return BOOM_OK;
}

// ---------------------------------------------------------------------------
// Audio decoder stage (declarative decoder.def graph, chunked streaming)
// ---------------------------------------------------------------------------

struct DecoderEngine {
  WeightsHandle weights;
  std::map<int, std::unique_ptr<ExecHandle>> execs;
  MemTracker *mem = nullptr;

  boom_status init(const std::string &model_dir, MemTracker *mem_tracker,
                   boom_error **err) {
    mem = mem_tracker;
    boom_status st = open_weights(model_dir + "/decoder.safetensors", weights, err);
    if (st != BOOM_OK) return st;
    return BOOM_OK;
  }

  boom_status ensure_exec(int chunk_frames, boom_error **err) {
    auto it = execs.find(chunk_frames);
    if (it != execs.end()) return BOOM_OK;
    std::string overrides = "((T " + std::to_string(chunk_frames) + ")(L " +
                            std::to_string((int64_t)chunk_frames * 1920) + "))";
    auto handle = std::make_unique<ExecHandle>();
    boom_status st = compile_def_inference(
        emb::kDecoderDef, emb::kDecoderDefSize, (const char *)emb::kWeightsMap,
        emb::kWeightsMapSize, overrides, weights.p, *handle, err);
    if (st != BOOM_OK) return st;
    size_t nin = 0, nout = 0;
    boom_input_count(handle->p, &nin);
    boom_output_count(handle->p, &nout);
    if (nin != 1 || nout != 1)
      return fail_binding(err, "music: decoder graph interface mismatch");
    observe_exec_mem(handle->p, 0, mem);
    execs.emplace(chunk_frames, std::move(handle));
    return BOOM_OK;
  }

  boom_status decode_chunk(const float *latent_rows, int frames,
                           std::vector<float> &interleaved, boom_error **err) {
    boom_status st = ensure_exec(frames, err);
    if (st != BOOM_OK) return st;
    ExecHandle &ex = *execs.find(frames)->second;
    size_t input_bytes = (size_t)frames * kLatentDim * sizeof(float);
    int64_t L = (int64_t)frames * 1920;
    size_t out_floats = (size_t)2 * (size_t)L;
    std::vector<float> wav(out_floats, 0.0f);
    const void *inputs[1] = {latent_rows};
    size_t lens[1] = {input_bytes};
    void *outputs[1] = {wav.data()};
    size_t caps[1] = {out_floats * sizeof(float)};
    size_t out_lens[1] = {0};
    boom_error *e = nullptr;
    st = boom_run_multi(ex.p, inputs, lens, 1, outputs, caps, 1, out_lens, &e);
    if (st != BOOM_OK) return fail_from(err, st, e, "music: decoder graph run failed");
    observe_exec_mem(ex.p, 0, mem);
    if (out_lens[0] != out_floats * sizeof(float))
      return fail_runtime(err, "music: decoder produced an unexpected sample count");
    const float *left = wav.data();
    const float *right = wav.data() + (size_t)L;
    interleaved.resize((size_t)L * 2);
    for (int64_t i = 0; i < L; ++i) {
      interleaved[(size_t)i * 2] = left[i];
      interleaved[(size_t)i * 2 + 1] = right[i];
    }
    return BOOM_OK;
  }

  // Mirrors the reference `_pieces` chunk grid; returns full window PCM.
  boom_status decode_window(const std::vector<float> &win_latent, int total,
                            std::vector<float> &pcm, boom_error **err) {
    const int chunk = kChunkFrames;
    const int overlap = kChunkOverlap;
    const int hop = chunk - overlap;
    std::vector<int> starts;
    if (total >= chunk) {
      for (int s = 0; s <= total - chunk; s += hop) starts.push_back(s);
    }
    if (starts.empty() || starts.back() + chunk != total)
      starts.push_back(std::max(0, total - chunk));
    int64_t spl = kSamplesPerFrame;
    int64_t margin = (int64_t)(overlap / 2) * spl;
    int64_t position = 0;
    int64_t total_samples = (int64_t)total * spl;
    pcm.assign((size_t)total_samples * 2, 0.0f);
    std::vector<float> audio;
    for (size_t index = 0; index < starts.size(); ++index) {
      int start = starts[index];
      int frames = std::min(chunk, total - start);
      if (frames <= 0) continue;
      boom_status st = decode_chunk(
          win_latent.data() + (size_t)start * kLatentDim, frames, audio, err);
      if (st != BOOM_OK) return st;
      int64_t audio_len = (int64_t)frames * spl;
      int64_t end = audio_len - (index + 1 < starts.size() ? margin : 0);
      int64_t absolute_end = (int64_t)start * spl + end;
      if (absolute_end <= position) continue;
      int64_t from = position - (int64_t)start * spl;
      if (from < 0) from = 0;
      int64_t piece_len = end - from;
      if (piece_len <= 0) continue;
      if ((position + piece_len) * 2 > (int64_t)pcm.size())
        return fail_runtime(err, "music: decoder emitted past window end");
      for (int64_t i = 0; i < piece_len; ++i) {
        float l = audio[(size_t)(from + i) * 2];
        float r = audio[(size_t)(from + i) * 2 + 1];
        pcm[(size_t)(position + i) * 2] = std::isfinite(l) ? l : 0.0f;
        pcm[(size_t)(position + i) * 2 + 1] = std::isfinite(r) ? r : 0.0f;
      }
      position += piece_len;
      (void)absolute_end;
    }
    if (position != total_samples)
      return fail_runtime(err, "music: decoder window sample count mismatch");
    return BOOM_OK;
  }
};
// ---------------------------------------------------------------------------
// Request/config parsing + staged real generation + synthetic smoke + C ABI
// ---------------------------------------------------------------------------

MusicAudioBackend map_backend(int32_t backend, std::string *err) {
  switch (backend) {
    case 0:
      return MusicAudioBackend::Cpu;
    case 1:
      return MusicAudioBackend::Cuda;
    case 2:
      return MusicAudioBackend::Vulkan;
    default:
      if (err) *err = "music backend must be 0 (cpu), 1 (cuda) or 2 (vulkan)";
      return MusicAudioBackend::Cpu;
  }
}

bool parse_request(const boom_music_request_t *in, MusicRequest *out,
                   std::string *err) {
  *out = MusicRequest{};
  out->duration_sec = 30.72;
  out->seed = 42;
  out->solver = (int32_t)MusicOdeSolver::Midpoint;
  if (in == nullptr) return true;
  if (in->struct_size < sizeof(size_t)) {
    if (err) *err = "boom_music_request_t.struct_size is too small";
    return false;
  }
  const size_t sz = in->struct_size;
  if (has_field(sz, offsetof(boom_music_request_t, prompt),
                sizeof(in->prompt)) &&
      in->prompt != nullptr)
    out->prompt = in->prompt;
  if (has_field(sz, offsetof(boom_music_request_t, lyrics),
                sizeof(in->lyrics)) &&
      in->lyrics != nullptr)
    out->lyrics = in->lyrics;
  if (has_field(sz, offsetof(boom_music_request_t, abc), sizeof(in->abc)) &&
      in->abc != nullptr)
    out->abc = in->abc;
  if (has_field(sz, offsetof(boom_music_request_t, negative_prompt),
                sizeof(in->negative_prompt)) &&
      in->negative_prompt != nullptr)
    out->negative_prompt = in->negative_prompt;
  if (has_field(sz, offsetof(boom_music_request_t, duration_sec),
                sizeof(in->duration_sec))) {
    const double d = in->duration_sec;
    if (!std::isfinite(d)) {
      if (err) *err = "music duration must be finite";
      return false;
    }
    if (d > 600.0) {
      if (err) *err = "music duration must be <= 600 seconds";
      return false;
    }
    if (d > 0.0) out->duration_sec = d;
  }
  if (has_field(sz, offsetof(boom_music_request_t, seed), sizeof(in->seed)))
    out->seed = in->seed;
  if (has_field(sz, offsetof(boom_music_request_t, steps),
                sizeof(in->steps))) {
    if (in->steps < 0 || in->steps > 256) {
      if (err) *err = "music steps must be in [0, 256]";
      return false;
    }
    out->steps = static_cast<int32_t>(in->steps);
  }
  if (has_field(sz, offsetof(boom_music_request_t, cfg_strength),
                sizeof(in->cfg_strength))) {
    const float c = in->cfg_strength;
    if (!std::isfinite(c) || c < 0.0f) {
      if (err) *err = "music cfg_strength must be finite and >= 0";
      return false;
    }
    out->cfg_strength = c > 0.0f ? c : -1.0f;
  }
  if (has_field(sz, offsetof(boom_music_request_t, solver),
                sizeof(in->solver))) {
    switch (in->solver) {
      case 0:
        break;  // session default, filled by the caller
      case 1:
        out->solver = (int32_t)MusicOdeSolver::Euler;
        break;
      case 2:
        out->solver = (int32_t)MusicOdeSolver::Midpoint;
        break;
      default:
        if (err) *err =
            "music request solver must be 0, 1 (euler) or 2 (midpoint)";
        return false;
    }
  }
  return true;
}

void fill_c_stats(const boom_music_session_t &s, boom_music_stats_t *out) {
  std::memset(out, 0, sizeof(*out));
  out->struct_size = sizeof(*out);
  out->ttfa_ms = s.last.ttfa_ms;
  out->total_ms = s.last.total_ms;
  out->audio_duration_s = s.last.audio_duration_s;
  out->rtf = s.last.rtf;
  out->peak_vram_bytes = s.last.peak_vram_bytes;
  out->sample_frames = s.last.sample_frames;
  out->loop_passes = s.last.loop_passes;
  out->effective_layers = s.last.effective_layers;
  out->physical_layers = s.last.physical_layers;
  out->sample_rate = s.last.sample_rate ? s.last.sample_rate : 48000u;
  out->channels = s.last.channels ? s.last.channels : 2u;
  out->backend = static_cast<int32_t>(s.last.backend);
  if (!s.wav_sha256.empty()) {
    const size_t n = std::min(s.wav_sha256.size(), size_t(64));
    std::memcpy(out->wav_sha256, s.wav_sha256.data(), n);
    out->wav_sha256[n] = '\0';
  }
}

void maybe_log_timings(double lm_ms, double dit_ms, double decoder_ms,
                       double total_ms) {
  const char *env = std::getenv("SONICBOOM_MUSIC_TIMING");
  if (env && *env) {
    std::fprintf(stderr,
                 "music timings: lm_ms=%.3f dit_ms=%.3f decoder_ms=%.3f "
                 "total_ms=%.3f\n",
                 lm_ms, dit_ms, decoder_ms, total_ms);
  }
}

// ---------------------------------------------------------------------------
// Synthetic smoke graphs (smoke/*.def compiled on CPU, deterministic weights)
// ---------------------------------------------------------------------------

boom_status compile_smoke(const unsigned char *def, size_t def_len,
                          const std::string &overrides, ExecHandle &out,
                          boom_error **err) {
  DocHandle doc;
  boom_error *e = nullptr;
  boom_status st = boom_model_def_expand(
      (const char *)def, def_len, nullptr, 0,
      overrides.empty() ? nullptr : overrides.c_str(), &doc.p, &e);
  if (st != BOOM_OK) return fail_from(err, st, e, "music: smoke expand failed");
  st = boom_compile(doc.p, "", &out.p, &e);
  if (st != BOOM_OK) return fail_from(err, st, e, "music: smoke compile failed");
  return BOOM_OK;
}

boom_status bind_smoke_param(ExecHandle &exe, const char *name,
                             const std::vector<float> &values,
                             boom_error **err) {
  boom_error *e = nullptr;
  boom_status st = boom_bind_parameter(
      exe.p, name, values.data(), values.size() * sizeof(float), &e);
  if (st != BOOM_OK) return fail_from(err, st, e, "music: smoke bind failed");
  return BOOM_OK;
}

std::vector<float> random_floats(size_t n, uint64_t seed, float scale) {
  SplitMix64 rng(seed);
  std::vector<float> out(n);
  for (float &v : out) v = rng.next_signed(scale);
  return out;
}

boom_status run_smoke(ExecHandle &exe, const void *input, size_t input_bytes,
                      void *output, size_t output_bytes, const char *what,
                      boom_error **err) {
  const void *inputs[1] = {input};
  size_t lens[1] = {input_bytes};
  void *outputs[1] = {output};
  size_t caps[1] = {output_bytes};
  size_t out_lens[1] = {0};
  boom_error *e = nullptr;
  boom_status st =
      boom_run_multi(exe.p, inputs, lens, 1, outputs, caps, 1, out_lens, &e);
  if (st != BOOM_OK) {
    std::string fb = std::string("music: ") + what + " failed";
    return fail_from(err, st, e, fb.c_str());
  }
  if (out_lens[0] != output_bytes)
    return fail_runtime(err, std::string("music: ") + what +
                                 " returned an unexpected byte count");
  return BOOM_OK;
}

boom_status run_synthetic(const boom_music_session &s, const MusicRequest &req,
                          const std::string *wav_path, PcmSink *stream_sink,
                          MusicGenStats &stats, double &ttfa_ms,
                          boom_error **err) {
  const auto t_all = Clock::now();
  const int64_t frames64 =
      (int64_t)std::llround(req.duration_sec * (double)kFrameRate);
  if (frames64 <= 0) return fail_runtime(err, "music: duration is too short");
  if (frames64 > (int64_t)kFrameRate * 600)
    return fail_runtime(err, "music: duration must be <= 600 seconds");
  const int frames = (int)frames64;

  const int32_t steps = req.steps != 0 ? req.steps : s.steps;
  if (steps < 1 || steps > 256)
    return fail_runtime(err, "music: steps must be in [1, 256]");
  const MusicOdeSolver ode =
      req.solver == 0 ? MusicOdeSolver::Euler : MusicOdeSolver::Midpoint;

  std::unique_ptr<WavSink> wav;
  PcmSink *sink = stream_sink;
  if (wav_path) {
    wav = std::make_unique<WavSink>();
    std::string serr;
    if (!wav->open(*wav_path, (uint64_t)frames * (uint64_t)kSamplesPerFrame,
                   serr))
      return fail_runtime(err, "music: " + serr);
    sink = wav.get();
  }
  if (!sink) return fail_arg(err, "music: no output sink");

  uint64_t emitted_frames = 0;
  bool first_emit = true;
  ttfa_ms = 0.0;
  auto emit = [&](const std::vector<float> &pcm,
                  int64_t seg_frames) -> boom_status {
    if (seg_frames <= 0) return BOOM_OK;
    if (first_emit) {
      ttfa_ms = ms_since(t_all);
      first_emit = false;
    }
    std::string serr;
    if (!sink->emit(pcm.data(), (size_t)seg_frames, serr))
      return fail_runtime(err, "music: " + serr);
    emitted_frames += (uint64_t)seg_frames;
    return BOOM_OK;
  };

  const uint64_t synth_seed = s.synthetic_seed;
  double lm_ms = 0.0, dit_ms = 0.0, decoder_ms = 0.0;

  // Stage 1: synthetic LM smoke graph, one token code per frame.
  std::vector<int32_t> music_tokens;
  music_tokens.reserve((size_t)frames);
  {
    const auto t_lm = Clock::now();
    ExecHandle lm;
    boom_status st =
        compile_smoke(emb::kSmokeLmDef, emb::kSmokeLmDefSize, "", lm, err);
    if (st != BOOM_OK) return st;
    std::vector<float> w = random_floats(8 * 16, synth_seed ^ 0x1ull, 0.5f);
    std::vector<float> b = random_floats(16, synth_seed ^ 0x2ull, 0.05f);
    st = bind_smoke_param(lm, "smoke.lm.w", w, err);
    if (st != BOOM_OK) return st;
    st = bind_smoke_param(lm, "smoke.lm.b", b, err);
    if (st != BOOM_OK) return st;
    std::vector<float> state(8);
    SplitMix64 init_rng(synth_seed ^ 0x3ull);
    for (float &v : state) v = init_rng.next_signed(1.0f);
    std::vector<float> logits(16, 0.0f);
    for (int f = 0; f < frames; ++f) {
      st = run_smoke(lm, state.data(), state.size() * sizeof(float),
                     logits.data(), logits.size() * sizeof(float),
                     "lm smoke run", err);
      if (st != BOOM_OK) return st;
      int best = 0;
      for (int i = 1; i < 16; ++i)
        if (logits[(size_t)i] > logits[(size_t)best]) best = i;
      music_tokens.push_back(best);
      for (int i = 0; i < 8; ++i)
        state[(size_t)i] =
            std::tanh(logits[(size_t)i] * 0.5f + b[(size_t)((i + 1) % 16)]);
    }
    lm_ms = ms_since(t_lm);
  }

  // Stage 2: synthetic DiT smoke graph over the frame latent.
  std::vector<float> latent = dit_seeded_noise(frames, (uint64_t)req.seed);
  {
    const auto t_dit = Clock::now();
    const std::string overrides = "((A " + std::to_string(frames) + "))";
    ExecHandle dit;
    boom_status st = compile_smoke(emb::kSmokeDitDef, emb::kSmokeDitDefSize,
                                   overrides, dit, err);
    if (st != BOOM_OK) return st;
    std::vector<float> w =
        random_floats(128 * 128, synth_seed ^ 0x4ull, 0.01f);
    st = bind_smoke_param(dit, "smoke.dit.w", w, err);
    if (st != BOOM_OK) return st;
    auto eval = [&](const std::vector<float> &x,
                    std::vector<float> &vel) -> boom_status {
      return run_smoke(dit, x.data(), x.size() * sizeof(float), vel.data(),
                       vel.size() * sizeof(float), "dit smoke run", err);
    };
    std::vector<float> grid = flow_times((int)steps, 1.0f);
    std::vector<float> vel(latent.size(), 0.0f);
    std::vector<float> first(latent.size(), 0.0f);
    std::vector<float> middle(latent.size(), 0.0f);
    for (int i = 0; i < steps; ++i) {
      const float start = grid[(size_t)i];
      const float end = grid[(size_t)i + 1];
      const float h = start - end;
      if (ode == MusicOdeSolver::Euler) {
        st = eval(latent, vel);
        if (st != BOOM_OK) return st;
        for (size_t k = 0; k < latent.size(); ++k) latent[k] -= h * vel[k];
      } else {
        st = eval(latent, first);
        if (st != BOOM_OK) return st;
        const float half_h = h * 0.5f;
        for (size_t k = 0; k < latent.size(); ++k)
          middle[k] = latent[k] - half_h * first[k];
        st = eval(middle, vel);
        if (st != BOOM_OK) return st;
        for (size_t k = 0; k < latent.size(); ++k) latent[k] -= h * vel[k];
      }
    }
    dit_ms = ms_since(t_dit);
  }

  // Stage 3: synthetic decoder smoke graph on the reference chunk grid.
  std::vector<float> pcm;
  {
    const auto t_dec = Clock::now();
    const int chunk = kChunkFrames;
    const int overlap = kChunkOverlap;
    const int hop = chunk - overlap;
    std::vector<int> starts;
    if (frames >= chunk) {
      for (int p = 0; p <= frames - chunk; p += hop) starts.push_back(p);
    }
    if (starts.empty() || starts.back() + chunk != frames)
      starts.push_back(std::max(0, frames - chunk));
    const int64_t spl = kSamplesPerFrame;
    const int64_t margin = (int64_t)(overlap / 2) * spl;
    const int64_t total_samples = (int64_t)frames * spl;
    pcm.assign((size_t)total_samples * 2, 0.0f);
    const std::vector<float> dec_w =
        random_floats(128 * 3840, synth_seed ^ 0x5ull, 0.02f);
    std::map<int, std::unique_ptr<ExecHandle>> execs;
    std::vector<float> audio;
    int64_t position = 0;
    for (size_t index = 0; index < starts.size(); ++index) {
      const int start = starts[index];
      const int cf = std::min(chunk, frames - start);
      if (cf <= 0) continue;
      auto it = execs.find(cf);
      if (it == execs.end()) {
        const std::string overrides =
            "((T " + std::to_string(cf) + ")(L " +
            std::to_string((int64_t)cf * 1920) + "))";
        auto handle = std::make_unique<ExecHandle>();
        boom_status st = compile_smoke(emb::kSmokeDecoderDef,
                                       emb::kSmokeDecoderDefSize, overrides,
                                       *handle, err);
        if (st != BOOM_OK) return st;
        st = bind_smoke_param(*handle, "smoke.dec.w", dec_w, err);
        if (st != BOOM_OK) return st;
        it = execs.emplace(cf, std::move(handle)).first;
      }
      const int64_t L = (int64_t)cf * spl;
      audio.assign((size_t)(2 * L), 0.0f);
      boom_status st = run_smoke(
          *it->second, latent.data() + (size_t)start * kLatentDim,
          (size_t)cf * kLatentDim * sizeof(float), audio.data(),
          audio.size() * sizeof(float), "decoder smoke run", err);
      if (st != BOOM_OK) return st;
      const int64_t audio_len = (int64_t)cf * spl;
      const int64_t end =
          audio_len - (index + 1 < starts.size() ? margin : 0);
      const int64_t absolute_end = (int64_t)start * spl + end;
      if (absolute_end <= position) continue;
      int64_t from = position - (int64_t)start * spl;
      if (from < 0) from = 0;
      const int64_t piece_len = end - from;
      if (piece_len <= 0) continue;
      if ((position + piece_len) * 2 > (int64_t)pcm.size())
        return fail_runtime(err, "music: decoder emitted past window end");
      for (int64_t i = 0; i < piece_len; ++i) {
        pcm[(size_t)(position + i) * 2] = audio[(size_t)(from + i)];
        pcm[(size_t)(position + i) * 2 + 1] = audio[(size_t)(L + from + i)];
      }
      position += piece_len;
    }
    if (position != total_samples)
      return fail_runtime(err,
                          "music: decoder window sample count mismatch");
    decoder_ms = ms_since(t_dec);
  }

  boom_status st = emit(pcm, (int64_t)frames * kSamplesPerFrame);
  if (st != BOOM_OK) return st;
  std::string serr;
  if (!sink->close(serr)) return fail_runtime(err, "music: " + serr);

  stats.ttfa_ms = ttfa_ms;
  stats.total_ms = ms_since(t_all);
  stats.audio_duration_s = (double)emitted_frames / (double)kSampleRate;
  stats.rtf = stats.audio_duration_s > 0.0
                  ? (stats.total_ms / 1000.0) / stats.audio_duration_s
                  : 0.0;
  stats.peak_vram_bytes = 0;
  stats.sample_frames = emitted_frames;
  stats.loop_passes = (uint32_t)s.passes;
  stats.effective_layers = (uint32_t)(8 + 8 * s.passes + 8);
  stats.physical_layers = 24;
  stats.sample_rate = (uint32_t)kSampleRate;
  stats.channels = 2;
  stats.backend = 0;
  maybe_log_timings(lm_ms, dit_ms, decoder_ms, stats.total_ms);
  return BOOM_OK;
}

// ---------------------------------------------------------------------------
// Real staged generation (LM graph -> free -> DiT graph -> free -> decoder)
// ---------------------------------------------------------------------------

boom_status run_real(const boom_music_session &s, const MusicRequest &req,
                     const std::string *wav_path, PcmSink *stream_sink,
                     MusicGenStats &stats, double &ttfa_ms,
                     boom_error **err) {
  const auto t_all = Clock::now();
  if (!s.has_vocab)
    return fail_runtime(err, "music: model tokenizers are not loaded");
  MemTracker mem;
  uint64_t emitted_frames = 0;
  bool first_emit = true;
  ttfa_ms = 0.0;
  PcmSink *sink = stream_sink;
  auto emit_pcm = [&](const std::vector<float> &pcm,
                      int64_t seg_frames) -> boom_status {
    if (seg_frames <= 0) return BOOM_OK;
    if (first_emit) {
      ttfa_ms = ms_since(t_all);
      first_emit = false;
    }
    std::string serr;
    if (!sink->emit(pcm.data(), (size_t)seg_frames, serr))
      return fail_runtime(err, "music: " + serr);
    emitted_frames += (uint64_t)seg_frames;
    return BOOM_OK;
  };

  const int32_t steps = req.steps != 0 ? req.steps : s.steps;
  if (steps < 1 || steps > 256)
    return fail_runtime(err, "music: steps must be in [1, 256]");
  const MusicOdeSolver ode =
      req.solver == 0 ? MusicOdeSolver::Euler : MusicOdeSolver::Midpoint;

  double lm_ms = 0.0, dit_ms = 0.0, decoder_ms = 0.0;
  PlanResult plan;
  std::vector<int32_t> music_tokens;

  // Stage 1: looped-transformer LM graph (plan + music tokens).
  {
    const auto t_lm = Clock::now();
    // Prompt + plan + music-token budget: the minimum LM context width the
    // request needs (choose_lm_width rounds up to 8192/24576 past the
    // duration-derived bound).
    int64_t lm_required = 0;
    {
      bool pok = false;
      std::string perr;
      std::string user = prepare_user_prompt(req.prompt, req.lyrics, pok, perr);
      int64_t budget = 0;
      std::string berr;
      if (pok && code_generation_budget(req.duration_sec, budget, berr)) {
        std::string chat = build_chat_prompt(
            user + "\n\n# Reference\nnone\nuse_abc: false");
        lm_required = (int64_t)tokenize_text(s.lm_vocab, chat).size() +
                      (int64_t)kPlanLimit + budget + 64;
      }
    }
    LmEngine lm;
    boom_status st = lm.init(s.model_dir, s.passes, req.duration_sec,
                             lm_required, &mem, err);
    if (st != BOOM_OK) return st;
    st = build_plan(lm, s.lm_vocab, req, plan, err);
    if (st != BOOM_OK) return st;
    int64_t budget = 0;
    std::string berr;
    if (!code_generation_budget(req.duration_sec, budget, berr))
      return fail_runtime(err, "music: " + berr);
    st = lm_music_stage(lm, s.lm_vocab, plan.chat, plan.plan, budget,
                        req.seed, music_tokens, err);
    if (st != BOOM_OK) return st;
    lm_ms = ms_since(t_lm);
  }

  // Stage 2: flow-matching DiT graph over the 768-frame window timeline.
  std::vector<DitWindowLatent> windows;
  {
    const auto t_dit = Clock::now();
    boom_status st = run_dit_windows(
        s.model_dir, req, (int)steps, ode, plan, s.dit_vocab, music_tokens,
        windows, &mem, err);
    if (st != BOOM_OK) return st;
    dit_ms = ms_since(t_dit);
  }

  std::unique_ptr<WavSink> wav;
  if (wav_path) {
    wav = std::make_unique<WavSink>();
    std::string serr;
    const uint64_t expected =
        (uint64_t)music_tokens.size() * (uint64_t)kSamplesPerFrame;
    if (!wav->open(*wav_path, expected, serr))
      return fail_runtime(err, "music: " + serr);
    sink = wav.get();
  }
  if (!sink) return fail_arg(err, "music: no output sink");

  // Stage 3: decoder graph, streamed through the reference timeline.
  {
    const auto t_dec = Clock::now();
    DecoderEngine dec;
    boom_status st = dec.init(s.model_dir, &mem, err);
    if (st != BOOM_OK) return st;
    Timeline tl;
    std::string terr;
    std::vector<float> emitted;
    for (const auto &item : windows) {
      std::vector<float> pcm;
      st = dec.decode_window(item.latent, item.w.length(), pcm, err);
      if (st != BOOM_OK) return st;
      emitted.clear();
      if (!tl.accept(item.w, item.latent, pcm, 0, 0, terr, emitted))
        return fail_runtime(err, "music: " + terr);
      if (!emitted.empty()) {
        st = emit_pcm(emitted, (int64_t)(emitted.size() / 2));
        if (st != BOOM_OK) return st;
      }
    }
    tl.finish(terr, emitted);
    if (!emitted.empty()) {
      st = emit_pcm(emitted, (int64_t)(emitted.size() / 2));
      if (st != BOOM_OK) return st;
    }
    decoder_ms = ms_since(t_dec);
  }

  std::string serr;
  if (!sink->close(serr)) return fail_runtime(err, "music: " + serr);

  stats.ttfa_ms = ttfa_ms;
  stats.total_ms = ms_since(t_all);
  stats.audio_duration_s = (double)emitted_frames / (double)kSampleRate;
  stats.rtf = stats.audio_duration_s > 0.0
                  ? (stats.total_ms / 1000.0) / stats.audio_duration_s
                  : 0.0;
  stats.peak_vram_bytes = mem.peak;
  stats.sample_frames = emitted_frames;
  stats.loop_passes = (uint32_t)s.passes;
  stats.effective_layers = (uint32_t)(8 + 8 * s.passes + 8);
  stats.physical_layers = 24;
  stats.sample_rate = (uint32_t)kSampleRate;
  stats.channels = 2;
  stats.backend = s.backend;
  maybe_log_timings(lm_ms, dit_ms, decoder_ms, stats.total_ms);
  return BOOM_OK;
}

}  // namespace

// ---------------------------------------------------------------------------
// Stable C ABI
// ---------------------------------------------------------------------------

boom_status boom_music_create(const boom_music_config_t *config,
                              boom_music_session_t **session_out,
                              boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (session_out == nullptr) return fail_arg(err_out, "music: session_out must not be null");
        *session_out = nullptr;
        if (config == nullptr)
          return fail_binding(err_out,
                              "boom_music_config_t must not be null");
        if (config->struct_size < sizeof(size_t))
          return fail_binding(err_out,
                              "boom_music_config_t.struct_size is too small");
        const size_t sz = config->struct_size;

        std::string model_dir;
        if (has_field(sz, offsetof(boom_music_config_t, model_dir),
                      sizeof(config->model_dir)) &&
            config->model_dir != nullptr)
          model_dir = config->model_dir;
        uint64_t synthetic_seed = 0x6d75736963506970ull;
        if (has_field(sz, offsetof(boom_music_config_t, synthetic_seed),
                      sizeof(config->synthetic_seed)) &&
            config->synthetic_seed != 0)
          synthetic_seed = config->synthetic_seed;
        int32_t backend_sel = 0;
        if (has_field(sz, offsetof(boom_music_config_t, backend),
                      sizeof(config->backend)))
          backend_sel = config->backend;
        int32_t synthetic = 0;
        if (has_field(sz, offsetof(boom_music_config_t, synthetic_smoke),
                      sizeof(config->synthetic_smoke)))
          synthetic = config->synthetic_smoke;
        int32_t passes = 2;
        if (has_field(sz, offsetof(boom_music_config_t, passes),
                      sizeof(config->passes)))
          passes = config->passes;
        int32_t steps = 16;
        if (has_field(sz, offsetof(boom_music_config_t, steps),
                      sizeof(config->steps))) {
          if (config->steps < 0 || config->steps > 256)
            return fail_binding(err_out,
                                "music steps must be in [1, 256]");
          if (config->steps > 0) steps = config->steps;
        }
        float cfg_default = 1.0f;
        if (has_field(sz, offsetof(boom_music_config_t, cfg_strength),
                      sizeof(config->cfg_strength))) {
          if (!std::isfinite(config->cfg_strength) ||
              config->cfg_strength < 0.0f)
            return fail_binding(err_out,
                                "music cfg_strength must be finite and >= 0");
          if (config->cfg_strength > 0.0f) cfg_default = config->cfg_strength;
        }
        int32_t solver_sel = 1;
        if (has_field(sz, offsetof(boom_music_config_t, solver),
                      sizeof(config->solver))) {
          if (config->solver != 0 && config->solver != 1)
            return fail_binding(err_out,
                                "music solver must be 0 (euler) or 1 (midpoint)");
          solver_sel = config->solver;
        }
        int32_t real_shape = 0;
        if (has_field(sz, offsetof(boom_music_config_t, real_shape),
                      sizeof(config->real_shape)))
          real_shape = config->real_shape;
        (void)real_shape;

        if (passes < 1 || passes > 3)
          return fail_binding(err_out, "music passes must be in {1, 2, 3}");
        if (!synthetic && model_dir.empty())
          return fail_binding(
              err_out,
              "music model_dir is required unless synthetic_smoke is set");
        std::string berr;
        const MusicAudioBackend backend = map_backend(backend_sel, &berr);
        if (!berr.empty()) return fail_binding(err_out, berr);
        if (backend == MusicAudioBackend::Cuda && !BOOM_BUILD_CUDA_ENABLED)
          return fail_unsupported(
              err_out,
              "SonicBoom was built without CUDA; --device cuda is unavailable");
        if (backend == MusicAudioBackend::Vulkan && !BOOM_BUILD_VULKAN_ENABLED)
          return fail_unsupported(
              err_out,
              "SonicBoom was built without Vulkan; --device vulkan is "
              "unavailable");

        auto session = std::make_unique<boom_music_session>();
        session->model_dir = model_dir;
        session->synthetic = synthetic != 0;
        session->synthetic_seed = synthetic_seed;
        session->passes = passes;
        session->steps = steps;
        session->cfg_strength = cfg_default;
        session->default_solver =
            solver_sel == 0 ? MusicOdeSolver::Euler : MusicOdeSolver::Midpoint;

        if (session->synthetic) {
          if (backend != MusicAudioBackend::Cpu)
            return fail_unsupported(
                err_out,
                "synthetic smoke runs on the CPU backend; selected music "
                "backend is unavailable");
          session->backend = 0;
        } else {
          if (backend != MusicAudioBackend::Cuda)
            return fail_unsupported(
                err_out,
                "music model_def execution requires the CUDA backend; selected "
                "music backend is unavailable");
          const std::filesystem::path dir(model_dir);
          for (const char *file : {"lm.safetensors", "dit.safetensors",
                                   "decoder.safetensors"}) {
            std::error_code ec;
            if (!std::filesystem::exists(dir / file, ec))
              return fail_weight(err_out,
                                 "music: missing model file " +
                                     (dir / file).string());
          }
          auto lm_vocab = sbv::load_tokenizer_json(dir / "lm" / "tokenizer.json");
          if (!lm_vocab)
            return fail_weight(err_out,
                               "music: cannot load lm tokenizer: " +
                                   lm_vocab.error());
          auto dit_vocab =
              sbv::load_tokenizer_json(dir / "dit" / "tokenizer.json");
          if (!dit_vocab)
            return fail_weight(err_out,
                               "music: cannot load dit tokenizer: " +
                                   dit_vocab.error());
          session->lm_vocab = std::move(*lm_vocab);
          session->dit_vocab = std::move(*dit_vocab);
          session->has_vocab = true;
          session->backend = 1;
        }
        *session_out = session.release();
        return BOOM_OK;
      },
      err_out);
}

void boom_music_destroy(boom_music_session_t *session) { delete session; }

boom_status boom_music_generate_wav(boom_music_session_t *session,
                                    const boom_music_request_t *request,
                                    const char *out_wav_path,
                                    boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (session == nullptr || out_wav_path == nullptr)
          return fail_arg(err_out, "music: null session or output path");
        if (out_wav_path[0] == '\0')
          return fail_binding(err_out, "out_wav_path must not be empty");
        MusicRequest req;
        std::string perr;
        if (!parse_request(request, &req, &perr))
          return fail_binding(err_out, perr);
        const bool req_has_solver =
            request != nullptr &&
            has_field(request->struct_size,
                      offsetof(boom_music_request_t, solver),
                      sizeof(request->solver));
        if (!req_has_solver || request->solver == 0)
          req.solver = session->default_solver == MusicOdeSolver::Euler ? 0 : 1;
        std::lock_guard<std::mutex> lk(session->mu);
        MusicGenStats st;
        double ttfa = 0.0;
        const std::string path(out_wav_path);
        boom_status gst = session->synthetic
                              ? run_synthetic(*session, req, &path, nullptr, st,
                                              ttfa, err_out)
                              : run_real(*session, req, &path, nullptr, st,
                                         ttfa, err_out);
        if (gst != BOOM_OK) return gst;
        std::string sha;
        try {
          sha = sonicboom::model::weight_cache::sha256_file(out_wav_path);
        } catch (...) {
          sha.clear();
        }
        session->last = st;
        session->wav_sha256 = sha;
        session->has_stats = true;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_music_generate_stream(boom_music_session_t *session,
                                       const boom_music_request_t *request,
                                       boom_music_pcm_cb_t cb,
                                       void *user_data,
                                       boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (session == nullptr) return fail_arg(err_out, "music: session must not be null");
        MusicRequest req;
        std::string perr;
        if (!parse_request(request, &req, &perr))
          return fail_binding(err_out, perr);
        const bool req_has_solver =
            request != nullptr &&
            has_field(request->struct_size,
                      offsetof(boom_music_request_t, solver),
                      sizeof(request->solver));
        if (!req_has_solver || request->solver == 0)
          req.solver = session->default_solver == MusicOdeSolver::Euler ? 0 : 1;
        std::lock_guard<std::mutex> lk(session->mu);
        MusicGenStats st;
        double ttfa = 0.0;
        StreamSink sink(cb, user_data);
        boom_status gst = session->synthetic
                              ? run_synthetic(*session, req, nullptr, &sink,
                                              st, ttfa, err_out)
                              : run_real(*session, req, nullptr, &sink, st,
                                         ttfa, err_out);
        if (gst != BOOM_OK) return gst;
        session->last = st;
        session->wav_sha256.clear();
        session->has_stats = true;
        return BOOM_OK;
      },
      err_out);
}

boom_status boom_music_get_stats(const boom_music_session_t *session,
                                 boom_music_stats_t *stats,
                                 boom_error **err_out) {
  return guard(
      [&]() -> boom_status {
        if (session == nullptr || stats == nullptr)
          return fail_arg(err_out, "music: null session or stats");
        if (stats->struct_size < sizeof(boom_music_stats_t))
          return fail_binding(err_out,
                              "boom_music_stats_t.struct_size is too small");
        std::lock_guard<std::mutex> lk(session->mu);
        fill_c_stats(*session, stats);
        return BOOM_OK;
      },
      err_out);
}
