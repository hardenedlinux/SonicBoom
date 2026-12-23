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

#include <sonicboom/model/classify.h>

#include <sonicboom/vocab/xlmr_tokenizer.h>

#include "xlmr_internal.h"
#include "../safetensors/json.h"
#if defined(SONICBOOM_USE_CUDA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sonicboom::classify {
namespace {

using safetensors::detail::JsonValue;
using Logits = std::vector<std::vector<std::vector<double>>>;

bool symbol_safe(const std::string& s) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (c <= 0x20 || c == '(' || c == ')' || c == '"' || c == ';' ||
        c == '\\' || c == 0x7f) {
      return false;
    }
  }
  return true;
}

std::string escape_scheme_body(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(static_cast<char>(c)); break;
    }
  }
  return out;
}

struct SNode {
  enum class Kind { Atom, String, List };
  Kind kind = Kind::Atom;
  std::string text;
  std::vector<SNode> list;
};

class SExprParser {
 public:
  explicit SExprParser(std::string_view text) : text_(text) {}

  std::expected<SNode, std::string> parse() {
    skip_ws();
    if (pos_ >= text_.size()) return std::unexpected("labels.scm: empty input");
    auto node = parse_node();
    if (!node) return node;
    skip_ws();
    if (pos_ != text_.size()) {
      return std::unexpected("labels.scm: trailing input at byte " +
                             std::to_string(pos_));
    }
    return node;
  }

 private:
  void skip_ws() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else if (c == ';') {
        while (pos_ < text_.size() && text_[pos_] != '\n') ++pos_;
      } else {
        break;
      }
    }
  }

  std::expected<SNode, std::string> parse_node() {
    skip_ws();
    if (pos_ >= text_.size()) {
      return std::unexpected("labels.scm: unexpected end of input");
    }
    const char c = text_[pos_];
    if (c == '(') {
      ++pos_;
      SNode node;
      node.kind = SNode::Kind::List;
      while (true) {
        skip_ws();
        if (pos_ >= text_.size()) {
          return std::unexpected("labels.scm: unterminated list");
        }
        if (text_[pos_] == ')') {
          ++pos_;
          break;
        }
        auto child = parse_node();
        if (!child) return child;
        node.list.push_back(std::move(*child));
      }
      return node;
    }
    if (c == ')') return std::unexpected("labels.scm: unexpected ')'");
    if (c == '"') {
      ++pos_;
      SNode node;
      node.kind = SNode::Kind::String;
      while (pos_ < text_.size() && text_[pos_] != '"') {
        char ch = text_[pos_++];
        if (ch == '\\') {
          if (pos_ >= text_.size()) {
            return std::unexpected("labels.scm: unterminated string escape");
          }
          const char e = text_[pos_++];
          switch (e) {
            case 'n': node.text.push_back('\n'); break;
            case 'r': node.text.push_back('\r'); break;
            case 't': node.text.push_back('\t'); break;
            case '"': node.text.push_back('"'); break;
            case '\\': node.text.push_back('\\'); break;
            default: node.text.push_back(e); break;
          }
        } else {
          node.text.push_back(ch);
        }
      }
      if (pos_ >= text_.size()) {
        return std::unexpected("labels.scm: unterminated string");
      }
      ++pos_;
      return node;
    }
    const size_t start = pos_;
    while (pos_ < text_.size()) {
      const char ch = text_[pos_];
      if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '(' ||
          ch == ')' || ch == '"' || ch == ';') {
        break;
      }
      ++pos_;
    }
    if (pos_ == start) {
      return std::unexpected("labels.scm: unexpected character at byte " +
                             std::to_string(pos_));
    }
    SNode node;
    node.kind = SNode::Kind::Atom;
    node.text = std::string(text_.substr(start, pos_ - start));
    return node;
  }

  std::string_view text_;
  size_t pos_ = 0;
};

bool node_text(const SNode& node, std::string* out, bool allow_string = true,
               bool allow_atom = true) {
  if (node.kind == SNode::Kind::String && allow_string) {
    *out = node.text;
    return true;
  }
  if (node.kind == SNode::Kind::Atom && allow_atom) {
    *out = node.text;
    return true;
  }
  return false;
}

bool parse_int64(const SNode& node, int64_t* out) {
  if (node.kind != SNode::Kind::Atom || node.text.empty()) return false;
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(node.text.c_str(), &end, 10);
  if (errno != 0 || end == nullptr || *end != '\0') return false;
  *out = static_cast<int64_t>(v);
  return true;
}

bool parse_double(const SNode& node, double* out) {
  if (node.kind != SNode::Kind::Atom || node.text.empty()) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(node.text.c_str(), &end);
  if (errno != 0 || end == nullptr || *end != '\0' || !std::isfinite(v)) {
    return false;
  }
  *out = v;
  return true;
}

std::string format_double(double v) {
  std::ostringstream os;
  os << std::setprecision(10) << v;
  std::string s = os.str();
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  return s;
}

std::string json_string(const std::string& s) {
  return "\"" + escape_scheme_body(s) + "\"";
}

}  // namespace

std::expected<LabelsSpec, std::string> parse_labels(std::string_view text) {
  SExprParser parser(text);
  auto root = parser.parse();
  if (!root) return std::unexpected(root.error());
  if (root->kind != SNode::Kind::List || root->list.empty() ||
      root->list[0].kind != SNode::Kind::Atom ||
      root->list[0].text != "labels") {
    return std::unexpected("labels.scm: top-level form must be (labels ...)");
  }
  LabelsSpec spec;
  bool saw_heads = false;
  for (size_t i = 1; i < root->list.size(); ++i) {
    const SNode& entry = root->list[i];
    if (entry.kind != SNode::Kind::List || entry.list.empty() ||
        entry.list[0].kind != SNode::Kind::Atom) {
      return std::unexpected("labels.scm: malformed top-level entry");
    }
    const std::string& key = entry.list[0].text;
    if (key == "name") {
      if (entry.list.size() != 2 ||
          !node_text(entry.list[1], &spec.name) || !symbol_safe(spec.name)) {
        return std::unexpected("labels.scm: (name NAME) needs a symbol");
      }
    } else if (key == "schema") {
      if (entry.list.size() != 2 || !parse_int64(entry.list[1], &spec.schema) ||
          spec.schema <= 0) {
        return std::unexpected("labels.scm: (schema N) needs a positive integer");
      }
    } else if (key == "build") {
      if (entry.list.size() != 2 || !node_text(entry.list[1], &spec.build)) {
        return std::unexpected("labels.scm: (build STRING) needs a value");
      }
    } else if (key == "max-tokens") {
      if (entry.list.size() != 2 ||
          !parse_int64(entry.list[1], &spec.max_tokens) ||
          spec.max_tokens <= 0) {
        return std::unexpected(
            "labels.scm: (max-tokens N) needs a positive integer");
      }
    } else if (key == "heads") {
      saw_heads = true;
      for (size_t h = 1; h < entry.list.size(); ++h) {
        const SNode& hn = entry.list[h];
        if (hn.kind != SNode::Kind::List || hn.list.size() < 2 ||
            hn.list[0].kind != SNode::Kind::Atom ||
            !symbol_safe(hn.list[0].text)) {
          return std::unexpected("labels.scm: malformed head entry");
        }
        HeadSpec head;
        head.name = hn.list[0].text;
        if (hn.list[1].kind != SNode::Kind::List ||
            hn.list[1].list.empty()) {
          return std::unexpected("labels.scm: head " + head.name +
                                 " needs a non-empty label list");
        }
        for (const SNode& ln : hn.list[1].list) {
          std::string label;
          if (!node_text(ln, &label, true, true) || !symbol_safe(label)) {
            return std::unexpected("labels.scm: head " + head.name +
                                   " has an invalid label");
          }
          if (std::find(head.labels.begin(), head.labels.end(), label) !=
              head.labels.end()) {
            return std::unexpected("labels.scm: duplicate label '" + label +
                                   "' in head " + head.name);
          }
          head.labels.push_back(label);
        }
        for (size_t k = 2; k < hn.list.size(); ++k) {
          const SNode& opt = hn.list[k];
          if (opt.kind != SNode::Kind::List || opt.list.size() != 2 ||
              opt.list[0].kind != SNode::Kind::Atom) {
            return std::unexpected("labels.scm: malformed head option in " +
                                   head.name);
          }
          if (opt.list[0].text == "temperature") {
            if (!parse_double(opt.list[1], &head.temperature) ||
                head.temperature <= 0.0) {
              return std::unexpected("labels.scm: temperature must be > 0");
            }
          } else {
            return std::unexpected("labels.scm: unknown head option '" +
                                   opt.list[0].text + "'");
          }
        }
        for (const HeadSpec& existing : spec.heads) {
          if (existing.name == head.name) {
            return std::unexpected("labels.scm: duplicate head '" + head.name +
                                   "'");
          }
        }
        spec.heads.push_back(std::move(head));
      }
    } else {
      return std::unexpected("labels.scm: unknown key '" + key + "'");
    }
  }
  if (!saw_heads || spec.heads.empty()) {
    return std::unexpected("labels.scm: missing non-empty (heads ...)");
  }
  return spec;
}

std::expected<LabelsSpec, std::string> load_labels(
    const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected("labels.scm: cannot open " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof()) {
    return std::unexpected("labels.scm: cannot read " + path.string());
  }
  auto r = parse_labels(ss.str());
  if (!r) return std::unexpected(path.string() + ": " + r.error());
  return r;
}

std::string format_labels(const LabelsSpec& spec) {
  std::ostringstream os;
  os << "(labels\n";
  os << "  (name " << spec.name << ")\n";
  os << "  (schema " << spec.schema << ")\n";
  os << "  (build " << json_string(spec.build) << ")\n";
  os << "  (max-tokens " << spec.max_tokens << ")\n";
  os << "  (heads\n";
  for (size_t h = 0; h < spec.heads.size(); ++h) {
    const HeadSpec& head = spec.heads[h];
    os << "    (" << head.name << " (";
    for (size_t i = 0; i < head.labels.size(); ++i) {
      if (i) os << ' ';
      os << head.labels[i];
    }
    os << ") (temperature " << format_double(head.temperature) << "))";
    if (h + 1 != spec.heads.size()) os << "\n";
  }
  os << "))\n";
  return os.str();
}

namespace {

struct LineReader {
  std::ifstream in;
  size_t line_no = 0;
  explicit LineReader(const std::filesystem::path& path) : in(path) {}
  bool next(std::string* line) {
    while (std::getline(in, *line)) {
      ++line_no;
      bool blank = true;
      for (char c : *line) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
          blank = false;
          break;
        }
      }
      if (!blank) return true;
    }
    return false;
  }
};

std::expected<Item, std::string> parse_item_object(const JsonValue& root,
                                                   size_t line_no) {
  if (root.type != JsonValue::Type::Object) {
    return std::unexpected("line " + std::to_string(line_no) +
                           ": JSON value must be an object");
  }
  Item item;
  const JsonValue* id = root.find("id");
  if (!id || id->type != JsonValue::Type::String) {
    return std::unexpected("line " + std::to_string(line_no) +
                           ": missing string field 'id'");
  }
  item.id = id->string;
  const JsonValue* text = root.find("text");
  if (!text || text->type != JsonValue::Type::String) {
    return std::unexpected("line " + std::to_string(line_no) +
                           ": missing string field 'text'");
  }
  item.text = text->string;
  const JsonValue* ctx = root.find("context");
  if (ctx && ctx->type != JsonValue::Type::Null) {
    if (ctx->type != JsonValue::Type::String) {
      return std::unexpected("line " + std::to_string(line_no) +
                             ": field 'context' must be a string or null");
    }
    item.context = ctx->string;
  }
  return item;
}

}  // namespace

std::expected<std::vector<Item>, std::string> read_items_jsonl(
    const std::filesystem::path& path) {
  LineReader reader(path);
  if (!reader.in) return std::unexpected("cannot open " + path.string());
  std::vector<Item> items;
  std::string line;
  while (reader.next(&line)) {
    std::string err;
    auto root = safetensors::detail::parse_json(line, &err);
    if (!root) {
      return std::unexpected(path.string() + ":" +
                             std::to_string(reader.line_no) + ": " + err);
    }
    auto item = parse_item_object(*root, reader.line_no);
    if (!item) {
      return std::unexpected(path.string() + ": " + item.error());
    }
    items.push_back(std::move(*item));
  }
  if (!reader.in.eof() && !reader.in.good()) {
    return std::unexpected("cannot read " + path.string());
  }
  return items;
}

std::expected<std::vector<Sample>, std::string> read_labeled_jsonl(
    const std::filesystem::path& path, const LabelsSpec& spec) {
  LineReader reader(path);
  if (!reader.in) return std::unexpected("cannot open " + path.string());
  std::vector<Sample> samples;
  std::string line;
  while (reader.next(&line)) {
    std::string err;
    auto root = safetensors::detail::parse_json(line, &err);
    if (!root) {
      return std::unexpected(path.string() + ":" +
                             std::to_string(reader.line_no) + ": " + err);
    }
    auto item = parse_item_object(*root, reader.line_no);
    if (!item) {
      return std::unexpected(path.string() + ": " + item.error());
    }
    const JsonValue* labels = root->find("labels");
    if (!labels || labels->type != JsonValue::Type::Object) {
      return std::unexpected(path.string() + ":" +
                             std::to_string(reader.line_no) +
                             ": missing object field 'labels'");
    }
    Sample sample;
    sample.id = item->id;
    sample.text = item->text;
    sample.context = item->context;
    sample.labels.assign(spec.heads.size(), -1);
    for (size_t h = 0; h < spec.heads.size(); ++h) {
      const JsonValue* v = labels->find(spec.heads[h].name);
      if (!v || v->type == JsonValue::Type::Null) {
        sample.labels[h] = -1;
        continue;
      }
      if (v->type != JsonValue::Type::String) {
        return std::unexpected(path.string() + ":" +
                               std::to_string(reader.line_no) +
                               ": label for head '" + spec.heads[h].name +
                               "' must be a string or null");
      }
      const auto& labels_list = spec.heads[h].labels;
      const auto it = std::find(labels_list.begin(), labels_list.end(), v->string);
      if (it == labels_list.end()) {
        return std::unexpected(path.string() + ":" +
                               std::to_string(reader.line_no) + ": unknown label '" +
                               v->string + "' for head '" +
                               spec.heads[h].name + "'");
      }
      sample.labels[h] =
          static_cast<int32_t>(it - labels_list.begin());
    }
    samples.push_back(std::move(sample));
  }
  if (!reader.in.eof() && !reader.in.good()) {
    return std::unexpected("cannot read " + path.string());
  }
  return samples;
}

std::string scheme_quote(std::string_view text) {
  return "\"" + escape_scheme_body(text) + "\"";
}

namespace {

std::string format_prob2(double p) {
  if (!(p >= 0.0)) p = 0.0;
  if (p > 1.0) p = 1.0;
  const long long cents = static_cast<long long>(std::llround(p * 100.0));
  std::ostringstream os;
  os << (cents / 100) << '.' << std::setw(2) << std::setfill('0') << (cents % 100);
  return os.str();
}

}  // namespace

std::string format_result_sexpr(const Result& result, const LabelsSpec& spec,
                                int64_t top_k) {
  std::ostringstream os;
  os << "(item " << scheme_quote(result.id) << " (model " << spec.name << ' '
     << spec.schema << ' ' << scheme_quote(spec.build) << ')';
  const int64_t heads =
      static_cast<int64_t>(std::min(result.heads.size(), spec.heads.size()));
  for (int64_t h = 0; h < heads; ++h) {
    const HeadSpec& hs = spec.heads[static_cast<size_t>(h)];
    const HeadResult& hr = result.heads[static_cast<size_t>(h)];
    if (hr.top_label < 0 ||
        hr.top_label >= static_cast<int64_t>(hs.labels.size())) {
      continue;
    }
    os << " (" << hs.name << ' '
       << hs.labels[static_cast<size_t>(hr.top_label)] << ' '
       << format_prob2(hr.top_prob);
    const auto& alts = hr.alts;
    const int64_t alt_limit = top_k > 1 ? top_k - 1 : 0;
    for (size_t a = 0;
         a < alts.size() && static_cast<int64_t>(a) < alt_limit; ++a) {
      const int64_t label = alts[a].first;
      if (label < 0 || label >= static_cast<int64_t>(hs.labels.size())) {
        continue;
      }
      os << " (alt " << hs.labels[static_cast<size_t>(label)] << ' '
         << format_prob2(alts[a].second) << ')';
    }
    os << ')';
  }
  os << ')';
  return os.str();
}

struct Classifier::Impl {
  std::filesystem::path model_dir;
  LabelsSpec spec;
  xlmr::Config cfg;
  std::unique_ptr<vocab::XlmrTokenizer> tok;
  std::unique_ptr<xlmr::XlmrEncoder> enc;
  struct HeadW {
    int64_t num_labels = 0;
    std::vector<float> w;
    std::vector<float> b;
  };
  std::vector<HeadW> heads;
  bool use_cuda = false;

  bool run_encoder(const std::vector<Item>& items, int64_t batch_size,
                   int64_t max_tokens,
                   std::vector<std::vector<float>>* pooled_out,
                   Stats* stats) const {
    const size_t n = items.size();
    pooled_out->assign(n, {});
    std::vector<std::vector<int32_t>> all_ids(n);
    std::vector<std::vector<uint8_t>> all_mask(n);
    int64_t max_pos = cfg.max_position_embeddings;
    for (size_t i = 0; i < n; ++i) {
      all_ids[i] = tok->encode(items[i].text, items[i].context, max_tokens);
      if (all_ids[i].empty()) return false;
      if (static_cast<int64_t>(all_ids[i].size()) > max_pos) {
        // Encoding is truncated to max_tokens; reject an overlong explicit
        // limit before the encoder.
        if (static_cast<int64_t>(all_ids[i].size()) >
            std::min<int64_t>(max_pos, 8192 + 2)) {
          return false;
        }
      }
      all_mask[i].assign(all_ids[i].size(), 1);
    }
    const int64_t bs = std::max<int64_t>(1, batch_size);
    constexpr int64_t kMaxRows = 4096;
    const auto t0 = std::chrono::steady_clock::now();
    int64_t peak = 0;
    bool used_cuda = false;
    size_t pos = 0;
    while (pos < n) {
      std::vector<size_t> chunk;
      int64_t cur_max = 0;
      while (pos + chunk.size() < n &&
             static_cast<int64_t>(chunk.size()) < bs) {
        const int64_t len = static_cast<int64_t>(all_ids[pos + chunk.size()].size());
        const int64_t next_max = std::max(cur_max, len);
        const int64_t next_count = static_cast<int64_t>(chunk.size()) + 1;
        if (!chunk.empty() && next_max * next_count > kMaxRows) break;
        chunk.push_back(pos + chunk.size());
        cur_max = next_max;
      }
      std::vector<std::vector<int32_t>> ids;
      std::vector<std::vector<uint8_t>> mask;
      ids.reserve(chunk.size());
      mask.reserve(chunk.size());
      for (size_t gi : chunk) {
        ids.push_back(all_ids[gi]);
        mask.push_back(all_mask[gi]);
      }
      xlmr::Stats fstats;
      std::vector<std::vector<float>> pooled;
      auto res = enc->forward(ids, mask, &pooled, false, stats ? &fstats : nullptr);
      if (!res) {
        return false;
      }
      if (stats) {
        peak = std::max(peak, fstats.peak_device_bytes);
        used_cuda = used_cuda || fstats.cuda;
      }
      for (size_t j = 0; j < chunk.size(); ++j) {
        (*pooled_out)[chunk[j]] = std::move(pooled[j]);
      }
      pos += chunk.size();
    }
    if (stats) {
      const auto t1 = std::chrono::steady_clock::now();
      stats->seconds =
          std::chrono::duration<double>(t1 - t0).count();
      stats->peak_device_bytes = peak;
      stats->cuda = used_cuda;
    }
    return true;
  }

  void compute_logits(const std::vector<std::vector<float>>& pooled,
                      Logits* out) const {
    const size_t n = pooled.size();
    const int64_t hidden = cfg.hidden_size;
    out->assign(n, {});
    for (size_t i = 0; i < n; ++i) {
      (*out)[i].resize(heads.size());
      for (size_t h = 0; h < heads.size(); ++h) {
        const HeadW& hw = heads[h];
        (*out)[i][h].resize(static_cast<size_t>(hw.num_labels));
        const float* p = pooled[i].data();
        for (int64_t l = 0; l < hw.num_labels; ++l) {
          const float* w = hw.w.data() + static_cast<size_t>(l * hidden);
          double sum = static_cast<double>(hw.b[static_cast<size_t>(l)]);
          for (int64_t d = 0; d < hidden; ++d) {
            sum += static_cast<double>(w[d]) * static_cast<double>(p[d]);
          }
          (*out)[i][h][static_cast<size_t>(l)] = sum;
        }
      }
    }
  }
};

Classifier::Classifier() = default;
Classifier::~Classifier() = default;

const LabelsSpec& Classifier::labels() const noexcept { return impl_->spec; }
const xlmr::Config& Classifier::config() const noexcept { return impl_->cfg; }
const std::filesystem::path& Classifier::model_dir() const noexcept {
  return impl_->model_dir;
}
bool Classifier::uses_cuda() const noexcept { return impl_->use_cuda; }

std::expected<std::unique_ptr<Classifier>, std::string> Classifier::load(
    const std::filesystem::path& model_dir,
    const std::filesystem::path& labels_path, bool use_cuda) {
  auto impl = std::unique_ptr<Impl>(new Impl());
  impl->model_dir = model_dir;
  impl->use_cuda = use_cuda;
  const auto lpath =
      labels_path.empty() ? model_dir / "labels.scm" : labels_path;
  auto labels = load_labels(lpath);
  if (!labels) return std::unexpected(labels.error());
  impl->spec = std::move(*labels);
  auto cfg = xlmr::load_config(model_dir);
  if (!cfg) return std::unexpected(cfg.error());
  impl->cfg = *cfg;
  auto tok = vocab::XlmrTokenizer::load(model_dir);
  if (!tok) return std::unexpected(tok.error());
  impl->tok = std::move(*tok);
  auto src = xlmr::detail::WeightSource::open(model_dir);
  if (!src) return std::unexpected(src.error());
  const int64_t hidden = impl->cfg.hidden_size;
  impl->heads.resize(impl->spec.heads.size());
  for (size_t h = 0; h < impl->spec.heads.size(); ++h) {
    const HeadSpec& hs = impl->spec.heads[h];
    const int64_t n = static_cast<int64_t>(hs.labels.size());
    Impl::HeadW& hw = impl->heads[h];
    hw.num_labels = n;
    std::string err;
    const std::string base = "classifier." + hs.name;
    const float* w = src->tensor(base + ".weight", {n, hidden}, &err);
    if (!w) return std::unexpected(err);
    hw.w.assign(w, w + static_cast<size_t>(n * hidden));
    const float* b = src->tensor(base + ".bias", {n}, &err);
    if (!b) return std::unexpected(err);
    hw.b.assign(b, b + static_cast<size_t>(n));
  }
  auto enc = xlmr::XlmrEncoder::load(model_dir, xlmr::DType::F32, use_cuda);
  if (!enc) return std::unexpected(enc.error());
  impl->enc = std::move(*enc);
  std::unique_ptr<Classifier> out(new Classifier());
  out->impl_ = std::move(impl);
  return out;
}

std::expected<void, std::string> Classifier::logits(
    const std::vector<Item>& items, int64_t batch_size, int64_t max_tokens,
    Logits* logits_out, std::vector<std::vector<float>>* pooled_out,
    Stats* stats) const {
  if (!logits_out) return std::unexpected("classify: null logits output");
  const int64_t limit =
      max_tokens > 0 ? max_tokens : impl_->spec.max_tokens;
  if (limit <= 0) return std::unexpected("classify: max_tokens must be > 0");
  std::vector<std::vector<float>> pooled;
  if (!impl_->run_encoder(items, batch_size, limit, &pooled, stats)) {
    return std::unexpected("classify: encoder forward failed");
  }
  impl_->compute_logits(pooled, logits_out);
  if (pooled_out) *pooled_out = std::move(pooled);
  return {};
}

std::expected<std::vector<Result>, std::string> Classifier::classify(
    const std::vector<Item>& items, const ClassifyOptions& options,
    Stats* stats) const {
  const int64_t limit =
      options.max_tokens > 0 ? options.max_tokens : impl_->spec.max_tokens;
  if (limit <= 0) return std::unexpected("classify: max_tokens must be > 0");
  if (options.batch_size <= 0) {
    return std::unexpected("classify: batch_size must be >= 1");
  }
  std::vector<std::vector<float>> pooled;
  if (!impl_->run_encoder(items, options.batch_size, limit, &pooled, stats)) {
    return std::unexpected("classify: encoder forward failed");
  }
  Logits logits_all;
  impl_->compute_logits(pooled, &logits_all);
  std::vector<Result> results(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    Result& res = results[i];
    res.id = items[i].id;
    res.pooled = pooled[i];
    res.embedding = pooled[i];
    if (options.normalize_embedding) {
      xlmr::detail::l2_normalize(res.embedding.data(),
                                 static_cast<int64_t>(res.embedding.size()));
    }
    const auto& item_logits = logits_all[i];
    res.heads.resize(impl_->spec.heads.size());
    for (size_t h = 0; h < impl_->spec.heads.size(); ++h) {
      const HeadSpec& hs = impl_->spec.heads[h];
      const auto& lz = item_logits[h];
      const size_t nl = lz.size();
      const double T = hs.temperature > 0.0 ? hs.temperature : 1.0;
      double mx = -std::numeric_limits<double>::infinity();
      for (double v : lz) mx = std::max(mx, v / T);
      double sum = 0.0;
      std::vector<double> probs(nl, 0.0);
      for (size_t j = 0; j < nl; ++j) {
        probs[j] = std::exp(lz[j] / T - mx);
        sum += probs[j];
      }
      if (sum > 0.0) {
        for (double& p : probs) p /= sum;
      }
      std::vector<std::pair<int64_t, double>> sorted(nl);
      for (size_t j = 0; j < nl; ++j) {
        sorted[j] = {static_cast<int64_t>(j), probs[j]};
      }
      std::sort(sorted.begin(), sorted.end(),
                [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
                });
      HeadResult& hr = res.heads[h];
      hr.probs = probs;
      hr.top_label = sorted.empty() ? 0 : sorted[0].first;
      hr.top_prob = sorted.empty() ? 0.0 : sorted[0].second;
      const int64_t top_k =
          std::clamp<int64_t>(options.top_k, 1, static_cast<int64_t>(nl));
      for (int64_t a = 1; a < top_k && a < static_cast<int64_t>(sorted.size());
           ++a) {
        hr.alts.push_back(sorted[static_cast<size_t>(a)]);
      }
    }
  }
  return results;
}

std::expected<int64_t, std::string> cuda_free_bytes() {
#if defined(SONICBOOM_USE_CUDA)
  int count = 0;
  cudaError_t ce = cudaGetDeviceCount(&count);
  if (ce != cudaSuccess || count <= 0) {
    return std::unexpected("classify: no usable CUDA device");
  }
  size_t free_b = 0;
  size_t total_b = 0;
  ce = cudaMemGetInfo(&free_b, &total_b);
  if (ce != cudaSuccess) {
    return std::unexpected(std::string("classify: cudaMemGetInfo failed: ") +
                           cudaGetErrorString(ce));
  }
  return static_cast<int64_t>(free_b);
#else
  return std::unexpected("classify: built without CUDA");
#endif
}

}  // namespace sonicboom::classify
