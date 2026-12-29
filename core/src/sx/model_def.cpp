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

// The `.def` language: strict reader, schema checks, canonical JSON / text,
// and expansion into the frozen S-Expr v0.1 Document IR. See
// docs/model-definitions.md for the grammar this file implements. Nothing here
// may grow a CUDA, native-torch, Guile or MLIR dependency: the loader is part
// of the core and must behave identically in a CPU-only build.

#include <sonicboom/sx/model_def.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sonicboom::sx {

namespace {

// --- Errors ----------------------------------------------------------------

Error mkerr(ErrorCategory c, SourceLocation loc, std::string message) {
  return Error{c, loc, std::move(message)};
}

// --- UTF-8 -----------------------------------------------------------------

// Validate the whole input as UTF-8 (the .def lexical layer is UTF-8 only).
// On failure `bad` receives the byte offset of the first invalid sequence.
bool valid_utf8(std::string_view s, std::size_t* bad) {
  std::size_t i = 0;
  while (i < s.size()) {
    const auto c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      ++i;
      continue;
    }
    int extra = 0;
    std::uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) {
      extra = 1;
      cp = c & 0x1F;
    } else if ((c & 0xF0) == 0xE0) {
      extra = 2;
      cp = c & 0x0F;
    } else if ((c & 0xF8) == 0xF0) {
      extra = 3;
      cp = c & 0x07;
    } else {
      *bad = i;
      return false;
    }
    if (i + static_cast<std::size_t>(extra) >= s.size()) {
      *bad = i;
      return false;
    }
    for (int k = 1; k <= extra; ++k) {
      const auto d = static_cast<unsigned char>(s[i + k]);
      if ((d & 0xC0) != 0x80) {
        *bad = i;
        return false;
      }
      cp = (cp << 6) | (d & 0x3F);
    }
    if ((extra == 1 && cp < 0x80) || (extra == 2 && cp < 0x800) ||
        (extra == 3 && cp < 0x10000))
      *bad = i; // overlong
    else if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
      *bad = i; // out of range / surrogate
    else {
      i += static_cast<std::size_t>(extra) + 1;
      continue;
    }
    return false;
  }
  return true;
}

// --- AST -------------------------------------------------------------------

// Every node keeps its source position; the canonical printers and expansion
// errors use it. Lists carry their items; atoms carry their decoded value.
struct DefNode {
  enum class Kind : std::uint8_t {
    List,
    Symbol,
    String,
    Int,
    Float,
    Bool,
  };

  Kind kind;
  SourceLocation loc;
  std::string text; // Symbol text / String contents
  std::int64_t i = 0;
  float f = 0.0f;
  bool b = false;
  std::vector<DefNode> items;

  bool is_symbol(std::string_view s) const {
    return kind == Kind::Symbol && text == s;
  }
  bool is_keyword() const {
    return kind == Kind::Symbol && !text.empty() && text[0] == ':';
  }
};

// --- Lexer -----------------------------------------------------------------

enum class TokKind : std::uint8_t {
  LParen,
  RParen,
  Symbol,
  String,
  Int,
  Float,
  Bool,
  End,
};

struct Token {
  TokKind kind;
  SourceLocation loc;
  std::string text{};
  std::int64_t i = 0;
  float f = 0.0f;
  bool b = false;
};

bool is_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}

// The .def symbol alphabet. It deliberately excludes every Scheme reader
// character: quote, quasiquote, unquote, vector/character/comment `#`, pipe
// escapes and commas. There is no dotted-pair syntax because `.` may appear in
// a symbol but is rejected when it is the whole symbol.
bool is_symbol_char(char c) {
  const auto u = static_cast<unsigned char>(c);
  if (u >= 0x80) return false;
  if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
      (c >= '0' && c <= '9'))
    return true;
  switch (c) {
  case '_':
  case '-':
  case '.':
  case '+':
  case '*':
  case '/':
  case '<':
  case '>':
  case '=':
  case '!':
  case '?':
    return true;
  default:
    return false;
  }
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

class Lexer {
public:
  explicit Lexer(std::string_view text) : text_(text) {}

  std::expected<std::vector<Token>, Error> tokenize() {
    std::size_t bad = 0;
    if (!valid_utf8(text_, &bad)) {
      SourceLocation loc;
      std::size_t line = 1, col = 1;
      for (std::size_t k = 0; k < bad; ++k) {
        if (text_[k] == '\n') {
          ++line;
          col = 1;
        } else {
          ++col;
        }
      }
      loc.line = static_cast<int>(line);
      loc.column = static_cast<int>(col);
      return std::unexpected(
          mkerr(ErrorCategory::Lexical, loc, "input is not valid UTF-8"));
    }

    std::vector<Token> out;
    for (;;) {
      skip_space_and_comments();
      if (pos_ >= text_.size()) {
        out.push_back(Token{TokKind::End, loc(), {}, 0, 0.0f, false});
        return out;
      }
      const char c = text_[pos_];
      if (c == '(') {
        Token t{TokKind::LParen, loc()};
        advance();
        out.push_back(std::move(t));
        continue;
      }
      if (c == ')') {
        Token t{TokKind::RParen, loc()};
        advance();
        out.push_back(std::move(t));
        continue;
      }
      if (c == '"') {
        auto s = lex_string();
        if (!s) return std::unexpected(s.error());
        out.push_back(std::move(*s));
        continue;
      }
      if (c == '#') {
        auto t = lex_bool();
        if (!t) return std::unexpected(t.error());
        out.push_back(std::move(*t));
        continue;
      }
      if (c == ':') {
        auto t = lex_keyword();
        if (!t) return std::unexpected(t.error());
        out.push_back(std::move(*t));
        continue;
      }
      if (is_digit(c) || ((c == '+' || c == '-') && pos_ + 1 < text_.size() &&
                          is_digit(text_[pos_ + 1]))) {
        auto t = lex_number();
        if (!t) return std::unexpected(t.error());
        out.push_back(std::move(*t));
        continue;
      }
      if (is_symbol_char(c)) {
        auto t = lex_symbol();
        if (!t) return std::unexpected(t.error());
        out.push_back(std::move(*t));
        continue;
      }
      return std::unexpected(forbidden_char(c));
    }
  }

private:
  std::string_view text_;
  std::size_t pos_ = 0;
  int line_ = 1;
  int col_ = 1;

  SourceLocation loc() const { return SourceLocation{line_, col_}; }

  void advance() {
    if (pos_ >= text_.size()) return;
    if (text_[pos_] == '\n') {
      ++line_;
      col_ = 1;
    } else {
      ++col_;
    }
    ++pos_;
  }

  void skip_space_and_comments() {
    for (;;) {
      while (pos_ < text_.size() && is_space(text_[pos_])) advance();
      if (pos_ < text_.size() && text_[pos_] == ';') {
        while (pos_ < text_.size() && text_[pos_] != '\n') advance();
        continue;
      }
      return;
    }
  }

  bool at_delimiter(std::size_t p) const {
    return p >= text_.size() || is_space(text_[p]) || text_[p] == '(' ||
           text_[p] == ')' || text_[p] == ';';
  }

  Error forbidden_char(char c) const {
    std::string what;
    switch (c) {
    case '\'':
      what = "quote (')";
      break;
    case '`':
      what = "quasiquote (`)";
      break;
    case ',':
      what = "unquote (,)";
      break;
    case '|':
      what = "pipe-escaped symbols (|sym|)";
      break;
    case '[':
    case ']':
      what = "square-bracket syntax";
      break;
    case '{':
    case '}':
      what = "brace syntax";
      break;
    case '\\':
      what = "backslash escapes outside a string";
      break;
    default:
      what = std::string("character '") + c + "'";
      break;
    }
    return mkerr(ErrorCategory::Lexical, loc(),
                 what + " is not part of the .def language");
  }

  std::expected<Token, Error> lex_bool() {
    const SourceLocation start = loc();
    // Reject every Scheme `#` form with a message that names it.
    if (pos_ + 1 < text_.size() && text_[pos_ + 1] == '(')
      return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                   "vectors #(...) are not allowed"));
    if (pos_ + 1 < text_.size() && text_[pos_ + 1] == '\\')
      return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                   "character literals #\\x are not allowed"));
    if (pos_ + 1 < text_.size() && text_[pos_ + 1] == '|')
      return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                   "block comments #|...|# are not allowed"));
    if (pos_ + 1 < text_.size() && text_[pos_ + 1] == ';')
      return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                   "datum comments #; are not allowed"));
    if (pos_ + 1 >= text_.size() ||
        (text_[pos_ + 1] != 't' && text_[pos_ + 1] != 'f'))
      return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                   "only #t and #f are allowed after '#'"));
    const bool value = text_[pos_ + 1] == 't';
    advance();
    advance();
    if (!at_delimiter(pos_))
      return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                   "#t/#f must be followed by a delimiter"));
    Token t{TokKind::Bool, start};
    t.b = value;
    return t;
  }

  std::expected<Token, Error> lex_keyword() {
    const SourceLocation start = loc();
    advance(); // ':'
    if (pos_ >= text_.size() || !is_symbol_char(text_[pos_]))
      return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                   "keyword ':' must be followed by a name"));
    std::string s = ":";
    while (pos_ < text_.size() && is_symbol_char(text_[pos_])) {
      if (text_[pos_] == ':') break;
      s.push_back(text_[pos_]);
      advance();
    }
    if (pos_ < text_.size() && !at_delimiter(pos_))
      return std::unexpected(mkerr(
          ErrorCategory::Lexical, start,
          "keyword contains a character outside the .def symbol set"));
    Token t{TokKind::Symbol, start};
    t.text = std::move(s);
    return t;
  }

  std::expected<Token, Error> lex_symbol() {
    const SourceLocation start = loc();
    std::string s;
    while (pos_ < text_.size() && is_symbol_char(text_[pos_])) {
      s.push_back(text_[pos_]);
      advance();
    }
    if (!at_delimiter(pos_))
      return std::unexpected(mkerr(
          ErrorCategory::Lexical, loc(),
          "symbol contains a character outside the .def symbol set"));
    if (s == ".")
      return std::unexpected(mkerr(ErrorCategory::Syntax, start,
                                   "dotted pairs (a . b) are not allowed"));
    Token t{TokKind::Symbol, start};
    t.text = std::move(s);
    return t;
  }

  std::expected<Token, Error> lex_number() {
    const SourceLocation start = loc();
    const std::size_t begin = pos_;
    if (text_[pos_] == '+' || text_[pos_] == '-') advance();
    while (pos_ < text_.size() && is_digit(text_[pos_])) advance();
    bool is_float = false;
    if (pos_ < text_.size() && text_[pos_] == '.') {
      is_float = true;
      advance();
      if (pos_ >= text_.size() || !is_digit(text_[pos_]))
        return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                     "a float needs digits after the decimal "
                                     "point"));
      while (pos_ < text_.size() && is_digit(text_[pos_])) advance();
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      is_float = true;
      advance();
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-'))
        advance();
      if (pos_ >= text_.size() || !is_digit(text_[pos_]))
        return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                     "an exponent needs at least one digit"));
      while (pos_ < text_.size() && is_digit(text_[pos_])) advance();
    }
    if (!at_delimiter(pos_))
      return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                   "malformed number"));
    const std::string lit(text_.substr(begin, pos_ - begin));
    Token t{TokKind::Int, start};
    if (!is_float) {
      errno = 0;
      char* end = nullptr;
      const long long v = std::strtoll(lit.c_str(), &end, 10);
      if (errno == ERANGE || !end || *end != '\0')
        return std::unexpected(mkerr(ErrorCategory::Lexical, start,
                                     "integer literal out of range"));
      t.i = static_cast<std::int64_t>(v);
      t.kind = TokKind::Int;
      return t;
    }
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(lit.c_str(), &end);
    if (errno == ERANGE || !end || *end != '\0' || !std::isfinite(v))
      return std::unexpected(
          mkerr(ErrorCategory::Lexical, start, "float literal out of range"));
    t.f = v;
    t.kind = TokKind::Float;
    return t;
  }

  std::expected<Token, Error> lex_string() {
    const SourceLocation start = loc();
    advance(); // opening quote
    std::string s;
    for (;;) {
      if (pos_ >= text_.size())
        return std::unexpected(
            mkerr(ErrorCategory::Syntax, start, "unterminated string"));
      const char c = text_[pos_];
      if (c == '"') {
        advance();
        break;
      }
      if (c == '\\') {
        advance();
        if (pos_ >= text_.size())
          return std::unexpected(
              mkerr(ErrorCategory::Syntax, start, "unterminated string"));
        const char e = text_[pos_];
        switch (e) {
        case '"':
          s.push_back('"');
          break;
        case '\\':
          s.push_back('\\');
          break;
        case 'n':
          s.push_back('\n');
          break;
        case 't':
          s.push_back('\t');
          break;
        case 'r':
          s.push_back('\r');
          break;
        default:
          return std::unexpected(mkerr(
              ErrorCategory::Lexical, loc(),
              std::string("invalid string escape '\\") + e +
                  "' (allowed: \\\" \\\\ \\n \\t \\r)"));
        }
        advance();
        continue;
      }
      if (c == '\n' || c == '\r')
        return std::unexpected(
            mkerr(ErrorCategory::Syntax, start, "unterminated string"));
      if (static_cast<unsigned char>(c) < 0x20)
        return std::unexpected(mkerr(
            ErrorCategory::Lexical, loc(),
            "raw control character in string (use an escape)"));
      s.push_back(c);
      advance();
    }
    Token t{TokKind::String, start};
    t.text = std::move(s);
    return t;
  }
};

// --- Reader ----------------------------------------------------------------

class Reader {
public:
  explicit Reader(std::vector<Token> tokens) : tokens_(std::move(tokens)) {}

  std::expected<DefNode, Error> read_root() {
    if (peek().kind == TokKind::End)
      return std::unexpected(
          mkerr(ErrorCategory::Syntax, peek().loc, "empty document"));
    auto n = read_one();
    if (!n) return std::unexpected(n.error());
    if (peek().kind != TokKind::End)
      return std::unexpected(mkerr(ErrorCategory::Syntax, peek().loc,
                                   "unexpected trailing form after the "
                                   "model-def definition"));
    return n;
  }

private:
  std::vector<Token> tokens_;
  std::size_t pos_ = 0;

  const Token& peek() const { return tokens_[pos_]; }
  const Token& next() { return tokens_[pos_++]; }

  std::expected<DefNode, Error> read_one() {
    const Token& t = peek();
    switch (t.kind) {
    case TokKind::End:
      return std::unexpected(
          mkerr(ErrorCategory::Syntax, t.loc, "unexpected end of input"));
    case TokKind::RParen:
      return std::unexpected(
          mkerr(ErrorCategory::Syntax, t.loc, "unexpected ')'"));
    case TokKind::LParen: {
      DefNode list;
      list.kind = DefNode::Kind::List;
      list.loc = t.loc;
      next();
      while (peek().kind != TokKind::RParen) {
        if (peek().kind == TokKind::End)
          return std::unexpected(mkerr(ErrorCategory::Syntax, list.loc,
                                       "unterminated list"));
        auto item = read_one();
        if (!item) return std::unexpected(item.error());
        list.items.push_back(std::move(*item));
      }
      next(); // ')'
      return list;
    }
    case TokKind::Symbol: {
      DefNode n;
      n.kind = DefNode::Kind::Symbol;
      n.loc = t.loc;
      n.text = t.text;
      next();
      return n;
    }
    case TokKind::String: {
      DefNode n;
      n.kind = DefNode::Kind::String;
      n.loc = t.loc;
      n.text = t.text;
      next();
      return n;
    }
    case TokKind::Int: {
      DefNode n;
      n.kind = DefNode::Kind::Int;
      n.loc = t.loc;
      n.i = t.i;
      next();
      return n;
    }
    case TokKind::Float: {
      DefNode n;
      n.kind = DefNode::Kind::Float;
      n.loc = t.loc;
      n.f = t.f;
      next();
      return n;
    }
    case TokKind::Bool: {
      DefNode n;
      n.kind = DefNode::Kind::Bool;
      n.loc = t.loc;
      n.b = t.b;
      next();
      return n;
    }
    }
    return std::unexpected(
        mkerr(ErrorCategory::Syntax, t.loc, "unexpected token"));
  }
};

// --- Number formatting -----------------------------------------------------

// The canonical float32 literal: the shortest decimal with one significant
// digit before the point (as printed by "%.*e") that reads back as exactly the
// same float32, laid out in fixed notation when the decimal exponent is in
// [-4, 6) and in scientific notation otherwise. The algorithm is specified in
// docs/model-definitions.md so the C++ reader and tools/def_parser.py produce
// byte-identical text.
std::string format_f32(float v) {
  if (v == 0.0f) return std::signbit(v) ? "-0.0" : "0.0";
  const bool neg = std::signbit(v);
  const double dv = static_cast<double>(v);
  char buf[64];
  std::string mant;
  int exp10 = 0;
  for (int p = 1; p <= 9; ++p) {
    std::snprintf(buf, sizeof buf, "%.*e", p - 1, dv);
    const float back = std::strtof(buf, nullptr);
    if (back == v) break;
  }
  const char* s = buf;
  if (*s == '-') ++s;
  while (*s && *s != 'e' && *s != 'E') {
    if (*s != '.') mant.push_back(*s);
    ++s;
  }
  exp10 = std::atoi(s + 1);
  while (mant.size() > 1 && mant.back() == '0') mant.pop_back();

  std::string out;
  if (neg) out.push_back('-');
  if (exp10 >= -4 && exp10 < 6) {
    if (exp10 >= 0) {
      const std::size_t int_digits = static_cast<std::size_t>(exp10) + 1;
      if (mant.size() > int_digits) {
        out.append(mant, 0, int_digits);
        out.push_back('.');
        out.append(mant, int_digits, std::string::npos);
      } else {
        out += mant;
        out.append(int_digits - mant.size(), '0');
        out += ".0";
      }
    } else {
      out += "0.";
      out.append(static_cast<std::size_t>(-exp10) - 1, '0');
      out += mant;
    }
    return out;
  }
  out.push_back(mant[0]);
  if (mant.size() > 1) {
    out.push_back('.');
    out.append(mant, 1, std::string::npos);
  }
  out.push_back('e');
  if (exp10 >= 0)
    out.push_back('+');
  else {
    out.push_back('-');
    exp10 = -exp10;
  }
  std::string digits = std::to_string(exp10);
  if (digits.size() < 2) digits.insert(digits.begin(), '0');
  out += digits;
  return out;
}

std::string escape_def_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (char c : s) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\t':
      out += "\\t";
      break;
    case '\r':
      out += "\\r";
      break;
    default:
      out.push_back(c);
      break;
    }
  }
  out.push_back('"');
  return out;
}

std::string escape_json_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  static const char* kHex = "0123456789abcdef";
  for (char c : s) {
    const auto u = static_cast<unsigned char>(c);
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (u < 0x20) {
        out += "\\u00";
        out.push_back(kHex[u >> 4]);
        out.push_back(kHex[u & 0xF]);
      } else {
        out.push_back(c);
      }
      break;
    }
  }
  out.push_back('"');
  return out;
}

// --- Canonical printers ----------------------------------------------------

std::string render_inline(const DefNode& n);

std::string render_inline(const DefNode& n) {
  switch (n.kind) {
  case DefNode::Kind::Symbol:
    return n.text;
  case DefNode::Kind::String:
    return escape_def_string(n.text);
  case DefNode::Kind::Int:
    return std::to_string(n.i);
  case DefNode::Kind::Float:
    return format_f32(n.f);
  case DefNode::Kind::Bool:
    return n.b ? "#t" : "#f";
  case DefNode::Kind::List: {
    std::string out = "(";
    for (std::size_t k = 0; k < n.items.size(); ++k) {
      if (k) out.push_back(' ');
      out += render_inline(n.items[k]);
    }
    out.push_back(')');
    return out;
  }
  }
  return {};
}

class Pretty {
public:
  static constexpr std::size_t kWidth = 76;

  std::string render(const DefNode& root) {
    print(root, 0);
    put("\n");
    return out_;
  }

private:
  std::string out_;
  std::size_t col_ = 0;

  void put(std::string_view s) { out_ += s; col_ += s.size(); }
  void newline(int indent) {
    out_.push_back('\n');
    out_.append(static_cast<std::size_t>(indent), ' ');
    col_ = static_cast<std::size_t>(indent);
  }

  bool is_model_def(const DefNode& n) const {
    return n.kind == DefNode::Kind::List && !n.items.empty() &&
           n.items[0].is_symbol("model-def");
  }

  void print(const DefNode& n, int indent) {
    if (n.kind != DefNode::Kind::List) {
      put(render_inline(n));
      return;
    }
    if (is_model_def(n) && n.items.size() >= 3) {
      // The canonical header order is fixed; a definition may write its keys
      // in any order but they are always emitted in this one.
      static const char* const kOrder[] = {":version", ":name",  ":params",
                                           ":inputs",  ":outputs", ":ops",
                                           ":body"};
      put("(model-def");
      for (const char* key : kOrder) {
        for (std::size_t k = 1; k + 1 < n.items.size(); k += 2) {
          if (!n.items[k].is_symbol(key)) continue;
          newline(indent + 2);
          put(key);
          const std::string value = render_inline(n.items[k + 1]);
          if (col_ + 1 + value.size() <= kWidth) {
            put(" ");
            put(value);
          } else {
            newline(indent + 4);
            print(n.items[k + 1], indent + 4);
          }
          break;
        }
      }
      newline(indent);
      put(")");
      return;
    }
    const std::string flat = render_inline(n);
    if (col_ + flat.size() <= kWidth) {
      put(flat);
      return;
    }
    put("(");
    std::size_t start = 0;
    if (!n.items.empty() && n.items[0].kind == DefNode::Kind::Symbol) {
      put(n.items[0].text);
      start = 1;
    }
    for (std::size_t k = start; k < n.items.size(); ++k) {
      const std::string item = render_inline(n.items[k]);
      if (col_ + 1 + item.size() <= kWidth) {
        put(" ");
        put(item);
      } else {
        newline(indent + 2);
        print(n.items[k], indent + 2);
      }
    }
    newline(indent);
    put(")");
  }
};

// --- JSON dump -------------------------------------------------------------

void json_node(const DefNode& n, std::string& out) {
  switch (n.kind) {
  case DefNode::Kind::List:
    out += "{\"list\":[";
    for (std::size_t k = 0; k < n.items.size(); ++k) {
      if (k) out.push_back(',');
      json_node(n.items[k], out);
    }
    out += "]}";
    return;
  case DefNode::Kind::Symbol:
    out += "{\"sym\":" + escape_json_string(n.text) + "}";
    return;
  case DefNode::Kind::String:
    out += "{\"str\":" + escape_json_string(n.text) + "}";
    return;
  case DefNode::Kind::Int:
    out += "{\"int\":\"" + std::to_string(n.i) + "\"}";
    return;
  case DefNode::Kind::Float:
    out += "{\"float\":\"" + format_f32(n.f) + "\"}";
    return;
  case DefNode::Kind::Bool:
    out += n.b ? "{\"bool\":true}" : "{\"bool\":false}";
    return;
  }
}

// --- Schema ----------------------------------------------------------------

bool dtype_from_name(std::string_view name, DType* out) {
  static const struct {
    std::string_view name;
    DType d;
  } kTable[] = {
      {"float32", DType::Float32}, {"float16", DType::Float16},
      {"bfloat16", DType::BFloat16}, {"float64", DType::Float64},
      {"int8", DType::Int8},       {"uint8", DType::UInt8},
      {"int16", DType::Int16},     {"int32", DType::Int32},
      {"int64", DType::Int64},     {"bool", DType::Bool},
  };
  for (const auto& e : kTable) {
    if (e.name == name) {
      *out = e.d;
      return true;
    }
  }
  return false;
}

// A shape dimension in the header: an integer literal or a parameter symbol.
struct DimSpec {
  bool is_symbol = false;
  std::string symbol;
  std::int64_t value = 0;
};

struct ParamDef {
  std::string name;
  SourceLocation loc;
  bool is_int = true;
  std::int64_t i = 0;
  double f = 0.0;
};

struct IODecl {
  std::string name;
  DType dtype = DType::Float32;
  std::vector<DimSpec> dims;
  SourceLocation loc;
};

struct OpDef {
  std::string name;
  std::vector<std::string> params;
  std::vector<DefNode> body;
  SourceLocation loc;
};

struct ModelDef {
  std::string name;
  std::vector<ParamDef> params;
  std::vector<IODecl> inputs;
  std::vector<IODecl> outputs;
  std::vector<OpDef> ops;
  std::vector<DefNode> body;
};

std::expected<DimSpec, Error> parse_dim(const DefNode& n) {
  if (n.kind == DefNode::Kind::Int) {
    if (n.i < 0)
      return std::unexpected(
          mkerr(ErrorCategory::Semantic, n.loc, "shape dimensions must be "
                                               "non-negative"));
    DimSpec d;
    d.value = n.i;
    return d;
  }
  if (n.kind == DefNode::Kind::Symbol && !n.is_keyword()) {
    DimSpec d;
    d.is_symbol = true;
    d.symbol = n.text;
    return d;
  }
  return std::unexpected(mkerr(
      ErrorCategory::Syntax, n.loc,
      "a shape dimension must be an integer or a parameter symbol"));
}

std::expected<std::vector<DimSpec>, Error> parse_dims(const DefNode& n) {
  if (n.kind != DefNode::Kind::List)
    return std::unexpected(mkerr(ErrorCategory::Syntax, n.loc,
                                 "expected a shape list (dims...)"));
  std::vector<DimSpec> out;
  for (const auto& item : n.items) {
    auto d = parse_dim(item);
    if (!d) return std::unexpected(d.error());
    out.push_back(std::move(*d));
  }
  return out;
}

std::expected<IODecl, Error> parse_io(const DefNode& n, std::string_view what) {
  if (n.kind != DefNode::Kind::List || n.items.size() != 3 ||
      n.items[0].kind != DefNode::Kind::Symbol || n.items[0].is_keyword())
    return std::unexpected(mkerr(ErrorCategory::Syntax, n.loc,
                                 std::string("expected (") + std::string(what) +
                                     " <name> <dtype> (<dims...>))"));
  if (n.items[1].kind != DefNode::Kind::Symbol || n.items[1].is_keyword())
    return std::unexpected(
        mkerr(ErrorCategory::Syntax, n.items[1].loc, "expected a dtype symbol"));
  IODecl d;
  d.name = n.items[0].text;
  d.loc = n.loc;
  if (!dtype_from_name(n.items[1].text, &d.dtype))
    return std::unexpected(mkerr(ErrorCategory::Semantic, n.items[1].loc,
                                 "invalid dtype '" + n.items[1].text + "'"));
  auto dims = parse_dims(n.items[2]);
  if (!dims) return std::unexpected(dims.error());
  d.dims = std::move(*dims);
  return d;
}

std::expected<ModelDef, Error> validate_schema(const DefNode& root) {
  if (root.kind != DefNode::Kind::List || root.items.empty() ||
      !root.items[0].is_symbol("model-def"))
    return std::unexpected(mkerr(
        ErrorCategory::Syntax,
        root.kind == DefNode::Kind::List ? root.loc : root.loc,
        "a .def file must be one (model-def ...) form"));

  ModelDef def;
  std::map<std::string, bool> seen;
  const DefNode* version = nullptr;
  const DefNode* name = nullptr;
  const DefNode* params = nullptr;
  const DefNode* inputs = nullptr;
  const DefNode* outputs = nullptr;
  const DefNode* ops = nullptr;
  const DefNode* body = nullptr;

  if ((root.items.size() - 1) % 2 != 0)
    return std::unexpected(mkerr(
        ErrorCategory::Syntax, root.loc,
        "model-def header is a list of :key value pairs"));

  for (std::size_t k = 1; k < root.items.size(); k += 2) {
    const DefNode& key = root.items[k];
    const DefNode& value = root.items[k + 1];
    if (!key.is_keyword())
      return std::unexpected(mkerr(ErrorCategory::Syntax, key.loc,
                                   "expected a :key keyword"));
    if (seen.count(key.text))
      return std::unexpected(mkerr(ErrorCategory::Syntax, key.loc,
                                   "duplicate header key " + key.text));
    seen[key.text] = true;
    if (key.text == ":version")
      version = &value;
    else if (key.text == ":name")
      name = &value;
    else if (key.text == ":params")
      params = &value;
    else if (key.text == ":inputs")
      inputs = &value;
    else if (key.text == ":outputs")
      outputs = &value;
    else if (key.text == ":ops")
      ops = &value;
    else if (key.text == ":body")
      body = &value;
    else
      return std::unexpected(mkerr(ErrorCategory::Unsupported, key.loc,
                                   "unknown header key " + key.text));
  }

  auto missing = [](std::string_view key, SourceLocation loc) {
    return mkerr(ErrorCategory::Syntax, loc,
                 std::string("missing required header key ") +
                     std::string(key));
  };
  if (!version) return std::unexpected(missing(":version", root.loc));
  if (!name) return std::unexpected(missing(":name", root.loc));
  if (!inputs) return std::unexpected(missing(":inputs", root.loc));
  if (!outputs) return std::unexpected(missing(":outputs", root.loc));
  if (!body) return std::unexpected(missing(":body", root.loc));

  if (version->kind != DefNode::Kind::Int || version->i != 1)
    return std::unexpected(mkerr(ErrorCategory::Unsupported, version->loc,
                                 "unsupported .def version (expected 1)"));
  if (name->kind != DefNode::Kind::String)
    return std::unexpected(mkerr(ErrorCategory::Syntax, name->loc,
                                 ":name must be a string"));
  def.name = name->text;

  std::set<std::string> param_names;
  if (params) {
    if (params->kind != DefNode::Kind::List)
      return std::unexpected(mkerr(ErrorCategory::Syntax, params->loc,
                                   ":params must be a list"));
    for (const auto& p : params->items) {
      if (p.kind != DefNode::Kind::List || p.items.size() != 2 ||
          p.items[0].kind != DefNode::Kind::Symbol ||
          p.items[0].is_keyword())
        return std::unexpected(mkerr(ErrorCategory::Syntax, p.loc,
                                     "expected (name value) in :params"));
      if (!param_names.insert(p.items[0].text).second)
        return std::unexpected(mkerr(ErrorCategory::Semantic, p.loc,
                                     "duplicate parameter '" +
                                         p.items[0].text + "'"));
      ParamDef pd;
      pd.name = p.items[0].text;
      pd.loc = p.loc;
      if (p.items[1].kind == DefNode::Kind::Int) {
        pd.is_int = true;
        pd.i = p.items[1].i;
        pd.f = static_cast<double>(p.items[1].i);
      } else if (p.items[1].kind == DefNode::Kind::Float) {
        pd.is_int = false;
        pd.f = static_cast<double>(p.items[1].f);
      } else {
        return std::unexpected(
            mkerr(ErrorCategory::Syntax, p.items[1].loc,
                  "a parameter value must be an integer or float"));
      }
      def.params.push_back(std::move(pd));
    }
  }

  auto parse_io_list = [](const DefNode& list, std::string_view what,
                          std::vector<IODecl>* out) -> std::optional<Error> {
    if (list.kind != DefNode::Kind::List)
      return mkerr(ErrorCategory::Syntax, list.loc,
                   std::string(what) + " must be a list");
    std::set<std::string> names;
    for (const auto& item : list.items) {
      auto io = parse_io(item, what);
      if (!io) return io.error();
      if (!names.insert(io->name).second)
        return mkerr(ErrorCategory::Semantic, io->loc,
                     "duplicate " + std::string(what) + " name '" + io->name +
                         "'");
      out->push_back(std::move(*io));
    }
    return std::nullopt;
  };
  if (auto err = parse_io_list(*inputs, "input", &def.inputs))
    return std::unexpected(*err);
  if (auto err = parse_io_list(*outputs, "output", &def.outputs))
    return std::unexpected(*err);
  if (def.outputs.empty())
    return std::unexpected(mkerr(ErrorCategory::Syntax, outputs->loc,
                                 ":outputs must declare at least one value"));

  if (ops) {
    if (ops->kind != DefNode::Kind::List)
      return std::unexpected(
          mkerr(ErrorCategory::Syntax, ops->loc, ":ops must be a list"));
    std::set<std::string> op_names;
    for (const auto& form : ops->items) {
      if (form.kind != DefNode::Kind::List || form.items.size() < 4 ||
          !form.items[0].is_symbol("define-op"))
        return std::unexpected(mkerr(
            ErrorCategory::Syntax, form.loc,
            "expected (define-op <name> (<param>...) <expr>...) in :ops"));
      if (form.items[1].kind != DefNode::Kind::Symbol ||
          form.items[1].is_keyword())
        return std::unexpected(mkerr(ErrorCategory::Syntax, form.items[1].loc,
                                     "define-op needs a name symbol"));
      OpDef op;
      op.name = form.items[1].text;
      op.loc = form.loc;
      if (!op_names.insert(op.name).second)
        return std::unexpected(mkerr(ErrorCategory::Semantic, form.loc,
                                     "duplicate define-op '" + op.name + "'"));
      const DefNode& plist = form.items[2];
      if (plist.kind != DefNode::Kind::List)
        return std::unexpected(mkerr(
            ErrorCategory::Syntax, plist.loc,
            "define-op parameters must be a list of symbols"));
      std::set<std::string> op_params;
      for (const auto& p : plist.items) {
        if (p.kind != DefNode::Kind::Symbol || p.is_keyword())
          return std::unexpected(mkerr(ErrorCategory::Syntax, p.loc,
                                       "define-op parameter must be a symbol"));
        if (!op_params.insert(p.text).second)
          return std::unexpected(mkerr(ErrorCategory::Semantic, p.loc,
                                       "duplicate define-op parameter '" +
                                           p.text + "'"));
        op.params.push_back(p.text);
      }
      for (std::size_t k = 3; k < form.items.size(); ++k)
        op.body.push_back(form.items[k]);
      def.ops.push_back(std::move(op));
    }
  }

  if (body->kind != DefNode::Kind::List || body->items.empty())
    return std::unexpected(mkerr(ErrorCategory::Syntax, body->loc,
                                 ":body must be a non-empty list of "
                                 "expressions"));
  def.body = body->items;
  return def;
}

// --- Expansion -------------------------------------------------------------

const char* const kBuiltinOps[] = {
    "add",      "mul",       "relu",     "sigmoid", "silu",
    "gelu",     "tanh",      "exp",      "sin",     "cos",
    "sqrt",     "mish",      "matmul",   "bmm",     "gemm",
    "reshape",  "permute",   "slice",    "concat",  "softmax",
    "layer_norm", "rms_norm", "embedding", "conv1d", "pad",
    "repeat_interleave",     "chunk",    "l2_normalize",
    "scale",    "add_bias",  "elu",      "cumsum",  "greater",
    "stft",     "overlap_add", "remainder", "clamp", "sub", "div",
    "conv2d",   "conv_transpose2d", "gdn_recurrence",
};

bool is_builtin(std::string_view name) {
  for (const char* b : kBuiltinOps)
    if (name == b) return true;
  return false;
}

bool is_special_form(std::string_view name) {
  return name == "weight" || name == "prefix" || name == "cat" ||
         name == "let" || name == "repeat" || name == "ref" ||
         name == "values";
}

struct TensorV {
  std::string name;
  TensorType type;
};
struct TupleV {
  std::vector<TensorV> items;
};
struct ScalarV {
  bool is_int = true;
  std::int64_t i = 0;
  double f = 0.0;
};
struct StringV {
  std::string s;
};
struct BoolV {
  bool b = false;
};
using Value = std::variant<TensorV, TupleV, ScalarV, StringV, BoolV>;

struct AttrV {
  enum class Kind : std::uint8_t {
    Int,
    Float,
    String,
    Bool,
    Ints,
    Floats,
    Strings,
    Bools,
  };
  Kind kind = Kind::Int;
  std::int64_t i = 0;
  double f = 0.0;
  std::string s;
  bool b = false;
  std::vector<std::int64_t> ints;
  std::vector<double> floats;
  std::vector<std::string> strings;
  std::vector<bool> bools;
};

using AttrList = std::vector<std::pair<std::string, AttrV>>;

struct Env {
  std::vector<std::map<std::string, Value>> scopes;
  std::vector<std::map<std::string, std::int64_t>> templates;

  Env() {
    scopes.emplace_back();
    templates.emplace_back();
  }
  const Value* lookup(const std::string& name) const {
    for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
      auto f = it->find(name);
      if (f != it->end()) return &f->second;
    }
    return nullptr;
  }
};

struct ExpandState {
  const ModelDef& def;
  Graph graph{};
  std::map<std::string, ScalarV> params{};
  std::map<std::string, std::string> logical_to_state{};
  std::map<std::string, std::size_t> param_index{};
  std::set<std::string> used_names{};
  std::int64_t counter = 0;
  std::int64_t node_budget = 4000000;
  std::vector<std::string> call_stack{};
  std::map<std::string, const OpDef*> op_map{};
};

std::string fresh_name(ExpandState& st) {
  for (;;) {
    std::string name = "%v" + std::to_string(st.counter++);
    if (st.used_names.insert(name).second) return name;
  }
}

std::expected<std::string, Error> subst_template(std::string_view s,
                                                 const Env& env,
                                                 SourceLocation loc) {
  const auto& tmpl = env.templates.back();
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    if (s[i] == '{') {
      if (i + 1 < s.size() && s[i + 1] == '{') {
        out.push_back('{');
        i += 2;
        continue;
      }
      const std::size_t close = s.find('}', i + 1);
      if (close == std::string_view::npos)
        return std::unexpected(
            mkerr(ErrorCategory::Semantic, loc, "unterminated '{' in string"));
      const std::string name(s.substr(i + 1, close - i - 1));
      auto it = tmpl.find(name);
      if (it == tmpl.end())
        return std::unexpected(mkerr(
            ErrorCategory::Semantic, loc,
            "unknown template variable '{" + name + "}'"));
      out += std::to_string(it->second);
      i = close + 1;
      continue;
    }
    if (s[i] == '}') {
      if (i + 1 < s.size() && s[i + 1] == '}') {
        out.push_back('}');
        i += 2;
        continue;
      }
      return std::unexpected(
          mkerr(ErrorCategory::Semantic, loc, "unmatched '}' in string"));
    }
    out.push_back(s[i]);
    ++i;
  }
  return out;
}

std::expected<ScalarV, Error> scalar_of(const Value& v, SourceLocation loc) {
  if (const auto* s = std::get_if<ScalarV>(&v)) return *s;
  return std::unexpected(
      mkerr(ErrorCategory::Semantic, loc, "expected a number"));
}

std::expected<std::string, Error> string_of(const Value& v,
                                            SourceLocation loc) {
  if (const auto* s = std::get_if<StringV>(&v)) return s->s;
  return std::unexpected(
      mkerr(ErrorCategory::Semantic, loc, "expected a string"));
}

std::expected<const TensorV*, Error> tensor_of(const Value& v,
                                               SourceLocation loc) {
  if (const auto* t = std::get_if<TensorV>(&v)) return t;
  return std::unexpected(
      mkerr(ErrorCategory::Semantic, loc, "expected a tensor value"));
}

Value eval_atom(const DefNode& n, Env& env, ExpandState& st);

std::expected<Value, Error> eval(const DefNode& n, Env& env,
                                 ExpandState& st);

// Resolve an integer shape/loop expression: an integer literal or a symbol
// bound to an integer (a parameter or a repeat variable).
std::expected<std::int64_t, Error> eval_int(const DefNode& n, Env& env,
                                            ExpandState& st,
                                            std::string_view what) {
  if (n.kind == DefNode::Kind::Int) return n.i;
  if (n.kind == DefNode::Kind::Symbol && !n.is_keyword()) {
    if (const Value* v = env.lookup(n.text)) {
      if (const auto* s = std::get_if<ScalarV>(v)) {
        if (!s->is_int)
          return std::unexpected(mkerr(
              ErrorCategory::Semantic, n.loc,
              std::string(what) + " must be an integer, '" + n.text +
                  "' is a float"));
        return s->i;
      }
      return std::unexpected(mkerr(
          ErrorCategory::Semantic, n.loc,
          std::string(what) + " must be an integer, '" + n.text +
              "' is not a number"));
    }
    auto it = st.params.find(n.text);
    if (it != st.params.end()) {
      if (!it->second.is_int)
        return std::unexpected(mkerr(
            ErrorCategory::Semantic, n.loc,
            std::string(what) + " must be an integer, parameter '" + n.text +
                "' is a float"));
      return it->second.i;
    }
    return std::unexpected(mkerr(ErrorCategory::Semantic, n.loc,
                                 "unknown symbol '" + n.text + "'"));
  }
  return std::unexpected(mkerr(
      ErrorCategory::Semantic, n.loc,
      std::string(what) + " must be an integer or an integer parameter"));
}

Value eval_atom(const DefNode& n, Env& env, ExpandState& st) {
  switch (n.kind) {
  case DefNode::Kind::Int: {
    ScalarV s;
    s.is_int = true;
    s.i = n.i;
    s.f = static_cast<double>(n.i);
    return s;
  }
  case DefNode::Kind::Float: {
    ScalarV s;
    s.is_int = false;
    s.f = static_cast<double>(n.f);
    return s;
  }
  case DefNode::Kind::Bool:
    return BoolV{n.b};
  case DefNode::Kind::String: {
    auto s = subst_template(n.text, env, n.loc);
    if (!s) return StringV{"<error>"};
    return StringV{*s};
  }
  case DefNode::Kind::Symbol: {
    if (const Value* v = env.lookup(n.text)) return *v;
    auto it = st.params.find(n.text);
    if (it != st.params.end()) return it->second;
    return StringV{"<error>"};
  }
  case DefNode::Kind::List:
    break;
  }
  return StringV{"<error>"};
}

// Add a bound weight parameter (deduplicated by bound name) and return its
// value. The logical name is translated through weights.map.
std::expected<TensorV, Error> add_weight(ExpandState& st,
                                         const std::string& logical,
                                         DType dtype,
                                         std::vector<std::int64_t> dims,
                                         SourceLocation loc) {
  std::string bound = logical;
  auto m = st.logical_to_state.find(logical);
  if (m != st.logical_to_state.end()) bound = m->second;

  auto fit = st.param_index.find(bound);
  if (fit != st.param_index.end()) {
    const Parameter& p = st.graph.parameters[fit->second];
    if (p.type.dtype != dtype || p.type.shape.dims != dims)
      return std::unexpected(mkerr(
          ErrorCategory::Semantic, loc,
          "weight '" + logical + "' is used with two different types"));
    return TensorV{p.name, p.type};
  }
  for (const auto& in : st.graph.inputs) {
    if (in.name == bound)
      return std::unexpected(mkerr(
          ErrorCategory::Semantic, loc,
          "weight '" + logical + "' binds to '" + bound +
              "', which is already a graph input name"));
  }
  st.used_names.insert(bound);
  Parameter p;
  p.name = bound;
  p.type.dtype = dtype;
  p.type.shape.dims = std::move(dims);
  p.data = BoundData{bound};
  st.param_index[bound] = st.graph.parameters.size();
  st.graph.parameters.push_back(std::move(p));
  return TensorV{bound, st.graph.parameters.back().type};
}

TensorV emit_node(ExpandState& st, std::string_view op,
                  const std::vector<TensorV>& inputs, TensorV output,
                  const AttrList& attrs) {
  Node n;
  n.op_name = std::string(op);
  for (const auto& in : inputs) n.inputs.push_back(in.name);
  n.outputs.push_back(Node::Output{output.name, output.type});
  for (auto& a : attrs) {
    Attribute attr;
    attr.name = a.first;
    switch (a.second.kind) {
    case AttrV::Kind::Int:
      attr.value = a.second.i;
      break;
    case AttrV::Kind::Float:
      attr.value = a.second.f;
      break;
    case AttrV::Kind::String:
      attr.value = a.second.s;
      break;
    case AttrV::Kind::Bool:
      attr.value = a.second.b;
      break;
    case AttrV::Kind::Ints:
      attr.value = a.second.ints;
      break;
    case AttrV::Kind::Floats:
      attr.value = a.second.floats;
      break;
    case AttrV::Kind::Strings:
      attr.value = a.second.strings;
      break;
    case AttrV::Kind::Bools:
      attr.value = a.second.bools;
      break;
    }
    n.attributes.push_back(std::move(attr));
  }
  ++st.counter;
  --st.node_budget; // the caller reports the overflow after the call
  st.graph.nodes.push_back(std::move(n));
  return output;
}

TensorV make_tensor(ExpandState& st, DType dtype, std::vector<std::int64_t> dims) {
  TensorV t;
  t.name = fresh_name(st);
  t.type.dtype = dtype;
  t.type.shape.dims = std::move(dims);
  return t;
}

std::optional<std::vector<std::int64_t>>
broadcast_dims(const std::vector<std::int64_t>& a,
               const std::vector<std::int64_t>& b) {
  const std::size_t rank = std::max(a.size(), b.size());
  std::vector<std::int64_t> out(rank, 1);
  for (std::size_t k = 0; k < rank; ++k) {
    const std::int64_t da =
        k < rank - a.size() ? 1 : a[k - (rank - a.size())];
    const std::int64_t db =
        k < rank - b.size() ? 1 : b[k - (rank - b.size())];
    if (da != db && da != 1 && db != 1) return std::nullopt;
    out[k] = std::max(da, db);
  }
  return out;
}

bool is_float_dtype(DType d) { return d == DType::Float32; }

const AttrV* find_attr(const AttrList& attrs, std::string_view name) {
  for (const auto& a : attrs)
    if (a.first == name) return &a.second;
  return nullptr;
}

std::expected<std::int64_t, Error> attr_int(const AttrList& attrs,
                                            std::string_view name,
                                            std::int64_t fallback,
                                            SourceLocation loc,
                                            std::string_view op) {
  const AttrV* a = find_attr(attrs, name);
  if (!a) return fallback;
  if (a->kind != AttrV::Kind::Int)
    return std::unexpected(mkerr(ErrorCategory::Semantic, loc,
                                 std::string(op) + ": attribute " +
                                     std::string(name) +
                                     " must be an integer"));
  return a->i;
}

std::expected<std::vector<std::int64_t>, Error> attr_ints(const AttrList& attrs,
                                                          std::string_view name,
                                                          SourceLocation loc,
                                                          std::string_view op) {
  const AttrV* a = find_attr(attrs, name);
  if (!a)
    return std::unexpected(mkerr(ErrorCategory::Semantic, loc,
                                 std::string(op) + ": missing required "
                                 "attribute " + std::string(name)));
  if (a->kind != AttrV::Kind::Ints)
    return std::unexpected(mkerr(ErrorCategory::Semantic, loc,
                                 std::string(op) + ": attribute " +
                                     std::string(name) +
                                     " must be a list of integers"));
  return a->ints;
}

// A `(H W)` integer pair attribute: either a literal list of exactly two
// integers, or a single integer broadcast to both axes.
std::expected<std::array<std::int64_t, 2>, Error>
attr_int_pair(const AttrList& attrs, std::string_view name,
              std::array<std::int64_t, 2> fallback, SourceLocation loc,
              std::string_view op) {
  const AttrV* a = find_attr(attrs, name);
  if (!a) return fallback;
  if (a->kind == AttrV::Kind::Int)
    return std::array<std::int64_t, 2>{a->i, a->i};
  if (a->kind == AttrV::Kind::Ints && a->ints.size() == 2)
    return std::array<std::int64_t, 2>{a->ints[0], a->ints[1]};
  return std::unexpected(mkerr(ErrorCategory::Semantic, loc,
                               std::string(op) + ": attribute " +
                                   std::string(name) +
                                   " must be an integer pair (H W)"));
}

std::expected<double, Error> attr_float(const AttrList& attrs,
                                        std::string_view name, double fallback,
                                        SourceLocation loc,
                                        std::string_view op) {
  const AttrV* a = find_attr(attrs, name);
  if (!a) return fallback;
  if (a->kind != AttrV::Kind::Float && a->kind != AttrV::Kind::Int)
    return std::unexpected(mkerr(ErrorCategory::Semantic, loc,
                                 std::string(op) + ": attribute " +
                                     std::string(name) + " must be a number"));
  return a->kind == AttrV::Kind::Float ? a->f : static_cast<double>(a->i);
}

std::expected<std::string, Error> attr_string(const AttrList& attrs,
                                              std::string_view name,
                                              std::string fallback,
                                              SourceLocation loc,
                                              std::string_view op) {
  const AttrV* a = find_attr(attrs, name);
  if (!a) return fallback;
  if (a->kind != AttrV::Kind::String)
    return std::unexpected(mkerr(ErrorCategory::Semantic, loc,
                                 std::string(op) + ": attribute " +
                                     std::string(name) + " must be a string"));
  return a->s;
}

std::expected<Value, Error> apply_builtin(std::string_view op,
                                          const std::vector<Value>& args,
                                          const AttrList& attrs,
                                          SourceLocation loc,
                                          ExpandState& st) {
  auto fail = [&](std::string m) {
    return std::unexpected(mkerr(ErrorCategory::Semantic, loc, std::move(m)));
  };
  auto need_args = [&](std::size_t lo, std::size_t hi) {
    if (args.size() < lo || args.size() > hi)
      return false;
    return true;
  };
  auto tensor = [&](std::size_t k) -> std::expected<TensorV, Error> {
    const auto* t = std::get_if<TensorV>(&args[k]);
    if (!t) return fail(std::string(op) + ": argument " + std::to_string(k) +
                        " must be a tensor");
    return *t;
  };

  auto unary_same = [&](std::vector<std::int64_t> dims) -> std::expected<Value, Error> {
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    TensorV out = make_tensor(st, DType::Float32, std::move(dims));
    return emit_node(st, op, {*x}, out, attrs);
  };

  if (op == "relu" || op == "sigmoid" || op == "silu" || op == "tanh" ||
      op == "exp" || op == "sin" || op == "cos" || op == "sqrt" ||
      op == "mish" || op == "elu") {
    if (!need_args(1, 1)) return fail(std::string(op) + ": expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    if (!is_float_dtype(x->type.dtype))
      return fail(std::string(op) + ": input must be float32");
    return unary_same(x->type.shape.dims);
  }
  if (op == "clamp") {
    if (!need_args(1, 1)) return fail("clamp: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    if (!is_float_dtype(x->type.dtype))
      return fail("clamp: input must be float32");
    auto lo = attr_float(attrs, "min", -1e38, loc, op);
    auto hi = attr_float(attrs, "max", 1e38, loc, op);
    if (!lo) return std::unexpected(lo.error());
    if (!hi) return std::unexpected(hi.error());
    if (*lo > *hi) return fail("clamp: min is greater than max");
    return unary_same(x->type.shape.dims);
  }
  if (op == "gelu") {
    if (!need_args(1, 1)) return fail("gelu: expects 1 input");
    auto approx = attr_string(attrs, "approximate", "none", loc, op);
    if (!approx) return std::unexpected(approx.error());
    if (*approx != "none" && *approx != "tanh")
      return fail("gelu: approximate must be \"none\" or \"tanh\"");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    return unary_same(x->type.shape.dims);
  }
  if (op == "add" || op == "mul") {
    if (!need_args(2, 2))
      return fail(std::string(op) + ": expects 2 inputs");
    auto a = tensor(0);
    auto b = tensor(1);
    if (!a) return std::unexpected(a.error());
    if (!b) return std::unexpected(b.error());
    if (a->type.dtype != b->type.dtype)
      return fail(std::string(op) + ": input dtypes differ");
    auto dims = broadcast_dims(a->type.shape.dims, b->type.shape.dims);
    if (!dims) return fail(std::string(op) + ": shapes do not broadcast");
    TensorV out = make_tensor(st, a->type.dtype, std::move(*dims));
    return emit_node(st, op, {*a, *b}, out, attrs);
  }
  if (op == "matmul") {
    if (!need_args(2, 2)) return fail("matmul: expects 2 inputs");
    auto a = tensor(0);
    auto b = tensor(1);
    if (!a) return std::unexpected(a.error());
    if (!b) return std::unexpected(b.error());
    if (a->type.shape.dims.size() != 2 || b->type.shape.dims.size() != 2)
      return fail("matmul: operands must be rank 2 (use bmm for rank 3)");
    if (a->type.shape.dims[1] != b->type.shape.dims[0])
      return fail("matmul: inner dimensions do not match");
    TensorV out = make_tensor(
        st, DType::Float32, {a->type.shape.dims[0], b->type.shape.dims[1]});
    return emit_node(st, op, {*a, *b}, out, attrs);
  }
  if (op == "bmm") {
    if (!need_args(2, 2)) return fail("bmm: expects 2 inputs");
    auto a = tensor(0);
    auto b = tensor(1);
    if (!a) return std::unexpected(a.error());
    if (!b) return std::unexpected(b.error());
    const auto& ad = a->type.shape.dims;
    const auto& bd = b->type.shape.dims;
    if (ad.size() != 3 || bd.size() != 3)
      return fail("bmm: operands must be rank 3");
    if (ad[0] != bd[0] || ad[2] != bd[1])
      return fail("bmm: batch or inner dimensions do not match");
    TensorV out = make_tensor(st, DType::Float32, {ad[0], ad[1], bd[2]});
    return emit_node(st, op, {*a, *b}, out, attrs);
  }
  if (op == "gemm") {
    if (!need_args(2, 3)) return fail("gemm: expects 2 or 3 inputs");
    auto a = tensor(0);
    auto b = tensor(1);
    if (!a) return std::unexpected(a.error());
    if (!b) return std::unexpected(b.error());
    auto ta = attr_int(attrs, "transA", 0, loc, op);
    auto tb = attr_int(attrs, "transB", 0, loc, op);
    if (!ta) return std::unexpected(ta.error());
    if (!tb) return std::unexpected(tb.error());
    const auto& ad = a->type.shape.dims;
    const auto& bd = b->type.shape.dims;
    if (ad.size() != 2 || bd.size() != 2)
      return fail("gemm: operands must be rank 2");
    const std::int64_t M = *ta ? ad[1] : ad[0];
    const std::int64_t K = *ta ? ad[0] : ad[1];
    const std::int64_t Kb = *tb ? bd[1] : bd[0];
    const std::int64_t N = *tb ? bd[0] : bd[1];
    if (K != Kb) return fail("gemm: inner dimensions do not match");
    if (args.size() == 3) {
      auto bias = tensor(2);
      if (!bias) return std::unexpected(bias.error());
      const auto& cd = bias->type.shape.dims;
      bool ok = cd.size() == 1 && (cd[0] == N || cd[0] == M * N);
      if (!ok) return fail("gemm: bias must have N or M*N elements");
    }
    TensorV out = make_tensor(st, DType::Float32, {M, N});
    std::vector<TensorV> ins{*a, *b};
    if (args.size() == 3) {
      auto bias = tensor(2);
      ins.push_back(*bias);
    }
    return emit_node(st, op, ins, out, attrs);
  }
  if (op == "reshape") {
    if (!need_args(1, 1)) return fail("reshape: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    auto dims = attr_ints(attrs, "dims", loc, op);
    if (!dims) return std::unexpected(dims.error());
    std::int64_t known = 1;
    int infer = -1;
    for (std::size_t k = 0; k < dims->size(); ++k) {
      if ((*dims)[k] == -1) {
        if (infer >= 0) return fail("reshape: only one -1 dimension");
        infer = static_cast<int>(k);
      } else if ((*dims)[k] < 0) {
        return fail("reshape: dimensions must be non-negative or -1");
      } else {
        known *= (*dims)[k];
      }
    }
    const std::int64_t numel = sonicboom::sx::numel(x->type.shape);
    std::vector<std::int64_t> out = *dims;
    if (infer >= 0) {
      if (known == 0 || numel % known != 0)
        return fail("reshape: cannot infer the -1 dimension");
      out[static_cast<std::size_t>(infer)] = numel / known;
    } else if (known != numel) {
      return fail("reshape: element count changed");
    }
    TensorV t = make_tensor(st, x->type.dtype, std::move(out));
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "permute") {
    if (!need_args(1, 1)) return fail("permute: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    auto perm = attr_ints(attrs, "dims", loc, op);
    if (!perm) return std::unexpected(perm.error());
    const auto& in = x->type.shape.dims;
    if (perm->size() != in.size())
      return fail("permute: dims must have one entry per axis");
    std::vector<bool> seen(in.size(), false);
    std::vector<std::int64_t> out(in.size());
    for (std::size_t k = 0; k < perm->size(); ++k) {
      std::int64_t p = (*perm)[k];
      if (p < 0) p += static_cast<std::int64_t>(in.size());
      if (p < 0 || static_cast<std::size_t>(p) >= in.size() ||
          seen[static_cast<std::size_t>(p)])
        return fail("permute: dims is not a permutation");
      seen[static_cast<std::size_t>(p)] = true;
      out[k] = in[static_cast<std::size_t>(p)];
    }
    TensorV t = make_tensor(st, x->type.dtype, std::move(out));
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "slice") {
    if (!need_args(1, 1)) return fail("slice: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    auto starts = attr_ints(attrs, "starts", loc, op);
    auto ends = attr_ints(attrs, "ends", loc, op);
    if (!starts) return std::unexpected(starts.error());
    if (!ends) return std::unexpected(ends.error());
    if (starts->size() != ends->size())
      return fail("slice: starts and ends differ in length");
    std::vector<std::int64_t> axes;
    if (const AttrV* a = find_attr(attrs, "axes")) {
      if (a->kind != AttrV::Kind::Ints)
        return fail("slice: axes must be a list of integers");
      axes = a->ints;
      if (axes.size() != starts->size())
        return fail("slice: axes and starts differ in length");
    } else {
      for (std::size_t k = 0; k < starts->size(); ++k)
        axes.push_back(static_cast<std::int64_t>(k));
    }
    auto out = x->type.shape.dims;
    for (std::size_t k = 0; k < axes.size(); ++k) {
      std::int64_t ax = axes[k];
      if (ax < 0) ax += static_cast<std::int64_t>(out.size());
      if (ax < 0 || static_cast<std::size_t>(ax) >= out.size())
        return fail("slice: axis out of range");
      const std::int64_t dim = out[static_cast<std::size_t>(ax)];
      std::int64_t s = (*starts)[k];
      std::int64_t e = (*ends)[k];
      if (s < 0) s += dim;
      if (e < 0) e += dim;
      if (s < 0 || e < s || e > dim)
        return fail("slice: start/end out of range");
      out[static_cast<std::size_t>(ax)] = e - s;
    }
    TensorV t = make_tensor(st, x->type.dtype, std::move(out));
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "concat") {
    if (args.empty()) return fail("concat: expects at least 1 input");
    std::vector<TensorV> ins;
    for (std::size_t k = 0; k < args.size(); ++k) {
      auto t = tensor(k);
      if (!t) return std::unexpected(t.error());
      ins.push_back(*t);
    }
    auto axis = attr_int(attrs, "axis", 0, loc, op);
    if (!axis) return std::unexpected(axis.error());
    const std::size_t rank = ins[0].type.shape.dims.size();
    std::int64_t ax = *axis;
    if (ax < 0) ax += static_cast<std::int64_t>(rank);
    if (ax < 0 || static_cast<std::size_t>(ax) >= rank)
      return fail("concat: axis out of range");
    auto out = ins[0].type.shape.dims;
    for (std::size_t k = 1; k < ins.size(); ++k) {
      if (ins[k].type.shape.dims.size() != rank)
        return fail("concat: input ranks differ");
      for (std::size_t d = 0; d < rank; ++d) {
        if (d == static_cast<std::size_t>(ax)) {
          out[d] += ins[k].type.shape.dims[d];
        } else if (ins[k].type.shape.dims[d] != ins[0].type.shape.dims[d]) {
          return fail("concat: non-axis dimensions differ");
        }
      }
    }
    TensorV t = make_tensor(st, ins[0].type.dtype, std::move(out));
    return emit_node(st, op, ins, t, attrs);
  }
  if (op == "softmax") {
    if (!need_args(1, 1)) return fail("softmax: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    auto axis = attr_int(attrs, "axis", -1, loc, op);
    if (!axis) return std::unexpected(axis.error());
    std::int64_t ax = *axis;
    const auto rank = static_cast<std::int64_t>(x->type.shape.dims.size());
    if (ax < 0) ax += rank;
    if (ax < 0 || ax >= rank) return fail("softmax: axis out of range");
    TensorV t = make_tensor(st, DType::Float32, x->type.shape.dims);
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "layer_norm") {
    if (!need_args(1, 3)) return fail("layer_norm: expects 1 to 3 inputs");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    auto axis = attr_int(attrs, "axis", -1, loc, op);
    if (!axis) return std::unexpected(axis.error());
    std::int64_t ax = *axis;
    const auto rank = static_cast<std::int64_t>(x->type.shape.dims.size());
    if (ax < 0) ax += rank;
    if (ax < 0 || ax >= rank) return fail("layer_norm: axis out of range");
    for (std::size_t k = 1; k < args.size(); ++k) {
      auto p = tensor(k);
      if (!p) return std::unexpected(p.error());
      if (p->type.shape.dims.size() != 1)
        return fail("layer_norm: weight/bias must be rank 1");
      std::int64_t n = 1;
      for (std::size_t d = static_cast<std::size_t>(ax);
           d < x->type.shape.dims.size(); ++d)
        n *= x->type.shape.dims[d];
      if (p->type.shape.dims[0] != n)
        return fail("layer_norm: weight/bias size does not match the "
                    "normalized dimensions");
    }
    TensorV t = make_tensor(st, DType::Float32, x->type.shape.dims);
    std::vector<TensorV> ins{*x};
    for (std::size_t k = 1; k < args.size(); ++k) {
      auto p = tensor(k);
      ins.push_back(*p);
    }
    return emit_node(st, op, ins, t, attrs);
  }
  if (op == "rms_norm") {
    if (!need_args(1, 2)) return fail("rms_norm: expects 1 or 2 inputs");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    TensorV t = make_tensor(st, DType::Float32, x->type.shape.dims);
    std::vector<TensorV> ins{*x};
    if (args.size() == 2) {
      auto w = tensor(1);
      if (!w) return std::unexpected(w.error());
      ins.push_back(*w);
    }
    return emit_node(st, op, ins, t, attrs);
  }
  if (op == "embedding") {
    if (!need_args(2, 2)) return fail("embedding: expects 2 inputs");
    auto ids = tensor(0);
    auto table = tensor(1);
    if (!ids) return std::unexpected(ids.error());
    if (!table) return std::unexpected(table.error());
    if (ids->type.dtype != DType::Int32 && ids->type.dtype != DType::Int64)
      return fail("embedding: indices must be int32 or int64");
    if (table->type.shape.dims.size() != 2)
      return fail("embedding: table must be rank 2 [rows, dim]");
    auto out = ids->type.shape.dims;
    out.push_back(table->type.shape.dims[1]);
    TensorV t = make_tensor(st, DType::Float32, std::move(out));
    return emit_node(st, op, {*ids, *table}, t, attrs);
  }
  if (op == "conv1d") {
    if (!need_args(2, 3)) return fail("conv1d: expects 2 or 3 inputs");
    auto x = tensor(0);
    auto w = tensor(1);
    if (!x) return std::unexpected(x.error());
    if (!w) return std::unexpected(w.error());
    if (x->type.shape.dims.size() != 3 || w->type.shape.dims.size() != 3)
      return fail("conv1d: input must be [B, C, L] and weight [O, C/g, k]");
    auto stride = attr_int(attrs, "stride", 1, loc, op);
    auto padding = attr_int(attrs, "padding", 0, loc, op);
    auto dilation = attr_int(attrs, "dilation", 1, loc, op);
    auto groups = attr_int(attrs, "groups", 1, loc, op);
    if (!stride) return std::unexpected(stride.error());
    if (!padding) return std::unexpected(padding.error());
    if (!dilation) return std::unexpected(dilation.error());
    if (!groups) return std::unexpected(groups.error());
    if (*stride <= 0 || *dilation <= 0 || *groups <= 0 || *padding < 0)
      return fail("conv1d: stride/dilation/groups must be positive and "
                  "padding non-negative");
    const auto& xd = x->type.shape.dims;
    const auto& wd = w->type.shape.dims;
    if (xd[1] != wd[1] * *groups)
      return fail("conv1d: input channels do not match groups * weight "
                  "in-channels");
    const std::int64_t lout =
        (xd[2] + 2 * *padding - *dilation * (wd[2] - 1) - 1) / *stride + 1;
    if (lout <= 0) return fail("conv1d: output length is not positive");
    if (args.size() == 3) {
      auto bias = tensor(2);
      if (!bias) return std::unexpected(bias.error());
      if (bias->type.shape.dims.size() != 1 ||
          bias->type.shape.dims[0] != wd[0])
        return fail("conv1d: bias must have out_channels elements");
    }
    TensorV t = make_tensor(st, DType::Float32, {xd[0], wd[0], lout});
    std::vector<TensorV> ins{*x, *w};
    if (args.size() == 3) {
      auto bias = tensor(2);
      ins.push_back(*bias);
    }
    return emit_node(st, op, ins, t, attrs);
  }
  if (op == "conv2d") {
    if (!need_args(2, 3)) return fail("conv2d: expects 2 or 3 inputs");
    auto x = tensor(0);
    auto w = tensor(1);
    if (!x) return std::unexpected(x.error());
    if (!w) return std::unexpected(w.error());
    if (x->type.shape.dims.size() != 4 || w->type.shape.dims.size() != 4)
      return fail("conv2d: input must be [B, C, H, W] and weight "
                  "[O, C/g, kH, kW]");
    auto stride = attr_int_pair(attrs, "stride", {1, 1}, loc, op);
    auto padding = attr_int_pair(attrs, "padding", {0, 0}, loc, op);
    auto dilation = attr_int_pair(attrs, "dilation", {1, 1}, loc, op);
    auto groups = attr_int(attrs, "groups", 1, loc, op);
    if (!stride) return std::unexpected(stride.error());
    if (!padding) return std::unexpected(padding.error());
    if (!dilation) return std::unexpected(dilation.error());
    if (!groups) return std::unexpected(groups.error());
    if ((*stride)[0] <= 0 || (*stride)[1] <= 0 || (*dilation)[0] <= 0 ||
        (*dilation)[1] <= 0 || *groups <= 0 || (*padding)[0] < 0 ||
        (*padding)[1] < 0)
      return fail("conv2d: stride/dilation/groups must be positive and "
                  "padding non-negative");
    const auto& xd = x->type.shape.dims;
    const auto& wd = w->type.shape.dims;
    if (wd[0] % *groups != 0 || xd[1] != wd[1] * *groups)
      return fail("conv2d: input channels do not match groups * weight "
                  "in-channels");
    const std::int64_t hout =
        (xd[2] + 2 * (*padding)[0] - (*dilation)[0] * (wd[2] - 1) - 1) /
            (*stride)[0] +
        1;
    const std::int64_t wout =
        (xd[3] + 2 * (*padding)[1] - (*dilation)[1] * (wd[3] - 1) - 1) /
            (*stride)[1] +
        1;
    if (hout <= 0 || wout <= 0)
      return fail("conv2d: output spatial dims are not positive");
    if (args.size() == 3) {
      auto bias = tensor(2);
      if (!bias) return std::unexpected(bias.error());
      if (bias->type.shape.dims.size() != 1 ||
          bias->type.shape.dims[0] != wd[0])
        return fail("conv2d: bias must have out_channels elements");
    }
    TensorV t =
        make_tensor(st, DType::Float32, {xd[0], wd[0], hout, wout});
    std::vector<TensorV> ins{*x, *w};
    if (args.size() == 3) {
      auto bias = tensor(2);
      ins.push_back(*bias);
    }
    return emit_node(st, op, ins, t, attrs);
  }
  if (op == "conv_transpose2d") {
    if (!need_args(2, 3))
      return fail("conv_transpose2d: expects 2 or 3 inputs");
    auto x = tensor(0);
    auto w = tensor(1);
    if (!x) return std::unexpected(x.error());
    if (!w) return std::unexpected(w.error());
    if (x->type.shape.dims.size() != 4 || w->type.shape.dims.size() != 4)
      return fail("conv_transpose2d: input must be [B, C, H, W] and weight "
                  "[C, O/g, kH, kW]");
    auto stride = attr_int_pair(attrs, "stride", {1, 1}, loc, op);
    auto padding = attr_int_pair(attrs, "padding", {0, 0}, loc, op);
    auto out_pad = attr_int_pair(attrs, "output_padding", {0, 0}, loc, op);
    auto groups = attr_int(attrs, "groups", 1, loc, op);
    if (!stride) return std::unexpected(stride.error());
    if (!padding) return std::unexpected(padding.error());
    if (!out_pad) return std::unexpected(out_pad.error());
    if (!groups) return std::unexpected(groups.error());
    if ((*stride)[0] <= 0 || (*stride)[1] <= 0 || *groups <= 0 ||
        (*padding)[0] < 0 || (*padding)[1] < 0 || (*out_pad)[0] < 0 ||
        (*out_pad)[1] < 0)
      return fail("conv_transpose2d: stride/groups must be positive and "
                  "padding/output_padding non-negative");
    if ((*out_pad)[0] >= (*stride)[0] || (*out_pad)[1] >= (*stride)[1])
      return fail("conv_transpose2d: output_padding must be smaller than "
                  "stride");
    const auto& xd = x->type.shape.dims;
    const auto& wd = w->type.shape.dims;
    if (wd[0] != xd[1] || xd[1] % *groups != 0)
      return fail("conv_transpose2d: input channels do not match the weight");
    const std::int64_t cout = wd[1] * *groups;
    const std::int64_t hout =
        (xd[2] - 1) * (*stride)[0] - 2 * (*padding)[0] + (wd[2] - 1) +
        (*out_pad)[0] + 1;
    const std::int64_t wout =
        (xd[3] - 1) * (*stride)[1] - 2 * (*padding)[1] + (wd[3] - 1) +
        (*out_pad)[1] + 1;
    if (hout <= 0 || wout <= 0)
      return fail("conv_transpose2d: output spatial dims are not positive");
    if (args.size() == 3) {
      auto bias = tensor(2);
      if (!bias) return std::unexpected(bias.error());
      if (bias->type.shape.dims.size() != 1 ||
          bias->type.shape.dims[0] != cout)
        return fail("conv_transpose2d: bias must have out_channels elements");
    }
    TensorV t =
        make_tensor(st, DType::Float32, {xd[0], cout, hout, wout});
    std::vector<TensorV> ins{*x, *w};
    if (args.size() == 3) {
      auto bias = tensor(2);
      ins.push_back(*bias);
    }
    return emit_node(st, op, ins, t, attrs);
  }
  if (op == "gdn_recurrence") {
    if (!need_args(7, 7))
      return fail("gdn_recurrence: expects 7 inputs");
    auto qn = tensor(0);
    auto kn = tensor(1);
    auto v = tensor(2);
    auto br = tensor(3);
    auto ar = tensor(4);
    auto al = tensor(5);
    auto db = tensor(6);
    if (!qn) return std::unexpected(qn.error());
    if (!kn) return std::unexpected(kn.error());
    if (!v) return std::unexpected(v.error());
    if (!br) return std::unexpected(br.error());
    if (!ar) return std::unexpected(ar.error());
    if (!al) return std::unexpected(al.error());
    if (!db) return std::unexpected(db.error());
    auto hk = attr_int(attrs, "key_heads", 0, loc, op);
    auto hv = attr_int(attrs, "value_heads", 0, loc, op);
    auto dk = attr_int(attrs, "key_dim", 0, loc, op);
    auto dv = attr_int(attrs, "value_dim", 0, loc, op);
    if (!hk) return std::unexpected(hk.error());
    if (!hv) return std::unexpected(hv.error());
    if (!dk) return std::unexpected(dk.error());
    if (!dv) return std::unexpected(dv.error());
    if (*hk <= 0 || *hv <= 0 || *dk <= 0 || *dv <= 0 || *hv % *hk != 0)
      return fail("gdn_recurrence: head attributes are invalid");
    const auto& qd = qn->type.shape.dims;
    const auto& kd = kn->type.shape.dims;
    const auto& vd = v->type.shape.dims;
    const auto& brd = br->type.shape.dims;
    const auto& ard = ar->type.shape.dims;
    const auto& ald = al->type.shape.dims;
    const auto& dbd = db->type.shape.dims;
    if (qd.size() != 2 || kd.size() != 2 || vd.size() != 2 ||
        brd.size() != 2 || ard.size() != 2 || ald.size() != 1 ||
        dbd.size() != 1)
      return fail("gdn_recurrence: operand rank mismatch");
    const std::int64_t T = qd[0];
    if (T <= 0 || qd[1] != *hk * *dk || kd[0] != T || kd[1] != *hk * *dk ||
        vd[0] != T || vd[1] != *hv * *dv || brd[0] != T || brd[1] != *hv ||
        ard[0] != T || ard[1] != *hv || ald[0] != *hv || dbd[0] != *hv)
      return fail("gdn_recurrence: operand shape mismatch");
    TensorV t =
        make_tensor(st, DType::Float32, {T, *hv * *dv});
    return emit_node(st, op, {*qn, *kn, *v, *br, *ar, *al, *db}, t, attrs);
  }
  if (op == "pad") {
    if (!need_args(1, 1)) return fail("pad: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    auto pads = attr_ints(attrs, "pads", loc, op);
    if (!pads) return std::unexpected(pads.error());
    const std::size_t rank = x->type.shape.dims.size();
    if (pads->size() != 2 * rank)
      return fail("pad: pads must list a begin and end for every axis");
    auto out = x->type.shape.dims;
    for (std::size_t d = 0; d < rank; ++d) {
      const std::int64_t begin = (*pads)[d];
      const std::int64_t end = (*pads)[rank + d];
      if (begin < 0 || end < 0)
        return fail("pad: only non-negative constant padding is supported");
      out[d] += begin + end;
    }
    TensorV t = make_tensor(st, x->type.dtype, std::move(out));
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "repeat_interleave") {
    if (!need_args(1, 1)) return fail("repeat_interleave: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    auto repeats = attr_int(attrs, "repeats", 0, loc, op);
    if (!repeats) return std::unexpected(repeats.error());
    if (*repeats <= 0)
      return fail("repeat_interleave: repeats must be positive");
    auto axis = attr_int(attrs, "axis", 0, loc, op);
    if (!axis) return std::unexpected(axis.error());
    auto out = x->type.shape.dims;
    std::int64_t ax = *axis;
    if (ax < 0) ax += static_cast<std::int64_t>(out.size());
    if (ax < 0 || static_cast<std::size_t>(ax) >= out.size())
      return fail("repeat_interleave: axis out of range");
    out[static_cast<std::size_t>(ax)] *= *repeats;
    TensorV t = make_tensor(st, x->type.dtype, std::move(out));
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "chunk") {
    if (!need_args(1, 1)) return fail("chunk: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    auto chunks = attr_int(attrs, "chunks", 0, loc, op);
    if (!chunks) return std::unexpected(chunks.error());
    if (*chunks <= 0) return fail("chunk: chunks must be positive");
    auto axis = attr_int(attrs, "axis", 0, loc, op);
    if (!axis) return std::unexpected(axis.error());
    std::int64_t ax = *axis;
    const auto rank = static_cast<std::int64_t>(x->type.shape.dims.size());
    if (ax < 0) ax += rank;
    if (ax < 0 || ax >= rank) return fail("chunk: axis out of range");
    const std::int64_t dim = x->type.shape.dims[static_cast<std::size_t>(ax)];
    const std::int64_t per = (dim + *chunks - 1) / *chunks;
    std::vector<TensorV> outs;
    for (std::int64_t k = 0; k < *chunks; ++k) {
      const std::int64_t take = std::min(per, dim - k * per);
      if (take <= 0) break;
      auto d = x->type.shape.dims;
      d[static_cast<std::size_t>(ax)] = take;
      TensorV t = make_tensor(st, x->type.dtype, std::move(d));
      // Every chunk is the same node type over the same operand, so the
      // executor needs to know which chunk this node is. `index` is that
      // 0-based chunk number; the runtime derives its start from the same
      // ceil-sized split the shape rule uses.
      AttrList chunk_attrs = attrs;
      AttrV index_attr;
      index_attr.kind = AttrV::Kind::Int;
      index_attr.i = k;
      chunk_attrs.emplace_back("index", std::move(index_attr));
      emit_node(st, op, {*x}, t, chunk_attrs);
      outs.push_back(std::move(t));
    }
    return TupleV{std::move(outs)};
  }
  if (op == "l2_normalize") {
    if (!need_args(1, 1)) return fail("l2_normalize: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    TensorV t = make_tensor(st, DType::Float32, x->type.shape.dims);
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "scale") {
    if (!need_args(1, 1)) return fail("scale: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    TensorV t = make_tensor(st, DType::Float32, x->type.shape.dims);
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "add_bias") {
    if (!need_args(2, 2)) return fail("add_bias: expects 2 inputs");
    auto x = tensor(0);
    auto b = tensor(1);
    if (!x) return std::unexpected(x.error());
    if (!b) return std::unexpected(b.error());
    TensorV t = make_tensor(st, x->type.dtype, x->type.shape.dims);
    return emit_node(st, op, {*x, *b}, t, attrs);
  }
  if (op == "cumsum") {
    if (!need_args(1, 1)) return fail("cumsum: expects 1 input");
    auto x = tensor(0);
    if (!x) return std::unexpected(x.error());
    if (!is_float_dtype(x->type.dtype))
      return fail("cumsum: input must be float32");
    auto axis = attr_int(attrs, "axis", -1, loc, op);
    if (!axis) return std::unexpected(axis.error());
    std::int64_t ax = *axis;
    const auto rank = static_cast<std::int64_t>(x->type.shape.dims.size());
    if (ax < 0) ax += rank;
    if (ax < 0 || ax >= rank) return fail("cumsum: axis out of range");
    TensorV t = make_tensor(st, DType::Float32, x->type.shape.dims);
    return emit_node(st, op, {*x}, t, attrs);
  }
  if (op == "greater") {
    if (!need_args(2, 2)) return fail("greater: expects 2 inputs");
    auto a = tensor(0);
    auto b = tensor(1);
    if (!a) return std::unexpected(a.error());
    if (!b) return std::unexpected(b.error());
    if (!is_float_dtype(a->type.dtype) || !is_float_dtype(b->type.dtype))
      return fail("greater: operands must be float32");
    auto dims = broadcast_dims(a->type.shape.dims, b->type.shape.dims);
    if (!dims) return fail("greater: shapes do not broadcast");
    TensorV t = make_tensor(st, DType::Float32, std::move(*dims));
    return emit_node(st, op, {*a, *b}, t, attrs);
  }
  if (op == "remainder") {
    if (!need_args(2, 2)) return fail("remainder: expects 2 inputs");
    auto a = tensor(0);
    auto b = tensor(1);
    if (!a) return std::unexpected(a.error());
    if (!b) return std::unexpected(b.error());
    if (!is_float_dtype(a->type.dtype) || !is_float_dtype(b->type.dtype))
      return fail("remainder: operands must be float32");
    auto dims = broadcast_dims(a->type.shape.dims, b->type.shape.dims);
    if (!dims) return fail("remainder: shapes do not broadcast");
    TensorV t = make_tensor(st, DType::Float32, std::move(*dims));
    return emit_node(st, op, {*a, *b}, t, attrs);
  }
  if (op == "sub" || op == "div") {
    if (!need_args(2, 2))
      return fail(std::string(op) + ": expects 2 inputs");
    auto a = tensor(0);
    auto b = tensor(1);
    if (!a) return std::unexpected(a.error());
    if (!b) return std::unexpected(b.error());
    if (!is_float_dtype(a->type.dtype) || !is_float_dtype(b->type.dtype))
      return fail(std::string(op) + ": operands must be float32");
    auto dims = broadcast_dims(a->type.shape.dims, b->type.shape.dims);
    if (!dims) return fail(std::string(op) + ": shapes do not broadcast");
    TensorV t = make_tensor(st, DType::Float32, std::move(*dims));
    return emit_node(st, op, {*a, *b}, t, attrs);
  }
  if (op == "stft") {
    if (!need_args(2, 2)) return fail("stft: expects signal and basis");
    auto x = tensor(0);
    auto basis = tensor(1);
    if (!x) return std::unexpected(x.error());
    if (!basis) return std::unexpected(basis.error());
    if (x->type.shape.dims.size() != 2)
      return fail("stft: signal must be [B, L]");
    if (!is_float_dtype(x->type.dtype) || !is_float_dtype(basis->type.dtype))
      return fail("stft: operands must be float32");
    auto n_fft = attr_int(attrs, "n_fft", 0, loc, op);
    auto hop = attr_int(attrs, "hop", 0, loc, op);
    if (!n_fft) return std::unexpected(n_fft.error());
    if (!hop) return std::unexpected(hop.error());
    if (*n_fft < 2 || *n_fft % 2 != 0 || *hop <= 0)
      return fail("stft: n_fft must be even and positive, hop positive");
    const auto& bd = basis->type.shape.dims;
    if (bd.size() != 2 || bd[0] != *n_fft + 2 || bd[1] != *n_fft)
      return fail("stft: basis must be [n_fft + 2, n_fft]");
    const std::int64_t frames = 1 + x->type.shape.dims[1] / *hop;
    TensorV t = make_tensor(st, DType::Float32,
                            {x->type.shape.dims[0], *n_fft + 2, frames});
    return emit_node(st, op, {*x, *basis}, t, attrs);
  }
  if (op == "overlap_add") {
    if (!need_args(2, 2)) return fail("overlap_add: expects frames and window");
    auto frames = tensor(0);
    auto window = tensor(1);
    if (!frames) return std::unexpected(frames.error());
    if (!window) return std::unexpected(window.error());
    const auto& fd = frames->type.shape.dims;
    if (fd.size() != 3) return fail("overlap_add: frames must be [B, TT, n]");
    if (window->type.shape.dims.size() != 1 || window->type.shape.dims[0] != fd[2])
      return fail("overlap_add: window must have n elements");
    auto hop = attr_int(attrs, "hop", 0, loc, op);
    if (!hop) return std::unexpected(hop.error());
    if (*hop <= 0) return fail("overlap_add: hop must be positive");
    if (fd[1] < 1 || fd[2] < 2)
      return fail("overlap_add: frames must hold at least one full frame");
    if (!is_float_dtype(frames->type.dtype) ||
        !is_float_dtype(window->type.dtype))
      return fail("overlap_add: operands must be float32");
    TensorV t = make_tensor(st, DType::Float32,
                            {fd[0], 1, *hop * (fd[1] - 1)});
    return emit_node(st, op, {*frames, *window}, t, attrs);
  }
  return fail("unknown op '" + std::string(op) + "'");
}

std::expected<Value, Error> eval_list(const DefNode& n, Env& env,
                                      ExpandState& st) {
  if (n.items.empty())
    return std::unexpected(
        mkerr(ErrorCategory::Syntax, n.loc, "empty list is not an expression"));
  const DefNode& head = n.items[0];
  if (head.kind != DefNode::Kind::Symbol || head.is_keyword())
    return std::unexpected(mkerr(ErrorCategory::Syntax, head.loc,
                                 "an expression must start with an operator "
                                 "name"));
  const std::string& op = head.text;

  if (op == "weight") {
    if (n.items.size() != 4 ||
        n.items[2].kind != DefNode::Kind::Symbol ||
        n.items[2].is_keyword() || n.items[3].kind != DefNode::Kind::List)
      return std::unexpected(mkerr(
          ErrorCategory::Syntax, n.loc,
          "expected (weight <logical-name> <dtype> (<dims...>))"));
    auto name_val = eval(n.items[1], env, st);
    if (!name_val) return std::unexpected(name_val.error());
    auto logical = string_of(*name_val, n.items[1].loc);
    if (!logical) return std::unexpected(logical.error());
    DType dtype;
    if (!dtype_from_name(n.items[2].text, &dtype))
      return std::unexpected(mkerr(ErrorCategory::Semantic, n.items[2].loc,
                                   "invalid dtype '" + n.items[2].text + "'"));
    std::vector<std::int64_t> dims;
    for (const auto& d : n.items[3].items) {
      auto v = eval_int(d, env, st, "weight dimension");
      if (!v) return std::unexpected(v.error());
      if (*v < 0)
        return std::unexpected(mkerr(ErrorCategory::Semantic, d.loc,
                                     "weight dimensions must be non-negative"));
      dims.push_back(*v);
    }
    auto t = add_weight(st, *logical, dtype, std::move(dims), n.loc);
    if (!t) return std::unexpected(t.error());
    return *t;
  }
  if (op == "prefix") {
    if (n.items.size() != 2)
      return std::unexpected(mkerr(ErrorCategory::Syntax, n.loc,
                                   "expected (prefix <string>)"));
    auto v = eval(n.items[1], env, st);
    if (!v) return std::unexpected(v.error());
    auto s = string_of(*v, n.items[1].loc);
    if (!s) return std::unexpected(s.error());
    return StringV{*s};
  }
  if (op == "cat") {
    if (n.items.size() < 2)
      return std::unexpected(mkerr(ErrorCategory::Syntax, n.loc,
                                   "expected (cat <expr>...)"));
    std::string out;
    for (std::size_t k = 1; k < n.items.size(); ++k) {
      auto v = eval(n.items[k], env, st);
      if (!v) return std::unexpected(v.error());
      if (const auto* s = std::get_if<StringV>(&*v)) {
        out += s->s;
      } else if (const auto* s = std::get_if<ScalarV>(&*v)) {
        if (!s->is_int)
          return std::unexpected(mkerr(ErrorCategory::Semantic, n.items[k].loc,
                                       "cat: floats cannot be concatenated"));
        out += std::to_string(s->i);
      } else {
        return std::unexpected(mkerr(ErrorCategory::Semantic, n.items[k].loc,
                                     "cat: arguments must be strings or "
                                     "integers"));
      }
    }
    return StringV{std::move(out)};
  }
  if (op == "let") {
    if (n.items.size() < 3 || n.items[1].kind != DefNode::Kind::List)
      return std::unexpected(mkerr(
          ErrorCategory::Syntax, n.loc,
          "expected (let ((name expr)...) <expr>...)"));
    env.scopes.emplace_back();
    env.templates.emplace_back(env.templates.back());
    auto pop = [&env] {
      env.scopes.pop_back();
      env.templates.pop_back();
    };
    for (const auto& b : n.items[1].items) {
      if (b.kind != DefNode::Kind::List || b.items.size() != 2 ||
          b.items[0].kind != DefNode::Kind::Symbol ||
          b.items[0].is_keyword()) {
        pop();
        return std::unexpected(mkerr(
            ErrorCategory::Syntax, b.loc, "expected (name expr) in let"));
      }
      auto v = eval(b.items[1], env, st);
      if (!v) {
        pop();
        return std::unexpected(v.error());
      }
      env.scopes.back()[b.items[0].text] = std::move(*v);
    }
    Value result;
    for (std::size_t k = 2; k < n.items.size(); ++k) {
      auto v = eval(n.items[k], env, st);
      if (!v) {
        pop();
        return std::unexpected(v.error());
      }
      result = std::move(*v);
    }
    pop();
    return result;
  }
  if (op == "repeat") {
    if (n.items.size() < 4 || n.items[1].kind != DefNode::Kind::List ||
        n.items[1].items.size() != 3 ||
        n.items[1].items[0].kind != DefNode::Kind::Symbol ||
        n.items[1].items[0].is_keyword() ||
        n.items[2].kind != DefNode::Kind::List ||
        n.items[2].items.size() != 2 ||
        n.items[2].items[0].kind != DefNode::Kind::Symbol ||
        n.items[2].items[0].is_keyword())
      return std::unexpected(mkerr(
          ErrorCategory::Syntax, n.loc,
          "expected (repeat (<var> <start> <end>) (<acc> <init>) <expr>...)"));
    auto start = eval_int(n.items[1].items[1], env, st, "repeat start");
    if (!start) return std::unexpected(start.error());
    auto end = eval_int(n.items[1].items[2], env, st, "repeat end");
    if (!end) return std::unexpected(end.error());
    if (*end < *start)
      return std::unexpected(mkerr(ErrorCategory::Semantic, n.loc,
                                   "repeat end must not be less than start"));
    if (*end - *start > 1000000)
      return std::unexpected(mkerr(
          ErrorCategory::Semantic, n.loc, "repeat bound is too large"));
    const std::string& var = n.items[1].items[0].text;
    const std::string& acc = n.items[2].items[0].text;
    auto init = eval(n.items[2].items[1], env, st);
    if (!init) return std::unexpected(init.error());
    env.scopes.emplace_back();
    env.templates.emplace_back(env.templates.back());
    env.scopes.back()[acc] = std::move(*init);
    Value result = env.scopes.back()[acc];
    for (std::int64_t i = *start; i < *end; ++i) {
      env.scopes.back()[var] = ScalarV{true, i, static_cast<double>(i)};
      env.templates.back()[var] = i;
      for (std::size_t k = 3; k < n.items.size(); ++k) {
        auto v = eval(n.items[k], env, st);
        if (!v) {
          env.scopes.pop_back();
          env.templates.pop_back();
          return std::unexpected(v.error());
        }
        result = std::move(*v);
      }
      env.scopes.back()[acc] = result;
    }
    env.scopes.pop_back();
    env.templates.pop_back();
    return result;
  }
  if (op == "ref") {
    if (n.items.size() != 3)
      return std::unexpected(mkerr(ErrorCategory::Syntax, n.loc,
                                   "expected (ref <tuple> <index>)"));
    auto v = eval(n.items[1], env, st);
    if (!v) return std::unexpected(v.error());
    auto idx = eval_int(n.items[2], env, st, "ref index");
    if (!idx) return std::unexpected(idx.error());
    const auto* t = std::get_if<TupleV>(&*v);
    if (!t)
      return std::unexpected(mkerr(ErrorCategory::Semantic, n.loc,
                                   "ref expects a tuple value"));
    if (*idx < 0 || static_cast<std::size_t>(*idx) >= t->items.size())
      return std::unexpected(mkerr(ErrorCategory::Semantic, n.loc,
                                   "ref index out of range"));
    return t->items[static_cast<std::size_t>(*idx)];
  }
  if (op == "values") {
    TupleV t;
    for (std::size_t k = 1; k < n.items.size(); ++k) {
      auto v = eval(n.items[k], env, st);
      if (!v) return std::unexpected(v.error());
      auto* tv = std::get_if<TensorV>(&*v);
      if (!tv)
        return std::unexpected(mkerr(ErrorCategory::Semantic, n.items[k].loc,
                                     "values expects tensor expressions"));
      t.items.push_back(*tv);
    }
    return t;
  }

  if (auto it = st.op_map.find(op); it != st.op_map.end()) {
    const OpDef& def = *it->second;
    std::vector<Value> vals;
    for (std::size_t k = 1; k < n.items.size(); ++k) {
      if (n.items[k].kind == DefNode::Kind::Symbol &&
          n.items[k].is_keyword())
        return std::unexpected(mkerr(
            ErrorCategory::Syntax, n.items[k].loc,
            "define-op calls take positional arguments only"));
      auto v = eval(n.items[k], env, st);
      if (!v) return std::unexpected(v.error());
      vals.push_back(std::move(*v));
    }
    if (vals.size() != def.params.size())
      return std::unexpected(mkerr(
          ErrorCategory::Semantic, n.loc,
          "define-op '" + op + "' expects " +
              std::to_string(def.params.size()) + " argument(s), got " +
              std::to_string(vals.size())));
    for (const std::string& active : st.call_stack)
      if (active == op)
        return std::unexpected(mkerr(ErrorCategory::Semantic, n.loc,
                                     "define-op cycle through '" + op + "'"));
    if (st.call_stack.size() >= 128)
      return std::unexpected(mkerr(ErrorCategory::Semantic, n.loc,
                                   "define-op nesting is too deep"));
    st.call_stack.push_back(op);
    env.scopes.emplace_back();
    env.templates.emplace_back(env.templates.back());
    for (std::size_t k = 0; k < def.params.size(); ++k)
      env.scopes.back()[def.params[k]] = std::move(vals[k]);
    std::expected<Value, Error> result =
        std::unexpected(mkerr(ErrorCategory::Syntax, n.loc, "empty op body"));
    for (const DefNode& e : def.body) {
      auto v = eval(e, env, st);
      if (!v) {
        result = std::unexpected(v.error());
        break;
      }
      result = std::move(v);
    }
    env.scopes.pop_back();
    env.templates.pop_back();
    st.call_stack.pop_back();
    return result;
  }

  if (!is_builtin(op))
    return std::unexpected(mkerr(ErrorCategory::Unsupported, head.loc,
                                 "unknown op '" + op + "'"));

  // A catalog op call: positional tensor arguments, then :key value pairs.
  std::vector<Value> args;
  AttrList attrs;
  std::size_t k = 1;
  for (; k < n.items.size(); ++k) {
    if (n.items[k].kind == DefNode::Kind::Symbol && n.items[k].is_keyword())
      break;
    auto v = eval(n.items[k], env, st);
    if (!v) return std::unexpected(v.error());
    args.push_back(std::move(*v));
  }
  std::set<std::string> attr_names;
  for (; k < n.items.size(); k += 2) {
    if (n.items[k].kind != DefNode::Kind::Symbol ||
        !n.items[k].is_keyword())
      return std::unexpected(mkerr(ErrorCategory::Syntax, n.items[k].loc,
                                   "expected a :attribute after positional "
                                   "arguments"));
    if (k + 1 >= n.items.size())
      return std::unexpected(mkerr(ErrorCategory::Syntax, n.items[k].loc,
                                   "attribute has no value"));
    const std::string name = n.items[k].text.substr(1);
    if (!attr_names.insert(name).second)
      return std::unexpected(mkerr(ErrorCategory::Syntax, n.items[k].loc,
                                   "duplicate attribute :" + name));
    const DefNode& vn = n.items[k + 1];
    AttrV av;
    if (vn.kind == DefNode::Kind::List) {
      // A literal attribute list: every element is an int, float, string or
      // boolean, and parameters/loop variables may appear where an integer
      // does (for example :dims (B 2 2)). The list must be homogeneous.
      std::vector<Value> elems;
      for (const auto& e : vn.items) {
        auto v = eval(e, env, st);
        if (!v) return std::unexpected(v.error());
        elems.push_back(std::move(*v));
      }
      auto kind_of = [](const Value& v) -> int {
        if (const auto* s = std::get_if<ScalarV>(&v)) return s->is_int ? 0 : 1;
        if (std::holds_alternative<StringV>(v)) return 2;
        if (std::holds_alternative<BoolV>(v)) return 3;
        return -1;
      };
      int kind = elems.empty() ? 0 : kind_of(elems[0]);
      for (const auto& v : elems)
        if (kind_of(v) != kind)
          return std::unexpected(mkerr(
              ErrorCategory::Syntax, vn.loc,
              "an attribute list must contain only integers, only floats, "
              "only strings or only booleans"));
      if (kind < 0)
        return std::unexpected(mkerr(
            ErrorCategory::Syntax, vn.loc,
            "an attribute list element must be a number, string or boolean"));
      if (kind == 0) {
        av.kind = AttrV::Kind::Ints;
        for (const auto& v : elems) av.ints.push_back(std::get<ScalarV>(v).i);
      } else if (kind == 1) {
        av.kind = AttrV::Kind::Floats;
        for (const auto& v : elems) av.floats.push_back(std::get<ScalarV>(v).f);
      } else if (kind == 2) {
        av.kind = AttrV::Kind::Strings;
        for (const auto& v : elems)
          av.strings.push_back(std::get<StringV>(v).s);
      } else {
        av.kind = AttrV::Kind::Bools;
        for (const auto& v : elems) av.bools.push_back(std::get<BoolV>(v).b);
      }
    } else {
      auto v = eval(vn, env, st);
      if (!v) return std::unexpected(v.error());
      if (const auto* s = std::get_if<ScalarV>(&*v)) {
        if (s->is_int) {
          av.kind = AttrV::Kind::Int;
          av.i = s->i;
        } else {
          av.kind = AttrV::Kind::Float;
          av.f = s->f;
        }
      } else if (const auto* s = std::get_if<StringV>(&*v)) {
        av.kind = AttrV::Kind::String;
        av.s = s->s;
      } else if (const auto* s = std::get_if<BoolV>(&*v)) {
        av.kind = AttrV::Kind::Bool;
        av.b = s->b;
      } else {
        return std::unexpected(mkerr(
            ErrorCategory::Semantic, vn.loc,
            "an attribute value must be a number, string or boolean"));
      }
    }
    attrs.emplace_back(name, std::move(av));
  }

  auto r = apply_builtin(op, args, attrs, n.loc, st);
  if (!r) return std::unexpected(r.error());
  if (st.node_budget < 0)
    return std::unexpected(mkerr(ErrorCategory::Semantic, n.loc,
                                 "expanded graph is too large"));
  return r;
}

std::expected<Value, Error> eval(const DefNode& n, Env& env,
                                 ExpandState& st) {
  if (n.kind == DefNode::Kind::Symbol) {
    if (const Value* v = env.lookup(n.text)) return *v;
    auto it = st.params.find(n.text);
    if (it != st.params.end()) return it->second;
    return std::unexpected(
        mkerr(ErrorCategory::Semantic, n.loc, "unknown symbol '" + n.text + "'"));
  }
  if (n.kind != DefNode::Kind::List) {
    if (n.kind == DefNode::Kind::String) {
      auto s = subst_template(n.text, env, n.loc);
      if (!s) return std::unexpected(s.error());
      return StringV{*s};
    }
    return eval_atom(n, env, st);
  }
  return eval_list(n, env, st);
}

std::expected<std::map<std::string, std::string>, Error>
parse_weights_map(std::string_view text) {
  // state-dict name -> logical name
  std::map<std::string, std::string> state_to_logical;
  std::set<std::string> logical_names;
  std::size_t line_no = 1;
  std::size_t pos = 0;
  while (pos <= text.size()) {
    const std::size_t eol = text.find('\n', pos);
    const std::size_t end = eol == std::string_view::npos ? text.size() : eol;
    std::string line(text.substr(pos, end - pos));
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const SourceLocation loc{static_cast<int>(line_no), 1};
    // Trim.
    std::size_t b = 0, e = line.size();
    while (b < e && is_space(line[b])) ++b;
    while (e > b && is_space(line[e - 1])) --e;
    std::string_view view(line.data() + b, e - b);
    if (!view.empty() && view[0] != '#') {
      const std::size_t tab = view.find('\t');
      if (tab == std::string_view::npos)
        return std::unexpected(mkerr(
            ErrorCategory::Syntax, loc,
            "weights.map line must be 'state_dict_name<TAB>logical_name'"));
      std::string state(view.substr(0, tab));
      std::string logical(view.substr(tab + 1));
      auto trim = [](std::string& s) {
        std::size_t x = 0, y = s.size();
        while (x < y && is_space(s[x])) ++x;
        while (y > x && is_space(s[y - 1])) --y;
        s = s.substr(x, y - x);
      };
      trim(state);
      trim(logical);
      if (state.empty() || logical.empty())
        return std::unexpected(mkerr(ErrorCategory::Syntax, loc,
                                     "weights.map names must not be empty"));
      if (state_to_logical.count(state))
        return std::unexpected(mkerr(ErrorCategory::Semantic, loc,
                                     "weights.map maps '" + state +
                                         "' twice"));
      if (!logical_names.insert(logical).second)
        return std::unexpected(mkerr(
            ErrorCategory::Semantic, loc,
            "weights.map maps two state-dict names to '" + logical + "'"));
      state_to_logical[state] = logical;
    }
    if (eol == std::string_view::npos) break;
    pos = eol + 1;
    ++line_no;
  }
  return state_to_logical;
}

std::expected<std::vector<TensorType>, Error>
resolve_io_types(const std::vector<IODecl>& decls,
                 const std::map<std::string, ScalarV>& params) {
  std::vector<TensorType> out;
  for (const auto& d : decls) {
    TensorType t;
    t.dtype = d.dtype;
    for (const auto& dim : d.dims) {
      if (!dim.is_symbol) {
        t.shape.dims.push_back(dim.value);
        continue;
      }
      auto it = params.find(dim.symbol);
      if (it == params.end())
        return std::unexpected(mkerr(
            ErrorCategory::Semantic, d.loc,
            "shape dimension '" + dim.symbol + "' is not a parameter"));
      if (!it->second.is_int)
        return std::unexpected(mkerr(
            ErrorCategory::Semantic, d.loc,
            "shape dimension parameter '" + dim.symbol + "' must be an "
            "integer"));
      if (it->second.i < 0)
        return std::unexpected(mkerr(
            ErrorCategory::Semantic, d.loc,
            "shape dimension parameter '" + dim.symbol + "' is negative"));
      t.shape.dims.push_back(it->second.i);
    }
    out.push_back(std::move(t));
  }
  return out;
}

std::expected<Document, Error> expand(const ModelDef& def,
                                      std::string_view param_overrides,
                                      std::string_view weights_map_text) {
  ExpandState st{def};

  for (const auto& p : def.params) {
    ScalarV s;
    s.is_int = p.is_int;
    s.i = p.i;
    s.f = p.f;
    st.params[p.name] = s;
  }

  if (!param_overrides.empty()) {
    bool only_space = true;
    for (char c : param_overrides)
      if (!is_space(c)) only_space = false;
    if (!only_space) {
      Lexer lex(param_overrides);
      auto toks = lex.tokenize();
      if (!toks) return std::unexpected(toks.error());
      Reader rd(std::move(*toks));
      auto root = rd.read_root();
      if (!root) return std::unexpected(root.error());
      if (root->kind != DefNode::Kind::List)
        return std::unexpected(mkerr(
            ErrorCategory::Syntax, root->loc,
            "param overrides must be a list of (name value) pairs"));
      for (const auto& p : root->items) {
        if (p.kind != DefNode::Kind::List || p.items.size() != 2 ||
            p.items[0].kind != DefNode::Kind::Symbol ||
            p.items[0].is_keyword())
          return std::unexpected(mkerr(
              ErrorCategory::Syntax, p.loc,
              "param overrides must be a list of (name value) pairs"));
        ScalarV s;
        if (p.items[1].kind == DefNode::Kind::Int) {
          s.is_int = true;
          s.i = p.items[1].i;
          s.f = static_cast<double>(p.items[1].i);
        } else if (p.items[1].kind == DefNode::Kind::Float) {
          s.is_int = false;
          s.f = static_cast<double>(p.items[1].f);
        } else {
          return std::unexpected(mkerr(ErrorCategory::Syntax, p.items[1].loc,
                                       "a parameter override must be an "
                                       "integer or float"));
        }
        st.params[p.items[0].text] = s;
      }
    }
  }

  auto map = parse_weights_map(weights_map_text);
  if (!map) return std::unexpected(map.error());
  for (const auto& [state, logical] : *map)
    st.logical_to_state[logical] = state;

  auto in_types = resolve_io_types(def.inputs, st.params);
  if (!in_types) return std::unexpected(in_types.error());
  auto out_types = resolve_io_types(def.outputs, st.params);
  if (!out_types) return std::unexpected(out_types.error());

  st.graph.name = def.name;
  Env env;
  for (std::size_t k = 0; k < def.inputs.size(); ++k) {
    if (!st.used_names.insert(def.inputs[k].name).second)
      return std::unexpected(mkerr(ErrorCategory::Semantic, def.inputs[k].loc,
                                   "duplicate value name '" +
                                       def.inputs[k].name + "'"));
    Graph::Input in;
    in.name = def.inputs[k].name;
    in.type = (*in_types)[k];
    st.graph.inputs.push_back(std::move(in));
    env.scopes.back()[def.inputs[k].name] =
        TensorV{def.inputs[k].name, (*in_types)[k]};
  }

  for (const auto& op : def.ops) st.op_map[op.name] = &op;

  Value result = StringV{"<error>"};
  for (const DefNode& e : def.body) {
    auto v = eval(e, env, st);
    if (!v) return std::unexpected(v.error());
    result = std::move(*v);
  }

  std::vector<TensorV> results;
  if (const auto* t = std::get_if<TensorV>(&result)) {
    results.push_back(*t);
  } else if (const auto* t = std::get_if<TupleV>(&result)) {
    results = t->items;
  } else {
    return std::unexpected(mkerr(
        ErrorCategory::Semantic, def.body.back().loc,
        "the model body must produce a tensor or a tuple of tensors"));
  }
  if (results.size() != def.outputs.size())
    return std::unexpected(mkerr(
        ErrorCategory::Semantic, def.body.back().loc,
        "the model body produces " + std::to_string(results.size()) +
            " value(s), :outputs declares " +
            std::to_string(def.outputs.size())));

  std::map<std::string, std::string> rename;
  std::set<std::string> used_sources;
  for (std::size_t k = 0; k < def.outputs.size(); ++k) {
    const TensorType& want = (*out_types)[k];
    if (results[k].type.dtype != want.dtype ||
        results[k].type.shape.dims != want.shape.dims)
      return std::unexpected(mkerr(
          ErrorCategory::Semantic, def.outputs[k].loc,
          "output '" + def.outputs[k].name +
              "' type does not match the declared type"));
    const std::string& from = results[k].name;
    const std::string& to = def.outputs[k].name;
    if (!used_sources.insert(from).second)
      return std::unexpected(mkerr(
          ErrorCategory::Semantic, def.outputs[k].loc,
          "two outputs name the same value"));
    if (from != to) {
      if (st.used_names.count(to))
        return std::unexpected(mkerr(
            ErrorCategory::Semantic, def.outputs[k].loc,
            "output name '" + to + "' collides with an existing value"));
      rename[from] = to;
    }
  }

  auto ren = [&](std::string& name) {
    auto it = rename.find(name);
    if (it != rename.end()) name = it->second;
  };
  for (auto& in : st.graph.inputs) ren(in.name);
  for (auto& p : st.graph.parameters) ren(p.name);
  for (auto& n : st.graph.nodes) {
    for (auto& in : n.inputs) ren(in);
    for (auto& out : n.outputs) ren(out.name);
  }
  for (const auto& o : def.outputs) st.graph.outputs.push_back(o.name);

  Document doc;
  doc.version_major = 0;
  doc.version_minor = 1;
  doc.graph = std::move(st.graph);
  return doc;
}

std::expected<ModelDef, Error> parse_and_validate(std::string_view text) {
  Lexer lex(text);
  auto toks = lex.tokenize();
  if (!toks) return std::unexpected(toks.error());
  Reader rd(std::move(*toks));
  auto root = rd.read_root();
  if (!root) return std::unexpected(root.error());
  return validate_schema(*root);
}

} // namespace

std::expected<std::string, Error>
model_def_parse_json(std::string_view def_text) {
  Lexer lex(def_text);
  auto toks = lex.tokenize();
  if (!toks) return std::unexpected(toks.error());
  Reader rd(std::move(*toks));
  auto root = rd.read_root();
  if (!root) return std::unexpected(root.error());
  auto def = validate_schema(*root);
  if (!def) return std::unexpected(def.error());
  std::string out;
  json_node(*root, out);
  out.push_back('\n');
  return out;
}

std::expected<std::string, Error>
model_def_canonicalize(std::string_view def_text) {
  Lexer lex(def_text);
  auto toks = lex.tokenize();
  if (!toks) return std::unexpected(toks.error());
  Reader rd(std::move(*toks));
  auto root = rd.read_root();
  if (!root) return std::unexpected(root.error());
  auto def = validate_schema(*root);
  if (!def) return std::unexpected(def.error());
  // Canonical form is only defined for a definition that loads: run the full
  // expansion so a model that cannot be built has no canonical text.
  auto doc = expand(*def, {}, {});
  if (!doc) return std::unexpected(doc.error());
  Pretty p;
  return p.render(*root);
}

std::expected<Document, Error>
model_def_expand(std::string_view def_text, std::string_view param_overrides,
                 std::string_view weights_map_text) {
  auto def = parse_and_validate(def_text);
  if (!def) return std::unexpected(def.error());
  return expand(*def, param_overrides, weights_map_text);
}

} // namespace sonicboom::sx
