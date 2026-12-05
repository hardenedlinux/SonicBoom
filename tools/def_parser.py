#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Reference reader for language-neutral model definitions (.def).

This is the independent, stdlib-only implementation the C++ loader is checked
against by tests/data/def-conformance. It implements the lexical layer, the
schema and the canonical printers; expansion (`define-op` inlining, `repeat`
unrolling, weight binding) is C++-only, because canonical text is a property of
the parsed definition alone.

    def_parser.py --json MODEL.def
    def_parser.py --canonical MODEL.def

Errors go to stderr as "def: CATEGORY line:col: message" and exit 1.
"""

import json
import math
import struct
import sys

SYMBOL_EXTRA = set("_-.*/<>+!=?")


class DefError(Exception):
    def __init__(self, category, line, column, message):
        super().__init__(message)
        self.category, self.line, self.column, self.message = (
            category, line, column, message)


def is_space(c):
    return c in " \t\n\r\f\v"


def is_digit(c):
    return "0" <= c <= "9"


def is_symbol_char(c):
    return c.isascii() and (c.isalnum() or c in SYMBOL_EXTRA)


class Lexer:
    def __init__(self, text):
        self.s, self.i, self.line, self.col = text, 0, 1, 1

    def loc(self):
        return self.line, self.col

    def advance(self):
        if self.i < len(self.s):
            if self.s[self.i] == "\n":
                self.line, self.col = self.line + 1, 1
            else:
                self.col += 1
            self.i += 1

    def skip(self):
        while True:
            while self.i < len(self.s) and is_space(self.s[self.i]):
                self.advance()
            if self.i < len(self.s) and self.s[self.i] == ";":
                while self.i < len(self.s) and self.s[self.i] != "\n":
                    self.advance()
                continue
            return

    def at_delimiter(self, i):
        return (i >= len(self.s) or is_space(self.s[i])
                or self.s[i] in "();")

    def tokens(self):
        out = []
        while True:
            self.skip()
            if self.i >= len(self.s):
                return out
            c = self.s[self.i]
            line, col = self.loc()
            if c in "()":
                self.advance()
                out.append(("lparen" if c == "(" else "rparen", line, col, None))
            elif c == '"':
                out.append(("string", line, col, self.string()))
            elif c == "#":
                out.append(("bool", line, col, self.boolean(line, col)))
            elif c == ":":
                out.append(("symbol", line, col, self.keyword(line, col)))
            elif is_digit(c) or (c in "+-" and self.i + 1 < len(self.s)
                                 and is_digit(self.s[self.i + 1])):
                out.append(self.number(line, col))
            elif is_symbol_char(c):
                out.append(("symbol", line, col, self.symbol(line, col)))
            else:
                what = {"'": "quote (')", "`": "quasiquote (`)",
                        ",": "unquote (,)", "|": "pipe-escaped symbols (|sym|)",
                        "[": "square-bracket syntax", "]": "square-bracket syntax",
                        "{": "brace syntax", "}": "brace syntax",
                        "\\": "backslash escapes outside a string"}
                raise DefError("Lexical", line, col,
                               what.get(c, "character %r" % c) +
                               " is not part of the .def language")

    def boolean(self, line, col):
        nxt = self.s[self.i + 1] if self.i + 1 < len(self.s) else ""
        names = {"(": "vectors #(...) are not allowed",
                 "\\": "character literals #\\x are not allowed",
                 "|": "block comments #|...|# are not allowed",
                 ";": "datum comments #; are not allowed"}
        if nxt in names:
            raise DefError("Lexical", line, col, names[nxt])
        if nxt not in ("t", "f"):
            raise DefError("Lexical", line, col,
                           "only #t and #f are allowed after '#'")
        self.advance()
        self.advance()
        if not self.at_delimiter(self.i):
            raise DefError("Lexical", line, col,
                           "#t/#f must be followed by a delimiter")
        return nxt == "t"

    def keyword(self, line, col):
        self.advance()
        if self.i >= len(self.s) or not is_symbol_char(self.s[self.i]):
            raise DefError("Lexical", line, col,
                           "keyword ':' must be followed by a name")
        text = ":"
        while self.i < len(self.s) and is_symbol_char(self.s[self.i]):
            text += self.s[self.i]
            self.advance()
        if not self.at_delimiter(self.i):
            raise DefError("Lexical", line, col,
                           "keyword contains a character outside the .def symbol set")
        return text

    def symbol(self, line, col):
        text = ""
        while self.i < len(self.s) and is_symbol_char(self.s[self.i]):
            text += self.s[self.i]
            self.advance()
        if not self.at_delimiter(self.i):
            raise DefError("Lexical", line, col,
                           "symbol contains a character outside the .def symbol set")
        if text == ".":
            raise DefError("Syntax", line, col,
                           "dotted pairs (a . b) are not allowed")
        return text

    def number(self, line, col):
        start = self.i
        if self.s[self.i] in "+-":
            self.advance()
        while self.i < len(self.s) and is_digit(self.s[self.i]):
            self.advance()
        is_float = False
        if self.i < len(self.s) and self.s[self.i] == ".":
            is_float = True
            self.advance()
            if self.i >= len(self.s) or not is_digit(self.s[self.i]):
                raise DefError("Lexical", line, col,
                               "a float needs digits after the decimal point")
            while self.i < len(self.s) and is_digit(self.s[self.i]):
                self.advance()
        if self.i < len(self.s) and self.s[self.i] in "eE":
            is_float = True
            self.advance()
            if self.i < len(self.s) and self.s[self.i] in "+-":
                self.advance()
            if self.i >= len(self.s) or not is_digit(self.s[self.i]):
                raise DefError("Lexical", line, col,
                               "an exponent needs at least one digit")
            while self.i < len(self.s) and is_digit(self.s[self.i]):
                self.advance()
        if not self.at_delimiter(self.i):
            raise DefError("Lexical", line, col, "malformed number")
        text = self.s[start:self.i]
        if not is_float:
            value = int(text)
            if not -(2 ** 63) <= value < 2 ** 63:
                raise DefError("Lexical", line, col, "integer literal out of range")
            return ("int", line, col, value)
        value = float(text)
        try:
            packed = struct.pack("<f", value)
        except OverflowError:
            raise DefError("Lexical", line, col, "float literal out of range")
        value = struct.unpack("<f", packed)[0]
        if not math.isfinite(value):
            raise DefError("Lexical", line, col, "float literal out of range")
        return ("float", line, col, value)

    def string(self):
        line, col = self.loc()
        self.advance()
        out = ""
        escapes = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}
        while True:
            if self.i >= len(self.s):
                raise DefError("Syntax", line, col, "unterminated string")
            c = self.s[self.i]
            if c == '"':
                self.advance()
                return out
            if c == "\\":
                self.advance()
                if self.i >= len(self.s):
                    raise DefError("Syntax", line, col, "unterminated string")
                e = self.s[self.i]
                if e not in escapes:
                    raise DefError("Lexical", self.line, self.col,
                                   "invalid string escape '\\%s' (allowed: "
                                   '\\" \\\\ \\n \\t \\r)' % e)
                out += escapes[e]
                self.advance()
                continue
            if c in "\n\r":
                raise DefError("Syntax", line, col, "unterminated string")
            if ord(c) < 0x20:
                raise DefError("Lexical", self.line, self.col,
                               "raw control character in string (use an escape)")
            out += c
            self.advance()


def read(tokens):
    pos = 0

    def one():
        nonlocal pos
        if pos >= len(tokens):
            line, col = tokens[-1][1:3] if tokens else (1, 1)
            raise DefError("Syntax", line, col, "unexpected end of input")
        kind, line, col, value = tokens[pos]
        if kind == "rparen":
            raise DefError("Syntax", line, col, "unexpected ')'")
        pos += 1
        if kind == "lparen":
            items = []
            while True:
                if pos >= len(tokens):
                    raise DefError("Syntax", line, col, "unterminated list")
                if tokens[pos][0] == "rparen":
                    pos += 1
                    return ("list", line, col, items)
                items.append(one())
        if kind == "symbol":
            return ("sym", line, col, value)
        if kind == "string":
            return ("str", line, col, value)
        if kind == "int":
            return ("int", line, col, value)
        if kind == "float":
            return ("float", line, col, value)
        return ("bool", line, col, value)

    if not tokens:
        raise DefError("Syntax", 1, 1, "empty document")
    root = one()
    if pos != len(tokens):
        line, col = tokens[pos][1:3]
        raise DefError("Syntax", line, col,
                       "unexpected trailing form after the model-def definition")
    return root


DTYPES = {"float32", "float16", "bfloat16", "float64", "int8", "uint8",
          "int16", "int32", "int64", "bool"}
HEADER = {":version", ":name", ":params", ":inputs", ":outputs", ":ops", ":body"}
REQUIRED = {":version", ":name", ":inputs", ":outputs", ":body"}


def sym(node):
    return node[0] == "sym" and node[3]


def type_error(category, node, message):
    return DefError(category, node[1], node[2], message)


def validate(root):
    if root[0] != "list" or not root[3] or not (sym(root[3][0]) == "model-def"):
        raise type_error("Syntax", root,
                         "a .def file must be one (model-def ...) form")
    items = root[3]
    if len(items) % 2 != 1:
        raise type_error("Syntax", root,
                         "model-def header is a list of :key value pairs")
    header = {}
    for k in range(1, len(items), 2):
        key, value = items[k], items[k + 1]
        if not (key[0] == "sym" and key[3].startswith(":")):
            raise type_error("Syntax", key, "expected a :key keyword")
        if key[3] in header:
            raise type_error("Syntax", key, "duplicate header key " + key[3])
        if key[3] not in HEADER:
            raise type_error("Unsupported", key, "unknown header key " + key[3])
        header[key[3]] = value
    for key in REQUIRED:
        if key not in header:
            raise type_error("Syntax", root,
                             "missing required header key " + key)
    if header[":version"][0] != "int" or header[":version"][3] != 1:
        raise type_error("Unsupported", header[":version"],
                         "unsupported .def version (expected 1)")
    if header[":name"][0] != "str":
        raise type_error("Syntax", header[":name"], ":name must be a string")

    params = set()
    if ":params" in header:
        plist = header[":params"]
        if plist[0] != "list":
            raise type_error("Syntax", plist, ":params must be a list")
        for p in plist[3]:
            if (p[0] != "list" or len(p[3]) != 2
                    or not (p[3][0][0] == "sym" and not p[3][0][3].startswith(":"))):
                raise type_error("Syntax", p,
                                 "expected (name value) in :params")
            if p[3][0][3] in params:
                raise type_error("Semantic", p,
                                 "duplicate parameter '" + p[3][0][3] + "'")
            params.add(p[3][0][3])
            if p[3][1][0] not in ("int", "float"):
                raise type_error("Syntax", p[3][1],
                                 "a parameter value must be an integer or float")

    def io_list(key):
        lst = header[key]
        if lst[0] != "list":
            raise type_error("Syntax", lst, key + " must be a list")
        names = set()
        for d in lst[3]:
            if (d[0] != "list" or len(d[3]) != 3
                    or not (d[3][0][0] == "sym" and not d[3][0][3].startswith(":"))
                    or not (d[3][1][0] == "sym" and not d[3][1][3].startswith(":"))):
                raise type_error("Syntax", d,
                                 "expected (<name> <dtype> (<dims...>))")
            if d[3][1][3] not in DTYPES:
                raise type_error("Semantic", d[3][1],
                                 "invalid dtype '" + d[3][1][3] + "'")
            if d[3][2][0] != "list":
                raise type_error("Syntax", d[3][2],
                                 "expected a shape list (dims...)")
            for dim in d[3][2][3]:
                if dim[0] == "int":
                    if dim[3] < 0:
                        raise type_error("Semantic", dim,
                                         "shape dimensions must be non-negative")
                elif dim[0] == "sym" and not dim[3].startswith(":"):
                    if dim[3] not in params:
                        raise type_error(
                            "Semantic", dim, "shape dimension '" + dim[3] +
                            "' is not a parameter")
                else:
                    raise type_error(
                        "Syntax", dim, "a shape dimension must be an integer "
                        "or a parameter symbol")
            if d[3][0][3] in names:
                raise type_error("Semantic", d,
                                 "duplicate " + key[1:] + " name '" +
                                 d[3][0][3] + "'")
            names.add(d[3][0][3])

    io_list(":inputs")
    io_list(":outputs")
    if not header[":outputs"][3]:
        raise type_error("Syntax", header[":outputs"],
                         ":outputs must declare at least one value")

    if ":ops" in header:
        ops = header[":ops"]
        if ops[0] != "list":
            raise type_error("Syntax", ops, ":ops must be a list")
        seen = set()
        for form in ops[3]:
            if (form[0] != "list" or len(form[3]) < 4
                    or not (sym(form[3][0]) == "define-op")):
                raise type_error(
                    "Syntax", form,
                    "expected (define-op <name> (<param>...) <expr>...) in :ops")
            name = form[3][1]
            if not (name[0] == "sym" and not name[3].startswith(":")):
                raise type_error("Syntax", name, "define-op needs a name symbol")
            if form[3][1][3] in seen:
                raise type_error("Semantic", form,
                                 "duplicate define-op '" + form[3][1][3] + "'")
            seen.add(form[3][1][3])
            plist = form[3][2]
            if plist[0] != "list":
                raise type_error("Syntax", plist,
                                 "define-op parameters must be a list of symbols")
            names = set()
            for p in plist[3]:
                if not (p[0] == "sym" and not p[3].startswith(":")):
                    raise type_error("Syntax", p,
                                     "define-op parameter must be a symbol")
                if p[3] in names:
                    raise type_error("Semantic", p,
                                     "duplicate define-op parameter '" + p[3] + "'")
                names.add(p[3])
    body = header[":body"]
    if body[0] != "list" or not body[3]:
        raise type_error("Syntax", body,
                         ":body must be a non-empty list of expressions")
    return header


def format_f32(value):
    packed = struct.pack("<f", value)
    value = struct.unpack("<f", packed)[0]
    if value == 0.0:
        return "-0.0" if math.copysign(1.0, value) < 0 else "0.0"
    neg = math.copysign(1.0, value) < 0
    for precision in range(1, 10):
        text = "%.*e" % (precision - 1, value)
        back = struct.pack("<f", float(text))
        if back == packed:
            break
    body = text.lstrip("-")
    mantissa, _, exponent = body.partition("e")
    exp10 = int(exponent)
    digits = mantissa.replace(".", "")
    while len(digits) > 1 and digits.endswith("0"):
        digits = digits[:-1]
    out = "-" if neg else ""
    if -4 <= exp10 < 6:
        if exp10 >= 0:
            int_digits = exp10 + 1
            if len(digits) > int_digits:
                return out + digits[:int_digits] + "." + digits[int_digits:]
            return out + digits + "0" * (int_digits - len(digits)) + ".0"
        return out + "0." + "0" * (-exp10 - 1) + digits
    out += digits[0]
    if len(digits) > 1:
        out += "." + digits[1:]
    out += "e" + ("+" if exp10 >= 0 else "-")
    out += str(abs(exp10)).rjust(2, "0")
    return out


def quote_string(text):
    out = '"'
    for c in text:
        out += {"\"": "\\\"", "\\": "\\\\", "\n": "\\n",
                "\t": "\\t", "\r": "\\r"}.get(c, c)
    return out + '"'


def inline(node):
    kind = node[0]
    if kind == "sym":
        return node[3]
    if kind == "str":
        return quote_string(node[3])
    if kind == "int":
        return str(node[3])
    if kind == "float":
        return format_f32(node[3])
    if kind == "bool":
        return "#t" if node[3] else "#f"
    return "(" + " ".join(inline(x) for x in node[3]) + ")"


def json_node(node):
    kind = node[0]
    if kind == "list":
        return {"list": [json_node(x) for x in node[3]]}
    if kind == "sym":
        return {"sym": node[3]}
    if kind == "str":
        return {"str": node[3]}
    if kind == "int":
        return {"int": str(node[3])}
    if kind == "float":
        return {"float": format_f32(node[3])}
    return {"bool": node[3]}


class Pretty:
    WIDTH = 76

    def __init__(self):
        self.out, self.col = "", 0

    def put(self, text):
        self.out += text
        self.col += len(text.encode("utf-8"))

    def newline(self, indent):
        self.out += "\n" + " " * indent
        self.col = indent

    def render(self, root):
        self.print(root, 0)
        self.put("\n")
        return self.out

    @staticmethod
    def is_model_def(node):
        return (node[0] == "list" and node[3] and
                sym(node[3][0]) == "model-def")

    def print(self, node, indent):
        if node[0] != "list":
            self.put(inline(node))
            return
        items = node[3]
        if self.is_model_def(node) and len(items) >= 3:
            self.put("(model-def")
            pairs = {}
            for k in range(1, len(items) - 1, 2):
                pairs[items[k][3]] = items[k + 1]
            for key in (":version", ":name", ":params", ":inputs", ":outputs",
                        ":ops", ":body"):
                if key not in pairs:
                    continue
                self.newline(indent + 2)
                self.put(key)
                value = inline(pairs[key])
                if self.col + 1 + len(value.encode("utf-8")) <= self.WIDTH:
                    self.put(" " + value)
                else:
                    self.newline(indent + 4)
                    self.print(pairs[key], indent + 4)
            self.newline(indent)
            self.put(")")
            return
        flat = inline(node)
        if self.col + len(flat.encode("utf-8")) <= self.WIDTH:
            self.put(flat)
            return
        self.put("(")
        start = 0
        if items and items[0][0] == "sym":
            self.put(items[0][3])
            start = 1
        for k in range(start, len(items)):
            item = inline(items[k])
            if self.col + 1 + len(item.encode("utf-8")) <= self.WIDTH:
                self.put(" " + item)
            else:
                self.newline(indent + 2)
                self.print(items[k], indent + 2)
        self.newline(indent)
        self.put(")")


def main(argv):
    if len(argv) != 3 or argv[1] not in ("--json", "--canonical"):
        sys.stderr.write("usage: def_parser.py (--json|--canonical) MODEL.def\n")
        return 2
    try:
        if argv[2] == "-":
            text = sys.stdin.read()
        else:
            with open(argv[2], encoding="utf-8") as f:
                text = f.read()
        root = read(Lexer(text).tokens())
        validate(root)
        if argv[1] == "--json":
            sys.stdout.write(json.dumps(json_node(root), separators=(",", ":"),
                                        ensure_ascii=False) + "\n")
        else:
            sys.stdout.write(Pretty().render(root))
        return 0
    except UnicodeDecodeError:
        sys.stderr.write("def: Lexical 1:1: input is not valid UTF-8\n")
        return 1
    except DefError as e:
        sys.stderr.write("def: %s %d:%d: %s\n" %
                         (e.category, e.line, e.column, e.message))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
