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

// Language-neutral model definitions (`.def`): a strict, small S-expression
// language for describing a model graph as data. This header is the public
// entry point of the core loader documented in docs/model-definitions.md.
//
// The `.def` language is deliberately not Scheme: it has no reader macros, no
// quote/quasiquote, no vectors, characters, block comments, symbol escapes or
// dotted pairs. It is plain nested lists of atoms, so any language can parse
// it. This file is pure C++23 with no CUDA, native-torch, Guile or MLIR
// dependency; it compiles and behaves identically in a CPU-only build.

#include <expected>
#include <string>
#include <string_view>

#include <sonicboom/sx/ir.h>
#include <sonicboom/sx/parser.h>

namespace sonicboom::sx {

// Dump the parsed definition as canonical JSON. This is the conformance
// artifact: the C++ reader and the standalone reference parser
// (tools/def_parser.py) must produce byte-identical text for the same input.
// The result ends with a single LF. Lexical, syntax and schema errors are
// reported through `Error`; semantic expansion errors are not (see
// model_def_canonicalize and model_def_expand).
std::expected<std::string, Error>
model_def_parse_json(std::string_view def_text);

// Validate a definition fully (parse, schema, expansion) and emit it in
// canonical `.def` text: two-space indentation, single spaces, shortest exact
// float32 literals, the fixed header order, LF line endings and one trailing
// LF. Two readers of the same model produce byte-identical output, so its
// SHA-256 identifies the model.
std::expected<std::string, Error>
model_def_canonicalize(std::string_view def_text);

// Expand a definition into a standard S-Expr v0.1 Document: `define-op` bodies
// are inlined, `repeat` loops are unrolled, parameter symbols are substituted,
// and `weight` forms become `(data :bound "<state-dict name>")` parameters.
//
// `param_overrides` is empty or a `.def` list `((name value) ...)` that replaces
// (or adds) entries of the definition's `:params`. It is how a caller selects a
// bucket (for example `((T 448))`) without rewriting the file.
//
// `weights_map_text` is empty or the `weights.map` text: one
// `state_dict_name<TAB>logical_name` mapping per line, `#` comments. The
// logical name a definition uses is translated to the state-dict name the
// weight store is opened with; an unmapped logical name is used unchanged.
std::expected<Document, Error>
model_def_expand(std::string_view def_text, std::string_view param_overrides,
                 std::string_view weights_map_text);

} // namespace sonicboom::sx
