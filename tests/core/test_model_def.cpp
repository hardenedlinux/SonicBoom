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

// test_model_def.cpp — the `.def` conformance suite.
//
// Every file under tests/data/def-conformance/valid must load, expand and
// produce exactly the expected JSON and canonical text. Every file under
// invalid/ must be rejected. The C++ loader is additionally compared, byte for
// byte, against the independent stdlib-only reference reader
// tools/def_parser.py, which is run here as a subprocess.

#include <sonicboom/sx/model_def.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef SONICBOOM_SRC_DIR
#define SONICBOOM_SRC_DIR "."
#endif

namespace sx = sonicboom::sx;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "  FAIL: " << what << "\n";
    ++g_failures;
  }
}

std::string read_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Run a shell command and capture its standard output; `status` receives the
// shell exit status.
std::string run_capture(const std::string& cmd, int* status) {
  std::string out;
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) {
    *status = -1;
    return out;
  }
  char buf[4096];
  std::size_t n;
  while ((n = fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
  *status = pclose(p);
  return out;
}

std::vector<fs::path> def_files(const fs::path& dir) {
  std::vector<fs::path> out;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    const std::string name = e.path().filename().string();
    if (name.size() < 4 || name.compare(name.size() - 4, 4, ".def") != 0)
      continue;
    // The generated expected files are also *.def; only the source ones are
    // inputs.
    if (name.find(".canonical.def") != std::string::npos) continue;
    out.push_back(e.path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

void test_valid(const std::string& root, const std::string& python) {
  const fs::path dir = fs::path(root) / "tests/data/def-conformance/valid";
  for (const fs::path& path : def_files(dir)) {
    const std::string text = read_file(path);
    const std::string name = path.filename().string();

    const std::string stem = path.string().substr(0, path.string().size() - 4);
    auto json = sx::model_def_parse_json(text);
    check(json.has_value(), name + ": model_def_parse_json failed" +
                                (json ? "" : ": " + json.error().message));
    if (json) {
      std::ifstream expected(stem + ".json", std::ios::binary);
      std::ostringstream ss;
      ss << expected.rdbuf();
      check(*json == ss.str(), name + ": JSON differs from expected");
      check(!json->empty() && json->back() == '\n',
            name + ": JSON is not LF-terminated");

      int status = -1;
      const std::string py = run_capture(
          python + " " + std::string(SONICBOOM_SRC_DIR) +
              "/tools/def_parser.py --json '" + path.string() + "' 2>/dev/null",
          &status);
      check(status == 0, name + ": reference parser rejected a valid file");
      check(py == *json, name + ": C++ and Python JSON differ");
    }

    auto canon = sx::model_def_canonicalize(text);
    check(canon.has_value(), name + ": model_def_canonicalize failed" +
                                 (canon ? "" : ": " + canon.error().message));
    if (canon) {
      std::ifstream expected(stem + ".canonical.def", std::ios::binary);
      std::ostringstream ss;
      ss << expected.rdbuf();
      check(*canon == ss.str(), name + ": canonical text differs from expected");

      int status = -1;
      const std::string py = run_capture(
          python + " " + std::string(SONICBOOM_SRC_DIR) +
              "/tools/def_parser.py --canonical '" + path.string() + "' 2>/dev/null",
          &status);
      check(status == 0, name + ": reference canonicalize rejected a valid file");
      check(py == *canon, name + ": C++ and Python canonical text differ");
    }

    auto doc = sx::model_def_expand(text, {}, {});
    check(doc.has_value(), name + ": expansion failed" +
                               (doc ? "" : ": " + doc.error().message));
    if (doc) {
      check(!doc->graph.outputs.empty(), name + ": expanded graph has no outputs");
      check(doc->version_major == 0 && doc->version_minor == 1,
            name + ": expanded document is not S-Expr v0.1");
      // Every non-input graph value must be defined exactly once.
      std::size_t defs = 0;
      for (const auto& node : doc->graph.nodes) defs += node.outputs.size();
      check(defs == doc->graph.nodes.size(),
            name + ": an expansion node has an unexpected output count");
    }
  }
}

void test_invalid(const std::string& root, const std::string& python) {
  const fs::path dir = fs::path(root) / "tests/data/def-conformance/invalid";
  for (const fs::path& path : def_files(dir)) {
    const std::string text = read_file(path);
    const std::string name = path.filename().string();
    check(!sx::model_def_parse_json(text).has_value(),
          name + ": invalid file produced JSON");
    check(!sx::model_def_canonicalize(text).has_value(),
          name + ": invalid file was canonicalized");
    check(!sx::model_def_expand(text, {}, {}).has_value(),
          name + ": invalid file was expanded");

    int status = -1;
    run_capture(python + " " + std::string(SONICBOOM_SRC_DIR) +
                    "/tools/def_parser.py --json '" + path.string() + "' 2>/dev/null",
                &status);
    check(status != 0, name + ": reference parser accepted an invalid file");
  }
}

void test_overrides_and_weights_map() {
  const std::string def = R"((model-def
  :version 1
  :name "bucket"
  :params ((B 2) (T 8) (D 4))
  :inputs ((x float32 (B T D)))
  :outputs ((y float32 (B T D)))
  :body ((add (weight "w" float32 (D)) x))))";
  auto doc = sx::model_def_expand(def, "((T 4))",
                                  "model.decoder.w\tw\n");
  check(doc.has_value(), "override expansion failed" +
                             (doc ? std::string() : ": " + doc.error().message));
  if (doc) {
    check(doc->graph.inputs.size() == 1, "override: input count");
    check(doc->graph.inputs[0].type.shape.dims ==
              std::vector<std::int64_t>({2, 4, 4}),
          "override did not select the T=4 bucket");
    check(doc->graph.parameters.size() == 1, "override: parameter count");
    check(doc->graph.parameters[0].name == "model.decoder.w",
          "weights.map was not applied to the bound parameter");
    const auto* bound =
        std::get_if<sx::BoundData>(&doc->graph.parameters[0].data);
    check(bound && bound->name == "model.decoder.w",
          "bound parameter does not carry the state-dict name");
  }

  // A bucket parameter must stay a non-negative integer dimension.
  check(!sx::model_def_expand(def, "((T -1))", {}).has_value(),
        "a negative shape override was accepted");
  check(!sx::model_def_expand(def, "((T 4.5))", {}).has_value(),
        "a fractional shape override was accepted");
}

} // namespace

int main() {
  const std::string root = SONICBOOM_SRC_DIR;
  const std::string python = std::getenv("SONICBOOM_PYTHON")
                                 ? std::getenv("SONICBOOM_PYTHON")
                                 : "python3";
  if (!fs::exists(root + "/tests/data/def-conformance/valid")) {
    std::cerr << "missing " << root << "/tests/data/def-conformance\n";
    return 1;
  }

  test_valid(root, python);
  test_invalid(root, python);
  test_overrides_and_weights_map();

  if (g_failures) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "test_model_def: all checks passed\n";
  return 0;
}
