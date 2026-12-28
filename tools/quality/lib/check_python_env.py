#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Static check: Python tests that spawn a compiler must use clean_env().

The sanitizer gate runs CTests with LD_PRELOAD/ASAN_OPTIONS/LSAN_OPTIONS/
UBSAN_OPTIONS in the environment. A Python test that forwards that environment
to a host compiler (or to a helper that runs one) makes the compiler runtime
show up in LeakSanitizer reports (e.g. a leaked cc1 allocation). Every
subprocess call in a test module that constructs compiler commands must pass
env=clean_env() (see tests/python_test_env.py).

Usage: check_python_env.py [--root REPO_ROOT]
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

COMPILER_STRING_RE = re.compile(
    r"^(gcc|g\+\+|c\+\+|cc|clang|clang\+\+)(-\d+(\.\d+)*)?$")
COMPILER_NAME_RE = re.compile(
    r"(^|_)(cc|gcc|gxx|cxx|clang|compiler|c_compiler)($|_)", re.I)
COMPILER_FLAG_RE = re.compile(r"(^|/)--?(cc|gcc|cxx|clang)($|=)")
SUBPROCESS_ATTRS = {
    "run", "Popen", "call", "check_call", "check_output",
    "getoutput", "getstatusoutput",
}
CLEAN_ENV_FUNCS = {"clean_env"}


def _is_clean_env_expr(node: ast.AST, clean_names: set[str]) -> bool:
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in CLEAN_ENV_FUNCS:
            return True
        if isinstance(fn, ast.Attribute) and fn.attr in CLEAN_ENV_FUNCS:
            return True
    if isinstance(node, ast.Name) and node.id in clean_names:
        return True
    return False


def _module_clean_env_names(tree: ast.Module) -> set[str]:
    """Names assigned from clean_env() at module or function scope."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_clean_env_expr(node.value, set()):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


def _file_has_compiler_material(tree: ast.Module) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value.strip()
            if COMPILER_STRING_RE.match(value) or COMPILER_FLAG_RE.search(value):
                hits.append("string %r at line %d" % (value, node.lineno))
        elif isinstance(node, ast.Name) and COMPILER_NAME_RE.search(node.id):
            hits.append("name %r at line %d" % (node.id, node.lineno))
        elif isinstance(node, ast.Attribute) and COMPILER_NAME_RE.search(node.attr):
            hits.append("attribute %r at line %d" % (node.attr, node.lineno))
    return hits


def _is_subprocess_call(node: ast.Call) -> bool:
    fn = node.func
    return (isinstance(fn, ast.Attribute)
            and fn.attr in SUBPROCESS_ATTRS
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "subprocess")


def check_file(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    if not _file_has_compiler_material(tree):
        return []
    clean_names = _module_clean_env_names(tree)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_subprocess_call(node):
            continue
        env_kw = next((kw for kw in node.keywords if kw.arg == "env"), None)
        if env_kw is not None and _is_clean_env_expr(env_kw.value, clean_names):
            continue
        violations.append(
            "%s:%d: %s() spawns a compiler command without env=clean_env()"
            % (path, node.lineno, node.func.attr))
    return violations


def find_test_files(root: Path) -> list[Path]:
    files: set[Path] = set()
    for base in (root / "tests", root / "bindings"):
        if not base.is_dir():
            continue
        files.update(p for p in base.rglob("*.py")
                     if p.name.startswith("test_")
                     or "tests" in p.relative_to(base).parts)
    return sorted(files)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3]))
    args = ap.parse_args()
    root = Path(args.root).resolve()

    files = find_test_files(root)
    violations: list[str] = []
    for path in files:
        if path.name == "python_test_env.py":
            continue
        try:
            violations.extend(check_file(path))
        except SyntaxError as exc:
            violations.append("%s: syntax error: %s" % (path, exc))

    print("mode=python-env files=%d violations=%d" % (len(files), len(violations)))
    for v in violations:
        print("DIAG " + v)
    print("summary mode=python-env files=%d diagnostic_files=%d diagnostics=%d"
          % (len(files), len(violations), len(violations)))
    return 0 if not violations else 1


if __name__ == "__main__":
    sys.exit(main())
