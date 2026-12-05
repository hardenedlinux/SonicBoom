#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""test_python_poc: the Guile binding and the Python proof of concept agree.

Builds a small safetensors store and one input, then runs the same two-layer
MLP twice: through (sonicboom compile) in Guile, which traces mlp2-forward.scm,
and through the .def in mlp2.def with bindings/python/sonicboom_poc.py. The
float32 outputs must be byte-identical (memcmp == 0) on every backend the
library has: always the CPU interpreter, and the device inference graph when
libsonicboom.so was built with CUDA.

Neither side imports torch. The weights are generated here, deterministically.
"""

import argparse
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))


def load_poc():
    path = os.path.join(repo_root(), "bindings", "python", "sonicboom_poc.py")
    spec = importlib.util.spec_from_file_location("sonicboom_poc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_safetensors(path, tensors):
    """TENSORS is a list of (name, shape, flat float values)."""
    header, blobs, offset = {}, [], 0
    for name, shape, values in tensors:
        data = struct.pack("<%df" % len(values), *values)
        header[name] = {"dtype": "F32", "shape": list(shape),
                        "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        for blob in blobs:
            handle.write(blob)


def weights():
    fc1 = [(i % 7 - 3) * 0.25 + i * 0.01 for i in range(4 * 8)]
    fc2 = [(i % 5 - 2) * 0.2 - i * 0.015 for i in range(8 * 3)]
    b1 = [0.1 * (i - 3) for i in range(8)]
    b2 = [-0.2, 0.05, 0.3]
    return [("fc1.weight", (4, 8), fc1), ("fc1.bias", (8,), b1),
            ("fc2.weight", (8, 3), fc2), ("fc2.bias", (3,), b2)]


def run_guile(guile, scheme_dir, script, weights_path, backend, input_path,
              output_path):
    env = dict(os.environ)
    env["GUILE_AUTO_COMPILE"] = "0"
    command = [guile, "--no-auto-compile", "-L", scheme_dir, script,
               weights_path, backend, input_path, output_path]
    result = subprocess.run(command, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        sys.stderr.write("guile (" + backend + ") failed with status %d\n%s\n" %
                         (result.returncode, result.stderr))
        return None
    with open(output_path, "rb") as handle:
        return handle.read()


def compare(backend, guile_bytes, python_bytes):
    if guile_bytes is None:
        return False
    if guile_bytes == python_bytes:
        print("test_python_poc: %s output is byte-identical (%d bytes)" %
              (backend, len(guile_bytes)))
        return True
    limit = min(len(guile_bytes), len(python_bytes))
    first = next((i for i in range(limit)
                  if guile_bytes[i] != python_bytes[i]), None)
    sys.stderr.write(
        "test_python_poc: %s outputs differ (%d vs %d bytes, first at %s)\n" %
        (backend, len(guile_bytes), len(python_bytes), first))
    return False


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--guile", default="guile")
    parser.add_argument("--scheme-dir", default=None)
    args = parser.parse_args(argv)

    root = repo_root()
    scheme_dir = args.scheme_dir or os.path.join(
        root, "bindings", "guile", "scheme")
    tests = os.path.join(root, "bindings", "python", "tests")
    def_path = os.path.join(tests, "mlp2.def")
    script = os.path.join(tests, "mlp2-forward.scm")

    poc = load_poc()
    api = poc.SonicBoom()
    backends = ["cpu"]
    if api.cuda_available():
        backends.append("device")

    fixture = tempfile.mkdtemp(prefix="sb-python-poc-")
    weights_path = os.path.join(fixture, "mlp2.safetensors")
    write_safetensors(weights_path, weights())
    input_values = [1.0, -2.0, 0.5, 3.0, -1.0, 0.25, 2.0, -0.5]
    input_bytes = struct.pack("<8f", *input_values)
    input_path = os.path.join(fixture, "x.f32")
    with open(input_path, "wb") as handle:
        handle.write(input_bytes)

    ok = True
    for backend in backends:
        guile_out = os.path.join(fixture, "guile-%s.f32" % backend)
        got = run_guile(args.guile, scheme_dir, script, weights_path, backend,
                        input_path, guile_out)
        want = poc.run(def_path, weights_path, None, None, backend,
                       [input_bytes])[0]
        ok = compare(backend, got, want) and ok
    shutil.rmtree(fixture, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
