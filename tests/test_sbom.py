#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# CTest unit test for tools/sbom/generate-sbom.py and verify-sbom.py.
# Builds tiny mock staged packages with the host C compiler (no model, no
# Vulkan runtime, no CUDA needed): a clean Vulkan stage must pass
# --require-libre; a tampered file must fail; a mock CUDA DT_NEEDED stage must
# pass without --require-libre and fail with it.

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from python_test_env import clean_env

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "tools" / "sbom" / "generate-sbom.py"
VER = ROOT / "tools" / "sbom" / "verify-sbom.py"


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                          env=clean_env())


def must(proc, what):
    if proc.returncode != 0:
        sys.stderr.write("test_sbom: %s failed (rc=%d)\n" % (what, proc.returncode))
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        sys.exit(1)


def compile_mock_lib(cc, out_path, extra_flags):
    src = out_path.parent / ("mock_" + out_path.name + ".c")
    src.write_text("int boom_mock_symbol(void) { return 42; }\n", encoding="utf-8")
    cmd = [cc, "-shared", "-fPIC", "-Wl,-soname,libsonicboom.so",
           "-o", str(out_path), str(src)] + extra_flags
    proc = run(cmd)
    src.unlink()
    must(proc, "compile mock library %s" % out_path)
    return out_path


def generate(stage, out_dir, variant, cc_arch="x86_64", with_cuda=0):
    proc = run([
        sys.executable, str(GEN),
        "--stage-dir", str(stage),
        "--variant", variant,
        "--version", "0.3.0-test",
        "--commit", "testcommit",
        "--arch", cc_arch,
        "--mlir-version", "none",
        "--with-guile", "0",
        "--with-cuda", str(with_cuda),
        "--readelf", READELF,
        "--out-dir", str(out_dir),
    ])
    must(proc, "generate-sbom")
    return proc


def verify(stage, sbom_dir, require_libre):
    cmd = [sys.executable, str(VER),
           "--stage-dir", str(stage),
           "--sbom-dir", str(sbom_dir),
           "--readelf", READELF]
    if require_libre:
        cmd.append("--require-libre")
    return run(cmd)


def main():
    global READELF
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    ap.add_argument("--readelf", default="readelf")
    args = ap.parse_args()
    READELF = args.readelf

    tmp = Path(tempfile.mkdtemp(prefix="sbom-test-"))
    try:
        # ---- 1. Positive: clean Vulkan stage ----
        pos = tmp / "pos"
        (pos / "lib").mkdir(parents=True)
        (pos / "include" / "sonicboom").mkdir(parents=True)
        (pos / "include" / "sonicboom" / "capi.h").write_text(
            "/* mock capi.h */\n", encoding="utf-8")
        compile_mock_lib(args.cc, pos / "lib" / "libsonicboom.so", ["-lm"])
        sbom_pos = pos / "share" / "sonicboom" / "sbom"
        generate(pos, sbom_pos, "linux-x86_64-vulkan")
        vp = verify(pos, sbom_pos, True)
        must(vp, "verify-sbom --require-libre on clean Vulkan stage")
        spdx_files = list(sbom_pos.glob("*.spdx.json"))
        cdx_files = list(sbom_pos.glob("*.cdx.json"))
        assert len(spdx_files) == 1 and len(cdx_files) == 1, "SBOM files missing"
        assert (sbom_pos / "SBOM-SUMMARY.txt").is_file(), "summary missing"
        spdx = json.loads(spdx_files[0].read_text(encoding="utf-8"))
        cdx = json.loads(cdx_files[0].read_text(encoding="utf-8"))
        assert spdx["spdxVersion"] == "SPDX-2.3"
        assert cdx["bomFormat"] == "CycloneDX" and cdx["specVersion"] == "1.5"
        props = {p["name"]: p["value"] for p in cdx["properties"]}
        assert props["sonicboom:libre_stack_verified"] == "true"
        assert any(p["name"] == "SonicBoom" for p in spdx["packages"])
        assert any("Apache-2.0" == p["licenseDeclared"]
                   for p in spdx["packages"]), "shaderc/libvulkan license missing"
        print("test_sbom: PASS clean Vulkan stage (--require-libre)")

        # ---- 2. Negative: tampered SHA ----
        (pos / "include" / "sonicboom" / "capi.h").write_text(
            "/* mock capi.h tampered */\n", encoding="utf-8")
        vt = verify(pos, sbom_pos, True)
        if vt.returncode == 0:
            sys.stderr.write("test_sbom: tampered file unexpectedly verified\n")
            return 1
        if "SHA-256 mismatch" not in vt.stderr:
            sys.stderr.write("test_sbom: expected SHA-256 mismatch message:\n")
            sys.stderr.write(vt.stderr)
            return 1
        print("test_sbom: PASS tampered SHA rejected")

        # ---- 3. Negative: mock CUDA DT_NEEDED / license ----
        cuda_stage = tmp / "cuda"
        (cuda_stage / "lib").mkdir(parents=True)
        fake_cudart = cuda_stage / "lib" / "libcudart.so.12"
        src = tmp / "mock_cudart.c"
        src.write_text("int boom_mock_cudart(void) { return 7; }\n",
                       encoding="utf-8")
        p = run([args.cc, "-shared", "-fPIC", "-Wl,-soname,libcudart.so.12",
                 "-o", str(fake_cudart), str(src)])
        must(p, "compile mock libcudart.so.12")
        compile_mock_lib(
            args.cc, cuda_stage / "lib" / "libsonicboom.so",
            ["-L%s" % (cuda_stage / "lib"),
             "-Wl,--no-as-needed",
             "-Wl,-l:libcudart.so.12"])
        sbom_cuda = cuda_stage / "share" / "sonicboom" / "sbom"
        generate(cuda_stage, sbom_cuda, "linux-x86_64-cuda13-sm86", with_cuda=0)
        v_no = verify(cuda_stage, sbom_cuda, False)
        must(v_no, "verify-sbom (no --require-libre) on CUDA mock stage")
        v_libre = verify(cuda_stage, sbom_cuda, True)
        if v_libre.returncode == 0:
            sys.stderr.write(
                "test_sbom: CUDA mock stage unexpectedly passed --require-libre\n")
            return 1
        if "libre stack violation" not in v_libre.stderr:
            sys.stderr.write("test_sbom: expected libre stack violation:\n")
            sys.stderr.write(v_libre.stderr)
            return 1
        cdx_cuda = json.loads(
            list(sbom_cuda.glob("*.cdx.json"))[0].read_text(encoding="utf-8"))
        props_cuda = {p["name"]: p["value"] for p in cdx_cuda["properties"]}
        assert props_cuda["sonicboom:libre_stack_verified"] == "false"
        spdx_cuda = json.loads(
            list(sbom_cuda.glob("*.spdx.json"))[0].read_text(encoding="utf-8"))
        assert any("LicenseRef-NVIDIA-CUDA-EULA" == p["licenseDeclared"]
                   for p in spdx_cuda["packages"])
        print("test_sbom: PASS CUDA mock fails --require-libre / passes without")

        print("test_sbom: ALL PASS")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
