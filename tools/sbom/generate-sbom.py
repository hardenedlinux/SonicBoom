#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# Generate a deterministically ordered SPDX 2.3 JSON, CycloneDX 1.5 JSON and
# human-readable summary for one staged SonicBoom package. Python standard
# library only (no third-party modules, no network).

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

SBOM_REL = Path("share/sonicboom/sbom")

LIB_CANDIDATES = (
    "lib/libsonicboom.so",
    "lib/x86_64-linux-gnu/libsonicboom.so",
    "lib/aarch64-linux-gnu/libsonicboom.so",
    "lib/arm64-v8a/libsonicboom.so",
    "usr/lib/x86_64-linux-gnu/libsonicboom.so",
    "usr/lib/aarch64-linux-gnu/libsonicboom.so",
    "usr/lib/arm64-v8a/libsonicboom.so",
)

NEEDED_RE = re.compile(r"\(NEEDED\).*?\[([^\]]+)\]")
SELF_SONAMES = {"libsonicboom.so"}


def die(msg):
    sys.stderr.write("generate-sbom.py: error: %s\n" % msg)
    sys.exit(1)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def readelf_needed(readelf, path):
    try:
        proc = subprocess.run([readelf, "-d", str(path)],
                              capture_output=True, text=True, check=False)
    except FileNotFoundError:
        die("readelf program not found: %s" % readelf)
    if proc.returncode != 0:
        die("readelf failed on %s: %s" % (path, proc.stderr.strip()))
    needed = []
    for line in proc.stdout.splitlines():
        m = NEEDED_RE.search(line)
        if m:
            needed.append(m.group(1))
    return sorted(set(needed))


def find_lib(stage):
    for rel in LIB_CANDIDATES:
        p = stage / rel
        if p.is_file():
            return p
    # Fall back to any libsonicboom.so under lib/ or usr/lib/ (sorted).
    matches = sorted(p for p in stage.rglob("libsonicboom.so") if p.is_file())
    return matches[0] if matches else None


def collect_needed(readelf, stage, lib):
    needed = set(readelf_needed(readelf, lib))
    bin_dir = stage / "bin"
    if bin_dir.is_dir():
        for p in sorted(bin_dir.iterdir()):
            if not p.is_file() or p.is_symlink():
                continue
            try:
                with open(p, "rb") as f:
                    if f.read(4) != b"\x7fELF":
                        continue
            except OSError:
                continue
            needed.update(n for n in readelf_needed(readelf, p)
                          if n not in SELF_SONAMES)
    return sorted(needed)


def is_cuda_soname(soname):
    return bool(re.match(
        r"^lib(cuda|cudart|cublas|cublasLt|cufft|cusolver|cusparse|cudnn|nvrtc|nvidia)",
        soname))


def license_for_library(soname, arch):
    """Return (license_expression, note) for one DT_NEEDED library."""
    n = soname
    if is_cuda_soname(n):
        return "LicenseRef-NVIDIA-CUDA-EULA", "NVIDIA CUDA runtime/driver"
    if n.startswith("libvulkan"):
        return "Apache-2.0", "Vulkan loader"
    if n.startswith("libguile"):
        return "LGPL-3.0-or-later", "GNU Guile"
    if n.startswith("libstdc++"):
        return "GPL-3.0-or-later WITH GCC-exception-3.1", "GNU libstdc++ runtime"
    if n.startswith("libgcc_s") or n.startswith("libgomp"):
        return "GPL-3.0-or-later WITH GCC-exception-3.1", "GNU compiler runtime"
    if n.startswith("libatomic"):
        return "GPL-3.0-or-later WITH GCC-exception-3.1", "GNU atomic runtime"
    if n.startswith("libpng"):
        return "libpng-2.0", "PNG reference library"
    if n.startswith("libjpeg"):
        return "BSD-3-Clause AND IJG AND Zlib", "libjpeg-turbo"
    if n.startswith("libwebp") or n.startswith("libsharpyuv"):
        return "BSD-3-Clause", "WebP image codec"
    if n.startswith("libz.so") or n.startswith("libz."):
        return "Zlib", "zlib compression library"
    if n.startswith("libzstd"):
        return "BSD-3-Clause OR GPL-2.0-only", "Zstandard"
    if n.startswith("libc++_shared") or n.startswith("libunwind"):
        return "Apache-2.0 WITH LLVM-exception", "LLVM C++ runtime"
    if n.startswith("libc.so") and arch == "aarch64" and n == "libc.so":
        return "Apache-2.0", "Android bionic libc"
    if n == "libm.so" and arch == "aarch64":
        return "Apache-2.0", "Android bionic libm"
    if n == "libdl.so" and arch == "aarch64":
        return "Apache-2.0", "Android bionic libdl"
    if n == "liblog.so":
        return "Apache-2.0", "Android log library"
    if (n.startswith("libc.so") or n.startswith("libm.so") or
            n.startswith("libdl.so") or n.startswith("libpthread.so") or
            n.startswith("librt.so") or n.startswith("libutil.so") or
            n.startswith("libanl.so") or n.startswith("ld-linux") or
            n.startswith("ld-2") or n.startswith("ld-musl")):
        return "LGPL-2.1-or-later", "C runtime library"
    return "NOASSERTION", "unclassified runtime library"


def is_libre_license(expr):
    if not expr:
        return False
    up = str(expr)
    if "LicenseRef-" in up or "NOASSERTION" in up or "NVIDIA" in up:
        return False
    if re.search(r"\bCUDA\b", up):
        return False
    return True


def slug(text):
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")
    return s or "item"


def deterministic_created():
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch:
        try:
            dt = datetime.datetime.fromtimestamp(int(epoch),
                                                 tz=datetime.timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except (ValueError, OverflowError, OSError):
            pass
    # Fixed, reproducible timestamp: SBOM bytes must not depend on the wall
    # clock. A reproducible build may override it with SOURCE_DATE_EPOCH.
    return "2026-01-01T00:00:00Z"


def walk_stage(stage):
    files = []
    for dirpath, dirnames, filenames in os.walk(stage, followlinks=False):
        dirnames.sort()
        dp = Path(dirpath)
        rel_dir = dp.relative_to(stage)
        if rel_dir.parts[:3] == SBOM_REL.parts:
            dirnames[:] = []
            continue
        for name in sorted(filenames):
            p = dp / name
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(stage).as_posix()
            if rel == SBOM_REL.as_posix() or rel.startswith(SBOM_REL.as_posix() + "/"):
                continue
            files.append((rel, p))
    files.sort(key=lambda item: item[0])
    return files


def main():
    ap = argparse.ArgumentParser(description="Generate SPDX 2.3 + CycloneDX 1.5 SBOM")
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--mlir-version", required=True)
    ap.add_argument("--with-guile", required=True, type=int)
    ap.add_argument("--with-cuda", required=True, type=int)
    ap.add_argument("--readelf", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    stage = Path(args.stage_dir).resolve()
    if not stage.is_dir():
        die("stage dir does not exist: %s" % stage)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lib = find_lib(stage)
    needed = []
    if lib is not None:
        needed = collect_needed(args.readelf, stage, lib)

    files = []
    total_bytes = 0
    for idx, (rel, p) in enumerate(walk_stage(stage), start=1):
        size = p.stat().st_size
        digest = sha256_file(p)
        total_bytes += size
        files.append({
            "SPDXID": "SPDXRef-File-%04d" % idx,
            "fileName": "./" + rel,
            "checksums": [{"algorithm": "SHA256", "checksumValue": digest}],
            "licenseConcluded": "NOASSERTION",
            "licenseInfoInFiles": ["NOASSERTION"],
            "copyrightText": "NOASSERTION",
            "comment": "size_bytes=%d" % size,
        })

    # Components / packages.
    packages = []
    used_ids = set()

    def add_package(name, version, lic, comment, purpose="LIBRARY", spprefix="Package"):
        base = "SPDXRef-%s-%s" % (spprefix, slug(name))
        sid = base
        n = 2
        while sid in used_ids:
            sid = "%s-%d" % (base, n)
            n += 1
        used_ids.add(sid)
        pkg = {
            "SPDXID": sid,
            "name": name,
            "versionInfo": version or "unknown",
            "downloadLocation": "NOASSERTION",
            "filesAnalyzed": False,
            "licenseConcluded": lic,
            "licenseDeclared": lic,
            "copyrightText": "NOASSERTION",
            "primaryPackagePurpose": purpose,
            "comment": comment,
        }
        packages.append(pkg)
        return sid

    root_id = add_package(
        "SonicBoom", args.version, "GPL-3.0-or-later",
        "SonicBoom runtime (%s variant, %s)" % (args.variant, args.arch),
        purpose="APPLICATION", spprefix="Package-SonicBoom")

    # Statically-linked / build-time components.
    mlir_version = (args.mlir_version or "").strip()
    if mlir_version and mlir_version.lower() != "none":
        add_package(
            "LLVM/MLIR", mlir_version, "Apache-2.0 WITH LLVM-exception",
            "statically linked host compiler (Boom IR lowering / SPIR-V glue codegen)")

    vulkan_variant = "vulkan" in args.variant.lower() or any(
        n.startswith("libvulkan") for n in needed)
    if vulkan_variant:
        add_package(
            "shaderc (glslc)", "build-time", "Apache-2.0",
            "build-time SPIR-V shader compiler; shaders embedded in libsonicboom.so")

    if args.with_guile not in (0, 1):
        die("--with-guile must be 0 or 1")
    if args.with_guile == 1:
        add_package("GNU Guile", "3.0.9+", "LGPL-3.0-or-later",
                    "official GNU Guile 3.0 language binding")

    if args.with_cuda not in (0, 1):
        die("--with-cuda must be 0 or 1")
    if args.with_cuda == 1:
        add_package("NVIDIA CUDA", "13.0", "LicenseRef-NVIDIA-CUDA-EULA",
                    "NVIDIA CUDA runtime/driver (not bundled)")

    # ggml (MIT) derived quant code is compiled into the SonicBoom runtime.
    add_package("ggml / llama.cpp derived code", "adapted", "MIT",
                "SonicBoom-owned adapted quant code derived from ggml (MIT); see NOTICE")

    if vulkan_variant and not any(n.startswith("libvulkan") for n in needed):
        add_package("libvulkan", "system", "Apache-2.0", "Vulkan loader")

    # Runtime DT_NEEDED dependencies (one package per SONAME).
    needed_pkg = {}
    for soname in needed:
        lic, note = license_for_library(soname, args.arch)
        sid = add_package(soname, "system", lic,
                          "DT_NEEDED runtime dependency: %s" % note)
        needed_pkg[soname] = sid

    # Sort packages deterministically by SPDXID; keep root first logically via id.
    packages.sort(key=lambda p: (0 if p["SPDXID"] == root_id else 1, p["SPDXID"]))

    libre = all(is_libre_license(p["licenseDeclared"]) for p in packages)
    libre = libre and not any(is_cuda_soname(n) for n in needed)

    spdx_name = "sonicboom-%s-%s" % (args.version, args.variant)
    doc_ns = "https://sonicboom.hardenedlinux.org/spdx/%s/%s/%s" % (
        slug(args.version), slug(args.variant), slug(args.commit))
    created = deterministic_created()

    relationships = [{
        "spdxElementId": "SPDXRef-DOCUMENT",
        "relationshipType": "DESCRIBES",
        "relatedSpdxElement": root_id,
    }]
    for f in files:
        relationships.append({
            "spdxElementId": root_id,
            "relationshipType": "CONTAINS",
            "relatedSpdxElement": f["SPDXID"],
        })
    for p in packages:
        if p["SPDXID"] == root_id:
            continue
        relationships.append({
            "spdxElementId": root_id,
            "relationshipType": "DEPENDS_ON",
            "relatedSpdxElement": p["SPDXID"],
        })
    relationships.sort(key=lambda r: (r["spdxElementId"], r["relationshipType"],
                                      r["relatedSpdxElement"]))

    spdx = {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": spdx_name,
        "documentNamespace": doc_ns,
        "creationInfo": {
            "created": created,
            "creators": [
                "Tool: sonicboom-sbom-generator-1.0.0",
                "Organization: SonicBoom",
            ],
        },
        "packages": packages,
        "files": files,
        "relationships": relationships,
    }

    # CycloneDX 1.5.
    def cdx_licenses(expr):
        if not expr or "[License" in expr:
            return [{"expression": expr or "NOASSERTION"}]
        if "LicenseRef-" in expr:
            return [{"expression": expr}]
        if expr == "NOASSERTION":
            return [{"license": {"name": "NOASSERTION"}}]
        return [{"expression": expr}]

    components = []
    for p in packages:
        if p["SPDXID"] == root_id:
            continue
        comp = {
            "type": "library",
            "bom-ref": p["SPDXID"],
            "name": p["name"],
            "version": p["versionInfo"],
            "licenses": cdx_licenses(p["licenseDeclared"]),
            "properties": [
                {"name": "sonicboom:license_declared",
                 "value": p["licenseDeclared"]},
                {"name": "sonicboom:note", "value": p["comment"]},
            ],
        }
        components.append(comp)
    components.sort(key=lambda c: c["bom-ref"])

    root_component = {
        "type": "application",
        "bom-ref": root_id,
        "name": "SonicBoom",
        "version": args.version,
        "licenses": cdx_licenses("GPL-3.0-or-later"),
    }
    depends_on = sorted(p["SPDXID"] for p in packages if p["SPDXID"] != root_id)
    deps = [{"ref": root_id, "dependsOn": depends_on}]
    deps += [{"ref": c["bom-ref"], "dependsOn": []} for c in components]
    deps.sort(key=lambda d: d["ref"])

    serial = uuid.uuid5(uuid.NAMESPACE_URL,
                        "urn:sonicboom:sbom:%s:%s" % (spdx_name, args.commit))
    cdx = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": "urn:uuid:%s" % serial,
        "version": 1,
        "metadata": {
            "timestamp": created,
            "tools": [{
                "vendor": "SonicBoom",
                "name": "sonicboom-sbom-generator",
                "version": "1.0.0",
            }],
            "component": root_component,
            "properties": [
                {"name": "sonicboom:variant", "value": args.variant},
                {"name": "sonicboom:commit", "value": args.commit},
                {"name": "sonicboom:arch", "value": args.arch},
            ],
        },
        "components": components,
        "dependencies": deps,
        "properties": [
            {"name": "sonicboom:libre_stack_verified",
             "value": "true" if libre else "false"},
            {"name": "sonicboom:variant", "value": args.variant},
            {"name": "sonicboom:commit", "value": args.commit},
            {"name": "sonicboom:arch", "value": args.arch},
            {"name": "sonicboom:files", "value": str(len(files))},
            {"name": "sonicboom:dt_needed", "value": ",".join(needed)},
        ],
    }

    # Human-readable summary.
    lic_counts = {}
    for p in packages:
        lic_counts[p["licenseDeclared"]] = lic_counts.get(p["licenseDeclared"], 0) + 1
    lines = [
        "SonicBoom SBOM Summary",
        "======================",
        "variant: %s" % args.variant,
        "version: %s" % args.version,
        "commit: %s" % args.commit,
        "arch: %s" % args.arch,
        "files: %d (%d bytes)" % (len(files), total_bytes),
        "DT_NEEDED libraries (%d):" % len(needed),
    ]
    for soname in needed:
        lic, _ = license_for_library(soname, args.arch)
        lines.append("  %s [%s]" % (soname, lic))
    if not needed:
        lines.append("  (none)")
    lines.append("License breakdown (packages):")
    for lic in sorted(lic_counts):
        lines.append("  %s: %d" % (lic, lic_counts[lic]))
    lines.append("libre_stack_verified: %s" % ("true" if libre else "false"))
    summary = "\n".join(lines) + "\n"

    base = "sonicboom-%s-%s" % (args.version, args.variant)
    spdx_path = out_dir / (base + ".spdx.json")
    cdx_path = out_dir / (base + ".cdx.json")
    sum_path = out_dir / "SBOM-SUMMARY.txt"

    def write_det(path, text):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    write_det(spdx_path, json.dumps(spdx, indent=2, sort_keys=True) + "\n")
    write_det(cdx_path, json.dumps(cdx, indent=2, sort_keys=True) + "\n")
    write_det(sum_path, summary)

    print("generate-sbom: wrote %s" % spdx_path)
    print("generate-sbom: wrote %s" % cdx_path)
    print("generate-sbom: wrote %s" % sum_path)
    print("generate-sbom: libre_stack_verified=%s files=%d needed=%d" %
          ("true" if libre else "false", len(files), len(needed)))


if __name__ == "__main__":
    main()
