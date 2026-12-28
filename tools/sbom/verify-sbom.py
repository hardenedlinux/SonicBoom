#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# Verify a staged SonicBoom package against its SPDX 2.3 and CycloneDX 1.5
# SBOMs. Python standard library only. Recomputes every file hash/size and
# re-runs readelf so the SBOM cannot silently drift from the staged bytes.

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

SBOM_PREFIX = "share/sonicboom/sbom/"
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
SIZE_RE = re.compile(r"\bsize_bytes=(\d+)\b")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
CUDA_SONAME_RE = re.compile(
    r"^lib(cuda|cudart|cublas|cublasLt|cufft|cusolver|cusparse|cudnn|nvrtc|nvidia)")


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
        return None, "readelf program not found: %s" % readelf
    if proc.returncode != 0:
        return None, "readelf failed on %s: %s" % (path, proc.stderr.strip())
    needed = []
    for line in proc.stdout.splitlines():
        m = NEEDED_RE.search(line)
        if m:
            needed.append(m.group(1))
    return sorted(set(needed)), None


def find_lib(stage):
    for rel in LIB_CANDIDATES:
        p = stage / rel
        if p.is_file():
            return p
    matches = sorted(p for p in stage.rglob("libsonicboom.so") if p.is_file())
    return matches[0] if matches else None


def collect_needed(readelf, stage, lib):
    needed, err = readelf_needed(readelf, lib)
    if err:
        return None, err
    needed = set(needed)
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
            more, err = readelf_needed(readelf, p)
            if err:
                return None, err
            needed.update(n for n in more if n not in SELF_SONAMES)
    return sorted(needed), None


def is_proprietary_license(expr):
    if not expr:
        return True
    s = str(expr)
    return ("LicenseRef-" in s or "NOASSERTION" in s or "NVIDIA" in s or
            re.search(r"\bCUDA\b", s) is not None)


def main():
    ap = argparse.ArgumentParser(description="Verify staged package against SBOM")
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--sbom-dir", required=True)
    ap.add_argument("--readelf", required=True)
    ap.add_argument("--require-libre", action="store_true")
    args = ap.parse_args()

    stage = Path(args.stage_dir).resolve()
    sbom_dir = Path(args.sbom_dir).resolve()
    errors = []

    def err(msg):
        errors.append(msg)

    if not stage.is_dir():
        err("stage dir does not exist: %s" % stage)
    if not sbom_dir.is_dir():
        err("sbom dir does not exist: %s" % sbom_dir)
    if errors:
        for e in errors:
            sys.stderr.write("verify-sbom: %s\n" % e)
        return 1

    spdx_files = sorted(sbom_dir.glob("*.spdx.json"))
    cdx_files = sorted(sbom_dir.glob("*.cdx.json"))
    if len(spdx_files) != 1:
        err("expected exactly one *.spdx.json in %s, found %d" %
            (sbom_dir, len(spdx_files)))
    if len(cdx_files) != 1:
        err("expected exactly one *.cdx.json in %s, found %d" %
            (sbom_dir, len(cdx_files)))
    if errors:
        for e in errors:
            sys.stderr.write("verify-sbom: %s\n" % e)
        return 1
    spdx_path = spdx_files[0]
    cdx_path = cdx_files[0]
    try:
        spdx = json.loads(spdx_path.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.stderr.write("verify-sbom: cannot parse %s: %s\n" % (spdx_path, exc))
        return 1
    try:
        cdx = json.loads(cdx_path.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.stderr.write("verify-sbom: cannot parse %s: %s\n" % (cdx_path, exc))
        return 1

    # ---- SPDX 2.3 required structure ----
    if spdx.get("spdxVersion") != "SPDX-2.3":
        err("SPDX spdxVersion is not SPDX-2.3: %r" % spdx.get("spdxVersion"))
    if spdx.get("dataLicense") != "CC0-1.0":
        err("SPDX dataLicense is not CC0-1.0: %r" % spdx.get("dataLicense"))
    if spdx.get("SPDXID") != "SPDXRef-DOCUMENT":
        err("SPDX document SPDXID missing/not SPDXRef-DOCUMENT")
    if not isinstance(spdx.get("name"), str) or not spdx["name"]:
        err("SPDX document name missing")
    if not isinstance(spdx.get("documentNamespace"), str) or not spdx["documentNamespace"]:
        err("SPDX documentNamespace missing")
    ci = spdx.get("creationInfo")
    if not isinstance(ci, dict) or not isinstance(ci.get("created"), str) or \
            not isinstance(ci.get("creators"), list) or not ci["creators"]:
        err("SPDX creationInfo missing created/creators")
    packages = spdx.get("packages")
    if not isinstance(packages, list) or not packages:
        err("SPDX packages missing or empty")
        packages = []
    files = spdx.get("files")
    if not isinstance(files, list) or not files:
        err("SPDX files missing or empty")
        files = []
    if not isinstance(spdx.get("relationships"), list):
        err("SPDX relationships missing")

    pkg_ids = set()
    pkg_names = set()
    pkg_licenses = {}
    for p in packages:
        if not isinstance(p, dict):
            err("SPDX package entry is not an object")
            continue
        sid = p.get("SPDXID")
        name = p.get("name")
        lic = p.get("licenseDeclared")
        if not sid or not isinstance(sid, str):
            err("SPDX package missing SPDXID")
        else:
            if sid in pkg_ids:
                err("duplicate SPDX package id: %s" % sid)
            pkg_ids.add(sid)
        if not name or not isinstance(name, str):
            err("SPDX package missing name")
        else:
            pkg_names.add(name)
        if "licenseConcluded" not in p:
            err("SPDX package %s missing licenseConcluded" % sid)
        if not isinstance(lic, str) or not lic:
            err("SPDX package %s missing licenseDeclared" % sid)
        pkg_licenses[str(sid)] = lic if isinstance(lic, str) else ""
        if "downloadLocation" not in p:
            err("SPDX package %s missing downloadLocation" % sid)

    # ---- SPDX file hashes and sizes ----
    checked_files = 0
    for f in files:
        if not isinstance(f, dict):
            err("SPDX file entry is not an object")
            continue
        fname = f.get("fileName")
        if not isinstance(fname, str) or not fname:
            err("SPDX file entry missing fileName")
            continue
        rel = fname[2:] if fname.startswith("./") else fname
        if rel == SBOM_PREFIX.rstrip("/") or rel.startswith(SBOM_PREFIX):
            continue
        path = stage / rel
        if not path.is_file() or path.is_symlink():
            err("SPDX listed file missing in stage: %s" % rel)
            continue
        checksums = f.get("checksums")
        expected_sha = None
        if isinstance(checksums, list):
            for c in checksums:
                if isinstance(c, dict) and c.get("algorithm") == "SHA256":
                    expected_sha = c.get("checksumValue")
        if not isinstance(expected_sha, str) or not HEX64_RE.match(expected_sha):
            err("SPDX file %s missing valid SHA256 checksum" % rel)
            continue
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            err("SHA-256 mismatch for %s: sbom=%s actual=%s" %
                (rel, expected_sha, actual_sha))
            continue
        comment = f.get("comment", "")
        m = SIZE_RE.search(comment) if isinstance(comment, str) else None
        if not m:
            err("SPDX file %s missing size_bytes in comment" % rel)
            continue
        expected_size = int(m.group(1))
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            err("size mismatch for %s: sbom=%d actual=%d" %
                (rel, expected_size, actual_size))
            continue
        checked_files += 1

    # ---- CycloneDX 1.5 required structure ----
    if cdx.get("bomFormat") != "CycloneDX":
        err("CycloneDX bomFormat is not CycloneDX: %r" % cdx.get("bomFormat"))
    if cdx.get("specVersion") != "1.5":
        err("CycloneDX specVersion is not 1.5: %r" % cdx.get("specVersion"))
    if not isinstance(cdx.get("metadata"), dict):
        err("CycloneDX metadata missing")
    if not isinstance(cdx.get("components"), list):
        err("CycloneDX components missing")
    if not isinstance(cdx.get("dependencies"), list):
        err("CycloneDX dependencies missing")
    props = cdx.get("properties")
    libre_prop = None
    if isinstance(props, list):
        for prop in props:
            if isinstance(prop, dict) and prop.get("name") == "sonicboom:libre_stack_verified":
                libre_prop = prop.get("value")
    if libre_prop not in ("true", "false"):
        err("CycloneDX property sonicboom:libre_stack_verified missing/invalid")

    # ---- DT_NEEDED cross-check ----
    lib = find_lib(stage)
    needed = []
    if lib is None:
        err("libsonicboom.so not found in stage: %s" % stage)
    else:
        needed, rerr = collect_needed(args.readelf, stage, lib)
        if rerr:
            err(rerr)
            needed = []
        else:
            for soname in needed:
                if soname not in pkg_names:
                    err("undeclared DT_NEEDED dependency: %s" % soname)

    cdx_component_names = set()
    if isinstance(cdx.get("components"), list):
        for c in cdx["components"]:
            if isinstance(c, dict) and isinstance(c.get("name"), str):
                cdx_component_names.add(c["name"])
    for soname in needed:
        if soname not in pkg_names and soname in cdx_component_names:
            # Still an error: SPDX packages are the authoritative declaration.
            pass

    # ---- --require-libre checks ----
    if args.require_libre:
        if libre_prop != "true":
            err("libre stack violation: sonicboom:libre_stack_verified=%s" %
                (libre_prop if libre_prop is not None else "<missing>"))
        for sid, lic in sorted(pkg_licenses.items()):
            if is_proprietary_license(lic):
                err("libre stack violation: proprietary license %s on package %s" %
                    (lic, sid))
        for c in (cdx.get("components") or []):
            if not isinstance(c, dict):
                continue
            for l in (c.get("licenses") or []):
                if not isinstance(l, dict):
                    continue
                expr = l.get("expression")
                if expr is None and isinstance(l.get("license"), dict):
                    expr = l["license"].get("name") or l["license"].get("id")
                if expr is not None and is_proprietary_license(expr):
                    err("libre stack violation: component %s has license %s" %
                        (c.get("name", "<unknown>"), expr))
        for soname in needed:
            if CUDA_SONAME_RE.match(soname) or "cuda" in soname.lower():
                err("libre stack violation: CUDA DT_NEEDED library present: %s" % soname)
        for p in packages:
            name = p.get("name") if isinstance(p, dict) else None
            if isinstance(name, str) and CUDA_SONAME_RE.match(name):
                err("libre stack violation: CUDA package present: %s" % name)

    if errors:
        for e in errors:
            sys.stderr.write("verify-sbom: FAIL: %s\n" % e)
        sys.stderr.write("verify-sbom: FAILED (%d error(s))\n" % len(errors))
        return 1

    print("verify-sbom: PASS variant=%s files_checked=%d dt_needed=%d "
          "libre_stack_verified=%s require_libre=%s" %
          (spdx.get("name", "?"), checked_files, len(needed), libre_prop,
           "true" if args.require_libre else "false"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
