#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""A minimal, stdlib-only Python proof of concept for SonicBoom's C ABI.

This is not a supported binding.  It exists to show that the `.def` model
format and the C ABI are language-neutral: the same `.def` file, the same
weight store and the same `libsonicboom.so` drive a forward pass from Python
with nothing but ctypes, exactly as the Guile binding does.

    sonicboom_poc.py --def MODEL.def --weights STORE.safetensors \
        --input IN.f32 --output OUT.f32 [--backend cpu|device|auto]

The `.def` is first validated by tools/def_parser.py (the independent
reference reader), then expanded by the C ABI into an S-Expr document,
compiled (interpreter on the CPU, inference graph on a device), bound from the
weight store, run with boom_run_multi, and the outputs written as raw bytes.

No build step, no setup.py, no third-party packages.
"""

import argparse
import ctypes
import importlib.util
import json
import os
import sys

BOOM_OK = 0
BOOM_ERR_WEIGHT = 2


class BoomError(RuntimeError):
    def __init__(self, status, message):
        super().__init__("status %d: %s" % (status, message))
        self.status = status


class TensorDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("dtype", ctypes.c_int),
        ("rank", ctypes.c_int64),
        ("dims", ctypes.POINTER(ctypes.c_int64)),
        ("num_bytes", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("quant", ctypes.c_int),
        ("quant_block", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
    ]


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))


def load_def_parser():
    """The stdlib-only reference reader shipped in tools/."""
    path = os.path.join(repo_root(), "tools", "def_parser.py")
    spec = importlib.util.spec_from_file_location("sonicboom_def_parser", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_library(explicit=None):
    if explicit:
        return explicit
    if os.environ.get("SONICBOOM_LIB"):
        return os.environ["SONICBOOM_LIB"]
    root = repo_root()
    for candidate in (os.path.join(root, "build", "core", "libsonicboom.so"),
                      os.path.join(root, "build", "libsonicboom.so")):
        if os.path.exists(candidate):
            return candidate
    return "libsonicboom.so"


class SonicBoom:
    """The handful of C ABI calls a forward pass needs, in ctypes."""

    def __init__(self, library=None):
        self.lib = ctypes.CDLL(find_library(library))
        lib = self.lib

        def decl(name, restype, argtypes):
            fn = getattr(lib, name)
            fn.restype = restype
            fn.argtypes = argtypes
            return fn

        vp, sz, cint = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        cp, u64p = ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64)
        self.def_expand = decl(
            "boom_model_def_expand", cint,
            [cp, sz, cp, sz, cp, ctypes.POINTER(vp), ctypes.POINTER(vp)])
        self.doc_free = decl("boom_document_free", None, [vp])
        self.compile = decl(
            "boom_compile", cint, [vp, cp, ctypes.POINTER(vp), ctypes.POINTER(vp)])
        self.compile_device = decl(
            "boom_compile_device_ex", cint,
            [vp, cint, ctypes.POINTER(vp), ctypes.POINTER(vp)])
        self.exe_free = decl("boom_executable_free", None, [vp])
        self.weights_open = decl(
            "boom_weights_open", cint,
            [cp, cint, cint, ctypes.POINTER(vp), ctypes.POINTER(vp)])
        self.weights_free = decl("boom_weights_free", None, [vp])
        self.weights_data_f32 = decl(
            "boom_weights_data_f32", cint,
            [vp, cp, ctypes.POINTER(vp), u64p, ctypes.POINTER(vp)])
        self.bind_weights = decl(
            "boom_executable_bind_weights", cint,
            [vp, vp, ctypes.POINTER(vp)])
        self.parameter_count = decl(
            "boom_executable_parameter_count", cint,
            [vp, ctypes.POINTER(sz), ctypes.POINTER(vp)])
        self.parameter_name_at = decl(
            "boom_executable_parameter_name_at", cint,
            [vp, sz, ctypes.POINTER(cp), ctypes.POINTER(vp)])
        self.parameter_desc = decl(
            "boom_executable_parameter_desc", cint,
            [vp, sz, ctypes.POINTER(TensorDesc), ctypes.POINTER(vp)])
        self.bind_parameter = decl(
            "boom_bind_parameter", cint, [vp, cp, vp, sz, ctypes.POINTER(vp)])
        self.bindings_complete = decl(
            "boom_bindings_complete", cint,
            [vp, ctypes.POINTER(cint), ctypes.POINTER(vp)])
        self.input_count = decl(
            "boom_input_count", cint, [vp, ctypes.POINTER(sz)])
        self.output_count = decl(
            "boom_output_count", cint, [vp, ctypes.POINTER(sz)])
        self.input_info_at = decl(
            "boom_input_info_at", cint,
            [vp, sz, ctypes.POINTER(cint), ctypes.POINTER(ctypes.c_int64),
             ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)), u64p])
        self.output_info_at = decl(
            "boom_output_info_at", cint,
            [vp, sz, ctypes.POINTER(cint), ctypes.POINTER(ctypes.c_int64),
             ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)), u64p])
        self.run_multi = decl(
            "boom_run_multi", cint,
            [vp, ctypes.POINTER(vp), ctypes.POINTER(sz), sz,
             ctypes.POINTER(vp), ctypes.POINTER(sz), sz,
             ctypes.POINTER(sz), ctypes.POINTER(vp)])
        self.error_message = decl("boom_error_message", cp, [vp])
        self.error_free = decl("boom_error_free", None, [vp])
        self.build_info = decl("boom_build_info", cp, [])

    def check(self, status, err):
        if status == BOOM_OK:
            return
        message = ""
        if err.value:
            message = (self.error_message(err) or b"").decode("utf-8", "replace")
            self.error_free(err)
        raise BoomError(status, message)

    def cuda_available(self):
        info = json.loads(self.build_info().decode("utf-8"))
        return bool(info.get("cuda", {}).get("enabled"))

    def tensor_bytes(self, exe, index, which):
        dtype = ctypes.c_int()
        rank = ctypes.c_int64()
        dims = ctypes.POINTER(ctypes.c_int64)()
        num_bytes = ctypes.c_uint64()
        fn = self.input_info_at if which == "in" else self.output_info_at
        self.check(fn(exe, index, ctypes.byref(dtype), ctypes.byref(rank),
                      ctypes.byref(dims), ctypes.byref(num_bytes)), None)
        return num_bytes.value

    def bind_cpu_parameters(self, exe, weights):
        count = ctypes.c_size_t()
        err = ctypes.c_void_p()
        self.check(self.parameter_count(exe, ctypes.byref(count),
                                        ctypes.byref(err)), err)
        for index in range(count.value):
            name = ctypes.c_char_p()
            err = ctypes.c_void_p()
            self.check(self.parameter_name_at(exe, index, ctypes.byref(name),
                                              ctypes.byref(err)), err)
            desc = TensorDesc()
            desc.struct_size = ctypes.sizeof(TensorDesc)
            err = ctypes.c_void_p()
            self.check(self.parameter_desc(exe, index, ctypes.byref(desc),
                                           ctypes.byref(err)), err)
            data = ctypes.c_void_p()
            size = ctypes.c_uint64()
            err = ctypes.c_void_p()
            status = self.weights_data_f32(weights, name, ctypes.byref(data),
                                           ctypes.byref(size),
                                           ctypes.byref(err))
            if status == BOOM_ERR_WEIGHT:
                self.error_free(err)
                continue  # an inline constant, already carried by the graph
            self.check(status, err)
            if size.value != desc.num_bytes:
                raise BoomError(
                    BOOM_ERR_WEIGHT,
                    "weight %r holds %d bytes but the graph expects %d" %
                    (name.value.decode(), size.value, desc.num_bytes))
            err = ctypes.c_void_p()
            self.check(self.bind_parameter(exe, name, data, size.value,
                                           ctypes.byref(err)), err)
        complete = ctypes.c_int()
        err = ctypes.c_void_p()
        self.check(self.bindings_complete(exe, ctypes.byref(complete),
                                          ctypes.byref(err)), err)
        if not complete.value:
            raise BoomError(BOOM_ERR_WEIGHT,
                            "not every bound weight was supplied by the store")


def validate_def(text):
    parser = load_def_parser()
    root = parser.read(parser.Lexer(text).tokens())
    parser.validate(root)


def run(def_path, weights_path, weights_map, overrides, backend, inputs):
    with open(def_path, encoding="utf-8") as handle:
        def_text = handle.read()
    validate_def(def_text)

    api = SonicBoom()
    backend = backend
    if backend == "auto":
        backend = "device" if api.cuda_available() else "cpu"
    if backend == "device" and not api.cuda_available():
        raise BoomError(7, "this libsonicboom.so has no CUDA device")

    doc = ctypes.c_void_p()
    err = ctypes.c_void_p()
    map_bytes = None
    if weights_map:
        with open(weights_map, "rb") as handle:
            map_bytes = handle.read()
    api.check(api.def_expand(def_text.encode("utf-8"), len(def_text.encode("utf-8")),
                             map_bytes, len(map_bytes) if map_bytes else 0,
                             overrides.encode("utf-8") if overrides else None,
                             ctypes.byref(doc), ctypes.byref(err)), err)

    exe = ctypes.c_void_p()
    weights = ctypes.c_void_p()
    try:
        err = ctypes.c_void_p()
        if backend == "device":
            api.check(api.compile_device(doc, 1, ctypes.byref(exe),
                                         ctypes.byref(err)), err)
        else:
            api.check(api.compile(doc, b"", ctypes.byref(exe),
                                  ctypes.byref(err)), err)

        err = ctypes.c_void_p()
        api.check(api.weights_open(os.fsencode(weights_path), 0, 1,
                                   ctypes.byref(weights), ctypes.byref(err)), err)
        if backend == "device":
            err = ctypes.c_void_p()
            api.check(api.bind_weights(exe, weights, ctypes.byref(err)), err)
        else:
            api.bind_cpu_parameters(exe, weights)

        n_in = ctypes.c_size_t()
        n_out = ctypes.c_size_t()
        api.check(api.input_count(exe, ctypes.byref(n_in)), None)
        api.check(api.output_count(exe, ctypes.byref(n_out)), None)
        if len(inputs) != n_in.value:
            raise BoomError(4, "the graph takes %d inputs, %d were given" %
                            (n_in.value, len(inputs)))

        in_lens = [api.tensor_bytes(exe, i, "in") for i in range(n_in.value)]
        for index, (data, want) in enumerate(zip(inputs, in_lens)):
            if len(data) != want:
                raise BoomError(4, "input %d is %d bytes, the graph expects %d" %
                                (index, len(data), want))
        out_lens = [api.tensor_bytes(exe, i, "out") for i in range(n_out.value)]

        keep_in = [ctypes.create_string_buffer(data) for data in inputs]
        in_ptrs = (ctypes.c_void_p * len(keep_in))(*[
            ctypes.addressof(buf) for buf in keep_in])
        in_sizes = (ctypes.c_size_t * len(in_lens))(*in_lens)
        keep_out = [ctypes.create_string_buffer(n) for n in out_lens]
        out_ptrs = (ctypes.c_void_p * len(keep_out))(*[
            ctypes.addressof(buf) for buf in keep_out])
        out_caps = (ctypes.c_size_t * len(out_lens))(*out_lens)
        written = (ctypes.c_size_t * len(out_lens))()

        err = ctypes.c_void_p()
        api.check(api.run_multi(exe, in_ptrs, in_sizes, len(in_lens),
                                out_ptrs, out_caps, len(out_lens),
                                written, ctypes.byref(err)), err)
        return [buf.raw[:written[i] if written[i] else out_lens[i]]
                for i, buf in enumerate(keep_out)]
    finally:
        api.weights_free(weights)
        api.exe_free(exe)
        api.doc_free(doc)


def main(argv):
    parser = argparse.ArgumentParser(
        description="Run a .def model through libsonicboom.so via ctypes.")
    parser.add_argument("--def", dest="def_path", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--map", dest="weights_map")
    parser.add_argument("--params", help="e.g. '((T 448))' bucket overrides")
    parser.add_argument("--backend", choices=("auto", "cpu", "device"),
                        default="auto")
    parser.add_argument("--input", action="append", default=[],
                        help="one raw input file per graph input, in order")
    parser.add_argument("--output", required=True,
                        help="raw output file (outputs 1.. are suffixed .1...)")
    parser.add_argument("--lib", help="path to libsonicboom.so")
    args = parser.parse_args(argv)
    if args.lib:
        os.environ["SONICBOOM_LIB"] = args.lib

    inputs = []
    for path in args.input:
        with open(path, "rb") as handle:
            inputs.append(handle.read())
    outputs = run(args.def_path, args.weights, args.weights_map, args.params,
                  args.backend, inputs)
    for index, data in enumerate(outputs):
        path = args.output if index == 0 else "%s.%d" % (args.output, index)
        with open(path, "wb") as handle:
            handle.write(data)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
