#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Convert the ACE-Music-V1-Flash EAR_VAE2 decoder bundle into a SonicBoom store.

The distributed ``decoder/weights.safetensors`` stores the folded convolution
weights in a portable axis order that the reference PyTorch loader permutes
back at load time:

* Conv2d kernels are stored OHWI ``[O, kH, kW, I]``; SonicBoom's ``conv2d``
  takes ``[O, I, kH, kW]`` (``permute(0, 3, 1, 2)``).
* ConvTranspose2d kernels are stored ``[O, kH, kW, I]``; SonicBoom's
  ``conv_transpose2d`` takes ``[I, O, kH, kW]`` (``permute(3, 0, 1, 2)``).
* 1x1 weights are stored 2-D ``[O, I]``; the bottleneck's Conv1d kernels
  become ``[O, I, 1]`` and the DecoderBlock projection kernels become
  ``[O, I, 1, 1]``.
* SnakeBeta ``alpha`` and ``inverse_beta`` are already folded (the reference
  uses them directly, without exp); they are reshaped to broadcast over the
  channel or frequency axis the module feeds.

The tool keeps the state-dict tensor names; ``weights.map`` translates them to
the logical names ``decoder.def`` uses.  It also appends the constants the
definition's inverse STFT consumes, all computed in float64 and rounded once to
float32 (the Hann window is the exact float32 ``torch.hann_window(4096)`` the
reference passes to ``torch.istft``):

* ``sb.hann4096`` [4096] — periodic Hann synthesis window;
* ``sb.istft_cos`` [2048, 4096] — real inverse-DFT basis (1/4096 on bin 0,
  2/4096 on bins 1..2047; the Nyquist bin is zero because the head omits it);
* ``sb.istft_sin`` [2048, 4096] — imaginary inverse-DFT basis (bin 0 is zero);
* ``sb.tail_corr`` [2048] — overlap-add envelope correction for the last
  2048 samples when the definition appends one zero frame so ``overlap_add``
  reaches the full ``1920 * T`` sample length.  The correction is
  ``1 + w[j]^2 / sum_{k>=1} w[j + 480*k]^2``;
* ``sb.zero`` [1] — zero scalar used to materialise the padded frame.

This is an offline weight-preparation tool.  SonicBoom itself never imports
torch; run it once with the model venv:

    /home/alexon/Project/SonicBoom-models/.venv/bin/python \\
        models_def/ace-music-v1-flash/convert_decoder.py \\
        /home/alexon/Project/SonicBoom-models/ACE-Music-V1-Flash/decoder/weights.safetensors \\
        /tmp/r67/decoder.safetensors
"""

import hashlib
import math
import sys

import torch
from safetensors.torch import load_file, save_file

_N_FFT = 4096
_HOP = 480
_HALF = _N_FFT // 2

# decoder_stream stage geometry: (freq_bins, in_ch, out_ch)
_STAGES = [
    (8, 1024, 1024),
    (16, 1024, 512),
    (32, 512, 512),
    (64, 512, 512),
    (128, 512, 256),
    (512, 256, 256),
    (1024, 256, 128),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def conv2d_weight(t):
    # OHWI -> OIHW
    return t.permute(0, 3, 1, 2).contiguous()


def conv_transpose2d_weight(t):
    # [O, kH, kW, I] -> [I, O, kH, kW]
    return t.permute(3, 0, 1, 2).contiguous()


def transform(state):
    out = {}
    expected = set()

    def take(name):
        if name not in state:
            raise SystemExit("missing tensor %s" % name)
        expected.add(name)
        t = state[name]
        if t.dtype != torch.float32:
            raise SystemExit("%s is %s, expected float32" % (name, t.dtype))
        return t

    # Bottleneck1D (Conv1d 1x1) and its SnakeBeta1d activations.
    for key in ("bottleneck_block.act.alpha", "bottleneck_block.act.inverse_beta"):
        out[key] = take(key).reshape(1, 128, 1).contiguous()
    for key in ("bottleneck_block.act2.alpha", "bottleneck_block.act2.inverse_beta"):
        out[key] = take(key).reshape(1, 8192, 1).contiguous()
    for name in ("conv1", "conv2", "shortcut"):
        w = take("bottleneck_block.%s.weight" % name)
        if w.ndim != 2:
            raise SystemExit("bottleneck_block.%s.weight rank %d" % (name, w.ndim))
        out["bottleneck_block.%s.weight" % name] = w.reshape(*w.shape, 1).contiguous()
        b = take("bottleneck_block.%s.bias" % name)
        out["bottleneck_block.%s.bias" % name] = b.contiguous()

    def take_block(prefix, bins, cin, cout, transposed=True):
        for key in (prefix + ".act.alpha", prefix + ".act.inverse_beta"):
            out[key] = take(key).reshape(1, 1, 1, bins).contiguous()
        w = take(prefix + ".conv1.weight")
        if w.ndim != 4:
            raise SystemExit("%s.conv1.weight rank %d" % (prefix, w.ndim))
        out[prefix + ".conv1.weight"] = conv2d_weight(w)
        if tuple(out[prefix + ".conv1.weight"].shape[:2]) != (cout, cin):
            raise SystemExit("%s.conv1.weight shape %s" % (prefix, tuple(w.shape)))
        out[prefix + ".conv1.bias"] = take(prefix + ".conv1.bias").contiguous()
        if transposed:
            w = take(prefix + ".transposed_conv.weight")
            if w.ndim != 4:
                raise SystemExit("%s.transposed_conv.weight rank %d" % (prefix, w.ndim))
            out[prefix + ".transposed_conv.weight"] = conv_transpose2d_weight(w)
            if tuple(out[prefix + ".transposed_conv.weight"].shape[:2]) != (cout, cout):
                raise SystemExit(
                    "%s.transposed_conv.weight shape %s" % (prefix, tuple(w.shape))
                )
            out[prefix + ".transposed_conv.bias"] = take(
                prefix + ".transposed_conv.bias"
            ).contiguous()
        w = take(prefix + ".projection.weight")
        if w.ndim != 2:
            raise SystemExit("%s.projection.weight rank %d" % (prefix, w.ndim))
        if tuple(w.shape) != (cout, cin):
            raise SystemExit("%s.projection.weight shape %s" % (prefix, tuple(w.shape)))
        out[prefix + ".projection.weight"] = w.reshape(cout, cin, 1, 1).contiguous()
        out[prefix + ".projection.bias"] = take(prefix + ".projection.bias").contiguous()

    take_block("pre_split_block", 8, 1024, 2048, transposed=True)
    for i, (bins, cin, cout) in enumerate(_STAGES):
        take_block("decoder_stream.%d" % i, bins, cin, cout, transposed=True)

    w = take("output_conv.weight")
    if tuple(w.shape) != (2, 7, 7, 128):
        raise SystemExit("output_conv.weight shape %s" % (tuple(w.shape),))
    out["output_conv.weight"] = conv2d_weight(w)
    out["output_conv.bias"] = take("output_conv.bias").contiguous()

    extra = set(state) - expected
    if extra:
        raise SystemExit("unexpected tensors: %s" % sorted(extra))
    return out


def constants():
    # The reference torch.istft receives torch.hann_window(4096) (float32).
    window = torch.hann_window(_N_FFT, periodic=True, dtype=torch.float32)
    w64 = window.double()

    # irfft synthesis basis: the head omits the Nyquist bin, so X[2048] = 0.
    k = torch.arange(_HALF, dtype=torch.float64)[:, None]
    m = torch.arange(_N_FFT, dtype=torch.float64)[None, :]
    ang = (2.0 * math.pi / _N_FFT) * k * m
    scale = 2.0 / _N_FFT
    cos_b = torch.cos(ang) * scale
    sin_b = -torch.sin(ang) * scale
    cos_b[0, :] = 1.0 / _N_FFT
    sin_b[0, :] = 0.0
    cos32 = cos_b.to(torch.float32).contiguous()
    sin32 = sin_b.to(torch.float32).contiguous()
    del ang, cos_b, sin_b

    # Envelope correction for the last 2048 samples after one zero frame.
    j = torch.arange(_HALF, dtype=torch.int64)
    env = torch.zeros(_HALF, dtype=torch.float64)
    for kk in range(1, 9):
        idx = j + _HOP * kk
        valid = idx < _N_FFT
        if bool(valid.any()):
            env[valid] += w64[idx[valid]] ** 2
    if not bool((env > 0.0).all()):
        raise SystemExit("overlap-add envelope is zero in the correction region")
    corr = (1.0 + (w64[:_HALF] ** 2) / env).to(torch.float32).contiguous()

    return {
        "sb.hann4096": window.contiguous(),
        "sb.istft_cos": cos32,
        "sb.istft_sin": sin32,
        "sb.tail_corr": corr,
        "sb.zero": torch.zeros(1, dtype=torch.float32),
    }


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        print("usage: convert_decoder.py DECODER_SAFETENSORS OUT_SAFETENSORS",
              file=sys.stderr)
        return 2
    src, dst = sys.argv[1], sys.argv[2]

    state = load_file(src)
    tensors = transform(state)
    del state
    n_state = len(tensors)
    tensors.update(constants())

    for name, value in tensors.items():
        if value.dtype != torch.float32:
            raise SystemExit("%s is %s, expected float32" % (name, value.dtype))
    save_file(tensors, dst)

    print("input  %s\n  sha256 %s\n  %d tensors" % (src, sha256(src), n_state))
    print("output %s\n  sha256 %s\n  %d tensors" % (dst, sha256(dst), len(tensors)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
