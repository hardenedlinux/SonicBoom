#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Convert a Fun-CosyVoice3 ``hift.pt`` into a SonicBoom weight store.

The official checkpoint ships the HiFT vocoder as a PyTorch ``state_dict``.
Most convolutions are wrapped in ``torch.nn.utils.weight_norm`` and appear as
two tensors (``parametrizations.weight.original0``, the magnitude ``g``, and
``original1``, the direction ``v``). SonicBoom needs the materialised kernel,
so this tool folds them with PyTorch's own ``torch._weight_norm`` primitive —
the exact expression the parametrisation evaluates at forward time — and
renames every tensor to the logical name ``hift.def`` uses.

``hift.def`` covers the whole vocoder, including the F0 predictor, SineGen2 and
the harmonic merge. The random noise buffer SineGen2 multiplies into its
unvoiced branch is the model's only non-deterministic input; it is fed to the
definition as a tensor, so nothing in the ``.def`` path draws random numbers.
The ``rand_ini`` initial-phase buffer has no effect on the causal path (it
perturbs only sample 0, which the mel-rate downward resampling never reads).

The tool also appends the constant spectra the two transform ops consume, all
computed in float64 and rounded once to float32:

* ``sb.hann16`` — ``get_window("hann", 16, fftbins=True)``;
* ``sb.stft_basis`` [18, 16] — rows 0..8 ``w cos(2*pi*k*n/16)`` (real bins),
  rows 9..17 ``-w sin(2*pi*k*n/16)`` (imaginary bins; 0 and Nyquist are zero);
* ``sb.istft_basis`` [16, 18] — the real inverse DFT (1/16 normalisation,
  columns in the same real/imag order); the overlap-add op applies the window,
  so the basis does not carry it.

It also emits the activation alphas in both forms Snake consumes, ``alpha`` and
``1 / (alpha + 1e-9)`` (the reciprocal evaluated in float32, as the module does
at forward time), and the scalar constants of SineGen2.

This is an offline weight-preparation tool. SonicBoom itself never imports
torch; run it once with the cosyvoice venv and record the printed hashes in
``README.md``:

    /home/alexon/Project/venv-cosyvoice/bin/python \\
        models_def/cosyvoice3/convert_hift_pt.py \\
        ~/Project/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/hift.pt \\
        /tmp/hift.safetensors
"""

import hashlib
import math
import sys

import torch
from safetensors.torch import save_file

# weight-normed single convs: state prefix -> logical prefix
_SINGLE_CONVS = [
    ("f0_predictor.condnet.0", "f0.c0"),
    ("f0_predictor.condnet.2", "f0.c1"),
    ("f0_predictor.condnet.4", "f0.c2"),
    ("f0_predictor.condnet.6", "f0.c3"),
    ("f0_predictor.condnet.8", "f0.c4"),
    ("conv_pre", "pre"),
    ("ups.0", "ups.0"),
    ("ups.1", "ups.1"),
    ("ups.2", "ups.2"),
    ("conv_post", "post"),
]
_RESBLOCKS = [(f"source_resblocks.{i}", f"srb.{i}") for i in range(3)]
_RESBLOCKS += [(f"resblocks.{i}", f"rb.{i}") for i in range(9)]

_PLAIN_CONVS = [("source_downs.0", "sd.0"), ("source_downs.1", "sd.1"),
                ("source_downs.2", "sd.2")]

# SineGen2 / HnNSF scalar constants, evaluated the way the modules do.
_SCALARS = {
    "sb.sr": 24000.0,      # sampling_rate
    "sb.one": 1.0,
    "sb.two": 2.0,
    "sb.pi": math.pi,
    "sb.h480": 480.0,      # f0_upsamp scale = prod(upsample_rates) * hop
    "sb.amp": 0.1,         # sine_amp
    "sb.sigma": 0.003,     # noise_std
    "sb.three": 3.0,
    "sb.thr": 10.0,        # voiced_threshold
    "sb.neg_one": -1.0,
    "sb.slope": 0.1,       # lrelu_slope
    "sb.slope01": 0.01,    # the final leaky_relu default slope
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def materialise(state, prefix, logical, out):
    """Fold one weight-normed conv; copy its bias."""
    v = state[prefix + ".parametrizations.weight.original1"]
    g = state[prefix + ".parametrizations.weight.original0"]
    out[logical + ".w"] = torch._weight_norm(v, g, 0).contiguous()
    out[logical + ".b"] = state[prefix + ".bias"].contiguous()


def fold_resblock(state, prefix, logical, out):
    """One ResBlock: six weight-normed convs and six Snake alphas.

    ``snake`` consumes alpha and 1/(alpha + 1e-9); the reciprocal is formed in
    float32 exactly as the module's forward does.
    """
    for j in range(3):
        for c, tag in (("convs1", "c1"), ("convs2", "c2")):
            materialise(state, f"{prefix}.{c}.{j}", f"{logical}.{tag}.{j}", out)
        for a in ("activations1", "activations2"):
            alpha = state[f"{prefix}.{a}.{j}.alpha"].reshape(1, -1, 1)
            tag = "a1" if a == "activations1" else "a2"
            out[f"{logical}.{tag}.{j}"] = alpha.contiguous()
            out[f"{logical}.{tag}i.{j}"] = (1.0 / (alpha + 1e-9)).contiguous()


def hann(n):
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * k / n) for k in range(n)]


def basis_tables(n_fft):
    """Forward STFT basis [n_fft+2, n_fft] and inverse basis [n_fft, n_fft+2]."""
    w = hann(n_fft)
    half = n_fft // 2
    fwd = [[0.0] * n_fft for _ in range(n_fft + 2)]
    inv = [[0.0] * (n_fft + 2) for _ in range(n_fft)]
    for n in range(n_fft):
        for k in range(half + 1):
            ang = 2.0 * math.pi * k * n / n_fft
            c, s = math.cos(ang), math.sin(ang)
            fwd[k][n] = w[n] * c            # real bin k
            fwd[half + 1 + k][n] = -w[n] * s  # imaginary bin k
            # irfft: 1/N on DC and Nyquist, 2/N on the interior bins; the
            # imaginary part of DC and Nyquist is dropped. The synthesis
            # window is *not* folded in here — the overlap-add op applies it,
            # as torch.istft does.
            if k == 0:
                rc, sc = 1.0 / n_fft, 0.0
            elif k == half:
                rc, sc = ((-1.0) ** n) / n_fft, 0.0
            else:
                rc, sc = 2.0 * c / n_fft, -2.0 * s / n_fft
            inv[n][k] = rc
            inv[n][half + 1 + k] = sc
    return fwd, inv


def t2d(rows, dtype=torch.float32):
    return torch.tensor(rows, dtype=dtype)


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        print("usage: convert_hift_pt.py HIFT_PT OUT_SAFETENSORS",
              file=sys.stderr)
        return 2
    src, dst = sys.argv[1], sys.argv[2]

    state = torch.load(src, map_location="cpu", weights_only=True)
    tensors = {}

    for prefix, logical in _SINGLE_CONVS:
        materialise(state, prefix, logical, tensors)
    for prefix, logical in _RESBLOCKS:
        fold_resblock(state, prefix, logical, tensors)
    for prefix, logical in _PLAIN_CONVS:
        tensors[logical + ".w"] = state[prefix + ".weight"].contiguous()
        tensors[logical + ".b"] = state[prefix + ".bias"].contiguous()

    # The F0 classifier is a Linear(512 -> 1); as a 1x1 convolution it reads
    # the [B, 512, T] stack the condnet produces without a transpose.
    tensors["f0.cls.w"] = state["f0_predictor.classifier.weight"].reshape(
        1, -1, 1).contiguous()
    tensors["f0.cls.b"] = state["f0_predictor.classifier.bias"].contiguous()

    # The harmonic merge is a Linear(9 -> 1) over the last axis.
    tensors["sin.w"] = state["m_source.l_linear.weight"].contiguous()
    tensors["sin.b"] = state["m_source.l_linear.bias"].contiguous()

    tensors["sb.hann16"] = t2d(hann(16))
    fwd, inv = basis_tables(16)
    tensors["sb.stft_basis"] = t2d(fwd)
    tensors["sb.istft_basis"] = t2d(inv)
    tensors["sb.harm"] = torch.arange(1, 10, dtype=torch.float32).reshape(
        1, 9, 1).contiguous()
    for name, value in _SCALARS.items():
        tensors[name] = torch.tensor([value], dtype=torch.float32)

    for name, value in tensors.items():
        if value.dtype != torch.float32:
            raise SystemExit("%s is %s, expected float32" % (name, value.dtype))

    save_file(tensors, dst)

    print("input  %s\n  sha256 %s\n  %d tensors" %
          (src, sha256(src), len(state)))
    print("output %s\n  sha256 %s\n  %d tensors" %
          (dst, sha256(dst), len(tensors)))
    print("sb.hann16", " ".join("%.9g" % v for v in tensors["sb.hann16"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
