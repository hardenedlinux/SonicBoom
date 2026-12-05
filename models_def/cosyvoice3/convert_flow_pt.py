#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Convert a Fun-CosyVoice3 ``flow.pt`` into a SonicBoom weight store.

The official checkpoint ships the Flow module as a PyTorch ``state_dict``.
SonicBoom reads weight bytes from a safetensors store keyed by the same
state-dict names, so this tool copies the 330 float32 tensors unchanged and
appends the six constants the definition needs but the state dict does not
carry:

==============================  ========  =================================
name                            shape     value
==============================  ========  =================================
``sb.time.emb``                 (128,)    SinusPositionEmbedding table
``sb.t1000``                    (1,)      1000.0, its ``scale``
``sb.attn.scale``               (1,)      1 / sqrt(64)
``sb.one``                      (1,)      1.0
``sb.neg_one``                  (1,)      -1.0
``sb.neg_slope``                (1,)      -0.01, the PreLookaheadLayer's
                                          leaky-ReLU slope, negated
==============================  ========  =================================

``sb.time.emb`` reproduces ``SinusPositionEmbedding`` bit for bit: the same
``exp(arange(128) * -log(10000) / 127)`` expression, evaluated in float32 by
the same PyTorch version that produced the reference outputs.

This is an offline weight-preparation tool. SonicBoom itself never imports
torch; run it once with the cosyvoice venv and record the printed hashes in
``README.md``:

    /home/alexon/Project/venv-cosyvoice/bin/python \\
        models_def/cosyvoice3/convert_flow_pt.py \\
        ~/Project/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/flow.pt \\
        /tmp/flow.safetensors
"""

import hashlib
import math
import sys

import torch
from safetensors.torch import save_file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        print("usage: convert_flow_pt.py FLOW_PT OUT_SAFETENSORS",
              file=sys.stderr)
        return 2
    src, dst = sys.argv[1], sys.argv[2]

    state = torch.load(src, map_location="cpu", weights_only=True)
    tensors = {}
    for name, value in state.items():
        if value.dtype != torch.float32:
            raise SystemExit("%s is %s, expected float32" % (name, value.dtype))
        tensors[name] = value.contiguous()

    # SinusPositionEmbedding(256): half_dim = 128; same expression as the
    # reference module, so the values match it rather than merely approximate.
    half = 128
    emb = math.log(10000.0) / (half - 1)
    tensors["sb.time.emb"] = torch.exp(
        torch.arange(half, dtype=torch.float32) * -emb)
    tensors["sb.t1000"] = torch.tensor([1000.0])
    tensors["sb.attn.scale"] = torch.tensor([1.0 / math.sqrt(64.0)])
    tensors["sb.one"] = torch.tensor([1.0])
    tensors["sb.neg_one"] = torch.tensor([-1.0])
    tensors["sb.neg_slope"] = torch.tensor([-0.01])

    save_file(tensors, dst)

    print("input  %s\n  sha256 %s\n  %d tensors" %
          (src, sha256(src), len(state)))
    print("output %s\n  sha256 %s\n  %d tensors" %
          (dst, sha256(dst), len(tensors)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
