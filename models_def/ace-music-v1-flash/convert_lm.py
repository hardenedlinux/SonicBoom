#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Convert the ACE-Music-V1-Flash LM (Qwen3.5-2B looped) into a SonicBoom store.

The distributed ``lm/model.safetensors`` holds 24 layers in bfloat16 with
Qwen3.5 hybrid attention: full attention at layers 3, 7, 11, 15, 19, 23 and
gated-delta-net (GDN) linear attention on the others.  ``lm/loop/weights.safetensors``
holds the looped-transformer projection (``projection.weight``), ``log_a`` and
``dt_bias`` for the round-67 loop injection (layout 0..7, (8..15)xR, 16..23;
default depth R=2).

The tool keeps the state-dict tensor names; ``weights.map`` translates the
loop rows to the logical names ``lm.def`` uses.  Transformations:

* Zero-centred RMSNorm weights (``input_layernorm``, ``post_attention_layernorm``,
  ``self_attn.q_norm``, ``self_attn.k_norm``, ``model.language_model.norm``) are
  folded to ``w.float() + 1.0`` in float32.  ``linear_attn.norm`` is a plain
  RMSNormGated weight and stays raw.
* Matrices and the embedding table stay bfloat16; norms, convolution kernels,
  ``A_log`` and ``dt_bias`` are stored in float32.
* Loop constants derived from ``lm/loop/weights.safetensors``:
  ``loop.projection.weight`` (bfloat16 [2048, 2048]),
  ``loop.scale`` = softplus(dt_bias) rounded to bfloat16 then widened to
  float32, ``loop.decay`` = exp(-softplus(dt_bias) * exp(log_a)) rounded to
  bfloat16 then widened to float32, and ``loop.initial_state`` =
  randn(24576, 2048, torch CPU generator seed 42) / sqrt(2048) in bfloat16
  (matching the PyTorch reference backends; DEFAULT_CONTEXT = 24576).
* Constant tensors consumed by ``lm.def``: ``sb.lm.sp0..sp7`` (softplus
  minimax-series coefficients 1/(2k+1)), ``sb.lm.onescol`` [2048, 1],
  ``sb.lm.two``, ``sb.lm.neg_one``, ``sb.lm.gscale`` (1/sqrt(128)),
  ``sb.lm.attn_scale`` (1/sqrt(256) = 0.0625), ``sb.lm.ortho_eps`` (1e-6).

This is an offline weight-preparation tool.  SonicBoom itself never imports
torch; run it once with the model venv:

    /home/alexon/Project/SonicBoom-models/.venv/bin/python \\
        models_def/ace-music-v1-flash/convert_lm.py \\
        /home/alexon/Project/SonicBoom-models/ACE-Music-V1-Flash/lm \\
        /tmp/r67/lm.safetensors
"""

import hashlib
import math
import os
import sys

import torch
from safetensors.torch import load_file, save_file

_HIDDEN = 2048
_CONTEXT = 24576
_GENERATOR_SEED = 42
_FOLD_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)
_F32_SUFFIXES = (
    "linear_attn.conv1d.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
)
_N_LAYERS = 24
_FULL_LAYERS = (3, 7, 11, 15, 19, 23)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def transform(state):
    out = {}
    for name, tensor in state.items():
        short = name.replace("model.language_model.layers.", "layers.")
        if any(short.endswith(s) for s in _FOLD_SUFFIXES) or name == \
                "model.language_model.norm.weight":
            out[name] = (tensor.float() + 1.0).contiguous()
        elif any(short.endswith(s) for s in _F32_SUFFIXES):
            out[name] = tensor.float().contiguous()
        else:
            out[name] = tensor.contiguous()

    layer_ids = set()
    for name in state:
        if ".layers." in name:
            layer_ids.add(int(name.split(".layers.")[1].split(".")[0]))
    if layer_ids != set(range(_N_LAYERS)):
        raise SystemExit("unexpected layer set %s" % sorted(layer_ids))

    for i in range(_N_LAYERS):
        pfx = "model.language_model.layers.%d." % i
        probe = pfx + ("self_attn.q_proj.weight" if i in _FULL_LAYERS
                       else "linear_attn.in_proj_qkv.weight")
        if probe not in state:
            raise SystemExit("missing %s" % probe)
        for suffix in ("mlp.gate_proj.weight", "mlp.up_proj.weight",
                       "mlp.down_proj.weight"):
            if pfx + suffix not in state:
                raise SystemExit("missing %s%s" % (pfx, suffix))

    if "model.language_model.embed_tokens.weight" not in state:
        raise SystemExit("missing embedding table")

    for name, value in out.items():
        if value.dtype not in (torch.float32, torch.bfloat16):
            raise SystemExit("%s is %s" % (name, value.dtype))
    expected = set(state)
    got = set(out)
    if got != expected:
        raise SystemExit("transform mismatch %s" % sorted(got ^ expected))
    return out


def loop_constants(loop_state):
    projection = loop_state["projection.weight"]
    if tuple(projection.shape) != (_HIDDEN, _HIDDEN):
        raise SystemExit("projection.weight shape %s" % (tuple(projection.shape),))
    log_a = loop_state["log_a"].float()
    dt_bias = loop_state["dt_bias"].float()
    if tuple(log_a.shape) != (_HIDDEN,) or tuple(dt_bias.shape) != (_HIDDEN,):
        raise SystemExit("loop log_a/dt_bias shape mismatch")

    step = torch.nn.functional.softplus(dt_bias)
    scale = step.to(torch.bfloat16).float().contiguous()
    decay = torch.exp(-step * torch.exp(log_a)).to(torch.bfloat16).float().contiguous()

    gen = torch.Generator(device="cpu").manual_seed(_GENERATOR_SEED)
    init = (torch.randn(_CONTEXT, _HIDDEN, generator=gen) /
            math.sqrt(_HIDDEN)).to(torch.bfloat16).contiguous()

    return {
        "loop.projection.weight": projection,
        "loop.scale": scale,
        "loop.decay": decay,
        "loop.initial_state": init,
    }


def constants():
    sp = {("sb.lm.sp%d" % k): torch.tensor([1.0 / (2 * k + 1)], dtype=torch.float32)
          for k in range(8)}
    out = {
        "sb.lm.onescol": torch.ones(_HIDDEN, 1, dtype=torch.float32),
        "sb.lm.two": torch.tensor([2.0], dtype=torch.float32),
        "sb.lm.neg_one": torch.tensor([-1.0], dtype=torch.float32),
        "sb.lm.gscale": torch.tensor([1.0 / math.sqrt(128.0)], dtype=torch.float32),
        "sb.lm.attn_scale": torch.tensor([1.0 / math.sqrt(256.0)], dtype=torch.float32),
        "sb.lm.ortho_eps": torch.tensor([1e-6], dtype=torch.float32),
    }
    out.update(sp)
    return out


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        print("usage: convert_lm.py LM_DIR OUT_SAFETENSORS", file=sys.stderr)
        return 2
    src_dir, dst = sys.argv[1], sys.argv[2]
    src = os.path.join(src_dir, "model.safetensors")
    loop_src = os.path.join(src_dir, "loop", "weights.safetensors")

    state = load_file(src)
    tensors = transform(state)
    del state
    loop_state = load_file(loop_src)
    tensors.update(loop_constants(loop_state))
    del loop_state
    n_state = len(tensors)
    tensors.update(constants())

    for name, value in tensors.items():
        if value.dtype not in (torch.float32, torch.bfloat16):
            raise SystemExit("%s is %s, expected float32/bfloat16" % (name, value.dtype))
    save_file(tensors, dst)

    print("input  %s\n  sha256 %s\n  %d tensors" % (src, sha256(src), n_state))
    print("output %s\n  sha256 %s\n  %d tensors" % (dst, sha256(dst), len(tensors)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
