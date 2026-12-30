#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Convert the ACE-Music-V1-Flash flow-matching DiT bundle into a SonicBoom store.

The distributed ``dit/weights.safetensors`` holds three 24-layer towers
(prompt encoder, lyric encoder, backbone) with Qwen3.5 hybrid attention
(full attention at layers 3, 7, 11, 15, 19, 23 and gated-delta-net on the
rest).  The backbone layers 18..23 also carry ``refiner_key``/``refiner_value``
(``[16, 2048]``) and ``refiner_scale`` (float32 scalar) for the audio-frame
refiner read.

The tool keeps the state-dict tensor names; ``weights.map`` translates the
split ``proj_in`` rows to the logical names ``dit.def`` uses.  Transformations:

* Zero-centred RMSNorm weights (``input_layernorm``, ``post_attention_layernorm``,
  ``self_attn.q_norm``, ``self_attn.k_norm``, ``prompt_encoder.norm``,
  ``lyrics_encoder.norm``, ``model.final_norm``) are folded to
  ``w.float() + 1.0`` in float32.  ``linear_attn.norm`` is a plain
  RMSNormGated weight and stays raw float32.
* All biases are float32; ``linear_attn.conv1d.weight``, ``linear_attn.A_log``
  and ``linear_attn.dt_bias`` are float32 (``A_log`` stays raw: the graph's
  ``gdn_recurrence`` evaluates ``exp(-exp(A_log) * softplus(a + dt_bias))``).
* Matrices, projections and embedding tables stay bfloat16.
* ``model.proj_in.weight`` ``[2048, 8192, 1]`` is split into
  ``model.proj_in.weight.target`` (``[:, :2048, 0]``) and
  ``model.proj_in.weight.static`` (``[:, 2048:, 0]``), both bfloat16
  ``[2048, 2048]`` / ``[2048, 6144]``.
* ``model.proj_out.weight`` ``[2048, 2048, 1]`` is transposed to
  ``[2048, 2048]`` (the reference feeds ``weight[:, :, 0].T`` to
  ``F.linear``), bfloat16.
* Refiner tensors on backbone layers 18..23: ``refiner_key``/``refiner_value``
  ``[16, 2048]`` become packed float32 ``[heads, 16, dim]``
  (``reshape(16, heads, dim).permute(1, 0, 2)``; heads=8/dim=256 on full
  attention layers 19 and 23, heads=16/dim=128 on GDN layers 18, 20, 21, 22);
  ``refiner_scale`` becomes float32 ``[1]``.
* ``model.vocal_ref_encoder.null_token`` is reshaped to float32 ``[1, 2048]``.
* Constant tensors consumed by ``dit.def``: ``sb.dit.attn_scale`` (0.0625),
  ``sb.dit.ref_attn_scale`` (0.0625), ``sb.dit.ref_gdn_scale`` (1/sqrt(128)).

This is an offline weight-preparation tool.  SonicBoom itself never imports
torch; run it once with the model venv:

    /home/alexon/Project/SonicBoom-models/.venv/bin/python \\
        models_def/ace-music-v1-flash/convert_dit.py \\
        /home/alexon/Project/SonicBoom-models/ACE-Music-V1-Flash/dit/weights.safetensors \\
        /tmp/r67/dit.safetensors
"""

import hashlib
import math
import sys

import torch
from safetensors.torch import load_file, save_file

_HIDDEN = 2048
_TOWER_H = 1024
_REFINER_LAYERS = (18, 19, 20, 21, 22, 23)
_ATTN_LAYERS = (3, 7, 11, 15, 19, 23)
_FOLD_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "encoder.norm.weight",
    "model.final_norm.weight",
)
_F32_SUFFIXES = (
    "linear_attn.norm.weight",
    "linear_attn.conv1d.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fold_norm(t):
    return (t.float() + 1.0).contiguous()


def pack_refiner(t, heads, dim):
    if tuple(t.shape) != (16, heads * dim):
        raise SystemExit("refiner tensor shape %s, expected (16, %d)" %
                         (tuple(t.shape), heads * dim))
    return (t.float().reshape(16, heads, dim).permute(1, 0, 2)
            .contiguous())


def transform(state):
    out = {}
    for name, tensor in state.items():
        if name.endswith(".bias"):
            out[name] = tensor.float().contiguous()
        elif name.endswith("refiner_scale"):
            out[name] = tensor.float().reshape(1).contiguous()
        elif name.endswith("refiner_key") or name.endswith("refiner_value"):
            layer = int(name.split(".layers.")[1].split(".")[0])
            heads, dim = (8, 256) if layer in _ATTN_LAYERS else (16, 128)
            out[name] = pack_refiner(tensor, heads, dim)
        elif name == "model.proj_in.weight":
            w = tensor[:, :, 0]
            out["model.proj_in.weight.target"] = w[:, :_HIDDEN].contiguous()
            out["model.proj_in.weight.static"] = w[:, _HIDDEN:].contiguous()
        elif name == "model.proj_out.weight":
            out[name] = tensor[:, :, 0].t().contiguous()
        elif name == "model.vocal_ref_encoder.null_token":
            out[name] = tensor.float().reshape(1, _HIDDEN).contiguous()
        elif name in ("prompt_null_emb", "lyrics_null_emb"):
            out[name] = tensor.float().contiguous()
        elif name == "silence_latents":
            out[name] = tensor.float().contiguous()
        elif any(name.endswith(s) for s in _FOLD_SUFFIXES):
            out[name] = fold_norm(tensor)
        elif any(name.endswith(s) for s in _F32_SUFFIXES):
            out[name] = tensor.float().contiguous()
        else:
            out[name] = tensor.contiguous()

    # Shape sanity for the splits and towers.
    if tuple(out["model.proj_in.weight.target"].shape) != (_HIDDEN, _HIDDEN):
        raise SystemExit("proj_in target split shape mismatch")
    if tuple(out["model.proj_in.weight.static"].shape) != (_HIDDEN, 3 * _HIDDEN):
        raise SystemExit("proj_in static split shape mismatch")
    if tuple(out["model.proj_out.weight"].shape) != (_HIDDEN, _HIDDEN):
        raise SystemExit("proj_out weight shape mismatch")
    if "model.proj_in.weight" in out:
        raise SystemExit("proj_in split left original key behind")

    for tower in ("prompt_encoder", "lyrics_encoder", "model"):
        pfx = tower + ".transformer.layers."
        for i in _REFINER_LAYERS:
            if tower == "model":
                for s in ("refiner_key", "refiner_value", "refiner_scale"):
                    key = pfx + "%d.%s" % (i, s)
                    if key not in out:
                        raise SystemExit("missing %s" % key)
    return out


def constants():
    return {
        "sb.dit.attn_scale": torch.tensor([1.0 / math.sqrt(256.0)], dtype=torch.float32),
        "sb.dit.ref_attn_scale": torch.tensor([1.0 / math.sqrt(256.0)], dtype=torch.float32),
        "sb.dit.ref_gdn_scale": torch.tensor([1.0 / math.sqrt(128.0)], dtype=torch.float32),
    }


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        print("usage: convert_dit.py DIT_SAFETENSORS OUT_SAFETENSORS", file=sys.stderr)
        return 2
    src, dst = sys.argv[1], sys.argv[2]

    state = load_file(src)
    tensors = transform(state)
    del state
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
