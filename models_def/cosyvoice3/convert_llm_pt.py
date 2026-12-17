#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Convert a Fun-CosyVoice3 ``llm.pt`` into a SonicBoom weight store.

The official checkpoint ships the LM module as a PyTorch ``state_dict`` with
``llm.`` prefixed keys. SonicBoom reads weight bytes from a safetensors store
keyed by the same state-dict names, so this tool copies all 293 float32
tensors unchanged: the Qwen2 backbone (``llm.model.model.*``), the speech
token embedding and decoder head (``speech_embedding.weight``,
``llm_decoder.weight``) and the unused text head (``llm.model.lm_head.weight``,
kept so the store mirrors the checkpoint). Two scalar constants the
definition needs are appended:

===============  ========  ==============================
name             shape     value
===============  ========  ==============================
``sb.neg_one``   (1,)      -1.0, the RoPE rotate_half sign
``sb.attn.scale`` (1,)    1 / sqrt(64), the attention scale
===============  ========  ==============================

The definition ``lm.def`` refers to the state-dict names directly, so no
weights map is needed.

This is an offline weight-preparation tool. SonicBoom itself never imports
torch; run it once with the cosyvoice venv and record the printed hashes in
``README.md``:

    /home/alexon/Project/venv-cosyvoice/bin/python \\
        models_def/cosyvoice3/convert_llm_pt.py \\
        ~/Project/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/llm.pt \\
        ~/Project/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B/llm.safetensors
"""

import hashlib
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
        print("usage: convert_llm_pt.py LLM_PT OUT_SAFETENSORS", file=sys.stderr)
        return 2
    src, dst = sys.argv[1], sys.argv[2]

    state = torch.load(src, map_location="cpu", weights_only=True)
    tensors = {}
    for name, value in state.items():
        if value.dtype != torch.float32:
            raise SystemExit("%s is %s, expected float32" % (name, value.dtype))
        # embed_tokens and lm_head share storage in the checkpoint; clone so
        # safetensors sees two independent tensors.
        tensors[name] = value.detach().clone().contiguous()

    tensors["sb.neg_one"] = torch.tensor([-1.0])
    tensors["sb.attn.scale"] = torch.tensor([1.0 / 8.0])

    save_file(tensors, dst)

    print("input  %s\n  sha256 %s\n  %d tensors" %
          (src, sha256(src), len(state)))
    print("output %s\n  sha256 %s\n  %d tensors" %
          (dst, sha256(dst), len(tensors)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
