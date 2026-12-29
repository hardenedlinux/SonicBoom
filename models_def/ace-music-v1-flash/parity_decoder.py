#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
"""Real-weight numerical parity test for the ACE-Music-V1-Flash decoder.

Runs the folded EAR_VAE2 decoder reference from the AceMusic PyTorch source
against ``decoder.def`` expanded by SonicBoom on a deterministic latent slice
(``torch.manual_seed(20261229)``, shape ``[T, 128]``) and requires
``max_abs_err < 1e-3`` on both stereo channels.

The reference needs the AceMusic source tree and the model weights; this is an
offline test, never a runtime dependency.  Configure with flags or environment:

  --model-dir DIR       ACE-Music-V1-Flash bundle (default:
                        /home/alexon/Project/SonicBoom-models/ACE-Music-V1-Flash)
  --reference FILE      path to acemusic/backend/pytorch/audio_decoder_model.py
                        (default: ACEMUSIC_REFERENCE_DIR/acemusic/backend/
                        pytorch/audio_decoder_model.py)
  --converted FILE      converted decoder store (default: convert the model
                        weights with convert_decoder.py into a temp file)
  --T N                 latent frames (default 4)
  --backend device|cpu  SonicBoom backend (default: device when CUDA exists)

Exits 77 (the CTest skip convention) when the reference or model weights are
not available.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
from torch import nn
from torch.nn.utils.parametrize import remove_parametrizations
from safetensors.torch import safe_open

REPO = Path(__file__).resolve().parents[2]


class _FoldedSnake(nn.Module):
    def __init__(self, snake):
        super().__init__()
        self.register_buffer("alpha", torch.empty_like(snake.alpha))
        self.register_buffer("inverse_beta", torch.empty_like(snake.beta))
        self.shape = (1, -1, 1) if isinstance(snake, adm.SnakeBeta1d) else (1, 1, 1, -1)

    def forward(self, x):
        alpha = self.alpha.view(self.shape)
        inverse_beta = self.inverse_beta.view(self.shape)
        y = x * alpha
        torch.sin(y, out=y)
        y.mul_(y).mul_(inverse_beta).add_(x)
        return y


def load_folded(model, path):
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        state = {name: weights.get_tensor(name) for name in weights.keys()}
    for name, module in list(model.named_modules()):
        if isinstance(module, (adm.SnakeBeta1d, adm.SnakeBeta2d)):
            model.set_submodule(name, _FoldedSnake(module))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            remove_parametrizations(module, "weight", leave_parametrized=True)
            key = name + ".weight"
            value = state[key]
            if value.ndim == 2:
                value = value.reshape(module.weight.shape)
            elif isinstance(module, nn.ConvTranspose2d):
                value = value.permute(3, 0, 1, 2)
            else:
                value = value.permute(0, 3, 1, 2)
            state[key] = value.contiguous()
    model.load_state_dict(state, assign=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir",
                    default=os.environ.get("SONICBOOM_ACE_MUSIC_MODEL_DIR",
                                           "/home/alexon/Project/SonicBoom-models/ACE-Music-V1-Flash"))
    ap.add_argument("--reference", default=None)
    ap.add_argument("--converted", default=None)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--backend", choices=("device", "cpu"), default=None)
    args = ap.parse_args()

    ref_file = args.reference
    if ref_file is None:
        ref_dir = os.environ.get("ACEMUSIC_REFERENCE_DIR")
        if ref_dir:
            ref_file = os.path.join(ref_dir, "acemusic", "backend", "pytorch",
                                    "audio_decoder_model.py")
    if ref_file is None or not Path(ref_file).is_file():
        print("skip: reference audio_decoder_model.py not found (set --reference "
              "or ACEMUSIC_REFERENCE_DIR)", file=sys.stderr)
        return 77
    weights_file = Path(args.model_dir) / "decoder" / "weights.safetensors"
    if not weights_file.is_file():
        print("skip: decoder weights not found under %s" % args.model_dir, file=sys.stderr)
        return 77

    global adm
    spec = importlib.util.spec_from_file_location("audio_decoder_model", ref_file)
    adm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adm)

    backend = args.backend
    if backend is None:
        backend = "device" if torch.cuda.is_available() else "cpu"
    device = "cuda" if backend == "device" else "cpu"
    T = args.T

    with tempfile.TemporaryDirectory(prefix="ace-music-parity-") as tmpdir:
        tmp = Path(tmpdir)
        if args.converted:
            converted = Path(args.converted)
        else:
            converted = tmp / "decoder.safetensors"
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("convert_decoder.py")),
                 str(weights_file), str(converted)],
                check=True, stdout=subprocess.DEVNULL)
        latent_file = tmp / "latent.f32"
        out_file = tmp / "sb_decoder.f32"

        torch.manual_seed(20261229)
        latent = (torch.randn(T, 128, dtype=torch.float32) * 0.5).contiguous()
        latent.numpy().tofile(latent_file)

        with torch.device("meta"):
            model = adm.SpecDecoder(C0=128)
        load_folded(model, weights_file)
        model.requires_grad_(False).eval()
        model = model.to(device)
        with torch.inference_mode():
            features = latent.T.unsqueeze(0).to(device)
            left, right = model(features)
            stereo = torch.cat((left, right), dim=0).float()
            spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
            spectrum = torch.nn.functional.pad(spectrum, (0, 0, 0, 1))
            window = torch.hann_window(4096).to(device)
            wav = adm.istft_center_true(spectrum, 4096, 480, 4096, window, T * 1920)
            ref = wav.contiguous().cpu().numpy()
        del model

        cmd = [
            sys.executable, str(REPO / "bindings/python/sonicboom_poc.py"),
            "--def", str(REPO / "models_def/ace-music-v1-flash/decoder.def"),
            "--weights", str(converted),
            "--map", str(REPO / "models_def/ace-music-v1-flash/weights.map"),
            "--params", "((T %d) (L %d))" % (T, T * 1920),
            "--backend", backend,
            "--input", str(latent_file),
            "--output", str(out_file),
        ]
        print("running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        got = np.fromfile(out_file, dtype=np.float32).reshape(2, 1, T * 1920)[:, 0, :]
        diff = np.abs(got - ref)
        print("T=%d backend=%s shapes got=%s ref=%s" % (T, backend, got.shape, ref.shape))
        print("max_abs_err=%.6e mean_abs_err=%.6e rms_ref=%.6e" %
              (diff.max(), diff.mean(), np.sqrt(np.mean(ref ** 2))))
        if diff.max() >= 1e-3:
            idx = np.unravel_index(np.argmax(diff), diff.shape)
            print("worst at", idx, "got", got[idx], "ref", ref[idx])
            return 1
        print("PASS")
        return 0


if __name__ == "__main__":
    sys.exit(main())
