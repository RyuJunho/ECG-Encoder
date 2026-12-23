#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import ToTensor
from torchvision.utils import save_image


PROGRAM_ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(input_dir: Path):
    return sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXTS
    )


def infer_variant(text: str) -> str:
    up = text.upper()
    if "SICE" in up:
        return "FastFourierSICE"
    if "LOL" in up:
        return "FastFourierLOL"
    if "FIVEK" in up:
        return "FastFourierFiveK"
    return "FastFourierMSEC"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)


def load_model(variant: str, device: torch.device):
    variant_root = PROGRAM_ROOT / variant
    if not variant_root.is_dir():
        raise FileNotFoundError(f"variant directory not found: {variant_root}")
    sys.path.insert(0, str(variant_root))
    try:
        arch = importlib.import_module("models.archs.EnhanceN_arch")
        model = arch.InteractNet(nc=8)
    finally:
        try:
            sys.path.remove(str(variant_root))
        except ValueError:
            pass

    ckpt_path = variant_root / "pretrain" / "0_bestavg.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "params" in state:
        state = state["params"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


@torch.inference_mode()
def process_one(path: Path, out_path: Path, model, device: torch.device, inspect_norm: bool) -> None:
    with Image.open(path) as img:
        img = img.convert("RGB")
        src_size = img.size
        x = ToTensor()(img).unsqueeze(0).to(device)

    if inspect_norm:
        print(f"[norm] {path.name}: preprocess range ~ {float(x.min()):.6f}..{float(x.max()):.6f}")

    factor = 4
    h, w = x.shape[2], x.shape[3]
    H = ((h + factor - 1) // factor) * factor
    W = ((w + factor - 1) // factor) * factor
    padh = H - h
    padw = W - w
    if padh or padw:
        print(f"[resize] {path.name}: {w}x{h} -> {W}x{H} (pad to /4 for original FECNet FFT/downsample path)")
        x = F.pad(x, (0, padw, 0, padh), "reflect")

    _amp, out = model(x)
    out = out[:, :, :h, :w].clamp(0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(out, out_path)

    with Image.open(out_path) as out_img:
        if out_img.size != src_size:
            print(f"[resize] {path.name}: {src_size[0]}x{src_size[1]} -> {out_img.size[0]}x{out_img.size[1]} (saved output)")
    print(f"[done] {path} -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="FECNet benchmark runner.")
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--weights_dir", type=Path, default=PROGRAM_ROOT)
    parser.add_argument("--variant", choices=["FastFourierMSEC", "FastFourierSICE", "FastFourierLOL", "FastFourierFiveK"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--inspect_norm", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--one", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    variant = args.variant or infer_variant(f"{args.input_dir} {args.out_dir}")
    images = iter_images(args.input_dir)
    if args.one:
        images = images[:1]
    if not images:
        raise FileNotFoundError(f"no image files under {args.input_dir}")

    model = load_model(variant, device)
    print(f"[start] FECNet variant={variant} input={args.input_dir} out={args.out_dir}")
    for path in images:
        process_one(path, args.out_dir / path.name, model, device, args.inspect_norm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
