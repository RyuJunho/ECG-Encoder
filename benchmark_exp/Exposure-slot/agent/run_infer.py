#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
if str(PROGRAM_ROOT) not in sys.path:
    sys.path.insert(0, str(PROGRAM_ROOT))

from config.basic import ConfigBasic  # noqa: E402
from network_level2 import Slot_model as SlotModelLevel2  # noqa: E402
from network_level3 import Slot_model as SlotModelLevel3  # noqa: E402


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(input_dir: Path):
    return sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXTS
    )


def infer_dataset_name(tag_or_path: str) -> str:
    text = tag_or_path.upper()
    if "LCDP" in text:
        return "LCDP"
    if "SICE" in text:
        return "SICE"
    if "MSEC" in text:
        return "MSEC"
    return "MSEC"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)


def load_model(dataset: str, level: int, weights_dir: Path, device: torch.device):
    cfg = ConfigBasic()
    cfg.dataset = dataset
    cfg.level = level
    cfg.set_dataset()
    cfg.device = str(device)
    cfg.num_workers = 0

    if level == 2:
        model = SlotModelLevel2(cfg)
    elif level == 3:
        model = SlotModelLevel3(cfg)
    else:
        raise ValueError("--level must be 2 or 3")

    ckpt_path = weights_dir / f"{dataset}_level{level}.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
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
        print(f"[resize] {path.name}: {w}x{h} -> {W}x{H} (pad to /4 by original pipeline)")
        x = F.pad(x, (0, padw, 0, padh), "reflect")

    preds, _, _ = model(x, x, inference=True)
    preds = preds[:, :, :h, :w].clamp(0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(preds, out_path)

    with Image.open(out_path) as out_img:
        if out_img.size != src_size:
            print(f"[resize] {path.name}: {src_size[0]}x{src_size[1]} -> {out_img.size[0]}x{out_img.size[1]} (saved output)")
    print(f"[done] {path} -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Exposure-slot benchmark runner.")
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--weights_dir", type=Path, default=PROGRAM_ROOT / "ckpt")
    parser.add_argument("--dataset", choices=["MSEC", "SICE", "LCDP"], help="Checkpoint family. Defaults from input/out tag.")
    parser.add_argument("--level", type=int, default=3, choices=[2, 3])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--inspect_norm", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--one", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    dataset = args.dataset or infer_dataset_name(f"{args.input_dir} {args.out_dir}")
    images = iter_images(args.input_dir)
    if args.one:
        images = images[:1]
    if not images:
        raise FileNotFoundError(f"no image files under {args.input_dir}")

    model = load_model(dataset, args.level, args.weights_dir, device)
    print(f"[start] Exposure-slot dataset={dataset} level={args.level} input={args.input_dir} out={args.out_dir}")
    for path in images:
        process_one(path, args.out_dir / path.name, model, device, args.inspect_norm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
