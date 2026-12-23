#!/usr/bin/env python3
"""
Zero-DCE++ runner (agent wrapper)
- Reuses original model and I/O patterns from Zero-DCE_extension/Zero-DCE++.
- Processes one image at a time; pads to multiples of scale_factor and crops
  outputs back to original size.
- Saves results under provided output directory.
"""
import sys
import argparse
import pathlib
from typing import Set

from PIL import Image
import numpy as np
import torch

CURRENT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
CODE_DIR = PROJECT_ROOT / "Zero-DCE++"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import model as zdpp_model

SUPPORT_EXT: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _resolve_weight_path(weights_dir: pathlib.Path, default_filename: str, fallback_dir: pathlib.Path) -> str:
    cand1 = weights_dir / default_filename
    if cand1.exists():
        return str(cand1)
    cand2 = fallback_dir / default_filename
    return str(cand2)


def build_model(weights_dir: pathlib.Path, scale_factor: int, device: str = "cpu") -> torch.nn.Module:
    orig_load = torch.load

    def load_cpu(path, *args, **kwargs):
        if "map_location" not in kwargs or kwargs["map_location"] is None:
            kwargs["map_location"] = "cpu"
        return orig_load(path, *args, **kwargs)

    torch.load = load_cpu  # type: ignore

    net = zdpp_model.enhance_net_nopool(scale_factor)
    ckpt_path = _resolve_weight_path(weights_dir, "Epoch99.pth", CODE_DIR / "snapshots_Zero_DCE++")
    state = torch.load(ckpt_path)
    net.load_state_dict(state)
    net.eval().to(device)
    return net


def orig_preprocess(pil_img: Image.Image, scale_factor: int) -> torch.Tensor:
    arr = (np.asarray(pil_img.convert("RGB")) / 255.0).astype(np.float32)
    h, w, _ = arr.shape
    h2 = ((h + scale_factor - 1) // scale_factor) * scale_factor
    w2 = ((w + scale_factor - 1) // scale_factor) * scale_factor
    if (h2, w2) == (h, w):
        arr2 = arr
    else:
        arr2 = np.pad(arr, ((0, h2 - h), (0, w2 - w), (0, 0)), mode="reflect")
    ten = torch.from_numpy(arr2).permute(2, 0, 1).unsqueeze(0)
    return ten


@torch.no_grad()
def infer_one(model: torch.nn.Module, prep_input: torch.Tensor, device: str = "cpu") -> torch.Tensor:
    x = prep_input.to(device)
    enhanced, _ = model(x)
    return enhanced.clamp_(0, 1)


def save_tensor_image(tensor: torch.Tensor, path: pathlib.Path, size) -> None:
    ow, oh = size
    arr = tensor.squeeze(0).detach().cpu()[:, :oh, :ow].permute(1, 2, 0).numpy()
    arr = (np.clip(arr, 0, 1) * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--weights_dir", default="weights/Zero-DCE_extension")
    ap.add_argument("--scale_factor", type=int, default=12)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--inspect_norm", action="store_true")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    in_dir = pathlib.Path(args.input_dir)
    out_dir = pathlib.Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = pathlib.Path(args.weights_dir)

    device = args.device
    net = build_model(weights_dir, scale_factor=args.scale_factor, device=device)

    for img_path in sorted(in_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORT_EXT:
            continue
        img = Image.open(img_path).convert("RGB")
        ow, oh = img.size

        prep = orig_preprocess(img, args.scale_factor)
        if args.inspect_norm:
            m, M = float(prep.min()), float(prep.max())
            print(f"[norm] {img_path.name}: preprocess range ~ {m:.4f}..{M:.4f}")

        _, _, ph, pw = prep.shape
        if (pw, ph) != (ow, oh):
            print(f"[resize] {img_path.name}: {ow}x{oh} -> {pw}x{ph} (pad to /{args.scale_factor} to preserve size)")

        out = infer_one(net, prep, device=device)
        out_path = out_dir / img_path.name
        save_tensor_image(out, out_path, (ow, oh))
        print(f"[done] {img_path.name} -> {out_path}")


if __name__ == "__main__":
    main()
