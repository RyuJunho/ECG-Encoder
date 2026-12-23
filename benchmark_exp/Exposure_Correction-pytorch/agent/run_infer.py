#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROGRAM_ROOT = Path(__file__).resolve().parents[1]
if str(PROGRAM_ROOT) not in sys.path:
    sys.path.insert(0, str(PROGRAM_ROOT))

from model import MSPEC_Net  # noqa: E402

_DECOMP_SPEC = importlib.util.spec_from_file_location(
    "mspec_decomposition",
    PROGRAM_ROOT / "tools" / "decomposition.py",
)
if _DECOMP_SPEC is None or _DECOMP_SPEC.loader is None:
    raise ImportError("failed to load tools/decomposition.py")
_DECOMP_MODULE = importlib.util.module_from_spec(_DECOMP_SPEC)
_DECOMP_SPEC.loader.exec_module(_DECOMP_MODULE)
lplas_decomposition = _DECOMP_MODULE.lplas_decomposition


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(input_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXTS
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)


def load_model(weights_path: Path, device: torch.device) -> MSPEC_Net:
    if not weights_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {weights_path}")
    model = MSPEC_Net()
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {
        key.removeprefix("module."): value
        for key, value in state.items()
    }
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def exposure_correction(model: MSPEC_Net, data_input: np.ndarray, device: torch.device) -> np.ndarray:
    if data_input.dtype == np.uint8:
        data_input = data_input.astype(np.float32) / 255.0
    else:
        data_input = data_input.astype(np.float32)

    _g_list, l_list = lplas_decomposition(data_input)
    tensor_list = [
        torch.from_numpy(data).float().permute(2, 0, 1).unsqueeze(0).to(device)
        for data in l_list
    ]
    y_list = model(tensor_list)
    return y_list[-1].squeeze(0).permute(1, 2, 0).detach().cpu().numpy()


@torch.inference_mode()
def down_correction(
    model: MSPEC_Net,
    data_input: np.ndarray,
    device: torch.device,
    *,
    image_name: str,
) -> np.ndarray:
    src_h, src_w = data_input.shape[:2]
    in_size = 512
    max_size = max(src_h, src_w)
    scale_ratio = in_size / max_size
    im_low = cv2.resize(data_input, (0, 0), fx=scale_ratio, fy=scale_ratio, interpolation=cv2.INTER_CUBIC)
    low_h, low_w = im_low.shape[:2]
    top_pad = in_size - low_h
    left_pad = in_size - low_w
    if top_pad < 0 or left_pad < 0:
        im_low = im_low[max(0, -top_pad):low_h, max(0, -left_pad):low_w]
        low_h, low_w = im_low.shape[:2]
        top_pad = in_size - low_h
        left_pad = in_size - low_w
    if scale_ratio != 1.0 or top_pad or left_pad:
        print(
            f"[resize] {image_name}: {src_w}x{src_h} -> {in_size}x{in_size} "
            "(resize/pad by original PyTorch MSPEC pipeline)"
        )

    im = cv2.copyMakeBorder(im_low, top_pad, 0, left_pad, 0, cv2.BORDER_DEFAULT)
    out = exposure_correction(model, im, device)
    out = out[top_pad:, left_pad:, :]
    return cv2.resize(out, (src_w, src_h))


def process_one(path: Path, out_path: Path, model: MSPEC_Net, device: torch.device, inspect_norm: bool) -> None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read image: {path}")
    if inspect_norm:
        data = image.astype(np.float32) / 255.0
        print(f"[norm] {path.name}: preprocess range ~ {float(data.min()):.6f}..{float(data.max()):.6f}")

    output = down_correction(model, image, device, image_name=path.name)
    output = np.clip(output, 0.0, 1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), (output * 255.0 + 0.5).astype(np.uint8))
    if not ok:
        raise RuntimeError(f"failed to write image: {out_path}")
    print(f"[done] {path} -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Exposure_Correction PyTorch benchmark runner.")
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--weights_dir", type=Path, default=PROGRAM_ROOT / "snapshots")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--inspect_norm", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--one", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    weights_path = args.weights or args.weights_dir / "MSPECnet_woadv.pth"
    images = iter_images(args.input_dir)
    if args.one:
        images = images[:1]
    if not images:
        raise FileNotFoundError(f"no image files under {args.input_dir}")

    model = load_model(weights_path, device)
    print(f"[start] Exposure_Correction-pytorch input={args.input_dir} out={args.out_dir}")
    for path in images:
        process_one(path, args.out_dir / path.name, model, device, args.inspect_norm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
