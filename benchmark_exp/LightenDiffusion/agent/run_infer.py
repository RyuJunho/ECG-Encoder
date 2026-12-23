#!/usr/bin/env python3
"""
Agent runner for LightenDiffusion (no source modifications)

- Reuses original modules: models.{ddm,decom,unet}, datasets, utils, evaluate helpers
- Builds a temporary file list for the val loader so we can feed images from --input_dir
- Forces CPU, processes one image at a time, preserves original filenames
-
CLI:
  --input_dir   Directory containing images to enhance
  --out_dir     Output directory (final results)
  --weights_dir Optional directory containing stage2 weights (defaults to ckpt/stage2)
  --inspect_norm Log a quick normalization range probe on first sample

Notes:
- We do not alter any original code files; small behavior (CPU checkpoint load) is achieved via runtime monkey-patching.
- The original restoration pads to multiples of 64 using reflect; we log a [resize] line when padding would occur.
"""
import sys
import argparse
import pathlib
import shutil
import tempfile
import time
from typing import List

def is_image(p: pathlib.Path) -> bool:
    return p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_images(root: pathlib.Path) -> List[pathlib.Path]:
    files = []
    for p in sorted(root.iterdir()):
        if p.is_file() and is_image(p):
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--weights_dir", default=None, help="Folder with stage2_weight.pth.tar (defaults to ckpt/stage2)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--inspect_norm", action="store_true")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))  # import original package modules

    # Late imports to ensure sys.path root is set
    import yaml  # type: ignore
    import torch  # type: ignore
    from evaluate import dict2namespace  # type: ignore
    from models import DenoisingDiffusion  # type: ignore
    from models import DiffusiveRestoration  # type: ignore
    import datasets as ld_datasets  # type: ignore
    from utils import logging as ld_logging  # type: ignore

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    device = torch.device(args.device)

    # Runtime patch: ensure checkpoints load onto the selected device regardless of how they were saved.
    _orig_load_checkpoint = ld_logging.load_checkpoint

    def _device_load_checkpoint(path, _device):
        return torch.load(path, map_location=device)

    ld_logging.load_checkpoint = _device_load_checkpoint  # type: ignore

    input_dir = pathlib.Path(args.input_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover images
    images = find_images(input_dir)
    if not images:
        print(f"[warn] No images found in {input_dir}")
        return

    # Prepare temporary data_dir with a file list following original dataset convention
    # AllWeatherDataset expects a file named '<val_dataset>_val.txt' inside data_dir,
    # each line: '<low_path> <high_path>'. For inference, high is unused; we duplicate low.
    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="ld_agent_", dir=str(root / "agent")))
    data_dir = tmp_root
    val_tag = "agent"

    # Copy inputs into a temp folder with whitespace-free names to avoid loader parsing issues.
    # Keep mapping so outputs can be renamed back to the original filenames.
    staged_dir = data_dir / "inputs"
    staged_dir.mkdir(parents=True, exist_ok=True)
    staged_records = []
    for idx, p in enumerate(images):
        safe_name = f"{idx:04d}__{p.name.replace(' ', '_')}"
        safe_path = staged_dir / safe_name
        shutil.copy2(p, safe_path)
        staged_records.append((p, safe_path))

    list_file = data_dir / f"{val_tag}_val.txt"
    with list_file.open("w") as f:
        for _orig, staged in staged_records:
            abs_p = staged.as_posix()
            f.write(f"{abs_p} {abs_p}\n")

    # Load base config and adapt fields at runtime
    with open(root / "configs" / "unsupervised.yml", "r") as cf:
        base_cfg = yaml.safe_load(cf)
    cfg = dict2namespace(base_cfg)
    cfg.data.data_dir = str(data_dir)
    cfg.data.val_dataset = val_tag
    cfg.data.num_workers = 0  # safer in some isolated envs
    cfg.sampling.batch_size = 1

    # Ensure a train list exists for the dataset loader (even if unused here)
    train_tag = getattr(cfg.data, "train_dataset", val_tag)
    train_file = data_dir / f"{train_tag}_train.txt"
    if not train_file.exists():
        with train_file.open("w") as f:
            for _orig, staged in staged_records:
                abs_p = staged.as_posix()
                f.write(f"{abs_p} {abs_p}\n")

    cfg.device = device

    # Build args namespace for model utils as used by evaluate.py
    weights_dir = pathlib.Path(args.weights_dir).resolve() if args.weights_dir else (root / "ckpt" / "stage2")
    resume_path = weights_dir / "stage2_weight.pth.tar"
    if not resume_path.exists():
        print(f"[warn] stage2 weights not found: {resume_path}")
    run_args = argparse.Namespace(
        config="unsupervised.yml",
        mode="evaluation",
        resume=str(resume_path),
        image_folder=str(tmp_root / "results"),
    )

    # Optional normalization check using the original dataset pipeline
    if args.inspect_norm:
        DATASET = getattr(ld_datasets, cfg.data.type)(cfg)  # e.g., LLdataset(config)
        _, val_loader = DATASET.get_loaders()
        # Peek a single sample lazily without consuming the iterator entirely
        it = iter(val_loader)
        try:
            x, y = next(it)
            x_low = x[:, :3, :, :]
            x_min = float(x_low.min().item())
            x_max = float(x_low.max().item())
            print(f"[norm] {y[0]}: preprocess range ~ {x_min:.4f}..{x_max:.4f}")
        except StopIteration:
            pass

    # Log potential padding to 64-multiple as per original restoration
    for p in images:
        try:
            from PIL import Image  # local import only if logging requested
            with Image.open(p) as im:
                w, h = im.size
            w2 = int(64 * ((w + 63) // 64))
            h2 = int(64 * ((h + 63) // 64))
            if (w2, h2) != (w, h):
                print(f"[resize] {p.name}: {w}x{h} -> {w2}x{h2} (64-multiple reflect pad by original pipeline)")
        except Exception:
            pass

    # Construct model + restoration and run
    DATASET = getattr(ld_datasets, cfg.data.type)(cfg)
    _, val_loader = DATASET.get_loaders()
    diffusion = DenoisingDiffusion(run_args, cfg)
    model = DiffusiveRestoration(diffusion, run_args, cfg)

    # Restore (saves into run_args.image_folder/val_tag/<filename>)
    t0 = time.time()
    model.restore(val_loader)
    t1 = time.time()
    print(f"[info] Inference completed in {t1 - t0:.2f}s for {len(images)} image(s)")

    # Collect outputs and copy to out_dir preserving original filenames
    produced_dir = pathlib.Path(run_args.image_folder) / val_tag
    if not produced_dir.exists():
        print(f"[warn] No outputs found at {produced_dir}")
    else:
        for orig, staged in staged_records:
            src = produced_dir / staged.name
            if src.exists():
                dst = out_dir / orig.name
                shutil.copy2(src, dst)
                print(f"[done] {orig} -> {dst}")
            else:
                print(f"[warn] Missing output for {staged.name} (origin {orig.name}) at {src}")

    # Cleanup temp working area but leave logs if needed
    try:
        shutil.rmtree(tmp_root)
    except Exception:
        pass


if __name__ == "__main__":
    main()
