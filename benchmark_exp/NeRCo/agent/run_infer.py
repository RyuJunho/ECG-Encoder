#!/usr/bin/env python3
"""
NeRCo runner — rebuilt to avoid leaking GT images into the test pipeline.
- Reuses the original TestOptions/dataset/model code without editing upstream sources.
- Builds a temporary dataroot with testA populated from --input_dir and testB filled from
  an optional reference directory (normal-light exemplars) or synthetic brightened copies
  derived from the inputs themselves.
- Collects the generated fake_B results and writes them to --out_dir preserving filenames.
"""
import argparse
import os
import pathlib
import shutil
import sys
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image, ImageEnhance

CURRENT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DEFAULT_TMP_BASE = PROJECT_ROOT / ".cache" / "agent_tmp"
TMP_ROOT = DEFAULT_TMP_BASE / f"run_{os.getpid()}"
DATA_TMP = TMP_ROOT / "dataset"
RESULT_TMP = TMP_ROOT / "results"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util import html

SUPPORT_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_opt(dataroot: pathlib.Path, name: str, results_dir: pathlib.Path, device: str):
    gpu_ids = "0" if device == "cuda" else "-1"
    argv = [
        "prog",
        "--dataroot", str(dataroot),
        "--name", name,
        "--checkpoints_dir", str(PROJECT_ROOT / "saves"),
        "--results_dir", str(results_dir),
        "--gpu_ids", gpu_ids,
        "--preprocess", "none",
        "--load_size", "512",
        "--crop_size", "512",
        "--dataset_mode", "unaligned_test",
    ]
    old_argv = sys.argv
    try:
        sys.argv = argv
        opt = TestOptions().parse()
        opt.num_threads = 0
        opt.batch_size = 1
        opt.serial_batches = True
        opt.no_flip = True
        opt.display_id = -1
        return opt
    finally:
        sys.argv = old_argv


def _force_cpu():
    import torch

    torch.cuda.is_available = lambda: False  # type: ignore

    def _no_cuda(self, device=None):
        return self

    torch.nn.Module.cuda = _no_cuda  # type: ignore

    def _ten_no_cuda(t, device=None, non_blocking=False):
        return t

    torch.Tensor.cuda = _ten_no_cuda  # type: ignore


def _gather_images(root: pathlib.Path) -> List[pathlib.Path]:
    files: List[pathlib.Path] = []
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORT_EXT:
            files.append(p)
    return files


def _load_reference_bank(ref_dir: Optional[pathlib.Path]) -> List[pathlib.Path]:
    refs: List[pathlib.Path] = []
    if ref_dir is None:
        return refs
    if not ref_dir.is_dir():
        print(f"[warn] reference_dir missing or not a directory: {ref_dir}")
        return refs
    for p in _gather_images(ref_dir):
        refs.append(p)
    if not refs:
        print(f"[warn] reference_dir has no supported images: {ref_dir}")
    else:
        print(f"[info] loaded {len(refs)} reference image(s) from {ref_dir}")
    return refs


def _ensure_clean_dir(path: pathlib.Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _symlink_or_copy(src: pathlib.Path, dst: pathlib.Path):
    try:
        os.symlink(str(src.resolve()), dst)
    except Exception:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def _make_brightened_copy(src: pathlib.Path, dst: pathlib.Path):
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            enhancer = ImageEnhance.Brightness(im)
            bright = enhancer.enhance(1.3)
            bright.save(dst)
            return
    except Exception as exc:
        print(f"[warn] failed to synthesize reference for {src.name}: {exc}; copying original")
    shutil.copy2(src, dst)


def _write_padded_rgb(src: pathlib.Path, dst: pathlib.Path, multiple: int = 4, brighten: bool = False):
    with Image.open(src) as im:
        im = im.convert("RGB")
        if brighten:
            im = ImageEnhance.Brightness(im).enhance(1.3)
        ow, oh = im.size
        nw = ((ow + multiple - 1) // multiple) * multiple
        nh = ((oh + multiple - 1) // multiple) * multiple
        if (nw, nh) == (ow, oh):
            im.save(dst)
            return ow, oh, nw, nh
        arr = np.asarray(im)
        arr = np.pad(arr, ((0, nh - oh), (0, nw - ow), (0, 0)), mode="reflect")
        Image.fromarray(arr).save(dst)
        return ow, oh, nw, nh


def prepare_tmp_dataroot(input_dir: pathlib.Path, ref_bank: Sequence[pathlib.Path]):
    _ensure_clean_dir(DATA_TMP)
    test_a = DATA_TMP / "testA"
    test_b = DATA_TMP / "testB"
    test_a.mkdir(parents=True, exist_ok=True)
    test_b.mkdir(parents=True, exist_ok=True)

    inputs = _gather_images(input_dir)
    if not inputs:
        raise RuntimeError(f"no supported images found in {input_dir}")

    orig_sizes = {}
    for src in inputs:
        dst = test_a / src.name
        ow, oh, nw, nh = _write_padded_rgb(src, dst, 4)
        orig_sizes[src.name] = (ow, oh)
        if (nw, nh) != (ow, oh):
            print(f"[resize] {src.name}: {ow}x{oh} -> {nw}x{nh} (pad to /4 to preserve size)")

    if ref_bank:
        print("[info] populating testB from reference bank (cyclic)")
    else:
        print("[info] populating testB with synthetic brightened copies of inputs")

    for idx, src in enumerate(inputs):
        dst = test_b / src.name
        if ref_bank:
            ref = ref_bank[idx % len(ref_bank)]
            _write_padded_rgb(ref, dst, 4)
        else:
            _write_padded_rgb(src, dst, 4, brighten=True)
    return DATA_TMP, orig_sizes


def pick_output_image(images_dir: pathlib.Path, base: str) -> pathlib.Path:
    candidates = list(images_dir.glob(f"{base}_*.png"))
    if not candidates:
        any_png = list(images_dir.glob("*.png"))
        return any_png[0] if any_png else images_dir / f"{base}.png"
    for key in ("fake_B", "I", "out", "B"):
        for c in candidates:
            if key in c.stem:
                return c
    return candidates[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--weights_tag", default="LOL")
    ap.add_argument("--reference_dir", help="Optional directory of normal-light references for testB")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--tmp_root", help="Optional isolated temporary directory for this run")
    ap.add_argument("--keep_tmp", action="store_true")
    ap.add_argument("--inspect_norm", action="store_true")
    args = ap.parse_args()

    global TMP_ROOT, DATA_TMP, RESULT_TMP
    if args.tmp_root:
        TMP_ROOT = pathlib.Path(args.tmp_root).resolve()
        DATA_TMP = TMP_ROOT / "dataset"
        RESULT_TMP = TMP_ROOT / "results"

    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")

    in_dir = pathlib.Path(args.input_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_dir = pathlib.Path(args.reference_dir).resolve() if args.reference_dir else None
    ref_bank = _load_reference_bank(ref_dir)

    if args.device == "cpu":
        _force_cpu()
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    dataroot, orig_sizes = prepare_tmp_dataroot(in_dir, ref_bank)
    _ensure_clean_dir(RESULT_TMP)

    opt = build_opt(dataroot, args.weights_tag, RESULT_TMP, args.device)
    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)

    web_dir = os.path.join(opt.results_dir, opt.name, f"{opt.phase}_{opt.epoch}")
    print("creating web directory", web_dir)
    webpage = html.HTML(web_dir, 'Experiment = %s, Phase = %s, Epoch = %s' % (opt.name, opt.phase, opt.epoch))

    first_norm_logged = False

    for i, data in enumerate(dataset):
        model.set_input(data)
        model.test()
        if args.inspect_norm and not first_norm_logged:
            try:
                import torch

                with torch.no_grad():
                    a = model.real_A.detach().cpu()
                    b = model.fake_B.detach().cpu()
                    a_min = float(a.min())
                    a_max = float(a.max())
                    b_min = float(b.min())
                    b_max = float(b.max())
                    print(f"[norm] real_A range ~ {a_min:.3f}..{a_max:.3f}; fake_B range ~ {b_min:.3f}..{b_max:.3f}")
            except Exception as exc:
                print(f"[warn] failed to inspect norm: {exc}")
            first_norm_logged = True
        visuals = model.get_current_visuals()
        img_path = model.get_image_paths()
        if i % 5 == 0:
            print('processing (%04d)-th image... %s' % (i, img_path))
        from util.visualizer import save_images

        save_images(webpage, visuals, img_path, aspect_ratio=opt.aspect_ratio, width=opt.display_winsize)
    webpage.save()

    images_dir = pathlib.Path(web_dir) / "images"
    for src in sorted((dataroot / "testA").iterdir()):
        if not src.is_file() or src.suffix.lower() not in SUPPORT_EXT:
            continue
        base = src.stem
        chosen = pick_output_image(images_dir, base)
        dst = out_dir / src.name
        if chosen.exists():
            size = orig_sizes.get(src.name)
            if size is None:
                shutil.copy2(chosen, dst)
            else:
                with Image.open(chosen) as im:
                    ow, oh = size
                    if im.size != (ow, oh):
                        im = im.crop((0, 0, ow, oh))
                    im.save(dst)
            print(f"[done] {src.name} -> {dst}")
        else:
            print(f"[warn] output not found for {src.name}")

    if not args.keep_tmp:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
