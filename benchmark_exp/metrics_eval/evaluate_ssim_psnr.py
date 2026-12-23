#!/usr/bin/env python3
import argparse
import concurrent.futures as futures
import csv
import datetime as dt
import itertools
import logging
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim
import torch

from benchmark_registry import (
    display_name,
    gt_key_for_path,
    load_dataset_entries,
    load_model_aliases,
    pred_key_for_path,
)


DATASET_GT_MAP = {
    "LOLv1-eval-low": "LOLv1-eval/high",
    "LOLv2-eval-Real_captured-Low": "LOLv2-eval/Real_captured/Normal",
    "LOLv2-eval-Synthetic-Low": "LOLv2-eval/Synthetic/Normal",
    "LSRW-Huawei-low": "LSRW/Huawei/high",
    "LSRW-Nikon-low": "LSRW/Nikon/high",
}

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DROP_FILE_CACHE_ENV = "METRICS_EVAL_DROP_FILE_CACHE"


def drop_file_cache_requested() -> bool:
    return os.environ.get(DROP_FILE_CACHE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def advise_drop_file_cache(file_obj) -> None:
    if not drop_file_cache_requested():
        return
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        os.posix_fadvise(file_obj.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError, ValueError):
        return


def setup_logger(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"eval_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()]
    )
    return log_path


def list_models(
    exp_root: Path,
    only_models: Optional[Sequence[str]],
    excluded_models: Optional[Sequence[str]] = None,
) -> List[str]:
    excluded = set(excluded_models or [])
    if only_models:
        return [m for m in only_models if m not in excluded]
    names = [
        p.name
        for p in exp_root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in excluded
    ]
    names.sort()
    return names


def build_gt_index(gt_dir: Path, matching: str = "stem") -> Dict[str, Path]:
    idx = {}
    for p in gt_dir.iterdir():
        if p.name.startswith(".") or not p.is_file():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            continue
        stem = gt_key_for_path(p, matching)
        idx[stem] = p
        # Special mapping: allow LOLv2 Real_captured Normal <-> Low prefix pairing
        # If GT file is like normalNNNN, also index it by lowNNNN to match predictions.
        if stem.startswith("normal") and len(stem) > 6:
            rest = stem[6:]
            alt = "low" + rest
            idx.setdefault(alt, p)
    return idx


def load_image_float01(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        with Image.open(f) as im:
            arr = np.array(im)
        advise_drop_file_cache(f)
    # Drop alpha if present
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    # Expand grayscale to 3 channels for consistent SSIM (optional)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=2)
    if arr.dtype == np.uint8:
        x = arr.astype(np.float64) / 255.0
    elif arr.dtype == np.uint16:
        x = arr.astype(np.float64) / 65535.0
    else:
        # Already float or uncommon types; clip to [0,1]
        x = arr.astype(np.float64)
        x = np.clip(x, 0.0, 1.0)
    return x


def to_luma_bt601_rgb01(x: np.ndarray) -> np.ndarray:
    # x: HWC in [0,1], RGB order; returns HxWx1
    # Y = 0.299 R + 0.587 G + 0.114 B
    y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    return y[..., None]


def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    err = np.mean((img1 - img2) ** 2)
    if err <= 1e-12:
        return float("inf")
    return float(-10.0 * np.log10(err))


def ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    # Wang et al., 2004. Gaussian window with sigma=1.5 (~11x11)
    # Accept HWC in [0,1], 1 or 3 channels
    K1, K2, L = 0.01, 0.03, 1.0
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2
    # Ensure channel dim exists
    if img1.ndim == 2:
        img1 = img1[..., None]
    if img2.ndim == 2:
        img2 = img2[..., None]
    # Gaussian filtering per-channel; preserve channels by sigma last=0
    sigma = (1.5, 1.5, 0)
    mu1 = gaussian_filter(img1, sigma=sigma, mode="reflect")
    mu2 = gaussian_filter(img2, sigma=sigma, mode="reflect")
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = gaussian_filter(img1 * img1, sigma=sigma, mode="reflect") - mu1_sq
    sigma2_sq = gaussian_filter(img2 * img2, sigma=sigma, mode="reflect") - mu2_sq
    sigma12 = gaussian_filter(img1 * img2, sigma=sigma, mode="reflect") - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    # Average spatially and across channels
    return float(ssim_map.mean())


def psnr_skimage(img1: np.ndarray, img2: np.ndarray) -> float:
    return float(skimage_psnr(img1, img2, data_range=1.0))


def ssim_skimage(img1: np.ndarray, img2: np.ndarray) -> float:
    # skimage expects channel_axis for multi-channel
    channel_axis = -1 if img1.ndim == 3 else None
    return float(skimage_ssim(img1, img2, data_range=1.0, channel_axis=channel_axis, gaussian_weights=True, sigma=1.5))


def match_pred_gt(
    pred_dir: Path, gt_dir: Path, matching: str = "stem"
) -> List[Tuple[Path, Path]]:
    if not pred_dir.exists() or not any(pred_dir.iterdir()):
        return []
    gt_index = build_gt_index(gt_dir, matching)
    pairs: List[Tuple[Path, Path]] = []
    for p in pred_dir.iterdir():
        if p.name.startswith(".") or not p.is_file():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            continue
        gt = gt_index.get(pred_key_for_path(p, matching))
        if gt is None:
            logging.warning("GT not found for: %s", p.name)
            continue
        pairs.append((p, gt))
    return pairs


def resize_to_gt_bicubic(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    gh, gw = gt.shape[:2]
    x = np.clip(pred, 0.0, 1.0)
    # Ensure channel dim presence
    if x.ndim == 2:
        arr8 = (x * 255.0 + 0.5).astype(np.uint8)
        im = Image.fromarray(arr8, mode="L")
        im_r = im.resize((gw, gh), resample=Image.BICUBIC)
        y = np.asarray(im_r).astype(np.float64) / 255.0
        return y[..., None]
    if x.ndim == 3 and x.shape[2] == 1:
        arr8 = (x[..., 0] * 255.0 + 0.5).astype(np.uint8)
        im = Image.fromarray(arr8, mode="L")
        im_r = im.resize((gw, gh), resample=Image.BICUBIC)
        y = np.asarray(im_r).astype(np.float64) / 255.0
        return y[..., None]
    # assume 3+ channels -> take first 3 as RGB
    arr8 = (x[..., :3] * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(arr8, mode="RGB")
    im_r = im.resize((gw, gh), resample=Image.BICUBIC)
    y = np.asarray(im_r).astype(np.float64) / 255.0
    return y


def eval_pair(
    pred_path: Path,
    gt_path: Path,
    *,
    colorspace: str = "rgb",
    on_mismatch: str = "skip",
    metric_impl: str = "manual",
    lpips_model=None,
    lpips_device=None,
) -> Tuple[Optional[float], Optional[float], Optional[str], Optional[float]]:
    try:
        pred = load_image_float01(pred_path)
        gt = load_image_float01(gt_path)
        if pred.shape[:2] != gt.shape[:2]:
            ph, pw = pred.shape[:2]
            gh, gw = gt.shape[:2]
            if on_mismatch == "resize_to_gt":
                pred_c = resize_to_gt_bicubic(pred, gt)
                if pred_c.shape[:2] != gt.shape[:2]:
                    return None, None, f"size_mismatch_after_resize: pred=({ph},{pw}) gt=({gh},{gw}) compared=({pred_c.shape[0]},{pred_c.shape[1]})"
                pred = pred_c
                note = f"resize_to_gt_bicubic: pred=({ph},{pw}) gt=({gh},{gw}) compared=({gh},{gw})"
            else:
                return None, None, f"skip_size_mismatch: pred=({ph},{pw}) gt=({gh},{gw})"
        else:
            note = None
        if colorspace == "y":
            pred = to_luma_bt601_rgb01(pred)
            gt = to_luma_bt601_rgb01(gt)
        # Ensure channel compatibility
        if pred.ndim == 2:
            pred = pred[..., None]
        if gt.ndim == 2:
            gt = gt[..., None]
        if metric_impl == "skimage":
            ssim_val = ssim_skimage(pred, gt)
            psnr_val = psnr_skimage(pred, gt)
        else:
            ssim_val = ssim(pred, gt)
            psnr_val = psnr(pred, gt)
        lpips_val = None
        if lpips_model is not None:
            # LPIPS expects [-1,1] and 3ch
            def to_tensor(img):
                x = img
                if x.shape[-1] == 1:
                    x = np.repeat(x, 3, axis=2)
                t = torch.from_numpy(x).permute(2,0,1).unsqueeze(0).float()
                t = t * 2.0 - 1.0
                return t.to(lpips_device)
            t_pred = to_tensor(pred)
            t_gt = to_tensor(gt)
            lpips_val = float(lpips_model(t_pred, t_gt).detach().cpu().item())
        return ssim_val, psnr_val, note, lpips_val
    except Exception as e:
        return None, None, f"error: {type(e).__name__}: {e}", None


def main():
    ap = argparse.ArgumentParser(description="Evaluate SSIM/PSNR for LLIE outputs vs GT.")
    ap.add_argument("--exp_root", type=Path, default=Path("../exp_result"))
    ap.add_argument("--dataset_root", type=Path, default=Path("../dataset"))
    ap.add_argument(
        "--datasets",
        nargs="*",
        default=[
            "LOLv1-eval-low",
            "LOLv2-eval-Real_captured-Low",
            "LOLv2-eval-Synthetic-Low",
        ],
        help="Datasets(tags) under each model to evaluate.",
    )
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--model_aliases", type=Path, default=Path("../docs/model_aliases.yaml"))
    ap.add_argument("--dataset_registry", type=Path, default=Path("../docs/dataset_registry.yaml"))
    ap.add_argument("--out_csv", type=Path, default=Path("out/metrics_summary.csv"))
    ap.add_argument("--per_image_csv", type=Path, default=Path("out/metrics_per_image.csv"))
    ap.add_argument("--out_md", type=Path, default=Path("out/metrics_report.md"))
    ap.add_argument("--log_dir", type=Path, default=Path("out"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--colorspace", choices=["rgb", "y"], default="rgb")
    ap.add_argument("--on_mismatch", choices=["resize_to_gt", "skip"], default="resize_to_gt")
    ap.add_argument(
        "--metric_impl",
        choices=["manual", "skimage"],
        default="skimage",
        help="Use manual SSIM/PSNR or skimage.metrics implementations (gaussian_weights=True, sigma=1.5).",
    )
    ap.add_argument(
        "--lpips",
        action="store_true",
        help="Compute LPIPS (alex backbone). Uses CUDA if available.",
    )
    ap.add_argument(
        "--drop_file_cache",
        action="store_true",
        help=f"Advise the OS to drop decoded image pages from file cache after reads. Equivalent to {DROP_FILE_CACHE_ENV}=1.",
    )
    args = ap.parse_args()
    if args.drop_file_cache:
        os.environ[DROP_FILE_CACHE_ENV] = "1"

    out_dir = args.out_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = setup_logger(args.log_dir)
    logging.info("exp_root=%s", args.exp_root)
    logging.info("dataset_root=%s", args.dataset_root)
    logging.info("log=%s", log_path)
    logging.info("drop_file_cache=%s", drop_file_cache_requested())

    aliases, excluded_models = load_model_aliases(args.model_aliases)
    registry_entries = load_dataset_entries(args.dataset_registry)
    dataset_gt_map = dict(DATASET_GT_MAP)
    dataset_matching = {tag: "stem" for tag in DATASET_GT_MAP}
    for tag, cfg in registry_entries.items():
        if cfg.get("eval") != "full_reference" or not cfg.get("gt"):
            continue
        gt_path = Path(str(cfg["gt"]))
        if gt_path.parts and gt_path.parts[0] == "dataset":
            gt_rel = str(Path(*gt_path.parts[1:]))
        else:
            gt_rel = str(gt_path)
        dataset_gt_map[tag] = gt_rel
        dataset_matching[tag] = str(cfg.get("matching", "stem"))

    models = list_models(args.exp_root, args.models, excluded_models)
    # filter to models which contain at least one of the dataset tags
    logging.info("found models: %s", ", ".join(models))

    per_image_rows: List[Tuple[str, str, str, Optional[float], Optional[float], Optional[str], Optional[float]]] = []
    summary_rows: List[Tuple[str, str, int, float, float, float, float, Optional[float], Optional[float]]] = []

    lpips_model = None
    lpips_device = None
    if args.lpips:
        import lpips as lpips_lib
        lpips_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        lpips_model = lpips_lib.LPIPS(net="alex").to(lpips_device)
        lpips_model.eval()

    for model in models:
        model_dir = args.exp_root / model
        if not model_dir.is_dir():
            continue
        # evaluate only datasets we know how to map to GT
        for ds in args.datasets:
            if ds not in dataset_gt_map:
                logging.info("skip dataset(tag) not in GT map: %s", ds)
                continue
            pred_dir = model_dir / ds
            gt_rel = dataset_gt_map[ds]
            gt_dir = args.dataset_root / gt_rel
            matching = dataset_matching.get(ds, "stem")
            if not pred_dir.exists():
                logging.info("pred dir missing: %s", pred_dir)
                continue
            if not gt_dir.exists():
                logging.warning("GT dir missing: %s", gt_dir)
                continue
            pairs = match_pred_gt(pred_dir, gt_dir, matching)
            if not pairs:
                logging.info("no pairs for %s / %s", model, ds)
                continue
            logging.info("evaluating %s / %s on %d pairs", model, ds, len(pairs))

            def _task(pair):
                pred_p, gt_p = pair
                ssim_v, psnr_v, err, lpips_v = eval_pair(
                    pred_p,
                    gt_p,
                    colorspace=args.colorspace,
                    on_mismatch=args.on_mismatch,
                    metric_impl=args.metric_impl,
                    lpips_model=lpips_model,
                    lpips_device=lpips_device,
                )
                return pred_p.name, ssim_v, psnr_v, err, lpips_v

            with futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for name, ssim_v, psnr_v, err, lpips_v in ex.map(_task, pairs):
                    per_image_rows.append((model, display_name(model, aliases), ds, name, ssim_v, psnr_v, err, lpips_v))

    # write per-image CSV
    with open(args.per_image_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "model_display", "dataset", "filename", "ssim", "psnr", "note", "lpips"])
        for row in per_image_rows:
            w.writerow(row)
    logging.info("wrote per-image: %s", args.per_image_csv)

    # aggregate summary
    from collections import defaultdict
    agg_ssim_psnr: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    agg_lpips: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for model, _model_display, ds, name, ssim_v, psnr_v, err, lpips_v in per_image_rows:
        if ssim_v is None or psnr_v is None:
            continue
        agg_ssim_psnr[(model, ds)].append((ssim_v, psnr_v))
        if lpips_v is not None:
            agg_lpips[(model, ds)].append(lpips_v)
    for (model, ds), vals in sorted(agg_ssim_psnr.items()):
        ssim_vals = np.array([v[0] for v in vals], dtype=np.float64)
        psnr_vals = np.array([v[1] for v in vals], dtype=np.float64)
        n = int(len(vals))
        lpips_vals = agg_lpips.get((model, ds))
        if lpips_vals:
            lpips_arr = np.array(lpips_vals, dtype=np.float64)
            lpips_mean = float(lpips_arr.mean())
            lpips_std = float(lpips_arr.std(ddof=0))
        else:
            lpips_mean = None
            lpips_std = None
        summary_rows.append(
            (
                model,
                display_name(model, aliases),
                ds,
                n,
                float(ssim_vals.mean()),
                float(ssim_vals.std(ddof=0)),
                float(psnr_vals.mean()),
                float(psnr_vals.std(ddof=0)),
                lpips_mean,
                lpips_std,
            )
        )

    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "model_display", "dataset", "n", "ssim_mean", "ssim_std", "psnr_mean", "psnr_std", "lpips_mean", "lpips_std"])
        for row in summary_rows:
            w.writerow(row)
    logging.info("wrote summary: %s", args.out_csv)

    # markdown report (comparison table + mismatch appendix)
    # Build a table with rows=models and columns per dataset: SSIM(mean) and PSNR(mean)
    # Example header: | Model | LOLv1-eval-low SSIM | LOLv1-eval-low PSNR | ... |
    ds_order = [
        ds for ds in args.datasets if ds in DATASET_GT_MAP
    ]
    # Map for quick lookup
    sum_map = {}
    for (m, _md, d, n, sm, _ss, pm, _ps, lp_m, lp_s) in summary_rows:
        sum_map[(m, d)] = (n, sm, pm, lp_m, lp_s)
    lines = []
    header_cells = ["Model"]
    for ds in ds_order:
        header_cells.append(f"{ds} SSIM↑")
        header_cells.append(f"{ds} PSNR↑ [dB]")
        header_cells.append(f"{ds} LPIPS↓")
    header = "| " + " | ".join(header_cells) + " |"
    sep = "| " + " | ".join(["---"] * len(header_cells)) + " |"
    lines.append(header)
    lines.append(sep)
    for model in sorted({m for (m, _d) in {k for k in sum_map.keys()}}):
        row = [display_name(model, aliases)]
        for ds in ds_order:
            tup = sum_map.get((model, ds))
            if tup is None or tup[0] == 0:
                row += ["-", "-", "-"]
            else:
                _, ssim_mean, psnr_mean, lpips_mean, lpips_std = tup
                row.append(f"{ssim_mean:.4f}")
                row.append(f"{psnr_mean:.2f}")
                if lpips_mean is None:
                    row.append("-")
                else:
                    row.append(f"{lpips_mean:.4f}")
        lines.append("| " + " | ".join(row) + " |")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    # Collect mismatch details
    mismatch_rows = []  # model, dataset, filename, gt_size, pred_size, compared_size, method
    for model, _model_display, ds, name, ssim_v, psnr_v, note, lpips_v in per_image_rows:
        if note is None:
            continue
        method = None
        gt_size = pred_size = compared_size = "-"
        if note.startswith("skip_size_mismatch"):
            method = "skip"
            # parse sizes
            # format: skip_size_mismatch: pred=(ph,pw) gt=(gh,gw)
            try:
                import re
                m_pred = re.search(r"pred=\((\d+),(\d+)\)", note)
                m_gt = re.search(r"gt=\((\d+),(\d+)\)", note)
                if m_pred:
                    pred_size = f"{m_pred.group(1)}x{m_pred.group(2)}"
                if m_gt:
                    gt_size = f"{m_gt.group(1)}x{m_gt.group(2)}"
            except Exception:
                pass
        elif note.startswith("resize_to_gt_bicubic"):
            method = "resize_to_gt_bicubic"
            try:
                import re
                m_pred = re.search(r"pred=\((\d+),(\d+)\)", note)
                m_gt = re.search(r"gt=\((\d+),(\d+)\)", note)
                m_cmp = re.search(r"compared=\((\d+),(\d+)\)", note)
                if m_pred:
                    pred_size = f"{m_pred.group(1)}x{m_pred.group(2)}"
                if m_gt:
                    gt_size = f"{m_gt.group(1)}x{m_gt.group(2)}"
                if m_cmp:
                    compared_size = f"{m_cmp.group(1)}x{m_cmp.group(2)}"
            except Exception:
                pass
        elif note.startswith("size_mismatch_after_resize"):
            method = "resize_to_gt_failed"
            try:
                import re
                m_pred = re.search(r"pred=\((\d+),(\d+)\)", note)
                m_gt = re.search(r"gt=\((\d+),(\d+)\)", note)
                m_cmp = re.search(r"compared=\((\d+),(\d+)\)", note)
                if m_pred:
                    pred_size = f"{m_pred.group(1)}x{m_pred.group(2)}"
                if m_gt:
                    gt_size = f"{m_gt.group(1)}x{m_gt.group(2)}"
                if m_cmp:
                    compared_size = f"{m_cmp.group(1)}x{m_cmp.group(2)}"
            except Exception:
                pass
        if method:
            mismatch_rows.append((display_name(model, aliases), ds, name, gt_size, pred_size, compared_size, method))

    if mismatch_rows:
        lines.append("")
        lines.append("### Size Mismatch Details")
        lines.append("| Model | Dataset | Filename | GT Size | Pred Size | Compared Size | Method |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in mismatch_rows:
            lines.append("| " + " | ".join(r) + " |")
    else:
        lines.append("")
        lines.append("_No size mismatches observed._")

    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    logging.info("wrote markdown: %s", args.out_md)

    # final console report (top-lines)
    logging.info("Summary (first 12 rows):")
    for row in summary_rows[:12]:
        logging.info("%s", row)


if __name__ == "__main__":
    main()
