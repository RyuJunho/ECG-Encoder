#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from basicsr.models import create_model  # noqa: E402
from basicsr.utils.options import parse  # noqa: E402


IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

VARIANTS = {
    "LOLv1": {
        "opt": "Options/RetinexFormer_LOL_v1.yml",
        "weights": "pretrained_weights/LOL_v1.pth",
        "result_key": "Retinexformer_LOLv1",
    },
    "LOLv2-real": {
        "opt": "Options/RetinexFormer_LOL_v2_real.yml",
        "weights": "pretrained_weights/LOL_v2_real.pth",
        "result_key": "Retinexformer_LOLv2-real",
    },
    "LOLv2-syn": {
        "opt": "Options/RetinexFormer_LOL_v2_synthetic.yml",
        "weights": "pretrained_weights/LOL_v2_synthetic.pth",
        "result_key": "Retinexformer_LOLv2-syn",
    },
}

RESULT_ONLY_FIELDS = [
    "row_key",
    "model",
    "model_display",
    "dataset",
    "filename",
    "input_path",
    "gt_path",
    "gt_filename",
    "psnr",
    "ssim",
    "lpips",
    "niqe",
    "musiq",
    "clipiqa",
    "status",
    "note",
    "tiled",
    "tile_size",
    "tile_overlap",
    "elapsed_sec",
]


@dataclass(frozen=True)
class Row:
    input_path: Path
    dataset_tag: str
    output_path: Path
    gt_path: Path | None = None
    gt_filename: str = ""


def iter_images(path: Path) -> Iterable[Path]:
    for item in sorted(path.iterdir()):
        if item.name.startswith("."):
            continue
        if item.is_file() and item.suffix.lower() in IMG_EXTS:
            yield item


def read_manifest(path: Path) -> list[Row]:
    rows: list[Row] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            try:
                rows.append(
                    Row(
                        input_path=Path(item["input_path"]),
                        dataset_tag=str(item["dataset_tag"]),
                        output_path=Path(item.get("output_path") or "."),
                        gt_path=Path(item["gt_path"]) if item.get("gt_path") else None,
                        gt_filename=str(item.get("gt_filename", "")),
                    )
                )
            except KeyError as exc:
                raise SystemExit(f"{path}:{line_no}: missing manifest key {exc}") from exc
    return rows


def rows_from_dir(input_dir: Path, out_dir: Path) -> list[Row]:
    return [
        Row(input_path=p, dataset_tag=input_dir.name, output_path=out_dir / p.name)
        for p in iter_images(input_dir)
    ]


def load_image(path: Path) -> tuple[torch.Tensor, tuple[int, int]]:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return tensor, (height, width)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    arr = np.rint(arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def pad_batch(batch: torch.Tensor, factor: int = 4) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = batch.shape
    pad_h = (factor - h % factor) % factor
    pad_w = (factor - w % factor) % factor
    if pad_h or pad_w:
        batch = F.pad(batch, (0, pad_w, 0, pad_h), "reflect")
    return batch, pad_h, pad_w


def load_model(variant: str, device: str) -> torch.nn.Module:
    spec = VARIANTS[variant]
    opt_path = ROOT / spec["opt"]
    weights_path = ROOT / spec["weights"]
    if not weights_path.exists():
        raise SystemExit(f"Missing weights: {weights_path}")

    opt = parse(str(opt_path), is_train=False)
    opt["dist"] = False
    opt["num_gpu"] = 0 if device == "cpu" else 1
    model = create_model(opt).net_g

    checkpoint = torch.load(weights_path, map_location=device)
    state = checkpoint.get("params", checkpoint)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        stripped = {
            key.removeprefix("module."): value
            for key, value in state.items()
        }
        model.load_state_dict(stripped, strict=True)

    model.to(device)
    model.eval()
    print(f"[load] variant={variant} weights={weights_path}", flush=True)
    return model


def same_size_batches(
    rows: list[Row],
    batch_size: int,
    max_batch_size: int | None = None,
    pixel_budget: int | None = None,
) -> Iterable[list[Row]]:
    buckets: dict[tuple[int, int], list[Row]] = {}
    for row in rows:
        with Image.open(row.input_path) as img:
            size = img.size
        buckets.setdefault(size, []).append(row)
    for (width, height), bucket in buckets.items():
        bucket_batch_size = batch_size
        if pixel_budget is not None:
            candidate = max(1, pixel_budget // max(1, width * height))
            bucket_batch_size = min(max_batch_size or batch_size, max(batch_size, candidate))
        for index in range(0, len(bucket), bucket_batch_size):
            yield bucket[index:index + bucket_batch_size]


def infer_batch(model: torch.nn.Module, rows: list[Row], device: str) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    sizes: list[tuple[int, int]] = []
    for row in rows:
        tensor, size = load_image(row.input_path)
        tensors.append(tensor)
        sizes.append(size)

    batch = torch.stack(tensors, dim=0).to(device)
    batch, pad_h, pad_w = pad_batch(batch)
    with torch.inference_mode():
        if batch.shape[2] < 3000 and batch.shape[3] < 3000:
            output = model(batch)
        else:
            odd = model(batch[:, :, :, 1::2])
            even = model(batch[:, :, :, 0::2])
            output = torch.zeros_like(batch)
            output[:, :, :, 1::2] = odd
            output[:, :, :, 0::2] = even
    if pad_h:
        output = output[:, :, :-pad_h, :]
    if pad_w:
        output = output[:, :, :, :-pad_w]
    return [output[i, :, :h, :w] for i, (h, w) in enumerate(sizes)]


def tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if tile_size <= 0:
        raise ValueError("--tile-size must be positive")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("--tile-overlap must be >= 0 and smaller than --tile-size")
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, step))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def infer_tile(
    model: torch.nn.Module,
    tile: torch.Tensor,
    device: str,
) -> torch.Tensor:
    return infer_tiles(model, [tile], device)[0]


def infer_tiles(
    model: torch.nn.Module,
    tiles: list[torch.Tensor],
    device: str,
) -> list[torch.Tensor]:
    if not tiles:
        return []
    if len(tiles) > 1 and len({tuple(tile.shape) for tile in tiles}) != 1:
        outputs: list[torch.Tensor] = []
        for tile in tiles:
            outputs.extend(infer_tiles(model, [tile], device))
        return outputs
    sizes = [tile.shape[-2:] for tile in tiles]
    batch = torch.stack(tiles, dim=0).to(device)
    batch, pad_h, pad_w = pad_batch(batch)
    try:
        with torch.inference_mode():
            output = model(batch)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or len(tiles) == 1:
            cleanup_cuda(device)
            raise
        cleanup_cuda(device)
        mid = len(tiles) // 2
        print(f"[tile-oom] split tile batch {len(tiles)} -> {mid}+{len(tiles) - mid}", flush=True)
        return infer_tiles(model, tiles[:mid], device) + infer_tiles(model, tiles[mid:], device)
    if pad_h:
        output = output[:, :, :-pad_h, :]
    if pad_w:
        output = output[:, :, :, :-pad_w]
    return [
        output[idx, :, :height, :width].detach().cpu()
        for idx, (height, width) in enumerate(sizes)
    ]


def infer_tiled_row(
    model: torch.nn.Module,
    row: Row,
    device: str,
    tile_size: int,
    overlap: int,
    tile_batch_size: int = 1,
) -> torch.Tensor:
    tensor, (height, width) = load_image(row.input_path)
    accum = torch.zeros((3, height, width), dtype=torch.float32)
    weight = torch.zeros((1, height, width), dtype=torch.float32)
    y_starts = tile_starts(height, tile_size, overlap)
    x_starts = tile_starts(width, tile_size, overlap)
    total = len(y_starts) * len(x_starts)
    index = 0
    groups: dict[tuple[int, int], list[tuple[int, int, int, int, int, torch.Tensor]]] = {}
    for y0 in y_starts:
        y1 = min(y0 + tile_size, height)
        for x0 in x_starts:
            x1 = min(x0 + tile_size, width)
            index += 1
            tile = tensor[:, y0:y1, x0:x1]
            groups.setdefault(tuple(tile.shape[-2:]), []).append((index, y0, y1, x0, x1, tile))
    batch_size = max(1, tile_batch_size)
    for group in groups.values():
        for offset in range(0, len(group), batch_size):
            batch_items = group[offset:offset + batch_size]
            outputs = infer_tiles(model, [item[5] for item in batch_items], device)
            for (tile_index, y0, y1, x0, x1, _), output in zip(batch_items, outputs):
                accum[:, y0:y1, x0:x1] += output
                weight[:, y0:y1, x0:x1] += 1.0
            print(
                f"[tile-batch] {row.input_path.name} "
                f"{batch_items[0][0]}-{batch_items[-1][0]}/{total} "
                f"batch={len(batch_items)}",
                flush=True,
            )
            cleanup_cuda(device)
    return accum / weight.clamp_min(1.0)


def load_rgb_float01(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"))
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / np.float32(255.0)
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / np.float32(65535.0)
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def output_to_numpy(output: torch.Tensor) -> np.ndarray:
    return output.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float32)


def load_done_keys(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {str(row.get("row_key", "")) for row in csv.DictReader(f) if row.get("row_key")}


def result_row_key(model_key: str, row: Row) -> str:
    return f"{model_key}\t{row.dataset_tag}\t{row.input_path.name}"


def load_policy_metrics(device: str):
    try:
        import packaging  # type: ignore
        import packaging.version  # type: ignore
        import pkg_resources  # type: ignore
        if not hasattr(pkg_resources, "packaging"):
            pkg_resources.packaging = packaging
        import pyiqa  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Result-only LSD metrics require pyiqa in this model .venv. "
            "Install with: uv pip install --python .venv/bin/python pyiqa lpips"
        ) from exc
    return {
        "lpips": pyiqa.create_metric("lpips", device=device).eval(),
        "niqe": pyiqa.create_metric("niqe", device=device).eval(),
        "musiq": pyiqa.create_metric("musiq", device=device).eval(),
        "clipiqa": pyiqa.create_metric("clipiqa", device=device).eval(),
    }


def compute_result_metrics(
    output: torch.Tensor,
    row: Row,
    metrics,
    device: str,
) -> dict[str, float | str]:
    values: dict[str, float | str] = {"psnr": "", "ssim": "", "lpips": ""}
    pred_np = output_to_numpy(output)
    pred_tensor = output.detach().clamp(0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        for metric_name in ("niqe", "musiq", "clipiqa"):
            score = metrics[metric_name](pred_tensor)
            values[metric_name] = float(score.item() if isinstance(score, torch.Tensor) else score)
    if row.gt_path is not None:
        gt_np = load_rgb_float01(row.gt_path)
        if pred_np.shape[:2] != gt_np.shape[:2]:
            ph, pw = pred_np.shape[:2]
            gh, gw = gt_np.shape[:2]
            raise ValueError(f"size_mismatch pred={pw}x{ph} gt={gw}x{gh}")
        values["ssim"] = float(
            structural_similarity(
                pred_np,
                gt_np,
                data_range=1.0,
                channel_axis=-1,
                gaussian_weights=True,
                sigma=1.5,
            )
        )
        values["psnr"] = float(peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0))
        gt_tensor = torch.from_numpy(gt_np).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            score = metrics["lpips"](pred_tensor, gt_tensor)
        values["lpips"] = float(score.item() if isinstance(score, torch.Tensor) else score)
    return values


def run_result_only_rows(
    model: torch.nn.Module,
    rows: list[Row],
    device: str,
    metrics_csv: Path,
    skip_existing: bool,
    tiled: bool,
    tile_size: int,
    tile_overlap: int,
    tile_batch_size: int,
    model_key: str,
    model_display: str,
) -> int:
    done_keys = load_done_keys(metrics_csv) if skip_existing else set()
    metrics = load_policy_metrics(device)
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = metrics_csv.exists() and metrics_csv.stat().st_size > 0
    processed = 0
    with metrics_csv.open("a" if exists else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_ONLY_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for row in rows:
            key = result_row_key(model_key, row)
            if key in done_keys:
                continue
            start = time.time()
            out = {
                "row_key": key,
                "model": model_key,
                "model_display": model_display,
                "dataset": row.dataset_tag,
                "filename": row.input_path.name,
                "input_path": str(row.input_path),
                "gt_path": "" if row.gt_path is None else str(row.gt_path),
                "gt_filename": row.gt_filename,
                "psnr": "",
                "ssim": "",
                "lpips": "",
                "niqe": "",
                "musiq": "",
                "clipiqa": "",
                "status": "ok",
                "note": "",
                "tiled": int(tiled),
                "tile_size": tile_size,
                "tile_overlap": tile_overlap,
                "elapsed_sec": "",
            }
            try:
                if tiled:
                    output = infer_tiled_row(model, row, device, tile_size, tile_overlap, tile_batch_size)
                else:
                    output = infer_batch(model, [row], device)[0]
                out.update(compute_result_metrics(output, row, metrics, device))
            except Exception as exc:
                out["status"] = "error"
                out["note"] = f"{type(exc).__name__}: {exc}"
                cleanup_cuda(device)
            out["elapsed_sec"] = f"{time.time() - start:.6f}"
            writer.writerow(out)
            f.flush()
            done_keys.add(key)
            processed += 1
            print(f"[metric-done] {key} status={out['status']}", flush=True)
            cleanup_cuda(device)
    return processed


def cleanup_cuda(device: str) -> None:
    if device != "cpu":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def calibrate(
    model: torch.nn.Module,
    rows: list[Row],
    candidates: list[int],
    device: str,
) -> dict[str, object]:
    if not rows:
        return {
            "selected_batch_size": 1,
            "sample_pixels": 0,
            "pixel_budget": 0,
            "results": [],
        }
    sample_row = max(rows, key=row_pixels)
    results: list[dict[str, object]] = []
    selected = 1
    for candidate in candidates:
        trial_rows = [sample_row] * candidate
        start = time.perf_counter()
        try:
            infer_batch(model, trial_rows, device)
            if device != "cpu":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            results.append({"batch_size": candidate, "ok": True, "seconds": seconds})
            selected = candidate
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if device != "cpu":
                torch.cuda.empty_cache()
            results.append({"batch_size": candidate, "ok": False, "error": "oom"})
    return {
        "selected_batch_size": selected,
        "sample_pixels": row_pixels(sample_row),
        "pixel_budget": selected * row_pixels(sample_row),
        "results": results,
    }


def row_pixels(row: Row) -> int:
    with Image.open(row.input_path) as img:
        width, height = img.size
    return width * height


def run_rows(
    model: torch.nn.Module,
    rows: list[Row],
    device: str,
    batch_size: int,
    skip_existing: bool,
    max_batch_size: int | None,
    pixel_budget: int | None,
    tiled: bool,
    tile_size: int,
    tile_overlap: int,
) -> int:
    done = 0
    if tiled:
        for row in rows:
            if skip_existing and row.output_path.exists():
                continue
            done += run_active_rows(
                model,
                [row],
                device,
                tiled=True,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
            )
        return done

    for batch_rows in same_size_batches(rows, batch_size, max_batch_size, pixel_budget):
        active = [
            row for row in batch_rows
            if not (skip_existing and row.output_path.exists())
        ]
        if not active:
            continue
        done += run_active_rows(
            model,
            active,
            device,
            tiled=False,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
        )
    return done


def run_active_rows(
    model: torch.nn.Module,
    rows: list[Row],
    device: str,
    tiled: bool,
    tile_size: int,
    tile_overlap: int,
) -> int:
    try:
        if tiled:
            outputs = [
                infer_tiled_row(model, row, device, tile_size, tile_overlap)
                for row in rows
            ]
        else:
            outputs = infer_batch(model, rows, device)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or len(rows) == 1:
            cleanup_cuda(device)
            raise
        cleanup_cuda(device)
        mid = len(rows) // 2
        print(f"[oom] split batch {len(rows)} -> {mid}+{len(rows) - mid}", flush=True)
        return (
            run_active_rows(
                model,
                rows[:mid],
                device,
                tiled,
                tile_size,
                tile_overlap,
            )
            + run_active_rows(
                model,
                rows[mid:],
                device,
                tiled,
                tile_size,
                tile_overlap,
            )
        )

    done = 0
    for row, output in zip(rows, outputs):
        row.output_path.parent.mkdir(parents=True, exist_ok=True)
        tensor_to_image(output).save(row.output_path)
        done += 1
        print(f"[done] {row.input_path} -> {row.output_path}", flush=True)
    cleanup_cuda(device)
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retinexformer benchmark runner")
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input_dir", type=Path)
    parser.add_argument("--out_dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--skip_existing", "--skip-existing", action="store_true")
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--batch-candidates", nargs="+", type=int, default=[8, 4, 2, 1])
    parser.add_argument("--max-batch-size", type=int)
    parser.add_argument("--pixel-budget", type=int)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--tile-size", type=int, default=768)
    parser.add_argument("--tile-overlap", type=int, default=96)
    parser.add_argument("--tile-batch-size", type=int, default=1)
    parser.add_argument("--result-only-metrics-csv", type=Path)
    parser.add_argument("--model-key")
    parser.add_argument("--model-display")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--calibration-output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")

    if args.manifest:
        rows = read_manifest(args.manifest)
    elif args.input_dir and args.out_dir:
        rows = rows_from_dir(args.input_dir, args.out_dir)
    else:
        raise SystemExit("Use either --manifest or --input_dir with --out_dir")
    if not rows:
        print("[summary] processed=0 rows=0", flush=True)
        return 0

    model = load_model(args.variant, args.device)
    pixel_budget = args.pixel_budget
    if args.result_only_metrics_csv:
        if args.tiled and args.batch_size != "1":
            raise SystemExit("Use --batch-size 1 when --tiled result-only metrics are enabled")
        model_key = args.model_key or VARIANTS[args.variant]["result_key"]
        processed = run_result_only_rows(
            model,
            rows,
            args.device,
            args.result_only_metrics_csv,
            args.skip_existing,
            args.tiled,
            args.tile_size,
            args.tile_overlap,
            args.tile_batch_size,
            model_key,
            args.model_display or model_key,
        )
        print(f"[summary] metric_processed={processed} rows={len(rows)}", flush=True)
        return 0
    if args.tiled and (args.batch_size == "auto" or args.calibrate_only):
        raise SystemExit("Use --batch-size 1 when --tiled is enabled")
    if args.batch_size == "auto" or args.calibrate_only:
        calibration = calibrate(model, rows, args.batch_candidates, args.device)
        selected = int(calibration["selected_batch_size"])
        pixel_budget = int(calibration["pixel_budget"])
        if args.calibration_output:
            args.calibration_output.parent.mkdir(parents=True, exist_ok=True)
            args.calibration_output.write_text(
                json.dumps(calibration, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        print(f"[calibration] batch_size={selected}", flush=True)
        if args.calibrate_only:
            return 0
    else:
        selected = int(args.batch_size)

    max_batch_size = args.max_batch_size or max(args.batch_candidates)
    processed = run_rows(
        model,
        rows,
        args.device,
        selected,
        args.skip_existing,
        max_batch_size,
        pixel_budget,
        args.tiled,
        args.tile_size,
        args.tile_overlap,
    )
    print(f"[summary] processed={processed} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
