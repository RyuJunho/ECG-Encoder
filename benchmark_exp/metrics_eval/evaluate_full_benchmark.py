#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from benchmark_registry import (
    display_name,
    gt_key_for_path,
    load_dataset_entries,
    load_jsonish_yaml,
    pred_key_for_path,
)


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NOREF_METRICS = (("niqe", "niqe_matlab"), ("piqe", "piqe"), ("brisque", "brisque_matlab"))
MSEC_EXPERTS = ("A", "B", "C", "D", "E")
MSEC_EXPERT_DIRS = {
    "A": "dataset/MSEC/expert_a_testing_set",
    "B": "dataset/MSEC/expert_b_testing_set",
    "C": "dataset/MSEC/expert_c_testing_set",
    "D": "dataset/MSEC/expert_d_testing_set",
    "E": "dataset/MSEC/expert_e_testing_set",
}
NOREF_FIELDS = [
    "model",
    "model_display",
    "dataset",
    "filename",
    "pred_path",
    "niqe",
    "piqe",
    "brisque",
    "status",
    "note",
]
PAIR_CHECKPOINT_FIELDS = [
    "group_key",
    "model",
    "model_display",
    "dataset",
    "filename",
    "expert",
    "pred_path",
    "gt_path",
    "gt_filename",
    "ssim",
    "psnr",
    "status",
    "note",
]
DROP_FILE_CACHE_ENV = "METRICS_EVAL_DROP_FILE_CACHE"


def drop_file_cache_requested() -> bool:
    return os.environ.get(DROP_FILE_CACHE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def advise_drop_file_cache(file_obj: Any) -> None:
    if not drop_file_cache_requested():
        return
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        os.posix_fadvise(file_obj.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError, ValueError):
        return


def repo_default(path: str) -> Path:
    return Path(__file__).resolve().parents[1] / path


def setup_logging(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for handler in (logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    return log_path


def image_files(directory: Path) -> list[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    return [
        p
        for p in sorted(directory.iterdir(), key=lambda x: x.name)
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXTS
    ]


def load_ready_models(model_aliases_path: Path, exp_root: Path, requested: Optional[Sequence[str]]) -> tuple[list[str], dict[str, str]]:
    data = load_jsonish_yaml(model_aliases_path)
    models_cfg = data.get("models", {})
    excluded = set(data.get("excluded_result_models", []))
    excluded.update({"DarkHRM_best", "DarkHRM_bf16"})
    aliases = {
        key: str(cfg.get("display_name", key))
        for key, cfg in models_cfg.items()
        if isinstance(cfg, Mapping)
    }
    evaluatable_statuses = {"ready", "result_only"}
    ready = [
        key
        for key, cfg in models_cfg.items()
        if isinstance(cfg, Mapping) and cfg.get("status") in evaluatable_statuses and key not in excluded
    ]
    if requested:
        wanted = set(requested)
        ready = [model for model in ready if model in wanted]
    return [model for model in ready if (exp_root / model).is_dir()], aliases


def split_datasets(entries: Mapping[str, Mapping[str, Any]], requested: Optional[Sequence[str]]) -> tuple[list[str], list[str], list[str]]:
    all_tags = [tag for tag in entries.keys() if not requested or tag in requested]
    unpaired = [tag for tag in all_tags if entries[tag].get("eval") == "no_reference"]
    paired = [tag for tag in all_tags if entries[tag].get("eval") == "full_reference"]
    msec = [tag for tag in paired if tag.startswith("MSEC-")]
    regular_paired = [tag for tag in paired if tag not in msec]
    return all_tags, unpaired, regular_paired + msec


def archive_existing_out(out_root: Path, timestamp: str) -> Optional[Path]:
    out_root.mkdir(parents=True, exist_ok=True)
    archive_dir = out_root / f"_archive_before_full_benchmark_{timestamp}"
    movable = [
        child
        for child in out_root.iterdir()
        if child.name != archive_dir.name and not child.name.startswith("_archive_before_full_benchmark_")
    ]
    if not movable:
        return None
    archive_dir.mkdir(parents=True, exist_ok=False)
    for child in movable:
        shutil.move(str(child), str(archive_dir / child.name))
    return archive_dir


def cuda_device_count() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        return 0
    if result.returncode != 0:
        return 0
    return len([line for line in result.stdout.splitlines() if line.strip()])


def resolve_dataset_path(dataset_root: Path, registry_path: str) -> Path:
    path = Path(registry_path)
    if path.parts and path.parts[0] == "dataset":
        return dataset_root / Path(*path.parts[1:])
    return dataset_root / path


def build_gt_index(gt_dir: Path, matching: str) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for gt_path in image_files(gt_dir):
        index[gt_key_for_path(gt_path, matching)] = gt_path
    return index


def load_rgb_float01(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        with Image.open(f) as img:
            arr = np.asarray(img.convert("RGB"))
        advise_drop_file_cache(f)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / np.float32(255.0)
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / np.float32(65535.0)
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def compare_arrays(pred: np.ndarray, gt: np.ndarray) -> tuple[Optional[float], Optional[float], str, str]:
    if pred.shape[:2] != gt.shape[:2]:
        ph, pw = pred.shape[:2]
        gh, gw = gt.shape[:2]
        return None, None, "size_mismatch", f"size_mismatch: pred={pw}x{ph} gt={gw}x{gh}"
    return (
        float(
            structural_similarity(
                pred,
                gt,
                data_range=1.0,
                channel_axis=-1,
                gaussian_weights=True,
                sigma=1.5,
            )
        ),
        float(peak_signal_noise_ratio(gt, pred, data_range=1.0)),
        "ok",
        "",
    )


def eval_pair_task(task: dict[str, str]) -> dict[str, Any]:
    row: dict[str, Any] = dict(task)
    row.update({"ssim": None, "psnr": None, "status": "ok", "note": ""})
    try:
        pred = load_rgb_float01(task["pred_path"])
        gt = load_rgb_float01(task["gt_path"])
        row["ssim"], row["psnr"], row["status"], row["note"] = compare_arrays(pred, gt)
    except Exception as exc:
        row.update({"status": "error", "note": f"{type(exc).__name__}: {exc}"})
    return row


def eval_pair_group_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        pred = load_rgb_float01(task["pred_path"])
    except Exception as exc:
        for gt_item in task["gt_items"]:
            row = {
                "model": task["model"],
                "model_display": task["model_display"],
                "dataset": task["dataset"],
                "filename": task["filename"],
                "group_key": task["group_key"],
                "expert": gt_item["expert"],
                "pred_path": task["pred_path"],
                "gt_path": gt_item["gt_path"],
                "gt_filename": gt_item["gt_filename"],
                "ssim": None,
                "psnr": None,
                "status": "error",
                "note": f"load_pred:{type(exc).__name__}: {exc}",
            }
            rows.append(row)
        return rows

    for gt_item in task["gt_items"]:
        row = {
            "model": task["model"],
            "model_display": task["model_display"],
            "dataset": task["dataset"],
            "filename": task["filename"],
            "group_key": task["group_key"],
            "expert": gt_item["expert"],
            "pred_path": task["pred_path"],
            "gt_path": gt_item["gt_path"],
            "gt_filename": gt_item["gt_filename"],
            "ssim": None,
            "psnr": None,
            "status": "ok",
            "note": "",
        }
        try:
            gt = load_rgb_float01(gt_item["gt_path"])
            row["ssim"], row["psnr"], row["status"], row["note"] = compare_arrays(pred, gt)
        except Exception as exc:
            row.update({"status": "error", "note": f"load_gt:{type(exc).__name__}: {exc}"})
        rows.append(row)
    return rows


def load_image_tensor(path: str):
    import torch

    with open(path, "rb") as f:
        with Image.open(f) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        advise_drop_file_cache(f)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def noref_worker(worker_id: int, device: str, rows: list[dict[str, str]], out_csv: str) -> None:
    import pyiqa
    import torch

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    metric_modules = {
        out_name: pyiqa.create_metric(pyiqa_name, device=device).eval()
        for out_name, pyiqa_name in NOREF_METRICS
    }
    done_paths: set[str] = set()
    out_path = Path(out_csv)
    if out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, newline="") as existing:
            for existing_row in csv.DictReader(existing):
                pred_path = existing_row.get("pred_path")
                if pred_path:
                    done_paths.add(pred_path)
    mode = "a" if done_paths else "w"
    with open(out_csv, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=NOREF_FIELDS)
        if not done_paths:
            writer.writeheader()
        if done_paths:
            logging.info("noref worker %s on %s resumed %d/%d images", worker_id, device, len(done_paths), len(rows))
        for idx, base_row in enumerate(rows, 1):
            if base_row["pred_path"] in done_paths:
                continue
            row: dict[str, Any] = dict(base_row)
            row.update({"niqe": None, "piqe": None, "brisque": None, "status": "ok", "note": ""})
            notes = []
            try:
                tensor = load_image_tensor(base_row["pred_path"]).to(device)
                with torch.no_grad():
                    for metric_name, metric in metric_modules.items():
                        try:
                            score = metric(tensor)
                            row[metric_name] = float(score.item() if isinstance(score, torch.Tensor) else score)
                        except Exception as exc:
                            notes.append(f"{metric_name}:{type(exc).__name__}: {exc}")
            except Exception as exc:
                row["status"] = "error"
                notes.append(f"load:{type(exc).__name__}: {exc}")
            if notes:
                row["status"] = "error"
                row["note"] = "; ".join(notes)
            writer.writerow(row)
            done_paths.add(base_row["pred_path"])
            if len(done_paths) % 200 == 0:
                logging.info("noref worker %s on %s processed %d/%d", worker_id, device, len(done_paths), len(rows))


def read_worker_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_pair_checkpoint(
    checkpoint_path: Path,
    expected_by_group: Mapping[str, int],
) -> tuple[list[dict[str, Any]], set[str]]:
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0:
        return [], set()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(checkpoint_path, newline="") as f:
        for row in csv.DictReader(f):
            group_key = str(row.get("group_key", ""))
            if group_key in expected_by_group:
                grouped[group_key].append(row)

    rows: list[dict[str, Any]] = []
    completed: set[str] = set()
    for group_key, group_rows in grouped.items():
        expected = expected_by_group[group_key]
        unique_rows = []
        seen: set[tuple[str, str]] = set()
        for row in group_rows:
            row_key = (str(row.get("expert", "")), str(row.get("gt_filename", "")))
            if row_key in seen:
                continue
            seen.add(row_key)
            unique_rows.append(row)
        if len(unique_rows) >= expected:
            completed.add(group_key)
            rows.extend(unique_rows[:expected])
    return rows, completed


def mean_std(values: Iterable[Any]) -> tuple[int, Optional[float], Optional[float]]:
    vals = [float(v) for v in values if v not in (None, "", "nan")]
    vals = [v for v in vals if math.isfinite(v)]
    if not vals:
        return 0, None, None
    arr = np.asarray(vals, dtype=np.float64)
    return len(vals), float(arr.mean()), float(arr.std(ddof=0))


def fmt(value: Any, digits: int = 4) -> str:
    if value in (None, ""):
        return "-"
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(value_f):
        return "-"
    return f"{value_f:.{digits}f}"


def write_csv(path: Path, rows: list[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def make_summary_rows(
    models: Sequence[str],
    datasets: Sequence[str],
    aliases: Mapping[str, str],
    pred_counts: Mapping[tuple[str, str], int],
    pair_rows: Sequence[Mapping[str, Any]],
    noref_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    pair_by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in pair_rows:
        if row.get("status") == "ok":
            pair_by_key[(str(row["model"]), str(row["dataset"]))].append(row)

    nr_by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in noref_rows:
        nr_by_key[(str(row["model"]), str(row["dataset"]))].append(row)

    summary_rows: list[dict[str, Any]] = []
    for model in models:
        for dataset in datasets:
            pairs = pair_by_key.get((model, dataset), [])
            nrs = nr_by_key.get((model, dataset), [])
            ssim_n, ssim_mean, ssim_std = mean_std(row.get("ssim") for row in pairs)
            psnr_n, psnr_mean, psnr_std = mean_std(row.get("psnr") for row in pairs)
            niqe_n, niqe_mean, niqe_std = mean_std(row.get("niqe") for row in nrs)
            piqe_n, piqe_mean, piqe_std = mean_std(row.get("piqe") for row in nrs)
            brisque_n, brisque_mean, brisque_std = mean_std(row.get("brisque") for row in nrs)
            summary_rows.append(
                {
                    "model": model,
                    "model_display": display_name(model, aliases),
                    "dataset": dataset,
                    "pred_images": pred_counts.get((model, dataset), 0),
                    "ssim_n": ssim_n,
                    "ssim_mean": ssim_mean,
                    "ssim_std": ssim_std,
                    "psnr_n": psnr_n,
                    "psnr_mean": psnr_mean,
                    "psnr_std": psnr_std,
                    "niqe_n": niqe_n,
                    "niqe_mean": niqe_mean,
                    "niqe_std": niqe_std,
                    "piqe_n": piqe_n,
                    "piqe_mean": piqe_mean,
                    "piqe_std": piqe_std,
                    "brisque_n": brisque_n,
                    "brisque_mean": brisque_mean,
                    "brisque_std": brisque_std,
                }
            )
    return summary_rows


def make_msec_expert_summary(pair_rows: Sequence[Mapping[str, Any]], aliases: Mapping[str, str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in pair_rows:
        if str(row.get("dataset", "")).startswith("MSEC-") and row.get("status") == "ok":
            grouped[(str(row["model"]), str(row["dataset"]), str(row["expert"]))].append(row)
    output: list[dict[str, Any]] = []
    for (model, dataset, expert), rows in sorted(grouped.items()):
        ssim_n, ssim_mean, ssim_std = mean_std(row.get("ssim") for row in rows)
        psnr_n, psnr_mean, psnr_std = mean_std(row.get("psnr") for row in rows)
        output.append(
            {
                "model": model,
                "model_display": display_name(model, aliases),
                "dataset": dataset,
                "expert": expert,
                "n": ssim_n,
                "ssim_mean": ssim_mean,
                "ssim_std": ssim_std,
                "psnr_mean": psnr_mean,
                "psnr_std": psnr_std,
            }
        )
        if psnr_n != ssim_n:
            output[-1]["note"] = "ssim/psnr count mismatch"
    return output


def make_per_image_rows(
    pair_rows: Sequence[Mapping[str, Any]],
    noref_rows: Sequence[Mapping[str, Any]],
    aliases: Mapping[str, str],
) -> list[dict[str, Any]]:
    nr_lookup = {
        (str(row["model"]), str(row["dataset"]), str(row["filename"])): row
        for row in noref_rows
    }
    output: list[dict[str, Any]] = []
    pair_key_seen: set[tuple[str, str, str, str]] = set()
    for row in pair_rows:
        key = (str(row["model"]), str(row["dataset"]), str(row["filename"]))
        nr = nr_lookup.get(key, {})
        expert = str(row.get("expert") or "")
        pair_key_seen.add((key[0], key[1], key[2], expert))
        output.append(
            {
                "model": key[0],
                "model_display": display_name(key[0], aliases),
                "dataset": key[1],
                "filename": key[2],
                "expert": expert,
                "gt_filename": row.get("gt_filename", ""),
                "ssim": row.get("ssim"),
                "psnr": row.get("psnr"),
                "niqe": nr.get("niqe", ""),
                "piqe": nr.get("piqe", ""),
                "brisque": nr.get("brisque", ""),
                "status": row.get("status", ""),
                "note": "; ".join(x for x in [str(row.get("note", "")), str(nr.get("note", ""))] if x),
            }
        )
    for row in noref_rows:
        key = (str(row["model"]), str(row["dataset"]), str(row["filename"]), "")
        if key in pair_key_seen:
            continue
        output.append(
            {
                "model": row["model"],
                "model_display": display_name(str(row["model"]), aliases),
                "dataset": row["dataset"],
                "filename": row["filename"],
                "expert": "",
                "gt_filename": "",
                "ssim": "",
                "psnr": "",
                "niqe": row.get("niqe", ""),
                "piqe": row.get("piqe", ""),
                "brisque": row.get("brisque", ""),
                "status": row.get("status", ""),
                "note": row.get("note", ""),
            }
        )
    return output


def write_reports(
    out_dir: Path,
    timestamp: str,
    models: Sequence[str],
    datasets: Sequence[str],
    paired_datasets: Sequence[str],
    unpaired_datasets: Sequence[str],
    aliases: Mapping[str, str],
    summary_rows: Sequence[Mapping[str, Any]],
    msec_rows: Sequence[Mapping[str, Any]],
    issue_rows: Sequence[Mapping[str, Any]],
    archive_dir: Optional[Path],
    cpu_workers: int,
    nr_devices: Sequence[str],
) -> None:
    summary_lookup = {(str(row["model"]), str(row["dataset"])): row for row in summary_rows}

    readme = [
        "# Full Benchmark Results",
        "",
        f"- Timestamp: `{timestamp}`",
        f"- Models: {len(models)} ready models present in `exp_result`",
        f"- Datasets: {len(datasets)} official registry datasets",
        f"- Pair metrics: SSIM/PSNR with scikit-image, RGB, data_range=1.0, no resize on mismatch",
        f"- No-reference metrics: pyiqa `niqe_matlab`, `piqe`, `brisque_matlab`",
        f"- CPU pair workers: {cpu_workers}",
        f"- No-reference devices: {', '.join(nr_devices) if nr_devices else 'cpu workers'}",
    ]
    if archive_dir:
        readme.append(f"- Previous `metrics_eval/out` contents archived at `{archive_dir}`")
    readme.extend(
        [
            "",
            "## Files",
            "",
            "- `summary_by_model_dataset.csv`",
            "- `per_image_metrics.csv`",
            "- `msec_per_expert_summary.csv`",
            "- `paired_report.md`",
            "- `msec_expert_report.md`",
            "- `noref_report.md`",
            "- `report_by_dataset.md`",
            "- `report_by_model.md`",
            "- `missing_or_mismatch.md`",
            "- `run.log`",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    paired_table = []
    for row in summary_rows:
        if row["dataset"] in paired_datasets:
            paired_table.append(
                [
                    row["model_display"],
                    row["dataset"],
                    row["ssim_n"],
                    fmt(row["ssim_mean"]),
                    fmt(row["psnr_mean"], 3),
                    fmt(row["niqe_mean"], 3),
                    fmt(row["piqe_mean"], 3),
                    fmt(row["brisque_mean"], 3),
                ]
            )
    (out_dir / "paired_report.md").write_text(
        "# Paired Report\n\n"
        + md_table(["Model", "Dataset", "N", "SSIM↑", "PSNR↑", "NIQE↓", "PIQE↓", "BRISQUE↓"], paired_table)
        + "\n",
        encoding="utf-8",
    )

    msec_table = [
        [
            row["model_display"],
            row["dataset"],
            row["expert"],
            row["n"],
            fmt(row["ssim_mean"]),
            fmt(row["psnr_mean"], 3),
        ]
        for row in msec_rows
    ]
    (out_dir / "msec_expert_report.md").write_text(
        "# MSEC Expert Report\n\n"
        + md_table(["Model", "Dataset", "Expert", "N", "SSIM↑", "PSNR↑"], msec_table)
        + "\n",
        encoding="utf-8",
    )

    noref_table = []
    for row in summary_rows:
        noref_table.append(
            [
                row["model_display"],
                row["dataset"],
                row["pred_images"],
                fmt(row["niqe_mean"], 3),
                fmt(row["piqe_mean"], 3),
                fmt(row["brisque_mean"], 3),
            ]
        )
    (out_dir / "noref_report.md").write_text(
        "# No-Reference Report\n\n"
        + md_table(["Model", "Dataset", "Images", "NIQE↓", "PIQE↓", "BRISQUE↓"], noref_table)
        + "\n",
        encoding="utf-8",
    )

    by_dataset = ["# Report By Dataset", ""]
    for dataset in datasets:
        rows = []
        for model in models:
            row = summary_lookup.get((model, dataset), {})
            rows.append(
                [
                    display_name(model, aliases),
                    row.get("pred_images", 0),
                    fmt(row.get("ssim_mean")),
                    fmt(row.get("psnr_mean"), 3),
                    fmt(row.get("niqe_mean"), 3),
                    fmt(row.get("piqe_mean"), 3),
                    fmt(row.get("brisque_mean"), 3),
                ]
            )
        by_dataset.extend([f"## {dataset}", "", md_table(["Model", "Images", "SSIM↑", "PSNR↑", "NIQE↓", "PIQE↓", "BRISQUE↓"], rows), ""])
    (out_dir / "report_by_dataset.md").write_text("\n".join(by_dataset), encoding="utf-8")

    by_model = ["# Report By Model", ""]
    for model in models:
        rows = []
        for dataset in datasets:
            row = summary_lookup.get((model, dataset), {})
            rows.append(
                [
                    dataset,
                    row.get("pred_images", 0),
                    fmt(row.get("ssim_mean")),
                    fmt(row.get("psnr_mean"), 3),
                    fmt(row.get("niqe_mean"), 3),
                    fmt(row.get("piqe_mean"), 3),
                    fmt(row.get("brisque_mean"), 3),
                ]
            )
        by_model.extend([f"## {display_name(model, aliases)}", "", md_table(["Dataset", "Images", "SSIM↑", "PSNR↑", "NIQE↓", "PIQE↓", "BRISQUE↓"], rows), ""])
    (out_dir / "report_by_model.md").write_text("\n".join(by_model), encoding="utf-8")

    if issue_rows:
        issue_table = [
            [row.get("model", ""), row.get("dataset", ""), row.get("filename", ""), row.get("expert", ""), row.get("status", ""), row.get("note", "")]
            for row in issue_rows
        ]
        body = md_table(["Model", "Dataset", "Filename", "Expert", "Status", "Note"], issue_table)
    else:
        body = "No missing files, size mismatches, or metric failures were recorded."
    (out_dir / "missing_or_mismatch.md").write_text("# Missing Or Mismatch\n\n" + body + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full image enhancement benchmark.")
    parser.add_argument("--exp_root", type=Path, default=repo_default("exp_result"))
    parser.add_argument("--dataset_root", type=Path, default=repo_default("dataset"))
    parser.add_argument("--model_aliases", type=Path, default=repo_default("docs/model_aliases.yaml"))
    parser.add_argument("--dataset_registry", type=Path, default=repo_default("docs/dataset_registry.yaml"))
    parser.add_argument("--out_root", type=Path, default=repo_default("metrics_eval/out"))
    parser.add_argument("--timestamp", default=dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--resume_dir", type=Path, help="Resume an existing full_benchmark output directory.")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--cpu_workers", type=int, default=max(12, min(os.cpu_count() or 12, 32)))
    parser.add_argument("--gpu_workers", type=int, default=4)
    parser.add_argument("--no_archive", action="store_true")
    parser.add_argument("--skip_noref", action="store_true")
    parser.add_argument(
        "--noref_all_predictions",
        action="store_true",
        help="Compute NIQE/PIQE/BRISQUE for every prediction, including paired datasets.",
    )
    parser.add_argument(
        "--drop_file_cache",
        action="store_true",
        help=f"Advise the OS to drop decoded image pages from file cache after reads. Equivalent to {DROP_FILE_CACHE_ENV}=1.",
    )
    args = parser.parse_args()
    if args.drop_file_cache:
        os.environ[DROP_FILE_CACHE_ENV] = "1"

    if args.resume_dir:
        archive_dir = None
        out_dir = args.resume_dir
    else:
        archive_dir = None if args.no_archive else archive_existing_out(args.out_root, args.timestamp)
        out_dir = args.out_root / f"full_benchmark_{args.timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = setup_logging(out_dir)
    logging.info("log=%s", log_path)
    logging.info("exp_root=%s", args.exp_root)
    logging.info("dataset_root=%s", args.dataset_root)
    logging.info("out_dir=%s", out_dir)
    if archive_dir:
        logging.info("archived previous out contents to %s", archive_dir)

    entries = load_dataset_entries(args.dataset_registry)
    datasets, unpaired_datasets, paired_datasets = split_datasets(entries, args.datasets)
    models, aliases = load_ready_models(args.model_aliases, args.exp_root, args.models)
    logging.info("models=%d datasets=%d paired=%d unpaired=%d", len(models), len(datasets), len(paired_datasets), len(unpaired_datasets))
    logging.info("cpu_workers=%d requested_gpu_workers=%d", args.cpu_workers, args.gpu_workers)
    logging.info("drop_file_cache=%s", drop_file_cache_requested())

    pred_counts: dict[tuple[str, str], int] = {}
    pair_tasks: list[dict[str, Any]] = []
    noref_tasks: list[dict[str, str]] = []
    issue_rows: list[dict[str, Any]] = []

    gt_indexes: dict[tuple[str, str, str], dict[str, Path]] = {}
    for dataset in paired_datasets:
        cfg = entries[dataset]
        matching = str(cfg.get("matching", "stem"))
        if dataset.startswith("MSEC-"):
            for expert, gt_rel in MSEC_EXPERT_DIRS.items():
                gt_dir = resolve_dataset_path(args.dataset_root, gt_rel)
                gt_indexes[(dataset, expert, matching)] = build_gt_index(gt_dir, matching)
                if not gt_dir.exists():
                    issue_rows.append({"model": "", "dataset": dataset, "filename": "", "expert": expert, "status": "missing_gt_dir", "note": str(gt_dir)})
        else:
            gt_dir = resolve_dataset_path(args.dataset_root, str(cfg["gt"]))
            gt_indexes[(dataset, "", matching)] = build_gt_index(gt_dir, matching)
            if not gt_dir.exists():
                issue_rows.append({"model": "", "dataset": dataset, "filename": "", "expert": "", "status": "missing_gt_dir", "note": str(gt_dir)})

    for model in models:
        for dataset in datasets:
            pred_dir = args.exp_root / model / dataset
            pred_files = image_files(pred_dir)
            pred_counts[(model, dataset)] = len(pred_files)
            if not pred_dir.exists():
                issue_rows.append({"model": model, "dataset": dataset, "filename": "", "expert": "", "status": "missing_pred_dir", "note": str(pred_dir)})
                continue
            if not pred_files:
                issue_rows.append({"model": model, "dataset": dataset, "filename": "", "expert": "", "status": "empty_pred_dir", "note": str(pred_dir)})
                continue
            if args.noref_all_predictions or dataset in unpaired_datasets:
                for pred_path in pred_files:
                    noref_tasks.append(
                        {
                            "model": model,
                            "model_display": display_name(model, aliases),
                            "dataset": dataset,
                            "filename": pred_path.name,
                            "pred_path": str(pred_path),
                        }
                    )
            if dataset not in paired_datasets:
                continue
            cfg = entries[dataset]
            matching = str(cfg.get("matching", "stem"))
            if dataset.startswith("MSEC-"):
                experts = MSEC_EXPERTS
            else:
                experts = ("",)
            for pred_path in pred_files:
                pred_key = pred_key_for_path(pred_path, matching)
                gt_items = []
                for expert in experts:
                    gt_index = gt_indexes.get((dataset, expert, matching), {})
                    gt_path = gt_index.get(pred_key)
                    if gt_path is None:
                        issue_rows.append(
                            {
                                "model": model,
                                "dataset": dataset,
                                "filename": pred_path.name,
                                "expert": expert,
                                "status": "missing_gt_file",
                                "note": f"key={pred_key}",
                            }
                        )
                        continue
                    gt_items.append(
                        {
                            "expert": expert,
                            "gt_path": str(gt_path),
                            "gt_filename": gt_path.name,
                        }
                    )
                if gt_items:
                    pair_tasks.append(
                        {
                            "model": model,
                            "model_display": display_name(model, aliases),
                            "dataset": dataset,
                            "filename": pred_path.name,
                            "group_key": f"{model}\t{dataset}\t{pred_path.name}",
                            "pred_path": str(pred_path),
                            "gt_items": gt_items,
                        }
                    )

    pair_rows_expected = sum(len(task["gt_items"]) for task in pair_tasks)
    expected_by_group = {str(task["group_key"]): len(task["gt_items"]) for task in pair_tasks}
    pair_checkpoint_path = out_dir / "_paired_checkpoint.csv"
    checkpoint_pair_rows, completed_pair_groups = load_pair_checkpoint(pair_checkpoint_path, expected_by_group)
    if completed_pair_groups:
        pair_tasks = [task for task in pair_tasks if str(task["group_key"]) not in completed_pair_groups]
        for row in checkpoint_pair_rows:
            if row.get("status") != "ok":
                issue_rows.append(row)
        logging.info(
            "resumed paired checkpoint: groups=%d rows=%d remaining_groups=%d",
            len(completed_pair_groups),
            len(checkpoint_pair_rows),
            len(pair_tasks),
        )
    logging.info(
        "pair_groups=%d pair_rows_expected=%d noref_tasks=%d initial_issues=%d",
        len(pair_tasks),
        pair_rows_expected,
        len(noref_tasks),
        len(issue_rows),
    )

    noref_rows: list[dict[str, Any]] = []
    nr_devices: list[str] = []
    noref_procs: list[mp.Process] = []
    noref_temp_paths: list[Path] = []
    if args.skip_noref:
        logging.info("skipping no-reference metrics by request")
    elif noref_tasks:
        device_count = cuda_device_count()
        if device_count > 0 and args.gpu_workers > 0:
            nr_devices = [f"cuda:{i % device_count}" for i in range(args.gpu_workers)]
        else:
            nr_devices = ["cpu"] * args.cpu_workers
        shards = [noref_tasks[i:: len(nr_devices)] for i in range(len(nr_devices))]
        ctx = mp.get_context("spawn")
        for worker_id, (device, shard) in enumerate(zip(nr_devices, shards)):
            temp_path = out_dir / f"_noref_worker_{worker_id}.csv"
            noref_temp_paths.append(temp_path)
            proc = ctx.Process(target=noref_worker, args=(worker_id, device, shard, str(temp_path)))
            proc.start()
            noref_procs.append(proc)
            logging.info("started noref worker %d on %s with %d images", worker_id, device, len(shard))

    pair_rows: list[dict[str, Any]] = list(checkpoint_pair_rows)
    if pair_tasks:
        checkpoint_exists = pair_checkpoint_path.exists() and pair_checkpoint_path.stat().st_size > 0
        with open(pair_checkpoint_path, "a", newline="") as checkpoint_file:
            checkpoint_writer = csv.DictWriter(
                checkpoint_file,
                fieldnames=PAIR_CHECKPOINT_FIELDS,
                extrasaction="ignore",
            )
            if not checkpoint_exists:
                checkpoint_writer.writeheader()
                checkpoint_file.flush()
            with ProcessPoolExecutor(max_workers=args.cpu_workers) as executor:
                for idx, rows in enumerate(executor.map(eval_pair_group_task, pair_tasks, chunksize=8), 1):
                    pair_rows.extend(rows)
                    checkpoint_writer.writerows(rows)
                    checkpoint_file.flush()
                    for row in rows:
                        if row.get("status") != "ok":
                            issue_rows.append(row)
                    if idx % 100 == 0:
                        logging.info("paired prediction groups processed %d/%d; metric rows=%d", idx, len(pair_tasks), len(pair_rows))
    logging.info("paired metrics done: %d rows", len(pair_rows))

    if noref_procs:
        for proc in noref_procs:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"noref worker pid={proc.pid} failed with exit code {proc.exitcode}")
        for temp_path in noref_temp_paths:
            noref_rows.extend(read_worker_csv(temp_path))
            temp_path.unlink(missing_ok=True)
        for row in noref_rows:
            if row.get("status") != "ok":
                issue_rows.append(row)
    logging.info("no-reference metrics done: %d rows", len(noref_rows))

    summary_rows = make_summary_rows(models, datasets, aliases, pred_counts, pair_rows, noref_rows)
    msec_rows = make_msec_expert_summary(pair_rows, aliases)
    per_image_rows = make_per_image_rows(pair_rows, noref_rows, aliases)

    summary_fields = [
        "model",
        "model_display",
        "dataset",
        "pred_images",
        "ssim_n",
        "ssim_mean",
        "ssim_std",
        "psnr_n",
        "psnr_mean",
        "psnr_std",
        "niqe_n",
        "niqe_mean",
        "niqe_std",
        "piqe_n",
        "piqe_mean",
        "piqe_std",
        "brisque_n",
        "brisque_mean",
        "brisque_std",
    ]
    per_image_fields = ["model", "model_display", "dataset", "filename", "expert", "gt_filename", "ssim", "psnr", "niqe", "piqe", "brisque", "status", "note"]
    msec_fields = ["model", "model_display", "dataset", "expert", "n", "ssim_mean", "ssim_std", "psnr_mean", "psnr_std"]
    issue_fields = ["model", "dataset", "filename", "expert", "status", "note"]
    write_csv(out_dir / "summary_by_model_dataset.csv", summary_rows, summary_fields)
    write_csv(out_dir / "per_image_metrics.csv", per_image_rows, per_image_fields)
    write_csv(out_dir / "msec_per_expert_summary.csv", msec_rows, msec_fields)
    write_csv(out_dir / "missing_or_mismatch.csv", issue_rows, issue_fields)
    write_reports(
        out_dir,
        args.timestamp,
        models,
        datasets,
        paired_datasets,
        unpaired_datasets,
        aliases,
        summary_rows,
        msec_rows,
        issue_rows,
        archive_dir,
        args.cpu_workers,
        nr_devices,
    )
    logging.info("wrote benchmark outputs to %s", out_dir)


if __name__ == "__main__":
    main()
