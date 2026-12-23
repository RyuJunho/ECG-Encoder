#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import types
import torchvision.transforms.functional as tv_functional
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


functional_tensor = types.ModuleType("torchvision.transforms.functional_tensor")
functional_tensor.rgb_to_grayscale = tv_functional.rgb_to_grayscale
sys.modules.setdefault("torchvision.transforms.functional_tensor", functional_tensor)

import archs  # noqa: E402,F401
import data  # noqa: E402,F401
import losses  # noqa: E402,F401
import models  # noqa: E402,F401
from basicsr.models import build_model  # noqa: E402
from basicsr.utils.options import ordered_yaml  # noqa: E402
from scripts.utils import hiseq_color_cv2_img, pad_tensor  # noqa: E402


IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

VARIANTS = {
    "LOLv1": {
        "opt": "options/test_diff_retinex_plus_lolv1.yml",
        "weights": "pretrained_weights/net_g_ddpm_val_lolv1.pth",
        "result_key": "Diff-Retinex-Plus_LOLv1",
    },
    "LOLv2-real": {
        "opt": "options/test_diff_retinex_plus_lolv2_real.yml",
        "weights": "pretrained_weights/net_g_ddpm_val_lolv2_real.pth",
        "result_key": "Diff-Retinex-Plus_LOLv2-real",
    },
    "LOLv2-syn": {
        "opt": "options/test_diff_retinex_plus_lolv2_syn.yml",
        "weights": "pretrained_weights/net_g_ddpm_val_lolv2_syn.pth",
        "result_key": "Diff-Retinex-Plus_LOLv2-syn",
    },
    "LSRW": {
        "opt": "options/test_diff_retinex_plus_lsrw_huawei.yml",
        "weights": "pretrained_weights/net_g_ddpm_val_lsrw.pth",
        "result_key": "Diff-Retinex-Plus_LSRW",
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


@dataclass(frozen=True)
class LoadedInput:
    tensor: torch.Tensor
    size: tuple[int, int]
    pads: tuple[int, int, int, int]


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


def load_options(variant: str, device: str) -> dict:
    spec = VARIANTS[variant]
    opt_path = ROOT / spec["opt"]
    weights_path = ROOT / spec["weights"]
    if not weights_path.exists():
        raise SystemExit(f"Missing weights: {weights_path}")

    with opt_path.open("r", encoding="utf-8") as f:
        opt = yaml.load(f, Loader=ordered_yaml()[0])
    opt["dist"] = False
    opt["rank"] = 0
    opt["world_size"] = 1
    opt["auto_resume"] = False
    opt["is_train"] = False
    opt["num_gpu"] = 0 if device == "cpu" else 1
    opt["path"]["pretrain_network_ddpm"] = str(weights_path)
    opt["path"]["root"] = str(ROOT)
    opt["path"]["results_root"] = str(ROOT / "results" / opt["name"])
    opt["path"]["log"] = opt["path"]["results_root"]
    opt["path"]["visualization"] = str(Path(opt["path"]["results_root"]) / "visualization")
    opt["val"]["use_gt_means"] = False
    opt["val"]["ddim_timesteps"] = 5
    return opt


def load_model(variant: str, device: str):
    opt = load_options(variant, device)
    seed = int(opt.get("manual_seed", 0) or 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device != "cpu":
        torch.cuda.manual_seed_all(seed)
    model = build_model(opt)
    model.bare_ddpm_model.ddim_sample = types.MethodType(
        ddim_sample_compat,
        model.bare_ddpm_model,
    )
    print(
        f"[load] variant={variant} weights={opt['path']['pretrain_network_ddpm']}",
        flush=True,
    )
    return model


@torch.no_grad()
def ddim_sample_compat(
    self,
    x_in,
    ddim_timesteps=50,
    ddim_discr_method="uniform",
    ddim_eta=0.0,
    clip_denoised=True,
    continous=False,
    return_x_recon=False,
    return_pred_noise=False,
    return_all=False,
    pred_type="noise",
    clip_noise=False,
):
    if return_all:
        assert not (return_x_recon or return_pred_noise), (
            "[return_x_recon, return_pred_noise, return_all], choose one or not!"
        )
    assert not (return_x_recon and return_pred_noise), (
        "[return_x_recon, return_pred_noise, return_all], choose one or not!"
    )
    if ddim_discr_method == "uniform":
        step = self.num_timesteps // ddim_timesteps
        ddim_timestep_seq = np.asarray(
            list(reversed(range(self.num_timesteps - 1, -1, -step)))
        )
    elif ddim_discr_method == "quad":
        ddim_timestep_seq = (
            np.linspace(0, np.sqrt(self.num_timesteps * 0.8), ddim_timesteps) ** 2
        ).astype(int)
    else:
        raise NotImplementedError(
            f'There is no ddim discretization method called "{ddim_discr_method}"'
        )

    ddim_timestep_prev_seq = np.append(np.array([-1]), ddim_timestep_seq[:-1])
    device = x_in.device
    b, c, h, w = x_in[:, :3, :, :].shape
    sample_img = torch.randn((b, c, h, w), device=device)
    sample_inter = 1 | (ddim_timesteps // 10)
    ret_img = x_in[:, :3, :, :]
    sqrt_prev = torch.as_tensor(
        self.sqrt_alphas_cumprod_prev,
        device=device,
        dtype=torch.float32,
    )

    for i in tqdm(
        reversed(range(0, ddim_timesteps)),
        desc="sampling loop time step",
        total=ddim_timesteps,
    ):
        if return_all and i % sample_inter == 0:
            all_process = [F.interpolate(sample_img, (h, w))]
        t = torch.full((b,), ddim_timestep_seq[i], device=device, dtype=torch.long)
        noise_level = sqrt_prev[t + 1].reshape(b, 1)
        prev_t = torch.full((b,), ddim_timestep_prev_seq[i], device=device, dtype=torch.long)

        alpha_cumprod_t = self._extract(self.alphas_cumprod, t, sample_img.shape)
        if i == 0:
            alpha_cumprod_t_prev = torch.ones_like(alpha_cumprod_t)
        else:
            alpha_cumprod_t_prev = self._extract(
                self.alphas_cumprod,
                prev_t,
                sample_img.shape,
            )

        if pred_type == "noise":
            pred_noise = self.denoise_fn(
                torch.cat([F.interpolate(x_in, sample_img.shape[2:]), sample_img], dim=1),
                noise_level,
            )
            if clip_noise:
                pred_noise = torch.clamp(pred_noise, -1, 1)
            pred_x0 = (
                sample_img - torch.sqrt((1.0 - alpha_cumprod_t)) * pred_noise
            ) / torch.sqrt(alpha_cumprod_t)
        else:
            raise AssertionError("only pred noise")

        if return_all and i % sample_inter == 0:
            all_process.append(F.interpolate(pred_x0, (h, w)))
        pred_x0.clamp_(-1.0, 1.0)
        if return_all and i % sample_inter == 0:
            all_process.append(F.interpolate(pred_x0, (h, w)))
        if clip_denoised:
            pred_x0 = torch.clamp(pred_x0, min=-1.0, max=1.0)

        pred_x0, supervised_l_list, supervised_r_list, _ = self.restore_fn(
            self.norm_0_1(x_in),
            self.norm_0_1(pred_x0),
            noise_level,
        )
        pred_x0.clamp_(0.0, 1.0)
        pred_x0 = self.norm_minus1_1(pred_x0)

        sigmas_t = ddim_eta * torch.sqrt(
            (1 - alpha_cumprod_t_prev)
            / (1 - alpha_cumprod_t)
            * (1 - alpha_cumprod_t / alpha_cumprod_t_prev)
        )
        pred_dir_xt = torch.sqrt(1 - alpha_cumprod_t_prev - sigmas_t**2) * pred_noise
        sample_img = (
            torch.sqrt(alpha_cumprod_t_prev) * pred_x0
            + pred_dir_xt
            + sigmas_t * torch.randn_like(pred_x0)
        )

        if return_all and i % sample_inter == 0:
            all_process.append(F.interpolate(sample_img, (h, w)))
        if i % sample_inter == 0:
            if return_x_recon:
                ret_img = torch.cat([ret_img, F.interpolate(pred_x0, (h, w))], dim=0)
            elif return_pred_noise:
                ret_img = torch.cat([ret_img, pred_noise], dim=0)
            elif return_all:
                ret_img = torch.cat([ret_img, torch.cat(all_process, dim=0)], dim=0)
            else:
                ret_img = torch.cat([ret_img, F.interpolate(sample_img, (h, w))], dim=0)

    if continous:
        return ret_img, supervised_l_list, supervised_r_list
    return sample_img, supervised_l_list, supervised_r_list


def load_input(path: Path) -> LoadedInput:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hiseq = cv2.cvtColor(hiseq_color_cv2_img(bgr), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    stacked = np.concatenate([rgb, hiseq], axis=2)
    tensor = torch.from_numpy(stacked.transpose((2, 0, 1))).float().unsqueeze(0)
    padded, pad_left, pad_right, pad_top, pad_bottom = pad_tensor(tensor, divide=32)
    return LoadedInput(
        tensor=padded.squeeze(0),
        size=rgb.shape[:2],
        pads=(pad_left, pad_right, pad_top, pad_bottom),
    )


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    arr = np.rint(arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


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


def infer_batch(model, rows: list[Row], device: str) -> list[torch.Tensor]:
    loaded = [load_input(row.input_path) for row in rows]
    pad_groups: dict[tuple[tuple[int, ...], tuple[int, int, int, int]], list[tuple[int, LoadedInput]]] = {}
    for index, item in enumerate(loaded):
        pad_groups.setdefault((tuple(item.tensor.shape), item.pads), []).append((index, item))

    outputs: list[torch.Tensor | None] = [None] * len(rows)
    for group in pad_groups.values():
        tensors: list[torch.Tensor] = []
        sizes: list[tuple[int, int]] = []
        pads: tuple[int, int, int, int] | None = None
        indices: list[int] = []
        for index, item in group:
            tensors.append(item.tensor)
            sizes.append(item.size)
            pads = item.pads
            indices.append(index)

        assert pads is not None
        lq = torch.stack(tensors, dim=0)
        gt = lq[:, :3, :, :].clone()
        model.feed_data(
            {
                "lq": lq,
                "gt": gt,
                "pad_left": torch.tensor(pads[0]),
                "pad_right": torch.tensor(pads[1]),
                "pad_top": torch.tensor(pads[2]),
                "pad_bottom": torch.tensor(pads[3]),
            }
        )
        model.test()
        output = model.diff_sr.detach().cpu()
        for local_index, (height, width) in enumerate(sizes):
            outputs[indices[local_index]] = output[local_index, :, :height, :width]
        cleanup_model_state(model, device)

    return [output for output in outputs if output is not None]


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


def infer_tensor(model, tensor: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return infer_tensor_batch(model, [tensor], [size], "")[0]


def infer_tensor_batch(
    model,
    tensors: list[torch.Tensor],
    sizes: list[tuple[int, int]],
    device: str,
    pads: list[tuple[int, int, int, int]] | None = None,
) -> list[torch.Tensor]:
    if not tensors:
        return []
    if pads is None:
        pads = [(0, 0, 0, 0)] * len(tensors)
    if len(tensors) > 1 and (
        len({tuple(tensor.shape) for tensor in tensors}) != 1
        or len(set(pads)) != 1
    ):
        outputs: list[torch.Tensor] = []
        for tensor, size, pad in zip(tensors, sizes, pads):
            outputs.extend(infer_tensor_batch(model, [tensor], [size], device, [pad]))
        return outputs
    pad_left, pad_right, pad_top, pad_bottom = pads[0]
    try:
        lq = torch.stack(tensors, dim=0)
        gt = lq[:, :3, :, :].clone()
        model.feed_data(
            {
                "lq": lq,
                "gt": gt,
                "pad_left": torch.tensor(pad_left),
                "pad_right": torch.tensor(pad_right),
                "pad_top": torch.tensor(pad_top),
                "pad_bottom": torch.tensor(pad_bottom),
            }
        )
        model.test()
        output = model.diff_sr.detach().cpu()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or len(tensors) == 1:
            cleanup_model_state(model, device)
            raise
        cleanup_model_state(model, device)
        mid = len(tensors) // 2
        print(f"[tile-oom] split tile batch {len(tensors)} -> {mid}+{len(tensors) - mid}", flush=True)
        return (
            infer_tensor_batch(model, tensors[:mid], sizes[:mid], device, pads[:mid])
            + infer_tensor_batch(model, tensors[mid:], sizes[mid:], device, pads[mid:])
        )
    return [
        output[idx, :, :height, :width]
        for idx, (height, width) in enumerate(sizes)
    ]


def infer_tiled_row(
    model,
    row: Row,
    device: str,
    tile_size: int,
    overlap: int,
    tile_batch_size: int = 1,
) -> torch.Tensor:
    with Image.open(row.input_path) as image:
        rgb_uint8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    rgb = rgb_uint8.astype(np.float32) / 255.0
    hiseq = cv2.cvtColor(hiseq_color_cv2_img(bgr), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    height, width = rgb.shape[:2]
    accum = torch.zeros((3, height, width), dtype=torch.float32)
    weight = torch.zeros((1, height, width), dtype=torch.float32)
    y_starts = tile_starts(height, tile_size, overlap)
    x_starts = tile_starts(width, tile_size, overlap)
    total = len(y_starts) * len(x_starts)
    index = 0
    groups: dict[
        tuple[tuple[int, int, int], tuple[int, int, int, int]],
        list[tuple[int, int, int, int, int, torch.Tensor, tuple[int, int], tuple[int, int, int, int]]],
    ] = {}
    for y0 in y_starts:
        y1 = min(y0 + tile_size, height)
        for x0 in x_starts:
            x1 = min(x0 + tile_size, width)
            index += 1
            stacked = np.concatenate(
                [rgb[y0:y1, x0:x1, :], hiseq[y0:y1, x0:x1, :]],
                axis=2,
            )
            tensor = torch.from_numpy(stacked.transpose((2, 0, 1))).float().unsqueeze(0)
            padded, pad_left, pad_right, pad_top, pad_bottom = pad_tensor(tensor, divide=32)
            tile_tensor = padded.squeeze(0)
            tile_pads = (pad_left, pad_right, pad_top, pad_bottom)
            groups.setdefault((tuple(tile_tensor.shape), tile_pads), []).append(
                (index, y0, y1, x0, x1, tile_tensor, (y1 - y0, x1 - x0), tile_pads)
            )
    batch_size = max(1, tile_batch_size)
    for group in groups.values():
        for offset in range(0, len(group), batch_size):
            batch_items = group[offset:offset + batch_size]
            outputs = infer_tensor_batch(
                model,
                [item[5] for item in batch_items],
                [item[6] for item in batch_items],
                device,
                [item[7] for item in batch_items],
            )
            for (tile_index, y0, y1, x0, x1, _, _, _), output in zip(batch_items, outputs):
                accum[:, y0:y1, x0:x1] += output
                weight[:, y0:y1, x0:x1] += 1.0
            print(
                f"[tile-batch] {row.input_path.name} "
                f"{batch_items[0][0]}-{batch_items[-1][0]}/{total} "
                f"batch={len(batch_items)}",
                flush=True,
            )
            cleanup_model_state(model, device)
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
    model,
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
                cleanup_model_state(model, device)
            out["elapsed_sec"] = f"{time.time() - start:.6f}"
            writer.writerow(out)
            f.flush()
            done_keys.add(key)
            processed += 1
            print(f"[metric-done] {key} status={out['status']}", flush=True)
            cleanup_model_state(model, device)
    return processed


def cleanup_model_state(model, device: str) -> None:
    for name in (
        "lq",
        "gt",
        "diff_sr",
        "supervised_l_list",
        "supervised_r_list",
        "pad_left",
        "pad_right",
        "pad_top",
        "pad_bottom",
    ):
        if hasattr(model, name):
            delattr(model, name)
    if device != "cpu":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def calibrate(model, rows: list[Row], candidates: list[int], device: str) -> dict[str, object]:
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
    model,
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
    model,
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
            cleanup_model_state(model, device)
            raise
        cleanup_model_state(model, device)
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
    cleanup_model_state(model, device)
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diff-Retinex-Plus benchmark runner")
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input_dir", type=Path)
    parser.add_argument("--out_dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--skip_existing", "--skip-existing", action="store_true")
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--batch-candidates", nargs="+", type=int, default=[4, 2, 1])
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
