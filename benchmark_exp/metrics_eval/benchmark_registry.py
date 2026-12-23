from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


MSEC_SUFFIX_RE = re.compile(r"_(N1\.5|N1|0|P1|P1\.5)$")
LSD_INPUT_SUFFIXES = ("_LOW", "_DLL", "_NLL")
LSD_GT_SUFFIXES = ("_GT_FINAL", "_GT")


def strip_suffix(stem: str, suffixes: tuple[str, ...]) -> str:
    for suffix in suffixes:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def load_jsonish_yaml(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"{path} is not JSON-compatible YAML and PyYAML is not installed"
            ) from exc
        loaded = yaml.safe_load(text)
        return loaded or {}


def load_model_aliases(path: Optional[Path]) -> tuple[Dict[str, str], set[str]]:
    if path is None or not path.exists():
        return {}, {"DarkHRM_best", "DarkHRM_bf16"}
    data = load_jsonish_yaml(path)
    models = data.get("models", {})
    aliases = {
        key: str(cfg.get("display_name", key))
        for key, cfg in models.items()
        if isinstance(cfg, Mapping)
    }
    excluded = set(data.get("excluded_result_models", []))
    excluded.update({"DarkHRM_best", "DarkHRM_bf16"})
    return aliases, excluded


def load_dataset_entries(path: Optional[Path]) -> Dict[str, Mapping[str, Any]]:
    if path is None or not path.exists():
        return {}
    data = load_jsonish_yaml(path)
    return dict(data.get("datasets", {}))


def display_name(model: str, aliases: Mapping[str, str]) -> str:
    return aliases.get(model, model)


def gt_key_for_path(path: Path, matching: str) -> str:
    stem = path.stem
    if matching == "lolv2_real" and stem.startswith("normal"):
        return "low" + stem[len("normal") :]
    if matching == "sice_label":
        return stem.replace("_Label_", "_")
    if matching == "lsd":
        return strip_suffix(stem, LSD_GT_SUFFIXES)
    return stem


def pred_key_for_path(path: Path, matching: str) -> str:
    stem = path.stem
    if matching == "msec_expert":
        return MSEC_SUFFIX_RE.sub("", stem)
    if matching == "lsd":
        return strip_suffix(stem, LSD_INPUT_SUFFIXES)
    return stem
