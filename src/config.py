from __future__ import annotations

import copy
import math
import re
from pathlib import Path
from typing import Any

import yaml

KAGGLE_GPU_MAX_WALL_MINUTES: float = 630.0
KAGGLE_TPU_MAX_WALL_MINUTES: float = 500.0

_SCIENTIFIC_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+$")
_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
    return data


def _parse_override_value(raw_value: str) -> Any:
    """Parse a CLI override string using YAML typing with scientific-notation fix."""
    if raw_value == "":
        return ""
    parsed = yaml.safe_load(raw_value)
    if isinstance(parsed, str) and _SCIENTIFIC_FLOAT_RE.fullmatch(parsed.strip()):
        return float(parsed.strip())
    return parsed


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply `section.key=value` CLI overrides without mutating the input dict."""
    updated = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(
                f"Invalid override '{item}'. Expected format: section.key=value"
            )
        key_path, raw_value = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Empty key path in override '{item}'")

        cursor: Any = updated
        for section in parts[:-1]:
            if not isinstance(cursor, dict) or section not in cursor:
                raise KeyError(f"Config section '{section}' not found for '{key_path}'")
            if not isinstance(cursor[section], dict):
                raise KeyError(
                    f"Config path '{section}' is not a mapping for '{key_path}'"
                )
            cursor = cursor[section]

        leaf = parts[-1]
        if not isinstance(cursor, dict) or leaf not in cursor:
            raise KeyError(f"Config key '{key_path}' not found")
        cursor[leaf] = _parse_override_value(raw_value)
    return updated


def list_checkpoint_candidates(checkpoint_dir: str | Path) -> list[Path]:
    """Return checkpoint candidates in priority order: latest.pt -> prev.pt -> step_*.pt (desc)."""
    path = Path(checkpoint_dir)
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []

    candidates: list[Path] = []
    seen: set[Path] = set()

    for name in ("latest.pt", "prev.pt"):
        fixed = path / name
        if fixed.is_file():
            resolved = fixed.resolve()
            if resolved not in seen:
                candidates.append(fixed)
                seen.add(resolved)

    step_files: list[tuple[int, Path]] = []
    for candidate in path.iterdir():
        if not candidate.is_file():
            continue
        match = _STEP_CKPT_RE.match(candidate.name)
        if match:
            step_files.append((int(match.group(1)), candidate))

    step_files.sort(key=lambda item: item[0], reverse=True)
    for _, step_path in step_files:
        resolved = step_path.resolve()
        if resolved not in seen:
            candidates.append(step_path)
            seen.add(resolved)

    return candidates


def find_latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """Locate a checkpoint file directly or find the latest checkpoint in a directory."""
    candidates = list_checkpoint_candidates(checkpoint_dir)
    return candidates[0] if candidates else None


def resolve_max_wall_minutes(
    max_wall_minutes: Any,
    *,
    is_kaggle: bool,
    is_tpu: bool = False,
    kaggle_gpu_limit: float = KAGGLE_GPU_MAX_WALL_MINUTES,
    kaggle_tpu_limit: float = KAGGLE_TPU_MAX_WALL_MINUTES,
) -> tuple[float | None, str]:
    """Parse MAX_WALL_MINUTES and apply Kaggle GPU/TPU safe limits."""
    if max_wall_minutes is None:
        parsed: float | None = None
    elif isinstance(max_wall_minutes, bool):
        raise ValueError(
            "MAX_WALL_MINUTES must be a positive number, None, or empty string."
        )
    elif isinstance(max_wall_minutes, str):
        raw = max_wall_minutes.strip()
        if raw == "" or raw.lower() in {"none", "null"}:
            parsed = None
        else:
            try:
                parsed = float(raw)
            except ValueError as exc:
                raise ValueError(
                    "MAX_WALL_MINUTES must be a positive number, None, or empty string."
                ) from exc
            if not math.isfinite(parsed) or parsed <= 0:
                raise ValueError(
                    "MAX_WALL_MINUTES must be a positive number, None, or empty string."
                )
    elif isinstance(max_wall_minutes, (int, float)):
        parsed = float(max_wall_minutes)
        if not math.isfinite(parsed) or parsed <= 0:
            raise ValueError(
                "MAX_WALL_MINUTES must be a positive number, None, or empty string."
            )
    else:
        raise ValueError(
            "MAX_WALL_MINUTES must be a positive number, None, or empty string."
        )

    kaggle_cap = float(kaggle_tpu_limit if is_tpu else kaggle_gpu_limit)
    accel = "TPU" if is_tpu else "GPU"

    if parsed is None:
        if is_kaggle:
            return (
                kaggle_cap,
                f"[wall-timer] Kaggle {accel} default safe limit applied: {kaggle_cap:.1f} min",
            )
        return (
            None,
            "[wall-timer] No wall-time limit (MAX_WALL_MINUTES is unset; will run until training completes).",
        )

    if is_kaggle and parsed > kaggle_cap:
        return (
            kaggle_cap,
            f"[wall-timer] WARNING: Requested MAX_WALL_MINUTES={parsed:.1f} exceeds Kaggle {accel} "
            f"safe limit ({kaggle_cap:.1f} min). Clamping to {kaggle_cap:.1f} min to avoid forced timeout.",
        )

    env_label = f"Kaggle {accel}" if is_kaggle else f"Colab/Local {accel}"
    return (
        parsed,
        f"[wall-timer] Auto-stop timer enabled ({env_label}): {parsed:.1f} min",
    )
