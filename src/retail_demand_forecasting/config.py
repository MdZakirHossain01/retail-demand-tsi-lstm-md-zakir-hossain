"""Configuration loading. Relative paths are resolved against the repository root."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict:
    with open(ROOT / path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(models: str | Path = "configs/models.yaml", root: Path | None = None) -> dict:
    project = load_yaml("configs/project.yaml")
    project["root"] = root or ROOT
    project["features"] = load_yaml("configs/features.yaml")
    project["models"] = load_yaml(models)
    return project


def path(cfg: dict, key: str) -> Path:
    out = Path(cfg["root"]) / cfg["paths"][key]
    out.mkdir(parents=True, exist_ok=True)
    return out
