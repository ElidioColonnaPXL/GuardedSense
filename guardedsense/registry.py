"""Find models on disk and load their metadata and code."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from guardedsense import paths


@dataclass
class Model:
    path: Path
    meta: dict[str, Any]

    @property
    def slug(self) -> str:
        return self.path.name

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def reports_dir(self) -> Path:
        return self.path / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def metrics_file(self) -> Path:
        return self.reports_dir / "metrics.json"

    def metrics(self) -> dict[str, Any] | None:
        if not self.metrics_file.exists():
            return None
        return json.loads(self.metrics_file.read_text())

    def module(self) -> ModuleType:
        spec = importlib.util.spec_from_file_location(f"gs_model_{self.slug.replace('-', '_')}", self.path / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def load_models(models_dir: Path | None = None) -> list[Model]:
    models_dir = models_dir or paths.MODELS_DIR
    models = []
    for meta_file in sorted(models_dir.glob("*/*/model.yml")):
        models.append(Model(meta_file.parent, yaml.safe_load(meta_file.read_text())))
    return sorted(models, key=lambda m: m.meta.get("id", ""))


def find(selector: str, models: list[Model] | None = None) -> list[Model]:
    models = models if models is not None else load_models()
    if selector == "all":
        return models
    hits = [m for m in models if selector in (m.slug, m.id, str(m.path.relative_to(paths.MODELS_DIR)))]
    if not hits:
        raise SystemExit(f"no model matches {selector!r}; try one of: {', '.join(m.id for m in models)}")
    return hits


def load_datasets() -> dict[str, Any]:
    return yaml.safe_load(paths.DATASETS_FILE.read_text()) or {}
