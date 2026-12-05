"""Download datasets listed in datasets/datasets.yml into data/<name>/ and verify their hashes."""

from __future__ import annotations

import hashlib
import io
import shutil
import zipfile
from pathlib import Path

import requests

from guardedsense import paths
from guardedsense.registry import load_datasets


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_dir(name: str, data_dir: Path = paths.DATA_DIR) -> Path:
    return data_dir / name


def verify(name: str, data_dir: Path = paths.DATA_DIR) -> list[str]:
    """Return a list of problems; empty means every file is present with the right hash."""
    spec = load_datasets()[name]
    problems = []
    for f in spec["files"]:
        target = dataset_dir(name, data_dir) / f["name"]
        if not target.exists():
            problems.append(f"{target} is missing")
        elif sha256(target) != f["sha256"]:
            problems.append(f"{target} has the wrong SHA-256 (expected {f['sha256']})")
    return problems


def fetch(name: str, data_dir: Path = paths.DATA_DIR, local: list[Path] | None = None) -> Path:
    datasets = load_datasets()
    if name not in datasets:
        raise SystemExit(f"unknown dataset {name!r}; known: {', '.join(datasets)}")
    spec = datasets[name]
    out = dataset_dir(name, data_dir)
    out.mkdir(parents=True, exist_ok=True)
    local_by_name = {p.name: p for p in (local or [])}

    for f in spec["files"]:
        target = out / f["name"]
        if target.exists() and sha256(target) == f["sha256"]:
            print(f"ok      {target}")
            continue
        if f["name"] in local_by_name or (local and len(spec["files"]) == 1):
            src = local_by_name.get(f["name"], local[0] if local else None)
            shutil.copyfile(src, target)
            print(f"copied  {src} -> {target}")
        elif spec.get("manual") or "url" not in f:
            raise SystemExit(f"{name} must be placed by hand in {out}: {spec.get('notes', '')}")
        else:
            print(f"fetch   {f['url']}")
            resp = requests.get(f["url"], timeout=120)
            resp.raise_for_status()
            if f.get("member"):
                with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                    target.write_bytes(z.read(f["member"]))
            else:
                target.write_bytes(resp.content)
        got = sha256(target)
        if got != f["sha256"]:
            raise SystemExit(f"{target}: SHA-256 {got} does not match {f['sha256']}")
    return out


def require(name: str, data_dir: Path = paths.DATA_DIR) -> Path:
    """Used by model code: make sure the dataset is present, fetching it if needed."""
    if verify(name, data_dir):
        fetch(name, data_dir)
    return dataset_dir(name, data_dir)
