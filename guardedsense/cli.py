"""python -m guardedsense <command>

  validate                 check model metadata, datasets and generated files
  data list | fetch NAME   manage datasets (downloaded to data/, never committed)
  train MODEL|all          train, evaluate, save the model to artifacts/ and rebuild its sheet
  report MODEL|all         rebuild sheets from reports/metrics.json (no retraining)
  catalog                  rebuild the catalog and overview chart in the root README
  new DOMAIN SLUG          scaffold a model folder from templates/model
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import sys
from pathlib import Path

import jsonschema

from guardedsense import paths, sheet
from guardedsense.registry import find, load_datasets, load_models
from guardedsense.schema import DATASET_SCHEMA, MODEL_SCHEMA


def cmd_validate(_args) -> int:
    errors: list[str] = []
    datasets = load_datasets()
    for name, spec in datasets.items():
        for e in jsonschema.Draft202012Validator(DATASET_SCHEMA).iter_errors(spec):
            errors.append(f"datasets.yml:{name}: {e.message}")

    models = load_models()
    seen: dict[str, str] = {}
    for m in models:
        where = m.path.relative_to(paths.ROOT)
        for e in jsonschema.Draft202012Validator(MODEL_SCHEMA).iter_errors(m.meta):
            errors.append(f"{where}/model.yml: {e.message}")
        mid = m.meta.get("id")
        if mid in seen:
            errors.append(f"{where}: id {mid} already used by {seen[mid]}")
        seen[mid] = str(where)
        if m.meta.get("dataset") not in datasets:
            errors.append(f"{where}: dataset {m.meta.get('dataset')!r} is not in datasets/datasets.yml")
        if m.path.parent.name != m.meta.get("domain"):
            errors.append(f"{where}: folder is under {m.path.parent.name}/ but domain is {m.meta.get('domain')}")
        for required in ("model.py", "README.md"):
            if not (m.path / required).exists():
                errors.append(f"{where}: missing {required}")
        readme = (m.path / "README.md").read_text() if (m.path / "README.md").exists() else ""
        if sheet.SHEET_START not in readme:
            errors.append(f"{where}/README.md: missing {sheet.SHEET_START} marker")
        for nb in m.meta.get("notebooks", []):
            nb_path = m.path / nb
            if not nb_path.exists():
                errors.append(f"{where}: notebook {nb} not found")
            elif re.search(r"HTB\{[^}]*\}", nb_path.read_text(errors="ignore")):
                errors.append(f"{where}: {nb} contains an HTB flag; run tools/clean_notebook.py on it")
        metrics = m.metrics()
        if metrics:
            if metrics.get("report_split") not in metrics.get("splits", {}):
                errors.append(f"{where}: metrics.json has no {metrics.get('report_split')} split")
            for fig in metrics.get("figures", []):
                if not (m.figures_dir / fig).exists():
                    errors.append(f"{where}: figure {fig} listed in metrics.json is missing")
            if not sheet.write_sheet(m, check=True):
                errors.append(f"{where}/README.md: performance sheet is stale, run python -m guardedsense report {m.slug}")
    if not sheet.write_catalog(models, check=True):
        errors.append("README.md: catalog is stale, run python -m guardedsense catalog")
    for e in errors:
        print(f"ERROR {e}")
    print(f"{len(models)} models, {len(datasets)} datasets, {len(errors)} errors")
    return 1 if errors else 0


def cmd_data(args) -> int:
    from guardedsense import data

    datasets = load_datasets()
    if args.action == "list":
        for name, spec in datasets.items():
            state = "ok" if not data.verify(name) else "not fetched"
            print(f"{name:24} {state:12} {spec['title']}")
        return 0
    if not args.name:
        raise SystemExit("data fetch needs a dataset name")
    data.fetch(args.name, local=[Path(p).expanduser() for p in args.local] if args.local else None)
    return 0


def _environment() -> dict[str, str]:
    import sklearn

    env = {"python": platform.python_version(), "scikit-learn": sklearn.__version__}
    try:
        import torch

        env["torch"] = torch.__version__
    except ImportError:
        pass
    return env


def cmd_train(args) -> int:
    import joblib

    from guardedsense import plots
    from guardedsense.evaluate import evaluate_split

    from guardedsense import data

    datasets = load_datasets()
    for m in find(args.model):
        print(f"== {m.id} {m.slug}")
        name = m.meta["dataset"]
        if args.model == "all" and datasets.get(name, {}).get("manual") and data.verify(name):
            print(f"   skipped: {name} is a manual dataset and is not in data/{name}/ (see datasets/datasets.yml)")
            continue
        result = m.module().train(paths.DATA_DIR, args.seed)
        reports = {name: evaluate_split(split, result.labels) for name, split in result.splits.items()}
        report_split = m.meta["report_split"]
        if report_split not in reports:
            raise SystemExit(f"{m.slug}: train() returned no {report_split!r} split")
        figures = plots.render_all(result, report_split, reports, m.figures_dir)
        metrics = {
            "id": m.id,
            "model": m.slug,
            "labels": result.labels,
            "report_split": report_split,
            "primary_metric": m.meta["primary_metric"],
            "seed": result.params.get("random_state", args.seed),
            "environment": _environment(),
            "data_summary": result.data_summary,
            "params": result.params,
            "notes": result.notes,
            "figures": figures,
            "splits": reports,
        }
        m.reports_dir.mkdir(parents=True, exist_ok=True)
        m.metrics_file.write_text(json.dumps(metrics, indent=2) + "\n")
        sheet.write_sheet(m)
        paths.ARTIFACTS_DIR.mkdir(exist_ok=True)
        artifact = paths.ARTIFACTS_DIR / f"{m.slug}.joblib"
        joblib.dump(result.estimator, artifact)
        primary = m.meta["primary_metric"]
        print(f"   {primary} = {reports[report_split].get(primary)} on {report_split}; model saved to {artifact.relative_to(paths.ROOT)}")
    return cmd_catalog(argparse.Namespace(check=False))


def cmd_report(args) -> int:
    stale = 0
    for m in find(args.model):
        ok = sheet.write_sheet(m, check=args.check)
        if args.check and not ok:
            print(f"stale: {m.slug}")
            stale += 1
    return 1 if stale else 0


def cmd_catalog(args) -> int:
    models = load_models()
    if args.check:
        ok = sheet.write_catalog(models, check=True)
        print("catalog up to date" if ok else "catalog is stale, run python -m guardedsense catalog")
        return 0 if ok else 1
    from guardedsense import plots

    rows = [(f"{m.id}\n{m.meta['title']}", m.metrics()["splits"][m.meta["report_split"]]) for m in models if m.metrics()]
    if rows:
        plots.overview(rows, paths.ROOT / "reports" / "overview.png")
    sheet.write_catalog(models)
    print(f"catalog written for {len(models)} models")
    return 0


def cmd_new(args) -> int:
    models = load_models()
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", args.slug):
        raise SystemExit("slug must be lowercase words joined by hyphens")
    target = paths.MODELS_DIR / args.domain / args.slug
    if target.exists():
        raise SystemExit(f"{target} already exists")
    numbers = [int(m.id.split("-")[1]) for m in models if re.fullmatch(r"GS-\d{4}", m.id)]
    new_id = f"GS-{(max(numbers) + 1) if numbers else 1:04d}"
    shutil.copytree(paths.TEMPLATE_DIR, target)
    for f in target.rglob("*"):
        if f.is_file():
            f.write_text(
                f.read_text()
                .replace("GS-XXXX", new_id)
                .replace("__DOMAIN__", args.domain)
                .replace("__SLUG__", args.slug)
                .replace("__TITLE__", args.title or args.slug.replace("-", " ").capitalize())
            )
    print(f"created {target} as {new_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="guardedsense", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate").set_defaults(func=cmd_validate)
    d = sub.add_parser("data")
    d.add_argument("action", choices=["list", "fetch"])
    d.add_argument("name", nargs="?")
    d.add_argument("--from", dest="local", nargs="+", help="use local copies instead of downloading")
    d.set_defaults(func=cmd_data)
    t = sub.add_parser("train")
    t.add_argument("model", help="slug, id (GS-0001) or all")
    t.add_argument("--seed", type=int, default=None, help="override the model's own default seed")
    t.set_defaults(func=cmd_train)
    r = sub.add_parser("report")
    r.add_argument("model", nargs="?", default="all")
    r.add_argument("--check", action="store_true")
    r.set_defaults(func=cmd_report)
    c = sub.add_parser("catalog")
    c.add_argument("--check", action="store_true")
    c.set_defaults(func=cmd_catalog)
    n = sub.add_parser("new")
    n.add_argument("domain", choices=MODEL_SCHEMA["properties"]["domain"]["enum"])
    n.add_argument("slug")
    n.add_argument("--title")
    n.set_defaults(func=cmd_new)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
