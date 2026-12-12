"""Render the performance sheet (per model) and the catalog (root README) from metrics.json."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from guardedsense import paths
from guardedsense.registry import Model

SHEET_START, SHEET_END = "<!-- sheet:start -->", "<!-- sheet:end -->"
CAT_START, CAT_END = "<!-- catalog:start -->", "<!-- catalog:end -->"

METRIC_NAMES = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "f1_macro": "Macro F1",
    "f1_weighted": "Weighted F1",
    "precision_macro": "Macro precision",
    "recall_macro": "Macro recall",
    "mcc": "MCC",
    "roc_auc": "ROC AUC",
    "average_precision": "PR AUC (AP)",
}
HEADLINE = ["accuracy", "balanced_accuracy", "f1_macro", "mcc", "roc_auc", "average_precision"]

FIGURE_CAPTIONS = {
    "confusion_matrix.png": "Confusion matrix. The right panel divides each row by its total, so small classes show their real recall.",
    "roc_pr_curves.png": "ROC and precision-recall curves. With imbalanced classes the precision-recall view is the honest one.",
    "per_class.png": "Precision, recall and F1 for each class, with the number of samples under each label.",
    "thresholds.png": "How the alert threshold trades precision against recall. Pick it for the analyst workload you can afford.",
    "confidence.png": "How confident the model is. Low-confidence predictions are where errors cluster and where triage should look first.",
    "feature_importance.png": "Features the model leans on most.",
}


def fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def replace_between(text: str, start: str, end: str, body: str) -> str:
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        raise ValueError(f"markers {start} ... {end} not found")
    return pattern.sub(lambda _: f"{start}\n{body.strip()}\n{end}", text)


def render_sheet(model: Model, metrics: dict[str, Any]) -> str:
    rs = metrics["report_split"]
    rep = metrics["splits"][rs]
    out = [
        f"_Generated from [reports/metrics.json](reports/metrics.json) by `python -m guardedsense train {model.slug}`. "
        "Do not edit this section by hand._",
        "",
        f"### Headline ({rs} split, {rep['support']:,} samples)",
        "",
        "| " + " | ".join(METRIC_NAMES[k] for k in HEADLINE) + " |",
        "| " + " | ".join("---:" for _ in HEADLINE) + " |",
        "| " + " | ".join(fmt(rep.get(k)) for k in HEADLINE) + " |",
        "",
    ]
    if "binary" in rep:
        b = rep["binary"]
        out += [
            f"At the default 0.5 threshold, for the positive class **{b['positive_class']}**: precision {b['precision']:.4f}, "
            f"recall {b['recall']:.4f}, false positive rate {b['false_positive_rate']:.4f} "
            f"and false negative rate {b['false_negative_rate']:.4f}.",
            "",
        ]
    if len(metrics["splits"]) > 1:
        cols = ["support", "accuracy", "balanced_accuracy", "f1_macro", "mcc", "roc_auc"]
        out += [
            "### All splits",
            "",
            "| Split | Samples | " + " | ".join(METRIC_NAMES[c] for c in cols[1:]) + " |",
            "| --- | " + " | ".join("---:" for _ in cols) + " |",
        ]
        for name, r in metrics["splits"].items():
            out.append(f"| {name} | " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
        out.append("")

    has_auc = any("roc_auc" in v for v in rep["per_class"].values())
    out += [
        f"### Per class ({rs})",
        "",
        "| Class | Precision | Recall | F1 | Support" + (" | ROC AUC | AP |" if has_auc else " |"),
        "| --- | ---: | ---: | ---: | ---:" + (" | ---: | ---: |" if has_auc else " |"),
    ]
    for name, c in rep["per_class"].items():
        row = f"| {name} | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['support']:,}"
        if has_auc:
            row += f" | {fmt(c.get('roc_auc'))} | {fmt(c.get('average_precision'))}"
        out.append(row + " |")
    out.append("")

    out += ["### Figures", ""]
    for fig in metrics["figures"]:
        out += [f"![{fig}](reports/figures/{fig})", "", f"_{FIGURE_CAPTIONS.get(fig, '')}_", ""]

    if metrics.get("data_summary"):
        out += ["### Data", ""] + [f"- **{k}**: {fmt(v)}" for k, v in metrics["data_summary"].items()] + [""]
    if metrics.get("params"):
        out += ["### Training parameters", ""] + [f"- `{k}` = `{v}`" for k, v in metrics["params"].items()] + [""]
    if metrics.get("notes"):
        out += ["### Notes from training", ""] + [f"- {n}" for n in metrics["notes"]] + [""]
    env = metrics.get("environment", {})
    out.append(
        f"Seed `{metrics.get('seed')}`; scikit-learn {env.get('scikit-learn', '?')}, "
        + (f"PyTorch {env['torch']}, " if env.get("torch") else "")
        + f"Python {env.get('python', '?')}."
    )
    return "\n".join(out)


def write_sheet(model: Model, check: bool = False) -> bool:
    """Returns True when the README is up to date (or was updated)."""
    metrics = model.metrics()
    readme = model.path / "README.md"
    text = readme.read_text()
    body = render_sheet(model, metrics) if metrics else "_Not trained yet. Run `python -m guardedsense train " + model.slug + "`._"
    new = replace_between(text, SHEET_START, SHEET_END, body)
    if check:
        return new == text
    readme.write_text(new)
    return True


def render_catalog(models: list[Model]) -> str:
    rows = [
        "| ID | Model | Domain | Task | Algorithm | Dataset | Accuracy | Macro F1 | ROC AUC | Status |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    gallery = []
    for m in models:
        rel = m.path.relative_to(paths.ROOT).as_posix()
        metrics = m.metrics()
        rep = metrics["splits"][metrics["report_split"]] if metrics else {}
        rows.append(
            f"| [{m.id}]({rel}/) | [{m.meta['title']}]({rel}/README.md) | {m.meta['domain']} | {m.meta['task']} "
            f"| {m.meta['algorithm']} | {m.meta['dataset']} | {fmt(rep.get('accuracy'))} | {fmt(rep.get('f1_macro'))} "
            f"| {fmt(rep.get('roc_auc'))} | {m.meta['status']} |"
        )
        if metrics:
            figs = [f for f in ("confusion_matrix.png", "roc_pr_curves.png") if f in metrics["figures"]]
            imgs = " ".join(f'<img src="{rel}/reports/figures/{f}" width="48%">' for f in figs)
            gallery += [
                f"### [{m.id}: {m.meta['title']}]({rel}/README.md#performance-sheet)",
                "",
                m.meta["summary"],
                "",
                f"{imgs}",
                "",
            ]
    head = f"Scores are on each model's held-out {', '.join(sorted({m.meta['report_split'] for m in models})) or 'test'} split. This section is generated by `python -m guardedsense catalog`."
    body = [head, "", *rows, ""]
    if any(m.metrics() for m in models):
        body += ["![Model overview](reports/overview.png)", "", "## Performance at a glance", "", *gallery]
    return "\n".join(body)


def write_catalog(models: list[Model], check: bool = False, readme: Path = paths.README) -> bool:
    text = readme.read_text()
    new = replace_between(text, CAT_START, CAT_END, render_catalog(models))
    if check:
        return new == text
    readme.write_text(new)
    return True
