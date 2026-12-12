"""Figures for the performance sheet. Every function writes one PNG and returns its file name."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics as skm
from sklearn.preprocessing import label_binarize

from guardedsense import style
from guardedsense.result import Split

MANY = 10  # above this many classes, figures switch to compact layouts


def _save(fig, out_dir: Path, name: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fixed metadata keeps PNGs byte-identical between runs with the same numbers.
    fig.savefig(out_dir / name, metadata={"Software": None})
    plt.close(fig)
    return name


def _heatmap(ax, data, labels, fmt, title, vmax=None, log=False):
    from matplotlib.colors import LogNorm, Normalize

    top = vmax or max(data.max(), 1)
    norm = LogNorm(vmin=1, vmax=top) if log else Normalize(vmin=0, vmax=top)
    shown = np.where(data > 0, data, np.nan) if log else data
    im = ax.imshow(shown, cmap=style.SEQUENTIAL, norm=norm)
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=30 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            dark = data[i, j] > 0 and norm(data[i, j]) > 0.55
            ax.text(
                j, i, fmt(data[i, j]), ha="center", va="center", fontsize=9,
                color="#ffffff" if dark else style.TEXT,
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def confusion(split: Split, labels: list[str], out_dir: Path, split_name: str) -> str:
    cm = skm.confusion_matrix(split.y_true, split.y_pred, labels=range(len(labels)))
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0) * 100
    if len(labels) > MANY:
        return _confusion_many(cm, norm, labels, out_dir, split_name)
    size = max(4.2, 0.9 * len(labels) + 2)
    fig, axes = plt.subplots(1, 2, figsize=(2 * size + 0.6, size))
    _heatmap(axes[0], cm, labels, lambda v: f"{v:,}", f"Confusion matrix, counts ({split_name}, log colour)", log=True)
    _heatmap(axes[1], norm, labels, lambda v: f"{v:.1f}%", "Row-normalised (recall per class)", vmax=100)
    fig.tight_layout()
    return _save(fig, out_dir, "confusion_matrix.png")


def _confusion_many(cm, norm, labels, out_dir: Path, split_name: str) -> str:
    """One row-normalised panel; cells show counts, empty cells stay blank."""
    n = len(labels)
    size = 0.42 * n + 2.5
    fig, ax = plt.subplots(figsize=(size + 1.2, size))
    im = ax.imshow(norm, cmap=style.SEQUENTIAL, vmin=0, vmax=100)
    ax.grid(False)
    ax.set_xticks(range(n), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix ({split_name}): colour = share of the row, numbers = samples")
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if norm[i, j] > 55 else style.TEXT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="% of actual class")
    fig.tight_layout()
    return _save(fig, out_dir, "confusion_matrix.png")


def curves(split: Split, labels: list[str], out_dir: Path, split_name: str) -> str | None:
    if split.y_score is None:
        return None
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(11, 4.6))
    if len(labels) == 2:
        targets = [(labels[1], split.y_true == 1, split.y_score[:, 1], 0)]
    else:
        yb = label_binarize(split.y_true, classes=list(range(len(labels))))
        targets = [
            (labels[i], yb[:, i].astype(bool), split.y_score[:, i], i)
            for i in range(len(labels))
            if 0 < yb[:, i].sum() < len(yb)
        ]
    many = len(targets) > MANY
    weakest = set()
    if many:  # label only the weakest classes: up to five with average precision below 0.99
        aps = {name: skm.average_precision_score(truth, score) for name, truth, score, _ in targets}
        weakest = {name for name in sorted(aps, key=aps.get)[:5] if aps[name] < 0.99}
    for k, (name, truth, score, colour_idx) in enumerate(targets):
        fpr, tpr, _ = skm.roc_curve(truth, score)
        prec, rec, _ = skm.precision_recall_curve(truth, score)
        ap = skm.average_precision_score(truth, score)
        if many and name not in weakest:
            kw = dict(color=style.NEUTRAL, lw=0.8, alpha=0.6)
            roc_label = pr_label = None
        else:
            kw = dict(color=style.series(sorted(weakest).index(name) if many else colour_idx))
            roc_label, pr_label = f"{name}  AUC {skm.auc(fpr, tpr):.3f}", f"{name}  AP {ap:.3f}"
        roc_ax.plot(fpr, tpr, label=roc_label, **kw)
        pr_ax.plot(rec, prec, label=pr_label, drawstyle="steps-post", **kw)
        if len(targets) == 1:
            pr_ax.axhline(truth.mean(), color=style.NEUTRAL, lw=1, ls="--", label=f"Chance (prevalence {truth.mean():.1%})")
    roc_ax.plot([0, 1], [0, 1], color=style.NEUTRAL, lw=1, ls="--", label="Chance")
    kind = "" if len(labels) == 2 else " one-vs-rest"
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    roc_ax.set_title(f"ROC{kind} ({split_name})")
    pr_ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    pr_ax.set_title(f"Precision-recall{kind} ({split_name})" + ("\ncoloured: classes with AP below 0.99, grey: the rest" if many else ""))
    roc_ax.legend(loc="lower right", fontsize=8.5)
    pr_ax.legend(loc="center left", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out_dir, "roc_pr_curves.png")


def per_class(report: dict, labels: list[str], out_dir: Path, split_name: str) -> str:
    names = ["precision", "recall", "f1"]
    if len(labels) > MANY:
        return _per_class_many(report, labels, names, out_dir, split_name)
    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(labels) + 2), 4.2))
    for k, metric in enumerate(names):
        values = [report["per_class"][lab][metric] for lab in labels]
        bars = ax.bar(x + (k - 1) * width, values, width - 0.03, color=style.series(k), label=metric.capitalize() if metric != "f1" else "F1")
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2, color=style.TEXT_2)
    supports = [report["per_class"][lab]["support"] for lab in labels]
    ax.set_xticks(x, [f"{lab}\n(n={s:,})" for lab, s in zip(labels, supports)])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"Per-class precision, recall and F1 ({split_name})")
    ax.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.16))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, out_dir, "per_class.png")


def _per_class_many(report: dict, labels: list[str], names: list[str], out_dir: Path, split_name: str) -> str:
    """Horizontal dot plot sorted by F1, worst class on top."""
    order = sorted(labels, key=lambda lab: report["per_class"][lab]["f1"], reverse=True)
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(order) + 1.6))
    for k, metric in enumerate(names):
        values = [report["per_class"][lab][metric] for lab in order]
        ax.scatter(values, y, s=36 if metric == "f1" else 22, color=style.series(k), zorder=3 if metric == "f1" else 2,
                   marker="o" if metric == "f1" else "|", label=metric.capitalize() if metric != "f1" else "F1")
    ax.set_yticks(y, [f"{lab} (n={report['per_class'][lab]['support']:,})" for lab in order], fontsize=8.5)
    ax.set_xlim(-0.02, 1.04)
    ax.set_xlabel("Score")
    ax.set_title(f"Per-class precision, recall and F1 ({split_name}), worst F1 on top")
    ax.legend(loc="lower left", ncols=3, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, out_dir, "per_class.png")


def confidence(split: Split, labels: list[str], out_dir: Path, split_name: str) -> str | None:
    if split.y_score is None:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1, 41)
    if len(labels) == 2:
        score = split.y_score[:, 1]
        for cls in (0, 1):
            ax.hist(score[split.y_true == cls], bins=bins, color=style.series(cls), alpha=0.7,
                    label=f"Actual {labels[cls]} (n={int((split.y_true == cls).sum()):,})", log=True)
        ax.axvline(0.5, color=style.TEXT_2, lw=1, ls="--")
        ax.set_xlabel(f"Predicted probability of {labels[1]}")
        ax.set_title(f"Score distribution by actual class ({split_name})")
    else:
        conf = split.y_score.max(axis=1)
        ok = split.y_true == split.y_pred
        ax.hist(conf[ok], bins=bins, color=style.series(0), alpha=0.7, label=f"Correct (n={int(ok.sum()):,})", log=True)
        ax.hist(conf[~ok], bins=bins, color=style.series(1), alpha=0.8, label=f"Misclassified (n={int((~ok).sum()):,})", log=True)
        ax.set_xlabel("Confidence of the predicted class")
        ax.set_title(f"Confidence, correct vs misclassified ({split_name})")
    ax.set_ylabel("Samples (log scale)")
    ax.legend()
    fig.tight_layout()
    return _save(fig, out_dir, "confidence.png")


def thresholds(split: Split, labels: list[str], out_dir: Path, split_name: str) -> str | None:
    """Binary only: what moving the alert threshold does to precision, recall and F1."""
    if split.y_score is None or len(labels) != 2:
        return None
    score = split.y_score[:, 1]
    grid = np.linspace(0.01, 0.99, 99)
    prec, rec, f1 = [], [], []
    for t in grid:
        p = (score >= t).astype(int)
        a, b, c, _ = skm.precision_recall_fscore_support(split.y_true, p, average="binary", zero_division=0)
        prec.append(a), rec.append(b), f1.append(c)
    best = int(np.argmax(f1))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(grid, prec, color=style.series(0), label="Precision")
    ax.plot(grid, rec, color=style.series(1), label="Recall")
    ax.plot(grid, f1, color=style.series(2), label="F1")
    ax.axvline(grid[best], color=style.TEXT_2, lw=1, ls="--")
    ax.annotate(f"best F1 {f1[best]:.3f} at {grid[best]:.2f}", (grid[best], f1[best]),
                xytext=(-8, -18), textcoords="offset points", fontsize=8.5, color=style.TEXT_2,
                ha="right" if grid[best] > 0.5 else "left")
    ax.set(xlabel=f"Alert threshold on P({labels[1]})", ylabel="Score", xlim=(0, 1), ylim=(0, 1.05))
    ax.set_title(f"Threshold tuning ({split_name})")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, out_dir, "thresholds.png")


def importance(feature_importance: dict[str, float] | None, out_dir: Path, top: int = 20) -> str | None:
    if not feature_importance:
        return None
    items = sorted(feature_importance.items(), key=lambda kv: kv[1], reverse=True)[:top][::-1]
    names, values = zip(*items)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(names) + 1.2))
    bars = ax.barh(names, values, color=style.series(0), height=0.7)
    ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=3, color=style.TEXT_2)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {len(names)} features")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.15)
    fig.tight_layout()
    return _save(fig, out_dir, "feature_importance.png")


def render_all(result, report_split: str, reports: dict, out_dir: Path) -> list[str]:
    style.apply()
    for old in out_dir.glob("*.png"):
        old.unlink()
    split = result.splits[report_split]
    labels = result.labels
    made = [
        confusion(split, labels, out_dir, report_split),
        curves(split, labels, out_dir, report_split),
        per_class(reports[report_split], labels, out_dir, report_split),
        thresholds(split, labels, out_dir, report_split),
        confidence(split, labels, out_dir, report_split),
        importance(result.feature_importance, out_dir),
    ]
    return [m for m in made if m]


def overview(rows: list[tuple[str, dict]], out_file: Path) -> None:
    """Cross-model comparison for the root README: one group of bars per model."""
    style.apply()
    metrics = [("balanced_accuracy", "Balanced accuracy"), ("f1_macro", "Macro F1"), ("mcc", "MCC"), ("roc_auc", "ROC AUC")]
    x = np.arange(len(rows))
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(6.5, 2.4 * len(rows) + 2), 4))
    for k, (key, label) in enumerate(metrics):
        values = [r.get(key) or 0 for _, r in rows]
        bars = ax.bar(x + (k - (len(metrics) - 1) / 2) * width, values, width - 0.03, color=style.series(k), label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2, color=style.TEXT_2)
    import textwrap

    ax.set_xticks(x, ["\n".join(w for line in name.split("\n") for w in textwrap.wrap(line, 30)) for name, _ in rows], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score on held-out split")
    ax.set_title("GuardedSense models, held-out performance")
    ax.legend(loc="upper center", ncols=len(metrics), bbox_to_anchor=(0.5, -0.3))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, metadata={"Software": None})
    plt.close(fig)
