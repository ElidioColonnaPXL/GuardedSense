"""Standard metrics for every split. The same numbers feed metrics.json, the sheet and the catalog."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import metrics as skm
from sklearn.preprocessing import label_binarize

from guardedsense.result import Split


def _r(x: float) -> float:
    return round(float(x), 4)


def evaluate_split(split: Split, labels: list[str]) -> dict[str, Any]:
    n_classes = len(labels)
    idx = list(range(n_classes))
    y, p = split.y_true, split.y_pred
    out: dict[str, Any] = {
        "support": int(len(y)),
        "accuracy": _r(skm.accuracy_score(y, p)),
        "balanced_accuracy": _r(skm.balanced_accuracy_score(y, p)),
        "mcc": _r(skm.matthews_corrcoef(y, p)),
    }
    for avg in ("macro", "weighted"):
        prec, rec, f1, _ = skm.precision_recall_fscore_support(
            y, p, labels=idx, average=avg, zero_division=0
        )
        out[f"precision_{avg}"] = _r(prec)
        out[f"recall_{avg}"] = _r(rec)
        out[f"f1_{avg}"] = _r(f1)

    prec, rec, f1, sup = skm.precision_recall_fscore_support(
        y, p, labels=idx, average=None, zero_division=0
    )
    out["per_class"] = {
        labels[i]: {
            "precision": _r(prec[i]),
            "recall": _r(rec[i]),
            "f1": _r(f1[i]),
            "support": int(sup[i]),
        }
        for i in idx
    }
    out["confusion_matrix"] = skm.confusion_matrix(y, p, labels=idx).tolist()

    if n_classes == 2:
        tn, fp, fn, tp = np.asarray(out["confusion_matrix"]).ravel()
        out["binary"] = {
            "positive_class": labels[1],
            "precision": _r(prec[1]),
            "recall": _r(rec[1]),
            "f1": _r(f1[1]),
            "false_positive_rate": _r(fp / (fp + tn) if fp + tn else 0.0),
            "false_negative_rate": _r(fn / (fn + tp) if fn + tp else 0.0),
        }

    if split.y_score is not None:
        s = split.y_score
        if n_classes == 2:
            present = len(np.unique(y)) == 2
            out["roc_auc"] = _r(skm.roc_auc_score(y, s[:, 1])) if present else None
            out["average_precision"] = (
                _r(skm.average_precision_score(y, s[:, 1])) if present else None
            )
        else:
            yb = label_binarize(y, classes=idx)
            per_auc, per_ap = {}, {}
            for i in idx:
                if 0 < yb[:, i].sum() < len(y):
                    per_auc[labels[i]] = _r(skm.roc_auc_score(yb[:, i], s[:, i]))
                    per_ap[labels[i]] = _r(skm.average_precision_score(yb[:, i], s[:, i]))
            out["roc_auc"] = _r(np.mean(list(per_auc.values()))) if per_auc else None
            out["average_precision"] = _r(np.mean(list(per_ap.values()))) if per_ap else None
            for name in per_auc:
                out["per_class"][name]["roc_auc"] = per_auc[name]
                out["per_class"][name]["average_precision"] = per_ap[name]
        out["log_loss"] = _r(skm.log_loss(y, np.clip(s, 1e-15, 1), labels=idx))
    return out
