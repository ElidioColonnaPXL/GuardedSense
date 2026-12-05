"""GS-XXXX: __TITLE__.

train() loads the data, fits the model and returns predictions for each held-out split.
The framework does everything else: metrics, figures, metrics.json, the sheet and the catalog.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.model_selection import train_test_split

from guardedsense import Split, TrainResult
from guardedsense.data import require

LABELS = ["benign", "malicious"]  # index 0, 1, ... must match the integer labels


def train(data_dir: Path, seed: int | None = None) -> TrainResult:
    seed = 1337 if seed is None else seed
    folder = require("CHANGE-ME", data_dir)
    raise NotImplementedError(f"load features from {folder}, then fit and evaluate")

    X, y = ..., ...
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    model = ...
    model.fit(X_train, y_train)
    return TrainResult(
        estimator=model,
        labels=LABELS,
        splits={"test": Split(y_test, model.predict(X_test), model.predict_proba(X_test))},
        params={"random_state": seed},
        feature_importance=None,      # {feature: weight} to get a feature chart
        data_summary={"samples": len(y)},
        notes=[],
    )
