"""What a model's train() hands back to the framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Split:
    """Ground truth and predictions for one evaluation split (validation, test, ...).

    y_true / y_pred hold integer class indices into TrainResult.labels.
    y_score holds class probabilities with shape (n_samples, n_classes); for a binary task a
    1-D array of positive-class scores is also accepted.
    """

    y_true: Any
    y_pred: Any
    y_score: Any | None = None

    def __post_init__(self) -> None:
        self.y_true = np.asarray(self.y_true).astype(int)
        self.y_pred = np.asarray(self.y_pred).astype(int)
        if self.y_score is not None:
            score = np.asarray(self.y_score, dtype=float)
            if score.ndim == 1:
                score = np.column_stack([1.0 - score, score])
            self.y_score = score
        if len(self.y_true) != len(self.y_pred):
            raise ValueError("y_true and y_pred differ in length")


@dataclass
class TrainResult:
    estimator: Any
    labels: list[str]
    splits: dict[str, Split]
    params: dict[str, Any] = field(default_factory=dict)
    # Optional extras the sheet shows when present
    feature_importance: dict[str, float] | None = None
    notes: list[str] = field(default_factory=list)
    data_summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.splits:
            raise ValueError("train() must return at least one evaluation split")
