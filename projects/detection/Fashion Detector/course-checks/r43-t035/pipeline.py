"""Train-only numeric preprocessor for Fashion Detector."""

from __future__ import annotations

import math
from typing import Any

FEATURE_ORDER = ("x1", "x2")
ALLOWED_LABELS = {0, 1}


class TrainOnlyScaler:
    """Standardizes features using mean/std fitted on training rows only."""

    def __init__(self) -> None:
        self.means_: tuple[float, float] | None = None
        self.stds_: tuple[float, float] | None = None
        self.train_ids_: set[str] = set()

    def _validate_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            raise ValueError("rows must not be empty")
        for row in rows:
            for feat in FEATURE_ORDER:
                val = row.get(feat)
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                    raise ValueError(f"Missing or non-finite feature {feat} in {row.get('record_id')}")
            label = row.get("label")
            if isinstance(label, bool) or label not in ALLOWED_LABELS:
                raise ValueError(f"Invalid label {label!r} in {row.get('record_id')}")

    def fit(self, train_rows: list[dict[str, Any]]) -> "TrainOnlyScaler":
        self._validate_rows(train_rows)
        self.train_ids_ = {r["record_id"] for r in train_rows}
        means = []
        stds = []
        n = len(train_rows)
        for feat in FEATURE_ORDER:
            vals = [float(r[feat]) for r in train_rows]
            mean = sum(vals) / n
            var = sum((v - mean) ** 2 for v in vals) / n
            std = math.sqrt(var) if var > 0 else 1.0
            means.append(mean)
            stds.append(std)
        self.means_ = (means[0], means[1])
        self.stds_ = (stds[0], stds[1])
        return self

    def transform(self, rows: list[dict[str, Any]]) -> list[list[float]]:
        """Transform rows without mutating fitted statistics."""
        if self.means_ is None or self.stds_ is None:
            raise RuntimeError("Scaler must be fitted before transform()")
        self._validate_rows(rows)
        return [
            [
                (float(r[feat]) - self.means_[i]) / self.stds_[i]
                for i, feat in enumerate(FEATURE_ORDER)
            ]
            for r in rows
        ]
