"""Majority-class baseline for Lung Disease Detection classification contract."""

from __future__ import annotations

from collections import Counter
from typing import Any


class MajorityClassBaseline:
    """Predicts the most frequent training label (ties broken by smallest label)."""

    def __init__(self) -> None:
        self.majority_label_: int | None = None

    def fit(self, train_rows: list[dict[str, Any]]) -> "MajorityClassBaseline":
        if not train_rows:
            raise ValueError("train_rows must not be empty")
        counts = Counter(r["label"] for r in train_rows)
        self.majority_label_ = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        return self

    def predict(self, rows: list[dict[str, Any]]) -> list[int]:
        if self.majority_label_ is None:
            raise RuntimeError("Baseline must be fitted before predict()")
        return [self.majority_label_ for _ in rows]

    def accuracy(self, rows: list[dict[str, Any]]) -> float:
        if not rows:
            raise ValueError("rows must not be empty")
        preds = self.predict(rows)
        return sum(p == r["label"] for p, r in zip(preds, rows)) / len(rows)
