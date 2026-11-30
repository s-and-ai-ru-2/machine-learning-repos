"""Minimal majority-class baseline for R43-T023 (Video tampering detection).

All synthetic fixture results are for pipeline verification only and do not
represent real-world or forensic performance.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence


def load_fixture(fixture_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the synthetic fixture JSON from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def fixed_stratified_split(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Mapping[str, Any]]]:
    """Return the documented fixed stratified, group-isolated split."""
    by_id = {row["record_id"]: row for row in records}
    split_ids = {
        "train": ["syn-001", "syn-002", "syn-005", "syn-006"],
        "validation": ["syn-003", "syn-007"],
        "test": ["syn-004", "syn-008"],
    }
    splits: Dict[str, List[Mapping[str, Any]]] = {}
    seen = set()
    for split_name, ids in split_ids.items():
        splits[split_name] = []
        for rid in ids:
            if rid in seen:
                raise ValueError(f"Duplicate record_id '{rid}' across splits.")
            seen.add(rid)
            splits[split_name].append(by_id[rid])
    return splits


class MajorityClassBaseline:
    """Simplest honest classification baseline: predicts training majority class."""

    def __init__(self) -> None:
        self.majority_label_: Optional[int] = None
        self.train_record_ids_: List[str] = []

    def fit(self, train_rows: Sequence[Mapping[str, Any]]) -> "MajorityClassBaseline":
        """Fit majority class using training rows only."""
        if not train_rows:
            raise ValueError("train_rows must be non-empty.")
        counts: Counter[int] = Counter()
        ids: List[str] = []
        for row in train_rows:
            label = row.get("label")
            if isinstance(label, bool) or not isinstance(label, int):
                raise ValueError(f"Invalid label {label!r} in training row {row.get('record_id')!r}.")
            counts[label] += 1
            ids.append(str(row["record_id"]))
        # Deterministic tie-break: highest count, then smallest integer label.
        self.majority_label_ = min(counts.keys(), key=lambda k: (-counts[k], k))
        self.train_record_ids_ = ids
        return self

    def predict(self, rows: Sequence[Mapping[str, Any]]) -> List[int]:
        """Predict the learned majority label without inspecting target labels."""
        if self.majority_label_ is None:
            raise RuntimeError("Baseline must be fit before calling predict().")
        return [self.majority_label_ for _ in rows]

    def evaluate_accuracy(self, eval_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Compute accuracy on held-out rows."""
        if not eval_rows:
            raise ValueError("eval_rows must be non-empty.")
        eval_ids = {str(r["record_id"]) for r in eval_rows}
        overlap = eval_ids & set(self.train_record_ids_)
        if overlap:
            raise ValueError(f"Train/eval overlap detected: {sorted(overlap)}")
        preds = self.predict(eval_rows)
        truths = [int(r["label"]) for r in eval_rows]
        correct = sum(1 for p, t in zip(preds, truths) if p == t)
        return {
            "pipeline_verification_only": True,
            "majority_label": self.majority_label_,
            "predictions": preds,
            "truths": truths,
            "accuracy": correct / len(truths),
            "n_eval": len(truths),
        }
