"""Offline, CPU-only pipeline verification for R43-T038."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from sklearn.linear_model import LogisticRegression


FIXED_SEED = 42
EXPECTED_COLUMNS = ["record_id", "group_id", "x1", "x2", "label"]
INJECTED_WRONG_RECORD = "ccf-006"

FIXED_SPLIT = {
    "train": ("ccf-001", "ccf-004", "ccf-005", "ccf-008"),
    "validation": ("ccf-002", "ccf-007"),
    "test": ("ccf-003", "ccf-006"),
}


def load_fixture(path: str | Path) -> list[dict[str, str | int]]:
    fixture_path = Path(path)
    with fixture_path.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != EXPECTED_COLUMNS:
            raise ValueError(
                f"fixture schema must be {EXPECTED_COLUMNS}; got {reader.fieldnames}"
            )

        rows: list[dict[str, str | int]] = []
        for raw in reader:
            try:
                rows.append(
                    {
                        "record_id": raw["record_id"].strip(),
                        "group_id": raw["group_id"].strip(),
                        "x1": int(raw["x1"]),
                        "x2": int(raw["x2"]),
                        "label": int(raw["label"]),
                    }
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("fixture contains a missing or invalid value") from exc

    if len(rows) != 8:
        raise ValueError("fixture must contain exactly eight rows")

    record_ids = [str(row["record_id"]) for row in rows]
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("record_id values must be unique")
    if any(row["x2"] != 1 for row in rows):
        raise ValueError("fixture requires x2=1")
    if [row["x1"] for row in rows] != list(range(8)):
        raise ValueError("fixture requires x1=0..7")
    if [row["label"] for row in rows] != [0, 0, 0, 0, 1, 1, 1, 1]:
        raise ValueError("fixture labels must be [0,0,0,0,1,1,1,1]")

    return rows


def split_fixture(
    rows: Iterable[dict[str, str | int]],
) -> dict[str, list[dict[str, str | int]]]:
    """Apply the documented fixed, stratified 4/2/2 split by record ID."""
    by_id = {str(row["record_id"]): row for row in rows}
    split_ids = {record_id for ids in FIXED_SPLIT.values() for record_id in ids}
    if set(by_id) != split_ids:
        raise ValueError("fixed split IDs do not match fixture record IDs")

    split_rows: dict[str, list[dict[str, str | int]]] = {}
    for split_name, ids in FIXED_SPLIT.items():
        split_rows[split_name] = [by_id[record_id] for record_id in ids]

    for split_name, split_rows_in_split in split_rows.items():
        labels = {int(row["label"]) for row in split_rows_in_split}
        if split_name != "train" and labels != {0, 1}:
            raise ValueError(f"{split_name} split must contain both label strata")
    if {int(row["label"]) for row in split_rows["train"]} != {0, 1}:
        raise ValueError("train split must contain both label strata")

    return split_rows


def train_classifier(
    train_rows: Iterable[dict[str, str | int]],
) -> LogisticRegression:
    """Fit a bounded CPU-only classifier using only the training split."""
    train_rows = list(train_rows)
    if not train_rows:
        raise ValueError("train split cannot be empty")
    if len({int(row["label"]) for row in train_rows}) != 2:
        raise ValueError("train split must contain both label classes")

    classifier = LogisticRegression(
        random_state=FIXED_SEED,
        solver="liblinear",
        C=10.0,
        max_iter=1000,
    )
    features = [[int(row["x1"]), int(row["x2"])] for row in train_rows]
    labels = [int(row["label"]) for row in train_rows]
    return classifier.fit(features, labels)


def build_error_report(
    rows: Iterable[dict[str, str | int]],
    classifier: LogisticRegression,
) -> list[dict[str, str | int]]:
    report: list[dict[str, str | int]] = []
    for row in rows:
        features = [[int(row["x1"]), int(row["x2"])]]
        predicted = int(classifier.predict(features)[0])
        record_id = str(row["record_id"])
        if record_id == INJECTED_WRONG_RECORD:
            predicted = 0

        expected = int(row["label"])
        if predicted == expected:
            reason = "correct"
        elif expected == 1:
            reason = "false_negative"
        else:
            reason = "false_positive"

        report.append(
            {
                "record_id": record_id,
                "expected_value": expected,
                "predicted_value": predicted,
                "reason_category": reason,
            }
        )
    return report


def aggregate_errors(
    report: Iterable[dict[str, str | int]],
) -> dict[str, int]:
    rows = list(report)
    counts = {
        "total_rows": len(rows),
        "correct": sum(row["reason_category"] == "correct" for row in rows),
        "errors": sum(row["reason_category"] != "correct" for row in rows),
        "false_negative": sum(
            row["reason_category"] == "false_negative" for row in rows
        ),
        "false_positive": sum(
            row["reason_category"] == "false_positive" for row in rows
        ),
    }
    return counts


def write_report(path: str | Path, report: Iterable[dict[str, str | int]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=[
                "record_id",
                "expected_value",
                "predicted_value",
                "reason_category",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    fixture = load_fixture(base_dir / "fixture.csv")
    splits = split_fixture(fixture)
    classifier = train_classifier(splits["train"])
    report = build_error_report(fixture, classifier)
    write_report(base_dir / "error_report.csv", report)
    print(f"classifier={classifier.__class__.__name__}")
    print(aggregate_errors(report))
