"""R43-T028: error-analysis report on a tiny SYNTHETIC fixture.

SYNTHETIC DATA - pipeline verification only, not real-world performance.
Python 3 standard library only. Offline, CPU-only, no randomness.
"""
import csv
import os
import sys

SEED = 42  # recorded for reproducibility; no random numbers are used
HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE_PATH = os.path.join(HERE, "fixture.csv")

# Fixed stratified split (each split has one row of class 0 and one of class 1 per pair)
SPLIT = {
    "train": ["r01", "r02", "r05", "r06"],
    "val": ["r03", "r07"],
    "test": ["r04", "r08"],
}

THRESHOLD = 3.5  # fixed rule: predict 1 if x1 >= 3.5, else 0 (0 training steps)
INJECTED_RECORD_ID = "r04"  # deliberately wrong prediction goes here
INJECTED_PREDICTION = 1  # the true label of r04 is 0, so this is wrong
REASONS = ("injected_fault", "false_positive", "false_negative")
BANNER = "SYNTHETIC DATA - pipeline verification only, not real-world performance."


def load_fixture(path=FIXTURE_PATH):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "record_id": r["record_id"],
                "group_id": r["group_id"],
                "x1": int(r["x1"]),
                "x2": int(r["x2"]),
                "label": int(r["label"]),
            })
    return rows


def split_of(record_id):
    for name, ids in SPLIT.items():
        if record_id in ids:
            return name
    raise ValueError("record_id not in any split: " + record_id)


def predict(x1):
    return 1 if x1 >= THRESHOLD else 0


def make_predictions(rows, injected_id=INJECTED_RECORD_ID,
                     injected_value=INJECTED_PREDICTION):
    preds = []
    for row in rows:
        predicted = predict(row["x1"])
        injected = row["record_id"] == injected_id
        if injected:
            predicted = injected_value
        preds.append({
            "record_id": row["record_id"],
            "split": split_of(row["record_id"]),
            "expected": row["label"],
            "predicted": predicted,
            "injected": injected,
        })
    return preds


def error_rows(preds):
    errors = []
    for p in preds:
        if p["expected"] == p["predicted"]:
            continue
        if p["injected"]:
            reason = "injected_fault"
        elif p["predicted"] == 1:
            reason = "false_positive"
        else:
            reason = "false_negative"
        errors.append({
            "record_id": p["record_id"],
            "split": p["split"],
            "expected": p["expected"],
            "predicted": p["predicted"],
            "reason_category": reason,
        })
    return errors


def count_by_reason(errors):
    counts = {reason: 0 for reason in REASONS}
    for e in errors:
        counts[e["reason_category"]] += 1
    return counts


def format_report(preds, errors):
    counts = count_by_reason(errors)
    split_text = " ".join(k + "=" + str(len(v)) for k, v in SPLIT.items())
    lines = [
        BANNER,
        "seed: " + str(SEED) + " (no randomness is used)",
        "rule: predict 1 if x1 >= 3.5, else 0 (fixed rule, 0 training steps)",
        "injected fault: " + INJECTED_RECORD_ID + " forced to predict "
        + str(INJECTED_PREDICTION),
        "rows evaluated: " + str(len(preds)),
        "split: " + split_text,
        "",
        "record_id,split,expected,predicted,reason_category",
    ]
    for e in errors:
        lines.append(",".join([e["record_id"], e["split"], str(e["expected"]),
                               str(e["predicted"]), e["reason_category"]]))
    lines.append("")
    lines.append("total errors: " + str(len(errors)))
    lines.append("correct predictions: " + str(len(preds) - len(errors)))
    lines.append("errors by reason_category:")
    for reason in REASONS:
        lines.append("  " + reason + ": " + str(counts[reason]))
    return "\n".join(lines)


def main():
    rows = load_fixture()
    preds = make_predictions(rows)
    errors = error_rows(preds)
    print(format_report(preds, errors))
    return 0


if __name__ == "__main__":
    sys.exit(main())
