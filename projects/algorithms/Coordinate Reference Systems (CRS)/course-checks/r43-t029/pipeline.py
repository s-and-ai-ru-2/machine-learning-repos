"""R43-T029: record-order robustness check on a tiny SYNTHETIC fixture.

SYNTHETIC DATA - pipeline verification only, not real-world performance.
Python 3 standard library only. Offline, CPU-only, no randomness.
"""
import csv
import os
import sys

SEED = 42  # recorded for reproducibility; no random numbers are used
HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE_PATH = os.path.join(HERE, "fixture.csv")

# Fixed stratified split
SPLIT = {
    "train": ["r01", "r02", "r05", "r06"],
    "val": ["r03", "r07"],
    "test": ["r04", "r08"],
}

THRESHOLD = 3.5  # fixed rule: predict 1 if x1 >= 3.5, else 0 (0 training steps)
N_FEATURES = 2  # every record must have exactly [x1, x2]
# Fixed re-ordering of the rows (rows are independent records, not a time series)
REORDER = ["r08", "r03", "r06", "r01", "r07", "r02", "r05", "r04"]
BANNER = "SYNTHETIC DATA - pipeline verification only, not real-world performance."


class InvalidInputError(ValueError):
    """Raised when an input is not supported. There is no fallback: it is rejected."""


def load_fixture(path=FIXTURE_PATH):
    records = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            records.append({
                "record_id": r["record_id"],
                "group_id": r["group_id"],
                "features": [int(r["x1"]), int(r["x2"])],
                "label": int(r["label"]),
            })
    return records


def validate_record(rec):
    if not isinstance(rec, dict):
        raise InvalidInputError("record must be a dict")
    if not rec.get("record_id"):
        raise InvalidInputError("missing field: record_id")
    if "features" not in rec:
        raise InvalidInputError("missing field: features")
    feats = rec["features"]
    if not isinstance(feats, (list, tuple)):
        raise InvalidInputError("features must be a list")
    if len(feats) != N_FEATURES:
        raise InvalidInputError("shape mismatch: expected " + str(N_FEATURES)
                                + " features, got " + str(len(feats)))
    for v in feats:
        if v is None:
            raise InvalidInputError("missing value in features")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise InvalidInputError("non-numeric value in features")


def predict_one(features):
    return 1 if features[0] >= THRESHOLD else 0


def predict_all(records):
    """Return {record_id: prediction}. The whole batch is rejected if any record is bad."""
    seen = set()
    for rec in records:
        validate_record(rec)
        rid = rec["record_id"]
        if rid in seen:
            raise InvalidInputError("duplicate record_id: " + rid)
        seen.add(rid)
    return {rec["record_id"]: predict_one(rec["features"]) for rec in records}


def reorder_records(records, order=REORDER):
    by_id = {rec["record_id"]: rec for rec in records}
    if sorted(order) != sorted(by_id):
        raise InvalidInputError("order must contain every record_id exactly once")
    return [by_id[rid] for rid in order]


def align(preds):
    """ID alignment: sort the predictions by record_id."""
    return sorted(preds.items())


def format_aligned(preds):
    return " ".join(rid + "=" + str(p) for rid, p in align(preds))


def is_order_invariant(records, order=REORDER):
    reordered = reorder_records(records, order)
    return align(predict_all(records)) == align(predict_all(reordered))


def rejection_cases():
    return [
        ("missing_field", [{"record_id": "r01"}]),
        ("missing_value", [{"record_id": "r01", "features": [None, 1]}]),
        ("shape_mismatch_short", [{"record_id": "r01", "features": [0]}]),
        ("shape_mismatch_long", [{"record_id": "r01", "features": [0, 1, 1]}]),
        ("unseen_token", [{"record_id": "r01", "features": ["abc", 1]}]),
        ("duplicate_id", [{"record_id": "r01", "features": [0, 1]},
                          {"record_id": "r01", "features": [1, 1]}]),
    ]


def run_case(batch):
    try:
        predict_all(batch)
    except InvalidInputError as e:
        return "rejected: " + str(e)
    return "accepted"


def format_report(records):
    reordered = reorder_records(records)
    p_orig = predict_all(records)
    p_re = predict_all(reordered)
    same = align(p_orig) == align(p_re)
    split_text = " ".join(k + "=" + str(len(v)) for k, v in SPLIT.items())
    lines = [
        BANNER,
        "seed: " + str(SEED) + " (no randomness is used)",
        "rule: predict 1 if x1 >= 3.5, else 0 (fixed rule, 0 training steps)",
        "property: reordering rows keeps the same predictions after ID alignment",
        "split: " + split_text,
        "",
        "original order:  " + " ".join(r["record_id"] for r in records),
        "reordered order: " + " ".join(r["record_id"] for r in reordered),
        "original predictions by id:  " + format_aligned(p_orig),
        "reordered predictions by id: " + format_aligned(p_re),
        "same after ID alignment: " + ("yes" if same else "no"),
        "",
        "unsupported inputs (no fallback; each is rejected):",
    ]
    for name, batch in rejection_cases():
        lines.append(name + ": " + run_case(batch))
    return "\n".join(lines)


def main():
    records = load_fixture()
    print(format_report(records))
    return 0 if is_order_invariant(records) else 1


if __name__ == "__main__":
    sys.exit(main())
