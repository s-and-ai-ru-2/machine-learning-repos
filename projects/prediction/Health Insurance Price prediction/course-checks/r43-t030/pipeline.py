"""R43-T030: save and reload a tiny classification pipeline (plain JSON).

SYNTHETIC DATA - pipeline verification only, not real-world performance.
Python 3 standard library only. Offline, CPU-only, no randomness.
The saved file is plain JSON text. Nothing is loaded with a code-running loader.
"""
import copy
import csv
import json
import math
import os
import sys

SEED = 42  # recorded for reproducibility; no random numbers are used
HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE_PATH = os.path.join(HERE, "fixture.csv")
CONFIG_PATH = os.path.join(HERE, "config.json")

# Fixed stratified split
SPLIT = {
    "train": ["r01", "r02", "r05", "r06"],
    "val": ["r03", "r07"],
    "test": ["r04", "r08"],
}

SCHEMA_VERSION = 1
FORMAT = "r43-t030-linear-pipeline"
FEATURE_NAMES = ["x1", "x2"]
REQUIRED_KEYS = ("schema_version", "format", "feature_names", "weights",
                 "bias", "decision_threshold")
INPUT_FIELDS = ("record_id", "x1", "x2")
TOLERANCE = 1e-9  # before-save and after-reload scores must agree within this
BANNER = "SYNTHETIC DATA - pipeline verification only, not real-world performance."


class PipelineError(ValueError):
    """Raised with a clear message when a saved file or an input is not supported."""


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


def to_inputs(rows):
    """Inference input has only record_id, x1, x2 (no label, no group)."""
    return [{"record_id": r["record_id"], "x1": r["x1"], "x2": r["x2"]} for r in rows]


def mean(values):
    return sum(values) / len(values)


def fit_pipeline(rows):
    """Nearest-centroid fit on the TRAIN split only. 0 training steps (limit is 20)."""
    train = [r for r in rows if split_of(r["record_id"]) == "train"]
    centroid = {}
    for lab in (0, 1):
        chosen = [r for r in train if r["label"] == lab]
        centroid[lab] = [mean([r["x1"] for r in chosen]),
                         mean([r["x2"] for r in chosen])]
    weights = [centroid[1][0] - centroid[0][0], centroid[1][1] - centroid[0][1]]
    middle = [(centroid[0][0] + centroid[1][0]) / 2,
              (centroid[0][1] + centroid[1][1]) / 2]
    bias = -(weights[0] * middle[0] + weights[1] * middle[1])
    return {
        "schema_version": SCHEMA_VERSION,
        "format": FORMAT,
        "feature_names": list(FEATURE_NAMES),
        "weights": weights,
        "bias": bias,
        "decision_threshold": 0.0,
        "fit": {
            "method": "nearest-centroid on train rows only",
            "train_ids": [r["record_id"] for r in train],
            "training_steps": 0,
            "seed": SEED,
        },
        "note": BANNER,
    }


def is_number(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


def validate_pipeline_dict(d):
    if not isinstance(d, dict):
        raise PipelineError("saved pipeline must be a JSON object")
    for key in REQUIRED_KEYS:
        if key not in d:
            raise PipelineError("missing key in saved pipeline: " + key)
    if d["schema_version"] != SCHEMA_VERSION:
        raise PipelineError("schema version mismatch: expected "
                            + str(SCHEMA_VERSION) + ", got " + str(d["schema_version"]))
    if d["format"] != FORMAT:
        raise PipelineError("unsupported format: " + str(d["format"]))
    if d["feature_names"] != FEATURE_NAMES:
        raise PipelineError("feature_names mismatch: expected " + str(FEATURE_NAMES)
                            + ", got " + str(d["feature_names"]))
    w = d["weights"]
    if not isinstance(w, list) or len(w) != 2 or not all(is_number(v) for v in w):
        raise PipelineError("weights must be a list of 2 numbers")
    if not is_number(d["bias"]):
        raise PipelineError("bias must be a number")
    if not is_number(d["decision_threshold"]):
        raise PipelineError("decision_threshold must be a number")


def save_pipeline(pipeline, path=CONFIG_PATH):
    validate_pipeline_dict(pipeline)
    with open(path, "w") as f:
        json.dump(pipeline, f, indent=2, sort_keys=True)
        f.write("\n")


def parse_pipeline_text(text):
    try:
        d = json.loads(text)
    except ValueError:
        raise PipelineError("saved pipeline is not valid JSON")
    validate_pipeline_dict(d)
    return d


def load_pipeline(path=CONFIG_PATH):
    with open(path) as f:
        text = f.read()
    return parse_pipeline_text(text)


def validate_input_row(row):
    if not isinstance(row, dict):
        raise PipelineError("row must be a dict")
    for name in INPUT_FIELDS:
        if name not in row:
            raise PipelineError("missing field: " + name)
    for name in sorted(row):
        if name not in INPUT_FIELDS:
            raise PipelineError("unexpected field: " + name)
    if not isinstance(row["record_id"], str) or not row["record_id"]:
        raise PipelineError("record_id must be a non-empty string")
    for name in ("x1", "x2"):
        v = row[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise PipelineError("field " + name + " must be a number")
        if not math.isfinite(v):
            raise PipelineError("field " + name + " must be finite")


def predict(pipeline, rows):
    """Return [{record_id, score, label}]. The whole batch is rejected if any row is bad."""
    validate_pipeline_dict(pipeline)
    seen = set()
    for row in rows:
        validate_input_row(row)
        rid = row["record_id"]
        if rid in seen:
            raise PipelineError("duplicate record_id: " + rid)
        seen.add(rid)
    w = pipeline["weights"]
    b = pipeline["bias"]
    t = pipeline["decision_threshold"]
    out = []
    for row in rows:
        score = w[0] * row["x1"] + w[1] * row["x2"] + b
        out.append({"record_id": row["record_id"], "score": score,
                    "label": 1 if score >= t else 0})
    return out


def max_abs_diff(before, after):
    return max(abs(x["score"] - y["score"]) for x, y in zip(before, after))


def run_round_trip(rows, path=CONFIG_PATH):
    pipeline = fit_pipeline(rows)
    save_pipeline(pipeline, path)
    loaded = load_pipeline(path)
    inputs = to_inputs(rows)
    before = predict(pipeline, inputs)
    after = predict(loaded, inputs)
    return pipeline, loaded, before, after


def load_cases(pipeline):
    cases = []
    d = copy.deepcopy(pipeline)
    d["schema_version"] = 2
    cases.append(("schema_version_mismatch", json.dumps(d)))
    d = copy.deepcopy(pipeline)
    del d["weights"]
    cases.append(("missing_key", json.dumps(d)))
    d = copy.deepcopy(pipeline)
    d["feature_names"] = ["x1", "x3"]
    cases.append(("feature_names_mismatch", json.dumps(d)))
    d = copy.deepcopy(pipeline)
    d["weights"] = [4.0]
    cases.append(("bad_weights", json.dumps(d)))
    cases.append(("invalid_json", "{not json"))
    return cases


def predict_cases():
    return [
        ("predict_missing_field", [{"record_id": "r01", "x1": 0}]),
        ("predict_unexpected_field",
         [{"record_id": "r01", "x1": 0, "x2": 1, "label": 0}]),
        ("predict_not_a_number", [{"record_id": "r01", "x1": "abc", "x2": 1}]),
        ("predict_duplicate_id", [{"record_id": "r01", "x1": 0, "x2": 1},
                                  {"record_id": "r01", "x1": 1, "x2": 1}]),
    ]


def run_load_case(text):
    try:
        parse_pipeline_text(text)
    except PipelineError as e:
        return "rejected: " + str(e)
    return "accepted"


def run_predict_case(pipeline, rows):
    try:
        predict(pipeline, rows)
    except PipelineError as e:
        return "rejected: " + str(e)
    return "accepted"


def format_report(rows, pipeline, before, after):
    diff = max_abs_diff(before, after)
    same_labels = [x["label"] for x in before] == [x["label"] for x in after]
    within = diff <= TOLERANCE
    split_text = " ".join(k + "=" + str(len(v)) for k, v in SPLIT.items())
    fit = pipeline["fit"]
    lines = [
        BANNER,
        "seed: " + str(SEED) + " (no randomness is used)",
        "fit: " + fit["method"] + " (" + " ".join(fit["train_ids"]) + "), "
        + str(fit["training_steps"]) + " training steps",
        "saved file: config.json (plain JSON, schema_version "
        + str(pipeline["schema_version"]) + ")",
        "weights: " + str(pipeline["weights"]) + " bias: " + str(pipeline["bias"]),
        "tolerance: " + str(TOLERANCE),
        "split: " + split_text,
        "",
        "record_id,split,score_before_save,score_after_load,label_before,label_after",
    ]
    for row, b, a in zip(rows, before, after):
        lines.append(",".join([row["record_id"], split_of(row["record_id"]),
                               str(b["score"]), str(a["score"]),
                               str(b["label"]), str(a["label"])]))
    lines.append("")
    lines.append("max abs score difference: " + str(diff))
    lines.append("labels identical: " + ("yes" if same_labels else "no"))
    lines.append("within tolerance: " + ("yes" if (within and same_labels) else "no"))
    lines.append("")
    lines.append("rejected clearly (no silent fallback):")
    for name, text in load_cases(pipeline):
        lines.append(name + ": " + run_load_case(text))
    for name, batch in predict_cases():
        lines.append(name + ": " + run_predict_case(pipeline, batch))
    return "\n".join(lines)


def main(config_path=CONFIG_PATH):
    rows = load_fixture()
    pipeline, loaded, before, after = run_round_trip(rows, config_path)
    print(format_report(rows, pipeline, before, after))
    same_labels = [x["label"] for x in before] == [x["label"] for x in after]
    return 0 if (max_abs_diff(before, after) <= TOLERANCE and same_labels) else 1


if __name__ == "__main__":
    sys.exit(main())
