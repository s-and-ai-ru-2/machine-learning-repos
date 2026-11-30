"""Reproducible-configuration smoke test for task R43-T027.

SYNTHETIC DATA: the 8 rows in fixture.csv are made up for checking that the
code runs correctly. They are NOT observations from any real dataset, and the
results here say nothing about real-world performance.

The run is described by a small JSON config (config.json): seed, schema
version, feature order, split IDs and algorithm settings. The config is
validated strictly: unknown or contradictory settings are rejected. Standard
library only, CPU only, no downloads.
"""
import copy
import csv
import json
import math
import os
import platform
import random
import sys

SCHEMA_VERSION = 1
MAX_STEPS = 20
FEATURES = ["x1", "x2"]
FEATURE_SCALE = {"x1": 7.0, "x2": 1.0}

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE_PATH = os.path.join(HERE, "fixture.csv")
CONFIG_PATH = os.path.join(HERE, "config.json")

DEFAULT_CONFIG = {
    "schema_version": SCHEMA_VERSION,
    "seed": 27,
    "feature_order": ["x1", "x2"],
    "split": {
        "train": ["r01", "r02", "r05", "r06"],
        "val": ["r03", "r07"],
        "test": ["r04", "r08"],
    },
    "algorithm": {
        "name": "logistic_regression",
        "max_steps": 20,
        "learning_rate": 0.5,
    },
}

TOP_KEYS = {"schema_version", "seed", "feature_order", "split", "algorithm"}
SPLIT_KEYS = {"train", "val", "test"}
ALGO_KEYS = {"name", "max_steps", "learning_rate"}


class ConfigError(ValueError):
    """The configuration has an unknown, missing or contradictory setting."""


class ShapeError(ValueError):
    """The input does not have the shape the configuration expects."""


def default_config():
    return copy.deepcopy(DEFAULT_CONFIG)


def _is_int(value):
    return type(value) is int


def _is_number(value):
    return type(value) in (int, float)


def validate_config(cfg):
    if not isinstance(cfg, dict):
        raise ConfigError("config must be a JSON object")
    unknown = set(cfg) - TOP_KEYS
    if unknown:
        raise ConfigError("unknown config field(s): " + ", ".join(sorted(unknown)))
    missing = TOP_KEYS - set(cfg)
    if missing:
        raise ConfigError("missing config field(s): " + ", ".join(sorted(missing)))
    if cfg["schema_version"] != SCHEMA_VERSION or not _is_int(cfg["schema_version"]):
        raise ConfigError("unsupported schema_version")
    if not _is_int(cfg["seed"]):
        raise ConfigError("seed must be an integer")

    order = cfg["feature_order"]
    if (not isinstance(order, list)
            or not all(isinstance(f, str) for f in order)
            or sorted(order) != sorted(FEATURES)):
        raise ConfigError("feature_order must list each of %s exactly once" % FEATURES)

    split = cfg["split"]
    if not isinstance(split, dict) or set(split) != SPLIT_KEYS:
        raise ConfigError("split must have exactly: train, val, test")
    all_ids = []
    for name in sorted(SPLIT_KEYS):
        ids = split[name]
        if (not isinstance(ids, list) or not ids
                or not all(isinstance(i, str) for i in ids)):
            raise ConfigError("split '%s' must be a non-empty list of IDs" % name)
        all_ids.extend(ids)
    if len(set(all_ids)) != len(all_ids):
        raise ConfigError("split IDs overlap or repeat (train/val/test must be separate)")

    algo = cfg["algorithm"]
    if not isinstance(algo, dict):
        raise ConfigError("algorithm must be an object")
    unknown = set(algo) - ALGO_KEYS
    if unknown:
        raise ConfigError("unknown algorithm field(s): " + ", ".join(sorted(unknown)))
    missing = ALGO_KEYS - set(algo)
    if missing:
        raise ConfigError("missing algorithm field(s): " + ", ".join(sorted(missing)))
    if algo["name"] != "logistic_regression":
        raise ConfigError("unknown algorithm name")
    if not _is_int(algo["max_steps"]) or not 1 <= algo["max_steps"] <= MAX_STEPS:
        raise ConfigError("max_steps must be an integer from 1 to %d" % MAX_STEPS)
    lr = algo["learning_rate"]
    if not _is_number(lr) or not 0 < lr <= 1:
        raise ConfigError("learning_rate must be a number above 0 and at most 1")
    return cfg


def save_config(cfg, path):
    validate_config(cfg)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
        f.write("\n")


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return validate_config(json.load(f))


def load_fixture(path=FIXTURE_PATH):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "record_id": row["record_id"],
                "group_id": row["group_id"],
                "x1": float(row["x1"]),
                "x2": float(row["x2"]),
                "label": int(row["label"]),
            })
    return rows


def split_rows(rows, cfg):
    by_id = {r["record_id"]: r for r in rows}
    out = {}
    for name in ("train", "val", "test"):
        part = []
        for record_id in cfg["split"][name]:
            if record_id not in by_id:
                raise ConfigError("split refers to unknown record_id: " + record_id)
            part.append(by_id[record_id])
        out[name] = part
    return out


def make_vectors(rows, feature_order):
    return [[row[f] / FEATURE_SCALE[f] for f in feature_order] for row in rows]


def sigmoid(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def log_loss(probs, labels):
    eps = 1e-12
    total = 0.0
    for p, y in zip(probs, labels):
        p = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(labels)


def train(X, y, cfg):
    algo = cfg["algorithm"]
    n_features = len(cfg["feature_order"])
    rng = random.Random(cfg["seed"])
    w = [rng.uniform(-0.1, 0.1) for _ in range(n_features)]
    b = 0.0
    steps = 0
    n = len(X)
    for _ in range(algo["max_steps"]):
        grad_w = [0.0] * n_features
        grad_b = 0.0
        for xi, yi in zip(X, y):
            p = sigmoid(sum(wj * xj for wj, xj in zip(w, xi)) + b)
            err = p - yi
            for j in range(n_features):
                grad_w[j] += err * xi[j]
            grad_b += err
        w = [wj - algo["learning_rate"] * g / n for wj, g in zip(w, grad_w)]
        b -= algo["learning_rate"] * grad_b / n
        steps += 1
    return {"w": w, "b": b, "steps": steps, "n_features": n_features}


def predict_proba(model, X):
    if not isinstance(X, list):
        raise ShapeError("input must be a list of feature vectors")
    probs = []
    for xi in X:
        if (not isinstance(xi, list) or len(xi) != model["n_features"]
                or not all(_is_number(v) for v in xi)):
            raise ShapeError(
                "each input row must be a list of %d numbers" % model["n_features"]
            )
        probs.append(sigmoid(sum(w * v for w, v in zip(model["w"], xi)) + model["b"]))
    return probs


def environment_versions():
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": os.path.basename(sys.executable),
        "dependencies": "none (standard library only)",
    }


def run_pipeline(cfg):
    validate_config(cfg)
    splits = split_rows(load_fixture(), cfg)
    order = cfg["feature_order"]
    X_train = make_vectors(splits["train"], order)
    y_train = [r["label"] for r in splits["train"]]
    model = train(X_train, y_train, cfg)
    train_probs = predict_proba(model, X_train)
    val_probs = predict_proba(model, make_vectors(splits["val"], order))
    test_probs = predict_proba(model, make_vectors(splits["test"], order))
    return {
        "split_ids": {k: [r["record_id"] for r in v] for k, v in splits.items()},
        "steps": model["steps"],
        "train_loss": log_loss(train_probs, y_train),
        "val_probs": val_probs,
        "test_probs": test_probs,
        "test_predictions": [1 if p >= 0.5 else 0 for p in test_probs],
    }


if __name__ == "__main__":
    config = load_config()
    result = run_pipeline(config)
    print("SYNTHETIC DATA - pipeline verification only, not real performance")
    print("config:", json.dumps(config, sort_keys=True))
    print("split ids:", result["split_ids"])
    print("steps:", result["steps"])
    print("train loss:", result["train_loss"])
    print("test predictions:", result["test_predictions"])
    print("environment:", json.dumps(environment_versions(), sort_keys=True))
