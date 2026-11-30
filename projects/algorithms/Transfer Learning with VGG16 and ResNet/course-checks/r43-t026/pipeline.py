"""Tiny smoke-test pipeline for task R43-T026.

SYNTHETIC DATA: the 8 rows in fixture.csv are made up for checking that the
code runs correctly. They are NOT observations from any real dataset, and the
results here say nothing about real-world performance.

Model: a very small logistic regression written with the standard library only
(no GPU, no downloads, no extra packages). Training is capped at 20 steps.
"""
import csv
import math
import os
import random

SEED = 26
MAX_STEPS = 20
LEARNING_RATE = 0.5

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE_PATH = os.path.join(HERE, "fixture.csv")

# Fixed stratified split: each part has one or two rows of each label (0 and 1).
SPLIT = {
    "train": ["r01", "r02", "r05", "r06"],
    "val": ["r03", "r07"],
    "test": ["r04", "r08"],
}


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


def split_rows(rows, split=SPLIT):
    by_id = {r["record_id"]: r for r in rows}
    return {name: [by_id[i] for i in ids] for name, ids in split.items()}


def sigmoid(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def features(row):
    return [row["x1"] / 7.0, row["x2"]]


def predict_proba(model, rows):
    probs = []
    for row in rows:
        x = features(row)
        z = sum(w * xi for w, xi in zip(model["w"], x)) + model["b"]
        probs.append(sigmoid(z))
    return probs


def predict(model, rows):
    return [1 if p >= 0.5 else 0 for p in predict_proba(model, rows)]


def log_loss(probs, labels):
    eps = 1e-12
    total = 0.0
    for p, y in zip(probs, labels):
        p = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(labels)


def train(train_rows, max_steps=MAX_STEPS, seed=SEED, lr=LEARNING_RATE):
    if max_steps > MAX_STEPS:
        raise ValueError("max_steps must be at most %d" % MAX_STEPS)
    rng = random.Random(seed)
    w = [rng.uniform(-0.1, 0.1) for _ in range(2)]
    b = 0.0
    labels = [r["label"] for r in train_rows]
    losses = []
    steps = 0
    for _ in range(max_steps):
        grad_w = [0.0, 0.0]
        grad_b = 0.0
        for row in train_rows:
            x = features(row)
            p = sigmoid(sum(wi * xi for wi, xi in zip(w, x)) + b)
            err = p - row["label"]
            for j in range(2):
                grad_w[j] += err * x[j]
            grad_b += err
        n = len(train_rows)
        w = [wi - lr * g / n for wi, g in zip(w, grad_w)]
        b -= lr * grad_b / n
        steps += 1
        model = {"w": w, "b": b}
        losses.append(log_loss(predict_proba(model, train_rows), labels))
    return {"w": w, "b": b, "steps": steps, "losses": losses}


def run_pipeline():
    splits = split_rows(load_fixture())
    model = train(splits["train"])
    val_probs = predict_proba(model, splits["val"])
    test_probs = predict_proba(model, splits["test"])
    return {
        "steps": model["steps"],
        "train_losses": model["losses"],
        "val_loss": log_loss(val_probs, [r["label"] for r in splits["val"]]),
        "test_predictions": predict(model, splits["test"]),
        "test_probs": test_probs,
        "split_sizes": {k: len(v) for k, v in splits.items()},
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("SYNTHETIC DATA - pipeline verification only, not real performance")
    print("steps:", result["steps"])
    print("first/last train loss:", result["train_losses"][0], result["train_losses"][-1])
    print("val loss:", result["val_loss"])
    print("test predictions:", result["test_predictions"])
    print("split sizes:", result["split_sizes"])
