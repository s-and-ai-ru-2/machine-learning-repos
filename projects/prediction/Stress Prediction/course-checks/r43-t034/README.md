# R43-T034: Evaluation Metric Verification — Stress Prediction

> **Pipeline Verification Only**: The 8-row fixture in `fixture.json` is synthetic data for offline, CPU-only pipeline verification. It is **not** observations from any real-world or clinical dataset.

## Metric Contract

`binary_classification_metrics(y_true, y_pred, zero_division=0.0)` computes:
- `accuracy`
- `precision`, `recall`, `f1` (binary, positive class `1`)
- `macro_f1` (unweighted mean of class `0` and class `1` F1)
- Zero-denominator behavior: returns `zero_division` (`0.0`) when `TP+FP == 0`, `TP+FN == 0`, or `precision+recall == 0`.

## Run Check

```bash
python3 -m unittest discover -s 'projects/prediction/Stress Prediction/course-checks/r43-t034' -p "test_*.py"
```
