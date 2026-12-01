# R43-T035: Train-Only Preprocessing — Fashion Detector

> **Pipeline Verification Only**: The 8-row fixture in `fixture.json` is synthetic data for offline, CPU-only pipeline verification. It is **not** observations from any real-world dataset.

## Preprocessing Contract

`TrainOnlyScaler` fits per-feature mean/std on `train` rows only in fixed `FEATURE_ORDER = ("x1", "x2")`, rejects missing/non-finite features and labels outside `{0, 1}`, and never mutates fitted statistics during `transform()`.

## Run Check

```bash
python3 -m unittest discover -s 'projects/detection/Fashion Detector/course-checks/r43-t035' -p "test_*.py"
```
