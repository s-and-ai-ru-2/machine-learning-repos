# R43-T033: Minimal Baseline — Lung Disease Detection

> **Pipeline Verification Only**: The 8-row fixture in `fixture.json` is synthetic data for offline, CPU-only pipeline verification. It is **not** observations from any real-world or clinical dataset.

## Baseline

`MajorityClassBaseline` fits on `train` rows only and predicts the most frequent `label` (tie-broken to smallest label).

## Run Check

```bash
python3 -m unittest discover -s 'projects/detection/Lung-Disease-Detection-main/course-checks/r43-t033' -p "test_*.py"
```
