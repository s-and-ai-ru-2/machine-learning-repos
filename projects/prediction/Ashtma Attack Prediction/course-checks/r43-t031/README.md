# R43-T031: Data Contract Validator — Ashtma Attack Prediction

> **Pipeline Verification Only**: The 8-row fixture in `fixture.json` is synthetic data for offline, CPU-only pipeline verification. It is **not** observations from any real-world or clinical dataset and must not be used for clinical performance claims.

## Data Contract

Each record requires:
- `record_id` (non-empty `str`, unique)
- `group_id` (non-empty `str`)
- `x1`, `x2` (finite `int` or `float`, excluding `bool`)
- `label` (`int` in `{0, 1}`)

`validate_records(rows)` checks every row without silently dropping records and returns `(is_valid, errors)` where each error includes `record_id`, `field`, and `reason`.

## Fixed Stratified Split (Seed 43)

- `train`: `rec-01`, `rec-02`, `rec-05`, `rec-06` (labels `0, 0, 1, 1`)
- `val`: `rec-03`, `rec-07` (labels `0, 1`)
- `test`: `rec-04`, `rec-08` (labels `0, 1`)

## Run Check

```bash
python3 -m unittest discover -s 'projects/prediction/Ashtma Attack Prediction/course-checks/r43-t031' -p "test_*.py"
```
