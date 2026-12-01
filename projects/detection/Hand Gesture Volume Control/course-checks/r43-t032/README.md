# R43-T032: Split Manifest — Hand Gesture Volume Control

> **Pipeline Verification Only**: The 8-row fixture in `fixture.json` is synthetic data for offline, CPU-only pipeline verification. It is **not** observations from any real-world dataset.

## Split Contract

`build_split_manifest(rows, seed=43)` produces deterministic `train` (4), `val` (2), and `test` (2) record ID lists stratified by `label` with `group_id` isolation enforced by `assert_no_group_leakage`.

## Run Check

```bash
python3 -m unittest discover -s 'projects/detection/Hand Gesture Volume Control/course-checks/r43-t032' -p "test_*.py"
```
