# Grade Prediction — Course Check `R43-T021` (Dataset Contract)

This directory contains an offline, CPU-only, bounded schema validation and pipeline verification component for `projects/prediction/Grade_Prediction`.

> **Important Scope Notice:** All data in `fixture.json` and all metrics produced by `pipeline.py` are **synthetic pipeline verification only**. They are **not** observations from the Kaggle *Students Performance in Exams* dataset (`grades.csv`) and do **not** represent real-world or clinical performance.

## Data Contract

Every classification input record must contain five required fields:

| Field | Type / Constraint | Failure Behavior |
| :--- | :--- | :--- |
| `record_id` | Non-empty, unique `str` | Reports `(record_id, "record_id", reason)` on missing, blank, non-string, or duplicate ID |
| `group_id` | Non-empty `str` | Reports `(record_id, "group_id", reason)` on missing, blank, or non-string ID |
| `x1` | Finite scalar `int` or `float` (`bool` rejected) | Reports `(record_id, "x1", reason)` on missing, text, tensor/sequence, boolean, or `NaN`/`Inf` |
| `x2` | Finite scalar `int` or `float` (`bool` rejected) | Reports `(record_id, "x2", reason)` on missing, text, tensor/sequence, boolean, or `NaN`/`Inf` |
| `label` | Scalar `int` in `{0, 1}` (`bool` rejected) | Reports `(record_id, "label", reason)` on missing, text, tensor/sequence, boolean, or out-of-range value |

`validate_schema` accounts for every input record and never silently drops invalid rows.

## Synthetic Fixture & Fixed Stratified Split

- **Fixture (`fixture.json`):** Eight synthetic rows with stable `record_id` (`syn-001` through `syn-008`), stable `group_id` (`grp-01` through `grp-04`), `x1=[0,1,2,3,4,5,6,7]`, `x2=1`, and `label=[0,0,0,0,1,1,1,1]`.
- **Fixed Stratified Split (`seed=43021`):**
  - `train`: 4 records (2 class `0`, 2 class `1`)
  - `validation`: 2 records (1 class `0`, 1 class `1`)
  - `test`: 2 records (1 class `0`, 1 class `1`)
  - All splits are strictly disjoint by `record_id`.

## Tool Versions & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; no external NumPy, scikit-learn, or network service required).
- **Run command:**

```bash
python3 -m unittest discover -s projects/prediction/Grade_Prediction/course-checks/r43-t021 -p "test_*.py"
```

## Limits & Optional Real-Data Extension

- **Limits:** This component verifies input schema enforcement, explicit failure reporting, and deterministic stratified splitting on 8 synthetic rows. It does not train or evaluate a real-world grade prediction model.
- **Optional Real-Data Extension:** If extending this contract to real data (such as the [Kaggle Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) dataset referenced in `../../README.md`), separately document:
  1. **Source & Version:** Exact dataset URL/slug and file checksum.
  2. **License:** Dataset license terms from the upstream provider.
  3. **Access Requirements:** Authentication/CLI requirements (e.g., Kaggle API credentials; never commit raw datasets or credentials).
  4. **Split Design:** Group-aware or stratified split strategy preventing student/cohort leakage across train, validation, and test partitions.
