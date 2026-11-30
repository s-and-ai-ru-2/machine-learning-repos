# Blood Glucose Level Prediction — Course Check `R43-T025` (Preprocessing Contract)

This directory contains an offline, CPU-only, bounded training-only numeric preprocessing component for `projects/prediction/Blood Glucose Level Prediction (Machine Learning)`.

> **Important Scope Notice:** All data in `fixture.json` and all outputs produced by `pipeline.py` are **synthetic pipeline verification only**. They are **not** observations from a real clinical blood glucose dataset and do **not** represent real-world or clinical performance.

## Preprocessing Contract

- **Training-Only Fit:** `TrainingOnlyNumericPreprocessor.fit(train_rows)` computes per-feature means and standard deviations strictly from `train_rows`. `transform()` is read-only with respect to fitted parameters.
- **Feature Order:** Enforces exact order `["x1", "x2"]`.
- **Label Set:** Enforces `label in {0, 1}` (rejects booleans and out-of-range values).
- **Missing-Value Policy:** `"reject"` — `None`, `NaN`, `Inf`, booleans, and non-numeric values raise `PreprocessingContractError`.
- **Contamination Guard:** `transform(..., check_held_out=True)` rejects any record whose `record_id` appeared in `train_record_ids_`.

## Synthetic Fixture & Fixed Stratified Split

- **Fixture (`fixture.json`):** Eight synthetic rows with `record_id` (`syn-001` through `syn-008`), `group_id` (`grp-01` through `grp-04`), `x1=[0,1,2,3,4,5,6,7]`, `x2=1`, and `label=[0,0,0,0,1,1,1,1]`.
- **Fixed Stratified, Group-Isolated Split:**
  - `train`: `["syn-001", "syn-002", "syn-005", "syn-006"]` (2 class `0`, 2 class `1`)
  - `validation`: `["syn-003", "syn-007"]` (1 class `0`, 1 class `1`)
  - `test`: `["syn-004", "syn-008"]` (1 class `0`, 1 class `1`)

## Tool Versions & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; no external NumPy, scikit-learn, or network service required).
- **Run command:**

```bash
python3 -m unittest discover -s 'projects/prediction/Blood Glucose Level Prediction (Machine Learning)/course-checks/r43-t025' -p "test_*.py"
```

## Limits & Optional Real-Data Extension

- **Limits:** Verifies training-only numeric standardization, feature order, label validation, and contamination rejection on 8 synthetic rows. Does not train a clinical blood glucose model.
- **Optional Real-Data Extension:** Any extension to real clinical/glucose datasets must separately document dataset source, license, ethics/access requirements, and patient/group-level split design.
