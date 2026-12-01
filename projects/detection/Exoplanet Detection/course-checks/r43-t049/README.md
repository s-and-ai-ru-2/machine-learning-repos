# Input Perturbation Robustness — Exoplanet Detection Verification

**Task ID:** R43-T049  
**Student:** Antriksh  
**Enrollment Number:** 2601010048  
**Project:** Exoplanet Detection  
**Repository:** `machine-learning-repos`  

---

## 1. Objective

This module verifies a stated robustness property of the classification pipeline: **record-order invariance with stable record IDs** alongside rejection of unsupported inputs.

For independent observations, the prediction for any given entity should depend strictly on its own feature vector and remain completely invariant to the position or ordering of rows in the input batch.

> [!IMPORTANT]
> **Synthetic Pipeline Verification:** The 8 synthetic rows are teaching examples and do **NOT** represent astronomical flux measurements or real exoplanet transit detections. Results demonstrate pipeline mechanics and interface robustness only.

---

## 2. Robustness Property: Record-Order Invariance

- **Input:** $N$ records in arbitrary sequence.
- **Transformation:** Deterministic permutation of input row order.
- **ID Alignment:** Model generates predictions keyed by stable `record_id`.
- **Assertion:** For every `record_id`:
  $$\hat{y}_{\text{orig}}(\text{ID}) = \hat{y}_{\text{permuted}}(\text{ID}) \quad \text{and} \quad \hat{P}_{\text{orig}}(\text{ID}) = \hat{P}_{\text{permuted}}(\text{ID})$$

### Unsupported Input Rejection
The pipeline rejects:
- Missing required fields (`record_id`, `x1`, `x2`).
- Duplicate `record_id` instances in a batch.
- Non-finite (`NaN`, `Inf`) feature values.
- Empty input record lists.

---

## 3. Synthetic Dataset Fixture

The fixture `synthetic_fixture.csv` contains 8 rows:

| record_id | group_id | x1 | x2 | label |
|:---|:---|:---|:---|:---|
| `rec_001` | `grp_01` | 0 | 1 | 0 |
| `rec_002` | `grp_02` | 1 | 1 | 0 |
| `rec_003` | `grp_03` | 2 | 1 | 0 |
| `rec_004` | `grp_04` | 3 | 1 | 0 |
| `rec_005` | `grp_05` | 4 | 1 | 1 |
| `rec_006` | `grp_06` | 5 | 1 | 1 |
| `rec_007` | `grp_07` | 6 | 1 | 1 |
| `rec_008` | `grp_08` | 7 | 1 | 1 |

---

## 4. Execution & Testing

### Direct Pipeline Run
```bash
python3 "projects/detection/Exoplanet Detection/course-checks/r43-t049/pipeline.py"
```

### Automated Unit Test Discovery
```bash
python3 -m unittest discover -s 'projects/detection/Exoplanet Detection/course-checks/r43-t049' -p "test_*.py"
```

---

## 5. Limitations

- Demonstrates row-order invariance for independent tabular observations; does not claim general adversarial robustness against feature noise or real astronomical flux anomalies.
