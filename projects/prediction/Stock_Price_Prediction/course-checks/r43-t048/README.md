# Error Analysis Pipeline — Stock Price Prediction Verification

**Task ID:** R43-T048  
**Student:** Antriksh  
**Enrollment Number:** 2601010048  
**Project:** Stock Price Prediction  
**Repository:** `machine-learning-repos`  

---

## 1. Objective

This module implements an automated classification error-analysis reporting framework for pipeline verification. The framework evaluates model predictions against expected ground-truth labels and generates a structured error report detailing:
- Exact misclassified observation `record_id`.
- Expected vs predicted labels.
- Standardized reason category (`injected_test_error`, `threshold_boundary`, or `classification_mismatch`).
- Consistent aggregate metrics (`total_records`, `correct_count`, `error_count`, `errors_by_category`).

To guarantee testability, a deterministic injected error is added at observation `rec_004`.

> [!IMPORTANT]
> **Synthetic Pipeline Verification:** The 8 synthetic fixture rows and the injected error are designed exclusively for verifying the reporting harness and CI workflows. They do **NOT** reflect actual stock market movements, trading signals, or real stock price prediction accuracy.

---

## 2. Synthetic Dataset Fixture

The fixture `synthetic_fixture.csv` contains 8 rows:

| record_id | group_id | x1 | x2 | label | split |
|:---|:---|:---|:---|:---|:---|
| `rec_001` | `grp_01` | 0 | 1 | 0 | `train` |
| `rec_002` | `grp_02` | 1 | 1 | 0 | `train` |
| `rec_003` | `grp_03` | 2 | 1 | 0 | `val` |
| `rec_004` | `grp_04` | 3 | 1 | 0 | `test` |
| `rec_005` | `grp_05` | 4 | 1 | 1 | `train` |
| `rec_006` | `grp_06` | 5 | 1 | 1 | `train` |
| `rec_007` | `grp_07` | 6 | 1 | 1 | `val` |
| `rec_008` | `grp_08` | 7 | 1 | 1 | `test` |

---

## 3. Error Report Schema

An error report includes:
1. `summary`: Total counts, error rate, and category breakdown.
2. `detailed_errors`: List containing **only** incorrect predictions with fields `record_id`, `expected`, `predicted`, and `reason_category`. Correct predictions are excluded.

---

## 4. Execution & Testing

### Direct Pipeline Run
```bash
python3 projects/prediction/Stock_Price_Prediction/course-checks/r43-t048/pipeline.py
```

### Automated Unit Test Discovery
```bash
python3 -m unittest discover -s projects/prediction/Stock_Price_Prediction/course-checks/r43-t048 -p "test_*.py"
```

---

## 5. Limitations

- Pure CPU, offline execution with synthetic data.
- Does not download live financial market data or predict financial outcomes.
