# Reproducible Configuration System — Retail Price Prediction Pipeline Verification

**Task ID:** R43-T047  
**Student:** Antriksh  
**Enrollment Number:** 2601010048  
**Project:** Retail Price Prediction  
**Repository:** `machine-learning-repos`  

---

## 1. Objective

This module implements a strictly validated, JSON-serializable configuration specification and reproducible classification pipeline for automated CI and course verification.

The configuration records:
- Schema versioning (`schema_version: "1.0.0"`).
- Deterministic random seed (`seed: 42`).
- Explicit feature ordering (`feature_order: ["x1", "x2"]`).
- Target column name (`target_column: "label"`).
- Explicit, disjoint split partition IDs (`split_ids`).
- Algorithm hyperparameter settings and bounds (`algorithm`).
- Data preprocessing configuration (`preprocessing`).
- Environment dependencies and versions (`environment`).

> [!IMPORTANT]
> **Pipeline Verification Only:** The data points used in this test are synthetic teaching examples, **NOT** real observations from the Retail Price Prediction dataset. Results are exclusively used to verify pipeline mechanics, configuration validation, and bitwise reproducibility. They must never be presented as actual retail price optimization performance.

---

## 2. Synthetic Dataset Fixture

The dataset is stored in `synthetic_fixture.csv` and contains exactly 8 rows.

### Schema
- `record_id`: Stable unique identifier for every observation (`rec_001` through `rec_008`).
- `group_id`: Stable partition group identifier (`grp_01` through `grp_08`).
- `x1`: First numerical feature: `[0, 1, 2, 3, 4, 5, 6, 7]`.
- `x2`: Second numerical feature (bias/intercept term): `[1, 1, 1, 1, 1, 1, 1, 1]`.
- `label`: Binary classification target: `[0, 0, 0, 0, 1, 1, 1, 1]`.

### Data Table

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

## 3. Configuration Format & Schema Validation

The canonical configuration is defined in `config.json`:

```json
{
  "schema_version": "1.0.0",
  "seed": 42,
  "feature_order": [
    "x1",
    "x2"
  ],
  "target_column": "label",
  "split_ids": {
    "train": [
      "rec_001",
      "rec_002",
      "rec_005",
      "rec_006"
    ],
    "validation": [
      "rec_003",
      "rec_007"
    ],
    "test": [
      "rec_004",
      "rec_008"
    ]
  },
  "algorithm": {
    "name": "logistic_regression",
    "parameters": {
      "learning_rate": 0.05,
      "max_epochs": 1,
      "max_steps": 20
    }
  },
  "preprocessing": {
    "scaling": "none",
    "imputation": "none"
  },
  "environment": {
    "python_version": "3.14.6",
    "dependencies": {
      "numpy": "2.4.6"
    }
  }
}
```

### Strict Validation Rules:
1. **Unknown Keys Rejected:** Any extra top-level or nested key raises a descriptive `ConfigurationError`.
2. **Schema Version Check:** Only supported schema versions (currently `1.0.0`) are permitted.
3. **Disjoint Partition Enforced:** $\text{Train} \cap \text{Validation} \cap \text{Test} = \emptyset$. Duplicate IDs within a split or across splits raise `ConfigurationError`.
4. **Bounded Step Budget:** `max_epochs` must be 1, `max_steps` $\le 20$.
5. **Feature Ordering:** Validated against dataset records. Reordering features or specifying non-existent features raises an error.

---

## 4. Serialization, Reload, and Reproducibility

- The configuration can be saved using `save_config(config, path)` and reloaded using `load_config(path)`.
- When reloaded:
  - `reconstruct_splits()` matches the identical rows by `record_id`.
  - The model trains deterministically from `seed = 42`.
  - Predictions, probabilities, losses, weights, and bias match bit-for-bit with the original run.

---

## 5. Execution Instructions

### Direct Pipeline Run
```bash
python3 "projects/prediction/Retail Price Prediction/course-checks/r43-t047/pipeline.py"
```

### Automated Unit Test Execution
```bash
python3 -m unittest discover -s 'projects/prediction/Retail Price Prediction/course-checks/r43-t047' -p "test_*.py"
```

---

## 6. Execution Limitations & Boundaries

1. **CPU Only:** Pure NumPy operations; requires no GPU or hardware acceleration.
2. **Bounded Sample Budget:** 8 synthetic samples (maximum 32).
3. **Bounded Step Budget:** 1 epoch, 4 steps executed (maximum 20 steps).
4. **Offline:** No external datasets, network access, or credentials required.
5. **Fast:** Complete unit test suite executes in ~10 milliseconds.
