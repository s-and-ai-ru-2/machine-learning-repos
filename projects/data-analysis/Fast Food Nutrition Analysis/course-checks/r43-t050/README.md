# Saved-Pipeline Interface — Fast Food Nutrition Analysis Verification

**Task ID:** R43-T050  
**Student:** Antriksh  
**Enrollment Number:** 2601010048  
**Project:** Fast Food Nutrition Analysis  
**Repository:** `machine-learning-repos`  

---

## 1. Objective

This module defines a saved-pipeline serialization and prediction interface for classification models. It allows a trained model to be exported to a standardized, human-readable JSON file (`model.json`), reloaded into memory, and executed for inference on new observations without requiring training data or pickle files.

> [!IMPORTANT]
> **Synthetic Pipeline Verification:** The 8 synthetic rows are strictly teaching examples used to verify the saved-pipeline serialization protocol, schema validation, and inference equivalence. They do **NOT** represent real fast food nutritional attributes or dietary recommendations.

---

## 2. Saved-Pipeline Architecture

### Serialization Format (`model.json`)
- `schema_version`: Version string (`"1.0.0"`).
- `seed`: Random seed for training.
- `feature_order`: Explicit list of feature names (`["x1", "x2"]`).
- `algorithm`: Algorithm metadata (`name`, hyperparameters).
- `model_parameters`: Fitted model weights and bias.
- `preprocessing`: Preprocessing settings.

### API Interface
```python
from pipeline import load_pipeline

pipeline = load_pipeline("model.json")
predictions = pipeline.predict(new_records)
probabilities = pipeline.predict_proba(new_records)
```

### Input Validation
Input records undergo strict validation:
- All features in `feature_order` must be present.
- Feature values must be numeric and finite.
- Non-convertible types, NaNs, and Infs raise `PipelineValidationError`.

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
python3 "projects/data-analysis/Fast Food Nutrition Analysis/course-checks/r43-t050/pipeline.py"
```

### Automated Unit Test Discovery
```bash
python3 -m unittest discover -s 'projects/data-analysis/Fast Food Nutrition Analysis/course-checks/r43-t050' -p "test_*.py"
```

---

## 5. Security & Limitations

- **No Pickle:** Only secure JSON serialization is used, preventing arbitrary code execution.
- **Offline & CPU:** No network access, GPU, or credentials needed.
