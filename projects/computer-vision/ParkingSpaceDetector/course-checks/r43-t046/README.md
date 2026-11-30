# Bounded CPU Smoke Run — ParkingSpaceDetector Pipeline Verification

**Task ID:** R43-T046  
**Student:** Antriksh  
**Enrollment Number:** 2601010048  
**Project:** ParkingSpaceDetector  
**Repository:** `machine-learning-repos`  

---

## 1. Purpose

This module implements a minimal, CPU-only classification smoke test for automated CI verification. Its primary objective is to prove that a classification training and evaluation pipeline can execute end-to-end reliably, produce finite losses and valid prediction shapes, adhere strictly to resource and step limits, and achieve deterministic reproducibility across environments.

> [!IMPORTANT]
> **Pipeline Verification Only:** The data points used in this test are synthetic teaching examples, **NOT** real observations or video crops from the ParkingSpaceDetector parking lot dataset. These synthetic metrics demonstrate pipeline mechanics and test harness integrity; they must never be interpreted as actual parking space occupancy detection performance.

---

## 2. Synthetic Dataset Fixture

The dataset is stored in `synthetic_fixture.csv` and contains exactly 8 rows.

### Schema
- `record_id`: Stable unique identifier for every observation (`rec_001` through `rec_008`).
- `group_id`: Stable partition group identifier (`grp_01` through `grp_08`).
- `x1`: First numerical feature: `[0, 1, 2, 3, 4, 5, 6, 7]`.
- `x2`: Second numerical feature (bias/intercept term): `[1, 1, 1, 1, 1, 1, 1, 1]`.
- `label`: Binary classification target: `[0, 0, 0, 0, 1, 1, 1, 1]`.
- `split`: Deterministic partition assignment (`train`, `val`, `test`).

### Data Table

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

## 3. Stratified Partitioning & Leakage Prevention

The 8 samples are divided into three non-overlapping partitions:
- **Train (50%, 4 samples):** 2 samples with label 0, 2 samples with label 1.
- **Validation (25%, 2 samples):** 1 sample with label 0, 1 sample with label 1.
- **Test (25%, 2 samples):** 1 sample with label 0, 1 sample with label 1.

### Integrity Guarantees:
- **No Record Leakage:** $\text{Records}_{\text{train}} \cap \text{Records}_{\text{val}} \cap \text{Records}_{\text{test}} = \emptyset$.
- **No Group Leakage:** $\text{Groups}_{\text{train}} \cap \text{Groups}_{\text{val}} \cap \text{Groups}_{\text{test}} = \emptyset$.
- **Class Stratification:** Equal positive/negative class balance maintained across all splits.

---

## 4. Classification Pipeline Architecture

The pipeline (`pipeline.py`) provides a deterministic, CPU-only linear classifier (`TinyLogisticRegression`):
- **Model:** $P(y=1|\mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b)$ with stable sigmoid clipping.
- **Objective Function:** Binary Cross-Entropy (BCE) Loss with $\epsilon$-smoothing for numerical stability.
- **Optimizer:** Stochastic Gradient Descent (SGD) updating weights and bias per sample.
- **Bounded Budget:** Exactly 1 training epoch on the 4-sample training set (yielding exactly 4 gradient update steps, well below the maximum limit of 20 steps).
- **Fixed Random Seed:** `DEFAULT_RANDOM_SEED = 42` guarantees 100% bitwise reproducibility of parameter initialization and updates.

---

## 5. Execution Instructions

### Direct Pipeline Execution
To execute the smoke run pipeline standalone:

```bash
python3 projects/computer-vision/ParkingSpaceDetector/course-checks/r43-t046/pipeline.py
```

Expected output:
```text
Executing bounded CPU smoke run pipeline...
Status: SUCCESS
Samples processed: 8
Training steps executed: 4
Train loss: 0.5487
Val loss:   0.5883
Test loss:  0.6252
Weights:    [0.18966944956322146, -0.0035173395014459208]
Bias:       -0.0021
Test predictions: [1, 1]
```

### Automated Unit Test Execution
To discover and run all unit tests:

```bash
python3 -m unittest discover -s projects/computer-vision/ParkingSpaceDetector/course-checks/r43-t046 -p "test_*.py"
```

---

## 6. Execution Limitations & Boundaries

1. **CPU Only:** Pure NumPy numerical operations; no CUDA, GPU, or hardware accelerator is required.
2. **Bounded Sample Budget:** Maximum allowed 32 samples (fixture uses 8).
3. **Bounded Step Budget:** Maximum 1 epoch and 20 gradient steps (smoke run uses 1 epoch, 4 steps).
4. **Offline & Self-Contained:** No external network access, API keys, credentials, or dataset downloads required.
5. **Fast:** Complete suite runs in ~10 milliseconds.
