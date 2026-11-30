# Evidence Summary: R43-T046 Bounded CPU Smoke Run

**Student:** Antriksh  
**Enrollment Number:** 2601010048  
**Task ID:** R43-T046  
**Project:** ParkingSpaceDetector  
**Repository:** `machine-learning-repos`  

---

## 1. Test Summary

- **Total Tests Discovered:** 10
- **Total Tests Passed:** 10
- **Failures / Errors:** 0
- **Execution Time:** ~0.010s
- **Harness:** Python `unittest` (`python3 -m unittest discover -s projects/computer-vision/ParkingSpaceDetector/course-checks/r43-t046 -p "test_*.py"`)

### Detailed Test Outcomes

| # | Test Name | Target Requirement | Outcome |
|:---|:---|:---|:---:|
| 1 | `test_execution_stays_within_limits` | Bounded samples ($\le 32$), epochs ($\le 1$), steps ($\le 20$), CPU-only | PASS |
| 2 | `test_finite_outputs_and_loss` | Finite loss, non-NaN probabilities, finite weights | PASS |
| 3 | `test_invalid_input_handling` | Robust validation and error raising on corrupted schema / limits | PASS |
| 4 | `test_partition_leakage_detection` | Rejection of shared record IDs across splits | PASS |
| 5 | `test_pipeline_run_success` | Full pipeline execution status and structure | PASS |
| 6 | `test_prediction_shapes` | Correct train `(4,)`, val `(2,)`, test `(2,)` shapes | PASS |
| 7 | `test_reproducibility` | Deterministic outputs across multiple runs with seed 42 | PASS |
| 8 | `test_split_separation_and_no_leakage` | Disjoint record IDs and group IDs across partitions | PASS |
| 9 | `test_stratified_split_balance` | 50/25/25 stratified train/val/test class balance | PASS |
| 10 | `test_synthetic_fixture_exact_values` | Exact values for $x_1$, $x_2$, and labels ($N=8$) | PASS |

---

## 2. Negative Test Verification (Deliberate Failure)

A deliberate mutation of the expected sample count assertion from `8` to `999` was performed and verified:
- Command: `python3 -m unittest discover -s projects/computer-vision/ParkingSpaceDetector/course-checks/r43-t046 -p "test_*.py"`
- Result: Test suite failed as expected with non-zero exit code (code 1) and output `AssertionError: 8 != 999`.
- The test code was subsequently reverted to its verified passing state.

---

## 3. Environment & Dependencies

- **Python Version:** 3.14.6
- **NumPy Version:** 2.4.6
- **Architecture:** Darwin / macOS arm64 (CPU execution)
- **External Network / Credentials:** None required (100% offline).

---

## 4. Execution Limits & Pipeline Metrics

- **Total Samples:** 8 (Limit: $\le 32$)
- **Training Epochs:** 1 (Limit: $\le 1$)
- **Update Steps Executed:** 4 (Limit: $\le 20$)
- **Train Loss:** 0.5487 (BCE)
- **Val Loss:** 0.5883 (BCE)
- **Test Loss:** 0.6252 (BCE)
- **Device:** CPU only
