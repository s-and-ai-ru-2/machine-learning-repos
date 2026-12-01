# Evidence Summary: R43-T047 Reproducible Configuration System

**Student:** Antriksh  
**Enrollment Number:** 2601010048  
**Task ID:** R43-T047  
**Project:** Retail Price Prediction  
**Repository:** `machine-learning-repos`  

---

## 1. Test Summary

- **Total Tests Discovered:** 11
- **Total Tests Passed:** 11
- **Failures / Errors:** 0
- **Execution Time:** ~0.009s
- **Harness:** Python `unittest` (`python3 -m unittest discover -s 'projects/prediction/Retail Price Prediction/course-checks/r43-t047' -p "test_*.py"`)

### Detailed Test Outcomes

| # | Test Name | Target Requirement | Outcome |
|:---|:---|:---|:---:|
| 1 | `test_config_serialization_and_reload` | JSON serialization and deep equality on reload | PASS |
| 2 | `test_feature_ordering_validation` | Explicit feature ordering enforcement | PASS |
| 3 | `test_fixture_exact_values_and_schema` | Exact 8 rows with required schema and values | PASS |
| 4 | `test_prediction_reproducibility_after_reload` | Bitwise identical predictions and weights after reload | PASS |
| 5 | `test_reject_contradictory_algorithm_settings` | Rejection of negative learning rate, excess epochs/steps | PASS |
| 6 | `test_reject_incompatible_input_shapes` | Rejection of feature dimension mismatches | PASS |
| 7 | `test_reject_invalid_or_overlapping_split_ids` | Rejection of duplicate or overlapping partition IDs | PASS |
| 8 | `test_reject_missing_required_fields` | Rejection of missing required top-level keys | PASS |
| 9 | `test_reject_unknown_fields` | Rejection of unrecognized fields at all schema levels | PASS |
| 10 | `test_reject_unsupported_schema_version` | Rejection of unsupported schema versions | PASS |
| 11 | `test_split_reconstruction_identical` | Exact identical data split reconstruction from config | PASS |

---

## 2. Negative Test Verification (Deliberate Failure)

A deliberate assertion mutation was verified:
- Mutation: `self.assertEqual(len(self.fixture_rows), 999)`
- Output: Test suite failed with exit code 1 (`AssertionError: 8 != 999`).
- Cleanly reverted: Reverted mutation; suite returned to 11/11 passing tests.

---

## 3. Environment & Dependencies

- **Python Version:** 3.14.6
- **NumPy Version:** 2.4.6
- **Device:** CPU only
- **Network / Credentials:** 100% offline, zero external downloads.
