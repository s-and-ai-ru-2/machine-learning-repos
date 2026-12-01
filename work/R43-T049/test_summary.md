# Evidence Summary: R43-T049 Exoplanet Detection Robustness Verification

**Student:** Antriksh  
**Enrollment Number:** 2601010048  
**Task ID:** R43-T049  
**Project:** Exoplanet Detection  
**Repository:** `machine-learning-repos`  

---

## 1. Test Summary
- **Tests Discovered & Passed:** 5 / 5
- **Execution Time:** ~0.010s
- **Command:** `python3 -m unittest discover -s 'projects/detection/Exoplanet Detection/course-checks/r43-t049' -p "test_*.py"`

## 2. Robustness Check Findings
- Reordered observations across multiple random permutations and reverse ordering.
- When aligned by stable `record_id`, 100% of prediction labels and probabilities matched bitwise before and after reordering.
- Invalid inputs (missing fields, duplicate IDs, non-finite values) were rejected with `RobustnessError`.

## 3. Deliberate Failure Verification
- Mutated assertion `8 != 999` caused failure (exit code 1).
- Reverted mutation cleanly; verified all 5 tests pass.
