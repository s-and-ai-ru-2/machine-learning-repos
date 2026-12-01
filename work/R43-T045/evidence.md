# R43-T045 Check Evidence

- Input: `projects/prediction/Air quality analysis and Health Impact score prediction/course-checks/r43-t045/fixture.json`
- Fixture: eight synthetic rows with the requested x1, x2, and label values; fixed train/validation/test IDs.
- Fit input: train IDs `[r1,r2,r5,r6]` only; expected/actual feature means `(2.5,1.0)`.
- Transform input: rows `r1` and `r8`, feature order `[x1,x2]`; expected/actual values `((-2.5,0.0),(4.5,0.0))`, shape `(2,2)`, dtype `float64`, every value a Python float.
- Isolation: modifying validation/test x1 values leaves fitted means unchanged; fitted transformer exposes neither `fit` nor `fit_transform`.
- Expected failures: reversed feature order, missing/text/non-finite features, non-binary labels, and cross-split group contamination are rejected.
- Actual: all five unit tests passed; all expected values and failures matched.
- Command: `python3 -m unittest discover -s 'projects/prediction/Air quality analysis and Health Impact score prediction/course-checks/r43-t045' -p 'test_*.py'`
- Result: `Ran 5 tests ... OK` (nonzero test count; assertion mismatches make `unittest` exit nonzero).
- Tool version: Python 3.15.2.
- Interpretation: synthetic pipeline verification only; not air-quality, health, or clinical performance evidence.