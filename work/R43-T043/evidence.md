# R43-T043 Check Evidence

- Input: `projects/data-analysis/Data Analysis of Tech Stocks/course-checks/r43-t043/fixture.json`
- Fixture: eight synthetic rows with the requested x1, x2, and label values; fixed stratified train/validation/test IDs.
- Expected fit: training counts `{0: 2, 1: 2}`; tie-break selects label `0` using training data only.
- Expected held-out result: test IDs `[r4,r8]`, predictions `[0,0]`, accuracy `0.5`.
- Contamination check: changing only test labels leaves the fitted label/counts unchanged and changes the test accuracy to `0.0`.
- Actual: all four unit tests passed with the expected fit and held-out results.
- Command: `python3 -m unittest discover -s 'projects/data-analysis/Data Analysis of Tech Stocks/course-checks/r43-t043' -p 'test_*.py'`
- Result: `Ran 4 tests ... OK` (nonzero test count; assertion mismatches make `unittest` exit nonzero).
- Tool version: Python 3.15.2.
- Interpretation: synthetic pipeline verification only; no real stock data or accuracy claim.