# R43-T044 Check Evidence

- Input: `projects/data-analysis/World Population Growth Analysis/course-checks/r43-t044/fixture.json`
- Fixture: eight synthetic rows with the requested x1, x2, and labels; fixed stratified train/validation/test IDs.
- Classification input: truth `[1,1,0,0]`, prediction `[1,0,1,0]`; labels `(0,1)`, macro average over both classes.
- Expected/actual: class-1 precision `0.5`, class-1 recall `0.5`, macro precision `0.5`, macro recall `0.5`.
- Zero-denominator rule: each undefined class ratio returns `0.0`; verified macro precision `0.25` and macro recall `0.5` for the one-class prediction example.
- Regression input: truth `[1,2,3]`, prediction `[1,3,2]`; expected/actual MAE `2/3`.
- Command: `python3 -m unittest discover -s 'projects/data-analysis/World Population Growth Analysis/course-checks/r43-t044' -p 'test_*.py'`
- Result: `Ran 5 tests ... OK` (nonzero test count; assertion mismatches make `unittest` exit nonzero).
- Tool version: Python 3.15.2.
- Interpretation: synthetic pipeline verification only; not population data or a real-world performance claim.