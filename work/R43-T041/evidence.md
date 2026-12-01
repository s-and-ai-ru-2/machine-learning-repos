# R43-T041 Check Evidence

- Input: `projects/detection/Smile Recognition with Deep Learning/course-checks/r43-t041/fixture.json`
- Fixture: eight synthetic rows; `x1=0..7`, `x2=1`, labels `0,0,0,0,1,1,1,1`, stable record/group IDs.
- Expected: all fixture records pass; missing IDs, text/tensor numeric values, duplicate IDs, invalid labels, non-finite numbers, and overlapping split membership/groups are reported or rejected.
- Actual: all six unit tests passed; the valid fixture passed and every invalid case produced the expected specific failure.
- Command: `python3 -m unittest discover -s 'projects/detection/Smile Recognition with Deep Learning/course-checks/r43-t041' -p 'test_*.py'`
- Result: `Ran 6 tests ... OK` (nonzero test count; assertion mismatches make `unittest` exit nonzero).
- Tool version: Python 3.15.2.
- Interpretation: synthetic pipeline verification only; no real smile-image data or performance claim.