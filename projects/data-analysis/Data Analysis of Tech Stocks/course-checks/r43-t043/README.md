# R43-T043: Compare a minimal baseline

The check fits a constant majority-class classifier using only the training
records from `fixture.json`. Its fixed stratified split is train
`[r1,r2,r5,r6]`, validation `[r3,r7]`, and test `[r4,r8]`. Training has a 2-2
class tie, resolved deterministically in favor of the lower label (`0`). The
held-out predictions are `[0,0]` and test accuracy is `0.5`.

All eight rows are synthetic pipeline data, not stock-market observations.
The score verifies the calculation path only and is not a real-dataset accuracy
claim.

Run from the repository root:

```sh
python3 -m unittest discover -s 'projects/data-analysis/Data Analysis of Tech Stocks/course-checks/r43-t043' -p 'test_*.py'
```