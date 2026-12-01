# R43-T045: Make preprocessing explicit

`fit_preprocessor` validates the complete split manifest and computes feature
means using only IDs listed in train. It rejects duplicate or overlapping IDs,
cross-split group contamination, non-binary labels, and missing/non-numeric or
non-finite training features. The fitted object exposes `transform` only; it
cannot be refitted through that interface. Transform requires the original
feature order and rejects missing values rather than imputing them.

The fixed train IDs are `[r1,r2,r5,r6]`, giving means `(2.5,1.0)`. Transforming
rows `r1` and `r8` produces `((-2.5,0.0),(4.5,0.0))` with shape `(2,2)` and
float64 values. The eight rows are synthetic pipeline verification only, not
air-quality or health observations and not a clinical performance claim.

Run from the repository root:

```sh
python3 -m unittest discover -s 'projects/prediction/Air quality analysis and Health Impact score prediction/course-checks/r43-t045' -p 'test_*.py'
```