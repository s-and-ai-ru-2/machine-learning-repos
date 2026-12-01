# R43-T044: Verify the evaluation metric

Classification precision and recall are computed per class and macro-averaged
across the declared labels `(0, 1)`. A zero denominator produces `0.0`; there is
no division-by-zero error or silent omission of a class. For truth
`[1,1,0,0]` and prediction `[1,0,1,0]`, class-1 precision and recall, and both
macro values, are `0.5`.

The independent regression example has MAE `2/3` for truth `[1,2,3]` and
prediction `[1,3,2]`. The eight-row fixture is synthetic pipeline verification,
not population data or evidence of real-world performance. Its fixed stratified
split is train `[r1,r2,r5,r6]`, validation `[r3,r7]`, and test `[r4,r8]`.

Run from the repository root:

```sh
python3 -m unittest discover -s 'projects/data-analysis/World Population Growth Analysis/course-checks/r43-t044' -p 'test_*.py'
```