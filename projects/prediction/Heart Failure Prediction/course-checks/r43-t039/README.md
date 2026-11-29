# R43-T039: synthetic record-order check

This is a bounded, offline, CPU-only pipeline check for the classification
interface. The fixture is simulated and is **not** a sample of, or observation
from, the real Heart Failure Prediction dataset. Its results are pipeline
verification only, not evidence of real-world or clinical performance.

## Data contract and split

`fixture.csv` contains exactly eight records with columns
`record_id, group_id, x1, x2, label`. The `x1` values are `[0,1,2,3,4,5,6,7]`,
`x2` is `1` for every row, and labels are `[0,0,0,0,1,1,1,1]`. Record IDs
`r00` through `r07` are stable; groups `g0` through `g3` each contain one
record of each label, pairing rows four positions apart.

The split is deterministic with seed `42`: sorted group IDs are shuffled using
Python's `random.Random(42)`, yielding `g2,g1,g3,g0`. The first two groups are
training (`g1,g2`), the third is validation (`g3`), and the fourth is test
(`g0`). Thus the partitions are group-disjoint and stratified: training has
two records per label, and validation and test each have one per label. Only
training records fit the classifier; validation and test are kept separate.

## Transformation and observed result

The valid transformation is changing record order while preserving each
record's stable ID and values. The test reverses the test rows, then compares
predictions keyed by `record_id` (ID alignment). The standard-library-only
pipeline fits a one-feature threshold on training `x1`: the threshold is
`3.5`. Expected and observed validation predictions are `r03→0, r07→1`;
expected and observed test predictions are `r00→0, r04→1`. Reordering the test
records leaves this ID-aligned result unchanged.

The schema is strict. A record missing `x2` is rejected with a `ValueError`
that identifies the missing field; no imputation or fallback is implied.
Run the check from the repository root:

```sh
python3 -m unittest discover -s 'projects/prediction/Heart Failure Prediction/course-checks/r43-t039' -p "test_*.py"
```

## Limits and real-data extension

The threshold classifier is a tiny deterministic stand-in for exercising the
input/output contract, not the decision-tree model in the project notebook.
This tests only record-order invariance after ID alignment and rejection of
one unsupported schema. It does not test feature perturbations, model
robustness generally, fairness, calibration, clinical validity, or performance
on real patients.

Any real-data extension must separately identify the exact dataset source and
version, its licence and permitted use, any access or download requirements,
and its provenance. Its split design must document the unit of independence
(for example, patient or site), prevent that unit from leaking across
train/validation/test, and state how the target is stratified. Do not infer
these details from the notebook's `heart.csv` filename.
