# R43-T038: Credit Card Fraud Detection Error Analysis

This bounded course check is **pipeline verification only**. It is not evidence
of real-world, clinical, or credit-card-fraud performance, and it does not use
the real credit card fraud dataset.

## Synthetic data contract

`fixture.csv` contains exactly eight simulated records:

- `record_id`: stable record identifier.
- `group_id`: stable synthetic group identifier.
- `x1`: literal values `0,1,2,3,4,5,6,7`.
- `x2`: literal value `1` for every row.
- `label`: literal values `0,0,0,0,1,1,1,1`.

No claim is made that these rows are observations from a real credit-card
dataset. The real-data notebook in the parent directory uses its own Kaggle
data source and is outside this bounded assignment.

## Fixed split and seed

With fixed seed `42`, the implementation applies this fixed stratified split:

| Split | Record IDs | Labels |
|---|---|---|
| Train | ccf-001, ccf-004, ccf-005, ccf-008 | 0, 0, 1, 1 |
| Validation | ccf-002, ccf-007 | 0, 1 |
| Test | ccf-003, ccf-006 | 0, 1 |

The scikit-learn `LogisticRegression` classifier is fitted only on the train
split. Validation and test rows remain explicitly separated. The classifier
uses the `liblinear` solver, a fixed random state, and a 1,000-iteration cap.
Its inverse regularization strength is fixed at `C=10.0` for this fixture.
The check is CPU-only and uses no network access at runtime, paid service, or
GPU. Exact package versions are pinned in `requirements.txt`.

## Deliberate error

For pipeline-test visibility, `ccf-006` is deliberately reported as predicted
`0` although its fixture label is `1`. Its reason category is
`false_negative`. `ccf-006` is the only wrong row.

`error_report.csv` contains the detailed stable-ID report. Aggregate counts
must be 8 total, 7 correct, 1 error, 1 false negative, and 0 false positives.

## Run

From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r 'projects/detection/Credit Card Fraud Detection/course-checks/r43-t038/requirements.txt'
python3 -m unittest discover -s 'projects/detection/Credit Card Fraud Detection/course-checks/r43-t038' -p "test_*.py"
python3 'projects/detection/Credit Card Fraud Detection/course-checks/r43-t038/pipeline.py'
```

The unittest command exits nonzero for an assertion failure and tests both
concrete report output and failure cases.

## Limits

This component validates the reporting pipeline and split contract. It does
not estimate real-world model performance, fairness, calibration, fraud
prevention effectiveness, or clinical safety. An optional real-data extension
must document its source, licence, access requirements, and train/validation/test
design separately.
