# R43-T028: Error-analysis report for Model Performance Monitoring System

**SYNTHETIC DATA - pipeline verification only. These results are not real-world performance. No accuracy claim is made.**

## What this is

A small, bounded error-analysis report on an 8-row synthetic classification fixture. It lists every wrong prediction with a stable record ID, the expected value, the predicted value and a reason category. One wrong prediction is injected on purpose so the report can be tested. This is not a reproduction of the full `Model_Performance_Monitoring_System.ipynb` project.

## Files

- `fixture.csv` - the 8 synthetic rows
- `pipeline.py` - builds the predictions and the error report
- `test_pipeline.py` - 13 unit tests (unittest)
- `README.md` - this file

## Data contract

`fixture.csv` has a header and exactly 8 rows with these columns:

- `record_id` - stable text ID, r01 to r08
- `group_id` - stable text ID, g01 to g08
- `x1` - integer, 0 to 7
- `x2` - integer, always 1
- `label` - integer, 0 for r01-r04 and 1 for r05-r08

The report has these columns: `record_id,split,expected,predicted,reason_category`. Only wrong predictions appear as rows. Correct predictions are not listed. `reason_category` is one of `injected_fault`, `false_positive`, `false_negative`.

## Fixed stratified split

| split | records | labels |
|-------|---------|--------|
| train | r01, r02, r05, r06 | two 0, two 1 |
| val | r03, r07 | one 0, one 1 |
| test | r04, r08 | one 0, one 1 |

The split never changes and no record is in two splits.

## How predictions are made

A fixed rule is used: predict 1 if `x1 >= 3.5`, otherwise predict 0. There are 0 training steps (the limit is 20). The rule alone makes 0 errors. The deliberate fault forces record `r04` (true label 0) to predict 1, so the report must contain exactly one row, for `r04`.

## Limits

- Synthetic data only. It is not the data of the named real project.
- The rule is hand-written. It is not a trained model.
- 8 rows is far too small to say anything about real performance.
- Python 3 standard library only. Offline, CPU-only, bounded.
- Seed 42 is recorded for reproducibility, but no random numbers are used.

## Recorded results

Tools: Python 3.14.7, git 2.54.0 (Apple Git-157).

- Pipeline output: 1 total error, 7 correct predictions, one row `r04,test,0,1,injected_fault`.
- Passing run: `Ran 13 tests`, `OK`, exit code 0.
- Failing run (on a copy in /tmp where one expected value was changed from 1 to 0): exit code 1, `FAILED (failures=1)`, failing test `test_injected_wrong_prediction_is_in_report`.

Evidence files are in `work/R43-T028/`.

## How to run

Run these from the repository root.

Run the tests:

    python3 -B -m unittest discover -s 'projects/algorithms/Model Performance Monitoring System/course-checks/r43-t028' -p "test_*.py"

Print the report:

    python3 -B 'projects/algorithms/Model Performance Monitoring System/course-checks/r43-t028/pipeline.py'
