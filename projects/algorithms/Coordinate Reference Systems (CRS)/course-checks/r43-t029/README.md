# R43-T029: Record-order robustness check for Coordinate Reference Systems (CRS)

**SYNTHETIC DATA - pipeline verification only. These results are not real-world performance. No accuracy claim is made, and no broad adversarial robustness is claimed.**

## What this is

A small, bounded check on an 8-row synthetic classification fixture. It tests one stated robustness property: changing the order of the records does not change the predictions once they are aligned by `record_id`. It also shows that unsupported inputs are rejected. This is not a reproduction of the full Coordinate Reference Systems (CRS) notebook.

## Files

- `fixture.csv` - the 8 synthetic rows
- `pipeline.py` - the classification interface, the re-ordering and the input checks
- `test_pipeline.py` - 19 unit tests (unittest)
- `README.md` - this file

## Data contract

`fixture.csv` has a header and exactly 8 rows with these columns:

- `record_id` - stable text ID, r01 to r08
- `group_id` - stable text ID, g01 to g08
- `x1` - integer, 0 to 7
- `x2` - integer, always 1
- `label` - integer, 0 for r01-r04 and 1 for r05-r08

The classification interface takes a list of records. Each record is a dict with a non-empty `record_id` and `features`, a list of exactly 2 numbers [x1, x2]. It returns a dict that maps each `record_id` to a prediction (0 or 1).

## Fixed stratified split

| split | records | labels |
|-------|---------|--------|
| train | r01, r02, r05, r06 | two 0, two 1 |
| val | r03, r07 | one 0, one 1 |
| test | r04, r08 | one 0, one 1 |

The split never changes and no record is in two splits.

## How predictions are made

A fixed rule is used: predict 1 if `x1 >= 3.5`, otherwise predict 0. There are 0 training steps (the limit is 20). The documented result is: r01 to r04 are predicted 0 and r05 to r08 are predicted 1.

## Tested property (valid transformation)

The rows are independent records and are not a time series, so changing their order is a valid transformation. No time order is shuffled. Two orders are tested:

- a fixed order: r08 r03 r06 r01 r07 r02 r05 r04
- the reversed order

After ID alignment (sorting the predictions by `record_id`) the predictions are identical to the original ones. Without alignment the prediction lists in order are different, so the alignment by ID is what makes the result stable.

## Unsupported inputs (rejected, no fallback)

Each case is rejected with an explicit error. If one record in a batch is bad, the whole batch is rejected.

| case | message |
|------|---------|
| missing field | missing field: features |
| missing value | missing value in features |
| shape mismatch (1 feature) | shape mismatch: expected 2 features, got 1 |
| shape mismatch (3 features) | shape mismatch: expected 2 features, got 3 |
| unseen token | non-numeric value in features |
| duplicate record ID | duplicate record_id: r01 |

## Limits

- Synthetic data only. It is not the data of the named real project.
- The rule is hand-written. It is not a trained model.
- Only one property (record order) and a few bad inputs are tested. This is not a claim of broad robustness.
- 8 rows is far too small to say anything about real performance.
- Python 3 standard library only. Offline, CPU-only, bounded.
- Seed 42 is recorded for reproducibility, but no random numbers are used.

## Recorded results

Tools: Python 3.14.7, git 2.54.0 (Apple Git-157).

- Pipeline output: `same after ID alignment: yes`, and all 6 unsupported inputs are rejected.
- Passing run: `Ran 19 tests`, `OK`, exit code 0.
- Failing run (on a copy in /tmp where one expected value was changed from 1 to 0): exit code 1, `FAILED (failures=1)`, failing test `test_documented_predictions`.

Evidence files are in `work/R43-T029/`.

## How to run

Run these from the repository root.

Run the tests:

    python3 -B -m unittest discover -s 'projects/algorithms/Coordinate Reference Systems (CRS)/course-checks/r43-t029' -p "test_*.py"

Print the report:

    python3 -B 'projects/algorithms/Coordinate Reference Systems (CRS)/course-checks/r43-t029/pipeline.py'
