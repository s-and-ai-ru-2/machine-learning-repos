# R43-T030 - Pipeline Save and Load Verification

## Purpose

SYNTHETIC DATA - pipeline verification only.
This check does not measure real-world performance
or predict actual health insurance prices.

## Data contract

The fixture contains 8 synthetic records.

Columns:
- record_id: unique record identifier
- group_id: group identifier
- x1: numeric feature
- x2: numeric feature
- label: binary expected value (0 or 1)

## Fixed stratified split

- Train: r01, r02, r05, r06
- Validation: r03, r07
- Test: r04, r08

## Implementation and limits

- Python 3 standard library only
- Offline and CPU-only
- Fixed seed: 42
- Nearest-centroid fitting on training records only
- Zero iterative training steps
- Plain JSON model storage
- Schema version: 1
- Score comparison tolerance: 1e-9
- Invalid configurations and prediction inputs
  are explicitly rejected without silent fallback.

## Recorded results

- Records checked: 8
- Weights: [4.0, 0.0]
- Bias: -10.0
- Maximum score difference after reload: 0.0
- Predicted labels identical after reload: yes
- Within tolerance: yes
- Invalid cases rejected: 9
- Passing tests: 14
- Passing test exit code: 0
- Deliberately failing tests: 1
- Failing test exit code: 1

The deliberate failure was performed on a temporary
copy by changing the expected fixture count from 8 to 9.
The original tests remain unchanged and passing.

## How to run

Run from the repository root:

```sh
python3 -B "projects/prediction/Health Insurance Price prediction/course-checks/r43-t030/pipeline.py"

python3 -B -m unittest discover -s "projects/prediction/Health Insurance Price prediction/course-checks/r43-t030" -p "test_*.py" -v

```

## Evidence

Evidence is stored in work/R43-T030/:

- test_pass.txt
- test_fail.txt
- tool_versions.txt
- input_fixture.csv
- actual_output.txt

All results relate only to synthetic pipeline verification.
