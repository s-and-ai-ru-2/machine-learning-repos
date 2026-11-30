# R43-T027: reproducible configuration (Ecommerce product categorization)

**SYNTHETIC DATA. This is pipeline verification only.** The 8 rows in
`fixture.csv` are made up. They are not observations from any real dataset,
and nothing here is evidence of real-world performance.

This is a small, bounded component. It is not a reproduction of the full
Ecommerce product categorization project.

## Data contract (`fixture.csv`)

Columns: `record_id, group_id, x1, x2, label`

- 8 rows, `record_id` r01 to r08, one row per `group_id` (g01 to g08)
- `x1` = 0..7, `x2` = 1 for every row, `label` = 0,0,0,0,1,1,1,1

## Configuration (`config.json`)

Fields: `schema_version`, `seed`, `feature_order`, `split` (train, val, test
record IDs) and `algorithm` (`name`, `max_steps`, `learning_rate`).

Fixed stratified split: train r01, r02, r05, r06; val r03, r07; test r04, r08.
Each part has both labels and no row is in two parts.

## What is rejected

- unknown or missing config fields (top level and inside `algorithm`)
- a wrong `schema_version`, an unknown algorithm name, `max_steps` above 20
- contradictory settings: IDs repeated across train/val/test, a feature
  listed twice, a split ID that is not in the fixture
- input rows with the wrong number of features (the model expects 2)

## Reproducibility

Saving the config and loading it again gives the same split IDs and the same
predictions. A different seed gives different probabilities. The environment
(Python version, platform, dependencies) is available from
`environment_versions()` in `pipeline.py`.

## Limits and recorded run

- Tiny logistic regression, standard library only, CPU only, no downloads
- Seed 27, at most 20 steps (exactly 20 run), not expected to be accurate
- Recorded run: steps 20, train loss 0.5322 (finite), test predictions [1, 1]
- Run with Python 3.14.7 on macOS (arm64)

## How to run the check

From the repository root:

    python3 -m unittest discover -s 'projects/classification/Ecommerce product categorization/course-checks/r43-t027' -p "test_*.py"

It runs 21 tests, offline and on CPU, and exits non-zero if an expected result
is changed (for example the expected test split IDs in `test_pipeline.py`).
