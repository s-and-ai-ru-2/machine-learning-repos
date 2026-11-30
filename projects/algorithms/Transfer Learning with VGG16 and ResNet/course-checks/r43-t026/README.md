# R43-T026: bounded CPU smoke run (Transfer Learning with VGG16 and ResNet)

**SYNTHETIC DATA. This is pipeline verification only.** The 8 rows in
`fixture.csv` are made up. They are not observations from any real dataset,
and nothing here is evidence of real-world performance.

This folder is a small, bounded component. It does not load VGG16 or ResNet
and is not a reproduction of the full project. It only checks that a tiny
classification pipeline runs correctly.

## Data contract (`fixture.csv`)

Columns: `record_id, group_id, x1, x2, label`

- 8 rows, `record_id` r01 to r08, one row per `group_id` (g01 to g08)
- `x1` = 0..7, `x2` = 1 for every row
- `label` = 0,0,0,0,1,1,1,1

## Fixed stratified split

- train: r01, r02, r05, r06
- val: r03, r07
- test: r04, r08

Each part contains both labels (0 and 1). No row appears in two parts.

## Model and limits

- Tiny logistic regression in plain Python (standard library only, no
  third-party packages, no GPU, no downloads, no credentials)
- Fixed seed 26, full-batch updates, at most 20 update steps (exactly 20 run)
- It is a trained model, not a constant or naive baseline
- It is not expected to be accurate. With 8 made-up rows, accuracy means nothing

## Result of the recorded run

- steps: 20
- train loss: 0.6759 (step 1) to 0.5288 (step 20), all finite
- val loss: 0.5423
- test predictions: [1, 1], with the expected output shape of 2

## How to run the check

From the repository root:

    python3 -m unittest discover -s 'projects/algorithms/Transfer Learning with VGG16 and ResNet/course-checks/r43-t026' -p "test_*.py"

It runs 12 tests, offline and on CPU. It exits non-zero if an expected result
is changed (for example the expected test labels in `test_pipeline.py`).
