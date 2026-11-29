# R43-T036 bounded CPU smoke check

This dependency-free check exercises a tiny image-pipeline contract associated
with the [Digit Prediction Using CNN notebook](../../Digit%20Prediction%20Using%20CNN.ipynb).
It is a separate, deterministic **nearest-centroid baseline**, not a CNN
reproduction or a benchmark of that notebook.

## Data contract

`fixtures.json` contains six literal synthetic 4×4 grayscale records with the
exact fields `record_id`, `group_id`, `pixels`, and `label`: three all-zero
images labelled `0` and three white-diagonal (`255`) images labelled `1`.
`record_id` values are unique, and each record declares a group. The records
are simulated smoke-test inputs, **not MNIST or any other named real dataset**.

The pipeline uses a fixed seed (`36036`) to allocate whole groups separately
to train, validation, and test splits. It fits one centroid per label on the
training split and evaluates finite mean squared pixel distances on validation
and test. The baseline uses CPU only, has no gradient updates (`0` steps and
`0` epochs), and accepts no more than 32 samples. This is interface and
execution-path verification only; the tiny fixture provides no evidence of
real-world, clinical, or useful predictive performance.

## Run

From the repository root, using Python 3 and only the standard library:

```sh
python3 -m unittest discover -s 'projects/prediction/Digit Prediction using cnn/course-checks/r43-t036' -p "test_*.py"
```

See [repository contribution guidance](../../../../../docs/CONTRIBUTING.md)
for the project contribution process. Inputs, expected/actual results, command
output, and tool versions are recorded in [`work/R43-T036/evidence.json`](../../../../../work/R43-T036/evidence.json)
in the assignment worktree.
