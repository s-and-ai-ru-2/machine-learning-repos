# R43-T037: Earthquake prediction reproducible configuration

This bounded course check records a serializable configuration for a small classification fixture. It is a **pipeline verification**, not evidence about earthquake prediction or real-world/clinical performance.

The source notebook uses a real earthquake dataset and is **not** downloaded or substituted by this check. The fixture is synthetic:

- `x1 = [0, 1, 2, 3, 4, 5, 6, 7]`
- `x2 = [1, 1, 1, 1, 1, 1, 1, 1]`
- `label = [0, 0, 0, 0, 1, 1, 1, 1]`

Each row has a stable `record_id` and `group_id`. The fixed stratified split is:

- train: `row-001`, `row-002`, `row-005`, `row-006`
- validation: `row-003`, `row-007`
- test: `row-004`, `row-008`

Each partition contains both classes. The configuration uses seed `2601010313`, schema version `1`, feature order `["x1", "x2"]`, and a threshold classifier where `x1 >= 4.0` predicts label `1`.

## Data contract

`fixture.json` is the literal simulated fixture and declares the exact schema. `config.json` is serialized JSON and is validated before use. Unknown fields, unsupported schema versions, feature shape mismatches, split overlap, missing fixture IDs, and contradictory threshold settings are rejected.

No real observations are implied. An optional real-data extension would need to separately document its source, licence, access requirements, row/group identity, train/validation/test design, and environment assumptions.

## Run

```bash
python3 -m unittest discover -s projects/prediction/Earthquake_prediction/course-checks/r43-t037 -p "test_*.py"
```

The test suite requires Python 3 only; it has no NumPy, scikit-learn, network, GPU, or dataset dependency. The suite has a nonzero result count and fails if a concrete expected split or prediction is changed.
