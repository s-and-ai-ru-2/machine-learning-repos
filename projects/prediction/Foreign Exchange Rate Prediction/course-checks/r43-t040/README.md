# R43-T040: saved-pipeline interface

This bounded check demonstrates saving and reloading a small binary
classification pipeline. It is a pipeline verification example, not a Forex
forecasting model or a claim about real-world performance.

## Data and split

`fixture.json` contains exactly eight synthetic teaching rows:

- `x1`: `[0, 1, 2, 3, 4, 5, 6, 7]`
- `x2`: `[1, 1, 1, 1, 1, 1, 1, 1]`
- `label`: `[0, 0, 0, 0, 1, 1, 1, 1]`

Every row has a stable `record_id` and a distinct stable `group_id`. The
fixture is explicitly marked `synthetic_teaching_fixture`; none of its values
are observations from the named real Forex project or a real exchange-rate
dataset.

The fixed, stratified assignment is recorded explicitly in the fixture (seed
`2026` is metadata; membership does not depend on a runtime random-number
generator):

| Partition | Record IDs | Label counts |
| --- | --- | --- |
| Train | 001, 003, 005, 007 | 2 of each class |
| Validation | 002, 006 | 1 of each class |
| Test | 004, 008 | 1 of each class |

Partitions have no shared row or group IDs. The check fits class centroids
using only the four training rows. The validation partition is reserved; the
test partition checks the concrete predictions.
Because predictions are categorical labels, the before/after comparison
tolerance is exact equality (zero mismatched labels).

## Interface and data contract

`pipeline.py` uses only the Python standard library. `fit` accepts labelled
training rows with exactly `record_id`, `group_id`, `x1`, `x2`, and `label`.
`predict` accepts a versioned request:

```json
{
  "schema_version": 1,
  "records": [
    {"record_id": "new-001", "group_id": "new-group-001", "x1": 2.5, "x2": 1}
  ]
}
```

Each inference row must contain exactly `record_id`, `group_id`, `x1`, and
`x2`; identifiers must be non-empty and unique in the request, and numeric
features must be finite. Labels and training data are not required at
inference. Unsupported pipeline format/schema versions, request schema
versions, and row shapes raise `ValueError`.

The fitted parameters are the mean `x1` for each class. Prediction chooses
the nearest class centroid, breaking an exact tie in favor of the lower label.
`pipeline.json` is the saved JSON model fitted from the fixture's train
partition. Loading parses JSON data only; no pickle or executable object
deserialization is used. It is a toy interface demonstration and is not
suitable for trading, financial advice, or any real-world forecast.

## Run the offline check

From the repository root, run exactly:

```sh
python3 -m unittest discover -s 'projects/prediction/Foreign Exchange Rate Prediction/course-checks/r43-t040' -p "test_*.py"
```

The tests cover fixture integrity and split separation, fitted-versus-saved
predictions, inference without labels, invalid fields, and schema/format
version failures. No external package, paid service, or real dataset is
required.
