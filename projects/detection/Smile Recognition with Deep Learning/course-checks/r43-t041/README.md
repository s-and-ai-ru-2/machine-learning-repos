# R43-T041: Validate the data contract

This offline check defines a strict binary-classification input contract for
`record_id`, `group_id`, `x1`, `x2`, and `label`. It reports each problem with
its record ID, field, and reason; it never coerces or silently drops a row.
Numeric inputs must be finite scalar numbers, identifiers must be non-empty
text, and labels must be integer `0` or `1`.

`fixture.json` contains eight synthetic rows only. Its values are pipeline
verification, not smile-image observations or evidence of model performance.
The fixed stratified split is train `[r1,r2,r5,r6]`, validation `[r3,r7]`, and
test `[r4,r8]`; each split has disjoint record and group IDs.

Run from the repository root:

```sh
python3 -m unittest discover -s 'projects/detection/Smile Recognition with Deep Learning/course-checks/r43-t041' -p 'test_*.py'
```