# Preprocessing Techniques of DL — Course Check `R43-T022` (Leakage-Free Splitting)

This directory contains an offline, CPU-only, bounded deterministic split manifest component for `projects/algorithms/Preprocessing Techniques of DL`.

> **Important Scope Notice:** All data in `fixture.json` and all outputs produced by `pipeline.py` are **synthetic pipeline verification only**. They are **not** observations from a real-world dataset and do **not** represent real-world or clinical performance.

## Split Contract

- **Disjoint Record IDs:** `train`, `validation`, and `test` record ID sets are strictly disjoint and cover 100% of input records.
- **Group Isolation:** No `group_id` appears in more than one split.
- **Deterministic Manifest:** Given a fixed `seed=43022`, repeated runs produce the exact same split manifest.
- **Chronological Mode:** When `time_key` is provided, records are partitioned strictly in ascending chronological order so future timestamps never leak into earlier splits.

## Synthetic Fixture & Fixed Stratified Split

- **Fixture (`fixture.json`):** Eight synthetic rows with `record_id` (`syn-001` through `syn-008`), `group_id` (`grp-01` through `grp-04`), `x1=[0,1,2,3,4,5,6,7]`, `x2=1`, and `label=[0,0,0,0,1,1,1,1]`.
- **Fixed Stratified, Group-Isolated Split (`seed=43022`):**
  - `train`: `["syn-001", "syn-003", "syn-005", "syn-007"]` (`grp-01`, `grp-03`; 2 class `0`, 2 class `1`)
  - `validation`: `["syn-004", "syn-008"]` (`grp-04`; 1 class `0`, 1 class `1`)
  - `test`: `["syn-002", "syn-006"]` (`grp-02`; 1 class `0`, 1 class `1`)

## Tool Versions & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; no external NumPy, scikit-learn, or network service required).
- **Run command:**

```bash
python3 -m unittest discover -s 'projects/algorithms/Preprocessing Techniques of DL/course-checks/r43-t022' -p "test_*.py"
```

## Limits & Optional Real-Data Extension

- **Limits:** Verifies deterministic group-isolated and chronological split manifest generation on 8 synthetic rows. Does not train a deep learning model.
- **Optional Real-Data Extension:** Any extension to real data must separately document its dataset source, license, access requirements, and group/time split design.
