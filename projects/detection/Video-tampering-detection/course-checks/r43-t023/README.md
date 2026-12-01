# Video Tampering Detection — Course Check `R43-T023` (Baseline Comparison)

This directory contains an offline, CPU-only, bounded majority-class baseline component for `projects/detection/Video-tampering-detection`.

> **Important Scope Notice:** All data in `fixture.json` and all metrics produced by `pipeline.py` are **synthetic pipeline verification only**. They are **not** observations from any real video forensics dataset and do **not** represent real-world performance.

## Baseline Contract

- **Model:** `MajorityClassBaseline` — fits strictly on `train` labels (deterministic tie-break to smallest class ID) and predicts that constant label on held-out `validation`/`test` rows without reading held-out labels.
- **Leakage Guard:** `evaluate_accuracy` raises `ValueError` if any `record_id` overlaps with `train_record_ids_`.

## Synthetic Fixture & Fixed Stratified Split

- **Fixture (`fixture.json`):** Eight synthetic rows with `record_id` (`syn-001` through `syn-008`), `group_id` (`grp-01` through `grp-04`), `x1=[0,1,2,3,4,5,6,7]`, `x2=1`, and `label=[0,0,0,0,1,1,1,1]`.
- **Fixed Stratified, Group-Isolated Split:**
  - `train`: `["syn-001", "syn-002", "syn-005", "syn-006"]` (2 class `0`, 2 class `1`) -> `majority_label_ = 0`
  - `validation`: `["syn-003", "syn-007"]` (1 class `0`, 1 class `1`) -> held-out accuracy `0.5`
  - `test`: `["syn-004", "syn-008"]` (1 class `0`, 1 class `1`) -> held-out accuracy `0.5`

## Tool Versions & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; no external NumPy, scikit-learn, OpenCV, or network service required).
- **Run command:**

```bash
python3 -m unittest discover -s projects/detection/Video-tampering-detection/course-checks/r43-t023 -p "test_*.py"
```

## Limits & Optional Real-Data Extension

- **Limits:** Verifies a minimal majority-class baseline on 8 synthetic rows. Does not process real video files or claim forensic accuracy.
- **Optional Real-Data Extension:** Any extension to real video tampering datasets must separately document dataset source, license, access requirements, and video-level group split design.
