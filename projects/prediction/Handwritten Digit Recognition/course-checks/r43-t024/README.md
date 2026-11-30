# Handwritten Digit Recognition — Course Check `R43-T024` (Metric Correctness)

This directory contains an offline, CPU-only, bounded evaluation metric verification component for `projects/prediction/Handwritten Digit Recognition`.

> **Important Scope Notice:** All data in `fixture.json` and all metrics produced by `pipeline.py` are **synthetic pipeline verification only**. They are **not** observations from a real handwritten digit dataset and do **not** represent real-world performance.

## Metric Contract

- **Averaging:** Explicit `binary` averaging with `pos_label=1`.
- **Zero-Denominator Behavior:** Controlled by `zero_division`:
  - `zero_division=0.0` (default): returns `0.0` when `tp + fp == 0` (precision) or `tp + fn == 0` (recall).
  - `zero_division="raise"`: raises `ZeroDivisionError` when a denominator is zero.
- **Reference Cross-Check:** `truth=[1, 1, 0, 0]`, `prediction=[1, 0, 1, 0]` yields `precision=0.5`, `recall=0.5`, `f1=0.5`, `accuracy=0.5`.

## Synthetic CPU Smoke Fixture & Split

- **Fixture (`fixture.json`):** Six synthetic 4×4 grayscale images:
  - `img-001`, `img-002`, `img-003`: all-zero 4×4 grids, `label=0`
  - `img-004`, `img-005`, `img-006`: 4×4 grids with white main diagonal (`255`), `label=1`
- **Group-Isolated Split:**
  - `train`: `["img-001", "img-004"]` (`grp-01`)
  - `validation`: `["img-002", "img-005"]` (`grp-02`)
  - `test`: `["img-003", "img-006"]` (`grp-03`)

## Tool Versions & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; no external NumPy, scikit-learn, or network service required).
- **Run command:**

```bash
python3 -m unittest discover -s 'projects/prediction/Handwritten Digit Recognition/course-checks/r43-t024' -p "test_*.py"
```

## Limits & Optional Real-Data Extension

- **Limits:** Verifies binary precision/recall/F1 definitions, zero-denominator handling, and a 6-image CPU smoke fixture. Does not evaluate a real SVM on MNIST/digit images.
- **Optional Real-Data Extension:** Any extension to real digit datasets must separately document dataset source, license, access requirements, and writer/group-level split design.
