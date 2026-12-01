"""Schema validator for Ashtma Attack Prediction classification input."""

from __future__ import annotations

import math
from typing import Any

REQUIRED_FIELDS = ("record_id", "group_id", "x1", "x2", "label")


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_records(rows: list[dict[str, Any]]) -> tuple[bool, list[dict[str, Any]]]:
    """Validate classification rows without dropping any records.

    Returns (is_valid, errors) where each error has record_id, field, and reason.
    """
    errors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, row in enumerate(rows):
        rec_id = row.get("record_id")
        rec_label = rec_id if isinstance(rec_id, str) and rec_id.strip() else f"<row:{idx}>"

        for field in ("record_id", "group_id"):
            val = row.get(field)
            if not isinstance(val, str) or not val.strip():
                errors.append({"record_id": rec_label, "field": field, "reason": "missing or non-empty string required"})

        if isinstance(rec_id, str) and rec_id.strip():
            if rec_id in seen_ids:
                errors.append({"record_id": rec_id, "field": "record_id", "reason": "duplicate record_id"})
            seen_ids.add(rec_id)

        for field in ("x1", "x2"):
            if not _is_finite_number(row.get(field)):
                errors.append({"record_id": rec_label, "field": field, "reason": "malformed numeric/tensor value"})

        label = row.get("label")
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            errors.append({"record_id": rec_label, "field": "label", "reason": "label must be integer 0 or 1"})

    return len(errors) == 0, errors
