"""Evaluation metrics with explicit averaging and zero-denominator handling."""

from __future__ import annotations


def _safe_div(num: float, den: float, zero_division: float = 0.0) -> float:
    return zero_division if den == 0 else num / den


def binary_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    zero_division: float = 0.0,
) -> dict[str, float]:
    """Compute accuracy, binary precision/recall/f1 (pos=1), and macro_f1.

    Zero-denominator behavior: returns `zero_division` (default 0.0) when
    TP+FP == 0, TP+FN == 0, or precision+recall == 0.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not y_true:
        raise ValueError("y_true must not be empty")

    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)

    def _prf(pos: int) -> tuple[float, float, float]:
        tp = sum(t == pos and p == pos for t, p in zip(y_true, y_pred))
        fp = sum(t != pos and p == pos for t, p in zip(y_true, y_pred))
        fn = sum(t == pos and p != pos for t, p in zip(y_true, y_pred))
        prec = _safe_div(tp, tp + fp, zero_division)
        rec = _safe_div(tp, tp + fn, zero_division)
        f1 = _safe_div(2 * prec * rec, prec + rec, zero_division)
        return prec, rec, f1

    p1, r1, f1_1 = _prf(1)
    _, _, f1_0 = _prf(0)
    return {
        "accuracy": accuracy,
        "precision": p1,
        "recall": r1,
        "f1": f1_1,
        "macro_f1": (f1_0 + f1_1) / 2.0,
    }
