def classification_metrics(truth, predictions, labels=(0, 1)):
    """Return per-class and macro precision/recall; undefined ratios equal 0."""
    if not truth or len(truth) != len(predictions):
        raise ValueError("truth and predictions must have the same nonzero length")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels must be a non-empty sequence of unique classes")
    if any(value not in labels for value in truth + predictions):
        raise ValueError("truth and predictions must use the declared labels")

    per_class = {}
    for label in labels:
        true_positive = sum(actual == label and predicted == label
                            for actual, predicted in zip(truth, predictions))
        false_positive = sum(actual != label and predicted == label
                             for actual, predicted in zip(truth, predictions))
        false_negative = sum(actual == label and predicted != label
                             for actual, predicted in zip(truth, predictions))
        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative
        per_class[label] = {
            "precision": true_positive / precision_denominator if precision_denominator else 0.0,
            "recall": true_positive / recall_denominator if recall_denominator else 0.0,
        }

    return {
        "per_class": per_class,
        "macro_precision": sum(item["precision"] for item in per_class.values()) / len(labels),
        "macro_recall": sum(item["recall"] for item in per_class.values()) / len(labels),
    }


def mean_absolute_error(truth, predictions):
    if not truth or len(truth) != len(predictions):
        raise ValueError("truth and predictions must have the same nonzero length")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           for value in truth + predictions):
        raise ValueError("truth and predictions must be numeric")
    return sum(abs(actual - predicted) for actual, predicted in zip(truth, predictions)) / len(truth)