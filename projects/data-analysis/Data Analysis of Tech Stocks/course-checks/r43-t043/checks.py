def fit_majority_baseline(training_records):
    """Fit a constant classifier from training labels only."""
    if not training_records:
        raise ValueError("training records must not be empty")

    class_counts = {0: 0, 1: 0}
    for record in training_records:
        label = record.get("label")
        if type(label) is not int or label not in class_counts:
            raise ValueError("training labels must be integer 0 or 1")
        class_counts[label] += 1

    prediction = min(class_counts, key=lambda label: (-class_counts[label], label))
    return {"prediction": prediction, "class_counts": class_counts}


def accuracy(truth, predictions):
    if not truth or len(truth) != len(predictions):
        raise ValueError("truth and predictions must have the same nonzero length")
    return sum(actual == predicted for actual, predicted in zip(truth, predictions)) / len(truth)


def evaluate_majority_baseline(records, split):
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("split must contain train, validation, and test")
    rows_by_id = {record["record_id"]: record for record in records}
    if len(rows_by_id) != len(records):
        raise ValueError("record IDs must be unique")

    assigned_ids = [record_id for ids in split.values() for record_id in ids]
    if len(assigned_ids) != len(set(assigned_ids)):
        raise ValueError("record IDs overlap between splits")
    if set(assigned_ids) != set(rows_by_id):
        raise ValueError("split must assign every record exactly once")

    training_records = [rows_by_id[record_id] for record_id in split["train"]]
    test_records = [rows_by_id[record_id] for record_id in split["test"]]
    fitted = fit_majority_baseline(training_records)
    predictions = [fitted["prediction"]] * len(test_records)
    truth = [record["label"] for record in test_records]
    return {
        "prediction": fitted["prediction"],
        "training_class_counts": fitted["class_counts"],
        "training_record_ids": list(split["train"]),
        "test_record_ids": list(split["test"]),
        "test_predictions": predictions,
        "test_accuracy": accuracy(truth, predictions),
    }