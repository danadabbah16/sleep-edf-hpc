"""NumPy classification metrics used by the DDP evaluator."""
import numpy as np


def classification_metrics(labels, predictions, num_classes):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.shape != predictions.shape:
        raise ValueError("labels and predictions must have the same shape")
    if labels.size == 0:
        raise ValueError("labels and predictions must not be empty")
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("labels contain a class outside the configured range")
    if np.any(predictions < 0) or np.any(predictions >= num_classes):
        raise ValueError("predictions contain a class outside the configured range")

    per_class_f1 = np.zeros(num_classes, dtype=float)
    for class_id in range(num_classes):
        true_positive = np.count_nonzero((labels == class_id) & (predictions == class_id))
        false_positive = np.count_nonzero((labels != class_id) & (predictions == class_id))
        false_negative = np.count_nonzero((labels == class_id) & (predictions != class_id))
        denominator = 2 * true_positive + false_positive + false_negative
        if denominator:
            per_class_f1[class_id] = 2 * true_positive / denominator

    return {
        "accuracy": float(np.mean(labels == predictions)),
        "macro_f1": float(np.mean(per_class_f1)),
        "per_class_f1": per_class_f1,
    }
