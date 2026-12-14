import numpy as np
import pytest

from src.metrics import classification_metrics


def test_classification_metrics_match_fixed_label_macro_f1():
    metrics = classification_metrics(
        labels=np.array([0, 0, 1, 1]),
        predictions=np.array([0, 1, 1, 1]),
        num_classes=3,
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["per_class_f1"].tolist() == pytest.approx([2 / 3, 0.8, 0.0])
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 3)


def test_classification_metrics_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        classification_metrics(np.array([0, 1]), np.array([0]), num_classes=2)
