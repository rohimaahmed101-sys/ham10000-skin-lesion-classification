"""Checks of the Phase 5 and Phase 6 analysis code (no TensorFlow, no images needed)."""
import json

import numpy as np
import pandas as pd

from src.error_analysis import confusion_pairs, cost_type, select_failures
from src.summarize import REFERENCE, factors_of

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def fake_predictions(n=600, seed=0):
    """Random test predictions with roughly 25 % errors, in the format of test_predictions.csv."""
    rng = np.random.default_rng(seed)
    true = rng.integers(0, 7, n)
    logits = rng.normal(size=(n, 7))
    logits[np.arange(n), true] += 2.0
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    df = pd.DataFrame(p, columns=[f"p_{c}" for c in CLASSES])
    df.insert(0, "image_id", [f"ISIC_{i:07d}" for i in range(n)])
    df.insert(1, "lesion_id", [f"HAM_{i:07d}" for i in range(n)])
    df.insert(2, "true", [CLASSES[i] for i in true])
    df.insert(3, "pred", [CLASSES[i] for i in p.argmax(1)])
    df.insert(4, "confidence", p.max(1))
    return df


def test_cost_type():
    """A malignant lesion called benign is a missed malignancy; the reverse is a false alarm."""
    assert cost_type("mel", "nv") == "missed malignancy"
    assert cost_type("nv", "mel") == "false alarm"
    assert cost_type("bcc", "mel") == "malignant mixed up"
    assert cost_type("df", "nv") == "benign mixed up"


def test_select_failures():
    """24 different misclassified images, missed malignancies first, most confident first among them."""
    pred = fake_predictions()
    sel = select_failures(pred, 24)
    assert len(sel) == 24 and sel["image_id"].is_unique
    assert (sel["true"] != sel["pred"]).all()
    missed = sel[sel["cost"] == "missed malignancy"]
    assert len(missed) >= 1 and missed.index.max() < len(missed)       # they come first
    assert missed["confidence"].is_monotonic_decreasing
    assert confusion_pairs(pred)["count"].is_monotonic_decreasing


def test_factors_of_defaults():
    """A Phase 4 Model C row (no Phase 5 keys) reads as the reference configuration."""
    hp = {"model": {"kind": "pretrained_finetune", "base": "resnet50", "dropout": 0.3},
          "optimizer": "adam", "learning_rate": 1e-05, "batch_size": 32, "augment": True,
          "class_weights": "balanced"}
    assert factors_of(json.loads(json.dumps(hp))) == REFERENCE
