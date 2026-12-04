"""Baselines and neural network architectures.  (Owners: Baseline Engineer, Model Architect)

Phase 3 (this file, now):
- B1 trivial baseline: always predict the majority class (nv). Its probabilities are the
  training-set class frequencies.
- B2 simple learned baseline: multinomial logistic regression on 32 x 32 RGB pixels,
  standardised with statistics from the training split, balanced class weights.

Phase 4 (added later): Model A custom CNN; Model B VGG16 / ResNet-50 frozen;
Model C fine-tuned.

Checklist items: B1, B2 (now); M1-M5, M8, M9 (Phase 4).
"""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def majority_baseline() -> DummyClassifier:
    """B1: predicts the most frequent training class; predict_proba returns the training class priors."""
    return DummyClassifier(strategy="prior")


def logistic_baseline(seed: int, C: float = 1.0, max_iter: int = 2000):
    """B2: StandardScaler (fitted on train only) followed by multinomial logistic regression.

    class_weight='balanced' matches the project's imbalance strategy and its macro-F1 metric.
    C is the inverse L2 regularisation strength (sklearn default 1.0, not tuned: this is a baseline).
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced", random_state=seed),
    )


def count_baseline_params(model, n_features: int, n_classes: int) -> int:
    """Number of learned parameters: class priors for B1; weights + biases for B2.

    B2: n_features x n_classes weights + n_classes biases (e.g. 3,072 x 7 + 7 = 21,511).
    The scaler's means and standard deviations are fitted statistics, not trainable parameters.
    """
    if isinstance(model, DummyClassifier):
        return n_classes
    return n_features * n_classes + n_classes
