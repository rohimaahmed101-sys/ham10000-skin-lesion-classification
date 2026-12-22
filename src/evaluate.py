"""Classification metrics shared by every model and baseline.  (Owner: Evaluation and Deployment Engineer)

Checklist items: V1 (metric set), B3 (every model compared with the baselines).
The confusion-matrix and ROC figures are in src/final_test.py, the error analysis in src/error_analysis.py (Phase 6).

During development, models are compared on the VALIDATION split only. The test split is
evaluated once, at the end (spec 3.2 and section 8, test-set discipline).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, roc_auc_score)


def classification_metrics(y_true, y_pred, classes: list[str], y_prob=None, positive: str = "mel") -> dict:
    """Return the project's metric set for one split.

    Args:
        y_true: integer labels, shape (n,).
        y_pred: integer predictions, shape (n,).
        classes: class names in label order.
        y_prob: optional probabilities, shape (n, n_classes); enables log loss and one-vs-rest AUC.
        positive: the class whose recall is the key secondary metric (melanoma).

    Returns a JSON-friendly dict: accuracy, macro_f1 (primary metric), mel_recall,
    per-class precision / recall / F1 / support, the confusion matrix (rows = true,
    columns = predicted) and, when probabilities are given, log loss and macro OvR AUC.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(classes)))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    per_class = {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                     "f1": float(f1[i]), "support": int(support[i])} for i, c in enumerate(classes)}

    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "mel_recall": per_class[positive]["recall"],
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

    if y_prob is not None:
        y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0)
        y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
        out["log_loss"] = float(log_loss(y_true, y_prob, labels=labels))
        try:
            out["macro_auc_ovr"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr",
                                                       average="macro", labels=labels))
        except ValueError:          # a class absent from y_true: AUC undefined
            out["macro_auc_ovr"] = None
    return out


def format_report(metrics: dict, classes: list[str]) -> str:
    """Human-readable summary of `classification_metrics` output."""
    lines = [f"n={metrics['n']}  accuracy={metrics['accuracy']:.4f}  macro-F1={metrics['macro_f1']:.4f}  "
             f"mel recall={metrics['mel_recall']:.4f}"]
    if "log_loss" in metrics:
        auc = metrics.get("macro_auc_ovr")
        lines[0] += f"  log loss={metrics['log_loss']:.4f}  macro AUC (OvR)={'n/a' if auc is None else f'{auc:.4f}'}"
    lines.append(f"{'class':<7}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    for c in classes:
        p = metrics["per_class"][c]
        lines.append(f"{c:<7}{p['precision']:>10.3f}{p['recall']:>9.3f}{p['f1']:>8.3f}{p['support']:>9d}")
    return "\n".join(lines)
