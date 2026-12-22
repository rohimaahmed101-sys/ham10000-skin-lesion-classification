"""Phase 6: evaluate the final model and both baselines on the TEST split, once.
(Owner: Evaluation and Deployment Engineer)

    python -m src.final_test --weights models/checkpoints/<C_final run>.weights.h5 --author "Radwa Sabry Saber"

The test split was not read by any earlier step: every model and every hyperparameter was chosen on
the validation split (spec 3.2, 3.6 and section 8). This script reads it, scores the final model
(configs/final.yaml with the given weights) and the two baselines B1 and B2 (refitted on the training
split exactly as in Phase 3), and writes everything to experiments/final/:

    test_report.json       full metric set per model (accuracy, macro-F1, per-class P/R/F1, confusion
                           matrix, log loss, one-vs-rest AUC), plus the final model's validation metrics
    test_metrics.md        the comparison table and the per-class table
    test_predictions.csv   one row per test image: true and predicted class, confidence, 7 probabilities
    confusion_matrix.png   final model, counts and row-normalised
    roc_curves.png         final model, one-vs-rest ROC curve and AUC per class

To keep the test set used once, the script refuses to run when experiments/final/test_report.json
already exists. Nothing in this file may be changed after it has run.

Checklist items: V1 (metric set on test), V2 (baselines on test), V3 (confusion matrix, ROC), X8.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REPO_ROOT, set_seed
from src.evaluate import classification_metrics, format_report

FINAL_DIR = REPO_ROOT / "experiments" / "final"
REPORT = FINAL_DIR / "test_report.json"


def predict_network(cfg: dict, weights: str, df: pd.DataFrame) -> np.ndarray:
    """Probabilities of the final network (Model C graph of `cfg` + the saved weights) for every row of `df`."""
    from src import data as D

    model, _ = _build_final(cfg)
    model.load_weights(weights)
    ds = D.make_dataset(df, cfg, "raw", training=False, cache=False)
    return model.predict(ds, verbose=0)


def _build_final(cfg: dict):
    """Model C's graph without loading Model B first: the saved weights replace every value anyway."""
    from src import models as M
    from src import data as D

    m = cfg["model"]
    shape = tuple(cfg["data"]["image_size"]) + (cfg["data"]["channels"],)
    core = M.build_pretrained(m["base"], shape, len(cfg["data"]["classes"]), m["dropout"],
                              weights=None, name=f"model_c_{m['base']}_finetune")
    augmenter = D.build_augmenter(cfg["augmentation"], cfg["seed"]) if cfg["training"].get("augment", True) else None
    model = M.with_input_pipeline(core, m["base"], augmenter)
    M.unfreeze_last_block(model, m["base"], m.get("unfreeze_blocks", 1))
    return model, core


def baseline_probs(train: pd.DataFrame, others: list[pd.DataFrame], seed: int, size: int = 32, C: float = 1.0):
    """Refit B1 and B2 on the training split as in Phase 3; return {name: [probs for each df in others]}."""
    from src import data as D
    from src.models import logistic_baseline, majority_baseline

    X_train = D.pixel_features(train["path"].tolist(), size)
    X_others = [D.pixel_features(df["path"].tolist(), size) for df in others]
    out = {}
    for name, model in [("B1 majority class", majority_baseline()),
                        ("B2 logistic regression", logistic_baseline(seed, C=C))]:
        model.fit(X_train, train["label"].to_numpy())
        out[name] = [model.predict_proba(X) for X in X_others]
    return out


def plot_confusion(cm, classes: list[str], title: str, path: Path) -> None:
    """Counts (left) and row-normalised shares (right); rows are the true class."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, fmt, sub in [(axes[0], cm, "d", "counts"), (axes[1], norm, ".2f", "share of each true class")]:
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                v = data[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.55 else "black")
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.set_title(sub)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc(y_true, y_prob, classes: list[str], title: str, path: Path) -> dict:
    """One-vs-rest ROC curve per class; returns {class: AUC}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    aucs = {}
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(np.asarray(y_true) == i, np.asarray(y_prob)[:, i])
        aucs[c] = float(auc(fpr, tpr))
        ax.plot(fpr, tpr, lw=1.8 if c == "mel" else 1.2, label=f"{c} (AUC {aucs[c]:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return aucs


def metrics_table(results: dict) -> str:
    """Markdown table: one row per model."""
    lines = ["| Model | Accuracy | Macro-F1 | Mel recall | Macro AUC (OvR) | Log loss |", "|---|---|---|---|---|---|"]
    for name, m in results.items():
        auc = m.get("macro_auc_ovr")
        lines.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['mel_recall']:.4f} | "
                     f"{'n/a' if auc is None else f'{auc:.4f}'} | {m['log_loss']:.4f} |")
    return "\n".join(lines)


def per_class_table(m: dict, classes: list[str]) -> str:
    lines = ["| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for c in classes:
        p = m["per_class"][c]
        lines.append(f"| {c} | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | {p['support']} |")
    return "\n".join(lines)


def run_final_test(config: str, weights: str, author: str, final_run_id: str | None = None) -> dict:
    """Score the final model and B1, B2 on the test split once; write experiments/final/."""
    from src import data as D
    from src.train import load_experiment_config

    if REPORT.exists():
        raise SystemExit(f"{REPORT.relative_to(REPO_ROOT)} already exists: the test set has been used. "
                         "It is evaluated once; read the existing report instead.")
    cfg = load_experiment_config(config)
    seed = cfg["seed"]
    set_seed(seed)
    classes = cfg["data"]["classes"]
    meta = D.load_metadata(D.find_data_dir(cfg), classes)
    split_df = D.load_split(cfg, meta)
    D.check_no_leakage(split_df, classes)
    train = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test = split_df[split_df["split"] == "test"].reset_index(drop=True)
    print(f"Train {len(train)} | val {len(val)} | TEST {len(test)} images. The test split is read now, once.")
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    prob_val = predict_network(cfg, weights, val)
    prob_test = predict_network(cfg, weights, test)
    t_net = time.perf_counter() - t0
    m_val = classification_metrics(val["label"], prob_val.argmax(1), classes, prob_val)
    m_test = classification_metrics(test["label"], prob_test.argmax(1), classes, prob_test)
    print(f"\nFinal model, validation (should match its training log): macro-F1 {m_val['macro_f1']:.4f}")
    print("Final model, TEST:")
    print(format_report(m_test, classes))

    print("\nRefitting B1 and B2 on the training split (32x32 pixels), as in Phase 3 ...")
    base = baseline_probs(train, [test], seed)
    results = {cfg["model_name"]: m_test}
    for name, (p_test,) in base.items():
        results[name] = classification_metrics(test["label"], p_test.argmax(1), classes, p_test)
        print(f"{name}, TEST: macro-F1 {results[name]['macro_f1']:.4f}, mel recall {results[name]['mel_recall']:.4f}")

    plot_confusion(m_test["confusion_matrix"], classes, f"Final model on the test split ({len(test)} images)",
                   FINAL_DIR / "confusion_matrix.png")
    aucs = plot_roc(test["label"], prob_test, classes, "Final model, one-vs-rest ROC (test split)",
                    FINAL_DIR / "roc_curves.png")

    pred = pd.DataFrame(prob_test, columns=[f"p_{c}" for c in classes])
    pred.insert(0, "image_id", test["image_id"])
    pred.insert(1, "lesion_id", test["lesion_id"])
    pred.insert(2, "true", [classes[i] for i in test["label"]])
    pred.insert(3, "pred", [classes[i] for i in prob_test.argmax(1)])
    pred.insert(4, "confidence", prob_test.max(1))
    pred.insert(5, "correct", pred["true"] == pred["pred"])
    pred.to_csv(FINAL_DIR / "test_predictions.csv", index=False, float_format="%.5f")

    report = {"date": datetime.now().isoformat(timespec="seconds"), "author": author, "config": config,
              "weights": Path(weights).name, "final_run_id": final_run_id, "seed": seed,
              "n_test": len(test), "prediction_time_sec_val_and_test": round(t_net, 1),
              "final_model_val": m_val, "test": results, "test_auc_per_class": aucs}
    REPORT.write_text(json.dumps(report, indent=2))
    md = ["# Test-set results (used once)", "",
          f"{datetime.now():%d %b %Y}, by {author}. Final model: `{config}`, weights `{Path(weights).name}`"
          + (f" (run `{final_run_id}`)" if final_run_id else "") + f". Test split: {len(test)} images.", "",
          metrics_table(results), "", "## Final model per class (test)", "", per_class_table(m_test, classes), "",
          f"Final model on validation (sanity check against its training log): macro-F1 {m_val['macro_f1']:.4f}, "
          f"mel recall {m_val['mel_recall']:.4f}."]
    (FINAL_DIR / "test_metrics.md").write_text("\n".join(md) + "\n")
    print(f"\nWritten: {', '.join(p.name for p in sorted(FINAL_DIR.iterdir()))}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the final model and the baselines on the test split, once.")
    parser.add_argument("--config", default="configs/final.yaml")
    parser.add_argument("--weights", required=True, help="the .weights.h5 file saved by the final training run")
    parser.add_argument("--author", required=True)
    parser.add_argument("--run-id", default=None, help="run id of the final training run (goes into the report)")
    args = parser.parse_args()
    run_final_test(args.config, args.weights, args.author, args.run_id)


if __name__ == "__main__":
    main()
