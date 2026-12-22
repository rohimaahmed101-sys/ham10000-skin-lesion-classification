"""Phase 6: error analysis of the final model on the test split.  (Owner: Evaluation and Deployment Engineer)

    python -m src.error_analysis            # after src.final_test

Reads experiments/final/test_predictions.csv (written once by src.final_test; the test split is not
predicted again here) and writes to experiments/final/:

    error_summary.md      errors by confusion pair and by clinical cost, the most common confusion
    confusions.csv        every (true, predicted) pair with its count
    failure_cases.csv     24 misclassified test images to inspect: true and predicted class, confidence,
                          the probability given to the true class, the cost type; `category` and
                          `reason` are left empty for the person who looks at each image
    failure_cases.png     the same 24 images in a grid, titled with true -> predicted and confidence

How the 24 are chosen: first up to 8 missed malignancies (mel, bcc or akiec predicted as a benign class),
the costliest mistake, most confident first; then the confusion pairs from the most to the least frequent,
the most confident mistakes of each pair first (at most 4 per pair per pass), so the most common confusion
is well covered and rarer ones still appear. Confident mistakes are the most informative: the network was
sure and wrong.

Checklist items: V4 (at least 20 failures inspected), V5 (most common confusion, a proposed fix).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REPO_ROOT

FINAL_DIR = REPO_ROOT / "experiments" / "final"
MALIGNANT = {"mel", "bcc", "akiec"}   # costly to miss (spec problem statement: a missed malignancy delays treatment)


def cost_type(true: str, pred: str) -> str:
    """Clinical cost of one mistake."""
    if true in MALIGNANT and pred not in MALIGNANT:
        return "missed malignancy"
    if true not in MALIGNANT and pred in MALIGNANT:
        return "false alarm"
    return "malignant mixed up" if true in MALIGNANT else "benign mixed up"


def confusion_pairs(pred: pd.DataFrame) -> pd.DataFrame:
    """Every (true, predicted) mistake pair with its count, the most frequent first."""
    wrong = pred[pred["true"] != pred["pred"]]
    pairs = wrong.groupby(["true", "pred"]).size().rename("count").reset_index()
    pairs["share_of_errors"] = pairs["count"] / max(len(wrong), 1)
    pairs["cost"] = [cost_type(t, p) for t, p in zip(pairs["true"], pairs["pred"])]
    return pairs.sort_values(["count", "true", "pred"], ascending=[False, True, True]).reset_index(drop=True)


def select_failures(pred: pd.DataFrame, n: int = 24, per_pair: int = 4) -> pd.DataFrame:
    """Pick n misclassified images: missed malignancies first, then pairs by frequency (see module doc)."""
    wrong = pred[pred["true"] != pred["pred"]].sort_values("confidence", ascending=False)
    order = confusion_pairs(pred)[["true", "pred"]].itertuples(index=False)
    groups = [wrong[(wrong["true"] == t) & (wrong["pred"] == p)].index.tolist() for t, p in order]
    # the costliest mistakes first: up to n // 3 missed malignancies, the most confident ones
    missed = [i for i, (t, p) in zip(wrong.index, zip(wrong["true"], wrong["pred"])) if cost_type(t, p) == "missed malignancy"]
    chosen = missed[: n // 3]
    groups = [[i for i in g if i not in chosen] for g in groups]
    start = 0
    while len(chosen) < n and any(len(g) > start for g in groups):
        for g in groups:                         # one pass: up to per_pair from each pair, frequent pairs first
            chosen += g[start:start + per_pair][: n - len(chosen)]
            if len(chosen) >= n:
                break
        start += per_pair
    sel = wrong.loc[chosen]
    sel = sel.copy()
    sel["true_class_prob"] = [row[f"p_{row['true']}"] for _, row in sel.iterrows()]
    sel["cost"] = [cost_type(t, p) for t, p in zip(sel["true"], sel["pred"])]
    sel.insert(0, "case", range(1, len(sel) + 1))
    sel["category"] = ""
    sel["reason"] = ""
    return sel[["case", "image_id", "lesion_id", "true", "pred", "confidence", "true_class_prob", "cost",
                "category", "reason"]].reset_index(drop=True)


def plot_failures(sel: pd.DataFrame, image_paths: dict, path: Path, cols: int = 6) -> None:
    """Grid of the selected images: 'case. true -> pred (confidence)'."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.45), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, sel.iterrows()):
        p = image_paths.get(r["image_id"])
        if p and Path(p).exists():
            ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(f"{r['case']}. {r['true']} → {r['pred']} ({r['confidence']:.2f})", fontsize=8.5,
                     color="#b42318" if r["cost"] == "missed malignancy" else "black")
    fig.suptitle("Final model, misclassified test images (red title: missed malignancy)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summary_markdown(pred: pd.DataFrame, pairs: pd.DataFrame, sel: pd.DataFrame) -> str:
    wrong = pred[pred["true"] != pred["pred"]]
    by_cost = wrong.assign(cost=[cost_type(t, p) for t, p in zip(wrong["true"], wrong["pred"])])["cost"].value_counts()
    top = pairs.iloc[0] if len(pairs) else None
    lines = ["# Error analysis of the final model (test split)", "",
             f"{len(wrong)} of {len(pred)} test images are misclassified ({len(wrong) / len(pred):.1%}).", "",
             "## Errors by clinical cost", "", "| Cost | Errors |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in by_cost.items()]
    lines += ["", "## Most frequent confusions", "", "| True | Predicted | Count | Share of errors | Cost |", "|---|---|---|---|---|"]
    lines += [f"| {r.true} | {r.pred} | {r.count} | {r.share_of_errors:.1%} | {r.cost} |" for r in pairs.head(8).itertuples()]
    if top is not None:
        lines += ["", f"**Most common confusion:** true `{top['true']}` predicted as `{top['pred']}`, "
                      f"{top['count']} images ({top['share_of_errors']:.1%} of all errors)."]
    conf_wrong = wrong["confidence"]
    lines += ["", "## Confidence of the mistakes", "",
              f"Median confidence of a wrong prediction: {conf_wrong.median():.2f}; "
              f"{(conf_wrong >= 0.8).sum()} mistakes were made with confidence 0.80 or more.", "",
              f"The {len(sel)} images to inspect are listed in failure_cases.csv and shown in failure_cases.png. "
              "Their `category` and `reason` columns are filled in by looking at each image."]
    return "\n".join(lines) + "\n"


def run_error_analysis(n: int = 24) -> dict:
    pred_path = FINAL_DIR / "test_predictions.csv"
    if not pred_path.exists():
        raise SystemExit("experiments/final/test_predictions.csv not found: run src.final_test first.")
    pred = pd.read_csv(pred_path)
    pairs = confusion_pairs(pred)
    sel = select_failures(pred, n)
    pairs.to_csv(FINAL_DIR / "confusions.csv", index=False, float_format="%.4f")
    sel.to_csv(FINAL_DIR / "failure_cases.csv", index=False, float_format="%.4f")
    (FINAL_DIR / "error_summary.md").write_text(summary_markdown(pred, pairs, sel))
    try:
        from src import data as D
        from src.train import load_experiment_config
        cfg = load_experiment_config("configs/final.yaml")
        meta = D.load_metadata(D.find_data_dir(cfg), cfg["data"]["classes"])
        paths = dict(zip(meta["image_id"], meta["path"]))
    except Exception as e:        # images not available: the tables are still written
        print("Images not found, figure without photos:", e)
        paths = {}
    plot_failures(sel, paths, FINAL_DIR / "failure_cases.png")
    print((FINAL_DIR / "error_summary.md").read_text())
    return {"pairs": pairs, "selected": sel}


def main() -> None:
    parser = argparse.ArgumentParser(description="Error analysis of the final model on the test predictions.")
    parser.add_argument("--n", type=int, default=24, help="how many misclassified images to inspect (at least 20)")
    args = parser.parse_args()
    run_error_analysis(args.n)


if __name__ == "__main__":
    main()
