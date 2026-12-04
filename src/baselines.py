"""Train and evaluate the two baselines on the frozen split.  (Owner: Baseline and Analysis Engineer)

    python -m src.baselines --author "Shaimaa Kotit"

- B1 majority class and B2 logistic regression (see src/models.py).
- Uses ONLY the train and validation splits. The test split is not loaded: baselines are
  evaluated on test once, together with the final model, in Phase 6 (spec 3.6, section 8).
- Appends one row per baseline to experiments/log.csv and writes the full metric report
  (per-class precision / recall / F1, confusion matrix) to experiments/baselines/<run_id>.json.

Checklist items: B1, B2, X1.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date


from src import data as D
from src.config import REPO_ROOT, load_config, set_seed
from src.evaluate import classification_metrics, format_report
from src.models import count_baseline_params, logistic_baseline, majority_baseline
from src.train import append_log, make_run_id


def run_baselines(cfg: dict, author: str, size: int = 32, C: float = 1.0) -> list[dict]:
    """Fit B1 and B2 on train, evaluate on train and val, log both runs; return their summaries."""
    seed = cfg["seed"]
    set_seed(seed)
    classes = cfg["data"]["classes"]

    meta = D.load_metadata(D.find_data_dir(cfg), classes)
    split_df = D.load_split(cfg, meta)
    D.check_no_leakage(split_df, classes)
    train = split_df[split_df["split"] == "train"]
    val = split_df[split_df["split"] == "val"]
    assert "test" not in set(train["split"]) | set(val["split"])

    print(f"Train {len(train)} | val {len(val)} images. Test split is not loaded.")
    t0 = time.perf_counter()
    X_train = D.pixel_features(train["path"].tolist(), size)
    X_val = D.pixel_features(val["path"].tolist(), size)
    print(f"Pixel features {X_train.shape[1]} per image, read in {time.perf_counter() - t0:.1f} s")
    y_train, y_val = train["label"].to_numpy(), val["label"].to_numpy()

    out_dir = REPO_ROOT / "experiments" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("B1_majority", "B1 majority class", majority_baseline(),
         {"strategy": "prior"}),
        ("B2_logreg", "B2 logistic regression on pixels", logistic_baseline(seed, C=C),
         {"features": f"{size}x{size}x3 RGB pixels / 255", "scaler": "StandardScaler (train only)",
          "C": C, "class_weight": "balanced", "max_iter": 2000}),
    ]

    summaries = []
    for tag, name, model, hparams in specs:
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start

        m_train = classification_metrics(y_train, model.predict(X_train), classes, model.predict_proba(X_train))
        m_val = classification_metrics(y_val, model.predict(X_val), classes, model.predict_proba(X_val))
        run_id = make_run_id(tag)
        params = count_baseline_params(model, X_train.shape[1], len(classes))
        notes = "baseline; evaluated on train and val only (test untouched)"
        n_iter = getattr(model[-1], "n_iter_", None) if hasattr(model, "steps") else None
        if n_iter is not None:
            n_iter = int(max(n_iter))
            converged = n_iter < hparams["max_iter"]
            notes += f"; lbfgs iterations {n_iter} ({'converged' if converged else 'hit max_iter, not converged'})"

        append_log({
            "run_id": run_id, "date": date.today().isoformat(), "author": author, "model": name,
            "hyperparameters": hparams, "seed": seed, "train_time_sec": round(train_time, 2), "params": params,
            "train_loss": round(m_train["log_loss"], 4), "train_macro_f1": round(m_train["macro_f1"], 4),
            "val_loss": round(m_val["log_loss"], 4), "val_macro_f1": round(m_val["macro_f1"], 4),
            "val_mel_recall": round(m_val["mel_recall"], 4),
            "notes": notes,
        })
        report = {"run_id": run_id, "model": name, "hyperparameters": hparams, "seed": seed,
                  "train_time_sec": train_time, "params": params, "train": m_train, "val": m_val}
        (out_dir / f"{run_id}.json").write_text(json.dumps(report, indent=2))

        print(f"\n=== {name}  (run {run_id}, {params:,} parameters, fit {train_time:.1f} s) ===")
        print(notes)
        print("Train:", format_report(m_train, classes).splitlines()[0])
        print("Validation:")
        print(format_report(m_val, classes))
        summaries.append({"run_id": run_id, "model": name, "val_accuracy": m_val["accuracy"],
                          "val_macro_f1": m_val["macro_f1"], "val_mel_recall": m_val["mel_recall"],
                          "val_macro_auc": m_val.get("macro_auc_ovr")})
    return summaries


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run the B1 and B2 baselines (train + val only).")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--author", required=True, help="team member running the experiment (goes into the log)")
    parser.add_argument("--size", type=int, default=32, help="pixel feature resolution for B2")
    parser.add_argument("--C", type=float, default=1.0, help="inverse regularisation strength for B2")
    args = parser.parse_args()

    summaries = run_baselines(load_config(args.config), args.author, args.size, args.C)
    print("\nSummary (validation):")
    for s in summaries:
        auc = "n/a" if s["val_macro_auc"] is None else f"{s['val_macro_auc']:.4f}"
        print(f"  {s['model']:<36} acc {s['val_accuracy']:.4f}  macro-F1 {s['val_macro_f1']:.4f}  "
              f"mel recall {s['val_mel_recall']:.4f}  macro AUC {auc}")


if __name__ == "__main__":
    main()
