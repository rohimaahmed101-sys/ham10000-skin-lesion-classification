"""Phase 5 summary: one table and one figure per study, the winner, and its repeats over seeds.
(Owner: Experimentation Engineer)

Reads every Model C run from experiments/log.csv plus experiments/phase5_rows/*.csv (the log
rows each member uploads from a Kaggle session; kept apart so several pull requests never edit
the same file). A run's factors are read from its logged hyperparameters and compared with the
Model C reference configuration:

    learning rate 1e-5, batch 32, Adam, conv5 unfrozen (1 block), dropout 0.3,
    balanced class weights, augmentation on, EarlyStopping on val_loss

A seed-42 run that differs from the reference in exactly ONE factor belongs to that factor's
study; the reference run belongs to every study (one factor at a time, spec 3.5). The winner is
the seed-42 configuration with the highest VALIDATION macro-F1 (spec 3.5: selection on validation
only; the test split is never read here). Runs of the winner with other seeds give mean +- std.

Command line:
    python -m src.summarize                         # tables in experiments/phase5/summary.md, figures
    python -m src.summarize --write-best configs/phase5/c_best.yaml   # also the winner as a config
    python -m src.summarize --merge-into-log        # append phase5_rows/*.csv to experiments/log.csv

Checklist items: X3-X6 (sweeps, ablations, seeds), X1 (log), X7 (curves), X8 (selection on validation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REPO_ROOT

LOG_PATH = REPO_ROOT / "experiments" / "log.csv"
ROWS_DIR = REPO_ROOT / "experiments" / "phase5_rows"
RUNS_DIR = REPO_ROOT / "experiments" / "runs"
OUT_DIR = REPO_ROOT / "experiments" / "phase5"

REFERENCE = {"learning_rate": 1e-5, "batch_size": 32, "optimizer": "adam", "unfreeze_blocks": 1,
             "dropout": 0.3, "class_weights": "balanced", "augment": True, "early_stopping_monitor": "val_loss"}
REFERENCE_SEED = 42

# study -> (title, kind); the order is the order of the report
STUDIES = {
    "learning_rate": ("Learning rate", "sweep"),
    "batch_size": ("Batch size", "sweep"),
    "optimizer": ("Optimizer", "sweep"),
    "unfreeze_blocks": ("Unfrozen blocks (architecture)", "sweep"),
    "class_weights": ("Class weights", "ablation"),
    "augment": ("Augmentation", "ablation"),
    "dropout": ("Dropout in the head", "ablation"),
    "early_stopping_monitor": ("EarlyStopping monitor", "ablation"),
}
# how a winning factor value is written back into a config (section, key)
CONFIG_KEYS = {"learning_rate": ("training", "learning_rate"), "batch_size": ("training", "batch_size"),
               "optimizer": ("training", "optimizer"), "unfreeze_blocks": ("model", "unfreeze_blocks"),
               "dropout": ("model", "dropout"), "class_weights": ("imbalance", "class_weights"),
               "augment": ("training", "augment"), "early_stopping_monitor": ("training", "early_stopping_monitor")}
METRICS = ["val_macro_f1", "val_mel_recall", "val_loss", "train_macro_f1", "train_time_sec"]


def load_all_rows(log_path: Path = LOG_PATH, rows_dir: Path = ROWS_DIR) -> pd.DataFrame:
    """The experiment log plus every uploaded Phase 5 row file, one row per run_id."""
    frames = [pd.read_csv(log_path)]
    frames += [pd.read_csv(f) for f in sorted(Path(rows_dir).glob("*.csv"))]
    rows = pd.concat(frames, ignore_index=True)
    return rows.drop_duplicates("run_id", keep="first").reset_index(drop=True)


def factors_of(hparams: dict) -> dict:
    """The eight Phase 5 factors of one run, read from its logged hyperparameters."""
    m = hparams.get("model", {})
    return {"learning_rate": float(hparams["learning_rate"]), "batch_size": int(hparams["batch_size"]),
            "optimizer": hparams["optimizer"], "unfreeze_blocks": int(m.get("unfreeze_blocks", 1)),
            "dropout": float(m.get("dropout", 0.3)), "class_weights": hparams.get("class_weights", "balanced"),
            "augment": bool(hparams.get("augment", True)),
            "early_stopping_monitor": hparams.get("early_stopping_monitor", "val_loss")}


def _differs(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return not np.isclose(float(a), float(b), rtol=1e-6, atol=0)
    return a != b


def model_c_runs(rows: pd.DataFrame) -> pd.DataFrame:
    """Model C runs with their factors, the factors that differ from the reference, and their study."""
    out = []
    for _, r in rows.iterrows():
        hp = json.loads(r["hyperparameters"])
        if hp.get("model", {}).get("kind") != "pretrained_finetune":
            continue
        if hp.get("study") == "final":   # the Phase 6 retraining of the winner is not a Phase 5 run
            continue
        f = factors_of(hp)
        diff = [k for k in REFERENCE if _differs(f[k], REFERENCE[k])]
        study = "reference" if not diff else (diff[0] if len(diff) == 1 else "other")
        out.append({**r.to_dict(), **f, "differs": ",".join(diff), "study": study, "config_key": json.dumps(f, sort_keys=True)})
    return pd.DataFrame(out)


def value_label(study: str, row) -> str:
    """Readable value of a study's factor for one run."""
    v = row[study] if study in row else None
    if study == "learning_rate":
        return f"{v:.0e}"
    if study == "optimizer":
        return {"adam": "Adam", "sgd": "SGD", "sgd_momentum": "SGD + momentum"}.get(v, v)
    if study == "unfreeze_blocks":
        return {1: "conv5", 2: "conv4 + conv5"}.get(int(v), str(v))
    if study == "augment":
        return "on" if v else "off"
    if study == "early_stopping_monitor":
        return {"val_loss": "val loss", "val_macro_f1": "val macro-F1"}.get(v, v)
    return str(v)


def study_table(c: pd.DataFrame, study: str) -> pd.DataFrame:
    """Reference + one-factor runs of a study (seed 42), sorted by validation macro-F1."""
    s = c[(c["seed"] == REFERENCE_SEED) & c["study"].isin(["reference", study])].copy()
    s["value"] = [value_label(study, r) + (" (reference)" if r["study"] == "reference" else "") for _, r in s.iterrows()]
    cols = ["value", "run_id", "author"] + METRICS
    return s[cols].sort_values("val_macro_f1", ascending=False).reset_index(drop=True)


def pick_winner(c: pd.DataFrame) -> pd.Series:
    """Seed-42 run with the highest validation macro-F1 among the reference and one-factor runs."""
    cand = c[(c["seed"] == REFERENCE_SEED) & (c["study"] != "other")]
    if cand.empty:
        raise ValueError("no Model C run with seed 42 in the log")
    return cand.loc[cand["val_macro_f1"].idxmax()]


def seed_table(c: pd.DataFrame, winner: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Every run of the winning configuration (one row per run) and mean / std over them."""
    s = c[c["config_key"] == winner["config_key"]].sort_values("seed")
    stats = {}
    for m in ["val_macro_f1", "val_mel_recall", "val_loss"]:
        vals = s[m].astype(float).to_numpy()
        stats[m] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
                    "n": int(len(vals))}
    return s[["seed", "run_id", "author"] + METRICS].reset_index(drop=True), stats


def write_best_config(winner: pd.Series, path: Path) -> Path:
    """A config that inherits Model C and sets the winner's factors (used for the seed repeats)."""
    lines = ["# Phase 5 winner: the Model C configuration with the highest validation macro-F1 (seed 42),",
             f"# run {winner['run_id']} (val macro-F1 {winner['val_macro_f1']:.4f}). Written by src.summarize.",
             "# Repeated with other seeds: python -m src.train --config configs/phase5/c_best.yaml --seed N ...",
             "inherits: configs/model_c.yaml", "study: seeds", "run_tag: C_best", "model_name: Model C, Phase 5 best", ""]
    sections: dict[str, list[str]] = {}
    for k, (sec, key) in CONFIG_KEYS.items():
        v = winner[k]
        if _differs(v, REFERENCE[k]):
            if isinstance(v, (bool, np.bool_)):
                txt = "true" if v else "false"
            elif isinstance(v, (float, np.floating)):
                txt = repr(float(v))
            else:
                txt = str(v)
            sections.setdefault(sec, []).append(f"  {key}: {txt}")
            if k == "optimizer" and v == "sgd_momentum":
                sections[sec].append("  momentum: 0.9")
    if not sections:
        lines.append("# the winner is the reference configuration itself: nothing changes")
    for sec, items in sections.items():
        lines += [f"{sec}:"] + items
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.write_text("\n".join(lines) + "\n")
    return path


def _history(run_id: str) -> dict | None:
    f = RUNS_DIR / run_id / "report.json"
    if not f.exists():
        return None
    h = json.loads(f.read_text()).get("history")
    if isinstance(h, str):           # older reports stored it as a Python repr
        import ast
        h = ast.literal_eval(h)
    return h


def plot_studies(c: pd.DataFrame, path: Path) -> None:
    """One panel per study: validation macro-F1 and melanoma recall of each value, reference marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [s for s in STUDIES if (c["study"] == s).any()]
    if not present:
        return
    ncol = min(4, len(present))
    nrow = int(np.ceil(len(present) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax in axes.flat[len(present):]:
        ax.axis("off")
    for ax, study in zip(axes.flat, present):
        t = study_table(c, study)
        t = t.sort_values("value").reset_index(drop=True)
        x = np.arange(len(t))
        ax.bar(x - 0.2, t["val_macro_f1"], 0.38, label="val macro-F1", color="#2a6f97")
        ax.bar(x + 0.2, t["val_mel_recall"], 0.38, label="val mel recall", color="#e9a03b")
        for i, (f1, rc) in enumerate(zip(t["val_macro_f1"], t["val_mel_recall"])):
            ax.text(i - 0.2, f1 + 0.01, f"{f1:.3f}", ha="center", fontsize=7)
            ax.text(i + 0.2, rc + 0.01, f"{rc:.3f}", ha="center", fontsize=7)
        ax.set_xticks(x, [v.replace(" (reference)", "\n(reference)") for v in t["value"]], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(f"{STUDIES[study][0]} ({STUDIES[study][1]})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Phase 5: Model C, one factor changed at a time (validation, seed 42)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_study_curves(c: pd.DataFrame, study: str, path: Path) -> bool:
    """Training and validation loss per epoch for every run of one study (over/underfitting)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = study_table(c, study)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    drawn = False
    for i, (_, r) in enumerate(t.iterrows()):
        h = _history(r["run_id"])
        if not h:
            continue
        color = plt.cm.tab10(i)
        ep = np.arange(1, len(h["loss"]) + 1)
        axes[0].plot(ep, h["loss"], ls="--", color=color, lw=1.2)
        axes[0].plot(ep, h["val_loss"], color=color, lw=1.8, label=r["value"])
        if "val_macro_f1" in h:
            axes[1].plot(ep, h["val_macro_f1"], color=color, lw=1.8, label=r["value"])
        drawn = True
    if not drawn:
        plt.close(fig)
        return False
    axes[0].set_title("Loss: train (dashed) and validation (solid)")
    axes[1].set_title("Validation macro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8)
    fig.suptitle(f"{STUDIES[study][0]}: learning curves", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def _md(df: pd.DataFrame) -> str:
    d = df.copy()
    for col in METRICS:
        if col in d:
            d[col] = d[col].map(lambda v: f"{float(v):.4f}" if col != "train_time_sec" else f"{float(v):.0f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False))


def summarize(write_best: str | None = None, out_dir: Path = OUT_DIR) -> dict:
    """Build every Phase 5 table and figure; returns the winner, the seed statistics and the studies found."""
    rows = load_all_rows()
    c = model_c_runs(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    winner = pick_winner(c)
    parts = ["# Phase 5 summary (validation split only)", "",
             f"Model C runs found: {len(c)} ({(c['seed'] == REFERENCE_SEED).sum()} with seed 42).", ""]
    found = {}
    for study, (title, kind) in STUDIES.items():
        n = int((c["study"] == study).sum())
        found[study] = n
        if n == 0:
            parts += [f"## {title} ({kind})", "", "No run yet.", ""]
            continue
        parts += [f"## {title} ({kind})", "", _md(study_table(c, study)), ""]
        plot_study_curves(c, study, out_dir / f"curves_{study}.png")
    other = c[c["study"] == "other"]
    if len(other[other["seed"] == REFERENCE_SEED]):
        parts += ["## Runs that change more than one factor (not used in the studies)", "",
                  _md(other[["run_id", "differs"] + METRICS]), ""]
    seeds, stats = seed_table(c, winner)
    parts += ["## Winner (highest validation macro-F1, seed 42)", "",
              f"Run `{winner['run_id']}` ({winner['study']}): val macro-F1 {winner['val_macro_f1']:.4f}, "
              f"mel recall {winner['val_mel_recall']:.4f}. Differs from the reference in: "
              f"{winner['differs'] or 'nothing (it is the reference)'}.", "",
              "## Winner repeated over seeds", "", _md(seeds), ""]
    for m, s in stats.items():
        parts.append(f"- {m}: {s['mean']:.4f} ± {s['std']:.4f} (n = {s['n']}, sample std)")
    (out_dir / "summary.md").write_text("\n".join(parts) + "\n")
    plot_studies(c, out_dir / "studies.png")
    (out_dir / "seeds.json").write_text(json.dumps({"winner": winner["run_id"], "stats": stats}, indent=2))
    best_path = write_best_config(winner, Path(write_best)) if write_best else None
    print("\n".join(parts))
    if best_path:
        print(f"\nWinner written as a config: {best_path.relative_to(REPO_ROOT)}")
    return {"winner": winner, "stats": stats, "studies": found, "runs": c}


def merge_into_log(log_path: Path = LOG_PATH, rows_dir: Path = ROWS_DIR) -> int:
    """Append the uploaded Phase 5 rows that are not yet in experiments/log.csv; returns how many."""
    log = pd.read_csv(log_path)
    new = [pd.read_csv(f) for f in sorted(Path(rows_dir).glob("*.csv"))]
    if not new:
        return 0
    new = pd.concat(new, ignore_index=True).drop_duplicates("run_id")
    new = new[~new["run_id"].isin(log["run_id"])][log.columns].sort_values("run_id")
    if len(new):
        new.to_csv(log_path, mode="a", header=False, index=False)
    return len(new)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 tables, figures, winner and seed statistics.")
    parser.add_argument("--write-best", default=None, help="write the winner as a config, e.g. configs/phase5/c_best.yaml")
    parser.add_argument("--merge-into-log", action="store_true", help="append experiments/phase5_rows/*.csv to the log")
    args = parser.parse_args()
    if args.merge_into_log:
        print(f"{merge_into_log()} rows appended to experiments/log.csv")
    summarize(args.write_best)


if __name__ == "__main__":
    main()
