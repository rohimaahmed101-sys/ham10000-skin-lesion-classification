"""Training entry point and experiment logging.  (Owners: Tech Lead, Experimentation Engineer)

- `append_log`, `make_run_id`: the experiment log, used by the baselines and every network.
- `load_experiment_config`: an experiment config names the file it inherits from
  (configs/base.yaml) and changes only what differs (spec 3.5: one factor at a time).
- `train_run`: trains one Keras model from one config on the TRAIN split, monitors the
  VALIDATION split (val loss for EarlyStopping, macro-F1 every epoch), and records the run:
  a row in experiments/log.csv and experiments/runs/<run_id>/ (history, report, curves).
  The test split is never loaded here.

Command line:
    python -m src.train --config configs/model_a.yaml --author "Your Name"
    python -m src.train --config configs/model_c.yaml --author "Your Name" --init-weights <B weights>
    add --smoke for a 1-epoch run on a small subset that only checks the code (not logged).
    add --seed N to repeat a config with another random seed (Phase 5, final configuration).

Every run saves two weight files: <run_id>.weights.h5 (the whole model, with its input
pipeline) and <run_id>.core.weights.h5 (the network only). Model C should start from the
core file of a Model B run: it loads whatever the augmentation setting of either run.

Checklist items: X1 (experiment log); M5 (Dropout + EarlyStopping), X2 (one config per run),
X3-X6 (Phase 5: studies in configs/phase5/, --seed for the final configuration).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np

from src.config import REPO_ROOT, load_config, set_seed

LOG_PATH = REPO_ROOT / "experiments" / "log.csv"
LOG_COLUMNS = ["run_id", "date", "author", "model", "hyperparameters", "seed", "train_time_sec", "params",
               "train_loss", "train_macro_f1", "val_loss", "val_macro_f1", "val_mel_recall", "notes"]


def make_run_id(tag: str) -> str:
    """Unique, sortable run id: <YYYYMMDD-HHMMSS>_<tag>, e.g. 20261126-231500_B2_logreg."""
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{tag}"


def append_log(row: dict, path: str | Path = LOG_PATH) -> None:
    """Append one run to the experiment log (spec 3.5), writing the header if the file is new.

    `row` must contain exactly LOG_COLUMNS. Dict values (hyperparameters) are stored as JSON.
    """
    missing = [c for c in LOG_COLUMNS if c not in row]
    extra = [c for c in row if c not in LOG_COLUMNS]
    if missing or extra:
        raise KeyError(f"log row mismatch; missing={missing} extra={extra}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v for k, v in row.items()})


# --------------------------------------------------------------------------------------
# Phase 4: training neural networks
# --------------------------------------------------------------------------------------
RUNS_DIR = REPO_ROOT / "experiments" / "runs"
CHECKPOINT_DIR = REPO_ROOT / "models" / "checkpoints"      # git-ignored: weights are too large to commit


def _deep_merge(base: dict, override: dict) -> dict:
    """Return `base` updated by `override`, merging nested dicts key by key."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_experiment_config(path: str | Path) -> dict:
    """Load an experiment config; if it has `inherits: <file>`, start from that file and apply its changes."""
    cfg = load_config(path)
    parent = cfg.pop("inherits", None)
    if parent:
        cfg = _deep_merge(load_experiment_config(parent), cfg)
    return cfg


def make_optimizer(name: str, learning_rate: float, momentum: float = 0.9):
    """The three optimizers the spec asks to compare: 'sgd', 'sgd_momentum' or 'adam'."""
    from tensorflow import keras

    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=learning_rate)
    if name == "sgd_momentum":
        return keras.optimizers.SGD(learning_rate=learning_rate, momentum=momentum)
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    raise ValueError(f"unknown optimizer '{name}'; use sgd, sgd_momentum or adam")


def build_from_config(cfg: dict, init_weights: str | None = None, augment: bool = True):
    """Build the network a config describes; returns (model, core network).

    model.kind: 'cnn' (Model A), 'pretrained_frozen' (Model B) or 'pretrained_finetune' (Model C).
    The returned model takes raw pixels in [0, 255] and does augmentation (training only) and
    its own scaling inside, on the GPU (src.models.with_input_pipeline); `core` is the network
    itself, whose parameters are counted by hand. Model C starts from Model B's trained
    weights (`init_weights`), then unfreezes the last `model.unfreeze_blocks` blocks (default 1).
    `init_weights` is either a *.core.weights.h5 file (the network only; loads into Model C with
    or without augmentation) or a *.weights.h5 file of the whole model (same augmentation setting).
    """
    from src import data as D
    from src import models as M

    m = cfg["model"]
    n_classes = len(cfg["data"]["classes"])
    shape = (*cfg["data"]["image_size"], cfg["data"]["channels"])
    augmenter = D.build_augmenter(cfg["augmentation"], cfg["seed"]) if augment else None
    if m["kind"] == "cnn":
        core = M.build_model_a(shape, n_classes, tuple(m["filters"]), m["dense_units"], m["dropout"],
                               m["activation"], m.get("batch_norm", True))
        return M.with_input_pipeline(core, "cnn", augmenter), core
    if m["kind"] == "pretrained_frozen":
        core = M.build_pretrained(m["base"], shape, n_classes, m["dropout"])
        return M.with_input_pipeline(core, m["base"], augmenter), core
    if m["kind"] == "pretrained_finetune":
        if not init_weights:
            raise ValueError("Model C needs --init-weights: the .core.weights.h5 file saved by the Model B run")
        core = M.build_pretrained(m["base"], shape, n_classes, m["dropout"], name=f"model_c_{m['base']}_finetune")
        if str(init_weights).endswith(".core.weights.h5"):
            core.load_weights(init_weights)
            model = M.with_input_pipeline(core, m["base"], augmenter)
        else:
            model = M.with_input_pipeline(core, m["base"], augmenter)
            model.load_weights(init_weights)
        M.unfreeze_last_block(model, m["base"], m.get("unfreeze_blocks", 1))
        return model, core
    raise ValueError(f"unknown model.kind '{m['kind']}'")


def _labels_and_probs(model, ds, y_true):
    """Predict class probabilities on an unshuffled dataset; returns (y_true, y_pred, y_prob)."""
    y_prob = model.predict(ds, verbose=0)
    return np.asarray(y_true), y_prob.argmax(axis=1), y_prob


def make_macro_f1_callback(val_ds, y_val, classes):
    """Keras callback: after every epoch, add val_macro_f1 and val_mel_recall to the training logs."""
    from tensorflow import keras

    from src.evaluate import classification_metrics

    class MacroF1(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            y, pred, prob = _labels_and_probs(self.model, val_ds, y_val)
            m = classification_metrics(y, pred, classes)
            if logs is not None:
                logs["val_macro_f1"] = m["macro_f1"]
                logs["val_mel_recall"] = m["mel_recall"]

    return MacroF1()


def plot_curves(history: dict, best_epoch: int, title: str, path: Path) -> None:
    """Training and validation curves (loss, accuracy, validation macro-F1) with the restored epoch marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = [("loss", "val_loss", "Loss (categorical cross-entropy)"),
              ("accuracy", "val_accuracy", "Accuracy"),
              (None, "val_macro_f1", "Validation macro-F1")]
    for ax, (tr, va, name) in zip(axes, panels):
        if tr:
            ax.plot(epochs, history[tr], marker="o", ms=3, label="train")
        ax.plot(epochs, history[va], marker="o", ms=3, label="validation")
        ax.axvline(best_epoch, color="grey", ls="--", lw=1, label=f"restored epoch {best_epoch}")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train_run(cfg: dict, author: str, init_weights: str | None = None, smoke: bool = False,
              note: str = "") -> dict:
    """Train one network from one config; log it and save its history, report, curves and weights.

    Data: train split for fitting (augmented on the GPU, shuffled, balanced class weights), validation
    split for monitoring. EarlyStopping watches `training.early_stopping_monitor` (default
    val_loss; val_macro_f1 is the Phase 5 ablation) and restores the best epoch's weights;
    the reported metrics are those of the restored weights.
    smoke=True: 1 epoch on a small subset, to check the code runs; nothing is logged.
    note: free text added to the log's notes column.
    """
    import tensorflow as tf
    from tensorflow import keras

    from src import data as D
    from src import models as M
    from src.evaluate import classification_metrics, format_report

    seed = cfg["seed"]
    set_seed(seed)
    keras.utils.set_random_seed(seed)
    classes = cfg["data"]["classes"]
    t_cfg = cfg["training"]

    meta = D.load_metadata(D.find_data_dir(cfg), classes)
    split_df = D.load_split(cfg, meta)
    D.check_no_leakage(split_df, classes)
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    assert "test" not in set(train_df["split"]) | set(val_df["split"])
    epochs = t_cfg["epochs"]
    if smoke:
        train_df = train_df.sample(256, random_state=seed).reset_index(drop=True)
        val_df = val_df.sample(128, random_state=seed).reset_index(drop=True)
        epochs = 1
    print(f"Train {len(train_df)} | val {len(val_df)} images. Test split is not loaded.")

    augment = t_cfg.get("augment", True)
    model, core = build_from_config(cfg, init_weights, augment)
    trainable, total = M.count_params(core)
    print(f"{cfg['model_name']} ({core.name}): {trainable:,} trainable / {total:,} total parameters; "
          f"augmentation {'on (training only, on the GPU)' if augment else 'off'}")

    # raw pixels in [0, 255]: augmentation and scaling happen inside the model, on the GPU
    train_ds = D.make_dataset(train_df, cfg, "raw", training=True, augment=False)
    val_ds = D.make_dataset(val_df, cfg, "raw", training=False)
    class_weight = (D.class_weights(split_df, len(classes))
                    if cfg["imbalance"]["class_weights"] == "balanced" else None)

    optimizer = make_optimizer(t_cfg["optimizer"], t_cfg["learning_rate"], t_cfg.get("momentum", 0.9))
    model.compile(optimizer=optimizer, loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"])

    monitor = t_cfg.get("early_stopping_monitor", "val_loss")
    if monitor not in ("val_loss", "val_macro_f1"):
        raise ValueError("early_stopping_monitor must be val_loss or val_macro_f1")
    mode = "min" if monitor == "val_loss" else "max"
    # the macro-F1 callback must come first: it writes val_macro_f1 into the logs that EarlyStopping reads
    callbacks = [
        make_macro_f1_callback(val_ds, val_df["label"].to_numpy(), classes),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=t_cfg["early_stopping_patience"],
                                      restore_best_weights=True, verbose=1),
    ]
    t0 = time.perf_counter()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight,
                     callbacks=callbacks, verbose=2)
    train_time = time.perf_counter() - t0
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    best_epoch = int(np.argmin(history["val_loss"]) if mode == "min" else np.argmax(history[monitor])) + 1

    # metrics of the restored (best epoch) weights; train set without augmentation
    train_eval_ds = D.make_dataset(train_df, cfg, "raw", training=False, cache=False)
    y, pred, prob = _labels_and_probs(model, train_eval_ds, train_df["label"])
    m_train_full = classification_metrics(y, pred, classes, y_prob=prob)
    y, pred, prob = _labels_and_probs(model, val_ds, val_df["label"])
    m_val = classification_metrics(y, pred, classes, y_prob=prob)
    print(f"\nRestored epoch {best_epoch} of {len(history['loss'])}; training took {train_time / 60:.1f} min")
    print("Train:", format_report(m_train_full, classes).splitlines()[0])
    print("Validation:")
    print(format_report(m_val, classes))

    if smoke:
        print("\nSmoke test passed: the code runs end to end. Nothing was logged or saved.")
        return {"smoke": True}

    run_id = make_run_id(cfg["run_tag"])
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = CHECKPOINT_DIR / f"{run_id}.weights.h5"
    model.save_weights(weights_path)
    core_weights_path = CHECKPOINT_DIR / f"{run_id}.core.weights.h5"
    core.save_weights(core_weights_path)

    hparams = {"model": cfg["model"], "optimizer": t_cfg["optimizer"], "learning_rate": t_cfg["learning_rate"],
               "batch_size": t_cfg["batch_size"], "max_epochs": t_cfg["epochs"],
               "early_stopping_patience": t_cfg["early_stopping_patience"], "augment": augment, "augment_on": "GPU (inside the model)",
               "class_weights": cfg["imbalance"]["class_weights"], "init_weights": Path(init_weights).name if init_weights else None}
    if t_cfg["optimizer"] == "sgd_momentum":
        hparams["momentum"] = t_cfg.get("momentum", 0.9)
    if monitor != "val_loss":
        hparams["early_stopping_monitor"] = monitor
    if cfg.get("study"):
        hparams["study"] = cfg["study"]
    report = {"run_id": run_id, "model": cfg["model_name"], "keras_name": core.name, "author": author, "hyperparameters": hparams, "seed": seed,
              "train_time_sec": round(train_time, 1), "trainable_params": trainable, "total_params": total,
              "epochs_run": len(history["loss"]), "restored_epoch": best_epoch,
              "train": m_train_full, "val": m_val, "history": history}
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    plot_curves(history, best_epoch, f"{cfg['run_tag']}  ({run_id})", run_dir / "curves.png")

    append_log({
        "run_id": run_id, "date": date.today().isoformat(), "author": author, "model": cfg["model_name"],
        "hyperparameters": hparams, "seed": seed, "train_time_sec": round(train_time, 2), "params": trainable,
        "train_loss": round(m_train_full["log_loss"], 4), "train_macro_f1": round(m_train_full["macro_f1"], 4),
        "val_loss": round(m_val["log_loss"], 4), "val_macro_f1": round(m_val["macro_f1"], 4),
        "val_mel_recall": round(m_val["mel_recall"], 4),
        "notes": (f"restored epoch {best_epoch}/{len(history['loss'])} (EarlyStopping on {monitor}); "
                  f"total params {total:,}; weights {weights_path.name} (not committed)"
                  + (f"; {note}" if note else "")),
    })
    print(f"\nLogged {run_id}. Files: experiments/runs/{run_id}/ ; weights: models/checkpoints/{weights_path.name}")
    return {"run_id": run_id, "weights": str(weights_path), "core_weights": str(core_weights_path), "report": report}


def main() -> None:
    """Command line: train one network from one experiment config."""
    parser = argparse.ArgumentParser(description="Train one network (train split) and evaluate it on validation.")
    parser.add_argument("--config", required=True, help="experiment config, e.g. configs/model_a.yaml")
    parser.add_argument("--author", required=True, help="team member who runs the experiment (experiment log)")
    parser.add_argument("--init-weights", default=None, help="Model C only: the Model B .weights.h5 file")
    parser.add_argument("--smoke", action="store_true", help="1 epoch on a small subset; checks the code, logs nothing")
    parser.add_argument("--seed", type=int, default=None,
                        help="override the config's seed (the run tag gets _seed<N>); Phase 5 final configuration")
    parser.add_argument("--note", default="", help="free text added to the log's notes column")
    args = parser.parse_args()
    cfg = load_experiment_config(args.config)
    if args.seed is not None and args.seed != cfg["seed"]:
        cfg["seed"] = args.seed
        cfg["run_tag"] = f"{cfg['run_tag']}_seed{args.seed}"
    out = train_run(cfg, args.author, args.init_weights, args.smoke, args.note)
    if not args.smoke:
        print("RUN_ID=" + out["run_id"])
        print("WEIGHTS=" + out["weights"])
        print("CORE_WEIGHTS=" + out["core_weights"])


if __name__ == "__main__":
    main()
