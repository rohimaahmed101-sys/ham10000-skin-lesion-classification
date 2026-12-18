"""One manual training step with tf.GradientTape (spec 3.4).  (Owner: Model Architect)

`manual_train_step` does by hand what model.fit does inside every step:
  1. forward pass   : predictions = model(x, training=True)
  2. loss           : loss = categorical cross-entropy(y, predictions)
  3. gradients      : d loss / d weight for every trainable weight, recorded by the tape
  4. update         : the optimizer moves every weight a small step against its gradient

`run_demo` repeats that step on one fixed batch of training images and records the loss,
which must go down: the network is learning that batch. Model A (without BatchNormalization)
is used because it is small and trains from scratch.

Command line:
    python -m src.gradient_tape --author "Your Name"        (add --steps 40 to change the length)
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np

from src.config import REPO_ROOT, set_seed


def manual_train_step(model, optimizer, loss_fn, x, y):
    """One training step written out by hand; returns the loss value BEFORE the update.

    Args:
        model: a Keras model.
        optimizer: a Keras optimizer (here Adam).
        loss_fn: a Keras loss (here CategoricalCrossentropy).
        x: a batch of images, shape (batch, 224, 224, 3), already preprocessed.
        y: their one-hot labels, shape (batch, n_classes).
    """
    import tensorflow as tf

    with tf.GradientTape() as tape:                       # records every operation on the weights
        predictions = model(x, training=True)             # 1. forward pass (Dropout active)
        loss = loss_fn(y, predictions)                    # 2. loss: one number for the batch
    gradients = tape.gradient(loss, model.trainable_variables)                 # 3. backpropagation
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))       # 4. weight update
    return float(loss)


def run_demo(cfg: dict, author: str, steps: int = 40, batch_size: int = 32, learning_rate: float = 1e-3) -> dict:
    """Train Model A for `steps` manual steps on ONE fixed batch of training images; save the loss curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorflow import keras

    from src import data as D
    from src import models as M

    seed = cfg["seed"]
    set_seed(seed)
    keras.utils.set_random_seed(seed)
    classes = cfg["data"]["classes"]

    meta = D.load_metadata(D.find_data_dir(cfg), classes)
    split_df = D.load_split(cfg, meta)
    train_df = split_df[split_df["split"] == "train"]
    # one fixed batch, stratified so every class appears at least once
    per_class = max(1, batch_size // len(classes))
    batch_df = train_df.groupby("label").sample(n=per_class, random_state=seed)
    batch_df = batch_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    ds = D.make_dataset(batch_df, cfg, "cnn", training=False, batch_size=len(batch_df))
    x, y = next(iter(ds))

    shape = (*cfg["data"]["image_size"], cfg["data"]["channels"])
    # without BatchNormalization: its moving statistics need many steps to settle, so after 40 steps
    # the inference-mode loss would not reflect what the 40 updates learned
    model = M.build_model_a(shape, len(classes), batch_norm=False)
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    loss_fn = keras.losses.CategoricalCrossentropy()

    losses = [manual_train_step(model, optimizer, loss_fn, x, y) for _ in range(steps)]
    final_loss = float(loss_fn(y, model(x, training=False)))
    print(f"Batch of {len(batch_df)} training images; ln(7) = {np.log(len(classes)):.4f} is the loss of a uniform guess")
    for i, value in enumerate(losses, start=1):
        if i <= 5 or i % 5 == 0:
            print(f"step {i:3d}  loss {value:.4f}")
    print(f"After {steps} steps, inference mode (no Dropout): loss {final_loss:.4f}")
    print("Loss decreased." if losses[-1] < losses[0] else "WARNING: loss did not decrease.")

    out_dir = REPO_ROOT / "experiments" / "gradient_tape"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, steps + 1), losses, marker="o", ms=3)
    ax.axhline(np.log(len(classes)), color="grey", ls="--", lw=1, label="ln(7): uniform guess")
    ax.set_xlabel("manual training step")
    ax.set_ylabel("categorical cross-entropy")
    ax.set_title("Model A: manual tf.GradientTape steps on one fixed batch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=120)
    plt.close(fig)
    result = {"date": date.today().isoformat(), "author": author, "model": "Model A custom CNN (no BatchNorm)", "seed": seed,
              "batch_size": len(batch_df), "steps": steps, "optimizer": "adam", "learning_rate": learning_rate,
              "losses": [round(v, 5) for v in losses], "loss_after_eval_mode": round(final_loss, 5)}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print("Saved experiments/gradient_tape/loss_curve.png and result.json")
    return result


def main() -> None:
    """Command line: run the GradientTape demonstration."""
    from src.train import load_experiment_config

    parser = argparse.ArgumentParser(description="Manual training steps with tf.GradientTape (Model A).")
    parser.add_argument("--config", default="configs/model_a.yaml")
    parser.add_argument("--author", required=True)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    run_demo(load_experiment_config(args.config), args.author, args.steps)


if __name__ == "__main__":
    main()
