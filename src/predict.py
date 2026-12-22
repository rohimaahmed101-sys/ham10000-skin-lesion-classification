"""Inference on a raw image: same preprocessing as training, returns class and confidence.
(Owner: Evaluation and Deployment Engineer)

    python -m src.predict --weights final_model.weights.h5 photo1.jpg photo2.png

Pipeline, identical to training: decode the image (JPEG, PNG, ...) -> resize to 224 x 224 with the
same function as the training data (src.data.resize_image) -> the final network, whose input
pipeline does the ImageNet scaling itself (src.models.with_input_pipeline). Augmentation layers
are in the graph but inactive at inference (training=False), so a prediction never changes.

The model is rebuilt from configs/final.yaml and the saved weights are loaded into it: no .keras
file is needed, and the preprocessing cannot drift from training.

Checklist items: I1 (raw input -> class + confidence), I2 (same preprocessing), I3 (inference
time and model size), I4 (no duplicated preprocessing).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from src.train import load_experiment_config

DEFAULT_CONFIG = "configs/final.yaml"
DISCLAIMER = ("Course project (AIE231). Not a diagnostic tool: it must never be used to diagnose "
              "or reassure a real patient.")


class Predictor:
    """The final model, loaded once; `predict(path)` returns the class, the confidence and all 7 probabilities."""

    def __init__(self, weights: str, config: str = DEFAULT_CONFIG):
        from src.final_test import _build_final

        self.cfg = load_experiment_config(config)
        self.classes = self.cfg["data"]["classes"]
        self.size = tuple(self.cfg["data"]["image_size"])
        self.model, _ = _build_final(self.cfg)
        self.model.load_weights(weights)
        self.weights = weights
        self.size_mb = os.path.getsize(weights) / 2**20

    def load_image(self, path: str):
        """Decode any common image format and resize it exactly like the training images."""
        import tensorflow as tf

        from src.data import resize_image

        img = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
        return resize_image(img, self.size)

    def predict(self, path: str) -> dict:
        import tensorflow as tf

        x = tf.cast(self.load_image(path), tf.float32)[tf.newaxis]
        t0 = time.perf_counter()
        prob = self.model(x, training=False).numpy()[0]
        ms = (time.perf_counter() - t0) * 1000
        i = int(np.argmax(prob))
        return {"class": self.classes[i], "confidence": float(prob[i]),
                "probabilities": {c: float(p) for c, p in zip(self.classes, prob)}, "time_ms": ms}

    def timing(self, paths: list[str], warmup: int = 3) -> dict:
        """Average inference time per image (after a few warm-up calls) and the model size on disk."""
        for p in paths[:warmup]:
            self.predict(p)
        times = [self.predict(p)["time_ms"] for p in paths]
        return {"images": len(times), "mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
                "model_size_mb": round(self.size_mb, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the lesion class of one or more images.")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--weights", required=True, help="final_model.weights.h5 (from notebook 06 / Google Drive)")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    pred = Predictor(args.weights, args.config)
    print(f"Model: {args.config}, weights {Path(args.weights).name} ({pred.size_mb:.1f} MB)")
    for img in args.images:
        r = pred.predict(img)
        top = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])[:3]
        print(f"{img}: {r['class']} ({r['confidence']:.1%})  top 3: "
              + ", ".join(f"{c} {p:.1%}" for c, p in top) + f"  [{r['time_ms']:.0f} ms]")
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
