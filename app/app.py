"""Gradio demo: upload a dermatoscopic photo, get the 7 class probabilities.  (Owner: Evaluation and Deployment Engineer)

    HAM_WEIGHTS=/path/to/final_model.weights.h5 python app/app.py          # local
    (in Colab: notebooks/07_demo.ipynb, which also makes a public link)

Uses src.predict.Predictor, so the preprocessing is the training preprocessing. Not a diagnostic tool.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere

import gradio as gr

from src.predict import DISCLAIMER, Predictor

NAMES = {"akiec": "Actinic keratosis / intraepithelial carcinoma (akiec)", "bcc": "Basal cell carcinoma (bcc)",
         "bkl": "Benign keratosis-like lesion (bkl)", "df": "Dermatofibroma (df)", "mel": "Melanoma (mel)",
         "nv": "Melanocytic nevus / mole (nv)", "vasc": "Vascular lesion (vasc)"}


def build_app(predictor: Predictor, examples: list[str] | None = None) -> gr.Blocks:
    def classify(path):
        if path is None:
            return {}, ""
        r = predictor.predict(path)
        note = (f"**Prediction:** {NAMES[r['class']]}, confidence {r['confidence']:.1%} "
                f"({r['time_ms']:.0f} ms on this machine).")
        return {NAMES[c]: p for c, p in r["probabilities"].items()}, note

    with gr.Blocks(title="HAM10000 skin lesion classifier") as demo:
        gr.Markdown("# Skin lesion classifier (HAM10000, 7 classes)\n"
                    "Fine-tuned ResNet-50 (Model C, Phase 5 best). Upload one dermatoscopic photo.\n\n"
                    f"> {DISCLAIMER}")
        with gr.Row():
            image = gr.Image(type="filepath", label="Dermatoscopic photo")
            with gr.Column():
                label = gr.Label(num_top_classes=7, label="Probability per class")
                note = gr.Markdown()
        image.change(classify, inputs=image, outputs=[label, note])
        if examples:
            gr.Examples(examples, inputs=image)
    return demo


if __name__ == "__main__":
    weights = os.environ.get("HAM_WEIGHTS")
    if not weights:
        raise SystemExit("Set HAM_WEIGHTS to the path of final_model.weights.h5")
    build_app(Predictor(weights)).launch(share=os.environ.get("HAM_SHARE") == "1")
