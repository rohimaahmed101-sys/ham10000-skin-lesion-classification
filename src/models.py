"""Baselines and neural network architectures.  (Owners: Baseline Engineer, Model Architect)

Phase 3 — baselines (scikit-learn):
- B1 trivial baseline: always predict the majority class (nv). Its probabilities are the
  training-set class frequencies.
- B2 simple learned baseline: multinomial logistic regression on 32 x 32 RGB pixels,
  standardised with statistics from the training split, balanced class weights.

Phase 4 — neural networks (Keras, image track of spec 3.4):
- Model A: custom CNN trained from scratch (4 conv blocks, Dropout).
- Model B: ResNet-50 with ImageNet weights, frozen base, new classifier head.
- Model C: Model B with the last block (conv5) unfrozen, trained with a small learning rate.
Each model has a hand parameter count (`hand_count_*`) that the notebooks check against
model.summary().

TensorFlow is imported inside the Keras functions only, so the baselines run without it.

Checklist items: B1, B2 (Phase 3); M1-M5, M8 (Phase 4).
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


# --------------------------------------------------------------------------------------
# Phase 4: neural networks (Keras)
# --------------------------------------------------------------------------------------
# Pretrained bases allowed by the spec (section 8): VGG16 or ResNet-50 with ImageNet weights.
# value: (keras.applications class name, prefix of the last block's layers, feature channels)
PRETRAINED = {
    "resnet50": ("ResNet50", "conv5_", 2048),
    "vgg16": ("VGG16", "block5_", 512),
}


def build_model_a(input_shape=(224, 224, 3), n_classes: int = 7, filters=(32, 64, 128, 256),
                  dense_units: int = 128, dropout: float = 0.3, activation: str = "relu"):
    """Model A: custom CNN trained from scratch.

    Four blocks of Conv2D(3x3, 'same' padding) + MaxPooling2D(2): each block halves the
    height and width (224 -> 112 -> 56 -> 28 -> 14) and doubles the filters, so the network
    trades spatial detail for more feature channels. GlobalAveragePooling turns the
    14x14x256 map into 256 numbers without the millions of weights a Flatten + Dense would
    need. Dropout before and after the hidden Dense layer regularises the classifier.
    The output is Dense(n_classes) with softmax, trained with categorical cross-entropy.
    Inputs are expected scaled to [0, 1] (src.data.get_preprocess('cnn')).
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    for i, f in enumerate(filters, start=1):
        x = layers.Conv2D(f, 3, padding="same", activation=activation, name=f"conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout1")(x)
    x = layers.Dense(dense_units, activation=activation, name="dense")(x)
    x = layers.Dropout(dropout, name="dropout2")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="softmax")(x)
    return keras.Model(inputs, outputs, name="model_a_cnn")


def hand_count_model_a(input_shape=(224, 224, 3), n_classes: int = 7, filters=(32, 64, 128, 256),
                       dense_units: int = 128) -> list[dict]:
    """Parameter count of Model A by hand, layer by layer (spec 3.4 formulas).

    Conv2D = (F x F x C_in + 1) x filters;  Dense = inputs x units + units.
    Pooling, GlobalAveragePooling and Dropout have no parameters.
    Returns rows {layer, output_shape, formula, params}.
    """
    h, w, c_in = input_shape
    rows = [{"layer": "image", "output_shape": f"{h}x{w}x{c_in}", "formula": "-", "params": 0}]
    for i, f in enumerate(filters, start=1):
        rows.append({"layer": f"conv{i}", "output_shape": f"{h}x{w}x{f}",
                     "formula": f"(3x3x{c_in}+1)x{f}", "params": (3 * 3 * c_in + 1) * f})
        h, w = h // 2, w // 2
        rows.append({"layer": f"pool{i}", "output_shape": f"{h}x{w}x{f}", "formula": "-", "params": 0})
        c_in = f
    rows += [
        {"layer": "gap", "output_shape": f"{c_in}", "formula": "-", "params": 0},
        {"layer": "dropout1", "output_shape": f"{c_in}", "formula": "-", "params": 0},
        {"layer": "dense", "output_shape": f"{dense_units}", "formula": f"{c_in}x{dense_units}+{dense_units}",
         "params": c_in * dense_units + dense_units},
        {"layer": "dropout2", "output_shape": f"{dense_units}", "formula": "-", "params": 0},
        {"layer": "softmax", "output_shape": f"{n_classes}", "formula": f"{dense_units}x{n_classes}+{n_classes}",
         "params": dense_units * n_classes + n_classes},
    ]
    return rows


def build_pretrained(base_name: str = "resnet50", input_shape=(224, 224, 3), n_classes: int = 7,
                     dropout: float = 0.3, weights: str | None = "imagenet"):
    """Model B: pretrained base (ImageNet weights) with a FROZEN base and a new classifier head.

    The base is called with training=False, so its BatchNormalization layers always use the
    ImageNet statistics, also later when Model C unfreezes the last block (the standard
    Keras fine-tuning recipe). Head: GlobalAveragePooling -> Dropout -> Dense(n_classes, softmax).
    Inputs must use the base's own preprocessing (src.data.get_preprocess(base_name)).
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    if base_name not in PRETRAINED:
        raise ValueError(f"base must be one of {list(PRETRAINED)} (spec: VGG16 or ResNet-50 only)")
    cls_name = PRETRAINED[base_name][0]
    base = getattr(keras.applications, cls_name)(include_top=False, weights=weights, input_shape=input_shape)
    base.trainable = False

    inputs = keras.Input(shape=input_shape, name="image")
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="softmax")(x)
    return keras.Model(inputs, outputs, name=f"model_b_{base_name}_frozen")


def get_base(model):
    """Return the pretrained base sub-model inside a Model B / Model C network."""
    from tensorflow import keras

    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("no pretrained base found in this model")


def unfreeze_last_block(model, base_name: str = "resnet50"):
    """Model C: unfreeze the last block of the base (conv5_* for ResNet-50, block5_* for VGG16).

    BatchNormalization layers stay frozen (and run in inference mode, see build_pretrained),
    so a small batch cannot overwrite the ImageNet statistics. Every other layer of the base
    stays frozen. The model must be compiled again afterwards, with a small learning rate.
    """
    from tensorflow.keras import layers

    prefix = PRETRAINED[base_name][1]
    base = get_base(model)
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith(prefix) and not isinstance(layer, layers.BatchNormalization)
    return model


def hand_count_head(base_name: str = "resnet50", n_classes: int = 7) -> list[dict]:
    """Trainable parameters of the new head (Model B): Dense = channels x classes + classes."""
    ch = PRETRAINED[base_name][2]
    return [
        {"layer": "gap", "output_shape": f"{ch}", "formula": "-", "params": 0},
        {"layer": "dropout", "output_shape": f"{ch}", "formula": "-", "params": 0},
        {"layer": "softmax", "output_shape": f"{n_classes}", "formula": f"{ch}x{n_classes}+{n_classes}",
         "params": ch * n_classes + n_classes},
    ]


def hand_count_last_block(base_name: str = "resnet50") -> list[dict]:
    """Trainable parameters of the unfrozen last block (Model C), convolutions only (BatchNorm frozen).

    ResNet-50 conv5: three bottleneck blocks of 1x1 -> 3x3 -> 1x1 convolutions; the first block
    also has a 1x1 shortcut convolution (1024 -> 2048). VGG16 block5: three 3x3 convolutions 512 -> 512.
    Conv2D = (F x F x C_in + 1) x filters.
    """
    def conv(name, f, c_in, c_out):
        return {"layer": name, "output_shape": f"7x7x{c_out}" if base_name == "resnet50" else f"14x14x{c_out}",
                "formula": f"({f}x{f}x{c_in}+1)x{c_out}", "params": (f * f * c_in + 1) * c_out}

    if base_name == "vgg16":
        return [conv(f"block5_conv{i}", 3, 512, 512) for i in (1, 2, 3)]
    rows = [conv("conv5_block1_0_conv", 1, 1024, 2048), conv("conv5_block1_1_conv", 1, 1024, 512),
            conv("conv5_block1_2_conv", 3, 512, 512), conv("conv5_block1_3_conv", 1, 512, 2048)]
    for b in (2, 3):
        rows += [conv(f"conv5_block{b}_1_conv", 1, 2048, 512), conv(f"conv5_block{b}_2_conv", 3, 512, 512),
                 conv(f"conv5_block{b}_3_conv", 1, 512, 2048)]
    return rows


def count_params(model) -> tuple[int, int]:
    """(trainable, total) parameter counts of a Keras model, as model.summary() reports them."""
    import numpy as np

    trainable = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    total = int(model.count_params())
    return trainable, total
