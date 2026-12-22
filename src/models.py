"""Baselines and neural network architectures.  (Owners: Baseline Engineer, Model Architect)

Phase 3 — baselines (scikit-learn):
- B1 trivial baseline: always predict the majority class (nv). Its probabilities are the
  training-set class frequencies.
- B2 simple learned baseline: multinomial logistic regression on 32 x 32 RGB pixels,
  standardised with statistics from the training split, balanced class weights.

Phase 4 — neural networks (Keras, image track of spec 3.4):
- Model A: custom CNN trained from scratch (4 conv blocks with BatchNormalization, Dropout).
- Model B: ResNet-50 with ImageNet weights, frozen base, new classifier head.
- Model C: Model B with the last block (conv5) unfrozen, trained with a small learning rate.
Each model has a hand parameter count (`hand_count_*`) that the notebooks check against
model.summary().

TensorFlow is imported inside the Keras functions only, so the baselines run without it.

`with_input_pipeline` puts augmentation and scaling inside the network, so they run on the GPU.

Checklist items: B1, B2 (Phase 3); M1-M5, M8 (Phase 4); X5 architecture study (Phase 5: unfreeze_blocks).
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
# Blocks of each base from the top: unfreeze_blocks = 1 opens the first prefix, 2 the first two.
BLOCK_PREFIXES = {
    "resnet50": ("conv5_", "conv4_", "conv3_"),
    "vgg16": ("block5_", "block4_", "block3_"),
}


def build_model_a(input_shape=(224, 224, 3), n_classes: int = 7, filters=(32, 64, 128, 256),
                  dense_units: int = 128, dropout: float = 0.3, activation: str = "relu",
                  batch_norm: bool = True):
    """Model A: custom CNN trained from scratch.

    Four blocks of Conv2D(3x3, 'same' padding) [+ BatchNormalization] + activation +
    MaxPooling2D(2): each block halves the height and width (224 -> 112 -> 56 -> 28 -> 14)
    and doubles the filters, so the network trades spatial detail for more feature channels.
    BatchNormalization keeps each block's outputs on a stable scale, which steadies training
    from scratch with heavily weighted classes. GlobalAveragePooling turns the 14x14x256 map
    into 256 numbers without the millions of weights a Flatten + Dense would need. Dropout
    before and after the hidden Dense layer regularises the classifier. The output is
    Dense(n_classes) with softmax, trained with categorical cross-entropy.
    Inputs are expected scaled to [0, 1] (see `with_input_pipeline`).
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    for i, f in enumerate(filters, start=1):
        if batch_norm:
            x = layers.Conv2D(f, 3, padding="same", name=f"conv{i}")(x)
            x = layers.BatchNormalization(name=f"bn{i}")(x)
            x = layers.Activation(activation, name=f"act{i}")(x)
        else:
            x = layers.Conv2D(f, 3, padding="same", activation=activation, name=f"conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout1")(x)
    x = layers.Dense(dense_units, activation=activation, name="dense")(x)
    x = layers.Dropout(dropout, name="dropout2")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="softmax")(x)
    return keras.Model(inputs, outputs, name="model_a_cnn")


def hand_count_model_a(input_shape=(224, 224, 3), n_classes: int = 7, filters=(32, 64, 128, 256),
                       dense_units: int = 128, batch_norm: bool = True) -> list[dict]:
    """Parameter count of Model A by hand, layer by layer (spec 3.4 formulas).

    Conv2D = (F x F x C_in + 1) x filters;  Dense = inputs x units + units;
    BatchNormalization = 4 x channels: gamma and beta are trained (2 x channels), the moving
    mean and variance are not (2 x channels). Pooling, activation, GlobalAveragePooling and
    Dropout have no parameters. Returns rows {layer, output_shape, formula, params, trainable}.
    """
    h, w, c_in = input_shape
    rows = [{"layer": "image", "output_shape": f"{h}x{w}x{c_in}", "formula": "-", "params": 0, "trainable": 0}]
    for i, f in enumerate(filters, start=1):
        p = (3 * 3 * c_in + 1) * f
        rows.append({"layer": f"conv{i}", "output_shape": f"{h}x{w}x{f}",
                     "formula": f"(3x3x{c_in}+1)x{f}", "params": p, "trainable": p})
        if batch_norm:
            rows.append({"layer": f"bn{i}", "output_shape": f"{h}x{w}x{f}",
                         "formula": f"4x{f} (2x{f} trainable)", "params": 4 * f, "trainable": 2 * f})
            rows.append({"layer": f"act{i}", "output_shape": f"{h}x{w}x{f}", "formula": "-", "params": 0, "trainable": 0})
        h, w = h // 2, w // 2
        rows.append({"layer": f"pool{i}", "output_shape": f"{h}x{w}x{f}", "formula": "-", "params": 0, "trainable": 0})
        c_in = f
    dense = c_in * dense_units + dense_units
    out = dense_units * n_classes + n_classes
    rows += [
        {"layer": "gap", "output_shape": f"{c_in}", "formula": "-", "params": 0, "trainable": 0},
        {"layer": "dropout1", "output_shape": f"{c_in}", "formula": "-", "params": 0, "trainable": 0},
        {"layer": "dense", "output_shape": f"{dense_units}", "formula": f"{c_in}x{dense_units}+{dense_units}",
         "params": dense, "trainable": dense},
        {"layer": "dropout2", "output_shape": f"{dense_units}", "formula": "-", "params": 0, "trainable": 0},
        {"layer": "softmax", "output_shape": f"{n_classes}", "formula": f"{dense_units}x{n_classes}+{n_classes}",
         "params": out, "trainable": out},
    ]
    return rows


def build_pretrained(base_name: str = "resnet50", input_shape=(224, 224, 3), n_classes: int = 7,
                     dropout: float = 0.3, weights: str | None = "imagenet", name: str | None = None):
    """Model B: pretrained base (ImageNet weights) with a FROZEN base and a new classifier head.

    The base is called with training=False, so its BatchNormalization layers always use the
    ImageNet statistics, also later when Model C unfreezes the last block (the standard
    Keras fine-tuning recipe). Head: GlobalAveragePooling -> Dropout -> Dense(n_classes, softmax).
    Inputs must use the base's own preprocessing (src.data.get_preprocess(base_name)).
    `name`: the Keras model name; default model_b_<base>_frozen (Model C passes its own name).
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
    return keras.Model(inputs, outputs, name=name or f"model_b_{base_name}_frozen")


def get_base(model):
    """Return the pretrained base (the sub-model named 'resnet50' or 'vgg16'), searching nested models."""
    from tensorflow import keras

    for layer in model.layers:
        if isinstance(layer, keras.Model):
            if layer.name in PRETRAINED:
                return layer
            try:
                return get_base(layer)
            except ValueError:
                pass
    raise ValueError("no pretrained base found in this model")


def unfreeze_last_block(model, base_name: str = "resnet50", n_blocks: int = 1):
    """Model C: unfreeze the last `n_blocks` blocks of the base; every other layer stays frozen.

    n_blocks = 1: conv5_* (ResNet-50) or block5_* (VGG16), the Phase 4 Model C.
    n_blocks = 2: also conv4_* / block4_* (the Phase 5 architecture study).
    BatchNormalization layers stay frozen (and run in inference mode, see build_pretrained),
    so a small batch cannot overwrite the ImageNet statistics. The model must be compiled
    again afterwards, with a small learning rate.
    """
    from tensorflow.keras import layers

    if not 1 <= n_blocks <= len(BLOCK_PREFIXES[base_name]):
        raise ValueError(f"n_blocks must be 1..{len(BLOCK_PREFIXES[base_name])}")
    prefixes = BLOCK_PREFIXES[base_name][:n_blocks]
    base = get_base(model)
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith(prefixes) and not isinstance(layer, layers.BatchNormalization)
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


def hand_count_last_block(base_name: str = "resnet50", n_blocks: int = 1) -> list[dict]:
    """Trainable parameters of the unfrozen blocks (Model C), convolutions only (BatchNorm frozen).

    ResNet-50 conv5: three bottleneck blocks of 1x1 -> 3x3 -> 1x1 convolutions (512 -> 512 -> 2048);
    the first block also has a 1x1 shortcut convolution (1024 -> 2048). conv4 (n_blocks = 2): six
    bottleneck blocks (256 -> 256 -> 1024), the first with a 1x1 shortcut (512 -> 1024).
    VGG16 block5: three 3x3 convolutions 512 -> 512; block4: 256 -> 512, then 512 -> 512 twice.
    Conv2D = (F x F x C_in + 1) x filters.
    """
    def conv(name, f, c_in, c_out, hw):
        return {"layer": name, "output_shape": f"{hw}x{hw}x{c_out}",
                "formula": f"({f}x{f}x{c_in}+1)x{c_out}", "params": (f * f * c_in + 1) * c_out}

    if base_name == "vgg16":
        rows = [conv(f"block5_conv{i}", 3, 512, 512, 14) for i in (1, 2, 3)]
        if n_blocks >= 2:
            rows += [conv("block4_conv1", 3, 256, 512, 28), conv("block4_conv2", 3, 512, 512, 28),
                     conv("block4_conv3", 3, 512, 512, 28)]
        return rows
    rows = [conv("conv5_block1_0_conv", 1, 1024, 2048, 7), conv("conv5_block1_1_conv", 1, 1024, 512, 7),
            conv("conv5_block1_2_conv", 3, 512, 512, 7), conv("conv5_block1_3_conv", 1, 512, 2048, 7)]
    for b in (2, 3):
        rows += [conv(f"conv5_block{b}_1_conv", 1, 2048, 512, 7), conv(f"conv5_block{b}_2_conv", 3, 512, 512, 7),
                 conv(f"conv5_block{b}_3_conv", 1, 512, 2048, 7)]
    if n_blocks >= 2:
        rows += [conv("conv4_block1_0_conv", 1, 512, 1024, 14), conv("conv4_block1_1_conv", 1, 512, 256, 14),
                 conv("conv4_block1_2_conv", 3, 256, 256, 14), conv("conv4_block1_3_conv", 1, 256, 1024, 14)]
        for b in range(2, 7):
            rows += [conv(f"conv4_block{b}_1_conv", 1, 1024, 256, 14), conv(f"conv4_block{b}_2_conv", 3, 256, 256, 14),
                     conv(f"conv4_block{b}_3_conv", 1, 256, 1024, 14)]
    if n_blocks >= 3:
        raise NotImplementedError("hand count written for n_blocks 1 and 2")
    return rows


def count_params(model) -> tuple[int, int]:
    """(trainable, total) parameter counts of a Keras model, as model.summary() reports them."""
    import numpy as np

    trainable = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    total = int(model.count_params())
    return trainable, total


def with_input_pipeline(core, preprocess_name: str, augmenter=None):
    """Wrap a network so it takes raw pixels in [0, 255] and does augmentation and scaling itself.

    raw image -> [augmentation, training only] -> scaling for the network -> core network.
    Running these steps inside the model puts them on the GPU; in tf.data they ran on the
    CPU and slowed every epoch several times over. Random augmentation layers are active
    only when the model is called with training=True (model.fit), never in predict/evaluate,
    so validation and test images are never augmented. The scaling is the same as
    src.data.get_preprocess: x / 255 for 'cnn'; for 'resnet50' and 'vgg16' the ImageNet
    'caffe' mode (RGB -> BGR, minus the ImageNet channel means).
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=core.input_shape[1:], name="raw_image")
    x = augmenter(inputs) if augmenter is not None else inputs
    if preprocess_name == "cnn":
        x = layers.Rescaling(1.0 / 255, name="scale_0_1")(x)
    elif preprocess_name in PRETRAINED:
        x = layers.Lambda(lambda t: t[..., ::-1], name="rgb_to_bgr")(x)
        x = layers.Normalization(mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0],
                                 name="imagenet_caffe")(x)
    else:
        raise ValueError(f"unknown preprocessing '{preprocess_name}'")
    outputs = core(x)
    return keras.Model(inputs, outputs, name=core.name)
