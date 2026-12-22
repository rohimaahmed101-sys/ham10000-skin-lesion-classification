# HAM10000 Skin Lesion Classification

7-class skin lesion classification on HAM10000 with TensorFlow/Keras: a custom CNN compared with VGG16 / ResNet-50 transfer learning, with lesion-level splits that prevent data leakage, and a full error analysis.

**Course:** AIE231 Neural Networks, Faculty of Computer Science & Engineering, Alamein International University
**Status:** Phases 1–7 complete. Final model (Model C, batch 64) on the held-out test split, used once: accuracy 0.7589, macro-F1 0.6107, melanoma recall 0.7440, macro AUC 0.9507, against 0.3634 macro-F1 for the best baseline. Phase 5: winner over 3 seeds, validation macro-F1 0.6104 ± 0.0345. Demo (Phase 7): Gradio app, 270 ms per image, model 204.7 MB. Report and slides in `report/`.

---

## Team

| Name | GitHub | Work package |
|------|--------|--------------|
| Rohima Ahmed Ibrahim | [rohimaahmed101-sys](https://github.com/rohimaahmed101-sys) | 1. Tech Lead + 2. Data Engineer + 5. Experimentation Engineer |
| Shaimaa Kotit | [shaimaakotit-29](https://github.com/shaimaakotit-29) | 3. Baseline & Analysis Engineer |
| Doha Mahmoud | [dohaalaraby-lang](https://github.com/dohaalaraby-lang) | 4. Model Architect |
| Radwa Sabry Saber | [RadwaSabry1](https://github.com/RadwaSabry1) | 6. Evaluation & Deployment Engineer |

### Responsibilities

| Member | Owns | Neural-network experiment(s) | Main files |
|---|---|---|---|
| Rohima | Repository, integration, merges, final model selection (validation only); data loading, lesion-level split, preprocessing, imbalance handling, augmentation (Phases 1–2); all Phase 5 experiments: learning-rate, batch-size and optimizer studies (SGD, SGD + momentum, Adam), the architecture study, the ablations and the final configuration over 3 seeds; assembling the report and slides | The 11 Phase 5 Model C runs and the 3-seed final configuration | `src/data.py`, `src/summarize.py`, `configs/`, `report/` |
| Shaimaa | Both baselines; EDA; experiment log; learning curves of Model A | Model A (custom CNN) compared with the baselines | `src/baselines.py`, `src/train.py`, `experiments/` |
| Doha | Architectures of models A, B, C; hand parameter counts checked against `model.summary()`; regularization; manual `tf.GradientTape` training step | Models B and C (ResNet-50 frozen, then fine-tuned); the GradientTape step | `src/models.py`, `src/gradient_tape.py` |
| Radwa | Test-set evaluation (run once), confusion matrix, ROC / AUC, error analysis of 20+ samples, inference pipeline, demo | The fix proposed for the most common confusion | `src/evaluate.py`, `src/predict.py`, `app/` |

Every member trains at least one neural-network experiment, commits from her own account, writes the report section of her work package, and must be able to explain the whole pipeline in the individual defense. Pull requests are reviewed by a different member (Rohima ↔ Shaimaa, Doha ↔ Radwa).

---

## Problem statement

Clinicians who review dermatoscopic images of pigmented skin lesions need help deciding which lesions deserve urgent specialist attention. Our model takes one dermatoscopic image and predicts which of seven diagnostic categories it belongs to (actinic keratoses / intraepithelial carcinoma, basal cell carcinoma, benign keratosis-like lesions, dermatofibroma, melanoma, melanocytic nevi, vascular lesions), with a probability for each class. The most costly error is a missed malignancy: labelling a melanoma, basal cell carcinoma or actinic keratosis as a benign lesion can delay treatment, while flagging a benign lesion as suspicious costs only an extra specialist review. The model is a course project that illustrates decision support; **it is not a diagnostic tool.**

## Task definition

| Element | Decision | Justification |
|---|---|---|
| Input | One RGB dermatoscopic image, resized to 224 × 224 × 3 | Native input size of VGG16 and ResNet-50, so all models see the same input. All originals are 600 × 450 RGB |
| Pixel scaling | Custom CNN: pixels / 255. VGG16 / ResNet-50: the model's own Keras `preprocess_input` | Pretrained weights expect the scaling used during ImageNet training |
| Output | Dense(7) with softmax | Classes are mutually exclusive; one probability per class. Prediction = argmax, confidence = its probability |
| Loss | Categorical cross-entropy | Standard pairing with softmax for single-label multiclass problems. A class-weighted version is tested for imbalance |
| Primary metric | **Macro-F1** on the validation set (used for model selection) | Every class counts equally; 66.95 % of images are `nv`, so accuracy alone is misleading |
| Key secondary metric | **Melanoma recall** | A missed melanoma is the most dangerous error |
| Also reported | Accuracy, confusion matrix, per-class precision / recall / F1, one-vs-rest ROC and AUC | Required on the test set for the final model and both baselines |

## Dataset

- **Name:** HAM10000 ("Human Against Machine with 10000 training images")
- **Download used:** Kaggle mirror [`kmader/skin-cancer-mnist-ham10000`](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- **Licence:** CC BY-NC 4.0 (non-commercial use with attribution), which permits academic use
- **Citation:** Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161

Raw data is **not** stored in this repository. See [`data/README.md`](data/README.md) to download it.

### Dataset check (Phase 1)

Measured by [`notebooks/00_phase1_dataset_check.ipynb`](notebooks/00_phase1_dataset_check.ipynb) on 20 Nov 2026:

| Finding | Value |
|---|---|
| Unique images | 10,015 (the Kaggle copy stores each image twice; all copies are identical) |
| Classes | 7 — nv 6,705 (66.95 %), mel 1,113 (11.11 %), bkl 1,099 (10.97 %), bcc 514 (5.13 %), akiec 327 (3.27 %), vasc 142 (1.42 %), df 115 (1.15 %) |
| Imbalance ratio (largest / smallest) | 58.3 |
| Lesions | 7,470; 1,956 lesions have 2–6 images (4,501 images) → splits are made by `lesion_id` |
| Byte-identical images with different IDs | 2 pairs |
| Missing metadata | age 57 NaN; sex 57 "unknown"; localization 234 "unknown" |
| Image size | All 600 × 450 RGB |

### Training-time check (Phase 1, estimate)

Measured by [`notebooks/00b_training_time_check.ipynb`](notebooks/00b_training_time_check.ipynb) on a free Colab Tesla T4 (TensorFlow 2.21.0), 224 × 224 images, batch 32. The spec requires one training run to finish in under 30 minutes.

| Model (placeholder for timing) | Estimated 30-epoch run | Max epochs in 30 min |
|---|---|---|
| A Custom CNN | 6.4 min | 167 |
| B ResNet-50 frozen | 16.9 min | 53 |
| C ResNet-50 fine-tune | 21.3 min | 42 |
| B VGG16 frozen | 19.5 min | 46 |
| C VGG16 fine-tune | 19.9 min | 45 |

These are estimates from 2 timed epochs on a random timing sample, not the project split; no accuracy from this notebook is used. Real training times are logged per run in `experiments/log.csv`.

### Data split (Phase 2)

- **Unit of splitting:** lesion groups, never single images. A group is one `lesion_id`; lesions that share a byte-identical image would be merged into one group (in HAM10000 both duplicate pairs already share a lesion).
- **Ratios:** 70 / 15 / 15 (train / val / test) of the groups, stratified by class, seed 42. Image-level shares are close to, not exactly, these ratios.
- **Saved split:** [`data/splits/split_v1.csv`](data/splits/split_v1.csv) (`image_id, lesion_id, group_id, dx, label, split`). Every member trains on this file; it is never rebuilt without a new version name.
- **Leakage checks:** every image once; no lesion or group in two splits; identical images in one split; every class in every split. They run every time the split is loaded.
- **Imbalance:** balanced class weights computed from the training split only.
- **Augmentation (training split only):** random flip, rotation (±90°), zoom (±10 %), brightness (±10 %), contrast (±10 %).
- **Input:** direct resize 600 × 450 → 224 × 224; scaling per model family (`/255` for the custom CNN, Keras `preprocess_input` for VGG16 / ResNet-50). The same functions are used at inference time.

Result of `split_v1.csv` (built 26 Nov 2026, all leakage checks passed):

| Class | Train | Val | Test |
|---|---|---|---|
| akiec | 233 | 43 | 51 |
| bcc | 365 | 72 | 77 |
| bkl | 775 | 167 | 157 |
| df | 76 | 17 | 22 |
| mel | 777 | 168 | 168 |
| nv | 4,730 | 975 | 1,000 |
| vasc | 98 | 22 | 22 |
| **Total** | **7,054 (70.43 %)** | **1,464 (14.62 %)** | **1,497 (14.95 %)** |

Each class's share differs by at most 0.92 percentage points between splits. Both byte-identical image pairs belong to the same lesion, so the lesion-level split already keeps them together. Class weights (train only): akiec 4.33, bcc 2.76, bkl 1.30, df 13.26, mel 1.30, nv 0.21, vasc 10.28. Full EDA and the findings → decisions table: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

Build or check the split:

```bash
python -m src.data
```

The saved split is also checked automatically on every push and pull request by [`tests/test_split.py`](tests/test_split.py) (pytest, run by GitHub Actions in [`.github/workflows/tests.yml`](.github/workflows/tests.yml)): 10,015 unique images, no lesion or group in two splits, all seven classes in every split, and labels in alphabetical class order. Run them locally with `pytest tests -v`.

## Baselines (Phase 3)

| Baseline | Definition |
|---|---|
| B1 majority class | Always predicts the largest training class (nv); probabilities = training class frequencies |
| B2 logistic regression | Multinomial logistic regression on 32 × 32 RGB pixels (3,072 features), StandardScaler fitted on train, balanced class weights, C = 1.0 |

Both are fitted on the training split and compared on the **validation** split; the test split is evaluated only once, with the final model (Phase 6). Every run is appended to `experiments/log.csv`; full reports are in `experiments/baselines/`.

```bash
python -m src.baselines --author "Your Name"
```

Validation results (run by Shaimaa Kotit, 4 Dec 2026, seed 42, 1,464 validation images):

| Baseline | Accuracy | Macro-F1 | Mel recall | Macro AUC (OvR) | Params |
|---|---|---|---|---|---|
| B1 majority class | 0.6660 | 0.1142 | 0.0000 | 0.5000 | 7 |
| B2 logistic regression | 0.5847 | 0.3271 | 0.2679 | 0.7852 | 21,511 |

B1 reaches 66.6 % accuracy by predicting nv for every image, yet finds no melanoma: this is why accuracy is not our metric. B2 overfits (train macro-F1 0.9039 vs validation 0.3271). Every neural model must beat **macro-F1 0.3271** and **melanoma recall 0.2679** on validation. Full per-class reports: `experiments/baselines/`; notebook: [`01b_baselines.ipynb`](notebooks/01b_baselines.ipynb).

## Neural models (Phase 4)

| Model | Architecture | Trainable params | Config |
|---|---|---|---|
| A custom CNN | 4 × [Conv2D 3×3 same + BatchNorm + ReLU + MaxPool 2] (32 → 64 → 128 → 256), GlobalAveragePooling, Dropout 0.3, Dense 128, Dropout 0.3, Dense 7 softmax | 423,175 (of 424,135) | `configs/model_a.yaml` |
| B ResNet-50 frozen | ResNet-50 (ImageNet), base frozen, GlobalAveragePooling, Dropout 0.3, Dense 7 softmax | 14,343 (of 23,602,055) | `configs/model_b.yaml` |
| C ResNet-50 fine-tuned | Model B's weights, conv5 block unfrozen (BatchNorm frozen), learning rate 1e-5 | 14,967,815 | `configs/model_c.yaml` |

Hand parameter counts (spec 3.4 formulas) are in `src/models.py` (`hand_count_*`) and are checked against `model.summary()` in the notebooks. Every model: categorical cross-entropy, Adam, batch 32, at most 30 epochs, EarlyStopping on val_loss with the best weights restored (patience 8 for A, 5 for B and C), balanced class weights. Augmentation and pixel scaling run inside the network (`src.models.with_input_pipeline`), so they use the GPU; augmentation is active only during `model.fit`, never on validation or test images. Each run is appended to `experiments/log.csv`, with its history, report and learning curves in `experiments/runs/<run_id>/`. Weights are saved to `models/checkpoints/` and not committed.

```bash
python -m src.train --config configs/model_a.yaml --author "Your Name"
python -m src.train --config configs/model_b.yaml --author "Your Name"
python -m src.train --config configs/model_c.yaml --author "Your Name" --init-weights models/checkpoints/<Model B run>.weights.h5
python -m src.gradient_tape --author "Your Name"      # one manual tf.GradientTape training step, repeated 40 times
```

Add `--smoke` to `src.train` for a 1-epoch run on a small subset that only checks the code. Notebooks: [`02_model_a.ipynb`](notebooks/02_model_a.ipynb), [`03a_model_b.ipynb`](notebooks/03a_model_b.ipynb), [`03b_model_c.ipynb`](notebooks/03b_model_c.ipynb) (Model B and Model C run in two Colab sessions; Model B's weights pass through Google Drive), [`04_gradient_tape.ipynb`](notebooks/04_gradient_tape.ipynb) (CPU is enough). Models B and C were trained on Google Colab with `03a` and `03b`.

Validation results (seed 42, 1,464 validation images; restored epoch = the epoch with the lowest validation loss):

| Model | Run | Author | Accuracy | Macro-F1 | Mel recall | Macro AUC (OvR) | Log loss | Restored epoch | Train time |
|---|---|---|---|---|---|---|---|---|---|
| B2 baseline (reference) | `20261204-170508_B2_logreg` | Shaimaa Kotit | 0.5847 | 0.3271 | 0.2679 | 0.7852 | — | — | — |
| A custom CNN + BN | `20261218-160739_A_cnn_bn` | Shaimaa Kotit | 0.6305 | 0.3483 | 0.4048 | 0.8542 | 0.9779 | 18 / 26 | 945 s |
| B ResNet-50 frozen | `20261221-212605_B_resnet50_frozen` | Doha Mahmoud | 0.6872 | 0.4777 | 0.6131 | 0.9093 | 0.8206 | 2 / 7 | 373 s |
| **C ResNet-50 fine-tuned** | `20261221-214801_C_resnet50_finetune` | Doha Mahmoud | **0.7145** | **0.5712** | **0.7440** | **0.9391** | **0.7162** | 3 / 8 | 515 s |

Per-class validation recall:

| Model | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| A custom CNN + BN | 0.372 | 0.014 | 0.186 | 0.471 | 0.405 | 0.799 | 0.909 |
| B ResNet-50 frozen | 0.767 | 0.181 | 0.521 | 0.235 | 0.613 | 0.771 | 0.636 |
| C ResNet-50 fine-tuned | 0.465 | 0.431 | 0.587 | 0.353 | 0.744 | 0.770 | 0.682 |

Each step up in sophistication improves validation macro-F1 (0.348 → 0.478 → 0.571) and melanoma recall (0.405 → 0.613 → 0.744), and all three models beat B2. Every run finished well under the 30-minute limit. Findings to follow up in Phase 5:

- **Model A** barely beats B2 on macro-F1 and almost never predicts bcc (recall 0.014).
- **Model C overfits after epoch 3**: training loss keeps falling while validation loss rises (0.716 → 0.906 at epoch 5), so EarlyStopping restores epoch 3. Validation macro-F1 still reached 0.623 at epoch 7, because loss and macro-F1 do not peak together; the monitored quantity is an ablation candidate.
- Model C reuses Model B's Keras graph (then unfreezes conv5), so its `report.json` shows `keras_name: model_b_resnet50_frozen`; the run ID and `model` field identify it as Model C.

**Manual tf.GradientTape step** (Doha Mahmoud, 20 Dec 2026, `src/gradient_tape.py`, results in `experiments/gradient_tape/`): Model A (no BatchNorm), Adam, learning rate 1e-3, one fixed batch of 28 images, 40 manual steps (forward pass → categorical cross-entropy → `tape.gradient` → `optimizer.apply_gradients`). The loss fell from 1.944 (≈ ln 7 = 1.946, a uniform guess over 7 classes) to 1.528, confirming that the hand-written step learns. Curve: `experiments/gradient_tape/loss_curve.png`.

First Model A run (Shaimaa Kotit, 17 Dec 2026, run `20261217-181244_A_cnn`, no BatchNorm, augmentation in tf.data on the CPU): validation macro-F1 0.1651 and melanoma recall 0.5893; EarlyStopping (patience 5) stopped at epoch 6 and restored epoch 1; 88–169 s per epoch, so 30 epochs would have exceeded the 30-minute limit. It did not beat B2. The current Model A adds BatchNormalization, patience 8 and GPU augmentation; the first run stays in the log as a finding.

## Experiments (Phase 5)

Every study changes **one factor** of Model C at a time (spec 3.5); the Phase 4 Model C run (`20261221-214801_C_resnet50_finetune`: Adam, learning rate 1e-5, batch 32, conv5 unfrozen, Dropout 0.3, balanced class weights, augmentation on, EarlyStopping on val_loss) is the reference value of every study. One config per run in `configs/phase5/`, each inheriting `configs/model_c.yaml`.

| Study | Values (reference in bold) | Configs | Run by |
|---|---|---|---|
| Learning rate | 1e-4, **1e-5**, 1e-6 | `c_lr1e-4`, `c_lr1e-6` | Rohima Ahmed Ibrahim |
| Batch size | 16, **32**, 64 | `c_bs16`, `c_bs64` | Rohima Ahmed Ibrahim |
| Optimizer | SGD, SGD + momentum 0.9, **Adam** (all at 1e-5) | `c_sgd`, `c_sgd_momentum` | Rohima Ahmed Ibrahim |
| Architecture: unfrozen blocks | **conv5**, conv4 + conv5 (22,055,943 trainable) | `c_unfreeze2` | Rohima Ahmed Ibrahim |
| Ablation: class weights | **balanced**, none | `c_no_class_weights` | Rohima Ahmed Ibrahim |
| Ablation: augmentation | **on**, off | `c_no_augmentation` | Rohima Ahmed Ibrahim |
| Ablation: Dropout in the head | **0.3**, 0.0 | `c_no_dropout` | Rohima Ahmed Ibrahim |
| Ablation: EarlyStopping monitor | **val_loss**, val macro-F1 | `c_monitor_macro_f1` | Rohima Ahmed Ibrahim |
| Ablation: frozen vs fine-tuned base | Model B vs **Model C** | already in the log (Phase 4) | Doha Mahmoud (Phase 4) |
| Final configuration, 3 seeds | 7, 42, 123 | `c_best.yaml` (written by `src.summarize`) | Rohima Ahmed Ibrahim |

The winner is the seed-42 configuration with the highest **validation** macro-F1; it is then trained with seeds 7 and 123 (Model B retrained with the same seed first) and reported as mean ± std. The test split is not used.

```bash
python -m src.train --config configs/phase5/c_lr1e-4.yaml --author "Your Name" --init-weights models/checkpoints/<Model B run>.core.weights.h5
python -m src.train --config configs/phase5/c_best.yaml --author "Your Name" --init-weights <...>.core.weights.h5 --seed 7
python -m src.summarize --write-best configs/phase5/c_best.yaml   # tables + figures in experiments/phase5/, the winner as a config
```

All Phase 5 runs are trained by Rohima Ahmed Ibrahim on Google Colab (free T4 GPU) in four notebooks, one Colab session each: [`part 1`](notebooks/05_colab_part1_lr_batch.ipynb) trains Model B once and saves its network weights to Google Drive, then the learning-rate and batch-size runs; [`part 2`](notebooks/05_colab_part2_optimizer_arch.ipynb) the optimizers and the architecture study; [`part 3`](notebooks/05_colab_part3_ablations.ipynb) the ablations; [`part 4`](notebooks/05_colab_part4_seeds_summary.ipynb) picks the winner on validation with `src.summarize`, trains it with seeds 7 and 123, and builds the tables and figures in `experiments/phase5/`. Every one-factor run starts from the same Model B weights, so runs differ only in the factor they change. Each finished run is copied to Drive at once, so a Colab disconnect loses at most the run in progress. Every run now also saves `<run_id>.core.weights.h5` (the network without its input pipeline), which Model C loads with or without augmentation.

### Phase 5 results (validation split, 1,464 images)

Produced by [`part 4`](notebooks/05_colab_part4_seeds_summary.ipynb) with `src.summarize`; full tables in [`experiments/phase5/summary.md`](experiments/phase5/summary.md), the overview in [`studies.png`](experiments/phase5/studies.png) and learning curves per study in `experiments/phase5/curves_*.png`. All runs seed 42 except the seed repeats; the reference is the Phase 4 Model C run.

| Study | Value | Run | Val macro-F1 | Val mel recall | Val loss | Train macro-F1 | Time |
|---|---|---|---|---|---|---|---|
| Reference | lr 1e-5, batch 32, Adam, conv5, Dropout 0.3, weights on, aug on, stop on val_loss | `20261221-214801_C_resnet50_finetune` | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 s |
| Learning rate | 1e-4 | `20261222-093244_C_lr1e-4` | 0.6234 | 0.7143 | 0.6106 | 0.7489 | 872 s |
| Learning rate | 1e-6 | `20261222-094103_C_lr1e-6` | 0.5351 | 0.6607 | 0.8289 | 0.5645 | 389 s |
| Batch size | 16 | `20261222-100218_C_bs16` | 0.6271 | 0.6250 | 0.6881 | 0.8181 | 1,171 s |
| Batch size | **64 (winner)** | `20261222-102038_C_bs64` | **0.6394** | 0.7202 | 0.6437 | 0.7851 | 992 s |
| Optimizer | SGD | `20261222-103558_C_sgd` | 0.5075 | 0.6548 | 0.8194 | 0.5561 | 386 s |
| Optimizer | SGD + momentum 0.9 | `20261222-104405_C_sgd_momentum` | 0.5398 | 0.6845 | 0.8206 | 0.5688 | 404 s |
| Unfrozen blocks | conv4 + conv5 | `20261222-110011_C_unfreeze2` | 0.6030 | **0.8036** | 0.7144 | 0.7378 | 880 s |
| Ablation | no class weights | `20261222-111727_C_no_class_weights` | 0.6237 | 0.5179 | 0.5478 | 0.7219 | 589 s |
| Ablation | no augmentation | `20261222-112558_C_no_augmentation` | 0.6335 | 0.5476 | 0.6113 | 0.8629 | 429 s |
| Ablation | Dropout 0.0 | `20261222-113823_C_no_dropout` | 0.6124 | 0.7143 | 0.7244 | 0.7442 | 657 s |
| Ablation | stop on val macro-F1 | `20261222-120935_C_monitor_macro_f1` | 0.6294 | 0.7917 | 0.7240 | 0.7298 | 737 s |

**Final configuration over 3 seeds** (`configs/phase5/c_best.yaml`: the reference with batch size 64; for seeds 7 and 123 Model B was retrained with the same seed first):

| Seed | Run | Val macro-F1 | Val mel recall | Val loss |
|---|---|---|---|---|
| 7 | `20261222-124415_C_best_seed7` | 0.5722 | 0.7202 | 0.7250 |
| 42 | `20261222-102038_C_bs64` | 0.6394 | 0.7202 | 0.6437 |
| 123 | `20261222-140934_C_best_seed123` | 0.6196 | 0.7321 | 0.6910 |
| **Mean ± std** | | **0.6104 ± 0.0345** | **0.7242 ± 0.0069** | **0.6866 ± 0.0408** |

What the runs show:

- **Seed noise is large.** The same configuration ranges from 0.572 to 0.639 macro-F1 across seeds (std 0.035), so most one-factor gains over the reference (0.03–0.07) are of the same size as the noise. Selection followed the rule fixed in advance (highest seed-42 validation macro-F1); the 3-seed mean, 0.610, is the honest estimate of the final configuration.
- **Clear effects, larger than the noise:** learning rate 1e-6, SGD and SGD with momentum (all at 1e-5) **underfit**: training macro-F1 stays at 0.56–0.57 and validation macro-F1 falls to 0.51–0.54. Adam at 1e-5 or 1e-4 is needed for these small fine-tuning steps.
- **Class weights and augmentation protect melanoma recall.** Removing either raises macro-F1 slightly but cuts melanoma recall from 0.72–0.74 to 0.52–0.55; without augmentation training macro-F1 jumps to 0.863 (more overfitting). Both stay in the final model because a missed melanoma is the costliest error.
- **Unfreezing conv4 as well** gives the highest melanoma recall (0.804) at 22,055,943 trainable parameters; stopping on validation macro-F1 instead of loss gives 0.792. Both are candidates if melanoma recall is weighted more.
- **Reproducibility:** the Model B run retrained at the start of Phase 5 (`20261222-091333_B_resnet50_frozen`) reproduced the Phase 4 Model B result exactly (val macro-F1 0.4777, mel recall 0.6131, loss 0.8206). The log has two Model B seed-123 runs: the Colab session stopped (GPU limit) after the first, and part 4 was run again.
- Every run finished in under 20 minutes (the limit is 30).

## Final model and test set (Phase 6)

The final model is the Phase 5 winner, [`configs/final.yaml`](configs/final.yaml) (Model C with batch size 64), trained once more with seed 42 from Model B's weights so that its weights can be kept. It is then evaluated on the **test split, once**, together with both baselines; nothing is tuned after that. Everything runs in [`06_final_model_and_test.ipynb`](notebooks/06_final_model_and_test.ipynb) (Colab, T4 GPU, about 30 minutes); the weights are saved to Google Drive, not to git.

```bash
python -m src.train --config configs/final.yaml --author "Your Name" --init-weights <Model B seed-42>.core.weights.h5
python -m src.final_test --weights models/checkpoints/<C_final run>.weights.h5 --author "Your Name" --run-id <C_final run>
python -m src.error_analysis
```

- [`src/final_test.py`](src/final_test.py) reads the test split for the first time, scores the final model and B1 and B2 (refitted on the training split as in Phase 3), and writes `experiments/final/`: `test_report.json` (full metric set per model), `test_metrics.md`, `test_predictions.csv`, `confusion_matrix.png` and `roc_curves.png` (one-vs-rest, AUC per class). It refuses to run when `experiments/final/test_report.json` already exists, so the test set is used once.
- [`src/error_analysis.py`](src/error_analysis.py) works from the saved predictions (the test set is not predicted again): errors by confusion pair and by clinical cost (missed malignancy, false alarm, mix-ups within malignant or benign classes), the most common confusion, and 24 misclassified test images in `failure_cases.csv` and `failure_cases.png` (up to 8 missed malignancies first, then the most frequent confusions, most confident mistakes first). The `category` and `reason` of each case are filled in by looking at the image.

### Test results (Phase 6, test split used once, 1,497 images)

Final model: run `20261222-192930_C_final` (Radwa Sabry Saber, 22 Dec 2026), restored epoch 13 of 18, 17.3 min; validation macro-F1 0.6414, melanoma recall 0.7143. Weights `final_model.weights.h5`, 204.7 MB, kept on Google Drive. Full report: [`experiments/final/test_metrics.md`](experiments/final/test_metrics.md).

| Model | Accuracy | Macro-F1 | Mel recall | Macro AUC (OvR) | Log loss |
|---|---|---|---|---|---|
| **Model C, final (Phase 5 best, batch 64)** | **0.7589** | **0.6107** | **0.7440** | **0.9507** | **0.6890** |
| B1 majority class | 0.6680 | 0.1144 | 0.0000 | 0.5000 | 1.1441 |
| B2 logistic regression | 0.5919 | 0.3634 | 0.3214 | 0.7809 | 1.7502 |

| Class | Precision | Recall | F1 | AUC (OvR) | Support |
|---|---|---|---|---|---|
| akiec | 0.500 | 0.431 | 0.463 | 0.964 | 51 |
| bcc | 0.600 | 0.429 | 0.500 | 0.969 | 77 |
| bkl | 0.489 | 0.688 | 0.571 | 0.911 | 157 |
| df | 0.452 | 0.636 | 0.528 | 0.972 | 22 |
| mel | 0.470 | 0.744 | 0.576 | 0.914 | 168 |
| nv | 0.948 | 0.820 | 0.879 | 0.937 | 1,000 |
| vasc | 0.933 | 0.636 | 0.757 | 0.988 | 22 |

The test macro-F1 (0.6107) matches the 3-seed validation estimate (0.6104 ± 0.0345), so selection on validation did not overfit it. Figures: [`confusion_matrix.png`](experiments/final/confusion_matrix.png), [`roc_curves.png`](experiments/final/roc_curves.png).

**Error analysis** ([`error_summary.md`](experiments/final/error_summary.md), [`failure_cases.png`](experiments/final/failure_cases.png), [`failure_cases.csv`](experiments/final/failure_cases.csv)): 361 of 1,497 test images are wrong (24.1%): 155 false alarms (benign called malignant), 90 benign mix-ups, 86 missed malignancies, 30 malignant mix-ups. The most common confusion is **moles predicted as melanoma: 92 images, 25.5% of all errors**; when the model says melanoma it is right 47% of the time (precision 0.470). The 24 inspected cases fall into: visually similar classes (8), atypical benign lesions with melanoma-like features (4), three photos of one melanoma all called a mole (3), image artefacts such as ruler marks or a dark dermatoscope border (3), hair over the lesion (2), and one each of colour cast, low contrast, a lesion filling the frame and a blurred photo. Mistakes are often confident (median confidence 0.65; 106 above 0.80), so the probabilities are over-confident.

**Proposed improvement:** calibrate the probabilities (temperature scaling, fitted on the validation split) and then choose the melanoma decision threshold on validation instead of taking the highest probability. Calibration targets the over-confident mistakes, and the threshold sets the trade-off between false alarms (the 92 moles called melanoma) and missed melanomas explicitly, on validation only. Phase 5 also points to unfreezing conv4 + conv5, which gave the highest validation melanoma recall (0.804). Hair removal (inpainting) before training would target the hair-occlusion cases.

## Demo (Phase 7)

[`src/predict.py`](src/predict.py) rebuilds the final model from `configs/final.yaml`, loads its saved weights and predicts any photo (JPEG, PNG, ...): the image is resized with the same function as the training images (`src.data.resize_image`) and the network does its own scaling, so inference cannot drift from training. [`app/app.py`](app/app.py) is a Gradio page around it: upload a photo, see the probability of each of the 7 classes. [`07_demo.ipynb`](notebooks/07_demo.ipynb) loads the weights saved by notebook 06 from Google Drive (no training), measures the inference time per image and the model size, shows one correct test photo and one failure case, and opens the app with a public link.

```bash
python -m src.predict --weights final_model.weights.h5 photo.jpg
HAM_WEIGHTS=final_model.weights.h5 python app/app.py
```

**Demo results** (executed `notebooks/07_demo.ipynb`, 22 Dec 2026):

| Measure | Value |
|---|---|
| Inference time per image | 270 ms mean, 250 ms median (30 test images, batch 1, Colab) |
| Model size on disk | 204.7 MB (`final_model.weights.h5`) |
| Correct example | true mel → predicted mel (100.0 %) |
| Failure example | true mel → predicted nv (99.7 %), one of the missed melanomas in `experiments/final/failure_cases.csv` |

The app shows the disclaimer: *Course project (AIE231). Not a diagnostic tool: it must never be used to diagnose or reassure a real patient.*

## Data ethics and limitations

HAM10000 is a public, de-identified research dataset; no private or scraped personal data is used. The images were collected at two sites (Vienna, Austria and Queensland, Australia), so the model may not generalise to other populations, skin types or imaging devices. Results describe performance on this dataset only. The model must not be used to diagnose or reassure any real patient.

---

## Repository structure

```
ham10000-skin-lesion-classification/
├── README.md            problem, results, setup and run instructions
├── requirements.txt     pinned package versions (Colab, Python 3.13)
├── configs/             one file per experiment configuration
├── data/                download script, README, splits/split_v1.csv (no raw data in git)
├── notebooks/           00 dataset check, 00b timing, 01 EDA, 01b baselines, 02 Model A, 03a Model B, 03b Model C, 04 GradientTape, 05 Phase 5 parts 1–4 (Colab), 06 final model and test set, 07 demo (they import from src/)
├── src/                 reusable code: config, data, models, baselines, train, gradient_tape, evaluate, summarize, final_test, error_analysis, predict
├── experiments/         experiment log (CSV), baseline reports, runs/<run_id>/ (history, report, curves)
├── tests/               pytest checks: the frozen split (no leakage, all classes, label order) and the analysis code
├── .github/workflows/   GitHub Actions: runs the tests on every push and pull request
├── models/              final saved model and preprocessing objects
├── app/                 demo application
└── report/              report PDF and slides
```

## Setup (Google Colab)

```bash
git clone https://github.com/rohimaahmed101-sys/ham10000-skin-lesion-classification.git
cd ham10000-skin-lesion-classification
pip install -r requirements.txt
```

Add your Kaggle token to **Colab Secrets** as `KAGGLE_API_TOKEN`, then:

```bash
python data/download.py
```

Training, evaluation and demo:

```bash
python -m src.train --config configs/final.yaml --author "<name>" --init-weights <model_b_run>.core.weights.h5   # train the final model
python -m src.final_test --weights final_model.weights.h5 --author "<name>"   # test set: already used once, refuses to run again
python -m src.error_analysis                                                  # error analysis of the test predictions
python -m src.predict --weights final_model.weights.h5 photo.jpg              # one prediction
HAM_WEIGHTS=final_model.weights.h5 python app/app.py                          # Gradio demo
```

On Colab, run notebooks 05 → 06 → 07 in order (links open them directly from GitHub).

## How we work

- Nobody pushes directly to `main` after the initial skeleton.
- Each change: create a branch (`feature/<short-name>`) → commit → open a pull request → **a different team member reviews and merges**.
- Every member commits from their own GitHub account.
- Never commit raw data, the Kaggle token, or `kaggle.json`.

