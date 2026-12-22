# Phase 5 summary (validation split only)

Model C runs found: 14 (12 with seed 42).

## Learning rate (sweep)

| value | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| 1e-04 | 20261222-093244_C_lr1e-4 | Rohima Ahmed Ibrahim | 0.6234 | 0.7143 | 0.6106 | 0.7489 | 872 |
| 1e-05 (reference) | 20261221-214801_C_resnet50_finetune | Doha Mahmoud | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 |
| 1e-06 | 20261222-094103_C_lr1e-6 | Rohima Ahmed Ibrahim | 0.5351 | 0.6607 | 0.8289 | 0.5645 | 389 |

## Batch size (sweep)

| value | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| 64 | 20261222-102038_C_bs64 | Rohima Ahmed Ibrahim | 0.6394 | 0.7202 | 0.6437 | 0.7851 | 992 |
| 16 | 20261222-100218_C_bs16 | Rohima Ahmed Ibrahim | 0.6271 | 0.6250 | 0.6881 | 0.8181 | 1171 |
| 32 (reference) | 20261221-214801_C_resnet50_finetune | Doha Mahmoud | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 |

## Optimizer (sweep)

| value | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| Adam (reference) | 20261221-214801_C_resnet50_finetune | Doha Mahmoud | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 |
| SGD + momentum | 20261222-104405_C_sgd_momentum | Rohima Ahmed Ibrahim | 0.5398 | 0.6845 | 0.8206 | 0.5688 | 404 |
| SGD | 20261222-103558_C_sgd | Rohima Ahmed Ibrahim | 0.5075 | 0.6548 | 0.8194 | 0.5561 | 386 |

## Unfrozen blocks (architecture) (sweep)

| value | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| conv4 + conv5 | 20261222-110011_C_unfreeze2 | Rohima Ahmed Ibrahim | 0.6030 | 0.8036 | 0.7144 | 0.7378 | 880 |
| conv5 (reference) | 20261221-214801_C_resnet50_finetune | Doha Mahmoud | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 |

## Class weights (ablation)

| value | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| none | 20261222-111727_C_no_class_weights | Rohima Ahmed Ibrahim | 0.6237 | 0.5179 | 0.5478 | 0.7219 | 589 |
| balanced (reference) | 20261221-214801_C_resnet50_finetune | Doha Mahmoud | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 |

## Augmentation (ablation)

| value | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| off | 20261222-112558_C_no_augmentation | Rohima Ahmed Ibrahim | 0.6335 | 0.5476 | 0.6113 | 0.8629 | 429 |
| on (reference) | 20261221-214801_C_resnet50_finetune | Doha Mahmoud | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 |

## Dropout in the head (ablation)

| value | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| 0.0 | 20261222-113823_C_no_dropout | Rohima Ahmed Ibrahim | 0.6124 | 0.7143 | 0.7244 | 0.7442 | 657 |
| 0.3 (reference) | 20261221-214801_C_resnet50_finetune | Doha Mahmoud | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 |

## EarlyStopping monitor (ablation)

| value | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| val macro-F1 | 20261222-120935_C_monitor_macro_f1 | Rohima Ahmed Ibrahim | 0.6294 | 0.7917 | 0.7240 | 0.7298 | 737 |
| val loss (reference) | 20261221-214801_C_resnet50_finetune | Doha Mahmoud | 0.5712 | 0.7440 | 0.7162 | 0.6753 | 514 |

## Winner (highest validation macro-F1, seed 42)

Run `20261222-102038_C_bs64` (batch_size): val macro-F1 0.6394, mel recall 0.7202. Differs from the reference in: batch_size.

## Winner repeated over seeds

| seed | run_id | author | val_macro_f1 | val_mel_recall | val_loss | train_macro_f1 | train_time_sec |
|---|---|---|---|---|---|---|---|
| 7 | 20261222-124415_C_best_seed7 | Rohima Ahmed Ibrahim | 0.5722 | 0.7202 | 0.7250 | 0.6321 | 445 |
| 42 | 20261222-102038_C_bs64 | Rohima Ahmed Ibrahim | 0.6394 | 0.7202 | 0.6437 | 0.7851 | 992 |
| 123 | 20261222-140934_C_best_seed123 | Rohima Ahmed Ibrahim | 0.6196 | 0.7321 | 0.6910 | 0.7128 | 553 |

- val_macro_f1: 0.6104 ± 0.0345 (n = 3, sample std)
- val_mel_recall: 0.7242 ± 0.0069 (n = 3, sample std)
- val_loss: 0.6866 ± 0.0408 (n = 3, sample std)
