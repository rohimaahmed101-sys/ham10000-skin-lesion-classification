# Test-set results (used once)

22 Dec 2026, by Radwa Sabry Saber. Final model: `configs/final.yaml`, weights `final_model.weights.h5` (run `20261222-192930_C_final`). Test split: 1497 images.

| Model | Accuracy | Macro-F1 | Mel recall | Macro AUC (OvR) | Log loss |
|---|---|---|---|---|---|
| Model C, final (Phase 5 best, batch 64) | 0.7589 | 0.6107 | 0.7440 | 0.9507 | 0.6890 |
| B1 majority class | 0.6680 | 0.1144 | 0.0000 | 0.5000 | 1.1441 |
| B2 logistic regression | 0.5919 | 0.3634 | 0.3214 | 0.7809 | 1.7502 |

## Final model per class (test)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| akiec | 0.500 | 0.431 | 0.463 | 51 |
| bcc | 0.600 | 0.429 | 0.500 | 77 |
| bkl | 0.489 | 0.688 | 0.571 | 157 |
| df | 0.452 | 0.636 | 0.528 | 22 |
| mel | 0.470 | 0.744 | 0.576 | 168 |
| nv | 0.948 | 0.820 | 0.879 | 1000 |
| vasc | 0.933 | 0.636 | 0.757 | 22 |

Final model on validation (sanity check against its training log): macro-F1 0.6414, mel recall 0.7143.
