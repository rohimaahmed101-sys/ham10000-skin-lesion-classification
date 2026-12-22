# Error analysis of the final model (test split)

361 of 1497 test images are misclassified (24.1%).

## Errors by clinical cost

| Cost | Errors |
|---|---|
| false alarm | 155 |
| benign mixed up | 90 |
| missed malignancy | 86 |
| malignant mixed up | 30 |

## Most frequent confusions

| True | Predicted | Count | Share of errors | Cost |
|---|---|---|---|---|
| nv | mel | 92 | 25.5% | false alarm |
| nv | bkl | 65 | 18.0% | benign mixed up |
| bkl | mel | 26 | 7.2% | false alarm |
| mel | nv | 22 | 6.1% | missed malignancy |
| akiec | bkl | 17 | 4.7% | missed malignancy |
| mel | bkl | 16 | 4.4% | missed malignancy |
| nv | bcc | 15 | 4.2% | false alarm |
| bcc | mel | 13 | 3.6% | malignant mixed up |

**Most common confusion:** true `nv` predicted as `mel`, 92 images (25.5% of all errors).

## Confidence of the mistakes

Median confidence of a wrong prediction: 0.65; 106 mistakes were made with confidence 0.80 or more.

The 24 images to inspect are listed in failure_cases.csv and shown in failure_cases.png. Their `category` and `reason` columns are filled in by looking at each image.
