# Digit Recognizer — MNIST Handwritten Digits (98% Accuracy)

Repo 06 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and validation. The notebook has **code cells only — no
markdown cells** (per the project rule for this repo); all explanation is in
`REPORT.md` and below.

- **Source notebook:** https://www.kaggle.com/code/ahmedgadoo/digit-recognizer-98-accuracy
- **Source author:** Ahmed Gado (ahmedgadoo) — published 2022-11-23 — License: Apache 2.0
- **Dataset:** Digit Recognizer competition (MNIST) — train 42,000 rows × 784 pixels, test 28,000 rows, labels 0–9
- **Notebook:** `digit-recognizer-98.ipynb` (46 cells, all code, 0 markdown, executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, validation set n=10,500, seed 42)

The source's exact model — PCA to 100 components + 2nd-degree polynomial
SVC on the full 31,500-row training split — **was fully reproduced locally,
no subsample**. Its verified accuracy is **0.9774**, against the source's
own logged 97.7% (public leaderboard 0.97671). The 0.0004 gap is split
noise: the source's split was unseeded, so its validation set was a
different random 10,500 images.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Fit+predict |
|---|---|---|---|---|---|
| SVC poly degree=2 (source model) | **0.9774** | 0.9773 | 0.9772 | 0.9772 | 37.7 s |
| Logistic Regression | 0.9130 | 0.9119 | 0.9116 | 0.9116 | 319.5 s |
| SVC RBF (10k subsample) | 0.9669 | 0.9666 | 0.9666 | 0.9666 | 14.5 s |

3-fold CV (5,000-row subsample): poly SVC 0.9494 ± 0.0076, RBF SVC 0.9486 ±
0.0085, Logistic Regression 0.8184 ± 0.0130. Hardest digit for the poly SVC
is 9 (recall 0.9599); easiest is 1 (recall 0.9940). The submission file
(`outputs/submission.csv`, 28,000 rows) was written but **not** uploaded to
Kaggle, so no leaderboard score was obtained for this reproduction.

![One sample image per digit](outputs/figures/eda08_sample_digits.png)

![Mean image per digit](outputs/figures/eda10_mean_image_per_digit.png)

![Images per digit](outputs/figures/eda05_label_balance.png)

![Confusion matrices, all 3 models](outputs/figures/confusion_matrices.png)

![Test images with predicted digits](outputs/figures/test_predictions.png)

## What's inside

- `digit-recognizer-98.ipynb` — clean notebook: 30 EDA code cells (EDA 1–EDA 30),
  PCA-100 preprocessing, 3 models, validation (CV, confusion matrices,
  classification reports, learning curve) and test predictions
- `data/` — `train.csv` (42,000 rows), `test.csv` (28,000 rows),
  `sample_submission.csv` (downloaded with the Kaggle CLI)
- `outputs/figures/` — 22 PNG charts
- `outputs/tables/` — 13 CSV tables (model comparison, CV, classification report, EDA summaries, …)
- `outputs/submission.csv` — test predictions from the polynomial SVC (28,000 rows)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 06-digit-recognizer-98
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  digit-recognizer-98.ipynb \
  --output digit-recognizer-98.ipynb \
  --ExecutePreprocessor.timeout=3600
```

Runs in about 30 minutes (mostly Logistic Regression and its learning
curve; the polynomial SVC itself takes under a minute) and regenerates
`outputs/figures/`, `outputs/tables/` and `outputs/submission.csv`.

## License / attribution

Source notebook by Ahmed Gado, Apache 2.0:
https://www.kaggle.com/code/ahmedgadoo/digit-recognizer-98-accuracy

Dataset: Digit Recognizer competition (MNIST) on Kaggle. This reproduction
is released under the same Apache 2.0 terms. Please credit the original
author when reusing it.
