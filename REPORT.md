# Digit Recognizer — MNIST Handwritten Digits (98% Accuracy)

## Complete Report — Repo 06 of the GitHub 200-Notebooks Project

**Notebook:** `digit-recognizer-98.ipynb` (46 cells, all code, **0 markdown cells**,
executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**Notebook format (user rule, 29 November 2026):** this notebook contains
**no markdown cells at all** — code cells only, with short comments only.
All explanation lives in this report and in `README.md`, not in the notebook.
The 30 EDA cells are code cells (EDA 1–EDA 30) with real printed/chart output.

**What changed in this rebuild:** the source notebook was rebuilt from scratch
with variables renamed consistently and a new 30-cell EDA. The training
pipeline follows the source exactly (PCA to 100 components, then a 2nd-degree
polynomial SVC on the 75/25 split). Two things differ from the source, both
recorded in Section 4: the split uses seed 42 **and** stratification (the
source used an unseeded, unstratified split), and two extra comparison models
(Logistic Regression, RBF SVC on a 10k subsample) plus 3-fold CV and a
learning curve were added — none of them change the source model's numbers.

**Reproduction status — read this first:** the source's exact model
(PCA-100 + 2nd-degree polynomial SVC, trained on the full 31,500-row split)
**was fully reproduced locally, on the full split, with no subsample.**
Its verified validation accuracy is **0.9774** (n=10,500), against the
source's own logged 97.7% on its validation split. No faster equivalent
was needed and no subsample caveat applies to the headline number.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/ahmedgadoo/digit-recognizer-98-accuracy |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/06-digit-recognizer/digit-recognizer-98-accuracy.ipynb` (12,805 bytes, as downloaded) |
| Author | Ahmed Gado (Kaggle username ahmedgadoo) |
| Published | 2022-11-23 |
| License | Apache 2.0 (shown on the Kaggle page) |
| Dataset used by the source | Digit Recognizer competition (MNIST) |
| Model in the source | 2nd-degree polynomial SVC, after PCA to 100 components |

**Attribution:** This repo is a reproduction and extension of the Kaggle
notebook above. The original work is by Ahmed Gado, licensed under
Apache 2.0. The new notebook, the 30-cell EDA, the validation tables and
this report are new work built on it. The source notebook is kept unchanged
in `_source-archive/06-digit-recognizer/` for audit only; it is not part of
this repo folder.

**Important note on the source file:** The downloaded source `.ipynb`
contains **33 cells and 0 stored outputs** (all execution counts are empty).
That means **no accuracy or other result can be read from the file itself**.
The source claim therefore comes from the Kaggle page, not the file: the
notebook title says "98% Accuracy", its public leaderboard score is
**0.97671** (best 0.97675), and its Kaggle run log records
"accuracy 0.98 10500" and "Accuracy score = 97.7 %". Section 5 compares
those page/log claims with the numbers measured here.

What the source code does (by cell number in the downloaded file):

- **Cells 0–1:** title image, "Import Libraries" heading.
- **Cells 2–3:** imports (numpy, pandas, matplotlib, seaborn, scikit-learn:
  LogisticRegression, SVC, MLPClassifier, KNeighborsClassifier,
  RandomForestClassifier, DecisionTreeClassifier, PCA, SelectKBest/chi2,
  Binarizer).
- **Cells 5–11:** loads `train.csv` / `test.csv` / `sample_submission.csv`,
  checks for nulls (none), prints the label distribution.
- **Cells 12–18:** visualises random digits (10×6 grid), samples pixel
  values, plots a KDE of pixel values, and shows the effect of binarizing
  images at thresholds 50–250.
- **Cells 21–24:** splits pixels/label, fits PCA (100 components) on the
  training pixels, transforms train and test, then a 75/25 train/validation
  split (`test_size=.25, shuffle=True`, no seed, no stratification).
- **Cell 26:** fits `SVC(kernel='poly', degree=2)`, prints the confusion
  matrix, classification report and accuracy on the validation split.
- **Cells 28–31:** predicts the 28,000 test rows, shows random test images
  with predicted digits, writes `submission.csv`.

Note: the source imports six other classifiers (Logistic Regression, MLP,
k-NN, Random Forest, Decision Tree, SelectKBest/chi2) but never uses them —
only the polynomial SVC is actually trained.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Digit Recognizer competition (MNIST handwritten digits, 28×28 greyscale) |
| Source used for this reproduction | Kaggle competition data, downloaded with the Kaggle CLI: `kaggle competitions download -c digit-recognizer` (15.3 MB zip, downloaded 29 Nov 2026 — competition acceptance was already in place, no fallback was needed) |
| Local copies in this repo | `data/train.csv` (42,000 rows), `data/test.csv` (28,000 rows), `data/sample_submission.csv` (28,000 rows) |
| Train | **42,000 rows × 785 columns** — `label` (0–9) + 784 pixel columns (`pixel0`…`pixel783`), values 0–255 |
| Test | **28,000 rows × 784 columns** — pixels only, no labels |
| Target | `label`: the handwritten digit 0–9 |
| Target distribution | 0: **4,132 (9.84%)**; 1: **4,684 (11.15%)**; 2: **4,177 (9.95%)**; 3: **4,351 (10.36%)**; 4: **4,072 (9.70%)**; 5: **3,795 (9.04%)**; 6: **4,137 (9.85%)**; 7: **4,401 (10.48%)**; 8: **4,063 (9.67%)**; 9: **4,188 (9.97%)** — almost balanced |
| Missing values | **0** literal NaNs in train and in test |
| Duplicated rows | **0** in train, **0** in test pixels |
| Train / validation split | 75/25, stratified, seed 42 → train **31,500**, validation **10,500** (see Section 4 for the difference from the source split) |

### Pixel statistics (full table: `outputs/tables/dataset_summary.csv`)

32,928,000 pixel values in train: mean **33.41**, std **78.68**, min 0,
max 255. The distribution is extremely sparse: **80.85% of all pixels are
exactly 0** (black background), **10.23% are above 200** (dark ink), and
only 6.0% fall between 51 and 200. Median and 75th percentile are both 0.

### Train vs test

The two files are statistically almost identical: mean pixel value 33.41
(train) vs 33.35 (test); share of zero pixels 0.8085 vs 0.8087; mean
non-zero pixels per image 150.2 (train) vs 150.0 (test). Nothing suggests a shift between
the labelled train images and the unlabelled test images.

### A small file quirk

The downloaded `sample_submission.csv` names its second column **`Label`**
(capital L), not `label`. The source notebook and this reproduction both
write submissions with lowercase `label` (the format the competition
expects). The EDA cell that reads the sample file uses the capital-L name;
this was a real bug in the first execution of this notebook (a
`KeyError: 'label'`) and was fixed before the final run.

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells** (notebook cells 2–31),
each with real output (printed tables and/or a chart). All EDA cells work
on a copy of the data (`eda_df`), so they cannot change the training data
or the results. There are no markdown cells anywhere in the notebook.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, dtypes, memory | 42,000 × 785; label int64, pixels int64; ~264 MB |
| 2 | First 10 rows | First 10 labels + first image pixels | First labels 1, 0, 1, 4, 0, 0, 7, 3, 5, 3; first image pixel sum 16,649 |
| 3 | Last 10 rows | Last 10 labels + last image pixels | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` over all 32.9M pixels + label | Mean pixel 33.41, std 78.68; median 0; max 255 |
| 5 | Target balance | Counts, % and bar chart | Almost balanced: 3,795 (digit 5) to 4,684 (digit 1) |
| 6 | Missing values and duplicates | Literal NaNs, duplicated rows | 0 NaNs; 0 duplicated rows in train and test |
| 7 | Pixel value range | Min/max, distinct values, zero share | 0–255, all 256 values present; 80.85% of pixels are 0 |
| 8 | One sample image per digit | 2×5 grid, first occurrence of each digit | All 10 digits clearly readable |
| 9 | 25 random digit images | 5×5 grid with true labels | Random sample looks like the full set; no odd images |
| 10 | Mean image per digit | 2×5 grid of per-digit mean images | Each digit's average shape is distinct and recognisable |
| 11 | Mean pixel intensity per digit | Table + bar chart | Digit 0 brightest (44.17), digit 1 darkest (19.37) |
| 12 | Pixel value histogram | Histogram of all pixel values | Huge spike at 0, second mode near 255 — images are nearly binary |
| 13 | Fraction of zero pixels per image | Distribution + histogram | Mean 0.808, std 0.053; range 0.552–0.957 per image |
| 14 | Non-zero pixel count by digit | Summary + boxplot | Digit 1 thinnest (mean 85.7 ink pixels), digit 0 thickest (191.7) |
| 15 | Pixel activity map | 28×28 heatmap of P(pixel > 0) | Centre pixel (15,15) active in 72.5% of images; corner (0,0) never active |
| 16 | Mean image — all digits | Single mean image | A blurry blob centred in the frame |
| 17 | Pixel variability map | 28×28 heatmap of pixel std | Mean pixel std 49.31, max 113.85; edges vary least |
| 18 | Ink coverage per digit | Table + bar chart | 0: 191.7, 1: 85.7, 2: 169.0, 3: 163.5, 4: 141.5, 5: 152.8, 6: 158.2, 7: 131.4, 8: 174.0, 9: 143.3 non-zero pixels |
| 19 | Ink darkness per digit | Mean of non-zero pixels | 169.13 (digit 5) to 180.62 (digit 0) — ink is similarly dark for all digits |
| 20 | Pixel value bins | Counts/shares by bin + bar chart | 0: 80.85%; 1–50: 2.92%; 51–100: 1.99%; 101–150: 1.97%; 151–200: 2.04%; 201–255: 10.23% |
| 21 | Centre of mass per digit | Mean (x, y) centroid + scatter | Every digit's centroid is ≈ (14.0, 14.0) — digits are centred |
| 22 | Ink bounding box per digit | Mean width/height (every 20th image) | Height ≈ 19–20 rows for all digits; width varies: 1 is narrowest (9.37), 2 widest (18.32) |
| 23 | Binarization at threshold 100 | 5 images, original vs binarized | Binarizing at 100 keeps the digit shape intact |
| 24 | Ink share vs threshold | Table + line chart | Ink share: 16.23% at 50, 14.24% at 100, 12.28% at 150, 10.23% at 200 |
| 25 | Exact duplicate images | Duplicate pixel patterns | 0 — no two training images are pixel-identical |
| 26 | Train vs test mean images | Stats + side-by-side mean images | Train and test are statistically the same (see Section 2) |
| 27 | Test sample images | 4×4 grid of random test images | Test images look like train images; no labels exist for them |
| 28 | Test set statistics | Shape, NaNs, range, duplicates, ink | 28,000 × 784; 0 NaNs; 0–255; 0 duplicates; 150.0 non-zero pixels/image |
| 29 | Sample submission check | First 10 rows, ImageId range, label counts | ImageId 1–28,000; the sample file is all zeros in `Label` |
| 30 | Mean-image similarity | 10×10 correlation of digit mean images | Most similar: 4–9 (0.90), 3–5 (0.85), 7–9 (0.85); least similar: 0–1 (0.29) |

**Main EDA conclusions:** the data is clean — no missing values, no
duplicates, almost balanced classes, and train/test drawn from the same
distribution. Images are nearly binary (81% background, 10% full ink),
centred, and about 150 ink pixels each. The confusable pairs are exactly
the ones the models later struggle with: 4 vs 9, 3 vs 5, and 7 vs 9 (mean
images correlate 0.85–0.90), while 0 vs 1 are the most distinct (0.29).

---

## 4. Models

Preprocessing is exactly as in the source: PCA with 100 components fitted
on the **training pixels only**, then applied to train and test. The 100
components keep **91.5%** of the variance (42,000×784 → 42,000×100).

**Split difference (recorded, not hidden):** the source splits with
`train_test_split(test_size=.25, shuffle=True)` — no seed, no
stratification — so its validation set is different on every run. This
reproduction uses seed 42 **and** stratification, so the split is fixed and
reproducible: train 31,500, validation 10,500, with per-digit validation
counts 949–1,171. The model, features and split ratio are otherwise
identical to the source.

| Model | Settings | n_train | Features |
|---|---|---|---|
| SVC poly degree=2 (source model) | `SVC(kernel='poly', degree=2)` | 31,500 | PCA-100 |
| Logistic Regression (comparison) | `LogisticRegression(max_iter=1000)`, seed 42 | 31,500 | PCA-100 |
| SVC RBF (comparison) | `SVC(kernel='rbf')` | 10,000 (documented subsample, first 10,000 training rows) | PCA-100 |

The two comparison models are new additions; they do not change the source
model's training or numbers. No model was refit on all 42,000 rows: the
test predictions use the polynomial SVC trained on 31,500 rows, exactly as
the source does.

---

## 5. Results — claimed vs reproduced accuracy

| Model | Claimed accuracy (source page/log) | Reproduced accuracy (this run) | Reproduced precision (macro) | Reproduced recall (macro) | Reproduced F1 (macro) | Fit+predict time |
|---|---|---|---|---|---|---|
| SVC poly degree=2 (source model) | 97.7% (run log) / 98% (title) | **0.9774** | 0.9773 | 0.9772 | 0.9772 | 37.7 s |
| Logistic Regression | — (not in source) | **0.9130** | 0.9119 | 0.9116 | 0.9116 | 319.5 s |
| SVC RBF (10k subsample) | — (not in source) | **0.9669** | 0.9666 | 0.9666 | 0.9666 | 14.5 s |

Validation set n=10,500 for all three models. Full table:
`outputs/tables/model_comparison.csv`.

**What this means:** the source's exact model reproduces its own claim
almost exactly — **0.9774 measured here vs 97.7% in the source's run log**
(a difference of 0.0004, i.e. 4 images in 10,500) and vs its public
leaderboard score of **0.97671**. The tiny gap is fully explained by the
different random split: the source's split was unseeded, so its validation
set was a different random 10,500 images. The title's "98%" is the rounded
version of the same number. The RBF SVC on a 10k subsample is close behind
(0.9669) and much faster; Logistic Regression is clearly weaker (0.9130)
and, on this machine, by far the slowest to fit (319.5 s vs 37.7 s for the
polynomial SVC).

**Best validation accuracy (0.9774):** SVC poly degree=2, the source model.
**Best F1 (0.9772):** same model.

---

## 6. Model validation

### 6.1 3-fold cross-validation (training set subsample, n=5,000)

StratifiedKFold, 3 splits, shuffle, seed 42. CV is run on a documented
5,000-row subsample of the training split (not the full 31,500) because a
full 5-fold CV of the polynomial SVC would take far longer than the single
fit; the single-fit validation accuracy in Section 5 is the primary result.
Full table: `outputs/tables/cv_table.csv`.

| Model | CV accuracy mean ± std | CV accuracy scores |
|---|---|---|
| SVC poly degree=2 | **0.9494 ± 0.0076** | 0.9484, 0.9406, 0.9592 |
| Logistic Regression | 0.8184 ± 0.0130 | 0.8206, 0.8014, 0.8331 |
| SVC RBF | 0.9486 ± 0.0085 | 0.9406, 0.9448, 0.9604 |

**Reading:** on the 5k subsample the polynomial and RBF SVCs are
indistinguishable (0.9494 vs 0.9486) and both far ahead of Logistic
Regression (0.8184). CV accuracy is lower than the full-split validation
accuracy (0.9774) because CV trains on only ~3,333 rows per fold instead
of 31,500 — less data, lower accuracy, exactly as expected.

### 6.2 Confusion matrices (validation set, n=10,500; rows = true, columns = predicted)

Chart: `outputs/figures/confusion_matrices.png`.

| Model | Correct | Most confused pair (true → predicted) |
|---|---|---|
| SVC poly degree=2 | 10,263 / 10,500 | 4 → 9 |
| Logistic Regression | 9,587 / 10,500 | 3 → 5 |
| SVC RBF (10k) | 10,152 / 10,500 | 9 → 4 |

The errors are the pairs EDA 30 already flagged as most similar: 4/9,
3/5, 7/9.

### 6.3 Classification report — polynomial SVC (validation set)

Full table (all 3 models, all 10 digits):
`outputs/tables/classification_report.csv`.

| Digit | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 | 0.9884 | 0.9874 | 0.9879 | 1,033 |
| 1 | 0.9839 | 0.9940 | 0.9890 | 1,171 |
| 2 | 0.9689 | 0.9837 | 0.9762 | 1,044 |
| 3 | 0.9759 | 0.9678 | 0.9719 | 1,088 |
| 4 | 0.9861 | 0.9754 | 0.9807 | 1,018 |
| 5 | 0.9645 | 0.9737 | 0.9691 | 949 |
| 6 | 0.9874 | 0.9874 | 0.9874 | 1,034 |
| 7 | 0.9835 | 0.9764 | 0.9799 | 1,100 |
| 8 | 0.9704 | 0.9665 | 0.9684 | 1,016 |
| 9 | 0.9636 | 0.9599 | 0.9617 | 1,047 |

**Key weakness:** digit **9** is the hardest (recall 0.9599, F1 0.9617),
followed by 8 (recall 0.9665) and 3 (recall 0.9678). Digit 1 is the
easiest (recall 0.9940). Every digit is above 0.95 on all three metrics —
there is no weak class, only a ranking.

### 6.4 Learning curve (Logistic Regression)

Chart: `outputs/figures/learning_curve_lr.png`. 2-fold CV, train sizes
3,937 / 7,875 / 15,750 (fractions 0.25 / 0.5 / 1.0 of the 31,500-row
training split, fitted on half of each subset per fold).

| Training examples | Train accuracy | Validation accuracy |
|---|---|---|
| 3,937 | 0.9639 | 0.8502 |
| 7,875 | 0.9368 | 0.8994 |
| 15,750 | 0.9299 | 0.9137 |

Validation accuracy rises steadily with more data (0.8502 → 0.9137) while
training accuracy falls — the classic sign of a model that is still
data-hungry, not overfitting. The curve had not flattened at 15,750
examples, so more data would help Logistic Regression a little more.

### 6.5 Test predictions and submission

The polynomial SVC (trained on 31,500 rows) predicted all 28,000 test
rows, in 4 chunks of 7,000 (same predictions as a single call, chunked
only so a slow cell shows progress). Output: `outputs/submission.csv`
(28,000 rows, `ImageId,label`), written in the competition's format.

Predicted label counts: 0: 2,752; 1: 3,229; 2: 2,850; 3: 2,757; 4: 2,759;
5: 2,524; 6: 2,752; 7: 2,878; 8: 2,739; 9: 2,760. The distribution is
close to the training distribution (no digit is wildly over- or
under-predicted). Chart: `outputs/figures/test_predictions.png` (20 random
test images with predicted digits).

**The submission was not uploaded to Kaggle and no leaderboard score was
obtained for it** — the 0.9774 in this report is the validation accuracy,
not a Kaggle score. The source's public score for the same approach is
0.97671.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (22 files)

| File | Content |
|---|---|
| `eda05_label_balance.png` | Images per digit (4,132–4,684) |
| `eda08_sample_digits.png` | One example image per digit |
| `eda09_random_digits.png` | 25 random training images with true labels |
| `eda10_mean_image_per_digit.png` | Mean image per digit (2×5 grid) |
| `eda11_mean_intensity_by_digit.png` | Mean pixel value by digit |
| `eda12_pixel_value_hist.png` | Histogram of all pixel values |
| `eda13_zero_fraction.png` | Fraction of zero pixels per image |
| `eda14_nonzero_by_digit.png` | Non-zero pixel count by digit (boxplot) |
| `eda15_pixel_activity_map.png` | Pixel activity heatmap (28×28) |
| `eda16_mean_image_all.png` | Mean image over all digits |
| `eda17_std_image.png` | Pixel variability heatmap (std) |
| `eda18_ink_coverage.png` | Mean ink coverage by digit |
| `eda20_pixel_value_bins.png` | Pixel values by bin (share) |
| `eda21_centroid_by_digit.png` | Mean centre of mass by digit |
| `eda23_binarization.png` | 5 images, original vs binarized at 100 |
| `eda24_threshold_effect.png` | Ink share vs binarization threshold |
| `eda26_train_vs_test.png` | Train vs test mean images |
| `eda27_test_samples.png` | 16 random test images |
| `eda30_mean_image_similarity.png` | Correlation between digit mean images |
| `confusion_matrices.png` | Confusion matrices, all 3 models |
| `learning_curve_lr.png` | Learning curve — Logistic Regression |
| `test_predictions.png` | 20 random test images with predicted digits |

### Tables — `outputs/tables/` (13 files)

| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics over all 32,928,000 pixels |
| `label_distribution.csv` | Label counts and shares |
| `eda11_mean_intensity_by_digit.csv` | Mean pixel value per digit |
| `eda18_ink_coverage.csv` | Mean non-zero pixels per digit |
| `eda19_ink_darkness.csv` | Mean of non-zero pixels per digit |
| `eda20_pixel_value_bins.csv` | Pixel counts/shares by value bin |
| `eda21_centroid_by_digit.csv` | Mean centre of mass per digit |
| `eda22_bbox_by_digit.csv` | Mean ink bounding-box width/height per digit |
| `eda24_threshold_effect.csv` | Ink share at thresholds 50/100/150/200 |
| `eda30_mean_image_similarity.csv` | 10×10 correlation of digit mean images |
| `model_comparison.csv` | Accuracy, precision, recall, F1 — 3 models |
| `cv_table.csv` | 3-fold CV accuracy, 3 models (n=5,000) |
| `classification_report.csv` | Precision, recall, F1 per digit, 3 models |

### Other files in this folder

| File | Content |
|---|---|
| `digit-recognizer-98.ipynb` | **The new notebook** — 46 cells, all code, 0 markdown, executed, no errors |
| `digit-recognizer-98-accuracy.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/06-digit-recognizer/` for audit only |
| `data/train.csv` | Training data (42,000 rows) |
| `data/test.csv` | Test data (28,000 rows) |
| `data/sample_submission.csv` | Sample submission (28,000 rows) |
| `outputs/submission.csv` | Test predictions from the polynomial SVC (28,000 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **The source file has no stored outputs.** The 97.7% / 98% claim comes
   from the Kaggle page title and run log, not from the downloaded file.
   The comparison in Section 5 is against those page/log numbers.
2. **Different random split.** The source's split was unseeded and
   unstratified, so its validation set was a different random 10,500
   images. The 0.0004 gap between 0.9774 (here) and 97.7% (source log) is
   within split noise; the numbers agree.
3. **No Kaggle leaderboard score for this reproduction.** The submission
   file was written but not uploaded, so 0.9774 is a validation accuracy.
   The source's public score for the same approach is 0.97671.
4. **CV on a subsample.** Cross-validation used 5,000 training rows, not
   the full 31,500, for time (Section 6.1). The single-fit validation
   accuracy is the primary result.
5. **PCA discards 8.5% of variance.** 100 components keep 91.5% of the
   pixel variance; the discarded components carry some signal (a CNN on
   raw pixels reaches ~99% on MNIST, well above 97.7%).
6. **No image augmentation, no CNN.** The source's approach is a linear
   dimensionality reduction plus a kernel SVM. It is a strong classical
   baseline, not state of the art.
7. **Test predictions are unverifiable locally.** The test file has no
   labels; the submission's quality can only be judged by the validation
   accuracy and by the source's leaderboard score.
8. **Long runtime.** The full notebook takes about 30 minutes on this
   machine, mostly Logistic Regression (319.5 s for one fit) and its
   learning curve. The polynomial SVC itself takes only 37.7 s.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 06-digit-recognizer-98

# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  digit-recognizer-98.ipynb \
  --output digit-recognizer-98.ipynb \
  --ExecutePreprocessor.timeout=3600
```

The notebook reads `data/train.csv`, `data/test.csv` and
`data/sample_submission.csv` from the `data/` folder. Running it
regenerates all files under `outputs/figures/`, `outputs/tables/` and
`outputs/submission.csv`. Runtime is about 30 minutes on this machine
(mostly Logistic Regression and its learning curve; the polynomial SVC
itself takes under a minute). The per-cell timeout of 3600 s is deliberate:
the Logistic Regression fit alone took 319.5 s in the final run and
1,760.9 s in an earlier run under heavy CPU contention from parallel jobs.

### Notes on the two runs

- The first full execution was interrupted by a VM restart during the
  learning-curve cell (after the CV and classification-report cells had
  already written their tables). The notebook was then re-executed
  end-to-end from scratch. Both runs produced **identical** model numbers
  (poly SVC 0.9774, Logistic Regression 0.9130, RBF 0.9669), which is a
  useful reproducibility check.
- Two robustness patches were applied to the notebook before the final
  run, neither of which changes any result: the learning curve was reduced
  from 5 sizes × 3-fold to 3 sizes × 2-fold, and the test prediction was
  chunked into 4 × 7,000 rows with a progress print.
- One cell needed a second pass: the scoring-helper definition cell
  produces no output by itself, so a confirmation `print` was added and
  that single cell was executed standalone in a fresh kernel to give it a
  real stored output. Every code cell in the delivered notebook now has an
  output, and no model number depends on that cell's print.

---

## 10. License / attribution

- **Source notebook** (Ahmed Gado / ahmedgadoo, Kaggle, published
  2022-11-23): Apache License 2.0. Source:
  https://www.kaggle.com/code/ahmedgadoo/digit-recognizer-98-accuracy
- **Dataset:** Digit Recognizer competition (MNIST), Kaggle. Competition
  data downloaded with the Kaggle CLI; subject to the competition's rules
  (acceptance required to download).
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms as
  the source. If you reuse this notebook, please credit the original Kaggle
  author (Ahmed Gado) and link the source notebook above.
