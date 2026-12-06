# Digit Recognizer — Handwritten Digits from 28×28 Images

## 1. Title

Digit Recognizer — Handwritten Digits from 28×28 Images: A Compact 63-Feature View That Beats All 784 Raw Pixels

## 2. Abstract

This project recognises handwritten digits (0–9) from 42,000 greyscale images of 28×28 pixels. Instead of feeding all 784 raw pixels to the models, it builds a compact view of 63 features: 49 numbers from 7×7 average pooling plus 14 shape features of its own design — ink count, bounding-box height and width, bounding-box area, ink centroid, top/bottom/left/right ink fractions, left–right and top–bottom symmetry, and peak row/column. Five models are compared on a held-out test set of 8,400 images. A multilayer perceptron (one hidden layer of 128 units) on the compact view is best, with test accuracy **0.9655**, macro F1 **0.9651** and 3-fold cross-validation accuracy **0.9613**. The compact view beats the full-pixel view outright: logistic regression scores 0.9205 on the 63 compact features but only 0.9021 on all 784 pixels. Fourteen shape features alone — no pixels at all — already reach 0.7107 accuracy with a Random Forest. All numbers come from the re-executed notebook and `results_summary.csv`.

## 3. Gap

The obvious approach to digit images is to throw all 784 pixels at a model. On 42,000 images that works, but not well: logistic regression on the full 784 pixels scores only 0.9021, worse than the same model on a 63-feature summary (0.9205). Raw pixels carry noise — exact ink positions that vary from writer to writer — while the shape of a digit (how tall and wide its ink is, where its mass sits, whether it is symmetric) is what actually distinguishes a 1 from a 7 or a 4 from a 9. The gap is a feature view that keeps the shape and throws away the noise, tested head to head against the full-pixel view on the same split with the same models.

## 4. Innovation

- **A compact view of my own:** 49 pooled pixels (7×7 average pooling of the 28×28 image) plus 14 shape features — ink count, bounding-box height/width/area, ink centroid (row/col), top/bottom/left/right ink fractions, left–right and top–bottom symmetry, peak row and peak column. 63 features instead of 784.
- **The compact view wins on both views of the same model:** logistic regression improves from 0.9021 (full 784) to 0.9205 (compact 63), and the best model overall, the MLP, uses the compact view at 0.9655.
- **Shape alone is measured, not assumed:** a Random Forest trained on only the 14 shape features — no pixel data at all — scores 0.7107 accuracy, proving the shape description carries real signal on its own.
- **The confusion is counted, not hidden:** the eight worst confusable digit pairs are listed (4→9 is worst at 20 images), and the weakest digit is named — 9, with precision 0.9258 and F1 0.9388.

## 5. Methodology

1. **Load** the local file `train.csv` (42,000 rows, 785 columns: `label` + 784 pixel columns).
2. **Explore** the images: reshape pixels to 28×28, plot the mean image per digit and one sample image per digit, check pixel range and mean ink per image, check duplicates and missing values (both 0).
3. **Build the shape features** (14 per image): ink count, bounding-box height, width and area, centroid row/col, top/bottom/left/right ink fractions, symmetry measures and peak row/col.
4. **Build the pooled view:** 7×7 average pooling turns 784 pixels into 49 numbers; compact view = 49 pooled + 14 shape = 63 features; full view = 784 raw pixels scaled to 0–1.
5. **Split** 80/20, stratified, seed 42: train 33,600, test 8,400.
6. **Train** four models on the compact view — Logistic Regression, Random Forest (200 trees), kNN (k=3) and MLP (hidden layer 128, early stopping) — plus Logistic Regression on the full 784 pixels.
7. **Validate** with 3-fold stratified cross-validation on the compact view only (accuracy and macro F1), on the training data.
8. **Evaluate** on the test set: accuracy and macro F1 for all five models, train-vs-test gaps, classification report and confusion matrix for the best model, and the eight worst confusable pairs.
9. **Shape-only check:** train a Random Forest on the 14 shape features alone (same split) and score it.
10. **Save** the comparison to `results_summary.csv`.

## 6. Dataset

| Item | Value |
|---|---|
| File | `train.csv` — 42,000 rows, 785 columns |
| Columns | `label` (digit 0–9) + 784 pixel columns (`pixel0` … `pixel783`) |
| Image size | 28×28 greyscale, pixel values 0–255 |
| Label counts | 0: 4,132; 1: 4,684; 2: 4,177; 3: 4,351; 4: 4,072; 5: 3,795; 6: 4,137; 7: 4,401; 8: 4,063; 9: 4,188 |
| Exact duplicate rows | 0 |
| Missing values | 0 |
| Mean ink (pixels > 0) per image | 150 |
| Train / test | 33,600 / 8,400 (stratified, seed 42) |
| Compact view | 63 features (49 pooled + 14 shape) |
| Full view | 784 raw pixels |

Mean shape by digit (ink count / bounding-box width / bounding-box height / left–right symmetry): 0: 191.7 / 18.0 / 19.6 / 0.1; 1: 85.7 / 9.3 / 20.0 / 0.2; 2: 169.0 / 18.2 / 19.3 / 0.1; 3: 163.5 / 16.5 / 19.9 / 0.1; 4: 141.5 / 16.3 / 19.9 / 0.1; 5: 152.8 / 17.9 / 19.0 / 0.1; 6: 158.2 / 15.3 / 19.9 / 0.1; 7: 131.4 / 16.0 / 19.9 / 0.2; 8: 174.0 / 15.8 / 19.9 / 0.1; 9: 143.3 / 14.3 / 20.0 / 0.1. Digit 1 is the narrowest (mean width 9.3) and lightest (85.7 ink pixels) — the shape features separate it cleanly.

![Mean digit image per class](figures/mean-digits.png)

![One sample image per digit](figures/sample-digits.png)

## 7. Results

All numbers below come from the re-executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Cross-validation (3-fold, compact view, training data only)

| Model | CV accuracy | CV F1 (macro) |
|---|---|---|
| MLP (compact) | **0.9613** | **0.9610** |
| Random Forest (compact) | 0.9410 | 0.9405 |
| kNN k=3 (compact) | 0.9228 | 0.9218 |
| LogReg (compact) | 0.9215 | 0.9207 |

### Held-out test results (n = 8,400)

| Model | Features | Test accuracy | F1 (macro) |
|---|---|---|---|
| **MLP (compact)** | **compact-63** | **0.9655** | **0.9651** |
| Random Forest (compact) | compact-63 | 0.9481 | 0.9475 |
| kNN k=3 (compact) | compact-63 | 0.9292 | 0.9280 |
| LogReg (compact) | compact-63 | 0.9205 | 0.9194 |
| LogReg (full 784) | full-784 | 0.9021 | 0.9008 |

Best model by test accuracy: **MLP (compact)** — test 0.9655, CV 0.9613. The compact view beats the full-pixel view for the same model family: logistic regression 0.9205 on 63 features vs 0.9021 on 784 pixels.

### Best model in detail — MLP (compact) classification report (test set)

| Digit | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 | 0.9770 | 0.9758 | 0.9764 | 827 |
| 1 | 0.9841 | 0.9904 | 0.9872 | 937 |
| 2 | 0.9688 | 0.9677 | 0.9682 | 835 |
| 3 | 0.9595 | 0.9529 | 0.9562 | 870 |
| 4 | 0.9716 | 0.9668 | 0.9692 | 814 |
| 5 | 0.9442 | 0.9592 | 0.9516 | 759 |
| 6 | 0.9842 | 0.9807 | 0.9824 | 827 |
| 7 | 0.9748 | 0.9659 | 0.9703 | 880 |
| 8 | 0.9622 | 0.9397 | 0.9508 | 813 |
| 9 | 0.9258 | 0.9523 | 0.9388 | 838 |
| **Accuracy** | | | **0.9655** | **8,400** |
| Macro avg | 0.9652 | 0.9651 | 0.9651 | 8,400 |
| Weighted avg | 0.9656 | 0.9655 | 0.9655 | 8,400 |

Digit 1 is the easiest (F1 0.9872); digit 9 is the hardest (precision 0.9258, F1 0.9388) and digit 8 has the lowest recall (0.9397).

### Worst confusable pairs (true → predicted, test set)

| True → Predicted | Images |
|---|---|
| 4 → 9 | 20 |
| 7 → 9 | 16 |
| 3 → 5 | 16 |
| 8 → 9 | 13 |
| 9 → 7 | 10 |
| 9 → 4 | 10 |
| 5 → 3 | 10 |
| 2 → 3 | 10 |

Digit 9 is the confusion magnet: it appears in 5 of the 8 worst pairs — as the predicted side in 4→9, 7→9 and 8→9, and as the true side in the reverse 9→7 and 9→4.

![Confusion matrix — MLP (compact), test set](figures/confusion-matrix.png)

### Shape features alone

Random Forest on only the 14 shape features (no pixels): accuracy **0.7107**, macro F1 0.7049. Fourteen numbers describing the shape already recognise most digits — which is why adding them to the pooled pixels lifts every model above the raw-pixel baseline.

## 8. Validation

- **Cross-validation:** 3-fold stratified CV on the 33,600 training rows, compact view. MLP: CV accuracy 0.9613 (F1 0.9610) vs test 0.9655 — CV and test agree within 0.005, so the test result is not a lucky split. The ranking is the same in CV and on test (MLP > Random Forest > kNN > LogReg).
- **Train/test gap:** MLP train 0.9885, test 0.9655, gap +0.0230. Random Forest train 1.0000, test 0.9481, gap +0.0519. kNN gap +0.0341 (train 0.9633, test 0.9292). LogReg compact gap +0.0075 (train 0.9280, test 0.9205). LogReg full gap +0.0546 (train 0.9568, test 0.9021).
- **Overfit / underfit verdict:** mild overfitting for the tree and full-pixel models (gaps 0.05+), small for the headline MLP (gap 0.0230 with CV agreeing with test). The MLP's early stopping keeps its gap the smallest among the strong models, and its CV–test agreement is the tightest. No model underfits: even the weakest test score (LogReg full 0.9021) is far above chance (0.10 for ten balanced classes).
- **Reproducibility note on the CV number:** this notebook was re-executed fresh for staging. Its own 3-fold CV mean for the MLP is 0.9613; an earlier standalone check of the same MLP configuration gave 0.9605 (folds 0.9612 / 0.9621 / 0.9583). The 0.0008 difference is MLP early-stopping randomness between runs; the test accuracy is identical in both runs (0.9655).
- **Data quality:** 0 exact duplicate rows, 0 missing values; labels are near-balanced (3,795–4,684 per digit).

## 9. Final prediction demo

The last notebook cell runs the best model (MLP, compact view, test accuracy 0.9655) live on the first 3 held-out test images, in order:

| # | Predicted digit | True digit | Verdict |
|---|---|---|---|
| 1 (test image 0) | 1 | 1 | CORRECT |
| 2 (test image 1) | 8 | 8 | CORRECT |
| 3 (test image 2) | 6 | 6 | CORRECT |

**Correct: 3 / 3.**

## 10. Future plan

1. **A convolutional model on the raw images:** compare the 63-feature MLP against a small CNN on the 28×28 images, keeping the same split so the comparison is fair — the CNN is the obvious next step past 0.9655.
2. **Fix digit 9:** targeted augmentation or class-weighted training for the 9-vs-4/7/8 confusion cluster, which dominates the error table.
3. **Longer MLP training:** the MLP uses early stopping; test whether more epochs or a wider hidden layer closes the 0.0230 train–test gap or widens it.
4. **Full-pixel CV:** run the 3-fold CV for the full-784 model as well, so the compact-vs-full comparison has a CV leg and not just a test leg.
5. **Error inspection:** plot the actual misclassified images for the worst pairs (4→9, 7→9, 3→5) and check whether they are genuinely ambiguous handwriting.
6. **Ensemble:** average the MLP, Random Forest and kNN probabilities on the compact view and measure the gain over the single best model.

## 11. References

- Digit recognizer dataset — 42,000 handwritten digit images, 28×28 greyscale pixels, labels 0–9; shipped here as the local file `train.csv` (42,000 rows × 785 columns).
- Scikit-learn — MLPClassifier, RandomForestClassifier, KNeighborsClassifier, LogisticRegression, StratifiedKFold cross-validation, classification metrics.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `06-digit-recognizer-github.ipynb` — 39 code cells, all executed with stored outputs (execution counts 1–39, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the local CSV file.
- **Files needed in the same folder:** `train.csv` (42,000 rows, 785 columns). The notebook loads the local file only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn. Random seeds are fixed (`random_state=42`) for the split, the models and cross-validation, so a rerun gives the same numbers (up to the 0.0008 MLP early-stopping variation noted in Section 8).
- **Split rule (exact):** 80/20 stratified split, seed 42 — train 33,600, test 8,400. CV is 3-fold stratified on the training data, compact view only.
- **Expected outputs:** MLP (compact) test accuracy 0.9655, macro F1 0.9651, 3-fold CV 0.9613; Random Forest (compact) test 0.9481; LogReg (compact) 0.9205 vs LogReg (full 784) 0.9021; shape-only Random Forest 0.7107; final demo 3/3 correct.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged. One stored output is not staged: cell 34 re-renders the confusion-matrix figure's axis labels onto a fresh, otherwise blank figure (94.5% white pixels) — an artefact of the labels and the show call living in separate cells, not a figure.
