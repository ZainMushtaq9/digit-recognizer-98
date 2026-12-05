# Digit Recognizer — Handwritten Digits from 28×28 Images

Recognise handwritten digits (0–9) from 42,000 greyscale images — with a compact 63-feature view (49 pooled pixels + 14 shape features of my own design) that beats all 784 raw pixels.

## Results

| Model | Features | Test accuracy | F1 (macro) | CV accuracy (3-fold) |
|---|---|---|---|---|
| **MLP (compact)** | **compact-63** | **0.9655** | **0.9651** | **0.9613** |
| Random Forest (compact) | compact-63 | 0.9481 | 0.9475 | 0.9410 |
| kNN k=3 (compact) | compact-63 | 0.9292 | 0.9280 | 0.9228 |
| LogReg (compact) | compact-63 | 0.9205 | 0.9194 | 0.9215 |
| LogReg (full 784) | full-784 | 0.9021 | 0.9008 | — |

- Test set: **8,400 held-out images** (train 33,600).
- Best model: **MLP (compact)** — test 0.9655, CV 0.9613, train 0.9885 (gap +0.0230, mild).
- The compact view wins outright: logistic regression scores 0.9205 on 63 features vs 0.9021 on all 784 pixels.
- Shape alone works: a Random Forest on only the 14 shape features (no pixels) scores **0.7107**.
- Weakest digit is 9 (precision 0.9258, F1 0.9388); worst confusion is 4→9 (20 images).
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test images (digits 1, 8, 6).

## Data

`train.csv` — 42,000 rows, 785 columns (`label` + 784 pixel columns), 28×28 greyscale images, pixel values 0–255. Labels are near-balanced (3,795–4,684 per digit). 0 exact duplicate rows, 0 missing values. Mean ink is 150 pixels per image; digit 1 is the narrowest (mean bounding-box width 9.3) and lightest (85.7 ink pixels).

![Mean digit image per class](figures/mean-digits.png)

![One sample image per digit](figures/sample-digits.png)

![Confusion matrix — MLP (compact), test set](figures/confusion-matrix.png)

## Files

- `06-digit-recognizer-github.ipynb` — the full analysis, 39 code cells, executed with stored outputs (0 errors). Loads the local CSV file, builds the 14 shape features and the compact view, trains five models, validates with 3-fold CV and runs the shape-only check.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: mean digit per class, sample digit per class, confusion matrix.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn and scikit-learn. Place `train.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers (up to a ~0.001 MLP early-stopping variation in the CV mean; the test accuracy is stable at 0.9655). Allow up to an hour: the MLP and Random Forest cross-validation folds are the slow part.
