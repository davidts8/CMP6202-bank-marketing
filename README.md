# CMP6202 – Pre-campaign bank term-deposit subscription prediction

**Status:** AI-assisted reproducible analysis. The code and results were generated and executed with ChatGPT assistance; independent review, rerunning, and explanation are needed before academic use.

## Problem and data
Predict whether a client will subscribe to a term deposit during a campaign from data available before the current campaign. This estimates association among previously contacted clients, not causality or uplift from contacting a client.

Data: Moro, S., Rita, P. and Cortez, P. (2014), *Bank Marketing*, UCI Machine Learning Repository, https://doi.org/10.24432/C5K306. CC BY 4.0. Exact sample: `bank.zip/bank.csv` in the official download https://archive.ics.uci.edu/static/public/222/bank+marketing.zip (4,521 records; 16 inputs and target). The original CSV and its documentation are retained unmodified as `bank.csv` and `bank-names.txt` at repository root; the scripts also support a `data/` directory. Original accompanying citation: Moro, Laureano and Cortez (2011), *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology*.

## Reproduce
Python 3.12 was used. From this directory:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python analysis.py
```
The script creates/overwrites CSV summaries, split indices, model metrics, search tables and figures in `outputs/` and `figures/`. A fixed seed (42) and pinned versions enable reproducibility. Compute time may vary by CPU. The code uses offline raw data and needs no account once dependencies are installed. Paths are relative to the script. The raw data SHA-256 is recorded in `outputs/run_metadata.json`.

## Method
1. Validate shape, labels, missingness and exact duplicates; stratified 80/20 split.
2. Perform EDA on training records only. Exclude all five current-campaign fields (not available at the prediction time). Treat the previous-campaign sentinel as an explicit indicator and elapsed days. Preserve unknown categories.
3. Fit a fold-local preprocessing pipeline (one-hot categories; scale logistic regression's numeric inputs only).
4. Compare most-frequent DummyClassifier, logistic regression, decision tree and Random Forest. Stratified five-fold CV with common indices. GridSearchCV optimises positive-class F1 over a compact predefined grid; select highest training CV mean before evaluating the test.
5. Run a separate training-only leakage demonstration with duration to quantify why it cannot enter a practical pre-campaign model.
6. Evaluate fixed candidate models on train and held-out test data; compute confusion matrices, positive F1, accuracy, precision, recall, ROC AUC and average precision. Interpret train-based permutation importance cautiously.
7. Validate metric consistency against confusion matrix and confirm disjoint split indices.

## Traceability
- `analysis.py`: documented implementation; functions `features`, `pipeline`, `score`, `eda`, `main`.
- `outputs/cross_validation.csv` and `grid_search.csv`: fold means and tuning grid evidence.
- `outputs/metrics.csv`: full seen/unseen comparison.
- `outputs/run_metadata.json`: fixed split, winner, package versions and integrity checks.
- `outputs/leakage_demonstration.csv`: non-deployable controlled comparison.
- `figures/`: report-ready plots produced by the code.

## Before submission
Rerun independently; manually check confusion matrix and compare output files. Read the BCU academic integrity requirements and declare exactly where ChatGPT's code/text was retained, how you verified it, and whether you can honestly confirm intellectual ownership. Do not claim personal learning, completed certifications or GitHub publication without evidence.

This repository contains only the technical project files. Personal certificates, the coursework report and university materials are not published here. For inspection of the already-generated outputs, extract reproduced-artifacts.zip at repository root; alternatively, rerun the scripts.

Implementation methods follow the CMP6202 Week 2, 3, 6 and 7 lectures/labs; scikit-learn guidance: https://scikit-learn.org/stable/common_pitfalls.html and https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html. Draft code was generated with ChatGPT and executed in its Python environment. No prior student's code was copied.

## Revised robustness analysis (after the original test evaluation)
Run these commands after `analysis.py`:
```bash
python diagnostics.py
python verify_outputs.py
```
The original model, split, hyperparameters and predictions are unchanged. The additional diagnostics are explicitly post-selection and use the original training folds (not nested CV):
- validation-fold permutation importance (AP decreases, five repeats per fold);
- fixed-hyperparameter ablations removing historical or demographic variables;
- pooled out-of-fold default vs top-20%-per-fold shortlist, score/Brier checks, descriptive age audit;
- Wilson intervals for previous-outcome proportions, and fixed-model test bootstrap percentile intervals (1,000 resamples).
See `outputs/diagnostic_run.log`, the diagnostic CSV/JSON files, and `figures/10_validation_importance.png`. Original in-sample importance remains for historical traceability; the revised report uses validation-fold importance instead. These are exploratory diagnostics, not a new selection, independent confirmation, calibrated probability estimates, causal inference or proof of fairness.

`verify_outputs.py` independently recomputes arithmetic from the saved predictions and confirms data fingerprint, split, class counts, shortlist ordering, score consistency, fold summaries and bootstrap bounds. This assistant-generated check passed in the assistant's execution environment. It does not establish that the student personally ran, understood, checked or modified the work; the student must perform their own verification and accurately disclose use. Keep a record of what you actually verify.
