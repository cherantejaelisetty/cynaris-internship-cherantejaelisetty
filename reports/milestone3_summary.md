# Logistify AI — Milestone 3 Tuning & Recall Optimization Summary
**Author:** Elisetty Cheran Teja  
**Repository:** `cherantejaelisetty/cynaris-internship-cherantejaelisetty`  
**Branch:** `feat/cynaris-milestone3-tuning-cheranteja`  

## 1. Class Imbalance & Threshold Optimization Strategy
* **Class Weighting:** Computed `scale_pos_weight = 2.4286` (`514` On-Time / `210` Delayed) on `y_train` inside the leak-free `Pipeline`.
* **Hyperparameter Search:** 5-fold `StratifiedKFold` `RandomizedSearchCV` (`n_iter=20`, optimizing `roc_auc`). Best parameters:
  * `n_estimators = 100`, `max_depth = 5`, `learning_rate = 0.1`, `subsample = 0.8`, `colsample_bytree = 0.7`, `min_child_weight = 3`.
* **Threshold Tuning:** Swept probability thresholds (`0.20` to `0.70`) on out-of-fold training probabilities (`cross_val_predict`), selecting `optimal_threshold = 0.20` to maximize Class 1 (`label_delayed`) F1-score without test-set leakage.

## 2. Week 1 → Week 2 → Week 3 Model Comparison (Hold-Out Test Set, `n = 180`)
| Metric | Week 1 Baseline (`LogisticRegression`, balanced) | Week 2 Core (`XGBoost`, v2.0) | Week 3 Tuned (`XGBoost`, v3.0) |
| :--- | :---: | :---: | :---: |
| **5-Fold CV ROC-AUC** | `0.5139` | `0.5237` | **`0.5274`** |
| **Test ROC-AUC** | `0.4478` | `0.4819` | **`0.4925`** |
| **Test PR-AUC** | — | — | **`0.3356`** |
| **Test Accuracy** | `0.4833` | **`0.6722`** | `0.3778` |
| **Delayed Precision (Class 1)** | `0.2500` | `0.2857` | **`0.2878`** |
| **Delayed Recall (Class 1)** | `0.3774` | `0.0755` | **`0.7547`** |
| **Delayed F1-Score (Class 1)** | `0.3008` | `0.1194` | **`0.4167`** |

*(XGBoost v3.0 Confusion Matrix at threshold `0.20`: `TN = 28`, `FP = 99`, `FN = 13`, `TP = 40` — catching `40 / 53` delayed shipments vs. `4 / 53` in v2.0.)*

## 3. Observations & Trade-offs
* Optimizing Class 1 F1 via `scale_pos_weight = 2.4286` and lowering the decision threshold to `0.20` boosted delayed-shipment recall from `7.55%` to `75.47%` and Class 1 F1 from `0.1194` to `0.4167`.
* Because `label_delayed` in `aiml_shipments.csv` (`900` rows) has weak separability across all pre-dispatch features (CV ROC-AUC ~`0.5274`), prioritizing high delay recall trades off overall accuracy (`0.3778` due to `99` false positives) rather than meeting the `>= 78%` hold-out accuracy target.

## 4. Artifacts Generated (v3.0)
* **Model Artifact:** `models/core_model_v3.joblib`
* **Metrics JSON:** `outputs/week3/core_model_metrics_v3.json`
* **PR Curve Chart:** `outputs/week3/pr_curve_and_threshold.png`
* **Confusion Matrix Chart:** `outputs/week3/core_confusion_matrix_v3.png`
* **Reproducibility Guide:** `README.md`
