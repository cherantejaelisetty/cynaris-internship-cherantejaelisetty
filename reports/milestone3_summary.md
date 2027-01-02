# Logistify AI — Milestone 3 Tuned Model Summary
**Author:** Elisetty Cheran Teja  
**Repository:** `cherantejaelisetty/cynaris-internship-cherantejaelisetty`  
**Branch:** `feat/cynaris-milestone3-tuning-cheranteja`  

## 1. Addressing Milestone 2 Review Feedback
Milestone 2 (`78/100`) highlighted two areas for improvement:
1. **Delayed-Class Recall (`label_delayed = 1`):** Applied class-imbalance weighting (`scale_pos_weight = 2.4286`) inside `XGBClassifier`, ran 5-fold `StratifiedKFold` `RandomizedSearchCV` (`n_iter=20`, 100 fits optimizing `roc_auc`), and swept out-of-fold probability thresholds (`0.20`–`0.70`) to select the F1-optimal threshold (`0.20`).
2. **Pipeline Reproducibility:** Added a root-level `README.md` covering environment setup (`.venv`), dependency installation (`requirements.txt`), exact script execution order, and output artifact locations.

## 2. Model Comparison (Hold-Out Test Set, `n = 180`)
| Metric | Week 1 Baseline (`LogisticRegression`, balanced) | Week 2 Core (`XGBoost`, v2.0) | Week 3 Tuned (`XGBoost`, v3.0) |
| :--- | :--- | :--- | :--- |
| **Classification Threshold** | `0.50` | `0.50` | `0.20` |
| **Test Accuracy** | `0.4833` | `0.6722` | `0.3778` |
| **Delayed Precision (Class 1)** | `0.2500` | `0.2857` | `0.2878` |
| **Delayed Recall (Class 1)** | `0.3774` | `0.0755` | **`0.7547`** |
| **Delayed F1-Score (Class 1)** | `0.3008` | `0.1194` | **`0.4167`** |
| **CV ROC-AUC** | `0.5139` | — | `0.5274` |
| **Test ROC-AUC** | `0.4478` | — | `0.4925` |
| **Test PR-AUC** | — | — | `0.3356` |

### Confusion Matrix Breakdown (`XGBoost v3.0`, threshold = `0.20`)
* **True Positives (TP):** `40` (up from `4` in v2.0)
* **False Negatives (FN):** `13` (down from `49` in v2.0)
* **True Negatives (TN):** `28`
* **False Positives (FP):** `99`

## 3. Best Hyperparameters (`XGBoost v3.0`)
* `scale_pos_weight`: `2.4286`
* `n_estimators`: `100`
* `max_depth`: `5`
* `learning_rate`: `0.1`
* `min_child_weight`: `3`
* `subsample`: `0.8`
* `colsample_bytree`: `0.7`

## 4. Trade-Off Discussion
Lowering the decision threshold to `0.20` increased delayed-class recall by **10×** (`0.0755` → `0.7547`) and F1-score by **3.5×** (`0.1194` → `0.4167`) while maintaining precision (`0.2878` vs. `0.2857`). In logistics operations, flagging at-risk shipments early for proactive monitoring is preferable to missing actual delays, even though overall accuracy drops (`0.3778`) due to higher false positives (`99`).

## 5. Artifacts & Reproducibility
* **Tuning Script:** `src/tune_core_model.py`
* **Reproducibility Guide:** `README.md`
* **Model Artifact:** `models/core_model_v3.joblib` (`v3.0`)
* **Metrics JSON:** `outputs/week3/core_model_metrics_v3.json`
* **PR Curve & Threshold Plot:** `outputs/week3/pr_curve_and_threshold.png`
* **Confusion Matrix Plot:** `outputs/week3/core_confusion_matrix_v3.png`
