# Logistify AI — Milestone 1 Baseline Summary
**Author:** Elisetty Cheran Teja  
**Repository:** `cherantejaelisetty/cynaris-internship-cherantejaelisetty`  
**Branch:** `feat/cynaris-milestone1-baseline-cheranteja`  

## 1. Data Integrity & Leakage Prevention
* **Merged Dataset:** `900` shipments (`aiml_shipments.csv`) left-joined cleanly onto route-level aggregated efficiency metrics (`aiml_route_efficiency.csv`, `500` rows) via `route_id` with **0 unmatched rows** and zero row duplication.
* **Leakage Removal:** Dropped post-outcome and identifier columns (`actual_days`, `on_time`, `damage_reported`, `shipment_id`, `dispatch_date`) before modeling.
* **Feature Matrix:** `24` clean predictive features including calendar signals (`dispatch_dayofweek`, `dispatch_month`, `is_weekend_dispatch`).

## 2. Exploratory Data Analysis (EDA) Findings
* **Target Distribution (`label_delayed`):** `637` On-Time (`70.78%`) | `263` Delayed (`29.22%`).
* **Delay Rate by Transport Mode:**
  * Air: `33.86%` (`64 / 189`)
  * Rail: `31.15%` (`57 / 183`)
  * Road: `26.89%` (`142 / 528`)
* **Delay Rate by Vehicle Type:** LCV (`32.39%`) and Mini Truck (`30.89%`) showed higher delay incidence than Van (`26.44%`) and HCV (`27.54%`).
* **Visuals Generated:** `outputs/eda/delay_by_mode_and_vehicle.png`, `outputs/eda/numerical_drivers_boxplot.png`.

## 3. Baseline Model Benchmark (`LogisticRegression`, Balanced)
Evaluated via an 80/20 stratified train/test split using a leak-free `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerics, `OneHotEncoder(handle_unknown="ignore")` for categoricals):

| Metric | Value |
| :--- | :--- |
| **5-Fold CV ROC-AUC** | `0.5139` (± `0.0303`) |
| **Test ROC-AUC** | `0.4478` |
| **Test Accuracy** | `0.4833` |
| **Test Precision (Class 1)** | `0.25` |
| **Test Recall (Class 1)** | `0.3774` |
| **Test F1-Score (Class 1)** | `0.3008` |

* **Artifacts Generated:** `models/baseline_logreg.joblib`, `outputs/baseline/baseline_metrics.json`, `outputs/baseline/baseline_confusion_matrix.png`.

## 4. Next Steps (Week 2)
The linear baseline sits near random chance (~`0.45`–`0.51` AUC), confirming that delay risk is not linearly separable across raw features. In Week 2, we will introduce domain-driven feature engineering and evaluate non-linear tree-based models (e.g., Random Forest and XGBoost) with hyperparameter tuning inside `Pipeline` workflows to achieve the `>= 78%` hold-out accuracy target.
