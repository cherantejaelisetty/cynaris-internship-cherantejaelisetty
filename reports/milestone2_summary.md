# Logistify AI — Milestone 2 Core Model Summary
**Author:** Elisetty Cheran Teja  
**Repository:** `cherantejaelisetty/cynaris-internship-cherantejaelisetty`  
**Branch:** `feat/cynaris-milestone2-modeling-cheranteja`  

## 1. Domain Feature Engineering
Built on top of the leak-free Week 1 `ColumnTransformer` pipeline by adding:
* `density_kg_per_cbm` (`weight_kg / volume_cbm`)
* `cost_per_km` (`cost_inr / distance_km`)
* `cost_per_kg` (`cost_inr / weight_kg`)
* `distance_per_promised_day` (`distance_km / promised_days`)

## 2. Model Comparison (Hold-Out Test Set, `n = 180`)
| Metric | Week 1 Baseline (`LogisticRegression`, balanced) | Week 2 Core Model (`XGBoost`, v2.0) |
| :--- | :--- | :--- |
| **Test Accuracy** | `0.4833` | `0.6722` |
| **Delayed Precision (Class 1)** | `0.2500` | `0.2857` |
| **Delayed Recall (Class 1)** | `0.3774` | `0.0755` |
| **Delayed F1-Score (Class 1)** | `0.3008` | `0.1194` |

*(Confusion matrix breakdown for XGBoost v2.0: `117` True Negatives, `10` False Positives, `49` False Negatives, `4` True Positives.)*

## 3. Top 5 Driving Features (`XGBoost`)
1. `cat__dest_hub_Ahmedabad Hub`
2. `cat__mode_Road`
3. `num__is_weekend_dispatch`
4. `num__dispatch_dayofweek`
5. `num__avg_delivery_time_hrs`

## 4. Artifacts & Model Versioning
* **Model Artifact:** `models/core_model.joblib` (version `v2.0`)
* **Metrics JSON:** `outputs/week2/core_model_metrics_v2.json`
* **Confusion Matrix:** `outputs/week2/core_confusion_matrix.png`
* **Feature Importance:** `outputs/week2/core_feature_importance.png`
