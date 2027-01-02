# Logistify AI — Shipment Delay Prediction

End-to-end machine learning pipeline predicting shipment delays (`label_delayed`) using engineered logistics features, leak-free preprocessing, and class-imbalance-aware XGBoost modeling.

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/cherantejaelisetty/cynaris-internship-cherantejaelisetty.git
cd cynaris-internship-cherantejaelisetty
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Windows Git Bash:
# source venv/Scripts/activate
# macOS/Linux:
# source venv/bin/activate
pip install pandas scikit-learn xgboost matplotlib seaborn joblib pytest
```

### 2. Run the Pipeline
```bash
# Week 1: Baseline Logistic Regression
PYTHONPATH=. python src/train_baseline.py

# Week 2: Core XGBoost v2.0
PYTHONPATH=. python src/train_core_model.py

# Week 3: Tuned XGBoost v3.0 (scale_pos_weight + threshold optimization)
python src/tune_core_model.py
```

### 3. Output Artifacts
* **Models:** `models/core_model.joblib` (v2.0), `models/core_model_v3.joblib` (v3.0)
* **Metrics & Charts:** `outputs/week2/`, `outputs/week3/`
* **Milestone Reports:** `reports/milestone1_summary.md`, `reports/milestone2_summary.md`, `reports/milestone3_summary.md`
