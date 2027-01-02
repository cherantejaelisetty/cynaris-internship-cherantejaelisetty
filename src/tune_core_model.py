import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src.data_loader import get_features_and_target, load_and_merge_data
from src.preprocessing import build_preprocessor

OUTPUT_DIR = Path("outputs/week3")
MODEL_DIR = Path("models")


def add_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add engineered logistics ratio features inside the sklearn Pipeline."""
    df = X.copy()
    df["density_kg_per_cbm"] = df["weight_kg"] / df["volume_cbm"].replace(0, np.nan)
    df["cost_per_km"] = df["cost_inr"] / df["distance_km"].replace(0, np.nan)
    df["cost_per_kg"] = df["cost_inr"] / df["weight_kg"].replace(0, np.nan)
    df["distance_per_promised_day"] = df["distance_km"] / df["promised_days"].replace(0, np.nan)
    return df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_merge_data()
    X, y = get_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    feature_engineer = FunctionTransformer(add_domain_features, validate=False)
    preprocessor = build_preprocessor(add_domain_features(X_train))

    pipe = Pipeline(
        steps=[
            ("feature_engineering", feature_engineer),
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    param_dist = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [3, 4, 5, 6],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
        "classifier__subsample": [0.7, 0.8, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    # Tune probability threshold using out-of-fold probabilities on train set
    oof_probs = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thresholds = np.linspace(0.20, 0.70, 51)
    best_thresh, best_f1 = 0.50, 0.0
    for t in thresholds:
        score = f1_score(y_train, (oof_probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_thresh = float(score), float(t)

    # Evaluate on hold-out test set
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= best_thresh).astype(int)

    cm = confusion_matrix(y_test, test_preds)
    report = classification_report(y_test, test_preds, output_dict=True, zero_division=0)
    roc_auc = float(roc_auc_score(y_test, test_probs))
    pr_auc = float(average_precision_score(y_test, test_probs))

    metrics = {
        "model_version": "v3.0",
        "model_type": "XGBoost (scale_pos_weight + tuned threshold)",
        "scale_pos_weight": round(scale_pos_weight, 4),
        "best_params": search.best_params_,
        "cv_best_roc_auc": round(float(search.best_score_), 4),
        "optimal_threshold": round(best_thresh, 2),
        "test_roc_auc": round(roc_auc, 4),
        "test_pr_auc": round(pr_auc, 4),
        "test_accuracy": round(float(report["accuracy"]), 4),
        "delayed_precision": round(float(report["1"]["precision"]), 4),
        "delayed_recall": round(float(report["1"]["recall"]), 4),
        "delayed_f1": round(float(report["1"]["f1-score"]), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }

    with open(OUTPUT_DIR / "core_model_metrics_v3.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump({"model": best_model, "threshold": best_thresh}, MODEL_DIR / "core_model_v3.joblib")

    # Plot PR Curve & Confusion Matrix
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    plt.figure(figsize=(6, 4.5), dpi=300)
    plt.plot(rec, prec, label=f"XGBoost v3.0 (PR-AUC = {pr_auc:.3f})")
    plt.xlabel("Recall (Delayed)")
    plt.ylabel("Precision (Delayed)")
    plt.title(f"Precision-Recall Curve (Best Threshold = {best_thresh:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pr_curve_and_threshold.png")
    plt.close()

    plt.figure(figsize=(5, 4), dpi=300)
    plt.imshow(cm, cmap="Blues")
    plt.title(f"XGBoost v3.0 Confusion Matrix (thresh={best_thresh:.2f})")
    plt.xticks([0, 1], ["On-Time (0)", "Delayed (1)"])
    plt.yticks([0, 1], ["On-Time (0)", "Delayed (1)"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "core_confusion_matrix_v3.png")
    plt.close()

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    from src.tune_core_model import main as _run

    _run()
