from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import get_features_and_target, load_and_merge_data
from src.preprocessing import build_preprocessor

MODELS_DIR = Path("models")
OUTPUT_DIR = Path("outputs/baseline")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def train_and_evaluate() -> None:
    df = load_and_merge_data()
    X, y = get_features_and_target(df)

    # Stratified split preserves the 29.22% delay class ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    # 5-fold stratified CV ROC-AUC on training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_roc_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")

    # Fit on full training split and evaluate on holdout test split
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "model": "LogisticRegression (balanced baseline)",
        "cv_roc_auc_mean": round(float(cv_roc_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_roc_auc.std()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    }

    print("=== BASELINE MODEL EVALUATION (TEST SET) ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred, target_names=["On-Time (0)", "Delayed (1)"]))

    # Save metrics JSON
    metrics_path = OUTPUT_DIR / "baseline_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save confusion matrix chart (300 DPI)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["On-Time (0)", "Delayed (1)"],
        yticklabels=["On-Time (0)", "Delayed (1)"],
        ax=ax,
    )
    ax.set_title("Baseline Logistic Regression — Confusion Matrix", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()
    cm_path = OUTPUT_DIR / "baseline_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # Save trained pipeline artifact
    model_path = MODELS_DIR / "baseline_logreg.joblib"
    joblib.dump(pipeline, model_path)

    print(f"\nSaved artifacts:")
    print(f"- Model: {model_path}")
    print(f"- Metrics: {metrics_path}")
    print(f"- Confusion Matrix: {cm_path}")


if __name__ == "__main__":
    train_and_evaluate()
