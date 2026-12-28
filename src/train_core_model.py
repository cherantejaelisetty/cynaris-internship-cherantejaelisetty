from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src.data_loader import get_features_and_target, load_and_merge_data
from src.preprocessing import build_preprocessor

MODELS_DIR = Path("models")
OUTPUT_DIR = Path("outputs/week2")
BASELINE_METRICS_PATH = Path("outputs/baseline/baseline_metrics.json")
ACCEPTANCE_ACCURACY_TARGET = 0.78


def add_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add domain-engineered logistics ratio features inside the sklearn Pipeline."""
    df = X.copy()
    df["density_kg_per_cbm"] = df["weight_kg"] / df["volume_cbm"].clip(lower=1e-6)
    df["cost_per_km"] = df["cost_inr"] / df["distance_km"].clip(lower=1e-6)
    df["cost_per_kg"] = df["cost_inr"] / df["weight_kg"].clip(lower=1e-6)
    df["distance_per_promised_day"] = df["distance_km"] / df["promised_days"].clip(lower=1e-6)
    return df


def build_candidate_models() -> dict[str, object]:
    """Return candidate classifiers to benchmark via stratified cross-validation."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss",
        ),
    }


def save_confusion_matrix(y_true: pd.Series, y_pred, model_name: str, out_path: Path) -> None:
    """Save a 300 DPI confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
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
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_feature_importance(pipeline: Pipeline, model_name: str, out_path: Path, top_n: int = 15) -> None:
    """Save a 300 DPI horizontal bar chart of top feature importances."""
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pd.Series(classifier.feature_importances_, index=feature_names)
    top_features = importances.sort_values(ascending=False).head(top_n).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    top_features.plot(kind="barh", color="#2563eb", ax=ax)
    ax.set_title(f"{model_name} — Top {top_n} Feature Importances", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Transformed Feature")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def train_and_evaluate() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_merge_data()
    X, y = get_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    feature_engineer = FunctionTransformer(add_domain_features, validate=False)
    X_train_engineered = add_domain_features(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = build_candidate_models()
    cv_results: list[dict[str, float | str]] = []
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_cv_score = -1.0

    print("=== 5-FOLD STRATIFIED CV BENCHMARK ===")
    for name, classifier in candidates.items():
        preprocessor = build_preprocessor(X_train_engineered)
        pipeline = Pipeline(
            steps=[
                ("feature_engineering", feature_engineer),
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "roc_auc": "roc_auc", "f1": "f1"},
        )
        mean_acc = float(scores["test_accuracy"].mean())
        mean_auc = float(scores["test_roc_auc"].mean())
        mean_f1 = float(scores["test_f1"].mean())
        cv_results.append(
            {
                "model": name,
                "cv_accuracy_mean": round(mean_acc, 4),
                "cv_roc_auc_mean": round(mean_auc, 4),
                "cv_f1_mean": round(mean_f1, 4),
            }
        )
        print(f"{name:18s} | cv_acc={mean_acc:.4f} | cv_roc_auc={mean_auc:.4f} | cv_f1={mean_f1:.4f}")

        if mean_auc > best_cv_score:
            best_cv_score = mean_auc
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    test_accuracy = float(accuracy_score(y_test, y_pred))
    baseline_cv_roc_auc = None
    if BASELINE_METRICS_PATH.exists():
        with open(BASELINE_METRICS_PATH, "r", encoding="utf-8") as f:
            baseline_cv_roc_auc = json.load(f).get("cv_roc_auc_mean")

    metrics = {
        "best_model": best_name,
        "baseline_cv_roc_auc": baseline_cv_roc_auc,
        "best_cv_roc_auc": round(best_cv_score, 4),
        "acceptance_target_accuracy": ACCEPTANCE_ACCURACY_TARGET,
        "meets_accuracy_target": test_accuracy >= ACCEPTANCE_ACCURACY_TARGET,
        "test_accuracy": round(test_accuracy, 4),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "cv_candidates": cv_results,
    }

    print(f"\n=== BEST MODEL EVALUATION (HOLD-OUT TEST SET: {best_name}) ===")
    for k, v in metrics.items():
        if k != "cv_candidates":
            print(f"{k}: {v}")
    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred, target_names=["On-Time (0)", "Delayed (1)"], zero_division=0))

    metrics_path = OUTPUT_DIR / "core_model_metrics_v2.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm_path = OUTPUT_DIR / "core_confusion_matrix.png"
    save_confusion_matrix(y_test, y_pred, best_name, cm_path)

    fi_path = OUTPUT_DIR / "core_feature_importance.png"
    save_feature_importance(best_pipeline, best_name, fi_path)

    model_path = MODELS_DIR / "core_model.joblib"
    joblib.dump(best_pipeline, model_path)

    print("\nSaved artifacts:")
    print(f"- Model: {model_path}")
    print(f"- Metrics: {metrics_path}")
    print(f"- Confusion Matrix: {cm_path}")
    print(f"- Feature Importance: {fi_path}")


if __name__ == "__main__":
    # Import via package path so FunctionTransformer pickles under src.train_core_model
    from src.train_core_model import train_and_evaluate as _run

    _run()
