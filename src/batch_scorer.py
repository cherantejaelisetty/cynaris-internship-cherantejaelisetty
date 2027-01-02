import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import get_features_and_target, load_and_merge_data

MODEL_PATH = Path("models/core_model_v3.joblib")
OUTPUT_DIR = Path("outputs/week3")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    threshold = float(bundle["threshold"])

    df = load_and_merge_data()
    batch_df = df.sample(n=1000, replace=True, random_state=42).reset_index(drop=True)
    X_batch, _ = get_features_and_target(batch_df)

    # Feature engineering & preprocessing run inside the loaded sklearn Pipeline
    start_time = time.perf_counter()
    probs = model.predict_proba(X_batch)[:, 1]
    preds = (probs >= threshold).astype(int)
    elapsed_sec = time.perf_counter() - start_time

    scored_df = (
        batch_df[["shipment_id"]].copy()
        if "shipment_id" in batch_df.columns
        else pd.DataFrame(index=batch_df.index)
    )
    scored_df["delay_probability"] = np.round(probs, 4)
    scored_df["predicted_delayed"] = preds
    scored_df.to_csv(OUTPUT_DIR / "batch_predictions_1000.csv", index=False)

    benchmark = {
        "rows_scored": len(X_batch),
        "elapsed_seconds": round(elapsed_sec, 4),
        "target_under_seconds": 30.0,
        "passed_sla": bool(elapsed_sec < 30.0),
        "threshold_used": round(threshold, 2),
        "predicted_delayed_count": int(preds.sum()),
        "predicted_on_time_count": int((preds == 0).sum()),
    }
    with open(OUTPUT_DIR / "batch_scoring_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    fi_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
        .iloc[::-1]
    )

    plt.figure(figsize=(8, 6), dpi=300)
    plt.barh(fi_df["feature"], fi_df["importance"], color="#1f77b4")
    plt.xlabel("XGBoost Feature Importance (Gain)")
    plt.title("Top 15 Feature Importances — Tuned XGBoost v3.0")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "core_feature_importance_v3.png")
    plt.close()

    print("=== BATCH SCORING BENCHMARK ===")
    print(json.dumps(benchmark, indent=2))
    print("\n=== TOP 5 FEATURES ===")
    for _, row in fi_df.iloc[::-1].head(5).iterrows():
        print(f"- {row['feature']}: {row['importance']:.4f}")


if __name__ == "__main__":
    main()
