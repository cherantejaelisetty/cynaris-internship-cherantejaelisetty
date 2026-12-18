from pathlib import Path
import pandas as pd


LEAKAGE_AND_ID_COLS = [
    "shipment_id",
    "actual_days",
    "on_time",
    "damage_reported",
]

TARGET_COL = "label_delayed"


def load_and_merge_data(
    shipments_path: Path = Path("data/aiml_shipments.csv"),
    routes_path: Path = Path("data/aiml_route_efficiency.csv"),
) -> pd.DataFrame:
    """Load shipments and route efficiency datasets, aggregate route metrics, and merge cleanly."""
    shipments = pd.read_csv(shipments_path)
    routes = pd.read_csv(routes_path)

    initial_rows = len(shipments)

    # Aggregate route_efficiency by route_id to prevent one-to-many row duplication
    route_agg = (
        routes.groupby("route_id", as_index=False)
        .agg(
            total_vehicles=("total_vehicles", "mean"),
            avg_load_pct=("avg_load_pct", "mean"),
            avg_speed_kmh=("avg_speed_kmh", "mean"),
            fuel_efficiency_kmpl=("fuel_efficiency_kmpl", "mean"),
            toll_cost_inr=("toll_cost_inr", "mean"),
            breakdown_incidents=("breakdown_incidents", "sum"),
            avg_delivery_time_hrs=("avg_delivery_time_hrs", "mean"),
            customer_complaints=("customer_complaints", "sum"),
            on_time_rate_pct=("on_time_rate_pct", "mean"),
            optimisation_score=("optimisation_score", "mean"),
        )
    )

    merged = pd.merge(shipments, route_agg, on="route_id", how="left")

    # Integrity assertion: row count must remain identical to shipments
    assert len(merged) == initial_rows, (
        f"Merge row mismatch! Expected {initial_rows}, got {len(merged)}"
    )

    # Parse dispatch_date into safe calendar features
    dispatch_dt = pd.to_datetime(merged["dispatch_date"], errors="coerce")
    merged["dispatch_dayofweek"] = dispatch_dt.dt.dayofweek.fillna(-1).astype(int)
    merged["dispatch_month"] = dispatch_dt.dt.month.fillna(-1).astype(int)
    merged["is_weekend_dispatch"] = (merged["dispatch_dayofweek"] >= 5).astype(int)

    return merged


def get_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate clean predictive features X from binary target y without leakage."""
    cols_to_drop = [c for c in LEAKAGE_AND_ID_COLS + [TARGET_COL, "dispatch_date"] if c in df.columns]
    X = df.drop(columns=cols_to_drop)
    y = df[TARGET_COL].astype(int)
    return X, y


if __name__ == "__main__":
    df = load_and_merge_data()
    X, y = get_features_and_target(df)
    print(f"Merged dataset shape: {df.shape}")
    print(f"Feature matrix X shape: {X.shape}")
    print(f"Unmatched route_id rows (null avg_load_pct): {df['avg_load_pct'].isnull().sum()}")
    print(f"\nTarget distribution ({TARGET_COL}):\n{y.value_counts(normalize=True).round(4)}")
    print(f"\nFinal feature columns ({len(X.columns)}):\n{list(X.columns)}")
