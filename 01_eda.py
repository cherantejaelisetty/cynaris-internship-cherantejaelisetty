from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_loader import load_and_merge_data, TARGET_COL

OUTPUT_DIR = Path("outputs/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


def run_eda() -> None:
    df = load_and_merge_data()

    print("=== DATASET SUMMARY STATS ===")
    print(f"Total Shipments: {len(df)}")
    print(f"Delayed Shipments: {df[TARGET_COL].sum()} ({df[TARGET_COL].mean() * 100:.2f}%)")
    print(f"On-Time Shipments: {(df[TARGET_COL] == 0).sum()} ({(df[TARGET_COL] == 0).mean() * 100:.2f}%)")

    print("\n=== DELAY RATE BY TRANSPORT MODE ===")
    mode_summary = (
        df.groupby("mode")[TARGET_COL]
        .agg(total_shipments="count", delayed_count="sum", delay_rate="mean")
        .sort_values("delay_rate", ascending=False)
    )
    mode_summary["delay_rate_pct"] = (mode_summary["delay_rate"] * 100).round(2)
    print(mode_summary[["total_shipments", "delayed_count", "delay_rate_pct"]])

    print("\n=== DELAY RATE BY VEHICLE TYPE ===")
    veh_summary = (
        df.groupby("vehicle_type")[TARGET_COL]
        .agg(total_shipments="count", delayed_count="sum", delay_rate="mean")
        .sort_values("delay_rate", ascending=False)
    )
    veh_summary["delay_rate_pct"] = (veh_summary["delay_rate"] * 100).round(2)
    print(veh_summary[["total_shipments", "delayed_count", "delay_rate_pct"]])

    print("\n=== NUMERIC FEATURE SUMMARY (ON-TIME VS DELAYED) ===")
    num_compare = df.groupby(TARGET_COL)[
        ["distance_km", "weight_kg", "promised_days", "avg_load_pct", "breakdown_incidents", "optimisation_score"]
    ].mean().round(2)
    print(num_compare)

    # Chart 1: Delay Rate by Transport Mode & Vehicle Type
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    sns.barplot(
        data=df,
        x="mode",
        y=TARGET_COL,
        estimator=lambda x: sum(x) / len(x) * 100,
        errorbar=None,
        ax=axes[0],
        hue="mode",
        legend=False,
    )
    axes[0].set_title("Shipment Delay Rate by Transport Mode (%)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Transport Mode")
    axes[0].set_ylabel("Delay Rate (%)")
    axes[0].set_ylim(0, 100)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f%%", padding=3)

    sns.barplot(
        data=df,
        x="vehicle_type",
        y=TARGET_COL,
        estimator=lambda x: sum(x) / len(x) * 100,
        errorbar=None,
        ax=axes[1],
        hue="vehicle_type",
        legend=False,
    )
    axes[1].set_title("Shipment Delay Rate by Vehicle Type (%)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Vehicle Type")
    axes[1].set_ylabel("Delay Rate (%)")
    axes[1].set_ylim(0, 100)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f%%", padding=3)

    plt.tight_layout()
    chart1_path = OUTPUT_DIR / "delay_by_mode_and_vehicle.png"
    plt.savefig(chart1_path, dpi=300)
    plt.close()

    # Chart 2: Route Optimisation Score & Distance Distribution by Delay Status
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    sns.boxplot(data=df, x=TARGET_COL, y="optimisation_score", ax=axes[0], hue=TARGET_COL, legend=False)
    axes[0].set_title("Route Optimisation Score vs. Delay Status", fontsize=12, fontweight="bold")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["On-Time (0)", "Delayed (1)"])
    axes[0].set_xlabel("Shipment Status")
    axes[0].set_ylabel("Route Optimisation Score")

    sns.boxplot(data=df, x=TARGET_COL, y="distance_km", ax=axes[1], hue=TARGET_COL, legend=False)
    axes[1].set_title("Shipment Distance (km) vs. Delay Status", fontsize=12, fontweight="bold")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["On-Time (0)", "Delayed (1)"])
    axes[1].set_xlabel("Shipment Status")
    axes[1].set_ylabel("Distance (km)")

    plt.tight_layout()
    chart2_path = OUTPUT_DIR / "numerical_drivers_boxplot.png"
    plt.savefig(chart2_path, dpi=300)
    plt.close()

    print(f"\nSaved EDA charts cleanly to:\n- {chart1_path}\n- {chart2_path}")


if __name__ == "__main__":
    run_eda()
