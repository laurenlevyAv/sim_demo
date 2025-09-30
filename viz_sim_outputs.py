import os
import argparse
import math
from typing import Optional

import pandas as pd
import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as e:
    raise SystemExit("matplotlib is required for visualizations. Install with: pip install matplotlib") from e


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_outputs(indir: str):
    monthly = pd.read_csv(os.path.join(indir, "kpi_monthly.csv"))
    summary = pd.read_csv(os.path.join(indir, "kpi_summary.csv"))
    events_path = os.path.join(indir, "lead_time_events.csv")
    events = pd.read_csv(events_path) if os.path.exists(events_path) else None
    orders_path = os.path.join(indir, "orders.csv")
    orders = pd.read_csv(orders_path) if os.path.exists(orders_path) else None
    return monthly, summary, events, orders


def plot_summary_bars(summary: pd.DataFrame, outdir: str):
    # CSL
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(summary))
    ax.bar(x, summary["csl_mean"], color="#4C78A8")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["legal_entity"].astype(str))
    ax.set_ylim(0, 1)
    ax.set_ylabel("CSL (mean)")
    ax.set_title("Cycle Service Level by Entity")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "summary_bar_csl.png"), dpi=150)
    plt.close(fig)

    # Fill rate
    if "fill_rate_mean" in summary.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(len(summary))
        ax.bar(x, summary["fill_rate_mean"], color="#72B7B2")
        ax.set_xticks(x)
        ax.set_xticklabels(summary["legal_entity"].astype(str))
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fill Rate (mean)")
        ax.set_title("In-Month Fill Rate by Entity")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "summary_bar_fillrate.png"), dpi=150)
        plt.close(fig)

    # On-time rate
    if "on_time_mean" in summary.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(len(summary))
        vals = summary["on_time_mean"].clip(lower=0, upper=1)
        ax.bar(x, vals, color="#E45756")
        ax.set_xticks(x)
        ax.set_xticklabels(summary["legal_entity"].astype(str))
        ax.set_ylim(0, 1)
        ax.set_ylabel("On-time (<=6m)")
        ax.set_title("On-time Fulfillment Rate by Entity")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "summary_bar_ontime.png"), dpi=150)
        plt.close(fig)

    # Mean lead time
    if "mean_lead_time" in summary.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(len(summary))
        vals = summary["mean_lead_time"].astype(float)
        ax.bar(x, vals, color="#F58518")
        ax.set_xticks(x)
        ax.set_xticklabels(summary["legal_entity"].astype(str))
        ax.set_ylabel("Mean Lead Time (months)")
        ax.set_title("Average Fulfillment Lead Time by Entity")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "summary_bar_mean_lead_time.png"), dpi=150)
        plt.close(fig)


def plot_time_series(monthly: pd.DataFrame, outdir: str):
    # Aggregate across replications
    agg = monthly.groupby(["legal_entity", "month"]).agg(
        in_month_fill_rate=("in_month_fill_rate", "mean"),
        backlog_eom=("backlog_eom", "mean"),
        backlog_over_6m=("backlog_over_6m", "mean"),
        on_hand_eom=("on_hand_eom", "mean"),
        below_ss=("below_ss", "mean"),
        dos_days=("dos_days", "mean"),
    ).reset_index()

    for le, g in agg.groupby("legal_entity"):
        # Fill rate
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(g["month"], g["in_month_fill_rate"], marker="o", color="#4C78A8", label="In-month fill rate")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Month")
        ax.set_ylabel("Fill Rate")
        ax.set_title(f"In-Month Fill Rate: {le}")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"fillrate_time_series_{le}.png"), dpi=150)
        plt.close(fig)

        # Backlog (total and >6m)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(g["month"], g["backlog_eom"], marker="o", label="Backlog EOM", color="#E45756")
        ax.plot(g["month"], g["backlog_over_6m"], marker="s", label=">6m", color="#72B7B2")
        ax.set_xlabel("Month")
        ax.set_ylabel("Units")
        ax.set_title(f"Backlog Over Time: {le}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"backlog_time_series_{le}.png"), dpi=150)
        plt.close(fig)

        # On-hand and SS compliance proxy (below_ss share)
        fig, ax1 = plt.subplots(figsize=(7, 3.5))
        ax1.plot(g["month"], g["on_hand_eom"], marker="o", color="#54A24B", label="On-hand EOM")
        ax1.set_xlabel("Month")
        ax1.set_ylabel("On-hand EOM (units)")
        ax2 = ax1.twinx()
        ax2.plot(g["month"], g["below_ss"], marker="x", color="#B279A2", label="Share below SS")
        ax2.set_ylabel("Share below SS")
        ax1.set_title(f"On-hand and SS Compliance: {le}")
        ax1.legend(loc="upper left")
        ax2.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"onhand_ss_time_series_{le}.png"), dpi=150)
        plt.close(fig)

    # Heatmap of fill rate by entity x month
    entities = sorted(agg["legal_entity"].unique())
    months = sorted(agg["month"].unique())
    mat = (
        agg.pivot(index="legal_entity", columns="month", values="in_month_fill_rate")
        .reindex(index=entities, columns=months)
        .values
    )
    fig, ax = plt.subplots(figsize=(max(6, len(months) * 0.6), max(3, len(entities) * 0.5)))
    im = ax.imshow(mat, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_yticks(np.arange(len(entities)))
    ax.set_yticklabels(entities)
    ax.set_xticks(np.arange(len(months)))
    ax.set_xticklabels(months)
    ax.set_xlabel("Month")
    ax.set_ylabel("Entity")
    ax.set_title("In-Month Fill Rate Heatmap")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fill Rate")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fillrate_heatmap.png"), dpi=150)
    plt.close(fig)


def plot_lead_time_hist(events: Optional[pd.DataFrame], outdir: str):
    if events is None or events.empty:
        return
    for le, g in events.groupby("legal_entity"):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        data = g["lead_time_months"].astype(float).values
        weights = g["qty"].astype(float).values
        bins = np.arange(0, math.ceil(max(1.0, data.max())) + 1.5) - 0.5
        ax.hist(data, bins=bins, weights=weights, color="#F58518", edgecolor="black")
        ax.axvline(6, color="#4C78A8", linestyle="--", linewidth=1.5, label="On-time threshold (6m)")
        ax.set_xlabel("Lead Time (months)")
        ax.set_ylabel("Fulfilled Qty (weighted)")
        ax.set_title(f"Lead Time Distribution: {le}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"lead_time_hist_{le}.png"), dpi=150)
        plt.close(fig)


def plot_orders(orders: Optional[pd.DataFrame], outdir: str):
    if orders is None or orders.empty:
        return

    # Mean DP order units per site per month across replications
    agg = (
        orders.groupby(["site", "month"], as_index=False)["dp_order_units"].mean()
    )

    for site, g in agg.groupby("site"):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(g["month"], g["dp_order_units"], color="#4C78A8")
        ax.set_xlabel("Month")
        ax.set_ylabel("DP Order Units (mean)")
        ax.set_title(f"DP Orders per Site: {site}")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"orders_time_series_{site}.png"), dpi=150)
        plt.close(fig)

    # Stacked area by site across months (mean)
    pivot = agg.pivot(index="month", columns="site", values="dp_order_units").fillna(0.0)
    fig, ax = plt.subplots(figsize=(8, 4))
    pivot.plot.area(ax=ax, cmap="tab20c")
    ax.set_xlabel("Month")
    ax.set_ylabel("DP Order Units (mean)")
    ax.set_title("DP Orders by Site (Mean across replications)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "orders_area_by_site.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize simulation outputs")
    parser.add_argument("--in", dest="indir", default="outputs", help="Input folder containing CSV outputs")
    parser.add_argument("--out", dest="outdir", default="outputs/figs", help="Folder to write figures")
    args = parser.parse_args()

    _ensure_dir(args.outdir)
    monthly, summary, events, orders = load_outputs(args.indir)

    plot_summary_bars(summary, args.outdir)
    plot_time_series(monthly, args.outdir)
    plot_lead_time_hist(events, args.outdir)
    plot_orders(orders, args.outdir)

    print(f"Wrote figures to: {args.outdir}")


if __name__ == "__main__":
    main()
