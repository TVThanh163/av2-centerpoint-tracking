#!/usr/bin/env python3
"""Generate 300 DPI PNG and vector PDF charts for the ROB 535 Group 7 poster."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def configure_poster_style():
    """Set clean, high-contrast typography and spine styling suited for 36x48 posters."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.1,
        "savefig.dpi": 300,
    })


def plot_recall_diagnostics(out_dir: Path):
    """Figure 1: Detection recall across radial distance and LiDAR point-density bins."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    fig.patch.set_facecolor("white")

    # --- Panel A: Radial Distance Strata ---
    range_labels = ["0–15 m\n(Near Field)", "15–30 m\n(Optimal Zone)", "30–50 m\n(Far Field)"]
    range_recalls = [21.9, 30.6, 10.7]
    range_gt = ["GT: 425k", "GT: 795k", "GT: 1.08M\n(46.9% of GT)"]
    range_colors = ["#5B84B1", "#00274C", "#8FAADC"]  # Highlight peak mid-range bin

    bars1 = ax1.bar(
        range_labels, range_recalls, width=0.52,
        color=range_colors, edgecolor="#1A1A1A", linewidth=1.0, zorder=3
    )
    ax1.set_title("(a) Recall by Radial Distance from Ego", pad=12, color="#111111")
    ax1.set_ylabel("Detection Recall at Threshold ~0.3 (%)")
    ax1.set_ylim(0, 39)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#888888", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, rec, gt_txt in zip(bars1, range_recalls, range_gt):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax1.text(
            cx, rec + 0.8, f"{rec:.1f}%",
            ha="center", va="bottom", fontsize=12.5, fontweight="bold", color="#111111"
        )
        ax1.text(
            cx, rec + 3.4, gt_txt,
            ha="center", va="bottom", fontsize=9.5, color="#444444"
        )

    # --- Panel B: LiDAR Point-Density Strata ---
    pts_labels = ["1–5 pts\n(Ultra-Sparse)", "6–20 pts\n(Sparse)", ">20 pts\n(Dense)"]
    pts_recalls = [3.8, 8.7, 23.6]
    pts_gt = ["GT: 260k", "GT: 253k", "GT: 1.79M\n(6.2× vs. 1–5 pts)"]
    pts_colors = ["#A3C1AD", "#4E9A8E", "#116466"]  # Highlight dense bin

    bars2 = ax2.bar(
        pts_labels, pts_recalls, width=0.52,
        color=pts_colors, edgecolor="#1A1A1A", linewidth=1.0, zorder=3
    )
    ax2.set_title("(b) Recall by Interior LiDAR Point Count", pad=12, color="#111111")
    ax2.set_ylim(0, 39)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#888888", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, rec, gt_txt in zip(bars2, pts_recalls, pts_gt):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax2.text(
            cx, rec + 0.8, f"{rec:.1f}%",
            ha="center", va="bottom", fontsize=12.5, fontweight="bold", color="#111111"
        )
        ax2.text(
            cx, rec + 3.4, gt_txt,
            ha="center", va="bottom", fontsize=9.5, color="#444444"
        )

    # Overall recall reference line across both panels
    for ax in (ax1, ax2):
        ax.axhline(19.7, color="#B03A2E", linestyle=":", linewidth=1.4, zorder=4)
    ax2.text(
        0.03, 20.4, "Overall Mean Recall: 19.7%",
        color="#B03A2E", fontsize=10, fontweight="bold"
    )

    plt.tight_layout(w_pad=2.5)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"poster_fig1_recall_diagnostics.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_max_age_ablation(out_dir: Path):
    """Figure 2: Post-occlusion vs. short-gap ID-switch trade-off across max_age = 3, 5, 10."""
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    fig.patch.set_facecolor("white")

    x_labels = [
        "max_age = 3\n(0.3 s, Baseline)",
        "max_age = 5\n(0.5 s)",
        "max_age = 10\n(1.0 s)",
    ]
    post_occ = np.array([16987, 14056, 11756])
    short_gap = np.array([11405, 11751, 12650])
    total_ids = post_occ + short_gap
    car_amota = ["6.05%", "6.13%", "6.18%"]

    post_deltas = ["Baseline", "-17.3%", "-30.8%"]
    short_deltas = ["Baseline", "+3.0%", "+10.9%"]
    total_deltas = ["", " (-9.1%)", " (-14.0%)"]

    x = np.arange(len(x_labels))
    width = 0.34

    bars_post = ax.bar(
        x - width / 2, post_occ, width=width,
        label="Post-Occlusion Re-ID Switches (>3 frames / >0.3 s)",
        color="#00274C", edgecolor="#1A1A1A", linewidth=1.0, zorder=3
    )
    bars_short = ax.bar(
        x + width / 2, short_gap, width=width,
        label="Short-Gap Association Switches (≤3 frames / ≤0.3 s)",
        color="#E07A5F", edgecolor="#1A1A1A", linewidth=1.0, zorder=3
    )

    ax.set_title("Tracker Persistence Ablation: Occlusion Recovery vs. Velocity Drift", pad=14, color="#111111")
    ax.set_ylabel("Lost-Target Identity Switches (Count)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontweight="bold")
    ax.set_ylim(0, 22200)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#888888", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotate Post-Occlusion bars
    for bar, val, delta in zip(bars_post, post_occ, post_deltas):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax.text(
            cx, val + 320, f"{val:,}",
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#00274C"
        )
        if delta != "Baseline":
            ax.text(
                cx, val + 1250, delta,
                ha="center", va="bottom", fontsize=10, fontweight="bold", color="#116466"
            )

    # Annotate Short-Gap bars
    for bar, val, delta in zip(bars_short, short_gap, short_deltas):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax.text(
            cx, val + 320, f"{val:,}",
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#B03A2E"
        )
        if delta != "Baseline":
            ax.text(
                cx, val + 1250, delta,
                ha="center", va="bottom", fontsize=10, fontweight="bold", color="#B03A2E"
            )

    # Top summary pill boxes showing Total IDS & Car AMOTA per configuration
    for idx, (tot, t_del, amota) in enumerate(zip(total_ids, total_deltas, car_amota)):
        ax.text(
            x[idx], 19700,
            f"Total IDS: {tot:,}{t_del}\nCar AMOTA: {amota}",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1A1A1A",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F7", edgecolor="#BBBBBB", lw=1.0)
        )

    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"poster_fig2_max_age_ablation.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    configure_poster_style()
    repo_fig_dir = Path(__file__).resolve().parents[1] / "results" / "poster_figures"
    out_dir = repo_fig_dir if repo_fig_dir.parent.exists() else Path("poster_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_recall_diagnostics(out_dir)
    plot_max_age_ablation(out_dir)
    print(f"Saved 300 DPI PNG and vector PDF poster charts to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
