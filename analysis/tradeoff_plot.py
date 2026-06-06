"""Phase 6: Privacy-Utility Tradeoff Plots"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

os.makedirs("results/plots", exist_ok=True)


def main():
    df = pd.read_csv("results/metrics/phase5_evaluation.csv")

    # Separate baseline and DP models
    baseline = df[df["model"].str.contains("Baseline", case=False)].iloc[0]
    dp = df[~df["model"].str.contains("Baseline", case=False)].copy()

    # Convert epsilon to numeric (inf stays inf)
    def to_num(x):
        try:
            return float(x)
        except:
            return float("inf")

    dp["eps_num"] = dp["epsilon"].apply(to_num)
    dp = dp[dp["eps_num"] != float("inf")].sort_values("eps_num")

    # ── Plot 1: Accuracy vs Epsilon ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(dp["eps_num"], dp["tstr_acc"], marker="o", linewidth=2,
            color="#2196F3", markersize=8, label="DP-GAN models")
    ax.axhline(y=baseline["tstr_acc"], color="#F44336", linestyle="--",
               linewidth=2, label=f"Baseline CTGAN (no DP) = {baseline['tstr_acc']:.3f}")

    for _, row in dp.iterrows():
        ax.annotate(f"σ={row['model'].replace('σ=','')}\nε={row['eps_num']:.1f}",
                    (row["eps_num"], row["tstr_acc"]),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=8, color="#333")

    ax.set_xlabel("Epsilon ε  (lower = stronger privacy)", fontsize=12)
    ax.set_ylabel("TSTR Accuracy  (higher = better utility)", fontsize=12)
    ax.set_title("Privacy vs Utility (TSTR Accuracy)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.invert_xaxis()   # left = strong privacy, right = weak privacy
    ax.set_xlim(ax.get_xlim()[0] * 1.1, -5)
    plt.tight_layout()
    plt.savefig("results/plots/privacy_vs_accuracy.png", dpi=150)
    plt.close()
    print("  Saved: privacy_vs_accuracy.png")

    # ── Plot 2: Correlation vs Epsilon ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(dp["eps_num"], dp["correlation"], marker="s", linewidth=2,
            color="#4CAF50", markersize=8, label="DP-GAN models")
    ax.axhline(y=baseline["correlation"], color="#FF9800", linestyle="--",
               linewidth=2, label=f"Baseline CTGAN (no DP) = {baseline['correlation']:.3f}")

    for _, row in dp.iterrows():
        ax.annotate(f"σ={row['model'].replace('σ=','')}\nε={row['eps_num']:.1f}",
                    (row["eps_num"], row["correlation"]),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=8, color="#333")

    ax.set_xlabel("Epsilon ε  (lower = stronger privacy)", fontsize=12)
    ax.set_ylabel("Correlation Score  (higher = better quality)", fontsize=12)
    ax.set_title("Privacy vs Data Quality (Correlation)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig("results/plots/privacy_vs_correlation.png", dpi=150)
    plt.close()
    print("  Saved: privacy_vs_correlation.png")

    # ── Plot 3: Combined dashboard ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, metric, label, color in [
        (axes[0], "tstr_acc",    "TSTR Accuracy",    "#2196F3"),
        (axes[1], "correlation", "Correlation Score", "#4CAF50"),
    ]:
        ax.plot(dp["eps_num"], dp[metric], marker="o", linewidth=2,
                color=color, markersize=8)
        ax.axhline(y=baseline[metric], color="#F44336", linestyle="--",
                   linewidth=1.5, label=f"Baseline = {baseline[metric]:.3f}")
        ax.set_xlabel("Epsilon ε", fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f"Privacy vs {label}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        ax.invert_xaxis()

        for _, row in dp.iterrows():
            ax.annotate(f"ε={row['eps_num']:.1f}",
                        (row["eps_num"], row[metric]),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8)

    fig.suptitle("Privacy–Utility Tradeoff Analysis\n(DP-GAN on UCI Heart Disease Dataset)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/plots/privacy_utility_dashboard.png", dpi=150)
    plt.close()
    print("  Saved: privacy_utility_dashboard.png")

    # ── Print summary ──────────────────────────────────────────────────────
    print("\n  Summary:")
    print(f"  {'Model':<12} {'Epsilon':<10} {'TSTR Acc':<12} {'Correlation'}")
    print(f"  {'-'*48}")
    print(f"  {'Baseline':<12} {'N/A':<10} {baseline['tstr_acc']:<12} {baseline['correlation']}")
    for _, row in dp.iterrows():
        print(f"  {row['model']:<12} {row['eps_num']:<10.2f} {row['tstr_acc']:<12} {row['correlation']}")


if __name__ == "__main__":
    print("\n" + "="*55)
    print("PHASE 6: PRIVACY-UTILITY TRADEOFF PLOTS")
    print("="*55)
    main()
    print("\nAll plots saved to results/plots/")
    print("="*55 + "\n")
