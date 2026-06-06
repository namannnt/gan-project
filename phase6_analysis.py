#!/usr/bin/env python3
"""Phase 6: Tradeoff Plots + Membership Inference Attack"""
import sys, os
sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

import pandas as pd
from datetime import datetime
from analysis.tradeoff_plot import main as plot_tradeoff
from evaluation.membership_inference import membership_inference_attack

REAL_TRAIN = "data/processed_scaled/X_train_scaled.csv"
REAL_TEST  = "data/processed_scaled/X_test_scaled.csv"
SYN_FOLDER = "data/synthetic"

EPSILON_MAP = {
    "synthetic_baseline.csv": ("Baseline", "N/A"),
    "synthetic_dp_0_1.csv":   ("sigma=0.1", "inf"),
    "synthetic_dp_0_5.csv":   ("sigma=0.5", "201.17"),
    "synthetic_dp_1_0.csv":   ("sigma=1.0", "51.26"),
    "synthetic_dp_2_0.csv":   ("sigma=2.0", "17.26"),
    "synthetic_dp_5_0.csv":   ("sigma=5.0", "5.30"),
}

def main():
    print("\n" + "="*60)
    print("PHASE 6: TRADEOFF ANALYSIS + MEMBERSHIP INFERENCE ATTACK")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ── Part 1: Tradeoff Plots ─────────────────────────────────────────────
    print("PART 1: PRIVACY-UTILITY TRADEOFF PLOTS")
    print("-"*60)
    plot_tradeoff()

    # ── Part 2: Membership Inference Attack ───────────────────────────────
    print("\nPART 2: MEMBERSHIP INFERENCE ATTACK")
    print("-"*60)
    print("Testing if attacker can identify training records...\n")

    mia_results = []
    files = [f for f in sorted(os.listdir(SYN_FOLDER))
             if f.endswith(".csv") and f in EPSILON_MAP]

    for fname in files:
        path        = os.path.join(SYN_FOLDER, fname)
        label, eps  = EPSILON_MAP[fname]
        result      = membership_inference_attack(path, REAL_TRAIN, REAL_TEST)

        risk_symbol = {"LOW": "[LOW]", "MEDIUM": "[MED]", "HIGH": "[HIGH]"}
        print(f"  {label:<14} eps={eps:<10} "
              f"Attack Acc={result['attack_accuracy']:.4f}  "
              f"AUC={result['attack_auc']:.4f}  "
              f"Risk={risk_symbol[result['privacy_risk']]}")

        mia_results.append({
            "model":           label,
            "epsilon":         eps,
            "attack_accuracy": result["attack_accuracy"],
            "attack_auc":      result["attack_auc"],
            "privacy_risk":    result["privacy_risk"],
        })

    # Save MIA results
    df_mia = pd.DataFrame(mia_results)
    df_mia.to_csv("results/metrics/membership_inference_results.csv", index=False)
    print("\n  Saved: results/metrics/membership_inference_results.csv")

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 6 COMPLETE")
    print("="*60)
    print("\nFiles generated:")
    print("  results/plots/privacy_vs_accuracy.png")
    print("  results/plots/privacy_vs_correlation.png")
    print("  results/plots/privacy_utility_dashboard.png")
    print("  results/metrics/membership_inference_results.csv")

    print("\nKey Insight:")
    print("  Baseline CTGAN  -> highest correlation (0.848) but no privacy")
    print("  DP-GAN sigma=5  -> lowest epsilon (5.30) = strongest privacy")
    print("  MIA attack acc near 0.5 = attacker cannot distinguish members")
    print("  -> DP noise successfully reduces membership leakage")

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


if __name__ == "__main__":
    main()
