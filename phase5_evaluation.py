#!/usr/bin/env python3
"""
PHASE 5: Research-Grade Evaluation
- TRTR baseline
- TSTR + utility ratio
- KS Test, JS Divergence, Wasserstein Distance
- Correlation preservation
- Membership Inference Attack
"""
import sys, os
sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

import pandas as pd
import numpy as np
from datetime import datetime
from evaluation.metrics import (
    trtr_baseline, tstr_evaluation, statistical_similarity,
    correlation_score, membership_inference_attack, TRTR_ACC, TRTR_AUC
)

REAL_TRAIN  = "data/processed_scaled/X_train_scaled.csv"
REAL_TEST_X = "data/processed_scaled/X_test_scaled.csv"
REAL_TEST_Y = "data/processed_scaled/y_test.csv"
REAL_TRAIN_Y = "data/processed_scaled/y_train.csv"
SYN_FOLDER  = "data/synthetic"

MODELS = {
    "synthetic_baseline.csv": ("Baseline CTGAN", "N/A (no DP)"),
    "synthetic_dp_0_5.csv":   ("DP-GAN sigma=0.5", "86.37"),
    "synthetic_dp_1_0.csv":   ("DP-GAN sigma=1.0", "11.36"),
    "synthetic_dp_2_0.csv":   ("DP-GAN sigma=2.0", "3.87"),
    "synthetic_dp_5_0.csv":   ("DP-GAN sigma=5.0", "1.30"),
}


def main():
    print("\n" + "="*70)
    print("PHASE 5: RESEARCH-GRADE EVALUATION")
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # TRTR Baseline
    print("TRTR BASELINE (Train Real, Test Real)")
    print("-"*70)
    print(f"  Accuracy : {TRTR_ACC}  |  AUC: {TRTR_AUC}")
    print(f"  (This is the upper bound for utility)\n")

    results = []

    for fname, (label, eps) in MODELS.items():
        path = os.path.join(SYN_FOLDER, fname)
        if not os.path.exists(path):
            print(f"  SKIP: {fname} not found")
            continue

        print(f"\n{'='*70}")
        print(f"  Model   : {label}")
        print(f"  Epsilon : {eps}")
        print(f"{'='*70}")

        # 1. TSTR
        tstr = tstr_evaluation(path, REAL_TEST_X, REAL_TEST_Y)
        if tstr.get("error"):
            print(f"  TSTR    : {tstr['error']}")
        else:
            print(f"  TSTR Accuracy    : {tstr['accuracy']}  "
                  f"(Utility Ratio: {tstr['utility_ratio_acc']} vs TRTR={TRTR_ACC})")
            print(f"  TSTR AUC         : {tstr['auc']}")

        # 2. Statistical Similarity
        stats = statistical_similarity(REAL_TRAIN, path)
        print(f"  KS Similar       : {stats['ks_similar_pct']}% features")
        print(f"  Mean JS Divergence: {stats['mean_jsd']}  (0=identical, 1=max diff)")
        print(f"  Mean Wasserstein  : {stats['mean_wasserstein']}  (lower=better)")

        # 3. Correlation
        corr = correlation_score(REAL_TRAIN, path)
        print(f"  Correlation Score : {corr}  (1=perfect)")

        # 4. MIA
        print(f"  Running MIA...")
        mia = membership_inference_attack(path, REAL_TRAIN, REAL_TEST_X)
        print(f"  MIA Attack Acc    : {mia['attack_accuracy']}  "
              f"(0.5=perfect privacy, 1.0=full leak)")
        print(f"  MIA Leakage Score : {mia['leakage_score']}  Risk: {mia['privacy_risk']}")

        results.append({
            "model":            label,
            "epsilon":          eps,
            "tstr_acc":         tstr.get("accuracy"),
            "tstr_auc":         tstr.get("auc"),
            "utility_ratio":    tstr.get("utility_ratio_acc"),
            "ks_similar_pct":   stats["ks_similar_pct"],
            "mean_jsd":         stats["mean_jsd"],
            "mean_wasserstein": stats["mean_wasserstein"],
            "correlation":      corr,
            "mia_acc":          mia["attack_accuracy"],
            "mia_leakage":      mia["leakage_score"],
            "privacy_risk":     mia["privacy_risk"],
        })

    # Summary Table
    print("\n\n" + "="*70)
    print("RESEARCH SUMMARY TABLE")
    print("="*70)
    print(f"\n  TRTR Baseline: Acc={TRTR_ACC} | AUC={TRTR_AUC}\n")
    print(f"  {'Model':<20} {'eps':<8} {'TSTR':<7} {'Ratio':<7} "
          f"{'JSD':<7} {'Wass':<7} {'Corr':<7} {'MIA':<7} {'Risk'}")
    print(f"  {'-'*80}")
    for r in results:
        acc   = f"{r['tstr_acc']:.3f}"   if r['tstr_acc']   else "N/A"
        ratio = f"{r['utility_ratio']:.3f}" if r['utility_ratio'] else "N/A"
        print(f"  {r['model']:<20} {r['epsilon']:<8} {acc:<7} {ratio:<7} "
              f"{r['mean_jsd']:<7} {r['mean_wasserstein']:<7} "
              f"{r['correlation']:<7} {r['mia_acc']:<7} {r['privacy_risk']}")

    # Save
    os.makedirs("results/metrics", exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv("results/metrics/phase5_evaluation.csv", index=False)
    print(f"\n  Saved: results/metrics/phase5_evaluation.csv")
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


if __name__ == "__main__":
    main()
