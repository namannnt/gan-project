"""KS Test: Statistical Similarity between real and synthetic"""
import pandas as pd
from scipy.stats import ks_2samp


def ks_test(real_path, synthetic_path):
    real = pd.read_csv(real_path)
    syn  = pd.read_csv(synthetic_path)

    # Drop target if present in synthetic
    syn  = syn.drop(columns=["target"], errors="ignore")
    real = real.drop(columns=["target"], errors="ignore")

    results = {}
    for col in real.columns:
        if col in syn.columns:
            stat, p = ks_2samp(real[col].dropna(), syn[col].dropna())
            results[col] = {"statistic": round(stat, 4), "p_value": round(p, 4)}

    similar = sum(1 for v in results.values() if v["p_value"] > 0.05)
    results["_summary"] = {
        "similar_features": similar,
        "total_features":   len(real.columns),
        "similarity_pct":   round(similar / len(real.columns) * 100, 1),
    }
    return results
