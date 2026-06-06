"""Correlation Preservation Score"""
import pandas as pd
import numpy as np


def correlation_score(real_path, synthetic_path):
    real = pd.read_csv(real_path)
    syn  = pd.read_csv(synthetic_path)

    syn  = syn.drop(columns=["target"], errors="ignore")
    real = real.drop(columns=["target"], errors="ignore")

    common = [c for c in real.columns if c in syn.columns]
    real = real[common]
    syn  = syn[common]

    real_corr = real.corr()
    syn_corr  = syn.corr()

    diff  = np.abs(real_corr - syn_corr)
    score = round(1 - diff.mean().mean(), 4)
    return score
