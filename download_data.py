#!/usr/bin/env python3
"""
Prepare Cardiovascular Disease Dataset (70k rows)
Source: Kaggle - sulianova/cardiovascular-disease-dataset
File: data/raw/cardio_train.csv
"""
import pandas as pd
import numpy as np
import os
import sys

RAW  = "data/raw/cardio_train.csv"
OUT  = "data/raw/heart_disease.csv"
os.makedirs("data/raw", exist_ok=True)


def prepare():
    print("\n" + "="*60)
    print("PREPARING CARDIOVASCULAR DISEASE DATASET (70k)")
    print("="*60)

    if not os.path.exists(RAW):
        print(f"ERROR: {RAW} not found!")
        print("Download from: https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset")
        sys.exit(1)

    df = pd.read_csv(RAW, sep=";")
    print(f"Raw shape: {df.shape}")

    # ── Clean ──────────────────────────────────────────────────────────────
    df = df.drop(columns=["id"], errors="ignore")

    # Age: days → years
    if df["age"].max() > 200:
        df["age"] = (df["age"] / 365).round(0).astype(int)

    # Rename target
    df = df.rename(columns={"cardio": "target"})

    # Remove physiologically impossible values
    df = df[df["ap_hi"].between(60, 250)]
    df = df[df["ap_lo"].between(40, 180)]
    df = df[df["height"].between(100, 220)]
    df = df[df["weight"].between(30, 200)]
    df = df[df["ap_hi"] > df["ap_lo"]]

    df = df.dropna().reset_index(drop=True)

    df.to_csv(OUT, index=False)

    print(f"\nCleaned shape : {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"Features      : {df.shape[1] - 1}")
    print(f"Columns       : {df.columns.tolist()}")
    print(f"\nTarget distribution:")
    dist = df["target"].value_counts().sort_index()
    for val, count in dist.items():
        label = "No Disease" if val == 0 else "Disease"
        print(f"  {label} ({val}): {count} ({count/len(df)*100:.1f}%)")
    print(f"\nSaved: {OUT}")
    print(f"Next : python phase1_data_loading.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    prepare()
