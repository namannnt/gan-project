"""Inverse transform scaled data back to original clinical values"""
import pandas as pd
import numpy as np
import joblib
import os


def inverse_transform(df: pd.DataFrame) -> pd.DataFrame:
    pipeline_path = "data/processed_scaled/preprocessing_pipeline.pkl"
    if not os.path.exists(pipeline_path):
        return df

    pipeline = joblib.load(pipeline_path)
    df_out = df.copy()

    # Extract StandardScaler from ColumnTransformer
    for name, transformer, features in pipeline.transformers_:
        if name == "num" and hasattr(transformer, "inverse_transform"):
            feat_cols = [c for c in features if c in df_out.columns]
            if feat_cols:
                df_out[feat_cols] = transformer.inverse_transform(df_out[feat_cols])

    # Round clinical values
    int_cols = ["age", "gender", "cholesterol", "gluc", "smoke", "alco", "active"]
    for c in int_cols:
        if c in df_out.columns:
            df_out[c] = df_out[c].round(0).astype(int)

    if "age"    in df_out.columns: df_out["age"]    = df_out["age"].clip(20, 80).astype(int)
    if "height" in df_out.columns: df_out["height"] = df_out["height"].round(1)
    if "weight" in df_out.columns: df_out["weight"] = df_out["weight"].round(1)
    if "ap_hi"  in df_out.columns: df_out["ap_hi"]  = df_out["ap_hi"].round(0).astype(int)
    if "ap_lo"  in df_out.columns: df_out["ap_lo"]  = df_out["ap_lo"].round(0).astype(int)

    # Binarize target
    if "target" in df_out.columns:
        t = df_out["target"]
        if t.min() < 0 or t.max() > 1:
            df_out["target"] = ((t - t.min()) / (t.max() - t.min() + 1e-8) > 0.5).astype(int)
        else:
            df_out["target"] = t.round(0).astype(int)

    # ── Human-readable labels ──────────────────────────────────────────────
    # Gender: 1=Female, 2=Male
    if "gender" in df_out.columns:
        df_out["gender"] = df_out["gender"].map({1: "Female", 2: "Male"}).fillna("Unknown")

    # Cholesterol: 1=Normal, 2=Above Normal, 3=Well Above Normal
    if "cholesterol" in df_out.columns:
        df_out["cholesterol"] = df_out["cholesterol"].map({
            1: "Normal", 2: "Above Normal", 3: "Well Above Normal"
        }).fillna("Normal")

    # Glucose: 1=Normal, 2=Above Normal, 3=Well Above Normal
    if "gluc" in df_out.columns:
        df_out["gluc"] = df_out["gluc"].map({
            1: "Normal", 2: "Above Normal", 3: "Well Above Normal"
        }).fillna("Normal")

    # Smoke, Alco, Active: 0=No, 1=Yes
    for col in ["smoke", "alco", "active"]:
        if col in df_out.columns:
            df_out[col] = df_out[col].map({0: "No", 1: "Yes"}).fillna("No")

    # Target: 0=No Disease, 1=Disease
    if "target" in df_out.columns:
        df_out["target"] = df_out["target"].map({
            0: "No Disease", 1: "Cardiovascular Disease"
        }).fillna("No Disease")

    # Rename columns for clarity
    df_out = df_out.rename(columns={
        "ap_hi":  "Systolic BP (mmHg)",
        "ap_lo":  "Diastolic BP (mmHg)",
        "gluc":   "Glucose Level",
        "alco":   "Alcohol",
        "active": "Physically Active",
        "smoke":  "Smoker",
        "gender": "Gender",
        "age":    "Age (years)",
        "height": "Height (cm)",
        "weight": "Weight (kg)",
        "cholesterol": "Cholesterol",
        "target": "Diagnosis",
    })

    return df_out
