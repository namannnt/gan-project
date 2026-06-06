"""Data Loading and Preprocessing Module"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os


class DataLoader:
    def __init__(self, data_path="data/raw/heart_disease.csv"):
        self.data_path   = data_path
        self.data        = None
        self.train_data  = None
        self.test_data   = None
        self.train_labels = None
        self.test_labels  = None

    def load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Not found: {self.data_path}\nRun: python download_data.py")
        self.data = pd.read_csv(self.data_path)
        print(f"  Loaded: {self.data.shape[0]} rows x {self.data.shape[1]} cols")
        return self.data

    def check_missing_values(self):
        missing = self.data.isnull().sum()
        total   = missing.sum()
        if total == 0:
            print("  No missing values!")
        else:
            print(f"  {total} missing values found:")
            print(missing[missing > 0])
        return missing

    def get_basic_statistics(self):
        print(self.data.describe().round(3).to_string())
        return self.data.describe()

    def get_target_distribution(self):
        dist = self.data["target"].value_counts().sort_index()
        for val, count in dist.items():
            label = "No Disease" if val == 0 else "Disease"
            print(f"  {label} ({val}): {count} ({count/len(self.data)*100:.1f}%)")
        return dist

    def split_data(self, test_size=0.2, random_state=42):
        X = self.data.drop("target", axis=1)
        y = self.data["target"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        self.train_data   = X_train
        self.test_data    = X_test
        self.train_labels = y_train
        self.test_labels  = y_test
        print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
        return X_train, X_test, y_train, y_test

    def save_splits(self):
        os.makedirs("data/processed", exist_ok=True)
        self.train_data.to_csv("data/processed/X_train.csv", index=False)
        self.test_data.to_csv("data/processed/X_test.csv",   index=False)
        self.train_labels.to_csv("data/processed/y_train.csv", index=False, header=["target"])
        self.test_labels.to_csv("data/processed/y_test.csv",   index=False, header=["target"])
        print("  Saved to data/processed/")
