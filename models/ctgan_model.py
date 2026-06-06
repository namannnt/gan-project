"""Phase 3: Baseline CTGAN Model - Synthetic Data Generation"""
import pandas as pd
from ctgan import CTGAN
import os
import joblib
from datetime import datetime


class CTGANModel:

    def __init__(self, epochs=300, batch_size=500, n_samples=68638):
        self.data_path  = "data/processed_scaled/X_train_scaled.csv"
        self.output_path = "data/synthetic"
        self.model_path  = "models/saved"
        os.makedirs(self.output_path, exist_ok=True)
        os.makedirs(self.model_path,  exist_ok=True)

        self.epochs    = epochs
        self.batch_size = batch_size
        self.n_samples  = n_samples

        self.model = CTGAN(
            epochs=self.epochs,
            batch_size=self.batch_size,
            pac=10,
            verbose=True,
        )

    def load_data(self):
        print(f"Loading: {self.data_path}")
        data = pd.read_csv(self.data_path)
        print(f"  Shape: {data.shape}")
        return data

    def train(self):
        data = self.load_data()
        print(f"\nTraining CTGAN (epochs={self.epochs}, batch={self.batch_size})...\n")
        start = datetime.now()
        self.model.fit(data)
        elapsed = datetime.now() - start
        print(f"\n  Training completed in {elapsed}")
        joblib.dump(self.model, f"{self.model_path}/ctgan_baseline.pkl")
        print(f"  Model saved: models/saved/ctgan_baseline.pkl")

    def generate_samples(self, n_samples=None):
        n = n_samples or self.n_samples
        print(f"\nGenerating {n} synthetic samples...")
        synthetic = self.model.sample(n)
        out = f"{self.output_path}/synthetic_baseline.csv"
        synthetic.to_csv(out, index=False)
        print(f"  Saved: {out}  shape={synthetic.shape}")
        return synthetic
