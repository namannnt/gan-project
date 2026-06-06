#!/usr/bin/env python3
"""PHASE 3: Baseline CTGAN Training"""
import sys
import os
from datetime import datetime

sys.path.insert(0, os.getcwd())
from models.ctgan_model import CTGANModel


def main():
    print("\n" + "="*60)
    print("PHASE 3: BASELINE CTGAN TRAINING")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    try:
        model = CTGANModel(epochs=300, batch_size=500, n_samples=68638)
        model.train()
        synthetic = model.generate_samples()

        print("\n" + "="*60)
        print("PHASE 3 COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\nOutput: data/synthetic/synthetic_baseline.csv")
        print(f"  Rows: {synthetic.shape[0]} | Features: {synthetic.shape[1]}")
        print(f"  Model: models/saved/ctgan_baseline.pkl")
        print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\n✓ NEXT: Phase 4 - DP-GAN with Opacus\n")
        return True

    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
