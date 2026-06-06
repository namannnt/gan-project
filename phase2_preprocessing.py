#!/usr/bin/env python3
"""PHASE 2: Preprocessing Pipeline"""
import sys
import os
from datetime import datetime

sys.path.insert(0, os.getcwd())
from preprocessing.preprocessing_pipeline import PreprocessingPipeline


def main():
    print("\n" + "="*60)
    print("PHASE 2: PREPROCESSING PIPELINE")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    try:
        pipeline = PreprocessingPipeline()
        X_train, X_test, y_train, y_test = pipeline.transform_data()

        print("\n" + "="*60)
        print("PHASE 2 COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\nOutput folder: data/processed_scaled/")
        print(f"  X_train_scaled.csv  {X_train.shape}")
        print(f"  X_test_scaled.csv   {X_test.shape}")
        print(f"  y_train.csv | y_test.csv")
        print(f"  preprocessing_pipeline.pkl")
        print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\n✓ NEXT: Phase 3 - GAN Training\n")
        return True

    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
