#!/usr/bin/env python3
"""PHASE 1: Data Loading & Exploration"""
import sys, os
sys.path.insert(0, os.getcwd())
from datetime import datetime
from preprocessing.preprocessor import DataLoader
from eda import EDAAnalysis


def main():
    print("\n" + "="*60)
    print("PHASE 1: DATA LOADING & EXPLORATION")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    try:
        loader = DataLoader("data/raw/heart_disease.csv")

        print("TASK 1: LOADING DATA")
        data = loader.load_data()

        print("\nTASK 2: MISSING VALUES")
        loader.check_missing_values()

        print("\nTASK 3: BASIC STATISTICS")
        loader.get_basic_statistics()

        print("\nTASK 4: TARGET DISTRIBUTION")
        loader.get_target_distribution()

        print("\nTASK 5: EDA PLOTS")
        eda = EDAAnalysis(data)
        eda.generate_all_plots()

        print("\nTASK 6: SPLITTING DATA")
        X_train, X_test, y_train, y_test = loader.split_data(test_size=0.2, random_state=42)

        print("\nTASK 7: SAVING SPLITS")
        loader.save_splits()

        print(f"\n{'='*60}")
        print("PHASE 1 COMPLETED!")
        print(f"{'='*60}")
        print(f"Total samples : {len(data)}")
        print(f"Features      : {len(data.columns)-1}")
        print(f"Train         : {len(X_train)} | Test: {len(X_test)}")
        print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        return True

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback; traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
