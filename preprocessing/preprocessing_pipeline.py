"""Phase 2: Preprocessing Pipeline - Feature Scaling & Encoding"""
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib


class PreprocessingPipeline:

    def __init__(self):
        self.processed_path = "data/processed"
        self.output_path = "data/processed_scaled"
        os.makedirs(self.output_path, exist_ok=True)

    def load_data(self):
        print("Loading processed dataset...")
        X_train = pd.read_csv(f"{self.processed_path}/X_train.csv")
        X_test  = pd.read_csv(f"{self.processed_path}/X_test.csv")
        y_train = pd.read_csv(f"{self.processed_path}/y_train.csv")
        y_test  = pd.read_csv(f"{self.processed_path}/y_test.csv")
        print(f"  X_train: {X_train.shape} | X_test: {X_test.shape}")
        return X_train, X_test, y_train, y_test

    def build_pipeline(self, X_train):
        print("Building preprocessing pipeline...")
        cat_features = X_train.select_dtypes(include=['object']).columns.tolist()
        num_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()

        print(f"  Numerical features ({len(num_features)}): {num_features}")
        print(f"  Categorical features ({len(cat_features)}): {cat_features}")

        transformers = [("num", StandardScaler(), num_features)]
        if cat_features:
            transformers.append(("cat", OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features))

        preprocessor = ColumnTransformer(transformers=transformers)
        return preprocessor, num_features, cat_features

    def transform_data(self):
        X_train, X_test, y_train, y_test = self.load_data()
        preprocessor, num_features, cat_features = self.build_pipeline(X_train)

        print("Fitting pipeline on training data only (no leakage)...")
        X_train_scaled = preprocessor.fit_transform(X_train)

        print("Transforming test data...")
        X_test_scaled = preprocessor.transform(X_test)

        # Rebuild column names
        col_names = num_features.copy()
        if cat_features:
            ohe_cols = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_features).tolist()
            col_names += ohe_cols

        X_train_df = pd.DataFrame(X_train_scaled, columns=col_names)
        X_test_df  = pd.DataFrame(X_test_scaled,  columns=col_names)

        self.save_data(X_train_df, X_test_df, y_train, y_test)

        # Save pipeline for reuse
        pipeline_path = f"{self.output_path}/preprocessing_pipeline.pkl"
        joblib.dump(preprocessor, pipeline_path)
        print(f"  ✓ Pipeline saved: {pipeline_path}")

        print("\n✓ Preprocessing complete!")
        return X_train_df, X_test_df, y_train, y_test

    def save_data(self, X_train, X_test, y_train, y_test):
        print("Saving scaled dataset...")
        X_train.to_csv(f"{self.output_path}/X_train_scaled.csv", index=False)
        X_test.to_csv(f"{self.output_path}/X_test_scaled.csv",  index=False)
        y_train.to_csv(f"{self.output_path}/y_train.csv", index=False)
        y_test.to_csv(f"{self.output_path}/y_test.csv",  index=False)
        print(f"  ✓ X_train_scaled.csv ({X_train.shape})")
        print(f"  ✓ X_test_scaled.csv  ({X_test.shape})")
        print(f"  ✓ y_train.csv | y_test.csv")
