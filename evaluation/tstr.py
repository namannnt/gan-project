"""TSTR: Train on Synthetic, Test on Real"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


def tstr_evaluation(synthetic_path, real_test_X_path, real_test_y_path):
    X_syn = pd.read_csv(synthetic_path)
    X_test = pd.read_csv(real_test_X_path)
    y_test = pd.read_csv(real_test_y_path).values.ravel()

    if "target" not in X_syn.columns:
        return {"accuracy": None, "auc": None, "error": "No target in synthetic"}

    y_syn = X_syn["target"].round().clip(0, 1).astype(int)
    X_syn = X_syn.drop(columns=["target"])

    # Align columns
    common_cols = [c for c in X_syn.columns if c in X_test.columns]
    X_syn  = X_syn[common_cols]
    X_test = X_test[common_cols]

    # Need at least 2 classes in synthetic target
    if len(y_syn.unique()) < 2:
        return {"accuracy": None, "auc": None, "error": "Only 1 class in synthetic target"}

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_syn, y_syn)

    y_pred = model.predict(X_test)

    # AUC needs 2 classes in predictions
    try:
        classes = model.classes_
        if len(classes) < 2:
            raise ValueError("single class")
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = round(roc_auc_score(y_test, y_prob), 4)
    except Exception:
        auc = None

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "auc":      auc,
    }
