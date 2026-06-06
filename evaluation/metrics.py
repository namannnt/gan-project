"""
Research-grade evaluation metrics:
- TRTR / TSTR with utility ratio
- KS Test
- Jensen-Shannon Divergence
- Wasserstein Distance
- Membership Inference Attack (Shadow Model)
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import ks_2samp, wasserstein_distance
from scipy.spatial.distance import jensenshannon
import warnings
warnings.filterwarnings("ignore")

TRTR_ACC = 0.7061
TRTR_AUC = 0.7650


def trtr_baseline(X_train_path, y_train_path, X_test_path, y_test_path):
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).values.ravel()
    X_test  = pd.read_csv(X_test_path)
    y_test  = pd.read_csv(y_test_path).values.ravel()
    model   = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_prob  = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "auc":      round(roc_auc_score(y_test, y_prob), 4),
    }


def tstr_evaluation(synthetic_path, X_test_path, y_test_path):
    syn    = pd.read_csv(synthetic_path)
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path).values.ravel()

    if "target" not in syn.columns:
        return {"accuracy": None, "auc": None, "utility_ratio_acc": None, "error": "no target"}

    y_syn = syn["target"].round().clip(0, 1).astype(int)
    X_syn = syn.drop(columns=["target"])

    if len(y_syn.unique()) < 2:
        return {"accuracy": None, "auc": None, "utility_ratio_acc": None, "error": "single class"}

    common = [c for c in X_syn.columns if c in X_test.columns]
    X_syn, X_test = X_syn[common], X_test[common]

    model  = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_syn, y_syn)
    y_pred = model.predict(X_test)

    try:
        y_prob = model.predict_proba(X_test)[:, 1]
        auc    = round(roc_auc_score(y_test, y_prob), 4)
    except:
        auc = None

    acc   = round(accuracy_score(y_test, y_pred), 4)
    ratio = round(acc / TRTR_ACC, 4) if TRTR_ACC else None

    return {"accuracy": acc, "auc": auc, "utility_ratio_acc": ratio}


def statistical_similarity(real_path, synthetic_path):
    real = pd.read_csv(real_path).drop(columns=["target"], errors="ignore")
    syn  = pd.read_csv(synthetic_path).drop(columns=["target"], errors="ignore")
    common = [c for c in real.columns if c in syn.columns]
    real, syn = real[common], syn[common]

    ks_pvals, jsd_vals, wass_vals = [], [], []

    for col in common:
        r, s = real[col].dropna().values, syn[col].dropna().values

        # KS
        _, p = ks_2samp(r, s)
        ks_pvals.append(p)

        # JS Divergence — needs histogram
        mn, mx = min(r.min(), s.min()), max(r.max(), s.max())
        bins   = np.linspace(mn, mx, 50)
        p_r, _ = np.histogram(r, bins=bins, density=True)
        p_s, _ = np.histogram(s, bins=bins, density=True)
        p_r    = p_r + 1e-10
        p_s    = p_s + 1e-10
        p_r   /= p_r.sum()
        p_s   /= p_s.sum()
        jsd_vals.append(round(float(jensenshannon(p_r, p_s)), 4))

        # Wasserstein
        scaler = MinMaxScaler()
        r_n = scaler.fit_transform(r.reshape(-1,1)).ravel()
        s_n = scaler.transform(s.reshape(-1,1)).ravel()
        wass_vals.append(round(wasserstein_distance(r_n, s_n), 4))

    similar = sum(1 for p in ks_pvals if p > 0.05)

    return {
        "ks_similar_pct":   round(similar / len(common) * 100, 1),
        "mean_jsd":         round(np.mean(jsd_vals), 4),
        "mean_wasserstein": round(np.mean(wass_vals), 4),
        "per_feature_jsd":  dict(zip(common, jsd_vals)),
    }


def correlation_score(real_path, synthetic_path):
    real = pd.read_csv(real_path).drop(columns=["target"], errors="ignore")
    syn  = pd.read_csv(synthetic_path).drop(columns=["target"], errors="ignore")
    common = [c for c in real.columns if c in syn.columns]
    diff   = np.abs(real[common].corr() - syn[common].corr())
    return round(1 - diff.mean().mean(), 4)


def membership_inference_attack(synthetic_path, real_train_path, real_test_path, sample_size=5000):
    """Shadow model MIA — proper research implementation."""
    syn   = pd.read_csv(synthetic_path).drop(columns=["target"], errors="ignore")
    train = pd.read_csv(real_train_path).drop(columns=["target"], errors="ignore")
    test  = pd.read_csv(real_test_path).drop(columns=["target"], errors="ignore")

    common = [c for c in train.columns if c in syn.columns and c in test.columns]
    syn, train, test = syn[common], train[common], test[common]

    # Sample for speed
    n = min(sample_size, len(train), len(test))
    train = train.sample(n, random_state=42)
    test  = test.sample(n, random_state=42)

    # Feature: distance to nearest synthetic neighbor
    def min_dist(records):
        syn_arr = syn.sample(min(1000, len(syn)), random_state=42).values
        return [np.linalg.norm(syn_arr - row, axis=1).min()
                for row in records.values]

    d_train = np.array(min_dist(train))
    d_test  = np.array(min_dist(test))

    X_atk = np.concatenate([d_train, d_test]).reshape(-1, 1)
    y_atk = np.concatenate([np.ones(n), np.zeros(n)])

    # Shadow classifier
    clf = GradientBoostingClassifier(n_estimators=50, random_state=42)
    clf.fit(X_atk, y_atk)
    y_pred = clf.predict(X_atk)
    y_prob = clf.predict_proba(X_atk)[:, 1]

    acc  = round(accuracy_score(y_atk, y_pred), 4)
    auc  = round(roc_auc_score(y_atk, y_prob), 4)
    risk = "LOW" if acc < 0.6 else ("MEDIUM" if acc < 0.75 else "HIGH")

    # Privacy leakage score: how much above random (0.5)
    leakage = round((acc - 0.5) * 2, 4)  # 0 = perfect, 1 = full leak

    return {
        "attack_accuracy": acc,
        "attack_auc":      auc,
        "privacy_risk":    risk,
        "leakage_score":   leakage,
    }
