"""
Membership Inference Attack (MIA)
Tests if an attacker can determine whether a record was in the training set.
Attack strategy: train a shadow classifier on synthetic data,
then check if real training samples are "closer" to synthetic than test samples.
Higher attack accuracy = worse privacy.
Random (0.5) = perfect privacy.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def membership_inference_attack(synthetic_path, real_train_path, real_test_path):
    """
    Simple MIA:
    - Members   = real training samples (were used to train GAN)
    - Non-members = real test samples   (were NOT used to train GAN)
    - Features  = distance of each record to nearest synthetic neighbor
    - If attacker can distinguish members from non-members → privacy leak
    """
    syn   = pd.read_csv(synthetic_path).drop(columns=["target"], errors="ignore")
    train = pd.read_csv(real_train_path).drop(columns=["target"], errors="ignore")
    test  = pd.read_csv(real_test_path).drop(columns=["target"], errors="ignore")

    common = [c for c in train.columns if c in syn.columns and c in test.columns]
    syn, train, test = syn[common], train[common], test[common]

    # Feature: min distance to any synthetic sample (L2)
    def min_dist_to_synthetic(records, synthetic):
        dists = []
        syn_arr = synthetic.values
        for row in records.values:
            d = np.linalg.norm(syn_arr - row, axis=1).min()
            dists.append(d)
        return np.array(dists)

    d_train = min_dist_to_synthetic(train, syn)   # members
    d_test  = min_dist_to_synthetic(test,  syn)   # non-members

    # Build attack dataset
    X_attack = np.concatenate([d_train, d_test]).reshape(-1, 1)
    y_attack = np.concatenate([np.ones(len(d_train)), np.zeros(len(d_test))])

    # Simple threshold classifier
    attacker = RandomForestClassifier(n_estimators=50, random_state=42)
    attacker.fit(X_attack, y_attack)
    y_pred = attacker.predict(X_attack)
    y_prob = attacker.predict_proba(X_attack)[:, 1]

    attack_acc = round(accuracy_score(y_attack, y_pred), 4)
    attack_auc = round(roc_auc_score(y_attack, y_prob), 4)

    # Privacy interpretation
    # 0.5 = random = perfect privacy, 1.0 = full leak
    privacy_risk = "LOW" if attack_acc < 0.6 else ("MEDIUM" if attack_acc < 0.75 else "HIGH")

    return {
        "attack_accuracy": attack_acc,
        "attack_auc":      attack_auc,
        "privacy_risk":    privacy_risk,
        "note": "Closer to 0.5 = better privacy (random guessing)"
    }
