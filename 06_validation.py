import numpy as np
import pandas as pd

train_pd_df = pd.read_csv("train_pd.csv")
test_pd_df = pd.read_csv("test_pd.csv")


def compute_roc_auc_gini(y_true, y_score):
    """
    Computes ROC-AUC and Gini from scratch using pairwise rank comparison
    (Mann-Whitney U statistic), handling ties cleanly.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)

    pos = s[y == 1]
    neg = s[y == 0]
    n_pos = len(pos)
    n_neg = len(neg)

    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0

    # Compare every defaulter score against every non-defaulter score
    # +1 if defaulter score > non-defaulter score, +0.5 if tied
    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
    auc = float(wins / (n_pos * n_neg))
    gini = 2.0 * auc - 1.0
    return auc, gini


def compute_ks(y_true, y_score):
    """Computes Kolmogorov-Smirnov (KS) statistic from scratch."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)

    order = np.argsort(-s)  # Sort highest PD to lowest PD
    y_sorted = y[order]

    total_bad = max(np.sum(y_sorted == 1), 1)
    total_good = max(np.sum(y_sorted == 0), 1)

    cum_bad = np.cumsum(y_sorted == 1) / total_bad
    cum_good = np.cumsum(y_sorted == 0) / total_good

    ks = float(np.max(np.abs(cum_bad - cum_good)))
    return ks


def compute_psi(expected_scores, actual_scores, n_bins=10, eps=1e-6):
    """Computes Population Stability Index (PSI) across training decile buckets."""
    exp = np.asarray(expected_scores, dtype=float)
    act = np.asarray(actual_scores, dtype=float)

    # Define bucket edges from expected (training) distribution
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(exp, quantiles)
    edges = np.unique(edges)
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.where(exp_counts == 0, eps, exp_counts / len(exp))
    act_pct = np.where(act_counts == 0, eps, act_counts / len(act))

    psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi_val


train_auc, train_gini = compute_roc_auc_gini(train_pd_df["actual_default"], train_pd_df["pd"])
test_auc, test_gini = compute_roc_auc_gini(test_pd_df["actual_default"], test_pd_df["pd"])

train_ks = compute_ks(train_pd_df["actual_default"], train_pd_df["pd"])
test_ks = compute_ks(test_pd_df["actual_default"], test_pd_df["pd"])

psi = compute_psi(train_pd_df["pd"], test_pd_df["pd"], n_bins=10)

print("=== Pre-Deployment Model Validation Report ===")
print(f"Train ROC-AUC : {train_auc:.4f} | Gini: {train_gini:.4f} | KS: {train_ks*100:.2f}%")
print(f"Test  ROC-AUC : {test_auc:.4f} | Gini: {test_gini:.4f} | KS: {test_ks*100:.2f}%")
print(f"Score PSI     : {psi:.4f}\n")

# Automated Governance Gate
auc_drop = train_auc - test_auc
gate_disc = "PASS" if (test_auc >= 0.70 and test_gini >= 0.40) else "WARN"
gate_overfit = "PASS" if auc_drop <= 0.05 else "WARN"
gate_psi = "PASS" if psi < 0.10 else ("WARN" if psi < 0.25 else "FAIL")

print("=== Governance Gate Status ===")
print(f"1. Discrimination Gate (Test AUC >= 0.70, Gini >= 0.40) : {gate_disc}")
print(f"2. Generalization Gate (Train-Test AUC Drop <= 0.05)    : {gate_overfit} (drop = {auc_drop:+.4f})")
print(f"3. Stability Gate (PSI < 0.10)                          : {gate_psi}")