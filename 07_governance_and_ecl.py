import numpy as np
import pandas as pd

# 1. Load monotonic WoE train/test data and raw test data (for credit_amount / EAD)
train_df = pd.read_csv("train_woe_mono.csv")
test_df = pd.read_csv("test_woe_mono.csv")
raw_test_df = pd.read_csv("test.csv")

TARGET = "default"
all_features = [c for c in train_df.columns if c != TARGET]


def feature_iv_from_woe(df_tr, col, target=TARGET):
    y = df_tr[target].values
    x = df_tr[col].values
    total_bad = max(np.sum(y == 1), 1)
    total_good = max(np.sum(y == 0), 1)
    iv = 0.0
    for val in np.unique(x):
        mask = x == val
        dist_bad = np.sum(y[mask] == 1) / total_bad
        dist_good = np.sum(y[mask] == 0) / total_good
        iv += (dist_good - dist_bad) * val
    return float(iv)


selected_features = [c for c in all_features if feature_iv_from_woe(train_df, c) >= 0.02]

X_train = train_df[selected_features].to_numpy(dtype=float)
y_train = train_df[TARGET].to_numpy(dtype=float)
X_test = test_df[selected_features].to_numpy(dtype=float)
y_test = test_df[TARGET].to_numpy(dtype=float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def fit_logistic_regression(X, y, lr=0.05, epochs=1500, l2_reg=0.01):
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        err = p - y
        w -= lr * ((X.T @ err) / n_samples + l2_reg * w)
        b -= lr * float(np.mean(err))
    return w, b


weights, bias = fit_logistic_regression(X_train, y_train, lr=0.05, epochs=1500, l2_reg=0.01)

# Scorecard scaling (matches 05_scorecard.py)
BASE_SCORE = 600.0
BASE_BAD_ODDS = 1.0 / 10.0
PDO = 50.0

factor = PDO / np.log(2.0)
offset = BASE_SCORE + factor * np.log(BASE_BAD_ODDS)
base_pts_per_feature = (offset - factor * bias) / len(selected_features)

# Feature point contributions on test set
pts_matrix = base_pts_per_feature - factor * (X_test * weights)
pts_df = pd.DataFrame(pts_matrix, columns=selected_features)

train_pd = sigmoid(X_train @ weights + bias)
test_pd = sigmoid(X_test @ weights + bias)
test_scores = np.sum(pts_matrix, axis=1)

# Mean point per feature across test set (neutral reference baseline for reason codes)
mean_pts = pts_df.mean(axis=0)


def explain_borrower(row_idx, top_k=3):
    """Prints score, PD, actual outcome, and only true negative drags / positive lifts."""
    diffs = pts_df.iloc[row_idx] - mean_pts
    hurt = diffs[diffs < 0].sort_values(ascending=True).head(top_k)
    helped = diffs[diffs > 0].sort_values(ascending=False).head(top_k)

    print(
        f"Borrower #{row_idx} | Score: {test_scores[row_idx]:.1f} | "
        f"PD: {test_pd[row_idx]*100:.1f}% | Actual Default: {int(y_test[row_idx])}"
    )

    if len(hurt) > 0:
        print("  Top drag vs. avg (lowered score):", ", ".join(f"{k} ({v:+.1f} pts)" for k, v in hurt.items()))
    else:
        print("  Top drag vs. avg (lowered score): None (no features below average)")

    if len(helped) > 0:
        print("  Top lift vs. avg (boosted score):", ", ".join(f"{k} ({v:+.1f} pts)" for k, v in helped.items()))
    else:
        print("  Top lift vs. avg (boosted score): None (no features above average)")


print("=== 1. Borrower Reason Codes (Riskiest, Safest, and First Test Borrower) ===")
riskiest_idx = int(np.argmin(test_scores))
safest_idx = int(np.argmax(test_scores))
for label, idx in [("Riskiest", riskiest_idx), ("Safest", safest_idx), ("Row 0", 0)]:
    print(f"[{label}]")
    explain_borrower(idx, top_k=3)
    print("-" * 65)

# 2. Risk-Band Cutoff Table on Test Set (200 borrowers -> 4 tiers of 50)
band_df = pd.DataFrame({
    "score": test_scores,
    "pd": test_pd,
    "actual_default": y_test.astype(int),
})

band_df["risk_band"] = pd.qcut(
    band_df["score"],
    q=4,
    labels=["High-Risk (Q1)", "Subprime (Q2)", "Near-Prime (Q3)", "Prime (Q4)"],
)

band_summary = band_df.groupby("risk_band", observed=False).agg(
    borrowers=("score", "count"),
    min_score=("score", "min"),
    max_score=("score", "max"),
    avg_score=("score", "mean"),
    avg_pd_pct=("pd", lambda s: float(np.mean(s) * 100.0)),
    actual_bad_rate_pct=("actual_default", lambda s: float(np.mean(s) * 100.0)),
).reset_index()

print("\n=== 2. Test Portfolio Risk-Band Summary ===")
print(band_summary.round(2).to_string(index=False))

# 3. Expected Credit Loss (ECL) & Downturn Stress Scenario
# ECL = PD * LGD * EAD
LGD = 0.45  # Standard illustrative Loss Given Default assumption (45%)
ead = raw_test_df["credit_amount"].to_numpy(dtype=float)

baseline_ecl = test_pd * LGD * ead
stressed_pd = np.clip(test_pd * 1.25, 0.0, 1.0)  # +25% relative PD shock
stressed_ecl = stressed_pd * LGD * ead


def compute_psi(expected_scores, actual_scores, n_bins=10, eps=1e-6):
    exp = np.asarray(expected_scores, dtype=float)
    act = np.asarray(actual_scores, dtype=float)
    edges = np.percentile(exp, np.linspace(0, 100, n_bins + 1))
    edges = np.unique(edges)
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_c, _ = np.histogram(exp, bins=edges)
    act_c, _ = np.histogram(act, bins=edges)
    exp_p = np.where(exp_c == 0, eps, exp_c / len(exp))
    act_p = np.where(act_c == 0, eps, act_c / len(act))
    return float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))


stress_psi = compute_psi(train_pd, stressed_pd, n_bins=10)

print("\n=== 3. Portfolio ECL & Stress Scenario (Test Set, LGD = 45%) ===")
print(f"Total Exposure (EAD)          : {ead.sum():,.2f}")
print(f"Baseline Total ECL            : {baseline_ecl.sum():,.2f} (Avg PD: {test_pd.mean()*100:.2f}%)")
print(f"Stressed Total ECL (+25% PD)  : {stressed_ecl.sum():,.2f} (Avg PD: {stressed_pd.mean()*100:.2f}%)")
print(f"ECL Dollar Increase           : +{(stressed_ecl.sum() - baseline_ecl.sum()):,.2f}")
print(f"Stressed PD PSI vs. Train     : {stress_psi:.4f}")