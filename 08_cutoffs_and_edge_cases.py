import numpy as np
import pandas as pd

# 1. Load monotonic WoE train/test data and raw test data (for EAD)
train_df = pd.read_csv("train_woe_mono.csv")
test_df = pd.read_csv("test_woe_mono.csv")
raw_test_df = pd.read_csv("test.csv")

TARGET = "default"
LGD = 0.45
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
ead_test = raw_test_df["credit_amount"].to_numpy(dtype=float)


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

BASE_SCORE = 600.0
BASE_BAD_ODDS = 1.0 / 10.0
PDO = 50.0
factor = PDO / np.log(2.0)
offset = BASE_SCORE + factor * np.log(BASE_BAD_ODDS)
base_pts_per_feature = (offset - factor * bias) / len(selected_features)

pts_matrix = base_pts_per_feature - factor * (X_test * weights)
test_scores = np.sum(pts_matrix, axis=1)
test_pd = sigmoid(X_test @ weights + bias)

# 2. Cutoff Trade-Off Simulation on Test Set (Approve if score >= cutoff)
cutoffs = [450, 480, 500, 520, 550]
rows = []
for cutoff in cutoffs:
    approved_mask = test_scores >= cutoff
    n_approved = int(np.sum(approved_mask))
    approval_rate_pct = (n_approved / len(test_scores)) * 100.0

    if n_approved > 0:
        approved_bad_rate_pct = float(np.mean(y_test[approved_mask]) * 100.0)
        approved_avg_pd_pct = float(np.mean(test_pd[approved_mask]) * 100.0)
        approved_ead = float(np.sum(ead_test[approved_mask]))
        approved_ecl = float(np.sum(test_pd[approved_mask] * LGD * ead_test[approved_mask]))
    else:
        approved_bad_rate_pct = 0.0
        approved_avg_pd_pct = 0.0
        approved_ead = 0.0
        approved_ecl = 0.0

    rows.append({
        "cutoff": cutoff,
        "approved": n_approved,
        "approval_pct": round(approval_rate_pct, 1),
        "actual_bad_pct": round(approved_bad_rate_pct, 1),
        "avg_pd_pct": round(approved_avg_pd_pct, 1),
        "approved_ead": round(approved_ead, 0),
        "approved_ecl": round(approved_ecl, 0),
    })

cutoff_df = pd.DataFrame(rows)
print("=== 1. Approval Cutoff Trade-Offs (Test Set, n = 200) ===")
print(cutoff_df.to_string(index=False))


# 3. Edge-Case Guard for WoE Inputs (Missing / Unseen / Inf Values)
def score_from_woe_row(woe_values_dict, fallback_woe=0.0):
    """
    Safely scores a single applicant's WoE dictionary.
    If a feature is missing, None, NaN, or infinite, falls back to `fallback_woe`
    (WoE = 0.0 means neutral / no extra risk evidence).
    """
    clean_x = []
    used_fallbacks = []

    for feat in selected_features:
        val = woe_values_dict.get(feat, np.nan)
        if val is None or not np.isfinite(float(val)):
            clean_x.append(fallback_woe)
            used_fallbacks.append(feat)
        else:
            clean_x.append(float(val))

    x_arr = np.array(clean_x, dtype=float)
    z = float(x_arr @ weights + bias)
    pd_val = float(sigmoid(z))
    pts_per_feat = base_pts_per_feature - factor * (x_arr * weights)
    score_val = float(np.sum(pts_per_feat))

    return {
        "score": round(score_val, 1),
        "pd_pct": round(pd_val * 100.0, 2),
        "fallback_features": used_fallbacks,
    }


print("\n=== 2. Edge-Case Test (Missing & NaN WoE Inputs) ===")
sample_edge_case = {feat: 0.0 for feat in selected_features}
sample_edge_case["checking_status"] = np.nan      # Missing / unknown status
sample_edge_case["duration_months"] = None       # Missing duration
sample_edge_case["credit_history"] = -0.60       # Riskier credit history

result = score_from_woe_row(sample_edge_case, fallback_woe=0.0)
print("Scored with fallback WoE=0.0:", result)