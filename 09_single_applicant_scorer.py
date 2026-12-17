import numpy as np
import pandas as pd

# 1. Load monotonic WoE train/test data
train_df = pd.read_csv("train_woe_mono.csv")
test_df = pd.read_csv("test_woe_mono.csv")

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

# Scorecard scaling (Base = 600 at 1:10 bad odds, PDO = 50)
BASE_SCORE = 600.0
BASE_BAD_ODDS = 1.0 / 10.0
PDO = 50.0
factor = PDO / np.log(2.0)
offset = BASE_SCORE + factor * np.log(BASE_BAD_ODDS)
base_pts_per_feature = (offset - factor * bias) / len(selected_features)

# Neutral baseline point per feature (from training portfolio)
train_pts_matrix = base_pts_per_feature - factor * (X_train * weights)
train_mean_pts = np.mean(train_pts_matrix, axis=0)


# 2. Single-Applicant Scoring Engine
def score_single_applicant(
    applicant_woe,
    approve_cutoff=520.0,
    review_cutoff=460.0,
    fallback_woe=0.0,
    top_k=3,
):
    clean_x = []
    fallback_features = []

    for feat in selected_features:
        val = applicant_woe.get(feat, np.nan)
        try:
            fval = float(val) if val is not None else np.nan
        except (TypeError, ValueError):
            fval = np.nan

        if not np.isfinite(fval):
            clean_x.append(fallback_woe)
            fallback_features.append(feat)
        else:
            clean_x.append(fval)

    x_arr = np.array(clean_x, dtype=float)
    z = float(x_arr @ weights + bias)
    pd_val = float(sigmoid(z))
    pts_per_feat = base_pts_per_feature - factor * (x_arr * weights)
    score_val = float(np.sum(pts_per_feat))

    if score_val >= approve_cutoff:
        decision = "APPROVE"
    elif score_val >= review_cutoff:
        decision = "MANUAL REVIEW"
    else:
        decision = "DECLINE"

    diffs = pd.Series(pts_per_feat - train_mean_pts, index=selected_features)
    hurt = diffs[diffs < 0].sort_values(ascending=True).head(top_k)
    helped = diffs[diffs > 0].sort_values(ascending=False).head(top_k)

    return {
        "score": round(score_val, 1),
        "pd_pct": round(pd_val * 100.0, 2),
        "decision": decision,
        "top_drag": [(k, round(float(v), 1)) for k, v in hurt.items()],
        "top_lift": [(k, round(float(v), 1)) for k, v in helped.items()],
        "fallback_features": fallback_features,
    }


def print_result(title, res):
    print(f"\n=== {title} ===")
    print(f"Internal Score : {res['score']} | PD: {res['pd_pct']}% | Decision: {res['decision']}")
    if res["top_drag"]:
        print("Top drag       :", ", ".join(f"{k} ({v:+.1f} pts)" for k, v in res["top_drag"]))
    else:
        print("Top drag       : None")
    if res["top_lift"]:
        print("Top lift       :", ", ".join(f"{k} ({v:+.1f} pts)" for k, v in res["top_lift"]))
    else:
        print("Top lift       : None")
    if res["fallback_features"]:
        print("Fallbacks used :", res["fallback_features"])


# 3. Demo Run: Row 0 from test set + a custom applicant with a missing field
test_row_0 = test_df[selected_features].iloc[0].to_dict()
print_result("Test Borrower #0 (Actual Default = " + str(int(test_df[TARGET].iloc[0])) + ")", score_single_applicant(test_row_0))

custom_applicant = {feat: 0.0 for feat in selected_features}
custom_applicant["checking_status"] = 0.80     # Strong positive balance signal
custom_applicant["credit_history"] = -0.50     # Riskier past repayment
custom_applicant["duration_months"] = np.nan   # Missing input -> triggers fallback

print_result("Custom Simulated Applicant (with missing duration_months)", score_single_applicant(custom_applicant))