import numpy as np
import pandas as pd

# Reuse our training/test WoE features and train our weights/bias cleanly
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

# Scorecard scaling parameters:
# Higher score = LOWER risk (safer borrower), matching standard credit scores.
# Since higher z = HIGHER default risk, score moves opposite to z:
#   Score = Offset - Factor * z
# where Factor = PDO / ln(2)
BASE_SCORE = 600.0
BASE_BAD_ODDS = 1.0 / 10.0  # 1 bad for every 10 good at base score
PDO = 50.0                   # Points to double bad odds

factor = PDO / np.log(2.0)
offset = BASE_SCORE + factor * np.log(BASE_BAD_ODDS)

n_features = len(selected_features)

# Distribute intercept evenly across features + base offset so total score = sum of feature points
base_points_per_feature = (offset - factor * bias) / n_features


def score_dataset(X_woe):
    """
    Returns:
      - total_scores: array of credit scores (higher = safer)
      - feature_points_df: point contribution of each feature per borrower
    """
    # Each feature's point contribution: base_points_per_feature - factor * (w_j * x_ij)
    pts_matrix = base_points_per_feature - factor * (X_woe * weights)
    total_scores = np.sum(pts_matrix, axis=1)
    pts_df = pd.DataFrame(pts_matrix, columns=[f"pts_{c}" for c in selected_features])
    return total_scores, pts_df


train_scores, train_pts = score_dataset(X_train)
test_scores, test_pts = score_dataset(X_test)
test_pds = sigmoid(X_test @ weights + bias)

print(f"Scaling Factor (PDO / ln(2)): {factor:.2f}")
print(f"Test Score Range: {test_scores.min():.1f} to {test_scores.max():.1f} | Mean: {test_scores.mean():.1f}\n")

preview = pd.DataFrame({
    "actual_default": y_test.astype(int),
    "pd_pct": np.round(test_pds * 100, 1),
    "credit_score": np.round(test_scores, 1),
})
print("=== First 10 Test Borrowers (Score vs. Predicted PD vs. Actual) ===")
print(preview.head(10).to_string(index=False))

# Compare average score of actual non-defaulters (0) vs actual defaulters (1)
print("\n=== Average Score by Actual Outcome (Test Set) ===")
print(preview.groupby("actual_default")[["credit_score", "pd_pct"]].mean().round(2).to_string())

# Save test scores for validation step
out_test = pd.concat([preview, test_pts], axis=1)
out_test.to_csv("test_scorecard.csv", index=False)
print("\nSaved test_scorecard.csv.")