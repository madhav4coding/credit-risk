import numpy as np
import pandas as pd

# 1. Load monotonic WoE train and test datasets
train_df = pd.read_csv("train_woe_mono.csv")
test_df = pd.read_csv("test_woe_mono.csv")

TARGET = "default"
all_features = [c for c in train_df.columns if c != TARGET]


def feature_iv_from_woe(df_tr, col, target=TARGET):
    """Computes Information Value (IV) from WoE values and binary default target."""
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


# Keep features with meaningful signal (IV >= 0.02)
iv_map = {col: feature_iv_from_woe(train_df, col) for col in all_features}
selected_features = [col for col, iv_val in iv_map.items() if iv_val >= 0.02]

print(f"Selected {len(selected_features)} features (IV >= 0.02) out of {len(all_features)}:")
for col in sorted(selected_features, key=lambda c: iv_map[c], reverse=True):
    print(f"  - {col:24s} | IV = {iv_map[col]:.4f}")

X_train = train_df[selected_features].to_numpy(dtype=float)
y_train = train_df[TARGET].to_numpy(dtype=float)

X_test = test_df[selected_features].to_numpy(dtype=float)
y_test = test_df[TARGET].to_numpy(dtype=float)


def sigmoid(z):
    """Squashes any number z into a probability between 0 and 1."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def compute_loss(y_true, y_pred, weights, l2_reg=0.01):
    """Measures prediction error (log-loss) plus a small penalty on huge weights."""
    eps = 1e-15
    p = np.clip(y_pred, eps, 1.0 - eps)
    bce = -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
    penalty = 0.5 * l2_reg * np.sum(weights ** 2)
    return float(bce + penalty)


def fit_logistic_regression(X, y, lr=0.05, epochs=1500, l2_reg=0.01):
    """Learns feature weights and bias step-by-step using gradient descent."""
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0
    loss_history = []

    for epoch in range(epochs):
        z = X @ w + b
        p = sigmoid(z)

        error = p - y
        dw = (X.T @ error) / n_samples + l2_reg * w
        db = float(np.mean(error))

        w -= lr * dw
        b -= lr * db

        if (epoch + 1) % 300 == 0 or epoch == 0:
            loss_history.append((epoch + 1, compute_loss(y, p, w, l2_reg=l2_reg)))

    return w, b, loss_history


# 2. Train on training data only
weights, bias, history = fit_logistic_regression(
    X_train, y_train, lr=0.05, epochs=1500, l2_reg=0.01
)

print("\n=== Training Loss Progression ===")
for ep, l_val in history:
    print(f"  Epoch {ep:4d} | Loss: {l_val:.4f}")

# 3. Predict PD on train and test sets
train_pd = sigmoid(X_train @ weights + bias)
test_pd = sigmoid(X_test @ weights + bias)

train_bce = compute_loss(y_train, train_pd, weights, l2_reg=0.0)
test_bce = compute_loss(y_test, test_pd, weights, l2_reg=0.0)

print(f"\nLog-Loss (Train): {train_bce:.4f}")
print(f"Log-Loss (Test):  {test_bce:.4f}")
print(f"Mean Predicted PD (Train): {train_pd.mean()*100:.2f}% (Actual: {y_train.mean()*100:.2f}%)")
print(f"Mean Predicted PD (Test):  {test_pd.mean()*100:.2f}% (Actual: {y_test.mean()*100:.2f}%)")

print("\n=== Learned Feature Weights ===")
for col, weight_val in sorted(zip(selected_features, weights), key=lambda t: abs(t[1]), reverse=True):
    print(f"  {col:24s} | weight = {weight_val:+.4f}")
print(f"  {'intercept (bias)':24s} | bias   = {bias:+.4f}")

pd.DataFrame({"actual_default": y_train.astype(int), "pd": train_pd}).to_csv("train_pd.csv", index=False)
pd.DataFrame({"actual_default": y_test.astype(int), "pd": test_pd}).to_csv("test_pd.csv", index=False)
print("\nSaved train_pd.csv and test_pd.csv.")