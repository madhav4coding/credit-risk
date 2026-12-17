import numpy as np
import pandas as pd

# 1. Load the train and test sets created in Step 1
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

TARGET = "default"
feature_cols = [c for c in train_df.columns if c != TARGET]

# Identify numeric vs categorical columns
numeric_cols = train_df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in feature_cols if c not in numeric_cols]


def compute_woe_iv_for_feature(df_train, col, target=TARGET, n_bins=5, eps=1e-6):
    """
    Computes a WoE summary table and total IV for a single feature on training data.
    For numeric features, creates quantile bins (up to n_bins unique edges).
    For categorical features, treats each category as a bin.
    """
    s = df_train[col]
    y = df_train[target]

    # Build bin labels/intervals on training data only
    if col in numeric_cols:
        # qcut creates buckets with roughly equal number of rows
        # duplicates='drop' prevents crashes if many rows share the same value
        binned, edges = pd.qcut(s, q=n_bins, retbins=True, duplicates="drop")
        bin_series = binned.astype(str)
        bin_meta = {"type": "numeric", "edges": edges.tolist()}
    else:
        bin_series = s.fillna("MISSING").astype(str)
        bin_meta = {"type": "categorical", "edges": None}

    temp = pd.DataFrame({"bin": bin_series, "bad": y, "good": 1 - y})
    summary = temp.groupby("bin", observed=False).agg(
        total=("bad", "count"),
        bad=("bad", "sum"),
        good=("good", "sum"),
    ).reset_index()

    total_good = summary["good"].sum()
    total_bad = summary["bad"].sum()

    # Share of total goods and total bads in each bin
    # Add eps only inside log/ratio protection so zero counts don't divide by zero
    good_rate_share = summary["good"] / max(total_good, 1)
    bad_rate_share = summary["bad"] / max(total_bad, 1)

    # Smooth ratios slightly if either share is 0
    adj_good = np.where(good_rate_share == 0, eps, good_rate_share)
    adj_bad = np.where(bad_rate_share == 0, eps, bad_rate_share)

    summary["event_rate_pct"] = (summary["bad"] / summary["total"]) * 100
    summary["dist_good"] = good_rate_share
    summary["dist_bad"] = bad_rate_share
    summary["woe"] = np.log(adj_good / adj_bad)
    summary["iv_contrib"] = (good_rate_share - bad_rate_share) * summary["woe"]

    iv_total = float(summary["iv_contrib"].sum())

    # Build a lookup dictionary: bin_label -> woe value
    woe_map = dict(zip(summary["bin"], summary["woe"]))
    # Fallback WoE for unseen categories in test/production data = 0.0 (neutral)
    woe_map["__UNSEEN__"] = 0.0

    return summary, iv_total, woe_map, bin_meta


def apply_binning_and_woe(df, col, bin_meta, woe_map, n_bins=5):
    """
    Applies learned bin boundaries and WoE values to any dataset (train or test).
    """
    if bin_meta["type"] == "numeric":
        edges = np.array(bin_meta["edges"], dtype=float)
        # Extend outer edges to -inf and +inf so unseen extreme values still land in a bin
        edges[0] = -np.inf
        edges[-1] = np.inf
        bins = pd.cut(df[col], bins=edges, include_lowest=True).astype(str)
    else:
        bins = df[col].fillna("MISSING").astype(str)

    # Map unseen categories to "__UNSEEN__"
    valid_keys = set(woe_map.keys()) - {"__UNSEEN__"}
    mapped_bins = bins.where(bins.isin(valid_keys), other="__UNSEEN__")
    woe_values = mapped_bins.map(woe_map).astype(float)
    return mapped_bins, woe_values


# 2. Run WoE & IV across all features and rank them by IV
iv_records = []
woe_maps = {}
bin_metas = {}
tables = {}

train_woe_df = pd.DataFrame(index=train_df.index)
test_woe_df = pd.DataFrame(index=test_df.index)

for col in feature_cols:
    summary, iv_val, woe_map, bin_meta = compute_woe_iv_for_feature(train_df, col, n_bins=5)
    iv_records.append({"feature": col, "type": bin_meta["type"], "iv": iv_val, "n_bins": len(summary)})
    woe_maps[col] = woe_map
    bin_metas[col] = bin_meta
    tables[col] = summary

    _, tr_woe = apply_binning_and_woe(train_df, col, bin_meta, woe_map)
    _, te_woe = apply_binning_and_woe(test_df, col, bin_meta, woe_map)
    train_woe_df[col] = tr_woe
    test_woe_df[col] = te_woe

iv_ranking = pd.DataFrame(iv_records).sort_values("iv", ascending=False).reset_index(drop=True)

print("=== Top 12 Features Ranked by Information Value (IV) ===")
print(iv_ranking.head(12).to_string(index=False))

print("\n=== Bottom 5 Features by IV ===")
print(iv_ranking.tail(5).to_string(index=False))

# Inspect the detailed bin table for the #1 strongest feature
top_col = iv_ranking.loc[0, "feature"]
print(f"\n=== Detailed Bin Table for Top Feature: '{top_col}' ===")
print(tables[top_col].to_string(index=False))

# Save WoE-transformed features + target for upcoming modeling steps
train_woe_df[TARGET] = train_df[TARGET].values
test_woe_df[TARGET] = test_df[TARGET].values

train_woe_df.to_csv("train_woe.csv", index=False)
test_woe_df.to_csv("test_woe.csv", index=False)
print("\nSaved train_woe.csv and test_woe.csv.")