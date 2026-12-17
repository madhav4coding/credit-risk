import numpy as np
import pandas as pd

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

TARGET = "default"
feature_cols = [c for c in train_df.columns if c != TARGET]
numeric_cols = train_df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in feature_cols if c not in numeric_cols]


def compute_woe_from_counts(df_bins, eps=1e-6):
    """Adds WoE and IV contribution columns given 'good' and 'bad' counts per bin."""
    total_good = df_bins["good"].sum()
    total_bad = df_bins["bad"].sum()

    dist_good = df_bins["good"] / max(total_good, 1)
    dist_bad = df_bins["bad"] / max(total_bad, 1)

    adj_good = np.where(dist_good == 0, eps, dist_good)
    adj_bad = np.where(dist_bad == 0, eps, dist_bad)

    out = df_bins.copy()
    out["dist_good"] = dist_good
    out["dist_bad"] = dist_bad
    out["woe"] = np.log(adj_good / adj_bad)
    out["iv_contrib"] = (dist_good - dist_bad) * out["woe"]
    return out


def build_initial_numeric_bins(df, col, target=TARGET, n_bins=5):
    """Creates ordered numeric intervals from training data quantiles."""
    _, edges = pd.qcut(df[col], q=n_bins, retbins=True, duplicates="drop")
    edges = np.array(edges, dtype=float)
    edges[0] = -np.inf
    edges[-1] = np.inf

    cats = pd.cut(df[col], bins=edges, include_lowest=True)
    y = df[target]

    rows = []
    for i in range(len(edges) - 1):
        low, high = float(edges[i]), float(edges[i + 1])
        mask = cats == cats.cat.categories[i]
        total = int(mask.sum())
        bad = int(y[mask].sum())
        good = total - bad
        rate = (bad / total) if total > 0 else 0.0
        rows.append({
            "low": low,
            "high": high,
            "label": f"({low:.2f}, {high:.2f}]",
            "total": total,
            "bad": bad,
            "good": good,
            "bad_rate": rate,
        })

    return pd.DataFrame(rows)


def is_monotonic(rates, direction="increasing"):
    """Checks if default rates move consistently in one direction."""
    arr = np.asarray(rates, dtype=float)
    if len(arr) <= 1:
        return True
    diffs = np.diff(arr)
    if direction == "increasing":
        return bool(np.all(diffs >= -1e-12))
    return bool(np.all(diffs <= 1e-12))


def enforce_monotonicity(bin_df, direction="auto", eps=1e-6):
    """Merges adjacent bins until default rate is monotonic or 1 bin remains."""
    df_bins = bin_df[bin_df["total"] > 0].reset_index(drop=True).copy()
    logs = []

    if len(df_bins) <= 1:
        return compute_woe_from_counts(df_bins, eps=eps), logs

    if direction == "auto":
        direction = "increasing" if df_bins["bad_rate"].iloc[-1] >= df_bins["bad_rate"].iloc[0] else "decreasing"

    while len(df_bins) > 1 and not is_monotonic(df_bins["bad_rate"].values, direction=direction):
        rates = df_bins["bad_rate"].values
        merged_this_pass = False

        for i in range(len(df_bins) - 1):
            violates = (
                (rates[i + 1] < rates[i] - 1e-12)
                if direction == "increasing"
                else (rates[i + 1] > rates[i] + 1e-12)
            )
            if violates:
                left = df_bins.iloc[i]
                right = df_bins.iloc[i + 1]

                new_total = int(left["total"] + right["total"])
                new_bad = int(left["bad"] + right["bad"])
                new_good = int(left["good"] + right["good"])
                new_low = float(left["low"])
                new_high = float(right["high"])
                new_rate = (new_bad / new_total) if new_total > 0 else 0.0

                logs.append(
                    f"Merged {left['label']} (rate={left['bad_rate']:.2%}) + "
                    f"{right['label']} (rate={right['bad_rate']:.2%}) -> "
                    f"({new_low:.2f}, {new_high:.2f}] (rate={new_rate:.2%}, dir={direction})"
                )

                merged_row = pd.DataFrame([{
                    "low": new_low,
                    "high": new_high,
                    "label": f"({new_low:.2f}, {new_high:.2f}]",
                    "total": new_total,
                    "bad": new_bad,
                    "good": new_good,
                    "bad_rate": new_rate,
                }])

                df_bins = pd.concat(
                    [df_bins.iloc[:i], merged_row, df_bins.iloc[i + 2:]],
                    ignore_index=True,
                )
                merged_this_pass = True
                break

        if not merged_this_pass:
            break

    return compute_woe_from_counts(df_bins, eps=eps), logs


def map_numeric_woe(series, clean_bins_df):
    """Maps a numeric series to WoE using final merged numeric bin intervals."""
    edges = np.array(
        [clean_bins_df["low"].iloc[0]] + clean_bins_df["high"].tolist(),
        dtype=float,
    )
    edges[0] = -np.inf
    edges[-1] = np.inf

    cats = pd.cut(series, bins=edges, include_lowest=True)
    interval_to_woe = dict(zip(cats.cat.categories, clean_bins_df["woe"].tolist()))
    return cats.map(interval_to_woe).astype(float)


def compute_categorical_woe(df_tr, df_te, col, target=TARGET, eps=1e-6):
    """Computes WoE on training categorical bins and maps to train & test."""
    s_tr = df_tr[col].fillna("MISSING").astype(str)
    s_te = df_te[col].fillna("MISSING").astype(str)
    y_tr = df_tr[target]

    temp = pd.DataFrame({"bin": s_tr, "bad": y_tr, "good": 1 - y_tr})
    summary = temp.groupby("bin", observed=False).agg(
        total=("bad", "count"),
        bad=("bad", "sum"),
        good=("good", "sum"),
    ).reset_index()

    summary = compute_woe_from_counts(summary, eps=eps)
    woe_map = dict(zip(summary["bin"], summary["woe"]))
    woe_map["__UNSEEN__"] = 0.0

    valid_keys = set(woe_map.keys()) - {"__UNSEEN__"}
    tr_mapped = s_tr.where(s_tr.isin(valid_keys), other="__UNSEEN__").map(woe_map).astype(float)
    te_mapped = s_te.where(s_te.isin(valid_keys), other="__UNSEEN__").map(woe_map).astype(float)

    return tr_mapped, te_mapped, float(summary["iv_contrib"].sum())


train_mono_woe = pd.DataFrame(index=train_df.index)
test_mono_woe = pd.DataFrame(index=test_df.index)
iv_summary = []

print("=== Numeric Feature Monotonicity Report ===\n")
for col in numeric_cols:
    init_bins = build_initial_numeric_bins(train_df, col, n_bins=5)
    iv_before = float(compute_woe_from_counts(init_bins)["iv_contrib"].sum())
    clean_bins, logs = enforce_monotonicity(init_bins, direction="auto")
    iv_after = float(clean_bins["iv_contrib"].sum())

    train_mono_woe[col] = map_numeric_woe(train_df[col], clean_bins)
    test_mono_woe[col] = map_numeric_woe(test_df[col], clean_bins)

    iv_summary.append({
        "feature": col,
        "type": "numeric",
        "iv_before": iv_before,
        "iv_after": iv_after,
        "final_bins": len(clean_bins),
    })

    print(f"Feature: {col} | Bins: {len(clean_bins)} | IV: {iv_before:.4f} -> {iv_after:.4f}")
    if not logs:
        print("  -> Already monotonic (no merges needed).")
    else:
        for line in logs:
            print(f"  -> {line}")
    print(clean_bins[["label", "total", "bad", "bad_rate", "woe"]].to_string(index=False))
    print("-" * 65)

for col in categorical_cols:
    tr_w, te_w, cat_iv = compute_categorical_woe(train_df, test_df, col)
    train_mono_woe[col] = tr_w
    test_mono_woe[col] = te_w
    iv_summary.append({
        "feature": col,
        "type": "categorical",
        "iv_before": cat_iv,
        "iv_after": cat_iv,
        "final_bins": int(train_df[col].nunique()),
    })

train_mono_woe[TARGET] = train_df[TARGET].values
test_mono_woe[TARGET] = test_df[TARGET].values

train_mono_woe.to_csv("train_woe_mono.csv", index=False)
test_mono_woe.to_csv("test_woe_mono.csv", index=False)

print("\n=== Updated Feature Ranking (Post-Monotonicity) ===")
rank_df = pd.DataFrame(iv_summary).sort_values("iv_after", ascending=False).reset_index(drop=True)
print(rank_df.to_string(index=False))
print("\nSaved train_woe_mono.csv and test_woe_mono.csv.")