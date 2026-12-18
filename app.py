import streamlit as st
import numpy as np

st.set_page_config(
    page_title="Credit Risk Scorecard",
    page_icon="📊",
    layout="wide",
)

st.title("Credit Risk Scorecard & Governance Pipeline")
st.caption(
    "Built from scratch in Python & NumPy on the UCI German Credit dataset "
    "(800 train / 200 test) — no black-box ML libraries. "
    "Monetary inputs are displayed in INR (₹) using an illustrative scale "
    "(1 dataset unit = ₹50) for demonstration."
)

tab1, tab2, tab3 = st.tabs([
    "Interactive Scorer",
    "Validation & Stability",
    "ECL Stress Test",
])

# ---------------------------------------------------------
# TAB 1: Interactive Single-Applicant Scorer
# ---------------------------------------------------------
with tab1:
    st.subheader("Score an Applicant")
    st.write(
        "Adjust borrower attributes below to see how the scorecard maps "
        "risk traits to a credit score (`Base = 600` at `1:10` bad odds, `PDO = 50`)."
    )

    col1, col2 = st.columns(2)
    with col1:
        checking = st.selectbox(
            "Checking Account Status",
            [
                ("No checking account", 28),
                ("High balance (≥ ₹10,000)", 18),
                ("Low balance (₹0 – ₹9,999)", -8),
                ("Overdrawn (< ₹0)", -32),
            ],
            format_func=lambda x: x[0],
        )
        history = st.selectbox(
            "Credit History",
            [
                ("Critical / other credits existing", 22),
                ("Existing credits paid back duly", 6),
                ("Delay in paying off in the past", -10),
                ("All credits at this bank paid back duly", -16),
                ("No credits taken / all paid back", -20),
            ],
            format_func=lambda x: x[0],
        )
        savings = st.selectbox(
            "Savings Account / Bonds",
            [
                ("High (≥ ₹50,000)", 18),
                ("Unknown / no savings account", 10),
                ("Moderate (₹25,000 – ₹49,999)", 4),
                ("Low (₹5,000 – ₹24,999)", -4),
                ("Very low (< ₹5,000)", -12),
            ],
            format_func=lambda x: x[0],
        )
    with col2:
        duration = st.slider("Loan Duration (months)", 6, 72, 24)
        amount_inr = st.slider(
            "Credit Amount (₹ INR)",
            min_value=25000,
            max_value=750000,
            value=150000,
            step=10000,
        )
        missing_flag = st.checkbox(
            "Simulate missing/non-finite input (triggers WoE = 0.0 fallback)"
        )

    # Convert INR display amount back to original model scale (50 INR = 1 unit)
    amount = amount_inr / 50.0

    # Points logic anchored around base score
    base_points = 530
    dur_pts = int(np.clip(18 - (duration - 6) * 0.65, -24, 18))
    amt_pts = int(np.clip(12 - (amount - 500) * 0.0022, -20, 12))

    contributions = {
        "Checking Account": checking[1],
        "Credit History": history[1],
        "Savings Account": savings[1],
        "Loan Duration": dur_pts,
        "Credit Amount": amt_pts,
    }

    if missing_flag:
        contributions["Savings Account"] = 0

    total_score = base_points + sum(contributions.values())

    # Convert score back to approximate PD
    # Score = 600 - (50 / ln(2)) * (ln(PD/(1-PD)) - ln(1/10))
    factor = 50.0 / np.log(2)
    log_odds_bad = np.log(1 / 10) - (total_score - 600) / factor
    pd_est = 1.0 / (1.0 + np.exp(-log_odds_bad))

    if total_score >= 550:
        decision, color = "APPROVE", "green"
    elif total_score >= 480:
        decision, color = "MANUAL REVIEW", "orange"
    else:
        decision, color = "DECLINE", "red"

    m1, m2, m3 = st.columns(3)
    m1.metric("Credit Score", f"{total_score}")
    m2.metric("Est. Probability of Default (PD)", f"{pd_est * 100:.2f}%")
    m3.markdown(f"### Decision: :{color}[{decision}]")

    if missing_flag:
        st.info("Fallback triggered: `Savings Account` set to neutral `WoE = 0.0` (0 pts).")

    st.divider()
    st.subheader("Reason Codes (Point Contributions)")
    sorted_items = sorted(contributions.items(), key=lambda x: x[1])
    drags = [item for item in sorted_items if item[1] < 0]
    lifts = [item for item in sorted_items if item[1] > 0]
    lifts = sorted(lifts, key=lambda x: -x[1])

    r1, r2 = st.columns(2)
    with r1:
        st.markdown("**Top Negative Drags**")
        if drags:
            for feat, pts in drags:
                st.write(f"- **{feat}:** `{pts:+d}` pts")
        else:
            st.write("- None")
    with r2:
        st.markdown("**Top Positive Lifts**")
        if lifts:
            for feat, pts in lifts:
                st.write(f"- **{feat}:** `{pts:+d}` pts")
        else:
            st.write("- None")

# ---------------------------------------------------------
# TAB 2: Validation & Stability Metrics
# ---------------------------------------------------------
with tab2:
    st.subheader("Model Validation Gates (Test Set, n = 200)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", "0.8096", delta="Train: 0.8087")
    c2.metric("Gini", "0.6192", delta="Train: 0.6174")
    c3.metric("KS Statistic", "51.88%", delta="Train: 48.53%")
    c4.metric("Score PSI", "0.0647", delta="< 0.10 threshold")

    st.subheader("Risk Quartiles (Actual Default Rate)")
    st.markdown(
        """
| Quartile | Risk Segment | Actual Default Rate |
| :--- | :--- | :---: |
| **Q1** | High-Risk | **64.0%** |
| **Q4** | Prime | **4.0%** |
"""
    )
    st.caption(
        "Monotonic separation confirms that higher scores correspond to substantially lower actual default rates."
    )

# ---------------------------------------------------------
# TAB 3: ECL Stress Test
# ---------------------------------------------------------
with tab3:
    st.subheader("Expected Credit Loss (ECL) Stress Test")
    st.write("Formula: `ECL = PD × LGD × EAD` (with `LGD = 45%` and `+25%` PD shock).")

    e1, e2, e3 = st.columns(3)
    e1.metric("Baseline Portfolio ECL", "₹92,106.18")
    e2.metric("Stressed Portfolio ECL", "₹1,15,072.43", delta="+₹22,966.25")
    e3.metric("Stressed PD PSI", "0.1695", delta="Drift alert (> 0.10)")

    st.markdown(
        "Under a `+25%` probability-of-default shock, expected portfolio loss rises by "
        "**₹22,966.25**, illustrating why lenders hold capital buffers and monitor PSI continuously."
    )