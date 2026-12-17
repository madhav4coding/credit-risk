# Credit Risk Scorecard & Governance Pipeline (NumPy)

An end-to-end credit risk modeling, scorecard scaling, validation, governance, and Expected Credit Loss (ECL) stress-testing pipeline built from scratch in Python and NumPy on the UCI German Credit dataset (1,000 records: 800 train / 200 test).

## Pipeline (`01`–`10`)
- `01_data_prep.py` — Data preparation, target encoding, and train/test split.
- `02_woe_iv.py` — Feature binning, Weight of Evidence (WoE), and Information Value (IV).
- `03_monotonicity.py` — Adjacent bin merging to enforce monotonic risk trends.
- `04_pd_model.py` — Feature selection (`IV >= 0.02`) and gradient-descent logistic regression with L2 regularization.
- `05_scorecard.py` — Maps log-odds to credit scores (`Base = 600` at `1:10` bad odds, `PDO = 50`) and per-feature point contributions.
- `06_validation.py` — Computes ROC-AUC, Gini, KS statistic, and Population Stability Index (PSI).
- `07_governance_and_ecl.py` — Generates borrower reason codes (negative drags vs. positive lifts), quartile risk bands (`Q1`–`Q4`), and baseline vs. stressed portfolio `ECL` (`PD * LGD * EAD`).
- `08_cutoffs_and_edge_cases.py` — Simulates approval cutoff trade-offs (`450`–`550`) and handles missing/non-finite WoE inputs via neutral `WoE = 0.0` fallbacks.
- `09_single_applicant_scorer.py` — Scores individual borrowers with decision thresholds (`APPROVE`, `MANUAL REVIEW`, `DECLINE`), reason codes, and fallback tracking.
- `10_randomlyPicked.py` — Picks and scores a random test borrower to inspect decisions and reason codes on demand.

## Key Results (Test Set, n = 200)
- **Discrimination:** ROC-AUC `0.8096` (Train `0.8087`), Gini `0.6192` (Train `0.6174`), KS `51.88%` (Train `48.53%`).
- **Stability:** Baseline score `PSI` `0.0647` (`< 0.10` governance threshold).
- **Risk Quartiles:** Actual default rates step down from `64.0%` (`High-Risk Q1`) to `4.0%` (`Prime Q4`).
- **ECL Stress Test (`LGD = 45%`, `+25%` PD shock):** Baseline ECL `92,106.18` -> Stressed ECL `115,072.43` (`+22,966.25`, stressed PD `PSI` `0.1695`).