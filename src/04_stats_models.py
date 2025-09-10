import os
import pandas as pd
import numpy as np
import math
from scipy import stats
import statsmodels.formula.api as smf

BASE = os.path.dirname(os.path.dirname(__file__))
PROC_DIR = os.path.join(BASE, "data", "processed")
STATS_DIR = os.path.join(BASE, "reports", "stats")
os.makedirs(STATS_DIR, exist_ok=True)

def run_stats():
    d1 = pd.read_csv(os.path.join(PROC_DIR, "dataset1_clean.csv"))
    results = {}
    # Normality and group comparison for bat_landing_to_food by overlap
    if {"bat_landing_to_food", "overlap"}.issubset(d1.columns):
        x0 = d1.loc[d1["overlap"] == 0, "bat_landing_to_food"].dropna()
        x1 = d1.loc[d1["overlap"] == 1, "bat_landing_to_food"].dropna()
        # Shapiro on samples (limit size for performance)
        n0p = stats.shapiro(x0.sample(min(len(x0), 500), random_state=0))[1] if len(x0) >= 3 else np.nan
        n1p = stats.shapiro(x1.sample(min(len(x1), 500), random_state=0))[1] if len(x1) >= 3 else np.nan
        use_t = False
        if not np.isnan(n0p) and not np.isnan(n1p):
            if n0p > 0.05 and n1p > 0.05 and len(x0) > 30 and len(x1) > 30:
                use_t = True
        if use_t:
            statistic, p_value = stats.ttest_ind(x0, x1, equal_var=False, nan_policy='omit')
            test_name = "Welch t-test"
        else:
            statistic, p_value = stats.mannwhitneyu(x0, x1, alternative='two-sided')
            test_name = "Mann–Whitney U"
        pd.DataFrame([
            {
                "no_overlap_mean": x0.mean() if len(x0) > 0 else None,
                "overlap_mean": x1.mean() if len(x1) > 0 else None,
                "normality_p_no_overlap": n0p,
                "normality_p_overlap": n1p,
                "test_used": test_name,
                "statistic": statistic,
                "p_value": p_value,
            }
        ]).to_csv(os.path.join(STATS_DIR, "hesitation_test.csv"), index=False)
    # Two-proportion z-tests for risk and reward by overlap
    def proportion_z(success_a, size_a, success_b, size_b):
        if size_a == 0 or size_b == 0:
            return (np.nan, np.nan)
        p_pool = (success_a + success_b) / (size_a + size_b)
        se = math.sqrt(p_pool * (1 - p_pool) * (1 / size_a + 1 / size_b))
        if se == 0 or np.isnan(se):
            return (np.nan, np.nan)
        z = ((success_a / size_a) - (success_b / size_b)) / se
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        return (z, p)
    if {"risk", "overlap"}.issubset(d1.columns):
        r0 = d1.loc[d1["overlap"] == 0, "risk"].dropna()
        r1 = d1.loc[d1["overlap"] == 1, "risk"].dropna()
        z_risk, p_risk = proportion_z(r1.sum(), len(r1), r0.sum(), len(r0))
    else:
        z_risk = p_risk = np.nan
    if {"reward", "overlap"}.issubset(d1.columns):
        rw0 = d1.loc[d1["overlap"] == 0, "reward"].dropna()
        rw1 = d1.loc[d1["overlap"] == 1, "reward"].dropna()
        z_rew, p_rew = proportion_z(rw1.sum(), len(rw1), rw0.sum(), len(rw0))
    else:
        z_rew = p_rew = np.nan
    pd.DataFrame([
        {
            "risk_overlap_z": z_risk,
            "risk_overlap_p": p_risk,
            "reward_overlap_z": z_rew,
            "reward_overlap_p": p_rew,
        }
    ]).to_csv(os.path.join(STATS_DIR, "proportion_tests_overlap.csv"), index=False)
    # Logistic regression for risk
    if {"risk", "overlap", "proximity_bucket", "hours_after_sunset"}.issubset(d1.columns):
        model_data = d1[["risk", "overlap", "proximity_bucket", "hours_after_sunset"]].dropna().copy()
        # collapse unexpected levels to "no_rat"
        valid = {"no_rat", "<=30s", "31–120s", ">120s"}
        model_data.loc[~model_data["proximity_bucket"].isin(valid), "proximity_bucket"] = "no_rat"
        try:
            model = smf.logit(
                formula="risk ~ overlap + C(proximity_bucket) + hours_after_sunset",
                data=model_data,
            ).fit(disp=False, maxiter=100)
            conf = model.conf_int()
            summary_df = pd.DataFrame({
                "term": model.params.index,
                "odds_ratio": np.exp(model.params.values),
                "ci_lower": np.exp(conf[0].values),
                "ci_upper": np.exp(conf[1].values),
                "p_value": model.pvalues.values,
            })
            summary_df.to_csv(os.path.join(STATS_DIR, "logistic_model_risk_OR.csv"), index=False)
            with open(os.path.join(STATS_DIR, "logistic_model_summary.txt"), "w") as f:
                f.write(model.summary().as_text())
        except Exception as e:
            with open(os.path.join(STATS_DIR, "logistic_model_error.txt"), "w") as f:
                f.write(str(e))
    print("Statistical analysis complete.")

if __name__ == "__main__":
    run_stats()