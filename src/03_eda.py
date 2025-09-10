import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(__file__))
PROC_DIR = os.path.join(BASE, "data", "processed")
FIG_DIR = os.path.join(BASE, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def create_figures():
    d1 = pd.read_csv(os.path.join(PROC_DIR, "dataset1_clean.csv"))
    # Figure 1: hesitation by overlap
    if {"bat_landing_to_food", "overlap"}.issubset(d1.columns):
        data = d1[["bat_landing_to_food", "overlap"]].dropna()
        groups = [data[data["overlap"] == 0]["bat_landing_to_food"],
                  data[data["overlap"] == 1]["bat_landing_to_food"]]
        plt.figure()
        plt.boxplot(groups, labels=["No overlap", "Overlap"])
        plt.xlabel("Rat overlap")
        plt.ylabel("Bat landing to food (s)")
        plt.title("Hesitation by rat overlap")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "fig1_landing_to_food_by_overlap.png"), dpi=150)
        plt.close()
    # Figure 2: risk rate by proximity bucket
    if {"risk", "proximity_bucket"}.issubset(d1.columns):
        tab = d1.groupby("proximity_bucket")["risk"].agg(["mean", "count"]).rename(columns={"mean": "rate"})
        order = ["no_rat", "<=30s", "31–120s", ">120s"]
        tab = tab.reindex([o for o in order if o in tab.index])
        tab["se"] = np.sqrt(tab["rate"] * (1 - tab["rate"]) / tab["count"])
        tab["ci95"] = 1.96 * tab["se"]
        plt.figure()
        x = range(len(tab))
        plt.bar(x, tab["rate"].values)
        plt.errorbar(x, tab["rate"].values, yerr=tab["ci95"].values, fmt='none', capsize=4)
        plt.xticks(x, tab.index)
        plt.ylabel("Risk rate (risk=1)")
        plt.title("Risk-taking by proximity to rat arrival (95% CI)")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "fig2_risk_rate_by_proximity.png"), dpi=150)
        plt.close()
    # Figure 3: reward rate by overlap
    if {"reward", "overlap"}.issubset(d1.columns):
        tab2 = d1.groupby("overlap")["reward"].agg(["mean", "count"]).rename(columns={"mean": "rate"})
        tab2 = tab2.reindex([0, 1])
        tab2["se"] = np.sqrt(tab2["rate"] * (1 - tab2["rate"]) / tab2["count"])
        tab2["ci95"] = 1.96 * tab2["se"]
        plt.figure()
        x = [0, 1]
        plt.bar(x, tab2["rate"].values)
        plt.errorbar(x, tab2["rate"].values, yerr=tab2["ci95"].values, fmt='none', capsize=4)
        plt.xticks(x, ["No overlap", "Overlap"])
        plt.ylabel("Reward rate (reward=1)")
        plt.title("Reward by rat overlap (95% CI)")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "fig3_reward_rate_by_overlap.png"), dpi=150)
        plt.close()
    print("EDA figures created.")

if __name__ == "__main__":
    create_figures()