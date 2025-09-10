import os
import pandas as pd
import numpy as np

# Paths relative to repository root
BASE = os.path.dirname(os.path.dirname(__file__))
RAW_DIR = os.path.join(BASE, "data", "raw")
PROC_DIR = os.path.join(BASE, "data", "processed")
LOG_DIR = os.path.join(BASE, "logs")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

def parse_dt(val: str):
    """Parse dates in DD/MM/YYYY HH:MM or fallback to pandas default."""
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S"):
        try:
            return pd.to_datetime(val, format=fmt)
        except Exception:
            continue
    try:
        return pd.to_datetime(val)
    except Exception:
        return pd.NaT

def main():
    d1_path = os.path.join(RAW_DIR, "dataset1.csv")
    d2_path = os.path.join(RAW_DIR, "dataset2.csv")
    d1 = pd.read_csv(d1_path)
    d2 = pd.read_csv(d2_path)

    # Parse datetime columns for dataset1
    for col in ["start_time", "rat_period_start", "rat_period_end", "sunset_time"]:
        if col in d1.columns:
            d1[col] = d1[col].astype(str).apply(parse_dt)

    # Convert numeric columns for dataset1
    for col in ["bat_landing_to_food", "seconds_after_rat_arrival", "risk", "reward", "month", "hours_after_sunset", "season"]:
        if col in d1.columns:
            d1[col] = pd.to_numeric(d1[col], errors="coerce")

    # Correct cases where rat_period_start > rat_period_end
    mask = (d1["rat_period_start"] > d1["rat_period_end"]) & d1["rat_period_end"].notna()
    if mask.any():
        tmp = d1.loc[mask, "rat_period_start"].copy()
        d1.loc[mask, "rat_period_start"] = d1.loc[mask, "rat_period_end"]
        d1.loc[mask, "rat_period_end"] = tmp

    # Log missingness for dataset1
    d1.isna().mean().sort_values(ascending=False).to_frame("missing_fraction").to_csv(
        os.path.join(LOG_DIR, "missingness_dataset1.csv")
    )

    # Save cleaned dataset1
    d1.to_csv(os.path.join(PROC_DIR, "dataset1_clean.csv"), index=False)

    # Parse datetime column for dataset2
    if "time" in d2.columns:
        d2["time"] = d2["time"].astype(str).apply(parse_dt)

    # Convert numeric columns for dataset2
    for col in ["month", "hours_after_sunset", "bat_landing_number", "food_availability", "rat_minutes", "rat_arrival_number"]:
        if col in d2.columns:
            d2[col] = pd.to_numeric(d2[col], errors="coerce")

    # Log missingness for dataset2
    d2.isna().mean().sort_values(ascending=False).to_frame("missing_fraction").to_csv(
        os.path.join(LOG_DIR, "missingness_dataset2.csv")
    )

    # Save cleaned dataset2
    d2.to_csv(os.path.join(PROC_DIR, "dataset2_clean.csv"), index=False)
    print("Processed datasets saved.")

if __name__ == "__main__":
    main()