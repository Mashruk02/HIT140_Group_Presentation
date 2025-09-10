import os
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.dirname(__file__))
PROC_DIR = os.path.join(BASE, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)

def create_features():
    # Load cleaned data
    d1_path = os.path.join(PROC_DIR, "dataset1_clean.csv")
    d2_path = os.path.join(PROC_DIR, "dataset2_clean.csv")
    d1 = pd.read_csv(d1_path)
    d2 = pd.read_csv(d2_path)

    # Convert datetimes where necessary
    for col in ["start_time", "rat_period_start", "rat_period_end"]:
        if col in d1.columns:
            d1[col] = pd.to_datetime(d1[col], errors="coerce")

    # Overlap: 1 if start_time within rat period
    if set(["start_time", "rat_period_start", "rat_period_end"]).issubset(d1.columns):
        d1["overlap"] = ((d1["start_time"] >= d1["rat_period_start"]) & (d1["start_time"] <= d1["rat_period_end"])).astype(int)
    else:
        d1["overlap"] = 0

    # Proximity bucket based on seconds_after_rat_arrival
    def prox_bucket(row):
        s = row.get("seconds_after_rat_arrival", np.nan)
        if pd.isna(s) or row.get("overlap", 0) == 0:
            return "no_rat"
        try:
            s = float(s)
        except Exception:
            return "no_rat"
        if s <= 30:
            return "<=30s"
        if s <= 120:
            return "31–120s"
        return ">120s"
    if "seconds_after_rat_arrival" in d1.columns:
        d1["proximity_bucket"] = d1.apply(prox_bucket, axis=1)
    else:
        d1["proximity_bucket"] = "no_rat"

    # Season label mapping (0→Winter, 1→Spring); if no season column, derive from month
    if "season" in d1.columns:
        d1["season_label"] = d1["season"].map({0: "Winter", 1: "Spring"}).fillna("Unknown")
    else:
        def season_from_month(m):
            try:
                m = int(m)
            except Exception:
                return "Unknown"
            if m in [12, 1, 2, 3]:
                return "Winter"
            elif m in [4, 5, 6, 7, 8, 9]:
                return "Spring"
            return "Unknown"
        d1["season_label"] = d1["month"].apply(season_from_month)

    # Save back
    d1.to_csv(os.path.join(PROC_DIR, "dataset1_clean.csv"), index=False)

    # Dataset2: compute rat_minutes_tercile per date
    if "time" in d2.columns:
        d2["time"] = pd.to_datetime(d2["time"], errors="coerce")
        d2["date"] = d2["time"].dt.date
    else:
        d2["date"] = None
    if "rat_minutes" in d2.columns:
        def terciles(vals):
            if vals.notna().sum() == 0:
                return pd.Series(["med"] * len(vals), index=vals.index)
            q = vals.quantile([0.3333, 0.6666])
            q1, q2 = q.iloc[0], q.iloc[1]
            return vals.apply(lambda v: "med" if pd.isna(v) else ("low" if v <= q1 else ("med" if v <= q2 else "high")))
        d2["rat_minutes_tercile"] = d2.groupby("date")["rat_minutes"].transform(terciles)
    else:
        d2["rat_minutes_tercile"] = "med"

    d2.to_csv(os.path.join(PROC_DIR, "dataset2_clean.csv"), index=False)
    print("Feature engineering complete.")

if __name__ == "__main__":
    create_features()