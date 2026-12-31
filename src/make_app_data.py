"""Make the small files that the app needs (saved in data/app/)."""
from pathlib import Path
import pandas as pd

from features import load_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "app"
OUT.mkdir(parents=True, exist_ok=True)

df = load_data()

# River levels from late August 2026 
recent = df[df["time"] >= "2026-08-27"]
recent[["station", "time", "water_level_m", "is_filled"]].to_csv(OUT / "levels.csv", index=False)

# One row per station: river, basin, location and flood limits
info = ["station", "river", "basin", "latitude", "longitude",
        "alert_level_m", "minor_flood_level_m", "major_flood_level_m"]
df[info].drop_duplicates("station").to_csv(OUT / "stations.csv", index=False)

# How wrong the forecasts were on the test data, used for the "likely range"
rows = []
for hours in [6, 12]:
    pred = pd.read_csv(ROOT / "reports" / f"test_predictions_{hours}h.csv")
    pred["error"] = pred["target"] - pred["predicted"]
    pred["moving"] = (pred["predicted"] - pred["level_now"]).abs() > 0.2
    for moving, everyone in pred.groupby("moving"):
        for station, part in pred[pred["moving"] == moving].groupby("station"):
            use = part if len(part) >= 100 else everyone  # too few cases: use all stations
            rows.append({"hours_ahead": hours, "station": station, "moving": moving,
                         "low": use["error"].quantile(0.1), "high": use["error"].quantile(0.9)})
        rows.append({"hours_ahead": hours, "station": "ALL", "moving": moving,
                     "low": everyone["error"].quantile(0.1), "high": everyone["error"].quantile(0.9)})
pd.DataFrame(rows).round(3).to_csv(OUT / "ranges.csv", index=False)

for file in sorted(OUT.glob("*.csv")):
    print(f"{file.name:15s}{file.stat().st_size / 1e6:6.2f} MB")