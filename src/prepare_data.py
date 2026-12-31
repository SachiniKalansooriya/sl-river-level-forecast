from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    return pd.DataFrame(json.loads((RAW / name).read_text(encoding="utf-8")))


# Load the readings and convert to Sri Lankan time
df = load("all.json").rename(columns={"station_name": "station"})
df["time"] = pd.to_datetime(df["time_ut"], unit="s") + pd.Timedelta(hours=5, minutes=30)
print("Raw readings:            ", len(df))

# Remove duplicate readings
df = df.drop_duplicates(["station", "time"]).sort_values(["station", "time"])
df = df.reset_index(drop=True)
print("After duplicates removed:", len(df))

# Remove false zeros: exactly 0 while the readings around it are above 0.3 m
around = df.groupby("station")["water_level_m"].transform(
    lambda s: s.rolling(7, center=True, min_periods=1).median()
)
false_zero = (df["water_level_m"] == 0) & (around > 0.3)
print("False zeros removed:     ", false_zero.sum())
df = df[~false_zero].reset_index(drop=True)

# Remove single spikes
level = df.groupby("station")["water_level_m"]
from_before = df["water_level_m"] - level.shift(1)
from_after = df["water_level_m"] - level.shift(-1)
spike = ((from_before > 1) & (from_after > 1)) | ((from_before < -1) & (from_after < -1))
print("Spikes removed:          ", spike.sum())
df = df[~spike]

# Make one row per station per hour, and fill short gaps
parts = []
for station, group in df.groupby("station"):
    hourly = group.set_index("time")["water_level_m"].resample("h").last()
    filled = hourly.ffill(limit=4)
    parts.append(pd.DataFrame({
        "station": station,
        "time": hourly.index,
        "water_level_m": filled.values,
        "is_filled": (hourly.isna() & filled.notna()).values,
    }))
hourly = pd.concat(parts, ignore_index=True)
print("Hours still missing:     ", hourly["water_level_m"].isna().sum())
hourly = hourly.dropna(subset=["water_level_m"])

# Add river, basin, location and flood limits
stations = load("stations.json").rename(columns={"name": "station", "river_name": "river"})
stations["latitude"] = stations["lat_lng"].str[0]
stations["longitude"] = stations["lat_lng"].str[1]
rivers = load("rivers.json").rename(columns={"name": "river", "basin_name": "basin"})
stations = stations.merge(rivers[["river", "basin"]], on="river", how="left")
columns = ["station", "river", "basin", "latitude", "longitude",
           "alert_level_m", "minor_flood_level_m", "major_flood_level_m"]
final = hourly.merge(stations[columns], on="station", how="left")

# Save and a  summary
final.to_csv(OUT / "river_levels_hourly.csv", index=False)
print("\nFinal rows:   ", len(final))
print("Stations:     ", final["station"].nunique())
print("Filled rows:  ", final["is_filled"].sum())
print("From", final["time"].min(), "to", final["time"].max())
print("Missing values:", final.isna().sum().sum())
print("Saved to data/processed/river_levels_hourly.csv")