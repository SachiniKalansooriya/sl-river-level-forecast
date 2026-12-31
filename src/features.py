from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "river_levels_hourly.csv"

FEATURES = [
    "level_now",
    "change_1h", "change_3h", "change_6h", "change_12h", "change_24h",
    "below_max_24h", "above_min_72h", "variation_24h",
    "basin_change_3h", "basin_change_6h",
    "level_vs_alert", "hour", "station",
]


def load_data():
    return pd.read_csv(DATA, parse_dates=["time"])


def build_features(df, hours_ahead):
    """Make one row per station per hour, with inputs and the future level (target)."""
    # Tables with one column per station and one row for every hour
    levels = df.pivot(index="time", columns="station", values="water_level_m")
    filled = df.pivot(index="time", columns="station", values="is_filled")
    every_hour = pd.date_range(levels.index.min(), levels.index.max(), freq="h")
    levels = levels.reindex(every_hour)
    filled = filled.reindex(every_hour)

    info = df.drop_duplicates("station").set_index("station")
    change_3h = levels - levels.shift(3)
    change_6h = levels - levels.shift(6)

    parts = []
    for station in levels.columns:
        level = levels[station]
        x = pd.DataFrame({"time": levels.index, "station": station})
        x["level_now"] = level.values

        # How fast is the river rising or falling
        for h in [1, 3, 6, 12, 24]:
            x[f"change_{h}h"] = (level - level.shift(h)).values

        # How does the level compare with the recent past
        x["below_max_24h"] = (level.rolling(24, min_periods=6).max() - level).values
        x["above_min_72h"] = (level - level.rolling(72, min_periods=12).min()).values
        x["variation_24h"] = level.rolling(24, min_periods=6).std().values

        # What are the OTHER stations in the same basin doing
        same_basin = info.index[info["basin"] == info.loc[station, "basin"]]
        others = [s for s in same_basin if s != station]
        if others:
            x["basin_change_3h"] = change_3h[others].mean(axis=1).values
            x["basin_change_6h"] = change_6h[others].mean(axis=1).values
        else:
            x["basin_change_3h"] = float("nan")
            x["basin_change_6h"] = float("nan")

        x["alert_level_m"] = info.loc[station, "alert_level_m"]
        x["level_vs_alert"] = x["level_now"] / x["alert_level_m"]
        x["hour"] = levels.index.hour

        # Target: the REAL level some hours later 
        real_level = level.where(filled[station] == False)  # noqa: E712
        x["target"] = real_level.shift(-hours_ahead).values
        parts.append(x)

    data = pd.concat(parts, ignore_index=True)
    data["station"] = data["station"].astype("category")
    return data


def split_by_date(data, hours_ahead):
    """Train on the past, tune on the middle, test on the newest data."""
    data = data.dropna(subset=["target", "level_now", "change_24h"])
    gap = pd.Timedelta(hours=hours_ahead)  
    valid_start = pd.Timestamp("2026-07-01")
    test_start = pd.Timestamp("2026-09-01")
    train = data[data["time"] < valid_start - gap]
    valid = data[(data["time"] >= valid_start) & (data["time"] < test_start - gap)]
    test = data[data["time"] >= test_start]
    return train, valid, test


if __name__ == "__main__":
    df = load_data()
    for hours_ahead in [6, 12]:
        train, valid, test = split_by_date(build_features(df, hours_ahead), hours_ahead)
        print(f"\n{hours_ahead} hours ahead")
        for name, part in [("Train", train), ("Validation", valid), ("Test", test)]:
            print(f"  {name:11s}{len(part):8d} rows   {part['time'].min()}  to  {part['time'].max()}")
        error = (test["target"] - test["level_now"]).abs().mean()
        print(f"  'No change' guess, average error on test: {error:.3f} m")