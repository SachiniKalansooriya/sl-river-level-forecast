from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from features import FEATURES

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a5a49e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "font.size": 10})

# Chart 1: average error of every model
scores = pd.read_csv(REPORTS / "scores.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for ax, hours in zip(axes, [6, 12]):
    part = scores[scores["hours_ahead"] == hours].iloc[::-1]
    colors = [BLUE if m == "Ensemble" else GREY for m in part["model"]]
    bars = ax.barh(part["model"], part["MAE"], color=colors, height=0.6)
    ax.bar_label(bars, fmt="%.3f m", padding=4)
    ax.set_title(f"{hours} hours ahead")
    ax.set_xlabel("Average error (metres), lower is better")
    ax.set_xlim(0, scores["MAE"].max() * 1.2)
fig.tight_layout()
fig.savefig(REPORTS / "chart1_model_comparison.png", dpi=200)

# Chart 2: a real flood event, forecast against what really happened
STATION, START, END = "Rathnapura", "2026-10-24", "2026-10-30"
pred = pd.read_csv(REPORTS / "test_predictions_6h.csv", parse_dates=["time"])
event = pred[pred["station"] == STATION].copy()
event["time"] = event["time"] + pd.Timedelta(hours=6)  # the hour being forecast
event = event[event["time"].between(START, END)]
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(event["time"], event["target"], color=BLUE, lw=2, label="Real level")
ax.plot(event["time"], event["predicted"], color=ORANGE, lw=2, label="Forecast made 6 hours before")
alert = event["alert_level_m"].iloc[0]
ax.axhline(alert, color="#52514e", lw=1, ls="--")
ax.text(event["time"].min(), alert, f" Alert level {alert:.1f} m", va="bottom", color="#52514e")
ax.set_title(f"{STATION}, October 2026: 6-hour forecast and real river level")
ax.set_ylabel("Water level (metres)")
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.grid(axis="y", color="#e1e0d9", lw=0.7)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(REPORTS / "chart2_flood_event.png", dpi=200)

# Chart 3: which inputs matter most to LightGBM
NAMES = {
    "level_now": "Level now", "change_1h": "Change in 1 hour", "change_3h": "Change in 3 hours",
    "change_6h": "Change in 6 hours", "change_12h": "Change in 12 hours",
    "change_24h": "Change in 24 hours", "below_max_24h": "Below 24-hour highest",
    "above_min_72h": "Above 72-hour lowest", "variation_24h": "Variation in 24 hours",
    "basin_change_3h": "Basin change in 3 hours", "basin_change_6h": "Basin change in 6 hours",
    "level_vs_alert": "Level compared with alert", "hour": "Hour of day", "station": "Station",
}
model = joblib.load(ROOT / "models" / "model_6h.joblib")["lightgbm"]
gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
gain = (100 * gain / gain.sum()).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh([NAMES[f] for f in gain.index], gain, color=BLUE, height=0.6)
ax.bar_label(bars, fmt="%.0f%%", padding=4)
ax.set_title("Which inputs matter most (LightGBM, 6 hours ahead)")
ax.set_xlabel("Share of the total improvement (%)")
ax.set_xlim(0, gain.max() * 1.12)
fig.tight_layout()
fig.savefig(REPORTS / "chart3_feature_importance.png", dpi=200)

# Table: best and worst stations
pred["error"] = (pred["target"] - pred["predicted"]).abs()
pred["no_change_error"] = (pred["target"] - pred["level_now"]).abs()
by_station = pred.groupby("station")[["error", "no_change_error"]].mean().sort_values("error")
by_station.round(3).to_csv(REPORTS / "error_by_station_6h.csv")
print("Smallest errors (6 hours ahead):\n", by_station.head(5).round(3), sep="")
print("\nBiggest errors (6 hours ahead):\n", by_station.tail(5).round(3), sep="")
print("\nStations where the model beats 'no change':",
      (by_station["error"] < by_station["no_change_error"]).sum(), "of", len(by_station))
print("Saved 3 charts and 1 table in reports/")