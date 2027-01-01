from pathlib import Path
import sys

import altair as alt
import joblib
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from features import FEATURES, build_features  

DATA = ROOT / "data" / "app"
LIVE_FILE = ROOT / "data" / "live" / "levels.csv"  # live levels saved by the app
LIVE_URL = ("https://services3.arcgis.com/J7ZFXmR8rSmQ3FGf/arcgis/rest/services"
            "/gauges_2_view/FeatureServer/0/query")
TEST_START = pd.Timestamp("2026-09-01")  
COLORS = {"Normal": "#0ca30c", "Alert": "#fab219",
          "Minor flood": "#ec835a", "Major flood": "#d03b3b"}


# Loading
@st.cache_resource
def load_model(hours):
    return joblib.load(ROOT / "models" / f"model_{hours}h.joblib")


@st.cache_data
def load_tables():
    return pd.read_csv(DATA / "stations.csv"), pd.read_csv(DATA / "ranges.csv")


@st.cache_data
def load_saved(version):
    """Cleaned dataset + live levels saved earlier. `version` changes when the live file changes."""
    levels = pd.read_csv(DATA / "levels.csv", parse_dates=["time"])
    if LIVE_FILE.exists():
        live = pd.read_csv(LIVE_FILE, parse_dates=["time"])
        # If both have the same hour, keep the cleaned dataset
        levels = pd.concat([levels, live]).drop_duplicates(["station", "time"], keep="first")
    return levels.sort_values(["station", "time"]).reset_index(drop=True)


def save_live(new):
    """Add the newest live levels to the file, so they can be used later without internet."""
    try:
        LIVE_FILE.parent.mkdir(parents=True, exist_ok=True)
        if LIVE_FILE.exists():
            old = pd.read_csv(LIVE_FILE, parse_dates=["time"])
            new = pd.concat([old, new]).drop_duplicates(["station", "time"], keep="last")
        new.sort_values(["station", "time"]).to_csv(LIVE_FILE, index=False)
    except OSError:
        pass  # the app still works if the file can't be written


@st.cache_data(ttl=600, show_spinner="Getting the latest river levels ...")
def load_live():
    """Read about one week of readings from the Irrigation Department's online service."""
    rows = []
    while True:
        params = {"where": "1=1", "outFields": "gauge,water_level,EditDate",
                  "orderByFields": "EditDate DESC", "returnGeometry": "false",
                  "resultOffset": len(rows), "resultRecordCount": 1000, "f": "json"}
        answer = requests.get(LIVE_URL, params=params, timeout=20).json()
        page = [item["attributes"] for item in answer.get("features", [])]
        if not page:
            break
        rows += page
    df = pd.DataFrame(rows, columns=["gauge", "water_level", "EditDate"]).dropna()
    if df.empty:
        raise ValueError("The service returned no readings")
    df["station"] = df["gauge"]
    df["level"] = df["water_level"].astype(float)
    df.loc[df["station"] == "Nagalagam Street", "level"] *= 0.3048  # this one is in feet
    df["time"] = pd.to_datetime(df["EditDate"], unit="ms") + pd.Timedelta(hours=5, minutes=30)

    # Same hourly steps as prepare_data.py
    parts = []
    for station, group in df.sort_values("time").groupby("station"):
        hourly = group.set_index("time")["level"].resample("h").last()
        filled = hourly.ffill(limit=4)
        parts.append(pd.DataFrame({"station": station, "time": hourly.index,
                                   "water_level_m": filled.values,
                                   "is_filled": (hourly.isna() & filled.notna()).values}))
    levels = pd.concat(parts, ignore_index=True).dropna(subset=["water_level_m"])
    save_live(levels)
    return levels


# Forecasting 
def forecast(levels, stations, now, hours):
    """Forecast every station that has a reading in the hour `now`."""
    recent = levels[levels["time"].between(now - pd.Timedelta(hours=100), now)]
    data = build_features(recent.merge(stations, on="station"), hours)
    data = data[data["time"] == now].dropna(subset=["level_now"]).copy()
    if data.empty:
        return data
    model = load_model(hours)
    data["station"] = pd.Categorical(data["station"], categories=model["stations"])
    change = (model["lightgbm"].predict(data[FEATURES]) + model["catboost"].predict(data[FEATURES])) / 2
    data["forecast"] = data["level_now"] + change
    data["station"] = data["station"].astype(str)
    return data[["station", "level_now", "forecast"]].merge(stations, on="station")


def status_of(level, row):
    if level >= row["major_flood_level_m"]:
        return "Major flood"
    if level >= row["minor_flood_level_m"]:
        return "Minor flood"
    if level >= row["alert_level_m"]:
        return "Alert"
    return "Normal"


# Page
st.set_page_config(page_title="Sri Lanka River Level Forecast", layout="wide")
st.title("Sri Lanka River Level Forecast")
st.caption("Forecasts river levels 6 or 12 hours ahead at 39 Irrigation Department stations.")

stations, ranges = load_tables()

with st.sidebar:
    st.header("Your choices")
    mode = st.radio("River levels to use", ["Latest (live)", "A past date"],
                    help="A past date lets you compare the forecast with what really happened.")
    live = None
    if mode == "Latest (live)":
        try:
            live = load_live()
        except Exception:
            live = None
    saved = load_saved(LIVE_FILE.stat().st_mtime if LIVE_FILE.exists() else 0)
    levels = saved if live is None else live
    if mode == "Latest (live)":
        if live is not None:
            st.success("Connected to the live service")
        else:
            st.info("The live service can't be reached. Using saved levels up to "
                    f"{saved['time'].max():%d %B %Y, %H:%M}.")
    names = sorted(set(levels["station"]) & set(stations["station"]))
    station = st.selectbox("River station", names,
                           index=names.index("Rathnapura") if "Rathnapura" in names else 0)
    hours = st.radio("Hours ahead", [6, 12], horizontal=True, format_func=lambda h: f"{h} hours")

    mine = levels[levels["station"] == station]
    if mode == "Latest (live)":
        now = mine["time"].max()
    else:
        day = st.date_input("Date", pd.Timestamp("2026-10-25"), min_value=TEST_START,
                            max_value=saved["time"].max().normalize())
        hour = st.slider("Hour of the day", 0, 23, 20)
        st.caption(f"Saved levels: {TEST_START:%d %b %Y} to {saved['time'].max():%d %b %Y, %H:%M}")
        now = pd.Timestamp(day) + pd.Timedelta(hours=hour)

row = stations.set_index("station").loc[station]
reading = mine.loc[mine["time"] == now, "water_level_m"]
if reading.empty:
    st.error(f"{station} has no reading at {now:%d %B %Y, %H:%M}. Please choose another time.")
    st.stop()

with st.sidebar:
    level_now = st.number_input("Water level now (m)", value=round(float(reading.iloc[0]), 2),
                                step=0.1, format="%.2f", key=f"{station}-{now}",
                                help="Change this to ask: what if the river was higher?")

# Use the level typed by the user, if it was changed
changed = abs(level_now - float(reading.iloc[0])) >= 0.005
if changed:
    levels = levels.copy()
    levels.loc[(levels["station"] == station) & (levels["time"] == now), "water_level_m"] = level_now

everyone = forecast(levels, stations, now, hours)
result = everyone[everyone["station"] == station].iloc[0]
predicted = float(result["forecast"])
later = now + pd.Timedelta(hours=hours)
rise = predicted - level_now

# Likely range
moving = abs(rise) > 0.2
found = ranges[(ranges["hours_ahead"] == hours) & (ranges["moving"] == moving)].set_index("station")
error = found.loc[station if station in found.index else "ALL"]
low, high = predicted + error["low"], predicted + error["high"]
status, highest = status_of(predicted, row), status_of(high, row)

st.subheader(f"{station}, {row['river']}")
source = "live levels" if live is not None else "saved levels"
st.write(f"**Date used:** {now:%A, %d %B %Y, %H:%M} ({source})")
sri_lanka_time = pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta(hours=5, minutes=30)
if mode == "Latest (live)" and later < sri_lanka_time:
    st.warning("These levels are old, so the forecast time has already passed.")
a, b, c = st.columns(3)
a.metric(f"Now ({now:%d %b, %H:%M})", f"{level_now:.2f} m",
         help=f"Status now: {status_of(level_now, row)}")
b.metric(f"Forecast for {later:%d %b, %H:%M}", f"{predicted:.2f} m", f"{rise:+.2f} m",
         delta_color="off")
c.metric("Forecast status", status)
st.write(f"**Likely range:** {low:.2f} m to {high:.2f} m. "
         "About 8 out of 10 past forecasts were inside a range like this.")
if highest != status:
    st.write(f"The top of this range reaches **{highest}** level.")
if changed:
    st.info(f"You changed the level from {float(reading.iloc[0]):.2f} m to {level_now:.2f} m.")
if mode == "A past date":
    real = mine.loc[(mine["time"] == later) & ~mine["is_filled"], "water_level_m"]
    if not real.empty and not changed:
        real_level = float(real.iloc[0])
        st.success(f"**What really happened:** {real_level:.2f} m ({status_of(real_level, row)}). "
                   f"The forecast was off by {abs(real_level - predicted):.2f} m.")

left, right = st.columns([3, 2])

# Chart: last 48 hours and the forecast
with left:
    st.markdown("**Last 48 hours and the forecast**")
    past = levels[(levels["station"] == station)
                  & levels["time"].between(now - pd.Timedelta(hours=48), now)]
    lines = pd.concat([
        pd.DataFrame({"time": past["time"], "level": past["water_level_m"], "line": "River level"}),
        pd.DataFrame({"time": [now, later], "level": [level_now, predicted], "line": "Forecast"}),
    ])
    limits = pd.DataFrame({"level": [row["alert_level_m"], row["minor_flood_level_m"],
                                     row["major_flood_level_m"]],
                           "name": ["Alert", "Minor flood", "Major flood"]})
    top = max(lines["level"].max(), high)
    limits = limits[limits["level"] <= max(top * 1.3, row["alert_level_m"])]
    main = alt.Chart(lines).mark_line(strokeWidth=2.5, point=False).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%d %b %H:%M", labelOverlap=True)),
        y=alt.Y("level:Q", title="Water level (m)", scale=alt.Scale(zero=False)),
        color=alt.Color("line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["River level", "Forecast"],
                                        range=["#2a78d6", "#eb6834"])),
        tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("level:Q", format=".2f")])
    band = alt.Chart(pd.DataFrame({"time": [later], "low": [low], "high": [high]})).mark_rule(
        color="#eb6834", strokeWidth=6, opacity=0.35).encode(x="time:T", y="low:Q", y2="high:Q")
    rules = alt.Chart(limits).mark_rule(strokeDash=[5, 4], color="#898781").encode(y="level:Q")
    words = alt.Chart(limits).mark_text(align="left", dy=-7, color="#898781").encode(
        y="level:Q", x=alt.value(5), text="name:N")
    st.altair_chart((rules + words + band + main).properties(height=360), width="stretch")

# Map: forecast status of every station at this hour
with right:
    st.markdown(f"**Forecast status of {len(everyone)} stations**")
    everyone["status"] = [status_of(r["forecast"], r) for _, r in everyone.iterrows()]
    everyone["color"] = everyone["status"].map(COLORS)
    everyone["size"] = [4500 if s == station else 2800 for s in everyone["station"]]
    st.map(everyone, latitude="latitude", longitude="longitude", color="color", size="size",
           height=360)
    st.caption("Green: Normal, Yellow: Alert, Orange: Minor flood, Red: Major flood")

with st.expander("Forecasts for all stations"):
    table = everyone.sort_values("station")[["station", "river", "level_now", "forecast", "status"]]
    table = table.rename(columns={"station": "Station", "river": "River", "level_now": "Now (m)",
                                  "forecast": f"In {hours} hours (m)", "status": "Forecast status"})
    st.dataframe(table.round(2), hide_index=True, width="stretch")

with st.expander("About this app"):
    st.markdown(
        "- **Model:** average of LightGBM and CatBoost, trained on readings up to August 2026\n"
        "- **Average error on September to December 2026:** 0.14 m at 6 hours, 0.23 m at 12 hours\n"
        "- **Limits:** the model doesn't know about coming rain, so it can miss sudden rises\n"
        "- **Data:** Irrigation Department of Sri Lanka, through the lk_irrigation archive "
        "by Nuwan I. Senaratna")