from pathlib import Path
import json
import requests

URL = ("https://services3.arcgis.com/J7ZFXmR8rSmQ3FGf/arcgis/rest/services"
       "/gauges_2_view/FeatureServer/0/query")
RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "all.json"

# Get the recent readings from the Irrigation Department's online service
official = []
while True:
    params = {
        "where": "1=1",
        "outFields": "gauge,water_level,EditDate",
        "orderByFields": "EditDate DESC",
        "returnGeometry": "false",
        "resultOffset": len(official),
        "resultRecordCount": 1000,
        "f": "json",
    }
    answer = requests.get(URL, params=params, timeout=60).json()
    if "error" in answer:
        raise SystemExit(f"The service returned an error: {answer['error']}")
    page = [item["attributes"] for item in answer.get("features", [])]
    if not page:
        break
    official += page
print("Readings on the official service:", len(official))

# Compare them with my downloaded copy 
mine = {(r["station_name"], r["time_ut"]): r["water_level_m"]
        for r in json.loads(RAW.read_text(encoding="utf-8"))}
found = same = 0
for r in official:
    if r["water_level"] is None or r["EditDate"] is None:
        continue
    key = (r["gauge"], int(r["EditDate"]) // 1000)
    if key in mine:
        found += 1
        level = float(r["water_level"])
        # some stations report in feet, so also compare after converting to metres
        if abs(mine[key] - level) < 0.001 or abs(mine[key] - level * 0.3048) < 0.001:
            same += 1
print("Also in my downloaded file:      ", found)
print("With the same water level:       ", same)