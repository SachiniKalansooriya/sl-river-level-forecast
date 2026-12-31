from pathlib import Path
import json
import requests

BASE = "https://raw.githubusercontent.com/nuuuwan/lk_irrigation/main/data/"
FILES = ["all.json", "static/stations.json", "static/rivers.json"]

# data/raw folder inside the project
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

for name in FILES:
    print("Downloading", name, "...")
    response = requests.get(BASE + name, timeout=120)
    response.raise_for_status()
    (RAW / Path(name).name).write_bytes(response.content)

readings = json.loads((RAW / "all.json").read_text(encoding="utf-8"))
print("Number of readings:", len(readings))