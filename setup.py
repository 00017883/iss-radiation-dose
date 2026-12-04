import time
from pathlib import Path
import requests
import pandas as pd

BASE_URL = "https://visualization.osdr.nasa.gov/radlab/api/"
INSTRUMENT_DosTel1 = "DosTel1"
INSTRUMENT_DosTel2 = "DosTel2"
START, END = "2024-01-01", "2025-01-01"
FIELDS = ["absorbed_dose_rate", "dose_equivalent_rate", "flux", "latitude", "longitude", "altitude", "B", "L"]
RAW_DIR = Path("data/raw_24")

def build_url(instrument_id, start, end):
    parts = ["spacecraft=ISS",
             f"instrument_id={instrument_id}",
             f"timestamp>={start}",
             f"timestamp<{end}",
             *FIELDS,
             "format=csv"]
    return BASE_URL + "?" + "&".join(parts)

# print(build_url("DosTel1", "2023-03-01T00:00", "2023-03-01T01:00"))

month_starts = pd.date_range(START, END, freq="MS")

# DosTel1
for start, end in zip(month_starts[:-1], month_starts[1:]):
    out_file = RAW_DIR / f"{INSTRUMENT_DosTel1}_{start:%Y-%m}.csv"
    if out_file.exists():
        print("skip", out_file.name)
        continue
    url = build_url(INSTRUMENT_DosTel1, f"{start:%Y-%m-%dT%H:%M}", f"{end:%Y-%m-%dT%H:%M}")
    response = requests.get(url, timeout=300)
    if response.status_code != 200:
        print("FAILED", out_file.name, response.status_code)
        continue
    out_file.write_bytes(response.content)
    print("saved", out_file.name, response.text.count("\n") - 1, "rows")
    time.sleep(1)


files = sorted(RAW_DIR.glob(f"{INSTRUMENT_DosTel1}_*.csv"))
raw = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
raw.to_csv(f"data/radlab_{INSTRUMENT_DosTel1}_{START[:4]}.csv", index=False)
print(raw.shape)

# DosTel2
for start, end in zip(month_starts[:-1], month_starts[1:]):
    out_file = RAW_DIR / f"{INSTRUMENT_DosTel2}_{start:%Y-%m}.csv"
    if out_file.exists():
        print("skip", out_file.name)
        continue
    url = build_url(INSTRUMENT_DosTel2, f"{start:%Y-%m-%dT%H:%M}", f"{end:%Y-%m-%dT%H:%M}")
    response = requests.get(url, timeout=300)
    if response.status_code != 200:
        print("FAILED", out_file.name, response.status_code)
        continue
    out_file.write_bytes(response.content)
    print("saved", out_file.name, response.text.count("\n") - 1, "rows")
    time.sleep(1)


files = sorted(RAW_DIR.glob(f"{INSTRUMENT_DosTel2}_*.csv"))
raw = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
raw.to_csv(f"data/radlab_{INSTRUMENT_DosTel2}_{START[:4]}.csv", index=False)
print(raw.shape)

