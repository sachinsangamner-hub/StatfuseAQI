"""
STAT-FUSE AQI -- global configuration.
All paths, cities, dates and random seeds used across the pipeline.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(r"D:\PatilSir\STAT_FUSE_AQI")
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
SRC = ROOT / "src"

for _p in (DATA_RAW, DATA_PROCESSED, TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- study area
# Two contrasting Indian cities:
#   Delhi  -- Indo-Gangetic Plain, extreme winter pollution, traffic + biomass
#   Pune   -- western plateau, moderate pollution, different meteorological regime
CITIES = {
    "delhi": {"name": "Delhi", "lat": 28.6139, "lon": 77.2090},
    "pune": {"name": "Pune", "lat": 18.5204, "lon": 73.8567},
}

# ---------------------------------------------------------------- study period
START_DATE = "2023-01-01"
END_DATE = "2026-10-31"          # last complete month available

TRAIN_END = "2025-06-30"         # train   : 2023-01-01 .. 2025-06-30
VAL_END = "2025-09-30"           # valid.  : 2025-07-01 .. 2025-09-30
# test    : 2025-10-01 .. 2026-10-31  (rolling-origin evaluation)

HORIZONS = [1, 7]                # short (1-day) and medium (7-day) lead times

# ---------------------------------------------------------------- AQI (CPCB NAQI)
# Breakpoints: CPCB National Air Quality Index technical document (2014).
# columns: [IAQI_lo, IAQI_hi, C_lo, C_hi] per pollutant / category.
# CO is expressed in mg/m3; all others in ug/m3.
CPCB_BREAKPOINTS = {
    "pm10": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 200, 100, 250),
             (200, 300, 250, 350), (300, 400, 350, 430), (400, 500, 430, 600)],
    "pm2_5": [(0, 50, 0, 30), (50, 100, 30, 60), (100, 200, 60, 90),
              (200, 300, 90, 120), (300, 400, 120, 250), (400, 500, 250, 380)],
    "no2": [(0, 50, 0, 40), (50, 100, 40, 80), (100, 200, 80, 180),
            (200, 300, 180, 280), (300, 400, 280, 400), (400, 500, 400, 600)],
    "so2": [(0, 50, 0, 40), (50, 100, 40, 80), (100, 200, 80, 380),
            (200, 300, 380, 800), (300, 400, 800, 1600), (400, 500, 1600, 2500)],
    "co": [(0, 50, 0, 1.0), (50, 100, 1.0, 2.0), (100, 200, 2.0, 10.0),
           (200, 300, 10.0, 17.0), (300, 400, 17.0, 34.0), (400, 500, 34.0, 50.0)],
    "o3": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 200, 100, 168),
           (200, 300, 168, 208), (300, 400, 208, 748), (400, 500, 748, 1000)],
}

CPCB_CATEGORIES = [
    (0, 50, "Good"), (50, 100, "Satisfactory"), (100, 200, "Moderate"),
    (200, 300, "Poor"), (300, 400, "Severe"), (400, 500, "Severe+"),
]

POLLUTANTS = ["pm2_5", "pm10", "no2", "so2", "co", "o3"]
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]

# ---------------------------------------------------------------- reproducibility
SEED = 20260105
N_JOBS = -1
