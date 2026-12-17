#!/usr/bin/env python3
"""
download_era5_wind.py

ERA5 10 m wind (u10, v10), 0.25°, 6-hourly (00, 06, 12, 18 UTC, the CCMP
times), for the Canary EBUS box, from the Copernicus Climate Data Store
(dataset reanalysis-era5-single-levels; Hersbach et al. 2020,
doi:10.24381/cds.adbb2d47), plus the ERA5 land–sea mask once. Used with the
airport METAR wind of notebook 18 and with CCMP v3.1
(download_ccmp_wind.py) to check which gridded wind reproduces the coastal
wind and to find breaks in the airport series. ERA5 starts in 1940, so it
also covers the long Dakar record (from 1944).

Needs a CDS account with the ERA5 licence accepted and the API token in
~/.cdsapirc:
    url: https://cds.climate.copernicus.eu/api
    key: <personal access token>
One request per year (365 × 4 × 2 fields); years already on disk are skipped,
so a re-run resumes. Years are fetched from --first-recent to --end first,
then back to --start.

Usage
  python scripts/data_prep/download_era5_wind.py [--start 1940] [--end 2025] [--first-recent 2003]
      [--dest /data/mgg/Satelite/Wind/ERA5]

Outputs (in --dest)
  ERA5_wind10m_6h_canary_<YYYY>.nc   u10, v10 (m/s), valid_time × latitude × longitude
  ERA5_lsm_canary.nc                 land–sea mask (fraction of land, 0–1)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cdsapi

AREA = [46, -35, 8, 0]                      # N, W, S, E — same box as download_ccmp_wind.py
TIMES = ["00:00", "06:00", "12:00", "18:00"]
DATASET = "reanalysis-era5-single-levels"


def request(variables, years, months, days, times):
    return {"product_type": ["reanalysis"], "variable": variables, "year": years, "month": months, "day": days,
            "time": times, "area": AREA, "data_format": "netcdf", "download_format": "unarchived"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", type=int, default=1940)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--first-recent", type=int, default=2003)
    ap.add_argument("--dest", default="/data/mgg/Satelite/Wind/ERA5")
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    c = cdsapi.Client()
    lsm = dest / "ERA5_lsm_canary.nc"
    if not lsm.exists():
        c.retrieve(DATASET, request(["land_sea_mask"], ["2020"], ["01"], ["01"], ["00:00"]), str(lsm))
    months = [f"{m:02d}" for m in range(1, 13)]
    days = [f"{d:02d}" for d in range(1, 32)]
    years = list(range(max(a.first_recent, a.start), a.end + 1)) + list(range(min(a.first_recent, a.end + 1) - 1, a.start - 1, -1))
    for y in years:
        out = dest / f"ERA5_wind10m_6h_canary_{y}.nc"
        if out.exists():
            continue
        tmp = out.with_suffix(".part")
        c.retrieve(DATASET, request(["10m_u_component_of_wind", "10m_v_component_of_wind"], [str(y)], months, days,
                                    TIMES), str(tmp))
        tmp.rename(out)
        print(f"{y}: {out.stat().st_size / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
