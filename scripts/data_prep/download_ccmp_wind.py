#!/usr/bin/env python3
"""
download_ccmp_wind.py

CCMP v3.1 (Cross-Calibrated Multi-Platform) 10 m ocean surface wind, 0.25°,
6-hourly (00, 06, 12, 18 UTC), from Remote Sensing Systems
(https://data.remss.com/ccmp/v03.1/; Mears et al. 2022, doi:10.56236/RSS-uv6h30),
cut to the Canary EBUS box. Used with the airport METAR wind of notebook 18
to check which gridded wind reproduces the coastal wind and to find breaks in
the airport series.

Each RSS file is one global day (~33 MB, netCDF4, one gzip chunk per 6-hourly
global field, so a remote subset still reads the whole file). The script
fetches every day with curl (several in parallel), cuts the box (one file at a
time: netCDF4/HDF5 is not thread-safe), writes a small daily file and deletes
the global one. Days already cut are skipped, so a
re-run resumes. --merge then joins the daily files into one file per year.

Kept per time step: uwnd, vwnd (m/s, eastward / northward at 10 m) and nobs
(number of observations within the analysis window: 0 = background only,
i.e. ERA5 without satellite information). Longitudes are −180..180.

Usage
  python scripts/data_prep/download_ccmp_wind.py [--start 1993-01-02] [--end 2025-12-31]
      [--workers 6] [--dest /data/mgg/Satelite/Wind/CCMP_v3.1] [--merge]

Outputs (in --dest)
  daily/<YYYY>/CCMP_v3.1_canary_<YYYYMMDD>.nc   cut daily files
  CCMP_v3.1_canary_<YYYY>.nc                     yearly files (--merge, complete years only)
  download_log.csv                               date, status, seconds, bytes
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

BASE = "https://data.remss.com/ccmp/v03.1"
BOX = dict(lat=(8.0, 46.0), lon=(-35.0, 0.0))       # Canary EBUS + the 5° offshore band of notebooks 17/20/21
FIRST_DAY = pd.Timestamp("1993-01-02")              # first CCMP v3.1 file at RSS
ENC = {v: dict(zlib=True, complevel=4, dtype="int16", scale_factor=0.01, _FillValue=-32768) for v in ("uwnd", "vwnd")}
ENC["nobs"] = dict(zlib=True, complevel=4, dtype="int16", _FillValue=-1)
HDF_LOCK = threading.Lock()                         # netCDF4/HDF5 is not thread-safe: downloads run in parallel, cuts one at a time


def url(day):
    return f"{BASE}/Y{day:%Y}/M{day:%m}/CCMP_Wind_Analysis_{day:%Y%m%d}_V03.1_L4.nc"


def out_path(dest, day):
    return dest / "daily" / f"{day:%Y}" / f"CCMP_v3.1_canary_{day:%Y%m%d}.nc"


def cut(src, dst):
    with xr.open_dataset(src) as ds:
        ds = ds.assign_coords(longitude=((ds.longitude + 180) % 360) - 180).sortby("longitude")
        ds = ds.sel(latitude=slice(*BOX["lat"]), longitude=slice(*BOX["lon"]))[["uwnd", "vwnd", "nobs"]].load()
    ds["nobs"] = ds["nobs"].fillna(-1).astype("int16")
    ds.attrs = dict(source=url_of(src), product="CCMP v3.1 L4 6-hourly 0.25° (Remote Sensing Systems)",
                    box=f"lat {BOX['lat']}, lon {BOX['lon']}", history="cut by scripts/data_prep/download_ccmp_wind.py")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    ds.to_netcdf(tmp, encoding=ENC)
    tmp.rename(dst)


def url_of(src):
    day = pd.Timestamp(Path(src).stem.split("_")[3])
    return url(day)


def fetch(day, dest):
    dst = out_path(dest, day)
    if dst.exists():
        return day, "exists", 0.0, 0
    raw = dest / "tmp" / Path(url(day)).name
    raw.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    r = subprocess.run(["curl", "-sS", "--fail", "--retry", "5", "--retry-delay", "20", "--max-time", "1800",
                        "-o", str(raw), url(day)], capture_output=True, text=True)
    if r.returncode:
        raw.unlink(missing_ok=True)
        return day, f"curl {r.returncode}: {r.stderr.strip()[:120]}", time.time() - t, 0
    size = raw.stat().st_size
    try:
        with HDF_LOCK:
            cut(raw, dst)
    except Exception as e:                            # corrupt download: dropped, fetched again on a re-run
        return day, f"cut failed: {e}"[:150], time.time() - t, size
    finally:
        raw.unlink(missing_ok=True)
    return day, "ok", time.time() - t, size


def merge(dest):
    for ydir in sorted((dest / "daily").glob("[12][09][0-9][0-9]")):
        y = int(ydir.name)
        files = sorted(ydir.glob("CCMP_v3.1_canary_*.nc"))
        days = pd.date_range(max(pd.Timestamp(y, 1, 1), FIRST_DAY), pd.Timestamp(y, 12, 31))
        out = dest / f"CCMP_v3.1_canary_{y}.nc"
        if len(files) < len(days):
            print(f"{y}: {len(files)} of {len(days)} days, not merged")
            continue
        if out.exists() and out.stat().st_mtime > max(f.stat().st_mtime for f in files):
            continue
        with xr.open_mfdataset(files, combine="by_coords") as ds:
            ds.attrs["history"] = f"{len(files)} daily cuts merged by download_ccmp_wind.py --merge"
            ds.load().to_netcdf(out, encoding=ENC)
        print(f"{y}: merged {len(files)} days → {out.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", default=str(FIRST_DAY.date()))
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dest", default="/data/mgg/Satelite/Wind/CCMP_v3.1")
    ap.add_argument("--merge", action="store_true", help="only join the daily cuts into yearly files")
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    if a.merge:
        merge(dest)
        return
    shutil.rmtree(dest / "tmp", ignore_errors=True)  # partial global files of an interrupted run
    days = [d for d in pd.date_range(max(pd.Timestamp(a.start), FIRST_DAY), a.end) if not out_path(dest, d).exists()]
    print(f"{len(days)} days to fetch ({a.start} – {a.end}), {a.workers} workers → {dest}", flush=True)
    log = dest / "download_log.csv"
    new = not log.exists()
    t0, done, nbytes = time.time(), 0, 0
    with open(log, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        if new:
            f.write("date,status,seconds,bytes\n")
        for fut in as_completed([ex.submit(fetch, d, dest) for d in days]):
            day, status, sec, size = fut.result()
            f.write(f"{day.date()},{status.replace(',', ';')},{sec:.1f},{size}\n")
            f.flush()
            done += 1
            nbytes += size
            if status != "ok" or done % 50 == 0:
                rate = nbytes / max(time.time() - t0, 1) / 2**20
                eta = (len(days) - done) * (time.time() - t0) / done / 3600
                print(f"{done}/{len(days)} {day.date()} {status} · {rate:.1f} MB/s · ETA {eta:.1f} h", flush=True)
    bad = pd.read_csv(log).drop_duplicates("date", keep="last").query("status not in ['ok', 'exists']")
    print(f"Done in {(time.time() - t0) / 3600:.1f} h; {len(bad)} days failed (re-run to retry)")


if __name__ == "__main__":
    sys.exit(main())
