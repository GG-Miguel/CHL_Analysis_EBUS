#!/usr/bin/env python3
"""
build_canary_modis_sst_erddap.py

Put the ERDDAP MODIS-Aqua 8-day 4 km daytime SST (download_erddap_modis_sst.py)
on the equal-area bin grid and the time steps of the Canary chlorophyll file,
so SST and Chl share pixels (row, col) and 8-day composites.

Sources (all quality-masked SST, the same family):
  2003-01 → 2018-12   erdMH1sstd8day                older NASA processing
  2019-01 → 2019-12   erdMH1sstd8dayR20190          R2019.0
  2020-01 → 2026-03   erdMH1sstd8day_R2022SQMasked  R2019.0 (science quality)
R2019.0 is used wherever it exists, so the version change falls on
2019-01-01. The 2019 overlap (old vs R2019.0, Jan–Oct) is written as a
diagnostic: per composite, the mean and median difference over pixels valid
in both. No correction is applied.

Space: each Chl bin takes the nearest ERDDAP cell (both 1/24°).

Time: the sets stamp the same 8-day period differently. The Chl file and the
old erdMH1sstd8day put the centre at 00:00 of the middle day (Chl adds ~1-2 h),
the R2019.0 sets put it 12 h earlier (12:00 of the day before). The sets also
hold extra composites a few days apart. So each Chl step expects the SST time
floor(t_chl, day) + offset of its source (0 h old, -12 h R2019.0) and takes the
composite nearest to that, if within 6 h (first one when times repeat);
otherwise NaN (2002 has no SST; after 2026-03 the masked R2019.0 set ends).
The 2019 overlap pairs old and R2019.0 composites the same way
(t_old = t_R2019 + 12 h, within 6 h).

Usage
  python scripts/data_prep/build_canary_modis_sst_erddap.py [--src /data/mgg/Satelite/SST/MODIS_AQUA_ERDDAP]

Output (in --src)
  MODIS_AQUA_SST_8D_ERDDAP_canary_ebus.nc   sst(time,row,col), source(time), Chl-grid variables
  erddap_version_overlap_2019.csv           old vs R2019.0 differences per composite
  erddap_chl_time_match.csv                 Chl time step → SST composite time and set
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import DATA_DIR, MODISA_FILE  # noqa: E402
from scripts.data_prep.build_canary_modis_sst import nearest_index  # noqa: E402

SOURCES = [  # (dataset, variable, first day used, last day used, code, centre offset vs Chl day)
    ("erdMH1sstd8day", "sst", "2003-01-01", "2018-12-31", 0, pd.Timedelta(0)),
    ("erdMH1sstd8dayR20190", "sstMasked", "2019-01-01", "2019-12-31", 1, pd.Timedelta(hours=-12)),
    ("erdMH1sstd8day_R2022SQMasked", "sstMask", "2020-01-01", "2100-01-01", 2, pd.Timedelta(hours=-12)),
]
TOL = pd.Timedelta(hours=6)


def index_times(src: Path, ds: str) -> pd.DataFrame:
    """Time stamp of every composite: columns time, file, k (index in file)."""
    rows = []
    for fp in sorted((src / ds).glob(f"{ds}_*.nc")):
        with nc.Dataset(str(fp)) as f:
            t = pd.to_datetime(nc.num2date(f["time"][:], f["time"].units, only_use_cftime_datetimes=False,
                                           only_use_python_datetimes=True))
        rows += [dict(time=tt, file=fp, k=k) for k, tt in enumerate(t)]
    return pd.DataFrame(rows)


def nearest(times: pd.DataFrame, target: pd.Timestamp):
    """Row of the composite nearest to target within TOL (first on ties), else None."""
    d = (times["time"] - target).abs()
    j = int(np.argmin(d.values))
    return times.iloc[j] if d.iloc[j] <= TOL else None


def read_field(row, var: str):
    with nc.Dataset(str(row["file"])) as f:
        lat, lon = f["latitude"][:].astype(float), f["longitude"][:].astype(float)
        return lat, lon, np.ma.filled(f[var][int(row["k"])].astype(np.float32), np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="/data/mgg/Satelite/SST/MODIS_AQUA_ERDDAP")
    args = ap.parse_args()
    src = Path(args.src)

    with nc.Dataset(str(DATA_DIR / MODISA_FILE)) as g:
        lat_c = g["lat"][:].astype(float)
        lon_c = np.ma.filled(g["lon"][:].astype(float), np.nan)
        grid_vars = {v: g[v][:] for v in ("row_max_bins", "row_start_bin", "row_col_start", "row_col_count")}
        tchl = pd.to_datetime(nc.num2date(g["time"][:], g["time"].units, only_use_cftime_datetimes=False,
                                          only_use_python_datetimes=True))
        tunits = g["time"].units
    nrow, ncol = lon_c.shape
    real = np.isfinite(lon_c)

    # 2019 overlap: old processing vs R2019.0, paired by period (t_old = t_R2019 + 12 h)
    t_old = index_times(src, "erdMH1sstd8day")
    t_old = t_old[t_old["time"].dt.year == 2019].reset_index(drop=True)
    t_r19 = index_times(src, "erdMH1sstd8dayR20190")
    rows = []
    for _, r in t_r19.iterrows():
        m = nearest(t_old, r["time"] + pd.Timedelta(hours=12))
        if m is None:
            continue
        a = read_field(r, "sstMasked")[2]
        b = read_field(m, "sst")[2]
        ok = np.isfinite(a) & np.isfinite(b)
        dd = (a - b)[ok]
        rows.append(dict(time_r2019=r["time"], time_old=m["time"], n_both=int(ok.sum()),
                         n_only_r2019=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                         n_only_old=int((~np.isfinite(a) & np.isfinite(b)).sum()),
                         mean_diff_r2019_minus_old=float(dd.mean()) if dd.size else np.nan,
                         median_diff=float(np.median(dd)) if dd.size else np.nan,
                         p05=float(np.percentile(dd, 5)) if dd.size else np.nan,
                         p95=float(np.percentile(dd, 95)) if dd.size else np.nan))
    ov = pd.DataFrame(rows).drop_duplicates("time_old")
    ov.to_csv(src / "erddap_version_overlap_2019.csv", index=False)
    if len(ov):
        print(f"2019 overlap, {len(ov)} composites: R2019.0 − old = {ov['mean_diff_r2019_minus_old'].mean():+.3f} °C "
              f"(median of composite medians {ov['median_diff'].median():+.3f}; pixels valid in both per composite: "
              f"median {ov['n_both'].median():.0f})")

    out_path = src / "MODIS_AQUA_SST_8D_ERDDAP_canary_ebus.nc"
    out = nc.Dataset(str(out_path), "w", format="NETCDF4")
    out.createDimension("time", len(tchl))
    out.createDimension("row", nrow)
    out.createDimension("col", ncol)
    out.source = ("MODIS-Aqua 8-day 4 km daytime SST, quality-masked, from NOAA CoastWatch ERDDAP: "
                  + "; ".join(f"{d} ({a}..{b}) source={c}" for d, _, a, b, c, _o in SOURCES)
                  + f"; nearest cell to the Chl bin grid of {MODISA_FILE}; per Chl step the composite "
                  "nearest to floor(t_chl, day) + offset (0 h old set, -12 h R2019.0 sets), within 6 h")
    out.history = f"{datetime.now():%Y-%m-%d} scripts/data_prep/build_canary_modis_sst_erddap.py"
    vt = out.createVariable("time", "f8", ("time",))
    vt.units, vt.calendar = tunits, "standard"
    vt[:] = nc.date2num(tchl.to_pydatetime(), tunits, "standard")
    out.createVariable("lat", "f4", ("row",))[:] = lat_c
    out.createVariable("lon", "f4", ("row", "col"), fill_value=np.nan)[:] = lon_c
    for k_, v in grid_vars.items():
        out.createVariable(k_, "i4", ("row",))[:] = v
    vs = out.createVariable("sst", "f4", ("time", "row", "col"), zlib=True, complevel=4, fill_value=np.nan,
                           chunksizes=(1, nrow, ncol))
    vs.units = "degC"
    vsrc = out.createVariable("source", "i1", ("time",), fill_value=-1)
    vsrc.flag_values = np.array([0, 1, 2], dtype=np.int8)
    vsrc.flag_meanings = " ".join(d for d, *_ in SOURCES)
    vsrc[:] = -1
    filled = np.zeros(len(tchl), bool)
    idx_cache = {}
    match_rows = []
    day = tchl.floor("D")
    for ds, var, a, b, code, off in SOURCES:
        times = index_times(src, ds)
        sel = np.where((day >= pd.Timestamp(a)) & (day <= pd.Timestamp(b)))[0]
        n = 0
        for k in sel:
            m = nearest(times, day[k] + off)
            if m is None:
                continue
            la, lo, field = read_field(m, var)
            key = (la.size, lo.size, float(la[0]), float(lo[0]))
            if key not in idx_cache:
                iy = nearest_index(la, lat_c)
                ix = nearest_index(lo, lon_c[real])
                yy = np.broadcast_to(iy[:, None], lon_c.shape)[real]
                idx_cache[key] = (yy, ix)
                print(f"{ds}: grid {la.size}×{lo.size}; max distance to Chl bin "
                      f"{np.abs(la[iy] - lat_c).max():.4f}° lat, {np.abs(lo[ix] - lon_c[real]).max():.4f}° lon",
                      flush=True)
            yy, ix = idx_cache[key]
            arr = np.full((nrow, ncol), np.nan, np.float32)
            arr[real] = field[yy, ix]
            vs[k] = arr
            vsrc[k] = code
            filled[k] = True
            match_rows.append(dict(time_chl=tchl[k], time_sst=m["time"], source=ds))
            n += 1
        print(f"{ds}: {n} of {len(sel)} Chl steps in its period filled ({len(times)} composites in the set)",
              flush=True)
    pd.DataFrame(match_rows).to_csv(src / "erddap_chl_time_match.csv", index=False)
    out.close()
    print(f"Wrote {out_path}: {filled.sum()} of {len(tchl)} Chl time steps have SST "
          f"({tchl[filled].min():%Y-%m-%d} → {tchl[filled].max():%Y-%m-%d})")


if __name__ == "__main__":
    main()
