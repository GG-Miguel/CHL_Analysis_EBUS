"""
# 21 — Angular Upwelling Intensification Index α_UI (Gutiérrez-Guerra et al., 2024)

α_UI is the signed angle between the trend vectors (1, m_up) and (1, m_oc) of
the deseasonalized monthly SST at the coast (UP) and offshore (OC), trends in
°C per decade: α_UI = atan2d(m_oc − m_up, 1 + m_oc·m_up) = atand(m_oc) −
atand(m_up). α_UI > 0: the coast warms more slowly than the open ocean
(relative upwelling intensification). src/statistics/alpha_ui.py ports the
MATLAB code of the paper (alpha_ui.m, monthlydeseasonalized.m,
ErrorAlpha_MC.m); on the CanUS OISST profile 1982–2025 the port gives the same
α as Figure1a.m to 1e-13° (checked 2026-12-10 by running the MATLAB code).

Two offshore references, compared everywhere:
  OC1 fixed   the single OISST cell of the paper (ConfigRegion CaCLME OC1,
              −16.0°E 29.7545°N; FindRegions picks the cell at −16.125°E
              29.875°N) for every coastal point / pixel.
  same lat    the offshore band of the UI_SST index of notebooks 17 and 20:
              mean SST of the cells OFFSHORE_DEG ± 0.5° further west in the
              same row (the band must lie inside the grid; at 4 km ≥ 50 % of
              its bins valid per 8-day step).
For small trends α_UI ≈ 57.3 × (m_oc − m_up), i.e. the trend of the
offshore − coast SST difference in degrees: the same-lat α_UI is the trend of
the UI_SST index of notebooks 17 and 20.

Parts
  A  latitudinal profile (paper points: 64 coastal points of
     src/utils/static/caclme_coastal_points.csv + UP1, UP2) with the paper's
     file /data/mgg/Satelite/SST/CanUS_sst.mon.mean_1981-2025.nc, 1982–2025
     (paper period of the JGR revision) and 2003–2024 (Chl period); MC error
     10 000 realizations. In Figure1a.m the UP cell is the nearest lon and the
     nearest lat taken separately; where that cell is land, MATLAB regress
     returns a zero slope (rank-deficient warning) and α = atand(m_oc). Here a
     land cell is replaced by the nearest cell with ≥ 90 % valid months
     (moved_km in the table); the MATLAB value is kept as alpha_oc1_figure1a.
  B  maps 2003–2024 with OISST v2.1 monthly 0.25° (global file cut to SST_BOX,
     as notebook 17; cells with ≥ 90 % valid months) and with the MODIS-Aqua
     4 km 8-day SST on the Chl bin grid (notebook 20 file): monthly mean of
     the 8-day composites of each month (month of the Chl time stamp, ≥ 2
     valid composites), a bin needs ≥ 70 % valid months (same for its band);
     4 km OC1 = mean of the bins within 12.5 km of the OC1 cell centre.
     Chl pixels take the nearest usable OISST cell ≤ 30 km (notebook 17).
  C  P{pct} pixels (notebook 17 regimes, notebook 20 4 km classes):
     α_UI of the regime-mean series (mean over the pixels of the
     deseasonalized monthly SST, same for the reference) with MC error; pixel
     α_UI by regime × class; Spearman of pixel α_UI vs the per-pixel Chl
     trends of notebook 10 (results/10_pixel_trends_modis.nc, %/decade).
     No p-values for the pixel correlations (pixels are spatially
     autocorrelated, ~22 Chl pixels per OISST cell).
  Check: 4 km vs OISST pixel α_UI for 2003–2024 and 2003–2018 (2003–2018 is
  one MODIS SST processing; the 2019 change was −0.09 °C, notebook 20).

Env CORE_PCT (default 95), OFFSHORE_DEG (default 5), N_MC (default 10000).

Outputs
  results/21_alpha_ui_profile.csv               part A, both periods and references
  results/21_alpha_ui_regimes_P{pct}.csv        regime-mean α_UI ± MC error
  results/21_alpha_ui_classes_P{pct}.csv        pixel α_UI per regime × class (median, IQR, % > 0)
  results/21_alpha_ui_vs_chl_trends_P{pct}.csv  Spearman pixel α_UI vs Chl trends per regime
  results/21_alpha_ui_products_P{pct}.csv       4 km vs OISST pixel α_UI (full period, 2003–2018)
  results/21_alpha_ui_P{pct}.npz                per-pixel α_UI and trends
  figures/21_alpha_ui_profile.png, figures/P{pct}/21_alpha_ui_maps_P{pct}.png
"""

import os
import time
import warnings
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from src.visualization.style import set_nature_style, save_nature, DOUBLE_COL_WIDTH
set_nature_style()

import numpy as np
import pandas as pd
import netCDF4 as nc
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
from scipy import stats
from scipy.spatial import cKDTree

from src.utils.config import DATA_DIR, MODISA_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.statistics.alpha_ui import (DAYS_PER_DECADE, alpha_from_trends, alpha_ui_mc, deseasonalize_monthly,
                                     ols_slope)
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)

_p = os.environ.get("CORE_PCT", "95")
PCT = float(_p) if "." in _p else int(_p)
OFFSHORE_DEG = float(os.environ.get("OFFSHORE_DEG", "5"))
N_MC = int(os.environ.get("N_MC", "10000"))
PAPER_FILE = Path("/data/mgg/Satelite/SST/CanUS_sst.mon.mean_1981-2025.nc")
OISST_FILE = Path("/data/mgg/Satelite/SST/sst.mon.mean_1981-2025.nc")
SST4_FILE = Path("/data/mgg/Satelite/SST/MODIS_AQUA_ERDDAP/MODIS_AQUA_SST_8D_ERDDAP_canary_ebus.nc")
POINTS_FILE = Path("src/utils/static/caclme_coastal_points.csv")
OC1 = (-16.0, 29.7545)                               # ConfigRegion.m, CaCLME Xr(3), Yr(3)
UPS = {"UP1": (-9.729, 32.1623), "UP2": (-15.009, 24.8980)}
PAPER_YEARS = (1982, 2025)
YEARS = (2003, 2024)
OLD_END = 2018
SST_BOX = (-40.0, 0.0, 0.0, 55.0)
MIN_CELL_FRAC = 0.9
MAX_CELL_KM = 30.0
MIN_BAND_FRAC = 0.5
MIN_STEPS_MONTH = 2
MIN_MONTH_FRAC = 0.7
OC1_RADIUS_KM = 12.5
R_EARTH = 6371.0
REGIME_NAMES = {0: "C0 south spring", 1: "C1 south winter", 2: "C2 north permanent"}
CLS = {0: "upwelling core", 1: "high Chl, not cold", 2: "cold, lower Chl", 3: "neither"}
METRICS = ("background_mean", "peak_mean", "seasonal_amplitude", "annual_mean")
EXTENT = [-21, -5, 10, 44]
REF_COLORS = {"OC1 fixed": "#252525", "same lat": "#d95f02"}
t0 = time.time()


def unit_xyz(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def chord_km(c):
    return 2 * R_EARTH * np.arcsin(np.clip(np.asarray(c) / 2, 0, 1))


def days(t):
    return ((pd.DatetimeIndex(t) - pd.DatetimeIndex(t)[0]) / pd.Timedelta(days=1)).values


def read_oisst(path, box, years):
    """(times as in the file, lat, lon in −180..180, sst (t, lat, lon)) inside box and years."""
    da = xr.open_dataset(path)["sst"]
    da = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby("lon").sortby("lat")
    da = da.sel(lon=slice(box[0], box[1]), lat=slice(box[2], box[3]))
    t = pd.DatetimeIndex(da.time.values)
    k = (t.year >= years[0]) & (t.year <= years[1])
    return t[k], da.lat.values, da.lon.values, da.values[k].astype(float)


def band_series(sv, lon, j):
    """Offshore-band SST series of every row for grid column j (NaN where the band leaves the grid)."""
    if lon[j] - OFFSHORE_DEG - 0.5 < lon.min() - 1e-6:
        return np.full(sv.shape[:2], np.nan)
    b = (lon >= lon[j] - OFFSHORE_DEG - 0.5) & (lon <= lon[j] - OFFSHORE_DEG + 0.5)
    return np.nanmean(sv[:, :, b], axis=2)


# =============== A. latitudinal profile (paper file and points) ===============
pts = pd.read_csv(POINTS_FILE, comment="#")
plon = np.r_[pts.lon.values, [v[0] for v in UPS.values()]]
plat = np.r_[pts.lat.values, [v[1] for v in UPS.values()]]
pname = np.r_[[""] * len(pts), list(UPS)]
order = np.argsort(plat, kind="stable")
plon, plat, pname = plon[order], plat[order], pname[order]


def profile(years):
    t, la, lo, sv = read_oisst(PAPER_FILE, (-180, 180, -90, 90), years)
    mo, td = t.month.values, days(t)
    usable = np.isfinite(sv).mean(axis=0) >= MIN_CELL_FRAC
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    tree = cKDTree(unit_xyz(LA[usable], LO[usable]))
    ui, uj = np.nonzero(usable)
    i_oc, j_oc = np.abs(la - OC1[1]).argmin(), np.abs(lo - OC1[0]).argmin()     # FindRegions (1-D grid)
    oc1 = deseasonalize_monthly(sv[:, i_oc, j_oc], mo)
    m_oc1 = ols_slope(oc1, td) * DAYS_PER_DECADE
    rows = []
    for x, y, name in zip(plon, plat, pname):
        i, j = np.abs(la - y).argmin(), np.abs(lo - x).argmin()
        land = not usable[i, j]
        if land:
            c, k = tree.query(unit_xyz([y], [x]))
            i, j = ui[k[0]], uj[k[0]]
        up = deseasonalize_monthly(sv[:, i, j], mo)
        band = deseasonalize_monthly(band_series(sv[:, i:i + 1, :], lo, j)[:, 0], mo)
        m_up = ols_slope(up, td) * DAYS_PER_DECADE
        m_bd = ols_slope(band, td) * DAYS_PER_DECADE
        rows.append(dict(period=f"{years[0]}–{years[1]}", point=name, up_lon=x, up_lat=y, cell_lon=lo[j],
                         cell_lat=la[i], moved_km=float(chord_km(np.linalg.norm(
                             unit_xyz([y], [x]) - unit_xyz([la[i]], [lo[j]])))) if land else 0.0,
                         m_up=m_up, m_oc1=m_oc1, alpha_oc1=alpha_from_trends(m_up, m_oc1),
                         err_oc1=alpha_ui_mc(oc1, up, td, N_MC),
                         m_band=m_bd, alpha_same_lat=alpha_from_trends(m_up, m_bd),
                         err_same_lat=alpha_ui_mc(band, up, td, N_MC),
                         alpha_oc1_figure1a=alpha_from_trends(0.0, m_oc1) if land else np.nan,
                         n_months=int(np.isfinite(up).sum()), first=str(t[0].date()), last=str(t[-1].date())))
    print(f"Profile {years[0]}–{years[1]}: {len(rows)} points, OC1 cell {lo[j_oc]:.3f} {la[i_oc]:.3f}, "
          f"m_oc1 {m_oc1:.3f} °C/decade, {t.size} months ({t[0].date()} – {t[-1].date()})")
    return pd.DataFrame(rows)


prof = pd.concat([profile(PAPER_YEARS), profile(YEARS)], ignore_index=True)
prof.to_csv("results/21_alpha_ui_profile.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print("\n=== A. α_UI latitudinal profile (°; ± MC error) ===")
    show = prof[prof.moved_km > 0][["period", "up_lon", "up_lat", "cell_lon", "cell_lat", "moved_km",
                                    "alpha_oc1", "alpha_oc1_figure1a"]]
    print("Points whose nearest-lon/nearest-lat cell is land (moved to the nearest ocean cell):")
    print(show.round(3).to_string(index=False))
    for per, g in prof.groupby("period", sort=False):
        print(f"{per}: α OC1 median {g.alpha_oc1.median():.2f}° (range {g.alpha_oc1.min():.2f} to "
              f"{g.alpha_oc1.max():.2f}), same lat median {g.alpha_same_lat.median():.2f}° (range "
              f"{g.alpha_same_lat.min():.2f} to {g.alpha_same_lat.max():.2f}); Spearman OC1 vs same lat "
              f"{stats.spearmanr(g.alpha_oc1, g.alpha_same_lat)[0]:.2f}; median MC error "
              f"{g.err_oc1.median():.2f}° / {g.err_same_lat.median():.2f}°")
    print(prof[prof.point != ""][["period", "point", "alpha_oc1", "err_oc1", "alpha_same_lat",
                                  "err_same_lat"]].round(2).to_string(index=False))
print(f"({time.time() - t0:.0f}s)")

# =============== B1. OISST maps 2003–2024 ===============
t_oi, la, lo, sv = read_oisst(OISST_FILE, SST_BOX, YEARS)
assert t_oi.size == 12 * (YEARS[1] - YEARS[0] + 1), "OISST does not cover all months of the period"
mo_oi, td_oi = t_oi.month.values, days(t_oi)
old_oi = t_oi.year <= OLD_END
band = np.stack([band_series(sv, lo, j) for j in range(lo.size)], axis=2)           # (t, lat, lon)
cell_ok = (np.isfinite(sv).mean(axis=0) >= MIN_CELL_FRAC) & (np.isfinite(band).mean(axis=0) >= MIN_CELL_FRAC)
i_oc, j_oc = np.abs(la - OC1[1]).argmin(), np.abs(lo - OC1[0]).argmin()


def oisst_trends(k):
    d_up = deseasonalize_monthly(sv[k], mo_oi[k])
    d_bd = deseasonalize_monthly(band[k], mo_oi[k])
    m_up = ols_slope(d_up, td_oi[k]) * DAYS_PER_DECADE
    m_bd = ols_slope(d_bd, td_oi[k]) * DAYS_PER_DECADE
    m_oc1 = float(m_up[i_oc, j_oc])
    m_up, m_bd = np.where(cell_ok, m_up, np.nan), np.where(cell_ok, m_bd, np.nan)
    return d_up, d_bd, m_up, m_bd, m_oc1


d_up_oi, d_bd_oi, m_up_oi, m_bd_oi, m_oc1_oi = oisst_trends(np.ones(t_oi.size, bool))
_, _, m_up_oi_old, m_bd_oi_old, m_oc1_oi_old = oisst_trends(old_oi)
a_oi = {"same lat": alpha_from_trends(m_up_oi, m_bd_oi), "OC1 fixed": alpha_from_trends(m_up_oi, m_oc1_oi)}
a_oi_old = {"same lat": alpha_from_trends(m_up_oi_old, m_bd_oi_old),
            "OC1 fixed": alpha_from_trends(m_up_oi_old, m_oc1_oi_old)}
print(f"OISST {OISST_FILE.name}: {cell_ok.sum()} usable cells; OC1 cell {lo[j_oc]:.3f} {la[i_oc]:.3f} "
      f"m_oc1 {m_oc1_oi:.3f} °C/decade (2003–{OLD_END}: {m_oc1_oi_old:.3f})")
# the paper file and the global file are the same OISST: profile 2003–2024 vs the map at the same cells
p2 = prof[prof.period == f"{YEARS[0]}–{YEARS[1]}"]
ii = np.abs(la[None, :] - p2.cell_lat.values[:, None]).argmin(1)
jj = np.abs(lo[None, :] - p2.cell_lon.values[:, None]).argmin(1)
print(f"Profile vs global-file map at the same cells: max |Δα| OC1 "
      f"{np.nanmax(np.abs(a_oi['OC1 fixed'][ii, jj] - p2.alpha_oc1.values)):.2e}°, same lat "
      f"{np.nanmax(np.abs(a_oi['same lat'][ii, jj] - p2.alpha_same_lat.values)):.2e}°")

# =============== B2. MODIS 4 km maps 2003–2024 ===============
ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
times = pd.DatetimeIndex(ds["chl"].time.values)
nrow, ncol = ds["chl"].shape[1:] if ds["chl"].dims[0] == "time" else ds["chl"].transpose("time", ...).shape[1:]
lat_r = ds["lat"].values
lon2d = ds["lon"].values
lon2 = lon2d.ravel()
lat2 = np.broadcast_to(lat_r[:, None], (nrow, ncol)).ravel()
with nc.Dataset(str(SST4_FILE)) as f:
    t_sst = pd.to_datetime(nc.num2date(f["time"][:], f["time"].units, only_use_cftime_datetimes=False,
                                       only_use_python_datetimes=True))
    assert len(t_sst) == len(times) and (abs(t_sst - times) < pd.Timedelta(minutes=1)).all(), \
        "SST file is not on the Chl time steps"
    sst = np.ma.filled(f["sst"][:].astype(np.float32), np.nan)          # (time, row, col)
months = pd.period_range(f"{YEARS[0]}-01", f"{YEARS[1]}-12", freq="M")
t_mon = pd.DatetimeIndex([pd.Timestamp(p.year, p.month, 15) for p in months])
mo_m, td_m, old_m = t_mon.month.values, days(t_mon), t_mon.year.values <= OLD_END
step_month = pd.PeriodIndex(times, freq="M")
mid = np.array([months.get_loc(p) if (YEARS[0] <= p.year <= YEARS[1]) else -1 for p in step_month])
M = np.zeros((months.size, times.size))
M[mid[mid >= 0], np.flatnonzero(mid >= 0)] = 1.0


def monthly(x):
    """8-day (t, n) → monthly (months, n), mean of the valid composites, ≥ MIN_STEPS_MONTH."""
    fin = np.isfinite(x)
    cnt = M @ fin
    return np.where(cnt >= MIN_STEPS_MONTH, (M @ np.where(fin, x, 0)) / np.maximum(cnt, 1), np.nan)


def trends_4km(up, bd, k):
    ok_up = np.isfinite(up[k]).mean(axis=0) >= MIN_MONTH_FRAC
    ok_bd = np.isfinite(bd[k]).mean(axis=0) >= MIN_MONTH_FRAC
    d_up = deseasonalize_monthly(up[k], mo_m[k])
    d_bd = deseasonalize_monthly(bd[k], mo_m[k])
    m_up = np.where(ok_up, ols_slope(d_up, td_m[k]) * DAYS_PER_DECADE, np.nan)
    m_bd = np.where(ok_up & ok_bd, ols_slope(d_bd, td_m[k]) * DAYS_PER_DECADE, np.nan)
    return d_up, d_bd, m_up, m_bd


z = np.load(f"results/17_cores_P{PCT}.npz")
sel = z["ys_idx"] * ncol + z["xs_idx"]
regime = z["regime"]
lat_s, lon_s = z["lat_sel"], z["lon_sel"]
k_reg = int(regime.max() + 1)
if k_reg != 3:
    REGIME_NAMES = {c: f"C{c}" for c in range(k_reg)}
cls4 = np.load(f"results/20_chlsst4km_P{PCT}.npz")["cls_4km"]
oc1_bins = np.flatnonzero(chord_km(np.linalg.norm(unit_xyz(lat2, lon2) - unit_xyz([la[i_oc]], [lo[j_oc]]),
                                                  axis=1)) <= OC1_RADIUS_KM)
full_m = np.ones(months.size, bool)
m4 = {key: np.full(nrow * ncol, np.nan) for key in ("up", "bd", "up_old", "bd_old")}
sel_up = np.full((months.size, sel.size), np.nan)
sel_bd = np.full((months.size, sel.size), np.nan)
oc1_mon = np.full((months.size, oc1_bins.size), np.nan)
pos_sel = {int(b): i for i, b in enumerate(sel)}
pos_oc1 = {int(b): i for i, b in enumerate(oc1_bins)}
for r in range(nrow):
    cols = np.flatnonzero(np.isfinite(lon2d[r]))
    if cols.size == 0:
        continue
    lo_r = lon2d[r, cols]
    o = np.argsort(lo_r)
    cols, lo_r = cols[o], lo_r[o]
    S = sst[:, r, cols]
    fin = np.isfinite(S)
    cs = np.concatenate([np.zeros((S.shape[0], 1)), np.cumsum(np.where(fin, S, 0), axis=1)], axis=1)
    cn = np.concatenate([np.zeros((S.shape[0], 1)), np.cumsum(fin, axis=1)], axis=1)
    a = np.searchsorted(lo_r, lo_r - OFFSHORE_DEG - 0.5, side="left")
    b = np.searchsorted(lo_r, lo_r - OFFSHORE_DEG + 0.5, side="right")
    inside = lo_r - OFFSHORE_DEG - 0.5 >= lo_r[0] - 1e-6
    cnt = cn[:, b] - cn[:, a]
    bd8 = np.where(inside[None, :] & (b - a > 0)[None, :] & (cnt >= MIN_BAND_FRAC * (b - a)[None, :]),
                   (cs[:, b] - cs[:, a]) / np.maximum(cnt, 1), np.nan)
    up_m, bd_m = monthly(S.astype(float)), monthly(bd8)
    flat = r * ncol + cols
    d_up, d_bd, m4["up"][flat], m4["bd"][flat] = trends_4km(up_m, bd_m, full_m)
    _, _, m4["up_old"][flat], m4["bd_old"][flat] = trends_4km(up_m, bd_m, old_m)
    for c_i, fb in enumerate(flat):
        if int(fb) in pos_sel:
            sel_up[:, pos_sel[int(fb)]] = np.where(np.isfinite(m4["up"][fb]), d_up[:, c_i], np.nan)
            sel_bd[:, pos_sel[int(fb)]] = np.where(np.isfinite(m4["bd"][fb]), d_bd[:, c_i], np.nan)
        if int(fb) in pos_oc1:
            oc1_mon[:, pos_oc1[int(fb)]] = up_m[:, c_i]
del sst
oc1_4 = np.nanmean(oc1_mon, axis=1)
m_oc1_4 = ols_slope(deseasonalize_monthly(oc1_4, mo_m), td_m) * DAYS_PER_DECADE
m_oc1_4_old = ols_slope(deseasonalize_monthly(oc1_4[old_m], mo_m[old_m]), td_m[old_m]) * DAYS_PER_DECADE
a_4 = {"same lat": alpha_from_trends(m4["up"], m4["bd"]), "OC1 fixed": alpha_from_trends(m4["up"], m_oc1_4)}
a_4_old = {"same lat": alpha_from_trends(m4["up_old"], m4["bd_old"]),
           "OC1 fixed": alpha_from_trends(m4["up_old"], m_oc1_4_old)}
print(f"MODIS 4 km: {np.isfinite(a_4['same lat']).sum()} bins with α same lat, "
      f"{np.isfinite(a_4['OC1 fixed']).sum()} with α OC1; OC1 = {oc1_bins.size} bins ≤ {OC1_RADIUS_KM} km, "
      f"{np.isfinite(oc1_4).sum()} of {months.size} months, m_oc1 {m_oc1_4:.3f} °C/decade "
      f"(2003–{OLD_END}: {m_oc1_4_old:.3f}) ({time.time() - t0:.0f}s)")

# =============== C. P{pct} pixels ===============
LA, LO = np.meshgrid(la, lo, indexing="ij")
ok_flat = np.flatnonzero(cell_ok.ravel())
c_, k_ = cKDTree(unit_xyz(LA.ravel()[ok_flat], LO.ravel()[ok_flat])).query(unit_xyz(lat_s, lon_s))
iy, ix = np.unravel_index(ok_flat[k_], LA.shape)
has_oi = chord_km(c_) <= MAX_CELL_KM
pix = {}
for ref in REF_COLORS:
    pix[("OISST 0.25°", ref)] = np.where(has_oi, a_oi[ref][iy, ix], np.nan)
    pix[("MODIS 4 km", ref)] = a_4[ref][sel]
pix_old = {}
for ref in REF_COLORS:
    pix_old[("OISST 0.25°", ref)] = np.where(has_oi, a_oi_old[ref][iy, ix], np.nan)
    pix_old[("MODIS 4 km", ref)] = a_4_old[ref][sel]

# regime-mean series
oc1_oi_d = d_up_oi[:, i_oc, j_oc]
oc1_4_d = deseasonalize_monthly(oc1_4, mo_m)
rrows = []
for r in range(k_reg):
    m = regime == r
    series = {"OISST 0.25°": (np.nanmean(d_up_oi[:, iy[m & has_oi], ix[m & has_oi]], axis=1),
                              np.nanmean(d_bd_oi[:, iy[m & has_oi], ix[m & has_oi]], axis=1), oc1_oi_d, td_oi),
              "MODIS 4 km": (np.nanmean(sel_up[:, m], axis=1), np.nanmean(sel_bd[:, m], axis=1), oc1_4_d, td_m)}
    for prod, (up, bd, oc1, td) in series.items():
        m_up = ols_slope(up, td) * DAYS_PER_DECADE
        for ref, oc in (("same lat", bd), ("OC1 fixed", oc1)):
            m_oc = ols_slope(oc, td) * DAYS_PER_DECADE
            rrows.append(dict(regime=REGIME_NAMES[r], product=prod, reference=ref, m_up=m_up, m_oc=m_oc,
                              alpha=float(alpha_from_trends(m_up, m_oc)), err_mc=alpha_ui_mc(oc, up, td, N_MC),
                              n_pixels=int(m.sum()), n_months_up=int(np.isfinite(up).sum())))
rtab = pd.DataFrame(rrows)
rtab.to_csv(f"results/21_alpha_ui_regimes_P{PCT}.csv", index=False)

crows = []
for r in range(k_reg):
    for c_ in [None] + list(CLS):
        m = (regime == r) if c_ is None else (regime == r) & (cls4 == c_)
        if m.sum() < 50:
            continue
        for (prod, ref), a in pix.items():
            v = a[m][np.isfinite(a[m])]
            crows.append(dict(regime=REGIME_NAMES[r], cls="all" if c_ is None else CLS[c_], product=prod,
                              reference=ref, n_pixels=int(m.sum()), n_valid=int(v.size),
                              median=np.median(v) if v.size else np.nan,
                              q25=np.percentile(v, 25) if v.size else np.nan,
                              q75=np.percentile(v, 75) if v.size else np.nan,
                              pct_positive=100 * float((v > 0).mean()) if v.size else np.nan))
ctab = pd.DataFrame(crows)
ctab.to_csv(f"results/21_alpha_ui_classes_P{PCT}.csv", index=False)

tr = xr.open_dataset("results/10_pixel_trends_modis.nc")
chl_tr = {mt: tr[f"{mt}_slope_pct_per_decade"].values[z["ys_idx"], z["xs_idx"]] for mt in METRICS}
srows = []
for r in range(k_reg):
    m = regime == r
    for (prod, ref), a in pix.items():
        for mt in METRICS:
            ok = m & np.isfinite(a) & np.isfinite(chl_tr[mt])
            srows.append(dict(regime=REGIME_NAMES[r], product=prod, reference=ref, chl_metric=mt,
                              n_pixels=int(ok.sum()),
                              spearman=stats.spearmanr(a[ok], chl_tr[mt][ok])[0] if ok.sum() >= 50 else np.nan))
stab = pd.DataFrame(srows)
stab.to_csv(f"results/21_alpha_ui_vs_chl_trends_P{PCT}.csv", index=False)

prows = []
for per, src_ in ((f"{YEARS[0]}–{YEARS[1]}", pix), (f"{YEARS[0]}–{OLD_END}", pix_old)):
    for r in range(k_reg):
        m = regime == r
        for ref in REF_COLORS:
            a4, ao = src_[("MODIS 4 km", ref)], src_[("OISST 0.25°", ref)]
            ok = m & np.isfinite(a4) & np.isfinite(ao)
            prows.append(dict(period=per, regime=REGIME_NAMES[r], reference=ref, n_pixels=int(ok.sum()),
                              spearman_4km_vs_oisst=stats.spearmanr(a4[ok], ao[ok])[0],
                              median_4km=np.median(a4[ok]), median_oisst=np.median(ao[ok]),
                              median_diff_4km_minus_oisst=np.median(a4[ok] - ao[ok])))
ptab = pd.DataFrame(prows)
ptab.to_csv(f"results/21_alpha_ui_products_P{PCT}.csv", index=False)

with pd.option_context("display.width", 250, "display.max_rows", 300):
    print(f"\n=== C. Regime-mean α_UI {YEARS[0]}–{YEARS[1]} (°, ± MC error; trends °C/decade) ===")
    print(rtab.round(3).to_string(index=False))
    print(f"\n=== Pixel α_UI per regime × 4 km class (°) ===")
    print(ctab.round(2).to_string(index=False))
    print(f"\n=== Spearman pixel α_UI vs Chl trend (%/decade, notebook 10), per regime ===")
    print(stab.pivot_table(index=["regime", "product", "reference"], columns="chl_metric",
                           values="spearman").round(2).to_string())
    print(f"\n=== 4 km vs OISST pixel α_UI ===")
    print(ptab.round(3).to_string(index=False))

np.savez(f"results/21_alpha_ui_P{PCT}.npz", ys_idx=z["ys_idx"], xs_idx=z["xs_idx"], lat_sel=lat_s, lon_sel=lon_s,
         regime=regime, cls_4km=cls4,
         **{f"alpha_{p.split()[0].lower()}_{ref.split()[0].lower()}": a for (p, ref), a in pix.items()},
         m_up_4km=m4["up"][sel], m_band_4km=m4["bd"][sel], m_oc1_4km=m_oc1_4,
         m_up_oisst=np.where(has_oi, m_up_oi[iy, ix], np.nan), m_band_oisst=np.where(has_oi, m_bd_oi[iy, ix], np.nan),
         m_oc1_oisst=m_oc1_oi)

# =============== figures ===============
Path(f"figures/P{PCT}").mkdir(parents=True, exist_ok=True)
proj = ccrs.PlateCarree()

# profile
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH * 0.75, DOUBLE_COL_WIDTH * 0.62), sharey=True)
xmax = 1.05 * np.nanmax(np.abs(np.r_[prof.alpha_oc1 + prof.err_oc1, prof.alpha_same_lat + prof.err_same_lat,
                                     prof.alpha_oc1 - prof.err_oc1, prof.alpha_same_lat - prof.err_same_lat]))
for ax, (per, g) in zip(axes, prof.groupby("period", sort=False)):
    for ref, col, a_c, e_c in (("OC1 fixed", "alpha_oc1", "alpha_oc1", "err_oc1"),
                               ("same lat", "alpha_same_lat", "alpha_same_lat", "err_same_lat")):
        ax.fill_betweenx(g.up_lat, g[a_c] - g[e_c], g[a_c] + g[e_c], color=REF_COLORS[ref], alpha=0.15, lw=0)
        ax.plot(g[a_c], g.up_lat, "-o", color=REF_COLORS[ref], ms=1.8, lw=0.8,
                label="OC1 fixed (paper)" if ref == "OC1 fixed" else f"same lat, {OFFSHORE_DEG:.0f}° W band")
    land = g[g.moved_km > 0]
    if per.startswith(str(PAPER_YEARS[0])) and len(land):
        ax.plot(land.alpha_oc1_figure1a, land.up_lat, "x", color="0.45", ms=4, mew=0.8,
                label="Figure1a.m at land cells (m$_{up}$ = 0)")
    for _, p in g[g.point != ""].iterrows():
        ax.annotate(p.point, (p.alpha_oc1, p.up_lat), xytext=(4, -2), textcoords="offset points", fontsize=5.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlim(-xmax, xmax)
    ax.set_xlabel("α$_{UI}$ (°)", fontsize=6)
    ax.set_title(f"{'ab'[list(prof.period.unique()).index(per)]}  OISST v2.1, {per}", fontsize=7, loc="left")
    ax.tick_params(labelsize=6)
axes[0].set_ylabel("latitude of the coastal point (°N)", fontsize=6)
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=5.5, frameon=False, loc="lower center",
           ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.subplots_adjust(bottom=0.17)
fig.suptitle("α$_{UI}$ along the Canary coast (> 0: coast warms more slowly than the offshore reference); "
             f"shading ± MC error ({N_MC} realizations)", fontsize=6.5)
save_nature(fig, "figures/21_alpha_ui_profile.png")

# maps + regime values
vmax = float(np.nanpercentile(np.abs(np.concatenate([a[np.isfinite(a)] for a in pix.values()])), 98))
fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, DOUBLE_COL_WIDTH * 0.95))
gs0 = fig.add_gridspec(2, 1, height_ratios=[1.5, 1], hspace=0.28, top=0.93)
gs = gs0[0].subgridspec(1, 4, wspace=0.08)
gs2 = gs0[1].subgridspec(1, 2, wspace=0.35, width_ratios=[1, 1.3])
# α_UI is a coast-vs-offshore index: the maps show only the P{pct} Chl pixels (the pixels of the
# regime numbers; OISST value = nearest usable cell ≤ MAX_CELL_KM), not the open ocean
panels = [("a  OISST, same lat", ("OISST 0.25°", "same lat")), ("b  OISST, OC1 fixed", ("OISST 0.25°", "OC1 fixed")),
          ("c  4 km, same lat", ("MODIS 4 km", "same lat")), ("d  4 km, OC1 fixed", ("MODIS 4 km", "OC1 fixed"))]
for i, (title, key) in enumerate(panels):
    ax = fig.add_subplot(gs[0, i], projection=proj)
    gl = _add_map_basics(ax, EXTENT)
    k = np.isfinite(pix[key])
    ax.scatter(lon_s[~k], lat_s[~k], s=0.3, lw=0, color="0.6", transform=proj, rasterized=True, zorder=2)
    im = ax.scatter(lon_s[k], lat_s[k], c=pix[key][k], s=0.3, lw=0, cmap="RdBu", vmin=-vmax, vmax=vmax,
                    transform=proj, rasterized=True, zorder=3)
    ax.plot(OC1[0], OC1[1], marker="*", color="k", ms=5, transform=proj, zorder=6)
    gl.xlocator = mticker.FixedLocator([-20, -15, -10, -5])
    if i:
        gl.left_labels = False
    ax.set_title(title, fontsize=7, loc="left")
cax = fig.add_axes([0.3, gs0[0].get_position(fig).y0 - 0.035, 0.4, 0.01])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
cb.set_label(f"α$_{{UI}}$ 2003–2024 (°) at the P{PCT} pixels (grey: no value); > 0 coast warms more slowly; ★ OC1", fontsize=6)
cb.ax.tick_params(labelsize=6)

ax = fig.add_subplot(gs2[0, 0])
combos = [("OISST 0.25°", "same lat"), ("OISST 0.25°", "OC1 fixed"), ("MODIS 4 km", "same lat"),
          ("MODIS 4 km", "OC1 fixed")]
cc = ["#d95f02", "#252525", "#fdae6b", "#969696"]
w = 0.2
for j_, (prod, ref) in enumerate(combos):
    g = rtab[(rtab["product"] == prod) & (rtab.reference == ref)]
    ax.bar(np.arange(k_reg) + (j_ - 1.5) * w, g.alpha, w * 0.92, yerr=g.err_mc, color=cc[j_],
           error_kw=dict(lw=0.6, capsize=1.5), label=f"{prod}, {ref}")
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks(np.arange(k_reg), [f"C{r}" for r in range(k_reg)], fontsize=6)
ax.set_ylabel("α$_{UI}$ of the regime-mean series (°)", fontsize=6)
ax.tick_params(labelsize=6)
ax.legend(fontsize=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
ax.set_title(f"e  P{PCT} regimes, ± MC error", fontsize=7, loc="left")

ax = fig.add_subplot(gs2[0, 1])
piv = stab.pivot_table(index=["regime", "product", "reference"], columns="chl_metric", values="spearman",
                       sort=False)[list(METRICS)]
imh = ax.imshow(piv.values, cmap="PuOr_r", vmin=-0.6, vmax=0.6, aspect="auto")
for (yy, xx), v in np.ndenumerate(piv.values):
    if np.isfinite(v):
        ax.text(xx, yy, f"{v:.2f}", ha="center", va="center", fontsize=4.8)
ax.set_xticks(range(len(METRICS)), ["background", "peak", "amplitude", "annual mean"], fontsize=5.5)
ax.set_yticks(range(len(piv)), [f"{a.split()[0]} {b.split()[0]} {c}" for a, b, c in piv.index], fontsize=4.8)
ax.set_title("f  Spearman pixel α$_{UI}$ vs Chl trend 2003–2024", fontsize=7, loc="left")
fig.colorbar(imh, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=5)
fig.suptitle(f"α$_{{UI}}$ 2003–2024, OISST 0.25° and MODIS-Aqua 4 km; P{PCT} regimes", fontsize=7, y=0.995)
save_nature(fig, f"figures/P{PCT}/21_alpha_ui_maps_P{PCT}.png")
print(f"Done ({time.time() - t0:.0f}s)")
