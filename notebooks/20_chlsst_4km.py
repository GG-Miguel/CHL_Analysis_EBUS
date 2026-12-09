"""
# 20 — Chlorophyll × SST classes at 4 km (MODIS-Aqua SST on the Chl pixels)

Notebook 17 classified the P{pct} pixels into upwelling core / high Chl not
cold / cold lower Chl / neither with NOAA OISST (0.25°, monthly): about 22 Chl
pixels share one OISST cell, so in the north (C2) core and periphery could not
be separated. Here the same classes are rebuilt with the MODIS-Aqua 8-day 4 km
daytime SST already on the Chl bin grid and Chl 8-day steps
(scripts/data_prep/build_canary_modis_sst_erddap.py; ERDDAP, old NASA
processing 2003–2018, R2019.0 from 2019; 2019 offset R2019.0 − old = −0.09 °C).

Rules (fixed before running, the OISST rules of notebook 17 moved to 4 km):
  ui_sst_4km     per 8-day step: SST of the offshore band (same bin row,
                 OFFSHORE_DEG ± 0.5° further west, ≥ 50 % of its bins valid)
                 − SST at the pixel; positive = colder coast. Monthly
                 climatology 2003–2024 from the 8-day values (month of the Chl
                 time stamp), each calendar month needs ≥ MIN_PER_MONTH values;
                 the pixel needs all 12 months.
  ui_top3_4km    mean of the 3 strongest months of that climatology (the class
                 variable), ui_ann_4km the mean of the 12 months.
  r_chl_sst_4km  Pearson r of 8-day anomalies (calendar-month mean removed) of
                 log10 Chl and SST at the same pixel, ≥ 100 paired steps.
  cold           ui_top3_4km ≥ P95 of the same index over the bins 300–600 km
                 (great-circle, Natural Earth 10 m coastline) from the coast in
                 the latitude range of the pixels (noise level of the index).
  high Chl       pixel inside the next fixed B0 percentile domain (P95 → P97.5,
                 notebook 11), as in notebook 17.
Classes: 0 upwelling core (high Chl, cold), 1 high Chl not cold, 2 cold lower
Chl, 3 neither, −1 no SST index. Trends per regime × class (≥ 50 pixels),
Theil–Sen + MK, BH-FDR over all of them, as in notebook 17.

Checks
  - version change: the whole index is recomputed with 2003–2018 only (one
    processing) → class agreement with the full period.
  - 4 km vs OISST: the OISST classes are rebuilt from results/17_cores_P{pct}.npz
    and the threshold in results/17_cores_chlsst_classes_P{pct}.csv → cross-tab
    per regime.

Env CORE_PCT (default 95), MODIS_SST_FILE (default
/data/mgg/Satelite/SST/MODIS_AQUA_ERDDAP/MODIS_AQUA_SST_8D_ERDDAP_canary_ebus.nc),
OFFSHORE_DEG (default 5), MIN_PER_MONTH (default 10).

Outputs
  results/20_chlsst4km_P{pct}.npz                    per-pixel 4 km SST features and classes
  results/20_chlsst4km_{classes,metrics,trends}_P{pct}.csv
  results/20_chlsst4km_vs_oisst_P{pct}.csv           cross-tab 4 km vs OISST classes per regime
  results/20_chlsst4km_version_check_P{pct}.csv      full period vs 2003–2018 only
  results/20_chlsst4km_discrimination_P{pct}.csv     per regime: AUC of the SST index for high Chl vs
                                                     the rest, Spearman vs recurrence / log P90 (4 km and OISST)
  results/20_chlsst4km_cross_shore_P{pct}.csv        per regime × distance to coast: medians of the SST
                                                     indices, Chl P90, recurrence; % high Chl and % core
  figures/P{pct}/20_chlsst4km_P{pct}.png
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
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
from scipy import stats
from scipy.spatial import cKDTree

from src.utils.config import DATA_DIR, MODISA_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.statistics.regional import regional_metrics, trend_table
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)

_p = os.environ.get("CORE_PCT", "95")
PCT = float(_p) if "." in _p else int(_p)
SST4_FILE = Path(os.environ.get("MODIS_SST_FILE", "/data/mgg/Satelite/SST/MODIS_AQUA_ERDDAP/"
                                "MODIS_AQUA_SST_8D_ERDDAP_canary_ebus.nc"))
OFFSHORE_DEG = float(os.environ.get("OFFSHORE_DEG", "5"))
MIN_PER_MONTH = int(os.environ.get("MIN_PER_MONTH", "10"))
MIN_BAND_FRAC = 0.5
MIN_PAIRS = 100
OFFSHORE_KM = (300, 600)
DIST_BINS = [0, 10, 25, 50, 100, 200, 600]     # km, cross-shore profile
R_EARTH = 6371.0
YEARS = (2003, 2024)
HIGH_PCT = {85: 90, 90: 95, 95: 97.5, 97.5: 99}[PCT]
REGIME_NAMES = {0: "C0 south spring", 1: "C1 south winter", 2: "C2 north permanent"}
CLS = {0: "upwelling core (high Chl, cold)", 1: "high Chl, not cold", 2: "cold, lower Chl", 3: "neither"}
CLS_COLORS = {-1: "#252525", 0: "#08519c", 1: "#e6550d", 2: "#9ecae1", 3: "#c2a5cf"}
EXTENT = [-21, -5, 10, 44]
t0 = time.time()


def unit_xyz(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def chord_km(c):
    return 2 * R_EARTH * np.arcsin(np.clip(np.asarray(c) / 2, 0, 1))


# ---------------- data ----------------
ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl = ds["chl"].transpose("time", ...)
times = pd.DatetimeIndex(chl.time.values)
nrow, ncol = chl.shape[1:]
vals = chl.values.reshape(chl.shape[0], -1)
lat_r = ds["lat"].values
lon2d = ds["lon"].values
lon2 = lon2d.ravel()
lat2 = np.broadcast_to(lat_r[:, None], (nrow, ncol)).ravel()

with nc.Dataset(str(SST4_FILE)) as f:
    t_sst = pd.to_datetime(nc.num2date(f["time"][:], f["time"].units, only_use_cftime_datetimes=False,
                                       only_use_python_datetimes=True))
    assert len(t_sst) == len(times) and (abs(t_sst - times) < pd.Timedelta(minutes=1)).all(), \
        "SST file is not on the Chl time steps"
    assert f["sst"].shape[1:] == (nrow, ncol), "SST file is not on the Chl grid"
    sst = np.ma.filled(f["sst"][:].astype(np.float32), np.nan)          # (time, row, col)
    source = np.ma.filled(f["source"][:], -1)
print(f"SST {SST4_FILE.name}: {np.isin(source, [0, 1, 2]).sum()} of {len(times)} steps with SST "
      f"({time.time() - t0:.0f}s)")

z = np.load(f"results/17_cores_P{PCT}.npz")
sel = z["ys_idx"] * ncol + z["xs_idx"]
regime = z["regime"]
lat_s, lon_s = z["lat_sel"], z["lon_sel"]
k_reg = int(regime.max() + 1)
if k_reg != 3:
    REGIME_NAMES = {c: f"C{c}" for c in range(k_reg)}
zh = np.load(f"results/11_gmm_labels_P{HIGH_PCT}.npz")
high_chl = np.isin(sel, zh["ys_idx"] * ncol + zh["xs_idx"])

in_years = (times.year >= YEARS[0]) & (times.year <= YEARS[1])
month = times.month.values


# ---------------- 4 km SST upwelling index for every bin ----------------
def ui_climatology(steps):
    """Monthly climatology (12, row, col) of UI over the given 8-day steps, and the per-step UI."""
    ui = np.full((steps.size, nrow, ncol), np.nan, np.float32)
    for r in range(nrow):
        cols = np.flatnonzero(np.isfinite(lon2d[r]))
        if cols.size == 0:
            continue
        lo = lon2d[r, cols]
        order = np.argsort(lo)
        cols, lo = cols[order], lo[order]
        S = sst[steps][:, r, cols]                                   # (t, n)
        fin = np.isfinite(S)
        cs = np.concatenate([np.zeros((S.shape[0], 1)), np.cumsum(np.where(fin, S, 0), axis=1)], axis=1)
        cn = np.concatenate([np.zeros((S.shape[0], 1)), np.cumsum(fin, axis=1)], axis=1)
        a = np.searchsorted(lo, lo - OFFSHORE_DEG - 0.5, side="left")
        b = np.searchsorted(lo, lo - OFFSHORE_DEG + 0.5, side="right")
        inside = lo - OFFSHORE_DEG - 0.5 >= lo[0] - 1e-6                # whole band inside the row
        nb = b - a
        cnt = cn[:, b] - cn[:, a]
        band = (cs[:, b] - cs[:, a]) / np.maximum(cnt, 1)
        good = inside[None, :] & (nb[None, :] > 0) & (cnt >= MIN_BAND_FRAC * nb[None, :])
        ui[:, r, cols] = np.where(good, band - S, np.nan)
    clim = np.full((12, nrow, ncol), np.nan, np.float32)
    for mo in range(1, 13):
        u = ui[month[steps] == mo]
        n = np.isfinite(u).sum(axis=0)
        clim[mo - 1] = np.where(n >= MIN_PER_MONTH, np.nanmean(u, axis=0), np.nan)
    return clim, ui


def features(clim):
    ok = np.isfinite(clim).all(axis=0)
    top3 = np.where(ok, np.sort(clim, axis=0)[-3:].mean(axis=0), np.nan)
    ann = np.where(ok, clim.mean(axis=0), np.nan)
    return top3.ravel(), ann.ravel()


steps_all = np.flatnonzero(in_years)
clim_all, ui_steps = ui_climatology(steps_all)
top3_all, ann_all = features(clim_all)
steps_old = np.flatnonzero(in_years & (source == 0))
clim_old, _ = ui_climatology(steps_old)
top3_old, _ = features(clim_old)
print(f"UI_SST 4 km: {np.isfinite(top3_all).sum()} bins with a complete climatology "
      f"({steps_all.size} steps 2003–2024; 2003–2018 only: {np.isfinite(top3_old).sum()} bins, "
      f"{steps_old.size} steps) ({time.time() - t0:.0f}s)")

# ---------------- noise level: bins 300–600 km offshore ----------------
pts = []
for geom in shpreader.Reader(shpreader.natural_earth("10m", "physical", "coastline")).geometries():
    for line in getattr(geom, "geoms", [geom]):
        xy = np.asarray(line.coords)
        k_ = (xy[:, 0] > -40) & (xy[:, 0] < 10) & (xy[:, 1] > 0) & (xy[:, 1] < 55)
        if k_.any():
            pts.append(xy[k_])
pts = np.vstack(pts)
real = np.flatnonzero(np.isfinite(lon2))
d_bin = np.full(lon2.size, np.nan)
d_bin[real] = chord_km(cKDTree(unit_xyz(pts[:, 1], pts[:, 0])).query(unit_xyz(lat2[real], lon2[real]))[0])
ref = np.isfinite(d_bin) & (d_bin >= OFFSHORE_KM[0]) & (d_bin <= OFFSHORE_KM[1]) \
    & (lat2 >= lat_s.min()) & (lat2 <= lat_s.max())


def classes(top3):
    r_ = ref & np.isfinite(top3)
    thr = float(np.percentile(top3[r_], 95))
    u = top3[sel]
    has = np.isfinite(u)
    cold = has & (u >= thr)
    cls = np.where(~has, -1, np.where(high_chl & cold, 0, np.where(high_chl, 1, np.where(cold, 2, 3))))
    return cls, thr, int(r_.sum())


cls4, thr4, n_ref = classes(top3_all)
cls_old, thr_old, n_ref_old = classes(top3_old)
print(f"Cold threshold (P95 of {n_ref} bins {OFFSHORE_KM[0]}–{OFFSHORE_KM[1]} km offshore): {thr4:.2f} °C; "
      f"2003–2018 only: {thr_old:.2f} °C ({n_ref_old} bins)")

# ---------------- 8-day Chl–SST coupling at the pixel ----------------
X = np.log10(vals[steps_all][:, sel])
Y = sst.reshape(sst.shape[0], -1)[steps_all][:, sel].astype(float)
for arr in (X, Y):
    for mo in range(1, 13):
        k = month[steps_all] == mo
        arr[k] -= np.nanmean(arr[k], axis=0)
pair = np.isfinite(X) & np.isfinite(Y)
Xa = np.where(pair, X, np.nan); Ya = np.where(pair, Y, np.nan)
Xa -= np.nanmean(Xa, axis=0); Ya -= np.nanmean(Ya, axis=0)
r_cs = np.nansum(Xa * Ya, axis=0) / np.sqrt(np.nansum(Xa ** 2, axis=0) * np.nansum(Ya ** 2, axis=0))
r_cs = np.where(pair.sum(axis=0) >= MIN_PAIRS, r_cs, np.nan)
del X, Y, Xa, Ya

# ---------------- class table ----------------
rows = []
for r in range(k_reg):
    m = regime == r
    row = dict(regime=REGIME_NAMES[r], n_pixels=int(m.sum()), pct_no_sst=100 * float((cls4[m] == -1).mean()))
    for c_, cn in CLS.items():
        mm = m & (cls4 == c_)
        row[f"pct {cn}"] = 100 * float(mm.sum() / m.sum())
        row[f"ui_top3 median {cn}"] = float(np.nanmedian(top3_all[sel][mm])) if mm.any() else np.nan
        row[f"r_chl_sst median {cn}"] = float(np.nanmedian(r_cs[mm])) if mm.any() else np.nan
    rows.append(row)
tab = pd.DataFrame(rows)
tab["ui_cold_threshold"] = thr4
tab.to_csv(f"results/20_chlsst4km_classes_P{PCT}.csv", index=False)
with pd.option_context("display.width", 250):
    print(f"\n=== Chl × SST classes at 4 km: high Chl = B0 P{HIGH_PCT}; cold = UI_SST top3 ≥ {thr4:.2f} °C ===")
    print(tab[["regime", "n_pixels", "pct_no_sst"] + [f"pct {cn}" for cn in CLS.values()]].round(1)
          .to_string(index=False))
    print(tab[["regime"] + [f"ui_top3 median {cn}" for cn in CLS.values()]
              + [f"r_chl_sst median {cn}" for cn in CLS.values()]].round(2).T.to_string())

# ---------------- checks: version change and OISST ----------------
vrows = []
for r in range(k_reg):
    m = (regime == r) & (cls4 >= 0) & (cls_old >= 0)
    vrows.append(dict(regime=REGIME_NAMES[r], n_both=int(m.sum()),
                      agreement_pct=100 * float((cls4[m] == cls_old[m]).mean()),
                      core_full=int((m & (cls4 == 0)).sum()), core_2003_2018=int((m & (cls_old == 0)).sum()),
                      jaccard_core=float(((cls4 == 0) & (cls_old == 0) & m).sum()
                                         / max((((cls4 == 0) | (cls_old == 0)) & m).sum(), 1)),
                      threshold_full=thr4, threshold_2003_2018=thr_old))
vtab = pd.DataFrame(vrows)
vtab.to_csv(f"results/20_chlsst4km_version_check_P{PCT}.csv", index=False)

oi = pd.read_csv(f"results/17_cores_chlsst_classes_P{PCT}.csv")["ui_cold_threshold"].iloc[0]
u_oi = z["ui_sst_top3"]
has_oi = z["sst_ok"] & np.isfinite(u_oi)
cold_oi = has_oi & (u_oi >= oi)
cls_oi = np.where(~has_oi, -1, np.where(high_chl & cold_oi, 0, np.where(high_chl, 1, np.where(cold_oi, 2, 3))))
xt = []
for r in range(k_reg):
    m = regime == r
    ct = pd.crosstab(pd.Series(cls_oi[m], name="oisst"), pd.Series(cls4[m], name="modis4km"))
    for a_ in ct.index:
        for b_ in ct.columns:
            xt.append(dict(regime=REGIME_NAMES[r], oisst_class=CLS.get(a_, "no SST"),
                           modis4km_class=CLS.get(b_, "no SST"), n_pixels=int(ct.loc[a_, b_]),
                           pct_of_regime=100 * ct.loc[a_, b_] / m.sum()))
xtab = pd.DataFrame(xt)

# does the SST index separate high Chl from the rest of the regime better at 4 km than with OISST?
drows = []
for r in range(k_reg):
    m = regime == r
    for name, u_ in (("MODIS 4 km", top3_all[sel]), ("OISST 0.25°", np.where(has_oi, u_oi, np.nan))):
        ok = m & np.isfinite(u_)
        pos, neg = u_[ok & high_chl], u_[ok & ~high_chl]
        auc = (stats.mannwhitneyu(pos, neg).statistic / (pos.size * neg.size)) if pos.size and neg.size else np.nan
        drows.append(dict(regime=REGIME_NAMES[r], sst=name, n_pixels=int(ok.sum()),
                          unique_values=int(np.unique(u_[ok]).size),
                          auc_high_chl_vs_rest=float(auc),
                          spearman_vs_recurrence=float(stats.spearmanr(u_[ok], z["recurrence"][ok])[0]),
                          spearman_vs_log_p90=float(stats.spearmanr(u_[ok], z["log_p90"][ok])[0]),
                          median_high_chl=float(np.median(pos)) if pos.size else np.nan,
                          median_rest=float(np.median(neg)) if neg.size else np.nan))
dtab = pd.DataFrame(drows)
dtab.to_csv(f"results/20_chlsst4km_discrimination_P{PCT}.csv", index=False)
with pd.option_context("display.width", 250):
    print(f"\n=== SST index vs Chl inside each regime (high Chl = B0 P{HIGH_PCT}) ===")
    print(dtab.round(3).to_string(index=False))
xtab.to_csv(f"results/20_chlsst4km_vs_oisst_P{PCT}.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print("\n=== Version check: full period vs 2003–2018 only ===")
    print(vtab.round(3).to_string(index=False))
    print(f"\n=== 4 km vs OISST classes (OISST threshold {oi:.2f} °C), % of regime ===")
    for r in range(k_reg):
        m = regime == r
        print(REGIME_NAMES[r])
        print((pd.crosstab(pd.Series(cls_oi[m], name="OISST").map(lambda c: CLS.get(c, "no SST")[:18]),
                           pd.Series(cls4[m], name="4 km").map(lambda c: CLS.get(c, "no SST")[:18]))
               / m.sum() * 100).round(1).to_string())

# cross-shore profile: SST index and Chl by distance to the coast, per regime
d_sel = d_bin[sel]
prof = pd.DataFrame(dict(regime=[REGIME_NAMES[r] for r in regime], dist_km=pd.cut(d_sel, DIST_BINS),
                         ui_top3_4km=top3_all[sel], ui_top3_oisst=np.where(has_oi, u_oi, np.nan),
                         chl_p90=10 ** z["log_p90"], recurrence=z["recurrence"], high_chl=high_chl,
                         core_4km=cls4 == 0))
prof = prof.groupby(["regime", "dist_km"], observed=True).agg(
    n_pixels=("ui_top3_4km", "size"), ui_top3_4km_median=("ui_top3_4km", "median"),
    ui_top3_oisst_median=("ui_top3_oisst", "median"), chl_p90_median=("chl_p90", "median"),
    recurrence_median=("recurrence", "median"), pct_high_chl=("high_chl", lambda x: 100 * x.mean()),
    pct_core_4km=("core_4km", lambda x: 100 * x.mean())).reset_index()
prof.to_csv(f"results/20_chlsst4km_cross_shore_P{PCT}.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print("\n=== Cross-shore profile (distance to the Natural Earth 10 m coastline) ===")
    print(prof.round(2).to_string(index=False))

# ---------------- trends per regime × class ----------------
regions = {(REGIME_NAMES[r], CLS[c_]): sel[(regime == r) & (cls4 == c_)]
           for r in range(k_reg) for c_ in CLS if ((regime == r) & (cls4 == c_)).sum() >= 50}
met = regional_metrics(vals, chl.time.values, regions, YEARS, {"regime": 0, "class": 1})
met.insert(0, "family", "Chl x SST 4 km")
tr = trend_table(met, ["family", "regime", "class"], ["family"])
met.to_csv(f"results/20_chlsst4km_metrics_P{PCT}.csv", index=False)
tr.to_csv(f"results/20_chlsst4km_trends_P{PCT}.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print("\n=== Trends 2003–2024 by 4 km Chl × SST class (%/decade; ≥ 50 pixels) ===")
    print(tr[["regime", "class", "metric", "n_years", "mean", "slope_pct_per_decade", "mk_p", "mk_q"]]
          .round(3).to_string(index=False))

np.savez(f"results/20_chlsst4km_P{PCT}.npz", ys_idx=z["ys_idx"], xs_idx=z["xs_idx"], lat_sel=lat_s,
         lon_sel=lon_s, regime=regime, high_chl=high_chl, ui_top3_4km=top3_all[sel], ui_ann_4km=ann_all[sel],
         ui_top3_4km_2003_2018=top3_old[sel], r_chl_sst_4km=r_cs, cls_4km=cls4, cls_4km_2003_2018=cls_old,
         cls_oisst=cls_oi, threshold_4km=thr4, threshold_4km_2003_2018=thr_old, threshold_oisst=oi)

# ---------------- figure ----------------
import matplotlib.ticker as mticker
Path(f"figures/P{PCT}").mkdir(parents=True, exist_ok=True)
proj = ccrs.PlateCarree()


def class_map(ax, c, ext, size):
    gl = _add_map_basics(ax, ext)
    k = (lon_s >= ext[0]) & (lon_s <= ext[1]) & (lat_s >= ext[2]) & (lat_s <= ext[3])
    for c_ in (3, 2, 1, 0, -1):
        m = k & (c == c_)
        ax.scatter(lon_s[m], lat_s[m], c=CLS_COLORS[c_], s=size, lw=0, transform=proj, rasterized=True, zorder=4)
    return gl


fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, DOUBLE_COL_WIDTH * 1.0))
gs0 = fig.add_gridspec(2, 1, height_ratios=[1.45, 1], hspace=0.2, top=0.93)
gs = gs0[0].subgridspec(1, 3, wspace=0.12)
gs2 = gs0[1].subgridspec(1, 3, wspace=0.32)
u = top3_all[sel]
vmax = float(np.nanpercentile(u, 98))
for i, (title, c) in enumerate((("a  UI$_{SST}$ 4 km, top-3 months", None),
                                ("b  classes, OISST 0.25°", cls_oi), ("c  classes, MODIS 4 km", cls4))):
    ax = fig.add_subplot(gs[0, i], projection=proj)
    if c is None:
        gl = _add_map_basics(ax, EXTENT)
        sc = ax.scatter(lon_s, lat_s, c=u, s=0.3, lw=0, cmap="RdYlBu_r", vmin=0, vmax=vmax, transform=proj,
                        rasterized=True, zorder=4)
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.09, fraction=0.035, aspect=25)
        cb.ax.axvline(thr4, color="k", lw=1)
        cb.set_label(f"°C (offshore − coast); line = cold threshold {thr4:.2f} °C", fontsize=6)
        cb.ax.tick_params(labelsize=6)
    else:
        gl = class_map(ax, c, EXTENT, 0.3)
        gl.left_labels = False
    gl.xlocator = mticker.FixedLocator([-20, -15, -10, -5])
    ax.set_title(title, fontsize=7, loc="left")
zooms = [("d  4 km, Cape Ghir–Cape Blanc", [-18.5, -9.5, 20.5, 31]),
         ("e  4 km, Senegal–Guinea", [-18.5, -13.5, 10, 17])]
for i, (title, ext) in enumerate(zooms):
    ax = fig.add_subplot(gs2[0, i], projection=proj)
    gl = class_map(ax, cls4, ext, 1.0)
    gl.xlocator = mticker.FixedLocator(np.arange(-18, -8, 3 if i == 0 else 2))
    ax.set_title(title, fontsize=7, loc="left")
ax = fig.add_subplot(gs2[0, 2])
w = 0.38
xs = np.arange(k_reg)
for j_, c in enumerate((cls_oi, cls4)):
    bottom = np.zeros(k_reg)
    for c_ in (0, 1, 2, 3, -1):
        v = np.array([100 * ((regime == r) & (c == c_)).sum() / (regime == r).sum() for r in range(k_reg)])
        ax.bar(xs + (j_ - 0.5) * w, v, w * 0.95, bottom=bottom, color=CLS_COLORS[c_], edgecolor="w", lw=0.3)
        bottom += v
ax.set_xticks(xs, [f"C{r}" for r in range(k_reg)], fontsize=6)
ax.set_xlabel("left bar OISST 0.25°, right bar MODIS 4 km", fontsize=5.5)
ax.set_ylabel("% of regime pixels", fontsize=6)
ax.tick_params(labelsize=6)
ax.set_title("f  class shares", fontsize=7, loc="left")
handles = [plt.Rectangle((0, 0), 1, 1, color=CLS_COLORS[c_]) for c_ in (0, 1, 2, 3, -1)]
ax.legend(handles, [CLS[c_] for c_ in (0, 1, 2, 3)] + ["no SST index"], fontsize=5.5, loc="upper center",
          bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=1)
fig.suptitle(f"Chlorophyll × SST classes of the P{PCT} pixels: high Chl = B0 P{HIGH_PCT}; cold = UI$_{{SST}}$ "
             f"3 strongest months ≥ P95 of bins {OFFSHORE_KM[0]}–{OFFSHORE_KM[1]} km offshore\n"
             f"(4 km {thr4:.2f} °C, OISST {oi:.2f} °C)", fontsize=7, y=0.995)
save_nature(fig, f"figures/P{PCT}/20_chlsst4km_P{PCT}.png")
print(f"Done ({time.time() - t0:.0f}s)")
