"""
# 17 — Upwelling cores inside the seasonal regimes (prototype, P95)

The seasonal-cycle clusters (notebooks 08–12) separate *regimes* (when the
bloom happens), not the *core* of the upwelling from its periphery: at one
latitude core and periphery share the same timing. Here the core is defined
from intensity and persistence, inside each regime.

Domain and regimes: the P95 pixels and the three GMM shape+amp regimes of
notebook 11 (results/11_gmm_labels_P{pct}.npz).

Per-pixel features (MODIS-Aqua 8-day, 2003–2024; threshold = B0 P{pct}, the
same fixed climatological threshold that defines the domain):
  persistence    fraction of the valid 8-day images with Chl >= threshold
  recurrence     fraction of the valid 8-day images in which the pixel belongs
                 to a high-Chl patch (Chl >= threshold, 8-neighbour graph in
                 lat / lon·cos lat) that touches the coast. Coastal pixel =
                 valid pixel with a neighbouring bin that is land or excluded
                 water (outside the valid-pixel mask).
  season_months  mean number of months per year with monthly Chl >= threshold
                 (years with >= 10 valid months)
  log_median, log_p90   log10 of the median and 90th percentile of the 8-day Chl

Two core definitions (parameters fixed before running):
  A. two-level clustering: inside each regime, z-scored features → Gaussian
     mixture with k = 2 (full covariance, 5 inits, seed 0); core = the
     component with the higher mean recurrence. BIC for k = 1–4 is reported.
  B. hotspots: Getis–Ord Gi* of recurrence inside each regime (binary weights,
     neighbours within GI_RADIUS = 0.15° incl. the pixel itself); two-sided
     normal p, BH-FDR within the regime; hotspot = z > 0 and q < 0.05.
Agreement between A and B: Jaccard index per regime.

SST check of the cores (NOAA OISST v2.1, monthly 0.25°, SST_FILE = the global
file, cut to SST_BOX so that the offshore band exists for every cell). An OISST
cell is usable if it has >= 90 % valid months in 2003–2024 and its whole
offshore band lies inside the box; each Chl pixel takes its nearest usable cell
(great-circle distance, at most MAX_CELL_KM, so coastal pixels whose own cell is
land fall back on the next sea cell):
  ui_sst         SST upwelling index = SST of the offshore band (same row,
                 OFFSHORE_DEG ± 0.5° further west) − SST of the cell, mean of
                 2003–2024; positive = colder coast = upwelling (as in the
                 set-aside notebook 18)
  ui_sst_top3    the same, mean of the 3 strongest months of the monthly
                 climatology
  r_chl_sst      Pearson r between monthly anomalies (monthly climatology
                 removed) of log10 Chl at the pixel and SST at its cell;
                 negative = cold water with high Chl (>= 60 paired months)
Core vs rest are compared by medians over pixels and Spearman(ui_sst,
recurrence) per regime. No p-values: about 22 Chl pixels share one OISST cell,
so pixels are not independent.

Chl × SST classes (absolute rules, fixed before running): high Chl = pixel
inside the next fixed B0 percentile domain (P95 → P97.5, from notebook 11);
cold = ui_sst_top3 >= the 95th percentile of the same index over usable OISST
cells 300–600 km (great-circle) from the coast, in the latitude range of the
pixels (no coastal upwelling there = noise level of the index).
Classes: upwelling core (high Chl and cold), high Chl not cold, cold lower Chl,
neither; trends per regime × class (>= 50 pixels), BH-FDR over all of them.

Trends of core vs the rest of each regime (both definitions): regional mean
series → complete years → annual mean / peak / background / amplitude →
Theil–Sen + MK, BH-FDR per definition (regimes × core/rest × 3 metrics), as in
notebooks 13/15/16.

Env CORE_PCT (default 95), GI_RADIUS (default 0.15),
SST_FILE (default /data/mgg/Satelite/SST/sst.mon.mean_1981-2025.nc), OFFSHORE_DEG (default 5),
MAX_CELL_KM (default 30).

Outputs
  results/17_cores_P{pct}.npz           per-pixel features, regime, core flags, Gi* z/q, SST features
  results/17_cores_summary_P{pct}.csv   per regime: sizes, areas, feature means, Jaccard, BIC
  results/17_cores_{metrics,trends}_P{pct}.csv
  results/17_cores_sst_P{pct}.csv       per regime × definition × core/rest: SST features, OISST cells
  results/17_cores_chlsst_{classes,metrics,trends}_P{pct}.csv   Chl × SST classes and their trends
  figures/P{pct}/17_cores_maps_P{pct}.png, 17_cores_features_P{pct}.png,
  figures/P{pct}/17_cores_trends_{A,B}_P{pct}.png, 17_cores_sst_P{pct}.png, 17_cores_chlsst_P{pct}.png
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
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from scipy import stats
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import cartopy.io.shapereader as shpreader
from sklearn.mixture import GaussianMixture

from src.utils.config import DATA_DIR, MODISA_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.preprocessing.masks import compute_pixel_area_2d
from src.preprocessing.thresholds import fixed_climatological_thresholds
from src.models.clustering import pixel_neighbour_graph
from src.statistics.regional import regional_metrics, trend_table
from src.statistics.significance import fdr_bh
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)

_p = os.environ.get("CORE_PCT", "95")
PCT = float(_p) if "." in _p else int(_p)
GI_RADIUS = float(os.environ.get("GI_RADIUS", "0.15"))
SST_FILE = Path(os.environ.get("SST_FILE", "/data/mgg/Satelite/SST/sst.mon.mean_1981-2025.nc"))
OFFSHORE_DEG = float(os.environ.get("OFFSHORE_DEG", "5"))
MAX_CELL_KM = float(os.environ.get("MAX_CELL_KM", "30"))   # Chl pixel → nearest usable OISST cell
SST_BOX = (-40.0, 0.0, 0.0, 55.0)               # lon0, lon1, lat0, lat1 read from SST_FILE
R_EARTH = 6371.0
OFFSHORE_KM = (300, 600)                       # reference OISST cells for the noise level of UI_SST
YEARS = (2003, 2024)
REGIME_NAMES = {0: "C0 south spring", 1: "C1 south winter", 2: "C2 north permanent"}
REGIME_COLORS = {0: "#d62728", 1: "#1f77b4", 2: "#2ca02c"}
FEATURES = ["persistence", "recurrence", "season_months", "log_median", "log_p90"]
EXTENT = [-21, -5, 10, 44]
t0 = time.time()


def unit_xyz(lat, lon):
    """Points on the unit sphere: Euclidean (chord) distance is monotonic in great-circle distance."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def chord_km(c):
    return 2 * R_EARTH * np.arcsin(np.clip(np.asarray(c) / 2, 0, 1))


# ---------------- data ----------------
ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl = ds["chl"].transpose("time", ...)
times = pd.DatetimeIndex(chl.time.values)
nrow, ncol = chl.shape[1:]
vals = chl.values.reshape(chl.shape[0], -1)                    # (time, row*col)
valid = ds["valid_mask"].values.ravel()
lat2 = np.broadcast_to(ds["lat"].values[:, None], (nrow, ncol)).ravel()
lon2 = ds["lon"].values.ravel()
area = compute_pixel_area_2d(ds["lat"].values, ds["lon"].values).ravel()
thr = fixed_climatological_thresholds(chl, [PCT])[PCT]
in_years = (times.year >= YEARS[0]) & (times.year <= YEARS[1])
print(f"B0 P{PCT} threshold = {thr:.3f} mg m-3; {valid.sum()} valid pixels; "
      f"{in_years.sum()} 8-day images {YEARS[0]}–{YEARS[1]} ({time.time() - t0:.0f}s)")

z = np.load(f"results/11_gmm_labels_P{PCT}.npz")
sel = z["ys_idx"] * ncol + z["xs_idx"]
regime = z["labels_shape_amp"]
lat_s, lon_s = z["lat_sel"], z["lon_sel"]
k_reg = int(regime.max() + 1)
if k_reg != 3:
    REGIME_NAMES = {c: f"C{c}" for c in range(k_reg)}

# ---------------- coast and neighbour graph ----------------
bins = np.flatnonzero(np.isfinite(lon2))                      # real bins (no padding)
g_all, _ = pixel_neighbour_graph(lat2[bins], lon2[bins])
g_all = g_all.tocsr()
valid_b = valid[bins]
n_bad_nb = np.asarray(g_all @ (~valid_b).astype(float)).ravel()
coastal_b = valid_b & (n_bad_nb > 0)
vidx = bins[valid_b]                                          # flat index of every valid pixel
g_v = g_all[valid_b][:, valid_b].tocsr()
coastal_v = coastal_b[valid_b]
pos_in_v = np.full(vals.shape[1], -1)
pos_in_v[vidx] = np.arange(vidx.size)
print(f"Neighbour graph on {bins.size} bins; {coastal_v.sum()} coastal valid pixels ({time.time() - t0:.0f}s)")

# ---------------- persistence and recurrence (all valid pixels) ----------------
n_obs = np.zeros(vidx.size)
n_high = np.zeros(vidx.size)
n_rec = np.zeros(vidx.size)
for t in np.flatnonzero(in_years):
    v = vals[t, vidx]
    fin = np.isfinite(v)
    n_obs += fin
    high = np.flatnonzero(fin & (v >= thr))
    n_high[high] += 1
    if high.size == 0:
        continue
    _, lab = connected_components(g_v[high][:, high], directed=False)
    coast_comp = np.unique(lab[coastal_v[high]])
    n_rec[high[np.isin(lab, coast_comp)]] += 1
persistence_v = n_high / np.maximum(n_obs, 1)
recurrence_v = n_rec / np.maximum(n_obs, 1)
print(f"Persistence / recurrence done ({time.time() - t0:.0f}s)")

# ---------------- per-pixel features on the P{pct} domain ----------------
pv = pos_in_v[sel]
assert (pv >= 0).all(), "P-domain pixel outside the valid mask"
X8 = vals[in_years][:, sel]
feat = pd.DataFrame({
    "persistence": persistence_v[pv], "recurrence": recurrence_v[pv],
    "log_median": np.log10(np.nanmedian(X8, axis=0)),
    "log_p90": np.log10(np.nanpercentile(X8, 90, axis=0)),
})
mon = pd.DataFrame(X8, index=times[in_years]).resample("MS").mean()
season = []
for _, g in mon.groupby(mon.index.year):
    nv = g.notna().sum(axis=0).values
    nh = (g.values >= thr).sum(axis=0)
    season.append(np.where(nv >= 10, nh / np.maximum(nv, 1) * 12, np.nan))
feat["season_months"] = np.nanmean(np.vstack(season), axis=0)
feat["coastal"] = coastal_v[pv]

# ---------------- A: two-level clustering ----------------
core_a = np.zeros(sel.size, bool)
post_a = np.full(sel.size, np.nan)
bic_rows = []
for r in range(k_reg):
    m = regime == r
    F = feat.loc[m, FEATURES].values
    ok = np.isfinite(F).all(axis=1)
    Fz = (F[ok] - F[ok].mean(0)) / F[ok].std(0)
    for kk in range(1, 5):
        bic_rows.append(dict(regime=REGIME_NAMES[r], k=kk,
                             bic=GaussianMixture(kk, covariance_type="full", n_init=5, random_state=0).fit(Fz).bic(Fz)))
    gm = GaussianMixture(2, covariance_type="full", n_init=5, random_state=0).fit(Fz)
    lab = gm.predict(Fz)
    core_comp = int(np.argmax([F[ok][lab == c, FEATURES.index("recurrence")].mean() for c in range(2)]))
    idx = np.flatnonzero(m)[ok]
    core_a[idx] = lab == core_comp
    post_a[idx] = gm.predict_proba(Fz)[:, core_comp]
bic = pd.DataFrame(bic_rows)

# ---------------- B: Getis–Ord Gi* hotspots of recurrence ----------------
gi_z = np.full(sel.size, np.nan)
gi_q = np.full(sel.size, np.nan)
for r in range(k_reg):
    m = np.flatnonzero(regime == r)
    x = feat["recurrence"].values[m]
    W, _ = pixel_neighbour_graph(lat_s[m], lon_s[m], radius_deg=GI_RADIUS)
    W = W.tocsr()
    W.setdiag(1)
    n = x.size
    xbar, s = x.mean(), np.sqrt((x ** 2).mean() - x.mean() ** 2)
    wsum = np.asarray(W.sum(axis=1)).ravel()
    num = W @ x - xbar * wsum
    den = s * np.sqrt((n * wsum - wsum ** 2) / (n - 1))       # binary weights: sum w² = sum w
    zz = num / den
    gi_z[m] = zz
    gi_q[m] = fdr_bh(2 * stats.norm.sf(np.abs(zz)))
core_b = (gi_z > 0) & (gi_q < 0.05)

# ---------------- SST check: OISST upwelling index and Chl–SST coupling ----------------
sst = xr.open_dataset(SST_FILE)["sst"]
sst = sst.assign_coords(lon=((sst.lon + 180) % 360) - 180).sortby("lon").sortby("lat")
sst = sst.sel(lon=slice(SST_BOX[0], SST_BOX[1]), lat=slice(SST_BOX[2], SST_BOX[3]))
sst = sst.assign_coords(time=pd.DatetimeIndex(sst.time.values).to_period("M").to_timestamp())
sst = sst.sel(time=slice(f"{YEARS[0]}-01-01", f"{YEARS[1]}-12-31"))
slat, slon, sv = sst.lat.values, sst.lon.values, sst.values           # (time, lat, lon)
assert sst.time.size == 12 * (YEARS[1] - YEARS[0] + 1), "OISST does not cover all months of the period"
off = np.full(sv.shape, np.nan, np.float32)                           # offshore-band SST per cell
# the band must lie entirely inside the file (a truncated band would bias the index)
band_ok = slon - OFFSHORE_DEG - 0.5 >= slon.min() - 1e-6
for j in np.flatnonzero(band_ok):
    band = (slon >= slon[j] - OFFSHORE_DEG - 0.5) & (slon <= slon[j] - OFFSHORE_DEG + 0.5)
    off[:, :, j] = np.nanmean(sv[:, :, band], axis=2)
ui_cell = off - sv                                                    # (time, lat, lon)
ui_clim = np.stack([np.nanmean(ui_cell[sst.time.dt.month.values == mo], axis=0) for mo in range(1, 13)])
cell_ok = (np.isfinite(sv).mean(axis=0) >= 0.9) & band_ok[None, :] & np.isfinite(np.nanmean(ui_cell, axis=0))
LA, LO = np.meshgrid(slat, slon, indexing="ij")
ok_flat = np.flatnonzero(cell_ok.ravel())
c_, k_ = cKDTree(unit_xyz(LA.ravel()[ok_flat], LO.ravel()[ok_flat])).query(unit_xyz(lat_s, lon_s))
cell_km = chord_km(c_)
iy, ix = np.unravel_index(ok_flat[k_], LA.shape)
cell_id = iy * slon.size + ix
sst_ok = cell_km <= MAX_CELL_KM
own_iy = np.abs(slat[None, :] - lat_s[:, None]).argmin(1)
own_ix = np.abs(slon[None, :] - lon_s[:, None]).argmin(1)
moved = sst_ok & ~cell_ok[own_iy, own_ix]
print(f"OISST cells: {cell_ok.sum()} usable in {SST_FILE.name} {SST_BOX}; Chl pixels with a usable cell "
      f"<= {MAX_CELL_KM:.0f} km: {sst_ok.sum()} / {sst_ok.size} ({moved.sum()} take a neighbouring cell "
      f"because their own is land or incomplete)")
ui_sst = np.where(sst_ok, np.nanmean(ui_cell, axis=0)[iy, ix], np.nan)
ui_top3 = np.where(sst_ok, np.sort(ui_clim, axis=0)[-3:].mean(axis=0)[iy, ix], np.nan)
# monthly anomalies: log10 Chl at the pixel vs SST at its cell
lc = np.log10(mon.reindex(pd.DatetimeIndex(sst.time.values)).values)  # (month, pixel)
s_pix = sv[:, iy, ix]
mo_idx = sst.time.dt.month.values
for arr in (lc, s_pix):
    for mo in range(1, 13):
        arr[mo_idx == mo] -= np.nanmean(arr[mo_idx == mo], axis=0)
pair = np.isfinite(lc) & np.isfinite(s_pix)
n_pair = pair.sum(axis=0)
a_ = np.where(pair, lc, np.nan); b_ = np.where(pair, s_pix, np.nan)
a_ -= np.nanmean(a_, axis=0); b_ -= np.nanmean(b_, axis=0)
r_chl_sst = np.nansum(a_ * b_, axis=0) / np.sqrt(np.nansum(a_ ** 2, axis=0) * np.nansum(b_ ** 2, axis=0))
r_chl_sst = np.where(sst_ok & (n_pair >= 60), r_chl_sst, np.nan)
feat["ui_sst"], feat["ui_sst_top3"], feat["r_chl_sst"] = ui_sst, ui_top3, r_chl_sst

sst_rows = []
for r in range(k_reg):
    m = regime == r
    rho = pd.Series(ui_sst[m]).corr(pd.Series(feat["recurrence"].values[m]), method="spearman")
    for dname, core in (("A two-level", core_a), ("B Gi* hotspot", core_b)):
        cells = {s: set(cell_id[m & sel_ & sst_ok]) for s, sel_ in (("core", core), ("rest", ~core))}
        for sname, sel_ in (("core", core), ("rest", ~core)):
            mm = m & sel_
            sst_rows.append(dict(regime=REGIME_NAMES[r], definition=dname, set=sname, n_pixels=int(mm.sum()),
                                 pct_on_valid_oisst=100 * float(sst_ok[mm].mean()),
                                 oisst_cells=len(cells[sname]), cells_shared_core_rest=len(cells["core"] & cells["rest"]),
                                 ui_sst_median=float(np.nanmedian(ui_sst[mm])),
                                 ui_sst_top3_median=float(np.nanmedian(ui_top3[mm])),
                                 r_chl_sst_median=float(np.nanmedian(r_chl_sst[mm])),
                                 spearman_ui_recurrence_regime=float(rho)))
sst_tab = pd.DataFrame(sst_rows)
sst_tab.to_csv(f"results/17_cores_sst_P{PCT}.csv", index=False)
_, per_cell = np.unique(cell_id, return_counts=True)
with pd.option_context("display.width", 250):
    print(f"\n=== OISST check ({SST_FILE.name}, offshore {OFFSHORE_DEG:.0f}° W; median {np.median(per_cell):.0f} "
          f"Chl pixels per OISST cell) ===")
    print(sst_tab.drop(columns="n_pixels").round(2).to_string(index=False))
print(f"SST check done ({time.time() - t0:.0f}s)")

# ---------------- summary ----------------
pix_area = area[sel]
rows = []
for r in range(k_reg):
    m = regime == r
    a, b = core_a & m, core_b & m
    row = dict(regime=REGIME_NAMES[r], n_pixels=int(m.sum()), area_km2=float(pix_area[m].sum()),
               coastal_pct=100 * float(feat["coastal"][m].mean()),
               core_A_pixels=int(a.sum()), core_A_pct=100 * float(a.sum() / m.sum()),
               core_B_pixels=int(b.sum()), core_B_pct=100 * float(b.sum() / m.sum()),
               jaccard_A_B=float((a & b).sum() / max((a | b).sum(), 1)),
               bic_best_k=int(bic[bic["regime"] == REGIME_NAMES[r]].sort_values("bic")["k"].iloc[0]))
    for f in FEATURES:
        row[f"{f}_core_A"] = float(feat.loc[a, f].mean())
        row[f"{f}_rest_A"] = float(feat.loc[m & ~core_a, f].mean())
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(f"results/17_cores_summary_P{PCT}.csv", index=False)
np.savez(f"results/17_cores_P{PCT}.npz", ys_idx=z["ys_idx"], xs_idx=z["xs_idx"], lat_sel=lat_s, lon_sel=lon_s,
         regime=regime, core_A=core_a, post_A=post_a, core_B=core_b, gi_z=gi_z, gi_q=gi_q, threshold=thr,
         sst_cell_km=cell_km, sst_ok=sst_ok,
         **{f: feat[f].values for f in FEATURES + ["coastal", "ui_sst", "ui_sst_top3", "r_chl_sst"]})
with pd.option_context("display.width", 250):
    print("\n=== Cores per regime ===")
    print(summary.round(3).T.to_string())
    print("\n=== BIC (k = 1–4, z-scored features, per regime) ===")
    print(bic.pivot(index="regime", columns="k", values="bic").round(0).to_string())

# ---------------- trends: core vs rest ----------------
regions = {}
for r in range(k_reg):
    m = regime == r
    for dname, core in (("A two-level", core_a), ("B Gi* hotspot", core_b)):
        regions[(dname, REGIME_NAMES[r], "core")] = sel[m & core]
        regions[(dname, REGIME_NAMES[r], "rest")] = sel[m & ~core]
met = regional_metrics(vals, chl.time.values, regions, YEARS, {"definition": 0, "regime": 1, "set": 2})
tr = trend_table(met, ["definition", "regime", "set"], ["definition"])
met.to_csv(f"results/17_cores_metrics_P{PCT}.csv", index=False)
tr.to_csv(f"results/17_cores_trends_P{PCT}.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print("\n=== Trends 2003–2024 (%/decade) ===")
    print(tr[["definition", "regime", "set", "metric", "n_years", "mean", "slope_pct_per_decade", "mk_p", "mk_q"]]
          .round(3).to_string(index=False))

# ---------------- Chl × SST classes (absolute rules, fixed before running) ----------------
HIGH_PCT = {85: 90, 90: 95, 95: 97.5, 97.5: 99}.get(PCT)
chlsst = None
if HIGH_PCT is not None:
    zh = np.load(f"results/11_gmm_labels_P{HIGH_PCT}.npz")
    high_chl = np.isin(sel, zh["ys_idx"] * ncol + zh["xs_idx"])
    # noise level of the SST index: OISST cells 300–600 km offshore (no coastal upwelling)
    pts = []
    for geom in shpreader.Reader(shpreader.natural_earth("10m", "physical", "coastline")).geometries():
        for line in getattr(geom, "geoms", [geom]):
            xy = np.asarray(line.coords)
            k_ = (xy[:, 0] > SST_BOX[0] - 10) & (xy[:, 0] < SST_BOX[1] + 10) \
                & (xy[:, 1] > SST_BOX[2] - 10) & (xy[:, 1] < SST_BOX[3] + 10)
            if k_.any():
                pts.append(xy[k_])
    pts = np.vstack(pts)
    d_cell = chord_km(cKDTree(unit_xyz(pts[:, 1], pts[:, 0])).query(unit_xyz(LA.ravel(), LO.ravel()))[0]
                      ).reshape(LA.shape)                              # great-circle km to the coastline
    top3_cells = np.sort(ui_clim, axis=0)[-3:].mean(axis=0)
    ok_cells = cell_ok & np.isfinite(top3_cells)
    ref = ok_cells & (d_cell >= OFFSHORE_KM[0]) & (d_cell <= OFFSHORE_KM[1]) \
        & (LA >= lat_s.min()) & (LA <= lat_s.max())
    ui_cold = float(np.percentile(top3_cells[ref], 95))
    cold = sst_ok & (ui_top3 >= ui_cold)
    cls = np.where(~sst_ok, -1, np.where(high_chl & cold, 0, np.where(high_chl, 1, np.where(cold, 2, 3))))
    CLS = {0: "upwelling core (high Chl, cold)", 1: "high Chl, not cold", 2: "cold, lower Chl", 3: "neither"}
    print(f"\n=== Chl × SST classes: high Chl = B0 P{HIGH_PCT}; cold = UI_SST top3 ≥ {ui_cold:.2f} °C "
          f"(P95 of {ref.sum()} OISST cells {OFFSHORE_KM[0]}–{OFFSHORE_KM[1]} km offshore) ===")
    crow = []
    for r in range(k_reg):
        m = regime == r
        row = dict(regime=REGIME_NAMES[r], n_pixels=int(m.sum()), pct_no_sst=100 * float((cls[m] == -1).mean()))
        for c_, cn in CLS.items():
            row[f"pct {cn}"] = 100 * float((cls[m] == c_).mean())
        crow.append(row)
    chlsst = pd.DataFrame(crow)
    chlsst["ui_cold_threshold"] = ui_cold
    chlsst.to_csv(f"results/17_cores_chlsst_classes_P{PCT}.csv", index=False)
    with pd.option_context("display.width", 250):
        print(chlsst.round(1).to_string(index=False))
    regions_c = {(REGIME_NAMES[r], CLS[c_]): sel[(regime == r) & (cls == c_)]
                 for r in range(k_reg) for c_ in CLS if ((regime == r) & (cls == c_)).sum() >= 50}
    met_c = regional_metrics(vals, chl.time.values, regions_c, YEARS, {"regime": 0, "class": 1})
    met_c.insert(0, "family", "Chl x SST")
    tr_c = trend_table(met_c, ["family", "regime", "class"], ["family"])
    met_c.to_csv(f"results/17_cores_chlsst_metrics_P{PCT}.csv", index=False)
    tr_c.to_csv(f"results/17_cores_chlsst_trends_P{PCT}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print("\n=== Trends 2003–2024 by Chl × SST class (%/decade; classes with ≥ 50 pixels) ===")
        print(tr_c[["regime", "class", "metric", "n_years", "mean", "slope_pct_per_decade", "mk_p", "mk_q"]]
              .round(3).to_string(index=False))

# ---------------- figure 1: maps (top: whole domain, bottom: 10–27°N) ----------------
Path(f"figures/P{PCT}").mkdir(parents=True, exist_ok=True)
ZOOM = [-19.5, -14.5, 10, 27]
fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, 7.6))
panels = [("persistence", "Persistence\n(fraction of images ≥ threshold)"),
          ("recurrence", "Recurrence\n(in a coast-connected high patch)"),
          (core_a, "A: two-level GMM core"), (core_b, f"B: Gi* hotspot (q < 0.05, {GI_RADIUS}°)")]
for row, ext in enumerate((EXTENT, ZOOM)):
    for i, (what, title) in enumerate(panels):
        ax = fig.add_subplot(2, 4, 4 * row + i + 1, projection=ccrs.PlateCarree())
        _add_map_basics(ax, extent=ext)
        ms = 0.4 if row == 0 else 1.2
        if isinstance(what, str):
            sc = ax.scatter(lon_s, lat_s, c=feat[what], s=ms, cmap="viridis", vmin=0, vmax=1,
                            transform=ccrs.PlateCarree(), rasterized=True)
            if row == 1:
                plt.colorbar(sc, ax=ax, orientation="horizontal", pad=0.06, shrink=0.8).ax.tick_params(labelsize=5)
        else:
            ax.scatter(lon_s[~what], lat_s[~what], s=ms, color="0.82", transform=ccrs.PlateCarree(),
                       rasterized=True, label="rest of regime")
            for r in range(k_reg):
                m = (regime == r) & what
                ax.scatter(lon_s[m], lat_s[m], s=ms, color=REGIME_COLORS.get(r, "k"),
                           transform=ccrs.PlateCarree(), rasterized=True, label=f"{REGIME_NAMES[r]} core")
            if row == 0 and i == 2:
                ax.legend(frameon=False, fontsize=4.5, markerscale=6, loc="lower left")
        if row == 0:
            ax.set_title(title, fontsize=6)
fig.suptitle(f"Upwelling cores inside the P{PCT} regimes (MODIS-Aqua 2003–2024, threshold {thr:.2f} mg m⁻³); "
             f"bottom row: zoom 10–27°N", fontsize=7, y=0.99)
plt.tight_layout()
save_nature(fig, f"figures/P{PCT}/17_cores_maps_P{PCT}.png")
plt.close(fig)

# ---------------- figure 2: features, core vs rest ----------------
fig, axes = plt.subplots(1, k_reg, figsize=(DOUBLE_COL_WIDTH, 2.4), sharex=True, sharey=True)
for r, ax in zip(range(k_reg), np.atleast_1d(axes)):
    m = regime == r
    ax.scatter(feat.loc[m & ~core_a, "recurrence"], feat.loc[m & ~core_a, "log_median"], s=0.5, color="0.7",
               rasterized=True, label="rest (A)")
    ax.scatter(feat.loc[m & core_a, "recurrence"], feat.loc[m & core_a, "log_median"], s=0.5,
               color=REGIME_COLORS.get(r, "k"), rasterized=True, label="core (A)")
    bb = m & core_b
    ax.scatter(feat.loc[bb, "recurrence"], feat.loc[bb, "log_median"], s=3, facecolor="none", edgecolor="k",
               lw=0.2, rasterized=True, label="Gi* hotspot (B)")
    ax.set_title(REGIME_NAMES[r], fontsize=6, color=REGIME_COLORS.get(r, "k"))
    ax.set_xlabel("recurrence", fontsize=6)
    ax.tick_params(labelsize=5)
np.atleast_1d(axes)[0].set_ylabel("log10 median Chl", fontsize=6)
np.atleast_1d(axes)[0].legend(frameon=False, fontsize=4.5, markerscale=4)
plt.tight_layout()
save_nature(fig, f"figures/P{PCT}/17_cores_features_P{PCT}.png")
plt.close(fig)

# ---------------- figure 3: annual series core vs rest (each definition) ----------------
show = [("annual_mean", "Annual mean"), ("peak_mean", "Peak"), ("background_mean", "Background")]
for dname, dtag in (("A two-level", "A"), ("B Gi* hotspot", "B")):
    fig, axes = plt.subplots(k_reg, 3, figsize=(DOUBLE_COL_WIDTH, 1.6 * k_reg + 0.4), sharex=True)
    for r in range(k_reg):
        for j, (mname, mt) in enumerate(show):
            ax = axes[r, j]
            txt = []
            for sname, st in (("core", dict(ls="-", marker="o")), ("rest", dict(ls="--", marker="s"))):
                g = met[(met["definition"] == dname) & (met["regime"] == REGIME_NAMES[r]) & (met["set"] == sname)]
                t = tr[(tr["definition"] == dname) & (tr["regime"] == REGIME_NAMES[r]) & (tr["set"] == sname)
                       & (tr["metric"] == mname)].iloc[0]
                col = REGIME_COLORS.get(r, "k") if sname == "core" else "0.5"
                ax.plot(g["year"] + 0.5, g[mname], color=col, lw=0.6, ms=1.8, mfc="white", mew=0.4, **st)
                ax.plot(g["year"] + 0.5, t["intercept"] + t["slope_per_decade"] / 10 * g["year"], color=col,
                        lw=0.9, ls=st["ls"])
                sig = "**" if t["mk_q"] < 0.05 else ("*" if t["mk_p"] < 0.05 else ("·" if t["mk_p"] < 0.1 else ""))
                txt.append(f"{sname} {t['slope_pct_per_decade']:+.1f}{sig} (p {t['mk_p']:.2f})")
            ax.set_yscale("log")
            ax.text(0.01, 1.02, " · ".join(txt) + " %/dec", transform=ax.transAxes, fontsize=4.4, va="bottom")
            ax.tick_params(labelsize=5)
            if r == 0:
                ax.set_title(mt, fontsize=6.5, pad=10)
            if j == 0:
                ax.set_ylabel(f"{REGIME_NAMES[r]}\nChl-a (mg m⁻³)", fontsize=5.5, color=REGIME_COLORS.get(r, "k"))
    fig.suptitle(f"Core (solid) vs rest (dashed) of each P{PCT} regime, definition {dname}, MODIS-Aqua 2003–2024 "
                 f"(· p<0.1, * p<0.05, ** FDR q<0.05)", fontsize=7, y=1.0)
    plt.tight_layout()
    save_nature(fig, f"figures/P{PCT}/17_cores_trends_{dtag}_P{PCT}.png")
    plt.close(fig)

# ---------------- figure 4: SST check (OISST) ----------------
fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, 3.4))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.25, 1.25], wspace=0.35)
top3_cell = np.where(cell_ok, np.sort(ui_clim, axis=0)[-3:].mean(axis=0), np.nan)
vmax = float(np.nanpercentile(np.abs(top3_cell[(slat >= 10) & (slat <= 44)][:, (slon >= -21)]), 98))
for i, ext in enumerate((EXTENT, ZOOM)):
    ax = fig.add_subplot(gs[0, i], projection=ccrs.PlateCarree())
    _add_map_basics(ax, extent=ext)
    pm = ax.pcolormesh(slon, slat, top3_cell, cmap="RdBu", vmin=-vmax, vmax=vmax, shading="nearest",
                       transform=ccrs.PlateCarree(), rasterized=True)
    ax.scatter(lon_s[core_b], lat_s[core_b], s=0.3 if i == 0 else 0.8, color="k", lw=0,
               transform=ccrs.PlateCarree(), rasterized=True)
    ax.set_title("UI$_{SST}$, 3 strongest months\n(black: Gi* core B)" if i == 0 else "zoom 10–27°N", fontsize=6)
plt.colorbar(pm, ax=ax, orientation="horizontal", pad=0.06, shrink=0.9,
             label="offshore − cell (°C)").ax.tick_params(labelsize=5)
for i, (fname, flabel) in enumerate((("ui_sst_top3", "UI$_{SST}$ 3 strongest months (°C)"),
                                     ("r_chl_sst", "r(log Chl, SST) monthly anomalies"))):
    ax = fig.add_subplot(gs[0, 2 + i])
    data, pos, cols = [], [], []
    for r in range(k_reg):
        m = regime == r
        for j, (core, sname) in enumerate(((core_a, "A core"), (core_a, "A rest"), (core_b, "B core"), (core_b, "B rest"))):
            sel_ = m & (core if sname.endswith("core") else ~core)
            v = feat.loc[sel_, fname].values
            data.append(v[np.isfinite(v)])
            pos.append(r * 5 + j)
            cols.append(REGIME_COLORS.get(r, "k") if sname.endswith("core") else "0.75")
    bp = ax.boxplot(data, positions=pos, widths=0.7, showfliers=False, patch_artist=True,
                    medianprops=dict(color="k", lw=0.6), whiskerprops=dict(lw=0.4), capprops=dict(lw=0.4),
                    boxprops=dict(lw=0.4))
    for patch, c, p in zip(bp["boxes"], cols, pos):
        patch.set_facecolor(c)
        patch.set_hatch("" if p % 5 < 2 else "////")
    ax.axhline(0, color="0.4", lw=0.4, ls=":")
    ax.set_xticks([r * 5 + 1.5 for r in range(k_reg)])
    ax.set_xticklabels([REGIME_NAMES[r].split()[0] for r in range(k_reg)], fontsize=5.5)
    ax.set_ylabel(flabel, fontsize=5.5)
    ax.tick_params(labelsize=5)
    ax.set_title("core vs rest: A plain, B hatched", fontsize=5.5)
fig.suptitle(f"SST check of the P{PCT} cores: NOAA OISST v2.1 monthly 0.25°, {YEARS[0]}–{YEARS[1]}; "
             f"UI$_{{SST}}$ = SST {OFFSHORE_DEG:.0f}° offshore − SST at the cell (positive = colder coast)",
             fontsize=6.5, y=1.0)
save_nature(fig, f"figures/P{PCT}/17_cores_sst_P{PCT}.png")
plt.close(fig)

# ---------------- figure 5: Chl × SST classes ----------------
if chlsst is not None:
    CCOL = {0: "#08519c", 1: "#d95f0e", 2: "#9ecae1", 3: "0.82", -1: "0.55"}
    fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.3)
    for i, ext in enumerate((EXTENT, ZOOM)):
        ax = fig.add_subplot(gs[0, i], projection=ccrs.PlateCarree())
        _add_map_basics(ax, extent=ext)
        for c_ in (3, 2, 1, 0, -1):
            m = cls == c_
            ax.scatter(lon_s[m], lat_s[m], s=0.4 if i == 0 else 1.2, color=CCOL[c_], lw=0,
                       transform=ccrs.PlateCarree(), rasterized=True,
                       label=CLS.get(c_, "no valid OISST cell"))
        if i == 0:
            ax.legend(frameon=False, fontsize=4.5, markerscale=6, loc="lower left")
        ax.set_title("whole domain" if i == 0 else "zoom 10–27°N", fontsize=6)
    ax = fig.add_subplot(gs[0, 2])
    bottom = np.zeros(k_reg)
    for c_ in (0, 1, 2, 3):
        v = chlsst[f"pct {CLS[c_]}"].values
        ax.bar(np.arange(k_reg), v, bottom=bottom, color=CCOL[c_], width=0.6)
        for j, (b_, vv) in enumerate(zip(bottom, v)):
            if vv >= 6:
                ax.text(j, b_ + vv / 2, f"{vv:.0f}", ha="center", va="center", fontsize=5,
                        color="white" if c_ in (0, 1) else "k")
        bottom += v
    ax.set_xticks(np.arange(k_reg))
    ax.set_xticklabels([REGIME_NAMES[r].replace(" ", "\n", 1) for r in range(k_reg)], fontsize=5)
    ax.set_ylabel("% of regime pixels", fontsize=5.5)
    ax.tick_params(labelsize=5)
    fig.suptitle(f"Chlorophyll × OISST classes of the P{PCT} pixels: high Chl = B0 P{HIGH_PCT}; cold = UI$_{{SST}}$ "
                 f"3 strongest months ≥ {ui_cold:.2f} °C (P95 of cells {OFFSHORE_KM[0]}–{OFFSHORE_KM[1]} km offshore)",
                 fontsize=6.5, y=1.0)
    save_nature(fig, f"figures/P{PCT}/17_cores_chlsst_P{PCT}.png")
    plt.close(fig)
print(f"\nSaved figures/P{PCT}/17_cores_*.png; step 17 complete in {time.time() - t0:.0f}s")
