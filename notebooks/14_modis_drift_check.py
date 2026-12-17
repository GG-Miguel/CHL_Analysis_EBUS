"""
# 14 — Is MODIS-Aqua (or ESA-CCI) drifting? Internal diagnostics

The P95 core trends (notebook 13) disagree between MODIS-Aqua and ESA-CCI and
the ESA/MODIS ratio falls by 7–17 %/decade. Without in situ data we cannot say
which product is right, but we can locate the divergence:

1. **Ratio by Chl level.** Both products on 0.25° cells (monthly cell mean of
   valid native pixels); only cell-months valid in both are compared. The
   annual mean of the monthly median log10(ESA/MODIS) is computed for classes
   of the MODIS climatology (oligotrophic ocean → coastal cores) and for the
   P95 GMM core regions. Trend (Theil–Sen, % of the ratio per decade) and a
   Pettitt change point. A drift only at high Chl points to the coastal
   algorithms; a drift everywhere points to radiometric calibration.
2. **Known dates.** MERIS ended (2012-04), OLCI-A started (2016), and the
   MODIS files switch processing version (R2022.0 → R2022.0.1 in 2021 →
   R2022.0.2 from 2022). The ratio 2018–2020 vs 2021–2024 is tested.
3. **Sampling.** Fraction of valid MODIS 8-day composites (and ESA months)
   per year and class: a change in coverage changes which months enter the
   annual means.
4. **Product trends on matched samples** for 2003–2024, 2003–2011, 2012–2024.

Outputs
  results/14_ratio_by_class.csv, results/14_product_trends_by_class.csv,
  results/14_coverage_by_class.csv
  figures/comparison/14_modis_esa_drift.png, figures/comparison/14_ratio_trend_map.png
"""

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
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from scipy.stats import mannwhitneyu

from src.utils.config import DATA_DIR, MODISA_FILE, ESA_CCI_DIR, ESA_CCI_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.preprocessing.masks import compute_pixel_area_2d
from src.preprocessing.regrid import average_to_cells
from src.statistics.significance import theil_sen_with_ci, mann_kendall, pettitt_test
from src.statistics.pixel_trends import pixelwise_trends
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)
Path("figures/comparison").mkdir(parents=True, exist_ok=True)

Y0, Y1 = 2003, 2024
DEG, EXTENT, MIN_FRAC = 0.25, [-25, -5, 10, 45], 0.25
EDGES = [0, 0.15, 0.3, 0.6, 1.2, 2.5, 5, np.inf]
CLASS_NAMES = ["<0.15", "0.15–0.3", "0.3–0.6", "0.6–1.2", "1.2–2.5", "2.5–5", ">5"]
REGION_NAMES = {0: "core C0 south spring", 1: "core C1 south winter", 2: "core C2 north permanent"}
EVENTS = {2012.3: "MERIS end", 2016.1: "OLCI-A", 2021.0: "MODIS R2022.0.1/.2"}
SPLIT = 2012
t0 = time.time()

# ---------------- load, monthly, 0.25° cells ----------------
dm = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl_m = dm["chl"].transpose("time", ...)
lat_m, lon_m = dm.lat.values, dm.lon.values
t8 = pd.DatetimeIndex(chl_m.time.values)
v8 = chl_m.values
mon_m = chl_m.resample(time="1MS").mean().sel(time=slice(f"{Y0}", f"{Y1}"))
months = pd.DatetimeIndex(mon_m.time.values)
cm, clat, clon, _ = average_to_cells(mon_m.values, lat_m, lon_m, compute_pixel_area_2d(lat_m, lon_m), DEG, EXTENT, MIN_FRAC)

de = load_chlorophyll_dataset(ESA_CCI_DIR / ESA_CCI_FILE, apply_mask=False)
chl_e = de["chl"].transpose("time", ...).sel(time=slice(f"{Y0}", f"{Y1}"))
lat_e, lon_e = de.lat.values, de.lon.values
assert np.array_equal(pd.DatetimeIndex(chl_e.time.values).to_period("M"), months.to_period("M"))
ce, _, _, _ = average_to_cells(chl_e.values, lat_e, lon_e, compute_pixel_area_2d(lat_e, lon_e), DEG, EXTENT, MIN_FRAC)
print(f"Cells: {cm.shape} ({time.time() - t0:.0f}s)")

both = np.isfinite(cm) & np.isfinite(ce) & (cm > 0) & (ce > 0)
logr = np.where(both, np.log10(ce) - np.log10(cm), np.nan)          # (month, ny, nx)
clim = np.nanmean(np.where(both, cm, np.nan), axis=0)                 # MODIS climatology, matched
cls = np.digitize(clim, EDGES) - 1                                    # 0..6, NaN -> 7
ny, nx = clim.shape

# P95 GMM core regions on cells (majority of the cell's core pixels, >= 25 % of its pixels)
z = np.load("results/11_gmm_labels_P95.npz")
lab, code = z["labels_shape_amp"], z["noise_shape_amp"]
iy = np.clip(np.floor((z["lat_sel"] - EXTENT[2]) / DEG).astype(int), 0, ny - 1)
ix = np.clip(np.floor((z["lon_sel"] - EXTENT[0]) / DEG).astype(int), 0, nx - 1)
lat2m = np.broadcast_to(lat_m[:, None], lon_m.shape)
okm = np.isfinite(v8).any(axis=0) & np.isfinite(lon_m)
n_ocean = np.zeros((ny, nx))
np.add.at(n_ocean, (np.clip(np.floor((lat2m[okm] - EXTENT[2]) / DEG).astype(int), 0, ny - 1),
                    np.clip(np.floor((lon_m[okm] - EXTENT[0]) / DEG).astype(int), 0, nx - 1)), 1)
cnt = np.zeros((3, ny, nx))
for c in range(3):
    m = (lab == c) & (code == 0)
    np.add.at(cnt[c], (iy[m], ix[m]), 1)
region = np.where(cnt.max(axis=0) >= 0.25 * np.maximum(n_ocean, 1), cnt.argmax(axis=0), -1)
region[n_ocean == 0] = -1

groups = {CLASS_NAMES[i]: cls == i for i in range(len(CLASS_NAMES))}
groups.update({REGION_NAMES[c]: region == c for c in range(3)})
years = np.arange(Y0, Y1 + 1)
yr_of_month = months.year.values


def annual(series_monthly, min_months=9):
    s = pd.Series(series_monthly, index=yr_of_month)
    g = s.groupby(level=0)
    out = g.mean().where(g.count() >= min_months)
    return out.reindex(years).values


# ---------------- 1-2. ratio by class ----------------
ratio_rows, ratio_series = [], {}
for name, sel in groups.items():
    if sel.sum() < 3:
        continue
    med = np.array([np.nanmedian(logr[t][sel]) if np.isfinite(logr[t][sel]).sum() >= 3 else np.nan
                    for t in range(len(months))])
    ann = annual(med)
    ratio_series[name] = ann
    ok = np.isfinite(ann)
    ts = theil_sen_with_ci(pd.Series(ann[ok]), x=years[ok].astype(float))
    mk = mann_kendall(pd.Series(ann[ok]), x=years[ok].astype(float))
    pt = pettitt_test(ann[ok])
    brk = int(years[ok][pt["index"] + 1]) if pt["index"] >= 0 else -1
    pre, post = ann[ok][: pt["index"] + 1], ann[ok][pt["index"] + 1:]
    a = ann[(years >= 2018) & (years <= 2020)]
    b = ann[(years >= 2021) & (years <= 2024)]
    ratio_rows.append(dict(
        group=name, n_cells=int(sel.sum()), mean_ratio=float(10 ** np.nanmean(ann)),
        ratio_trend_pct_per_decade=100 * (10 ** ts["slope_per_decade"] - 1),
        ci_lo=100 * (10 ** ts["slope_lo_per_decade"] - 1), ci_hi=100 * (10 ** ts["slope_hi_per_decade"] - 1),
        mk_p=mk["p_value"], pettitt_break_first_year=brk, pettitt_p=pt["p_value"],
        ratio_before=float(10 ** np.mean(pre)), ratio_after=float(10 ** np.mean(post)),
        step_2021_pct=100 * (10 ** (np.nanmean(b) - np.nanmean(a)) - 1),
        step_2021_p=float(mannwhitneyu(a[np.isfinite(a)], b[np.isfinite(b)]).pvalue)))
ratio_df = pd.DataFrame(ratio_rows)
ratio_df.to_csv("results/14_ratio_by_class.csv", index=False)

# ---------------- 3. coverage ----------------
cov_rows = []
cell_iy_m = np.clip(np.floor((lat2m - EXTENT[2]) / DEG).astype(int), 0, ny - 1)
cell_ix_m = np.clip(np.floor((np.nan_to_num(lon_m, nan=EXTENT[0]) - EXTENT[0]) / DEG).astype(int), 0, nx - 1)
lat2e, lon2e = np.meshgrid(lat_e, lon_e, indexing="ij")
cell_iy_e = np.clip(np.floor((lat2e - EXTENT[2]) / DEG).astype(int), 0, ny - 1)
cell_ix_e = np.clip(np.floor((lon2e - EXTENT[0]) / DEG).astype(int), 0, nx - 1)
oke = np.isfinite(chl_e.values).any(axis=0)
ve = chl_e.values
yr8 = t8.year.values
yre = pd.DatetimeIndex(chl_e.time.values).year.values
for name, sel in groups.items():
    pm = okm & sel[cell_iy_m, cell_ix_m]
    pe = oke & sel[cell_iy_e, cell_ix_e]
    if pm.sum() == 0:
        continue
    for y in years:
        cov_rows.append(dict(group=name, year=int(y),
                             modis_valid_frac=float(np.isfinite(v8[yr8 == y][:, pm]).mean()),
                             esa_valid_frac=float(np.isfinite(ve[yre == y][:, pe]).mean()) if pe.any() else np.nan))
cov = pd.DataFrame(cov_rows)
cov.to_csv("results/14_coverage_by_class.csv", index=False)
cov_tr = []
for name, g in cov.groupby("group", sort=False):
    for col in ["modis_valid_frac", "esa_valid_frac"]:
        ts = theil_sen_with_ci(g[col], x=g["year"].astype(float))
        cov_tr.append(dict(group=name, product=col.split("_")[0], mean=float(g[col].mean()),
                           trend_pct_per_decade=ts["slope_pct_per_decade"],
                           p=mann_kendall(g[col], x=g["year"].astype(float))["p_value"]))
cov_tr = pd.DataFrame(cov_tr)

# ---------------- 4. product trends on matched samples ----------------
trend_rows = []
for name, sel in groups.items():
    if sel.sum() < 3:
        continue
    for prod, arr in [("MODIS", cm), ("ESA", ce)]:
        mon = np.array([np.nanmean(np.where(both[t], arr[t], np.nan)[sel]) for t in range(len(months))])
        ann = annual(mon)
        for (a0, a1) in [(2003, 2024), (2003, SPLIT - 1), (SPLIT, 2024)]:
            w = (years >= a0) & (years <= a1) & np.isfinite(ann)
            ts = theil_sen_with_ci(pd.Series(ann[w]), x=years[w].astype(float))
            trend_rows.append(dict(group=name, product=prod, period=f"{a0}-{a1}",
                                   trend_pct_per_decade=ts["slope_pct_per_decade"],
                                   p=mann_kendall(pd.Series(ann[w]), x=years[w].astype(float))["p_value"]))
trend_df = pd.DataFrame(trend_rows)
trend_df.to_csv("results/14_product_trends_by_class.csv", index=False)

with pd.option_context("display.width", 250, "display.max_rows", 200):
    print("\n=== ESA/MODIS ratio (matched cell-months), by MODIS climatology class and core region ===")
    print(ratio_df.round(3).to_string(index=False))
    print("\n=== Coverage trends (fraction of valid composites per year) ===")
    print(cov_tr.round(3).to_string(index=False))
    print("\n=== Product trends on matched samples (%/decade) ===")
    print(trend_df.pivot_table(index="group", columns=["period", "product"], values="trend_pct_per_decade",
                               sort=False).round(1).to_string())

# ---------------- per-cell ratio trend map ----------------
ann_cells = np.full((len(years), ny * nx), np.nan)
lr = logr.reshape(len(months), -1)
for i, y in enumerate(years):
    blk = lr[yr_of_month == y]
    n = np.isfinite(blk).sum(axis=0)
    ann_cells[i] = np.where(n >= 9, np.nanmean(blk, axis=0), np.nan)
tr_cells = pixelwise_trends(ann_cells, years, min_years=15)
ratio_trend_map = (100 * (10 ** (tr_cells["slope"] * 10) - 1)).reshape(ny, nx)

# ---------------- figures ----------------
cmap = plt.cm.viridis(np.linspace(0, 0.95, len(CLASS_NAMES)))
fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_WIDTH * 1.15, 2.6), gridspec_kw={"wspace": 0.75})
ax = axes[0]
for i, name in enumerate(CLASS_NAMES):
    if name in ratio_series:
        ax.plot(years, 10 ** ratio_series[name], color=cmap[i], lw=0.8, label=f"MODIS clim {name}")
for c, ls in zip(range(3), [":", "-.", "--"]):
    nm = REGION_NAMES[c]
    if nm in ratio_series:
        ax.plot(years, 10 ** ratio_series[nm], color="k", lw=0.8, ls=ls, label=nm)
for x, lbl in EVENTS.items():
    ax.axvline(x, color="0.5", lw=0.4)
    ax.text(x, 0.98, lbl, rotation=90, fontsize=4, va="top", ha="right", color="0.4",
            transform=ax.get_xaxis_transform())
ax.set_yscale("log"); ax.set_ylabel("ESA-CCI / MODIS (annual, matched)", fontsize=6)
ax.set_title("Ratio between products", fontsize=6.5)
ax.legend(frameon=False, fontsize=3.8, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.tick_params(labelsize=5)
ax = axes[1]
for i, name in enumerate(CLASS_NAMES):
    g = cov[cov["group"] == name]
    if len(g):
        ax.plot(g["year"], g["modis_valid_frac"], color=cmap[i], lw=0.8)
        ax.plot(g["year"], g["esa_valid_frac"], color=cmap[i], lw=0.6, ls="--")
for x in EVENTS:
    ax.axvline(x, color="0.5", lw=0.4)
ax.set_ylabel("Valid fraction (solid MODIS 8-day, dashed ESA monthly)", fontsize=5.5)
ax.set_title("Sampling", fontsize=6.5); ax.tick_params(labelsize=5)
ax = axes[2]
sub = trend_df[trend_df["period"] == "2003-2024"]
names = [n for n in list(CLASS_NAMES) + list(REGION_NAMES.values()) if n in set(sub["group"])]
xx = np.arange(len(names))
for j, (prod, col) in enumerate([("MODIS", "#3b6992"), ("ESA", "#d55e00")]):
    vals = [sub[(sub["group"] == n) & (sub["product"] == prod)]["trend_pct_per_decade"].iloc[0] for n in names]
    ax.bar(xx + (j - 0.5) * 0.38, vals, width=0.38, color=col, label=prod)
ax.axhline(0, color="k", lw=0.4)
ax.set_xticks(xx); ax.set_xticklabels([n.replace("core ", "") for n in names], rotation=70, fontsize=4.5, ha="right")
ax.set_ylabel("Trend 2003–2024 (%/decade, matched)", fontsize=6)
ax.set_title("Product trends", fontsize=6.5); ax.legend(frameon=False, fontsize=5); ax.tick_params(labelsize=5)
plt.tight_layout()
save_nature(fig, "figures/comparison/14_modis_esa_drift.png")
plt.close(fig)

fig = plt.figure(figsize=(3.4, 4.2))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
_add_map_basics(ax, extent=EXTENT)
lon_c, lat_c = np.meshgrid(clon, clat)
pcm = ax.pcolormesh(lon_c, lat_c, np.ma.masked_invalid(ratio_trend_map), cmap="RdBu_r", vmin=-30, vmax=30,
                    shading="auto", transform=ccrs.PlateCarree(), rasterized=True)
ax.contour(lon_c, lat_c, np.ma.masked_invalid(clim), levels=[1.2, 5], colors="k", linewidths=[0.3, 0.6],
           transform=ccrs.PlateCarree())
cb = fig.colorbar(pcm, ax=ax, shrink=0.7, extend="both")
cb.set_label("ESA/MODIS ratio trend (% per decade)", fontsize=6); cb.ax.tick_params(labelsize=5)
ax.set_title("Divergence between products, 2003–2024\n(contours: MODIS clim 1.2 and 5 mg m⁻³)", fontsize=6)
save_nature(fig, "figures/comparison/14_ratio_trend_map.png")
plt.close(fig)
print(f"\nStep 14 complete in {time.time() - t0:.0f}s")
