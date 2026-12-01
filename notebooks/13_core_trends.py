"""
# 13 — Trends of the upwelling cores (GMM regions at P95)

Regions = the three GMM regimes of notebook 11 at P95 (shape + amplitude
features): C0 south spring bloom, C1 south winter, C2 north permanent.
The **core** of each region excludes the noise group (ambiguous, atypical or
spatially isolated pixels).

For each region (core only; and, as a sensitivity check, all pixels of the
region and the noise pixels):
1. regional mean Chl at each 8-day step, monthly mean;
2. per complete year 2003–2024: background (mean of the 3 lowest months),
   peak (annual max), seasonal amplitude (peak − background), annual mean
   (same definitions as notebooks 09/10);
3. Theil–Sen slope with 95 % CI + Mann–Kendall; BH-FDR over the primary
   family = 3 core regions × 3 metrics (background, peak, amplitude), as in
   notebook 09. Annual mean and the sensitivity rows are reported with their
   own p-values but are not in the family.

ESA-CCI v6.0 check: every valid ESA pixel takes the label/noise code of the
nearest MODIS P95 pixel (if closer than MATCH_DEG), and the same metrics and
trends are computed for 2003–2024 (and 1998–2024).

Env CORE_PERCENTILE (default 95), CORE_FEATURES (shape_amp | shape).

Outputs
  results/13_core_metrics_P{pct}.csv   annual metrics per product × region × set
  results/13_core_trends_P{pct}.csv    trends (+ q-values for the primary family)
  figures/P{pct}/13_core_trends_P{pct}.png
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
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from scipy.spatial import cKDTree

from src.utils.config import DATA_DIR, MODISA_FILE, ESA_CCI_DIR, ESA_CCI_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.statistics.background import annual_baseline_metrics
from src.statistics.significance import theil_sen_with_ci, mann_kendall, fdr_bh, p_value_to_stars
from src.visualization.cluster_plots import CLUSTER_COLORS
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)

_p = os.environ.get("CORE_PERCENTILE", "95")
PCT = float(_p) if "." in _p else int(_p)
FEATURES = os.environ.get("CORE_FEATURES", "shape_amp")
YEARS = {"modis": (2003, 2024), "esa": (2003, 2024), "esa_long": (1998, 2024)}
METRICS = ["background_mean", "peak_mean", "seasonal_amplitude", "annual_mean"]
FAMILY_METRICS = ["background_mean", "peak_mean", "seasonal_amplitude"]
MATCH_DEG = 0.035
REGION_NAMES = {0: "C0 south spring", 1: "C1 south winter", 2: "C2 north permanent"}
NOISE_NAMES = {0: "core", 1: "ambiguous", 2: "atypical", 3: "spatially isolated"}

t_start = time.time()
z = np.load(f"results/11_gmm_labels_P{PCT}.npz")
labels = z[f"labels_{FEATURES}"]
codes = z[f"noise_{FEATURES}"]
lat_m, lon_m = z["lat_sel"], z["lon_sel"]
ys, xs = z["ys_idx"], z["xs_idx"]
k = int(labels.max() + 1)
if k != 3:
    REGION_NAMES = {c: f"C{c}" for c in range(k)}
print(f"P{PCT} GMM ({FEATURES}): {len(labels)} pixels, k = {k}; "
      + ", ".join(f"{REGION_NAMES[c]}: {np.sum((labels == c) & (codes == 0))} core / {np.sum(labels == c)}"
                  for c in range(k)))


def pixel_sets():
    """(region, set) -> boolean mask over the P95 pixels."""
    out = {}
    for c in range(k):
        out[(REGION_NAMES[c], "core")] = (labels == c) & (codes == 0)
        out[(REGION_NAMES[c], "all pixels")] = labels == c
    out[("noise (all regions)", "noise")] = codes > 0
    return out


def regional_metrics(chl, flat_idx, product, years):
    """Annual metrics of the regional mean series for each pixel set."""
    t = pd.DatetimeIndex(chl.time.values)
    vals = chl.values.reshape(chl.shape[0], -1)
    rows = []
    for (region, pset), idx in flat_idx.items():
        if idx.size == 0:
            continue
        ts = pd.Series(np.nanmean(vals[:, idx], axis=1), index=t)
        monthly = ts.resample("MS").mean()
        monthly = monthly[(monthly.index.year >= years[0]) & (monthly.index.year <= years[1])]
        ann = annual_baseline_metrics(monthly, n_low=3, min_months=12)
        ann.insert(0, "set", pset)
        ann.insert(0, "region", region)
        ann.insert(0, "product", product)
        ann["n_pixels"] = idx.size
        rows.append(ann)
    return pd.concat(rows, ignore_index=True)


def trends(metrics):
    rows = []
    for (prod, region, pset), g in metrics.groupby(["product", "region", "set"], sort=False):
        g = g.sort_values("year")
        x = g["year"].astype(float).values
        for m in METRICS:
            y = g[m].values
            ts = theil_sen_with_ci(pd.Series(y), x=x)
            mk = mann_kendall(pd.Series(y), x=x)
            rows.append(dict(product=prod, region=region, set=pset, metric=m, n_years=len(y),
                             years=f"{int(x.min())}-{int(x.max())}", mean=float(np.mean(y)),
                             slope_per_decade=ts["slope_per_decade"],
                             ci_lo=ts["slope_lo_per_decade"], ci_hi=ts["slope_hi_per_decade"],
                             slope_pct_per_decade=ts["slope_pct_per_decade"],
                             intercept=ts["intercept"], mk_p=mk["p_value"]))
    df = pd.DataFrame(rows)
    df["mk_q"] = np.nan
    df["in_family"] = False
    for prod in df["product"].unique():
        fam = (df["product"] == prod) & (df["set"] == "core") & df["metric"].isin(FAMILY_METRICS)
        df.loc[fam, "mk_q"] = fdr_bh(df.loc[fam, "mk_p"].values)
        df.loc[fam, "in_family"] = True
    df["stars"] = [p_value_to_stars(p) for p in df["mk_p"]]
    df["fdr_stars"] = [p_value_to_stars(q) if np.isfinite(q) else "" for q in df["mk_q"]]
    return df


# ---------------- MODIS ----------------
ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl_m = ds["chl"].transpose("time", ...)
ncol = chl_m.shape[2]
flat_m = {key: (ys[mask] * ncol + xs[mask]) for key, mask in pixel_sets().items()}
met = [regional_metrics(chl_m, flat_m, "MODIS-Aqua", YEARS["modis"])]
print(f"MODIS done ({time.time() - t_start:.0f}s)")
del chl_m

# ---------------- ESA-CCI (regions mapped by nearest MODIS pixel) ----------------
esa_path = ESA_CCI_DIR / ESA_CCI_FILE
if esa_path.exists():
    de = load_chlorophyll_dataset(esa_path, apply_mask=False)
    chl_e = de["chl"].transpose("time", ...)
    late, lone = np.meshgrid(de.lat.values, de.lon.values, indexing="ij")
    valid_e = np.isfinite(chl_e.values).any(axis=0)
    tree = cKDTree(np.column_stack([lat_m, lon_m * np.cos(np.deg2rad(lat_m))]))
    q = np.column_stack([late[valid_e], lone[valid_e] * np.cos(np.deg2rad(late[valid_e]))])
    dist, nn = tree.query(q, distance_upper_bound=MATCH_DEG)
    hit = np.isfinite(dist)
    flat_valid = np.flatnonzero(valid_e.ravel())[hit]
    lab_e, code_e = labels[nn[hit]], codes[nn[hit]]
    flat_e = {}
    for c in range(k):
        flat_e[(REGION_NAMES[c], "core")] = flat_valid[(lab_e == c) & (code_e == 0)]
        flat_e[(REGION_NAMES[c], "all pixels")] = flat_valid[lab_e == c]
    flat_e[("noise (all regions)", "noise")] = flat_valid[code_e > 0]
    print("ESA pixels mapped: " + ", ".join(f"{r} {s}: {v.size}" for (r, s), v in flat_e.items()))
    met.append(regional_metrics(chl_e, flat_e, "ESA-CCI 2003-2024", YEARS["esa"]))
    met.append(regional_metrics(chl_e, flat_e, "ESA-CCI 1998-2024", YEARS["esa_long"]))
    del chl_e
metrics = pd.concat(met, ignore_index=True)
metrics.to_csv(f"results/13_core_metrics_P{PCT}.csv", index=False)
tr = trends(metrics)
tr.to_csv(f"results/13_core_trends_P{PCT}.csv", index=False)
print(f"Saved: results/13_core_metrics_P{PCT}.csv, results/13_core_trends_P{PCT}.csv")

with pd.option_context("display.width", 250, "display.max_rows", 200):
    cols = ["product", "region", "set", "metric", "mean", "slope_per_decade", "ci_lo", "ci_hi",
            "slope_pct_per_decade", "mk_p", "mk_q", "stars", "fdr_stars"]
    print("\n=== Core trends (primary family marked with q) ===")
    print(tr[tr["set"] == "core"][cols].round(3).to_string(index=False))
    print("\n=== Sensitivity: all pixels of each region, and noise pixels ===")
    print(tr[tr["set"] != "core"][cols[:-2] + ["stars"]].round(3).to_string(index=False))

# ---------------- figure ----------------
fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, 4.6))
ax = fig.add_subplot(1, 4, 1, projection=ccrs.PlateCarree())
_add_map_basics(ax, extent=[-21, -9, 10, 34])
for c in range(k):
    m = (labels == c) & (codes == 0)
    ax.scatter(lon_m[m], lat_m[m], s=0.4, color=CLUSTER_COLORS[c], transform=ccrs.PlateCarree(),
               rasterized=True, label=REGION_NAMES[c])
ax.scatter(lon_m[codes > 0], lat_m[codes > 0], s=0.4, color="0.6", transform=ccrs.PlateCarree(),
           rasterized=True, label="noise")
ax.legend(frameon=False, fontsize=4.5, markerscale=6, loc="lower left")
ax.set_title(f"P{PCT} GMM cores", fontsize=6)
styles = {"MODIS-Aqua": dict(ls="-", marker="o"), "ESA-CCI 2003-2024": dict(ls="--", marker="s")}
for i, m in enumerate(FAMILY_METRICS):
    a = fig.add_subplot(1, 4, i + 2)
    for c in range(k):
        reg = REGION_NAMES[c]
        for prod, st in styles.items():
            g = metrics[(metrics["product"] == prod) & (metrics["region"] == reg) & (metrics["set"] == "core")]
            if g.empty:
                continue
            a.plot(g["year"], g[m], color=CLUSTER_COLORS[c], lw=0.6, ms=1.8, mfc="white", mew=0.4, **st)
            r = tr[(tr["product"] == prod) & (tr["region"] == reg) & (tr["set"] == "core") & (tr["metric"] == m)].iloc[0]
            a.plot(g["year"], r["intercept"] + r["slope_per_decade"] / 10 * g["year"], color=CLUSTER_COLORS[c],
                   lw=0.5, alpha=0.7, ls=st["ls"])
            if prod == "MODIS-Aqua":
                a.text(0.02, 0.97 - 0.06 * c, f"{reg.split()[0]} {r['slope_pct_per_decade']:+.0f} %/dec "
                       f"p={r['mk_p']:.2f} q={r['mk_q']:.2f}", transform=a.transAxes, fontsize=4.2,
                       color=CLUSTER_COLORS[c], va="top")
    a.set_yscale("log")
    a.set_title({"background_mean": "Background (3 lowest months)", "peak_mean": "Peak (annual max)",
                 "seasonal_amplitude": "Amplitude (peak − background)"}[m], fontsize=6)
    a.set_xlabel("Year", fontsize=6)
    if i == 0:
        a.set_ylabel("Chl-a (mg m⁻³)", fontsize=6)
    a.tick_params(labelsize=5)
fig.text(0.62, 0.01, "solid: MODIS-Aqua · dashed: ESA-CCI v6.0 (same regions) · thin lines: Theil–Sen",
         fontsize=5, ha="center")
fig.suptitle(f"Trends of the P{PCT} upwelling cores, 2003–2024 (BH-FDR over 3 regions × 3 metrics)",
             fontsize=7, y=1.0)
plt.tight_layout()
save_nature(fig, f"figures/P{PCT}/13_core_trends_P{PCT}.png")
plt.close(fig)
print(f"Saved: figures/P{PCT}/13_core_trends_P{PCT}.png\nStep 13 complete in {time.time() - t_start:.0f}s")
