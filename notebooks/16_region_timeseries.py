"""
# 16 — Time series and trends of the regions of one regionalisation

For a chosen set of regions (default: spatially constrained Ward, raw
seasonal-cycle features, k = 4, P95 — notebook 12) plot, for every region,
the monthly regional mean MODIS-Aqua series together with its annual
background (3 lowest months), peak and annual mean on complete years
2003–2024 and their Theil–Sen trends. Trends and BH-FDR (regions × 3 metrics)
are computed exactly as in notebook 15, so the numbers agree.

Env
  REGION_SOURCE   ward_cycle | ward_shape_amp | som_cycle | som_shape_amp |
                  gmm_shape_amp | gmm_core      (default ward_cycle)
  REGION_K        k for Ward (default 4)
  REGION_PCT      percentile (default 95)
  REGION_FOCUS    cluster to describe in detail (default: none)

Outputs
  figures/P{pct}/16_timeseries_{source}_k{k}_P{pct}.png
  results/16_metrics_{source}_k{k}_P{pct}.csv, results/16_trends_{source}_k{k}_P{pct}.csv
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

from src.utils.config import DATA_DIR, MODISA_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.statistics.regional import regional_monthly, regional_metrics, trend_table
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)

SOURCE = os.environ.get("REGION_SOURCE", "ward_cycle")
K = int(os.environ.get("REGION_K", "4"))
_p = os.environ.get("REGION_PCT", "95")
PCT = float(_p) if "." in _p else int(_p)
FOCUS = os.environ.get("REGION_FOCUS")
FOCUS = int(FOCUS) if FOCUS not in (None, "") else None
YEARS = (2003, 2024)
COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2"]
NOISE_NAMES = {0: "core", 1: "ambiguous", 2: "atypical", 3: "spatially isolated"}
t0 = time.time()

# ---------------- regions ----------------
if SOURCE.startswith(("ward", "som")):
    z = np.load(f"results/12_ward_som_P{PCT}.npz")
    feat = SOURCE.split("_", 1)[1]
    labels = z[f"ward_{feat}"][list(z["k_values"]).index(K)] if SOURCE.startswith("ward") else z[f"som_group_{feat}"]
else:
    z = np.load(f"results/11_gmm_labels_P{PCT}.npz")
    labels = z["labels_shape_amp"].copy()
    if SOURCE == "gmm_core":
        labels[z["noise_shape_amp"] > 0] = -1
lat_s, lon_s, ys, xs = z["lat_sel"], z["lon_sel"], z["ys_idx"], z["xs_idx"]
k = int(labels.max() + 1)
tag = f"{SOURCE}_k{k}_P{PCT}"

ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl = ds["chl"].transpose("time", ...)
ncol = chl.shape[2]
vals = chl.values.reshape(chl.shape[0], -1)
times = chl.time.values
flat = ys * ncol + xs
regions = {(f"C{c}",): flat[labels == c] for c in range(k)}

met = regional_metrics(vals, times, regions, YEARS, {"region": 0})
met["method"] = tag
tr = trend_table(met, ["method", "region"], ["method"])
met.to_csv(f"results/16_metrics_{tag}.csv", index=False)
tr.to_csv(f"results/16_trends_{tag}.csv", index=False)

# ---------------- description of the regions ----------------
gm = np.load(f"results/11_gmm_labels_P{PCT}.npz")
gkey = dict(zip(zip(gm["ys_idx"], gm["xs_idx"]), zip(gm["labels_shape_amp"], gm["noise_shape_amp"])))
gl = np.array([gkey.get(kk, (-1, -1)) for kk in zip(ys, xs)])
desc = []
for c in range(k):
    m = labels == c
    mon = regional_monthly(vals, times, flat[m])
    mon = mon[(mon.index.year >= YEARS[0]) & (mon.index.year <= YEARS[1])]
    clim = mon.groupby(mon.index.month).mean()
    row = dict(region=f"C{c}", n_pixels=int(m.sum()), lat_mean=float(lat_s[m].mean()),
               lat_p10=float(np.percentile(lat_s[m], 10)), lat_p90=float(np.percentile(lat_s[m], 90)),
               peak_month=int(clim.idxmax()), trough_month=int(clim.idxmin()),
               clim_max=float(clim.max()), clim_min=float(clim.min()))
    for code, name in NOISE_NAMES.items():
        row[f"gmm_{name.replace(' ', '_')}_pct"] = 100 * float(np.mean(gl[m, 1] == code))
    for g in range(int(gm["labels_shape_amp"].max()) + 1):
        row[f"in_gmm_C{g}_pct"] = 100 * float(np.mean(gl[m, 0] == g))
    desc.append(row)
desc = pd.DataFrame(desc)
with pd.option_context("display.width", 250):
    print(f"=== {tag}: regions ===")
    print(desc.round(1).to_string(index=False))
    print("\n=== Trends (MODIS 2003–2024, %/decade) ===")
    print(tr[["region", "metric", "mean", "slope_per_decade", "ci_lo", "ci_hi", "slope_pct_per_decade",
              "mk_p", "mk_q", "stars", "fdr_stars"]].round(3).to_string(index=False))

# ---------------- figure ----------------
order = list(range(k))
if FOCUS is not None:
    order = [FOCUS] + [c for c in order if c != FOCUS]
import matplotlib.ticker  # noqa: E402
fig = plt.figure(figsize=(DOUBLE_COL_WIDTH * 1.1, 1.7 * k + 0.6))
gs = fig.add_gridspec(k, 2, width_ratios=[1, 3.6], wspace=0.15, hspace=0.75)
axm = fig.add_subplot(gs[: min(k, 3), 0], projection=ccrs.PlateCarree())
_add_map_basics(axm, extent=[-25, -5, 10, 45])
for c in range(k):
    m = labels == c
    axm.scatter(lon_s[m], lat_s[m], s=0.35, color=COLORS[c], transform=ccrs.PlateCarree(), rasterized=True,
                label=f"C{c}")
axm.legend(frameon=False, fontsize=5, markerscale=8, loc="lower left")
axm.set_title(f"{SOURCE.replace('_', ' ')}, k = {k}, P{PCT}", fontsize=6.5)
styles = {"annual_mean": dict(marker="o", ls="-", label="annual mean"),
          "peak_mean": dict(marker="^", ls="--", label="peak"),
          "background_mean": dict(marker="v", ls=":", label="background (3 lowest months)")}
for row, c in enumerate(order):
    ax = fig.add_subplot(gs[row, 1])
    col = COLORS[c]
    mon = regional_monthly(vals, times, flat[labels == c])
    mon = mon[(mon.index.year >= YEARS[0]) & (mon.index.year <= YEARS[1])]
    x_mon = mon.index.year + (mon.index.month - 0.5) / 12
    ax.plot(x_mon, mon.values, color=col, lw=0.4, alpha=0.45)
    g = met[met["region"] == f"C{c}"].sort_values("year")
    xa = g["year"].values + 0.5
    txt = []
    for mname, st in styles.items():
        r = tr[(tr["region"] == f"C{c}") & (tr["metric"] == mname)].iloc[0]
        ax.plot(xa, g[mname], color=col, marker=st["marker"], ls="none", ms=2.4, mfc="white", mew=0.5)
        ax.plot(xa, r["intercept"] + r["slope_per_decade"] / 10 * g["year"].values, color=col, lw=0.8,
                ls=st["ls"], label=st["label"] if row == 0 else None)
        sig = "**" if r["mk_q"] < 0.05 else ("*" if r["mk_p"] < 0.05 else ("·" if r["mk_p"] < 0.1 else ""))
        txt.append(f"{st['label'].split(' (')[0]} {r['slope_pct_per_decade']:+.1f}{sig} (p {r['mk_p']:.2f})")
    amp = tr[(tr["region"] == f"C{c}") & (tr["metric"] == "seasonal_amplitude")].iloc[0]
    txt.append(f"amplitude {amp['slope_pct_per_decade']:+.1f} (p {amp['mk_p']:.2f})")
    d = desc[desc["region"] == f"C{c}"].iloc[0]
    ax.set_yscale("log")
    ax.set_xlim(YEARS[0], YEARS[1] + 1)
    ax.text(0, 1.16, f"C{c}  {d['lat_mean']:.1f}°N (P10–P90 {d['lat_p10']:.0f}–{d['lat_p90']:.0f}°N), "
                     f"n = {d['n_pixels']}, peak month {d['peak_month']}", transform=ax.transAxes,
            fontsize=5.6, color=col, va="bottom", fontweight="bold" if c == FOCUS else None)
    ax.text(0, 1.03, "%/decade: " + " · ".join(txt), transform=ax.transAxes, fontsize=4.6, va="bottom")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    ax.tick_params(labelsize=5)
    ax.set_ylabel("Chl-a (mg m⁻³)", fontsize=5.5)
    if row == k - 1:
        ax.set_xlabel("Year", fontsize=6)
    if row == 0:
        ax.legend(frameon=False, fontsize=4.5, loc="lower left", ncol=3, bbox_to_anchor=(0, -0.02))
fig.suptitle(f"Regional MODIS-Aqua series (monthly, thin) with annual metrics and Theil–Sen trends, "
             f"2003–2024 (· p<0.1, * p<0.05, ** FDR q<0.05)", fontsize=6.8, y=0.94)
save_nature(fig, f"figures/P{PCT}/16_timeseries_{tag}.png")
plt.close(fig)
print(f"\nSaved: figures/P{PCT}/16_timeseries_{tag}.png ({time.time() - t0:.0f}s)")
