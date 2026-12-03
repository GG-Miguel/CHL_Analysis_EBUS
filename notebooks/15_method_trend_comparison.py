"""
# 15 — Do the trends depend on the clustering method?

Same pixels (P95 of the long-term mean), same metrics and the same trend
procedure for every regionalisation:

  K-means (08)            k = 3, z-scored raw cycles
  HDBSCAN-PCA (08)        3 PCs, noise excluded
  GMM shape+amp (11)      all pixels / core only (noise group excluded)
  GMM shape (11)          k from BIC elbow (7 at P95)
  spatial Ward (12)       k = 3 and k = 4, shape+amp features and raw-cycle features
  SOM -> 3 groups (12)    shape+amp features and raw-cycle features

For each region: regional mean MODIS-Aqua series → monthly → complete years
2003–2024 → background (3 lowest months), peak, amplitude, annual mean →
Theil–Sen + Mann–Kendall; BH-FDR within each method (regions × 3 metrics).
ESA-CCI is not used: its coastal high-Chl series break in 2012 (notebook 14).

Regions are matched across methods by regime, from the regional mean cycle
(applied in this order):
  Cape Blanc early summer  mean latitude 17–21.5°N and peak May–Jul
  north permanent          mean latitude >= 19.5°N
  south winter             peak Dec–Mar
  south spring             peak Apr–Jul
  south autumn             peak Sep–Nov
  other                    anything else
The two extra regimes were added on 2026-12-03 after seeing the k = 4 Ward
regions (a June-peak region at Cape Blanc–Timiris and an autumn-peak region on
the southern inner shelf). The rule is printed with each region's latitude and
peak month so the matching can be checked.

Env METHOD_PERCENTILE (default 95).

Outputs
  results/15_method_regions_P{pct}.csv   region descriptors and regime
  results/15_method_trends_P{pct}.csv    trends per method × region × metric
  figures/P{pct}/15_method_trends_P{pct}.png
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

from src.utils.config import DATA_DIR, MODISA_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.statistics.regional import regional_monthly, regional_metrics, trend_table, FAMILY_METRICS

warnings.simplefilter("ignore", RuntimeWarning)

_p = os.environ.get("METHOD_PERCENTILE", "95")
PCT = float(_p) if "." in _p else int(_p)
YEARS = (2003, 2024)
NORTH_LAT = 19.5
CAPE_BLANC_LAT = (17.0, 21.5)
REGIMES = ["south winter", "south spring", "south autumn", "Cape Blanc early summer", "north permanent", "other"]
METRIC_TITLES = {"background_mean": "Background (3 lowest months)", "peak_mean": "Peak (annual max)",
                 "seasonal_amplitude": "Amplitude (peak − background)"}
t0 = time.time()

ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl = ds["chl"].transpose("time", ...)
ncol = chl.shape[2]
vals = chl.values.reshape(chl.shape[0], -1)
times = chl.time.values


def load_keys(path):
    z = np.load(path)
    return z, z["ys_idx"] * ncol + z["xs_idx"], z["lat_sel"]


methods = {}  # name -> (flat index array, labels; -1 = excluded)
z8, f8, lat8 = load_keys(f"results/08_cluster_labels_P{PCT}.npz")
methods["K-means (08)"] = (f8, z8["kmeans_labels"], lat8)
methods["HDBSCAN-PCA (08)"] = (f8, z8["hdbscan_labels"], lat8)
z11, f11, lat11 = load_keys(f"results/11_gmm_labels_P{PCT}.npz")
methods["GMM shape+amp, all (11)"] = (f11, z11["labels_shape_amp"], lat11)
methods["GMM shape+amp, core (11)"] = (f11, np.where(z11["noise_shape_amp"] == 0, z11["labels_shape_amp"], -1), lat11)
methods["GMM shape (11)"] = (f11, z11["labels_shape"], lat11)
f12p = Path(f"results/12_ward_som_P{PCT}.npz")
if f12p.exists():
    z12, f12, lat12 = load_keys(f12p)
    k3, k4 = list(z12["k_values"]).index(3), list(z12["k_values"]).index(4)
    methods["spatial Ward shape+amp (12)"] = (f12, z12["ward_shape_amp"][k3], lat12)
    methods["spatial Ward cycle (12)"] = (f12, z12["ward_cycle"][k3], lat12)
    methods["spatial Ward shape+amp k=4 (12)"] = (f12, z12["ward_shape_amp"][k4], lat12)
    methods["spatial Ward cycle k=4 (12)"] = (f12, z12["ward_cycle"][k4], lat12)
    methods["SOM shape+amp (12)"] = (f12, z12["som_group_shape_amp"], lat12)
    methods["SOM cycle (12)"] = (f12, z12["som_group_cycle"], lat12)

# ---------------- regions and regimes ----------------
reg_rows, regions = [], {}
for mname, (flat, lab, lat) in methods.items():
    for c in sorted(set(lab[lab >= 0])):
        idx = flat[lab == c]
        mon = regional_monthly(vals, times, idx)
        mon = mon[(mon.index.year >= YEARS[0]) & (mon.index.year <= YEARS[1])]
        clim = mon.groupby(mon.index.month).mean()
        peak_month = int(clim.idxmax())
        lat_mean = float(lat[lab == c].mean())
        if CAPE_BLANC_LAT[0] <= lat_mean < CAPE_BLANC_LAT[1] and peak_month in (5, 6, 7):
            regime = "Cape Blanc early summer"
        elif lat_mean >= NORTH_LAT:
            regime = "north permanent"
        elif peak_month in (12, 1, 2, 3):
            regime = "south winter"
        elif peak_month in (4, 5, 6, 7):
            regime = "south spring"
        elif peak_month in (9, 10, 11):
            regime = "south autumn"
        else:
            regime = "other"
        reg_rows.append(dict(method=mname, cluster=int(c), regime=regime, n_pixels=int(idx.size),
                             lat_mean=lat_mean, peak_month=peak_month,
                             clim_min=float(clim.min()), clim_max=float(clim.max())))
        regions[(mname, int(c), regime)] = idx
reg_df = pd.DataFrame(reg_rows)
reg_df.to_csv(f"results/15_method_regions_P{PCT}.csv", index=False)
print(f"P{PCT}: {len(methods)} methods, {len(regions)} regions ({time.time() - t0:.0f}s)")
print(reg_df.round(2).to_string(index=False))

# ---------------- trends ----------------
met = regional_metrics(vals, times, regions, YEARS, {"method": 0, "cluster": 1, "regime": 2})
tr = trend_table(met, ["method", "cluster", "regime"], ["method"])
tr.to_csv(f"results/15_method_trends_P{PCT}.csv", index=False)

with pd.option_context("display.width", 250, "display.max_rows", 300):
    for m in FAMILY_METRICS + ["annual_mean"]:
        sub = tr[tr["metric"] == m].copy()
        sub["cell"] = [f"{s:+.0f}{'*' if p < 0.05 else ('·' if p < 0.1 else '')}" for s, p in
                       zip(sub["slope_pct_per_decade"], sub["mk_p"])]
        piv = sub.pivot_table(index="method", columns="regime", values="cell", aggfunc=lambda x: " / ".join(x),
                              sort=False)
        print(f"\n=== {m}: %/decade (· p<0.1, * p<0.05; several regions of the same regime separated by /) ===")
        print(piv.reindex(columns=[r for r in REGIMES if r in piv.columns]).to_string())
    print("\nFDR within each method: min q per method")
    print(tr[tr["in_family"]].groupby("method", sort=False)["mk_q"].min().round(3).to_string())
    # spread across methods per regime and metric
    agg = (tr[tr["regime"] != "other"].groupby(["regime", "metric"])["slope_pct_per_decade"]
           .agg(["min", "median", "max", lambda s: int((s > 0).sum()), "count"]))
    agg.columns = ["min", "median", "max", "n_positive", "n_regions"]
    print("\n=== Spread across methods (%/decade) ===")
    print(agg.round(1).to_string())

# ---------------- figure ----------------
mnames = list(methods)
colors = plt.cm.tab20(np.linspace(0, 1, 20))[: len(mnames)]
fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_WIDTH, 4.2), sharey=True)
present = [r for r in ["north permanent", "Cape Blanc early summer", "south spring", "south winter",
                       "south autumn", "other"] if r in set(tr["regime"])]
ypos = {r: i for i, r in enumerate(present)}
for ax, m in zip(axes, FAMILY_METRICS):
    sub = tr[tr["metric"] == m]
    for j, mn in enumerate(mnames):
        s = sub[sub["method"] == mn]
        for _, r in s.iterrows():
            y = ypos[r["regime"]] + (j - len(mnames) / 2) * 0.06
            base = r["mean"] if r["mean"] > 0 else np.nan
            lo, hi = 100 * r["ci_lo"] / base, 100 * r["ci_hi"] / base
            ax.plot([lo, hi], [y, y], color=colors[j], lw=0.5)
            ax.plot(r["slope_pct_per_decade"], y, "o", ms=3, color=colors[j],
                    mfc=colors[j] if r["mk_p"] < 0.05 else "white", mew=0.6,
                    label=mn if (m == FAMILY_METRICS[0] and _ == s.index[0]) else None)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_title(METRIC_TITLES[m], fontsize=6.5)
    ax.set_xlabel("Trend 2003–2024 (% per decade, 95 % CI)", fontsize=5.5)
    ax.set_xlim(-45, 45)
    ax.tick_params(labelsize=5)
axes[0].set_yticks(list(ypos.values())); axes[0].set_yticklabels(list(ypos.keys()), fontsize=6)
axes[0].legend(frameon=False, fontsize=4.3, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=3)
fig.suptitle(f"MODIS-Aqua trends of the P{PCT} regions by clustering method (filled: p < 0.05)",
             fontsize=7, y=1.02)
plt.tight_layout()
save_nature(fig, f"figures/P{PCT}/15_method_trends_P{PCT}.png")
plt.close(fig)
print(f"\nStep 15 complete in {time.time() - t0:.0f}s")
