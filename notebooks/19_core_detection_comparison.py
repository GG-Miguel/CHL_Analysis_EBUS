"""
# 19 — Which core detection? Comparison of four definitions (P95)

There is no ground truth for the "upwelling core", so four detections are
compared on criteria that can be checked:
  GMM core (11/13)   regime pixels minus the noise group of notebook 11
  A                  two-level GMM (notebook 17)
  B                  Gi* hotspots of recurrence (notebook 17)
  P97.5 threshold    pixels inside the next fixed B0 percentile domain
Criteria per regime (P95 GMM shape+amp regimes): share of pixels, number of
connected patches (0.15° gap) and share in patches >= 100 pixels, median
distance to the coast (Natural Earth 10 m) core / rest, AUC core vs rest of
the OISST upwelling index (3 strongest months; independent of Chl) and of
log10 median Chl (AUC = probability that a core pixel has the higher value;
0.5 = no difference; no p-values, ~22 Chl pixels share one OISST cell).
Stability: core sets of GMM core, A and B at P90, P95 and P97.5 compared on
the pixels common to the three domains (Jaccard, agreement).

Needs notebook 17 run at P90, P95 and P97.5 (CORE_PCT) and notebook 11.

Outputs
  results/19_core_detection_P95.csv
  results/19_core_stability.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import pandas as pd
import cartopy.io.shapereader as shpreader
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from src.models.clustering import pixel_neighbour_graph

NAMES = {0: "C0 south spring", 1: "C1 south winter", 2: "C2 north permanent"}


def load(p):
    z = dict(np.load(f"results/17_cores_P{p}.npz"))
    g = np.load(f"results/11_gmm_labels_P{p}.npz")
    assert (g["ys_idx"] == z["ys_idx"]).all()
    z["gmm_core"] = g["noise_shape_amp"] == 0
    z["key"] = z["ys_idx"].astype(np.int64) * 10000 + z["xs_idx"]
    return z


P = {p: load(p) for p in ("90", "95", "97.5")}
z = P["95"]
lat, lon, reg = z["lat_sel"], z["lon_sel"], z["regime"]
in975 = np.isin(z["key"], P["97.5"]["key"])

# distance to the coast (Natural Earth 10 m vertices), km
pts = []
for geom in shpreader.Reader(shpreader.natural_earth("10m", "physical", "coastline")).geometries():
    for line in getattr(geom, "geoms", [geom]):
        xy = np.asarray(line.coords)
        k = (xy[:, 0] > -27) & (xy[:, 0] < -3) & (xy[:, 1] > 8) & (xy[:, 1] < 47)
        if k.any():
            pts.append(xy[k])
pts = np.vstack(pts)
c = np.cos(np.radians(25))
tree = cKDTree(np.column_stack([pts[:, 0] * c * 111.32, pts[:, 1] * 110.57]))
dist_km = tree.query(np.column_stack([lon * c * 111.32, lat * 110.57]))[0]

defs = {"GMM core (11)": z["gmm_core"], "A two-level GMM": z["core_A"].astype(bool),
        "B Gi* hotspot": z["core_B"].astype(bool), "P97.5 threshold": in975}


def auc(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    r = pd.Series(np.concatenate([a, b])).rank().values
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


rows = []
for dname, core in defs.items():
    g, _ = pixel_neighbour_graph(lat[core], lon[core], radius_deg=0.15)
    n, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab)
    row = dict(definition=dname, pct_of_P95=100 * core.mean(), n_patches=n,
               pct_in_patches_ge100=100 * sizes[sizes >= 100].sum() / core.sum())
    for r in range(3):
        m = reg == r
        cm, rm = m & core, m & ~core
        row[f"{NAMES[r][:2]} %core"] = 100 * cm.sum() / m.sum()
        row[f"{NAMES[r][:2]} dist core/rest km"] = f"{np.median(dist_km[cm]):.0f}/{np.median(dist_km[rm]):.0f}"
        row[f"{NAMES[r][:2]} AUC UI_SST"] = auc(z["ui_sst_top3"][cm], z["ui_sst_top3"][rm])
        row[f"{NAMES[r][:2]} AUC logChl"] = auc(z["log_median"][cm], z["log_median"][rm])
    rows.append(row)
t = pd.DataFrame(rows).set_index("definition").T
pd.DataFrame(rows).to_csv("results/19_core_detection_P95.csv", index=False)
with pd.option_context("display.width", 250):
    print("=== P95: four core detections ===")
    print(t.to_string(float_format=lambda v: f"{v:.2f}"))

# stability: core sets on the pixels common to P90, P95 and P97.5 (= the P97.5 domain)
common = P["97.5"]["key"]
print(f"\n=== Stability on the {len(common)} pixels common to P90/P95/P97.5 ===")
srows = []
for dname, field in (("GMM core (11)", "gmm_core"), ("A two-level GMM", "core_A"), ("B Gi* hotspot", "core_B")):
    s = {}
    for p, zz in P.items():
        idx = pd.Series(np.arange(len(zz["key"])), index=zz["key"]).reindex(common).values
        s[p] = zz[field][idx].astype(bool)
    for a_, b_ in (("90", "95"), ("95", "97.5"), ("90", "97.5")):
        inter, uni = (s[a_] & s[b_]).sum(), (s[a_] | s[b_]).sum()
        srows.append(dict(definition=dname, pair=f"P{a_} vs P{b_}", core_pct_a=100 * s[a_].mean(),
                          core_pct_b=100 * s[b_].mean(), jaccard=inter / max(uni, 1),
                          agreement_pct=100 * (s[a_] == s[b_]).mean()))
stab = pd.DataFrame(srows)
stab.to_csv("results/19_core_stability.csv", index=False)
print(stab.round(2).to_string(index=False))
