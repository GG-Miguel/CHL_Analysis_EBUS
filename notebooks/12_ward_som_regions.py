"""
# 12 — Spatially constrained Ward and self-organizing maps (SOM)

Two exploratory regionalisations of the seasonal Chl cycle, run on the same
pixels as notebooks 08/11 (long-term mean >= Pxx of the full valid field):

* **Spatial Ward**: Ward linkage that may only merge neighbouring pixels
  (graph of pixels closer than ~1.5 pixel widths, in lat / lon·cos(lat)), so
  every region is a connected patch. The tree is cut at k = 2–6.
* **SOM**: 4 × 5 batch self-organizing map; neighbouring nodes have similar
  cycles, so the map shows gradual changes (e.g. the south→north shift of the
  bloom) instead of hard boundaries. The 20 nodes are then grouped with Ward
  into 3 regions (two-level SOM, Vesanto & Alhoniemi 2000) for comparison.

Feature sets:
  cycle      the seasonal cycle itself: 45 values of the log10 8-day
             climatology (observed values; empty periods filled by the
             harmonic fit of notebook 11). Level, amplitude and timing together.
  shape+amp  as notebook 11: PCA of the z-scored harmonic-smoothed cycle
             (timing) + seasonal amplitude log10(peak/trough).

Compared with the GMM (notebook 11, shape+amp) and notebook-08 K-means.

Env GMM_PERCENTILES-like selection: WARD_SOM_PERCENTILES (default 90,95,97.5).

Outputs
  results/12_ward_som_P{pct}.npz, results/12_ward_summary.csv,
  results/12_som_nodes.csv, results/12_evaluation.csv
  figures/P{pct}/12_ward_{features}_P{pct}.png, 12_som_{features}_P{pct}.png,
  figures/P{pct}/12_ward_k4_P{pct}.png (k = 4 maps and cycles, both feature sets)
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
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score as ari

from src.utils.config import DATA_DIR, MODISA_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.models.clustering import (
    compute_seasonal_cycles, harmonic_smooth_cycles, seasonal_shape_features,
    spatial_ward, pixel_neighbour_graph, _silhouette,
)
from src.models.som import BatchSOM
from src.visualization.cluster_plots import CLUSTER_COLORS
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)

K_VALUES = (2, 3, 4, 5, 6)
K_DETAIL = 4          # extra figure: at k = 4 the south splits across the shelf and
                      # a Cape Blanc–Timiris region with a June peak appears
K_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
SOM_ROWS, SOM_COLS, SOM_EPOCHS = 4, 5, 40
SOM_GROUPS = 3
EXTENT = [-25, -5, 10, 45]
_env = os.environ.get("WARD_SOM_PERCENTILES")
PERCENTILES = [float(p) if "." in p else int(p) for p in _env.split(",")] if _env else [90, 95, 97.5]


def som_colors(rows, cols):
    """2-D colour per SOM node: bilinear blend of four corner colours."""
    c = {"tl": np.array([0.13, 0.40, 0.75]), "tr": np.array([0.85, 0.20, 0.20]),
         "bl": np.array([0.20, 0.65, 0.35]), "br": np.array([0.95, 0.75, 0.15])}
    out = []
    for r in range(rows):
        for q in range(cols):
            a, b = r / max(rows - 1, 1), q / max(cols - 1, 1)
            out.append((1 - a) * ((1 - b) * c["tl"] + b * c["tr"]) + a * ((1 - b) * c["bl"] + b * c["br"]))
    return np.array(out)


def plot_ward_k(wards, k, lat_s, lon_s, raw, doy, pct, path):
    """Maps and geometric-mean cycles (IQR band) of the Ward regions at one k,
    for each feature set."""
    fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, 4.3))
    extent = EXTENT if lat_s.max() > 38 else [-21, -8, 10, 38]
    for j, (fname, lab) in enumerate(wards.items()):
        ax = fig.add_subplot(1, 2 * len(wards), 2 * j + 1, projection=ccrs.PlateCarree())
        _add_map_basics(ax, extent=extent)
        for c in range(k):
            m = lab == c
            ax.scatter(lon_s[m], lat_s[m], s=0.35 if len(lab) > 10000 else 0.8, color=K_COLORS[c],
                       transform=ccrs.PlateCarree(), rasterized=True)
        ax.set_title({"shape+amp": "shape + amplitude", "cycle": "seasonal cycle only"}.get(fname, fname), fontsize=6.5)
        a2 = fig.add_subplot(1, 2 * len(wards), 2 * j + 2)
        for c in range(k):
            m = lab == c
            lg = np.log10(raw[m])
            q1, q3 = 10 ** np.nanpercentile(lg, [25, 75], axis=0)
            a2.plot(doy, 10 ** np.nanmean(lg, axis=0), color=K_COLORS[c], lw=1,
                    label=f"C{c} {lat_s[m].mean():.1f}°N, n={m.sum()}")
            a2.fill_between(doy, q1, q3, color=K_COLORS[c], alpha=0.12, lw=0)
        a2.set_yscale("log"); a2.set_xlabel("Day of year", fontsize=6); a2.tick_params(labelsize=5)
        a2.set_ylabel("Chl-a (mg m⁻³, geometric mean; band IQR)", fontsize=5.5)
        a2.legend(frameon=False, fontsize=4.5, loc="lower left")
    fig.suptitle(f"Spatially constrained Ward, k = {k} — P{pct} ({len(lat_s)} pixels)", fontsize=7.5, y=1.02)
    plt.tight_layout()
    save_nature(fig, path)
    plt.close(fig)


def describe(labels, lat_s, raw, doy):
    rows = []
    for c in np.unique(labels):
        m = labels == c
        mc = np.nanmean(raw[m], axis=0)
        rows.append(dict(cluster=int(c), n=int(m.sum()), lat_mean=float(lat_s[m].mean()),
                         lat_p10=float(np.percentile(lat_s[m], 10)), lat_p90=float(np.percentile(lat_s[m], 90)),
                         peak_doy=float(doy[np.nanargmax(mc)]), peak_chl=float(np.nanmax(mc)),
                         trough_chl=float(np.nanmin(mc))))
    return rows


def n_patches(labels, graph):
    """Connected patches per region in the pixel neighbour graph."""
    out = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        out.append(connected_components(graph[idx][:, idx], directed=False)[0])
    return out


t_start = time.time()
ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl = ds["chl"]
p_min = min(PERCENTILES)
cyc_all, lat_all, lon_all, periods, ys_all, xs_all = compute_seasonal_cycles(chl, ds.lat.values, ds.lon.values, percentile=p_min)
clim = np.nanmean(chl.transpose("time", ...).values, axis=0)
clim_sel = clim[ys_all, xs_all]
valid_clim = clim[np.isfinite(clim)]
hs = harmonic_smooth_cycles(cyc_all, periods)
with np.errstate(divide="ignore", invalid="ignore"):
    log_obs = np.where(cyc_all > 0, np.log10(cyc_all), np.nan)
cycle_feat_all = np.where(np.isfinite(log_obs), log_obs, hs["smooth"])  # observed, gaps from fit
doy = (periods - 0.5) * 8 - 0.5
print(f"Cycles P{p_min}: {cyc_all.shape} ({time.time() - t_start:.0f}s)")

ward_rows, node_rows, eval_rows = [], [], []
colors_som = som_colors(SOM_ROWS, SOM_COLS)

for pct in PERCENTILES:
    t0 = time.time()
    Path(f"figures/P{pct}").mkdir(parents=True, exist_ok=True)
    sel = (clim_sel >= np.percentile(valid_clim, pct)) & np.isfinite(hs["amplitude"])
    lat_s, lon_s, raw = lat_all[sel], lon_all[sel], cyc_all[sel]
    n = int(sel.sum())
    keys = list(zip(ys_all[sel], xs_all[sel]))
    refs = {}
    f11 = Path(f"results/11_gmm_labels_P{pct}.npz")
    if f11.exists():
        z = np.load(f11)
        d = dict(zip(zip(z["ys_idx"], z["xs_idx"]), z["labels_shape_amp"]))
        refs["GMM (11)"] = np.array([d.get(k, -1) for k in keys])
    f08 = Path(f"results/08_cluster_labels_P{pct}.npz")
    if f08.exists():
        z = np.load(f08)
        d = dict(zip(zip(z["ys_idx"], z["xs_idx"]), z["kmeans_labels"]))
        refs["K-means (08)"] = np.array([d.get(k, -1) for k in keys])
    graph, n_comp = pixel_neighbour_graph(lat_s, lon_s)
    print(f"\n=== P{pct}: {n} pixels, neighbour graph with {n_comp} connected components ===")

    feats = {
        "cycle": cycle_feat_all[sel],
        "shape+amp": seasonal_shape_features(hs["smooth"][sel], hs["amplitude"][sel], amplitude_weight=1.0)[0],
    }
    saved = {}
    for fname, X in feats.items():
        tag = fname.replace("+", "_")
        # ---------------- spatial Ward ----------------
        tw = time.time()
        wl, info = spatial_ward(X, lat_s, lon_s, k_values=K_VALUES)
        for k, lab in wl.items():
            ev = dict(percentile=pct, features=fname, method="spatial Ward", k=k, n_pixels=n,
                      silhouette=_silhouette(X, lab, 10000, 0),
                      patches_per_region=n_patches(lab, graph))
            for rname, r in refs.items():
                ok = r >= 0
                ev[f"ARI vs {rname}"] = ari(lab[ok], r[ok])
            eval_rows.append(ev)
            for row in describe(lab, lat_s, raw, doy):
                ward_rows.append(dict(percentile=pct, features=fname, k=k, **row))
        saved[f"ward_{tag}"] = np.stack([wl[k] for k in K_VALUES])
        e3 = [e for e in eval_rows if e["percentile"] == pct and e["features"] == fname and e["k"] == 3][0]
        print(f"  [{fname}] Ward ({time.time() - tw:.0f}s): k=3 sil={e3['silhouette']:.2f} "
              + " ".join(f"{k}={v:.2f}" for k, v in e3.items() if k.startswith("ARI"))
              + f"; patches per region {e3['patches_per_region']}; top merge heights "
              + ", ".join(f"{h:.0f}" for h in info["merge_heights"][:6]))

        fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, 3.8))
        for i, k in enumerate((2, 3, 4)):
            ax = fig.add_subplot(1, 4, i + 1, projection=ccrs.PlateCarree())
            _add_map_basics(ax, extent=EXTENT)
            for c in range(k):
                m = wl[k] == c
                ax.scatter(lon_s[m], lat_s[m], s=0.3, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                           transform=ccrs.PlateCarree(), rasterized=True)
            ax.set_title(f"k = {k}", fontsize=6)
        ax = fig.add_subplot(1, 4, 4)
        for c in range(3):
            m = wl[3] == c
            ax.plot(doy, 10 ** np.nanmean(np.log10(raw[m]), axis=0), color=CLUSTER_COLORS[c],
                    lw=1, label=f"C{c} {lat_s[m].mean():.1f}°N n={m.sum()}")
        ax.set_yscale("log"); ax.set_xlabel("Day of year", fontsize=6)
        ax.set_ylabel("Chl-a (mg m⁻³, geometric mean)", fontsize=6)
        ax.set_title("k = 3 cycles", fontsize=6); ax.legend(frameon=False, fontsize=4.5); ax.tick_params(labelsize=5)
        fig.suptitle(f"Spatially constrained Ward — {fname} features — P{pct}", fontsize=7, y=1.0)
        plt.tight_layout()
        save_nature(fig, f"figures/P{pct}/12_ward_{tag}_P{pct}.png")
        plt.close(fig)

        # ---------------- SOM ----------------
        ts = time.time()
        som = BatchSOM(rows=SOM_ROWS, cols=SOM_COLS, epochs=SOM_EPOCHS).fit(X)
        node = som.labels_
        qe, te = som.quantization_error(X), som.topographic_error(X)
        grp_node = AgglomerativeClustering(n_clusters=SOM_GROUPS, linkage="ward").fit_predict(som.weights_)
        grp = grp_node[node]
        order = np.argsort([lat_s[grp == g].mean() if (grp == g).any() else np.inf for g in range(SOM_GROUPS)])
        remap = np.empty_like(order); remap[order] = np.arange(SOM_GROUPS)
        grp, grp_node = remap[grp], remap[grp_node]
        ev = dict(percentile=pct, features=fname, method=f"SOM {SOM_ROWS}x{SOM_COLS} -> Ward", k=SOM_GROUPS,
                  n_pixels=n, silhouette=_silhouette(X, grp, 10000, 0),
                  patches_per_region=n_patches(grp, graph), som_quantization_error=qe,
                  som_topographic_error=te, som_empty_nodes=int(SOM_ROWS * SOM_COLS - len(np.unique(node))))
        for rname, r in refs.items():
            ok = r >= 0
            ev[f"ARI vs {rname}"] = ari(grp[ok], r[ok])
        ev["ARI vs spatial Ward k=3"] = ari(grp, wl[3])
        eval_rows.append(ev)
        for j in range(SOM_ROWS * SOM_COLS):
            m = node == j
            if not m.any():
                continue
            mc = 10 ** np.nanmean(np.log10(raw[m]), axis=0)
            node_rows.append(dict(percentile=pct, features=fname, node=j, row=j // SOM_COLS, col=j % SOM_COLS,
                                  group=int(grp_node[j]), n=int(m.sum()), lat_mean=float(lat_s[m].mean()),
                                  peak_doy=float(doy[np.nanargmax(mc)]),
                                  amp_log10=float(np.log10(mc.max() / mc.min()))))
        saved[f"som_node_{tag}"] = node
        saved[f"som_group_{tag}"] = grp
        print(f"  [{fname}] SOM ({time.time() - ts:.0f}s): QE={qe:.2f} TE={te:.2f}; 3 groups sil={ev['silhouette']:.2f} "
              + " ".join(f"{k}={v:.2f}" for k, v in ev.items() if k.startswith("ARI")))

        fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, 4.0))
        ax = fig.add_subplot(1, 3, 1, projection=ccrs.PlateCarree())
        _add_map_basics(ax, extent=EXTENT)
        ax.scatter(lon_s, lat_s, s=0.3, c=colors_som[node], transform=ccrs.PlateCarree(), rasterized=True)
        ax.set_title(f"SOM node (colour = position\non the {SOM_ROWS}×{SOM_COLS} map)", fontsize=6)
        ax = fig.add_subplot(1, 3, 2, projection=ccrs.PlateCarree())
        _add_map_basics(ax, extent=EXTENT)
        for g in range(SOM_GROUPS):
            m = grp == g
            ax.scatter(lon_s[m], lat_s[m], s=0.3, color=CLUSTER_COLORS[g], transform=ccrs.PlateCarree(),
                       rasterized=True)
        ax.set_title(f"Nodes grouped into {SOM_GROUPS} (Ward)", fontsize=6)
        gs = fig.add_gridspec(SOM_ROWS, SOM_COLS, left=0.68, right=0.99, top=0.84, bottom=0.12, wspace=0.08, hspace=0.12)
        ymin, ymax = np.nanpercentile(raw, 2), np.nanpercentile(raw, 98)
        for j in range(SOM_ROWS * SOM_COLS):
            a = fig.add_subplot(gs[j // SOM_COLS, j % SOM_COLS])
            m = node == j
            if m.any():
                a.plot(doy, 10 ** np.nanmean(np.log10(raw[m]), axis=0), color=colors_som[j], lw=0.9)
                a.text(0.03, 0.95, f"{m.sum()}\n{lat_s[m].mean():.0f}°N", transform=a.transAxes,
                       fontsize=3.8, va="top")
                for sp in a.spines.values():
                    sp.set_edgecolor(CLUSTER_COLORS[grp_node[j]]); sp.set_linewidth(1.0)
            a.set_yscale("log"); a.set_ylim(max(ymin, 0.05), ymax)
            a.set_xticks([]); a.set_yticks([])
        fig.text(0.835, 0.87, "Node cycles (log scale, Jan→Dec);\nframe colour = group", ha="center", fontsize=5.5)
        fig.suptitle(f"Self-organizing map — {fname} features — P{pct} "
                     f"(QE {qe:.2f}, topographic error {te:.2f})", fontsize=7, y=1.04)
        save_nature(fig, f"figures/P{pct}/12_som_{tag}_P{pct}.png")
        plt.close(fig)

    kd = list(K_VALUES).index(K_DETAIL)
    plot_ward_k({f: saved[f"ward_{f.replace('+', '_')}"][kd] for f in feats}, K_DETAIL,
                lat_s, lon_s, raw, doy, pct, f"figures/P{pct}/12_ward_k{K_DETAIL}_P{pct}.png")
    np.savez(f"results/12_ward_som_P{pct}.npz", k_values=np.array(K_VALUES), lat_sel=lat_s, lon_sel=lon_s,
             ys_idx=ys_all[sel], xs_idx=xs_all[sel], **saved)
    print(f"  done in {time.time() - t0:.0f}s")

pd.DataFrame(ward_rows).to_csv("results/12_ward_summary.csv", index=False)
pd.DataFrame(node_rows).to_csv("results/12_som_nodes.csv", index=False)
ev = pd.DataFrame(eval_rows)
ev.to_csv("results/12_evaluation.csv", index=False)
with pd.option_context("display.width", 260, "display.max_columns", 30):
    print("\n=== Evaluation ===")
    print(ev.round(2).to_string(index=False))
print(f"\nStep 12 complete in {time.time() - t_start:.0f}s")
