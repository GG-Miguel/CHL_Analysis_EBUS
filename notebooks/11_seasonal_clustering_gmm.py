"""
# 11 — Seasonal-cycle clustering with harmonic smoothing + Gaussian mixture

Exploratory alternative to the HDBSCAN-PCA clusters of notebook 08, which
label 83–98 % of the pixels north of 21.5°N as noise at P85–P90 (the
seasonal-cycle space is a continuum without density gaps; DBCV ≈ 0).

Per percentile (pixels with long-term mean >= Pxx of the full valid field,
same selection as notebook 08):
1. 8-day climatological cycle per pixel (45 periods), log10, fitted with a mean
   + 3 annual harmonics on the valid periods only (fills empty periods instead
   of setting them to 0);
2. features = PCA of the z-scored smoothed cycle (shape / timing, 99 % of the
   variance) and, in a second variant, + the seasonal amplitude
   (log10 peak/trough of the smoothed cycle; z-scoring removes it);
3. Gaussian mixture (full covariance) for k = 2–8: BIC, silhouette; then the
   chosen k is fitted, every pixel gets a label and a posterior probability;
4. stability (GMM on 80 % subsamples, ARI vs full fit), agreement with the
   notebook-08 K-means labels and with K-means on the same features;
5. noise group to keep only upwelling cores: a pixel is noise if it is
   ambiguous (posterior < 0.8), atypical (log-density under the mixture below
   its 5th percentile) or spatially isolated (< 50 % of its neighbours share
   its label); the rest is the core. HDBSCAN on the same features is run for
   comparison, and the core is checked around the known upwelling capes.

Outputs
  results/11_gmm_labels_P{pct}.npz      labels/posteriors for both feature sets
  results/11_gmm_k_selection.csv        BIC, silhouette per k
  results/11_gmm_summary.csv            per cluster: size, lat, peak DOY, amplitude
  results/11_gmm_evaluation.csv         per run: stability, ARI, uncertain pixels
  results/11_gmm_noise.csv              core / noise fractions per cluster, HDBSCAN noise
  results/11_core_capes.csv             core fraction within CAPE_RADIUS_KM of each cape
  figures/P{pct}/11_*.png               PCA projection (amplitude), BIC, maps, cycles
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
import hdbscan
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari

from src.utils.config import DATA_DIR, MODISA_FILE, CLUSTER_PERCENTILES
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.models.clustering import (
    compute_seasonal_cycles, harmonic_smooth_cycles, seasonal_shape_features,
    gmm_select_k, cluster_seasonal_gmm, _silhouette,
    gmm_noise_flags, pixel_neighbour_graph, NOISE_CODES,
)
from src.visualization.cluster_plots import CLUSTER_COLORS
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)

N_HARMONICS = 3
MIN_VALID = 20            # valid 8-day periods needed for the harmonic fit
K_RANGE = range(2, 9)
AMPLITUDE_WEIGHT = 1.0    # weight of the amplitude column relative to PC1
UNCERTAIN = 0.8           # posterior below this = transition pixel
LOGLIK_PCT = 5.0          # atypical: log-density below this percentile
MIN_SAME = 0.5            # spatially isolated: share of neighbours with the same label
CAPE_RADIUS_KM = 100
CAPES = {  # main upwelling cells (approximate coastal positions)
    "Cape Ghir": (30.6, -9.9), "Cape Juby": (27.9, -12.9), "Cape Bojador": (26.1, -14.5),
    "Cape Barbas–Dakhla": (22.3, -16.7), "Cape Blanc": (20.8, -17.1),
    "Cape Timiris": (19.4, -16.5), "Cape Verde (Dakar)": (14.7, -17.5),
}
NOISE_COLORS = {1: "0.6", 2: "k", 3: "#c51b8a"}
N_SUB, SUB_FRAC = 5, 0.8  # stability subsamples
SEED = 0
EXTENT = [-25, -5, 10, 45]
_pct_env = os.environ.get("GMM_PERCENTILES")
PERCENTILES = [float(p) if "." in p else int(p) for p in _pct_env.split(",")] if _pct_env else CLUSTER_PERCENTILES
FEATURE_SETS = {"shape": 0.0, "shape+amp": AMPLITUDE_WEIGHT}


def choose_k(kdf: pd.DataFrame) -> int:
    """Elbow of the BIC curve: smallest k after which adding a component
    improves BIC by less than 10 % of the total improvement over K_RANGE.
    (BIC alone keeps decreasing with ~10^4 pixels and non-Gaussian clusters.)"""
    b = kdf.set_index("k")["bic"]
    total = b.iloc[0] - b.min()
    if total <= 0:
        return int(b.index[0])
    for k in b.index[:-1]:
        if b[k] - b[k + 1] < 0.10 * total:
            return int(k)
    return int(b.index[-1])


t_start = time.time()
ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl = ds["chl"]
lat, lon = ds.lat.values, ds.lon.values
p_min = min(PERCENTILES)
cyc_all, lat_all, lon_all, periods, ys_all, xs_all = compute_seasonal_cycles(chl, lat, lon, percentile=p_min)
clim = np.nanmean(chl.transpose("time", ...).values, axis=0)
clim_sel = clim[ys_all, xs_all]
valid_clim = clim[np.isfinite(clim)]
hs_all = harmonic_smooth_cycles(cyc_all, periods, n_harmonics=N_HARMONICS, min_valid=MIN_VALID)
print(f"Cycles for P{p_min}: {cyc_all.shape}; harmonic fit R² median "
      f"{np.nanmedian(hs_all['r2']):.2f} (P10 {np.nanpercentile(hs_all['r2'], 10):.2f}); "
      f"{np.isnan(hs_all['amplitude']).sum()} pixels with < {MIN_VALID} valid periods "
      f"({time.time() - t_start:.0f}s)")

doy = (periods - 0.5) * 8 - 0.5
ksel_rows, summ_rows, eval_rows, noise_rows, cape_rows = [], [], [], [], []

for pct in PERCENTILES:
    t0 = time.time()
    Path(f"figures/P{pct}").mkdir(parents=True, exist_ok=True)
    sel = (clim_sel >= np.percentile(valid_clim, pct)) & np.isfinite(hs_all["amplitude"])
    smooth = hs_all["smooth"][sel]
    amp = hs_all["amplitude"][sel]
    lat_s, lon_s = lat_all[sel], lon_all[sel]
    raw = cyc_all[sel]
    n = sel.sum()
    km08 = None
    f08 = Path(f"results/08_cluster_labels_P{pct}.npz")
    if f08.exists():
        z = np.load(f08)
        key08 = dict(zip(zip(z["ys_idx"], z["xs_idx"]), z["kmeans_labels"]))
        km08 = np.array([key08.get(k, -1) for k in zip(ys_all[sel], xs_all[sel])])
    graph, _ = pixel_neighbour_graph(lat_s, lon_s)
    print(f"\n=== P{pct}: {n} pixels ===")

    fig_b, ax_b = plt.subplots(figsize=(3.2, 2.2))
    runs = {}
    for fname, w in FEATURE_SETS.items():
        X, pca = seasonal_shape_features(smooth, amp if w > 0 else None, amplitude_weight=w)
        kdf = gmm_select_k(X, k_range=K_RANGE, seed=SEED)
        k = choose_k(kdf)
        kdf.insert(0, "features", fname)
        kdf.insert(0, "percentile", pct)
        ksel_rows.append(kdf.assign(chosen=lambda d: d["k"] == k))
        ax_b.plot(kdf["k"], (kdf["bic"] - kdf["bic"].min()) / (kdf["bic"].max() - kdf["bic"].min()),
                  "o-", ms=3, lw=0.8, label=f"{fname} (k={k})")
        labels, post, g = cluster_seasonal_gmm(X, k, seed=SEED)
        pmax = post.max(axis=1)
        # stability on subsamples
        rng = np.random.default_rng(SEED)
        stab = []
        for _ in range(N_SUB):
            idx = rng.choice(n, int(SUB_FRAC * n), replace=False)
            lab_s, _, _ = cluster_seasonal_gmm(X[idx], k, seed=SEED, n_init=2)
            stab.append(ari(labels[idx], lab_s))
        km_same = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
        ev = dict(percentile=pct, features=fname, n_pixels=n, n_features=X.shape[1],
                  pca_var_pc1_3=float(np.sum(pca.explained_variance_ratio_[:3])), k=k,
                  silhouette=_silhouette(X, labels, 10000, SEED),
                  stability_ari_mean=float(np.mean(stab)), stability_ari_min=float(np.min(stab)),
                  ari_vs_kmeans_same_features=ari(labels, km_same),
                  ari_vs_08_kmeans=ari(labels[km08 >= 0], km08[km08 >= 0]) if km08 is not None else np.nan,
                  pct_uncertain=100 * float(np.mean(pmax < UNCERTAIN)),
                  pct_north_uncertain=100 * float(np.mean(pmax[lat_s >= 21.5] < UNCERTAIN)) if (lat_s >= 21.5).any() else np.nan)
        eval_rows.append(ev)
        print(f"  [{fname}] dims={X.shape[1]} k={k} sil={ev['silhouette']:.2f} "
              f"stability ARI={ev['stability_ari_mean']:.2f} (min {ev['stability_ari_min']:.2f}) "
              f"ARI vs 08 K-means={ev['ari_vs_08_kmeans']:.2f} uncertain={ev['pct_uncertain']:.0f} %")
        for c in range(k):
            m = labels == c
            mc = np.nanmean(raw[m], axis=0)
            summ_rows.append(dict(percentile=pct, features=fname, cluster=c, n=int(m.sum()),
                                  lat_mean=float(lat_s[m].mean()), lat_p10=float(np.percentile(lat_s[m], 10)),
                                  lat_p90=float(np.percentile(lat_s[m], 90)),
                                  peak_doy=float(doy[np.nanargmax(mc)]), peak_chl=float(np.nanmax(mc)),
                                  trough_chl=float(np.nanmin(mc)),
                                  amp_log10_median=float(np.median(amp[m])),
                                  pct_uncertain=100 * float(np.mean(pmax[m] < UNCERTAIN))))
        # --- noise group / upwelling cores ---
        codes, thr = gmm_noise_flags(g, X, post, labels, graph=graph, min_posterior=UNCERTAIN,
                                     loglik_pct=LOGLIK_PCT, min_same_neighbours=MIN_SAME)
        hdb = hdbscan.HDBSCAN(min_cluster_size=max(20, int(0.02 * n)), min_samples=25,
                              cluster_selection_method="eom").fit(X)
        north = lat_s >= 21.5
        nrow = dict(percentile=pct, features=fname, k=k, cluster="all", n=n,
                    **{f"pct_{v.replace(' ', '_')}": 100 * float(np.mean(codes == c)) for c, v in NOISE_CODES.items()},
                    pct_noise_north=100 * float(np.mean(codes[north] > 0)) if north.any() else np.nan,
                    hdbscan_k=int(len(set(hdb.labels_[hdb.labels_ >= 0]))),
                    hdbscan_pct_noise=100 * float(np.mean(hdb.labels_ < 0)),
                    hdbscan_pct_noise_north=100 * float(np.mean(hdb.labels_[north] < 0)) if north.any() else np.nan,
                    hdbscan_ari_vs_gmm=ari(labels[hdb.labels_ >= 0], hdb.labels_[hdb.labels_ >= 0]))
        noise_rows.append(nrow)
        for c in range(k):
            m = labels == c
            noise_rows.append(dict(percentile=pct, features=fname, k=k, cluster=c, n=int(m.sum()),
                                   **{f"pct_{v.replace(' ', '_')}": 100 * float(np.mean(codes[m] == cc))
                                      for cc, v in NOISE_CODES.items()}))
        coslat = np.cos(np.deg2rad(lat_s))
        for cape, (clat, clon) in CAPES.items():
            dkm = 111.2 * np.hypot(lat_s - clat, (lon_s - clon) * coslat)
            near = dkm <= CAPE_RADIUS_KM
            if not near.any():
                cape_rows.append(dict(percentile=pct, features=fname, cape=cape, n_pixels=0))
                continue
            core_near = near & (codes == 0)
            dom = np.bincount(labels[core_near], minlength=k) if core_near.any() else np.zeros(k, int)
            cape_rows.append(dict(percentile=pct, features=fname, cape=cape, n_pixels=int(near.sum()),
                                  pct_core=100 * float(core_near.sum() / near.sum()),
                                  dominant_cluster=int(dom.argmax()) if dom.sum() else -1,
                                  pct_core_in_dominant=100 * float(dom.max() / dom.sum()) if dom.sum() else np.nan))
        print(f"    noise: ambiguous {nrow['pct_ambiguous']:.1f} %, atypical {nrow['pct_atypical']:.1f} %, "
              f"isolated {nrow['pct_spatially_isolated']:.1f} % -> core {nrow['pct_core']:.1f} % "
              f"(north noise {nrow['pct_noise_north']:.1f} %); HDBSCAN same features: k={nrow['hdbscan_k']}, "
              f"noise {nrow['hdbscan_pct_noise']:.0f} % (north {nrow['hdbscan_pct_noise_north']:.0f} %)")

        fig = plt.figure(figsize=(DOUBLE_COL_WIDTH * 0.6, 3.8))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        _add_map_basics(ax, extent=EXTENT)
        for c in range(k):
            m = (labels == c) & (codes == 0)
            ax.scatter(lon_s[m], lat_s[m], s=0.3, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                       transform=ccrs.PlateCarree(), rasterized=True, label=f"C{c} core")
        for cc, col in NOISE_COLORS.items():
            m = codes == cc
            ax.scatter(lon_s[m], lat_s[m], s=0.6, color=col, transform=ccrs.PlateCarree(),
                       rasterized=True, label=f"noise: {NOISE_CODES[cc]}")
        for cape, (clat, clon) in CAPES.items():
            ax.plot(clon, clat, marker="^", ms=3, color="k", transform=ccrs.PlateCarree())
            ax.text(clon + 0.4, clat, cape, fontsize=4, transform=ccrs.PlateCarree(), va="center")
        ax.legend(frameon=False, fontsize=4.5, markerscale=6, loc="lower left")
        ax.set_title(f"GMM {fname}, P{pct}, k = {k}: cores ({nrow['pct_core']:.0f} %) and noise", fontsize=6)
        save_nature(fig, f"figures/P{pct}/11_gmm_cores_{fname.replace('+', '_')}_P{pct}.png")
        plt.close(fig)

        runs[fname] = dict(X=X, labels=labels, post=post, k=k, codes=codes)

        # --- figures: PCA projection, map, cycles ---
        fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH * 0.75, 2.6))
        sub = np.random.default_rng(1).choice(n, min(n, 15000), replace=False)
        sc = axes[0].scatter(X[sub, 0], X[sub, 1], c=amp[sub], s=0.6, cmap="viridis", rasterized=True)
        cb = fig.colorbar(sc, ax=axes[0], shrink=0.8)
        cb.set_label("Seasonal amplitude\nlog10(peak / trough)", fontsize=5.5)
        cb.ax.tick_params(labelsize=5)
        axes[0].set_title("PC1–PC2 of cycle shape, coloured by amplitude", fontsize=6)
        for c in range(k):
            m = labels[sub] == c
            axes[1].scatter(X[sub][m, 0], X[sub][m, 1], s=0.6, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                            alpha=np.clip(post[sub][m].max(axis=1), 0.15, 1), rasterized=True, label=f"C{c}")
        axes[1].set_title(f"GMM {fname}, k = {k} (faded: low posterior)", fontsize=6)
        axes[1].legend(frameon=False, fontsize=5, markerscale=6)
        for ax in axes:
            ax.set_xlabel("PC1", fontsize=6); ax.set_ylabel("PC2", fontsize=6); ax.tick_params(labelsize=5)
        plt.tight_layout()
        save_nature(fig, f"figures/P{pct}/11_pca_projection_{fname.replace('+', '_')}_P{pct}.png")
        plt.close(fig)

        fig = plt.figure(figsize=(DOUBLE_COL_WIDTH * 0.75, 3.6))
        ax = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
        _add_map_basics(ax, extent=EXTENT)
        for c in range(k):
            m = labels == c
            ax.scatter(lon_s[m & (pmax >= UNCERTAIN)], lat_s[m & (pmax >= UNCERTAIN)], s=0.3,
                       color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)], transform=ccrs.PlateCarree(),
                       rasterized=True, label=f"C{c}")
        unc = pmax < UNCERTAIN
        ax.scatter(lon_s[unc], lat_s[unc], s=0.3, color="0.55", transform=ccrs.PlateCarree(),
                   rasterized=True, label=f"posterior < {UNCERTAIN}")
        ax.legend(frameon=False, fontsize=5, markerscale=8, loc="lower left")
        ax.set_title(f"GMM {fname}, P{pct}, k = {k}", fontsize=6)
        ax2 = fig.add_subplot(1, 2, 2)
        for c in range(k):
            m = labels == c
            mc = np.nanmean(raw[m], axis=0)
            q25, q75 = np.nanpercentile(raw[m], [25, 75], axis=0)
            col = CLUSTER_COLORS[c % len(CLUSTER_COLORS)]
            ax2.plot(doy, mc, color=col, lw=1, label=f"C{c} n={m.sum()}, {lat_s[m].mean():.1f}°N")
            ax2.fill_between(doy, q25, q75, color=col, alpha=0.15, lw=0)
        ax2.set_xlabel("Day of year", fontsize=6); ax2.set_ylabel("Chl-a (mg m⁻³)", fontsize=6)
        ax2.set_title("Mean cycle (band: IQR)", fontsize=6)
        ax2.legend(frameon=False, fontsize=5); ax2.tick_params(labelsize=5)
        plt.tight_layout()
        save_nature(fig, f"figures/P{pct}/11_gmm_map_cycles_{fname.replace('+', '_')}_P{pct}.png")
        plt.close(fig)

    ax_b.set_xlabel("k", fontsize=6); ax_b.set_ylabel("BIC (scaled 0–1)", fontsize=6)
    ax_b.set_title(f"GMM model selection, P{pct}", fontsize=6.5)
    ax_b.legend(frameon=False, fontsize=5); ax_b.tick_params(labelsize=5)
    plt.tight_layout()
    save_nature(fig_b, f"figures/P{pct}/11_gmm_bic_P{pct}.png")
    plt.close(fig_b)

    a_s, a_a = runs["shape"]["labels"], runs["shape+amp"]["labels"]
    print(f"  ARI shape vs shape+amp: {ari(a_s, a_a):.2f}")
    np.savez(f"results/11_gmm_labels_P{pct}.npz",
             labels_shape=a_s, post_shape=runs["shape"]["post"],
             labels_shape_amp=a_a, post_shape_amp=runs["shape+amp"]["post"],
             noise_shape=runs["shape"]["codes"], noise_shape_amp=runs["shape+amp"]["codes"],
             amplitude_log10=amp, lat_sel=lat_s, lon_sel=lon_s,
             ys_idx=ys_all[sel], xs_idx=xs_all[sel], periods=periods)
    print(f"  done in {time.time() - t0:.0f}s")

pd.concat(ksel_rows).to_csv("results/11_gmm_k_selection.csv", index=False)
noise_df = pd.DataFrame(noise_rows); noise_df.to_csv("results/11_gmm_noise.csv", index=False)
cape_df = pd.DataFrame(cape_rows); cape_df.to_csv("results/11_core_capes.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print("\n=== Noise / core (all clusters) ===")
    print(noise_df[noise_df["cluster"] == "all"].round(1).to_string(index=False))
    print("\n=== Core around capes (shape+amp) ===")
    print(cape_df[cape_df["features"] == "shape+amp"].round(1).to_string(index=False))
summ = pd.DataFrame(summ_rows); summ.to_csv("results/11_gmm_summary.csv", index=False)
ev = pd.DataFrame(eval_rows); ev.to_csv("results/11_gmm_evaluation.csv", index=False)
with pd.option_context("display.width", 250):
    print("\n=== Evaluation ===")
    print(ev.round(2).to_string(index=False))
    print("\n=== Clusters ===")
    print(summ.round(2).to_string(index=False))
print(f"\nStep 11 complete in {time.time() - t_start:.0f}s")
