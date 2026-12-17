"""Collect the notebook-16 outputs of every clustering variant into one JSON
per percentile for build_cluster_decks.js. Every number on the slides comes
from these CSV files; nothing is typed by hand.

Usage (repository root): ~/miniconda3/bin/python presentaciones/collect_cluster_data.py
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PCTS = ["90", "95", "97.5"]
VARIANTS = [  # (source, k for Ward, title, labels file pattern, notebook, description)
    ("hdbscan", None, "HDBSCAN-PCA", "results/08_cluster_labels_P{p}.npz", "notebooks/08_seasonal_clustering.py",
     "3 PCs of the z-scored 8-day seasonal cycles; leaf selection, min_cluster_size 500, min_samples 100; "
     "label −1 = noise"),
    ("gmm_shape_amp", None, "GMM, shape + amplitude (all pixels)", "results/11_gmm_labels_P{p}.npz",
     "notebooks/11_seasonal_clustering_gmm.py",
     "Gaussian mixture on PCA of the harmonic-smoothed cycle + seasonal amplitude; k from the BIC elbow"),
    ("gmm_core", None, "GMM, shape + amplitude (cores; noise group apart)", "results/11_gmm_labels_P{p}.npz",
     "notebooks/11_seasonal_clustering_gmm.py",
     "Same GMM; noise = ambiguous (posterior < 0.8), atypical (log-density < 5th pct) or spatially isolated"),
    ("som_cycle", None, "SOM 4×5 → 3 groups, seasonal cycle", "results/12_ward_som_P{p}.npz",
     "notebooks/12_ward_som_regions.py", "Batch SOM on the log10 8-day cycle; 20 nodes grouped into 3 with Ward"),
    ("som_shape_amp", None, "SOM 4×5 → 3 groups, shape + amplitude", "results/12_ward_som_P{p}.npz",
     "notebooks/12_ward_som_regions.py", "Batch SOM on the notebook-11 features; 20 nodes grouped into 3 with Ward"),
    ("ward_cycle", 3, "Spatial Ward k = 3, seasonal cycle", "results/12_ward_som_P{p}.npz",
     "notebooks/12_ward_som_regions.py", "Ward linkage restricted to neighbouring pixels; log10 8-day cycle"),
    ("ward_cycle", 4, "Spatial Ward k = 4, seasonal cycle", "results/12_ward_som_P{p}.npz",
     "notebooks/12_ward_som_regions.py", "Ward linkage restricted to neighbouring pixels; log10 8-day cycle"),
    ("ward_shape_amp", 3, "Spatial Ward k = 3, shape + amplitude", "results/12_ward_som_P{p}.npz",
     "notebooks/12_ward_som_regions.py", "Ward linkage restricted to neighbouring pixels; notebook-11 features"),
    ("ward_shape_amp", 4, "Spatial Ward k = 4, shape + amplitude", "results/12_ward_som_P{p}.npz",
     "notebooks/12_ward_som_regions.py", "Ward linkage restricted to neighbouring pixels; notebook-11 features"),
]
METRICS = ["annual_mean", "peak_mean", "background_mean", "seasonal_amplitude"]

head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "notebooks/16_region_timeseries.py"],
                       capture_output=True, text=True).stdout.strip()
Path("presentaciones/cluster_decks").mkdir(parents=True, exist_ok=True)

for p in PCTS:
    out = dict(percentile=p, git_head=head, nb16_modified=bool(dirty), variants=[])
    for src, k, title, lab_file, nb, desc in VARIANTS:
        lab_file = lab_file.format(p=p)
        z = np.load(lab_file)
        if src == "hdbscan":
            lab = z["hdbscan_labels"]
        elif src.startswith("gmm"):
            lab = z["labels_shape_amp"].copy()
            if src == "gmm_core":
                lab[z["noise_shape_amp"] > 0] = -1
        elif src.startswith("som"):
            lab = z[f"som_group_{src.split('_', 1)[1]}"]
        else:
            lab = z[f"ward_{src.split('_', 1)[1]}"][list(z["k_values"]).index(k)]
        kk = int(lab.max() + 1)
        tag = f"{src}_k{kk}_P{p}"
        trf, rgf = f"results/16_trends_{tag}.csv", f"results/16_regions_{tag}.csv"
        fig = f"figures/P{p}/16_timeseries_{tag}.png"
        for f in (trf, rgf, fig):
            assert Path(f).exists(), f
        tr, rg = pd.read_csv(trf), pd.read_csv(rgf)
        rows = []
        for _, r in rg.iterrows():
            t = tr[tr["region"] == r["region"]].set_index("metric")
            row = dict(region=r["region"], n_pixels=int(r["n_pixels"]), lat_mean=round(float(r["lat_mean"]), 1),
                       lat_p10=round(float(r["lat_p10"])), lat_p90=round(float(r["lat_p90"])),
                       peak_month=int(r["peak_month"]),
                       n_years=int(t.loc["annual_mean", "n_years"]), years=str(t.loc["annual_mean", "years"]))
            for m in METRICS:
                q = t.loc[m, "mk_q"]
                row[m] = dict(pct=round(float(t.loc[m, "slope_pct_per_decade"]), 1),
                              p=round(float(t.loc[m, "mk_p"]), 3),
                              q=None if pd.isna(q) else round(float(q), 3))
            rows.append(row)
        out["variants"].append(dict(source=src, k=kk, title=title, labels_file=lab_file, notebook=nb,
                                    description=desc, n_pixels_total=int(lab.size),
                                    n_noise=int((lab < 0).sum()), trends_csv=trf, regions_csv=rgf,
                                    figure=fig, regions=rows))
    path = f"presentaciones/cluster_decks/data_P{p}.json"
    Path(path).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("wrote", path, len(out["variants"]), "variants")
