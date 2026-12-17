#!/usr/bin/env python3
"""Collect every number of the master deck into presentaciones/master/data.json.

The master deck (build_master_deck.js) joins all results: the full-domain
threshold metrics (02–05), the seasonal clusters at P90 and P97.5 (08–09),
pixel trends (10), the alternative regionalisations and the method comparison
(11, 12, 15), the GMM core trends and the MODIS vs ESA-CCI drift (13, 14),
upwelling cores, SST and wind (17–20) and, as an annex, the notebook-16
regional series of every regionalisation at P90, P95 and P97.5.

Nothing is computed here except selecting rows, counting and the BH-FDR of
the area metrics (same family as notebook 05: all 30 metrics of
results/trend_significance.csv). The cluster and new-results parts are read
from the JSON files of the two older collectors, so run those first:

    python presentaciones/collect_cluster_data.py
    python presentaciones/collect_new_results.py
    python presentaciones/master/collect_master_data.py

Usage: from the repository root.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
P = ROOT / "presentaciones"
OUT = P / "master"
PCTS = ["90", "95", "97.5"]


def recs(df):
    return json.loads(df.to_json(orient="records"))


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


d = {"git_head": git("rev-parse", "--short", "HEAD"),
     "notebooks_uncommitted": git("status", "--porcelain", "notebooks") != ""}

# ---- 02–05: full-domain threshold metrics (B0), FDR over the 30 metrics as in notebook 05
t = pd.read_csv(R / "trend_significance.csv")
t["mk_q"] = multipletests(t["mk_p"], method="fdr_bh")[1]
d["area_trends"] = recs(t[["metric", "slope_pct_per_decade", "mk_p", "mk_q", "n"]])
ta = pd.read_csv(R / "threshold_area_metrics.csv")
d["thresholds"] = {p: float(ta[f"threshold_p{p}"].iloc[0]) for p in ["85", "90", "95", "97.5", "99"]}
d["area_years"] = [int(ta["year"].min()), int(ta["year"].max())]

# ---- 08–09: seasonal clusters (HDBSCAN-PCA, K-means)
cs = pd.read_csv(R / "cluster_summary_seasonal.csv")
d["cluster_summary"] = recs(cs)
d["cluster_trends_09"] = {}
for p in ["90", "97.5"]:
    for m in ["hdbscan", "kmeans"]:
        x = pd.read_csv(R / f"09_cluster_trends_{m}_P{p}.csv")
        d["cluster_trends_09"][f"{m}_P{p}"] = recs(x[["cluster", "metric", "n_years", "center_lat", "slope_per_decade",
                                                      "slope_pct_per_decade", "mk_p", "mk_q"]])
        x = pd.read_csv(R / f"09_cluster_metrics_{m}_P{p}.csv")
        d.setdefault("cluster_metrics_09", {})[f"{m}_P{p}"] = recs(x[(x.year >= 2003) & (x.year <= 2024)])
for p in PCTS:
    z = np.load(R / f"08_cluster_labels_P{p}.npz")
    d.setdefault("hdbscan_noise", {})[p] = dict(n=int((z["hdbscan_labels"] < 0).sum()),
                                                total=int(z["hdbscan_labels"].size),
                                                k=int(z["hdbscan_labels"].max() + 1))

# ---- 10: pixel trends
d["pixel_regions"] = recs(pd.read_csv(R / "10_pixel_trends_regions.csv"))
d["pixel_products"] = recs(pd.read_csv(R / "10_pixel_trends_product_comparison.csv"))

# ---- 11 / 12: GMM and Ward/SOM summaries
for name, f in [("gmm_k", "11_gmm_k_selection.csv"), ("gmm_summary", "11_gmm_summary.csv"),
                ("ward_summary", "12_ward_summary.csv"), ("ward_som_eval", "12_evaluation.csv")]:
    d[name] = recs(pd.read_csv(R / f))

# ---- 13 / 14: GMM core trends, MODIS vs ESA-CCI drift
d["core_trends_13"] = recs(pd.read_csv(R / "13_core_trends_P95.csv")[
    ["product", "region", "set", "metric", "n_years", "years", "slope_pct_per_decade", "mk_p", "mk_q"]])
d["drift_ratio"] = recs(pd.read_csv(R / "14_ratio_by_class.csv"))
d["drift_products"] = recs(pd.read_csv(R / "14_product_trends_by_class.csv"))

# ---- 15: same procedure for every regionalisation
d["method_trends"], d["method_counts"], d["method_regions"] = {}, {}, {}
for p in PCTS:
    d["method_regions"][p] = recs(pd.read_csv(R / f"15_method_regions_P{p}.csv"))
    x = pd.read_csv(R / f"15_method_trends_P{p}.csv")
    fam = x[x.in_family == True]  # noqa: E712
    d["method_counts"][p] = dict(methods=int(x.method.nunique()), tests=int(len(fam)),
                                 p05=int((fam.mk_p < 0.05).sum()), q05=int((fam.mk_q < 0.05).sum()))
    d["method_trends"][p] = recs(x[["method", "cluster", "regime", "metric", "n_years", "slope_pct_per_decade",
                                    "mk_p", "mk_q", "in_family"]])

# ---- 20: Chl × SST classes with 4 km MODIS SST
d["sst4km"] = {}
for p in PCTS:
    v = pd.read_csv(R / f"20_chlsst4km_vs_oisst_P{p}.csv")
    v = v[v.modis4km_class != "no SST"]
    same = v[v.oisst_class == v.modis4km_class].groupby("regime").n_pixels.sum()
    tot = v.groupby("regime").n_pixels.sum()
    d["sst4km"][p] = dict(
        classes=recs(pd.read_csv(R / f"20_chlsst4km_classes_P{p}.csv")),
        trends=recs(pd.read_csv(R / f"20_chlsst4km_trends_P{p}.csv")[
            ["regime", "class", "metric", "n_years", "years", "slope_pct_per_decade", "mk_p", "mk_q", "in_family"]]),
        discrimination=recs(pd.read_csv(R / f"20_chlsst4km_discrimination_P{p}.csv")),
        version=recs(pd.read_csv(R / f"20_chlsst4km_version_check_P{p}.csv")),
        cross_shore=recs(pd.read_csv(R / f"20_chlsst4km_cross_shore_P{p}.csv")),
        agreement_oisst=recs((100 * same / tot).rename("pct").reset_index()),
    )

# ---- 21: α_UI (angular upwelling intensification index), P95 regimes as in 17 and 20
pr = pd.read_csv(R / "21_alpha_ui_profile.csv")
pr["band"] = pd.cut(pr.up_lat, [10, 17, 21.5, 26, 32, 46],
                    labels=["10–17°N", "17–21,5°N", "21,5–26°N", "26–32°N", "32–46°N"])
prof = []
for per, g in pr.groupby("period", sort=False):
    bands = g.groupby("band", observed=True)[["alpha_oc1", "alpha_same_lat"]].median()
    prof.append(dict(period=per, n=len(g), m_oc1=g.m_oc1.iloc[0],
                     med_oc1=g.alpha_oc1.median(), med_same=g.alpha_same_lat.median(),
                     pos_oc1=100 * (g.alpha_oc1 > 0).mean(), pos_same=100 * (g.alpha_same_lat > 0).mean(),
                     sig_oc1=int((g.alpha_oc1.abs() > g.err_oc1).sum()),
                     sig_same=int((g.alpha_same_lat.abs() > g.err_same_lat).sum()),
                     err_oc1=g.err_oc1.median(), err_same=g.err_same_lat.median(),
                     bands=recs(bands.reset_index().astype({"band": str})),
                     points=recs(g[g.point.notna()][["point", "up_lat", "alpha_oc1", "err_oc1",
                                                     "alpha_same_lat", "err_same_lat"]])))
d["alpha_ui"] = dict(
    profile=prof,
    regimes=recs(pd.read_csv(R / "21_alpha_ui_regimes_P95.csv")),
    classes=recs(pd.read_csv(R / "21_alpha_ui_classes_P95.csv")),
    vs_chl=recs(pd.read_csv(R / "21_alpha_ui_vs_chl_trends_P95.csv")),
    products=recs(pd.read_csv(R / "21_alpha_ui_products_P95.csv")),
)

# ---- annex and cores/SST/wind: the JSON of the two older collectors
d["clusters16"] = {p: json.loads((P / "cluster_decks" / f"data_P{p}.json").read_text()) for p in PCTS}
d["new"] = json.loads((P / "new_results" / "data.json").read_text())

OUT.mkdir(exist_ok=True)
(OUT / "data.json").write_text(json.dumps(d, indent=1, ensure_ascii=False))
print(f"Wrote {OUT / 'data.json'} (git {d['git_head']}, notebooks uncommitted: {d['notebooks_uncommitted']})")
