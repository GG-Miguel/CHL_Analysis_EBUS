#!/usr/bin/env python3
"""Collect every number of the new-results deck (notebooks 17, 18, 19, 22) from the
result CSVs into presentaciones/new_results/data.json. Nothing is computed here
except selecting rows and columns.

Usage (from the repository root): python presentaciones/collect_new_results.py
"""
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
WIND = Path("/data/mgg/InSitu/IEM_ASOS")
OUT = ROOT / "presentaciones" / "new_results"
OUT.mkdir(exist_ok=True)


def recs(df):
    return json.loads(df.to_json(orient="records"))


d = {}
d["git_head"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
d["uncommitted"] = subprocess.run(["git", "status", "--porcelain", "notebooks"], cwd=ROOT, capture_output=True,
                                  text=True).stdout.strip() != ""

s = pd.read_csv(R / "17_cores_summary_P95.csv")
d["cores_summary"] = recs(s[["regime", "n_pixels", "area_km2", "core_A_pct", "core_B_pct", "jaccard_A_B",
                             "bic_best_k", "recurrence_core_A", "recurrence_rest_A"]])
t = pd.read_csv(R / "17_cores_trends_P95.csv")
d["cores_trends"] = recs(t[["definition", "regime", "set", "metric", "n_years", "mean", "slope_pct_per_decade",
                            "mk_p", "mk_q"]])
d["cores_sst"] = recs(pd.read_csv(R / "17_cores_sst_P95.csv"))
d["detection"] = recs(pd.read_csv(R / "19_core_detection_P95.csv"))
d["stability"] = recs(pd.read_csv(R / "19_core_stability.csv"))
d["chlsst_classes"] = recs(pd.read_csv(R / "17_cores_chlsst_classes_P95.csv"))
t = pd.read_csv(R / "17_cores_chlsst_trends_P95.csv")
d["chlsst_trends"] = recs(t[["regime", "class", "metric", "n_years", "mean", "slope_pct_per_decade", "mk_p", "mk_q"]])
d["wind_stations"] = recs(pd.read_csv(R / "18_wind_stations.csv"))
d["wind_trends"] = recs(pd.read_csv(R / "18_wind_ui_trends.csv"))
d["wind_links"] = recs(pd.read_csv(R / "18_wind_chl_links.csv"))
d["wind_download"] = recs(pd.read_csv(WIND / "download_log_P95.csv"))
d["wind_products_agreement"] = recs(pd.read_csv(R / "22_wind_products_agreement.csv"))
d["wind_products_homogeneity"] = recs(pd.read_csv(R / "22_wind_products_homogeneity.csv"))
d["wind_products_trends"] = recs(pd.read_csv(R / "22_wind_products_trends.csv"))
d["wind_products_windows"] = recs(pd.read_csv(R / "22_wind_products_windows.csv"))
(OUT / "data.json").write_text(json.dumps(d, indent=1, ensure_ascii=False))
print(f"Wrote {OUT / 'data.json'} (git {d['git_head']}, notebooks uncommitted: {d['uncommitted']})")
