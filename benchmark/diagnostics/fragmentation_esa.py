"""ESA-CCI counterpart of fragmentation_modis.py; compares 2003-2024 trends with MODIS.
Usage (from repo root): python benchmark/diagnostics/fragmentation_esa.py benchmark/diagnostics/fragmentation_modis_P85.csv
"""
import sys, warnings
import numpy as np, pandas as pd
from skimage import measure
sys.path.insert(0, ".")
warnings.simplefilter("ignore")
from src.utils.config import ESA_CCI_DIR, ESA_CCI_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.preprocessing.thresholds import fixed_climatological_thresholds
from src.statistics.significance import theil_sen_with_ci, mann_kendall
ds = load_chlorophyll_dataset(ESA_CCI_DIR / ESA_CCI_FILE, apply_mask=False)
chl = ds.chl
print("ESA dims", dict(chl.sizes), "lat", float(ds.lat.min()), float(ds.lat.max()), "lon", float(ds.lon.min()), float(ds.lon.max()))
print("dlat", float(abs(ds.lat[1]-ds.lat[0])), "valid px", int(ds.valid_mask.sum()))
thr = fixed_climatological_thresholds(chl, [85])[85]
rows = []
for y in np.unique(chl.time.dt.year.values):
    v = chl.sel(time=str(y)).values
    ann = np.nanmean(v, 0)
    mask = (ann >= thr) & np.isfinite(ann)
    lab, n = measure.label(mask, connectivity=1, return_num=True)
    s = np.bincount(lab.ravel())[1:]
    rows.append({"year": int(y), "n_months": v.shape[0], "frac_obs": float(np.isfinite(v)[:, ds.valid_mask.values].mean()),
                 "n_patches": n, "n_1px": int((s == 1).sum()), "n_ge20px": int((s >= 20).sum()), "area_px": int(mask.sum())})
df = pd.DataFrame(rows); print(f"P85 thr {thr:.3f}"); print(df.to_string(index=False))
m = pd.read_csv(sys.argv[1])
j = m.merge(df, on="year", suffixes=("_modis", "_esa"))
full = j[(j.year > 2002) & (j.year < 2025)]
for c in ["n_patches", "n_1px", "n_ge20px", "area_px"]:
    for name, d in [("MODIS", f"{c}_modis"), ("ESA", f"{c}_esa")]:
        ts = theil_sen_with_ci(full[d].values.astype(float), x=full.year.values.astype(float))
        mk = mann_kendall(full[d].values.astype(float), x=full.year.values.astype(float))
        print(f"  2003-2024 {name:5s} {c:10s} {ts['slope_pct_per_decade']:+6.1f}%/dec p={mk['p_value']:.3f}")
    print(f"  r(MODIS,ESA) {c}: {full[c+'_modis'].corr(full[c+'_esa']):+.2f}")
