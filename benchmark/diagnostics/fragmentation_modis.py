"""Diagnose the MODIS B0 P85 fragmentation trend: coverage, partial years, patch sizes."""
# Usage (from repo root): python benchmark/diagnostics/fragmentation_modis.py benchmark/diagnostics/fragmentation_modis_P85.csv
import sys, warnings
import numpy as np, pandas as pd
from skimage import measure
sys.path.insert(0, ".")
warnings.simplefilter("ignore")
from src.utils.config import DATA_DIR, MODISA_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.preprocessing.thresholds import fixed_climatological_thresholds
from src.statistics.significance import theil_sen_with_ci, mann_kendall

ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl = ds.chl
vm = ds.valid_mask.values
thr = fixed_climatological_thresholds(chl, [85])[85]
years = np.unique(chl.time.dt.year.values)
rows = []
for y in years:
    v = chl.sel(time=str(y)).values
    fin = np.isfinite(v)
    ann = np.nanmean(v, axis=0)
    nobs = fin.sum(0)
    mask = (ann >= thr) & np.isfinite(ann)
    lab, n = measure.label(mask, connectivity=1, return_num=True)
    sizes = np.bincount(lab.ravel())[1:]
    # same but requiring >= 10 obs in the year (less noisy annual means)
    ann10 = np.where(nobs >= 10, ann, np.nan)
    m10 = (ann10 >= thr) & np.isfinite(ann10)
    n10 = measure.label(m10, connectivity=1, return_num=True)[1]
    rows.append({
        "year": int(y), "n_composites": v.shape[0],
        "valid_pixels_annual": int(np.isfinite(ann).sum()),
        "holes_in_valid_mask": int((vm & ~np.isfinite(ann)).sum()),
        "mean_obs_per_pixel": float(nobs[vm].mean()),
        "frac_obs": float(nobs[vm].mean() / v.shape[0]),
        "n_patches": int(n),
        "n_1px": int((sizes == 1).sum()), "n_2_4px": int(((sizes >= 2) & (sizes <= 4)).sum()),
        "n_5_19px": int(((sizes >= 5) & (sizes < 20)).sum()), "n_ge20px": int((sizes >= 20).sum()),
        "n_patches_nobs10": int(n10),
        "area_px": int(mask.sum()),
    })
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(f"P85 fixed threshold = {thr:.3f}")
print(df.to_string(index=False))
full = df[(df.year > 2002) & (df.year < 2025)]
print("\nTrends (per decade, MK p) — all years / complete years only (2003-2024):")
for c in ["n_patches", "n_1px", "n_2_4px", "n_5_19px", "n_ge20px", "n_patches_nobs10",
          "valid_pixels_annual", "holes_in_valid_mask", "mean_obs_per_pixel", "area_px"]:
    out = []
    for d in (df, full):
        ts = theil_sen_with_ci(d[c].values.astype(float), x=d.year.values.astype(float))
        mk = mann_kendall(d[c].values.astype(float), x=d.year.values.astype(float))
        out.append(f"{ts['slope_pct_per_decade']:+7.1f}%/dec p={mk['p_value']:.3f}")
    print(f"  {c:22s} {out[0]}   |  {out[1]}")
print("\nSpearman r with n_patches (complete years):")
for c in ["mean_obs_per_pixel", "holes_in_valid_mask", "valid_pixels_annual", "area_px", "n_1px"]:
    print(f"  {c:22s} {full['n_patches'].corr(full[c], method='spearman'):+.2f}")
df.to_csv(sys.argv[1], index=False)
