"""
# 10 — Per-pixel trend maps (MODIS-Aqua and ESA-CCI), BH-FDR significance

For every valid pixel of the CaCLME box:
1. monthly Chl series (8-day composites averaged per calendar month for MODIS;
   ESA-CCI is already monthly);
2. per complete year, the same metrics as the cluster analysis (notebook 09):
   background = mean of the 3 lowest months, peak = annual max,
   seasonal amplitude = peak - background, annual mean
   (a pixel-year needs >= MIN_MONTHS valid months);
3. Theil–Sen slope + Mann–Kendall test per pixel (>= MIN_YEARS valid years);
4. Benjamini–Hochberg FDR over all pixels of each dataset × metric map
   (q-values; stippling where q < 0.05).

Datasets (env PIXEL_TREND_DATASETS, comma-separated, default all):
  modis      MODIS-Aqua 8-day, 2003–2024 (complete years; record 2002-07 → 2025-11)
  esa        ESA-CCI v6.0 monthly, 2003–2024 (same period as MODIS)
  esa_long   ESA-CCI v6.0 monthly, 1998–2024 (all complete years)
  *_025      the same on a 0.25° grid: each monthly cell value is the mean of
             its valid native pixels (needs >= MIN_CELL_FRAC of them). MODIS
             single pixels miss the cloudy summer months in the south (June–July
             valid in only 40–47 % of pixel-years at 12–17°N), which are the
             months that set the background there; the cells recover them.

Significance: BH-FDR q < 0.05 is stippled. For spatially correlated fields
Wilks (2016, BAMS) recommends alpha_FDR = 2 * alpha_global, so area fractions
are also reported for q < 0.10.

Regions are summarised inside the upwelling domain (long-term mean >= P85 of
the dataset's own valid field, i.e. the B0 P85 threshold) by latitude band.

Outputs
  results/10_pixel_trends_{tag}.nc          slope, %/decade, p, q, n per metric
  results/10_pixel_trends_regions.csv       area fractions by band
  results/10_pixel_trends_product_comparison.csv  MODIS vs ESA-CCI (0.25° bins)
  figures/pixel_trends/10_{tag}_trend_maps.png
  figures/pixel_trends/10_{metric}_modis_vs_esa{,_025}.png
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
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs

from src.utils.config import DATA_DIR, MODISA_FILE, ESA_CCI_DIR, ESA_CCI_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.preprocessing.masks import compute_pixel_area_2d
from src.statistics.pixel_trends import METRICS, annual_metrics_grid, pixelwise_trends
from src.statistics.significance import fdr_bh
from src.visualization.maps import _add_map_basics, _prepare_grid

warnings.simplefilter("ignore", RuntimeWarning)

N_LOW = 3            # lowest months averaged for the background
MIN_MONTHS = 10      # valid months for a pixel-year
MIN_YEARS = 15       # valid years for a pixel trend
FDR_ALPHA = 0.05
DOMAIN_PCT = 85      # upwelling domain: long-term mean >= P85 of the valid field
BANDS = [(12, 17, "12–17°N south"), (17, 21.5, "17–21.5°N Cape Blanc"),
         (21.5, 26, "21.5–26°N north"), (26, 32, "26–32°N Morocco"),
         (32, 45, "32–45°N Gulf of Cadiz–Iberia")]
EXTENT = [-25, -5, 10, 45]
COARSE_DEG = 0.25    # cell size of the *_025 datasets and of the product comparison
MIN_CELL_FRAC = 0.25  # valid native pixels needed for a monthly cell value
METRIC_LABEL = {
    "background_mean": "Background (3 lowest months)",
    "peak_mean": "Peak (annual max)",
    "seasonal_amplitude": "Seasonal amplitude (peak − background)",
    "annual_mean": "Annual mean",
}
DATASETS = {
    "modis": dict(path=DATA_DIR / MODISA_FILE, years=(2003, 2024), name="MODIS-Aqua"),
    "esa": dict(path=ESA_CCI_DIR / ESA_CCI_FILE, years=(2003, 2024), name="ESA-CCI v6.0"),
    "esa_long": dict(path=ESA_CCI_DIR / ESA_CCI_FILE, years=(1998, 2024), name="ESA-CCI v6.0"),
}
for _t in list(DATASETS):
    DATASETS[f"{_t}_025"] = {**DATASETS[_t], "coarse": COARSE_DEG}
PAIRS = [("modis", "esa"), ("modis_025", "esa_025")]
_sel = os.environ.get("PIXEL_TREND_DATASETS")
TAGS = [t.strip() for t in _sel.split(",")] if _sel else list(DATASETS)

Path("figures/pixel_trends").mkdir(parents=True, exist_ok=True)
Path("results").mkdir(exist_ok=True)


def to_cells(vals, lat, lon, area, deg):
    """Average a (time, y, x) field onto a regular ``deg`` grid over EXTENT.

    A monthly cell value is the mean of its valid native pixels and is kept only
    if at least MIN_CELL_FRAC of the cell's ocean pixels are valid that month.
    Returns the cell field, 1-D cell-centre lat/lon and the cell ocean area
    (sum of native pixel areas).
    """
    from scipy import sparse
    lat2 = np.broadcast_to(lat[:, None], vals.shape[1:]).ravel()
    lon2 = (lon if lon.ndim == 2 else np.broadcast_to(lon, vals.shape[1:])).ravel()
    a = area.ravel()
    ocean = np.isfinite(vals).any(axis=0).ravel() & np.isfinite(lon2) & np.isfinite(a)
    lat_e = np.arange(EXTENT[2], EXTENT[3] + deg / 2, deg)
    lon_e = np.arange(EXTENT[0], EXTENT[1] + deg / 2, deg)
    iy = np.clip(np.floor((lat2[ocean] - EXTENT[2]) / deg).astype(int), 0, lat_e.size - 2)
    ix = np.clip(np.floor((lon2[ocean] - EXTENT[0]) / deg).astype(int), 0, lon_e.size - 2)
    ny, nx = lat_e.size - 1, lon_e.size - 1
    cell = iy * nx + ix
    A = sparse.csr_matrix((np.ones(cell.size, dtype=np.float32), (cell, np.arange(cell.size))),
                          shape=(ny * nx, cell.size))
    v = vals.reshape(vals.shape[0], -1)[:, ocean].T  # (n_pix, n_time)
    good = np.isfinite(v)
    sums = A @ np.where(good, v, 0).astype(np.float64)
    cnt = A @ good.astype(np.float64)
    tot = np.asarray(A.sum(axis=1)).ravel()[:, None]
    with np.errstate(all="ignore"):
        mean = np.where((cnt >= MIN_CELL_FRAC * tot) & (tot > 0), sums / cnt, np.nan)
    cells = mean.T.reshape(vals.shape[0], ny, nx).astype(np.float32)
    cell_area = (A @ a[ocean].astype(np.float64)).reshape(ny, nx)
    cell_area[tot.reshape(ny, nx) == 0] = np.nan
    return cells, (lat_e[:-1] + deg / 2), (lon_e[:-1] + deg / 2), cell_area


def compute_dataset(tag: str) -> xr.Dataset:
    cfg = DATASETS[tag]
    y0, y1 = cfg["years"]
    t0 = time.time()
    ds = load_chlorophyll_dataset(cfg["path"], apply_mask=False)
    chl = ds["chl"].transpose("time", ...)
    ydim, xdim = chl.dims[1], chl.dims[2]
    lat = ds.lat.values
    lon = ds.lon.values
    monthly = chl.resample(time="1MS").mean()
    monthly = monthly.sel(time=slice(f"{y0}-01-01", f"{y1}-12-31"))
    years = np.arange(y0, y1 + 1)
    vals = monthly.values.astype(np.float32)
    area_native = compute_pixel_area_2d(lat, lon)
    if cfg.get("coarse"):
        vals, lat, lon, area_cells = to_cells(vals, lat, lon, area_native, cfg["coarse"])
        ydim, xdim = "lat", "lon"
    shape2d = vals.shape[1:]
    flat = vals.reshape(vals.shape[0], -1)
    pix = np.where(np.isfinite(flat).any(axis=0))[0]
    res_txt = f"{cfg['coarse']}° cells" if cfg.get("coarse") else "native pixels"
    print(f"[{tag}] {cfg['name']} {y0}–{y1}, {res_txt}: {vals.shape[0]} months, "
          f"{pix.size} with data ({time.time() - t0:.0f}s)")

    clim = np.full(flat.shape[1], np.nan, dtype=np.float32)
    clim[pix] = np.nanmean(flat[:, pix], axis=0)
    thr = float(np.nanpercentile(clim, DOMAIN_PCT))

    met = annual_metrics_grid(flat[:, pix], monthly.time.dt.year.values, years,
                              n_low=N_LOW, min_months=MIN_MONTHS)
    if cfg.get("coarse"):
        out = xr.Dataset(coords={"lat": lat, "lon": lon})
    else:
        out = xr.Dataset(coords={ydim: ds[ydim] if ydim in ds.coords else np.arange(shape2d[0]),
                                 xdim: ds[xdim] if xdim in ds.coords else np.arange(shape2d[1])})
    out["lat2d"] = ((ydim, xdim), np.broadcast_to(lat[:, None], shape2d).astype(np.float32))
    out["lon2d"] = ((ydim, xdim), (lon if lon.ndim == 2 else np.broadcast_to(lon, shape2d)).astype(np.float32))
    out["area_km2"] = ((ydim, xdim), (area_cells if cfg.get("coarse") else area_native).astype(np.float32))
    out["clim_mean"] = ((ydim, xdim), clim.reshape(shape2d))
    out["domain"] = ((ydim, xdim), (clim >= thr).reshape(shape2d))
    out.attrs.update(dataset=cfg["name"], years=f"{y0}-{y1}", n_low=N_LOW, resolution=res_txt,
                     min_months=MIN_MONTHS, min_years=MIN_YEARS,
                     domain=f"clim_mean >= P{DOMAIN_PCT} = {thr:.3f} mg m-3",
                     fdr="Benjamini-Hochberg over all pixels of each metric map")
    for m in METRICS:
        r = pixelwise_trends(met[m], years, min_years=MIN_YEARS)
        q = fdr_bh(r["p_value"])
        n_sig = int(np.nansum(q < FDR_ALPHA))
        n_p = int(np.nansum(r["p_value"] < 0.05))
        n_ok = int(np.isfinite(r["p_value"]).sum())
        n_sig10 = int(np.nansum(q < 2 * FDR_ALPHA))
        print(f"  {m:20s} {n_ok} tested; p<0.05: {100 * n_p / n_ok:.1f} %; "
              f"q<0.05: {100 * n_sig / n_ok:.1f} %; q<0.10: {100 * n_sig10 / n_ok:.1f} %; "
              f"min q {np.nanmin(q):.3f}")
        for key, arr in [("slope_per_decade", r["slope_per_decade"]),
                         ("slope_pct_per_decade", r["slope_pct_per_decade"]),
                         ("p_value", r["p_value"]), ("q_value", q),
                         ("median", r["median"]), ("n_years", r["n_years"].astype(float))]:
            full = np.full(flat.shape[1], np.nan, dtype=np.float32)
            full[pix] = arr
            out[f"{m}_{key}"] = ((ydim, xdim), full.reshape(shape2d))
    print(f"  done in {time.time() - t0:.0f}s")
    return out


def region_table(tag: str, out: xr.Dataset) -> pd.DataFrame:
    rows = []
    lat2 = out["lat2d"].values
    area = out["area_km2"].values
    dom = out["domain"].values
    for m in METRICS:
        s = out[f"{m}_slope_pct_per_decade"].values
        p = out[f"{m}_p_value"].values
        q = out[f"{m}_q_value"].values
        for a0, a1, name in BANDS + [(10, 45, "all (10–45°N)")]:
            sel = dom & (lat2 >= a0) & (lat2 < a1) & np.isfinite(s)
            if not sel.any():
                continue
            w = area[sel]
            tot = np.nansum(w)
            rows.append(dict(
                dataset=tag, resolution=out.attrs["resolution"], metric=m, band=name, n_px=int(sel.sum()), area_km2=round(float(tot)),
                median_pct_per_decade=float(np.nanmedian(s[sel])),
                pct_area_positive=100 * float(np.nansum(w[s[sel] > 0]) / tot),
                pct_area_p05_pos=100 * float(np.nansum(w[(p[sel] < 0.05) & (s[sel] > 0)]) / tot),
                pct_area_p05_neg=100 * float(np.nansum(w[(p[sel] < 0.05) & (s[sel] < 0)]) / tot),
                pct_area_fdr_pos=100 * float(np.nansum(w[(q[sel] < FDR_ALPHA) & (s[sel] > 0)]) / tot),
                pct_area_fdr_neg=100 * float(np.nansum(w[(q[sel] < FDR_ALPHA) & (s[sel] < 0)]) / tot),
                pct_area_fdr10_pos=100 * float(np.nansum(w[(q[sel] < 2 * FDR_ALPHA) & (s[sel] > 0)]) / tot),
                pct_area_fdr10_neg=100 * float(np.nansum(w[(q[sel] < 2 * FDR_ALPHA) & (s[sel] < 0)]) / tot),
            ))
    return pd.DataFrame(rows)


def _draw(ax, out, m, vmax=30, stride=None):
    if stride is None:
        stride = 1 if "cells" in out.attrs.get("resolution", "") else 4
    lon2 = out["lon2d"].values.astype(float)
    lat2 = out["lat2d"].values.astype(float)
    s = out[f"{m}_slope_pct_per_decade"].values.astype(float)
    q = out[f"{m}_q_value"].values
    lon_f, s_m = _prepare_grid(lon2, lat2, s)
    s_m = np.ma.masked_invalid(s_m)
    _add_map_basics(ax, extent=EXTENT)
    pcm = ax.pcolormesh(lon_f, lat2, s_m, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                        shading="auto", transform=ccrs.PlateCarree(), rasterized=True)
    clim = np.ma.masked_invalid(np.where(np.isfinite(lon2), out["clim_mean"].values, np.nan))
    thr = float(np.nanmin(out["clim_mean"].values[out["domain"].values]))
    ax.contour(lon_f, lat2, clim, levels=[thr], colors="k", linewidths=0.35,
               transform=ccrs.PlateCarree())
    sig = (q < FDR_ALPHA) & np.isfinite(lon2)
    sub = np.zeros_like(sig)
    sub[::stride, ::stride] = True
    sel = sig & sub
    ax.scatter(lon2[sel], lat2[sel], s=0.3 if stride == 1 else 0.15, c="k", marker=".", linewidths=0,
               transform=ccrs.PlateCarree(), rasterized=True)
    return pcm


def plot_dataset(tag: str, out: xr.Dataset):
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COL_WIDTH, 3.6),
                             subplot_kw={"projection": ccrs.PlateCarree()})
    for ax, m in zip(axes, METRICS):
        pcm = _draw(ax, out, m)
        q = out[f"{m}_q_value"].values
        frac = 100 * np.nansum(q < FDR_ALPHA) / np.isfinite(q).sum()
        frac10 = 100 * np.nansum(q < 2 * FDR_ALPHA) / np.isfinite(q).sum()
        ax.set_title(f"{METRIC_LABEL[m]}\nq<0.05: {frac:.1f} %, q<0.10: {frac10:.1f} %", fontsize=5.5)
    cb = fig.colorbar(pcm, ax=axes, orientation="horizontal", shrink=0.5, pad=0.06, extend="both")
    cb.set_label("Trend (% per decade)", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    fig.suptitle(f"{out.attrs['dataset']} {out.attrs['years']} ({out.attrs['resolution']}): Theil–Sen trends "
                 f"(dots: BH-FDR q < {FDR_ALPHA}; contour: P{DOMAIN_PCT} of long-term mean)",
                 fontsize=6.5, y=1.03)
    path = f"figures/pixel_trends/10_{tag}_trend_maps.png"
    save_nature(fig, path)
    plt.close(fig)
    print(f"Saved: {path}")


def coarse(out: xr.Dataset, m: str, deg: float = COARSE_DEG) -> pd.Series:
    lat2 = out["lat2d"].values.ravel()
    lon2 = out["lon2d"].values.ravel()
    s = out[f"{m}_slope_pct_per_decade"].values.ravel()
    ok = np.isfinite(s) & np.isfinite(lon2)
    key = pd.MultiIndex.from_arrays([np.floor(lat2[ok] / deg).astype(int),
                                     np.floor(lon2[ok] / deg).astype(int)])
    return pd.Series(s[ok], index=key).groupby(level=[0, 1]).mean()


def compare_products(res: dict, ta: str, tb: str) -> pd.DataFrame:
    if not {ta, tb} <= set(res):
        return pd.DataFrame()
    rows = []
    m_dom = res[ta]["domain"].values.ravel()
    lat2 = res[ta]["lat2d"].values.ravel()
    lon2 = res[ta]["lon2d"].values.ravel()
    ok = m_dom & np.isfinite(lon2)
    dom_keys = set(zip(np.floor(lat2[ok] / COARSE_DEG).astype(int), np.floor(lon2[ok] / COARSE_DEG).astype(int)))
    for m in METRICS:
        a = coarse(res[ta], m)
        b = coarse(res[tb], m)
        j = pd.concat([a.rename("modis"), b.rename("esa")], axis=1).dropna()
        for scope, jj in [("all bins", j), ("upwelling domain (MODIS P85)",
                                            j[[k in dom_keys for k in j.index]])]:
            rows.append(dict(pair=f"{ta} vs {tb}", metric=m, scope=scope, n_bins=len(jj),
                             pearson_r=float(jj["modis"].corr(jj["esa"])),
                             sign_agreement_pct=100 * float((np.sign(jj["modis"]) == np.sign(jj["esa"])).mean()),
                             median_modis=float(jj["modis"].median()),
                             median_esa=float(jj["esa"].median())))
        fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH * 0.62, 3.9),
                                 subplot_kw={"projection": ccrs.PlateCarree()})
        for ax, tag in zip(axes, [ta, tb]):
            pcm = _draw(ax, res[tag], m)
            ax.set_title(f"{res[tag].attrs['dataset']} {res[tag].attrs['years']}\n"
                         f"{res[tag].attrs['resolution']}", fontsize=6)
        cb = fig.colorbar(pcm, ax=axes, orientation="horizontal", shrink=0.6, pad=0.06, extend="both")
        cb.set_label(f"{METRIC_LABEL[m]} trend (% per decade)", fontsize=6)
        cb.ax.tick_params(labelsize=5)
        suffix = "_025" if ta.endswith("_025") else ""
        path = f"figures/pixel_trends/10_{m}_modis_vs_esa{suffix}.png"
        save_nature(fig, path)
        plt.close(fig)
        print(f"Saved: {path}")
    return pd.DataFrame(rows)


results = {}
tables = []
for tag in TAGS:
    out = compute_dataset(tag)
    enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars if out[v].dtype != bool}
    out["domain"] = out["domain"].astype("int8")
    out.to_netcdf(f"results/10_pixel_trends_{tag}.nc", encoding=enc)
    out["domain"] = out["domain"].astype(bool)
    print(f"Saved: results/10_pixel_trends_{tag}.nc")
    plot_dataset(tag, out)
    tables.append(region_table(tag, out))
    results[tag] = out

reg = pd.concat(tables, ignore_index=True)
reg.to_csv("results/10_pixel_trends_regions.csv", index=False)
print("\nSaved: results/10_pixel_trends_regions.csv")
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print(reg.round(1).to_string(index=False))

cmp_df = pd.concat([compare_products(results, a, b) for a, b in PAIRS], ignore_index=True)
if len(cmp_df):
    cmp_df.to_csv("results/10_pixel_trends_product_comparison.csv", index=False)
    print("\nSaved: results/10_pixel_trends_product_comparison.csv")
    print(cmp_df.round(2).to_string(index=False))

print("\nStep 10 complete.")
