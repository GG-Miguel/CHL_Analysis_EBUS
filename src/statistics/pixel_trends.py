"""Per-pixel annual metrics and vectorised Theil–Sen / Mann–Kendall trends.

The annual metrics follow ``src.statistics.background.annual_baseline_metrics``
(used for the cluster series in notebook 09), applied to every pixel at once:

    background_mean    mean of the ``n_low`` lowest monthly values of the year
    peak_mean          annual maximum of the monthly values
    seasonal_amplitude peak_mean - background_mean
    annual_mean        mean of the monthly values

A pixel-year is kept only if it has at least ``min_months`` valid months
(cloud gaps are common in single pixels, so this is less strict than the
12 months required for the cluster-mean series).

Trends use the same conventions as ``src.statistics.significance``:
Theil–Sen slope per year (x = calendar year), ``slope_pct_per_decade`` =
100 * 10 * slope / median(y), and a two-sided Mann–Kendall test with the
normal approximation and continuity correction. The MK variance has no tie
correction (ties are negligible for continuous Chl values), so p-values agree
with ``pymannkendall.original_test`` on tie-free series.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

METRICS = ("background_mean", "peak_mean", "seasonal_amplitude", "annual_mean")


def annual_metrics_grid(
    monthly: np.ndarray,
    month_years: np.ndarray,
    years: np.ndarray,
    n_low: int = 3,
    min_months: int = 10,
) -> dict[str, np.ndarray]:
    """Annual baseline metrics for every pixel.

    Parameters
    ----------
    monthly : array (n_months, ...)
        Monthly Chl values; NaN = no data. Several entries per calendar month
        are not allowed (aggregate to one value per month first).
    month_years : array (n_months,)
        Calendar year of each entry of ``monthly``.
    years : array (n_years,)
        Years to compute.
    n_low, min_months : int
        Number of lowest months averaged for the background, and minimum
        number of valid months for a pixel-year to be kept.

    Returns
    -------
    dict metric -> array (n_years, ...), plus ``n_months`` (valid months).
    """
    if n_low < 1 or min_months < n_low:
        raise ValueError("need 1 <= n_low <= min_months")
    monthly = np.asarray(monthly, dtype=np.float32)
    month_years = np.asarray(month_years)
    spatial = monthly.shape[1:]
    out = {m: np.full((len(years),) + spatial, np.nan, dtype=np.float32) for m in METRICS}
    out["n_months"] = np.zeros((len(years),) + spatial, dtype=np.int16)
    for i, y in enumerate(years):
        block = monthly[month_years == y]
        if block.shape[0] == 0:
            continue
        if block.shape[0] > 12:
            raise ValueError(f"{block.shape[0]} monthly entries in {y}: aggregate to months first")
        n = np.sum(np.isfinite(block), axis=0)
        ok = n >= min_months
        srt = np.sort(block, axis=0)  # NaN sorted to the end
        with np.errstate(all="ignore"):
            bg = np.mean(srt[:n_low], axis=0)
            peak = np.nanmax(block, axis=0)
            mean = np.nanmean(block, axis=0)
        out["background_mean"][i] = np.where(ok, bg, np.nan)
        out["peak_mean"][i] = np.where(ok, peak, np.nan)
        out["seasonal_amplitude"][i] = np.where(ok, peak - bg, np.nan)
        out["annual_mean"][i] = np.where(ok, mean, np.nan)
        out["n_months"][i] = n
    return out


def pixelwise_trends(
    y: np.ndarray,
    years: np.ndarray,
    min_years: int = 15,
    chunk: int = 20000,
) -> dict[str, np.ndarray]:
    """Theil–Sen slope and Mann–Kendall p-value for every column of ``y``.

    Parameters
    ----------
    y : array (n_years, n_pixels)
        Annual values; NaN = missing year.
    years : array (n_years,)
        Calendar years (strictly increasing).
    min_years : int
        Pixels with fewer valid years get NaN.

    Returns
    -------
    dict with arrays (n_pixels,): slope (per year), slope_per_decade,
    slope_pct_per_decade, p_value, tau, n_years, median.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(years, dtype=np.float64)
    if y.ndim != 2 or y.shape[0] != x.size:
        raise ValueError("y must be (n_years, n_pixels) with n_years == len(years)")
    if np.any(np.diff(x) <= 0):
        raise ValueError("years must be strictly increasing")
    n_pix = y.shape[1]
    i_idx, j_idx = np.triu_indices(x.size, k=1)
    dx = (x[j_idx] - x[i_idx])[:, None]
    res = {k: np.full(n_pix, np.nan) for k in
           ("slope", "p_value", "tau", "median")}
    res["n_years"] = np.zeros(n_pix, dtype=int)
    for a in range(0, n_pix, chunk):
        b = min(a + chunk, n_pix)
        yc = y[:, a:b]
        n = np.sum(np.isfinite(yc), axis=0)
        d = yc[j_idx] - yc[i_idx]  # (n_pairs, n_chunk); NaN if either missing
        with np.errstate(all="ignore"):
            slope = np.nanmedian(d / dx, axis=0)
            med = np.nanmedian(yc, axis=0)
        s = np.nansum(np.sign(d), axis=0)
        n_f = n.astype(float)
        var = n_f * (n_f - 1) * (2 * n_f + 5) / 18.0
        with np.errstate(all="ignore"):
            z = np.where(s > 0, (s - 1) / np.sqrt(var), np.where(s < 0, (s + 1) / np.sqrt(var), 0.0))
            tau = s / (0.5 * n_f * (n_f - 1))
        p = 2 * stats.norm.sf(np.abs(z))
        ok = n >= min_years
        res["slope"][a:b] = np.where(ok, slope, np.nan)
        res["p_value"][a:b] = np.where(ok, p, np.nan)
        res["tau"][a:b] = np.where(ok, tau, np.nan)
        res["median"][a:b] = np.where(ok, med, np.nan)
        res["n_years"][a:b] = n
    res["slope_per_decade"] = res["slope"] * 10.0
    with np.errstate(all="ignore"):
        res["slope_pct_per_decade"] = np.where(
            res["median"] > 0, 100.0 * res["slope_per_decade"] / res["median"], np.nan)
    return res
