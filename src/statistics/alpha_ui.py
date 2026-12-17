"""Angular Upwelling Intensification Index (alpha_UI; Gutiérrez-Guerra et al., 2024).

Port of the MATLAB code of the paper (PaperCMIP6/ScriptsMatlab):

    monthlydeseasonalized.m  subtract the calendar-month mean of the whole series
    alpha_ui.m               OLS trends of the deseasonalized coastal (UP) and
                             offshore (OC) SST, slope per day × 3650 (°C per
                             decade of 365-day years); alpha = signed angle
                             between the vectors (1, m_up) and (1, m_oc):
                             atan2d(m_oc − m_up, 1 + m_oc·m_up)
                             = atand(m_oc) − atand(m_up)
    ErrorAlpha_MC.m          Monte Carlo error: 10 000 realizations, each month
                             of each series + N(0, std of that series), the
                             error is the std of the recomputed alphas

alpha > 0: the coast warms more slowly than the open ocean (relative upwelling
intensification); alpha < 0: the coast warms faster.

MATLAB ``regress`` drops rows with NaN, so here every series uses only its
finite values. Time axis in days (MATLAB datenum differences).
"""

from __future__ import annotations

import numpy as np

DAYS_PER_DECADE = 3650.0          # alpha_ui.m: b(2) * 3650


def deseasonalize_monthly(series: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Subtract the mean of each calendar month (NaN ignored); time on axis 0."""
    y = np.array(series, dtype=float, copy=True)
    months = np.asarray(months)
    for mo in np.unique(months):
        k = months == mo
        with np.errstate(invalid="ignore"):
            y[k] -= np.nanmean(y[k], axis=0)
    return y


def ols_slope(y: np.ndarray, t_days: np.ndarray) -> np.ndarray:
    """OLS slope per day of y (time on axis 0, any trailing shape) on t, NaN rows dropped per series."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t_days, dtype=float).reshape((-1,) + (1,) * (y.ndim - 1))
    ok = np.isfinite(y)
    n = ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tm = np.where(ok, t, 0).sum(axis=0) / n
        ym = np.where(ok, y, 0).sum(axis=0) / n
        tc = np.where(ok, t - tm, 0)
        b = (tc * np.where(ok, y - ym, 0)).sum(axis=0) / (tc ** 2).sum(axis=0)
    return np.where(n >= 3, b, np.nan)


def alpha_from_trends(m_up, m_oc):
    """Signed angle (degrees) between (1, m_up) and (1, m_oc); trends in °C per decade."""
    m_up, m_oc = np.asarray(m_up, float), np.asarray(m_oc, float)
    return np.degrees(np.arctan2(m_oc - m_up, 1 + m_oc * m_up))


def alpha_ui(sst_oc, sst_up, t_days):
    """(m_up, m_oc, alpha) from deseasonalized SST series, as alpha_ui.m (time on axis 0)."""
    m_up = ols_slope(sst_up, t_days) * DAYS_PER_DECADE
    m_oc = ols_slope(sst_oc, t_days) * DAYS_PER_DECADE
    return m_up, m_oc, alpha_from_trends(m_up, m_oc)


def alpha_ui_mc(sst_oc, sst_up, t_days, n_real: int = 10_000, seed: int | None = 0) -> float:
    """Monte Carlo error of alpha (ErrorAlpha_MC.m) for one pair of 1-D series.

    Each realization adds N(0, std(series)) to every month of each series
    independently; the OLS slope is linear in y, so the slope of the perturbed
    series is slope(series) + slope(noise) and the noise slopes are computed in
    one matrix product. std uses N − 1 like MATLAB.
    """
    rng = np.random.default_rng(seed)
    out = []
    for y in (np.asarray(sst_up, float), np.asarray(sst_oc, float)):
        ok = np.isfinite(y)
        t = np.asarray(t_days, float)[ok]
        tc = t - t.mean()
        noise = rng.normal(0.0, np.std(y[ok], ddof=1), size=(n_real, ok.sum()))
        out.append((ols_slope(y, t_days) + noise @ tc / (tc ** 2).sum()) * DAYS_PER_DECADE)
    return float(np.std(alpha_from_trends(out[0], out[1]), ddof=1))
