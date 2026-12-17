"""Tests for src/statistics/alpha_ui.py (port of the MATLAB alpha_UI code)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.statistics.alpha_ui import (DAYS_PER_DECADE, alpha_from_trends, alpha_ui, alpha_ui_mc,
                                     deseasonalize_monthly, ols_slope)


def _monthly(n_years=30):
    idx = pd.date_range("1990-01-15", periods=12 * n_years, freq="MS") + pd.Timedelta(days=14)
    t = (idx - idx[0]).days.values.astype(float)
    return idx, t


def test_alpha_equals_difference_of_inclination_angles():
    m_up = np.array([-0.3, 0.0, 0.1, 0.25])
    m_oc = np.array([0.2, 0.2, 0.1, 0.05])
    np.testing.assert_allclose(alpha_from_trends(m_up, m_oc),
                               np.degrees(np.arctan(m_oc) - np.arctan(m_up)), atol=1e-12)
    assert alpha_from_trends(0.1, 0.3) > 0 > alpha_from_trends(0.3, 0.1)


def test_linear_series_recover_trends_and_alpha():
    idx, t = _monthly()
    season = 2 * np.sin(2 * np.pi * idx.month.values / 12)
    up = 18 + season + 0.1 * t / DAYS_PER_DECADE
    oc = 20 + 0.5 * season + 0.3 * t / DAYS_PER_DECADE
    m = idx.month.values
    m_up, m_oc, a = alpha_ui(deseasonalize_monthly(oc, m), deseasonalize_monthly(up, m), t)
    np.testing.assert_allclose([m_up, m_oc], [0.1, 0.3], atol=1e-3)
    np.testing.assert_allclose(a, np.degrees(np.arctan(0.3) - np.arctan(0.1)), atol=0.05)


def test_deseasonalize_removes_pure_cycle_and_ignores_nan():
    idx, _ = _monthly(5)
    y = np.cos(2 * np.pi * idx.month.values / 12) + 3.0
    y[7] = np.nan
    d = deseasonalize_monthly(y, idx.month.values)
    assert np.isnan(d[7])
    np.testing.assert_allclose(d[np.isfinite(d)], 0, atol=1e-12)


def test_nan_rows_are_dropped_like_regress():
    rng = np.random.default_rng(1)
    _, t = _monthly(20)
    y = 0.02 * t / 365 + rng.normal(0, 0.3, t.size)
    y_nan = y.copy()
    y_nan[::7] = np.nan
    keep = np.isfinite(y_nan)
    np.testing.assert_allclose(ols_slope(y_nan, t), np.polyfit(t[keep], y[keep], 1)[0], rtol=1e-10)
    # vectorised over trailing axes gives the same as column by column
    Y = np.column_stack([y, y_nan])
    np.testing.assert_allclose(ols_slope(Y, t), [ols_slope(y, t), ols_slope(y_nan, t)])


def test_monte_carlo_error_matches_analytic_slope_error():
    rng = np.random.default_rng(2)
    _, t = _monthly(40)
    up = rng.normal(0, 0.4, t.size)
    oc = rng.normal(0, 0.2, t.size)
    err = alpha_ui_mc(oc, up, t, n_real=20_000, seed=3)
    tc = t - t.mean()
    m_up, m_oc, _ = alpha_ui(oc, up, t)
    s_up = np.std(up, ddof=1) / np.sqrt((tc ** 2).sum()) * DAYS_PER_DECADE
    s_oc = np.std(oc, ddof=1) / np.sqrt((tc ** 2).sum()) * DAYS_PER_DECADE
    analytic = np.degrees(np.hypot(s_up / (1 + m_up ** 2), s_oc / (1 + m_oc ** 2)))
    np.testing.assert_allclose(err, analytic, rtol=0.05)
