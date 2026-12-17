"""Tests for src/statistics/pixel_trends.py (vectorised per-pixel metrics/trends)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.statistics.background import annual_baseline_metrics
from src.statistics.pixel_trends import annual_metrics_grid, pixelwise_trends
from src.statistics.significance import mann_kendall, theil_sen_with_ci


def _monthly_field(n_years=6, n_pix=50, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2003-01-31", periods=12 * n_years, freq="M")
    season = 1 + 0.8 * np.sin(2 * np.pi * (idx.month.values - 3) / 12)
    data = season[:, None] * rng.lognormal(0, 0.3, (len(idx), n_pix))
    return idx, data


def test_annual_metrics_grid_matches_scalar_helper():
    idx, data = _monthly_field()
    data[[2, 30, 31], 0] = np.nan  # gaps in pixel 0
    years = np.arange(2003, 2009)
    out = annual_metrics_grid(data, idx.year.values, years, n_low=3, min_months=10)
    for pix in (0, 7):
        ref = annual_baseline_metrics(pd.Series(data[:, pix], index=idx), n_low=3, min_months=10)
        ref = ref.set_index("year")
        for m in ("background_mean", "peak_mean", "seasonal_amplitude", "annual_mean"):
            got = pd.Series(out[m][:, pix], index=years).dropna()
            assert list(got.index) == list(ref.index)
            np.testing.assert_allclose(got.values, ref[m].values, rtol=1e-5)


def test_annual_metrics_grid_drops_short_years_and_rejects_8day():
    idx, data = _monthly_field(n_years=2, n_pix=3)
    data[:4, 1] = np.nan  # 8 valid months in 2003 for pixel 1
    out = annual_metrics_grid(data, idx.year.values, np.array([2003, 2004]), min_months=10)
    assert np.isnan(out["background_mean"][0, 1]) and np.isfinite(out["background_mean"][1, 1])
    assert out["n_months"][0, 1] == 8
    with pytest.raises(ValueError):
        annual_metrics_grid(np.ones((24, 2)), np.full(24, 2003), np.array([2003]))


def test_pixelwise_trends_match_scalar_functions():
    rng = np.random.default_rng(3)
    years = np.arange(2003, 2025)
    y = rng.normal(0, 1, (years.size, 40)) + np.linspace(0, 2, years.size)[:, None] * rng.uniform(-1, 1, 40)
    y += 5
    y[rng.random(y.shape) < 0.1] = np.nan
    res = pixelwise_trends(y, years, min_years=10, chunk=7)
    for k in range(40):
        ok = np.isfinite(y[:, k])
        ts = theil_sen_with_ci(pd.Series(y[ok, k]), x=years[ok].astype(float))
        mk = mann_kendall(pd.Series(y[ok, k]), x=years[ok].astype(float))
        assert res["n_years"][k] == ok.sum()
        np.testing.assert_allclose(res["slope_per_decade"][k], ts["slope_per_decade"], rtol=1e-9)
        np.testing.assert_allclose(res["slope_pct_per_decade"][k], ts["slope_pct_per_decade"], rtol=1e-9)
        np.testing.assert_allclose(res["p_value"][k], mk["p_value"], rtol=1e-6, atol=1e-12)


def test_pixelwise_trends_min_years_and_sign():
    years = np.arange(2003, 2025)
    up = 1 + 0.1 * (years - 2003)
    y = np.column_stack([up, up[::-1], up.copy()])
    y[5:, 2] = np.nan  # only 5 valid years
    res = pixelwise_trends(y, years, min_years=15)
    assert res["slope"][0] > 0 and res["slope"][1] < 0
    assert res["p_value"][0] < 1e-6
    assert np.isnan(res["slope"][2]) and res["n_years"][2] == 5


def test_pettitt_finds_step():
    from src.statistics.significance import pettitt_test
    rng = np.random.default_rng(0)
    y = np.r_[rng.normal(0, 0.2, 12), rng.normal(1.0, 0.2, 10)]
    r = pettitt_test(y)
    assert r["index"] == 11 and r["p_value"] < 0.01
    r0 = pettitt_test(rng.normal(0, 1, 22))
    assert r0["p_value"] > 0.05


def test_average_to_cells_matches_manual_mean():
    from src.preprocessing.regrid import average_to_cells
    lat = np.array([10.05, 10.15, 10.35])
    lon = np.array([-20.2, -20.05])
    vals = np.array([[[1.0, 3.0], [5.0, np.nan], [7.0, 9.0]],
                     [[np.nan, np.nan], [np.nan, 2.0], [4.0, 4.0]]])
    area = np.ones((3, 2))
    cells, clat, clon, carea = average_to_cells(vals, lat, lon, area, 0.25, [-20.5, -20.0, 10.0, 10.5], min_frac=0.5)
    # both longitudes fall in the cell -20.25..-20.0 (column 1)
    # cell (lat 10.0-10.25, column 1) holds the 4 pixels of rows 0-1
    np.testing.assert_allclose(cells[0, 0, 1], (1 + 3 + 5) / 3)
    assert np.isnan(cells[1, 0, 1])          # 1 valid of 4 < 50 %
    np.testing.assert_allclose(cells[:, 1, 1], [8.0, 4.0])
    np.testing.assert_allclose(carea[0, 1], 4.0)
    assert np.isnan(carea[0, 0])             # no ocean pixel in column 0
