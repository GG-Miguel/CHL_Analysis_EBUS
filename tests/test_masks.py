import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.masks import compute_pixel_area_2d, valid_pixel_mask
from src.models.clustering import compute_seasonal_cycles
from src.utils.config import R_EARTH_KM


def _bin_grid(n_rows=50, lat0=10.0, lat1=45.0, lon_min=-25.0, lon_max=-5.0):
    """Equal-area (sinusoidal) bin grid like the MODIS L3 file: 1-D lat, 2-D lon, NaN padding."""
    lat = np.linspace(lat1, lat0, n_rows)
    dlat = abs(lat[1] - lat[0])
    dlon = dlat / np.cos(np.deg2rad(lat))
    counts = np.floor((lon_max - lon_min) / dlon).astype(int)
    lon = np.full((n_rows, counts.max()), np.nan)
    for r in range(n_rows):
        lon[r, : counts[r]] = lon_min + dlon[r] * (np.arange(counts[r]) + 0.5)
    return lat, lon, dlat


def test_pixel_area_equal_area_bin_grid_is_constant():
    lat, lon, dlat = _bin_grid()
    area = compute_pixel_area_2d(lat, lon)
    expected = (R_EARTH_KM * np.deg2rad(dlat)) ** 2
    finite = np.isfinite(lon)
    np.testing.assert_allclose(area[finite], expected, rtol=1e-6)
    assert np.isnan(area[~finite]).all()


def test_pixel_area_regular_grid_scales_with_cos_lat():
    lat = np.linspace(10, 45, 36)
    lon = np.linspace(-25, -5, 21)
    area = compute_pixel_area_2d(lat, lon)
    expected = R_EARTH_KM**2 * np.cos(np.deg2rad(lat)) * np.deg2rad(1.0) * np.deg2rad(1.0)
    np.testing.assert_allclose(area[:, 0], expected, rtol=1e-6)
    np.testing.assert_allclose(area[:, 0], area[:, -1])


def test_valid_pixel_mask_drops_low_coverage_and_inland():
    n_time = 100
    data = np.full((n_time, 20, 20), np.nan)
    data[:, :, :12] = 1.0                    # ocean block
    data[:80, 5, 3] = np.nan                 # ocean pixel with 20 % coverage
    data[:, 15:17, 16:18] = 20.0             # isolated inland lake, full coverage
    mask = valid_pixel_mask(data, min_obs_fraction=0.25)
    assert mask[0, 0] and mask[10, 11]
    assert not mask[5, 3]                    # low coverage
    assert not mask[15:17, 16:18].any()      # not connected to the ocean
    assert not mask[:, 12:15].any()          # no data
    assert valid_pixel_mask(data, 0.25, ocean_connected=False)[15, 16]


def test_seasonal_cycles_skip_periods_without_time_steps():
    # 8-day composites time-stamped mid-period (DOY 5, 13, ..., 357): period 46 never occurs
    times = []
    for year in (2010, 2011):
        times += [pd.Timestamp(year, 1, 1) + pd.Timedelta(days=int(d) - 1) for d in range(5, 358, 8)]
    times = pd.DatetimeIndex(times)
    rng = np.random.default_rng(0)
    data = rng.lognormal(size=(len(times), 6, 6))
    da = xr.DataArray(data, dims=("time", "row", "col"), coords={"time": times})
    lat = np.linspace(10, 15, 6)
    lon = np.linspace(-20, -15, 6)
    cycles, *_rest = compute_seasonal_cycles(da, lat, lon, percentile=50)
    periods = _rest[2]
    assert 46 not in periods and len(periods) == 45
    assert cycles.shape[1] == 45
    assert np.isfinite(cycles).all()


def test_fixed_climatological_thresholds_constant_over_time():
    from src.preprocessing.thresholds import fixed_climatological_thresholds
    rng = np.random.default_rng(1)
    data = rng.lognormal(size=(30, 10, 10))
    thr = fixed_climatological_thresholds(data, [85, 99])
    clim = data.mean(axis=0)
    assert thr[85] == pytest.approx(np.percentile(clim, 85))
    assert thr[99] > thr[85]


def test_bootstrap_fixed_threshold_lets_area_change():
    from src.statistics.significance import bootstrap_patch_metrics
    area = np.ones((10, 10))
    low = np.full((10, 10), 1.0)
    high = np.full((10, 10), 1.0)
    high[:5] = 5.0
    # fixed threshold: area differs between maps; pooled percentile: same fraction
    a_low = bootstrap_patch_metrics(low, area, n_boot=50, threshold=2.0)["area_km2"]["median"]
    a_high = bootstrap_patch_metrics(high, area, n_boot=50, threshold=2.0)["area_km2"]["median"]
    assert a_low == 0 and a_high > 30
