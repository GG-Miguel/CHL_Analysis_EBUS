"""Area-weighted-free averaging of gridded fields onto regular lat/lon cells."""

from __future__ import annotations

import numpy as np


def average_to_cells(vals, lat, lon, area, deg, extent, min_frac=0.25):
    """Average a (time, y, x) field onto a regular ``deg`` grid over ``extent``.

    ``extent`` = [lon_min, lon_max, lat_min, lat_max]. A cell value at each
    time step is the mean of its valid native pixels and is kept only if at
    least ``min_frac`` of the cell's ocean pixels (pixels with any valid value)
    are valid at that step. Works for regular grids (1-D lon) and the MODIS
    equal-area bin grid (2-D lon with NaN padding).

    Returns (cells (time, ny, nx), cell-centre lat (ny,), lon (nx,),
    cell ocean area (ny, nx) = sum of native pixel areas).
    """
    from scipy import sparse
    vals = np.asarray(vals)
    lat2 = np.broadcast_to(np.asarray(lat)[:, None], vals.shape[1:]).ravel()
    lon = np.asarray(lon)
    lon2 = (lon if lon.ndim == 2 else np.broadcast_to(lon, vals.shape[1:])).ravel()
    a = np.asarray(area).ravel()
    ocean = np.isfinite(vals).any(axis=0).ravel() & np.isfinite(lon2) & np.isfinite(a)
    lat_e = np.arange(extent[2], extent[3] + deg / 2, deg)
    lon_e = np.arange(extent[0], extent[1] + deg / 2, deg)
    iy = np.clip(np.floor((lat2[ocean] - extent[2]) / deg).astype(int), 0, lat_e.size - 2)
    ix = np.clip(np.floor((lon2[ocean] - extent[0]) / deg).astype(int), 0, lon_e.size - 2)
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
        mean = np.where((cnt >= min_frac * tot) & (tot > 0), sums / cnt, np.nan)
    cells = mean.T.reshape(vals.shape[0], ny, nx).astype(np.float32)
    cell_area = (A @ a[ocean].astype(np.float64)).reshape(ny, nx)
    cell_area[tot.reshape(ny, nx) == 0] = np.nan
    return cells, (lat_e[:-1] + deg / 2), (lon_e[:-1] + deg / 2), cell_area
