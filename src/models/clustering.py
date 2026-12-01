import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import hdbscan

from src.utils.config import R_EARTH_KM


def extract_high_chl_pixels(
    chl_2d: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    percentile: float = 85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Select pixels at or above the ``percentile`` of all valid pixels in ``chl_2d``.

    The percentile is taken over every non-NaN pixel of the field passed in,
    so pass the FULL (unmasked) field: if ``chl_2d`` is already restricted to
    the P85 active-domain mask, P90 becomes the top 10 % of the top 15 %.
    """
    valid = ~np.isnan(chl_2d)
    if not valid.any():
        return np.array([]), np.array([]), np.array([]), np.nan

    threshold = float(np.nanpercentile(chl_2d[valid], percentile))
    mask = (chl_2d >= threshold) & valid

    if lat.ndim == 1 and lon.ndim == 2:
        lat_2d = lat[:, np.newaxis] * np.ones_like(lon)
        lon_2d = lon
    elif lat.ndim == 1 and lon.ndim == 1:
        lat_2d, lon_2d = np.meshgrid(lat, lon, indexing="ij")
    else:
        lat_2d, lon_2d = lat, lon

    ys, xs = np.where(mask)
    lat_sel = lat_2d[ys, xs]
    lon_sel = lon_2d[ys, xs]
    chl_sel = chl_2d[ys, xs]

    return lat_sel, lon_sel, chl_sel, threshold


def cluster_pixels_hdbscan(
    lat: np.ndarray,
    lon: np.ndarray,
    min_cluster_size: int = 300,
    min_samples: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    if len(lat) < min_cluster_size:
        return np.full(len(lat), -1, dtype=int), np.zeros(len(lat), dtype=float)

    coords = np.column_stack([lat, lon])
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(coords)
    probabilities = clusterer.probabilities_
    return labels, probabilities


def cluster_pixels_kmeans(
    lat: np.ndarray,
    lon: np.ndarray,
    k: int = 2,
    seed: int = 0,
) -> np.ndarray:
    if len(lat) < k:
        return np.full(len(lat), -1, dtype=int)

    coords = np.column_stack([lat, lon])
    scaler = StandardScaler()
    coords_scaled = scaler.fit_transform(coords)

    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(coords_scaled)
    return labels


def compute_cluster_centers(
    labels: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    chl: np.ndarray,
    pixel_area_km2: float | None = None,
) -> pd.DataFrame:
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels >= 0]

    if len(unique_labels) == 0:
        return pd.DataFrame(
            columns=[
                "cluster", "center_lat", "center_lon", "mean_chl",
                "median_chl", "n_pixels", "area_km2", "lat_std", "lon_std",
            ]
        )

    records = []
    for cl in unique_labels:
        mask = labels == cl
        cl_lat = lat[mask]
        cl_lon = lon[mask]
        cl_chl = chl[mask]

        if pixel_area_km2 is not None:
            area = float(np.sum(mask) * pixel_area_km2)
        else:
            dlat = np.abs(np.median(np.diff(np.sort(np.unique(lat))))) if len(np.unique(lat)) > 1 else 0.04166
            mean_lat_rad = np.deg2rad(np.mean(cl_lat))
            dlat_rad = np.deg2rad(dlat)
            dlon_rad = dlat_rad
            # NOTE: assumes a regular lat/lon grid; on the MODIS equal-area bin
            # grid pass pixel_area_km2 (constant bin area) instead.
            pix_area = R_EARTH_KM**2 * np.cos(mean_lat_rad) * dlat_rad * dlon_rad
            area = float(np.sum(mask) * pix_area)

        records.append({
            "cluster": int(cl),
            "center_lat": float(np.mean(cl_lat)),
            "center_lon": float(np.mean(cl_lon)),
            "mean_chl": float(np.nanmean(cl_chl)),
            "median_chl": float(np.nanmedian(cl_chl)),
            "n_pixels": int(np.sum(mask)),
            "area_km2": area,
            "lat_std": float(np.std(cl_lat)),
            "lon_std": float(np.std(cl_lon)),
        })

    return pd.DataFrame(records).sort_values("center_lat", ascending=False).reset_index(drop=True)


def _silhouette(X: np.ndarray, labels: np.ndarray, sample_size: int | None, seed: int) -> float:
    """Silhouette score, subsampled when there are more than ``sample_size`` points."""
    if sample_size is not None and len(X) > sample_size:
        return float(silhouette_score(X, labels, sample_size=sample_size, random_state=seed))
    return float(silhouette_score(X, labels))


def select_optimal_k(
    lat: np.ndarray,
    lon: np.ndarray,
    k_range: range = range(2, 6),
    seed: int = 0,
    silhouette_sample_size: int | None = 10000,
) -> pd.DataFrame:
    coords = np.column_stack([lat, lon])
    scaler = StandardScaler()
    coords_scaled = scaler.fit_transform(coords)

    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(coords_scaled)
        sil = _silhouette(coords_scaled, labels, silhouette_sample_size, seed)
        records.append({"k": k, "silhouette": sil, "inertia": km.inertia_})

    return pd.DataFrame(records)


def _match_clusters_by_latitude(centers_df: pd.DataFrame) -> pd.DataFrame:
    if len(centers_df) == 0:
        return centers_df
    return centers_df.sort_values("center_lat", ascending=False).reset_index(drop=True)


def _match_to_reference(
    centers_df: pd.DataFrame,
    ref_centers: np.ndarray,
) -> pd.DataFrame:
    if len(centers_df) == 0:
        return centers_df

    result = centers_df.copy()
    assigned = set()
    new_labels = {}

    for ref_idx in range(len(ref_centers)):
        ref_lat, ref_lon = ref_centers[ref_idx]
        best_dist = np.inf
        best_cl = None
        for _, row in result.iterrows():
            cl = row["cluster"]
            if cl in assigned:
                continue
            dist = np.hypot(row["center_lat"] - ref_lat, row["center_lon"] - ref_lon)
            if dist < best_dist:
                best_dist = dist
                best_cl = cl
        if best_cl is not None:
            new_labels[best_cl] = ref_idx
            assigned.add(best_cl)

    result["cluster"] = result["cluster"].map(new_labels).fillna(-1).astype(int)
    return result[result["cluster"] >= 0].reset_index(drop=True)


def run_yearly_clustering(
    chl_da,
    lat: np.ndarray,
    lon: np.ndarray,
    percentile: float = 85,
    method: str = "hdbscan",
    k: int = 2,
    min_cluster_size: int = 300,
    min_samples: int = 50,
    seed: int = 0,
    reference_centers: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = np.unique(chl_da.time.dt.year.values)

    if reference_centers is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            chl_clim = np.nanmean(chl_da.values, axis=0)
        lat_ref, lon_ref, chl_ref, _ = extract_high_chl_pixels(chl_clim, lat, lon, percentile)
        if len(lat_ref) > 0:
            if method == "hdbscan":
                ref_labels, _ = cluster_pixels_hdbscan(
                    lat_ref, lon_ref,
                    min_cluster_size=min_cluster_size,
                    min_samples=min_samples,
                )
            else:
                ref_labels = cluster_pixels_kmeans(lat_ref, lon_ref, k=k, seed=seed)
            ref_df = compute_cluster_centers(ref_labels, lat_ref, lon_ref, chl_ref)
            if len(ref_df) > 0:
                reference_centers = ref_df[["center_lat", "center_lon"]].values

    yearly_records = []
    all_yearly_centers = []

    for y in years:
        yearly = chl_da.sel(time=str(y))
        vals = yearly.values
        if np.all(np.isnan(vals)):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            chl_ann = np.nanmean(vals, axis=0)
        ann_valid = chl_ann[~np.isnan(chl_ann)]
        if len(ann_valid) == 0:
            continue

        lat_sel, lon_sel, chl_sel, threshold = extract_high_chl_pixels(
            chl_ann, lat, lon, percentile
        )

        if len(lat_sel) == 0:
            continue

        if method == "hdbscan":
            labels, _ = cluster_pixels_hdbscan(
                lat_sel, lon_sel,
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
            )
        elif method == "kmeans":
            labels = cluster_pixels_kmeans(lat_sel, lon_sel, k=k, seed=seed)
        else:
            raise ValueError(f"Unknown method: {method}")

        n_clusters = len(np.unique(labels[labels >= 0]))
        centers = compute_cluster_centers(labels, lat_sel, lon_sel, chl_sel)

        yearly_records.append({
            "year": y,
            "threshold": threshold,
            "n_high_chl_pixels": len(lat_sel),
            "n_clusters": n_clusters,
            "method": method,
        })

        if len(centers) > 0:
            if reference_centers is not None:
                centers_matched = _match_to_reference(centers, reference_centers)
            else:
                centers_matched = _match_clusters_by_latitude(centers)
            centers_matched["year"] = y
            centers_matched["method"] = method
            all_yearly_centers.append(centers_matched)

    yearly_df = pd.DataFrame(yearly_records)

    if len(all_yearly_centers) == 0:
        return yearly_df, pd.DataFrame()

    centers_all = pd.concat(all_yearly_centers, ignore_index=True)

    agg_records = []
    for cl_id in sorted(centers_all["cluster"].unique()):
        cl_data = centers_all[centers_all["cluster"] == cl_id]
        agg_records.append({
            "cluster": cl_id,
            "mean_center_lat": float(cl_data["center_lat"].mean()),
            "mean_center_lon": float(cl_data["center_lon"].mean()),
            "std_center_lat": float(cl_data["center_lat"].std()),
            "std_center_lon": float(cl_data["center_lon"].std()),
            "mean_chl": float(cl_data["mean_chl"].mean()),
            "mean_area_km2": float(cl_data["area_km2"].mean()),
            "n_years": len(cl_data),
            "method": method,
        })

    aggregated_df = pd.DataFrame(agg_records)
    return yearly_df, aggregated_df


def compute_seasonal_cycles(
    chl_da,
    lat: np.ndarray,
    lon: np.ndarray,
    percentile: float = 97,
    temporal_resolution: str = "8day",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute climatological seasonal cycle vectors for each pixel.

    Parameters
    ----------
    chl_da : xr.DataArray
        Chlorophyll time series
    lat, lon : np.ndarray
        Coordinate arrays
    percentile : float
        Only include pixels whose climatological mean is at or above this
        percentile of all valid pixels in ``chl_da``. Pass the FULL
        (unmasked) field so the percentile refers to the whole domain; on a
        field already masked to the P85 active domain, P90 would select the
        top 10 % of the top 15 % instead of the top 10 % of the field.
    temporal_resolution : str
        "8day" (46 periods/year) or "monthly" (12 periods/year)

    Returns
    -------
    cycles : np.ndarray
        Shape (n_valid_pixels, n_periods) - seasonal cycle for each pixel
    lat_sel, lon_sel : np.ndarray
        Coordinates of valid pixels
    periods : np.ndarray
        Period indices (1-46 for 8day, 1-12 for monthly)
    ys, xs : np.ndarray
        Row and column indices of selected pixels in the original grid
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        chl_clim = np.nanmean(chl_da.values, axis=0)

    valid = ~np.isnan(chl_clim)
    if not valid.any():
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    threshold = float(np.nanpercentile(chl_clim[valid], percentile))
    mask = (chl_clim >= threshold) & valid

    if lat.ndim == 1 and lon.ndim == 2:
        lat_2d = lat[:, np.newaxis] * np.ones_like(lon)
        lon_2d = lon
    elif lat.ndim == 1 and lon.ndim == 1:
        lat_2d, lon_2d = np.meshgrid(lat, lon, indexing="ij")
    else:
        lat_2d, lon_2d = lat, lon

    ys, xs = np.where(mask)
    lat_sel = lat_2d[ys, xs]
    lon_sel = lon_2d[ys, xs]

    if temporal_resolution == "monthly":
        periods = np.arange(1, 13)
        groupby = "time.month"
    else:
        periods = np.arange(1, 47)
        groupby = "time.dayofyear"

    cycles_list = []
    kept_periods = []
    for period in periods:
        if temporal_resolution == "monthly":
            period_data = chl_da.sel(time=chl_da.time.dt.month == period)
        else:
            doy_start = (period - 1) * 8 + 1
            doy_end = period * 8
            period_data = chl_da.sel(
                time=(chl_da.time.dt.dayofyear >= doy_start) &
                     (chl_da.time.dt.dayofyear <= doy_end)
            )

        # Skip periods with no time steps at all (e.g. MODIS 8-day composites are
        # time-stamped mid-period, DOY 5…357, so period 46 never occurs); an
        # all-NaN column would otherwise be filled with 0 by _zscore_cycles.
        if period_data.sizes["time"] == 0:
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            period_mean = np.nanmean(period_data.values, axis=0)

        period_values = period_mean[ys, xs]
        cycles_list.append(period_values)
        kept_periods.append(period)

    cycles = np.column_stack(cycles_list)
    periods = np.asarray(kept_periods)
    return cycles, lat_sel, lon_sel, periods, ys, xs


def compute_correlation_distance(cycles: np.ndarray) -> np.ndarray:
    """
    Compute pairwise distance matrix using 1 - Pearson correlation.

    Parameters
    ----------
    cycles : np.ndarray
        Shape (n_pixels, n_periods)

    Returns
    -------
    dist_matrix : np.ndarray
        Shape (n_pixels, n_pixels) - distance matrix
    """
    from scipy.spatial.distance import pdist, squareform

    cycles_clean = cycles.copy()
    nan_mask = np.isnan(cycles_clean)
    row_means = np.nanmean(cycles_clean, axis=1, keepdims=True)
    cycles_clean[nan_mask] = 0

    centered = cycles_clean - row_means
    norms = np.sqrt(np.sum(centered**2, axis=1, keepdims=True))
    norms[norms == 0] = 1.0
    normalized = centered / norms

    corr_matrix = normalized @ normalized.T
    corr_matrix = np.clip(corr_matrix, -1.0, 1.0)
    dist_matrix = 1.0 - corr_matrix
    np.fill_diagonal(dist_matrix, 0.0)

    return dist_matrix.astype(np.float64)


def _zscore_cycles(cycles: np.ndarray) -> np.ndarray:
    """Z-score normalize each pixel's seasonal cycle (row-wise)."""
    out = cycles.copy()
    nan_mask = np.isnan(out)
    row_mean = np.nanmean(out, axis=1, keepdims=True)
    row_std = np.nanstd(out, axis=1, keepdims=True)
    row_std[row_std == 0] = 1.0
    out = (out - row_mean) / row_std
    out[nan_mask] = 0
    return out.astype(np.float64)


def cluster_seasonal_hdbscan(
    cycles: np.ndarray,
    min_cluster_size: int = 100,
    min_samples: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cluster pixels by seasonal cycle similarity using HDBSCAN.
    Z-scores cycles internally and uses Euclidean distance
    (equivalent to correlation distance on normalized data).

    Parameters
    ----------
    cycles : np.ndarray
        Shape (n_pixels, n_periods) - raw seasonal cycle vectors
    min_cluster_size, min_samples : int
        HDBSCAN parameters

    Returns
    -------
    labels : np.ndarray
        Cluster labels (-1 for noise)
    probabilities : np.ndarray
        Membership probabilities
    """
    n = cycles.shape[0]
    if n < min_cluster_size:
        return np.full(n, -1, dtype=int), np.zeros(n, dtype=float)

    cycles_z = _zscore_cycles(cycles)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(cycles_z)
    probabilities = clusterer.probabilities_
    return labels, probabilities


def cluster_seasonal_hdbscan_pca(
    cycles: np.ndarray,
    min_cluster_size: int = 500,
    min_samples: int = 100,
    n_components: int | None = 3,
    cluster_selection_method: str = "leaf",
) -> tuple[np.ndarray, np.ndarray, object, object]:
    """
    Cluster pixels by seasonal cycle similarity using HDBSCAN on PCA-reduced
    z-scored cycles.

    Parameters
    ----------
    cycles : np.ndarray
        Shape (n_pixels, n_periods) - raw seasonal cycle vectors
    min_cluster_size : int
        Minimum cluster size for HDBSCAN
    min_samples : int
        Minimum samples for core distance
    n_components : int or None
        Number of PCA components. If None, auto-selects components explaining
        >=90% variance. Default 3 (optimal per DBCV grid search).
    cluster_selection_method : str
        "eom" (Excess of Mass) or "leaf" (fine-grained). Default "leaf".

    Returns
    -------
    labels : np.ndarray
        Cluster labels (-1 for noise)
    probabilities : np.ndarray
        Membership probabilities
    pca : PCA
        Fitted PCA object
    clusterer : HDBSCAN
        Fitted HDBSCAN object
    """
    from sklearn.decomposition import PCA

    n = cycles.shape[0]
    if n < min_cluster_size:
        return np.full(n, -1, dtype=int), np.zeros(n, dtype=float), None, None

    cycles_z = _zscore_cycles(cycles)

    if n_components is None:
        pca_full = PCA()
        pca_full.fit(cycles_z)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        n_components = int(np.searchsorted(cumvar, 0.90) + 1)

    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(cycles_z)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method=cluster_selection_method,
    )
    labels = clusterer.fit_predict(scores)
    probabilities = clusterer.probabilities_
    return labels, probabilities, pca, clusterer


def cluster_seasonal_kmeans(
    cycles: np.ndarray,
    k: int = 2,
    seed: int = 0,
) -> np.ndarray:
    """
    Cluster pixels by seasonal cycle using K-means on normalized cycles.

    Parameters
    ----------
    cycles : np.ndarray
        Shape (n_pixels, n_periods)
    k : int
        Number of clusters
    seed : int
        Random seed

    Returns
    -------
    labels : np.ndarray
        Cluster labels
    """
    n = cycles.shape[0]
    if n < k:
        return np.full(n, -1, dtype=int)

    cycles_norm = cycles.copy()
    for i in range(n):
        valid = ~np.isnan(cycles_norm[i])
        if valid.any():
            mean_val = np.nanmean(cycles_norm[i, valid])
            std_val = np.nanstd(cycles_norm[i, valid])
            if std_val > 0:
                cycles_norm[i, valid] = (cycles_norm[i, valid] - mean_val) / std_val

    nan_mask = np.isnan(cycles_norm)
    cycles_norm[nan_mask] = 0

    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(cycles_norm)
    return labels


def select_optimal_k_seasonal(
    cycles: np.ndarray,
    k_range: range = range(2, 6),
    seed: int = 0,
    silhouette_sample_size: int | None = 10000,
) -> pd.DataFrame:
    """
    Select optimal k for seasonal cycle clustering using silhouette score.

    The silhouette is O(n^2); with more than ``silhouette_sample_size``
    pixels it is estimated on a random subsample (None = use all pixels).
    """
    cycles_norm = cycles.copy()
    n = cycles.shape[0]
    for i in range(n):
        valid = ~np.isnan(cycles_norm[i])
        if valid.any():
            mean_val = np.nanmean(cycles_norm[i, valid])
            std_val = np.nanstd(cycles_norm[i, valid])
            if std_val > 0:
                cycles_norm[i, valid] = (cycles_norm[i, valid] - mean_val) / std_val

    nan_mask = np.isnan(cycles_norm)
    cycles_norm[nan_mask] = 0

    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(cycles_norm)
        sil = _silhouette(cycles_norm, labels, silhouette_sample_size, seed)
        records.append({"k": k, "silhouette": sil, "inertia": km.inertia_})

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Harmonic smoothing + Gaussian mixture (alternative to HDBSCAN, notebook 11)
# ---------------------------------------------------------------------------
def harmonic_smooth_cycles(
    cycles: np.ndarray,
    periods: np.ndarray,
    n_harmonics: int = 3,
    min_valid: int = 20,
    log: bool = True,
    period_days: float = 8.0,
) -> dict:
    """Fit mean + ``n_harmonics`` annual harmonics to each pixel's 8-day cycle.

    Each row of ``cycles`` (n_pixels, n_periods) is fitted by least squares on
    its valid periods only, so empty periods are filled by the fit instead of
    being set to 0 after z-scoring (as ``_zscore_cycles`` does). With
    ``log=True`` the fit is done on log10(Chl), the usual scale for
    chlorophyll (lognormal, sharp blooms).

    The time of period k is its mid-composite day of year, (k - 0.5) * 8 - 0.5
    (MODIS composites are dated DOY 5, 13, ..., 357).

    Returns dict with
        smooth   (n_pixels, n_periods) fitted cycle (log10 if ``log``); NaN rows
                 for pixels with fewer than ``min_valid`` valid periods
        coefs    (n_pixels, 1 + 2 * n_harmonics): mean, cos/sin per harmonic
        r2       variance of the valid periods explained by the fit
        n_valid  number of valid periods per pixel
        amplitude  max - min of the fitted cycle; with ``log=True`` this is
                 log10(peak / trough), the fold change of the seasonal cycle
        strength std of the fitted cycle (in log10 units if ``log``)
    """
    y = np.asarray(cycles, dtype=float)
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(y > 0, np.log10(y), np.nan)
    doy = (np.asarray(periods, dtype=float) - 0.5) * period_days - 0.5
    w = 2 * np.pi * doy / 365.25
    cols = [np.ones_like(w)]
    for h in range(1, n_harmonics + 1):
        cols += [np.cos(h * w), np.sin(h * w)]
    X = np.column_stack(cols)  # (n_periods, n_coef)
    valid = np.isfinite(y)
    n_valid = valid.sum(axis=1)
    yz = np.where(valid, y, 0.0)
    W = valid.astype(float)
    XtWX = np.einsum("pk,np,pj->nkj", X, W, X)
    XtWy = np.einsum("pk,np->nk", X, W * yz)
    ok = n_valid >= max(min_valid, X.shape[1] + 1)
    coefs = np.full((y.shape[0], X.shape[1]), np.nan)
    coefs[ok] = np.linalg.solve(XtWX[ok], XtWy[ok][..., None])[..., 0]
    smooth = coefs @ X.T
    with np.errstate(invalid="ignore", divide="ignore"):
        resid = np.where(valid, y - smooth, np.nan)
        ss_res = np.nansum(resid ** 2, axis=1)
        ym = np.nanmean(np.where(valid, y, np.nan), axis=1, keepdims=True)
        ss_tot = np.nansum(np.where(valid, (y - ym) ** 2, np.nan), axis=1)
        r2 = np.where(ok & (ss_tot > 0), 1 - ss_res / ss_tot, np.nan)
    smooth[~ok] = np.nan
    amp = np.full(y.shape[0], np.nan)
    sd = np.full(y.shape[0], np.nan)
    amp[ok] = smooth[ok].max(axis=1) - smooth[ok].min(axis=1)
    sd[ok] = smooth[ok].std(axis=1)
    return {"smooth": smooth, "coefs": coefs, "r2": r2, "n_valid": n_valid,
            "amplitude": amp, "strength": sd}


def seasonal_shape_features(
    smooth: np.ndarray,
    amplitude: np.ndarray | None = None,
    n_components: int | None = None,
    var_target: float = 0.99,
    amplitude_weight: float = 1.0,
) -> tuple[np.ndarray, object]:
    """PCA features of the z-scored smoothed cycles (shape), optionally + amplitude.

    Rows with NaN must be removed beforehand. Z-scoring keeps only the shape
    (timing) of the cycle; ``amplitude`` (e.g. log10 peak/trough from
    ``harmonic_smooth_cycles``) is standardised and appended as one extra
    column scaled to the std of PC1 times ``amplitude_weight``, so weakly and
    strongly seasonal regions with the same timing can be told apart
    (``amplitude_weight=0`` or ``amplitude=None`` = shape only).
    """
    from sklearn.decomposition import PCA
    z = smooth - smooth.mean(axis=1, keepdims=True)
    sd = z.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    z = z / sd
    pca = PCA(n_components=n_components) if n_components else PCA()
    scores = pca.fit_transform(z)
    if not n_components:
        k = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), var_target) + 1)
        scores = scores[:, :k]
    if amplitude is not None and amplitude_weight > 0:
        a = (amplitude - amplitude.mean()) / (amplitude.std() or 1.0)
        scores = np.column_stack([scores, a * scores[:, 0].std() * amplitude_weight])
    return scores, pca


def gmm_select_k(
    X: np.ndarray,
    k_range=range(2, 9),
    seed: int = 0,
    n_init: int = 3,
    covariance_type: str = "full",
) -> pd.DataFrame:
    """BIC/AIC and subsampled silhouette of Gaussian mixtures for each k."""
    from sklearn.mixture import GaussianMixture
    rows = []
    for k in k_range:
        g = GaussianMixture(n_components=k, covariance_type=covariance_type,
                            n_init=n_init, random_state=seed).fit(X)
        lab = g.predict(X)
        rows.append({"k": k, "bic": g.bic(X), "aic": g.aic(X),
                     "silhouette": _silhouette(X, lab, 10000, seed) if len(np.unique(lab)) > 1 else np.nan,
                     "min_weight": float(g.weights_.min())})
    return pd.DataFrame(rows)


def cluster_seasonal_gmm(
    X: np.ndarray,
    k: int,
    seed: int = 0,
    n_init: int = 5,
    covariance_type: str = "full",
):
    """Gaussian mixture on seasonal features. Every pixel gets a label (no noise)
    and a posterior probability per cluster. Labels are ordered by the cluster
    mean of the first feature (PC1) so they are reproducible between runs.

    Returns labels (n,), posterior (n, k), fitted GaussianMixture.
    """
    from sklearn.mixture import GaussianMixture
    g = GaussianMixture(n_components=k, covariance_type=covariance_type,
                        n_init=n_init, random_state=seed).fit(X)
    post = g.predict_proba(X)
    order = np.argsort(g.means_[:, 0])
    post = post[:, order]
    labels = post.argmax(axis=1)
    return labels, post, g


# ---------------------------------------------------------------------------
# Spatially constrained Ward clustering (notebook 12)
# ---------------------------------------------------------------------------
def pixel_neighbour_graph(lat: np.ndarray, lon: np.ndarray, radius_deg: float = 0.065):
    """Sparse adjacency between selected pixels closer than ``radius_deg``.

    Distances use (lat, lon·cos(lat)) so the graph is valid on regular grids and
    on the MODIS equal-area bin grid (whose column index is not a longitude).
    The default (≈ 1.5 × the 1/24° pixel) links the 8 neighbours.
    Returns (graph, n_components).
    """
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import radius_neighbors_graph
    xy = np.column_stack([lat, lon * np.cos(np.deg2rad(lat))])
    g = radius_neighbors_graph(xy, radius=radius_deg, mode="connectivity", include_self=False)
    n_comp, _ = connected_components(g, directed=False)
    return g, int(n_comp)


def spatial_ward(
    X: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    k_values=(2, 3, 4, 5, 6),
    radius_deg: float = 0.065,
) -> tuple[dict, dict]:
    """Ward clustering of features ``X`` constrained to merge only neighbours.

    The tree is built once and cut at every k in ``k_values`` (regions made of
    connected pixels). If the neighbour graph has several components (e.g.
    Iberia vs Africa), scikit-learn links them to finish the tree, so a region
    can still contain separate patches at the top of the tree.

    Returns ({k: labels}, info) with info = {n_components, merge_heights}.
    """
    import warnings as _w
    from sklearn.cluster import AgglomerativeClustering
    g, n_comp = pixel_neighbour_graph(lat, lon, radius_deg)
    kmin = min(k_values)
    with _w.catch_warnings():
        _w.simplefilter("ignore", UserWarning)
        model = AgglomerativeClustering(n_clusters=kmin, linkage="ward", connectivity=g,
                                        compute_full_tree=True, compute_distances=True).fit(X)
    n = X.shape[0]
    children = model.children_
    # cut the tree at each k by undoing the last (k - 1) merges
    out = {}
    for k in k_values:
        parent = np.arange(2 * n - 1)
        for i, (a, b) in enumerate(children[: n - k]):
            parent[a] = parent[b] = n + i
        while True:  # pointer doubling: each pass halves the remaining depth
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
        _, lab = np.unique(parent[:n], return_inverse=True)
        # order labels by mean latitude (south -> north) for reproducibility
        order = np.argsort([lat[lab == c].mean() for c in range(lab.max() + 1)])
        remap = np.empty_like(order); remap[order] = np.arange(order.size)
        out[k] = remap[lab]
    return out, {"n_components": n_comp, "merge_heights": model.distances_[-12:][::-1]}


# ---------------------------------------------------------------------------
# Noise / core classification on top of a GMM (notebook 11)
# ---------------------------------------------------------------------------
NOISE_CODES = {0: "core", 1: "ambiguous", 2: "atypical", 3: "spatially isolated"}


def gmm_noise_flags(
    gmm,
    X: np.ndarray,
    post: np.ndarray,
    labels: np.ndarray,
    graph=None,
    min_posterior: float = 0.8,
    loglik_pct: float = 5.0,
    min_same_neighbours: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Split GMM-labelled pixels into a core and three kinds of noise.

    ambiguous           max posterior < ``min_posterior`` (between two regimes)
    atypical            log-density under the whole mixture below its own
                        ``loglik_pct`` percentile (cycle unlike any regime)
    spatially isolated  fewer than ``min_same_neighbours`` of the pixel's
                        neighbours (``graph``) share its label
    core                none of the above

    A pixel with several flags gets the first in that order. Returns
    (codes, thresholds) with codes as in ``NOISE_CODES``.
    """
    ll = gmm.score_samples(X)
    ll_thr = float(np.percentile(ll, loglik_pct))
    codes = np.zeros(len(labels), dtype=int)
    isolated = np.zeros(len(labels), dtype=bool)
    if graph is not None:
        g = graph.tocsr()
        same = _same_label_counts(g, labels)
        deg = np.asarray(g.sum(axis=1)).ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            isolated = (deg > 0) & (same / deg < min_same_neighbours)
    codes[isolated] = 3
    codes[ll < ll_thr] = 2
    codes[post.max(axis=1) < min_posterior] = 1
    return codes, {"loglik_threshold": ll_thr, "min_posterior": min_posterior,
                   "min_same_neighbours": min_same_neighbours}


def _same_label_counts(g, labels):
    """Number of graph neighbours with the same label (sparse, memory-safe)."""
    coo = g.tocoo()
    hit = labels[coo.row] == labels[coo.col]
    return np.bincount(coo.row[hit], minlength=g.shape[0]).astype(float)
