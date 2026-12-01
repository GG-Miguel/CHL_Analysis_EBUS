"""Tests for spatially constrained Ward (src/models/clustering.py) and BatchSOM."""

import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score as ari

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.clustering import pixel_neighbour_graph, spatial_ward
from src.models.som import BatchSOM


def _strip(seed=0):
    """Coastal strip 10–30°N, 4 pixels wide; feature jumps at 17°N and 24°N."""
    rng = np.random.default_rng(seed)
    lat = np.repeat(np.arange(10, 30, 1 / 24), 4)
    lon = np.tile(-17 + np.arange(4) / 24, lat.size // 4)
    f = np.where(lat < 17, 0.0, np.where(lat < 24, 3.0, 6.0))
    X = np.column_stack([f + rng.normal(0, 0.3, lat.size), rng.normal(0, 0.3, lat.size)])
    return X, lat, lon


def test_neighbour_graph_is_connected_strip():
    _, lat, lon = _strip()
    g, n_comp = pixel_neighbour_graph(lat, lon)
    assert n_comp == 1
    assert 3 <= g.sum(axis=1).min() and g.sum(axis=1).max() <= 8


def test_spatial_ward_cuts_match_sklearn_and_are_nested_and_contiguous():
    X, lat, lon = _strip()
    labels, info = spatial_ward(X, lat, lon, k_values=(2, 3, 4))
    g, _ = pixel_neighbour_graph(lat, lon)
    for k in (2, 3, 4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=g).fit_predict(X)
        assert ari(labels[k], ref) == 1.0
        assert len(np.unique(labels[k])) == k
    # nested: every k+1 region lies inside one k region
    for k in (2, 3):
        for c in np.unique(labels[k + 1]):
            assert len(np.unique(labels[k][labels[k + 1] == c])) == 1
    # k = 3 recovers the three latitude segments, ordered south -> north
    truth = np.where(lat < 17, 0, np.where(lat < 24, 1, 2))
    assert ari(labels[3], truth) > 0.95
    assert labels[3][lat.argmin()] == 0 and labels[3][lat.argmax()] == 2
    assert info["n_components"] == 1


def test_batch_som_is_deterministic_and_topological():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 1, 3000)
    X = np.column_stack([t, 0.2 * np.sin(3 * t), rng.normal(0, 0.02, t.size)])
    s1 = BatchSOM(rows=2, cols=8, epochs=30).fit(X)
    s2 = BatchSOM(rows=2, cols=8, epochs=30).fit(X)
    np.testing.assert_allclose(s1.weights_, s2.weights_)
    assert s1.topographic_error(X) < 0.05  # 1-D data on a 2-row grid: no folding
    init_qe = np.mean(np.min(np.linalg.norm(X[:, None] - s1._init(X)[None], axis=2), axis=1))
    assert s1.quantization_error(X) < init_qe
    # the main gradient (t) is ordered along the longer grid axis
    node_t = s1.weights_[:, 0].reshape(2, 8).mean(axis=0)
    assert np.all(np.diff(node_t) > 0) or np.all(np.diff(node_t) < 0)


def test_gmm_noise_flags_categories():
    from sklearn.mixture import GaussianMixture
    from src.models.clustering import gmm_noise_flags
    X, lat, lon = _strip()
    g, _ = pixel_neighbour_graph(lat, lon)
    gm = GaussianMixture(3, random_state=0).fit(X)
    post = gm.predict_proba(X)
    lab = post.argmax(1)
    lab_noisy = lab.copy()
    lab_noisy[100] = (lab[100] + 1) % 3          # one pixel surrounded by another label
    codes, thr = gmm_noise_flags(gm, X, post, lab_noisy, graph=g, loglik_pct=5)
    assert codes[100] == 3
    assert 0.03 < np.mean(codes == 2) <= 0.06      # ~5 % lowest likelihood (minus overlaps)
    assert np.mean(codes == 0) > 0.85
