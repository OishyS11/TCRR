from __future__ import annotations

from typing import Optional
import numpy as np
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def cluster_taps(train_scaled: np.ndarray, method: str, k: int, *, gmm_random_state: int = 2, spectral_random_state: int = 42) -> np.ndarray:
    """Cluster tap time series using the algorithms/parameters from the final notebook."""
    tap = np.asarray(train_scaled, dtype=float).T
    if k > tap.shape[0]:
        raise ValueError(f"k={k} exceeds number of taps={tap.shape[0]}")

    if method == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k, metric="manhattan", linkage="average")
        return model.fit_predict(tap).astype(int)
    if method == "gmm":
        model = GaussianMixture(n_components=k, covariance_type="spherical", random_state=gmm_random_state)
        return model.fit_predict(tap).astype(int)
    if method == "spectral":
        # sklearn nearest-neighbors affinity requires n_neighbors < n_samples.
        n_neighbors = min(10, max(1, tap.shape[0] - 1))
        model = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            random_state=spectral_random_state,
            n_neighbors=n_neighbors,
        )
        return model.fit_predict(tap).astype(int)
    raise ValueError(f"Unsupported fixed-K clustering method: {method}")


def hdbscan_features(train_scaled: np.ndarray, pca_dim: int = 50, random_state: int = 42) -> np.ndarray:
    """Reproduce the HDBSCAN tap preprocessing in the final notebook."""
    tap = np.asarray(train_scaled, dtype=float).T
    tap = (tap - tap.mean(axis=1, keepdims=True)) / (tap.std(axis=1, keepdims=True) + 1e-8)
    effective_dim = min(int(pca_dim), tap.shape[0], tap.shape[1])
    if effective_dim < 1:
        raise ValueError("PCA dimension is empty")
    tap_feat = PCA(n_components=effective_dim, random_state=random_state).fit_transform(tap)
    return StandardScaler().fit_transform(tap_feat)


def hdbscan_labels(tap_feat: np.ndarray, min_cluster_size: int, min_samples: Optional[int]) -> np.ndarray:
    try:
        import hdbscan  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "HDBSCAN mode requires the optional dependency. Install with: pip install -e '.[hdbscan]'"
        ) from exc

    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    return model.fit_predict(tap_feat).astype(int)
