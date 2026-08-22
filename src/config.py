from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class TCRRConfig:
    """Configuration matching the defaults used in the final TCRR notebook."""

    method: str = "agglomerative"
    seq_length: int = 40
    test_size: float = 0.40
    val_size: float = 0.30
    snr_db: float = 0.0
    noise_seed: int = 123

    cluster_min: int = 2
    cluster_max: int = 10
    gmm_random_state: int = 2
    spectral_random_state: int = 42

    hdbscan_min_cluster_sizes: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10)
    hdbscan_min_samples: Tuple[Optional[int], ...] = (None, 2, 3, 5, 8)
    hdbscan_pca_dim: int = 50

    rf_n_estimators: int = 800
    rf_max_depth: Optional[int] = 18
    rf_min_samples_leaf: int = 5
    rf_min_samples_split: int = 30
    rf_max_features: float = 0.5
    rf_bootstrap: bool = True
    rf_random_state: int = 42
    rf_n_jobs: int = -1

    def validate(self) -> None:
        allowed = {"agglomerative", "gmm", "spectral", "none", "hdbscan"}
        if self.method not in allowed:
            raise ValueError(f"method must be one of {sorted(allowed)}; got {self.method!r}")
        if self.seq_length <= 0:
            raise ValueError("seq_length must be positive")
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must be in (0, 1)")
        if not 0.0 < self.val_size < 1.0:
            raise ValueError("val_size must be in (0, 1)")
        if self.cluster_min < 2 or self.cluster_max < self.cluster_min:
            raise ValueError("invalid cluster candidate range")

    def rf_kwargs(self) -> dict:
        return {
            "n_estimators": self.rf_n_estimators,
            "max_depth": self.rf_max_depth,
            "min_samples_leaf": self.rf_min_samples_leaf,
            "min_samples_split": self.rf_min_samples_split,
            "max_features": self.rf_max_features,
            "bootstrap": self.rf_bootstrap,
            "random_state": self.rf_random_state,
            "n_jobs": self.rf_n_jobs,
        }
