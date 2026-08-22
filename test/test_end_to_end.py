import numpy as np

from tcrr.config import TCRRConfig
from tcrr.model import train_tcrr_from_series


def synthetic(T=360, L=12, seed=7):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 8*np.pi, T)
    b = np.stack([np.sin(t), np.cos(0.5*t), np.sin(0.2*t + 1)], axis=1)
    w = rng.normal(size=(3, L))
    x = b @ w + 0.03*rng.normal(size=(T, L))
    return x - x.min() + 0.1


def test_agglomerative_end_to_end():
    cfg = TCRRConfig(
        method="agglomerative",
        seq_length=20,
        cluster_min=2,
        cluster_max=3,
        rf_n_estimators=10,
        rf_max_depth=6,
        rf_min_samples_leaf=1,
        rf_min_samples_split=2,
        rf_n_jobs=1,
    )
    result = train_tcrr_from_series(synthetic(), cfg)
    assert result.model.selected_k in {2, 3}
    assert np.isfinite(result.test_clean_metrics["rmse"])
    assert result.prepared.y_test.shape == result.model.predict_scaled_windows(result.prepared.X_test).shape


def test_no_clustering_end_to_end():
    cfg = TCRRConfig(
        method="none",
        seq_length=20,
        rf_n_estimators=10,
        rf_max_depth=6,
        rf_min_samples_leaf=1,
        rf_min_samples_split=2,
        rf_n_jobs=1,
    )
    result = train_tcrr_from_series(synthetic(), cfg)
    assert result.model.global_model is not None
    assert np.isfinite(result.test_noisy_metrics["rmse"])
