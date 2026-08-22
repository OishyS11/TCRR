from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

from .clustering import cluster_taps, hdbscan_features, hdbscan_labels
from .config import TCRRConfig
from .metrics import regression_metrics, rmse
from .preprocessing import (
    PreparedData,
    create_sequences_no_overlap,
    inverse_transform_global,
    prepare_final_notebook_data,
    transform_global,
)

ClusterModelMap = Dict[int, Tuple[RandomForestRegressor, np.ndarray]]


def _train_cluster_rf_models(
    Xw: np.ndarray,
    yw: np.ndarray,
    cluster_labels: np.ndarray,
    rf_kwargs: dict,
    *,
    include_noise: bool = True,
) -> ClusterModelMap:
    models: ClusterModelMap = {}
    for lab in np.unique(cluster_labels):
        if lab == -1 and not include_noise:
            continue
        indices = np.where(cluster_labels == lab)[0]
        if indices.size == 0:
            continue
        Xc = Xw[:, :, indices].reshape(Xw.shape[0], -1)
        yc = yw[:, indices]
        model = RandomForestRegressor(**rf_kwargs)
        model.fit(Xc, yc)
        models[int(lab)] = (model, indices.astype(int))
    return models


def _predict_from_clusters(Xw: np.ndarray, models: ClusterModelMap, n_taps: int) -> np.ndarray:
    y_pred = np.zeros((Xw.shape[0], n_taps), dtype=float)
    covered = np.zeros(n_taps, dtype=bool)
    for model, indices in models.values():
        Xc = Xw[:, :, indices].reshape(Xw.shape[0], -1)
        pred = np.asarray(model.predict(Xc))
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        y_pred[:, indices] = pred
        covered[indices] = True
    if not np.all(covered):
        missing = np.where(~covered)[0]
        raise RuntimeError(f"No trained regressor covers taps: {missing.tolist()}")
    return y_pred


@dataclass
class TCRRModel:
    """Serializable fitted TCRR model."""

    scaler: MinMaxScaler
    config: TCRRConfig
    n_taps: int
    method: str
    cluster_labels: Optional[np.ndarray] = None
    cluster_models: ClusterModelMap = field(default_factory=dict)
    global_model: Optional[RandomForestRegressor] = None
    selected_k: Optional[int] = None
    selected_hdbscan: Optional[Tuple[int, Optional[int]]] = None

    def predict_scaled_windows(self, X_scaled: np.ndarray) -> np.ndarray:
        X_scaled = np.asarray(X_scaled, dtype=float)
        if X_scaled.ndim != 3:
            raise ValueError(f"Expected X with shape (N,W,L), got {X_scaled.shape}")
        if X_scaled.shape[2] != self.n_taps:
            raise ValueError(f"Expected {self.n_taps} taps, got {X_scaled.shape[2]}")
        if self.method == "none":
            if self.global_model is None:
                raise RuntimeError("global_model is missing")
            return np.asarray(self.global_model.predict(X_scaled.reshape(X_scaled.shape[0], -1)))
        return _predict_from_clusters(X_scaled, self.cluster_models, self.n_taps)

    def predict_raw_series(self, raw_series: np.ndarray) -> Dict[str, np.ndarray]:
        raw_series = np.asarray(raw_series, dtype=float)
        scaled = transform_global(self.scaler, raw_series)
        X, y_scaled = create_sequences_no_overlap(scaled, self.config.seq_length)
        y_pred_scaled = self.predict_scaled_windows(X)
        return {
            "y_true_scaled": y_scaled,
            "y_pred_scaled": y_pred_scaled,
            "y_true_raw": inverse_transform_global(self.scaler, y_scaled),
            "y_pred_raw": inverse_transform_global(self.scaler, y_pred_scaled),
        }


@dataclass
class TCRRTrainingResult:
    model: TCRRModel
    prepared: PreparedData
    selection_history: List[Dict[str, Any]]
    validation_metrics: Dict[str, float]
    test_clean_metrics: Dict[str, float]
    test_noisy_metrics: Dict[str, float]

    def summary(self) -> Dict[str, Any]:
        cfg = self.model.config
        return {
            "method": self.model.method,
            "selected_k": self.model.selected_k,
            "selected_hdbscan": self.model.selected_hdbscan,
            "seq_length": cfg.seq_length,
            "test_size": cfg.test_size,
            "val_size": cfg.val_size,
            "snr_db": cfg.snr_db,
            "n_taps": self.model.n_taps,
            "selection_history": self.selection_history,
            "validation": self.validation_metrics,
            "test_clean": self.test_clean_metrics,
            "test_noisy": self.test_noisy_metrics,
        }


def _fit_none(prepared: PreparedData, config: TCRRConfig) -> Tuple[TCRRModel, List[Dict[str, Any]]]:
    rf = RandomForestRegressor(**config.rf_kwargs())
    rf.fit(prepared.X_tr.reshape(prepared.X_tr.shape[0], -1), prepared.y_tr)
    return TCRRModel(
        scaler=prepared.scaler,
        config=config,
        n_taps=prepared.y_tr.shape[1],
        method="none",
        global_model=rf,
    ), []


def _fit_fixed_k(prepared: PreparedData, config: TCRRConfig) -> Tuple[TCRRModel, List[Dict[str, Any]]]:
    history: List[Dict[str, Any]] = []
    best_k: Optional[int] = None
    best_val = np.inf
    max_k = min(config.cluster_max, prepared.y_tr.shape[1])

    for k in range(config.cluster_min, max_k + 1):
        labels = cluster_taps(
            prepared.clustering_train_scaled,
            config.method,
            k,
            gmm_random_state=config.gmm_random_state,
            spectral_random_state=config.spectral_random_state,
        )
        models = _train_cluster_rf_models(prepared.X_tr, prepared.y_tr, labels, config.rf_kwargs())
        y_val_pred = _predict_from_clusters(prepared.X_val, models, prepared.y_tr.shape[1])
        val_rmse = rmse(prepared.y_val, y_val_pred)
        history.append({"k": k, "val_rmse": val_rmse, "clusters_trained": len(models)})
        if val_rmse < best_val:
            best_val = val_rmse
            best_k = k

    if best_k is None:
        raise RuntimeError("No valid cluster count was found")

    labels = cluster_taps(
        prepared.clustering_train_scaled,
        config.method,
        best_k,
        gmm_random_state=config.gmm_random_state,
        spectral_random_state=config.spectral_random_state,
    )
    models = _train_cluster_rf_models(prepared.X_tr, prepared.y_tr, labels, config.rf_kwargs())
    return TCRRModel(
        scaler=prepared.scaler,
        config=config,
        n_taps=prepared.y_tr.shape[1],
        method=config.method,
        cluster_labels=labels,
        cluster_models=models,
        selected_k=best_k,
    ), history


def _fit_hdbscan(prepared: PreparedData, config: TCRRConfig) -> Tuple[TCRRModel, List[Dict[str, Any]]]:
    feat = hdbscan_features(
        prepared.clustering_train_scaled,
        pca_dim=config.hdbscan_pca_dim,
        random_state=config.rf_random_state,
    )
    history: List[Dict[str, Any]] = []
    best_val = np.inf
    best: Optional[Tuple[int, Optional[int], np.ndarray]] = None

    for mcs in config.hdbscan_min_cluster_sizes:
        for ms in config.hdbscan_min_samples:
            labels = hdbscan_labels(feat, mcs, ms)
            n_clusters = len(set(labels.tolist())) - (1 if -1 in labels else 0)
            if n_clusters < 1:
                history.append({
                    "min_cluster_size": mcs,
                    "min_samples": ms,
                    "n_clusters": n_clusters,
                    "val_rmse": None,
                })
                continue
            models = _train_cluster_rf_models(
                prepared.X_tr, prepared.y_tr, labels, config.rf_kwargs(), include_noise=True
            )
            y_val_pred = _predict_from_clusters(prepared.X_val, models, prepared.y_tr.shape[1])
            val_rmse = rmse(prepared.y_val, y_val_pred)
            history.append({
                "min_cluster_size": mcs,
                "min_samples": ms,
                "n_clusters": n_clusters,
                "val_rmse": val_rmse,
            })
            if val_rmse < best_val:
                best_val = val_rmse
                best = (mcs, ms, labels.copy())

    if best is None:
        raise RuntimeError("HDBSCAN did not produce any non-empty clustering candidate")

    mcs, ms, labels = best
    models = _train_cluster_rf_models(
        prepared.X_tr, prepared.y_tr, labels, config.rf_kwargs(), include_noise=True
    )
    return TCRRModel(
        scaler=prepared.scaler,
        config=config,
        n_taps=prepared.y_tr.shape[1],
        method="hdbscan",
        cluster_labels=labels,
        cluster_models=models,
        selected_hdbscan=(mcs, ms),
    ), history


def train_tcrr_from_series(data: np.ndarray, config: Optional[TCRRConfig] = None) -> TCRRTrainingResult:
    """Train/evaluate TCRR from a complete time-ordered CIR series."""
    cfg = config or TCRRConfig()
    cfg.validate()
    prepared = prepare_final_notebook_data(
        data,
        seq_length=cfg.seq_length,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        snr_db=cfg.snr_db,
        noise_seed=cfg.noise_seed,
    )

    if cfg.method == "none":
        model, history = _fit_none(prepared, cfg)
    elif cfg.method == "hdbscan":
        model, history = _fit_hdbscan(prepared, cfg)
    else:
        model, history = _fit_fixed_k(prepared, cfg)

    y_val_pred = model.predict_scaled_windows(prepared.X_val)
    y_clean_pred = model.predict_scaled_windows(prepared.X_test)
    y_noisy_pred = model.predict_scaled_windows(prepared.X_test_noisy)

    return TCRRTrainingResult(
        model=model,
        prepared=prepared,
        selection_history=history,
        validation_metrics=regression_metrics(prepared.y_val, y_val_pred),
        test_clean_metrics=regression_metrics(prepared.y_test, y_clean_pred),
        test_noisy_metrics=regression_metrics(prepared.y_test_noisy, y_noisy_pred),
    )
