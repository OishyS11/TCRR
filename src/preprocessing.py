from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.preprocessing import MinMaxScaler


def ensure_2d(arr: np.ndarray) -> np.ndarray:
    """Match the final notebook: a 1-D input becomes a column vector (T, 1)."""
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Unsupported data ndim={arr.ndim}, shape={arr.shape}")


def fit_global_minmax(train_raw: np.ndarray) -> MinMaxScaler:
    """Fit one global MinMaxScaler over all training values/taps."""
    train_raw = ensure_2d(train_raw).astype(float)
    scaler = MinMaxScaler()
    scaler.fit(train_raw.reshape(-1, 1))
    return scaler


def transform_global(scaler: MinMaxScaler, arr: np.ndarray) -> np.ndarray:
    arr = ensure_2d(arr).astype(float)
    return scaler.transform(arr.reshape(-1, 1)).reshape(arr.shape)


def inverse_transform_global(scaler: MinMaxScaler, arr: np.ndarray) -> np.ndarray:
    arr = ensure_2d(arr).astype(float)
    return scaler.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape)


def add_awgn_per_row(
    arr: np.ndarray,
    snr_db: float,
    rng: Optional[np.random.Generator] = None,
    seed: int = 123,
) -> np.ndarray:
    """Add row-wise AWGN exactly as in the final notebook."""
    arr = ensure_2d(arr).astype(float)
    if rng is None:
        rng = np.random.default_rng(seed)
    snr_linear = 10.0 ** (snr_db / 10.0)
    signal_power = np.mean(arr ** 2, axis=1, keepdims=True)
    noise_power = signal_power / snr_linear
    noise_std = np.sqrt(noise_power)
    noise = rng.normal(0.0, 1.0, size=arr.shape) * noise_std
    return arr + noise


def create_sequences_no_overlap(data_arr: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create final-notebook non-overlapping windows and next-CIR targets.

    For starts ``i = 0, W, 2W, ...`` while ``i + W < T``:
    ``X = data[i:i+W]`` and ``y = data[i+W]``.
    """
    data_arr = ensure_2d(data_arr)
    if seq_length <= 0:
        raise ValueError("seq_length must be positive")
    if len(data_arr) <= seq_length:
        raise ValueError(
            f"Need more than seq_length rows to form a next-step target; "
            f"got T={len(data_arr)}, seq_length={seq_length}"
        )

    X, y = [], []
    for i in range(0, len(data_arr) - seq_length, seq_length):
        X.append(data_arr[i : i + seq_length])
        y.append(data_arr[i + seq_length])
    return np.asarray(X), np.asarray(y)


def temporal_train_val_split(
    X: np.ndarray, y: np.ndarray, val_size: float = 0.30
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Final-notebook temporal split using ceil(N * val_size) validation windows."""
    if not 0.0 < val_size < 1.0:
        raise ValueError("val_size must be in (0, 1)")
    n = X.shape[0]
    n_val = int(np.ceil(n * val_size))
    n_tr = n - n_val
    if n_tr <= 0 or n_val <= 0:
        raise ValueError(f"Split would be empty: N={n}, val_size={val_size}")
    return X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]


@dataclass
class PreparedData:
    scaler: MinMaxScaler
    train_raw: np.ndarray
    test_raw: np.ndarray
    train_scaled: np.ndarray
    test_scaled: np.ndarray
    train_noisy_raw: np.ndarray
    test_noisy_raw: np.ndarray
    train_noisy_scaled: np.ndarray
    test_noisy_scaled: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_train_noisy: np.ndarray
    y_train_noisy: np.ndarray
    X_test_noisy: np.ndarray
    y_test_noisy: np.ndarray
    X_train_mix: np.ndarray
    y_train_mix: np.ndarray
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_tr_mix: np.ndarray
    y_tr_mix: np.ndarray
    X_val_mix: np.ndarray
    y_val_mix: np.ndarray
    clustering_train_scaled: np.ndarray


def prepare_final_notebook_data(
    data: np.ndarray,
    *,
    seq_length: int = 40,
    test_size: float = 0.40,
    val_size: float = 0.30,
    snr_db: float = 0.0,
    noise_seed: int = 123,
) -> PreparedData:
    """Reproduce the data preparation executed in the final notebook."""
    data = ensure_2d(data).astype(float)
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")

    percent = int(data.shape[0] * (1.0 - test_size))
    train_raw, test_raw = data[:percent], data[percent:]
    if len(train_raw) <= seq_length or len(test_raw) <= seq_length:
        raise ValueError(
            "Train and test portions must each contain more than seq_length rows; "
            f"got train={len(train_raw)}, test={len(test_raw)}, seq_length={seq_length}"
        )

    scaler = fit_global_minmax(train_raw)
    train_scaled = transform_global(scaler, train_raw)
    test_scaled = transform_global(scaler, test_raw)

    # The notebook creates one RNG and consumes it for train then test noise.
    rng = np.random.default_rng(noise_seed)
    train_noisy_raw = add_awgn_per_row(train_raw, snr_db, rng=rng)
    test_noisy_raw = add_awgn_per_row(test_raw, snr_db, rng=rng)
    train_noisy_scaled = transform_global(scaler, train_noisy_raw)
    test_noisy_scaled = transform_global(scaler, test_noisy_raw)

    X_train, y_train = create_sequences_no_overlap(train_scaled, seq_length)
    X_test, y_test = create_sequences_no_overlap(test_scaled, seq_length)
    X_train_noisy, y_train_noisy = create_sequences_no_overlap(train_noisy_scaled, seq_length)
    X_test_noisy, y_test_noisy = create_sequences_no_overlap(test_noisy_scaled, seq_length)

    X_train_mix = np.concatenate((X_train, X_train_noisy), axis=0)
    y_train_mix = np.concatenate((y_train, y_train_noisy), axis=0)

    X_tr, y_tr, X_val, y_val = temporal_train_val_split(X_train, y_train, val_size)
    X_tr_mix, y_tr_mix, X_val_mix, y_val_mix = temporal_train_val_split(
        X_train_mix, y_train_mix, val_size
    )

    # Preserve the exact truncation formula used before clustering in the notebook.
    n_total_win = X_train.shape[0]
    n_val_win = int(np.ceil(n_total_win * val_size))
    n_tr_win = n_total_win - n_val_win
    last_train_target_row = n_tr_win * seq_length + seq_length
    clustering_train_scaled = train_scaled[: last_train_target_row + 1, :]

    return PreparedData(
        scaler=scaler,
        train_raw=train_raw,
        test_raw=test_raw,
        train_scaled=train_scaled,
        test_scaled=test_scaled,
        train_noisy_raw=train_noisy_raw,
        test_noisy_raw=test_noisy_raw,
        train_noisy_scaled=train_noisy_scaled,
        test_noisy_scaled=test_noisy_scaled,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_train_noisy=X_train_noisy,
        y_train_noisy=y_train_noisy,
        X_test_noisy=X_test_noisy,
        y_test_noisy=y_test_noisy,
        X_train_mix=X_train_mix,
        y_train_mix=y_train_mix,
        X_tr=X_tr,
        y_tr=y_tr,
        X_val=X_val,
        y_val=y_val,
        X_tr_mix=X_tr_mix,
        y_tr_mix=y_tr_mix,
        X_val_mix=X_val_mix,
        y_val_mix=y_val_mix,
        clustering_train_scaled=clustering_train_scaled,
    )
