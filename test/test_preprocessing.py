import numpy as np

from tcrr.preprocessing import (
    create_sequences_no_overlap,
    fit_global_minmax,
    temporal_train_val_split,
    transform_global,
)


def test_next_cir_target_exact_notebook_behavior():
    data = np.arange(40, dtype=float).reshape(10, 4)
    X, y = create_sequences_no_overlap(data, seq_length=3)
    assert X.shape == (3, 3, 4)
    assert y.shape == (3, 4)
    np.testing.assert_array_equal(y[0], data[3])
    np.testing.assert_array_equal(y[1], data[6])
    np.testing.assert_array_equal(y[2], data[9])


def test_global_scaler_is_not_per_column():
    data = np.array([[0.0, 100.0], [50.0, 200.0]])
    scaler = fit_global_minmax(data)
    scaled = transform_global(scaler, data)
    assert scaled[0, 0] == 0.0
    assert scaled[1, 1] == 1.0
    assert np.isclose(scaled[0, 1], 0.5)


def test_temporal_split_uses_ceil_validation_count():
    X = np.zeros((10, 2, 3))
    y = np.zeros((10, 3))
    Xtr, ytr, Xval, yval = temporal_train_val_split(X, y, val_size=0.25)
    assert len(Xtr) == 7
    assert len(Xval) == 3
