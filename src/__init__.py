"""TCRR public API."""

from .config import TCRRConfig
from .configio import apply_overrides, load_config_file
from .model import TCRRModel, TCRRTrainingResult, train_tcrr_from_series
from .preprocessing import (
    PreparedData,
    add_awgn_per_row,
    create_sequences_no_overlap,
    prepare_final_notebook_data,
    temporal_train_val_split,
)

__version__ = "1.0.0"

__all__ = [
    "TCRRConfig",
    "load_config_file",
    "apply_overrides",
    "TCRRModel",
    "TCRRTrainingResult",
    "PreparedData",
    "add_awgn_per_row",
    "create_sequences_no_overlap",
    "prepare_final_notebook_data",
    "temporal_train_val_split",
    "train_tcrr_from_series",
]
