from __future__ import annotations

import argparse
from typing import Optional

from ..config import TCRRConfig
from ..configio import load_config_file

# Map CLI argument names (namespace attributes) to TCRRConfig field names.
ARG_TO_CONFIG_FIELD = {
    "method": "method",
    "seq_length": "seq_length",
    "test_size": "test_size",
    "val_size": "val_size",
    "snr_db": "snr_db",
    "noise_seed": "noise_seed",
    "cluster_min": "cluster_min",
    "cluster_max": "cluster_max",
    "rf_estimators": "rf_n_estimators",
    "rf_max_depth": "rf_max_depth",
    "rf_min_leaf": "rf_min_samples_leaf",
    "rf_min_split": "rf_min_samples_split",
    "rf_max_features": "rf_max_features",
    "rf_random_state": "rf_random_state",
    "rf_n_jobs": "rf_n_jobs",
}


def add_config_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--config",
        default=None,
        help="Optional YAML/JSON config file (see configs/). "
        "Explicit CLI flags override values from the config file.",
    )


def add_training_args(p: argparse.ArgumentParser, include_method: bool = True) -> None:
    """Add training hyper-parameter flags.

    Defaults are intentionally suppressed: only flags the user actually passes
    appear in the parsed namespace, so ``resolve_config`` can layer them on top
    of a config file. The built-in defaults live in ``TCRRConfig`` and are
    documented in the README and ``configs/notebook_default.yaml``.
    """
    if include_method:
        p.add_argument(
            "--method",
            choices=["agglomerative", "gmm", "spectral", "none", "hdbscan"],
            default=argparse.SUPPRESS,
            help="Clustering method (default: agglomerative).",
        )
    p.add_argument("--seq-length", type=int, default=argparse.SUPPRESS,
                   help="Window length W (default: 40).")
    p.add_argument("--test-size", type=float, default=argparse.SUPPRESS,
                   help="Held-out test fraction (default: 0.40).")
    p.add_argument("--val-size", type=float, default=argparse.SUPPRESS,
                   help="Validation fraction of the training windows (default: 0.30).")
    p.add_argument("--snr-db", type=float, default=argparse.SUPPRESS,
                   help="AWGN SNR in dB (default: 0.0).")
    p.add_argument("--noise-seed", type=int, default=argparse.SUPPRESS,
                   help="RNG seed for AWGN (default: 123).")
    p.add_argument("--cluster-min", type=int, default=argparse.SUPPRESS,
                   help="Minimum cluster candidate (default: 2).")
    p.add_argument("--cluster-max", type=int, default=argparse.SUPPRESS,
                   help="Maximum cluster candidate (default: 10).")
    p.add_argument("--rf-estimators", type=int, default=argparse.SUPPRESS,
                   help="RF n_estimators (default: 800).")
    p.add_argument("--rf-max-depth", type=int, default=argparse.SUPPRESS,
                   help="RF max_depth (default: 18).")
    p.add_argument("--rf-min-leaf", type=int, default=argparse.SUPPRESS,
                   help="RF min_samples_leaf (default: 5).")
    p.add_argument("--rf-min-split", type=int, default=argparse.SUPPRESS,
                   help="RF min_samples_split (default: 30).")
    p.add_argument("--rf-max-features", type=float, default=argparse.SUPPRESS,
                   help="RF max_features (default: 0.5).")
    p.add_argument("--rf-random-state", type=int, default=argparse.SUPPRESS,
                   help="RF random_state (default: 42).")
    p.add_argument("--rf-n-jobs", type=int, default=argparse.SUPPRESS,
                   help="RF n_jobs (default: -1).")


def resolve_config(args: argparse.Namespace, method: Optional[str] = None) -> TCRRConfig:
    """Build a TCRRConfig using precedence: defaults < config file < CLI flags."""
    cfg = TCRRConfig()  # built-in notebook defaults

    # Layer 2: config file, if provided.
    config_path = getattr(args, "config", None)
    if config_path:
        for key, value in load_config_file(config_path).items():
            setattr(cfg, key, value)

    # Layer 3: explicitly passed CLI flags (present only when the user set them).
    for arg_name, field_name in ARG_TO_CONFIG_FIELD.items():
        if hasattr(args, arg_name):
            setattr(cfg, field_name, getattr(args, arg_name))

    # Explicit method override (used by the compare loop).
    if method is not None:
        cfg.method = method

    cfg.validate()
    return cfg


# Backwards-compatible alias for the previous helper name.
config_from_args = resolve_config
