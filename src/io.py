from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from .model import TCRRModel


def load_cir_csv(path: str | Path) -> np.ndarray:
    path = Path(path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV is empty: {path}")
    try:
        arr = df.to_numpy(dtype=float)
    except ValueError as exc:
        raise ValueError("Input CSV must contain only numeric CIR columns") from exc
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D CSV, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Input CSV contains NaN or infinite values")
    return arr


def save_model(path: str | Path, model: TCRRModel) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path) -> TCRRModel:
    obj = joblib.load(path)
    if not isinstance(obj, TCRRModel):
        raise TypeError(f"File does not contain a TCRRModel: {path}")
    return obj


def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
