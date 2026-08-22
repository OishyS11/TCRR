"""Loading and merging of TCRR configuration files.

Config files express fields of :class:`~tcrr.config.TCRRConfig` directly. Both
YAML (``.yaml`` / ``.yml``) and JSON (``.json``) are supported. YAML requires
the optional ``pyyaml`` dependency; JSON works with the standard library only.

The command-line tools resolve an effective configuration with the precedence:

    built-in notebook defaults  <  config file  <  explicit CLI flags

so a preset sets the baseline while any flag the user passes still wins.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict

from .config import TCRRConfig

# Fields that TCRRConfig stores as tuples; a YAML/JSON list is coerced to tuple.
_TUPLE_FIELDS = {
    "hdbscan_min_cluster_sizes",
    "hdbscan_min_samples",
}


def _valid_config_keys() -> set:
    return {f.name for f in fields(TCRRConfig)}


def load_config_file(path: str | Path) -> Dict[str, Any]:
    """Read a YAML or JSON config file into a plain dict of TCRRConfig fields.

    Unknown keys raise ``ValueError`` so typos fail loudly rather than being
    silently ignored.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()

    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "Reading YAML config files requires PyYAML. "
                "Install it with `pip install pyyaml`, or use a .json config."
            ) from exc
        data = yaml.safe_load(text)
    else:
        raise ValueError(
            f"Unsupported config extension {path.suffix!r}; use .yaml, .yml, or .json"
        )

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping at the top level: {path}")

    valid = _valid_config_keys()
    unknown = [k for k in data if k not in valid]
    if unknown:
        raise ValueError(
            f"Unknown config key(s) {sorted(unknown)} in {path}; "
            f"allowed keys are {sorted(valid)}"
        )

    return {k: _coerce_value(k, v) for k, v in data.items()}


def _coerce_value(key: str, value: Any) -> Any:
    if key in _TUPLE_FIELDS and isinstance(value, list):
        return tuple(value)
    return value


def apply_overrides(base: TCRRConfig, overrides: Dict[str, Any]) -> TCRRConfig:
    """Return a copy of ``base`` with the given field overrides applied."""
    valid = _valid_config_keys()
    for key, value in overrides.items():
        if key not in valid:
            raise ValueError(f"Unknown config field: {key!r}")
        setattr(base, key, _coerce_value(key, value))
    return base
