# TCRR configuration presets

This directory holds ready-to-use configuration files for the TCRR command-line
tools. Keeping configs here (separate from `src/` and `scripts/`) makes runs
reproducible: a preset records every hyper-parameter used for a result.

## Files

| File | Purpose |
|------|---------|
| `notebook_default.yaml` | Canonical baseline reproducing the final-notebook AGM pipeline |
| `agglomerative.yaml` | Agglomerative clustering (same as the notebook default) |
| `gmm.yaml` | Spherical Gaussian-mixture clustering |
| `spectral.yaml` | Nearest-neighbor spectral clustering |
| `none.yaml` | Single global random forest (no tap clustering) |
| `hdbscan.yaml` | HDBSCAN clustering with its (min_cluster_size, min_samples) sweep |
| `demo_small.yaml` | Fast settings for the synthetic demo dataset |

## Usage

`tcrr_train` and `tcrr_compare` accept `--config`:

```bash
tcrr_train --csv cir.csv --config configs/notebook_default.yaml \
  --model-out results/tcrr_agm.joblib --metrics-out results/metrics.json

tcrr_compare --csv cir.csv --config configs/notebook_default.yaml \
  --methods agglomerative,gmm,spectral,none --out results/comparison.json
```

## Precedence

Effective settings are resolved as:

```
built-in defaults  <  --config file  <  explicit CLI flags
```

So a preset sets the baseline and any flag you pass on the command line still
wins. For example, to reuse the notebook defaults but change only the window
length:

```bash
tcrr_train --csv cir.csv --config configs/notebook_default.yaml --seq-length 60 ...
```

## Format

Files may be YAML (`.yaml` / `.yml`, requires `pyyaml`) or JSON (`.json`, no
extra dependency). Keys are fields of `tcrr.config.TCRRConfig`; unknown keys are
rejected so typos fail loudly. See `notebook_default.yaml` for the full list.
