# TCRR

TCRR is a research software package for **temporal channel-impulse-response (CIR) prediction using tap clustering and cluster-wise random-forest regression**.

This release is refactored from the final `Final_Code_TCRR.ipynb` notebook. The executable training behavior follows the notebook's final pipeline:

1. time-ordered train/test split;
2. one global `MinMaxScaler` fitted only on flattened training values;
3. optional AWGN added in the raw domain and transformed with the training scaler;
4. non-overlapping windows of length `W`, with the **next CIR** as the target;
5. temporal train/validation split;
6. tap clustering from the training CIR time series;
7. validation-based cluster-count selection where applicable;
8. one random-forest regressor per tap cluster;
9. evaluation on clean and noisy held-out data.

Implemented modes from the final notebook:

- `agglomerative` — average-linkage agglomerative clustering with Manhattan distance
- `gmm` — spherical Gaussian-mixture clustering
- `spectral` — nearest-neighbor spectral clustering
- `none` — one global random forest without tap clustering
- `hdbscan` — HDBSCAN after tap-wise z-normalization, PCA, and standardization (optional dependency)

## Installation

```bash
git clone https://code.umd.edu/dspcad/packages/tcrr-dev.git
cd tcrr-dev
python -m pip install -e .
```

For HDBSCAN:

```bash
python -m pip install -e '.[hdbscan]'
```

## Repository layout

```
tcrr/
├── src/          # library source, installed as the tcrr package
├── scripts/      # DSPCAD-style command wrappers
├── configs/      # reusable YAML/JSON hyper-parameter presets
├── demo/         # runnable synthetic-data demo
├── tests/        # development-only pytest suite (not installed)
└── reference/    # original final notebook, preserved for traceability
```

## Quick start

Train and evaluate the final-notebook AGM pipeline. You can pass the
hyper-parameters directly:

```bash
tcrr_train \
  --csv /path/to/cir.csv \
  --method agglomerative \
  --seq-length 40 \
  --test-size 0.40 \
  --val-size 0.30 \
  --snr-db 0 \
  --model-out results/tcrr_agm.joblib \
  --metrics-out results/tcrr_agm_metrics.json
```

…or load a preset from `configs/` instead:

```bash
tcrr_train \
  --csv /path/to/cir.csv \
  --config configs/notebook_default.yaml \
  --model-out results/tcrr_agm.joblib \
  --metrics-out results/tcrr_agm_metrics.json
```

Settings resolve with the precedence **built-in defaults < `--config` file <
explicit CLI flags**, so a preset sets the baseline and any flag you add still
wins (e.g. append `--seq-length 60` to the command above). See
[`configs/README.md`](configs/README.md) for the available presets.

Compare multiple methods:

```bash
tcrr_compare \
  --csv /path/to/cir.csv \
  --config configs/notebook_default.yaml \
  --methods agglomerative,gmm,spectral,none \
  --out results/comparison.json
```

HDBSCAN can be included after installing the optional dependency:

```bash
tcrr_compare --csv /path/to/cir.csv --methods agglomerative,gmm,spectral,none,hdbscan --out results/comparison.json
```

Run inference using a saved model:

```bash
tcrr_predict \
  --model results/tcrr_agm.joblib \
  --csv /path/to/new_cir.csv \
  --out results/predictions.npz
```

The prediction file contains scaled-domain targets/predictions and raw-domain inverse-transformed values.

## Input format

The input CSV must contain only numeric CIR values:

- rows: successive time samples;
- columns: CIR taps.

Large experimental datasets are intentionally not stored in the repository.

## Defaults reproduced from the final notebook

- sequence length: `40`
- test fraction: `0.40`
- validation fraction: `0.30`
- cluster candidates: `2..10`
- RF estimators: `800`
- RF max depth: `18`
- RF min samples leaf: `5`
- RF min samples split: `30`
- RF max features: `0.5`
- RF bootstrap: enabled
- RF random state: `42`
- SNR: `0 dB`

These are captured in [`configs/notebook_default.yaml`](configs/notebook_default.yaml).

See [`MIGRATION_NOTES.md`](MIGRATION_NOTES.md) for differences between the earlier packaged code and the final notebook.

## DSPCAD-style wrappers

The original framework-style wrappers remain available in `scripts/`. If using them without installing the package, set:

```bash
export UXTCRR=/path/to/tcrr-dev
$UXTCRR/scripts/tcrr_train --help
```

## Tests

```bash
python -m pytest
```

## Reference implementation

The exact uploaded final notebook and a mechanically extracted Python version are preserved under `reference/` for traceability.

## License

See `LICENSE.txt`. The repository retains the license supplied with the original TCRR development package.
