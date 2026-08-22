# TCRR

TCRR is a research software package for **temporal channel-impulse-response
(CIR) prediction using tap clustering and cluster-wise random-forest
regression**.

This release was refactored from the final `Final_Code_TCRR.ipynb` notebook.
The executable training workflow follows the notebook's final pipeline:

1. time-ordered train/test split;
2. one global `MinMaxScaler` fitted only on flattened training values;
3. optional AWGN added in the raw domain and transformed using the
   training-fitted scaler;
4. non-overlapping windows of length `W`, with the next CIR as the target;
5. temporal train/validation split;
6. tap clustering using the training CIR time series;
7. validation-based cluster-count selection where applicable;
8. one random-forest regressor per tap cluster; and
9. evaluation on clean and noisy held-out data.

Implemented modes from the final notebook are:

- `agglomerative` — average-linkage agglomerative clustering with Manhattan
  distance;
- `gmm` — spherical Gaussian-mixture clustering;
- `spectral` — nearest-neighbor spectral clustering;
- `none` — one global random forest without tap clustering; and
- `hdbscan` — HDBSCAN after tap-wise z-normalization, PCA, and standardization
  (optional dependency).

## Installation

```bash
git clone https://code.umd.edu/dspcad/packages/tcrr-dev.git
cd tcrr-dev
python -m pip install -e .
```

To include HDBSCAN support:

```bash
python -m pip install -e '.[hdbscan]'
```

For development tools, including pytest:

```bash
python -m pip install -e '.[dev]'
```

## Repository layout

```text
tcrr-dev/
├── src/          # source mapped to the importable tcrr package
│   └── cli/      # command-line interface implementations
├── scripts/      # DSPCAD-style command wrappers
├── configs/      # reusable YAML configuration presets
├── demo/         # runnable synthetic-data demonstration
├── tests/        # development-only pytest suite; not installed
├── reference/    # original notebook and extracted reference implementation
├── LICENSE.txt
├── README.md
└── pyproject.toml
```

Although the implementation files are directly under `src/`, the package
mapping in `pyproject.toml` installs them under the `tcrr` namespace. Normal
imports therefore remain:

```python
import tcrr
from tcrr.model import train_tcrr_from_series
```

## Quick start

Train and evaluate the final-notebook agglomerative pipeline by passing the
hyperparameters directly:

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

Alternatively, load a preset from `configs/`:

```bash
tcrr_train \
  --csv /path/to/cir.csv \
  --config configs/notebook_default.yaml \
  --model-out results/tcrr_agm.joblib \
  --metrics-out results/tcrr_agm_metrics.json
```

Settings use the following precedence:

```text
built-in defaults < configuration file < explicit command-line flags
```

Thus, a configuration file provides the baseline, while explicitly supplied
flags override individual values. See [`configs/README.md`](configs/README.md)
for the available presets.

## Compare clustering methods

```bash
tcrr_compare \
  --csv /path/to/cir.csv \
  --config configs/notebook_default.yaml \
  --methods agglomerative,gmm,spectral,none \
  --out results/comparison.json
```

After installing the optional HDBSCAN dependency, include it as follows:

```bash
tcrr_compare \
  --csv /path/to/cir.csv \
  --methods agglomerative,gmm,spectral,none,hdbscan \
  --out results/comparison.json
```

## Inference and evaluation

Run inference using a saved model:

```bash
tcrr_predict \
  --model results/tcrr_agm.joblib \
  --csv /path/to/new_cir.csv \
  --out results/predictions.npz
```

The prediction file contains scaled-domain targets and predictions, together
with their inverse-transformed raw-domain values. Evaluate the generated file
with:

```bash
tcrr_eval --npz results/predictions.npz
```

## Input format

The input CSV must contain only numeric CIR values:

- rows represent successive time samples; and
- columns represent CIR taps.

Large experimental datasets are intentionally not stored in the repository.

## Notebook-compatible defaults

The default experimental settings are:

- sequence length: `40`;
- test fraction: `0.40`;
- validation fraction: `0.30`;
- cluster candidates: `2..10`;
- random-forest estimators: `800`;
- random-forest maximum depth: `18`;
- random-forest minimum samples per leaf: `5`;
- random-forest minimum samples per split: `30`;
- random-forest maximum features: `0.5`;
- random-forest bootstrap: enabled;
- random-forest seed: `42`; and
- SNR: `0 dB`.

These settings are captured in
[`configs/notebook_default.yaml`](configs/notebook_default.yaml).

## Demo

The demonstration generates a small synthetic CIR dataset and runs the training
and prediction commands:

```bash
export UXTCRR=/path/to/tcrr-dev
cd "$UXTCRR/demo/tcrr_basic"
./run_demo.sh
```

Install the package before running the demo. The `UXTCRR` variable allows the
framework-style scripts to locate the project directory.

## DSPCAD-style wrappers

After installing the package, the original framework-style wrappers can be
invoked as follows:

```bash
export UXTCRR=/path/to/tcrr-dev
$UXTCRR/scripts/tcrr_train --help
```

For normal use, the installed commands such as `tcrr_train`, `tcrr_predict`,
and `tcrr_compare` can be called directly without setting `UXTCRR`.

## Development tests

The tests verify configuration loading, preprocessing behavior, and end-to-end
training on synthetic data. They are retained for development and are not
included in the installed wheel.

```bash
python -m pytest
```

The tests are software-correctness checks; paper reproduction should use the
documented configurations and experimental data rather than the pytest suite.

## Reference implementation

The exact final notebook and a mechanically extracted Python version are
preserved under `reference/` for traceability. See
[`reference/README.txt`](reference/README.txt) for details.

## License

See [`LICENSE.txt`](LICENSE.txt). The repository retains the license supplied
with the original TCRR development package.
