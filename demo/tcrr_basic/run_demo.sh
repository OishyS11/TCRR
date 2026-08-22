#!/usr/bin/env bash
set -euo pipefail
: "${UXTCRR:?Please set UXTCRR to the tcrr installation directory}"
rm -f cir.csv model.joblib metrics.json predictions.npz
python3 ./make_synth_data.py --out cir.csv --T 360 --L 24 --bases 4
"$UXTCRR/scripts/tcrr_train" \
  --csv cir.csv \
  --config "$UXTCRR/configs/demo_small.yaml" \
  --model-out model.joblib \
  --metrics-out metrics.json
"$UXTCRR/scripts/tcrr_predict" --model model.joblib --csv cir.csv --out predictions.npz
echo "Demo complete."
