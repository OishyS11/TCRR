from __future__ import annotations

import argparse

from ..io import load_cir_csv, save_json, save_model, save_npz
from ..model import train_tcrr_from_series
from ._common import add_config_arg, add_training_args, resolve_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train and evaluate TCRR from a CIR CSV.")
    p.add_argument("--csv", required=True, help="Input CIR CSV; rows=time, columns=taps")
    add_config_arg(p)
    add_training_args(p)
    p.add_argument("--model-out", required=True, help="Output .joblib model")
    p.add_argument("--metrics-out", default=None, help="Optional JSON summary")
    p.add_argument("--pred-out", default=None, help="Optional NPZ with held-out predictions")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    data = load_cir_csv(args.csv)
    result = train_tcrr_from_series(data, resolve_config(args))

    print(f"Method: {result.model.method}")
    if result.model.selected_k is not None:
        print(f"Best K: {result.model.selected_k}")
    if result.model.selected_hdbscan is not None:
        print(f"Best HDBSCAN (min_cluster_size, min_samples): {result.model.selected_hdbscan}")
    print(f"Validation RMSE : {result.validation_metrics['rmse']:.6g}")
    print(f"Test RMSE clean : {result.test_clean_metrics['rmse']:.6g}")
    print(f"Test RMSE noisy : {result.test_noisy_metrics['rmse']:.6g}")
    print(f"Test R2 clean   : {result.test_clean_metrics['r2']:.6g}")
    print(f"Test R2 noisy   : {result.test_noisy_metrics['r2']:.6g}")

    save_model(args.model_out, result.model)
    print(f"Wrote model: {args.model_out}")

    if args.metrics_out:
        save_json(args.metrics_out, result.summary())
        print(f"Wrote metrics: {args.metrics_out}")

    if args.pred_out:
        p = result.prepared
        clean = result.model.predict_scaled_windows(p.X_test)
        noisy = result.model.predict_scaled_windows(p.X_test_noisy)
        save_npz(
            args.pred_out,
            y_true_clean=p.y_test,
            y_pred_clean=clean,
            y_true_noisy=p.y_test_noisy,
            y_pred_noisy=noisy,
        )
        print(f"Wrote predictions: {args.pred_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
