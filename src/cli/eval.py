from __future__ import annotations

import argparse
import numpy as np

from ..metrics import regression_metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate arrays stored in a TCRR prediction NPZ.")
    p.add_argument("--npz", required=True)
    p.add_argument("--true-key", default="y_true_scaled")
    p.add_argument("--pred-key", default="y_pred_scaled")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    with np.load(args.npz) as z:
        if args.true_key not in z or args.pred_key not in z:
            raise SystemExit(f"NPZ must contain {args.true_key!r} and {args.pred_key!r}")
        metrics = regression_metrics(z[args.true_key], z[args.pred_key])
    for key, value in metrics.items():
        print(f"{key}: {value:.8g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
