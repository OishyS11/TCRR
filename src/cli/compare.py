from __future__ import annotations

import argparse
from typing import Dict, Any

from ..io import load_cir_csv, save_json
from ..model import train_tcrr_from_series
from ._common import add_config_arg, add_training_args, resolve_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare TCRR clustering alternatives on the same CIR CSV.")
    p.add_argument("--csv", required=True)
    p.add_argument(
        "--methods",
        default="agglomerative,gmm,spectral,none",
        help="Comma-separated methods; HDBSCAN requires optional dependency",
    )
    add_config_arg(p)
    add_training_args(p, include_method=False)
    p.add_argument("--out", required=True, help="Output comparison JSON")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    data = load_cir_csv(args.csv)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    allowed = {"agglomerative", "gmm", "spectral", "none", "hdbscan"}
    bad = [m for m in methods if m not in allowed]
    if bad:
        raise SystemExit(f"Unknown methods: {bad}")

    out: Dict[str, Any] = {}
    for method in methods:
        print(f"=== {method} ===")
        result = train_tcrr_from_series(data, resolve_config(args, method=method))
        out[method] = result.summary()
        print(f"clean RMSE={result.test_clean_metrics['rmse']:.6g}; noisy RMSE={result.test_noisy_metrics['rmse']:.6g}")

    save_json(args.out, out)
    print(f"Wrote comparison: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
