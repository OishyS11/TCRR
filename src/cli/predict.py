from __future__ import annotations

import argparse

from ..io import load_cir_csv, load_model, save_npz


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Predict next-step CIR targets using a fitted TCRR model.")
    p.add_argument("--model", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    model = load_model(args.model)
    data = load_cir_csv(args.csv)
    pred = model.predict_raw_series(data)
    save_npz(args.out, **pred)
    print(f"Wrote {args.out}: {pred['y_pred_scaled'].shape[0]} predictions, {model.n_taps} taps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
