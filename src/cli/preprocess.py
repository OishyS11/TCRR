from __future__ import annotations

import argparse
from ..io import load_cir_csv, save_npz
from ..preprocessing import create_sequences_no_overlap


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Create unscaled final-notebook non-overlapping windows + next targets.")
    p.add_argument("--csv", required=True)
    p.add_argument("--seq-length", type=int, default=40)
    p.add_argument("--out", required=True)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    data = load_cir_csv(args.csv)
    X, y = create_sequences_no_overlap(data, args.seq_length)
    save_npz(args.out, X=X, y=y)
    print(f"Wrote {args.out}: X{X.shape}, y{y.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
