#!/usr/bin/env python3
"""
Generate a small synthetic CIR dataset (rows=time, cols=taps).

We generate taps as mixtures of a few latent basis signals plus noise, so that
some taps are correlated and clustering is meaningful.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cir.csv")
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--L", type=int, default=48)
    ap.add_argument("--bases", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    t = np.linspace(0, 1, args.T)

    # latent basis signals
    B = []
    for k in range(args.bases):
        freq = rng.integers(1, 6)
        phase = rng.uniform(0, 2*np.pi)
        B.append(np.sin(2*np.pi*freq*t + phase))
    B = np.stack(B, axis=1)  # (T,bases)

    # tap weights clustered around a few centers
    centers = rng.normal(0, 1.0, size=(args.bases, args.bases))
    assign = rng.integers(0, args.bases, size=(args.L,))
    W = centers[assign] + 0.15*rng.normal(size=(args.L, args.bases))

    X = B @ W.T  # (T,L)
    X += 0.05 * rng.normal(size=X.shape)

    # ensure non-negative to match MinMaxScaler friendliness
    X = X - X.min() + 1e-3

    pd.DataFrame(X).to_csv(args.out, index=False)
    print(f"Wrote {args.out} with shape {X.shape}")

if __name__ == "__main__":
    main()
