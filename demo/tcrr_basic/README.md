# TCRR basic demo

This demo generates a small synthetic CIR dataset and runs the final-notebook-style TCRR pipeline with reduced RF size so the demo finishes quickly.

```bash
export UXTCRR=/path/to/tcrr-dev
./run_demo.sh
```

The production/default CLI still uses the final notebook's 800-tree RF. The demo passes `--rf-estimators 30` only for speed.
