#!/usr/bin/env python
"""Build versioned Phase 3 financial benchmark datasets.

Examples
--------
Publication/judging dataset build from public equity data:

    python -m scripts.dataset-cli \
        --source yahoo \
        --symbols SPY,QQQ,IWM,XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,AAPL,MSFT,JPM,NVDA \
        --start 2006-01-01 \
        --end 2026-07-01 \
        --sequence-length 12 \
        --horizon 5 \
        --out-dir data \
        --overwrite

The command creates one subdirectory per symbol with raw OHLCV, enriched daily
features, supervised leakage-safe windows, a manifest, and generated README.
This script does not integrate datasets into Stage 1/2/3 training; it only
prepares stable artifacts for the next task.
"""

import argparse
import sys
from pathlib import Path

from .fin_datasets import (
    DEFAULT_EQUITY_SYMBOLS,
    DEFAULT_PHASE3_END,
    build_many,
    default_specs,
)


def parse_symbols(value: str) -> list[str]:
    return [x.strip().upper() for x in value.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out-dir", default="data/phase3", help="Output dataset collection directory")
    p.add_argument("--source", default="stooq", choices=["stooq", "yahoo", "synthetic"], help="Market data source")
    p.add_argument("--symbols", default=",".join(DEFAULT_EQUITY_SYMBOLS), help="Comma-separated symbols")
    p.add_argument("--start", default="2010-01-01", help="Inclusive start date, YYYY-MM-DD")
    p.add_argument("--end", default=DEFAULT_PHASE3_END, help="Inclusive end date, YYYY-MM-DD. Keep fixed for reproducibility.")
    p.add_argument("--sequence-length", type=int, default=12, help="Input window length")
    p.add_argument("--horizon", type=int, default=5, help="Forecast horizon in observations")
    p.add_argument("--rv-window", type=int, default=3, help="Trailing realized-variance smoothing window")
    p.add_argument("--regime-quantile", type=float, default=0.70, help="Train-only stress-label quantile")
    p.add_argument("--seed", type=int, default=42, help="Seed used only for synthetic/offline test data")
    p.add_argument("--dataset-prefix", default="equity", help="Prefix used in dataset IDs")
    p.add_argument("--overwrite", action="store_true", help="Overwrite files in existing dataset directories")
    args = p.parse_args(argv)

    specs = default_specs(
        symbols=parse_symbols(args.symbols),
        source=args.source,
        start=args.start,
        end=args.end,
        sequence_length=args.sequence_length,
        horizon=args.horizon,
        rv_window=args.rv_window,
        regime_quantile=args.regime_quantile,
        seed=args.seed,
        dataset_prefix=args.dataset_prefix,
    )
    if not specs:
        raise SystemExit("No symbols requested")

    print("=== dataset builder ===")
    print(f"out_dir: {Path(args.out_dir)}")
    print(f"source:  {args.source}")
    print(f"symbols: {', '.join(spec.symbol for spec in specs)}")
    print(f"window:  L={args.sequence_length}, H={args.horizon}, rv_window={args.rv_window}")
    print()

    manifests = build_many(specs, out_root=args.out_dir, overwrite=args.overwrite)
    for manifest in manifests:
        src = manifest["source"]
        sup = manifest["supervised"]
        print(
            f"OK {manifest['dataset_id']} {manifest['version']} "
            f"rows={src['n_raw_rows']} windows={sup['n_windows']} "
            f"hash={manifest['content_hash_sha256'][:12]}"
        )
    print()
    print("LOCK", Path(args.out_dir) / "DATASET_LOCK.json")
    print("README", Path(args.out_dir) / "README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


