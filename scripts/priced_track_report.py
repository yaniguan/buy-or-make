#!/usr/bin/env python3
"""Re-score a benchmark route dump under the open stock and a local priced stock (issue #44).

The dump comes from ``scripts/benchmark_retrosynthesis.py --route-dump``. The planner is not
re-run: both stock tracks (and the validity / constrained-search tracks) score the same routes.
All rates are over every evaluated target in the dump. Prices are read from the priced stock
file only; leaves without a listed price stay null and drop the route out of priced-solved.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from buyormake.canonical import file_sha256  # noqa: E402
from buyormake.priced_track import (  # noqa: E402
    SplitStocks,
    compare_stock_configs,
    load_route_dump,
)
from buyormake.stock import LocalStockBackend  # noqa: E402


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--route-dump", type=Path, required=True, help="JSONL route dump.")
    parser.add_argument("--priced-stock", type=Path, required=True, help="Local priced stock file.")
    parser.add_argument(
        "--open-stock",
        action="append",
        default=[],
        metavar="SPLIT=PATH",
        help="Open (price-free) stock per dataset split; repeat per split.",
    )
    parser.add_argument("--method", default="retro_star_max5_leakage_free")
    parser.add_argument("--currency", default="USD")
    parser.add_argument("--out", type=Path, default=None, help="Write the JSON report here.")
    args = parser.parse_args(argv)

    for path in (args.route_dump, args.priced_stock):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    targets = load_route_dump(args.route_dump, method=args.method)
    if not targets:
        parser.error(f"no rows for method {args.method!r} in {args.route_dump}")

    backends: list[LocalStockBackend] = []
    try:
        open_map = {}
        for spec in args.open_stock:
            split, _, path = spec.partition("=")
            if not path:
                parser.error(f"--open-stock expects SPLIT=PATH, got {spec!r}")
            backends.append(LocalStockBackend([Path(path)]))
            open_map[split] = backends[-1].lookup
        priced = LocalStockBackend([args.priced_stock])
        backends.append(priced)
        report = {
            "method": args.method,
            "route_dump_sha256": file_sha256(args.route_dump),
            "priced_stock_file": args.priced_stock.name,
            "priced_stock_sha256": file_sha256(args.priced_stock),
            "open_stock_splits": sorted(open_map),
            **compare_stock_configs(
                targets, SplitStocks(open_map), priced.lookup, currency=args.currency
            ),
        }
    finally:
        for b in backends:
            b.close()

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
