#!/usr/bin/env python3
"""Re-score a benchmark route dump under the open stock and a local priced stock (issue #44).

The dump comes from ``scripts/benchmark_retrosynthesis.py --route-dump``. The planner is not
re-run: both stock tracks (and the validity / constrained-search tracks) score the same routes.
All rates are over every evaluated target in the dump. Prices are read from the priced stock
file only; leaves without a listed price stay null and drop the route out of priced-solved.

Every free source this repository integrates publishes no prices, so a priced catalog has to be
supplied from outside the open corpora. When none is available, pass ``--open-data-only``: the
report then publishes the leaf-level procurement number
(``distinct_open_stocked_unpriced_leaves``) and states that a priced solve rate is not computable
from open data, rather than emitting a ``0.0`` rate that reads like a measurement.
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
    open_data_only_report,
)
from buyormake.stock import LocalStockBackend  # noqa: E402

TRACKS_START_MARKER = "<!-- VALIDITY_PRICED_TRACKS_START -->"
TRACKS_END_MARKER = "<!-- VALIDITY_PRICED_TRACKS_END -->"


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100.0 * x:.1f}%"


def render_tracks_readme_block(tier0: dict, priced: dict) -> str:
    """Render the README block for the Tier-0 validity and priced-stock tracks.

    Both receipts score the headline method's route dump over the same 240 evaluated targets the
    stock-termination rate (STR) uses, so every rate in this block shares that denominator and
    can be read directly against the STR in the benchmark table above.
    """
    ov = tier0["overall"]
    n = ov["n_targets"]
    if priced["n_targets"] != n:
        raise ValueError(
            f"receipt denominators disagree: tier0 n_targets={n}, priced={priced['n_targets']}"
        )

    lines = [
        TRACKS_START_MARKER,
        "",
        f"Both tracks re-score the **same** route dump from the headline method "
        f"(`{tier0['method']}`) over all **{n}** evaluated targets, so every rate below shares "
        "the stock-termination rate's denominator. The planner is not re-run.",
        "",
        f"#### Tier-0 Route Validity on Planner-Solved Routes (`n = {n}`)",
        "",
        "Scored via [`scripts/tier0_reference_routes.py`](scripts/tier0_reference_routes.py) "
        "`--route-dump ... --reaction-index ...` -> "
        "[`results/tier0_planner_routes.json`](results/tier0_planner_routes.json). The "
        "`forward_lookup` gate ran against the leakage-free held-out reaction index "
        f"(`skipped_forward_lookup = {ov['skipped_forward_lookup']}`).",
        "",
        "| Metric | Overall | `PaRoutes n1` | `PaRoutes n5` | `SynPlanner` |",
        "|---|---:|---:|---:|---:|",
    ]
    ds_keys = ("paroutes_n1", "paroutes_n5", "synplanner_sascore")
    by_ds = tier0["by_dataset"]

    def _row(label: str, key: str, fmt=_pct) -> str:
        cells = [fmt(ov[key])] + [fmt(by_ds[d][key]) for d in ds_keys]
        return f"| {label} | " + " | ".join(cells) + " |"

    lines += [
        _row("Stock-termination rate (STR)", "str_solve_rate"),
        _row("**Tier-0-valid solve rate** (`balance` + `chemoselectivity`)", "tier0_valid_solve_rate"),
        _row("STR minus Tier-0-valid solve rate", "str_minus_tier0_valid_solve_rate"),
        _row(
            "Tier-0-valid solve rate incl. `forward_lookup` (strict)",
            "tier0_valid_solve_rate_incl_forward_lookup",
        ),
        _row("`balance` failure rate (of solved routes)", "balance_fail_rate"),
        _row("`chemoselectivity` failure rate (of solved routes)", "chemoselectivity_fail_rate"),
        _row("`forward_lookup` failure rate (of solved routes)", "forward_lookup_fail_rate"),
        "",
        "A `forward_lookup` failure means no reaction in the deliberately held-out index records "
        "that reactant set yielding that product. That is a corpus miss, not a demonstrated "
        "chemical error, so it is reported separately and never folded into the headline "
        "Tier-0-valid rate.",
        "",
        f"#### Priced-Stock Track (`n = {n}`)",
        "",
        "Scored via [`scripts/priced_track_report.py`](scripts/priced_track_report.py) -> "
        "[`results/priced_stock_track.json`](results/priced_stock_track.json).",
        "",
    ]

    if priced.get("priced_solve_rate_computable"):
        ps = priced["priced_stock"]
        lines += [
            "| Metric | Value |",
            "|---|---:|",
            f"| Stock-termination rate (STR) | {_pct(priced['str_solve_rate'])} |",
            f"| **Priced solve rate** | {_pct(ps['priced_solve_rate'])} |",
            f"| Priced stock file | `{priced['priced_stock_file']}` |",
            f"| Priced stock SHA-256 | `{priced['priced_stock_sha256']}` |",
            f"| Prices invented | {priced['price_inventions']} |",
        ]
    else:
        lines += [
            "**No priced solve rate is published, because none is computable from open data.** "
            "Every free source integrated here (PubChem Chemical Vendors, eMolecules free, "
            "Mcule free, ZINC, Enamine Open Structure Data) publishes availability but no "
            "prices, and no price is invented to fill the gap "
            f"(`price_inventions = {priced['price_inventions']}`). Reporting `0.0%` would read "
            "as a measurement; the deliverable is therefore the leaf-level procurement number: "
            "how many distinct leaves of stock-terminated routes are purchasable but carry no "
            "listed price.",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Stock-termination rate (STR) | {_pct(priced['str_solve_rate'])} |",
            "| Priced solve rate | not computable from open data |",
            f"| Distinct leaves of solved routes | {priced['distinct_solved_leaves']} |",
            f"| Distinct leaves purchasable in open stock | {priced['distinct_open_stocked_leaves']} |",
            f"| **Distinct purchasable leaves with no listed price** | "
            f"{priced['distinct_open_stocked_unpriced_leaves']} |",
            f"| Distinct leaves with a listed price | {priced['distinct_priced_leaves']} |",
            f"| Priced coverage of distinct leaves | "
            f"{_pct(priced['priced_coverage_of_distinct_leaves'])} |",
            f"| Prices invented | {priced['price_inventions']} |",
        ]

    lines += [
        "",
        f"Route dump SHA-256: `{priced['route_dump_sha256']}`.",
        "",
        TRACKS_END_MARKER,
    ]
    return "\n".join(lines)


README_PATH = REPO_ROOT / "README.md"
TIER0_PLANNER_PATH = REPO_ROOT / "results" / "tier0_planner_routes.json"


def update_readme_tracks_block(
    tier0: dict, priced: dict, readme_path: Path = README_PATH
) -> None:
    """Insert or replace the generated validity/priced-track block in the README."""
    rendered = render_tracks_readme_block(tier0, priced)
    text = readme_path.read_text(encoding="utf-8")
    if TRACKS_START_MARKER in text and TRACKS_END_MARKER in text:
        before = text.split(TRACKS_START_MARKER, 1)[0]
        after = text.split(TRACKS_END_MARKER, 1)[1]
        updated = before + rendered + after
    else:
        anchor = "<!-- BENCHMARK_TABLE_END -->"
        if anchor in text:
            head, tail = text.split(anchor, 1)
            updated = head + anchor + "\n\n" + rendered + tail
        else:
            updated = text.rstrip() + "\n\n" + rendered + "\n"
    readme_path.write_text(updated, encoding="utf-8")


def _stock_lookup(backend: LocalStockBackend):
    """Resolve a leaf exactly as the benchmark does, so "stocked" means the same thing here.

    ``scripts/benchmark_retrosynthesis.py`` falls back to parent-salt/free-base equivalents when
    the exact InChIKey is absent, and a target counts as solved on that basis. Using the bare
    ``lookup`` here would call some of those solved leaves unstocked and understate the
    leaf-level procurement number.
    """
    memo: dict[str, list] = {}

    def _lookup(ik: str) -> list:
        if ik not in memo:
            offs = list(backend.lookup(ik))
            if not offs:
                offs = backend.lookup_parent_equivalents(ik, exclude_inchikey=ik)
            memo[ik] = offs
        return memo[ik]

    return _lookup


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--route-dump", type=Path, required=True, help="JSONL route dump.")
    parser.add_argument("--priced-stock", type=Path, default=None, help="Local priced stock file.")
    parser.add_argument(
        "--open-data-only",
        action="store_true",
        help=(
            "No priced catalog is available: publish the leaf-level procurement number and "
            "record that a priced solve rate is not computable from open data."
        ),
    )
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
    parser.add_argument(
        "--update-readme",
        action="store_true",
        help="Insert or refresh the generated validity/priced-track block in the README.",
    )
    parser.add_argument("--readme", type=Path, default=README_PATH, help="README to update.")
    parser.add_argument(
        "--tier0-planner",
        type=Path,
        default=TIER0_PLANNER_PATH,
        help="Tier-0 planner receipt rendered beside the priced-track numbers.",
    )
    args = parser.parse_args(argv)

    if args.open_data_only == (args.priced_stock is not None):
        parser.error("pass exactly one of --priced-stock or --open-data-only")
    paths = [args.route_dump] if args.open_data_only else [args.route_dump, args.priced_stock]
    for path in paths:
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
            open_map[split] = _stock_lookup(backends[-1])
        common = {
            "method": args.method,
            "route_dump": str(args.route_dump),
            "route_dump_sha256": file_sha256(args.route_dump),
            "open_stock_splits": sorted(open_map),
        }
        if args.open_data_only:
            report = {
                **common,
                "priced_stock_file": None,
                "priced_stock_sha256": None,
                "note": (
                    "No priced catalog was available: every free source integrated here "
                    "publishes no prices, so a priced solve rate is not computable from open "
                    "data (priced_solve_rate_computable = false). Published instead is the "
                    "leaf-level procurement number: how many distinct leaves of solved routes "
                    "are stocked but carry no listed price. No price is invented "
                    "(price_inventions = 0)."
                ),
                **open_data_only_report(
                    targets, SplitStocks(open_map), currency=args.currency
                ),
            }
        else:
            priced = LocalStockBackend([args.priced_stock])
            backends.append(priced)
            report = {
                **common,
                "priced_catalog_available": True,
                "priced_solve_rate_computable": True,
                "priced_stock_file": args.priced_stock.name,
                "priced_stock_sha256": file_sha256(args.priced_stock),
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
    if args.update_readme:
        tier0 = json.loads(args.tier0_planner.read_text(encoding="utf-8"))
        update_readme_tracks_block(tier0, report, args.readme)
        print(f"Updated validity/priced track block in {args.readme}", file=sys.stderr)
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
