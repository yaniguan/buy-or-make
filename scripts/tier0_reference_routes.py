"""Run the Tier-0 validity gates (#42) over reference routes or the planner's own solved routes.

Two modes, writing two separate receipts so the two populations are never confused:

* **Reference mode** (default) scores a sample of PaRoutes literature reference route trees and
  writes ``results/tier0_reference_routes.json``. This is a pipeline check on hand-curated
  routes: it says nothing about what the planner produces.
* **Planner mode** (``--route-dump``) scores the routes the benchmark actually found, on the same
  evaluated-target denominator the stock-termination rate (STR) uses, and writes
  ``results/tier0_planner_routes.json``. Pass ``--reaction-index`` to point the ``forward_lookup``
  gate at the benchmark's leakage-free reaction index so the gate returns a verdict instead of
  being skipped.

The headline ``tier0_valid_solve_rate`` requires the two gates that assert a chemical error
(``balance``, ``chemoselectivity``). ``forward_lookup`` is reported beside it, never folded into
it: a step absent from a deliberately held-out index is a corpus miss, not a wrong disconnection.

Raw PaRoutes files, route dumps and reaction indexes all stay gitignored under ``data/``.

Usage:
    # Reference routes (reproduces results/tier0_reference_routes.json)
    python scripts/tier0_reference_routes.py --n 1500

    # Planner-solved routes with a live forward_lookup gate
    python scripts/tier0_reference_routes.py \
        --route-dump data/route_dump.jsonl \
        --reaction-index data/benchmark_cache/bench_rxn_heldout_paroutes_uspto50k_leakfree.sqlite
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from buyormake.canonical import file_sha256, normalize_smiles
from buyormake.priced_track import load_route_dump
from buyormake.routes import ReactionLookupBackend, _walk_aizynth_tree
from buyormake.schema import Route
from buyormake.validity import tier0_report, tier0_solved_report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tier0_reference_routes.json"
PLANNER_OUT = ROOT / "results" / "tier0_planner_routes.json"
HEADLINE_METHOD = "retro_star_max5_leakage_free"
DEFAULT_N_PER_DATASET = 1500


def _route_from_tree(tree: dict) -> Route | None:
    steps: list = []
    leaves: list[str] = []
    leaves_ok: list[bool] = []
    _walk_aizynth_tree(tree, steps, leaves, leaves_ok)
    nm = normalize_smiles(tree["smiles"])
    if nm is None or not steps:
        return None
    return Route(target_inchikey=nm.inchikey, n_steps=len(steps), steps=steps,
                 leaves=leaves, leaves_purchasable=leaves_ok, method="paroutes_reference",
                 est_cost_method="none", est_cost_complete=False)


def _run_reference(a: argparse.Namespace) -> dict:
    pairs: list = []
    for dataset, path in (("paroutes_n1", a.n1), ("paroutes_n5", a.n5)):
        p = Path(path)
        if not p.exists():
            continue
        trees = json.loads(p.read_text())[: a.n]
        for t in trees:
            r = _route_from_tree(t)
            if r is not None:
                pairs.append((dataset, r))

    report = tier0_report(pairs)
    report["note"] = ("Tier-0 gates on PaRoutes literature reference routes (forward_lookup "
                      "skipped: no reaction index passed). These are hand-curated routes, not "
                      "planner output; see results/tier0_planner_routes.json for the planner's "
                      "own solved routes on the STR denominator.")
    report["n_routes"] = len(pairs)
    report["n_per_dataset_requested"] = a.n
    return report


def _run_planner(a: argparse.Namespace) -> dict:
    targets = load_route_dump(a.route_dump, method=a.method)
    if not targets:
        raise SystemExit(
            f"No rows for method {a.method!r} in {a.route_dump}; "
            "re-run scripts/benchmark_retrosynthesis.py --route-dump <path>"
        )

    n_targets_by_dataset = Counter(t.split for t in targets)
    solved = [(t.split, t.route) for t in targets if t.solved and t.route is not None]

    backend = None
    index_path = None
    if a.reaction_index is not None:
        index_path = Path(a.reaction_index)
        if not index_path.is_file():
            raise SystemExit(f"Reaction index not found: {index_path}")
        backend = ReactionLookupBackend(index_path)
        if not backend.available:
            raise SystemExit(f"Reaction index could not be opened: {index_path}")
    try:
        report = tier0_solved_report(solved, dict(n_targets_by_dataset), backend)
    finally:
        if backend is not None:
            backend.close()

    report["method"] = a.method
    report["route_dump"] = str(a.route_dump)
    report["route_dump_sha256"] = file_sha256(Path(a.route_dump))
    report["reaction_index"] = str(index_path) if index_path is not None else None
    report["forward_lookup_gate"] = "active" if backend is not None else "skipped_no_index"
    report["note"] = (
        "Tier-0 gates on the routes the planner actually found, scored over every evaluated "
        "target so tier0_valid_solve_rate and str_solve_rate share the STR denominator. "
        "tier0_valid_solve_rate requires balance and chemoselectivity only; forward_lookup is "
        "reported separately because a step missing from the leakage-free held-out index is a "
        "corpus miss, not a chemical error."
    )
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[0])
    ap.add_argument("--n1", default=str(ROOT / "data/open_corpora/paroutes/ref_routes_n1.json"))
    ap.add_argument("--n5", default=str(ROOT / "data/open_corpora/paroutes/ref_routes_n5.json"))
    ap.add_argument("--n", type=int, default=DEFAULT_N_PER_DATASET,
                    help="reference-mode routes to sample per dataset")
    ap.add_argument("--route-dump", default=None,
                    help="JSONL route dump from benchmark_retrosynthesis.py --route-dump; "
                         "switches to planner mode")
    ap.add_argument("--reaction-index", default=None,
                    help="SQLite reaction index for the forward_lookup gate (planner mode)")
    ap.add_argument("--method", default=HEADLINE_METHOD,
                    help="route-dump method to score in planner mode")
    ap.add_argument("--out", default=None,
                    help="destination JSON (defaults per mode under results/)")
    a = ap.parse_args(argv)

    if a.reaction_index is not None and a.route_dump is None:
        ap.error("--reaction-index only applies in planner mode; pass --route-dump too")

    planner_mode = a.route_dump is not None
    report = _run_planner(a) if planner_mode else _run_reference(a)
    out = Path(a.out) if a.out else (PLANNER_OUT if planner_mode else OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
