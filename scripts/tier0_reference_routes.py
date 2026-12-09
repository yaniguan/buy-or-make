"""Run the Tier-0 validity gates (#42) over a sample of PaRoutes reference routes.

This exercises buyormake.validity on real route trees and writes a small summary receipt
(benchmarks/tier0_reference_routes.json). It is a pipeline check on literature-derived
routes; the full STR-vs-Tier-0 comparison in the issue needs the planner's solved-route
dumps and the reaction index (see the PR notes). Raw PaRoutes files stay gitignored under
data/.

Usage:
    python benchmarks/tier0_reference_routes.py --n 1000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from buyormake.canonical import normalize_smiles
from buyormake.routes import _walk_aizynth_tree
from buyormake.schema import Route
from buyormake.validity import tier0_report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tier0_reference_routes.json"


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", default=str(ROOT / "data/open_corpora/paroutes/ref_routes_n1.json"))
    ap.add_argument("--n5", default=str(ROOT / "data/open_corpora/paroutes/ref_routes_n5.json"))
    ap.add_argument("--n", type=int, default=1000, help="routes to sample per dataset")
    a = ap.parse_args()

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
    report["note"] = ("Tier-0 gates on PaRoutes reference routes (forward_lookup skipped: no "
                      "reaction index committed). STR-vs-Tier-0 on planner-solved routes needs "
                      "the solved-route dumps and the indexed corpus.")
    report["n_routes"] = len(pairs)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
