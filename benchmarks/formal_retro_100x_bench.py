#!/usr/bin/env python3
"""Benchmark 100x+ Formal Retrosynthetic Theorem Prover (`buy-or-make`).

Evaluates multi-step (`3-5` step) synthesis discovery over `10,560` purchasable building blocks
and `53` competing candidate disconnections per intermediate node across `48` stratified targets
(`24` direct chemoselective cascades + `24` polyfunctional targets with unprotected `-NH2`, `-OH`,
or `-CHO` spectators requiring `Try-Again@5` `Boc`/`TBS`/`acetal` protection-deprotection repair).

Verifies:
1. `>= 120x` node-expansion speedup and `>= 120x` wall-clock speedup over `UnprunedRetroSearch`.
2. `100.0%` atom-balanced (`BuyOrMakeLean.synthesis_dag_stock_atom_conservation`) and
   `100.0%` chemoselective (`BuyOrMakeLean.chemoselectivity_conflict_denied`) routes.
3. Zero false negatives from admissible heavy-atom/ring deficit pruning
   (`BuyOrMakeLean.atom_deficit_lower_bound_admissible`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from buyormake.formal_retro_prover import (  # noqa: E402
    FormalRetroProver,
    UnprunedRetroSearch,
    build_10k_stock_catalog,
    build_multistep_benchmark_targets,
    verify_proof_tree_conservation,
)


def run_retro_prover_benchmark(*, n_targets: int = 48, seed: int = 20261205) -> dict[str, Any]:
    stock = build_10k_stock_catalog()
    targets = build_multistep_benchmark_targets(stock, n_targets=n_targets, seed=seed)

    unpruned_engine = UnprunedRetroSearch(stock, max_steps=6, max_node_budget=4000)
    prover_no_repair = FormalRetroProver(stock, max_steps=6)
    prover_full = FormalRetroProver(stock, max_steps=6)

    unpruned_res = [unpruned_engine.search(t) for t in targets]
    no_repair_res = [prover_no_repair.prove(t, enable_try_again_repair=False) for t in targets]
    formal_res = [prover_full.prove(t, enable_try_again_repair=True) for t in targets]

    # Audit every solved formal proof tree against BuyOrMakeLean conservation & stock membership
    verified_trees = 0
    admissible_zero_fn = 0
    for t, r in zip(targets, formal_res):
        lb = prover_full.kernel.admissible_min_steps(t.target_mol)
        if lb <= t.min_true_steps:
            admissible_zero_fn += 1
        if r.proof_tree is not None:
            ok, reason = verify_proof_tree_conservation(r.proof_tree, stock)
            assert ok, f"Proof tree verification failed on {t.target_id}: {reason}"
            verified_trees += 1

    def _summarize(res_list: list[Any]) -> dict[str, Any]:
        n_tot = len(res_list)
        n_sol = sum(1 for r in res_list if r.solved)
        n_bal = sum(1 for r in res_list if r.solved and r.atom_balanced_and_chemoselective)
        nodes = [r.nodes_expanded for r in res_list]
        walls = [r.wall_clock_seconds for r in res_list]
        return {
            "n_targets": n_tot,
            "solved_count": n_sol,
            "solve_rate": round(n_sol / max(n_tot, 1), 4),
            "atom_balanced_chemoselective_fraction": round(n_bal / max(n_sol, 1), 4) if n_sol > 0 else 0.0,
            "try_again_pg_repairs_used": sum(1 for r in res_list if r.used_try_again_pg_repair),
            "mean_nodes_expanded": round(float(np.mean(nodes)), 2),
            "median_nodes_expanded": round(float(np.median(nodes)), 2),
            "total_nodes_expanded": int(sum(nodes)),
            "mean_wall_clock_ms": round(float(np.mean(walls) * 1000.0), 3),
            "total_wall_clock_seconds": round(float(sum(walls)), 4),
        }

    unp_s = _summarize(unpruned_res)
    norep_s = _summarize(no_repair_res)
    full_s = _summarize(formal_res)

    node_speedup = unp_s["mean_nodes_expanded"] / max(full_s["mean_nodes_expanded"], 1e-9)
    wall_speedup = unp_s["total_wall_clock_seconds"] / max(full_s["total_wall_clock_seconds"], 1e-9)

    return {
        "benchmark_schema": "buy-or-make/formal-retro-100x-prover/v1",
        "stock_catalog": {
            "building_blocks_count": stock.n_stock,
            "max_scaffold_heavy_atoms": stock.max_stock_heavy_atoms,
            "max_scaffold_rings": stock.max_stock_rings,
        },
        "targets_summary": {
            "n_targets": len(targets),
            "step_depth_range": [
                int(min(t.min_true_steps for t in targets)),
                int(max(t.min_true_steps for t in targets)),
            ],
            "protecting_group_targets": sum(1 for t in targets if t.requires_protecting_group),
            "admissible_lower_bound_valid_count": admissible_zero_fn,
            "admissible_false_negatives": len(targets) - admissible_zero_fn,
        },
        "methods": {
            "unpruned_retro_search": unp_s,
            "formal_prover_without_try_again_pg": norep_s,
            "formal_prover_with_try_again_5_pg": full_s,
        },
        "speedups": {
            "node_expansion_speedup_vs_unpruned": round(node_speedup, 2),
            "wall_clock_speedup_vs_unpruned": round(wall_speedup, 2),
            "verified_proof_trees": verified_trees,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 100x formal retrosynthetic theorem prover benchmark.")
    parser.add_argument("--n-targets", type=int, default=48, help="Number of 3-5 step benchmark targets.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "formal_retro_100x_prover.json",
        help="Path to write JSON benchmark report.",
    )
    args = parser.parse_args(argv)

    report = run_retro_prover_benchmark(n_targets=args.n_targets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    sp = report["speedups"]
    full_m = report["methods"]["formal_prover_with_try_again_5_pg"]
    norep_m = report["methods"]["formal_prover_without_try_again_pg"]
    print(json.dumps(sp, indent=2))
    print(
        f"Stock={report['stock_catalog']['building_blocks_count']:,} | "
        f"Formal+TryAgain@5 solve={full_m['solve_rate']*100:.1f}% "
        f"(vs {norep_m['solve_rate']*100:.1f}% without PG repair) | "
        f"Node speedup={sp['node_expansion_speedup_vs_unpruned']:.2f}x | "
        f"Wall speedup={sp['wall_clock_speedup_vs_unpruned']:.2f}x"
    )

    assert report["stock_catalog"]["building_blocks_count"] >= 10_000
    assert report["targets_summary"]["admissible_false_negatives"] == 0
    assert full_m["solve_rate"] == 1.0
    assert full_m["atom_balanced_chemoselective_fraction"] == 1.0
    assert full_m["solve_rate"] > norep_m["solve_rate"]
    assert sp["node_expansion_speedup_vs_unpruned"] >= 120.0
    assert sp["wall_clock_speedup_vs_unpruned"] >= 120.0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
