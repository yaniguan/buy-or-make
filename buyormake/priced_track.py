"""Priced stock track: separate buyable from affordable leaves (issue #44).

The benchmark reports whether a route terminates in stock, never whether the terminating
leaves carry listed prices. This re-scores existing per-target routes under two stock
configurations without touching the planner: the price-free open stock, and a priced
configuration where a leaf must resolve to a catalog entry with a listed price and currency
(the existing ``cost_complete`` condition). Null prices stay null; no prices are invented.

Every rate is taken over ALL evaluated targets, so ``priced_solve_rate <= solve_rate`` and
the STR-minus-priced gap subtracts two rates with the same denominator.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Union

from .canonical import normalize_smiles
from .cost import estimate_route_cost, purchasable_offers
from .schema import Offer, Route

OfferMap = Mapping[str, list]  # leaf InChIKey -> list[Offer]
StockLike = Union[OfferMap, Callable[[str], list]]


class SplitStocks:
    """Per-split stock configuration (e.g. PaRoutes n1 vs n5 stopping stocks)."""

    def __init__(self, stocks: Mapping[str, StockLike]):
        self.stocks = dict(stocks)


@dataclass(frozen=True)
class TargetRoute:
    """One evaluated target and the route dumped for it (``None`` when no route was found).

    A target is solved when the route has leaves and every leaf was purchasable in the open
    stock, matching the benchmark's solve criterion. Unsolved targets may still carry their
    best partial route; they count in every denominator.
    """

    split: str
    target_smiles: str
    route: Optional[Route]

    @property
    def solved(self) -> bool:
        r = self.route
        return r is not None and bool(r.leaves) and all(r.leaves_purchasable)


def _leaf_inchikey(smiles: str) -> Optional[str]:
    nm = normalize_smiles(smiles)
    return nm.inchikey if nm is not None else None


def _resolver(stock: Union[StockLike, SplitStocks]) -> Callable[[str, str], list[Offer]]:
    if isinstance(stock, SplitStocks):
        per_split = {k: _resolver(v) for k, v in stock.stocks.items()}

        def _split_lookup(split: str, ik: str) -> list[Offer]:
            fn = per_split.get(split)
            return fn(split, ik) if fn is not None else []

        return _split_lookup
    if isinstance(stock, Mapping):
        return lambda _split, ik: list(stock.get(ik, []))
    return lambda _split, ik: list(stock(ik))


def _priced(offers: Iterable[Offer], currency: str) -> bool:
    return any(
        o.price is not None and o.currency == currency for o in purchasable_offers(list(offers))
    )


def _score_target(t: TargetRoute, lookup: Callable[[str, str], list[Offer]], currency: str) -> dict:
    route = t.route
    if route is None or not route.leaves:
        return {"solved": False, "complete": False, "cost": None, "priced_completeness": 0.0,
                "invention": False, "stocked_unpriced": set()}
    leaf_offers: dict[str, list[Offer]] = {}
    leaf_keys: list[Optional[str]] = []
    for leaf in route.leaves:
        k = _leaf_inchikey(leaf)
        leaf_keys.append(k)
        if k is not None and k not in leaf_offers:
            leaf_offers[k] = lookup(t.split, k)
    distinct = sorted({(k or f"unparseable:{leaf}") for k, leaf in zip(leaf_keys, route.leaves)})
    priced_keys = {k for k in leaf_offers if _priced(leaf_offers[k], currency)}
    stocked_unpriced = {k for k, offs in leaf_offers.items() if offs and k not in priced_keys}
    est, complete = estimate_route_cost(
        t.target_smiles, list(route.leaves), leaf_offers, currency, steps=route.steps
    )
    # Invariant: a cost-complete route must not use any leaf lacking a listed price.
    invention = bool(complete) and any(k not in priced_keys for k in distinct)
    return {
        "solved": t.solved,
        "complete": bool(complete) and t.solved and not invention,
        "cost": est.value if (complete and est is not None) else None,
        "priced_completeness": len(priced_keys) / len(distinct) if distinct else 0.0,
        "invention": invention,
        "stocked_unpriced": stocked_unpriced if t.solved else set(),
    }


def _summarize(scored: list[dict], currency: str) -> dict:
    n = len(scored)
    solved = [s for s in scored if s["solved"]]
    priced = [s for s in solved if s["complete"]]
    costs = [s["cost"] for s in priced if s["cost"] is not None]
    stocked_unpriced: set[str] = set()
    for s in solved:
        stocked_unpriced |= s["stocked_unpriced"]
    return {
        "currency": currency,
        "n_targets": n,
        "solved_count": len(solved),
        "solve_rate": round(len(solved) / n, 4) if n else None,
        "priced_solved": len(priced),
        "priced_solve_rate": round(len(priced) / n, 4) if n else None,
        "priced_solve_rate_among_solved": (
            round(len(priced) / len(solved), 4) if solved else None
        ),
        "mean_priced_completeness": (
            round(statistics.mean(s["priced_completeness"] for s in scored), 4) if n else None
        ),
        "solved_mean_priced_completeness": (
            round(statistics.mean(s["priced_completeness"] for s in solved), 4) if solved else None
        ),
        "median_leaf_cost_lower_bound": round(statistics.median(costs), 6) if costs else None,
        "distinct_stocked_unpriced_leaves": len(stocked_unpriced),
        "price_inventions": sum(1 for s in scored if s["invention"]),
    }


def priced_track_report(
    targets: Iterable[TargetRoute],
    stock: Union[StockLike, SplitStocks],
    *,
    currency: str = "USD",
) -> dict:
    """Solve / priced-solve rates over all targets, overall and per split.

    ``priced_solve_rate`` counts targets that are solved and whose every leaf has a non-null
    price in ``currency`` (``est_cost_complete``), divided by the number of evaluated targets.
    ``price_inventions`` counts cost-complete routes that use a leaf with no listed price;
    such routes are never counted as priced-solved.
    """
    lookup = _resolver(stock)
    rows = [(t.split, _score_target(t, lookup, currency)) for t in targets]
    report = _summarize([s for _, s in rows], currency)
    report["by_split"] = {
        split: _summarize([s for sp, s in rows if sp == split], currency)
        for split in sorted({sp for sp, _ in rows})
    }
    return report


def priced_route_report(
    routes: Iterable[Route],
    priced_stock: Union[StockLike, SplitStocks],
    *,
    n_targets: int,
    currency: str = "USD",
    split: str = "all",
) -> dict:
    """Score solved ``routes`` against ``n_targets`` evaluated targets (unsolved ones have no route)."""
    targets = []
    for r in routes:
        smi = r.steps[0].product if r.steps else (r.leaves[0] if r.leaves else "")
        targets.append(TargetRoute(split=split, target_smiles=smi, route=r))
    if n_targets < len(targets):
        raise ValueError("n_targets must be >= the number of solved routes")
    targets.extend(TargetRoute(split=split, target_smiles="", route=None)
                   for _ in range(n_targets - len(targets)))
    return priced_track_report(targets, priced_stock, currency=currency)


def _gap(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return round(a - b, 4) if a is not None and b is not None else None


def compare_stock_configs(
    targets: Iterable[TargetRoute],
    open_stock: Union[StockLike, SplitStocks],
    priced_stock: Union[StockLike, SplitStocks],
    *,
    currency: str = "USD",
) -> dict:
    """Report the gap between STR and priced-solve rate across two stock sets on the same targets."""
    targets = list(targets)
    open_cfg = priced_track_report(targets, open_stock, currency=currency)
    priced = priced_track_report(targets, priced_stock, currency=currency)
    # Leaves of solved routes that are stocked in the open stock but have no listed price in
    # the priced configuration: the actionable procurement number.
    open_lookup, priced_lookup = _resolver(open_stock), _resolver(priced_stock)
    open_stocked_unpriced: set[str] = set()
    for t in targets:
        if not t.solved:
            continue
        for leaf in t.route.leaves:
            k = _leaf_inchikey(leaf)
            if k is None or k in open_stocked_unpriced:
                continue
            if open_lookup(t.split, k) and not _priced(priced_lookup(t.split, k), currency):
                open_stocked_unpriced.add(k)
    return {
        "str_solve_rate": priced["solve_rate"],
        "open_stock": open_cfg,
        "priced_stock": priced,
        "str_minus_priced_solve_rate": _gap(priced["solve_rate"], priced["priced_solve_rate"]),
        "str_minus_priced_solve_rate_by_split": {
            sp: _gap(v["solve_rate"], v["priced_solve_rate"])
            for sp, v in priced["by_split"].items()
        },
        "distinct_open_stocked_unpriced_leaves": len(open_stocked_unpriced),
    }


def open_data_only_report(
    targets: Iterable[TargetRoute],
    open_stock: Union[StockLike, SplitStocks],
    *,
    currency: str = "USD",
) -> dict:
    """Leaf-level procurement report for when no priced catalog exists (issue #47 kill criterion).

    Every free source this repository integrates is price-free by construction, so for an
    open-data-only run there is nothing to divide by: a priced solve rate is *not computable*,
    which is not the same as being zero. This deliberately omits ``priced_solve_rate`` rather
    than publishing a misreadable ``0.0`` and instead reports the actionable number -- how many
    distinct leaves of solved routes are stocked but carry no listed price.

    ``priced_coverage_of_distinct_leaves`` is the figure the kill criterion thresholds at ~10%;
    with a price-free stock it is exactly ``0.0``.
    """
    targets = list(targets)
    open_cfg = priced_track_report(targets, open_stock, currency=currency)
    lookup = _resolver(open_stock)

    stocked: set[str] = set()
    distinct_leaves: set[str] = set()
    priced_leaves: set[str] = set()
    for t in targets:
        if not t.solved or t.route is None:
            continue
        for leaf in t.route.leaves:
            k = _leaf_inchikey(leaf)
            if k is None:
                continue
            distinct_leaves.add(k)
            offers = lookup(t.split, k)
            if offers:
                stocked.add(k)
                # Measured, not assumed: if the "open" stock ever did carry listed prices this
                # would be non-zero and the kill criterion would not apply.
                if _priced(offers, currency):
                    priced_leaves.add(k)

    return {
        "priced_catalog_available": False,
        "priced_solve_rate_computable": False,
        "currency": currency,
        "n_targets": open_cfg["n_targets"],
        "solved_count": open_cfg["solved_count"],
        "str_solve_rate": open_cfg["solve_rate"],
        "distinct_solved_leaves": len(distinct_leaves),
        "distinct_open_stocked_leaves": len(stocked),
        "distinct_open_stocked_unpriced_leaves": len(stocked - priced_leaves),
        "distinct_priced_leaves": len(priced_leaves),
        "priced_coverage_of_distinct_leaves": (
            round(len(priced_leaves) / len(distinct_leaves), 4) if distinct_leaves else 0.0
        ),
        "price_inventions": open_cfg["price_inventions"],
        "open_stock": open_cfg,
        "by_split": {
            sp: {
                "n_targets": v["n_targets"],
                "solved_count": v["solved_count"],
                "str_solve_rate": v["solve_rate"],
                "distinct_stocked_unpriced_leaves": v["distinct_stocked_unpriced_leaves"],
            }
            for sp, v in open_cfg["by_split"].items()
        },
    }


def load_route_dump(path: Union[str, Path], method: Optional[str] = None) -> list[TargetRoute]:
    """Read a JSONL route dump written by ``scripts/benchmark_retrosynthesis.py --route-dump``."""
    out: list[TargetRoute] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if method is not None and rec.get("method") != method:
                continue
            route = Route.model_validate(rec["route"]) if rec.get("route") is not None else None
            out.append(TargetRoute(split=rec["dataset"], target_smiles=rec["target_smiles"],
                                   route=route))
    return out
