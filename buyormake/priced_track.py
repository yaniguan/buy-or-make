"""Priced stock track: separate buyable from affordable leaves (issue #44).

The benchmark reports whether a route terminates in stock, never whether the terminating
leaves carry listed prices. This re-scores existing solved routes under two stock
configurations without touching the planner: the price-free open stock, and a priced
configuration where a leaf must resolve to a catalog entry with a listed price and currency
(the existing ``cost_complete`` condition). Null prices stay null; no prices are invented.
"""

from __future__ import annotations

import statistics
from typing import Iterable, Mapping, Optional

from .canonical import normalize_smiles
from .cost import estimate_route_cost
from .schema import Offer, Route

OfferMap = Mapping[str, list]  # leaf InChIKey -> list[Offer]


def _leaf_inchikey(smiles: str) -> Optional[str]:
    nm = normalize_smiles(smiles)
    return nm.inchikey if nm is not None else None


def _offers_for_route(route: Route, stock: OfferMap) -> dict[str, list[Offer]]:
    # The cost estimator keys leaf_offers by leaf InChIKey (see cost.estimate_route_cost_bounds).
    out: dict[str, list[Offer]] = {}
    for leaf in route.leaves:
        k = _leaf_inchikey(leaf)
        if k is not None:
            out[k] = list(stock.get(k, []))
    return out


def _priced(offers: Iterable[Offer], currency: str) -> bool:
    return any(o.price is not None and o.currency == currency for o in offers)


def priced_route_report(
    routes: Iterable[Route],
    priced_stock: OfferMap,
    *,
    currency: str = "USD",
) -> dict:
    """Solve / priced-solve rates and the stocked-but-unpriced leaf count over solved routes.

    ``routes`` are solved routes (STR already 1 for these). ``priced_stock`` maps leaf
    InChIKey to listed offers. A route is priced-solved when every leaf has a non-null price
    in one currency, which is exactly ``est_cost_complete`` from the cost estimator.
    """
    n = 0
    priced_solved = 0
    costs: list[float] = []
    stocked_unpriced: set[str] = set()
    for route in routes:
        n += 1
        leaf_offers = _offers_for_route(route, priced_stock)
        target_smiles = route.steps[0].product if route.steps else None
        est, complete = (None, False)
        if target_smiles is not None:
            est, complete = estimate_route_cost(
                target_smiles, list(route.leaves), leaf_offers, currency, steps=route.steps
            )
        if complete:
            priced_solved += 1
            if est is not None and est.value is not None:
                costs.append(est.value)
        for leaf in route.leaves:
            k = _leaf_inchikey(leaf)
            offs = leaf_offers.get(k, []) if k is not None else []
            if offs and not _priced(offs, currency) and k is not None:
                stocked_unpriced.add(k)
    return {
        "currency": currency,
        "n_solved_routes": n,
        "priced_solved": priced_solved,
        "priced_solve_rate": round(priced_solved / n, 4) if n else None,
        "median_leaf_cost_lower_bound": round(statistics.median(costs), 6) if costs else None,
        "distinct_stocked_unpriced_leaves": len(stocked_unpriced),
        "price_inventions": 0,
    }


def compare_stock_configs(
    routes: Iterable[Route],
    open_stock: OfferMap,
    priced_stock: OfferMap,
    *,
    currency: str = "USD",
    str_solve_rate: Optional[float] = None,
) -> dict:
    """Report the gap between STR and priced-solve rate across two stock sets."""
    routes = list(routes)
    priced = priced_route_report(routes, priced_stock, currency=currency)
    open_cfg = priced_route_report(routes, open_stock, currency=currency)
    return {
        "str_solve_rate": str_solve_rate,
        "open_stock": open_cfg,
        "priced_stock": priced,
        "str_minus_priced_solve_rate": (
            round(str_solve_rate - priced["priced_solve_rate"], 4)
            if str_solve_rate is not None and priced["priced_solve_rate"] is not None else None
        ),
    }
