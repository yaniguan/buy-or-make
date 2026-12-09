"""Starting-material-constrained Retro* evaluation helpers (issue #43).

Tango* keeps Retro* but biases search toward a designated starting material. The planner
penalty lives in ``RetroStarPlanner`` (``preferred_smiles`` / ``preferred_weight``); this
module holds the evaluation pieces: picking the designated leaf, measuring the free-lunch
baseline (how many already-solved routes contain that leaf), and checking whether a route
used the preferred leaf.
"""

from __future__ import annotations

from typing import Iterable, Optional

from rdkit import Chem

from .canonical import normalize_smiles
from .retro_star import _heavy_element_counts
from .schema import Route


def _heavy_atom_count(smiles: str) -> int:
    nm = normalize_smiles(smiles)
    if nm is None:
        return -1
    m = Chem.MolFromSmiles(nm.canonical_smiles)
    if m is None:
        return -1
    return sum(_heavy_element_counts(m).values())


def leaf_inchikey(smiles: str) -> Optional[str]:
    nm = normalize_smiles(smiles)
    return nm.inchikey if nm is not None else None


def heaviest_leaf(route: Route) -> Optional[str]:
    """InChIKey of the route's heaviest leaf (the Tango* sm* construction)."""
    best: Optional[str] = None
    best_n = -1
    for leaf in route.leaves:
        n = _heavy_atom_count(leaf)
        if n > best_n:
            best_n = n
            best = leaf_inchikey(leaf)
    return best


def preferred_leaf_used(route: Route, preferred_inchikeys: set[str]) -> bool:
    """True when any route leaf is in the preferred starting-material set."""
    pref = set(preferred_inchikeys)
    for leaf in route.leaves:
        k = leaf_inchikey(leaf)
        if k is not None and k in pref:
            return True
    return False


def free_lunch_baseline(
    solved_routes: Iterable[tuple[str, Route]],
    designated: dict[str, str],
) -> dict:
    """Share of already-solved routes that already contain their designated leaf.

    ``solved_routes`` is ``(target_inchikey, Route)`` pairs; ``designated`` maps
    target_inchikey -> required leaf InChIKey. This is the baseline a constrained solve rate
    must beat before the penalty is worth keeping.
    """
    n = 0
    hit = 0
    for target, route in solved_routes:
        want = designated.get(target)
        if want is None:
            continue
        n += 1
        if preferred_leaf_used(route, {want}):
            hit += 1
    return {"n": n, "already_contains_designated": hit,
            "free_lunch_rate": round(hit / n, 4) if n else None}


def constrained_solve_report(
    results: Iterable[tuple[str, Optional[Route], str]],
    designated: dict[str, str],
) -> dict:
    """Constrained solve rate over ``(target, route_or_None, _)`` results.

    A target counts as constrained-solved when a route was found and it uses the designated
    leaf. Also reports plain solve rate for comparison with the unconstrained baseline.
    """
    n = 0
    solved = 0
    constrained = 0
    for target, route, _ in results:
        n += 1
        if route is None:
            continue
        solved += 1
        want = designated.get(target)
        if want is not None and preferred_leaf_used(route, {want}):
            constrained += 1
    return {"n_targets": n, "solved": solved, "constrained_solved": constrained,
            "solve_rate": round(solved / n, 4) if n else None,
            "constrained_solve_rate": round(constrained / n, 4) if n else None}
