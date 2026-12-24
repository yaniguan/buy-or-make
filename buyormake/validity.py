"""Tier-0 chemical-validity gates for solved routes (issue #42).

A solved route can terminate in stock yet contain chemically implausible steps, so a
stock-termination rate (STR) overstates quality. These gates score each finished step of a
solved ``Route`` offline, independent of the planner, so a Tier-0-valid rate can be reported
beside STR on the same route dumps.

Three independent gates per step:

* ``balance`` - heavy-atom and per-element conservation (every product heavy atom must be
  supplied by the reactants; reagents may add atoms but never remove them).
* ``chemoselectivity`` - the extended functional-group / chemoselectivity guard the planner
  uses during candidate generation, applied here to the finished step.
* ``forward_lookup`` - a forward-direction check against the indexed reaction corpus: does any
  recorded reaction with the same reactant set yield the claimed product? Skipped (``None``)
  when no reaction index is available, so the gate never invents a verdict.

``balance`` and ``chemoselectivity`` assert a chemical error; ``forward_lookup`` does not. A step
absent from a deliberately leakage-free held-out index is a corpus miss, not evidence that the
disconnection is wrong, so :data:`CHEMICAL_ERROR_GATES` names the two gates that carry the
headline rate and ``forward_lookup`` is always reported beside it rather than folded into it
(see :func:`tier0_solved_report`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

from rdkit import Chem

from .canonical import normalize_smiles
from .retro_star import _has_extended_chemoselectivity_conflict, _heavy_element_counts
from .schema import Route, RouteStep

GATES = ("balance", "chemoselectivity", "forward_lookup")

#: Gates whose failure means the step is chemically wrong, as opposed to merely unrecorded.
CHEMICAL_ERROR_GATES = ("balance", "chemoselectivity")


def _mol(smiles: str) -> Optional[Chem.Mol]:
    nm = normalize_smiles(smiles)
    if nm is None:
        return None
    return Chem.MolFromSmiles(nm.canonical_smiles)


def balance_gate(step: RouteStep) -> tuple[bool, str]:
    """Pass when no product heavy element exceeds the total supplied by the reactants."""
    prod = _mol(step.product)
    if prod is None:
        return False, "unparseable product"
    prod_counts = _heavy_element_counts(prod)
    reactant_counts: Counter[str] = Counter()
    for r in step.reactants:
        rm = _mol(r)
        if rm is None:
            return False, f"unparseable reactant {r!r}"
        reactant_counts += _heavy_element_counts(rm)
    deficits = {el: n - reactant_counts.get(el, 0) for el, n in prod_counts.items()
                if n > reactant_counts.get(el, 0)}
    if deficits:
        return False, f"product elements not supplied by reactants: {dict(sorted(deficits.items()))}"
    return True, "balanced"


def chemoselectivity_gate(step: RouteStep) -> tuple[bool, str]:
    """Pass unless the extended chemoselectivity guard flags the finished step's reactants."""
    frag_mols: list[Chem.Mol] = []
    for r in step.reactants:
        rm = _mol(r)
        if rm is None:
            return False, f"unparseable reactant {r!r}"
        frag_mols.append(rm)
    tpl = step.template_or_reference or ""
    conflict = _has_extended_chemoselectivity_conflict(tpl, frag_mols)
    return (not conflict), ("conflict" if conflict else "ok")


def _reactant_key(smiles_list: Iterable[str]) -> Optional[tuple[str, ...]]:
    keys: list[str] = []
    for s in smiles_list:
        nm = normalize_smiles(s)
        if nm is None:
            return None
        keys.append(nm.inchikey)
    return tuple(sorted(keys))


def forward_lookup_gate(step: RouteStep, backend) -> Optional[tuple[bool, str]]:
    """Pass when the corpus records a reaction with the same reactant set yielding the product.

    Returns ``None`` when no index is available so the caller can treat the gate as skipped.
    """
    if backend is None or not getattr(backend, "available", False):
        return None
    prod_nm = normalize_smiles(step.product)
    if prod_nm is None:
        return False, "unparseable product"
    want = _reactant_key(step.reactants)
    if want is None:
        return False, "unparseable reactant"
    recorded = backend.one_step(prod_nm.inchikey, prod_nm.canonical_smiles, limit=50)
    for rec in recorded:
        if _reactant_key(rec.reactants) == want:
            return True, "found forward match"
    return False, "no forward reaction with this reactant set yields the product"


@dataclass
class RouteGateResult:
    target_inchikey: str
    gates: dict[str, Optional[bool]] = field(default_factory=dict)
    details: dict[str, str] = field(default_factory=dict)

    @property
    def tier0_valid(self) -> bool:
        """Valid when no gate that produced a verdict failed (skipped gates do not fail)."""
        return all(v is not False for v in self.gates.values())


def tier0_gates(route: Route, backend=None) -> RouteGateResult:
    """Run every gate over a route's steps; a route fails a gate if any step fails it."""
    res = RouteGateResult(target_inchikey=route.target_inchikey)
    agg: dict[str, Optional[bool]] = {g: True for g in ("balance", "chemoselectivity")}
    agg["forward_lookup"] = None if backend is None or not getattr(backend, "available", False) else True
    for i, step in enumerate(route.steps):
        for name, fn in (("balance", balance_gate), ("chemoselectivity", chemoselectivity_gate)):
            ok, detail = fn(step)
            if not ok and agg[name] is not False:
                agg[name] = False
                res.details[name] = f"step {i}: {detail}"
        fl = forward_lookup_gate(step, backend)
        if fl is not None:
            ok, detail = fl
            if not ok and agg["forward_lookup"] is not False:
                agg["forward_lookup"] = False
                res.details["forward_lookup"] = f"step {i}: {detail}"
    res.gates = agg
    return res


def tier0_valid(route: Route, backend=None) -> bool:
    return tier0_gates(route, backend).tier0_valid


def tier0_report(
    routes: Iterable[tuple[str, Route]],
    backend=None,
) -> dict:
    """Fraction of solved routes failing each gate, overall and per dataset.

    ``routes`` is an iterable of ``(dataset, Route)`` pairs (one solved route each).
    """
    overall = {"n": 0, "failed_any": 0, **{g: 0 for g in GATES}, "skipped_forward_lookup": 0}
    by_dataset: dict[str, dict] = {}
    for dataset, route in routes:
        r = tier0_gates(route, backend)
        buckets = [overall, by_dataset.setdefault(dataset, {"n": 0, "failed_any": 0,
                                                            **{g: 0 for g in GATES},
                                                            "skipped_forward_lookup": 0})]
        failed_any = False
        for b in buckets:
            b["n"] += 1
        for g in GATES:
            v = r.gates.get(g)
            if v is None:
                for b in buckets:
                    if g == "forward_lookup":
                        b["skipped_forward_lookup"] += 1
            elif v is False:
                failed_any = True
                for b in buckets:
                    b[g] += 1
        if failed_any:
            for b in buckets:
                b["failed_any"] += 1

    def _rates(b: dict) -> dict:
        n = b["n"] or 1
        out = {"n": b["n"], "failed_any": b["failed_any"],
               "tier0_valid_rate": round(1 - b["failed_any"] / n, 4),
               "skipped_forward_lookup": b["skipped_forward_lookup"]}
        for g in GATES:
            out[f"{g}_fail_rate"] = round(b[g] / n, 4)
        return out

    return {"overall": _rates(overall),
            "by_dataset": {d: _rates(b) for d, b in sorted(by_dataset.items())}}


def _solved_bucket() -> dict:
    return {"n_targets": 0, "solved": 0, "chem_valid": 0, "all_gate_valid": 0,
            **{g: 0 for g in GATES}, "skipped_forward_lookup": 0, "steps": 0}


def tier0_solved_report(
    solved_routes: Iterable[tuple[str, Route]],
    n_targets_by_dataset: Mapping[str, int],
    backend=None,
) -> dict:
    """Tier-0-valid solve rate on the *same denominator as STR*, overall and per split.

    ``solved_routes`` holds one ``(dataset, Route)`` pair per **solved** target;
    ``n_targets_by_dataset`` gives the number of **evaluated** targets per dataset, so every
    rate below divides by all evaluated targets exactly as the benchmark's stock-termination
    rate does. Unsolved targets have no route to gate and count only in the denominator.

    The headline ``tier0_valid_solve_rate`` requires a solved route to pass
    :data:`CHEMICAL_ERROR_GATES`. ``forward_lookup`` is reported separately
    (``forward_lookup_fail_rate``, ``skipped_forward_lookup``) and additionally folded into
    ``tier0_valid_solve_rate_incl_forward_lookup`` for readers who want the strict variant; a
    step missing from a held-out index is a corpus miss, not a chemical error.

    Raises ``KeyError`` if a solved route names a dataset absent from ``n_targets_by_dataset``,
    and ``ValueError`` if any split reports more solved routes than evaluated targets.
    """
    buckets: dict[str, dict] = {d: _solved_bucket() for d in n_targets_by_dataset}
    for dataset, n in n_targets_by_dataset.items():
        buckets[dataset]["n_targets"] = int(n)

    for dataset, route in solved_routes:
        if dataset not in buckets:
            raise KeyError(
                f"solved route for dataset {dataset!r} absent from n_targets_by_dataset"
            )
        b = buckets[dataset]
        r = tier0_gates(route, backend)
        b["solved"] += 1
        b["steps"] += len(route.steps)
        if all(r.gates.get(g) is not False for g in CHEMICAL_ERROR_GATES):
            b["chem_valid"] += 1
        if r.tier0_valid:
            b["all_gate_valid"] += 1
        for g in GATES:
            v = r.gates.get(g)
            if v is False:
                b[g] += 1
            elif v is None and g == "forward_lookup":
                b["skipped_forward_lookup"] += 1

    overall = _solved_bucket()
    for b in buckets.values():
        for k in overall:
            overall[k] += b[k]

    def _rates(b: dict) -> dict:
        n_t = b["n_targets"]
        if b["solved"] > n_t:
            raise ValueError(
                f"{b['solved']} solved routes exceeds {n_t} evaluated targets"
            )
        n_s = b["solved"] or 1
        out = {
            "n_targets": n_t,
            "solved_count": b["solved"],
            "str_solve_rate": round(b["solved"] / n_t, 4) if n_t else None,
            "tier0_valid_solved": b["chem_valid"],
            "tier0_valid_solve_rate": round(b["chem_valid"] / n_t, 4) if n_t else None,
            "tier0_valid_solved_incl_forward_lookup": b["all_gate_valid"],
            "tier0_valid_solve_rate_incl_forward_lookup": (
                round(b["all_gate_valid"] / n_t, 4) if n_t else None
            ),
            "str_minus_tier0_valid_solve_rate": (
                round((b["solved"] - b["chem_valid"]) / n_t, 4) if n_t else None
            ),
            "solved_steps": b["steps"],
            "skipped_forward_lookup": b["skipped_forward_lookup"],
        }
        for g in GATES:
            out[f"{g}_fail_rate"] = round(b[g] / n_s, 4) if b["solved"] else None
            out[f"{g}_failed_routes"] = b[g]
        return out

    return {"overall": _rates(overall),
            "by_dataset": {d: _rates(b) for d, b in sorted(buckets.items())}}
