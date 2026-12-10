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
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional

from rdkit import Chem

from .canonical import normalize_smiles
from .retro_star import _has_extended_chemoselectivity_conflict, _heavy_element_counts
from .schema import Route, RouteStep

GATES = ("balance", "chemoselectivity", "forward_lookup")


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
