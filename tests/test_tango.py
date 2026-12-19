"""Starting-material-constrained Retro* helpers (#43)."""

import pytest

pytest.importorskip("rdkit")

from buyormake.canonical import normalize_smiles
from buyormake.schema import Route, RouteStep
from buyormake.tango import (
    constrained_solve_report,
    free_lunch_baseline,
    heaviest_leaf,
    preferred_leaf_used,
)


def _route(target, leaves):
    return Route(target_inchikey=target, n_steps=1,
                 steps=[RouteStep(product="CC(=O)Oc1ccccc1C(=O)O", reactants=list(leaves),
                                  template_or_reference="esterification", source="test")],
                 leaves=list(leaves), leaves_purchasable=[True] * len(leaves), method="test",
                 est_cost_method="none", est_cost_complete=False)


def _ik(smiles):
    return normalize_smiles(smiles).inchikey


def test_heaviest_leaf_picks_largest():
    r = _route("T", ["CC(=O)O", "O=C(O)c1ccccc1O"])
    assert heaviest_leaf(r) == _ik("O=C(O)c1ccccc1O")


def test_preferred_leaf_used():
    r = _route("T", ["CC(=O)O", "O=C(O)c1ccccc1O"])
    assert preferred_leaf_used(r, {_ik("CC(=O)O")}) is True
    assert preferred_leaf_used(r, {_ik("CCCCCCCCN")}) is False


def test_free_lunch_baseline():
    r1 = _route("T1", ["CC(=O)O", "O=C(O)c1ccccc1O"])
    r2 = _route("T2", ["CCO", "O=C(O)c1ccccc1O"])
    designated = {"T1": _ik("CC(=O)O"), "T2": _ik("CCCCCCCCN")}
    out = free_lunch_baseline([("T1", r1), ("T2", r2)], designated)
    assert out["n"] == 2 and out["already_contains_designated"] == 1
    assert out["free_lunch_rate"] == 0.5


def test_constrained_solve_report():
    r1 = _route("T1", ["CC(=O)O", "O=C(O)c1ccccc1O"])
    designated = {"T1": _ik("CC(=O)O"), "T2": _ik("CC(=O)O")}
    out = constrained_solve_report([("T1", r1, "m"), ("T2", None, "m")], designated)
    assert out["n_targets"] == 2 and out["solved"] == 1 and out["constrained_solved"] == 1
    assert out["solve_rate"] == 0.5 and out["constrained_solve_rate"] == 0.5


def test_planner_preferred_penalty_raises_v0_for_far_nodes():
    from buyormake.retro_star import RetroStarPlanner

    base = RetroStarPlanner()
    biased = RetroStarPlanner(preferred_smiles=["CC(=O)O"], preferred_weight=2.0)
    nm = normalize_smiles("c1ccc2ccccc2c1")  # naphthalene, far from acetic acid
    cache_a, cache_b = {}, {}
    v_base = base._compute_v0_heuristic(nm, cache_a)
    v_biased = biased._compute_v0_heuristic(nm, cache_b)
    assert v_biased > v_base
    # A node identical to the preferred set gets no penalty added.
    nm_pref = normalize_smiles("CC(=O)O")
    assert biased._compute_v0_heuristic(nm_pref, {}) == pytest.approx(
        base._compute_v0_heuristic(nm_pref, {}), abs=1e-6)


def test_preferred_inchikeys_biases_v0_without_preferred_smiles():
    """Issue #50: RetroStarPlanner(preferred_inchikeys=...) must bias V0 rather than silently no-op."""
    from buyormake.canonical import normalize_smiles
    from buyormake.retro_star import RetroStarPlanner

    acetic = normalize_smiles("CC(=O)O")
    naph = normalize_smiles("c1ccc2ccccc2c1")
    base_planner = RetroStarPlanner()
    ik_planner = RetroStarPlanner(preferred_inchikeys={acetic.inchikey}, preferred_weight=2.0)

    v0_naph_base = base_planner._compute_v0_heuristic(naph, {})
    v0_naph_biased = ik_planner._compute_v0_heuristic(naph, {})
    assert abs((v0_naph_biased - v0_naph_base) - 2.0) < 1e-6

    v0_acetic_base = base_planner._compute_v0_heuristic(acetic, {})
    v0_acetic_biased = ik_planner._compute_v0_heuristic(acetic, {})
    assert abs(v0_acetic_biased - v0_acetic_base) < 1e-6
