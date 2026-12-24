"""Tier-0 validity gates for solved routes (#42)."""

import pytest

pytest.importorskip("rdkit")

from buyormake.schema import Route, RouteStep
from buyormake.validity import (
    CHEMICAL_ERROR_GATES,
    balance_gate,
    chemoselectivity_gate,
    forward_lookup_gate,
    tier0_gates,
    tier0_report,
    tier0_solved_report,
    tier0_valid,
)


def _step(product, reactants, template="esterification"):
    return RouteStep(product=product, reactants=reactants,
                     template_or_reference=template, source="test")


def _route(target, steps, leaves):
    return Route(target_inchikey=target, n_steps=len(steps), steps=steps, leaves=leaves,
                 leaves_purchasable=[True] * len(leaves), method="test",
                 est_cost_method="none", est_cost_complete=False)


ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
GOOD_STEP = _step(ASPIRIN, ["CC(=O)O", "O=C(O)c1ccccc1O"])


def test_balance_gate_passes_for_conserved_step():
    ok, detail = balance_gate(GOOD_STEP)
    assert ok, detail


def test_balance_gate_fails_when_product_has_unsupplied_element():
    # Product contains nitrogen the reactants cannot supply.
    bad = _step("CC(=O)Nc1ccccc1", ["CC(=O)O", "c1ccccc1"])
    ok, detail = balance_gate(bad)
    assert not ok and "N" in detail


def test_balance_gate_fails_on_unparseable():
    ok, _ = balance_gate(_step("not-a-smiles(((", ["CC(=O)O"]))
    assert not ok


def test_chemoselectivity_gate_passes_benign_step():
    ok, _ = chemoselectivity_gate(GOOD_STEP)
    assert ok


class _FakeBackend:
    def __init__(self, steps):
        self.available = True
        self._steps = steps

    def one_step(self, inchikey, canonical_smiles, limit=10):
        return self._steps


def test_forward_lookup_found_and_missing():
    match = _FakeBackend([_step(ASPIRIN, ["O=C(O)c1ccccc1O", "CC(=O)O"])])
    res = forward_lookup_gate(GOOD_STEP, match)
    assert res is not None and res[0] is True

    other = _FakeBackend([_step(ASPIRIN, ["CCO", "CC(=O)O"])])
    res2 = forward_lookup_gate(GOOD_STEP, other)
    assert res2 is not None and res2[0] is False


def test_forward_lookup_skipped_without_backend():
    assert forward_lookup_gate(GOOD_STEP, None) is None


def test_tier0_gates_and_report():
    good = _route("AAAAAAAAAAAAAA-UHFFFAOYSA-N", [GOOD_STEP], GOOD_STEP.reactants)
    bad_step = _step("CC(=O)Nc1ccccc1", ["CC(=O)O", "c1ccccc1"])
    bad = _route("BBBBBBBBBBBBBB-UHFFFAOYSA-N", [bad_step], bad_step.reactants)

    assert tier0_valid(good) is True
    gr = tier0_gates(bad)
    assert gr.gates["balance"] is False
    assert gr.gates["forward_lookup"] is None  # skipped: no backend
    assert tier0_valid(bad) is False

    report = tier0_report([("paroutes_n1", good), ("synplanner", bad)])
    assert report["overall"]["n"] == 2
    assert report["overall"]["balance_fail_rate"] == 0.5
    assert report["overall"]["skipped_forward_lookup"] == 2
    assert report["by_dataset"]["synplanner"]["tier0_valid_rate"] == 0.0
    assert report["by_dataset"]["paroutes_n1"]["tier0_valid_rate"] == 1.0


def test_committed_reference_receipt():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "tier0_reference_routes.json"
    d = json.loads(path.read_text())
    assert set(d["overall"]) >= {"n", "tier0_valid_rate", "balance_fail_rate",
                                 "chemoselectivity_fail_rate", "forward_lookup_fail_rate"}
    assert d["overall"]["n"] > 0
    # Literature reference routes should be overwhelmingly Tier-0 valid.
    assert d["overall"]["tier0_valid_rate"] > 0.9
    # Reference mode deliberately runs without an index, so every forward-lookup gate is
    # skipped rather than failed. The gate's actual verdicts live in the planner receipt
    # (see test_committed_planner_receipt_scores_forward_lookup).
    assert d["overall"]["skipped_forward_lookup"] == d["overall"]["n"]
    assert d["overall"]["forward_lookup_fail_rate"] == 0.0


# ---------------------------------------------------------------------------
# Issue #49: Tier-0 on planner-solved routes, on the STR denominator.
# ---------------------------------------------------------------------------


def test_tier0_solved_report_uses_the_str_denominator():
    """Rates divide by evaluated targets, not by solved routes, so STR and Tier-0 are comparable."""
    good = _route("AAAAAAAAAAAAAA-UHFFFAOYSA-N", [GOOD_STEP], GOOD_STEP.reactants)
    bad_step = _step("CC(=O)Nc1ccccc1", ["CC(=O)O", "c1ccccc1"])
    bad = _route("BBBBBBBBBBBBBB-UHFFFAOYSA-N", [bad_step], bad_step.reactants)

    # 2 solved routes out of 10 evaluated targets: STR 20%, one of the two is invalid.
    rep = tier0_solved_report([("paroutes_n1", good), ("paroutes_n1", bad)], {"paroutes_n1": 10})
    ov = rep["overall"]
    assert ov["n_targets"] == 10
    assert ov["solved_count"] == 2
    assert ov["str_solve_rate"] == 0.2
    assert ov["tier0_valid_solved"] == 1
    assert ov["tier0_valid_solve_rate"] == 0.1
    assert ov["str_minus_tier0_valid_solve_rate"] == 0.1
    # Per-gate failure rates are over solved routes (1 of 2 fails balance).
    assert ov["balance_fail_rate"] == 0.5
    assert ov["balance_failed_routes"] == 1
    assert ov["chemoselectivity_fail_rate"] == 0.0
    # No backend: forward_lookup is skipped for both, never counted as a failure.
    assert ov["skipped_forward_lookup"] == 2
    assert ov["forward_lookup_fail_rate"] == 0.0


def test_tier0_solved_report_splits_and_zero_solved():
    good = _route("AAAAAAAAAAAAAA-UHFFFAOYSA-N", [GOOD_STEP], GOOD_STEP.reactants)
    rep = tier0_solved_report(
        [("paroutes_n1", good)], {"paroutes_n1": 4, "synplanner_sascore": 6}
    )
    assert rep["overall"]["n_targets"] == 10
    assert rep["by_dataset"]["paroutes_n1"]["str_solve_rate"] == 0.25
    sp = rep["by_dataset"]["synplanner_sascore"]
    assert sp["solved_count"] == 0
    assert sp["str_solve_rate"] == 0.0
    assert sp["tier0_valid_solve_rate"] == 0.0
    # With no solved routes there is no population to take a gate rate over.
    assert sp["balance_fail_rate"] is None


def test_tier0_solved_report_forward_lookup_reported_but_not_folded_into_headline():
    """A forward-lookup miss must not reduce the headline Tier-0-valid rate."""
    good = _route("AAAAAAAAAAAAAA-UHFFFAOYSA-N", [GOOD_STEP], GOOD_STEP.reactants)
    miss = _FakeBackend([_step(ASPIRIN, ["CCO", "CC(=O)O"])])  # records a different reactant set

    rep = tier0_solved_report([("paroutes_n1", good)], {"paroutes_n1": 4}, miss)
    ov = rep["overall"]
    assert ov["skipped_forward_lookup"] == 0  # an index was available: a real verdict
    assert ov["forward_lookup_fail_rate"] == 1.0
    assert ov["forward_lookup_failed_routes"] == 1
    # Chemical-error gates pass, so the headline rate still counts this route as valid...
    assert ov["tier0_valid_solve_rate"] == 0.25
    # ...while the strict variant that folds forward_lookup in does not.
    assert ov["tier0_valid_solve_rate_incl_forward_lookup"] == 0.0
    assert "forward_lookup" not in CHEMICAL_ERROR_GATES


def test_tier0_solved_report_rejects_inconsistent_denominators():
    good = _route("AAAAAAAAAAAAAA-UHFFFAOYSA-N", [GOOD_STEP], GOOD_STEP.reactants)
    with pytest.raises(KeyError):
        tier0_solved_report([("unknown_split", good)], {"paroutes_n1": 4})
    with pytest.raises(ValueError):
        tier0_solved_report([("paroutes_n1", good)] * 3, {"paroutes_n1": 2})


def test_committed_planner_receipt_scores_forward_lookup():
    """The planner receipt must cover the headline targets with a live forward_lookup gate."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "tier0_planner_routes.json"
    assert path.exists(), (
        "Missing results/tier0_planner_routes.json; run "
        "scripts/tier0_reference_routes.py --route-dump ... --reaction-index ..."
    )
    d = json.loads(path.read_text())
    ov = d["overall"]

    assert d["method"] == "retro_star_max5_leakage_free"
    assert d["forward_lookup_gate"] == "active"
    assert d["reaction_index"] is not None
    assert len(d["route_dump_sha256"]) == 64

    # Same denominator as the README's STR headline.
    assert ov["n_targets"] == 240
    assert ov["solved_count"] > 0
    # An index was available, so the gate returned a verdict for every solved route.
    assert ov["skipped_forward_lookup"] == 0
    # The headline cannot exceed STR: a route must be solved before it can be Tier-0-valid.
    assert ov["tier0_valid_solve_rate"] <= ov["str_solve_rate"]
    assert ov["tier0_valid_solve_rate_incl_forward_lookup"] <= ov["tier0_valid_solve_rate"]
    assert sum(v["n_targets"] for v in d["by_dataset"].values()) == 240
