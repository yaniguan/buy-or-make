"""Tier-0 validity gates for solved routes (#42)."""

import pytest

pytest.importorskip("rdkit")

from buyormake.schema import Route, RouteStep
from buyormake.validity import (
    balance_gate,
    chemoselectivity_gate,
    forward_lookup_gate,
    tier0_gates,
    tier0_report,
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
    # No reaction index was committed, so every forward-lookup gate is skipped, not failed.
    assert d["overall"]["skipped_forward_lookup"] == d["overall"]["n"]
    assert d["overall"]["forward_lookup_fail_rate"] == 0.0
