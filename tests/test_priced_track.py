"""Priced stock track (#44)."""

import pytest

pytest.importorskip("rdkit")

from buyormake.canonical import normalize_smiles
from buyormake.priced_track import compare_stock_configs, priced_route_report
from buyormake.schema import Offer, Quantity, Route, RouteStep


def _ik(s):
    return normalize_smiles(s).inchikey


def _route(target_smiles, leaves):
    return Route(target_inchikey=_ik(target_smiles), n_steps=1,
                 steps=[RouteStep(product=target_smiles, reactants=list(leaves),
                                  template_or_reference="esterification", source="test")],
                 leaves=list(leaves), leaves_purchasable=[True] * len(leaves), method="test",
                 est_cost_method="none", est_cost_complete=False)


def _offer(smiles, price, currency="USD"):
    return Offer(inchikey=_ik(smiles), vendor="v", price=price, currency=currency,
                 pack_size=Quantity(value=1.0, unit="g"),
                 price_basis="listed_catalog" if price is not None else "unknown",
                 in_stock=True, source_id="s", source_url="https://example.test", license="CC-BY-4.0")


def _unpriced(smiles):
    return Offer(inchikey=_ik(smiles), vendor="v", price=None, currency=None,
                 pack_size=Quantity(value=1.0, unit="g"), price_basis="unknown",
                 in_stock=True, source_id="s", source_url="https://example.test", license="CC-BY-4.0")


ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
LEAVES = ["CC(=O)O", "O=C(O)c1ccccc1O"]


def test_priced_route_all_priced():
    priced_stock = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)], _ik(LEAVES[1]): [_offer(LEAVES[1], 0.3)]}
    rep = priced_route_report([_route(ASPIRIN, LEAVES)], priced_stock)
    assert rep["n_solved_routes"] == 1
    assert rep["priced_solved"] == 1
    assert rep["priced_solve_rate"] == 1.0
    assert rep["distinct_stocked_unpriced_leaves"] == 0
    assert rep["price_inventions"] == 0


def test_priced_route_with_unpriced_leaf():
    stock = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)], _ik(LEAVES[1]): [_unpriced(LEAVES[1])]}
    rep = priced_route_report([_route(ASPIRIN, LEAVES)], stock)
    assert rep["priced_solved"] == 0
    assert rep["priced_solve_rate"] == 0.0
    assert rep["distinct_stocked_unpriced_leaves"] == 1


def test_compare_stock_configs_gap_to_str():
    open_stock = {_ik(LEAVES[0]): [_unpriced(LEAVES[0])], _ik(LEAVES[1]): [_unpriced(LEAVES[1])]}
    priced_stock = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)], _ik(LEAVES[1]): [_offer(LEAVES[1], 0.3)]}
    out = compare_stock_configs([_route(ASPIRIN, LEAVES)], open_stock, priced_stock,
                                str_solve_rate=1.0)
    assert out["open_stock"]["priced_solve_rate"] == 0.0
    assert out["priced_stock"]["priced_solve_rate"] == 1.0
    assert out["str_minus_priced_solve_rate"] == 0.0
