"""Priced stock track (#44)."""

import json

import pytest

pytest.importorskip("rdkit")

from buyormake import priced_track
from buyormake.canonical import normalize_smiles
from buyormake.priced_track import (
    SplitStocks,
    TargetRoute,
    compare_stock_configs,
    load_route_dump,
    open_data_only_report,
    priced_route_report,
    priced_track_report,
)
from buyormake.schema import Offer, Quantity, Route, RouteStep


def _ik(s):
    return normalize_smiles(s).inchikey


def _route(target_smiles, leaves, purchasable=None):
    return Route(target_inchikey=_ik(target_smiles), n_steps=1,
                 steps=[RouteStep(product=target_smiles, reactants=list(leaves),
                                  template_or_reference="esterification", source="test")],
                 leaves=list(leaves),
                 leaves_purchasable=purchasable if purchasable is not None else [True] * len(leaves),
                 method="test", est_cost_method="none", est_cost_complete=False)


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
PRICED = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)], _ik(LEAVES[1]): [_offer(LEAVES[1], 0.3)]}
OPEN = {_ik(LEAVES[0]): [_unpriced(LEAVES[0])], _ik(LEAVES[1]): [_unpriced(LEAVES[1])]}


def test_priced_route_all_priced():
    rep = priced_route_report([_route(ASPIRIN, LEAVES)], PRICED, n_targets=1)
    assert rep["n_targets"] == 1
    assert rep["priced_solved"] == 1
    assert rep["priced_solve_rate"] == 1.0
    assert rep["mean_priced_completeness"] == 1.0
    assert rep["median_leaf_cost_lower_bound"] is not None
    assert rep["distinct_stocked_unpriced_leaves"] == 0
    assert rep["price_inventions"] == 0


def test_priced_route_with_unpriced_leaf():
    stock = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)], _ik(LEAVES[1]): [_unpriced(LEAVES[1])]}
    rep = priced_route_report([_route(ASPIRIN, LEAVES)], stock, n_targets=1)
    assert rep["priced_solved"] == 0
    assert rep["priced_solve_rate"] == 0.0
    assert rep["mean_priced_completeness"] == 0.5
    assert rep["median_leaf_cost_lower_bound"] is None
    assert rep["distinct_stocked_unpriced_leaves"] == 1


def test_priced_solve_rate_uses_all_targets_denominator():
    # 1 priced-solved route out of 4 evaluated targets: rates share the target denominator.
    rep = priced_route_report([_route(ASPIRIN, LEAVES)], PRICED, n_targets=4)
    assert rep["solve_rate"] == 0.25
    assert rep["priced_solve_rate"] == 0.25
    assert rep["priced_solve_rate_among_solved"] == 1.0
    assert rep["priced_solve_rate"] <= rep["solve_rate"]
    assert rep["mean_priced_completeness"] == 0.25
    with pytest.raises(ValueError):
        priced_route_report([_route(ASPIRIN, LEAVES)], PRICED, n_targets=0)


def test_compare_stock_configs_gap_to_str_and_splits():
    targets = [
        TargetRoute("paroutes_n1", ASPIRIN, _route(ASPIRIN, LEAVES)),
        TargetRoute("paroutes_n1", ASPIRIN, None),
        TargetRoute("synplanner_sascore", ASPIRIN, _route(ASPIRIN, LEAVES)),
        TargetRoute("synplanner_sascore", ASPIRIN, _route(ASPIRIN, LEAVES, [True, False])),
    ]
    priced = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)], _ik(LEAVES[1]): [_offer(LEAVES[1], 0.3)]}
    out = compare_stock_configs(targets, OPEN, priced)
    assert out["str_solve_rate"] == 0.5
    assert out["open_stock"]["priced_solve_rate"] == 0.0
    assert out["open_stock"]["distinct_stocked_unpriced_leaves"] == 2
    assert out["priced_stock"]["priced_solve_rate"] == 0.5
    assert out["str_minus_priced_solve_rate"] == 0.0
    assert out["distinct_open_stocked_unpriced_leaves"] == 0
    by = out["priced_stock"]["by_split"]
    assert by["paroutes_n1"]["n_targets"] == 2 and by["paroutes_n1"]["priced_solve_rate"] == 0.5
    assert by["synplanner_sascore"]["solve_rate"] == 0.5
    assert out["str_minus_priced_solve_rate_by_split"] == {"paroutes_n1": 0.0, "synplanner_sascore": 0.0}

    # Drop the salicylic acid price: STR stays, priced rate falls, gap and actionable count appear.
    partial = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)]}
    out2 = compare_stock_configs(targets, OPEN, partial)
    assert out2["priced_stock"]["priced_solve_rate"] == 0.0
    assert out2["str_minus_priced_solve_rate"] == 0.5
    assert out2["distinct_open_stocked_unpriced_leaves"] == 1
    assert out2["priced_stock"]["price_inventions"] == 0


def test_split_stocks_resolve_per_split():
    targets = [TargetRoute("a", ASPIRIN, _route(ASPIRIN, LEAVES)),
               TargetRoute("b", ASPIRIN, _route(ASPIRIN, LEAVES))]
    rep = priced_track_report(targets, SplitStocks({"a": PRICED, "b": OPEN}))
    assert rep["by_split"]["a"]["priced_solve_rate"] == 1.0
    assert rep["by_split"]["b"]["priced_solve_rate"] == 0.0
    # Callable stocks are accepted too.
    rep_fn = priced_track_report(targets, lambda ik: PRICED.get(ik, []))
    assert rep_fn["priced_solve_rate"] == 1.0


def test_price_inventions_counted_not_hardcoded(monkeypatch):
    # An estimator that reports cost-complete despite an unpriced leaf is a price invention:
    # it must be counted and the route must not be priced-solved.
    stock = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)], _ik(LEAVES[1]): [_unpriced(LEAVES[1])]}
    monkeypatch.setattr(priced_track, "estimate_route_cost",
                        lambda *a, **k: (Quantity(value=1.0, unit="USD/g"), True))
    rep = priced_route_report([_route(ASPIRIN, LEAVES)], stock, n_targets=1)
    assert rep["price_inventions"] == 1
    assert rep["priced_solved"] == 0


def test_zero_step_route_and_dump_roundtrip(tmp_path):
    zero = Route(target_inchikey=_ik(ASPIRIN), n_steps=0, steps=[], leaves=[ASPIRIN],
                 leaves_purchasable=[True], method="stock_only", est_cost_method="none",
                 est_cost_complete=False)
    rows = [
        {"method": "m", "dataset": "paroutes_n1", "target_smiles": ASPIRIN, "solved": True,
         "route": zero.model_dump(mode="json")},
        {"method": "m", "dataset": "paroutes_n5", "target_smiles": ASPIRIN, "solved": False,
         "route": None},
        {"method": "other", "dataset": "paroutes_n5", "target_smiles": ASPIRIN, "solved": False,
         "route": None},
    ]
    dump = tmp_path / "routes.jsonl"
    dump.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    targets = load_route_dump(dump, method="m")
    assert [t.split for t in targets] == ["paroutes_n1", "paroutes_n5"]
    rep = priced_track_report(targets, {_ik(ASPIRIN): [_offer(ASPIRIN, 0.42)]})
    assert rep["solve_rate"] == 0.5
    assert rep["priced_solve_rate"] == 0.5
    assert rep["price_inventions"] == 0


def test_benchmark_route_dump_rescored_by_both_tracks(tmp_path):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_retrosynthesis.py"
    spec = importlib.util.spec_from_file_location("benchmark_retrosynthesis", script)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    ik = _ik(ASPIRIN)
    base = {"dataset": "paroutes_n1", "smiles": ASPIRIN, "inchikey": ik}
    records = {
        "retro_star_max5_leakage_free": [
            {**base, "solved": True, "route": _route(ASPIRIN, LEAVES)},
            {**base, "solved": True, "route": bench._zero_step_route(ASPIRIN, ik)},
            {**base, "dataset": "synplanner_sascore", "solved": False, "route": None},
        ],
    }
    dump = tmp_path / "routes.jsonl"
    assert bench.write_route_dump(dump, records) == 3
    targets = load_route_dump(dump, method="retro_star_max5_leakage_free")
    assert len(targets) == 3
    out = compare_stock_configs(targets, OPEN, PRICED)
    assert out["str_solve_rate"] == round(2 / 3, 4)
    # Aspirin itself is not in PRICED, so only the 1-step route is priced-solved.
    assert out["priced_stock"]["priced_solve_rate"] == round(1 / 3, 4)
    assert out["priced_stock"]["by_split"]["synplanner_sascore"]["priced_solve_rate"] == 0.0
    assert out == compare_stock_configs(
        bench._target_routes(records["retro_star_max5_leakage_free"]), OPEN, PRICED
    )


# ---------------------------------------------------------------------------
# Issue #47: no open source publishes prices, so a priced solve rate is not
# computable from open data. Publish the leaf-level procurement number instead.
# ---------------------------------------------------------------------------


def test_open_data_only_report_omits_an_uncomputable_priced_rate():
    targets = [
        TargetRoute(split="paroutes_n1", target_smiles=ASPIRIN, route=_route(ASPIRIN, LEAVES)),
        TargetRoute(split="paroutes_n1", target_smiles=ASPIRIN, route=None),
    ]
    rep = open_data_only_report(targets, OPEN)

    assert rep["priced_catalog_available"] is False
    assert rep["priced_solve_rate_computable"] is False
    # A rate that cannot be measured must not be published as a number.
    assert "priced_solve_rate" not in rep
    assert rep["n_targets"] == 2
    assert rep["solved_count"] == 1
    assert rep["str_solve_rate"] == 0.5
    # Both leaves of the one solved route are stocked, neither carries a listed price.
    assert rep["distinct_solved_leaves"] == 2
    assert rep["distinct_open_stocked_leaves"] == 2
    assert rep["distinct_open_stocked_unpriced_leaves"] == 2
    assert rep["distinct_priced_leaves"] == 0
    assert rep["priced_coverage_of_distinct_leaves"] == 0.0
    assert rep["price_inventions"] == 0
    assert rep["by_split"]["paroutes_n1"]["n_targets"] == 2


def test_open_data_only_report_measures_coverage_rather_than_assuming_zero():
    """If the stock did carry listed prices, coverage is measured, not hardcoded to zero."""
    half_priced = {_ik(LEAVES[0]): [_offer(LEAVES[0], 0.1)], _ik(LEAVES[1]): [_unpriced(LEAVES[1])]}
    targets = [TargetRoute(split="s", target_smiles=ASPIRIN, route=_route(ASPIRIN, LEAVES))]
    rep = open_data_only_report(targets, half_priced)
    assert rep["distinct_priced_leaves"] == 1
    assert rep["priced_coverage_of_distinct_leaves"] == 0.5
    assert rep["distinct_open_stocked_unpriced_leaves"] == 1


def test_open_data_only_report_unsolved_targets_contribute_no_leaves():
    targets = [TargetRoute(split="s", target_smiles=ASPIRIN,
                           route=_route(ASPIRIN, LEAVES, purchasable=[True, False]))]
    rep = open_data_only_report(targets, OPEN)
    assert rep["solved_count"] == 0
    assert rep["distinct_solved_leaves"] == 0
    assert rep["distinct_open_stocked_unpriced_leaves"] == 0


def test_committed_priced_track_receipt():
    """`results/priced_stock_track.json` must cover all 240 targets and invent no price."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "priced_stock_track.json"
    assert path.exists(), (
        "Missing results/priced_stock_track.json; run scripts/priced_track_report.py"
    )
    d = json.loads(path.read_text())
    assert d["method"] == "retro_star_max5_leakage_free"
    assert d["n_targets"] == 240
    assert d["price_inventions"] == 0
    assert len(d["route_dump_sha256"]) == 64
    if d["priced_solve_rate_computable"]:
        assert d["priced_stock"]["priced_solve_rate"] <= d["str_solve_rate"]
    else:
        # Kill criterion: no licensed priced catalog, so the leaf-level procurement number is
        # the deliverable and no priced rate may be published.
        assert d["priced_catalog_available"] is False
        assert "priced_solve_rate" not in d
        assert d["priced_coverage_of_distinct_leaves"] < 0.10
        assert d["distinct_open_stocked_unpriced_leaves"] > 0
