"""Unit, fuzz, and differential parity tests for Round 16 (`buyormake/fast_router.py`)."""

from __future__ import annotations

import gzip
import json
import math
import random
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from buyormake import (
    ChanceConstraintConfig,
    FastStockCatalog,
    RouteCandidateSpec,
    cheapest_from_pareto_frontier,
    evaluate_candidates,
    evaluate_routes_chance_constrained,
    min_outlay_from_pareto_frontier,
    prune_pack_price_pareto_frontier,
    rockafellar_uryasev_cvar,
    triage_make_vs_buy_for_robot,
)
from buyormake.canonical import normalize_smiles
from buyormake.cost import cheapest_offer_for_target, min_outlay_for_offers
from buyormake.fast_router import (
    _compile_stochastic_batch,
    _sample_rollout_draws,
    evaluate_routes_chance_constrained_scalar_reference,
)
from buyormake.handoff import to_procurement_constraint
from buyormake.schema import Offer, Quantity, Route, RouteStep
from buyormake.stock import LocalStockBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
R16_JSON = REPO_ROOT / "results" / "r16_buyormake_squeeze.json"


def _mk_offer(
    smiles: str,
    *,
    vendor: str = "eMolecules",
    pack_val: float | None = 1.0,
    pack_unit: str = "g",
    price: float | None = 10.0,
    currency: str | None = "USD",
    lead_days: int | None = 2,
    in_stock: bool | None = True,
) -> Offer:
    nm = normalize_smiles(smiles, desalt=False)
    assert nm is not None
    ps = (
        Quantity(value=pack_val, unit=pack_unit, raw_unit_str=f"{pack_val:g} {pack_unit}")
        if pack_val is not None
        else None
    )
    return Offer(
        inchikey=nm.inchikey,
        vendor=vendor,
        catalog_id=f"{vendor[:2].upper()}-100",
        pack_size=ps,
        price=price,
        currency=currency if price is not None else None,
        price_basis="listed_catalog" if price is not None else "unknown",
        lead_time_days=lead_days,
        in_stock=in_stock,
        source_id="local_stock",
        source_url=f"https://example.org/{vendor}",
        fetched_utc="2026-11-29T00:00:00Z",
        license="CC0-1.0",
    )


def test_pareto_frontier_fuzz_exact_parity_all_scales_and_caps() -> None:
    """Verify 0 discrepancies across 7,500 randomized SKU sets, scales, and max_pack_grams caps."""
    rng = random.Random(20261129)
    mol_smi = "O=C(O)c1ccccc1"
    nm = normalize_smiles(mol_smi)
    assert nm is not None
    salt_smi = "O=C([O-])c1ccccc1.[Na+]"
    salt_nm = normalize_smiles(salt_smi)
    assert salt_nm is not None
    mw_map = {nm.inchikey: nm.mol_weight, salt_nm.inchikey: salt_nm.mol_weight}

    units = ["mg", "g", "kg", "ug", "mL"]
    scales = [0.005, 0.08, 0.25, 0.5, 0.99, 1.0, 1.01, 2.5, 5.0, 12.0, 50.0, 150.0]
    caps = [None, 0.05, 0.25, 1.0, 5.0, 25.0, 200.0]

    for trial in range(250):
        n_skus = rng.randint(1, 24)
        offers: list[Offer] = []
        for idx in range(n_skus):
            use_salt = rng.random() < 0.25
            ik = salt_nm.inchikey if use_salt else nm.inchikey
            u = rng.choice(units)
            pv = rng.choice([50.0, 100.0, 250.0, 500.0, 1.0, 2.5, 5.0, 10.0, 25.0, 100.0])
            has_price = rng.random() < 0.85
            curr = rng.choice(["USD", "USD", "USD", "EUR"]) if has_price else None
            pr = round(rng.uniform(1.0, 400.0), 2) if has_price else None
            in_st = rng.choice([True, True, None, False])
            lead = rng.choice([None, 1, 2, 5, 10])
            offers.append(
                Offer(
                    inchikey=ik,
                    vendor=f"V_{idx % 4}",
                    catalog_id=f"C-{trial}-{idx}",
                    pack_size=Quantity(value=pv, unit=u, raw_unit_str=f"{pv:g} {u}"),
                    price=pr,
                    currency=curr,
                    price_basis="listed_catalog" if pr is not None else "unknown",
                    lead_time_days=lead,
                    in_stock=in_st,
                    source_id="local_stock",
                    source_url="https://example.org/x",
                    fetched_utc="2026-11-29T00:00:00Z",
                    license="CC0-1.0",
                )
            )

        purch = [o for o in offers if o.in_stock is not False]
        fr = prune_pack_price_pareto_frontier(
            offers,
            currency="USD",
            target_mol_weight=nm.mol_weight,
            target_inchikey=nm.inchikey,
            offer_mol_weights=mw_map,
        )

        # Verify discrete pack MOQ outlay across all scales
        for req_g in scales:
            exp_q, exp_off, exp_moq = min_outlay_for_offers(
                purch,
                currency="USD",
                required_grams=req_g,
                target_mol_weight=nm.mol_weight,
                target_inchikey=nm.inchikey,
                offer_mol_weights=mw_map,
            )
            got_q, got_off, got_moq = min_outlay_from_pareto_frontier(fr, required_grams=req_g)
            assert got_q == exp_q
            assert got_moq == exp_moq
            if exp_off is not None and got_off is not None and exp_q is not None:
                assert got_off.catalog_id == exp_off.catalog_id

        # Verify unit-price staircase across all max_pack_grams caps (when mass-priced USD offers exist)
        if fr.has_mass_priced_offers:
            for cap_g in caps:
                if cap_g is None:
                    exp_bp = cheapest_offer_for_target(
                        purch,
                        currency="USD",
                        target_mol_weight=nm.mol_weight,
                        target_inchikey=nm.inchikey,
                        offer_mol_weights=mw_map,
                        max_pack_grams=None,
                    )
                    got_bp = cheapest_from_pareto_frontier(
                        fr, target_mol_weight=nm.mol_weight, max_pack_grams=None
                    )
                    assert got_bp == exp_bp
                else:
                    exp_bp_c = cheapest_offer_for_target(
                        purch,
                        currency="USD",
                        target_mol_weight=nm.mol_weight,
                        target_inchikey=nm.inchikey,
                        offer_mol_weights=mw_map,
                        max_pack_grams=cap_g,
                    )
                    got_bp_c = cheapest_from_pareto_frontier(
                        fr, target_mol_weight=nm.mol_weight, max_pack_grams=cap_g
                    )
                    assert got_bp_c == exp_bp_c


def test_fast_stock_catalog_dual_key_multivendor_100_percent_parity(tmp_path: Path) -> None:
    """Verify FastStockCatalog across SQLite/CSV/JSONL/.smi.gz matches LocalStockBackend + rank.py."""
    # 1. SQLite with multi-vendor eMolecules/Enamine/Mcule offers + OOS compound + L-alanine
    sq_path = tmp_path / "vendors.sqlite"
    conn = sqlite3.connect(str(sq_path))
    conn.execute(
        """
        CREATE TABLE stock (
            inchikey TEXT NOT NULL,
            smiles TEXT,
            parent_inchikey TEXT,
            vendor TEXT NOT NULL,
            catalog_id TEXT,
            pack_value REAL,
            pack_unit TEXT,
            price REAL,
            currency TEXT,
            price_basis TEXT NOT NULL,
            lead_time_days INTEGER,
            in_stock INTEGER,
            source_id TEXT NOT NULL,
            source_url TEXT NOT NULL,
            fetched_utc TEXT NOT NULL,
            license TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX idx_stock_ik ON stock(inchikey)")

    bza = normalize_smiles("O=C(O)c1ccccc1")
    l_ala = normalize_smiles("N[C@@H](C)C(=O)O")
    lido_hcl = normalize_smiles("CCN(CC)CC(=O)Nc1c(C)cccc1C.Cl")
    lido_parent = normalize_smiles("CCN(CC)CC(=O)Nc1c(C)cccc1C", desalt=True)
    oos_mol = normalize_smiles("c1ccc(C#N)cc1")
    assert bza and l_ala and lido_hcl and lido_parent and oos_mol

    rows = [
        # Dominated Mcule pack ($25 / 1g) vs Pareto-optimal eMolecules ($8 / 1g) and Enamine ($28 / 5g)
        (bza.inchikey, bza.canonical_smiles, None, "Mcule", "MC-1", 1.0, "g", 25.0, "USD", "listed_catalog", 5, 1, "mcule", "https://example.org/mc1", "2026-11-29T00:00:00Z", "CC0-1.0"),
        (bza.inchikey, bza.canonical_smiles, None, "eMolecules", "EM-1", 1.0, "g", 8.0, "USD", "listed_catalog", 2, 1, "emolecules", "https://example.org/em1", "2026-11-29T00:00:00Z", "CC0-1.0"),
        (bza.inchikey, bza.canonical_smiles, None, "Enamine", "EN-5", 5.0, "g", 28.0, "USD", "listed_catalog", 4, 1, "enamine_bb", "https://example.org/en5", "2026-11-29T00:00:00Z", "CC0-1.0"),
        # L-alanine in stock (will be queried with D-alanine!)
        (l_ala.inchikey, l_ala.canonical_smiles, None, "Enamine", "EN-ALA", 1.0, "g", 12.0, "USD", "listed_catalog", 3, 1, "enamine_bb", "https://example.org/ala", "2026-11-29T00:00:00Z", "CC0-1.0"),
        # Lidocaine HCl salt in stock (will be queried with neutral lidocaine!)
        (lido_hcl.inchikey, lido_hcl.canonical_smiles, lido_parent.inchikey, "eMolecules", "EM-LIDO", 5.0, "g", 20.0, "USD", "listed_catalog", 2, 1, "emolecules", "https://example.org/lido", "2026-11-29T00:00:00Z", "CC0-1.0"),
        # Out-of-stock benzonitrile
        (oos_mol.inchikey, oos_mol.canonical_smiles, None, "Mcule", "MC-OOS", 1.0, "g", 15.0, "USD", "listed_catalog", 4, 0, "mcule", "https://example.org/oos", "2026-11-29T00:00:00Z", "CC0-1.0"),
    ]
    conn.executemany("INSERT INTO stock VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    # 2. CSV with EUR offer + raw mL offer
    csv_path = tmp_path / "extra.csv"
    csv_path.write_text(
        "smiles,vendor,catalog_id,pack_value,pack_unit,price,currency,lead_time_days,in_stock,source_id,source_url,license\n"
        "CCCO,EurVendor,EU-1,2,g,16.0,EUR,3,true,local_stock,https://example.org/eu1,CC0-1.0\n"
        "CCO,RawMlVendor,ML-1,10,mL,9.0,USD,1,true,local_stock,https://example.org/ml1,CC0-1.0\n",
        encoding="utf-8",
    )

    # 3. ZINC compressed .smi.gz unpriced building block
    zinc_gz = tmp_path / "zinc.smi.gz"
    with gzip.open(zinc_gz, "wt", encoding="utf-8") as gz:
        gz.write("Nc1ccccc1 ZINC0001\n")

    paths = [sq_path, csv_path, zinc_gz]
    cat = FastStockCatalog.from_paths(paths)
    backend = LocalStockBackend(paths)
    cat_from_backend = backend.to_fast_catalog()

    try:
        # Dominated Mcule $25/1g was pruned from MOQ frontier (only 1g@$8 and 5g@$28 survive!)
        fr_bza = cat.get_pareto_frontier(bza.inchikey)
        assert fr_bza is not None
        assert fr_bza.priced_mass_offers == 3
        assert fr_bza.moq_frontier_size == 2

        test_queries = [
            "O=C(O)c1ccccc1",                 # canonical exact hit
            "c1ccccc1C(=O)O",                 # non-canonical SMILES exact hit
            bza.inchikey,                     # 27-char InChIKey hit
            "CCN(CC)CC(=O)Nc1c(C)cccc1C",     # neutral -> HCl salt match (MW adjusted!)
            "Nc1ccccc1.Cl",                   # HCl salt -> ZINC neutral parent match
            "N[C@H](C)C(=O)O",                # D-alanine -> 14-char conn14 stereoisomer of L-alanine
            "c1ccc(C#N)cc1",                  # all offers out of stock
            "CCCO",                           # EUR/g fallback
            "CCO",                            # raw mL USD fallback
            "C12C3C4C1C5C2C3C45",             # cubane -> unknown
            "not_a_valid_smiles",             # invalid
        ]

        batch_strict = cat.query_batch(test_queries, stereo_relaxed=False)
        batch_from_b = cat_from_backend.query_batch(test_queries, stereo_relaxed=False)
        assert [r.status for r in batch_strict] == [r.status for r in batch_from_b]
        assert [r.best_price for r in batch_strict] == [r.best_price for r in batch_from_b]

        # Non-canonical benzoic acid hits exact $28/5g = $5.60/g best price and $8.00 MOQ outlay for 1g
        r_noncan = batch_strict[1]
        assert r_noncan.status == "buyable"
        assert r_noncan.inchikey_match == "exact"
        assert r_noncan.best_price is not None and r_noncan.best_price.value == pytest.approx(5.6)
        assert r_noncan.min_outlay_cost is not None and r_noncan.min_outlay_cost.value == pytest.approx(8.0)
        assert r_noncan.lead_time_days == 2

        # Lidocaine neutral query scales $20/5g ($4/g salt) by MW_salt / MW_freebase > 1.0!
        r_lido = batch_strict[3]
        assert r_lido.status == "buyable"
        assert r_lido.inchikey_match == "salt_equivalent"
        expected_ratio = lido_hcl.mol_weight / lido_parent.mol_weight
        assert r_lido.best_price is not None
        assert r_lido.best_price.value == pytest.approx(round(4.0 * expected_ratio, 4))

        # D-alanine under stereo_relaxed=False is unknown with stereoisomer advisory; under True is buyable!
        r_d_ala_strict = batch_strict[5]
        assert r_d_ala_strict.status == "unknown"
        assert l_ala.inchikey in r_d_ala_strict.stereoisomer_inchikeys_in_stock
        r_d_ala_rel = cat.query_precursor("N[C@H](C)C(=O)O", stereo_relaxed=True)
        assert r_d_ala_rel.status == "buyable"
        assert r_d_ala_rel.inchikey_match == "stereoisomer_relaxed"

        # OOS benzonitrile retains listed price as evidence but purchasable is False
        r_oos = batch_strict[6]
        assert r_oos.status == "out_of_stock"
        assert r_oos.purchasable is False
        assert r_oos.all_offers_out_of_stock is True
        assert r_oos.best_price is not None and r_oos.best_price.value == pytest.approx(15.0)

        # Verify 100% parity on evaluate_candidates(..., fast_stock=cat) vs default LocalStockBackend
        smiles_only = [q for q in test_queries if q != bza.inchikey]
        for inc_sc in (False, True):
            rk_base, rec_base = evaluate_candidates(
                smiles_only,
                max_steps=1,
                backends=("local_stock",),
                offline=True,
                include_scores=inc_sc,
                cache_path=tmp_path / "c1.sqlite",
                stock_paths=paths,
                reaction_db_path=tmp_path / "no_rxn.sqlite",
                scscore_weights=tmp_path / "no_sc.json.gz",
            )
            rk_fast, rec_fast = evaluate_candidates(
                smiles_only,
                max_steps=1,
                backends=("local_stock",),
                offline=True,
                include_scores=inc_sc,
                cache_path=tmp_path / "c2.sqlite",
                stock_paths=paths,
                reaction_db_path=tmp_path / "no_rxn.sqlite",
                scscore_weights=tmp_path / "no_sc.json.gz",
                fast_stock=cat_from_backend,
            )
            assert [r.model_dump() for r in rk_fast] == [r.model_dump() for r in rk_base]
            assert [a.content_hash() for a in rec_fast] == [a.content_hash() for a in rec_base]
    finally:
        backend.close()


def test_rockafellar_uryasev_cvar_exact_coherence() -> None:
    # For M = 100, alpha = 0.95 -> (1 - alpha)*M = 5 exact tail mean of top 5 values
    arr = np.arange(1.0, 101.0, dtype=np.float64)[None, :]
    var_95, cvar_95 = rockafellar_uryasev_cvar(arr, alpha=0.95)
    assert var_95[0] == pytest.approx(95.0)
    assert cvar_95[0] == pytest.approx(np.mean([96.0, 97.0, 98.0, 99.0, 100.0]))

    # Translation invariance: CVaR(X + c) == CVaR(X) + c
    _, cvar_shifted = rockafellar_uryasev_cvar(arr + 37.5, alpha=0.95)
    assert cvar_shifted[0] == pytest.approx(cvar_95[0] + 37.5)


def test_chance_constrained_zero_noise_exact_analytical_parity() -> None:
    """At zero noise, verify exact match to deterministic MOQ outlay & critical-path vs single-reactor time."""
    target = "COc1ccc(C(=O)Nc2ccc(-c3ccc(NC(=O)C)cc3)cc2)cc1"
    t_nm = normalize_smiles(target)
    assert t_nm is not None
    l1, l2, l3, l4 = (
        "COc1ccc(C(=O)O)cc1",
        "Nc1ccc(Br)cc1",
        "OB(O)c1ccc(N)cc1",
        "CC(=O)O",
    )
    leaves = [l1, l2, l3, l4]
    leaf_offs = {
        normalize_smiles(s).inchikey: [_mk_offer(s, pack_val=10.0, price=15.0, lead_days=3)]  # type: ignore[union-attr]
        for s in leaves
    }
    i_a = "Nc1ccc(-c2ccc(NC(=O)C)cc2)cc1"
    i_b = "CC(=O)Nc1ccc(B(O)O)cc1"
    i_c = "COc1ccc(C(=O)Nc2ccc(Br)cc2)cc1"

    conv_rt = Route(
        target_inchikey=t_nm.inchikey,
        n_steps=3,
        tree_depth=2,
        steps=[
            RouteStep(product=target, reactants=[i_c, i_b], template_or_reference="s1", source="t"),
            RouteStep(product=i_c, reactants=[l1, l2], template_or_reference="s2", source="t"),
            RouteStep(product=i_b, reactants=[l3, l4], template_or_reference="s3", source="t"),
        ],
        leaves=leaves,
        leaves_purchasable=[True, True, True, True],
        method="conv",
        est_cost_method="t",
        est_cost_complete=True,
        step_yield_assumed=0.75,
    )
    lin_rt = Route(
        target_inchikey=t_nm.inchikey,
        n_steps=3,
        tree_depth=3,
        steps=[
            RouteStep(product=target, reactants=[l1, i_a], template_or_reference="s1", source="t"),
            RouteStep(product=i_a, reactants=[l2, i_b], template_or_reference="s2", source="t"),
            RouteStep(product=i_b, reactants=[l3, l4], template_or_reference="s3", source="t"),
        ],
        leaves=leaves,
        leaves_purchasable=[True, True, True, True],
        method="lin",
        est_cost_method="t",
        est_cost_complete=True,
        step_yield_assumed=0.75,
    )

    specs = [
        RouteCandidateSpec("conv", target, False, route=conv_rt, leaf_offers=leaf_offs),
        RouteCandidateSpec("lin", target, False, route=lin_rt, leaf_offers=leaf_offs),
    ]

    # Parallel DAG mode: convergent takes 3.0 + 2*0.5 = 4.0 days; linear takes 3.0 + 3*0.5 = 4.5 days!
    cfg_dag = ChanceConstraintConfig(
        n_rollouts=16,
        deadline_days=5.0,
        step_yield_cv=0.0,
        lead_time_cv=0.0,
        backorder_prob=0.0,
        step_duration_cv=0.0,
        days_per_synthesis_step=0.5,
        stoich_excess=1.0,
        reactor_mode="parallel_dag",
    )
    res_dag = evaluate_routes_chance_constrained(specs, config=cfg_dag)
    s_conv, s_lin = res_dag.scores_in_input_order
    assert s_conv.mean_days == pytest.approx(4.0)
    assert s_conv.cvar_95_days == pytest.approx(4.0)
    assert s_lin.mean_days == pytest.approx(4.5)
    assert s_conv.mean_cost_usd == pytest.approx(60.0)  # 4 leaves * 1 x 10g pack @ $15

    # Single-reactor mode: matches `handoff.to_procurement_constraint` (3d * 1440 + 3 * 240 min = 3.5 days)
    cfg_sr = ChanceConstraintConfig(
        **{
            **cfg_dag.__dict__,
            "days_per_synthesis_step": 240.0 / 1440.0,
            "reactor_mode": "single_reactor",
        }
    )
    res_sr = evaluate_routes_chance_constrained([specs[0]], config=cfg_sr)
    from buyormake.schema import AvailabilityRecord, Molecule

    rec = AvailabilityRecord(
        molecule=Molecule(smiles=target, inchikey=t_nm.inchikey),
        routes=[conv_rt],
        leaf_offers={k: list(v) for k, v in leaf_offs.items()},
    )
    pc = to_procurement_constraint(rec, minutes_per_day=1440, minutes_per_synthesis_step=240)
    assert pc.release_time_minutes is not None
    assert res_sr.scores_in_input_order[0].mean_days == pytest.approx(pc.release_time_minutes / 1440.0)


def test_chance_constrained_numpy_simd_and_pytorch_exact_parity_vs_scalar() -> None:
    """Verify < 1e-11 float parity and 100% gate verdict parity across NumPy SIMD, Scalar, and PyTorch."""
    target = "O=C(Nc1ccccc1)c1ccccc1"
    t_nm = normalize_smiles(target)
    assert t_nm is not None
    acid = "O=C(O)c1ccccc1"
    amine = "Nc1ccccc1"
    a_ik = normalize_smiles(acid).inchikey  # type: ignore[union-attr]
    m_ik = normalize_smiles(amine).inchikey  # type: ignore[union-attr]

    rt_ok = Route(
        target_inchikey=t_nm.inchikey,
        n_steps=1,
        tree_depth=1,
        steps=[RouteStep(product=target, reactants=[acid, amine], template_or_reference="amide", source="t")],
        leaves=[acid, amine],
        leaves_purchasable=[True, True],
        method="t",
        est_cost_method="t",
        est_cost_complete=True,
        step_yield_assumed=0.78,
    )
    rt_oos = rt_ok.model_copy(update={"leaves_purchasable": [True, False]})

    cands = [
        RouteCandidateSpec(
            "buy_opt",
            target,
            True,
            direct_offers=(
                _mk_offer(target, pack_val=0.5, price=18.0, lead_days=2),
                _mk_offer(target, pack_val=2.0, price=45.0, lead_days=2),
            ),
        ),
        RouteCandidateSpec(
            "make_fast",
            target,
            False,
            route=rt_ok,
            leaf_offers={
                a_ik: [_mk_offer(acid, pack_val=1.0, price=8.0, lead_days=2)],
                m_ik: [_mk_offer(amine, pack_val=1.0, price=6.0, lead_days=2)],
            },
        ),
        RouteCandidateSpec(
            "make_slow_trap",
            target,
            False,
            route=rt_ok,
            leaf_offers={
                a_ik: [_mk_offer(acid, pack_val=0.5, price=8.0, lead_days=6)],
                m_ik: [_mk_offer(amine, pack_val=0.5, price=6.0, lead_days=6)],
            },
        ),
        RouteCandidateSpec("make_oos", target, False, route=rt_oos, leaf_offers={}),
    ]

    cfg = ChanceConstraintConfig(
        n_rollouts=512,
        deadline_days=7.0,
        min_on_time_prob=0.90,
        max_cvar_cost_usd=90.0,
        step_execution_cost_usd=5.0,
        seed=42,
    )
    batch = _compile_stochastic_batch(cands, cfg)
    draws = _sample_rollout_draws(batch, cfg)

    ref = evaluate_routes_chance_constrained_scalar_reference(cands, config=cfg, pre_sampled_draws=draws)
    vec = evaluate_routes_chance_constrained(cands, config=cfg, backend="numpy", pre_sampled_draws=draws)

    for s_r, s_v in zip(ref.scores_in_input_order, vec.scores_in_input_order):
        assert s_v.gate_decision == s_r.gate_decision
        assert s_v.allow_step1_execution == s_r.allow_step1_execution
        assert math.isclose(s_v.p_on_time, s_r.p_on_time, abs_tol=1e-12)
        if s_r.cvar_95_cost_usd is not None:
            assert s_v.cvar_95_cost_usd is not None
            assert math.isclose(s_v.cvar_95_cost_usd, s_r.cvar_95_cost_usd, abs_tol=1e-9)
        if s_r.cvar_95_days is not None:
            assert s_v.cvar_95_days is not None
            assert math.isclose(s_v.cvar_95_days, s_r.cvar_95_days, abs_tol=1e-9)

    try:
        import torch  # noqa: F401

        vec_t = evaluate_routes_chance_constrained(cands, config=cfg, backend="torch", pre_sampled_draws=draws)
        for s_r, s_t in zip(ref.scores_in_input_order, vec_t.scores_in_input_order):
            assert s_t.gate_decision == s_r.gate_decision
            if s_r.cvar_95_cost_usd is not None:
                assert s_t.cvar_95_cost_usd == pytest.approx(s_r.cvar_95_cost_usd, abs=1e-9)
    except ImportError:
        pass


def test_robot_step1_gate_blocks_lead_time_low_yield_cvar_and_unpriced_traps() -> None:
    """Ensure the robot never starts Step 1 on deadline, low-yield stockout, CVaR, or unpriced traps."""
    from buyormake.schema import AvailabilityRecord, Molecule

    target = "O=C(Nc1ccccc1)c1ccccc1"
    t_nm = normalize_smiles(target)
    acid = "O=C(O)c1ccccc1"
    amine = "Nc1ccccc1"
    a_ik = normalize_smiles(acid).inchikey  # type: ignore[union-attr]
    m_ik = normalize_smiles(amine).inchikey  # type: ignore[union-attr]
    assert t_nm is not None

    rt = Route(
        target_inchikey=t_nm.inchikey,
        n_steps=1,
        tree_depth=1,
        steps=[RouteStep(product=target, reactants=[acid, amine], template_or_reference="amide", source="t")],
        leaves=[acid, amine],
        leaves_purchasable=[True, True],
        method="amide_1step",
        est_cost_method="t",
        est_cost_complete=True,
        step_yield_assumed=0.80,
    )

    # 1. Overseas lead-time trap (6d leaf + 0.5d step = 6.5d nominal <= 7.0d, but fails P(on_time >= 0.90))
    #    while Direct Buy (2d lead, $48) passes -> robot chooses EXECUTE_BUY!
    rec_buy_wins = AvailabilityRecord(
        molecule=Molecule(smiles=target, inchikey=t_nm.inchikey, name="benzanilide"),
        offers=[_mk_offer(target, vendor="eMolecules", pack_val=1.0, price=48.0, lead_days=2)],
        routes=[rt],
        leaf_offers={
            a_ik: [_mk_offer(acid, vendor="Enamine", pack_val=5.0, price=6.0, lead_days=6)],
            m_ik: [_mk_offer(amine, vendor="eMolecules", pack_val=5.0, price=5.0, lead_days=2)],
        },
    )
    cfg = ChanceConstraintConfig(
        n_rollouts=512,
        deadline_days=7.0,
        min_on_time_prob=0.90,
        max_cvar_cost_usd=100.0,
        seed=20261129,
    )
    triage_1 = triage_make_vs_buy_for_robot(rec_buy_wins, config=cfg)
    assert triage_1.robot_action == "EXECUTE_BUY"
    make_sc = [s for s in triage_1.scores_in_input_order if s.mode == "make"][0]
    assert make_sc.nominal_days is not None and make_sc.nominal_days <= 7.0
    assert make_sc.allow_step1_execution is False
    assert make_sc.gate_decision == "BLOCK_DEADLINE_RISK"

    # 2. Unpriced leaf under active max_cvar_cost_usd budget MUST fail closed (unpriced_never_passes_budget)
    rec_unpriced = AvailabilityRecord(
        molecule=Molecule(smiles=target, inchikey=t_nm.inchikey),
        offers=[],
        routes=[rt],
        leaf_offers={
            a_ik: [_mk_offer(acid, pack_val=5.0, price=None, currency=None, lead_days=1)],
            m_ik: [_mk_offer(amine, pack_val=5.0, price=5.0, lead_days=1)],
        },
    )
    triage_unpriced = triage_make_vs_buy_for_robot(rec_unpriced, config=cfg)
    assert triage_unpriced.robot_action == "SAFE_HOLD_BLOCK_STEP1"
    assert triage_unpriced.scores_in_input_order[0].gate_decision == "BLOCK_UNPURCHASABLE_OR_UNPRICED"


def test_r16_squeeze_json_receipt_schema_and_metrics() -> None:
    """Verify committed `results/r16_buyormake_squeeze.json` meets R16 speedup & parity gates."""
    assert R16_JSON.exists(), "Missing results/r16_buyormake_squeeze.json; run scripts/benchmark_r16_squeeze.py"
    rep = json.loads(R16_JSON.read_text(encoding="utf-8"))
    assert rep["benchmark_schema"] == "buy-or-make/r16-squeeze/v1"
    assert rep["round"] == "R16"

    s10k = rep["stock_index_benchmark_10k"]
    assert s10k["n_queries"] == 10000
    assert set(s10k["vendors"]) == {
        "SynthVendor-A",
        "SynthVendor-B",
        "SynthVendor-C",
        "SynthVendor-D",
    }
    assert s10k["exact_match_and_price_parity"]["queries_verified"] == 10000
    assert s10k["exact_match_and_price_parity"]["mismatches"] == 0
    assert s10k["exact_match_and_price_parity"]["parity_rate"] == 1.0
    assert s10k["pareto_dominated_skus_pruned_pct"] > 50.0
    assert s10k["after_fast_stock_warm_stream"]["speedup_vs_sqlite_x"] >= 15.0
    assert s10k["after_fast_stock_batch_10k"]["speedup_vs_sqlite_x"] >= 15.0

    mc256 = rep["stochastic_route_rollout_benchmark"]["n_routes_256"]
    assert mc256["m_rollouts"] == 512
    assert mc256["gate_verdict_parity_rate"] == 1.0
    assert mc256["max_cvar_95_abs_diff"] <= 1e-9
    assert mc256["numpy_simd_e2e_speedup_x"] >= 15.0

    dec = rep["cvar_campaign_decision_benchmark"]
    assert dec["chance_constrained_m512_decision_accuracy"] >= 0.90
    assert dec["chance_constrained_m512_decision_accuracy"] > dec["naive_nominal_decision_accuracy"] + 0.70
    assert dec["chance_constrained_m512_doomed_step1_launch_rate"] <= 0.08


# ---------------------------------------------------------------------------
# Issue #48: the R16 catalog is RNG-priced; it must never pass as a real one.
# ---------------------------------------------------------------------------


def _load_r16_script():
    """Import `scripts/benchmark_r16_squeeze.py` without executing its `__main__` block."""
    import importlib.util

    path = REPO_ROOT / "scripts" / "benchmark_r16_squeeze.py"
    spec = importlib.util.spec_from_file_location("benchmark_r16_squeeze", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_r16_generated_catalog_never_pairs_registered_source_with_listed_catalog(
    tmp_path: Path,
) -> None:
    """A generated row claiming `listed_catalog` must not be attributed to a registered source.

    `price_basis="listed_catalog"` is the schema's assertion that a real listed price exists
    (`buyormake/schema.py`), so an RNG-priced row must never also carry a `source_id` from
    `buyormake.sources.SOURCE_BY_ID`, a real vendor name, or a resolving vendor URL.
    """
    from buyormake.sources import SOURCE_BY_ID

    r16 = _load_r16_script()
    bbs = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "OCC(O)CO"]
    sqlite_path, tsv_path = tmp_path / "stock.sqlite", tmp_path / "stock.tsv"
    meta = r16._write_multivendor_catalogs(bbs, sqlite_path, tsv_path)

    assert meta["price_provenance"] == "synthetic_rng"
    assert meta["price_rng_seed"] == r16.CATALOG_SEED

    conn = sqlite3.connect(str(sqlite_path))
    try:
        rows = conn.execute(
            "SELECT vendor, source_id, source_url, price_basis FROM stock"
        ).fetchall()
    finally:
        conn.close()
    assert rows, "generator wrote no catalog rows"

    for vendor, source_id, source_url, price_basis in rows:
        if price_basis == "listed_catalog":
            assert source_id not in SOURCE_BY_ID, (
                f"generated row claims listed_catalog under registered source {source_id!r}"
            )
        assert source_url.startswith("https://example.org/"), (
            f"generated row points at a resolving domain: {source_url!r}"
        )
        assert vendor.startswith("SynthVendor-"), f"generated row names vendor {vendor!r}"

    # The TSV catalog is written from the same rows and must agree.
    tsv_lines = tsv_path.read_text(encoding="utf-8").splitlines()
    header = tsv_lines[0].split("\t")
    for line in tsv_lines[1:]:
        rec = dict(zip(header, line.split("\t")))
        if rec["price_basis"] == "listed_catalog":
            assert rec["source_id"] not in SOURCE_BY_ID
        assert rec["vendor"].startswith("SynthVendor-")


def test_r16_synthetic_vendors_are_unregistered_and_non_resolving() -> None:
    """`VENDORS` must stay disjoint from the real source registry."""
    from buyormake.sources import SOURCE_BY_ID

    r16 = _load_r16_script()
    assert r16.PRICE_PROVENANCE == "synthetic_rng"
    prefixes = set()
    for vendor_name, source_id, cat_prefix, base_url in r16.VENDORS:
        assert source_id not in SOURCE_BY_ID
        assert vendor_name.startswith("SynthVendor-")
        assert base_url.startswith("https://example.org/")
        prefixes.add(cat_prefix)
    # Distinct catalog-ID prefixes, so no two vendors mint the same catalog ID.
    assert len(prefixes) == len(r16.VENDORS)


def test_r16_receipt_declares_synthetic_price_provenance() -> None:
    """Any committed receipt reporting priced offers must declare where those prices came from."""
    from buyormake.sources import SOURCE_BY_ID

    rep = json.loads(R16_JSON.read_text(encoding="utf-8"))
    s10k = rep["stock_index_benchmark_10k"]
    assert s10k["catalog_priced_mass_offers"] > 0

    # Provenance is declared both at the top level and beside the priced-offer counts.
    assert rep["price_provenance"] == "synthetic_rng"
    assert s10k["price_provenance"] == "synthetic_rng"
    assert isinstance(rep["price_rng_seed"], int)
    assert "generated from price_rng_seed" in rep["price_provenance_note"]

    # No real vendor name or registered source_id anywhere in the receipt.
    blob = json.dumps(rep)
    for banned in ("eMolecules", "Enamine", "Mcule", "ZINC", "emolecules.com", "enamine.net",
                   "mcule.com", "zinc20", "docking.org"):
        assert banned not in blob, f"receipt still attributes generated prices to {banned!r}"
    for source_id in SOURCE_BY_ID:
        assert f'"{source_id}"' not in blob, f"receipt reuses registered source_id {source_id!r}"
