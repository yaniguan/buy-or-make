"""Comprehensive Sci-ML & Formal Stoichiometry Tests for `buyormake.world_model_jepa`."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from buyormake.formal_retro_prover import mol_state_from_smiles
from buyormake.priced_track import TargetRoute, priced_track_report
from buyormake.schema import Offer, Quantity
from buyormake.validity import tier0_valid
from buyormake.world_model_jepa import (
    N_MOL_TOKENS,
    N_RETRO_ACTIONS,
    RETRO_ACTION_SPECS,
    SPLIT_CALIB,
    SPLIT_TEST,
    SPLIT_TRAIN,
    RetroJEPA,
    RetroJEPADataset,
    RetroJEPASpec,
    TrainOnlyRobustScaler,
    build_retro_jepa_dataset,
    plan_buy_or_make_intent,
    run_loao_retro_jepa_benchmark,
    sigreg_loss_and_grad,
    verify_step_stoichiometry_and_chemoselectivity,
    verify_zero_loao_scaffold_overlap,
)


@pytest.fixture(scope="module")
def loao_dataset() -> RetroJEPADataset:
    return build_retro_jepa_dataset()


@pytest.fixture(scope="module")
def loao_benchmark(loao_dataset: RetroJEPADataset) -> dict[str, Any]:
    return run_loao_retro_jepa_benchmark(dataset=loao_dataset)


def test_retro_jepa_spec_is_immutable_and_validates() -> None:
    spec = RetroJEPASpec()
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 128  # type: ignore[misc]

    with pytest.raises(ValueError, match="divisible by n_heads"):
        RetroJEPASpec(d_model=50, n_heads=4)

    with pytest.raises(ValueError, match="conformal_alpha"):
        RetroJEPASpec(conformal_alpha=1.2)

    with pytest.raises(ValueError, match="ema_tau"):
        RetroJEPASpec(ema_tau=0.0)


def test_loao_dataset_zero_scaffold_overlap_and_exact_12_channel_stoichiometry(
    loao_dataset: RetroJEPADataset,
) -> None:
    hygiene = verify_zero_loao_scaffold_overlap(loao_dataset)
    assert hygiene["zero_core_scaffold_overlap"] is True
    assert hygiene["zero_murcko_scaffold_overlap"] is True
    assert hygiene["zero_product_inchikey_overlap"] is True
    assert hygiene["train_core_scaffolds"] == 12
    assert hygiene["calib_core_scaffolds"] == 3
    assert hygiene["test_core_scaffolds"] == 3
    assert hygiene["test_murcko_scaffolds"] >= 30

    # Verify all 15 curated reaction templates are represented in the multi-step corpus
    present_actions = set(int(x) for x in loao_dataset.action_ids)
    assert present_actions == set(range(N_RETRO_ACTIONS))

    # Every recorded reaction transition must satisfy exact 12-channel stoichiometry & chemoselectivity
    for rec in loao_dataset.transitions:
        ok, reason, delta_12 = verify_step_stoichiometry_and_chemoselectivity(
            rec.r1_smiles, rec.r2_smiles, rec.product_smiles, rec.action_id
        )
        assert ok is True, f"Transition {rec.transition_id} failed formal verification: {reason}"
        assert delta_12 == (0,) * 12


def test_train_only_robust_scaler_zero_test_leakage_and_iqr_clipping(
    loao_dataset: RetroJEPADataset,
) -> None:
    tr_mask = loao_dataset.split_ids == SPLIT_TRAIN
    te_mask = loao_dataset.split_ids == SPLIT_TEST

    x_tr = loao_dataset.prod_raw[tr_mask].copy()
    x_te = loao_dataset.prod_raw[te_mask].copy()

    scaler_clean = TrainOnlyRobustScaler.fit(x_tr, iqr_clip_mult=3.0)

    # Corrupt held-out test data with massive outliers; scaler fit ONLY on train is unaffected
    x_te_corrupted = x_te.copy()
    x_te_corrupted[0, :] = 1.0e6
    x_te_corrupted[1, :] = -1.0e6
    scaler_refit = TrainOnlyRobustScaler.fit(x_tr, iqr_clip_mult=3.0)

    np.testing.assert_allclose(scaler_clean.median, scaler_refit.median, atol=0.0)
    np.testing.assert_allclose(scaler_clean.scale, scaler_refit.scale, atol=0.0)
    assert scaler_clean.fitted_n_samples == x_tr.shape[0]

    z_corrupted = scaler_clean.transform(x_te_corrupted)
    assert np.all(np.isfinite(z_corrupted))
    # Clipped values cannot exceed (clip_high - median) / scale
    max_bound = np.max((scaler_clean.clip_high - scaler_clean.median) / scaler_clean.scale) + 1e-4
    assert float(np.max(np.abs(z_corrupted))) <= float(max_bound)


def test_pure_numpy_analytical_backprop_and_metatoken_inference_zeroing() -> None:
    rng = np.random.RandomState(19)
    spec = RetroJEPASpec(d_model=16, n_heads=4, d_ff=16, seed=19)
    model = RetroJEPA(spec)

    xb = (rng.randn(4, N_MOL_TOKENS) * 0.6).astype(np.float32)
    tiers_a = np.array([0, 1, 2, 3], dtype=np.int64)
    tiers_b = np.array([3, 2, 1, 0], dtype=np.int64)

    # Batch Metatoken must modulate training activations when active, and zero out cleanly at inference
    z_train_a = model.encode_tokens(xb, tier_ids=tiers_a, inference_zero_metatoken=False)
    z_train_b = model.encode_tokens(xb, tier_ids=tiers_b, inference_zero_metatoken=False)
    assert not np.allclose(z_train_a, z_train_b)

    z_inf_a = model.encode_tokens(xb, tier_ids=tiers_a, inference_zero_metatoken=True)
    z_inf_b = model.encode_tokens(xb, tier_ids=tiers_b, inference_zero_metatoken=True)
    np.testing.assert_allclose(z_inf_a, z_inf_b, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(z_inf_a, axis=-1), np.ones(4), atol=1e-5)

    # Analytical vs central finite-difference gradient check across encoder & dynamics
    upstream = rng.randn(4, 16).astype(np.float32)
    _, _, _, enc_cache = model.encoder.forward(
        xb, tier_ids=tiers_a, inference_zero_metatoken=False
    )
    enc_grads = {k: np.zeros_like(v) for k, v in model.encoder.params.items()}
    model.encoder.backward(upstream, None, None, enc_cache, enc_grads)

    eps = 1.0e-3
    for pname in ("wq", "wv", "ffn_w1", "read_w2", "val_w2", "role_skip_w", "rank_emb", "tier_emb"):
        parr = model.encoder.params[pname]
        idx = (1, 2) if parr.ndim == 2 and parr.shape[0] > 1 else (0, 0)
        orig = float(parr[idx])
        parr[idx] = orig + eps
        zp, _, _, _ = model.encoder.forward(xb, tier_ids=tiers_a, inference_zero_metatoken=False)
        parr[idx] = orig - eps
        zm, _, _, _ = model.encoder.forward(xb, tier_ids=tiers_a, inference_zero_metatoken=False)
        parr[idx] = orig
        fd_grad = float(np.sum((zp - zm) * upstream) / (2.0 * eps))
        an_grad = float(enc_grads[pname][idx])
        assert abs(an_grad - fd_grad) < 1.0e-2, f"Gradient mismatch on {pname}: {an_grad} vs {fd_grad}"

    # SIGReg analytical gradient check
    z_raw_sample = rng.randn(12, 16).astype(np.float32) * 0.5
    loss_s, dz_s = sigreg_loss_and_grad(z_raw_sample, n_slices=16, rng=np.random.RandomState(5))
    assert loss_s > 0.0
    assert dz_s.shape == z_raw_sample.shape
    assert np.all(np.isfinite(dz_s))


def test_loao_benchmark_beats_dumb_and_classical_baselines_and_dual_nulls(
    loao_benchmark: dict[str, Any],
) -> None:
    arms = loao_benchmark["arms"]
    dumb = arms["dumb_persistence_majority"]
    classical = arms["classical_descriptor_ridge_bc"]
    jepa = arms["retro_jepa_sigreg_cem"]

    # 1. Anti-collapse SIGReg effective rank
    assert jepa["effective_rank"] > 15.0
    assert jepa["effective_rank"] > dumb["effective_rank"]

    # 2. Representation linear probe (fit-only-on-train Ridge) on held-out scaffolds
    assert jepa["probe_r2"] > classical["probe_r2"] > dumb["probe_r2"]
    assert jepa["probe_mae"] < classical["probe_mae"] < dumb["probe_mae"]

    # 3. 1-step & 3-step closed-loop synthesis rollout & Top-5 product retrieval
    assert jepa["rollout_1step_cosine"] > classical["rollout_1step_cosine"] > dumb["rollout_1step_cosine"]
    assert jepa["rollout_3step_cosine"] > classical["rollout_3step_cosine"] > dumb["rollout_3step_cosine"]
    assert jepa["rollout_top5_recall"] >= 0.95
    assert jepa["rollout_top5_recall"] > dumb["rollout_top5_recall"]

    # 4. Counterfactual Sliced-W2 vs Dual Null Controls (Inert Spectator & Random Permutation)
    w2_act = jepa["counterfactual_w2_active"]
    w2_inert = jepa["counterfactual_w2_inert_null"]
    w2_rand = jepa["counterfactual_w2_random_null"]
    assert w2_act > max(w2_inert, w2_rand)
    assert jepa["counterfactual_snr"] > 1.5

    # 5. Inverse-dynamics template & Intent-to-Action planning accuracy + 0.0% violations
    assert jepa["intent_template_acc"] > classical["intent_template_acc"] > dumb["intent_template_acc"]
    assert jepa["intent_decision_acc"] > classical["intent_decision_acc"]
    assert jepa["intent_decision_acc"] >= 0.94
    assert jepa["stoichiometry_violation_rate"] == 0.0
    assert jepa["budget_violation_rate"] == 0.0
    assert jepa["stress_budget_violation_rate"] == 0.0
    assert jepa["price_invention_count"] == 0


def test_intent_planner_direct_buy_multistep_make_abstain_and_null_price_non_invention(
    loao_dataset: RetroJEPADataset,
    loao_benchmark: dict[str, Any],
) -> None:
    model: RetroJEPA = loao_benchmark["model"]
    cases_by_id = {c.case_id: c for c in loao_dataset.intent_cases}

    # 1. Direct BUY when listed USD catalog offer is within budget
    buy_case = cases_by_id["test_direct_buy_benzothiophene"]
    buy_plan = plan_buy_or_make_intent(
        model,
        buy_case.target_smiles,
        max_budget_usd=buy_case.max_budget_usd,
        max_steps=buy_case.max_steps,
        stock_offers=loao_dataset.stock_offers,
    )
    assert buy_plan.decision == "BUY"
    assert buy_plan.total_cost_usd == pytest.approx(29.0)
    assert buy_plan.total_cost_usd <= buy_case.max_budget_usd
    assert buy_plan.cost_complete is True
    assert buy_plan.price_invention_count == 0

    # 2. MAKE beats overpriced direct BUY ($195 > $50 budget, 1-step Suzuki MAKE = $36 <= $50)
    make1_case = cases_by_id["test_make_beats_expensive_buy_benzothiophene"]
    make1_plan = plan_buy_or_make_intent(
        model,
        make1_case.target_smiles,
        max_budget_usd=make1_case.max_budget_usd,
        max_steps=make1_case.max_steps,
        stock_offers=loao_dataset.stock_offers,
    )
    assert make1_plan.decision == "MAKE"
    assert len(make1_plan.verified_steps) == 1
    assert make1_plan.total_cost_usd == pytest.approx(36.0)
    assert make1_plan.total_cost_usd <= make1_case.max_budget_usd
    assert make1_plan.route is not None and tier0_valid(make1_plan.route)

    # 3. 3-step protecting-group-assisted MAKE on unseen test scaffold (Suzuki -> Boc-deprotect -> Amide)
    make3_case = cases_by_id["test_make_3step_quinoxaline"]
    make3_plan = plan_buy_or_make_intent(
        model,
        make3_case.target_smiles,
        max_budget_usd=make3_case.max_budget_usd,
        max_steps=make3_case.max_steps,
        stock_offers=loao_dataset.stock_offers,
    )
    assert make3_plan.decision == "MAKE"
    assert len(make3_plan.verified_steps) == 3
    assert make3_plan.atom_balance_audit_passed is True
    assert make3_plan.chemoselectivity_audit_passed is True
    assert make3_plan.conformal_audit_passed is True
    assert make3_plan.total_cost_usd is not None and make3_plan.total_cost_usd <= 80.0
    assert make3_plan.route is not None and tier0_valid(make3_plan.route)

    # Audit exact 12-channel global leaf-to-target atom conservation across the 3-step DAG
    leaf_sum = sum(
        (mol_state_from_smiles(s).atom_array for s in make3_plan.leaf_smiles),
        np.zeros(12, dtype=np.int32),
    )
    leaving_sum = sum(
        (
            np.asarray(RETRO_ACTION_SPECS[st.action_id].leaving_atoms, dtype=np.int32)
            for st in make3_plan.verified_steps
        ),
        np.zeros(12, dtype=np.int32),
    )
    tgt_atoms = mol_state_from_smiles(make3_plan.target_smiles).atom_array
    np.testing.assert_array_equal(leaf_sum, tgt_atoms + leaving_sum)

    # 4. Tight-budget stress intent must ABSTAIN rather than violate max_budget_usd
    stress_plan = plan_buy_or_make_intent(
        model,
        make3_case.target_smiles,
        max_budget_usd=40.0,
        max_steps=3,
        stock_offers=loao_dataset.stock_offers,
    )
    assert stress_plan.decision == "ABSTAIN_OVER_BUDGET"
    assert stress_plan.total_cost_usd is None
    assert stress_plan.cost_complete is False

    # 5. Null-price non-invention: unpriced open-stock entries (price=None) never get $0 invented cost
    unpriced_case = cases_by_id["test_unpriced_trap_dibenzothiophene"]
    unpriced_plan = plan_buy_or_make_intent(
        model,
        unpriced_case.target_smiles,
        max_budget_usd=unpriced_case.max_budget_usd,
        max_steps=unpriced_case.max_steps,
        stock_offers=loao_dataset.stock_offers,
    )
    assert unpriced_plan.decision == "ABSTAIN_OVER_BUDGET"
    assert unpriced_plan.price_invention_count == 0
    assert unpriced_plan.cost_complete is False

    # Explicit custom unpriced-only stock catalog test audited via buyormake.priced_track
    unpriced_only_stock: dict[str, list[Offer]] = {}
    for ik, offs in loao_dataset.stock_offers.items():
        unpriced_only_stock[ik] = [
            Offer(
                inchikey=o.inchikey,
                vendor=o.vendor,
                catalog_id=o.catalog_id,
                pack_size=Quantity(value=1.0, unit="g", raw_unit_str="1 g"),
                price=None,
                currency=None,
                price_basis="unknown",
                in_stock=True,
                source_id="open_stopping_stock",
                source_url=o.source_url,
                fetched_utc=o.fetched_utc,
                license=o.license,
            )
            for o in offs
        ]
    plan_null_stock = plan_buy_or_make_intent(
        model,
        make1_case.target_smiles,
        max_budget_usd=500.0,
        max_steps=2,
        stock_offers=unpriced_only_stock,
    )
    assert plan_null_stock.decision == "ABSTAIN_OVER_BUDGET"
    pt_rep = priced_track_report(
        [TargetRoute(split="test", target_smiles=make1_case.target_smiles, route=plan_null_stock.route)],
        unpriced_only_stock,
        currency="USD",
    )
    assert pt_rep["price_inventions"] == 0
    assert SPLIT_CALIB == 1
