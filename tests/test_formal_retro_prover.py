"""Tests for `buyormake.formal_retro_prover` and `BuyOrMakeLean` retrosynthetic theorem parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from buyormake.formal_retro_prover import (
    FG_ACETAL_ALDEHYDE,
    FG_ALCOHOL_PHENOL_OH,
    FG_ALDEHYDE,
    FG_ARYL_BR_I,
    FG_BOC_AMINE,
    FG_BORONIC_ACID,
    FG_CARBOXYLIC_ACID,
    FG_TBS_ALCOHOL,
    FG_UNPROTECTED_AMINE,
    REACTION_TEMPLATES,
    STOCK_BOC2O,
    STOCK_GLYCOL,
    STOCK_TBSCL,
    STOCK_WATER,
    FormalMolState,
    FormalRetroProver,
    RetroProofNode,
    UnprunedRetroSearch,
    atom_deficit_step_lower_bound,
    build_10k_stock_catalog,
    build_multistep_benchmark_targets,
    check_formal_reaction_step,
    has_fg_bit,
    make_atom_vec,
    mol_state_from_smiles,
    protect_fg_bit,
    try_again_protecting_group_repair,
    verify_proof_tree_conservation,
)
from buyormake.formal_retro_prover import (
    main as formal_retro_cli_main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_smiles_mol_state_and_reaction_step_atom_conservation() -> None:
    benzoic = mol_state_from_smiles("O=C(O)c1ccccc1")
    aniline = mol_state_from_smiles("Nc1ccccc1")
    benzanilide = mol_state_from_smiles("O=C(Nc1ccccc1)c1ccccc1")

    assert has_fg_bit(benzoic.fg_mask, FG_CARBOXYLIC_ACID) is True
    assert has_fg_bit(aniline.fg_mask, FG_UNPROTECTED_AMINE) is True

    ok, rule, bad_bits = check_formal_reaction_step(
        benzoic, aniline, benzanilide, REACTION_TEMPLATES["amide_coupling"]
    )
    assert (ok, rule, bad_bits) == (True, None, ())

    # Perturbing product stoichiometry by +1 Carbon violates reaction_step_atom_conservation
    bad_prod = FormalMolState(
        "bad_prod",
        tuple(int(x) for x in (benzanilide.atom_array + make_atom_vec(C=1))),
        benzanilide.fg_mask,
        benzanilide.rings,
    )
    ok_bad, rule_bad, _ = check_formal_reaction_step(
        benzoic, aniline, bad_prod, REACTION_TEMPLATES["amide_coupling"]
    )
    assert ok_bad is False
    assert rule_bad == "reaction_step_atom_conservation"


def test_chemoselectivity_conflict_denied_and_try_again_pg_repairs() -> None:
    # Esterification between benzoic acid and 4-aminophenol leaves unprotected -NH2 exposed
    # (rank 8 > carboxylic acid rank 5 -> self-amidation conflict!)
    benzoic = mol_state_from_smiles("O=C(O)c1ccccc1")
    aminophenol = mol_state_from_smiles("Nc1ccc(O)cc1")
    amino_ester = mol_state_from_smiles("Nc1ccc(OC(=O)c2ccccc2)cc1")

    ok, rule, bad_bits = check_formal_reaction_step(
        benzoic, aminophenol, amino_ester, REACTION_TEMPLATES["esterification"]
    )
    assert ok is False
    assert rule == "chemoselective_reactivity_order"
    assert FG_UNPROTECTED_AMINE in bad_bits

    # Try-Again@5 protecting-group repair proposes Boc protection-deprotection!
    repairs = try_again_protecting_group_repair(amino_ester, bad_bits, max_attempts=5)
    assert len(repairs) == 1
    rep = repairs[0]
    assert rep.deprotection_template == "boc_deprotection"
    assert has_fg_bit(rep.protected_intermediate.fg_mask, FG_UNPROTECTED_AMINE) is False
    assert has_fg_bit(rep.protected_intermediate.fg_mask, FG_BOC_AMINE) is True
    assert np.array_equal(
        rep.protected_intermediate.atom_array + STOCK_WATER.atom_array,
        amino_ester.atom_array
        + np.asarray(REACTION_TEMPLATES["boc_deprotection"].leaving_atoms, dtype=np.int32),
    )

    # Also test TBS (-OH) and Acetal (-CHO) repairs
    oh_ald_mol = FormalMolState(
        "oh_ald_target",
        tuple(int(x) for x in make_atom_vec(C=14, H=12, O=3)),
        (1 << FG_ALCOHOL_PHENOL_OH) | (1 << FG_ALDEHYDE),
        2,
    )
    multi_reps = try_again_protecting_group_repair(
        oh_ald_mol, [FG_ALCOHOL_PHENOL_OH, FG_ALDEHYDE], max_attempts=5
    )
    assert [r.deprotection_template for r in multi_reps] == ["tbs_deprotection", "acetal_deprotection"]
    assert has_fg_bit(multi_reps[0].protected_intermediate.fg_mask, FG_TBS_ALCOHOL) is True
    assert has_fg_bit(multi_reps[1].protected_intermediate.fg_mask, FG_ACETAL_ALDEHYDE) is True

    # Verify explicit protection reagent stoichiometry (Boc2O, TBSCl, EthyleneGlycol)
    boc_ap = FormalMolState(
        "boc_ap",
        tuple(
            int(x)
            for x in (
                aminophenol.atom_array
                + STOCK_BOC2O.atom_array
                - np.asarray(REACTION_TEMPLATES["boc_protection"].leaving_atoms, dtype=np.int32)
            )
        ),
        protect_fg_bit(aminophenol.fg_mask, FG_UNPROTECTED_AMINE, FG_BOC_AMINE),
        1,
    )
    assert check_formal_reaction_step(
        aminophenol, STOCK_BOC2O, boc_ap, REACTION_TEMPLATES["boc_protection"]
    )[0] is True
    assert STOCK_TBSCL.atoms[11] == 1  # Si == 1
    assert STOCK_GLYCOL.atoms[3] == 2  # O == 2


def test_inductive_proof_tree_conservation_and_admissible_lower_bound() -> None:
    # Exact match with BuyOrMakeLean.demoTwoStepRetroTree
    leaf_acid = RetroProofNode(
        FormalMolState("benzoic", tuple(int(x) for x in make_atom_vec(C=7, H=6, O=2)), 1 << FG_CARBOXYLIC_ACID, 1),
        is_stock_leaf=True,
    )
    leaf_br = RetroProofNode(
        FormalMolState("br_aniline", tuple(int(x) for x in make_atom_vec(C=6, H=6, N=1, Br=1)), (1 << FG_ARYL_BR_I) | (1 << FG_UNPROTECTED_AMINE), 1),
        is_stock_leaf=True,
    )
    leaf_b = RetroProofNode(
        FormalMolState("ph_b", tuple(int(x) for x in make_atom_vec(C=6, H=7, O=2, B=1)), 1 << FG_BORONIC_ACID, 1),
        is_stock_leaf=True,
    )
    mid_node = RetroProofNode(
        FormalMolState("biaryl_nh2", tuple(int(x) for x in make_atom_vec(C=12, H=11, N=1)), 1 << FG_UNPROTECTED_AMINE, 2),
        is_stock_leaf=False,
        template_name="suzuki_biaryl_br",
        leaving_atoms=REACTION_TEMPLATES["suzuki_biaryl_br"].leaving_atoms,
        left=leaf_br,
        right=leaf_b,
    )
    root_tree = RetroProofNode(
        FormalMolState("biaryl_amide", tuple(int(x) for x in make_atom_vec(C=19, H=15, N=1, O=1)), 0, 3),
        is_stock_leaf=False,
        template_name="amide_coupling",
        leaving_atoms=REACTION_TEMPLATES["amide_coupling"].leaving_atoms,
        left=leaf_acid,
        right=mid_node,
    )
    assert verify_proof_tree_conservation(root_tree) == (True, None)
    assert root_tree.step_count == 2

    # Admissible ceiling lower bound checks (`atomDeficitStepLowerBound 17 6 == 3`)
    assert atom_deficit_step_lower_bound(0, 6) == 0
    assert atom_deficit_step_lower_bound(17, 6) == 3
    assert atom_deficit_step_lower_bound(18, 6) == 3
    assert atom_deficit_step_lower_bound(19, 6) == 4


def test_prover_100x_speedup_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    stock = build_10k_stock_catalog()
    assert stock.n_stock >= 10_000

    targets = build_multistep_benchmark_targets(stock, n_targets=12, seed=20261205)
    prover = FormalRetroProver(stock, max_steps=6)
    unpruned = UnprunedRetroSearch(stock, max_steps=6, max_node_budget=1800)

    formal_res = [prover.prove(t, enable_try_again_repair=True) for t in targets]
    no_pg_res = [prover.prove(t, enable_try_again_repair=False) for t in targets]
    unpruned_res = [unpruned.search(t) for t in targets]

    assert all(r.solved and r.atom_balanced_and_chemoselective for r in formal_res)
    assert sum(1 for r in formal_res if r.solved) > sum(1 for r in no_pg_res if r.solved)
    assert sum(1 for r in formal_res if r.used_try_again_pg_repair) == 6

    mean_formal_nodes = float(np.mean([r.nodes_expanded for r in formal_res]))
    mean_unpruned_nodes = float(np.mean([r.nodes_expanded for r in unpruned_res]))
    assert mean_unpruned_nodes / mean_formal_nodes >= 120.0

    rc = formal_retro_cli_main(["--n-targets", "12", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["solve_rate"] == 1.0
    assert payload["atom_balanced_chemoselective_rate"] == 1.0


def test_buyormake_lean_retro_theorems_present() -> None:
    lean_src = (REPO_ROOT / "lean" / "BuyOrMakeLean.lean").read_text(encoding="utf-8")
    for thm in (
        "reaction_step_atom_conservation",
        "chemoselectivity_conflict_denied",
        "synthesis_dag_stock_atom_conservation",
        "atom_deficit_lower_bound_admissible",
        "retro_star_pruning_zero_false_negatives",
    ):
        assert f"theorem {thm}" in lean_src
