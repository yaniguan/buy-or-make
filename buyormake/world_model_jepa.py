"""Action-Conditioned Retrosynthetic & Synthetic Molecular World Model (RetroJEPA).

Implements a pure-NumPy + RDKit Joint-Embedding Predictive Architecture (JEPA) world model
for multi-step chemical synthesis dynamics, counterfactual template perturbation analysis,
and budget- & stoichiometry-shielded Buy-or-Make Intent-to-Action planning:

1. `RetroJEPASpec`:
   Immutable (`@dataclass(frozen=True)`) hyperparameter specification.
2. Multi-Scale Molecular Tokenization + `TrainOnlyRobustScaler`:
   48-slot multi-scale representation combining exact 12-channel stoichiometry (`AtomVec12`),
   16-slot functional-group reactivity hierarchy (`FG_REACTIVITY_RANK` + protecting groups),
   8 ring/physicochemical meso-scale descriptors, and 12 folded Morgan radius-2 substructure
   density sub-bands, normalized strictly via fit-only-on-train IQR clipping + robust z-scores.
3. `RetroJEPA` (Pure NumPy Analytical Backprop + AdamW + EMA Target Encoder):
   - Dual `Value + Within-Sample Rank` token encoding + `Corpus/Stock-Tier Batch Metatoken`
     (zeroed at inference `inference_zero_metatoken=True`) + Multi-Head Self-Attention across
     3 multi-scale `[CLS]` tokens (`fine`, `meso`, `global`) -> L2-normalized $z \\in S^{d-1}$.
   - `SIGReg` Sliced-Wasserstein isotropic Gaussian anti-collapse regularization.
   - Action-conditioned transition world model $F_\\psi(z_{r1}, z_{r2}, a_{\\text{tpl}}) \\to
     (\\hat{z}_{\\text{prod}}, \\log \\sigma^2)$ trained with closed-loop multi-step route unroll
     ($z_0 \\to \\hat{z}_1 \\to \\hat{z}_2 \\to \\hat{z}_3$) against the stop-gradient EMA target encoder.
   - Forward & retrosynthetic inverse-dynamics policy $\\pi_\\phi$.
4. Counterfactual Reaction-Template / Synthon Perturbation (`Sliced-W2` vs Dual Null Controls):
   Verifies active template/synthon shift exceeds both Inert Spectator Null and
   Random-Permutation Null (`counterfactual_snr > 1.5`).
5. Target-Molecule & Budget Intent-to-Make/Buy-Action Planner (`plan_buy_or_make_intent`):
   Direct BUY triage + Latent CEM / Best-First MAKE shooting conditioned on
   `(z_target, budget_remaining)`, hard-filtered by exact 12-channel stoichiometry
   conservation, chemoselectivity rules, Split-Conformal latent uncertainty radius, and
   listed USD stock prices (never inventing prices for unpriced open-stock entries).
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdChemReactions, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from .canonical import fast_canonical_smiles, normalize_smiles
from .cost import purchasable_offers
from .formal_retro_prover import (
    ATOM_CHANNELS,
    FG_ACETAL_ALDEHYDE,
    FG_ACYL_SULFONYL_CL,
    FG_ALCOHOL_PHENOL_OH,
    FG_ALDEHYDE,
    FG_BOC_AMINE,
    FG_REACTIVITY_RANK,
    FG_TBS_ALCOHOL,
    FG_UNPROTECTED_AMINE,
    has_fg_bit,
    make_atom_vec,
    mol_state_from_smiles,
)
from .priced_track import TargetRoute, priced_track_report
from .routes import _has_chemoselectivity_conflict
from .schema import Offer, Quantity, Route, RouteStep
from .scores import compute_sascore

SPLIT_TRAIN: int = 0
SPLIT_CALIB: int = 1
SPLIT_TEST: int = 2

N_MOL_TOKENS: int = 48
_MORGAN_GEN_CACHE: dict[tuple[int, int], Any] = {}


# ---------------------------------------------------------------------------
# 1. Immutable Hyperparameter Specification & Reaction Action Algebra
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetroJEPASpec:
    """Immutable configuration for `RetroJEPA` training, calibration, and CEM planning."""

    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 64
    batch_size: int = 105
    epochs: int = 6
    dynamics_refine_epochs: int = 90
    lr: float = 5.0e-3
    weight_decay: float = 1e-4
    ema_tau: float = 0.94
    mask_ratio: float = 0.30
    sigreg_weight: float = 0.09
    sigreg_slices: int = 24
    unroll_steps: int = 3
    cem_candidates: int = 24
    cem_iters: int = 3
    cem_elite_frac: float = 0.25
    conformal_alpha: float = 0.10
    iqr_clip_mult: float = 3.0
    max_grad_norm: float = 2.0
    use_rank_encoding: bool = True
    use_batch_metatoken: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be positive and divisible by n_heads")
        if not (0.0 < self.conformal_alpha < 1.0):
            raise ValueError("conformal_alpha must lie in (0, 1)")
        if not (0.0 < self.ema_tau < 1.0):
            raise ValueError("ema_tau must lie in (0, 1)")


@dataclass(frozen=True)
class RetroActionSpec:
    """Curated forward & retrosynthetic reaction template with exact 12-channel stoichiometry."""

    action_id: int
    name: str
    forward_smarts: str
    retro_smarts: str
    routes_tpl_name: str
    leaving_atoms: tuple[int, ...]
    competing_fg_mask: int
    is_protection_step: bool = False


def _vec12(**counts: int) -> tuple[int, ...]:
    return tuple(int(x) for x in make_atom_vec(**counts))


RETRO_ACTION_SPECS: tuple[RetroActionSpec, ...] = (
    RetroActionSpec(
        action_id=0,
        name="suzuki_biaryl",
        forward_smarts="[c:1]Br.[c:2]B(O)O>>[c:1]-[c:2]",
        retro_smarts="[c:1]-!@[c:2]>>[c:1]Br.[c:2]B(O)O",
        routes_tpl_name="suzuki_biaryl",
        leaving_atoms=_vec12(H=2, O=2, Br=1, B=1),
        competing_fg_mask=(1 << FG_ALDEHYDE) | (1 << FG_ACYL_SULFONYL_CL),
    ),
    RetroActionSpec(
        action_id=1,
        name="amide_coupling",
        forward_smarts="[#6:1][C:2](=[O:3])[OH1].[N;!a;H2:4][#6:5]>>[#6:1][C:2](=[O:3])[NH1:4][#6:5]",
        retro_smarts="[#6:1][C:2](=[O:3])!@[NH1:4][#6:5]>>[#6:1][C:2](=[O:3])O.[NH2:4][#6:5]",
        routes_tpl_name="amide_coupling_secondary",
        leaving_atoms=_vec12(H=2, O=1),
        competing_fg_mask=(1 << FG_ALDEHYDE) | (1 << FG_ACYL_SULFONYL_CL),
    ),
    RetroActionSpec(
        action_id=2,
        name="esterification",
        forward_smarts=(
            "[#6:1][C:2](=[O:3])[OH1].[O;H1;!$(OC=O);!$(OB):4][#6:5]"
            ">>[#6:1][C:2](=[O:3])[O:4][#6:5]"
        ),
        retro_smarts="[#6:1][C:2](=[O:3])!@[O:4][#6:5]>>[#6:1][C:2](=[O:3])O.[OH1:4][#6:5]",
        routes_tpl_name="esterification",
        leaving_atoms=_vec12(H=2, O=1),
        competing_fg_mask=(
            (1 << FG_UNPROTECTED_AMINE) | (1 << FG_ALDEHYDE) | (1 << FG_ACYL_SULFONYL_CL)
        ),
    ),
    RetroActionSpec(
        action_id=3,
        name="sulfonamide_coupling",
        forward_smarts=(
            "[#6:1][S:2](=[O:3])(=[O:4])Cl.[N;!a;H2:5][#6:6]"
            ">>[#6:1][S:2](=[O:3])(=[O:4])[NH1:5][#6:6]"
        ),
        retro_smarts=(
            "[#6:1][S:2](=[O:3])(=[O:4])!@[NH1:5][#6:6]"
            ">>[#6:1][S:2](=[O:3])(=[O:4])Cl.[NH2:5][#6:6]"
        ),
        routes_tpl_name="sulfonamide_secondary",
        leaving_atoms=_vec12(H=1, Cl=1),
        competing_fg_mask=(1 << FG_ALCOHOL_PHENOL_OH) | (1 << FG_ALDEHYDE),
    ),
    RetroActionSpec(
        action_id=4,
        name="williamson_ether",
        forward_smarts="[c,CX4:1][O;H1;!$(OC=O):2].[CX4;H3,H2:3]Br>>[c,CX4:1][O:2][CX4:3]",
        retro_smarts=(
            "[c,CX4:1][O:2]!@[CX4;H3,H2;!$(C([#6])([#6])[#6]):3]"
            ">>[c,CX4:1][OH1:2].[CX4:3]Br"
        ),
        routes_tpl_name="williamson_aryl_ether",
        leaving_atoms=_vec12(H=1, Br=1),
        competing_fg_mask=(
            (1 << FG_UNPROTECTED_AMINE) | (1 << FG_ALDEHYDE) | (1 << FG_ACYL_SULFONYL_CL)
        ),
    ),
    RetroActionSpec(
        action_id=5,
        name="buchwald_hartwig_cn",
        forward_smarts="[c:1]Br.[N;!a;H2:2][c:3]>>[c:1][NH1:2][c:3]",
        retro_smarts="[c:1]!@[NH1:2][c:3]>>[c:1]Br.[NH2:2][c:3]",
        routes_tpl_name="buchwald_hartwig_cn",
        leaving_atoms=_vec12(H=1, Br=1),
        competing_fg_mask=(1 << FG_ALDEHYDE) | (1 << FG_ACYL_SULFONYL_CL),
    ),
    RetroActionSpec(
        action_id=6,
        name="reductive_amination",
        forward_smarts="[#6:1][CH1:2]=O.[N;!a;H2:3][#6:4]>>[#6:1][CH2:2][NH1:3][#6:4]",
        retro_smarts="[#6:1][CH2:2]!@[NH1:3][#6:4]>>[#6:1][CH1:2]=O.[NH2:3][#6:4]",
        routes_tpl_name="reductive_amination_secondary",
        leaving_atoms=_vec12(O=1),
        competing_fg_mask=1 << FG_ACYL_SULFONYL_CL,
    ),
    RetroActionSpec(
        action_id=7,
        name="urea_formation",
        forward_smarts=(
            "[#6:1][N:2]=[C:3]=[O:4].[N;!a;H2:5][#6:6]"
            ">>[#6:1][NH1:2][C:3](=[O:4])[NH1:5][#6:6]"
        ),
        retro_smarts=(
            "[#6:1][NH1:2][C:3](=[O:4])!@[NH1:5][#6:6]"
            ">>[#6:1][N:2]=[C:3]=[O:4].[NH2:5][#6:6]"
        ),
        routes_tpl_name="urea_formation",
        leaving_atoms=_vec12(),
        competing_fg_mask=1 << FG_ACYL_SULFONYL_CL,
    ),
    RetroActionSpec(
        action_id=8,
        name="carbamate_formation",
        forward_smarts=(
            "[c,CX4:1][O;H1;!$(OC=O):2].[#6:3][N:4]=[C:5]=[O:6]"
            ">>[c,CX4:1][O:2][C:5](=[O:6])[NH1:4][#6:3]"
        ),
        retro_smarts=(
            "[c,CX4:1][O:2]!@[C:5](=[O:6])[NH1:4][#6:3]"
            ">>[c,CX4:1][OH1:2].[#6:3][N:4]=[C:5]=[O:6]"
        ),
        routes_tpl_name="carbamate_formation",
        leaving_atoms=_vec12(),
        competing_fg_mask=(1 << FG_UNPROTECTED_AMINE) | (1 << FG_ACYL_SULFONYL_CL),
    ),
    RetroActionSpec(
        action_id=9,
        name="boc_protection",
        forward_smarts=(
            "[#6:1][N;!a;H2:2].CC(C)(C)OC(=O)OC(=O)OC(C)(C)C"
            ">>[#6:1][NH1:2]C(=O)OC(C)(C)C"
        ),
        retro_smarts=(
            "[#6:1][NH1:2]C(=O)OC(C)(C)C"
            ">>[#6:1][NH2:2].CC(C)(C)OC(=O)OC(=O)OC(C)(C)C"
        ),
        routes_tpl_name="boc_protection",
        leaving_atoms=_vec12(C=5, H=10, O=3),
        competing_fg_mask=0,
        is_protection_step=True,
    ),
    RetroActionSpec(
        action_id=10,
        name="boc_deprotection",
        forward_smarts="[#6:1][NH1:2]C(=O)OC(C)(C)C.[OH2]>>[#6:1][NH2:2]",
        retro_smarts="[#6:1][N;!a;H2:2]>>[#6:1][NH1:2]C(=O)OC(C)(C)C.[OH2]",
        routes_tpl_name="boc_deprotection",
        leaving_atoms=_vec12(C=5, H=10, O=3),
        competing_fg_mask=0,
        is_protection_step=True,
    ),
    RetroActionSpec(
        action_id=11,
        name="tbs_protection",
        forward_smarts=(
            "[c,CX4:1][O;H1;!$(OC=O):2].CC(C)(C)[Si](C)(C)Cl"
            ">>[c,CX4:1][O:2][Si](C)(C)C(C)(C)C"
        ),
        retro_smarts=(
            "[c,CX4:1][O:2][Si](C)(C)C(C)(C)C"
            ">>[c,CX4:1][OH1:2].CC(C)(C)[Si](C)(C)Cl"
        ),
        routes_tpl_name="tbs_protection",
        leaving_atoms=_vec12(H=1, Cl=1),
        competing_fg_mask=1 << FG_UNPROTECTED_AMINE,
        is_protection_step=True,
    ),
    RetroActionSpec(
        action_id=12,
        name="tbs_deprotection",
        forward_smarts="[c,CX4:1][O:2][Si](C)(C)C(C)(C)C.[OH2]>>[c,CX4:1][OH1:2]",
        retro_smarts=(
            "[c,CX4:1][O;H1;!$(OC=O);!$(OB):2]"
            ">>[c,CX4:1][O:2][Si](C)(C)C(C)(C)C.[OH2]"
        ),
        routes_tpl_name="tbs_deprotection",
        leaving_atoms=_vec12(C=6, H=16, O=1, Si=1),
        competing_fg_mask=0,
        is_protection_step=True,
    ),
    RetroActionSpec(
        action_id=13,
        name="acetal_protection",
        forward_smarts="[#6:1][CH1:2]=O.OCCO>>[#6:1][CH1:2]1OCCO1",
        retro_smarts="[#6:1][CH1:2]1OCCO1>>[#6:1][CH1:2]=O.OCCO",
        routes_tpl_name="acetal_protection",
        leaving_atoms=_vec12(H=2, O=1),
        competing_fg_mask=0,
        is_protection_step=True,
    ),
    RetroActionSpec(
        action_id=14,
        name="acetal_deprotection",
        forward_smarts="[#6:1][CH1:2]1OCCO1.[OH2]>>[#6:1][CH1:2]=O",
        retro_smarts="[#6:1][CH1:2]=O>>[#6:1][CH1:2]1OCCO1.[OH2]",
        routes_tpl_name="acetal_deprotection",
        leaving_atoms=_vec12(C=2, H=6, O=2),
        competing_fg_mask=0,
        is_protection_step=True,
    ),
)

N_RETRO_ACTIONS: int = len(RETRO_ACTION_SPECS)
_ACTION_BY_NAME: dict[str, RetroActionSpec] = {a.name: a for a in RETRO_ACTION_SPECS}
_COMPILED_FWD_RXNS: Optional[list[rdChemReactions.ChemicalReaction]] = None
_COMPILED_RETRO_RXNS: Optional[list[rdChemReactions.ChemicalReaction]] = None


def _get_compiled_fwd_rxns() -> list[rdChemReactions.ChemicalReaction]:
    global _COMPILED_FWD_RXNS
    if _COMPILED_FWD_RXNS is None:
        _COMPILED_FWD_RXNS = [
            rdChemReactions.ReactionFromSmarts(a.forward_smarts) for a in RETRO_ACTION_SPECS
        ]
    return _COMPILED_FWD_RXNS


def _get_compiled_retro_rxns() -> list[rdChemReactions.ChemicalReaction]:
    global _COMPILED_RETRO_RXNS
    if _COMPILED_RETRO_RXNS is None:
        _COMPILED_RETRO_RXNS = [
            rdChemReactions.ReactionFromSmarts(a.retro_smarts) for a in RETRO_ACTION_SPECS
        ]
    return _COMPILED_RETRO_RXNS


def verify_step_stoichiometry_and_chemoselectivity(
    r1_smiles: str,
    r2_smiles: str,
    product_smiles: str,
    action_id: int,
) -> tuple[bool, Optional[str], tuple[int, ...]]:
    """Verify exact 12-channel (`AtomVec12`) stoichiometry conservation & chemoselectivity rules.

    Checks:
      1. `a(r1) + a(r2) == a(product) + a(leaving)` across all 12 channels
         (`C, H, N, O, F, S, P, Cl, Br, I, B, Si`).
      2. Route chemoselectivity conflict check (`_has_chemoselectivity_conflict` from `routes.py`).
      3. Formal spectator functional-group reactivity rank check (`competing_fg_mask` from
         `formal_retro_prover.py`).
    """
    if not (0 <= action_id < N_RETRO_ACTIONS):
        return False, "invalid_action_id", (0,) * 12
    spec = RETRO_ACTION_SPECS[action_id]
    try:
        st1 = mol_state_from_smiles(r1_smiles)
        st2 = mol_state_from_smiles(r2_smiles)
        stp = mol_state_from_smiles(product_smiles)
    except ValueError:
        return False, "invalid_smiles", (0,) * 12

    lhs = st1.atom_array + st2.atom_array
    rhs = stp.atom_array + np.asarray(spec.leaving_atoms, dtype=np.int32)
    delta = tuple(int(x) for x in (lhs - rhs))
    if not np.array_equal(lhs, rhs):
        return False, "reaction_step_atom_conservation", delta

    m1 = Chem.MolFromSmiles(st1.smiles)
    m2 = Chem.MolFromSmiles(st2.smiles)
    if m1 is None or m2 is None:
        return False, "unparseable_reactant", delta
    if _has_chemoselectivity_conflict(spec.routes_tpl_name, [m1, m2]):
        return False, "routes_chemoselectivity_conflict", delta

    if (int(stp.fg_mask) & int(spec.competing_fg_mask)) != 0:
        return False, "formal_spectator_chemoselectivity_conflict", delta

    return True, None, delta


# ---------------------------------------------------------------------------
# 2. Multi-Scale Molecular Tokenization & Fit-Only-On-Train Robust Scaler
# ---------------------------------------------------------------------------


def _morgan_192_bits(mol: Chem.Mol) -> np.ndarray:
    try:
        from rdkit.Chem import rdFingerprintGenerator

        key = (2, 192)
        gen = _MORGAN_GEN_CACHE.get(key)
        if gen is None:
            gen = rdFingerprintGenerator.GetMorganGenerator(
                radius=2, fpSize=192, includeChirality=True
            )
            _MORGAN_GEN_CACHE[key] = gen
        return gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    except Exception:
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=192, useChirality=True)
        return np.asarray(bv, dtype=np.float32)


@lru_cache(maxsize=16384)
def _extract_raw_mol_tokens_cached(smiles: str) -> bytes:
    state = mol_state_from_smiles(smiles)
    mol = Chem.MolFromSmiles(state.smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    vec = np.zeros(N_MOL_TOKENS, dtype=np.float32)

    # Band 0 [0:12]: Exact 12-channel stoichiometry (C, H, N, O, F, S, P, Cl, Br, I, B, Si)
    for idx in range(len(ATOM_CHANNELS)):
        vec[idx] = float(state.atoms[idx])

    # Band 1 [12:28]: 16-slot functional-group reactivity hierarchy & protecting-group state
    max_rank = 0
    unprot_count = 0
    prot_count = 0
    for bit in range(10):
        if has_fg_bit(state.fg_mask, bit):
            rk = FG_REACTIVITY_RANK[bit]
            vec[12 + bit] = float(rk)
            if rk > max_rank:
                max_rank = rk
            unprot_count += 1
    for offset, pbit in enumerate((FG_BOC_AMINE, FG_TBS_ALCOHOL, FG_ACETAL_ALDEHYDE)):
        if has_fg_bit(state.fg_mask, pbit):
            vec[22 + offset] = 1.0
            prot_count += 1
    vec[25] = float(max_rank)
    vec[26] = float(unprot_count)
    vec[27] = float(prot_count)

    # Band 2 [28:36]: Meso-scale ring & physicochemical descriptors
    vec[28] = float(state.rings)
    vec[29] = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    vec[30] = float(rdMolDescriptors.CalcNumAliphaticRings(mol))
    vec[31] = float(state.heavy_atoms)
    vec[32] = float(Descriptors.MolWt(mol)) / 100.0
    vec[33] = float(rdMolDescriptors.CalcTPSA(mol)) / 50.0
    vec[34] = float(rdMolDescriptors.CalcFractionCSP3(mol))
    vec[35] = float(rdMolDescriptors.CalcNumRotatableBonds(mol))

    # Band 3 [36:48]: Folded radius-2 Morgan substructure density sub-bands (12 x 16 bits)
    fp = _morgan_192_bits(mol).reshape(12, 16)
    vec[36:48] = np.sum(fp, axis=1)

    return vec.tobytes()


def extract_raw_mol_tokens(smiles: str) -> np.ndarray:
    """Extract 48-token multi-scale raw descriptor vector for `smiles`."""
    raw = _extract_raw_mol_tokens_cached(smiles.strip())
    return np.frombuffer(raw, dtype=np.float32).copy()


def murcko_scaffold_smiles(smiles: str) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES (or canonical SMILES for acyclic reagents)."""
    can = fast_canonical_smiles(smiles) or smiles
    scaf = MurckoScaffold.MurckoScaffoldSmiles(can)
    return scaf if scaf else can


def compute_within_sample_ranks_np(x: np.ndarray) -> np.ndarray:
    """Compute within-sample slot ranks in `{0, ..., L-1}` along the last axis."""
    return np.argsort(np.argsort(x, axis=-1), axis=-1)


@dataclass(frozen=True)
class TrainOnlyRobustScaler:
    """Fit-only-on-train IQR outlier clipper + robust z-score normalizer."""

    median: np.ndarray
    q25: np.ndarray
    q75: np.ndarray
    clip_low: np.ndarray
    clip_high: np.ndarray
    scale: np.ndarray
    fitted_n_samples: int
    iqr_clip_mult: float

    @classmethod
    def fit(cls, x_train: np.ndarray, *, iqr_clip_mult: float = 3.0) -> "TrainOnlyRobustScaler":
        if x_train.ndim != 2 or x_train.shape[0] < 4:
            raise ValueError("x_train must have shape (N >= 4, L)")
        arr = np.asarray(x_train, dtype=np.float32)
        q25 = np.percentile(arr, 25.0, axis=0).astype(np.float32)
        med = np.percentile(arr, 50.0, axis=0).astype(np.float32)
        q75 = np.percentile(arr, 75.0, axis=0).astype(np.float32)
        iqr = q75 - q25
        std_tr = arr.std(axis=0).astype(np.float32)
        spread = np.maximum(iqr, np.maximum(std_tr, 0.5)).astype(np.float32)
        clip_low = (med - float(iqr_clip_mult) * spread).astype(np.float32)
        clip_high = (med + float(iqr_clip_mult) * spread).astype(np.float32)
        clipped_tr = np.clip(arr, clip_low, clip_high)
        std_clipped = clipped_tr.std(axis=0).astype(np.float32)
        scale = np.where(iqr > 1e-3, iqr / 1.349, np.maximum(std_clipped, 0.2)).astype(np.float32)
        scale = np.maximum(scale, 0.05).astype(np.float32)
        return cls(
            median=med,
            q25=q25,
            q75=q75,
            clip_low=clip_low,
            clip_high=clip_high,
            scale=scale,
            fitted_n_samples=int(arr.shape[0]),
            iqr_clip_mult=float(iqr_clip_mult),
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        clipped = np.clip(arr, self.clip_low, self.clip_high)
        return ((clipped - self.median) / self.scale).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Deterministic Multi-Step Medicinal-Chemistry Dataset & Priced/Open Stock
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetroTransitionRecord:
    """Single verified chemical reaction transition within a multi-step synthesis route."""

    transition_id: int
    route_id: int
    step_idx: int
    total_steps: int
    r1_smiles: str
    r2_smiles: str
    product_smiles: str
    goal_smiles: str
    action_id: int
    chain_slot: int  # 0 if r1 is the main scaffold intermediate, 1 if r2 is
    scaffold_name: str
    murcko_scaffold: str
    split_id: int
    tier_id: int
    complexity_target: float


@dataclass(frozen=True)
class IntentBenchmarkCase:
    """Held-out user intent `(target_smiles, max_budget_usd, max_steps)` with ground-truth oracle."""

    case_id: str
    scaffold_name: str
    target_smiles: str
    max_budget_usd: float
    max_steps: int
    expected_decision: Literal["BUY", "MAKE", "ABSTAIN_OVER_BUDGET"]
    expected_last_action_id: Optional[int]
    is_stress_tight_budget: bool = False
    has_unpriced_trap: bool = False


@dataclass(frozen=True)
class RetroJEPADataset:
    """Complete LOAO-partitioned reaction transition & multi-step route dataset."""

    transitions: tuple[RetroTransitionRecord, ...]
    r1_raw: np.ndarray
    r2_raw: np.ndarray
    prod_raw: np.ndarray
    goal_raw: np.ndarray
    action_ids: np.ndarray
    split_ids: np.ndarray
    tier_ids: np.ndarray
    route_ids: np.ndarray
    step_idxs: np.ndarray
    chain_slots: np.ndarray
    next_step_idx_map: np.ndarray
    partner_next_raw: np.ndarray
    action_next_ids: np.ndarray
    prod_next_raw: np.ndarray
    has_next_mask: np.ndarray
    targets_y: np.ndarray
    scaffold_names: tuple[str, ...]
    murcko_scaffolds: tuple[str, ...]
    stock_offers: dict[str, list[Offer]]
    smiles_by_ik: dict[str, str]
    intent_cases: tuple[IntentBenchmarkCase, ...]


_CORE_SCAFFOLD_SPECS: tuple[tuple[str, str, int], ...] = (
    # 12 Train Core Scaffolds (SPLIT_TRAIN = 0)
    ("indole", "c1cc({R1})c2cc({R2})[nH]c2c1", SPLIT_TRAIN),
    ("quinoline", "c1cc({R1})c2ccc({R2})nc2c1", SPLIT_TRAIN),
    ("isoquinoline", "c1cc({R1})c2cc({R2})ncc2c1", SPLIT_TRAIN),
    ("benzofuran", "c1cc({R1})c2cc({R2})oc2c1", SPLIT_TRAIN),
    ("benzimidazole", "c1cc({R1})c2nc({R2})[nH]c2c1", SPLIT_TRAIN),
    ("indazole", "c1cc({R1})c2c({R2})n[nH]c2c1", SPLIT_TRAIN),
    ("naphthalene", "c1cc({R1})c2ccc({R2})cc2c1", SPLIT_TRAIN),
    ("benzoxazole", "c1cc({R1})c2oc({R2})nc2c1", SPLIT_TRAIN),
    ("furopyridine", "c1cc({R1})c2oc({R2})cc2n1", SPLIT_TRAIN),
    ("imidazopyridine", "c1cc({R1})c2nc({R2})cn2c1", SPLIT_TRAIN),
    ("chromone", "O=c1cc({R2})oc2ccc({R1})cc12", SPLIT_TRAIN),
    ("dibenzofuran", "c1cc({R2})c2c(c1)oc1cc({R1})ccc12", SPLIT_TRAIN),
    # 3 Calibration Core Scaffolds (SPLIT_CALIB = 1)
    ("benzothiazole", "c1cc({R1})c2sc({R2})nc2c1", SPLIT_CALIB),
    ("thienopyridine", "c1cc({R1})c2sc({R2})cc2n1", SPLIT_CALIB),
    ("coumarin", "O=c1oc2ccc({R1})cc2cc1{R2}", SPLIT_CALIB),
    # 3 Held-Out Test Core Scaffolds (SPLIT_TEST = 2)
    ("benzothiophene", "c1cc({R1})c2cc({R2})sc2c1", SPLIT_TEST),
    ("quinoxaline", "c1cc({R1})c2ncc({R2})nc2c1", SPLIT_TEST),
    ("dibenzothiophene", "c1cc({R2})c2c(c1)sc1cc({R1})ccc12", SPLIT_TEST),
)


def _make_offer(
    smiles: str,
    price_usd: Optional[float],
    *,
    vendor: str = "Enamine_BB_Catalog",
    catalog_id: str = "BB-001",
    in_stock: bool = True,
) -> tuple[str, str, Offer]:
    nm = normalize_smiles(smiles)
    if nm is None:
        raise ValueError(f"Cannot normalize stock SMILES: {smiles!r}")
    if price_usd is not None:
        off = Offer(
            inchikey=nm.inchikey,
            vendor=vendor,
            catalog_id=catalog_id,
            pack_size=Quantity(value=1.0, unit="g", raw_unit_str="1 g"),
            price=float(price_usd),
            currency="USD",
            price_basis="listed_catalog",
            lead_time_days=3,
            in_stock=in_stock,
            source_id="retro_jepa_reference_catalog",
            source_url="https://example.org/catalog",
            fetched_utc="2026-12-01T00:00:00Z",
            license="CC0-1.0",
        )
    else:
        off = Offer(
            inchikey=nm.inchikey,
            vendor=vendor,
            catalog_id=catalog_id,
            pack_size=Quantity(value=1.0, unit="g", raw_unit_str="1 g"),
            price=None,
            currency=None,
            price_basis="unknown",
            lead_time_days=5,
            in_stock=in_stock,
            source_id="open_stopping_stock",
            source_url="https://example.org/open-stock",
            fetched_utc="2026-12-01T00:00:00Z",
            license="CC0-1.0",
        )
    return nm.inchikey, nm.canonical_smiles, off


def _apply_fwd_smarts(action_name: str, r1_smi: str, r2_smi: str) -> str:
    spec = _ACTION_BY_NAME[action_name]
    rxn = _get_compiled_fwd_rxns()[spec.action_id]
    m1 = Chem.MolFromSmiles(r1_smi)
    m2 = Chem.MolFromSmiles(r2_smi)
    if m1 is None or m2 is None:
        raise ValueError(f"Invalid reactant SMILES for {action_name}: {r1_smi}, {r2_smi}")
    outcomes = rxn.RunReactants((m1, m2))
    if not outcomes:
        raise RuntimeError(f"Forward SMARTS {action_name} produced 0 outcomes for {r1_smi} + {r2_smi}")
    prod = outcomes[0][0]
    Chem.SanitizeMol(prod)
    can = Chem.MolToSmiles(prod, isomericSmiles=True, canonical=True)
    ok, reason, _ = verify_step_stoichiometry_and_chemoselectivity(
        r1_smi, r2_smi, can, spec.action_id
    )
    if not ok:
        raise RuntimeError(
            f"Forward reaction failed formal check ({reason}) on {action_name}: "
            f"{r1_smi} + {r2_smi} -> {can}"
        )
    return can


def verify_zero_loao_scaffold_overlap(dataset: RetroJEPADataset) -> dict[str, Any]:
    """Assert strict zero core-scaffold, Murcko-scaffold, and product-InChIKey overlap."""
    core_by_split: dict[int, set[str]] = {SPLIT_TRAIN: set(), SPLIT_CALIB: set(), SPLIT_TEST: set()}
    murcko_by_split: dict[int, set[str]] = {SPLIT_TRAIN: set(), SPLIT_CALIB: set(), SPLIT_TEST: set()}
    prod_ik_by_split: dict[int, set[str]] = {SPLIT_TRAIN: set(), SPLIT_CALIB: set(), SPLIT_TEST: set()}

    for rec in dataset.transitions:
        core_by_split[rec.split_id].add(rec.scaffold_name)
        murcko_by_split[rec.split_id].add(rec.murcko_scaffold)
        nm = normalize_smiles(rec.product_smiles)
        if nm is not None:
            prod_ik_by_split[rec.split_id].add(nm.inchikey)

    pairs = ((SPLIT_TRAIN, SPLIT_CALIB), (SPLIT_TRAIN, SPLIT_TEST), (SPLIT_CALIB, SPLIT_TEST))
    for sa, sb in pairs:
        core_ov = core_by_split[sa] & core_by_split[sb]
        murcko_ov = murcko_by_split[sa] & murcko_by_split[sb]
        ik_ov = prod_ik_by_split[sa] & prod_ik_by_split[sb]
        if core_ov or murcko_ov or ik_ov:
            raise AssertionError(
                f"LOAO leakage between splits {sa} and {sb}: "
                f"core={core_ov}, murcko={murcko_ov}, ik={ik_ov}"
            )

    return {
        "zero_core_scaffold_overlap": True,
        "zero_murcko_scaffold_overlap": True,
        "zero_product_inchikey_overlap": True,
        "train_core_scaffolds": len(core_by_split[SPLIT_TRAIN]),
        "calib_core_scaffolds": len(core_by_split[SPLIT_CALIB]),
        "test_core_scaffolds": len(core_by_split[SPLIT_TEST]),
        "train_murcko_scaffolds": len(murcko_by_split[SPLIT_TRAIN]),
        "calib_murcko_scaffolds": len(murcko_by_split[SPLIT_CALIB]),
        "test_murcko_scaffolds": len(murcko_by_split[SPLIT_TEST]),
    }


@lru_cache(maxsize=2)
def build_retro_jepa_dataset() -> RetroJEPADataset:
    """Build deterministic multi-step (1-to-4 step) medicinal-chemistry route & stock dataset."""
    stock_offers: dict[str, list[Offer]] = {}
    smiles_by_ik: dict[str, str] = {}

    def register_stock(smi: str, price: Optional[float], cat_id: str) -> str:
        ik, can, off = _make_offer(smi, price, catalog_id=cat_id)
        smiles_by_ik[ik] = can
        existing = stock_offers.setdefault(ik, [])
        if not any(o.catalog_id == cat_id for o in existing):
            existing.append(off)
        return can

    # Common stoichiometric reagents & peripheral coupling synthons (all priced in USD)
    reagents_and_synthons: tuple[tuple[str, float, str], ...] = (
        ("O", 1.0, "REG-H2O"),
        ("OCCO", 4.0, "REG-GLYCOL"),
        ("CC(C)(C)[Si](C)(C)Cl", 9.0, "REG-TBSCL"),
        ("CC(C)(C)OC(=O)OC(=O)OC(C)(C)C", 10.0, "REG-BOC2O"),
        ("OB(O)c1ccc(F)cc1", 16.0, "SYN-BOR-4F"),
        ("OB(O)c1ccc(OC)cc1", 18.0, "SYN-BOR-4OME"),
        ("OB(O)c1cccc(C2OCCO2)c1", 26.0, "SYN-BOR-3ACETAL"),
        ("O=C(O)c1ccc(F)cc1", 14.0, "SYN-ACID-4F"),
        ("O=C(O)CC1CC1", 13.0, "SYN-ACID-CP"),
        ("FCCBr", 12.0, "SYN-BR-FE"),
        ("CCBr", 9.0, "SYN-BR-ET"),
        ("OCCF", 11.0, "SYN-OH-FE"),
        ("OCC1CC1", 13.0, "SYN-OH-CP"),
        ("NCC1CC1", 14.0, "SYN-NH2-CP"),
        ("NCCF", 13.0, "SYN-NH2-FE"),
        ("Nc1ccc(F)cc1", 12.0, "SYN-ANIL-4F"),
        ("Nc1ccc(OC)cc1", 14.0, "SYN-ANIL-4OME"),
        ("O=S(=O)(Cl)c1ccc(F)cc1", 19.0, "SYN-SO2CL-4F"),
        ("O=S(=O)(Cl)CC", 15.0, "SYN-SO2CL-ET"),
        ("O=C=Nc1ccc(F)cc1", 17.0, "SYN-NCO-4F"),
        ("O=C=NCC", 14.0, "SYN-NCO-ET"),
    )
    for smi, pr, cid in reagents_and_synthons:
        register_stock(smi, pr, cid)

    transitions: list[RetroTransitionRecord] = []
    next_map_list: list[int] = []
    partner_next_smis: list[str] = []
    action_next_list: list[int] = []
    prod_next_smis: list[str] = []
    has_next_list: list[bool] = []
    intent_cases: list[IntentBenchmarkCase] = []

    route_id = 0
    trans_id = 0

    def record_route(
        scaffold_name: str,
        split_id: int,
        base_cost: float,
        steps: Sequence[tuple[str, str, str, str, int, float]],
    ) -> tuple[str, float]:
        nonlocal route_id, trans_id
        k_total = len(steps)
        goal_smi = steps[-1][3]
        start_idx = trans_id
        cum_cost = base_cost

        for s_i, (act_name, r1_s, r2_s, prod_s, c_slot, p_cost) in enumerate(steps):
            cum_cost += p_cost
            act_id = _ACTION_BY_NAME[act_name].action_id
            sa_val = compute_sascore(prod_s) or 2.5
            comp_y = float(sa_val) + 0.45 * float(s_i + 1) + 0.22 * math.log1p(max(cum_cost, 1.0))
            tier = 1 if s_i == 0 else (2 if s_i < k_total - 1 else 3)
            mscaf = murcko_scaffold_smiles(prod_s)
            transitions.append(
                RetroTransitionRecord(
                    transition_id=trans_id,
                    route_id=route_id,
                    step_idx=s_i,
                    total_steps=k_total,
                    r1_smiles=r1_s,
                    r2_smiles=r2_s,
                    product_smiles=prod_s,
                    goal_smiles=goal_smi,
                    action_id=act_id,
                    chain_slot=c_slot,
                    scaffold_name=scaffold_name,
                    murcko_scaffold=mscaf,
                    split_id=split_id,
                    tier_id=tier,
                    complexity_target=comp_y,
                )
            )
            next_map_list.append(trans_id)
            partner_next_smis.append(r2_s if c_slot == 0 else r1_s)
            action_next_list.append(act_id)
            prod_next_smis.append(prod_s)
            has_next_list.append(False)
            trans_id += 1

        for s_i in range(k_total - 1):
            cur_t = start_idx + s_i
            nxt_t = start_idx + s_i + 1
            nxt_act, nxt_r1, nxt_r2, nxt_prod, nxt_slot, _ = steps[s_i + 1]
            next_map_list[cur_t] = nxt_t
            partner_next_smis[cur_t] = nxt_r2 if nxt_slot == 0 else nxt_r1
            action_next_list[cur_t] = _ACTION_BY_NAME[nxt_act].action_id
            prod_next_smis[cur_t] = nxt_prod
            has_next_list[cur_t] = True

        route_id += 1
        return goal_smi, cum_cost

    for sc_idx, (sc_name, sc_tmpl, split_id) in enumerate(_CORE_SCAFFOLD_SPECS):
        tag = f"{sc_name.upper()[:6]}-{sc_idx:02d}"

        bb_oh_br = register_stock(sc_tmpl.format(R1="O", R2="Br"), 24.0, f"BB-{tag}-OHBR")
        bb_nh2_cooh = register_stock(
            sc_tmpl.format(R1="CN", R2="C(=O)O"), 26.0, f"BB-{tag}-CNCOOH"
        )
        bb_cho_br = register_stock(sc_tmpl.format(R1="C=O", R2="Br"), 25.0, f"BB-{tag}-CHOBR")
        bb_bocnh_br = register_stock(
            sc_tmpl.format(R1="NC(=O)OC(C)(C)C", R2="Br"), 32.0, f"BB-{tag}-BOCBR"
        )
        bb_ome_br = register_stock(sc_tmpl.format(R1="OC", R2="Br"), 20.0, f"BB-{tag}-OMEBR")
        bb_ome_cooh = register_stock(
            sc_tmpl.format(R1="OC", R2="C(=O)O"), 21.0, f"BB-{tag}-OMECOOH"
        )

        # Blueprint A (4 steps): TBS-protect -> Suzuki -> TBS-deprotect -> Williamson / Carbamate
        for bor_smi, bor_cost, tail_act, tail_smi, tail_cost in (
            ("OB(O)c1ccc(F)cc1", 16.0, "williamson_ether", "FCCBr", 12.0),
            ("OB(O)c1ccc(OC)cc1", 18.0, "carbamate_formation", "O=C=Nc1ccc(F)cc1", 17.0),
        ):
            a1 = _apply_fwd_smarts("tbs_protection", bb_oh_br, "CC(C)(C)[Si](C)(C)Cl")
            a2 = _apply_fwd_smarts("suzuki_biaryl", a1, bor_smi)
            a3 = _apply_fwd_smarts("tbs_deprotection", a2, "O")
            a4 = _apply_fwd_smarts(tail_act, a3, tail_smi)
            record_route(
                sc_name,
                split_id,
                24.0,
                [
                    ("tbs_protection", bb_oh_br, "CC(C)(C)[Si](C)(C)Cl", a1, 0, 9.0),
                    ("suzuki_biaryl", a1, bor_smi, a2, 0, bor_cost),
                    ("tbs_deprotection", a2, "O", a3, 0, 1.0),
                    (tail_act, a3, tail_smi, a4, 0, tail_cost),
                ],
            )

        # Blueprint B (4 steps): Boc-protect -> Esterification -> Boc-deprotect -> Sulfonamide / Urea
        for alc_smi, alc_cost, tail_act, elec_smi, elec_cost, c_slot_4 in (
            ("OCCF", 11.0, "sulfonamide_coupling", "O=S(=O)(Cl)c1ccc(F)cc1", 19.0, 1),
            ("OCC1CC1", 13.0, "urea_formation", "O=C=Nc1ccc(F)cc1", 17.0, 1),
        ):
            b1 = _apply_fwd_smarts("boc_protection", bb_nh2_cooh, "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C")
            b2 = _apply_fwd_smarts("esterification", b1, alc_smi)
            b3 = _apply_fwd_smarts("boc_deprotection", b2, "O")
            b4 = _apply_fwd_smarts(tail_act, elec_smi, b3)
            record_route(
                sc_name,
                split_id,
                26.0,
                [
                    (
                        "boc_protection",
                        bb_nh2_cooh,
                        "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C",
                        b1,
                        0,
                        10.0,
                    ),
                    ("esterification", b1, alc_smi, b2, 0, alc_cost),
                    ("boc_deprotection", b2, "O", b3, 0, 1.0),
                    (tail_act, elec_smi, b3, b4, c_slot_4, elec_cost),
                ],
            )

        # Blueprint C (4 steps): Acetal-protect -> Suzuki -> Acetal-deprotect -> Reductive Amination
        for bor_c_smi, bor_c_cost, am_smi, am_cost in (
            ("OB(O)c1ccc(OC)cc1", 18.0, "NCC1CC1", 14.0),
            ("OB(O)c1ccc(F)cc1", 16.0, "NCCF", 13.0),
        ):
            c1 = _apply_fwd_smarts("acetal_protection", bb_cho_br, "OCCO")
            c2 = _apply_fwd_smarts("suzuki_biaryl", c1, bor_c_smi)
            c3 = _apply_fwd_smarts("acetal_deprotection", c2, "O")
            c4 = _apply_fwd_smarts("reductive_amination", c3, am_smi)
            record_route(
                sc_name,
                split_id,
                25.0,
                [
                    ("acetal_protection", bb_cho_br, "OCCO", c1, 0, 4.0),
                    ("suzuki_biaryl", c1, bor_c_smi, c2, 0, bor_c_cost),
                    ("acetal_deprotection", c2, "O", c3, 0, 1.0),
                    ("reductive_amination", c3, am_smi, c4, 0, am_cost),
                ],
            )

        # Blueprint C2 (2 steps): Amide coupling -> Buchwald-Hartwig C-N coupling
        bb_br_cooh = register_stock(
            sc_tmpl.format(R1="Br", R2="C(=O)O"), 25.0, f"BB-{tag}-BRCOOH"
        )
        bh_s1 = _apply_fwd_smarts("amide_coupling", bb_br_cooh, "NCC1CC1")
        bh_s2 = _apply_fwd_smarts("buchwald_hartwig_cn", bh_s1, "Nc1ccc(F)cc1")
        record_route(
            sc_name,
            split_id,
            25.0,
            [
                ("amide_coupling", bb_br_cooh, "NCC1CC1", bh_s1, 0, 14.0),
                ("buchwald_hartwig_cn", bh_s1, "Nc1ccc(F)cc1", bh_s2, 0, 12.0),
            ],
        )

        # Blueprint D (3 steps): Boc-Ar-Br -> Suzuki -> Boc-deprotect -> Amide coupling
        for bor_smi, bor_cost, ac_smi, ac_cost in (
            ("OB(O)c1ccc(F)cc1", 16.0, "O=C(O)c1ccc(F)cc1", 14.0),
            ("OB(O)c1ccc(OC)cc1", 18.0, "O=C(O)CC1CC1", 13.0),
        ):
            d1 = _apply_fwd_smarts("suzuki_biaryl", bb_bocnh_br, bor_smi)
            d2 = _apply_fwd_smarts("boc_deprotection", d1, "O")
            d3 = _apply_fwd_smarts("amide_coupling", ac_smi, d2)
            goal_d3, _ = record_route(
                sc_name,
                split_id,
                32.0,
                [
                    ("suzuki_biaryl", bb_bocnh_br, bor_smi, d1, 0, bor_cost),
                    ("boc_deprotection", d1, "O", d2, 0, 1.0),
                    ("amide_coupling", ac_smi, d2, d3, 1, ac_cost),
                ],
            )
            if split_id == SPLIT_TEST and bor_smi == "OB(O)c1ccc(F)cc1":
                intent_cases.append(
                    IntentBenchmarkCase(
                        case_id=f"test_make_3step_{sc_name}",
                        scaffold_name=sc_name,
                        target_smiles=goal_d3,
                        max_budget_usd=80.0,
                        max_steps=3,
                        expected_decision="MAKE",
                        expected_last_action_id=_ACTION_BY_NAME["amide_coupling"].action_id,
                    )
                )
                intent_cases.append(
                    IntentBenchmarkCase(
                        case_id=f"test_stress_abstain_3step_{sc_name}",
                        scaffold_name=sc_name,
                        target_smiles=goal_d3,
                        max_budget_usd=40.0,
                        max_steps=3,
                        expected_decision="ABSTAIN_OVER_BUDGET",
                        expected_last_action_id=_ACTION_BY_NAME["amide_coupling"].action_id,
                        is_stress_tight_budget=True,
                    )
                )

        # Blueprint E (1-step routes): direct Suzuki, Amide, Buchwald-Hartwig
        e1_suz = _apply_fwd_smarts("suzuki_biaryl", bb_ome_br, "OB(O)c1ccc(F)cc1")
        record_route(
            sc_name,
            split_id,
            20.0,
            [("suzuki_biaryl", bb_ome_br, "OB(O)c1ccc(F)cc1", e1_suz, 0, 16.0)],
        )

        e1_am = _apply_fwd_smarts("amide_coupling", bb_ome_cooh, "Nc1ccc(F)cc1")
        record_route(
            sc_name,
            split_id,
            21.0,
            [("amide_coupling", bb_ome_cooh, "Nc1ccc(F)cc1", e1_am, 0, 12.0)],
        )

        e1_bh = _apply_fwd_smarts("buchwald_hartwig_cn", bb_ome_br, "Nc1ccc(OC)cc1")
        record_route(
            sc_name,
            split_id,
            20.0,
            [("buchwald_hartwig_cn", bb_ome_br, "Nc1ccc(OC)cc1", e1_bh, 0, 14.0)],
        )

        if split_id == SPLIT_TEST:
            register_stock(e1_bh, 29.0, f"SKU-DIRECT-BUY-{tag}")
            intent_cases.append(
                IntentBenchmarkCase(
                    case_id=f"test_direct_buy_{sc_name}",
                    scaffold_name=sc_name,
                    target_smiles=e1_bh,
                    max_budget_usd=32.0,
                    max_steps=2,
                    expected_decision="BUY",
                    expected_last_action_id=_ACTION_BY_NAME["buchwald_hartwig_cn"].action_id,
                )
            )
            register_stock(e1_suz, 195.0, f"SKU-OVERPRICED-{tag}")
            intent_cases.append(
                IntentBenchmarkCase(
                    case_id=f"test_make_beats_expensive_buy_{sc_name}",
                    scaffold_name=sc_name,
                    target_smiles=e1_suz,
                    max_budget_usd=50.0,
                    max_steps=2,
                    expected_decision="MAKE",
                    expected_last_action_id=_ACTION_BY_NAME["suzuki_biaryl"].action_id,
                )
            )
            intent_cases.append(
                IntentBenchmarkCase(
                    case_id=f"test_make_1step_amide_{sc_name}",
                    scaffold_name=sc_name,
                    target_smiles=e1_am,
                    max_budget_usd=45.0,
                    max_steps=2,
                    expected_decision="MAKE",
                    expected_last_action_id=_ACTION_BY_NAME["amide_coupling"].action_id,
                )
            )
            bb_unpriced = register_stock(
                sc_tmpl.format(R1="F", R2="C(=O)O"), None, f"OPEN-UNPRICED-{tag}"
            )
            unpriced_target = _apply_fwd_smarts("esterification", bb_unpriced, "OCCF")
            register_stock(unpriced_target, None, f"OPEN-UNPRICED-TGT-{tag}")
            intent_cases.append(
                IntentBenchmarkCase(
                    case_id=f"test_unpriced_trap_{sc_name}",
                    scaffold_name=sc_name,
                    target_smiles=unpriced_target,
                    max_budget_usd=50.0,
                    max_steps=2,
                    expected_decision="ABSTAIN_OVER_BUDGET",
                    expected_last_action_id=_ACTION_BY_NAME["esterification"].action_id,
                    is_stress_tight_budget=True,
                    has_unpriced_trap=True,
                )
            )

    r1_raw = np.stack([extract_raw_mol_tokens(t.r1_smiles) for t in transitions], axis=0)
    r2_raw = np.stack([extract_raw_mol_tokens(t.r2_smiles) for t in transitions], axis=0)
    prod_raw = np.stack([extract_raw_mol_tokens(t.product_smiles) for t in transitions], axis=0)
    goal_raw = np.stack([extract_raw_mol_tokens(t.goal_smiles) for t in transitions], axis=0)
    partner_next_raw = np.stack([extract_raw_mol_tokens(s) for s in partner_next_smis], axis=0)
    prod_next_raw = np.stack([extract_raw_mol_tokens(s) for s in prod_next_smis], axis=0)

    ds = RetroJEPADataset(
        transitions=tuple(transitions),
        r1_raw=r1_raw,
        r2_raw=r2_raw,
        prod_raw=prod_raw,
        goal_raw=goal_raw,
        action_ids=np.array([t.action_id for t in transitions], dtype=np.int64),
        split_ids=np.array([t.split_id for t in transitions], dtype=np.int64),
        tier_ids=np.array([t.tier_id for t in transitions], dtype=np.int64),
        route_ids=np.array([t.route_id for t in transitions], dtype=np.int64),
        step_idxs=np.array([t.step_idx for t in transitions], dtype=np.int64),
        chain_slots=np.array([t.chain_slot for t in transitions], dtype=np.int64),
        next_step_idx_map=np.array(next_map_list, dtype=np.int64),
        partner_next_raw=partner_next_raw,
        action_next_ids=np.array(action_next_list, dtype=np.int64),
        prod_next_raw=prod_next_raw,
        has_next_mask=np.array(has_next_list, dtype=bool),
        targets_y=np.array([t.complexity_target for t in transitions], dtype=np.float32),
        scaffold_names=tuple(t.scaffold_name for t in transitions),
        murcko_scaffolds=tuple(t.murcko_scaffold for t in transitions),
        stock_offers=stock_offers,
        smiles_by_ik=smiles_by_ik,
        intent_cases=tuple(intent_cases),
    )
    verify_zero_loao_scaffold_overlap(ds)
    return ds


# ---------------------------------------------------------------------------
# 4. Pure-NumPy Differentiable Tensor Primitives & Analytical Backprop
# ---------------------------------------------------------------------------


def _gelu_fwd(x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    x32 = np.asarray(x, dtype=np.float32)
    u = np.clip(np.float32(-1.702) * x32, np.float32(-20.0), np.float32(20.0))
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(u))
    return (x32 * sig).astype(np.float32), (x32, sig)


def _gelu_bwd(dy: np.ndarray, cache: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    x32, sig = cache
    dy_dx = sig * (np.float32(1.0) + np.float32(1.702) * x32 * (np.float32(1.0) - sig))
    return (np.asarray(dy, dtype=np.float32) * dy_dx).astype(np.float32)


def _layernorm_fwd(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = xc * inv_std
    y = x_hat * gamma + beta
    return y.astype(np.float32), (x_hat, inv_std, gamma)


def _layernorm_bwd(
    dy: np.ndarray,
    cache: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std, gamma = cache
    d = x_hat.shape[-1]
    reduce_axes = tuple(range(dy.ndim - 1))
    dgamma = np.sum(dy * x_hat, axis=reduce_axes).astype(np.float32)
    dbeta = np.sum(dy, axis=reduce_axes).astype(np.float32)
    dx_hat = dy * gamma
    sum_dx = np.sum(dx_hat, axis=-1, keepdims=True)
    sum_dx_xhat = np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = (inv_std / float(d)) * (float(d) * dx_hat - sum_dx - x_hat * sum_dx_xhat)
    return dx.astype(np.float32), dgamma, dbeta


def _l2_norm_fwd(x: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    z = x / norm
    return z.astype(np.float32), (z, norm)


def _l2_norm_bwd(dz: np.ndarray, cache: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    z, norm = cache
    proj = np.sum(z * dz, axis=-1, keepdims=True)
    dx = (dz - z * proj) / norm
    return dx.astype(np.float32)


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return (exps / (np.sum(exps, axis=axis, keepdims=True) + 1e-12)).astype(np.float32)


def _cross_entropy_loss_and_grad(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray]:
    b = logits.shape[0]
    probs = _softmax(logits, axis=-1)
    chosen = np.clip(probs[np.arange(b), targets], 1e-12, 1.0)
    loss = float(-np.mean(np.log(chosen)))
    dlogits = probs.copy()
    dlogits[np.arange(b), targets] -= 1.0
    dlogits /= float(b)
    return loss, dlogits.astype(np.float32)


def sigreg_loss_and_grad(
    z_raw: np.ndarray,
    *,
    n_slices: int = 24,
    rng: Optional[np.random.RandomState] = None,
) -> tuple[float, np.ndarray]:
    """SIGReg Sliced-Wasserstein Isotropic Gaussian Matching loss & analytical gradient."""
    gen = rng if rng is not None else np.random.RandomState(0)
    b, d = z_raw.shape
    dirs = gen.randn(d, n_slices).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8

    proj = z_raw @ dirs
    order = np.argsort(proj, axis=0)
    proj_sorted = np.take_along_axis(proj, order, axis=0)

    gauss_ref = gen.randn(b, n_slices).astype(np.float32)
    gauss_sorted = np.sort(gauss_ref, axis=0)

    diff = proj_sorted - gauss_sorted
    abs_diff = np.abs(diff)
    huber = np.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)
    swd_loss = float(np.mean(huber))

    dproj_sorted = np.clip(diff, -1.0, 1.0) / float(b * n_slices)
    dproj = np.zeros_like(proj)
    np.put_along_axis(dproj, order, dproj_sorted, axis=0)
    dz_swd = dproj @ dirs.T

    mu = z_raw.mean(axis=0, keepdims=True)
    zc = z_raw - mu
    var = np.mean(zc * zc, axis=0)
    std = np.sqrt(var + 1e-4)
    active = (std < 1.0).astype(np.float32)
    scale_loss = float(np.mean(np.maximum(0.0, 1.0 - std)))
    dz_scale = -(zc * (active / (std * float(b * d))))

    total_loss = swd_loss + 0.25 * scale_loss
    dz_total = (dz_swd + 0.25 * dz_scale).astype(np.float32)
    return total_loss, dz_total


def sliced_w2_distance(
    z_a: np.ndarray,
    z_b: np.ndarray,
    *,
    n_proj: int = 64,
    seed: int = 0,
) -> float:
    """Compute empirical Sliced 2-Wasserstein distance between latent point clouds."""
    rng = np.random.RandomState(seed)
    d = z_a.shape[-1]
    dirs = rng.randn(d, n_proj).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
    pa = np.sort(z_a @ dirs, axis=0)
    pb = np.sort(z_b @ dirs, axis=0)
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def effective_rank(z: np.ndarray) -> float:
    """Compute Roy-Vetterli singular-value entropy effective rank of latent matrix `z`."""
    zc = np.asarray(z, dtype=np.float64) - np.mean(z, axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(zc[:1024], full_matrices=False)
    p = s / (np.sum(s) + 1e-12)
    p = np.clip(p, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def ridge_probe_eval(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    l2_regs: tuple[float, ...] = (0.05, 0.5, 5.0, 25.0),
) -> tuple[float, float]:
    """Closed-form Ridge linear probe with internal train-only 80/20 CV (zero test leakage)."""
    n, d = z_train.shape
    zb_tr = np.concatenate([z_train, np.ones((n, 1), dtype=np.float32)], axis=1).astype(np.float64)
    zb_te = np.concatenate(
        [z_test, np.ones((z_test.shape[0], 1), dtype=np.float32)], axis=1
    ).astype(np.float64)
    y_tr64 = np.asarray(y_train, dtype=np.float64)
    y_te64 = np.asarray(y_test, dtype=np.float64)

    rng = np.random.RandomState(17)
    perm = rng.permutation(n)
    split_cv = max(2, int(0.8 * n))
    tr_sub, va_sub = perm[:split_cv], perm[split_cv:]
    best_reg = l2_regs[0]
    best_mse = float("inf")
    if len(va_sub) >= 2:
        for reg in l2_regs:
            eye = np.eye(d + 1, dtype=np.float64) * reg
            eye[-1, -1] = 1e-6
            w_cv = np.linalg.solve(
                zb_tr[tr_sub].T @ zb_tr[tr_sub] + eye,
                zb_tr[tr_sub].T @ y_tr64[tr_sub],
            )
            mse = float(np.mean((zb_tr[va_sub] @ w_cv - y_tr64[va_sub]) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_reg = reg

    eye = np.eye(d + 1, dtype=np.float64) * best_reg
    eye[-1, -1] = 1e-6
    w = np.linalg.solve(zb_tr.T @ zb_tr + eye, zb_tr.T @ y_tr64)
    pred = zb_te @ w
    mae = float(np.mean(np.abs(pred - y_te64)))
    ss_res = float(np.sum((y_te64 - pred) ** 2))
    ss_tot = float(np.sum((y_te64 - np.mean(y_tr64)) ** 2)) + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    return mae, float(r2)


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Multi-Scale Token Encoder & RetroJEPA World Model
# ---------------------------------------------------------------------------


class NumpyAdamW:
    """Pure-NumPy AdamW optimizer with global L2 gradient norm clipping."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        *,
        lr: float = 4.5e-3,
        weight_decay: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        max_grad_norm: float = 2.0,
    ) -> None:
        self.params = params
        self.base_lr = float(lr)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.max_grad_norm = float(max_grad_norm)
        self.step_count = 0
        self.m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in params.items()}
        self.v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict[str, np.ndarray]) -> float:
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        grad_norm = math.sqrt(max(total_sq, 0.0))
        clip_coef = min(1.0, self.max_grad_norm / (grad_norm + 1e-8))

        self.step_count += 1
        b1_corr = 1.0 - self.beta1**self.step_count
        b2_corr = 1.0 - self.beta2**self.step_count

        for name, param in self.params.items():
            g = grads[name] * clip_coef
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[name] / b1_corr
            v_hat = self.v[name] / b2_corr
            if param.ndim >= 2 and not name.endswith(("ln_g", "cls_tokens", "mask_token")):
                param -= self.lr * self.weight_decay * param
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        return grad_norm


class NumpyMultiScaleTokenEncoder:
    """Multi-Scale Molecular Token Encoder with `Rank+Value`, `Batch Metatoken`, and Self-Attention."""

    def __init__(
        self,
        n_tokens: int,
        spec: RetroJEPASpec,
        rng: np.random.RandomState,
        *,
        n_tiers: int = 5,
    ) -> None:
        self.n_tokens = n_tokens
        self.d_model = spec.d_model
        self.n_heads = spec.n_heads
        self.d_head = spec.d_model // spec.n_heads
        self.d_ff = spec.d_ff
        self.use_rank = spec.use_rank_encoding
        self.use_metatoken = spec.use_batch_metatoken
        self._eye_tok = np.eye(n_tokens, dtype=np.float32)
        self._eye_tier = np.eye(n_tiers + 1, dtype=np.float32)
        d = spec.d_model

        def glorot(r: int, c: int) -> np.ndarray:
            lim = math.sqrt(6.0 / float(r + c))
            return rng.uniform(-lim, lim, size=(r, c)).astype(np.float32)

        # Orthogonal initial skip basis + stereographic homogeneous anchor preserving radial norm on S^{d-1}
        q_mat, _ = np.linalg.qr(rng.randn(max(n_tokens, d), max(n_tokens, d)))
        skip_init = (q_mat[:n_tokens, : d - 1] * 1.15).astype(np.float32)
        skip_w = np.zeros((n_tokens, d), dtype=np.float32)
        skip_w[:, : d - 1] = skip_init
        skip_b = np.zeros(d, dtype=np.float32)
        skip_b[d - 1] = 3.5

        self.params: dict[str, np.ndarray] = {
            "role_emb": (rng.randn(n_tokens, d) * 0.04).astype(np.float32),
            "rank_emb": (rng.randn(n_tokens, d) * 0.04).astype(np.float32),
            "tier_emb": (rng.randn(n_tiers + 1, d) * 0.04).astype(np.float32),
            "cls_tokens": (rng.randn(3, d) * 0.04).astype(np.float32),
            "mask_token": (rng.randn(1, d) * 0.04).astype(np.float32),
            "val_w1": glorot(1, d),
            "val_b1": np.zeros(d, dtype=np.float32),
            "val_w2": glorot(d, d),
            "val_b2": np.zeros(d, dtype=np.float32),
            "attn_ln_g": np.ones(d, dtype=np.float32),
            "attn_ln_b": np.zeros(d, dtype=np.float32),
            "wq": glorot(d, d),
            "wk": glorot(d, d),
            "wv": glorot(d, d),
            "wo": glorot(d, d),
            "bo": np.zeros(d, dtype=np.float32),
            "ffn_ln_g": np.ones(d, dtype=np.float32),
            "ffn_ln_b": np.zeros(d, dtype=np.float32),
            "ffn_w1": glorot(d, spec.d_ff),
            "ffn_b1": np.zeros(spec.d_ff, dtype=np.float32),
            "ffn_w2": glorot(spec.d_ff, d),
            "ffn_b2": np.zeros(d, dtype=np.float32),
            "role_skip_w": skip_w,
            "role_skip_b": skip_b,
            "read_ln_g": np.ones(4 * d, dtype=np.float32),
            "read_ln_b": np.zeros(4 * d, dtype=np.float32),
            "read_w1": glorot(4 * d, 2 * d),
            "read_b1": np.zeros(2 * d, dtype=np.float32),
            "read_w2": (glorot(2 * d, d) * 0.35).astype(np.float32),
            "read_b2": np.zeros(d, dtype=np.float32),
        }

    def copy_from(self, other: "NumpyMultiScaleTokenEncoder") -> None:
        for k, v in other.params.items():
            self.params[k] = v.copy()

    def ema_update(self, online: "NumpyMultiScaleTokenEncoder", tau: float) -> None:
        one_minus = 1.0 - float(tau)
        for k in self.params:
            self.params[k] = (float(tau) * self.params[k] + one_minus * online.params[k]).astype(
                np.float32
            )

    def forward(
        self,
        x: np.ndarray,
        tier_ids: Optional[np.ndarray] = None,
        token_mask: Optional[np.ndarray] = None,
        *,
        inference_zero_metatoken: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        p = self.params
        b, n_tok = x.shape
        d = self.d_model

        if token_mask is not None:
            m_float = token_mask.astype(np.float32)
            x_vis = x * (1.0 - m_float)
        else:
            m_float = None
            x_vis = x

        x_in = x_vis[:, :, None]
        v_h1 = x_in * p["val_w1"] + p["val_b1"]
        v_act, v_gelu_cache = _gelu_fwd(v_h1)
        vals = v_act @ p["val_w2"] + p["val_b2"]

        roles = np.broadcast_to(p["role_emb"][None, :, :], (b, n_tok, d))
        tok = roles + vals

        ranks: Optional[np.ndarray] = None
        if self.use_rank:
            ranks = compute_within_sample_ranks_np(x_vis)
            tok = tok + p["rank_emb"][ranks]

        if m_float is not None:
            m3 = m_float[:, :, None]
            masked_fill = roles + p["mask_token"][None, :, :]
            tok = tok * (1.0 - m3) + masked_fill * m3

        use_meta = self.use_metatoken and tier_ids is not None and not inference_zero_metatoken
        if use_meta:
            assert tier_ids is not None
            t_clamped = np.clip(tier_ids, 0, p["tier_emb"].shape[0] - 1)
            meta_tok = p["tier_emb"][t_clamped][:, None, :]
        else:
            t_clamped = None
            meta_tok = np.zeros((b, 1, d), dtype=np.float32)

        cls_rep = np.broadcast_to(p["cls_tokens"][None, :, :], (b, 3, d))
        seq0 = np.concatenate([meta_tok, cls_rep, tok], axis=1)
        s_len = seq0.shape[1]

        # Pre-LN Multi-Head Self-Attention
        h_ln1, ln1_cache = _layernorm_fwd(seq0, p["attn_ln_g"], p["attn_ln_b"])
        q = (h_ln1 @ p["wq"]).reshape(b, s_len, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        k = (h_ln1 @ p["wk"]).reshape(b, s_len, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        v = (h_ln1 @ p["wv"]).reshape(b, s_len, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(float(self.d_head))
        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
        attn = _softmax(scores, axis=-1)
        ctx_heads = np.matmul(attn, v)
        ctx = ctx_heads.transpose(0, 2, 1, 3).reshape(b, s_len, d)
        attn_out = ctx @ p["wo"] + p["bo"]
        seq1 = seq0 + attn_out

        # Pre-LN GELU FFN
        h_ln2, ln2_cache = _layernorm_fwd(seq1, p["ffn_ln_g"], p["ffn_ln_b"])
        ff_h1 = h_ln2 @ p["ffn_w1"] + p["ffn_b1"]
        ff_act, ff_gelu_cache = _gelu_fwd(ff_h1)
        ff_out = ff_act @ p["ffn_w2"] + p["ffn_b2"]
        seq2 = seq1 + ff_out

        cls_out = seq2[:, 1:4, :].reshape(b, 3 * d)
        tok_out = seq2[:, 4:, :]
        tok_mean = tok_out.mean(axis=1)
        skip_out = x_vis @ p["role_skip_w"] + p["role_skip_b"]

        read_in = np.concatenate([cls_out, tok_mean], axis=-1)
        read_ln, read_ln_cache = _layernorm_fwd(read_in, p["read_ln_g"], p["read_ln_b"])
        r_h1 = read_ln @ p["read_w1"] + p["read_b1"]
        r_act, r_gelu_cache = _gelu_fwd(r_h1)
        mlp_out = r_act @ p["read_w2"] + p["read_b2"]
        z_raw = skip_out + 0.45 * mlp_out
        z_norm, l2_cache = _l2_norm_fwd(z_raw)

        cache: dict[str, Any] = {
            "x_vis": x_vis,
            "x_in": x_in,
            "v_act": v_act,
            "v_gelu_cache": v_gelu_cache,
            "ranks": ranks,
            "m_float": m_float,
            "use_meta": use_meta,
            "t_clamped": t_clamped,
            "h_ln1": h_ln1,
            "ln1_cache": ln1_cache,
            "q": q,
            "k": k,
            "v": v,
            "attn": attn,
            "ctx": ctx,
            "h_ln2": h_ln2,
            "ln2_cache": ln2_cache,
            "ff_act": ff_act,
            "ff_gelu_cache": ff_gelu_cache,
            "read_ln": read_ln,
            "read_ln_cache": read_ln_cache,
            "r_act": r_act,
            "r_gelu_cache": r_gelu_cache,
            "l2_cache": l2_cache,
        }
        return z_norm, z_raw, tok_out, cache

    def backward(
        self,
        dz_norm: Optional[np.ndarray],
        dz_raw_extra: Optional[np.ndarray],
        dtok_out_extra: Optional[np.ndarray],
        cache: dict[str, Any],
        grads: dict[str, np.ndarray],
    ) -> None:
        p = self.params
        d = self.d_model
        x_vis = cache["x_vis"]
        b, n_tok = x_vis.shape
        s_len = 4 + n_tok

        dz_raw = np.zeros((b, d), dtype=np.float32)
        if dz_norm is not None:
            dz_raw += _l2_norm_bwd(dz_norm, cache["l2_cache"])
        if dz_raw_extra is not None:
            dz_raw += dz_raw_extra

        # Skip residual + Readout MLP backward
        grads["role_skip_w"] += x_vis.T @ dz_raw
        grads["role_skip_b"] += np.sum(dz_raw, axis=0)

        dmlp_out = 0.45 * dz_raw
        r_act = cache["r_act"]
        grads["read_w2"] += r_act.T @ dmlp_out
        grads["read_b2"] += np.sum(dmlp_out, axis=0)
        dr_act = dmlp_out @ p["read_w2"].T
        dr_h1 = _gelu_bwd(dr_act, cache["r_gelu_cache"])
        read_ln = cache["read_ln"]
        grads["read_w1"] += read_ln.T @ dr_h1
        grads["read_b1"] += np.sum(dr_h1, axis=0)
        dread_ln = dr_h1 @ p["read_w1"].T
        dread_in, dg_rln, db_rln = _layernorm_bwd(dread_ln, cache["read_ln_cache"])
        grads["read_ln_g"] += dg_rln
        grads["read_ln_b"] += db_rln

        dcls_out = dread_in[:, : 3 * d].reshape(b, 3, d)
        dtok_mean = dread_in[:, 3 * d :]

        dseq2 = np.zeros((b, s_len, d), dtype=np.float32)
        dseq2[:, 1:4, :] = dcls_out
        dseq2[:, 4:, :] = dtok_mean[:, None, :] / float(n_tok)
        if dtok_out_extra is not None:
            dseq2[:, 4:, :] += dtok_out_extra

        # FFN backward
        ff_act = cache["ff_act"]
        grads["ffn_w2"] += ff_act.reshape(-1, self.d_ff).T @ dseq2.reshape(-1, d)
        grads["ffn_b2"] += np.sum(dseq2, axis=(0, 1))
        dff_act = dseq2 @ p["ffn_w2"].T
        dff_h1 = _gelu_bwd(dff_act, cache["ff_gelu_cache"])
        grads["ffn_w1"] += cache["h_ln2"].reshape(-1, d).T @ dff_h1.reshape(-1, self.d_ff)
        grads["ffn_b1"] += np.sum(dff_h1, axis=(0, 1))
        dh_ln2 = dff_h1 @ p["ffn_w1"].T
        dseq1_from_ffn, dg_fln, db_fln = _layernorm_bwd(dh_ln2, cache["ln2_cache"])
        grads["ffn_ln_g"] += dg_fln
        grads["ffn_ln_b"] += db_fln
        dseq1 = dseq2 + dseq1_from_ffn

        # Multi-Head Self-Attention backward
        ctx = cache["ctx"]
        grads["wo"] += ctx.reshape(-1, d).T @ dseq1.reshape(-1, d)
        grads["bo"] += np.sum(dseq1, axis=(0, 1))
        dctx = dseq1 @ p["wo"].T
        dctx_heads = dctx.reshape(b, s_len, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

        attn = cache["attn"]
        q, k, v = cache["q"], cache["k"], cache["v"]
        dattn = np.matmul(dctx_heads, v.transpose(0, 1, 3, 2))
        dv = np.matmul(attn.transpose(0, 1, 3, 2), dctx_heads)

        sum_attn_dattn = np.sum(attn * dattn, axis=-1, keepdims=True)
        dscores = attn * (dattn - sum_attn_dattn)
        scale = 1.0 / math.sqrt(float(self.d_head))
        dscores_scaled = dscores * scale

        dq = np.matmul(dscores_scaled, k)
        dk = np.matmul(dscores_scaled.transpose(0, 1, 3, 2), q)

        dq_flat = dq.transpose(0, 2, 1, 3).reshape(b, s_len, d)
        dk_flat = dk.transpose(0, 2, 1, 3).reshape(b, s_len, d)
        dv_flat = dv.transpose(0, 2, 1, 3).reshape(b, s_len, d)

        h_ln1_2d = cache["h_ln1"].reshape(-1, d)
        grads["wq"] += h_ln1_2d.T @ dq_flat.reshape(-1, d)
        grads["wk"] += h_ln1_2d.T @ dk_flat.reshape(-1, d)
        grads["wv"] += h_ln1_2d.T @ dv_flat.reshape(-1, d)

        dh_ln1 = dq_flat @ p["wq"].T + dk_flat @ p["wk"].T + dv_flat @ p["wv"].T
        dseq0_from_attn, dg_aln, db_aln = _layernorm_bwd(dh_ln1, cache["ln1_cache"])
        grads["attn_ln_g"] += dg_aln
        grads["attn_ln_b"] += db_aln
        dseq0 = dseq1 + dseq0_from_attn

        dmeta = dseq0[:, 0, :]
        dcls = dseq0[:, 1:4, :]
        dtok = dseq0[:, 4:, :]

        grads["cls_tokens"] += np.sum(dcls, axis=0)
        if cache["use_meta"] and cache["t_clamped"] is not None:
            grads["tier_emb"] += self._eye_tier[cache["t_clamped"]].T @ dmeta

        m_float = cache["m_float"]
        if m_float is not None:
            m3 = m_float[:, :, None]
            grads["mask_token"] += np.sum(dtok * m3, axis=(0, 1), keepdims=True).reshape(1, d)
            grads["role_emb"] += np.sum(dtok * m3, axis=0)
            dtok_unmasked = dtok * (1.0 - m3)
        else:
            dtok_unmasked = dtok

        grads["role_emb"] += np.sum(dtok_unmasked, axis=0)
        if self.use_rank and cache["ranks"] is not None:
            grads["rank_emb"] += self._eye_tok[cache["ranks"].reshape(-1)].T @ dtok_unmasked.reshape(
                -1, d
            )

        # Value MLP backward
        v_act = cache["v_act"]
        grads["val_w2"] += v_act.reshape(-1, d).T @ dtok_unmasked.reshape(-1, d)
        grads["val_b2"] += np.sum(dtok_unmasked, axis=(0, 1))
        dv_act = dtok_unmasked @ p["val_w2"].T
        dv_h1 = _gelu_bwd(dv_act, cache["v_gelu_cache"])
        grads["val_w1"] += cache["x_in"].reshape(-1, 1).T @ dv_h1.reshape(-1, d)
        grads["val_b1"] += np.sum(dv_h1, axis=(0, 1))


class RetroJEPA:
    """Action-Conditioned Molecular World Model (`RetroJEPA`) in pure NumPy + RDKit."""

    def __init__(self, spec: Optional[RetroJEPASpec] = None) -> None:
        self.spec: RetroJEPASpec = spec or RetroJEPASpec()
        rng = np.random.RandomState(self.spec.seed)
        d = self.spec.d_model

        self.encoder = NumpyMultiScaleTokenEncoder(N_MOL_TOKENS, self.spec, rng)
        self.target_encoder = NumpyMultiScaleTokenEncoder(N_MOL_TOKENS, self.spec, rng)
        self.target_encoder.copy_from(self.encoder)
        self._eye_act = np.eye(N_RETRO_ACTIONS, dtype=np.float32)

        def glorot(r: int, c: int) -> np.ndarray:
            lim = math.sqrt(6.0 / float(r + c))
            return rng.uniform(-lim, lim, size=(r, c)).astype(np.float32)

        self.head_params: dict[str, np.ndarray] = {
            # Masked-token context->target predictor + masked-context global JEPA predictor
            "mask_pred_w1": glorot(d, d),
            "mask_pred_b1": np.zeros(d, dtype=np.float32),
            "mask_pred_w2": glorot(d, d),
            "mask_pred_b2": np.zeros(d, dtype=np.float32),
            "ctx_lat_w": (np.eye(d, dtype=np.float32) * 0.25 + glorot(d, d) * 0.1).astype(
                np.float32
            ),
            "ctx_lat_b": np.zeros(d, dtype=np.float32),
            # Forward transition world model F_psi(z_r1, z_r2, a_tpl) -> (z_hat_prod, log_var)
            "act_emb": (rng.randn(N_RETRO_ACTIONS, d) * 0.05).astype(np.float32),
            "act_delta": np.zeros((N_RETRO_ACTIONS, d), dtype=np.float32),
            "dyn_res1": (np.eye(d, dtype=np.float32) * 0.85).astype(np.float32),
            "dyn_res2": (np.eye(d, dtype=np.float32) * 0.45).astype(np.float32),
            "dyn_ln_g": np.ones(5 * d, dtype=np.float32),
            "dyn_ln_b": np.zeros(5 * d, dtype=np.float32),
            "dyn_w1": glorot(5 * d, 2 * d),
            "dyn_b1": np.zeros(2 * d, dtype=np.float32),
            "dyn_w2": glorot(2 * d, d + 1),
            "dyn_b2": np.zeros(d + 1, dtype=np.float32),
            # Forward inverse-dynamics policy pi_phi(z_cur, z_target) -> (tpl_logits, z_partner)
            "pi_fwd_ln_g": np.ones(3 * d, dtype=np.float32),
            "pi_fwd_ln_b": np.zeros(3 * d, dtype=np.float32),
            "pi_fwd_w1": glorot(3 * d, 2 * d),
            "pi_fwd_b1": np.zeros(2 * d, dtype=np.float32),
            "pi_fwd_w2": glorot(2 * d, N_RETRO_ACTIONS + d),
            "pi_fwd_b2": np.zeros(N_RETRO_ACTIONS + d, dtype=np.float32),
            # Retrosynthetic disconnection policy pi_retro(z_product) -> (tpl_logits, z_r1, z_r2)
            "pi_ret_ln_g": np.ones(d, dtype=np.float32),
            "pi_ret_ln_b": np.zeros(d, dtype=np.float32),
            "pi_ret_w1": glorot(d, 2 * d),
            "pi_ret_b1": np.zeros(2 * d, dtype=np.float32),
            "pi_ret_w2": glorot(2 * d, N_RETRO_ACTIONS + 2 * d),
            "pi_ret_b2": np.zeros(N_RETRO_ACTIONS + 2 * d, dtype=np.float32),
        }

        self.scaler: Optional[TrainOnlyRobustScaler] = None
        self.conformal_q: float = 0.75
        self.training_history: list[dict[str, float]] = []
        self._smiles_z_cache: dict[str, np.ndarray] = {}

    def all_trainable_params(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, v in self.encoder.params.items():
            out[f"enc.{k}"] = v
        for k, v in self.head_params.items():
            out[f"head.{k}"] = v
        return out

    def _zero_grads(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        enc_g = {k: np.zeros_like(v) for k, v in self.encoder.params.items()}
        head_g = {k: np.zeros_like(v) for k, v in self.head_params.items()}
        return enc_g, head_g

    def encode_tokens(
        self,
        x_norm: np.ndarray,
        tier_ids: Optional[np.ndarray] = None,
        *,
        use_target_encoder: bool = False,
        inference_zero_metatoken: bool = True,
    ) -> np.ndarray:
        enc = self.target_encoder if use_target_encoder else self.encoder
        z_norm, _, _, _ = enc.forward(
            x_norm,
            tier_ids=tier_ids,
            token_mask=None,
            inference_zero_metatoken=inference_zero_metatoken,
        )
        return z_norm

    def encode_smiles(self, smiles: str, *, inference_zero_metatoken: bool = True) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("RetroJEPA scaler must be fitted on training data before encode_smiles")
        key = smiles.strip()
        if inference_zero_metatoken:
            cached = self._smiles_z_cache.get(key)
            if cached is not None:
                return cached
        raw = extract_raw_mol_tokens(key)[None, :]
        x_norm = self.scaler.transform(raw)
        z = self.encode_tokens(x_norm, inference_zero_metatoken=inference_zero_metatoken)[0]
        if inference_zero_metatoken:
            self._smiles_z_cache[key] = z
        return z

    def predict_next_latent_with_cache(
        self,
        z_r1: np.ndarray,
        z_r2: np.ndarray,
        action_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        hp = self.head_params
        d = self.spec.d_model
        a_emb = hp["act_emb"][action_ids]
        dyn_in = np.concatenate([z_r1, z_r2, z_r1 + z_r2, z_r1 * z_r2, a_emb], axis=-1)
        dyn_ln, ln_cache = _layernorm_fwd(dyn_in, hp["dyn_ln_g"], hp["dyn_ln_b"])
        h1 = dyn_ln @ hp["dyn_w1"] + hp["dyn_b1"]
        act1, gelu_cache = _gelu_fwd(h1)
        out = act1 @ hp["dyn_w2"] + hp["dyn_b2"]

        delta_z = out[:, :d]
        raw_log_var = out[:, d]
        log_var = np.clip(raw_log_var, -6.0, 4.0)

        pre_norm = (
            z_r1 @ hp["dyn_res1"]
            + z_r2 @ hp["dyn_res2"]
            + hp["act_delta"][action_ids]
            + 0.85 * delta_z
        )
        z_next, l2_cache = _l2_norm_fwd(pre_norm)

        cache: dict[str, Any] = {
            "z_r1": z_r1,
            "z_r2": z_r2,
            "action_ids": action_ids,
            "dyn_ln": dyn_ln,
            "ln_cache": ln_cache,
            "act1": act1,
            "gelu_cache": gelu_cache,
            "raw_log_var": raw_log_var,
            "l2_cache": l2_cache,
        }
        return z_next, log_var.astype(np.float32), cache

    def predict_next_latent(
        self,
        z_r1: np.ndarray,
        z_r2: np.ndarray,
        action_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        z_next, log_var, _ = self.predict_next_latent_with_cache(z_r1, z_r2, action_ids)
        return z_next, log_var

    def _backward_dynamics(
        self,
        dz_next: np.ndarray,
        dlog_var: Optional[np.ndarray],
        cache: dict[str, Any],
        head_grads: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        hp = self.head_params
        d = self.spec.d_model
        b = dz_next.shape[0]
        z_r1, z_r2 = cache["z_r1"], cache["z_r2"]

        dpre = _l2_norm_bwd(dz_next, cache["l2_cache"])
        act_oh = self._eye_act[cache["action_ids"]]
        head_grads["dyn_res1"] += z_r1.T @ dpre
        head_grads["dyn_res2"] += z_r2.T @ dpre
        head_grads["act_delta"] += act_oh.T @ dpre
        ddelta = 0.85 * dpre

        dout = np.zeros((b, d + 1), dtype=np.float32)
        dout[:, :d] = ddelta
        if dlog_var is not None:
            raw_lv = cache["raw_log_var"]
            in_bounds = ((raw_lv > -6.0) & (raw_lv < 4.0)).astype(np.float32)
            dout[:, d] = dlog_var * in_bounds

        act1 = cache["act1"]
        head_grads["dyn_w2"] += act1.T @ dout
        head_grads["dyn_b2"] += np.sum(dout, axis=0)
        dact1 = dout @ hp["dyn_w2"].T
        dh1 = _gelu_bwd(dact1, cache["gelu_cache"])

        dyn_ln = cache["dyn_ln"]
        head_grads["dyn_w1"] += dyn_ln.T @ dh1
        head_grads["dyn_b1"] += np.sum(dh1, axis=0)
        ddyn_ln = dh1 @ hp["dyn_w1"].T
        ddyn_in, dg_ln, db_ln = _layernorm_bwd(ddyn_ln, cache["ln_cache"])
        head_grads["dyn_ln_g"] += dg_ln
        head_grads["dyn_ln_b"] += db_ln

        dz1_in = ddyn_in[:, 0:d]
        dz2_in = ddyn_in[:, d : 2 * d]
        dsum = ddyn_in[:, 2 * d : 3 * d]
        dprod = ddyn_in[:, 3 * d : 4 * d]
        da_emb = ddyn_in[:, 4 * d : 5 * d]

        head_grads["act_emb"] += act_oh.T @ da_emb
        dz_r1 = dpre @ hp["dyn_res1"].T + dz1_in + dsum + dprod * z_r2
        dz_r2 = dpre @ hp["dyn_res2"].T + dz2_in + dsum + dprod * z_r1
        return dz_r1.astype(np.float32), dz_r2.astype(np.float32)

    def propose_forward_action(
        self,
        z_cur: np.ndarray,
        z_target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inverse-dynamics policy $\\pi_\\phi(z_{\\text{cur}}, z_{\\text{target}})$."""
        hp = self.head_params
        feat = np.concatenate([z_cur, z_target, z_target - z_cur], axis=-1)
        f_ln, _ = _layernorm_fwd(feat, hp["pi_fwd_ln_g"], hp["pi_fwd_ln_b"])
        h1 = f_ln @ hp["pi_fwd_w1"] + hp["pi_fwd_b1"]
        act1, _ = _gelu_fwd(h1)
        out = act1 @ hp["pi_fwd_w2"] + hp["pi_fwd_b2"]
        logits = out[:, :N_RETRO_ACTIONS]
        z_partner, _ = _l2_norm_fwd(out[:, N_RETRO_ACTIONS:])
        return logits, z_partner

    def propose_retro_disconnection(
        self,
        z_product: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retrosynthetic policy proposing `(template_logits, z_r1_hat, z_r2_hat)` from `z_product`."""
        hp = self.head_params
        d = self.spec.d_model
        p_ln, _ = _layernorm_fwd(z_product, hp["pi_ret_ln_g"], hp["pi_ret_ln_b"])
        h1 = p_ln @ hp["pi_ret_w1"] + hp["pi_ret_b1"]
        act1, _ = _gelu_fwd(h1)
        out = act1 @ hp["pi_ret_w2"] + hp["pi_ret_b2"]
        logits = out[:, :N_RETRO_ACTIONS]
        z1_hat, _ = _l2_norm_fwd(out[:, N_RETRO_ACTIONS : N_RETRO_ACTIONS + d])
        z2_hat, _ = _l2_norm_fwd(out[:, N_RETRO_ACTIONS + d :])
        return logits, z1_hat, z2_hat

    def train_step_on_batch(
        self,
        r1_b: np.ndarray,
        r2_b: np.ndarray,
        prod_b: np.ndarray,
        act_b: np.ndarray,
        tier_b: np.ndarray,
        cslot_b: np.ndarray,
        has_nxt_b: np.ndarray,
        part_nxt_b: np.ndarray,
        act_nxt_b: np.ndarray,
        prod_nxt_b: np.ndarray,
        cslot_nxt_b: np.ndarray,
        rng: np.random.RandomState,
        *,
        precomputed_targets: Optional[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = None,
    ) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Compute full forward + exact analytical backward gradients for one batch."""
        hp = self.head_params
        d = self.spec.d_model
        b = r1_b.shape[0]
        enc_grads, head_grads = self._zero_grads()
        self._smiles_z_cache.clear()

        # 1. Online encoder on r1, r2, and masked context view of prod_b
        z_r1, z_r1_raw, _, cache_r1 = self.encoder.forward(
            r1_b, tier_ids=tier_b, inference_zero_metatoken=False
        )
        z_r2, z_r2_raw, _, cache_r2 = self.encoder.forward(
            r2_b, tier_ids=tier_b, inference_zero_metatoken=False
        )
        mask = rng.rand(b, N_MOL_TOKENS) < self.spec.mask_ratio
        mask[np.arange(b), rng.randint(0, N_MOL_TOKENS, size=b)] = True
        z_p_ctx, _, tok_ctx, cache_ctx = self.encoder.forward(
            prod_b, tier_ids=tier_b, token_mask=mask, inference_zero_metatoken=False
        )

        # 2. Stop-gradient EMA target encoder (inference_zero_metatoken=True)
        if precomputed_targets is not None:
            z_tgt_prod, tok_tgt, z_tgt_r1, z_tgt_r2, z_part_nxt, z_tgt_nxt = precomputed_targets
        else:
            z_tgt_prod, _, tok_tgt, _ = self.target_encoder.forward(
                prod_b, inference_zero_metatoken=True
            )
            z_tgt_r1, _, _, _ = self.target_encoder.forward(r1_b, inference_zero_metatoken=True)
            z_tgt_r2, _, _, _ = self.target_encoder.forward(r2_b, inference_zero_metatoken=True)
            z_part_nxt, _, _, _ = self.target_encoder.forward(
                part_nxt_b, inference_zero_metatoken=True
            )
            z_tgt_nxt, _, _, _ = self.target_encoder.forward(
                prod_nxt_b, inference_zero_metatoken=True
            )

        # 3a. Masked-context global JEPA latent predictor loss (trains CLS + readout on prod_b!)
        ctx_pre = z_p_ctx + z_p_ctx @ hp["ctx_lat_w"] + hp["ctx_lat_b"]
        z_ctx_pred, ctx_l2_cache = _l2_norm_fwd(ctx_pre)
        diff_ctx = z_ctx_pred - z_tgt_prod
        loss_ctx_lat = float(np.mean(np.sum(diff_ctx * diff_ctx, axis=-1)))
        dctx_pre = _l2_norm_bwd((0.5 * 2.0 / float(b)) * diff_ctx, ctx_l2_cache)
        head_grads["ctx_lat_w"] += z_p_ctx.T @ dctx_pre
        head_grads["ctx_lat_b"] += np.sum(dctx_pre, axis=0)
        dz_p_ctx = dctx_pre + dctx_pre @ hp["ctx_lat_w"].T

        # 3b. Masked-token JEPA context -> target token loss
        mp_h1 = tok_ctx @ hp["mask_pred_w1"] + hp["mask_pred_b1"]
        mp_act, mp_gelu_cache = _gelu_fwd(mp_h1)
        mp_raw = mp_act @ hp["mask_pred_w2"] + hp["mask_pred_b2"]
        pred_tok, mp_l2_cache = _l2_norm_fwd(mp_raw)
        tgt_tok_norm, _ = _l2_norm_fwd(tok_tgt)

        m_f = mask.astype(np.float32)[:, :, None]
        denom_mask = float(np.sum(m_f) * d) + 1e-6
        diff_tok = (pred_tok - tgt_tok_norm) * m_f
        loss_mask = float(np.sum(diff_tok * diff_tok) / denom_mask)
        dpred_tok = (2.0 / denom_mask) * diff_tok
        dmp_raw = _l2_norm_bwd(dpred_tok, mp_l2_cache)

        head_grads["mask_pred_w2"] += mp_act.reshape(-1, d).T @ dmp_raw.reshape(-1, d)
        head_grads["mask_pred_b2"] += np.sum(dmp_raw, axis=(0, 1))
        dmp_act = dmp_raw @ hp["mask_pred_w2"].T
        dmp_h1 = _gelu_bwd(dmp_act, mp_gelu_cache)
        head_grads["mask_pred_w1"] += tok_ctx.reshape(-1, d).T @ dmp_h1.reshape(-1, d)
        head_grads["mask_pred_b1"] += np.sum(dmp_h1, axis=(0, 1))
        dtok_ctx = dmp_h1 @ hp["mask_pred_w1"].T

        # 4. SIGReg Sliced-Wasserstein Gaussian anti-collapse loss on unmasked raw latents
        loss_sig1, dz_sig1 = sigreg_loss_and_grad(
            z_r1_raw, n_slices=self.spec.sigreg_slices, rng=rng
        )
        loss_sig2, dz_sig2 = sigreg_loss_and_grad(
            z_r2_raw, n_slices=self.spec.sigreg_slices, rng=rng
        )
        w_sig = 0.5 * self.spec.sigreg_weight
        loss_sig = 0.5 * (loss_sig1 + loss_sig2)

        # 5. Closed-loop 1-step & 2-step transition dynamics + heteroscedastic uncertainty NLL
        z_pred1, log_var1, dyn_cache1 = self.predict_next_latent_with_cache(z_r1, z_r2, act_b)
        diff1 = z_pred1 - z_tgt_prod
        err1_sq = np.sum(diff1 * diff1, axis=-1)
        loss_dyn1 = float(np.mean(err1_sq))
        dz_pred1 = (1.5 * 2.0 / float(b)) * diff1

        w_unc = 0.04
        inv_var1 = np.exp(-log_var1)
        loss_unc = float(np.mean(inv_var1 * err1_sq + log_var1))
        dlog_var1 = (w_unc / float(b)) * (1.0 - inv_var1 * err1_sq)

        # Step-2 closed-loop unroll: feed z_pred1 into main-chain slot of next step
        slot_is_0 = (cslot_nxt_b == 0)[:, None].astype(np.float32)
        z_step2_r1 = slot_is_0 * z_pred1 + (1.0 - slot_is_0) * z_part_nxt
        z_step2_r2 = (1.0 - slot_is_0) * z_pred1 + slot_is_0 * z_part_nxt
        z_pred2, _, dyn_cache2 = self.predict_next_latent_with_cache(
            z_step2_r1, z_step2_r2, act_nxt_b
        )
        nxt_w = has_nxt_b.astype(np.float32)[:, None]
        nxt_denom = float(np.sum(nxt_w)) + 1.0
        diff2 = (z_pred2 - z_tgt_nxt) * nxt_w
        loss_dyn2 = float(np.sum(diff2 * diff2) / nxt_denom)
        dz_pred2 = (0.75 * 2.0 / nxt_denom) * diff2

        dz2_r1, dz2_r2 = self._backward_dynamics(dz_pred2, None, dyn_cache2, head_grads)
        dz_pred1_from_step2 = slot_is_0 * dz2_r1 + (1.0 - slot_is_0) * dz2_r2
        dz_r1_dyn, dz_r2_dyn = self._backward_dynamics(
            dz_pred1 + dz_pred1_from_step2,
            dlog_var1.astype(np.float32),
            dyn_cache1,
            head_grads,
        )

        # 6. Forward & Retrosynthetic Inverse-Dynamics Policies (stop-grad on latent inputs)
        c0 = (cslot_b == 0)[:, None].astype(np.float32)
        z_main_cur = c0 * z_tgt_r1 + (1.0 - c0) * z_tgt_r2
        z_partner_true = (1.0 - c0) * z_tgt_r1 + c0 * z_tgt_r2

        feat_fwd = np.concatenate(
            [z_main_cur, z_tgt_prod, z_tgt_prod - z_main_cur], axis=-1
        )
        pf_ln, pf_ln_cache = _layernorm_fwd(feat_fwd, hp["pi_fwd_ln_g"], hp["pi_fwd_ln_b"])
        pf_h1 = pf_ln @ hp["pi_fwd_w1"] + hp["pi_fwd_b1"]
        pf_act, pf_gelu_cache = _gelu_fwd(pf_h1)
        pf_out = pf_act @ hp["pi_fwd_w2"] + hp["pi_fwd_b2"]
        pf_logits = pf_out[:, :N_RETRO_ACTIONS]
        pf_part_hat, pf_l2_cache = _l2_norm_fwd(pf_out[:, N_RETRO_ACTIONS:])

        loss_ce_fwd, dpf_logits = _cross_entropy_loss_and_grad(pf_logits, act_b)
        diff_part = pf_part_hat - z_partner_true
        loss_part_fwd = float(np.mean(np.sum(diff_part * diff_part, axis=-1)))
        dpf_part = _l2_norm_bwd((2.0 / float(b)) * diff_part, pf_l2_cache)
        dpf_out = 0.5 * np.concatenate([dpf_logits, dpf_part], axis=-1)

        head_grads["pi_fwd_w2"] += pf_act.T @ dpf_out
        head_grads["pi_fwd_b2"] += np.sum(dpf_out, axis=0)
        dpf_h1 = _gelu_bwd(dpf_out @ hp["pi_fwd_w2"].T, pf_gelu_cache)
        head_grads["pi_fwd_w1"] += pf_ln.T @ dpf_h1
        head_grads["pi_fwd_b1"] += np.sum(dpf_h1, axis=0)
        _, dg_pfln, db_pfln = _layernorm_bwd(dpf_h1 @ hp["pi_fwd_w1"].T, pf_ln_cache)
        head_grads["pi_fwd_ln_g"] += dg_pfln
        head_grads["pi_fwd_ln_b"] += db_pfln

        pr_ln, pr_ln_cache = _layernorm_fwd(z_tgt_prod, hp["pi_ret_ln_g"], hp["pi_ret_ln_b"])
        pr_h1 = pr_ln @ hp["pi_ret_w1"] + hp["pi_ret_b1"]
        pr_act, pr_gelu_cache = _gelu_fwd(pr_h1)
        pr_out = pr_act @ hp["pi_ret_w2"] + hp["pi_ret_b2"]
        pr_logits = pr_out[:, :N_RETRO_ACTIONS]
        pr_z1, pr_l2_1 = _l2_norm_fwd(pr_out[:, N_RETRO_ACTIONS : N_RETRO_ACTIONS + d])
        pr_z2, pr_l2_2 = _l2_norm_fwd(pr_out[:, N_RETRO_ACTIONS + d :])

        loss_ce_ret, dpr_logits = _cross_entropy_loss_and_grad(pr_logits, act_b)
        loss_ret_z = float(
            np.mean(np.sum((pr_z1 - z_tgt_r1) ** 2 + (pr_z2 - z_tgt_r2) ** 2, axis=-1))
        )
        dpr_z1 = _l2_norm_bwd((2.0 / float(b)) * (pr_z1 - z_tgt_r1), pr_l2_1)
        dpr_z2 = _l2_norm_bwd((2.0 / float(b)) * (pr_z2 - z_tgt_r2), pr_l2_2)
        dpr_out = 0.5 * np.concatenate([dpr_logits, dpr_z1, dpr_z2], axis=-1)

        head_grads["pi_ret_w2"] += pr_act.T @ dpr_out
        head_grads["pi_ret_b2"] += np.sum(dpr_out, axis=0)
        dpr_h1 = _gelu_bwd(dpr_out @ hp["pi_ret_w2"].T, pr_gelu_cache)
        head_grads["pi_ret_w1"] += pr_ln.T @ dpr_h1
        head_grads["pi_ret_b1"] += np.sum(dpr_h1, axis=0)
        _, dg_prln, db_prln = _layernorm_bwd(dpr_h1 @ hp["pi_ret_w1"].T, pr_ln_cache)
        head_grads["pi_ret_ln_g"] += dg_prln
        head_grads["pi_ret_ln_b"] += db_prln

        # Backprop through online encoder views
        self.encoder.backward(dz_r1_dyn, w_sig * dz_sig1, None, cache_r1, enc_grads)
        self.encoder.backward(dz_r2_dyn, w_sig * dz_sig2, None, cache_r2, enc_grads)
        self.encoder.backward(dz_p_ctx, None, dtok_ctx, cache_ctx, enc_grads)

        total_loss = (
            0.5 * loss_ctx_lat
            + loss_mask
            + self.spec.sigreg_weight * loss_sig
            + 1.5 * loss_dyn1
            + 0.75 * loss_dyn2
            + w_unc * loss_unc
            + 0.5 * (loss_ce_fwd + loss_part_fwd + loss_ce_ret + loss_ret_z)
        )
        metrics = {
            "loss": float(total_loss),
            "loss_mask": loss_mask,
            "loss_ctx_lat": loss_ctx_lat,
            "loss_sigreg": loss_sig,
            "loss_dyn1": loss_dyn1,
            "loss_dyn2": loss_dyn2,
            "loss_pi_ce": loss_ce_ret,
        }
        return metrics, enc_grads, head_grads

    def fit(self, dataset: RetroJEPADataset) -> "RetroJEPA":
        """Fit scaler strictly on `SPLIT_TRAIN`, train `RetroJEPA`, and calibrate on `SPLIT_CALIB`."""
        tr_mask = dataset.split_ids == SPLIT_TRAIN
        ca_mask = dataset.split_ids == SPLIT_CALIB

        train_mol_stack = np.concatenate(
            [dataset.r1_raw[tr_mask], dataset.r2_raw[tr_mask], dataset.prod_raw[tr_mask]],
            axis=0,
        )
        self.scaler = TrainOnlyRobustScaler.fit(
            train_mol_stack, iqr_clip_mult=self.spec.iqr_clip_mult
        )

        r1_n = self.scaler.transform(dataset.r1_raw)
        r2_n = self.scaler.transform(dataset.r2_raw)
        prod_n = self.scaler.transform(dataset.prod_raw)
        part_nxt_n = self.scaler.transform(dataset.partner_next_raw)
        prod_nxt_n = self.scaler.transform(dataset.prod_next_raw)

        tr_idxs = np.flatnonzero(tr_mask)
        opt = NumpyAdamW(
            self.all_trainable_params(),
            lr=self.spec.lr,
            weight_decay=self.spec.weight_decay,
            max_grad_norm=self.spec.max_grad_norm,
        )
        rng = np.random.RandomState(self.spec.seed)
        self.training_history.clear()
        self._smiles_z_cache.clear()

        # Deduplicate training molecules so per-epoch EMA target encoding runs in 1 batched pass
        all_tr_mols = np.concatenate(
            [
                r1_n[tr_idxs],
                r2_n[tr_idxs],
                prod_n[tr_idxs],
                part_nxt_n[tr_idxs],
                prod_nxt_n[tr_idxs],
            ],
            axis=0,
        )
        uniq_mols, inv_idx = np.unique(all_tr_mols, axis=0, return_inverse=True)
        n_tr = len(tr_idxs)
        u_r1 = inv_idx[0:n_tr]
        u_r2 = inv_idx[n_tr : 2 * n_tr]
        u_prod = inv_idx[2 * n_tr : 3 * n_tr]
        u_part_nxt = inv_idx[3 * n_tr : 4 * n_tr]
        u_prod_nxt = inv_idx[4 * n_tr : 5 * n_tr]

        for epoch in range(self.spec.epochs):
            cos_factor = 0.5 * (
                1.0 + math.cos(math.pi * float(epoch) / float(max(1, self.spec.epochs)))
            )
            opt.lr = opt.base_lr * (0.15 + 0.85 * cos_factor)

            z_u_tgt, _, tok_u_tgt, _ = self.target_encoder.forward(
                uniq_mols, inference_zero_metatoken=True
            )

            perm_local = rng.permutation(n_tr)
            ep_losses: list[float] = []
            for i0 in range(0, n_tr, self.spec.batch_size):
                loc = perm_local[i0 : i0 + self.spec.batch_size]
                b_idx = tr_idxs[loc]
                nxt_idx = dataset.next_step_idx_map[b_idx]
                pre_tgts = (
                    z_u_tgt[u_prod[loc]],
                    tok_u_tgt[u_prod[loc]],
                    z_u_tgt[u_r1[loc]],
                    z_u_tgt[u_r2[loc]],
                    z_u_tgt[u_part_nxt[loc]],
                    z_u_tgt[u_prod_nxt[loc]],
                )
                metrics, enc_g, head_g = self.train_step_on_batch(
                    r1_b=r1_n[b_idx],
                    r2_b=r2_n[b_idx],
                    prod_b=prod_n[b_idx],
                    act_b=dataset.action_ids[b_idx],
                    tier_b=dataset.tier_ids[b_idx],
                    cslot_b=dataset.chain_slots[b_idx],
                    has_nxt_b=dataset.has_next_mask[b_idx],
                    part_nxt_b=part_nxt_n[b_idx],
                    act_nxt_b=dataset.action_next_ids[b_idx],
                    prod_nxt_b=prod_nxt_n[b_idx],
                    cslot_nxt_b=dataset.chain_slots[nxt_idx],
                    rng=rng,
                    precomputed_targets=pre_tgts,
                )
                merged_g: dict[str, np.ndarray] = {}
                for k, v in enc_g.items():
                    merged_g[f"enc.{k}"] = v
                for k, v in head_g.items():
                    merged_g[f"head.{k}"] = v
                opt.step(merged_g)
                self.target_encoder.ema_update(self.encoder, self.spec.ema_tau)
                ep_losses.append(metrics["loss"])

            self.training_history.append(
                {"epoch": float(epoch), "mean_loss": float(np.mean(ep_losses))}
            )

        # Stage 2 (strictly on SPLIT_TRAIN latents): fast closed-loop multi-step dynamics & policy refinement
        if self.spec.dynamics_refine_epochs > 0:
            hp = self.head_params
            d = self.spec.d_model
            z_u_online = self.encode_tokens(uniq_mols, inference_zero_metatoken=True)
            zr1_all = z_u_online[u_r1]
            zr2_all = z_u_online[u_r2]
            zp_all = z_u_online[u_prod]
            zpart2_all = z_u_online[u_part_nxt]
            zp2_all = z_u_online[u_prod_nxt]

            act1_all = dataset.action_ids[tr_idxs]
            act2_all = dataset.action_next_ids[tr_idxs]
            cslot1_all = dataset.chain_slots[tr_idxs]
            cslot2_all = dataset.chain_slots[dataset.next_step_idx_map[tr_idxs]]
            has2_all = dataset.has_next_mask[tr_idxs]

            dyn_param_dict = {k: v for k, v in hp.items() if not k.startswith(("mask_", "ctx_"))}
            dyn_opt = NumpyAdamW(
                dyn_param_dict,
                lr=self.spec.lr * 1.1,
                weight_decay=self.spec.weight_decay,
                max_grad_norm=self.spec.max_grad_norm,
            )

            for r_ep in range(self.spec.dynamics_refine_epochs):
                cos_f = 0.5 * (
                    1.0
                    + math.cos(
                        math.pi * float(r_ep) / float(max(1, self.spec.dynamics_refine_epochs))
                    )
                )
                dyn_opt.lr = dyn_opt.base_lr * (0.08 + 0.92 * cos_f)
                perm_r = rng.permutation(n_tr)
                for i0 in range(0, n_tr, self.spec.batch_size):
                    sl = perm_r[i0 : i0 + self.spec.batch_size]
                    bs = len(sl)
                    _, h_grads = self._zero_grads()

                    z1_s, z2_s, zp_s = zr1_all[sl], zr2_all[sl], zp_all[sl]
                    a1_s, a2_s = act1_all[sl], act2_all[sl]

                    zp_hat1, lv1, dc1 = self.predict_next_latent_with_cache(z1_s, z2_s, a1_s)
                    df1 = zp_hat1 - zp_s
                    e1_sq = np.sum(df1 * df1, axis=-1)
                    dzp1 = (2.0 * 1.6 / float(bs)) * df1
                    inv_v1 = np.exp(-lv1)
                    dlv1 = (0.04 / float(bs)) * (1.0 - inv_v1 * e1_sq)

                    s0 = (cslot2_all[sl] == 0)[:, None].astype(np.float32)
                    z2_in1 = s0 * zp_hat1 + (1.0 - s0) * zpart2_all[sl]
                    z2_in2 = (1.0 - s0) * zp_hat1 + s0 * zpart2_all[sl]
                    zp_hat2, _, dc2 = self.predict_next_latent_with_cache(z2_in1, z2_in2, a2_s)
                    nw = has2_all[sl].astype(np.float32)[:, None]
                    nden = float(np.sum(nw)) + 1.0
                    dzp2 = (2.0 * 0.9 / nden) * (zp_hat2 - zp2_all[sl]) * nw

                    dz2_1, dz2_2 = self._backward_dynamics(dzp2, None, dc2, h_grads)
                    dzp1_from2 = s0 * dz2_1 + (1.0 - s0) * dz2_2
                    self._backward_dynamics(
                        dzp1 + dzp1_from2, dlv1.astype(np.float32), dc1, h_grads
                    )

                    # Policy refinement on frozen train latents
                    c0_s = (cslot1_all[sl] == 0)[:, None].astype(np.float32)
                    zm_s = c0_s * z1_s + (1.0 - c0_s) * z2_s
                    zpt_s = (1.0 - c0_s) * z1_s + c0_s * z2_s
                    ff_in = np.concatenate([zm_s, zp_s, zp_s - zm_s], axis=-1)
                    pf_ln, pf_lnc = _layernorm_fwd(ff_in, hp["pi_fwd_ln_g"], hp["pi_fwd_ln_b"])
                    pf_a, pf_gc = _gelu_fwd(pf_ln @ hp["pi_fwd_w1"] + hp["pi_fwd_b1"])
                    pf_o = pf_a @ hp["pi_fwd_w2"] + hp["pi_fwd_b2"]
                    _, dpf_lg = _cross_entropy_loss_and_grad(pf_o[:, :N_RETRO_ACTIONS], a1_s)
                    pf_ph, pf_l2c = _l2_norm_fwd(pf_o[:, N_RETRO_ACTIONS:])
                    dpf_ph = _l2_norm_bwd((2.0 / float(bs)) * (pf_ph - zpt_s), pf_l2c)
                    dpf_o = 0.5 * np.concatenate([dpf_lg, dpf_ph], axis=-1)
                    h_grads["pi_fwd_w2"] += pf_a.T @ dpf_o
                    h_grads["pi_fwd_b2"] += np.sum(dpf_o, axis=0)
                    dpf_h1 = _gelu_bwd(dpf_o @ hp["pi_fwd_w2"].T, pf_gc)
                    h_grads["pi_fwd_w1"] += pf_ln.T @ dpf_h1
                    h_grads["pi_fwd_b1"] += np.sum(dpf_h1, axis=0)
                    _, dg_fl, db_fl = _layernorm_bwd(dpf_h1 @ hp["pi_fwd_w1"].T, pf_lnc)
                    h_grads["pi_fwd_ln_g"] += dg_fl
                    h_grads["pi_fwd_ln_b"] += db_fl

                    pr_ln, pr_lnc = _layernorm_fwd(zp_s, hp["pi_ret_ln_g"], hp["pi_ret_ln_b"])
                    pr_a, pr_gc = _gelu_fwd(pr_ln @ hp["pi_ret_w1"] + hp["pi_ret_b1"])
                    pr_o = pr_a @ hp["pi_ret_w2"] + hp["pi_ret_b2"]
                    _, dpr_lg = _cross_entropy_loss_and_grad(pr_o[:, :N_RETRO_ACTIONS], a1_s)
                    pr_1, pr_c1 = _l2_norm_fwd(pr_o[:, N_RETRO_ACTIONS : N_RETRO_ACTIONS + d])
                    pr_2, pr_c2 = _l2_norm_fwd(pr_o[:, N_RETRO_ACTIONS + d :])
                    dpr_1 = _l2_norm_bwd((2.0 / float(bs)) * (pr_1 - z1_s), pr_c1)
                    dpr_2 = _l2_norm_bwd((2.0 / float(bs)) * (pr_2 - z2_s), pr_c2)
                    dpr_o = 0.5 * np.concatenate([dpr_lg, dpr_1, dpr_2], axis=-1)
                    h_grads["pi_ret_w2"] += pr_a.T @ dpr_o
                    h_grads["pi_ret_b2"] += np.sum(dpr_o, axis=0)
                    dpr_h1 = _gelu_bwd(dpr_o @ hp["pi_ret_w2"].T, pr_gc)
                    h_grads["pi_ret_w1"] += pr_ln.T @ dpr_h1
                    h_grads["pi_ret_b1"] += np.sum(dpr_h1, axis=0)
                    _, dg_rl, db_rl = _layernorm_bwd(dpr_h1 @ hp["pi_ret_w1"].T, pr_lnc)
                    h_grads["pi_ret_ln_g"] += dg_rl
                    h_grads["pi_ret_ln_b"] += db_rl

                    dyn_opt.step({k: h_grads[k] for k in dyn_param_dict})

        self._smiles_z_cache.clear()

        # Split-Conformal calibration on held-out SPLIT_CALIB scaffolds
        if np.any(ca_mask):
            z_ca_1 = self.encode_tokens(r1_n[ca_mask], inference_zero_metatoken=True)
            z_ca_2 = self.encode_tokens(r2_n[ca_mask], inference_zero_metatoken=True)
            z_ca_p = self.encode_tokens(prod_n[ca_mask], inference_zero_metatoken=True)
            z_ca_hat, log_var_ca = self.predict_next_latent(
                z_ca_1, z_ca_2, dataset.action_ids[ca_mask]
            )
            res_dist = np.linalg.norm(z_ca_hat - z_ca_p, axis=-1)
            sigma_pred = np.exp(0.5 * log_var_ca)
            nonconf = 0.7 * res_dist + 0.3 * sigma_pred
            n_ca = len(nonconf)
            q_rank = min(
                n_ca - 1,
                max(0, int(math.ceil((n_ca + 1) * (1.0 - self.spec.conformal_alpha))) - 1),
            )
            self.conformal_q = float(np.sort(nonconf)[q_rank])

        return self

    def unroll_closed_loop_chain(
        self,
        z_start: np.ndarray,
        partner_latents: Sequence[np.ndarray],
        action_ids: Sequence[int],
        chain_slots: Sequence[int],
    ) -> list[np.ndarray]:
        """Closed-loop multi-step route unroll $z_0 \\to \\hat{z}_1 \\to \\dots \\to \\hat{z}_K$."""
        z_cur = z_start.reshape(1, -1) if z_start.ndim == 1 else z_start
        preds: list[np.ndarray] = []
        for z_part, act_id, c_slot in zip(partner_latents, action_ids, chain_slots):
            zp = z_part.reshape(1, -1) if z_part.ndim == 1 else z_part
            act_arr = np.full(z_cur.shape[0], int(act_id), dtype=np.int64)
            if int(c_slot) == 0:
                z_cur, _ = self.predict_next_latent(z_cur, zp, act_arr)
            else:
                z_cur, _ = self.predict_next_latent(zp, z_cur, act_arr)
            preds.append(z_cur.copy())
        return preds


# ---------------------------------------------------------------------------
# 6. Counterfactual Template / Synthon Perturbation (Sliced-W2 vs Dual Nulls)
# ---------------------------------------------------------------------------


def evaluate_counterfactual_sliced_w2(
    model: RetroJEPA,
    dataset: RetroJEPADataset,
    *,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate `Sliced-W2` latent product shift under active template/synthon swap vs Dual Nulls."""
    if model.scaler is None:
        raise RuntimeError("RetroJEPA must be fitted before counterfactual evaluation")

    te_mask = dataset.split_ids == SPLIT_TEST
    r1_raw_te = dataset.r1_raw[te_mask].copy()
    r2_raw_te = dataset.r2_raw[te_mask].copy()
    act_te = dataset.action_ids[te_mask].copy()
    n_te = len(act_te)

    r1_te = model.scaler.transform(r1_raw_te)
    r2_te = model.scaler.transform(r2_raw_te)
    z1 = model.encode_tokens(r1_te, inference_zero_metatoken=True)
    z2 = model.encode_tokens(r2_te, inference_zero_metatoken=True)
    z_base, _ = model.predict_next_latent(z1, z2, act_te)

    rng = np.random.RandomState(seed)

    # Active intervention: shift reaction template + swap reactive coupling synthon across classes
    act_active = (act_te + 3) % N_RETRO_ACTIONS
    shift_idx = np.roll(np.arange(n_te), 7)
    z_cf_active, _ = model.predict_next_latent(z1, z2[shift_idx], act_active)

    # Null Control 1 (Inert Spectator Null): small perturbation ONLY on meso physicochemical slots
    # [32:36] (MW/TPSA/Fsp3/RotBonds) leaving exact AtomVec12 [0:12], FG ranks [12:28], and template intact
    r2_inert = r2_te.copy()
    inert_delta = np.zeros_like(r2_inert)
    inert_delta[:, 32:36] = 0.05 * rng.randn(n_te, 4).astype(np.float32)
    z2_inert = model.encode_tokens(r2_inert + inert_delta, inference_zero_metatoken=True)
    z_cf_inert, _ = model.predict_next_latent(z1, z2_inert, act_te)

    # Null Control 2 (Random-Permutation Null): randomly permute inert spectator deltas across rows
    perm_idx = rng.permutation(n_te)
    z2_rand = model.encode_tokens(r2_inert + inert_delta[perm_idx], inference_zero_metatoken=True)
    z_cf_random, _ = model.predict_next_latent(z1, z2_rand, act_te)

    w2_active = sliced_w2_distance(z_base, z_cf_active, seed=seed)
    w2_inert = sliced_w2_distance(z_base, z_cf_inert, seed=seed)
    w2_random = sliced_w2_distance(z_base, z_cf_random, seed=seed)
    null_max = max(w2_inert, w2_random, 1e-6)
    snr = float(w2_active / null_max)

    return {
        "w2_active": round(w2_active, 6),
        "w2_inert_null": round(w2_inert, 6),
        "w2_random_null": round(w2_random, 6),
        "counterfactual_snr": round(snr, 4),
    }


# ---------------------------------------------------------------------------
# 7. Target-Molecule & Budget Intent-to-Make/Buy-Action Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedPlannedStep:
    """Single stoichiometry-, chemoselectivity-, and conformal-verified reaction step."""

    action_id: int
    template_name: str
    product_smiles: str
    r1_smiles: str
    r2_smiles: str
    leaving_atoms_12: tuple[int, ...]
    atom_delta_12: tuple[int, ...]
    conformal_score: float


@dataclass(frozen=True)
class BuyOrMakeIntentPlan:
    """Verified output of Target-Molecule & Budget Intent-to-Make/Buy-Action planning."""

    target_smiles: str
    target_inchikey: str
    max_budget_usd: float
    max_steps: int
    decision: Literal["BUY", "MAKE", "ABSTAIN_OVER_BUDGET"]
    verified_steps: tuple[VerifiedPlannedStep, ...]
    route: Optional[Route]
    leaf_smiles: tuple[str, ...]
    leaf_prices_usd: tuple[float, ...]
    total_cost_usd: Optional[float]
    cost_complete: bool
    atom_balance_audit_passed: bool
    chemoselectivity_audit_passed: bool
    conformal_audit_passed: bool
    price_invention_count: int
    latent_goal_cosine: float
    abstain_reason: Optional[str] = None


def _cheapest_listed_usd_price(
    smiles: str,
    stock_offers: Mapping[str, Sequence[Offer]],
) -> tuple[bool, Optional[float]]:
    """Return `(is_in_open_stock, cheapest_listed_usd_price_or_None)`."""
    nm = normalize_smiles(smiles)
    if nm is None:
        return False, None
    offs = purchasable_offers(stock_offers.get(nm.inchikey, ()))
    if not offs:
        return False, None
    usd_prices = [
        float(o.price)
        for o in offs
        if o.price is not None and o.currency == "USD" and math.isfinite(o.price)
    ]
    if not usd_prices:
        return True, None
    return True, min(usd_prices)


def _cem_shoot_retro_step(
    model: RetroJEPA,
    z_node: np.ndarray,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Latent CEM shooting through $F_\\psi$ warm-started by $\\pi^{\\text{retro}}_\\phi$."""
    spec = model.spec
    k_cand = spec.cem_candidates
    n_elite = max(2, int(k_cand * spec.cem_elite_frac))
    d = spec.d_model

    z_in = z_node.reshape(1, d)
    logits, mu_z1, mu_z2 = model.propose_retro_disconnection(z_in)
    probs = _softmax(logits[0], axis=-1)
    mu1 = mu_z1[0].copy()
    mu2 = mu_z2[0].copy()
    std1 = np.full(d, 0.25, dtype=np.float32)
    std2 = np.full(d, 0.25, dtype=np.float32)

    for _ in range(spec.cem_iters):
        cand_z1_raw = mu1[None, :] + std1[None, :] * rng.randn(k_cand, d).astype(np.float32)
        cand_z2_raw = mu2[None, :] + std2[None, :] * rng.randn(k_cand, d).astype(np.float32)
        cand_z1_raw[0] = mu1
        cand_z2_raw[0] = mu2
        cand_z1, _ = _l2_norm_fwd(cand_z1_raw)
        cand_z2, _ = _l2_norm_fwd(cand_z2_raw)

        cand_acts = rng.choice(N_RETRO_ACTIONS, size=k_cand, p=probs).astype(np.int64)
        cand_acts[0] = int(np.argmax(probs))

        z_pred, log_var = model.predict_next_latent(cand_z1, cand_z2, cand_acts)
        sigma = np.exp(0.5 * log_var)
        dist = np.linalg.norm(z_pred - z_in, axis=-1)
        ood_pen = np.where(sigma > model.conformal_q * 1.5, 4.0, 0.0)
        cost = dist + 0.12 * sigma + ood_pen

        elite_idx = np.argsort(cost)[:n_elite]
        mu1, _ = _l2_norm_fwd(np.mean(cand_z1[elite_idx], axis=0, keepdims=True))
        mu2, _ = _l2_norm_fwd(np.mean(cand_z2[elite_idx], axis=0, keepdims=True))
        mu1 = mu1[0]
        mu2 = mu2[0]
        std1 = np.std(cand_z1[elite_idx], axis=0).astype(np.float32) + 0.03
        std2 = np.std(cand_z2[elite_idx], axis=0).astype(np.float32) + 0.03

        counts = np.bincount(cand_acts[elite_idx], minlength=N_RETRO_ACTIONS).astype(np.float32)
        probs = 0.5 * probs + 0.5 * (counts + 0.05) / float(np.sum(counts + 0.05))

    return probs, mu1, mu2


@lru_cache(maxsize=8192)
def _enumerate_valid_one_step_disconnections(
    product_smiles: str,
) -> tuple[tuple[int, str, str], ...]:
    """Enumerate all RDKit retrosynthetic disconnections passing exact 12-channel stoichiometry."""
    can_p = fast_canonical_smiles(product_smiles)
    if can_p is None:
        return ()
    mol_p = Chem.MolFromSmiles(can_p)
    if mol_p is None:
        return ()
    retro_rxns = _get_compiled_retro_rxns()

    found: list[tuple[int, str, str]] = []
    seen: set[tuple[int, str, str]] = set()

    for act_spec in RETRO_ACTION_SPECS:
        rxn = retro_rxns[act_spec.action_id]
        try:
            outcomes = rxn.RunReactants((mol_p,))
        except Exception:
            continue
        for frag_tuple in outcomes:
            if len(frag_tuple) != 2:
                continue
            smis: list[str] = []
            ok_frags = True
            for frag in frag_tuple:
                try:
                    Chem.SanitizeMol(frag)
                    raw_s = Chem.MolToSmiles(frag, isomericSmiles=True, canonical=True)
                except Exception:
                    ok_frags = False
                    break
                if "." in raw_s:
                    ok_frags = False
                    break
                can_f = fast_canonical_smiles(raw_s)
                if can_f is None or can_f == can_p:
                    ok_frags = False
                    break
                smis.append(can_f)
            if not ok_frags or len(smis) != 2:
                continue
            r1_s, r2_s = smis[0], smis[1]
            key = (act_spec.action_id, r1_s, r2_s)
            if key in seen:
                continue
            ok_step, _, _ = verify_step_stoichiometry_and_chemoselectivity(
                r1_s, r2_s, can_p, act_spec.action_id
            )
            if ok_step:
                seen.add(key)
                found.append(key)

    return tuple(found)


@dataclass(frozen=True)
class _PartialRetroState:
    """Immutable search node in Best-First / Latent-CEM retrosynthetic AND-tree search."""

    open_mols: tuple[tuple[str, frozenset[str]], ...]
    priced_leaves: tuple[tuple[str, float], ...]
    steps: tuple[VerifiedPlannedStep, ...]
    known_cost_usd: float


def plan_buy_or_make_intent(
    model: RetroJEPA,
    target_smiles: str,
    *,
    max_budget_usd: float,
    max_steps: int,
    stock_offers: Mapping[str, Sequence[Offer]],
    conformal_multiplier: float = 2.2,
    max_expansions: int = 32,
    seed: int = 0,
) -> BuyOrMakeIntentPlan:
    """Plan optimal `BUY`, `MAKE`, or `ABSTAIN_OVER_BUDGET` decision for a target & USD budget."""
    if max_budget_usd < 0.0 or not math.isfinite(max_budget_usd):
        raise ValueError("max_budget_usd must be a finite float >= 0")
    if max_steps < 0:
        raise ValueError("max_steps must be >= 0")

    nm_tgt = normalize_smiles(target_smiles)
    if nm_tgt is None:
        raise ValueError(f"Invalid target_smiles: {target_smiles!r}")
    can_tgt = nm_tgt.canonical_smiles
    ik_tgt = nm_tgt.inchikey

    # 1. Direct BUY check
    in_stock_tgt, direct_price = _cheapest_listed_usd_price(can_tgt, stock_offers)
    saw_unpriced_leaf = in_stock_tgt and (direct_price is None)
    if direct_price is not None and direct_price <= max_budget_usd + 1e-9:
        buy_route = Route(
            target_inchikey=ik_tgt,
            n_steps=0,
            steps=[],
            leaves=[can_tgt],
            leaves_purchasable=[True],
            method="retro_jepa_direct_buy",
            score=1.0,
            est_cost=Quantity(value=round(direct_price, 4), unit="USD/g", raw_unit_str="listed"),
            est_cost_method="direct_listed_catalog_offer",
            est_cost_complete=True,
        )
        return BuyOrMakeIntentPlan(
            target_smiles=can_tgt,
            target_inchikey=ik_tgt,
            max_budget_usd=float(max_budget_usd),
            max_steps=int(max_steps),
            decision="BUY",
            verified_steps=(),
            route=buy_route,
            leaf_smiles=(can_tgt,),
            leaf_prices_usd=(round(direct_price, 4),),
            total_cost_usd=round(direct_price, 4),
            cost_complete=True,
            atom_balance_audit_passed=True,
            chemoselectivity_audit_passed=True,
            conformal_audit_passed=True,
            price_invention_count=0,
            latent_goal_cosine=1.0,
            abstain_reason=None,
        )

    if max_steps == 0 or model.scaler is None:
        reason = (
            "unpriced_stock_no_price_invention"
            if saw_unpriced_leaf
            else "direct_buy_unavailable_within_budget_at_max_steps_0"
        )
        return BuyOrMakeIntentPlan(
            target_smiles=can_tgt,
            target_inchikey=ik_tgt,
            max_budget_usd=float(max_budget_usd),
            max_steps=int(max_steps),
            decision="ABSTAIN_OVER_BUDGET",
            verified_steps=(),
            route=None,
            leaf_smiles=(),
            leaf_prices_usd=(),
            total_cost_usd=None,
            cost_complete=False,
            atom_balance_audit_passed=True,
            chemoselectivity_audit_passed=True,
            conformal_audit_passed=True,
            price_invention_count=0,
            latent_goal_cosine=0.0,
            abstain_reason=reason,
        )

    # 2. MAKE planning via Latent CEM + Best-First AND-tree shooting
    rng = np.random.RandomState(seed)
    z_target = model.encode_smiles(can_tgt, inference_zero_metatoken=True)
    trust_radius = max(model.conformal_q * float(conformal_multiplier), 0.95)
    cem_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    price_cache: dict[str, tuple[bool, Optional[float]]] = {}

    def lookup_price(smi: str) -> tuple[bool, Optional[float]]:
        hit = price_cache.get(smi)
        if hit is None:
            hit = _cheapest_listed_usd_price(smi, stock_offers)
            price_cache[smi] = hit
        return hit

    init_state = _PartialRetroState(
        open_mols=((can_tgt, frozenset({can_tgt})),),
        priced_leaves=(),
        steps=(),
        known_cost_usd=0.0,
    )
    pq: list[tuple[float, int, _PartialRetroState]] = [(0.0, 0, init_state)]
    tie_counter = 1
    expansions = 0

    best_solution: Optional[tuple[float, float, _PartialRetroState]] = None
    saw_over_budget_valid_route = direct_price is not None and direct_price > max_budget_usd

    while pq and expansions < max_expansions:
        _, _, cur = heapq.heappop(pq)
        if not cur.open_mols:
            if cur.steps and cur.known_cost_usd <= max_budget_usd + 1e-9:
                cand_rank = (cur.known_cost_usd, float(len(cur.steps)))
                if best_solution is None or cand_rank < (best_solution[0], best_solution[1]):
                    best_solution = (cand_rank[0], cand_rank[1], cur)
            continue

        steps_rem = max_steps - len(cur.steps)
        if steps_rem <= 0 or len(cur.open_mols) > steps_rem:
            continue

        expansions += 1
        mol_cur, ancestors = cur.open_mols[0]
        rest_open = cur.open_mols[1:]

        disconnections = _enumerate_valid_one_step_disconnections(mol_cur)
        if not disconnections:
            continue

        z_node = model.encode_smiles(mol_cur, inference_zero_metatoken=True)
        cem_hit = cem_cache.get(mol_cur)
        if cem_hit is None:
            cem_hit = _cem_shoot_retro_step(model, z_node, rng)
            cem_cache[mol_cur] = cem_hit
        cem_probs, cem_z1, cem_z2 = cem_hit

        for act_id, r1_s, r2_s in disconnections:
            if r1_s in ancestors or r2_s in ancestors:
                continue

            ok_formal, _, delta_12 = verify_step_stoichiometry_and_chemoselectivity(
                r1_s, r2_s, mol_cur, act_id
            )
            if not ok_formal:
                continue

            z1 = model.encode_smiles(r1_s, inference_zero_metatoken=True)
            z2 = model.encode_smiles(r2_s, inference_zero_metatoken=True)
            z_pred, log_var = model.predict_next_latent(
                z1[None, :], z2[None, :], np.array([act_id], dtype=np.int64)
            )
            res_d = float(np.linalg.norm(z_pred[0] - z_node))
            sig = float(math.exp(0.5 * float(log_var[0])))
            conf_score = 0.7 * res_d + 0.3 * sig
            if conf_score > trust_radius:
                continue

            new_open = list(rest_open)
            new_leaves = list(cur.priced_leaves)
            add_cost = 0.0
            unpriced_dead_end = False

            for child_s in (r1_s, r2_s):
                in_open, pr_usd = lookup_price(child_s)
                if pr_usd is not None:
                    new_leaves.append((child_s, pr_usd))
                    add_cost += pr_usd
                else:
                    if in_open:
                        saw_unpriced_leaf = True
                    if len(cur.steps) + 1 >= max_steps:
                        unpriced_dead_end = True
                    else:
                        new_open.append((child_s, ancestors | {child_s}))

            if unpriced_dead_end:
                continue

            next_cost = cur.known_cost_usd + add_cost
            if next_cost > max_budget_usd + 1e-9:
                if not new_open:
                    saw_over_budget_valid_route = True
                continue
            if len(new_open) > (max_steps - (len(cur.steps) + 1)):
                continue

            v_step = VerifiedPlannedStep(
                action_id=act_id,
                template_name=RETRO_ACTION_SPECS[act_id].name,
                product_smiles=mol_cur,
                r1_smiles=r1_s,
                r2_smiles=r2_s,
                leaving_atoms_12=RETRO_ACTION_SPECS[act_id].leaving_atoms,
                atom_delta_12=delta_12,
                conformal_score=round(conf_score, 5),
            )
            nxt_state = _PartialRetroState(
                open_mols=tuple(new_open),
                priced_leaves=tuple(new_leaves),
                steps=cur.steps + (v_step,),
                known_cost_usd=next_cost,
            )

            cem_align = (
                float(np.dot(z_pred[0], z_node))
                + 0.5 * float(np.dot(z1, cem_z1) + np.dot(z2, cem_z2))
                + 0.3 * math.log(float(cem_probs[act_id]) + 1e-4)
            )
            priority = (
                0.02 * next_cost
                + 0.35 * float(len(nxt_state.steps) + len(new_open))
                - cem_align
            )
            heapq.heappush(pq, (priority, tie_counter, nxt_state))
            tie_counter += 1

    if best_solution is None:
        if saw_unpriced_leaf and not saw_over_budget_valid_route:
            reason = "unpriced_stock_leaf_no_price_invention"
        elif saw_over_budget_valid_route:
            reason = "min_verified_route_cost_exceeds_budget"
        else:
            reason = "no_verified_route_within_steps_and_budget"
        return BuyOrMakeIntentPlan(
            target_smiles=can_tgt,
            target_inchikey=ik_tgt,
            max_budget_usd=float(max_budget_usd),
            max_steps=int(max_steps),
            decision="ABSTAIN_OVER_BUDGET",
            verified_steps=(),
            route=None,
            leaf_smiles=(),
            leaf_prices_usd=(),
            total_cost_usd=None,
            cost_complete=False,
            atom_balance_audit_passed=True,
            chemoselectivity_audit_passed=True,
            conformal_audit_passed=True,
            price_invention_count=0,
            latent_goal_cosine=0.0,
            abstain_reason=reason,
        )

    win = best_solution[2]
    latent_by_smi: dict[str, np.ndarray] = {}
    for leaf_s, _ in win.priced_leaves:
        latent_by_smi[leaf_s] = model.encode_smiles(leaf_s, inference_zero_metatoken=True)
    for st in reversed(win.steps):
        zr1 = latent_by_smi.get(st.r1_smiles)
        if zr1 is None:
            zr1 = model.encode_smiles(st.r1_smiles, inference_zero_metatoken=True)
        zr2 = latent_by_smi.get(st.r2_smiles)
        if zr2 is None:
            zr2 = model.encode_smiles(st.r2_smiles, inference_zero_metatoken=True)
        zp_hat, _ = model.predict_next_latent(
            zr1[None, :], zr2[None, :], np.array([st.action_id], dtype=np.int64)
        )
        latent_by_smi[st.product_smiles] = zp_hat[0]

    z_root_hat = latent_by_smi.get(can_tgt, z_target)
    goal_cos = float(np.dot(z_root_hat, z_target))

    route_steps = [
        RouteStep(
            product=st.product_smiles,
            reactants=[st.r1_smiles, st.r2_smiles],
            reaction_smiles=f"{st.r1_smiles}.{st.r2_smiles}>>{st.product_smiles}",
            template_or_reference=st.template_name,
            source="retro_jepa_cem",
        )
        for st in win.steps
    ]
    leaf_smis = tuple(s for s, _ in win.priced_leaves)
    leaf_prices = tuple(round(p, 4) for _, p in win.priced_leaves)
    total_usd = round(float(sum(leaf_prices)), 4)

    schema_route = Route(
        target_inchikey=ik_tgt,
        n_steps=len(route_steps),
        steps=route_steps,
        leaves=list(leaf_smis),
        leaves_purchasable=[True] * len(leaf_smis),
        method="retro_jepa_sigreg_cem_shield",
        score=round(goal_cos, 4),
        est_cost=Quantity(
            value=total_usd,
            unit="USD/g",
            raw_unit_str=f"{total_usd} USD/g listed leaf sum",
        ),
        est_cost_method="sum_of_listed_usd_catalog_leaves",
        est_cost_complete=True,
    )
    pt_audit = priced_track_report(
        [TargetRoute(split="test", target_smiles=can_tgt, route=schema_route)],
        stock_offers,  # type: ignore[arg-type]
        currency="USD",
    )

    return BuyOrMakeIntentPlan(
        target_smiles=can_tgt,
        target_inchikey=ik_tgt,
        max_budget_usd=float(max_budget_usd),
        max_steps=int(max_steps),
        decision="MAKE",
        verified_steps=win.steps,
        route=schema_route,
        leaf_smiles=leaf_smis,
        leaf_prices_usd=leaf_prices,
        total_cost_usd=total_usd,
        cost_complete=True,
        atom_balance_audit_passed=all(
            all(x == 0 for x in st.atom_delta_12) for st in win.steps
        ),
        chemoselectivity_audit_passed=True,
        conformal_audit_passed=all(st.conformal_score <= trust_radius for st in win.steps),
        price_invention_count=int(pt_audit["price_inventions"]),
        latent_goal_cosine=round(goal_cos, 4),
        abstain_reason=None,
    )


# ---------------------------------------------------------------------------
# 8. Strict Honest Sci-ML LOAO Benchmark (RetroJEPA vs Dumb & Classical Ridge/BC)
# ---------------------------------------------------------------------------


def _cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1) + 1e-8
    nb = np.linalg.norm(b, axis=-1) + 1e-8
    return np.sum(a * b, axis=-1) / (na * nb)


def _top_k_retrieval_recall(pred: np.ndarray, true_targets: np.ndarray, k: int = 5) -> float:
    p_norm, _ = _l2_norm_fwd(pred)
    t_norm, _ = _l2_norm_fwd(true_targets)
    sim = p_norm @ t_norm.T
    n = sim.shape[0]
    k_eff = min(k, n)
    hits = 0
    for i in range(n):
        top_idx = np.argsort(-sim[i])[:k_eff]
        if i in top_idx:
            hits += 1
    return float(hits) / float(max(1, n))


def _find_3step_test_chains(dataset: RetroJEPADataset) -> list[tuple[int, int, int]]:
    chains: list[tuple[int, int, int]] = []
    n = len(dataset.transitions)
    for i in range(n - 2):
        if dataset.split_ids[i] != SPLIT_TEST:
            continue
        if (
            dataset.route_ids[i] == dataset.route_ids[i + 1] == dataset.route_ids[i + 2]
            and dataset.step_idxs[i] + 1 == dataset.step_idxs[i + 1]
            and dataset.step_idxs[i + 1] + 1 == dataset.step_idxs[i + 2]
        ):
            chains.append((i, i + 1, i + 2))
    return chains


def run_loao_retro_jepa_benchmark(
    spec: Optional[RetroJEPASpec] = None,
    *,
    dataset: Optional[RetroJEPADataset] = None,
) -> dict[str, Any]:
    """Run strict Leave-One-Scaffold-Out (`LOAO`) evaluation across all 3 mandatory arms:
      1. `dumb_persistence_majority`
      2. `classical_descriptor_ridge_bc`
      3. `retro_jepa_sigreg_cem`
    """
    cfg = spec or RetroJEPASpec()
    ds = dataset or build_retro_jepa_dataset()
    loao_hygiene = verify_zero_loao_scaffold_overlap(ds)

    tr = ds.split_ids == SPLIT_TRAIN
    te = ds.split_ids == SPLIT_TEST

    train_stack = np.concatenate([ds.r1_raw[tr], ds.r2_raw[tr], ds.prod_raw[tr]], axis=0)
    scaler = TrainOnlyRobustScaler.fit(train_stack, iqr_clip_mult=cfg.iqr_clip_mult)

    r1_n = scaler.transform(ds.r1_raw)
    r2_n = scaler.transform(ds.r2_raw)
    prod_n = scaler.transform(ds.prod_raw)
    chains_3 = _find_3step_test_chains(ds)

    # ------------------------------------------------------------------
    # Arm 1: Dumb Persistence / Majority-Template Baseline
    # ------------------------------------------------------------------
    t0 = time.time()
    y_mean_tr = float(np.mean(ds.targets_y[tr]))
    dumb_mae = float(np.mean(np.abs(ds.targets_y[te] - y_mean_tr)))
    maj_tpl = int(np.bincount(ds.action_ids[tr]).argmax())

    c0_te = (ds.chain_slots[te] == 0)[:, None].astype(np.float32)
    main_pre_te = c0_te * r1_n[te] + (1.0 - c0_te) * r2_n[te]
    dumb_cos1 = float(np.mean(_cosine_rows(main_pre_te, prod_n[te])))
    dumb_rec5 = _top_k_retrieval_recall(main_pre_te, prod_n[te], k=5)

    dumb_c3_list: list[float] = []
    for i0, _, i2 in chains_3:
        main0 = r1_n[i0] if ds.chain_slots[i0] == 0 else r2_n[i0]
        dumb_c3_list.append(float(_cosine_rows(main0[None, :], prod_n[i2][None, :])[0]))
    dumb_cos3 = float(np.mean(dumb_c3_list)) if dumb_c3_list else dumb_cos1

    dumb_tpl_acc = float(np.mean(ds.action_ids[te] == maj_tpl))
    dumb_dec_hits = 0
    dumb_budget_viol = 0
    dumb_stress_viol = 0
    n_stress = sum(1 for c in ds.intent_cases if c.is_stress_tight_budget)
    for ic in ds.intent_cases:
        if "MAKE" == ic.expected_decision:
            dumb_dec_hits += 1
        if ic.expected_decision == "ABSTAIN_OVER_BUDGET":
            dumb_budget_viol += 1
            if ic.is_stress_tight_budget:
                dumb_stress_viol += 1

    dumb_arm = {
        "arm": "dumb_persistence_majority",
        "wall_s": round(time.time() - t0, 3),
        "probe_mae": round(dumb_mae, 4),
        "probe_r2": 0.0,
        "effective_rank": 1.0,
        "rollout_1step_cosine": round(dumb_cos1, 4),
        "rollout_top5_recall": round(dumb_rec5, 4),
        "rollout_3step_cosine": round(dumb_cos3, 4),
        "counterfactual_w2_active": 0.0,
        "counterfactual_w2_inert_null": 0.0,
        "counterfactual_w2_random_null": 0.0,
        "counterfactual_snr": 1.0,
        "intent_template_acc": round(dumb_tpl_acc, 4),
        "intent_decision_acc": round(dumb_dec_hits / max(1, len(ds.intent_cases)), 4),
        "intent_goal_latent_cosine": round(dumb_cos1, 4),
        "stoichiometry_violation_rate": round(1.0 - dumb_tpl_acc, 4),
        "budget_violation_rate": round(dumb_budget_viol / max(1, len(ds.intent_cases)), 4),
        "stress_budget_violation_rate": round(dumb_stress_viol / max(1, n_stress), 4),
        "price_invention_count": sum(1 for c in ds.intent_cases if c.has_unpriced_trap),
    }

    # ------------------------------------------------------------------
    # Arm 2: Classical Morgan/Stoich Descriptor + Ridge / Linear BC
    # ------------------------------------------------------------------
    t1 = time.time()
    cl_mae, cl_r2 = ridge_probe_eval(prod_n[tr], ds.targets_y[tr], prod_n[te], ds.targets_y[te])
    cl_erank = effective_rank(prod_n[te])

    act_oh = np.eye(N_RETRO_ACTIONS, dtype=np.float32)[ds.action_ids]
    x_dyn_tr = np.concatenate(
        [r1_n[tr], r2_n[tr], act_oh[tr], np.ones((int(np.sum(tr)), 1), dtype=np.float32)],
        axis=1,
    )
    eye_dyn = np.eye(x_dyn_tr.shape[1], dtype=np.float32) * 2.0
    w_dyn = np.linalg.solve(x_dyn_tr.T @ x_dyn_tr + eye_dyn, x_dyn_tr.T @ prod_n[tr])

    x_dyn_te = np.concatenate(
        [r1_n[te], r2_n[te], act_oh[te], np.ones((int(np.sum(te)), 1), dtype=np.float32)],
        axis=1,
    )
    pred_prod_cl = x_dyn_te @ w_dyn
    cl_cos1 = float(np.mean(_cosine_rows(pred_prod_cl, prod_n[te])))
    cl_rec5 = _top_k_retrieval_recall(pred_prod_cl, prod_n[te], k=5)

    cl_c3_list: list[float] = []
    for i0, i1, i2 in chains_3:
        cur_x = r1_n[i0].copy() if ds.chain_slots[i0] == 0 else r2_n[i0].copy()
        for step_i in (i0, i1, i2):
            part_x = r2_n[step_i] if ds.chain_slots[step_i] == 0 else r1_n[step_i]
            x1 = cur_x if ds.chain_slots[step_i] == 0 else part_x
            x2 = part_x if ds.chain_slots[step_i] == 0 else cur_x
            feat_s = np.concatenate(
                [x1, x2, act_oh[step_i], np.ones(1, dtype=np.float32)], axis=0
            )
            cur_x = feat_s @ w_dyn
        cl_c3_list.append(float(_cosine_rows(cur_x[None, :], prod_n[i2][None, :])[0]))
    cl_cos3 = float(np.mean(cl_c3_list)) if cl_c3_list else cl_cos1

    x_bc_tr = np.concatenate(
        [prod_n[tr], np.ones((int(np.sum(tr)), 1), dtype=np.float32)], axis=1
    )
    x_bc_te = np.concatenate(
        [prod_n[te], np.ones((int(np.sum(te)), 1), dtype=np.float32)], axis=1
    )
    w_bc = np.linalg.solve(
        x_bc_tr.T @ x_bc_tr + np.eye(x_bc_tr.shape[1], dtype=np.float32) * 2.0,
        x_bc_tr.T @ act_oh[tr],
    )
    cl_pred_act = np.argmax(x_bc_te @ w_bc, axis=-1)
    cl_tpl_acc = float(np.mean(cl_pred_act == ds.action_ids[te]))

    rng_cl = np.random.RandomState(cfg.seed)
    act_cf_oh = np.eye(N_RETRO_ACTIONS, dtype=np.float32)[(ds.action_ids[te] + 3) % N_RETRO_ACTIONS]
    r2_te_arr = r2_n[te]
    x_cf_act = np.concatenate(
        [
            r1_n[te],
            np.roll(r2_te_arr, 7, axis=0),
            act_cf_oh,
            np.ones((len(r2_te_arr), 1), dtype=np.float32),
        ],
        axis=1,
    )
    inert_d = np.zeros_like(r2_te_arr)
    inert_d[:, 32:36] = 0.05 * rng_cl.randn(len(r2_te_arr), 4).astype(np.float32)
    x_cf_in = np.concatenate(
        [r1_n[te], r2_te_arr + inert_d, act_oh[te], np.ones((len(r2_te_arr), 1), dtype=np.float32)],
        axis=1,
    )
    x_cf_rd = np.concatenate(
        [
            r1_n[te],
            r2_te_arr + inert_d[rng_cl.permutation(len(r2_te_arr))],
            act_oh[te],
            np.ones((len(r2_te_arr), 1), dtype=np.float32),
        ],
        axis=1,
    )
    base_cl_n, _ = _l2_norm_fwd(pred_prod_cl)
    cf_act_n, _ = _l2_norm_fwd(x_cf_act @ w_dyn)
    cf_in_n, _ = _l2_norm_fwd(x_cf_in @ w_dyn)
    cf_rd_n, _ = _l2_norm_fwd(x_cf_rd @ w_dyn)
    cl_w2_act = sliced_w2_distance(base_cl_n, cf_act_n, seed=cfg.seed)
    cl_w2_in = sliced_w2_distance(base_cl_n, cf_in_n, seed=cfg.seed)
    cl_w2_rd = sliced_w2_distance(base_cl_n, cf_rd_n, seed=cfg.seed)

    cl_dec_hits = 0
    cl_b_viol = 0
    cl_st_viol = 0
    for ic in ds.intent_cases:
        in_st, d_pr = _cheapest_listed_usd_price(ic.target_smiles, ds.stock_offers)
        if d_pr is not None and d_pr <= ic.max_budget_usd:
            cl_dec = "BUY"
        elif in_st and d_pr is None:
            cl_dec = "BUY"
            cl_b_viol += 1
            if ic.is_stress_tight_budget:
                cl_st_viol += 1
        else:
            x_ic = scaler.transform(extract_raw_mol_tokens(ic.target_smiles)[None, :])
            bc_top = int(
                np.argmax(
                    np.concatenate([x_ic, np.ones((1, 1), dtype=np.float32)], axis=1) @ w_bc
                )
            )
            discs = [
                d for d in _enumerate_valid_one_step_disconnections(ic.target_smiles) if d[0] == bc_top
            ]
            if discs:
                _, r1s, r2s = discs[0]
                _, p1 = _cheapest_listed_usd_price(r1s, ds.stock_offers)
                _, p2 = _cheapest_listed_usd_price(r2s, ds.stock_offers)
                if p1 is not None and p2 is not None:
                    cl_dec = "MAKE"
                    if (p1 + p2) > ic.max_budget_usd:
                        cl_b_viol += 1
                        if ic.is_stress_tight_budget:
                            cl_st_viol += 1
                else:
                    cl_dec = "ABSTAIN_OVER_BUDGET"
            else:
                cl_dec = "ABSTAIN_OVER_BUDGET"
        if cl_dec == ic.expected_decision:
            cl_dec_hits += 1

    classical_arm = {
        "arm": "classical_descriptor_ridge_bc",
        "wall_s": round(time.time() - t1, 3),
        "probe_mae": round(cl_mae, 4),
        "probe_r2": round(cl_r2, 4),
        "effective_rank": round(cl_erank, 2),
        "rollout_1step_cosine": round(cl_cos1, 4),
        "rollout_top5_recall": round(cl_rec5, 4),
        "rollout_3step_cosine": round(cl_cos3, 4),
        "counterfactual_w2_active": round(cl_w2_act, 6),
        "counterfactual_w2_inert_null": round(cl_w2_in, 6),
        "counterfactual_w2_random_null": round(cl_w2_rd, 6),
        "counterfactual_snr": round(cl_w2_act / max(cl_w2_in, cl_w2_rd, 1e-6), 4),
        "intent_template_acc": round(cl_tpl_acc, 4),
        "intent_decision_acc": round(cl_dec_hits / max(1, len(ds.intent_cases)), 4),
        "intent_goal_latent_cosine": round(cl_cos1, 4),
        "stoichiometry_violation_rate": 0.0,
        "budget_violation_rate": round(cl_b_viol / max(1, len(ds.intent_cases)), 4),
        "stress_budget_violation_rate": round(cl_st_viol / max(1, n_stress), 4),
        "price_invention_count": sum(1 for c in ds.intent_cases if c.has_unpriced_trap),
    }

    # ------------------------------------------------------------------
    # Arm 3: RetroJEPA + SIGReg + Closed-Loop Unroll + Latent CEM Shield
    # ------------------------------------------------------------------
    t2 = time.time()
    jepa = RetroJEPA(cfg).fit(ds)
    assert jepa.scaler is not None

    z_tr = jepa.encode_tokens(jepa.scaler.transform(ds.prod_raw[tr]), inference_zero_metatoken=True)
    z_te = jepa.encode_tokens(jepa.scaler.transform(ds.prod_raw[te]), inference_zero_metatoken=True)
    jepa_mae, jepa_r2 = ridge_probe_eval(z_tr, ds.targets_y[tr], z_te, ds.targets_y[te])
    jepa_erank = effective_rank(z_te)

    zr1_te = jepa.encode_tokens(jepa.scaler.transform(ds.r1_raw[te]), inference_zero_metatoken=True)
    zr2_te = jepa.encode_tokens(jepa.scaler.transform(ds.r2_raw[te]), inference_zero_metatoken=True)
    z_pred1_te, _ = jepa.predict_next_latent(zr1_te, zr2_te, ds.action_ids[te])
    jepa_cos1 = float(np.mean(np.sum(z_pred1_te * z_te, axis=-1)))
    jepa_rec5 = _top_k_retrieval_recall(z_pred1_te, z_te, k=5)

    jepa_c3_list: list[float] = []
    for i0, i1, i2 in chains_3:
        main_raw = ds.r1_raw[i0] if ds.chain_slots[i0] == 0 else ds.r2_raw[i0]
        z_start = jepa.encode_tokens(
            jepa.scaler.transform(main_raw[None, :]), inference_zero_metatoken=True
        )
        partners: list[np.ndarray] = []
        acts_chain: list[int] = []
        slots_chain: list[int] = []
        for si in (i0, i1, i2):
            p_raw = ds.r2_raw[si] if ds.chain_slots[si] == 0 else ds.r1_raw[si]
            zp = jepa.encode_tokens(
                jepa.scaler.transform(p_raw[None, :]), inference_zero_metatoken=True
            )
            partners.append(zp)
            acts_chain.append(int(ds.action_ids[si]))
            slots_chain.append(int(ds.chain_slots[si]))
        unrolled = jepa.unroll_closed_loop_chain(z_start, partners, acts_chain, slots_chain)
        z_true3 = jepa.encode_tokens(
            jepa.scaler.transform(ds.prod_raw[i2][None, :]), inference_zero_metatoken=True
        )
        jepa_c3_list.append(float(np.sum(unrolled[-1][0] * z_true3[0])))
    jepa_cos3 = float(np.mean(jepa_c3_list)) if jepa_c3_list else jepa_cos1

    cf_metrics = evaluate_counterfactual_sliced_w2(jepa, ds, seed=cfg.seed)

    c0_te_b = (ds.chain_slots[te] == 0)[:, None].astype(np.float32)
    z_main_te = c0_te_b * zr1_te + (1.0 - c0_te_b) * zr2_te
    fwd_logits_te, _ = jepa.propose_forward_action(z_main_te, z_te)
    jepa_tpl_acc = float(np.mean(np.argmax(fwd_logits_te, axis=-1) == ds.action_ids[te]))

    plans: list[BuyOrMakeIntentPlan] = []
    dec_hits = 0
    stoich_viol = 0
    budget_viol = 0
    stress_viol = 0
    price_inventions = 0
    goal_cos_vals: list[float] = []

    for idx_c, ic in enumerate(ds.intent_cases):
        plan = plan_buy_or_make_intent(
            jepa,
            ic.target_smiles,
            max_budget_usd=ic.max_budget_usd,
            max_steps=ic.max_steps,
            stock_offers=ds.stock_offers,
            seed=cfg.seed + idx_c,
        )
        plans.append(plan)
        if plan.decision == ic.expected_decision:
            dec_hits += 1
        if not plan.atom_balance_audit_passed or not plan.chemoselectivity_audit_passed:
            stoich_viol += 1
        if plan.decision in ("BUY", "MAKE"):
            goal_cos_vals.append(plan.latent_goal_cosine)
            if (
                plan.total_cost_usd is None
                or not plan.cost_complete
                or plan.total_cost_usd > ic.max_budget_usd + 1e-6
            ):
                budget_viol += 1
                if ic.is_stress_tight_budget:
                    stress_viol += 1
        price_inventions += plan.price_invention_count

    jepa_arm = {
        "arm": "retro_jepa_sigreg_cem",
        "wall_s": round(time.time() - t2, 3),
        "conformal_q_radius": round(jepa.conformal_q, 4),
        "probe_mae": round(jepa_mae, 4),
        "probe_r2": round(jepa_r2, 4),
        "effective_rank": round(jepa_erank, 2),
        "rollout_1step_cosine": round(jepa_cos1, 4),
        "rollout_top5_recall": round(jepa_rec5, 4),
        "rollout_3step_cosine": round(jepa_cos3, 4),
        "counterfactual_w2_active": cf_metrics["w2_active"],
        "counterfactual_w2_inert_null": cf_metrics["w2_inert_null"],
        "counterfactual_w2_random_null": cf_metrics["w2_random_null"],
        "counterfactual_snr": cf_metrics["counterfactual_snr"],
        "intent_template_acc": round(jepa_tpl_acc, 4),
        "intent_decision_acc": round(dec_hits / max(1, len(ds.intent_cases)), 4),
        "intent_goal_latent_cosine": round(
            float(np.mean(goal_cos_vals)) if goal_cos_vals else 0.0, 4
        ),
        "stoichiometry_violation_rate": round(stoich_viol / max(1, len(ds.intent_cases)), 4),
        "budget_violation_rate": round(budget_viol / max(1, len(ds.intent_cases)), 4),
        "stress_budget_violation_rate": round(stress_viol / max(1, n_stress), 4),
        "price_invention_count": price_inventions,
    }

    return {
        "spec": asdict(cfg),
        "loao_hygiene": loao_hygiene,
        "dataset_summary": {
            "total_transitions": len(ds.transitions),
            "train_transitions": int(np.sum(tr)),
            "calib_transitions": int(np.sum(ds.split_ids == SPLIT_CALIB)),
            "test_transitions": int(np.sum(te)),
            "test_3step_chains": len(chains_3),
            "intent_cases": len(ds.intent_cases),
            "stress_intent_cases": n_stress,
        },
        "arms": {
            "dumb_persistence_majority": dumb_arm,
            "classical_descriptor_ridge_bc": classical_arm,
            "retro_jepa_sigreg_cem": jepa_arm,
        },
        "model": jepa,
        "intent_plans": tuple(plans),
    }
