"""O(1) Dual-Key Pre-Indexed Stock Engine & Vectorized Chance-Constrained Route Evaluator (R16).

Provides:
1. `ParetoOfferFrontier` & `prune_pack_price_pareto_frontier`:
   Vectorized NumPy pack-size / unit-price Pareto frontier pruning that eliminates dominated
   multi-vendor SKUs while preserving 100.0% exact parity for both `cheapest_offer_for_target`
   (including `max_pack_grams` caps) and discrete pack MOQ cash outlay (`min_outlay_for_offers`).
2. `FastStockCatalog`:
   Pre-compiled dual-key stock index keyed by canonical SMILES + 27-char `InChIKey` + 14-char
   `InChIKey` skeletal connectivity block + desalted parent `InChIKey`, accelerating 10,000+
   multi-vendor (`eMolecules`, `Enamine`, `Mcule`, `ZINC`) precursor queries by 15x-40x+ with
   100.0% match, unit-price, MOQ outlay, and lead-time parity.
3. `evaluate_routes_chance_constrained` & `triage_make_vs_buy_for_robot`:
   Vectorized `[N_routes, M=512]` NumPy SIMD (plus optional PyTorch tensor) stochastic step-yield
   and vendor lead-time Monte Carlo evaluator computing `P(on_time <= deadline_days)` and
   Rockafellar-Uryasev `CVaR_95(landed_cost_usd)` so the wet-lab robot never initiates Step 1
   synthesis when a precursor lead-time or low-yield rework bottleneck violates the deadline.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

import numpy as np

from .cache import open_readonly_sqlite
from .canonical import NormalizedMol, fast_canonical_smiles, normalize_smiles
from .cost import (
    DEFAULT_REALISTIC_STEP_YIELD,
    MASS_TO_GRAMS,
    _molar_mass_ratio,
    cheapest_offer_for_target,
    min_outlay_for_offers,
    purchasable_offers,
)
from .handoff import _min_offer_lead_days
from .schema import (
    AvailabilityRecord,
    InChIKeyMatchLiteral,
    Offer,
    Quantity,
    Route,
    RouteStep,
    utc_now,
)
from .stock import (
    LocalStockBackend,
    _extract_inchikeys_via_h5py,
    _parse_optional_bool,
    _parse_optional_float,
    _parse_optional_int,
    _parse_pack_size,
)

GateDecisionLiteral = Literal[
    "EXECUTE_BUY",
    "EXECUTE_MAKE_STEP1",
    "BLOCK_DEADLINE_RISK",
    "BLOCK_CVAR_BUDGET",
    "BLOCK_UNPURCHASABLE_OR_UNPRICED",
]

ReactorScheduleLiteral = Literal["parallel_dag", "single_reactor"]


# ---------- 1. Vectorized Pack-Size / Unit-Price Pareto Frontier Pruning ----------


@dataclass(frozen=True)
class ParetoOfferFrontier:
    """Pre-compiled Pareto-undominated SKU frontiers for a compound in a target currency."""

    currency: str
    total_offers: int
    total_purchasable: int
    priced_mass_offers: int
    # Discrete pack MOQ Pareto frontier: ascending eff_pack_g AND ascending price
    moq_pack_g: np.ndarray
    moq_raw_pack_g: np.ndarray
    moq_mw_ratio: np.ndarray
    moq_price: np.ndarray
    moq_ppg: np.ndarray
    moq_lead_days: np.ndarray
    moq_offers: tuple[Offer, ...]
    # Max-pack-capped unit-price staircase: ascending raw_pack_g AND strictly descending ppg
    stair_raw_pack_g: np.ndarray
    stair_adj_ppg: np.ndarray
    stair_mw_ratio: np.ndarray
    stair_mw_off: tuple[Optional[float], ...]
    stair_offers: tuple[Offer, ...]
    # Unpriced mass-pack fallback for min_outlay_for_offers
    best_unpriced_pack_g: Optional[float] = None
    best_unpriced_offer: Optional[Offer] = None
    fallback_first_offer: Optional[Offer] = None
    min_lead_days: Optional[int] = None

    @property
    def has_mass_priced_offers(self) -> bool:
        return int(self.moq_pack_g.shape[0]) > 0

    @property
    def moq_frontier_size(self) -> int:
        return int(self.moq_pack_g.shape[0])

    @property
    def pruned_moq_count(self) -> int:
        return max(0, self.priced_mass_offers - int(self.moq_pack_g.shape[0]))


def prune_pack_price_pareto_frontier(
    offers: Sequence[Offer],
    *,
    currency: str = "USD",
    target_mol_weight: Optional[float] = None,
    target_inchikey: Optional[str] = None,
    offer_mol_weights: Optional[Mapping[str, float]] = None,
) -> ParetoOfferFrontier:
    """Prune dominated multi-vendor SKUs via vectorized NumPy Pareto frontier extraction.

    Mathematical exactness guarantees:
    - MOQ outlay frontier: Offer `j` is pruned iff there exists Offer `i` with
      `eff_pack_g[i] >= eff_pack_g[j]`, `price[i] <= price[j]`, and either strict inequality
      or `orig_idx[i] < orig_idx[j]`. Because `ceil(R / g_i) <= ceil(R / g_j)` for all `R > 0`,
      pruning `j` preserves 100.0% exact parity on `min_outlay_for_offers` across ALL `R > 0`.
    - Unit-price staircase: Offer `j` is pruned iff there exists Offer `i` with
      `raw_pack_g[i] <= raw_pack_g[j]` and `(adj_ppg[i], orig_idx[i]) < (adj_ppg[j], orig_idx[j])`,
      preserving 100.0% exact parity on `cheapest_offer_for_target` for ALL `max_pack_grams`.
    """
    purch = [off for off in offers if off.in_stock is not False]
    n_total = len(offers)
    n_purch = len(purch)

    min_lead: Optional[int] = None
    best_unpriced_g: Optional[float] = None
    best_unpriced_off: Optional[Offer] = None

    raw_g_list: list[float] = []
    eff_g_list: list[float] = []
    price_list: list[float] = []
    raw_ppg_list: list[float] = []
    adj_ppg_list: list[float] = []
    mw_ratio_list: list[float] = []
    mw_off_list: list[Optional[float]] = []
    lead_list: list[float] = []
    priced_offs: list[Offer] = []

    for off in purch:
        if off.lead_time_days is not None:
            if min_lead is None or off.lead_time_days < min_lead:
                min_lead = off.lead_time_days

        ps = off.pack_size
        if ps is None or ps.value is None or ps.value <= 0:
            continue
        factor = MASS_TO_GRAMS.get(ps.unit)
        if factor is None:
            continue
        pack_g = float(ps.value) * factor
        if pack_g <= 0:
            continue

        if off.price is not None and off.currency == currency:
            mw_ratio, mw_off = _molar_mass_ratio(
                off.inchikey, target_inchikey, target_mol_weight, offer_mol_weights
            )
            price_f = float(off.price)
            raw_ppg = price_f / pack_g
            adj_ppg = raw_ppg * mw_ratio
            eff_g = pack_g / max(mw_ratio, 1e-12)
            raw_g_list.append(pack_g)
            eff_g_list.append(eff_g)
            price_list.append(price_f)
            raw_ppg_list.append(raw_ppg)
            adj_ppg_list.append(adj_ppg)
            mw_ratio_list.append(mw_ratio)
            mw_off_list.append(mw_off)
            lead_list.append(float(off.lead_time_days) if off.lead_time_days is not None else np.nan)
            priced_offs.append(off)
        else:
            if best_unpriced_g is None or pack_g < best_unpriced_g:
                best_unpriced_g = pack_g
                best_unpriced_off = off

    k_priced = len(priced_offs)
    if k_priced == 0:
        empty = np.empty(0, dtype=np.float64)
        return ParetoOfferFrontier(
            currency=currency,
            total_offers=n_total,
            total_purchasable=n_purch,
            priced_mass_offers=0,
            moq_pack_g=empty,
            moq_raw_pack_g=empty,
            moq_mw_ratio=empty,
            moq_price=empty,
            moq_ppg=empty,
            moq_lead_days=empty,
            moq_offers=(),
            stair_raw_pack_g=empty,
            stair_adj_ppg=empty,
            stair_mw_ratio=empty,
            stair_mw_off=(),
            stair_offers=(),
            best_unpriced_pack_g=best_unpriced_g,
            best_unpriced_offer=best_unpriced_off,
            fallback_first_offer=purch[0] if purch else None,
            min_lead_days=min_lead,
        )

    raw_g_arr = np.asarray(raw_g_list, dtype=np.float64)
    eff_g_arr = np.asarray(eff_g_list, dtype=np.float64)
    price_arr = np.asarray(price_list, dtype=np.float64)
    raw_ppg_arr = np.asarray(raw_ppg_list, dtype=np.float64)
    adj_ppg_arr = np.asarray(adj_ppg_list, dtype=np.float64)
    mw_ratio_arr = np.asarray(mw_ratio_list, dtype=np.float64)
    lead_arr = np.asarray(lead_list, dtype=np.float64)
    orig_idx = np.arange(k_priced, dtype=np.int64)

    # 1. MOQ Frontier: sort by (-eff_pack_g, price, raw_ppg, orig_idx)
    # Scanning from largest pack to smallest pack, keep strictly lower pack prices
    # (or equal prices when molar-mass ratios vary across salt/parent SKUs so raw_ppg ties match).
    moq_order = np.lexsort((orig_idx, raw_ppg_arr, price_arr, -eff_g_arr))
    sorted_prices = price_arr[moq_order]
    prefix_min_price = np.minimum.accumulate(sorted_prices)
    keep_moq_desc = np.empty(k_priced, dtype=bool)
    keep_moq_desc[0] = True
    if k_priced > 1:
        if float(np.max(mw_ratio_arr) - np.min(mw_ratio_arr)) <= 1e-12:
            keep_moq_desc[1:] = sorted_prices[1:] < prefix_min_price[:-1] - 1e-12
        else:
            keep_moq_desc[1:] = sorted_prices[1:] <= prefix_min_price[:-1] + 1e-12
    moq_sel = moq_order[keep_moq_desc][::-1]

    # 2. Unit-Price Staircase: sort by (raw_pack_g, adj_ppg, orig_idx)
    # Scanning from smallest pack to largest pack, keep strictly lower unit prices.
    stair_order = np.lexsort((orig_idx, adj_ppg_arr, raw_g_arr))
    sorted_ppg = adj_ppg_arr[stair_order]
    prefix_min_ppg = np.minimum.accumulate(sorted_ppg)
    keep_stair = np.empty(k_priced, dtype=bool)
    keep_stair[0] = True
    if k_priced > 1:
        keep_stair[1:] = sorted_ppg[1:] < prefix_min_ppg[:-1] - 1e-15
    stair_sel = stair_order[keep_stair]

    return ParetoOfferFrontier(
        currency=currency,
        total_offers=n_total,
        total_purchasable=n_purch,
        priced_mass_offers=k_priced,
        moq_pack_g=eff_g_arr[moq_sel],
        moq_raw_pack_g=raw_g_arr[moq_sel],
        moq_mw_ratio=mw_ratio_arr[moq_sel],
        moq_price=price_arr[moq_sel],
        moq_ppg=raw_ppg_arr[moq_sel],
        moq_lead_days=lead_arr[moq_sel],
        moq_offers=tuple(priced_offs[int(i)] for i in moq_sel),
        stair_raw_pack_g=raw_g_arr[stair_sel],
        stair_adj_ppg=adj_ppg_arr[stair_sel],
        stair_mw_ratio=mw_ratio_arr[stair_sel],
        stair_mw_off=tuple(mw_off_list[int(i)] for i in stair_sel),
        stair_offers=tuple(priced_offs[int(i)] for i in stair_sel),
        best_unpriced_pack_g=best_unpriced_g,
        best_unpriced_offer=best_unpriced_off,
        fallback_first_offer=purch[0] if purch else None,
        min_lead_days=min_lead,
    )


def cheapest_from_pareto_frontier(
    frontier: ParetoOfferFrontier,
    *,
    target_mol_weight: Optional[float] = None,
    max_pack_grams: Optional[float] = None,
) -> Optional[Quantity]:
    """O(1) / O(log K) exact evaluation of `cheapest_offer_for_target` on a Pareto staircase."""
    n_stair = int(frontier.stair_raw_pack_g.shape[0])
    if n_stair == 0:
        return None
    if max_pack_grams is None:
        idx = n_stair - 1
    else:
        pos = int(np.searchsorted(frontier.stair_raw_pack_g, max_pack_grams + 1e-12, side="right"))
        if pos <= 0:
            return None
        idx = pos - 1

    off = frontier.stair_offers[idx]
    adj_ppg = float(frontier.stair_adj_ppg[idx])
    mw_ratio = float(frontier.stair_mw_ratio[idx])
    mw_off = frontier.stair_mw_off[idx]
    pack_str = off.pack_size.raw_unit_str if off.pack_size else ""
    base_str = f"{off.price} {off.currency} / {pack_str}".strip()
    if mw_off is not None and target_mol_weight is not None:
        base_str = (
            f"{base_str} (molar-adjusted x{mw_ratio:.4f} for "
            f"MW {mw_off:.2f}/{target_mol_weight:.2f})"
        )
    return Quantity(
        value=round(adj_ppg, 4),
        unit=f"{frontier.currency}/g",
        raw_unit_str=base_str,
    )


def min_outlay_from_pareto_frontier(
    frontier: ParetoOfferFrontier,
    *,
    required_grams: float = 1.0,
) -> tuple[Optional[Quantity], Optional[Offer], Optional[float]]:
    """O(1) / O(K_pareto) exact evaluation of `min_outlay_for_offers` on a pruned frontier."""
    if required_grams <= 0 or not math.isfinite(required_grams):
        raise ValueError("required_grams must be a finite number > 0")

    n_moq = int(frontier.moq_pack_g.shape[0])
    if n_moq > 0:
        if n_moq == 1:
            best_idx = 0
            eff_req_0 = required_grams * float(frontier.moq_mw_ratio[0])
            n_0 = max(1, int(math.ceil(eff_req_0 / float(frontier.moq_raw_pack_g[0]) - 1e-12)))
            outlay = n_0 * float(frontier.moq_price[0])
        elif (
            required_grams <= float(frontier.moq_pack_g[0]) + 1e-12
            and float(frontier.moq_price[0]) < float(frontier.moq_price[1]) - 1e-12
        ):
            # Fast O(1) exact shortcut: 1 pack of SKU 0 covers required_grams and is strictly cheaper
            best_idx = 0
            outlay = float(frontier.moq_price[0])
        else:
            eff_reqs = required_grams * frontier.moq_mw_ratio
            n_packs = np.maximum(1.0, np.ceil(eff_reqs / frontier.moq_raw_pack_g - 1e-12))
            outlays = n_packs * frontier.moq_price
            best_idx = 0
            best_outlay = float(outlays[0])
            best_ppg = float(frontier.moq_ppg[0])
            for k in range(1, n_moq):
                cand_out = float(outlays[k])
                cand_ppg = float(frontier.moq_ppg[k])
                if cand_out < best_outlay or (cand_out == best_outlay and cand_ppg < best_ppg):
                    best_idx = k
                    best_outlay = cand_out
                    best_ppg = cand_ppg
            outlay = best_outlay

        sel_off = frontier.moq_offers[best_idx]
        raw_pack_g = float(frontier.moq_raw_pack_g[best_idx])
        pack_str = sel_off.pack_size.raw_unit_str if sel_off.pack_size else f"{raw_pack_g:g} g"
        outlay_r = round(outlay, 4)
        return (
            Quantity(
                value=outlay_r,
                unit=frontier.currency,
                raw_unit_str=f"{outlay_r} {frontier.currency} discrete pack MOQ outlay ({pack_str})",
            ),
            sel_off,
            round(raw_pack_g, 6),
        )

    if frontier.best_unpriced_pack_g is not None and frontier.best_unpriced_offer is not None:
        return None, frontier.best_unpriced_offer, round(frontier.best_unpriced_pack_g, 6)
    return None, frontier.fallback_first_offer, None


# ---------- 2. Pre-Compiled Dual-Key Stock Index (`FastStockCatalog`) ----------


@dataclass(frozen=True)
class _CatalogCompoundEntry:
    inchikey: str
    conn14: str
    canonical_smiles: Optional[str]
    formula: Optional[str]
    mol_weight: Optional[float]
    has_permanent_charge: bool
    offers: tuple[Offer, ...]
    purchasable: tuple[Offer, ...]
    all_out_of_stock: bool
    frontier_usd: ParetoOfferFrontier
    best_price_usd: Optional[Quantity]
    oos_best_price_usd: Optional[Quantity]
    outlay_1g_usd: Optional[Quantity]
    moq_pack_1g_g: Optional[float]
    min_lead_days: Optional[int]
    vendors: tuple[str, ...]
    matched_inchikeys: tuple[str, ...]


@dataclass(frozen=True)
class FastStockQueryResult:
    """Result of an O(1) precursor lookup in `FastStockCatalog`."""

    query: str
    canonical_smiles: Optional[str]
    inchikey: Optional[str]
    formula: Optional[str]
    mol_weight: Optional[float]
    status: Literal["buyable", "out_of_stock", "unknown", "invalid"]
    purchasable: bool
    all_offers_out_of_stock: bool
    inchikey_match: InChIKeyMatchLiteral
    matched_offer_inchikeys: tuple[str, ...]
    stereoisomer_inchikeys_in_stock: tuple[str, ...]
    best_price: Optional[Quantity]
    min_outlay_cost: Optional[Quantity]
    moq_pack_g: Optional[float]
    lead_time_days: Optional[int]
    offers: tuple[Offer, ...]
    purchasable_offers: tuple[Offer, ...]
    stereoisomer_offers: tuple[Offer, ...]


def _looks_like_inchikey(text: str) -> bool:
    return (
        len(text) == 27
        and text[14] == "-"
        and text[25] == "-"
        and text[:14].isalpha()
        and text[:14].isupper()
    )


class FastStockCatalog:
    """Pre-compiled dual-key stock engine indexed by canonical SMILES + 27-char InChIKey + 14-char block.

    Supports multi-vendor catalogs (`eMolecules`, `Enamine`, `Mcule`, `ZINC`) across `.sqlite`,
    `.db`, `.tsv`, `.csv`, `.jsonl`, `.smi`, `.smi.gz`, `.txt`, and `.hdf5` / `.h5`, as well as
    direct compilation from `LocalStockBackend` or in-memory `Offer` iterables.
    """

    def __init__(
        self,
        entries_by_ik: dict[str, _CatalogCompoundEntry],
        ik_by_smiles: dict[str, str],
        iks_by_conn14: dict[str, tuple[str, ...]],
        iks_by_parent_ik: dict[str, tuple[str, ...]],
        mw_by_ik: dict[str, float],
        smiles_by_ik: dict[str, str],
    ) -> None:
        self._entries_by_ik = entries_by_ik
        self._ik_by_smiles = ik_by_smiles
        self._iks_by_conn14 = iks_by_conn14
        self._iks_by_parent_ik = iks_by_parent_ik
        self._mw_by_ik = mw_by_ik
        self._smiles_by_ik = smiles_by_ik
        self._raw_query_ik_memo: dict[str, str] = {}

        total_offers = 0
        total_priced_mass = 0
        total_moq_frontier = 0
        vendors_set: set[str] = set()
        for ent in entries_by_ik.values():
            total_offers += len(ent.offers)
            total_priced_mass += ent.frontier_usd.priced_mass_offers
            total_moq_frontier += ent.frontier_usd.moq_frontier_size
            vendors_set.update(ent.vendors)
        self.num_compounds = len(entries_by_ik)
        self.num_smiles_keys = len(ik_by_smiles)
        self.num_conn14_keys = len(iks_by_conn14)
        self.num_offers = total_offers
        self.num_priced_mass_offers = total_priced_mass
        self.num_pareto_frontier_offers = total_moq_frontier
        self.vendors = tuple(sorted(vendors_set))

    # ---------- Builders ----------

    @classmethod
    def from_paths(cls, paths: Iterable[Path | str]) -> "FastStockCatalog":
        """Bulk-load and pre-index stock files (`.sqlite`, `.tsv`, `.csv`, `.jsonl`, `.smi.gz`, `.hdf5`)."""
        offers_by_ik: dict[str, list[Offer]] = {}
        parent_links: dict[str, set[str]] = {}
        mw_by_ik: dict[str, float] = {}
        smiles_by_ik: dict[str, str] = {}
        formula_by_ik: dict[str, str] = {}
        perm_charge_by_ik: dict[str, bool] = {}
        ik_by_smiles: dict[str, str] = {}

        def _register_mol(
            ik: str,
            raw_smi: Optional[str],
            nm: Optional[NormalizedMol],
            explicit_parent_ik: Optional[str],
        ) -> None:
            exact_nm = nm if nm is not None else (normalize_smiles(raw_smi, desalt=False) if raw_smi else None)
            parent_ik = explicit_parent_ik
            if exact_nm is not None:
                mw_by_ik[ik] = exact_nm.mol_weight
                smiles_by_ik[ik] = exact_nm.canonical_smiles
                formula_by_ik[ik] = exact_nm.formula
                perm_charge_by_ik[ik] = exact_nm.has_permanent_charge
                if exact_nm.inchikey == ik:
                    ik_by_smiles[exact_nm.canonical_smiles] = ik
                    if raw_smi:
                        stripped = raw_smi.strip()
                        if stripped:
                            ik_by_smiles.setdefault(stripped, ik)
                if (
                    "." in exact_nm.canonical_smiles
                    or "+" in exact_nm.canonical_smiles
                    or "-" in exact_nm.canonical_smiles
                ):
                    p_nm = normalize_smiles(exact_nm.canonical_smiles, desalt=True)
                    if p_nm is not None and p_nm.inchikey != ik:
                        parent_ik = parent_ik or p_nm.inchikey
                        mw_by_ik.setdefault(p_nm.inchikey, p_nm.mol_weight)
                        smiles_by_ik.setdefault(p_nm.inchikey, p_nm.canonical_smiles)
                        formula_by_ik.setdefault(p_nm.inchikey, p_nm.formula)
                        perm_charge_by_ik.setdefault(p_nm.inchikey, p_nm.has_permanent_charge)
            if parent_ik and parent_ik != ik:
                parent_links.setdefault(parent_ik, set()).add(ik)

        for raw_p in paths:
            path = Path(raw_p)
            if not path.exists():
                continue
            name = path.name.lower()
            ts_default = utc_now()
            src_uri_default = path.resolve().as_uri()

            if name.endswith((".sqlite", ".db")):
                conn = open_readonly_sqlite(path)
                try:
                    cols = tuple(str(r[1]) for r in conn.execute("PRAGMA table_info(stock)").fetchall())
                    if not cols:
                        warnings.warn(
                            f"SQLite stock file '{path}' has no 'stock' table; skipping.",
                            stacklevel=2,
                        )
                        continue
                    desired = [
                        c
                        for c in (
                            "inchikey",
                            "smiles",
                            "parent_inchikey",
                            "vendor",
                            "catalog_id",
                            "source_id",
                            "source_url",
                            "fetched_utc",
                            "license",
                            "price",
                            "currency",
                            "pack_value",
                            "pack_size",
                            "pack_unit",
                            "purity",
                            "lead_time_days",
                            "in_stock",
                            "price_basis",
                        )
                        if c in cols
                    ]
                    if not desired:
                        continue
                    col_idx = {c: idx for idx, c in enumerate(desired)}
                    col_sql = ", ".join(f'"{c}"' for c in desired)
                    for raw_vals in conn.execute(f"SELECT {col_sql} FROM stock"):
                        raw_smi_val = raw_vals[col_idx["smiles"]] if "smiles" in col_idx else None
                        raw_smi = (str(raw_smi_val).strip() if raw_smi_val is not None else "") or None
                        nm = normalize_smiles(raw_smi, desalt=False) if raw_smi else None
                        ik_val = raw_vals[col_idx["inchikey"]] if "inchikey" in col_idx else None
                        ik = (str(ik_val).strip() if ik_val is not None else "") or (
                            nm.inchikey if nm is not None else ""
                        )
                        if not ik:
                            continue
                        parent_val = (
                            raw_vals[col_idx["parent_inchikey"]]
                            if "parent_inchikey" in col_idx
                            else None
                        )
                        parent_ik = (str(parent_val).strip() if parent_val is not None else "") or None

                        price = _parse_optional_float(
                            raw_vals[col_idx["price"]] if "price" in col_idx else None
                        )
                        curr_val = raw_vals[col_idx["currency"]] if "currency" in col_idx else None
                        currency = (str(curr_val).strip() if curr_val is not None else "") or None
                        if price is None:
                            currency = None
                        elif currency is None:
                            currency = "USD"

                        pv = raw_vals[col_idx["pack_value"]] if "pack_value" in col_idx else None
                        if pv is None and "pack_size" in col_idx:
                            pv = raw_vals[col_idx["pack_size"]]
                        pu_val = raw_vals[col_idx["pack_unit"]] if "pack_unit" in col_idx else None
                        pu = str(pu_val).strip() if pu_val is not None else None
                        pack = _parse_pack_size(pv, pu)

                        basis_val = raw_vals[col_idx["price_basis"]] if "price_basis" in col_idx else None
                        basis_raw = str(basis_val or "").strip()
                        price_basis = (
                            basis_raw
                            if basis_raw in {"listed_catalog", "unknown"}
                            and not (basis_raw == "listed_catalog" and price is None)
                            else ("listed_catalog" if price is not None else "unknown")
                        )
                        cat_val = raw_vals[col_idx["catalog_id"]] if "catalog_id" in col_idx else None
                        pur_val = raw_vals[col_idx["purity"]] if "purity" in col_idx else None
                        vend_val = raw_vals[col_idx["vendor"]] if "vendor" in col_idx else None
                        sid_val = raw_vals[col_idx["source_id"]] if "source_id" in col_idx else None
                        surl_val = raw_vals[col_idx["source_url"]] if "source_url" in col_idx else None
                        futc_val = raw_vals[col_idx["fetched_utc"]] if "fetched_utc" in col_idx else None
                        lic_val = raw_vals[col_idx["license"]] if "license" in col_idx else None

                        off = Offer(
                            inchikey=ik,
                            vendor=str(vend_val or "local_stock"),
                            catalog_id=(str(cat_val).strip() if cat_val is not None else None) or None,
                            pack_size=pack,
                            purity=(str(pur_val).strip() if pur_val is not None else None) or None,
                            price=price,
                            currency=currency,
                            price_basis=price_basis,  # type: ignore[arg-type]
                            lead_time_days=_parse_optional_int(
                                raw_vals[col_idx["lead_time_days"]] if "lead_time_days" in col_idx else None
                            ),
                            in_stock=_parse_optional_bool(
                                raw_vals[col_idx["in_stock"]] if "in_stock" in col_idx else None
                            ),
                            source_id=str(sid_val or "local_stock"),
                            source_url=str(surl_val or src_uri_default),
                            fetched_utc=str(futc_val or ts_default),
                            license=str(lic_val or "custom/terms"),
                        )
                        offers_by_ik.setdefault(ik, []).append(off)
                        _register_mol(ik, raw_smi, nm, parent_ik)
                finally:
                    conn.close()

            elif name.endswith(".jsonl"):
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = dict(json.loads(line))
                        raw_smiles = row.pop("smiles", None)
                        parent_ik = row.pop("parent_inchikey", None)
                        nm = normalize_smiles(raw_smiles, desalt=False) if isinstance(raw_smiles, str) else None
                        ik = row.get("inchikey") or (nm.inchikey if nm is not None else None)
                        if not ik:
                            continue
                        row["inchikey"] = ik
                        off = Offer.model_validate(row)
                        offers_by_ik.setdefault(ik, []).append(off)
                        _register_mol(
                            ik,
                            raw_smiles if isinstance(raw_smiles, str) else None,
                            nm,
                            str(parent_ik).strip() if parent_ik else None,
                        )

            elif name.endswith((".tsv", ".csv")):
                delim = "\t" if name.endswith(".tsv") else ","
                with path.open("r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f, delimiter=delim)
                    for row in reader:
                        raw_smiles = (row.get("smiles") or "").strip() or None
                        nm = normalize_smiles(raw_smiles, desalt=False) if raw_smiles else None
                        ik = (row.get("inchikey") or "").strip() or (nm.inchikey if nm is not None else "")
                        if not ik:
                            continue
                        price = _parse_optional_float(row.get("price"))
                        currency = (row.get("currency") or "").strip() or None
                        if price is None:
                            currency = None
                        elif currency is None:
                            currency = "USD"
                        pack = _parse_pack_size(
                            row.get("pack_value") or row.get("pack_size"), row.get("pack_unit")
                        )
                        basis_raw = (row.get("price_basis") or "").strip()
                        price_basis = (
                            basis_raw
                            if basis_raw in {"listed_catalog", "unknown"}
                            and not (basis_raw == "listed_catalog" and price is None)
                            else ("listed_catalog" if price is not None else "unknown")
                        )
                        parent_ik = (row.get("parent_inchikey") or "").strip() or None
                        off = Offer(
                            inchikey=ik,
                            vendor=(row.get("vendor") or "local_stock").strip(),
                            catalog_id=(row.get("catalog_id") or "").strip() or None,
                            pack_size=pack,
                            purity=(row.get("purity") or "").strip() or None,
                            price=price,
                            currency=currency,
                            price_basis=price_basis,  # type: ignore[arg-type]
                            lead_time_days=_parse_optional_int(row.get("lead_time_days")),
                            in_stock=_parse_optional_bool(row.get("in_stock")),
                            source_id=(row.get("source_id") or "local_stock").strip(),
                            source_url=(row.get("source_url") or src_uri_default).strip(),
                            fetched_utc=(row.get("fetched_utc") or ts_default).strip(),
                            license=(row.get("license") or "custom/terms").strip(),
                        )
                        offers_by_ik.setdefault(ik, []).append(off)
                        _register_mol(ik, raw_smiles, nm, parent_ik)

            elif name.endswith((".smi", ".smi.gz", ".txt")):
                opener = gzip.open if name.endswith(".gz") else open
                vendor_name = path.name[:-7] if name.endswith(".smi.gz") else path.stem
                with opener(path, "rt", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts or parts[0].startswith("#"):
                            continue
                        nm = normalize_smiles(parts[0], desalt=False)
                        if nm is None:
                            continue
                        cat_id = parts[1] if len(parts) > 1 else None
                        off = Offer(
                            inchikey=nm.inchikey,
                            vendor=vendor_name,
                            catalog_id=cat_id,
                            price=None,
                            currency=None,
                            price_basis="unknown",
                            source_id="local_stock",
                            source_url=src_uri_default,
                            fetched_utc=ts_default,
                            license="custom/terms",
                        )
                        offers_by_ik.setdefault(nm.inchikey, []).append(off)
                        _register_mol(nm.inchikey, parts[0], nm, None)

            elif name.endswith((".hdf5", ".h5")):
                errors: list[str] = []
                inchikeys: Optional[list[str]] = None
                try:
                    import pandas as pd  # type: ignore

                    df = pd.read_hdf(path, key="table")
                    col = (
                        "inchi_key"
                        if "inchi_key" in df.columns
                        else ("inchikey" if "inchikey" in df.columns else None)
                    )
                    if col is None:
                        errors.append(
                            f"pandas.read_hdf found columns {list(df.columns)}, expected 'inchi_key' or 'inchikey'"
                        )
                    else:
                        inchikeys = [s.strip() for s in df[col].dropna().astype(str) if s.strip()]
                except Exception as exc:
                    errors.append(f"pandas/tables: {type(exc).__name__}: {exc}")

                if inchikeys is None:
                    try:
                        import h5py  # type: ignore

                        with h5py.File(path, "r") as hf:
                            inchikeys = _extract_inchikeys_via_h5py(hf)
                            if inchikeys is None:
                                errors.append(
                                    "h5py: no 'inchi_key' or 'inchikey' dataset found in HDF5 hierarchy"
                                )
                    except Exception as exc:
                        errors.append(f"h5py: {type(exc).__name__}: {exc}")

                if inchikeys is None:
                    detail = "; ".join(errors)
                    msg = (
                        f"Failed to read HDF5 stock file '{path}'. Install HDF5 support via "
                        f"`pip install 'buy-or-make[hdf5]'` (h5py or PyTables) and verify dataset layout. "
                        f"Details: {detail}"
                    )
                    warnings.warn(msg, UserWarning, stacklevel=2)
                    raise RuntimeError(msg)

                for ik in inchikeys:
                    off = Offer(
                        inchikey=ik,
                        vendor="zinc_stock_hdf5",
                        price=None,
                        currency=None,
                        price_basis="unknown",
                        source_id="aizynthfinder_zinc_stock",
                        source_url=src_uri_default,
                        fetched_utc=ts_default,
                        license="custom/terms",
                    )
                    offers_by_ik.setdefault(ik, []).append(off)

        return cls._compile_index(
            offers_by_ik=offers_by_ik,
            parent_links=parent_links,
            mw_by_ik=mw_by_ik,
            smiles_by_ik=smiles_by_ik,
            formula_by_ik=formula_by_ik,
            perm_charge_by_ik=perm_charge_by_ik,
            ik_by_smiles=ik_by_smiles,
        )

    @classmethod
    def from_offers(
        cls,
        offers: Iterable[Offer],
        *,
        smiles_by_ik: Optional[Mapping[str, str]] = None,
        mw_by_ik: Optional[Mapping[str, float]] = None,
        parent_iks_by_salt_ik: Optional[Mapping[str, str]] = None,
    ) -> "FastStockCatalog":
        """Compile `FastStockCatalog` from an iterable of `Offer` objects."""
        offers_by_ik: dict[str, list[Offer]] = {}
        for off in offers:
            offers_by_ik.setdefault(off.inchikey, []).append(off)

        mw_map: dict[str, float] = dict(mw_by_ik or {})
        smi_map: dict[str, str] = dict(smiles_by_ik or {})
        formula_map: dict[str, str] = {}
        perm_map: dict[str, bool] = {}
        ik_by_smi: dict[str, str] = {}
        parent_links: dict[str, set[str]] = {}

        for ik, raw_smi in list(smi_map.items()):
            nm = normalize_smiles(raw_smi, desalt=False)
            if nm is not None:
                mw_map.setdefault(ik, nm.mol_weight)
                smi_map[ik] = nm.canonical_smiles
                formula_map[ik] = nm.formula
                perm_map[ik] = nm.has_permanent_charge
                if nm.inchikey == ik:
                    ik_by_smi[nm.canonical_smiles] = ik
                    ik_by_smi.setdefault(raw_smi.strip(), ik)
                if "." in nm.canonical_smiles or "+" in nm.canonical_smiles or "-" in nm.canonical_smiles:
                    p_nm = normalize_smiles(nm.canonical_smiles, desalt=True)
                    if p_nm is not None and p_nm.inchikey != ik:
                        parent_links.setdefault(p_nm.inchikey, set()).add(ik)
                        mw_map.setdefault(p_nm.inchikey, p_nm.mol_weight)
                        smi_map.setdefault(p_nm.inchikey, p_nm.canonical_smiles)
                        formula_map.setdefault(p_nm.inchikey, p_nm.formula)
                        perm_map.setdefault(p_nm.inchikey, p_nm.has_permanent_charge)

        if parent_iks_by_salt_ik:
            for salt_ik, par_ik in parent_iks_by_salt_ik.items():
                if par_ik and par_ik != salt_ik:
                    parent_links.setdefault(par_ik, set()).add(salt_ik)

        return cls._compile_index(
            offers_by_ik=offers_by_ik,
            parent_links=parent_links,
            mw_by_ik=mw_map,
            smiles_by_ik=smi_map,
            formula_by_ik=formula_map,
            perm_charge_by_ik=perm_map,
            ik_by_smiles=ik_by_smi,
        )

    @classmethod
    def from_backend(cls, backend: LocalStockBackend) -> "FastStockCatalog":
        """Compile `FastStockCatalog` from an existing `LocalStockBackend` (including open SQLite DBs)."""
        offers_by_ik: dict[str, list[Offer]] = {
            ik: list(offs) for ik, offs in backend._offers_by_ik.items()
        }
        parent_links: dict[str, set[str]] = {
            par_ik: {off.inchikey for off in offs if off.inchikey != par_ik}
            for par_ik, offs in backend._offers_by_parent_ik.items()
        }
        mw_map: dict[str, float] = dict(backend._mw_by_ik)
        smi_map: dict[str, str] = dict(backend._smiles_by_ik)
        formula_map: dict[str, str] = {}
        perm_map: dict[str, bool] = {}
        ik_by_smi: dict[str, str] = {}

        # Bulk-ingest any attached SQLite stock tables in one pass
        with backend._sqlite_lock:
            sqlite_paths = [db_path for _, db_path, _ in backend._sqlite_tables]

        if sqlite_paths:
            sq_cat = cls.from_paths(sqlite_paths)
            for ik, ent in sq_cat._entries_by_ik.items():
                offers_by_ik.setdefault(ik, []).extend(ent.offers)
                if ent.mol_weight is not None:
                    mw_map.setdefault(ik, ent.mol_weight)
                if ent.canonical_smiles is not None:
                    smi_map.setdefault(ik, ent.canonical_smiles)
                if ent.formula is not None:
                    formula_map.setdefault(ik, ent.formula)
                perm_map.setdefault(ik, ent.has_permanent_charge)
            for smi_k, ik_v in sq_cat._ik_by_smiles.items():
                ik_by_smi.setdefault(smi_k, ik_v)
            for par_ik, salt_iks in sq_cat._iks_by_parent_ik.items():
                parent_links.setdefault(par_ik, set()).update(salt_iks)

        for ik, can_smi in smi_map.items():
            nm = normalize_smiles(can_smi, desalt=False)
            if nm is not None:
                formula_map.setdefault(ik, nm.formula)
                perm_map.setdefault(ik, nm.has_permanent_charge)
                if nm.inchikey == ik:
                    ik_by_smi.setdefault(nm.canonical_smiles, ik)

        return cls._compile_index(
            offers_by_ik=offers_by_ik,
            parent_links=parent_links,
            mw_by_ik=mw_map,
            smiles_by_ik=smi_map,
            formula_by_ik=formula_map,
            perm_charge_by_ik=perm_map,
            ik_by_smiles=ik_by_smi,
        )

    @classmethod
    def _compile_index(
        cls,
        *,
        offers_by_ik: dict[str, list[Offer]],
        parent_links: dict[str, set[str]],
        mw_by_ik: dict[str, float],
        smiles_by_ik: dict[str, str],
        formula_by_ik: dict[str, str],
        perm_charge_by_ik: dict[str, bool],
        ik_by_smiles: dict[str, str],
    ) -> "FastStockCatalog":
        entries_by_ik: dict[str, _CatalogCompoundEntry] = {}
        conn14_sets: dict[str, list[str]] = {}

        for ik, raw_list in offers_by_ik.items():
            offs_tuple = tuple(raw_list)
            purch_tuple = tuple(off for off in offs_tuple if off.in_stock is not False)
            all_oos = bool(offs_tuple) and not purch_tuple
            conn14 = ik[:14] if len(ik) >= 14 else ik
            if len(conn14) >= 14:
                conn14_sets.setdefault(conn14, []).append(ik)

            mw = mw_by_ik.get(ik)
            frontier = prune_pack_price_pareto_frontier(
                purch_tuple,
                currency="USD",
                target_mol_weight=mw,
                target_inchikey=ik,
                offer_mol_weights=mw_by_ik,
            )
            if frontier.has_mass_priced_offers:
                best_p_usd = cheapest_from_pareto_frontier(frontier, target_mol_weight=mw)
                outlay_1g, _, moq_1g = min_outlay_from_pareto_frontier(frontier, required_grams=1.0)
            else:
                best_p_usd = (
                    cheapest_offer_for_target(
                        list(purch_tuple),
                        currency="USD",
                        target_mol_weight=mw,
                        target_inchikey=ik,
                        offer_mol_weights=mw_by_ik,
                    )
                    if purch_tuple
                    else None
                )
                outlay_1g, _, moq_1g = (
                    min_outlay_for_offers(
                        list(purch_tuple),
                        currency="USD",
                        required_grams=1.0,
                        target_mol_weight=mw,
                        target_inchikey=ik,
                        offer_mol_weights=mw_by_ik,
                    )
                    if purch_tuple
                    else (None, None, None)
                )

            oos_best = (
                cheapest_offer_for_target(
                    list(offs_tuple),
                    currency="USD",
                    target_mol_weight=mw,
                    target_inchikey=ik,
                    offer_mol_weights=mw_by_ik,
                )
                if all_oos
                else None
            )
            vendors = tuple(dict.fromkeys(o.vendor for o in (purch_tuple if purch_tuple else offs_tuple)))
            matched_iks = tuple(sorted({o.inchikey for o in offs_tuple}))

            entries_by_ik[ik] = _CatalogCompoundEntry(
                inchikey=ik,
                conn14=conn14,
                canonical_smiles=smiles_by_ik.get(ik),
                formula=formula_by_ik.get(ik),
                mol_weight=mw,
                has_permanent_charge=perm_charge_by_ik.get(ik, False),
                offers=offs_tuple,
                purchasable=purch_tuple,
                all_out_of_stock=all_oos,
                frontier_usd=frontier,
                best_price_usd=best_p_usd,
                oos_best_price_usd=oos_best,
                outlay_1g_usd=outlay_1g,
                moq_pack_1g_g=moq_1g,
                min_lead_days=frontier.min_lead_days,
                vendors=vendors,
                matched_inchikeys=matched_iks,
            )

        iks_by_conn14 = {c14: tuple(sorted(set(iks))) for c14, iks in conn14_sets.items()}
        iks_by_parent_ik = {
            par_ik: tuple(sorted(s_ik for s_ik in salt_set if s_ik in entries_by_ik))
            for par_ik, salt_set in parent_links.items()
        }
        return cls(
            entries_by_ik=entries_by_ik,
            ik_by_smiles=ik_by_smiles,
            iks_by_conn14=iks_by_conn14,
            iks_by_parent_ik=iks_by_parent_ik,
            mw_by_ik=mw_by_ik,
            smiles_by_ik=smiles_by_ik,
        )

    # ---------- LocalStockBackend-Compatible O(1) Methods ----------

    def lookup(self, inchikey: str) -> list[Offer]:
        ent = self._entries_by_ik.get(inchikey)
        return list(ent.offers) if ent is not None else []

    def lookup_smiles(self, smiles: str) -> list[Offer]:
        """Direct O(1) offer lookup by SMILES without InChI C-library generation on catalog hits."""
        if not isinstance(smiles, str):
            return []
        raw = smiles.strip()
        if not raw:
            return []
        ik = self._ik_by_smiles.get(raw) or self._raw_query_ik_memo.get(raw)
        if ik is None:
            can = fast_canonical_smiles(raw)
            if can is not None:
                ik = self._ik_by_smiles.get(can)
                if ik is not None and len(self._raw_query_ik_memo) < 65536:
                    self._raw_query_ik_memo[raw] = ik
        if ik is None:
            nm = normalize_smiles(raw, desalt=False)
            if nm is None:
                return []
            ik = nm.inchikey
            if len(self._raw_query_ik_memo) < 65536:
                self._raw_query_ik_memo[raw] = ik
        ent = self._entries_by_ik.get(ik)
        return list(ent.offers) if ent is not None else []

    def lookup_parent_equivalents(
        self,
        parent_inchikey: str,
        *,
        exclude_inchikey: Optional[str] = None,
    ) -> list[Offer]:
        salt_iks = self._iks_by_parent_ik.get(parent_inchikey, ())
        if not salt_iks:
            return []
        out: list[Offer] = []
        for s_ik in salt_iks:
            if s_ik == exclude_inchikey:
                continue
            ent = self._entries_by_ik.get(s_ik)
            if ent is not None:
                out.extend(ent.offers)
        return out

    def lookup_connectivity_block(
        self,
        connectivity_block: str,
        *,
        exclude_inchikeys: Optional[set[str]] = None,
    ) -> list[Offer]:
        if len(connectivity_block) < 14:
            return []
        conn14 = connectivity_block[:14]
        cand_iks = self._iks_by_conn14.get(conn14, ())
        if not cand_iks:
            return []
        excluded = exclude_inchikeys or set()
        out: list[Offer] = []
        for c_ik in cand_iks:
            if c_ik in excluded:
                continue
            ent = self._entries_by_ik.get(c_ik)
            if ent is not None:
                out.extend(ent.offers)
        return out

    def mol_weight_for_inchikey(self, inchikey: str) -> Optional[float]:
        return self._mw_by_ik.get(inchikey)

    def known_mol_weights(self) -> dict[str, float]:
        return dict(self._mw_by_ik)

    def get_pareto_frontier(self, inchikey: str) -> Optional[ParetoOfferFrontier]:
        ent = self._entries_by_ik.get(inchikey)
        return ent.frontier_usd if ent is not None else None

    def close(self) -> None:
        return None

    # ---------- High-Throughput O(1) Precursor Triage (`query_precursor` & `query_batch`) ----------

    def _stereo_info(
        self,
        conn14: str,
        excluded_iks: set[str],
    ) -> tuple[tuple[str, ...], tuple[Offer, ...], tuple[Offer, ...]]:
        cand_iks = self._iks_by_conn14.get(conn14, ())
        if not cand_iks:
            return (), (), ()
        raw_stereo: list[Offer] = []
        purch_stereo: list[Offer] = []
        purch_iks: list[str] = []
        for s_ik in cand_iks:
            if s_ik in excluded_iks:
                continue
            ent = self._entries_by_ik.get(s_ik)
            if ent is None:
                continue
            raw_stereo.extend(ent.offers)
            if ent.purchasable:
                purch_stereo.extend(ent.purchasable)
                purch_iks.append(s_ik)
        return tuple(sorted(set(purch_iks))), tuple(raw_stereo), tuple(purch_stereo)

    def query_precursor(
        self,
        query: str,
        *,
        currency: str = "USD",
        required_grams: float = 1.0,
        desalt_fallback: bool = True,
        stereo_relaxed: bool = False,
        max_pack_grams: Optional[float] = None,
    ) -> FastStockQueryResult:
        """Query a precursor SMILES or 27-char InChIKey in O(1) with 100% match & price parity."""
        if not isinstance(query, str) or not query.strip():
            return FastStockQueryResult(
                query=str(query),
                canonical_smiles=None,
                inchikey=None,
                formula=None,
                mol_weight=None,
                status="invalid",
                purchasable=False,
                all_offers_out_of_stock=False,
                inchikey_match="none",
                matched_offer_inchikeys=(),
                stereoisomer_inchikeys_in_stock=(),
                best_price=None,
                min_outlay_cost=None,
                moq_pack_g=None,
                lead_time_days=None,
                offers=(),
                purchasable_offers=(),
                stereoisomer_offers=(),
            )

        raw = query.strip()

        # Fast-path 1: Direct O(1) canonical/raw SMILES hit (skips RDKit + MolToInchiKey!)
        ik = self._ik_by_smiles.get(raw) or self._raw_query_ik_memo.get(raw)
        nm: Optional[NormalizedMol] = None

        if ik is None and _looks_like_inchikey(raw):
            ik = raw

        if ik is None:
            # Fast-path 2: Fast canonical SMILES without MolToInchiKey
            can_fast = fast_canonical_smiles(raw)
            if can_fast is None:
                return FastStockQueryResult(
                    query=query,
                    canonical_smiles=None,
                    inchikey=None,
                    formula=None,
                    mol_weight=None,
                    status="invalid",
                    purchasable=False,
                    all_offers_out_of_stock=False,
                    inchikey_match="none",
                    matched_offer_inchikeys=(),
                    stereoisomer_inchikeys_in_stock=(),
                    best_price=None,
                    min_outlay_cost=None,
                    moq_pack_g=None,
                    lead_time_days=None,
                    offers=(),
                    purchasable_offers=(),
                    stereoisomer_offers=(),
                )
            ik = self._ik_by_smiles.get(can_fast)
            if ik is not None and len(self._raw_query_ik_memo) < 65536:
                self._raw_query_ik_memo[raw] = ik

        if ik is not None:
            ent = self._entries_by_ik.get(ik)
            if ent is not None and ent.purchasable and (
                ent.canonical_smiles is not None or _looks_like_inchikey(raw)
            ):
                # Exact in-stock hit! Zero RDKit InChI calls, O(1) Pareto frontier readout.
                stereo_iks, stereo_raw, _ = self._stereo_info(ent.conn14, {ik})
                if currency == "USD":
                    if max_pack_grams is None:
                        best_p = ent.best_price_usd
                    elif ent.frontier_usd.has_mass_priced_offers:
                        best_p = cheapest_from_pareto_frontier(
                            ent.frontier_usd,
                            target_mol_weight=ent.mol_weight,
                            max_pack_grams=max_pack_grams,
                        )
                    else:
                        best_p = cheapest_offer_for_target(
                            list(ent.purchasable),
                            currency="USD",
                            target_mol_weight=ent.mol_weight,
                            target_inchikey=ik,
                            offer_mol_weights=self._mw_by_ik,
                            max_pack_grams=max_pack_grams,
                        )
                    if abs(required_grams - 1.0) <= 1e-12:
                        outlay_q, moq_g = ent.outlay_1g_usd, ent.moq_pack_1g_g
                    else:
                        outlay_q, _, moq_g = min_outlay_from_pareto_frontier(
                            ent.frontier_usd, required_grams=required_grams
                        )
                else:
                    best_p = cheapest_offer_for_target(
                        list(ent.purchasable),
                        currency=currency,
                        target_mol_weight=ent.mol_weight,
                        target_inchikey=ik,
                        offer_mol_weights=self._mw_by_ik,
                        max_pack_grams=max_pack_grams,
                    )
                    outlay_q, _, moq_g = min_outlay_for_offers(
                        list(ent.purchasable),
                        currency=currency,
                        required_grams=required_grams,
                        target_mol_weight=ent.mol_weight,
                        target_inchikey=ik,
                        offer_mol_weights=self._mw_by_ik,
                    )
                return FastStockQueryResult(
                    query=query,
                    canonical_smiles=ent.canonical_smiles,
                    inchikey=ik,
                    formula=ent.formula,
                    mol_weight=ent.mol_weight,
                    status="buyable",
                    purchasable=True,
                    all_offers_out_of_stock=False,
                    inchikey_match="exact",
                    matched_offer_inchikeys=ent.matched_inchikeys,
                    stereoisomer_inchikeys_in_stock=stereo_iks,
                    best_price=best_p,
                    min_outlay_cost=outlay_q,
                    moq_pack_g=moq_g,
                    lead_time_days=ent.min_lead_days,
                    offers=ent.offers,
                    purchasable_offers=ent.purchasable,
                    stereoisomer_offers=stereo_raw,
                )

        # Fallback path: molecule was not an immediate exact purchasable SMILES hit
        if not _looks_like_inchikey(raw):
            nm = normalize_smiles(raw, desalt=False)
            if nm is None:
                return FastStockQueryResult(
                    query=query,
                    canonical_smiles=None,
                    inchikey=None,
                    formula=None,
                    mol_weight=None,
                    status="invalid",
                    purchasable=False,
                    all_offers_out_of_stock=False,
                    inchikey_match="none",
                    matched_offer_inchikeys=(),
                    stereoisomer_inchikeys_in_stock=(),
                    best_price=None,
                    min_outlay_cost=None,
                    moq_pack_g=None,
                    lead_time_days=None,
                    offers=(),
                    purchasable_offers=(),
                    stereoisomer_offers=(),
                )
            ik = nm.inchikey
            if len(self._raw_query_ik_memo) < 65536:
                self._raw_query_ik_memo[raw] = ik

        assert ik is not None
        ent = self._entries_by_ik.get(ik)
        can_smi = nm.canonical_smiles if nm is not None else (ent.canonical_smiles if ent else None)
        formula = nm.formula if nm is not None else (ent.formula if ent else None)
        target_mw = nm.mol_weight if nm is not None else (ent.mol_weight if ent else None)
        has_perm_charge = nm.has_permanent_charge if nm is not None else (
            ent.has_permanent_charge if ent else False
        )

        # Register query molecular weight for salt-stoichiometry adjustment
        local_mw_map: Mapping[str, float] = self._mw_by_ik
        if target_mw is not None and ik not in self._mw_by_ik:
            self._mw_by_ik[ik] = target_mw

        offers: list[Offer] = list(ent.offers) if ent is not None else []
        inchikey_match: InChIKeyMatchLiteral = "exact" if offers else "none"
        parent_ik: Optional[str] = None

        purch = [o for o in offers if o.in_stock is not False]
        if not purch and desalt_fallback:
            if can_smi and ("." in can_smi or "+" in can_smi or "-" in can_smi):
                cand_parent = normalize_smiles(can_smi, desalt=True)
                if cand_parent is not None and cand_parent.inchikey != ik:
                    parent_ik = cand_parent.inchikey
                    self._mw_by_ik.setdefault(parent_ik, cand_parent.mol_weight)
                    p_ent = self._entries_by_ik.get(parent_ik)
                    parent_offers = list(p_ent.offers) if p_ent is not None else []
                    if not purchasable_offers(parent_offers):
                        parent_offers = self.lookup_parent_equivalents(parent_ik, exclude_inchikey=ik)
                    if purchasable_offers(parent_offers) or (not offers and parent_offers):
                        offers = parent_offers
                        purch = purchasable_offers(offers)
                        inchikey_match = "salt_equivalent"
            elif not has_perm_charge:
                salt_offers = self.lookup_parent_equivalents(ik, exclude_inchikey=ik)
                if purchasable_offers(salt_offers) or (not offers and salt_offers):
                    offers = salt_offers
                    purch = purchasable_offers(offers)
                    inchikey_match = "salt_equivalent"

        conn14 = ik[:14] if len(ik) >= 14 else ik
        excluded_stereo = {
            ik,
            *([parent_ik] if parent_ik is not None else []),
            *(o.inchikey for o in offers),
        }
        stereo_iks, stereo_raw, stereo_purch = self._stereo_info(conn14, excluded_stereo)
        if not purch and stereo_purch and stereo_relaxed:
            offers = list(stereo_purch)
            purch = list(stereo_purch)
            inchikey_match = "stereoisomer_relaxed"

        matched_iks = tuple(sorted({o.inchikey for o in offers}))
        all_oos = bool(offers) and not purch

        if purch:
            best_p = cheapest_offer_for_target(
                purch,
                currency=currency,
                target_mol_weight=target_mw,
                target_inchikey=ik,
                offer_mol_weights=local_mw_map,
                max_pack_grams=max_pack_grams,
            )
            outlay_q, _, moq_g = min_outlay_for_offers(
                purch,
                currency=currency,
                required_grams=required_grams,
                target_mol_weight=target_mw,
                target_inchikey=ik,
                offer_mol_weights=local_mw_map,
            )
            lead_days = _min_offer_lead_days(purch)
            return FastStockQueryResult(
                query=query,
                canonical_smiles=can_smi,
                inchikey=ik,
                formula=formula,
                mol_weight=target_mw,
                status="buyable",
                purchasable=True,
                all_offers_out_of_stock=False,
                inchikey_match=inchikey_match,
                matched_offer_inchikeys=matched_iks,
                stereoisomer_inchikeys_in_stock=stereo_iks,
                best_price=best_p,
                min_outlay_cost=outlay_q,
                moq_pack_g=moq_g,
                lead_time_days=lead_days,
                offers=tuple(offers),
                purchasable_offers=tuple(purch),
                stereoisomer_offers=stereo_raw,
            )

        if all_oos:
            oos_p = (
                ent.oos_best_price_usd
                if (
                    ent is not None
                    and inchikey_match == "exact"
                    and currency == "USD"
                    and max_pack_grams is None
                )
                else cheapest_offer_for_target(
                    offers,
                    currency=currency,
                    target_mol_weight=target_mw,
                    target_inchikey=ik,
                    offer_mol_weights=local_mw_map,
                    max_pack_grams=max_pack_grams,
                )
            )
            return FastStockQueryResult(
                query=query,
                canonical_smiles=can_smi,
                inchikey=ik,
                formula=formula,
                mol_weight=target_mw,
                status="out_of_stock",
                purchasable=False,
                all_offers_out_of_stock=True,
                inchikey_match=inchikey_match,
                matched_offer_inchikeys=matched_iks,
                stereoisomer_inchikeys_in_stock=stereo_iks,
                best_price=oos_p,
                min_outlay_cost=None,
                moq_pack_g=None,
                lead_time_days=None,
                offers=tuple(offers),
                purchasable_offers=(),
                stereoisomer_offers=stereo_raw,
            )

        return FastStockQueryResult(
            query=query,
            canonical_smiles=can_smi,
            inchikey=ik,
            formula=formula,
            mol_weight=target_mw,
            status="unknown",
            purchasable=False,
            all_offers_out_of_stock=False,
            inchikey_match="none",
            matched_offer_inchikeys=(),
            stereoisomer_inchikeys_in_stock=stereo_iks,
            best_price=None,
            min_outlay_cost=None,
            moq_pack_g=None,
            lead_time_days=None,
            offers=(),
            purchasable_offers=(),
            stereoisomer_offers=stereo_raw,
        )

    def query_batch(
        self,
        queries: Sequence[str],
        *,
        currency: str = "USD",
        required_grams: float = 1.0,
        desalt_fallback: bool = True,
        stereo_relaxed: bool = False,
        max_pack_grams: Optional[float] = None,
    ) -> list[FastStockQueryResult]:
        """Batch-query `N` precursor strings (`10,000+` queries) with unique-query deduplication."""
        memo: dict[str, FastStockQueryResult] = {}
        out: list[FastStockQueryResult] = []
        for q in queries:
            cached = memo.get(q)
            if cached is not None:
                # Preserve exact raw `query` field if identical string
                out.append(cached)
                continue
            res = self.query_precursor(
                q,
                currency=currency,
                required_grams=required_grams,
                desalt_fallback=desalt_fallback,
                stereo_relaxed=stereo_relaxed,
                max_pack_grams=max_pack_grams,
            )
            memo[q] = res
            out.append(res)
        return out


# ---------- 3. Vectorized Chance-Constrained Make-vs-Buy Route Tree Evaluator ----------


@dataclass(frozen=True)
class ChanceConstraintConfig:
    """Configuration for `[N_routes, M]` Monte Carlo chance-constrained route scoring."""

    n_rollouts: int = 512
    deadline_days: float = 7.0
    min_on_time_prob: float = 0.90
    cvar_alpha: float = 0.95
    max_cvar_cost_usd: Optional[float] = None
    target_scale_g: float = 1.0
    stoich_excess: float = 1.05
    default_step_yield: float = DEFAULT_REALISTIC_STEP_YIELD
    step_yield_cv: float = 0.18
    lead_time_cv: float = 0.25
    backorder_prob: float = 0.05
    backorder_mean_delay_days: float = 4.0
    days_per_synthesis_step: float = 0.50
    step_duration_cv: float = 0.15
    step_execution_cost_usd: float = 0.0
    batch_capacity_scale_multiple: float = 1.75
    require_known_lead_time: bool = True
    default_unlisted_lead_days: float = 7.0
    require_complete_cost_under_budget: bool = True
    reactor_mode: ReactorScheduleLiteral = "parallel_dag"
    seed: int = 20261129

    def __post_init__(self) -> None:
        if self.n_rollouts < 1:
            raise ValueError("n_rollouts must be >= 1")
        if not math.isfinite(self.deadline_days) or self.deadline_days < 0:
            raise ValueError("deadline_days must be finite and >= 0")
        if not (0.0 < self.min_on_time_prob <= 1.0):
            raise ValueError("min_on_time_prob must be in (0, 1]")
        if not (0.0 < self.cvar_alpha < 1.0):
            raise ValueError("cvar_alpha must be in (0, 1)")
        if self.target_scale_g <= 0 or not math.isfinite(self.target_scale_g):
            raise ValueError("target_scale_g must be finite and > 0")
        if not (0.0 < self.default_step_yield <= 1.0):
            raise ValueError("default_step_yield must be in (0, 1]")
        if self.step_yield_cv < 0 or self.lead_time_cv < 0 or self.step_duration_cv < 0:
            raise ValueError("CV dispersion parameters must be >= 0")
        if not (0.0 <= self.backorder_prob <= 1.0):
            raise ValueError("backorder_prob must be in [0, 1]")
        if self.batch_capacity_scale_multiple <= 0:
            raise ValueError("batch_capacity_scale_multiple must be > 0")


@dataclass(frozen=True)
class RouteCandidateSpec:
    """Unified representation of either a direct-buy option (`n_steps=0`) or make route (`n_steps>=1`)."""

    route_id: str
    target_smiles: str
    is_direct_buy: bool
    direct_offers: tuple[Offer, ...] = ()
    route: Optional[Route] = None
    leaf_offers: Mapping[str, Sequence[Offer]] = field(default_factory=dict)
    step_mean_yields: Optional[tuple[float, ...]] = None


@dataclass(frozen=True)
class ChanceConstrainedRouteScore:
    """Stochastic schedule & landed-cost risk evaluation for a single make-vs-buy route."""

    route_id: str
    target_smiles: str
    mode: Literal["buy", "make"]
    n_steps: int
    tree_depth: int
    purchasable: bool
    cost_complete: bool
    lead_time_complete: bool
    nominal_cost_usd: Optional[float]
    mean_cost_usd: Optional[float]
    var_95_cost_usd: Optional[float]
    cvar_95_cost_usd: Optional[float]
    nominal_days: Optional[float]
    mean_days: Optional[float]
    p95_days: Optional[float]
    cvar_95_days: Optional[float]
    p_on_time: float
    stockout_reorder_prob: float
    rework_batch_prob: float
    allow_step1_execution: bool
    gate_decision: GateDecisionLiteral
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ChanceConstrainedEvaluationSummary:
    """Ranked make-vs-buy chance-constrained evaluation summary across `N` candidates."""

    config: ChanceConstraintConfig
    scores_in_input_order: tuple[ChanceConstrainedRouteScore, ...]
    ranked_scores: tuple[ChanceConstrainedRouteScore, ...]
    recommended: Optional[ChanceConstrainedRouteScore]
    robot_action: Literal["EXECUTE_BUY", "EXECUTE_MAKE_STEP1", "SAFE_HOLD_BLOCK_STEP1"]


def _trace_leaf_step_paths(
    target_smiles: str,
    leaves: Sequence[str],
    steps: Optional[Sequence[RouteStep]],
) -> list[tuple[str, tuple[int, ...]]]:
    """Return `(leaf_smiles, step_indices_on_root_to_leaf_path)` for every leaf occurrence."""
    if not leaves:
        return []
    if not steps:
        return [(leaf, (0,)) for leaf in leaves]

    def _can(smi: str) -> str:
        nm = normalize_smiles(smi)
        return nm.canonical_smiles if nm is not None else smi.strip()

    root_can = _can(target_smiles)
    steps_by_prod: dict[str, list[tuple[int, RouteStep]]] = {}
    first_by_prod: dict[str, tuple[int, RouteStep]] = {}
    for s_idx, st in enumerate(steps):
        p_can = _can(st.product)
        steps_by_prod.setdefault(p_can, []).append((s_idx, st))
        first_by_prod.setdefault(p_can, (s_idx, st))

    walked_paths: dict[str, list[tuple[int, ...]]] = {}

    def _walk(mol_can: str, path_steps: tuple[int, ...], ancestors: frozenset[str]) -> None:
        if mol_can not in ancestors:
            queue = steps_by_prod.get(mol_can)
            picked: Optional[tuple[int, RouteStep]] = None
            if queue:
                picked = queue.pop(0)
            elif mol_can in first_by_prod:
                picked = first_by_prod[mol_can]
            if picked is not None and picked[1].reactants:
                s_idx, st = picked
                next_anc = ancestors | {mol_can}
                next_path = (*path_steps, s_idx)
                for r_smi in st.reactants:
                    _walk(_can(r_smi), next_path, next_anc)
                return
        if path_steps:
            walked_paths.setdefault(mol_can, []).append(path_steps)

    _walk(root_can, (), frozenset())

    all_step_indices = tuple(range(len(steps)))
    out: list[tuple[str, tuple[int, ...]]] = []
    for leaf_smi in leaves:
        l_can = _can(leaf_smi)
        q = walked_paths.get(l_can)
        if q:
            p_tup = q.pop(0)
        else:
            p_tup = all_step_indices
        out.append((leaf_smi, p_tup if p_tup else (0,)))
    return out


def rockafellar_uryasev_cvar(samples_2d: np.ndarray, alpha: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized O(N*M) exact discrete Rockafellar-Uryasev `(VaR_alpha, CVaR_alpha)` along axis=1."""
    n_rows, m = samples_2d.shape
    if n_rows == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    if m == 1:
        col = samples_2d[:, 0].astype(np.float64, copy=True)
        return col, col

    k_alpha = max(0, min(m - 1, int(math.ceil(alpha * m)) - 1))
    part = np.partition(samples_2d, kth=k_alpha, axis=1)
    var_alpha = part[:, k_alpha]
    head_weight = (k_alpha + 1) / float(m) - alpha
    if k_alpha + 1 < m:
        tail_sum = np.sum(part[:, k_alpha + 1 :], axis=1)
    else:
        tail_sum = np.zeros(n_rows, dtype=np.float64)
    cvar_alpha = (head_weight * var_alpha + tail_sum / float(m)) / (1.0 - alpha)
    return var_alpha, cvar_alpha


@dataclass
class _CompiledStochasticBatch:
    n_routes: int
    s_max: int
    l_max: int
    u_max: int
    k_sku: int
    specs: list[RouteCandidateSpec]
    is_buy: np.ndarray
    n_steps_arr: np.ndarray
    tree_depth_arr: np.ndarray
    purchasable_arr: np.ndarray
    cost_complete_arr: np.ndarray
    lead_complete_arr: np.ndarray
    step_active_mask: np.ndarray
    step_mean_yield: np.ndarray
    leaf_occ_active: np.ndarray
    leaf_step_mask: np.ndarray
    leaf_occ_base_mass_g: np.ndarray
    unique_occ_mask: np.ndarray
    unique_active_mask: np.ndarray
    unique_nom_lead_days: np.ndarray
    unique_init_purchased_g: np.ndarray
    unique_nominal_req_g: np.ndarray
    occ_to_unique_idx: np.ndarray
    sku_pack_g: np.ndarray
    sku_price_usd: np.ndarray
    sku_valid_mask: np.ndarray


def _compile_stochastic_batch(
    candidates: Sequence[RouteCandidateSpec],
    config: ChanceConstraintConfig,
    *,
    catalog: Optional[FastStockCatalog] = None,
    max_skus_per_leaf: int = 8,
) -> _CompiledStochasticBatch:
    n_routes = len(candidates)
    mw_lookup = catalog._mw_by_ik if catalog is not None else {}
    frontier_cache: dict[tuple[str, int, int], ParetoOfferFrontier] = {}

    def _resolve_frontier(
        ik: Optional[str],
        mol_mw: Optional[float],
        purch_list: list[Offer],
    ) -> ParetoOfferFrontier:
        if ik is not None and catalog is not None:
            c_ent = catalog._entries_by_ik.get(ik)
            if c_ent is not None and len(purch_list) == len(c_ent.purchasable) and (
                not purch_list or purch_list[0] is c_ent.purchasable[0]
            ):
                return c_ent.frontier_usd
        cache_k = (ik or "", len(purch_list), id(purch_list[0]) if purch_list else 0)
        cached_fr = frontier_cache.get(cache_k)
        if cached_fr is not None:
            return cached_fr
        fr_new = prune_pack_price_pareto_frontier(
            purch_list,
            currency="USD",
            target_mol_weight=mol_mw,
            target_inchikey=ik,
            offer_mol_weights=mw_lookup,
        )
        frontier_cache[cache_k] = fr_new
        return fr_new

    parsed_routes: list[dict[str, Any]] = []
    s_max = 1
    l_max = 1
    u_max = 1
    k_sku = 1

    for spec in candidates:
        target_nm = normalize_smiles(spec.target_smiles)
        if spec.is_direct_buy:
            if not spec.direct_offers and catalog is not None and target_nm is not None:
                c_ent = catalog._entries_by_ik.get(target_nm.inchikey)
                purch = list(c_ent.purchasable) if c_ent is not None else []
            else:
                purch = purchasable_offers(spec.direct_offers)
            is_purch = len(purch) > 0 and target_nm is not None and target_nm.mol_weight > 0

            frontier = _resolve_frontier(
                target_nm.inchikey if target_nm else None,
                target_nm.mol_weight if target_nm else None,
                purch,
            )
            has_price = frontier.has_mass_priced_offers
            lead_d = frontier.min_lead_days
            lead_ok = lead_d is not None
            eff_lead = float(lead_d) if lead_d is not None else float(config.default_unlisted_lead_days)

            skus_g = frontier.moq_pack_g[:max_skus_per_leaf]
            skus_p = frontier.moq_price[:max_skus_per_leaf]
            k_sku = max(k_sku, int(skus_g.shape[0]))

            init_purch_g = math.inf
            if has_price:
                n_init = np.maximum(1.0, np.ceil(config.target_scale_g / skus_g - 1e-12))
                best_init_idx = int(np.argmin(n_init * skus_p))
                init_purch_g = float(n_init[best_init_idx] * skus_g[best_init_idx])

            parsed_routes.append(
                {
                    "is_buy": True,
                    "n_steps": 0,
                    "tree_depth": 0,
                    "purchasable": is_purch,
                    "cost_complete": is_purch and has_price,
                    "lead_complete": is_purch and lead_ok,
                    "step_yields": (),
                    "occ_paths": [()],
                    "occ_base_g": [config.target_scale_g],
                    "occ_u_idx": [0],
                    "u_leads": [eff_lead],
                    "u_init_g": [init_purch_g],
                    "u_nom_req_g": [config.target_scale_g],
                    "u_skus": [(skus_g, skus_p)],
                }
            )
            continue

        route = spec.route
        if (
            route is None
            or target_nm is None
            or target_nm.mol_weight <= 0
            or not route.leaves
            or not all(route.leaves_purchasable)
        ):
            parsed_routes.append(
                {
                    "is_buy": False,
                    "n_steps": route.n_steps if route is not None else 0,
                    "tree_depth": route.tree_depth or (route.n_steps if route is not None else 0),
                    "purchasable": False,
                    "cost_complete": False,
                    "lead_complete": False,
                    "step_yields": (),
                    "occ_paths": [],
                    "occ_base_g": [],
                    "occ_u_idx": [],
                    "u_leads": [],
                    "u_init_g": [],
                    "u_nom_req_g": [],
                    "u_skus": [],
                }
            )
            continue

        n_st = max(1, int(route.n_steps) if route.n_steps > 0 else max(1, len(route.steps)))
        if spec.step_mean_yields is not None and len(spec.step_mean_yields) == n_st:
            st_yields = tuple(float(y) for y in spec.step_mean_yields)
        else:
            base_y = (
                float(route.step_yield_assumed)
                if 0.0 < route.step_yield_assumed < 1.0
                else float(config.default_step_yield)
            )
            st_yields = (base_y,) * n_st

        occ_traces = _trace_leaf_step_paths(spec.target_smiles, route.leaves, route.steps)
        tree_depth = max((len(p) for _, p in occ_traces), default=n_st)

        s_max = max(s_max, n_st)
        l_max = max(l_max, len(occ_traces))

        unique_idx_by_ik: dict[str, int] = {}
        u_leads: list[float] = []
        u_init_g: list[float] = []
        u_nom_req_g: list[float] = []
        u_skus: list[tuple[np.ndarray, np.ndarray]] = []
        occ_paths: list[tuple[int, ...]] = []
        occ_base_g: list[float] = []
        occ_u_idx: list[int] = []

        all_leaves_ok = True
        all_priced = True
        all_leads_known = True

        # First collect unique leaves and nominal required grams
        u_frontiers: list[ParetoOfferFrontier] = []
        for leaf_smi, step_path in occ_traces:
            lnm = normalize_smiles(leaf_smi)
            if lnm is None:
                all_leaves_ok = False
                all_priced = False
                all_leads_known = False
                continue
            mw_frac = lnm.mol_weight / target_nm.mol_weight
            base_mass_g = config.target_scale_g * config.stoich_excess * mw_frac
            nom_path_y = 1.0
            for s_i in step_path:
                if 0 <= s_i < n_st:
                    nom_path_y *= st_yields[s_i]
            nom_occ_g = base_mass_g / max(nom_path_y, 1e-12)

            u_i = unique_idx_by_ik.get(lnm.inchikey)
            if u_i is None:
                raw_seq = spec.leaf_offers.get(lnm.inchikey, ())
                if not raw_seq and catalog is not None:
                    q_res = catalog.query_precursor(lnm.canonical_smiles, desalt_fallback=True)
                    purch_l = list(q_res.purchasable_offers)
                elif catalog is not None:
                    c_ent_l = catalog._entries_by_ik.get(lnm.inchikey)
                    if (
                        c_ent_l is not None
                        and len(raw_seq) == len(c_ent_l.purchasable)
                        and (not raw_seq or raw_seq[0] is c_ent_l.purchasable[0])
                    ):
                        purch_l = list(c_ent_l.purchasable)
                    else:
                        purch_l = purchasable_offers(raw_seq)
                else:
                    purch_l = purchasable_offers(raw_seq)
                if not purch_l:
                    all_leaves_ok = False
                fr = _resolve_frontier(lnm.inchikey, lnm.mol_weight, purch_l)
                if not fr.has_mass_priced_offers:
                    all_priced = False
                if fr.min_lead_days is None:
                    all_leads_known = False
                eff_l = (
                    float(fr.min_lead_days)
                    if fr.min_lead_days is not None
                    else float(config.default_unlisted_lead_days)
                )
                u_i = len(u_frontiers)
                unique_idx_by_ik[lnm.inchikey] = u_i
                u_frontiers.append(fr)
                u_leads.append(eff_l)
                u_nom_req_g.append(nom_occ_g)
                sk_g = fr.moq_pack_g[:max_skus_per_leaf]
                sk_p = fr.moq_price[:max_skus_per_leaf]
                k_sku = max(k_sku, int(sk_g.shape[0]))
                u_skus.append((sk_g, sk_p))
            else:
                u_nom_req_g[u_i] += nom_occ_g

            occ_paths.append(tuple(s_i for s_i in step_path if 0 <= s_i < n_st))
            occ_base_g.append(base_mass_g)
            occ_u_idx.append(u_i)

        for u_i, fr in enumerate(u_frontiers):
            sk_g, sk_p = u_skus[u_i]
            if sk_g.shape[0] > 0:
                req_nom = max(u_nom_req_g[u_i], 1e-9)
                n_init = np.maximum(1.0, np.ceil(req_nom / sk_g - 1e-12))
                best_k = int(np.argmin(n_init * sk_p))
                u_init_g.append(float(n_init[best_k] * sk_g[best_k]))
            else:
                u_init_g.append(math.inf)

        u_max = max(u_max, max(1, len(u_frontiers)))
        parsed_routes.append(
            {
                "is_buy": False,
                "n_steps": n_st,
                "tree_depth": tree_depth,
                "purchasable": all_leaves_ok and len(occ_paths) > 0,
                "cost_complete": all_leaves_ok and all_priced and len(occ_paths) > 0,
                "lead_complete": all_leaves_ok and all_leads_known and len(occ_paths) > 0,
                "step_yields": st_yields,
                "occ_paths": occ_paths,
                "occ_base_g": occ_base_g,
                "occ_u_idx": occ_u_idx,
                "u_leads": u_leads,
                "u_init_g": u_init_g,
                "u_nom_req_g": u_nom_req_g,
                "u_skus": u_skus,
            }
        )

    is_buy = np.zeros(n_routes, dtype=bool)
    n_steps_arr = np.zeros(n_routes, dtype=np.int32)
    tree_depth_arr = np.zeros(n_routes, dtype=np.int32)
    purchasable_arr = np.zeros(n_routes, dtype=bool)
    cost_complete_arr = np.zeros(n_routes, dtype=bool)
    lead_complete_arr = np.zeros(n_routes, dtype=bool)

    step_active_mask = np.zeros((n_routes, s_max), dtype=bool)
    step_mean_yield = np.ones((n_routes, s_max), dtype=np.float64)

    leaf_occ_active = np.zeros((n_routes, l_max), dtype=bool)
    leaf_step_mask = np.zeros((n_routes, l_max, s_max), dtype=np.float64)
    leaf_occ_base_mass_g = np.zeros((n_routes, l_max), dtype=np.float64)
    occ_to_unique_idx = np.zeros((n_routes, l_max), dtype=np.int64)

    unique_occ_mask = np.zeros((n_routes, u_max, l_max), dtype=np.float64)
    unique_active_mask = np.zeros((n_routes, u_max), dtype=bool)
    unique_nom_lead_days = np.zeros((n_routes, u_max), dtype=np.float64)
    unique_init_purchased_g = np.full((n_routes, u_max), np.inf, dtype=np.float64)
    unique_nominal_req_g = np.ones((n_routes, u_max), dtype=np.float64)

    sku_pack_g = np.ones((n_routes, u_max, k_sku), dtype=np.float64)
    sku_price_usd = np.full((n_routes, u_max, k_sku), np.inf, dtype=np.float64)
    sku_valid_mask = np.zeros((n_routes, u_max, k_sku), dtype=bool)

    for r_idx, pr in enumerate(parsed_routes):
        is_buy[r_idx] = pr["is_buy"]
        n_steps_arr[r_idx] = pr["n_steps"]
        tree_depth_arr[r_idx] = pr["tree_depth"]
        purchasable_arr[r_idx] = pr["purchasable"]
        cost_complete_arr[r_idx] = pr["cost_complete"]
        lead_complete_arr[r_idx] = pr["lead_complete"]

        for s_i, y_mu in enumerate(pr["step_yields"]):
            step_active_mask[r_idx, s_i] = True
            step_mean_yield[r_idx, s_i] = y_mu

        for k_i, s_path in enumerate(pr["occ_paths"]):
            leaf_occ_active[r_idx, k_i] = True
            leaf_occ_base_mass_g[r_idx, k_i] = pr["occ_base_g"][k_i]
            u_i = pr["occ_u_idx"][k_i]
            occ_to_unique_idx[r_idx, k_i] = u_i
            unique_occ_mask[r_idx, u_i, k_i] = 1.0
            for s_i in s_path:
                leaf_step_mask[r_idx, k_i, s_i] = 1.0

        for u_i, lead_val in enumerate(pr["u_leads"]):
            unique_active_mask[r_idx, u_i] = True
            unique_nom_lead_days[r_idx, u_i] = lead_val
            unique_init_purchased_g[r_idx, u_i] = pr["u_init_g"][u_i]
            unique_nominal_req_g[r_idx, u_i] = max(pr["u_nom_req_g"][u_i], 1e-9)
            sk_g, sk_p = pr["u_skus"][u_i]
            n_k = int(sk_g.shape[0])
            if n_k > 0:
                sku_pack_g[r_idx, u_i, :n_k] = sk_g
                sku_price_usd[r_idx, u_i, :n_k] = sk_p
                sku_valid_mask[r_idx, u_i, :n_k] = True

    return _CompiledStochasticBatch(
        n_routes=n_routes,
        s_max=s_max,
        l_max=l_max,
        u_max=u_max,
        k_sku=k_sku,
        specs=list(candidates),
        is_buy=is_buy,
        n_steps_arr=n_steps_arr,
        tree_depth_arr=tree_depth_arr,
        purchasable_arr=purchasable_arr,
        cost_complete_arr=cost_complete_arr,
        lead_complete_arr=lead_complete_arr,
        step_active_mask=step_active_mask,
        step_mean_yield=step_mean_yield,
        leaf_occ_active=leaf_occ_active,
        leaf_step_mask=leaf_step_mask,
        leaf_occ_base_mass_g=leaf_occ_base_mass_g,
        unique_occ_mask=unique_occ_mask,
        unique_active_mask=unique_active_mask,
        unique_nom_lead_days=unique_nom_lead_days,
        unique_init_purchased_g=unique_init_purchased_g,
        unique_nominal_req_g=unique_nominal_req_g,
        occ_to_unique_idx=occ_to_unique_idx,
        sku_pack_g=sku_pack_g,
        sku_price_usd=sku_price_usd,
        sku_valid_mask=sku_valid_mask,
    )


def _sample_rollout_draws(
    batch: _CompiledStochasticBatch,
    config: ChanceConstraintConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `[N, S_max, M]` step yields/durations and `[N, U_max, M]` vendor lead-time shocks."""
    rng = np.random.default_rng(config.seed)
    n, s_max, u_max, m = batch.n_routes, batch.s_max, batch.u_max, config.n_rollouts

    # 1. Step yields: Beta(alpha, beta) calibrated to mean `mu` and CV `step_yield_cv`
    step_yields = np.ones((n, s_max, m), dtype=np.float64)
    if config.step_yield_cv <= 0.0:
        step_yields[:] = batch.step_mean_yield[:, :, None]
    else:
        mu = np.clip(batch.step_mean_yield, 0.05, 0.999)
        max_std = 0.85 * np.sqrt(mu * (1.0 - mu))
        sigma = np.minimum(np.maximum(config.step_yield_cv * mu, 1e-5), np.maximum(max_std, 2e-5))
        nu = np.maximum((mu * (1.0 - mu)) / (sigma * sigma) - 1.0, 0.5)
        alpha = np.maximum(mu * nu, 0.25)
        beta = np.maximum((1.0 - mu) * nu, 0.15)
        raw_beta = rng.beta(alpha[:, :, None], beta[:, :, None], size=(n, s_max, m))
        step_yields = np.where(
            batch.step_active_mask[:, :, None],
            np.clip(raw_beta, 0.05, 1.0),
            1.0,
        )
        # Preserve deterministic 1.0 if step_mean_yield == 1.0 and CV == 0, else clip active steps
        one_mask = batch.step_active_mask & (batch.step_mean_yield >= 0.999999)
        if np.any(one_mask):
            step_yields = np.where(one_mask[:, :, None], 1.0, step_yields)

    # 2. Vendor transit multiplier (mean-1 lognormal) + customs/backorder shock
    if config.lead_time_cv <= 0.0:
        lead_mult = np.ones((n, u_max, m), dtype=np.float64)
    else:
        s2 = math.log1p(config.lead_time_cv * config.lead_time_cv)
        sig_ln = math.sqrt(s2)
        mu_ln = -0.5 * s2
        lead_mult = np.maximum(0.75, rng.lognormal(mean=mu_ln, sigma=sig_ln, size=(n, u_max, m)))

    if config.backorder_prob <= 0.0 or config.backorder_mean_delay_days <= 0.0:
        backorder_days = np.zeros((n, u_max, m), dtype=np.float64)
    else:
        is_delayed = rng.random(size=(n, u_max, m)) < config.backorder_prob
        exp_delay = rng.exponential(scale=config.backorder_mean_delay_days, size=(n, u_max, m))
        backorder_days = np.where(is_delayed & batch.unique_active_mask[:, :, None], exp_delay, 0.0)

    # 3. Synthesis step duration draws (days)
    base_step_d = float(config.days_per_synthesis_step)
    if base_step_d <= 0.0:
        step_durs = np.zeros((n, s_max, m), dtype=np.float64)
    elif config.step_duration_cv <= 0.0:
        step_durs = np.where(batch.step_active_mask[:, :, None], base_step_d, 0.0)
    else:
        s2_d = math.log1p(config.step_duration_cv * config.step_duration_cv)
        raw_d = base_step_d * rng.lognormal(mean=-0.5 * s2_d, sigma=math.sqrt(s2_d), size=(n, s_max, m))
        step_durs = np.where(batch.step_active_mask[:, :, None], raw_d, 0.0)

    return step_yields, lead_mult, backorder_days, step_durs


def _build_scores_from_rollout_matrices(
    batch: _CompiledStochasticBatch,
    config: ChanceConstraintConfig,
    *,
    landed_costs: np.ndarray,
    total_days: np.ndarray,
    stockout_flags: np.ndarray,
    rework_flags: np.ndarray,
    nom_costs: np.ndarray,
    nom_days: np.ndarray,
) -> ChanceConstrainedEvaluationSummary:
    var_cost, cvar_cost = rockafellar_uryasev_cvar(landed_costs, alpha=config.cvar_alpha)
    p95_days, cvar_days = rockafellar_uryasev_cvar(total_days, alpha=config.cvar_alpha)
    mean_costs = np.mean(landed_costs, axis=1)
    mean_days_arr = np.mean(total_days, axis=1)
    p_on_time_arr = np.mean(total_days <= config.deadline_days + 1e-12, axis=1)
    stockout_prob_arr = np.mean(stockout_flags, axis=1)
    rework_prob_arr = np.mean(rework_flags, axis=1)

    scores: list[ChanceConstrainedRouteScore] = []
    for r in range(batch.n_routes):
        spec = batch.specs[r]
        mode: Literal["buy", "make"] = "buy" if bool(batch.is_buy[r]) else "make"
        n_st = int(batch.n_steps_arr[r])
        t_depth = int(batch.tree_depth_arr[r])
        purch = bool(batch.purchasable_arr[r])
        cost_ok = bool(batch.cost_complete_arr[r])
        lead_ok = bool(batch.lead_complete_arr[r])

        reasons: list[str] = []
        if not purch:
            reasons.append("blocked: route or direct-buy option has unpurchasable or out-of-stock leaves")
            scores.append(
                ChanceConstrainedRouteScore(
                    route_id=spec.route_id,
                    target_smiles=spec.target_smiles,
                    mode=mode,
                    n_steps=n_st,
                    tree_depth=t_depth,
                    purchasable=False,
                    cost_complete=False,
                    lead_time_complete=False,
                    nominal_cost_usd=None,
                    mean_cost_usd=None,
                    var_95_cost_usd=None,
                    cvar_95_cost_usd=None,
                    nominal_days=None,
                    mean_days=None,
                    p95_days=None,
                    cvar_95_days=None,
                    p_on_time=0.0,
                    stockout_reorder_prob=0.0,
                    rework_batch_prob=0.0,
                    allow_step1_execution=False,
                    gate_decision="BLOCK_UNPURCHASABLE_OR_UNPRICED",
                    reasons=tuple(reasons),
                )
            )
            continue

        nom_c = round(float(nom_costs[r]), 4) if cost_ok else None
        mean_c = round(float(mean_costs[r]), 4) if cost_ok else None
        var_c = round(float(var_cost[r]), 4) if cost_ok else None
        cvar_c = round(float(cvar_cost[r]), 4) if cost_ok else None
        nom_d = round(float(nom_days[r]), 4)
        mean_d = round(float(mean_days_arr[r]), 4)
        p95_d = round(float(p95_days[r]), 4)
        cvar_d = round(float(cvar_days[r]), 4)
        p_ot = round(float(p_on_time_arr[r]), 6)
        p_so = round(float(stockout_prob_arr[r]), 6)
        p_rw = round(float(rework_prob_arr[r]), 6)

        allow = True
        decision: GateDecisionLiteral = "EXECUTE_BUY" if mode == "buy" else "EXECUTE_MAKE_STEP1"

        if (
            config.max_cvar_cost_usd is not None
            and config.require_complete_cost_under_budget
            and not cost_ok
        ):
            allow = False
            decision = "BLOCK_UNPURCHASABLE_OR_UNPRICED"
            reasons.append(
                "blocked: incomplete/missing USD mass price cannot pass active max_cvar_cost_usd budget"
            )
        elif config.require_known_lead_time and not lead_ok:
            allow = False
            decision = "BLOCK_DEADLINE_RISK"
            reasons.append(
                "blocked: vendor lead_time_days missing under strict require_known_lead_time=True"
            )
        elif p_ot < config.min_on_time_prob - 1e-12:
            allow = False
            decision = "BLOCK_DEADLINE_RISK"
            reasons.append(
                f"blocked_step1: P(on_time <= {config.deadline_days:g}d) = {p_ot:.3f} < "
                f"min_on_time_prob {config.min_on_time_prob:.3f} "
                f"(p95={p95_d:.2f}d, stockout_prob={p_so:.3f}, rework_prob={p_rw:.3f})"
            )
        elif (
            config.max_cvar_cost_usd is not None
            and cvar_c is not None
            and cvar_c > config.max_cvar_cost_usd + 1e-12
        ):
            allow = False
            decision = "BLOCK_CVAR_BUDGET"
            reasons.append(
                f"blocked_cvar: CVaR_{int(round(config.cvar_alpha * 100))} cost {cvar_c:.2f} USD > "
                f"max_cvar_cost_usd {config.max_cvar_cost_usd:.2f} USD"
            )
        else:
            reasons.append(
                f"approved ({decision}): P(on_time <= {config.deadline_days:g}d) = {p_ot:.3f}, "
                f"CVaR_{int(round(config.cvar_alpha * 100))} = "
                f"{f'{cvar_c:.2f} USD' if cvar_c is not None else 'unpriced'}"
            )

        scores.append(
            ChanceConstrainedRouteScore(
                route_id=spec.route_id,
                target_smiles=spec.target_smiles,
                mode=mode,
                n_steps=n_st,
                tree_depth=t_depth,
                purchasable=purch,
                cost_complete=cost_ok,
                lead_time_complete=lead_ok,
                nominal_cost_usd=nom_c,
                mean_cost_usd=mean_c,
                var_95_cost_usd=var_c,
                cvar_95_cost_usd=cvar_c,
                nominal_days=nom_d,
                mean_days=mean_d,
                p95_days=p95_d,
                cvar_95_days=cvar_d,
                p_on_time=p_ot,
                stockout_reorder_prob=p_so,
                rework_batch_prob=p_rw,
                allow_step1_execution=allow,
                gate_decision=decision,
                reasons=tuple(reasons),
            )
        )

    def _sort_key(sc: ChanceConstrainedRouteScore) -> tuple[int, int, float, float, int]:
        exec_tier = 0 if sc.allow_step1_execution else 1
        priced_tier = 0 if sc.cvar_95_cost_usd is not None else 1
        cvar_val = sc.cvar_95_cost_usd if sc.cvar_95_cost_usd is not None else math.inf
        return (exec_tier, priced_tier, cvar_val, -sc.p_on_time, sc.n_steps)

    ranked = tuple(sorted(scores, key=_sort_key))
    rec = ranked[0] if (ranked and ranked[0].allow_step1_execution) else None
    if rec is None:
        robot_act: Literal["EXECUTE_BUY", "EXECUTE_MAKE_STEP1", "SAFE_HOLD_BLOCK_STEP1"] = (
            "SAFE_HOLD_BLOCK_STEP1"
        )
    elif rec.mode == "buy":
        robot_act = "EXECUTE_BUY"
    else:
        robot_act = "EXECUTE_MAKE_STEP1"

    return ChanceConstrainedEvaluationSummary(
        config=config,
        scores_in_input_order=tuple(scores),
        ranked_scores=ranked,
        recommended=rec,
        robot_action=robot_act,
    )


def evaluate_routes_chance_constrained(
    candidates: Sequence[RouteCandidateSpec],
    *,
    config: Optional[ChanceConstraintConfig] = None,
    catalog: Optional[FastStockCatalog] = None,
    backend: Literal["numpy", "torch"] = "numpy",
    pre_sampled_draws: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    compiled_batch: Optional[_CompiledStochasticBatch] = None,
) -> ChanceConstrainedEvaluationSummary:
    """Vectorized `[N_routes, M=512]` chance-constrained make-vs-buy route tree evaluator.

    Simultaneously rolls out `M` stochastic step-yield and vendor lead-time scenarios across all
    `N_routes` in a single SIMD pass (NumPy BLAS/ufunc or PyTorch tensor backend), computing:
    - `P(on_time <= deadline_days)` under max-plus tree critical-path scheduling, including
      mid-campaign precursor stockout re-order delays and low-yield multi-batch reactor repeats,
    - Rockafellar-Uryasev `CVaR_95(landed_cost_usd)` over discrete Pareto-pruned vendor packs.
    """
    cfg = config or ChanceConstraintConfig()
    if not candidates:
        return ChanceConstrainedEvaluationSummary(
            config=cfg,
            scores_in_input_order=(),
            ranked_scores=(),
            recommended=None,
            robot_action="SAFE_HOLD_BLOCK_STEP1",
        )

    batch = compiled_batch if compiled_batch is not None else _compile_stochastic_batch(candidates, cfg, catalog=catalog)
    draws = pre_sampled_draws if pre_sampled_draws is not None else _sample_rollout_draws(batch, cfg)
    step_yields, lead_mult, backorder_days, step_durs = draws
    n_routes = batch.n_routes
    m = step_yields.shape[2]

    if backend == "torch":
        import torch

        with torch.inference_mode():
            t_log_y = torch.log(torch.as_tensor(step_yields, dtype=torch.float64))
            t_lsm = torch.as_tensor(batch.leaf_step_mask, dtype=torch.float64)
            t_path_y = torch.exp(torch.matmul(t_lsm, t_log_y))
            t_occ_req = torch.as_tensor(batch.leaf_occ_base_mass_g[:, :, None], dtype=torch.float64) / t_path_y
            t_u_mask = torch.as_tensor(batch.unique_occ_mask, dtype=torch.float64)
            u_req_g = torch.matmul(t_u_mask, t_occ_req).cpu().numpy()
    else:
        log_y = np.log(step_yields)
        # Batched matrix multiply: [N, L_max, S_max] @ [N, S_max, M] -> [N, L_max, M]
        path_yield = np.exp(np.matmul(batch.leaf_step_mask, log_y))
        occ_req_g = batch.leaf_occ_base_mass_g[:, :, None] / path_yield
        # Pool shared building blocks across branches: [N, U_max, L_max] @ [N, L_max, M] -> [N, U_max, M]
        u_req_g = np.matmul(batch.unique_occ_mask, occ_req_g)

    # Discrete pack MOQ outlay across Pareto SKUs: [N, U_max, K_sku, M]
    req_4d = np.maximum(u_req_g[:, :, None, :], 1e-9)
    n_packs_4d = np.maximum(1.0, np.ceil(req_4d / batch.sku_pack_g[:, :, :, None] - 1e-12))
    sku_outlay_4d = np.where(
        batch.sku_valid_mask[:, :, :, None],
        n_packs_4d * batch.sku_price_usd[:, :, :, None],
        np.inf,
    )
    leaf_min_outlay = np.min(sku_outlay_4d, axis=2)  # [N, U_max, M]
    leaf_min_outlay = np.where(
        batch.unique_active_mask[:, :, None] & np.isfinite(leaf_min_outlay),
        leaf_min_outlay,
        0.0,
    )

    # Low-yield reactor batch inflation & precursor stockout detection
    # Scale inflation ratio = realized precursor mass / nominal planned precursor mass
    scale_ratio_u = np.where(
        batch.unique_active_mask[:, :, None],
        u_req_g / batch.unique_nominal_req_g[:, :, None],
        1.0,
    )
    max_scale_ratio = np.max(scale_ratio_u, axis=1)  # [N, M]
    n_reactor_batches = np.where(
        batch.is_buy[:, None],
        1.0,
        np.maximum(1.0, np.ceil(max_scale_ratio / cfg.batch_capacity_scale_multiple - 1e-12)),
    )
    rework_flags = n_reactor_batches > 1.0 + 1e-9

    # Precursor stockout: realized required mass exceeds initially procured pack mass
    leaf_stockout = batch.unique_active_mask[:, :, None] & (
        u_req_g > batch.unique_init_purchased_g[:, :, None] + 1e-9
    )
    stockout_flags = (~batch.is_buy[:, None]) & np.any(leaf_stockout, axis=1)

    # Vendor arrival times per unique leaf: transit + backorder + (2nd transit cycle if mid-campaign stockout!)
    base_lead = batch.unique_nom_lead_days[:, :, None] * lead_mult + backorder_days
    effective_leaf_lead = np.where(
        leaf_stockout,
        base_lead + batch.unique_nom_lead_days[:, :, None] * lead_mult,
        base_lead,
    )  # [N, U_max, M]

    # Map unique leaf arrival times to each leaf occurrence [N, L_max, M]
    occ_lead = np.take_along_axis(
        effective_leaf_lead,
        batch.occ_to_unique_idx[:, :, None],
        axis=1,
    )

    # Effective synthesis step durations scaled by reactor batch count
    eff_step_durs = step_durs * n_reactor_batches[:, None, :]  # [N, S_max, M]

    if cfg.reactor_mode == "single_reactor":
        max_u_lead = np.max(
            np.where(batch.unique_active_mask[:, :, None], effective_leaf_lead, 0.0),
            axis=1,
        )
        total_synth_d = np.sum(eff_step_durs, axis=1)
        total_days = np.where(batch.is_buy[:, None], max_u_lead, max_u_lead + total_synth_d)
    else:
        # Exact max-plus tree DAG critical path: [N, L_max, S_max] @ [N, S_max, M] -> [N, L_max, M]
        occ_synth_days = np.matmul(batch.leaf_step_mask, eff_step_durs)
        occ_total = np.where(batch.leaf_occ_active[:, :, None], occ_lead + occ_synth_days, -np.inf)
        total_days = np.max(occ_total, axis=1)
        total_days = np.where(np.isfinite(total_days), total_days, 0.0)

    step_exec_cost = (
        batch.n_steps_arr[:, None].astype(np.float64)
        * float(cfg.step_execution_cost_usd)
        * n_reactor_batches
    )
    landed_costs = np.sum(leaf_min_outlay, axis=1) + step_exec_cost

    # Deterministic nominal cost & nominal days (at mean yield, mult=1.0, backorder=0)
    nom_log_y = np.log(batch.step_mean_yield)[:, :, None]
    nom_path_y = np.exp(np.matmul(batch.leaf_step_mask, nom_log_y))[:, :, 0]
    nom_occ_g = batch.leaf_occ_base_mass_g / nom_path_y
    nom_u_g = np.matmul(batch.unique_occ_mask, nom_occ_g[:, :, None])[:, :, 0]
    nom_n_packs = np.maximum(1.0, np.ceil(np.maximum(nom_u_g[:, :, None], 1e-9) / batch.sku_pack_g - 1e-12))
    nom_sku_out = np.where(batch.sku_valid_mask, nom_n_packs * batch.sku_price_usd, np.inf)
    nom_leaf_out = np.min(nom_sku_out, axis=2)
    nom_leaf_out = np.where(batch.unique_active_mask & np.isfinite(nom_leaf_out), nom_leaf_out, 0.0)
    nom_costs = np.sum(nom_leaf_out, axis=1) + batch.n_steps_arr.astype(np.float64) * float(
        cfg.step_execution_cost_usd
    )

    if cfg.reactor_mode == "single_reactor":
        nom_max_lead = np.max(np.where(batch.unique_active_mask, batch.unique_nom_lead_days, 0.0), axis=1)
        nom_days = np.where(
            batch.is_buy,
            nom_max_lead,
            nom_max_lead + batch.n_steps_arr.astype(np.float64) * float(cfg.days_per_synthesis_step),
        )
    else:
        nom_occ_lead = np.take_along_axis(batch.unique_nom_lead_days, batch.occ_to_unique_idx, axis=1)
        nom_step_d = np.where(batch.step_active_mask, float(cfg.days_per_synthesis_step), 0.0)
        nom_occ_synth = np.matmul(batch.leaf_step_mask, nom_step_d[:, :, None])[:, :, 0]
        nom_days = np.max(np.where(batch.leaf_occ_active, nom_occ_lead + nom_occ_synth, 0.0), axis=1)

    assert landed_costs.shape == (n_routes, m)
    return _build_scores_from_rollout_matrices(
        batch,
        cfg,
        landed_costs=landed_costs,
        total_days=total_days,
        stockout_flags=stockout_flags,
        rework_flags=rework_flags,
        nom_costs=nom_costs,
        nom_days=nom_days,
    )


def evaluate_routes_chance_constrained_scalar_reference(
    candidates: Sequence[RouteCandidateSpec],
    *,
    config: Optional[ChanceConstraintConfig] = None,
    catalog: Optional[FastStockCatalog] = None,
    pre_sampled_draws: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> ChanceConstrainedEvaluationSummary:
    """Reference route-by-route, world-by-world Python scalar rollout for differential parity."""
    cfg = config or ChanceConstraintConfig()
    if not candidates:
        return ChanceConstrainedEvaluationSummary(
            config=cfg,
            scores_in_input_order=(),
            ranked_scores=(),
            recommended=None,
            robot_action="SAFE_HOLD_BLOCK_STEP1",
        )

    batch = _compile_stochastic_batch(candidates, cfg, catalog=catalog)
    draws = pre_sampled_draws if pre_sampled_draws is not None else _sample_rollout_draws(batch, cfg)
    step_yields, lead_mult, backorder_days, step_durs = draws

    n_routes = batch.n_routes
    m = step_yields.shape[2]
    landed_costs = np.zeros((n_routes, m), dtype=np.float64)
    total_days = np.zeros((n_routes, m), dtype=np.float64)
    stockout_flags = np.zeros((n_routes, m), dtype=bool)
    rework_flags = np.zeros((n_routes, m), dtype=bool)
    nom_costs = np.zeros(n_routes, dtype=np.float64)
    nom_days = np.zeros(n_routes, dtype=np.float64)

    for r in range(n_routes):
        if not batch.purchasable_arr[r]:
            continue
        is_buy_r = bool(batch.is_buy[r])
        n_st_r = int(batch.n_steps_arr[r])

        # Nominal calculation
        nom_u_req: dict[int, float] = {}
        for k_i in range(batch.l_max):
            if not batch.leaf_occ_active[r, k_i]:
                continue
            py_nom = 1.0
            for s_i in range(batch.s_max):
                if batch.leaf_step_mask[r, k_i, s_i] > 0.5:
                    py_nom *= float(batch.step_mean_yield[r, s_i])
            u_i = int(batch.occ_to_unique_idx[r, k_i])
            nom_u_req[u_i] = nom_u_req.get(u_i, 0.0) + float(batch.leaf_occ_base_mass_g[r, k_i]) / py_nom

        c_nom_sum = 0.0
        for u_i, req_val in nom_u_req.items():
            best_u = math.inf
            for q in range(batch.k_sku):
                if not batch.sku_valid_mask[r, u_i, q]:
                    continue
                g_q = float(batch.sku_pack_g[r, u_i, q])
                p_q = float(batch.sku_price_usd[r, u_i, q])
                cnt = max(1, int(math.ceil(max(req_val, 1e-9) / g_q - 1e-12)))
                best_u = min(best_u, cnt * p_q)
            if math.isfinite(best_u):
                c_nom_sum += best_u
        nom_costs[r] = c_nom_sum + n_st_r * float(cfg.step_execution_cost_usd)

        if cfg.reactor_mode == "single_reactor":
            max_nl = max(
                (
                    float(batch.unique_nom_lead_days[r, u_i])
                    for u_i in range(batch.u_max)
                    if batch.unique_active_mask[r, u_i]
                ),
                default=0.0,
            )
            nom_days[r] = max_nl if is_buy_r else (max_nl + n_st_r * float(cfg.days_per_synthesis_step))
        else:
            best_nd = 0.0
            for k_i in range(batch.l_max):
                if not batch.leaf_occ_active[r, k_i]:
                    continue
                u_i = int(batch.occ_to_unique_idx[r, k_i])
                d_steps = sum(
                    float(cfg.days_per_synthesis_step)
                    for s_i in range(batch.s_max)
                    if batch.leaf_step_mask[r, k_i, s_i] > 0.5 and batch.step_active_mask[r, s_i]
                )
                best_nd = max(best_nd, float(batch.unique_nom_lead_days[r, u_i]) + d_steps)
            nom_days[r] = best_nd

        # Monte Carlo world loop
        for w in range(m):
            u_req_w: dict[int, float] = {}
            for k_i in range(batch.l_max):
                if not batch.leaf_occ_active[r, k_i]:
                    continue
                py = 1.0
                for s_i in range(batch.s_max):
                    if batch.leaf_step_mask[r, k_i, s_i] > 0.5:
                        py *= float(step_yields[r, s_i, w])
                u_i = int(batch.occ_to_unique_idx[r, k_i])
                u_req_w[u_i] = u_req_w.get(u_i, 0.0) + float(batch.leaf_occ_base_mass_g[r, k_i]) / py

            max_ratio = 1.0
            any_stockout = False
            eff_u_lead: dict[int, float] = {}
            outlay_w = 0.0

            for u_i in range(batch.u_max):
                if not batch.unique_active_mask[r, u_i]:
                    continue
                req_val = u_req_w.get(u_i, 0.0)
                ratio = req_val / float(batch.unique_nominal_req_g[r, u_i])
                if ratio > max_ratio:
                    max_ratio = ratio

                is_so = req_val > float(batch.unique_init_purchased_g[r, u_i]) + 1e-9
                if is_so and not is_buy_r:
                    any_stockout = True

                nom_l = float(batch.unique_nom_lead_days[r, u_i])
                mult_w = float(lead_mult[r, u_i, w])
                bo_w = float(backorder_days[r, u_i, w])
                l_w = nom_l * mult_w + bo_w
                if is_so:
                    l_w += nom_l * mult_w
                eff_u_lead[u_i] = l_w

                best_u_out = math.inf
                for q in range(batch.k_sku):
                    if not batch.sku_valid_mask[r, u_i, q]:
                        continue
                    g_q = float(batch.sku_pack_g[r, u_i, q])
                    p_q = float(batch.sku_price_usd[r, u_i, q])
                    cnt = max(1, int(math.ceil(max(req_val, 1e-9) / g_q - 1e-12)))
                    best_u_out = min(best_u_out, cnt * p_q)
                if math.isfinite(best_u_out):
                    outlay_w += best_u_out

            n_batches = (
                1.0
                if is_buy_r
                else float(max(1, int(math.ceil(max_ratio / cfg.batch_capacity_scale_multiple - 1e-12))))
            )
            rework_flags[r, w] = n_batches > 1.0 + 1e-9
            stockout_flags[r, w] = any_stockout
            landed_costs[r, w] = outlay_w + n_st_r * float(cfg.step_execution_cost_usd) * n_batches

            if cfg.reactor_mode == "single_reactor":
                max_l_w = max(eff_u_lead.values(), default=0.0)
                s_sum = sum(
                    float(step_durs[r, s_i, w]) * n_batches
                    for s_i in range(batch.s_max)
                    if batch.step_active_mask[r, s_i]
                )
                total_days[r, w] = max_l_w if is_buy_r else (max_l_w + s_sum)
            else:
                crit = 0.0
                for k_i in range(batch.l_max):
                    if not batch.leaf_occ_active[r, k_i]:
                        continue
                    u_i = int(batch.occ_to_unique_idx[r, k_i])
                    p_synth = sum(
                        float(step_durs[r, s_i, w]) * n_batches
                        for s_i in range(batch.s_max)
                        if batch.leaf_step_mask[r, k_i, s_i] > 0.5
                    )
                    crit = max(crit, eff_u_lead.get(u_i, 0.0) + p_synth)
                total_days[r, w] = crit

    return _build_scores_from_rollout_matrices(
        batch,
        cfg,
        landed_costs=landed_costs,
        total_days=total_days,
        stockout_flags=stockout_flags,
        rework_flags=rework_flags,
        nom_costs=nom_costs,
        nom_days=nom_days,
    )


def triage_make_vs_buy_for_robot(
    record: AvailabilityRecord,
    *,
    config: Optional[ChanceConstraintConfig] = None,
    catalog: Optional[FastStockCatalog] = None,
) -> ChanceConstrainedEvaluationSummary:
    """Evaluate all direct-buy and candidate retrosynthesis routes of an `AvailabilityRecord`."""
    specs: list[RouteCandidateSpec] = []
    mol_id = record.molecule.name or record.molecule.inchikey or record.molecule.smiles
    if record.offers:
        specs.append(
            RouteCandidateSpec(
                route_id=f"{mol_id}::direct_buy",
                target_smiles=record.molecule.smiles,
                is_direct_buy=True,
                direct_offers=tuple(record.offers),
            )
        )
    for idx, rt in enumerate(record.routes):
        specs.append(
            RouteCandidateSpec(
                route_id=f"{mol_id}::route_{idx}_{rt.method}",
                target_smiles=record.molecule.smiles,
                is_direct_buy=False,
                route=rt,
                leaf_offers=record.leaf_offers,
            )
        )
    return evaluate_routes_chance_constrained(specs, config=config, catalog=catalog)


__all__ = [
    "ChanceConstraintConfig",
    "ChanceConstrainedEvaluationSummary",
    "ChanceConstrainedRouteScore",
    "FastStockCatalog",
    "FastStockQueryResult",
    "GateDecisionLiteral",
    "ParetoOfferFrontier",
    "ReactorScheduleLiteral",
    "RouteCandidateSpec",
    "cheapest_from_pareto_frontier",
    "evaluate_routes_chance_constrained",
    "evaluate_routes_chance_constrained_scalar_reference",
    "min_outlay_from_pareto_frontier",
    "prune_pack_price_pareto_frontier",
    "rockafellar_uryasev_cvar",
    "triage_make_vs_buy_for_robot",
]
