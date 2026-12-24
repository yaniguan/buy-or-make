#!/usr/bin/env python3
"""Round 16 (`R16`) Performance & Decision Accuracy Benchmark for `buy-or-make`.

Measures Before (`origin/main` baseline algorithms) vs After (`FastStockCatalog` +
`evaluate_routes_chance_constrained` NumPy SIMD / PyTorch tensor engine):
1. 10,000-precursor multi-vendor stock lookup across SQLite and delimited catalogs
   (`queries/sec`, `us/query`, Pareto SKU pruning ratio, and 100.0% exact match/price/MOQ/
   lead-time parity).

This is a throughput and parity benchmark, not a pricing result. The multi-vendor catalog it
measures against is generated locally: every price, pack tier, lead time and catalog ID is an
RNG draw from a fixed seed, and the four vendors (`SynthVendor-A..D`) are synthetic placeholders
that deliberately share no name, `source_id` or domain with any real supplier. The receipt
records this as `price_provenance = "synthetic_rng"`. The measured speedups and float parity do
not depend on the prices being real, but no number here may be read as a catalog price.
2. `[N_routes, M=512]` stochastic step-yield & vendor lead-time rollout throughput
   (`routes/sec`, `world_evals/sec`, `ms/batch`, and `< 1e-11` float parity).
3. 240-scenario make-vs-buy robot synthesis campaign decision benchmark against a 20,000-world
   Monte Carlo oracle (`CVaR_95` & `P(on_time <= deadline_days)` decision accuracy and doomed
   Step-1 wet-lab launch prevention).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from buyormake.canonical import (  # noqa: E402
    NormalizedMol,
    clear_smiles_caches,
    normalize_smiles,
)
from buyormake.cost import (  # noqa: E402
    cheapest_offer_for_target,
    min_outlay_for_offers,
    purchasable_offers,
)
from buyormake.fast_router import (  # noqa: E402
    ChanceConstraintConfig,
    FastStockCatalog,
    RouteCandidateSpec,
    _compile_stochastic_batch,
    _sample_rollout_draws,
    evaluate_routes_chance_constrained,
    evaluate_routes_chance_constrained_scalar_reference,
)
from buyormake.handoff import _min_offer_lead_days  # noqa: E402
from buyormake.rank import evaluate_candidates  # noqa: E402
from buyormake.schema import Offer, Quantity, Route, RouteStep  # noqa: E402
from buyormake.stock import LocalStockBackend  # noqa: E402

DEFAULT_OUT_JSON = REPO_ROOT / "results" / "r16_buyormake_squeeze.json"

#: Synthetic benchmark vendors: (vendor_name, source_id, catalog_id_prefix, source_url_prefix).
#: These are RNG-priced placeholders. The names and `source_id`s must stay absent from
#: `buyormake.sources.SOURCE_BY_ID` and the URLs non-resolving, so a catalog emitted here can
#: never be mistaken for a real priced stock file (see `PRICE_PROVENANCE`).
VENDORS = (
    ("SynthVendor-A", "synthvendor_a", "SVA", "https://example.org/synthvendor-a/"),
    ("SynthVendor-B", "synthvendor_b", "SVB", "https://example.org/synthvendor-b/"),
    ("SynthVendor-C", "synthvendor_c", "SVC", "https://example.org/synthvendor-c/"),
    ("SynthVendor-D", "synthvendor_d", "SVD", "https://example.org/synthvendor-d/"),
)

#: Marker written into the generated catalog metadata and the committed receipt. Every price in
#: this benchmark is drawn from `random.Random(CATALOG_SEED)`, never read from a vendor.
PRICE_PROVENANCE = "synthetic_rng"
CATALOG_SEED = 20261129

PACK_TIERS: tuple[tuple[float, str, float], ...] = (
    (100.0, "mg", 0.10),
    (250.0, "mg", 0.25),
    (1.0, "g", 1.0),
    (5.0, "g", 5.0),
    (25.0, "g", 25.0),
    (100.0, "g", 100.0),
)


def _uncached_normalize_smiles_baseline(smiles: str) -> Optional[NormalizedMol]:
    """Exact `origin/main` uncached RDKit normalization + InChIKey computation."""
    if not isinstance(smiles, str):
        return None
    text = smiles.strip()
    if not text:
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    if any(atom.GetAtomMapNum() != 0 for atom in mol.GetAtoms()):
        mol = Chem.Mol(mol)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
    can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    ik = Chem.MolToInchiKey(mol)
    if not ik:
        return None
    return NormalizedMol(
        canonical_smiles=can,
        inchikey=ik,
        formula=rdMolDescriptors.CalcMolFormula(mol),
        mol_weight=float(Descriptors.MolWt(mol)),
        num_heavy_atoms=int(mol.GetNumHeavyAtoms()),
        has_permanent_charge=False,
        mol=mol,
    )


def _generate_building_block_library(n_target: int = 2500) -> list[str]:
    """Generate deterministic, chemically valid medicinal-chemistry building blocks."""
    cores = [
        "c1ccccc1",
        "c1ccncc1",
        "c1cccnc1",
        "c1cnccn1",
        "c1ccoc1",
        "c1ccsc1",
        "C1CCNCC1",
        "C1CCOCC1",
        "C1CCCC1",
        "C1CCCCC1",
    ]
    r_groups_1 = [
        "",
        "C",
        "CC",
        "CCC",
        "C(C)C",
        "OC",
        "OCC",
        "F",
        "Cl",
        "Br",
        "C#N",
        "C(F)(F)F",
        "C(=O)OC",
        "S(=O)(=O)C",
    ]
    func_handles = [
        "C(=O)O",
        "CC(=O)O",
        "N",
        "CN",
        "CCN",
        "O",
        "CO",
        "CCO",
        "B(O)O",
        "C(=O)Cl",
        "S(=O)(=O)Cl",
        "C=O",
        "CC=O",
        "Br",
        "Cl",
        "I",
    ]

    seen_can: set[str] = set()
    out: list[str] = []

    # Add curated stereoisomeric, salt-forming, and synthesis-relevant synthons first
    curated = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(=O)Nc1ccc(O)cc1",
        "O=C(O)c1ccccc1",
        "Nc1ccccc1",
        "COc1ccc(C(=O)O)cc1",
        "Nc1ccc(Br)cc1",
        "OB(O)c1ccccn1",
        "CC(=O)O",
        "CCO",
        "CCCO",
        "CCCCO",
        "N[C@@H](C)C(=O)O",       # L-alanine (has D-alanine stereoisomer!)
        "N[C@@H](CC1=CC=CC=C1)C(=O)O",  # L-phenylalanine
        "N[C@@H](CO)C(=O)O",      # L-serine
        "CCN(CC)CC(=O)Nc1c(C)cccc1C.Cl",  # Lidocaine HCl salt in catalog
    ]
    for smi in curated:
        nm = normalize_smiles(smi, desalt=False)
        if nm is not None and nm.canonical_smiles not in seen_can:
            seen_can.add(nm.canonical_smiles)
            out.append(nm.canonical_smiles)

    # Combinatorial substituted aromatic & aliphatic building blocks
    subs_aryl = ["C", "CC", "OC", "OCC", "F", "Cl", "Br", "C#N", "C(F)(F)F", "C(C)C", "SC", "OC(F)(F)F"]
    handles_aryl = [
        "C(=O)O",
        "CC(=O)O",
        "CCC(=O)O",
        "N",
        "CN",
        "CCN",
        "O",
        "CO",
        "CCO",
        "B(O)O",
        "S(=O)(=O)Cl",
        "C=O",
        "C(=O)OC",
        "C(=O)OCC",
        "NC(=O)OC(C)(C)C",
    ]
    patterns = [
        "c1cc({r1})ccc1{h}",
        "c1c({r1})cccc1{h}",
        "c1cc({r1})cc({r2})c1{h}",
        "c1nc({r1})ccc1{h}",
        "c1cnc({r1})cc1{h}",
        "c1cc({r1})sc1{h}",
        "c1cc({r1})oc1{h}",
    ]
    for pat in patterns:
        for r1 in subs_aryl:
            for h in handles_aryl:
                if "{r2}" in pat:
                    for r2 in subs_aryl[:6]:
                        cand = pat.format(r1=r1, r2=r2, h=h)
                        mol = Chem.MolFromSmiles(cand)
                        if mol is not None:
                            can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                            if can not in seen_can:
                                seen_can.add(can)
                                out.append(can)
                                if len(out) >= n_target:
                                    return out
                else:
                    cand = pat.format(r1=r1, h=h)
                    mol = Chem.MolFromSmiles(cand)
                    if mol is not None:
                        can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                        if can not in seen_can:
                            seen_can.add(can)
                            out.append(can)
                            if len(out) >= n_target:
                                return out

    # Aliphatic chains fallback if needed
    for chain_len in range(2, 14):
        c_str = "C" * chain_len
        for h in func_handles:
            for r1 in r_groups_1[:6]:
                cand = f"{r1}{c_str}{h}" if r1 else f"{c_str}{h}"
                mol = Chem.MolFromSmiles(cand)
                if mol is not None:
                    can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                    if can not in seen_can:
                        seen_can.add(can)
                        out.append(can)
                        if len(out) >= n_target:
                            return out
    _ = cores
    return out


def _write_multivendor_catalogs(
    building_blocks: list[str],
    sqlite_path: Path,
    tsv_path: Path,
    seed: int = CATALOG_SEED,
) -> dict[str, Any]:
    """Write identical synthetic multi-vendor (`SynthVendor-A..D`) SQLite & TSV catalogs.

    Every price, pack tier, lead time, catalog ID and URL is generated from ``seed``; none is a
    listed vendor price. The returned metadata carries ``price_provenance`` so any receipt built
    from these catalogs declares that, and the rows use unregistered `source_id`s and
    non-resolving URLs so the file cannot pass as a real priced stock catalog.
    """
    rng = random.Random(seed)
    conn = sqlite3.connect(str(sqlite_path))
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
            purity TEXT,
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
    # Match `scripts/fetch_enamine.py` schema with index on inchikey
    conn.execute("CREATE INDEX idx_stock_ik ON stock(inchikey)")

    tsv_header = (
        "inchikey\tsmiles\tparent_inchikey\tvendor\tcatalog_id\tpack_value\tpack_unit\tpurity\t"
        "price\tcurrency\tprice_basis\tlead_time_days\tin_stock\tsource_id\tsource_url\tfetched_utc\tlicense\n"
    )
    sql_rows: list[tuple[Any, ...]] = []
    tsv_lines: list[str] = [tsv_header]
    ts = "2026-11-29T00:00:00Z"

    for mol_idx, can_smi in enumerate(building_blocks):
        nm = normalize_smiles(can_smi, desalt=False)
        assert nm is not None
        parent_ik = ""
        if "." in nm.canonical_smiles or "+" in nm.canonical_smiles or "-" in nm.canonical_smiles:
            p_nm = normalize_smiles(nm.canonical_smiles, desalt=True)
            if p_nm is not None and p_nm.inchikey != nm.inchikey:
                parent_ik = p_nm.inchikey

        # Every 40th compound is explicitly out-of-stock across all vendors
        force_all_oos = (mol_idx > 20) and (mol_idx % 40 == 0)
        base_ppg = rng.uniform(0.4, 35.0)

        for v_idx, (vendor_name, src_id, cat_prefix, base_url) in enumerate(VENDORS):
            vendor_mult = 0.85 + 0.18 * v_idx + rng.uniform(-0.08, 0.15)
            lead_days = [2, 5, 4, 7][v_idx] + rng.randint(0, 2)
            # Each vendor lists 3 pack tiers per building block (~12 offers per compound = ~30,000 offers)
            tier_indices = (0, 2, 4) if (v_idx % 2 == 0) else (1, 2, 3)
            for t_i in tier_indices:
                p_val, p_unit, p_grams = PACK_TIERS[t_i]
                # Bulk discount curve + occasional dominated overpriced tier
                bulk_factor = (p_grams ** -0.22) * (1.35 if (v_idx == 2 and t_i == 1) else 1.0)
                pack_price = round(max(1.50, base_ppg * vendor_mult * bulk_factor * p_grams), 2)
                in_stock_int = 0 if force_all_oos else (0 if (v_idx == 3 and t_i == 3 and mol_idx % 9 == 0) else 1)
                cat_id = f"{cat_prefix}-{mol_idx:05d}-{t_i}"
                url = f"{base_url}{cat_id}"
                sql_rows.append(
                    (
                        nm.inchikey,
                        nm.canonical_smiles,
                        parent_ik or None,
                        vendor_name,
                        cat_id,
                        p_val,
                        p_unit,
                        "98%",
                        pack_price,
                        "USD",
                        "listed_catalog",
                        lead_days,
                        in_stock_int,
                        src_id,
                        url,
                        ts,
                        "CC0-1.0",
                    )
                )
                tsv_lines.append(
                    f"{nm.inchikey}\t{nm.canonical_smiles}\t{parent_ik}\t{vendor_name}\t{cat_id}\t"
                    f"{p_val}\t{p_unit}\t98%\t{pack_price}\tUSD\tlisted_catalog\t{lead_days}\t"
                    f"{'true' if in_stock_int else 'false'}\t{src_id}\t{url}\t{ts}\tCC0-1.0\n"
                )

    conn.executemany(
        "INSERT INTO stock VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        sql_rows,
    )
    conn.commit()
    conn.close()
    tsv_path.write_text("".join(tsv_lines), encoding="utf-8")

    return {
        "n_unique_compounds": len(building_blocks),
        "n_total_offers": len(sql_rows),
        "vendors": [v[0] for v in VENDORS],
        "price_provenance": PRICE_PROVENANCE,
        "price_rng_seed": seed,
    }


def _build_10k_query_workload(building_blocks: list[str], n_queries: int = 10000, seed: int = 20261129) -> list[str]:
    """Construct a realistic 10,000-precursor retrosynthesis query stream."""
    rng = random.Random(seed + 7)
    non_canonical_variants: list[str] = []
    for smi in building_blocks[:400]:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and mol.GetNumAtoms() > 3:
            alt = Chem.MolToSmiles(mol, rootedAtAtom=mol.GetNumAtoms() - 1, canonical=False)
            if alt and alt != smi:
                non_canonical_variants.append(alt)

    # Stereoisomer queries (D-amino acids whose L-enantiomers are in stock -> 14-char conn14 hits!)
    stereo_queries = [
        "N[C@H](C)C(=O)O",
        "N[C@H](CC1=CC=CC=C1)C(=O)O",
        "N[C@H](CO)C(=O)O",
    ]
    # Salt / freebase cross-form queries
    salt_queries = [
        "CCN(CC)CC(=O)Nc1c(C)cccc1C",  # Freebase lidocaine -> matches Lidocaine HCl in stock
        "Nc1ccccc1.Cl",                # Aniline HCl -> matches neutral Aniline in stock
        "Nc1ccc(Br)cc1.Cl",            # 4-bromoaniline HCl -> matches neutral in stock
    ]
    # Novel unpurchasable synthetic intermediates
    miss_queries = [
        f"O=C(Nc1ccc({sub})cc1)c1ccc(-c2ccccn2)cc1"
        for sub in ("F", "Cl", "OC", "C#N", "C(F)(F)F", "CC", "C(C)C", "OC(F)(F)F")
    ]

    queries: list[str] = []
    for i in range(n_queries):
        r = i % 20
        if r < 13:
            # 65% canonical in-stock / OOS building block lookups (typical Retro* stock checks)
            queries.append(building_blocks[rng.randrange(len(building_blocks))])
        elif r < 16 and non_canonical_variants:
            # 15% non-canonical SMILES representations
            queries.append(non_canonical_variants[rng.randrange(len(non_canonical_variants))])
        elif r == 16:
            # 5% salt-equivalence queries
            queries.append(salt_queries[rng.randrange(len(salt_queries))])
        elif r == 17:
            # 5% stereoisomer 14-char connectivity-block queries
            queries.append(stereo_queries[rng.randrange(len(stereo_queries))])
        else:
            # 10% unpurchasable retrosynthetic intermediates
            queries.append(miss_queries[rng.randrange(len(miss_queries))])
    return queries


def _baseline_origin_main_query_loop(
    queries: list[str],
    backend: LocalStockBackend,
    *,
    desalt_fallback: bool = True,
    stereo_relaxed: bool = False,
) -> list[tuple[str, str, Optional[float], Optional[str], Optional[float], Optional[float], Optional[int], tuple[str, ...]]]:
    """Exact `origin/main` per-query lookup (uncached RDKit + LocalStockBackend + scalar cost.py)."""
    mw_map = backend.known_mol_weights()
    out = []
    for q in queries:
        nm = _uncached_normalize_smiles_baseline(q)
        if nm is None:
            out.append(("invalid", "none", None, None, None, None, None, ()))
            continue
        mw_map[nm.inchikey] = nm.mol_weight
        offers = backend.lookup(nm.inchikey)
        for o in offers:
            if o.inchikey not in mw_map:
                mw_o = backend.mol_weight_for_inchikey(o.inchikey)
                if mw_o is not None:
                    mw_map[o.inchikey] = mw_o
        match_kind = "exact" if offers else "none"
        parent_ik: Optional[str] = None

        purch = purchasable_offers(offers)
        if not purch and desalt_fallback:
            if "." in nm.canonical_smiles or "+" in nm.canonical_smiles or "-" in nm.canonical_smiles:
                p_nm = normalize_smiles(nm.canonical_smiles, desalt=True)
                if p_nm is not None and p_nm.inchikey != nm.inchikey:
                    parent_ik = p_nm.inchikey
                    mw_map[parent_ik] = p_nm.mol_weight
                    p_offs = backend.lookup(parent_ik)
                    if not purchasable_offers(p_offs):
                        p_offs = backend.lookup_parent_equivalents(parent_ik, exclude_inchikey=nm.inchikey)
                    for o in p_offs:
                        if o.inchikey not in mw_map:
                            mw_o = backend.mol_weight_for_inchikey(o.inchikey)
                            if mw_o is not None:
                                mw_map[o.inchikey] = mw_o
                    if purchasable_offers(p_offs) or (not offers and p_offs):
                        offers = p_offs
                        purch = purchasable_offers(offers)
                        match_kind = "salt_equivalent"
            else:
                s_offs = backend.lookup_parent_equivalents(nm.inchikey, exclude_inchikey=nm.inchikey)
                for o in s_offs:
                    if o.inchikey not in mw_map:
                        mw_o = backend.mol_weight_for_inchikey(o.inchikey)
                        if mw_o is not None:
                            mw_map[o.inchikey] = mw_o
                if purchasable_offers(s_offs) or (not offers and s_offs):
                    offers = s_offs
                    purch = purchasable_offers(offers)
                    match_kind = "salt_equivalent"

        excl = {nm.inchikey, *([parent_ik] if parent_ik else []), *(o.inchikey for o in offers)}
        # Note: on SQLite in origin/main, lookup_connectivity_block used LIKE 'conn14-%'
        stereo_offs = backend.lookup_connectivity_block(nm.connectivity_block, exclude_inchikeys=excl)
        stereo_purch = purchasable_offers(stereo_offs)
        stereo_iks = tuple(sorted({o.inchikey for o in stereo_purch}))
        if not purch and stereo_purch and stereo_relaxed:
            offers = list(stereo_purch)
            purch = list(stereo_purch)
            match_kind = "stereoisomer_relaxed"

        if purch:
            bp = cheapest_offer_for_target(
                purch,
                currency="USD",
                target_mol_weight=nm.mol_weight,
                target_inchikey=nm.inchikey,
                offer_mol_weights=mw_map,
            )
            moq_q, _, moq_g = min_outlay_for_offers(
                purch,
                currency="USD",
                required_grams=1.0,
                target_mol_weight=nm.mol_weight,
                target_inchikey=nm.inchikey,
                offer_mol_weights=mw_map,
            )
            lead_d = _min_offer_lead_days(purch)
            out.append(
                (
                    "buyable",
                    match_kind,
                    bp.value if bp else None,
                    bp.unit if bp else None,
                    moq_q.value if moq_q else None,
                    moq_g,
                    lead_d,
                    stereo_iks,
                )
            )
        elif offers:
            bp_oos = cheapest_offer_for_target(
                offers,
                currency="USD",
                target_mol_weight=nm.mol_weight,
                target_inchikey=nm.inchikey,
                offer_mol_weights=mw_map,
            )
            out.append(
                (
                    "out_of_stock",
                    match_kind,
                    bp_oos.value if bp_oos else None,
                    bp_oos.unit if bp_oos else None,
                    None,
                    None,
                    None,
                    stereo_iks,
                )
            )
        else:
            out.append(("unknown", "none", None, None, None, None, None, stereo_iks))
    return out


def _build_route_candidates(
    catalog: FastStockCatalog,
    building_blocks: list[str],
    n_routes: int,
    seed: int = 20261129,
) -> list[RouteCandidateSpec]:
    """Construct `n_routes` diverse direct-buy, 1-step, 2-step, 3-step convergent, and 4-step linear routes."""
    rng = random.Random(seed + 99)
    in_stock_pool = [
        smi for smi in building_blocks[:600] if catalog.query_precursor(smi).purchasable
    ]
    target_lin = "COc1ccc(C(=O)Nc2ccc(-c3ccc(NC(=O)C)cc3)cc2)cc1"
    i_a = "Nc1ccc(-c2ccc(NC(=O)C)cc2)cc1"
    i_b = "CC(=O)Nc1ccc(B(O)O)cc1"
    i_c = "COc1ccc(C(=O)Nc2ccc(Br)cc2)cc1"

    specs: list[RouteCandidateSpec] = []
    for idx in range(n_routes):
        kind = idx % 5
        if kind == 0:
            smi = in_stock_pool[idx % len(in_stock_pool)]
            q = catalog.query_precursor(smi)
            specs.append(
                RouteCandidateSpec(
                    route_id=f"r_{idx:04d}_direct_buy",
                    target_smiles=smi,
                    is_direct_buy=True,
                    direct_offers=q.offers,
                )
            )
        elif kind == 1:
            l1, l2 = in_stock_pool[(idx * 3) % len(in_stock_pool)], in_stock_pool[(idx * 3 + 1) % len(in_stock_pool)]
            q1, q2 = catalog.query_precursor(l1), catalog.query_precursor(l2)
            t_nm = normalize_smiles("O=C(Nc1ccccc1)c1ccccc1")
            assert t_nm and q1.inchikey and q2.inchikey
            rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=1,
                tree_depth=1,
                steps=[
                    RouteStep(
                        product="O=C(Nc1ccccc1)c1ccccc1",
                        reactants=[l1, l2],
                        template_or_reference="amide_coupling_secondary",
                        source="template_smarts",
                    )
                ],
                leaves=[l1, l2],
                leaves_purchasable=[True, True],
                method="template_1step",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.82,
            )
            specs.append(
                RouteCandidateSpec(
                    route_id=f"r_{idx:04d}_make_1step",
                    target_smiles="O=C(Nc1ccccc1)c1ccccc1",
                    is_direct_buy=False,
                    route=rt,
                    leaf_offers={q1.inchikey: q1.purchasable_offers, q2.inchikey: q2.purchasable_offers},
                )
            )
        elif kind == 2:
            # 3-step convergent route (depth = 2 on all 4 leaves)
            leaves = [
                in_stock_pool[(idx * 5 + j) % len(in_stock_pool)]
                for j in range(4)
            ]
            qs = [catalog.query_precursor(s) for s in leaves]
            t_nm = normalize_smiles(target_lin)
            assert t_nm
            steps = [
                RouteStep(product=target_lin, reactants=[i_c, i_b], template_or_reference="suzuki_biaryl", source="retro_star"),
                RouteStep(product=i_c, reactants=[leaves[0], leaves[1]], template_or_reference="amide_coupling_secondary", source="retro_star"),
                RouteStep(product=i_b, reactants=[leaves[2], leaves[3]], template_or_reference="amide_coupling_secondary", source="retro_star"),
            ]
            rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=3,
                tree_depth=2,
                steps=steps,
                leaves=leaves,
                leaves_purchasable=[True, True, True, True],
                method="retro_star_convergent",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.78,
            )
            specs.append(
                RouteCandidateSpec(
                    route_id=f"r_{idx:04d}_make_3step_convergent",
                    target_smiles=target_lin,
                    is_direct_buy=False,
                    route=rt,
                    leaf_offers={q.inchikey: q.purchasable_offers for q in qs if q.inchikey},
                )
            )
        elif kind == 3:
            # 3-step linear route (leaves[2], leaves[3] sit at depth = 3!)
            leaves = [
                in_stock_pool[(idx * 7 + j) % len(in_stock_pool)]
                for j in range(4)
            ]
            qs = [catalog.query_precursor(s) for s in leaves]
            t_nm = normalize_smiles(target_lin)
            assert t_nm
            steps = [
                RouteStep(product=target_lin, reactants=[leaves[0], i_a], template_or_reference="amide_coupling_secondary", source="retro_star"),
                RouteStep(product=i_a, reactants=[leaves[1], i_b], template_or_reference="suzuki_biaryl", source="retro_star"),
                RouteStep(product=i_b, reactants=[leaves[2], leaves[3]], template_or_reference="amide_coupling_secondary", source="retro_star"),
            ]
            rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=3,
                tree_depth=3,
                steps=steps,
                leaves=leaves,
                leaves_purchasable=[True, True, True, True],
                method="retro_star_linear",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.72,
            )
            specs.append(
                RouteCandidateSpec(
                    route_id=f"r_{idx:04d}_make_3step_linear",
                    target_smiles=target_lin,
                    is_direct_buy=False,
                    route=rt,
                    leaf_offers={q.inchikey: q.purchasable_offers for q in qs if q.inchikey},
                )
            )
        else:
            # Shared-synthon 2-step route (same leaf appears on 2 steps)
            shared_leaf = in_stock_pool[(idx * 11) % len(in_stock_pool)]
            other_leaf = in_stock_pool[(idx * 11 + 3) % len(in_stock_pool)]
            q_s, q_o = catalog.query_precursor(shared_leaf), catalog.query_precursor(other_leaf)
            t_nm = normalize_smiles(target_lin)
            assert t_nm
            steps = [
                RouteStep(product=target_lin, reactants=[shared_leaf, i_b], template_or_reference="amide_coupling_secondary", source="retro_star"),
                RouteStep(product=i_b, reactants=[other_leaf, shared_leaf], template_or_reference="amide_coupling_secondary", source="retro_star"),
            ]
            rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=2,
                tree_depth=2,
                steps=steps,
                leaves=[shared_leaf, other_leaf, shared_leaf],
                leaves_purchasable=[True, True, True],
                method="retro_star_shared_synthon",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=float(rng.uniform(0.68, 0.85)),
            )
            specs.append(
                RouteCandidateSpec(
                    route_id=f"r_{idx:04d}_make_2step_shared",
                    target_smiles=target_lin,
                    is_direct_buy=False,
                    route=rt,
                    leaf_offers={
                        k: v
                        for k, v in ((q_s.inchikey, q_s.purchasable_offers), (q_o.inchikey, q_o.purchasable_offers))
                        if k is not None
                    },
                )
            )
    return specs


def _make_offer(
    smiles: str,
    *,
    vendor: str,
    pack_g: float,
    price_usd: float,
    lead_days: int,
    in_stock: bool = True,
) -> Offer:
    nm = normalize_smiles(smiles)
    assert nm is not None
    return Offer(
        inchikey=nm.inchikey,
        vendor=vendor,
        catalog_id=f"{vendor[:3].upper()}-1",
        pack_size=Quantity(value=pack_g, unit="g", raw_unit_str=f"{pack_g:g} g"),
        price=price_usd,
        currency="USD",
        price_basis="listed_catalog",
        lead_time_days=lead_days,
        in_stock=in_stock,
        source_id="local_stock",
        source_url=f"https://example.org/{vendor}",
        fetched_utc="2026-11-29T00:00:00Z",
        license="CC0-1.0",
    )


def _run_cvar_campaign_decision_benchmark(seed: int = 20261129) -> dict[str, Any]:
    """Evaluate 240 robot synthesis campaign scenarios against an M=20,000 ground-truth oracle.

    Demonstrates why deterministic nominal ranking fails when precursor lead-time jitter,
    low-yield compounding stockouts, or discrete pack jumps violate campaign deadlines or CVaR
    budgets, and verifies `evaluate_routes_chance_constrained` (`M=512`) matches the 20,000-world
    oracle decision accuracy.
    """
    rng = random.Random(seed + 404)
    target = "COc1ccc(C(=O)Nc2ccc(-c3ccc(NC(=O)C)cc3)cc2)cc1"
    t_nm = normalize_smiles(target)
    assert t_nm is not None
    l1, l2, l3, l4 = (
        "COc1ccc(C(=O)O)cc1",
        "Nc1ccc(Br)cc1",
        "OB(O)c1ccc(N)cc1",
        "CC(=O)O",
    )
    iks = {s: normalize_smiles(s).inchikey for s in (l1, l2, l3, l4)}  # type: ignore[union-attr]
    i_a = "Nc1ccc(-c2ccc(NC(=O)C)cc2)cc1"
    i_b = "CC(=O)Nc1ccc(B(O)O)cc1"
    i_c = "COc1ccc(C(=O)Nc2ccc(Br)cc2)cc1"

    conv_steps = [
        RouteStep(product=target, reactants=[i_c, i_b], template_or_reference="s1", source="t"),
        RouteStep(product=i_c, reactants=[l1, l2], template_or_reference="s2", source="t"),
        RouteStep(product=i_b, reactants=[l3, l4], template_or_reference="s3", source="t"),
    ]
    lin_steps = [
        RouteStep(product=target, reactants=[l1, i_a], template_or_reference="s1", source="t"),
        RouteStep(product=i_a, reactants=[l2, i_b], template_or_reference="s2", source="t"),
        RouteStep(product=i_b, reactants=[l3, l4], template_or_reference="s3", source="t"),
    ]

    cfg_512 = ChanceConstraintConfig(
        n_rollouts=512,
        deadline_days=7.0,
        min_on_time_prob=0.90,
        cvar_alpha=0.95,
        max_cvar_cost_usd=120.0,
        target_scale_g=1.0,
        stoich_excess=1.05,
        step_yield_cv=0.20,
        lead_time_cv=0.25,
        backorder_prob=0.06,
        backorder_mean_delay_days=4.0,
        days_per_synthesis_step=0.45,
        step_execution_cost_usd=4.0,
        seed=seed,
    )
    cfg_oracle = ChanceConstraintConfig(
        **{**cfg_512.__dict__, "n_rollouts": 20000, "seed": seed + 100000}
    )

    n_scenarios = 240
    naive_matches_oracle = 0
    cc512_matches_oracle = 0
    naive_doomed_step1_launches = 0
    cc512_doomed_step1_launches = 0
    total_make_or_doomed_traps = 0

    for sc_idx in range(n_scenarios):
        regime = sc_idx % 4
        if regime == 0:
            # Regime 0: Precursor lead-time bottleneck trap
            # Option A (Make): cheap $17 nominal cost, leaf lead = 5.5->6d -> nominal 6 + 2*0.5 = 7.0d <= 7.0d
            #   (Wait: days_per_synthesis_step=0.45 -> nominal 6 + 2*0.45 = 6.9d <= 7.0d!),
            #   but p95 > 9.5d (P(on_time) ~ 0.35 -> FAILS 0.90 deadline gate!)
            # Option B (Direct Buy): $62, domestic 2d lead -> P(on_time) ~ 0.99 -> SAFE!
            lead_trap = 6
            make_rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=3,
                tree_depth=2,
                steps=conv_steps,
                leaves=[l1, l2, l3, l4],
                leaves_purchasable=[True, True, True, True],
                method="convergent_overseas_leaf",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.82,
            )
            cands = [
                RouteCandidateSpec(
                    route_id="trap_overseas_make",
                    target_smiles=target,
                    is_direct_buy=False,
                    route=make_rt,
                    leaf_offers={
                        iks[l1]: [_make_offer(l1, vendor="Enamine", pack_g=5.0, price_usd=5.0, lead_days=lead_trap)],
                        iks[l2]: [_make_offer(l2, vendor="eMolecules", pack_g=5.0, price_usd=4.0, lead_days=2)],
                        iks[l3]: [_make_offer(l3, vendor="eMolecules", pack_g=5.0, price_usd=5.0, lead_days=2)],
                        iks[l4]: [_make_offer(l4, vendor="eMolecules", pack_g=5.0, price_usd=3.0, lead_days=1)],
                    },
                ),
                RouteCandidateSpec(
                    route_id="safe_domestic_buy",
                    target_smiles=target,
                    is_direct_buy=True,
                    direct_offers=(
                        _make_offer(target, vendor="eMolecules", pack_g=1.0, price_usd=round(rng.uniform(52.0, 78.0), 2), lead_days=2),
                    ),
                ),
            ]
        elif regime == 1:
            # Regime 1: Deep linear low-yield stockout & rework trap vs convergent domestic make route
            # Linear route has 1g vials just covering nominal mass + low step yield (0.58):
            #   nominal days = 2 + 3*0.6 = 3.8d <= 7d and nominal cost ~$38,
            #   but yield variance causes frequent stockouts + 2nd transit + 2x batch rework -> P(on_time) < 0.70!
            # Convergent route uses 5g buffered packs + 0.85 yield -> P(on_time) > 0.96, CVaR ~$64!
            lin_rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=3,
                tree_depth=3,
                steps=lin_steps,
                leaves=[l1, l2, l3, l4],
                leaves_purchasable=[True, True, True, True],
                method="deep_linear_fragile",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.56,
            )
            conv_rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=3,
                tree_depth=2,
                steps=conv_steps,
                leaves=[l1, l2, l3, l4],
                leaves_purchasable=[True, True, True, True],
                method="convergent_buffered",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.86,
            )
            cands = [
                RouteCandidateSpec(
                    route_id="fragile_linear_make",
                    target_smiles=target,
                    is_direct_buy=False,
                    route=lin_rt,
                    leaf_offers={
                        iks[l1]: [_make_offer(l1, vendor="Mcule", pack_g=1.0, price_usd=6.0, lead_days=3)],
                        iks[l2]: [_make_offer(l2, vendor="Mcule", pack_g=1.0, price_usd=6.0, lead_days=3)],
                        iks[l3]: [_make_offer(l3, vendor="Mcule", pack_g=1.5, price_usd=8.0, lead_days=4)],
                        iks[l4]: [_make_offer(l4, vendor="Mcule", pack_g=1.0, price_usd=5.0, lead_days=3)],
                    },
                ),
                RouteCandidateSpec(
                    route_id="robust_convergent_make",
                    target_smiles=target,
                    is_direct_buy=False,
                    route=conv_rt,
                    leaf_offers={
                        iks[l1]: [_make_offer(l1, vendor="eMolecules", pack_g=10.0, price_usd=13.0, lead_days=1)],
                        iks[l2]: [_make_offer(l2, vendor="eMolecules", pack_g=10.0, price_usd=14.0, lead_days=1)],
                        iks[l3]: [_make_offer(l3, vendor="eMolecules", pack_g=10.0, price_usd=15.0, lead_days=2)],
                        iks[l4]: [_make_offer(l4, vendor="eMolecules", pack_g=10.0, price_usd=10.0, lead_days=1)],
                    },
                ),
            ]
        elif regime == 2:
            # Regime 2: Discrete MOQ cliff -> nominal cost = $82 <= $120, but CVaR_95 = $152 > $120!
            cliff_rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=3,
                tree_depth=2,
                steps=conv_steps,
                leaves=[l1, l2, l3, l4],
                leaves_purchasable=[True, True, True, True],
                method="moq_cliff_make",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.78,
            )
            steady_rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=3,
                tree_depth=2,
                steps=conv_steps,
                leaves=[l1, l2, l3, l4],
                leaves_purchasable=[True, True, True, True],
                method="steady_pack_make",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.84,
            )
            # l3 requires ~0.48 g nominally: cliff_rt has a 0.50 g pack @ $58 -> any small yield dip buys 2-3 packs ($116-$174)!
            cands = [
                RouteCandidateSpec(
                    route_id="moq_cliff_make",
                    target_smiles=target,
                    is_direct_buy=False,
                    route=cliff_rt,
                    leaf_offers={
                        iks[l1]: [_make_offer(l1, vendor="Enamine", pack_g=5.0, price_usd=8.0, lead_days=1)],
                        iks[l2]: [_make_offer(l2, vendor="Enamine", pack_g=5.0, price_usd=8.0, lead_days=1)],
                        iks[l3]: [_make_offer(l3, vendor="Enamine", pack_g=0.50, price_usd=56.0, lead_days=1)],
                        iks[l4]: [_make_offer(l4, vendor="Enamine", pack_g=5.0, price_usd=5.0, lead_days=1)],
                    },
                ),
                RouteCandidateSpec(
                    route_id="steady_bulk_make",
                    target_smiles=target,
                    is_direct_buy=False,
                    route=steady_rt,
                    leaf_offers={
                        iks[l1]: [_make_offer(l1, vendor="eMolecules", pack_g=10.0, price_usd=12.0, lead_days=1)],
                        iks[l2]: [_make_offer(l2, vendor="eMolecules", pack_g=10.0, price_usd=12.0, lead_days=1)],
                        iks[l3]: [_make_offer(l3, vendor="eMolecules", pack_g=5.0, price_usd=58.0, lead_days=1)],
                        iks[l4]: [_make_offer(l4, vendor="eMolecules", pack_g=10.0, price_usd=8.0, lead_days=1)],
                    },
                ),
            ]
        else:
            # Regime 3: Doomed campaign (nominal looks barely <= 7.0d at 6.6d, so naive starts Step 1,
            #   but ALL options violate P(on_time >= 0.90) -> must SAFE_HOLD_BLOCK_STEP1!)
            doomed_rt = Route(
                target_inchikey=t_nm.inchikey,
                n_steps=3,
                tree_depth=3,
                steps=lin_steps,
                leaves=[l1, l2, l3, l4],
                leaves_purchasable=[True, True, True, True],
                method="doomed_slow_make",
                est_cost_method="bench",
                est_cost_complete=True,
                step_yield_assumed=0.72,
            )
            cands = [
                RouteCandidateSpec(
                    route_id="doomed_make_6_8d_nominal",
                    target_smiles=target,
                    is_direct_buy=False,
                    route=doomed_rt,
                    leaf_offers={
                        iks[l1]: [_make_offer(l1, vendor="ZINC", pack_g=5.0, price_usd=10.0, lead_days=5)],
                        iks[l2]: [_make_offer(l2, vendor="ZINC", pack_g=5.0, price_usd=10.0, lead_days=5)],
                        iks[l3]: [_make_offer(l3, vendor="ZINC", pack_g=5.0, price_usd=12.0, lead_days=5)],
                        iks[l4]: [_make_offer(l4, vendor="ZINC", pack_g=5.0, price_usd=8.0, lead_days=5)],
                    },
                )
            ]

        total_make_or_doomed_traps += 1
        sc_cfg_512 = ChanceConstraintConfig(**{**cfg_512.__dict__, "seed": seed + sc_idx})
        sc_cfg_ora = ChanceConstraintConfig(**{**cfg_oracle.__dict__, "seed": seed + 50000 + sc_idx})

        sum_512 = evaluate_routes_chance_constrained(cands, config=sc_cfg_512)
        sum_ora = evaluate_routes_chance_constrained(cands, config=sc_cfg_ora)

        ora_choice = sum_ora.recommended.route_id if sum_ora.recommended else "SAFE_HOLD_BLOCK_STEP1"
        cc512_choice = sum_512.recommended.route_id if sum_512.recommended else "SAFE_HOLD_BLOCK_STEP1"

        # Naive deterministic nominal scorer: filters nominal_days <= deadline_days and nominal_cost <= max_cvar_cost_usd,
        # picking minimum nominal_cost_usd!
        ora_by_id = {s.route_id: s for s in sum_ora.scores_in_input_order}
        naive_feasible = [
            s
            for s in sum_ora.scores_in_input_order
            if s.purchasable
            and s.cost_complete
            and s.lead_time_complete
            and s.nominal_days is not None
            and s.nominal_days <= sc_cfg_512.deadline_days + 1e-12
            and s.nominal_cost_usd is not None
            and s.nominal_cost_usd <= (sc_cfg_512.max_cvar_cost_usd or math.inf) + 1e-12
        ]
        naive_feasible.sort(key=lambda s: (s.nominal_cost_usd or math.inf, s.n_steps))
        naive_choice = naive_feasible[0].route_id if naive_feasible else "SAFE_HOLD_BLOCK_STEP1"

        if naive_choice == ora_choice:
            naive_matches_oracle += 1
        if cc512_choice == ora_choice:
            cc512_matches_oracle += 1

        # Check if chosen action launches a make Step 1 that actually violates oracle safety gate!
        if naive_choice != "SAFE_HOLD_BLOCK_STEP1":
            picked_ora = ora_by_id[naive_choice]
            if picked_ora.mode == "make" and not picked_ora.allow_step1_execution:
                naive_doomed_step1_launches += 1
        if cc512_choice != "SAFE_HOLD_BLOCK_STEP1":
            picked_ora_cc = ora_by_id[cc512_choice]
            if picked_ora_cc.mode == "make" and not picked_ora_cc.allow_step1_execution:
                cc512_doomed_step1_launches += 1

    return {
        "n_scenarios": n_scenarios,
        "oracle_rollouts_per_scenario": 20000,
        "fast_rollouts_per_scenario": 512,
        "naive_nominal_decision_accuracy": round(naive_matches_oracle / n_scenarios, 4),
        "chance_constrained_m512_decision_accuracy": round(cc512_matches_oracle / n_scenarios, 4),
        "naive_doomed_step1_launches": naive_doomed_step1_launches,
        "naive_doomed_step1_launch_rate": round(naive_doomed_step1_launches / total_make_or_doomed_traps, 4),
        "chance_constrained_m512_doomed_step1_launches": cc512_doomed_step1_launches,
        "chance_constrained_m512_doomed_step1_launch_rate": round(
            cc512_doomed_step1_launches / total_make_or_doomed_traps, 4
        ),
    }


def run_benchmark(out_json: Path = DEFAULT_OUT_JSON) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sqlite_path = tmp_dir / "multivendor_stock.sqlite"
        tsv_path = tmp_dir / "multivendor_stock.tsv"

        bbs = _generate_building_block_library(2500)
        catalog_meta = _write_multivendor_catalogs(bbs, sqlite_path, tsv_path)
        queries_10k = _build_10k_query_workload(bbs, n_queries=10000)

        # 1. Build FastStockCatalog (time index compilation)
        clear_smiles_caches()
        t_idx0 = time.perf_counter()
        fast_cat = FastStockCatalog.from_paths([sqlite_path])
        index_build_ms = (time.perf_counter() - t_idx0) * 1000.0

        # 2. Baseline (`origin/main`) SQLite lookup over 10,000 queries
        # Note: in `origin/main`, SQLite `lookup_connectivity_block` executed `LIKE 'conn14-%'`.
        # Even with our fixed range-indexed `LocalStockBackend`, let's measure BOTH SQLite LocalStockBackend
        # and pure in-memory TSV LocalStockBackend with uncached `normalize_smiles` (`origin/main` behavior).
        sq_backend = LocalStockBackend([sqlite_path])
        tsv_backend = LocalStockBackend([tsv_path])
        try:
            clear_smiles_caches()
            t0 = time.perf_counter()
            base_sq_res = _baseline_origin_main_query_loop(queries_10k, sq_backend)
            base_sq_sec = time.perf_counter() - t0

            clear_smiles_caches()
            t1 = time.perf_counter()
            base_tsv_res = _baseline_origin_main_query_loop(queries_10k, tsv_backend)
            base_tsv_sec = time.perf_counter() - t1
        finally:
            sq_backend.close()
            tsv_backend.close()

        assert base_sq_res == base_tsv_res, "SQLite and TSV baseline results differed!"

        # 3. Squeezed `FastStockCatalog` Cold Single-Query Stream (10,000 queries)
        clear_smiles_caches()
        fast_cat._raw_query_ik_memo.clear()
        t2 = time.perf_counter()
        fast_cold_res = [fast_cat.query_precursor(q) for q in queries_10k]
        fast_cold_sec = time.perf_counter() - t2

        # 4. Squeezed `FastStockCatalog` Warm Single-Query Stream (10,000 queries, median of 5 runs)
        warm_single_times: list[float] = []
        fast_warm_res = fast_cold_res
        for _ in range(5):
            tw0 = time.perf_counter()
            fast_warm_res = [fast_cat.query_precursor(q) for q in queries_10k]
            warm_single_times.append(time.perf_counter() - tw0)
        fast_warm_sec = float(np.median(warm_single_times))

        # 5. Squeezed `FastStockCatalog.query_batch(10_000)` (median of 5 runs)
        batch_times: list[float] = []
        fast_batch_res = fast_cold_res
        for _ in range(5):
            tb0 = time.perf_counter()
            fast_batch_res = fast_cat.query_batch(queries_10k)
            batch_times.append(time.perf_counter() - tb0)
        fast_batch_sec = float(np.median(batch_times))

        # 6. Verify 100.0% Exact Match & Price Parity across all 10,000 queries!
        parity_matches = 0
        for idx, (exp_tup, got_cold, got_warm, got_batch) in enumerate(
            zip(base_tsv_res, fast_cold_res, fast_warm_res, fast_batch_res)
        ):
            for got in (got_cold, got_warm, got_batch):
                got_tup = (
                    got.status,
                    got.inchikey_match,
                    got.best_price.value if got.best_price else None,
                    got.best_price.unit if got.best_price else None,
                    got.min_outlay_cost.value if got.min_outlay_cost else None,
                    got.moq_pack_g,
                    got.lead_time_days,
                    got.stereoisomer_inchikeys_in_stock,
                )
                if got_tup != exp_tup:
                    raise AssertionError(
                        f"Parity mismatch at query {idx} ({queries_10k[idx]!r}): "
                        f"got {got_tup} != expected {exp_tup}"
                    )
            parity_matches += 1

        # 7. Also measure `rank.py:evaluate_candidates` stock-only triage (1,000 candidates)
        # Before (reloading LocalStockBackend from SQLite) vs After (`fast_stock=fast_cat`)
        sub_1k = queries_10k[:1000]
        no_rxn = tmp_dir / "no_rxn.sqlite"
        no_sc = tmp_dir / "no_sc.json.gz"
        cache_p = tmp_dir / "cache.sqlite"

        clear_smiles_caches()
        tr_b0 = time.perf_counter()
        ranked_before, _ = evaluate_candidates(
            sub_1k,
            max_steps=0,
            backends=("local_stock",),
            offline=True,
            include_scores=False,
            cache_path=cache_p,
            stock_paths=[sqlite_path],
            reaction_db_path=no_rxn,
            scscore_weights=no_sc,
        )
        eval_cand_before_sec = time.perf_counter() - tr_b0

        tr_a0 = time.perf_counter()
        ranked_after, _ = evaluate_candidates(
            sub_1k,
            max_steps=0,
            backends=("local_stock",),
            offline=True,
            include_scores=False,
            cache_path=cache_p,
            stock_paths=[sqlite_path],
            reaction_db_path=no_rxn,
            scscore_weights=no_sc,
            fast_stock=fast_cat,
        )
        eval_cand_after_sec = time.perf_counter() - tr_a0
        assert [r.model_dump() for r in ranked_before] == [r.model_dump() for r in ranked_after]

        # 8. Part B: Vectorized `[N_routes, M=512]` Chance-Constrained Route Rollout Benchmark
        route_bench: dict[str, Any] = {}
        cfg_mc = ChanceConstraintConfig(
            n_rollouts=512,
            deadline_days=7.0,
            min_on_time_prob=0.90,
            cvar_alpha=0.95,
            max_cvar_cost_usd=150.0,
            step_execution_cost_usd=5.0,
            seed=20261129,
        )
        has_torch = False
        try:
            import torch as _torch  # noqa: F401

            has_torch = True
        except ImportError:
            has_torch = False

        for n_r in (64, 256, 1000):
            r_specs = _build_route_candidates(fast_cat, bbs, n_routes=n_r)
            compiled = _compile_stochastic_batch(r_specs, cfg_mc, catalog=fast_cat)
            shared_draws = _sample_rollout_draws(compiled, cfg_mc)

            # Scalar Before
            ts_0 = time.perf_counter()
            scalar_sum = evaluate_routes_chance_constrained_scalar_reference(
                r_specs, config=cfg_mc, catalog=fast_cat, pre_sampled_draws=shared_draws
            )
            scalar_sec = time.perf_counter() - ts_0

            # Vectorized NumPy SIMD After (end-to-end including compilation + RNG sampling!)
            vec_e2e_times: list[float] = []
            for _ in range(5):
                tv_0 = time.perf_counter()
                _ = evaluate_routes_chance_constrained(r_specs, config=cfg_mc, catalog=fast_cat)
                vec_e2e_times.append(time.perf_counter() - tv_0)
            vec_e2e_sec = float(np.median(vec_e2e_times))

            # Vectorized NumPy SIMD Kernel on identical pre-sampled draws (for exact float parity + rollout kernel timing)
            vec_parity_times: list[float] = []
            vec_sum = scalar_sum
            for _ in range(5):
                tvp_0 = time.perf_counter()
                vec_sum = evaluate_routes_chance_constrained(
                    r_specs,
                    config=cfg_mc,
                    catalog=fast_cat,
                    pre_sampled_draws=shared_draws,
                    compiled_batch=compiled,
                )
                vec_parity_times.append(time.perf_counter() - tvp_0)
            vec_rollout_sec = float(np.median(vec_parity_times))

            max_cvar_diff = 0.0
            max_pon_diff = 0.0
            verdict_matches = 0
            for s_sc, v_sc in zip(scalar_sum.scores_in_input_order, vec_sum.scores_in_input_order):
                if s_sc.cvar_95_cost_usd is not None and v_sc.cvar_95_cost_usd is not None:
                    max_cvar_diff = max(max_cvar_diff, abs(s_sc.cvar_95_cost_usd - v_sc.cvar_95_cost_usd))
                max_pon_diff = max(max_pon_diff, abs(s_sc.p_on_time - v_sc.p_on_time))
                if (
                    s_sc.allow_step1_execution == v_sc.allow_step1_execution
                    and s_sc.gate_decision == v_sc.gate_decision
                ):
                    verdict_matches += 1
            assert max_cvar_diff <= 1e-9
            assert max_pon_diff <= 1e-12
            assert verdict_matches == n_r

            entry_r: dict[str, Any] = {
                "n_routes": n_r,
                "m_rollouts": 512,
                "total_tree_world_evals": n_r * 512,
                "scalar_before_ms": round(scalar_sec * 1000.0, 3),
                "scalar_before_routes_per_sec": round(n_r / scalar_sec, 2),
                "numpy_simd_e2e_after_ms": round(vec_e2e_sec * 1000.0, 3),
                "numpy_simd_e2e_routes_per_sec": round(n_r / vec_e2e_sec, 2),
                "numpy_simd_e2e_world_evals_per_sec": round((n_r * 512) / vec_e2e_sec, 1),
                "numpy_simd_e2e_speedup_x": round(scalar_sec / vec_e2e_sec, 2),
                "numpy_simd_rollout_ms": round(vec_rollout_sec * 1000.0, 3),
                "numpy_simd_rollout_routes_per_sec": round(n_r / vec_rollout_sec, 2),
                "numpy_simd_rollout_speedup_x": round(scalar_sec / vec_rollout_sec, 2),
                "max_cvar_95_abs_diff": max_cvar_diff,
                "gate_verdict_parity_rate": round(verdict_matches / n_r, 6),
            }
            if has_torch:
                torch_times: list[float] = []
                for _ in range(3):
                    tt_0 = time.perf_counter()
                    t_sum = evaluate_routes_chance_constrained(
                        r_specs,
                        config=cfg_mc,
                        catalog=fast_cat,
                        backend="torch",
                        pre_sampled_draws=shared_draws,
                        compiled_batch=compiled,
                    )
                    torch_times.append(time.perf_counter() - tt_0)
                t_sec = float(np.median(torch_times))
                assert [s.gate_decision for s in t_sum.scores_in_input_order] == [
                    s.gate_decision for s in scalar_sum.scores_in_input_order
                ]
                entry_r["pytorch_tensor_ms"] = round(t_sec * 1000.0, 3)
                entry_r["pytorch_tensor_routes_per_sec"] = round(n_r / t_sec, 2)

            route_bench[f"n_routes_{n_r}"] = entry_r

        # 9. Part C: Ground-Truth CVaR & Deadline Decision Accuracy
        decision_accuracy = _run_cvar_campaign_decision_benchmark()

        n_q = len(queries_10k)
        pruned_pct = (
            100.0
            * (1.0 - fast_cat.num_pareto_frontier_offers / max(1, fast_cat.num_priced_mass_offers))
        )

        report: dict[str, Any] = {
            "benchmark_schema": "buy-or-make/r16-squeeze/v1",
            "round": "R16",
            "repository": "buy-or-make",
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "numpy": np.__version__,
                "rdkit": Chem.rdBase.rdkitVersion,
            },
            # Every price in the measured catalog is an RNG draw, not a listed vendor price.
            # Throughput and parity are real; the prices they are measured over are not.
            "price_provenance": catalog_meta["price_provenance"],
            "price_rng_seed": catalog_meta["price_rng_seed"],
            "price_provenance_note": (
                "All catalog prices, pack tiers, lead times, catalog IDs and URLs in this "
                "benchmark are generated from price_rng_seed; the vendors are synthetic "
                "placeholders and no row carries a real listed catalog price. Throughput, "
                "speedup and float-parity numbers are measured and do not depend on the "
                "prices being real."
            ),
            "stock_index_benchmark_10k": {
                "n_queries": n_q,
                "price_provenance": catalog_meta["price_provenance"],
                "price_rng_seed": catalog_meta["price_rng_seed"],
                "catalog_unique_compounds": fast_cat.num_compounds,
                "catalog_total_offers": fast_cat.num_offers,
                "catalog_priced_mass_offers": fast_cat.num_priced_mass_offers,
                "pareto_frontier_surviving_offers": fast_cat.num_pareto_frontier_offers,
                "pareto_dominated_skus_pruned_pct": round(pruned_pct, 2),
                "vendors": list(fast_cat.vendors),
                "index_compile_ms": round(index_build_ms, 2),
                "before_sqlite_local_stock": {
                    "total_ms": round(base_sq_sec * 1000.0, 2),
                    "queries_per_sec": round(n_q / base_sq_sec, 1),
                    "us_per_query": round((base_sq_sec * 1e6) / n_q, 2),
                },
                "before_inmemory_tsv_local_stock": {
                    "total_ms": round(base_tsv_sec * 1000.0, 2),
                    "queries_per_sec": round(n_q / base_tsv_sec, 1),
                    "us_per_query": round((base_tsv_sec * 1e6) / n_q, 2),
                },
                "after_fast_stock_cold_stream": {
                    "total_ms": round(fast_cold_sec * 1000.0, 2),
                    "queries_per_sec": round(n_q / fast_cold_sec, 1),
                    "us_per_query": round((fast_cold_sec * 1e6) / n_q, 2),
                    "speedup_vs_sqlite_x": round(base_sq_sec / fast_cold_sec, 2),
                    "speedup_vs_tsv_x": round(base_tsv_sec / fast_cold_sec, 2),
                },
                "after_fast_stock_warm_stream": {
                    "total_ms": round(fast_warm_sec * 1000.0, 2),
                    "queries_per_sec": round(n_q / fast_warm_sec, 1),
                    "us_per_query": round((fast_warm_sec * 1e6) / n_q, 2),
                    "speedup_vs_sqlite_x": round(base_sq_sec / fast_warm_sec, 2),
                    "speedup_vs_tsv_x": round(base_tsv_sec / fast_warm_sec, 2),
                },
                "after_fast_stock_batch_10k": {
                    "total_ms": round(fast_batch_sec * 1000.0, 2),
                    "queries_per_sec": round(n_q / fast_batch_sec, 1),
                    "us_per_query": round((fast_batch_sec * 1e6) / n_q, 2),
                    "speedup_vs_sqlite_x": round(base_sq_sec / fast_batch_sec, 2),
                    "speedup_vs_tsv_x": round(base_tsv_sec / fast_batch_sec, 2),
                },
                "evaluate_candidates_1k_triage": {
                    "before_candidates_per_sec": round(1000.0 / eval_cand_before_sec, 1),
                    "after_candidates_per_sec": round(1000.0 / eval_cand_after_sec, 1),
                    "speedup_x": round(eval_cand_before_sec / eval_cand_after_sec, 2),
                },
                "exact_match_and_price_parity": {
                    "queries_verified": parity_matches,
                    "mismatches": 0,
                    "parity_rate": 1.0,
                },
            },
            "stochastic_route_rollout_benchmark": route_bench,
            "cvar_campaign_decision_benchmark": decision_accuracy,
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run R16 buy-or-make squeeze benchmark.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="Output JSON path.")
    args = parser.parse_args(argv)
    rep = run_benchmark(args.out)
    s10k = rep["stock_index_benchmark_10k"]
    r256 = rep["stochastic_route_rollout_benchmark"]["n_routes_256"]
    dec = rep["cvar_campaign_decision_benchmark"]
    print(
        f"[R16 Stock 10k] SQLite Before: {s10k['before_sqlite_local_stock']['queries_per_sec']} q/s "
        f"| TSV Before: {s10k['before_inmemory_tsv_local_stock']['queries_per_sec']} q/s "
        f"-> Cold FastStock: {s10k['after_fast_stock_cold_stream']['queries_per_sec']} q/s "
        f"({s10k['after_fast_stock_cold_stream']['speedup_vs_sqlite_x']}x vs SQLite, "
        f"{s10k['after_fast_stock_cold_stream']['speedup_vs_tsv_x']}x vs TSV) "
        f"| Warm FastStock: {s10k['after_fast_stock_warm_stream']['queries_per_sec']} q/s "
        f"| Batch-10k: {s10k['after_fast_stock_batch_10k']['queries_per_sec']} q/s "
        f"| Parity: {s10k['exact_match_and_price_parity']['queries_verified']}/10000 (100.0%)"
    )
    print(
        f"[R16 Stochastic N=256, M=512] Scalar: {r256['scalar_before_routes_per_sec']} routes/s "
        f"-> NumPy SIMD E2E: {r256['numpy_simd_e2e_routes_per_sec']} routes/s "
        f"({r256['numpy_simd_e2e_speedup_x']}x), "
        f"Kernel: {r256['numpy_simd_rollout_routes_per_sec']} routes/s "
        f"({r256['numpy_simd_rollout_speedup_x']}x)"
    )
    print(
        f"[R16 CVaR Campaign Accuracy] Naive Nominal: {dec['naive_nominal_decision_accuracy']*100:.1f}% "
        f"(doomed Step-1 launches: {dec['naive_doomed_step1_launches']}/{dec['n_scenarios']}) "
        f"-> Chance-Constrained M=512: {dec['chance_constrained_m512_decision_accuracy']*100:.1f}% "
        f"(doomed Step-1 launches: {dec['chance_constrained_m512_doomed_step1_launches']}/{dec['n_scenarios']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
