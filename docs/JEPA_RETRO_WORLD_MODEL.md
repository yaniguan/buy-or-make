# Action-Conditioned Retrosynthetic & Synthetic Molecular World Model (`RetroJEPA`)

`buyormake/world_model_jepa.py` implements **`RetroJEPA`**, a pure-NumPy + RDKit Joint-Embedding
Predictive Architecture (JEPA) world model for multi-step organic synthesis dynamics,
dual-null counterfactual reaction-template perturbation analysis, and stoichiometry- &
budget-shielded **Buy-or-Make Intent-to-Action** planning.

Because `buy-or-make` enforces a lean dependency footprint (`rdkit>=2023.9`, `pydantic>=2.6`,
`httpx>=0.27`, `numpy>=1.24` across Python 3.10-3.13 without `torch` or `scikit-learn`),
`RetroJEPA` is implemented end-to-end in vectorized **pure NumPy + RDKit** with exact analytical
backpropagation, `NumpyAdamW`, cosine annealing, and exponential moving average (EMA) target
encoder updates.

---

## 1. Architecture Overview

```mermaid
flowchart TD
    SMILES["Precursor & Target SMILES"] --> TOK["48-Slot Multi-Scale Tokenizer<br/>Band 0: Exact 12-Ch AtomVec12<br/>Band 1: 16-Slot FG_REACTIVITY_RANK & PGs<br/>Band 2: 8 Ring & Physicochem Slots<br/>Band 3: 12 Folded Morgan r=2 Sub-Bands"]
    TOK --> SCALER["TrainOnlyRobustScaler<br/>(Fit-Only-On-Train IQR Clipping + Robust Z-Score)"]
    SCALER --> ENC["Online Multi-Scale Encoder E_theta<br/>Role Emb + Value MLP + Within-Sample Rank Emb<br/>+ Stock/Corpus Tier Metatoken (Zeroed at Inference)<br/>+ Pre-LN Multi-Head Self-Attention (3 CLS Tokens)<br/>+ Stereographic Skip Readout -> S^(d-1)"]
    SCALER --> TENC["Stop-Gradient EMA Target Encoder E_bar<br/>(inference_zero_metatoken=True)"]
    ENC --> SIG["SIGReg Anti-Collapse Loss<br/>(Sliced-Wasserstein Isotropic Gaussian Matching)"]
    ENC --> DYN["Action-Conditioned World Model F_psi(z_r1, z_r2, a_tpl)<br/>-> (z_hat_prod, log sigma^2)"]
    DYN --> UNROLL["Closed-Loop Multi-Step Route Unroll<br/>z_0 -> z_hat_1 -> z_hat_2 -> z_hat_3"]
    TENC --> UNROLL
    ENC --> CF["Counterfactual Sliced-W2 Engine<br/>Active Template/Synthon Swap vs<br/>Inert Spectator & Random-Permutation Nulls"]
    DYN --> CEM["Intent-to-Buy/Make Planner<br/>1. Direct Listed USD BUY Triage<br/>2. Latent CEM + Best-First MAKE Shooting<br/>3. Split-Conformal Trust Radius<br/>4. Exact 12-Ch Stoichiometry & Chemoselectivity Gate<br/>5. Cumulative Listed USD Price Bound (0 Price Inventions)"]
```

---

## 2. Mathematical Formulation

### 2.1 Multi-Scale Molecular Tokenization & Fit-Only-On-Train Scaling

For each molecule $m$, RDKit and `buyormake.formal_retro_prover.mol_state_from_smiles` extract a
48-slot vector $x_{\text{raw}}(m) \in \mathbb{R}^{48}$ spanning four chemical scales:

1. **Fine Atomic Stoichiometry (`[0:12]`)**: Exact counts across all 12 channels of `ATOM_CHANNELS`
   $(\text{C, H, N, O, F, S, P, Cl, Br, I, B, Si})$.
2. **Functional-Group Reactivity Hierarchy (`[12:28]`)**: Active functional-group bits (`0..9`)
   weighted by `FG_REACTIVITY_RANK`, dormant protecting-group bits (`Boc`, `TBS`, `acetal` at
   active rank `0`), maximum active electrophilicity/nucleophilicity rank, and unprotected vs
   protected handle counts.
3. **Meso-Scale Ring & Physicochemical Descriptors (`[28:36]`)**: Total rings, aromatic rings,
   aliphatic rings, heavy-atom count, scaled molecular weight, TPSA, $F_{\text{sp}^3}$, and
   rotatable bond count.
4. **Local Substructure Density (`[36:48]`)**: 192-bit chiral radius-2 Morgan fingerprint folded
   into 12 pharmacophore density blocks of 16 bits each.

`TrainOnlyRobustScaler` computes quartiles $(q_{25}, q_{50}, q_{75})$ and clipping thresholds
$[q_{50} - \gamma \cdot s_{\text{IQR}},\, q_{50} + \gamma \cdot s_{\text{IQR}}]$ **exclusively on
`SPLIT_TRAIN`**, preventing any distributional leakage from held-out calibration or test scaffolds.

### 2.2 Dual `Value + Rank` Encoding, Batch Metatoken & Stereographic Spherical Readout

Given normalized tokens $x \in \mathbb{R}^{L}$ ($L = 48$), each slot $i \in \{0, \dots, L-1\}$
is encoded by combining its continuous magnitude with its within-sample ordinal rank
$r_i = \text{rank}(x)_i \in \{0, \dots, L-1\}$:

$$h_i^{(0)} = e^{\text{role}}_i + \text{MLP}_{\text{val}}(x_i) + e^{\text{rank}}_{r_i}$$

During training, a learnable **Corpus/Stock-Tier Batch Metatoken** $e^{\text{tier}}_c$ and three
multi-scale readout tokens $[\text{CLS}_{\text{fine}}, \text{CLS}_{\text{meso}}, \text{CLS}_{\text{global}}]$
are prepended before Pre-LayerNorm Multi-Head Self-Attention and GELU FFN layers. At inference and
for all target-encoder views, `inference_zero_metatoken=True` replaces $e^{\text{tier}}_c$ with
$0 \in \mathbb{R}^d$ so representations depend strictly on molecular structure.

To preserve radial molecular size (heavy-atom count / molecular weight) under unit-sphere
projection, the readout combines an orthogonal role-preserving skip basis with a homogeneous
stereographic bias coordinate ($\beta_d = 3.5$) before L2 normalization:

$$z_{\text{raw}} = (W_{\text{skip}} x + \beta) + 0.45\,\text{MLP}_{\text{read}}([\text{CLS}_{1:3}, \bar{h}]), \qquad z = \frac{z_{\text{raw}}}{\|z_{\text{raw}}\|_2} \in \mathbb{S}^{d-1}$$

### 2.3 `SIGReg` Anti-Collapse & Closed-Loop Multi-Step Dynamics

To prevent representation collapse without $O(d^2)$ covariance matrices, `SIGReg` matches random
1D projections $U \in \mathbb{R}^{d \times M}$ of $Z_{\text{raw}}$ to sorted isotropic Gaussian
samples $G \sim \mathcal{N}(0, I)$ via 1D Sliced-Wasserstein Huber loss plus a variance floor:

$$\mathcal{L}_{\text{SIGReg}}(Z_{\text{raw}}) = \frac{1}{BM}\sum_{b,m} \rho_{\text{Huber}}\!\left((Z_{\text{raw}} U)_{(b), m} - G_{(b), m}\right) + \frac{0.25}{d}\sum_{j=1}^d \max\!\left(0, 1 - \sqrt{\text{Var}(Z_{\cdot, j}) + \epsilon}\right)$$

The action-conditioned forward world model $F_\psi(z_{r_1}, z_{r_2}, a_{\text{tpl}}) \to (\hat{z}_{\text{prod}}, \log \sigma^2)$
combines asymmetric precursor residual maps with a template-specific leaving-group shift and a
non-linear interaction MLP over $[z_{r_1}, z_{r_2}, z_{r_1}+z_{r_2}, z_{r_1}\odot z_{r_2}, e_a]$.
During multi-step training, step-1 predictions $\hat{z}_1$ are fed **closed-loop** into step-2
($\hat{z}_1 \xrightarrow{a_2} \hat{z}_2$) against stop-gradient EMA target latents
($\bar{\theta} \leftarrow \tau \bar{\theta} + (1 - \tau)\theta$), while $\log \sigma^2$ is
calibrated by heteroscedastic Gaussian NLL and Split-Conformal quantile $\hat{q}_{1-\alpha}$ on
`SPLIT_CALIB`.

### 2.4 Formal Stoichiometry & Budget-Shielded Intent-to-Buy/Make Planning

Given an intent `(target_smiles, max_budget_usd, max_steps)`:

1. **Direct BUY Triage**: Queries `purchasable_offers` for listed USD prices (`price <= max_budget_usd`).
   Per `buyormake.priced_track`, null prices (`Offer.price is None`) are **never** invented or
   treated as `$0`.
2. **MAKE Planning via Latent CEM + Best-First Shooting**: At each open subgoal $z_{\text{node}}$,
   Latent Cross-Entropy Method (CEM) warm-started by $\pi^{\text{retro}}_\phi(z_{\text{node}})$
   optimizes precursor latents $(\tilde{z}_{r_1}, \tilde{z}_{r_2})$ and template probabilities
   through $F_\psi$. Candidate RDKit SMARTS disconnections over all 15 reaction classes (including
   `Boc`, `TBS`, and `acetal` protection/deprotection) are **hard-filtered** by:
   - **Exact 12-Channel Atom Conservation**: $a(r_1) + a(r_2) = a(\text{product}) + a(\text{leaving})$
     across all 12 channels of `AtomVec12`.
   - **Chemoselectivity Conflict Guards**: Both `buyormake.routes._has_chemoselectivity_conflict`
     and `buyormake.formal_retro_prover` competing functional-group rank masks.
   - **Split-Conformal Uncertainty Gate**: Rejects out-of-distribution latent transitions exceeding
     the calibrated trust radius.
   - **Cumulative Listed USD Cost Bound**: $\sum_{\ell \in \text{leaves}} \text{price}_{\text{USD}}(\ell) \le \text{max\_budget\_usd}$,
     outputting `"ABSTAIN_OVER_BUDGET"` whenever every chemically valid route exceeds budget or
     depends on unpriced open-stock leaves (`price_invention_count == 0`).

---

## 3. Strict Leave-One-Scaffold-Out (`LOAO`) Benchmark Results

All evaluations partition **18 distinct heterocyclic core families** (`630` verified multi-step
reaction transitions spanning 1-to-4 step medicinal-chemistry synthesis routes across **270
disjoint Bemis-Murcko scaffolds**) into:

- **`SPLIT_TRAIN`**: 12 core families / 180 Murcko scaffolds / 420 transitions (`indole`,
  `quinoline`, `isoquinoline`, `benzofuran`, `benzimidazole`, `indazole`, `naphthalene`,
  `benzoxazole`, `furopyridine`, `imidazopyridine`, `chromone`, `dibenzofuran`)
- **`SPLIT_CALIB`**: 3 core families / 45 Murcko scaffolds / 105 transitions (`benzothiazole`,
  `thienopyridine`, `coumarin`)
- **`SPLIT_TEST`**: 3 held-out core families / 45 Murcko scaffolds / 105 transitions (`benzothiophene`,
  `quinoxaline`, `dibenzothiophene`), `42` closed-loop 3-step synthesis chains, and `18` held-out
  Buy-or-Make intent cases (including `6` tight-budget stress and unpriced-stock trap intents)

Zero core-scaffold, Bemis-Murcko-scaffold, and product-InChIKey overlap across splits is
programmatically asserted by `verify_zero_loao_scaffold_overlap`.

| Metric (Held-Out `LOAO` Test Scaffolds) | `dumb_persistence_majority` | `classical_descriptor_ridge_bc` | `retro_jepa_sigreg_cem` |
|---|---:|---:|---:|
| **Synthetic Complexity / Step-Cost Probe $R^2$** ($\uparrow$) | `0.0000` | `0.5558` | **`0.6602`** |
| **Synthetic Complexity / Step-Cost Probe MAE** ($\downarrow$) | `0.4361` | `0.2903` | **`0.2586`** |
| **Effective Rank (`erank`, $d=64$)** ($\uparrow$) | `1.00` | `20.50` | **`20.55`** |
| **1-Step Reaction Rollout Cosine** ($\uparrow$) | `0.6466` | `0.8695` | **`0.8723`** |
| **Top-5 Product Retrieval Recall** ($\uparrow$) | `0.3238` | `1.0000` | **`0.9810`** |
| **3-Step Closed-Loop Route Rollout Cosine** ($\uparrow$) | `0.5559` | `0.8055` | **`0.8365`** |
| **Counterfactual `Sliced-W2` Active Shift** | `0.000000` | `0.036803` | **`0.024576`** |
| **Counterfactual `Sliced-W2` Inert Spectator Null** | `0.000000` | `0.001372` | **`0.000762`** |
| **Counterfactual `Sliced-W2` Random-Permutation Null** | `0.000000` | `0.001351` | **`0.000775`** |
| **Counterfactual Dual-Null SNR** ($\uparrow$, req. `> 1.5`) | `1.0000` | `26.8320` | **`31.6939`** |
| **Inverse-Dynamics Template Accuracy** ($\uparrow$) | `0.2000` | `0.6667` | **`1.0000`** |
| **Buy-or-Make Intent Decision Accuracy** ($\uparrow$) | `0.5000` | `0.5556` | **`1.0000`** |
| **Planned Route Latent Goal Cosine** ($\uparrow$) | `0.6466` | `0.8695` | **`0.8935`** |
| **Stoichiometry / Chemoselectivity Violation Rate** ($\downarrow$) | `0.8000` | `0.0000` | **`0.0000` (`0.0%`)** |
| **Budget Violation Rate (All Intents)** ($\downarrow$) | `0.3333` | `0.1667` | **`0.0000` (`0.0%`)** |
| **Budget Violation Rate (Tight-Budget Stress Intents)** ($\downarrow$) | `1.0000` | `0.5000` | **`0.0000` (`0.0%`)** |
| **Unpriced-Leaf Price Inventions (`priced_track`)** ($\downarrow$) | `3` | `3` | **`0`** |

---

## 4. Reproducing Locally

```bash
ruff check buyormake scripts examples tests autolab_wire.py community_extensions
pytest tests/test_world_model_jepa.py tests/test_readme_drift.py -v
```
