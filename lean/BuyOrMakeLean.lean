/-!
# BuyOrMakeLean: Formal L5 Stoichiometric, Strict-Null Budget & Green Pareto Guardrails

Self-contained Lean 4 (`v4.36.0`) formalization for `buy-or-make` (`L5`), synchronized
with the central 15-repository Auto-Lab Trust Regime (`AutoLabLean`):

1. **Acyclic Disconnection & Element-Exact Heavy-Atom Conservation (`AtomVec`, `routeStoichiometryOK`)**:
   - Synthesis routes (`isDirectBuy = false`) must avoid atom-duplicating endocyclic bond splits
     (`bondIsAcyclic = true`) and conserve exact heavy-atom counts across all 13 channels
     `(C, N, O, S, F, Cl, Br, I, B, P, Si, metal, otherHeavy)`:
     `sumAtoms reactantAtoms = targetAtoms + leavingDelta`, catching cross-halogen swaps
     (`Ar-F` vs `Ar-Cl`) and Suzuki boron / organometallic synthon imbalances.
2. **Strict-Null Homogeneous `USD/g` Budget Gate (`budgetPolicyOK`, `unpriced_never_passes_budget`)**:
   - Missing catalog prices (`priceCents = none`), incomplete leaf pricing
     (`costComplete = false`), or non-`USD/g` units (`isUsdPerGram = false`) can NEVER
     pass an active numeric budget gate (`budgetCents = some B`).
3. **Transitive License Gate & 3D Green Pareto Dominance (`licensePolicyOK`, `GreenTriplet`)**:
   - Propagates license constraints across target stock, reaction DBs, and leaf synthons,
     and defines decidable 3D dominance over `(costCentsPerGram, leadTimeDays, pmiPermille)`.
-/
namespace BuyOrMakeLean

/-- License posture harmonized across `buy-or-make` and the Auto-Lab Trust Regime. -/
inductive LicenseClass where
  | permissive
  | shareAlike
  | nonCommercial
  | evalOnly
  | customTerms
  deriving DecidableEq, Repr

def LicenseClass.commercialTrainOK : LicenseClass → Bool
  | .permissive => true
  | _           => false

/-- Structured boundary violation reporting the repository, rule identifier, and detail. -/
structure RegimeViolation where
  repo   : String
  rule   : String
  detail : String
  deriving DecidableEq, Repr

def RegimeViolation.format (v : RegimeViolation) : String :=
  s!"[{v.repo} :: {v.rule}] {v.detail}"

/-- Return the first violation in a list of `(holds, violation)` checks. -/
def firstViolation : List (Bool × RegimeViolation) → Option RegimeViolation
  | [] => none
  | (true, _) :: rest => firstViolation rest
  | (false, v) :: _ => some v

@[simp] theorem firstViolation_nil : firstViolation [] = none := rfl

@[simp] theorem firstViolation_cons (b : Bool) (v : RegimeViolation)
    (rest : List (Bool × RegimeViolation)) :
    firstViolation ((b, v) :: rest) = none ↔ b = true ∧ firstViolation rest = none := by
  cases b <;> simp [firstViolation]

theorem firstViolation_none_iff (checks : List (Bool × RegimeViolation)) :
    firstViolation checks = none ↔ ∀ p ∈ checks, p.1 = true := by
  induction checks with
  | nil => simp [firstViolation]
  | cons hd tl ih =>
    rcases hd with ⟨b, v⟩
    cases b with
    | false => simp [firstViolation]
    | true => simp [firstViolation, ih]

/-! ## 1. Stoichiometric Atom Conservation, Strict Pricing & License Gate -/

/-- Exact 14-channel atom count vector (`C, H, N, O, F, S, P, Cl, Br, I, B, Si`, `metal`,
    and `otherHeavy`), distinguishing individual halogens and main-group coupling synthons. -/
structure AtomVec where
  c          : Nat := 0
  h          : Nat := 0
  n          : Nat := 0
  o          : Nat := 0
  s          : Nat := 0
  f          : Nat := 0
  cl         : Nat := 0
  br         : Nat := 0
  i          : Nat := 0
  b          : Nat := 0
  p          : Nat := 0
  si         : Nat := 0
  metal      : Nat := 0
  otherHeavy : Nat := 0
  deriving DecidableEq, Repr

def AtomVec.zero : AtomVec := {}

def AtomVec.add (a b : AtomVec) : AtomVec :=
  { c          := a.c + b.c
    h          := a.h + b.h
    n          := a.n + b.n
    o          := a.o + b.o
    s          := a.s + b.s
    f          := a.f + b.f
    cl         := a.cl + b.cl
    br         := a.br + b.br
    i          := a.i + b.i
    b          := a.b + b.b
    p          := a.p + b.p
    si         := a.si + b.si
    metal      := a.metal + b.metal
    otherHeavy := a.otherHeavy + b.otherHeavy }

def sumAtoms : List AtomVec → AtomVec
  | [] => AtomVec.zero
  | x :: xs => AtomVec.add x (sumAtoms xs)

/-- Procurement or retrosynthetic proposal checked by `buy-or-make` at Layer L5. -/
structure MakeOrBuyProposal where
  isDirectBuy      : Bool
  steps            : Nat
  maxSteps         : Nat
  bondIsAcyclic    : Bool
  targetAtoms      : AtomVec
  leavingDelta     : AtomVec
  reactantAtoms    : List AtomVec
  allLeavesInStock : Bool
  costComplete     : Bool
  isUsdPerGram     : Bool
  priceCents       : Option Nat
  budgetCents      : Option Nat
  sourceLicenses   : List LicenseClass
  commercialMode   : Bool
  deriving DecidableEq, Repr

def routeStoichiometryOK (p : MakeOrBuyProposal) : Bool :=
  if p.isDirectBuy then
    p.steps == 0
  else
    decide (1 ≤ p.steps ∧ p.steps ≤ p.maxSteps) &&
    p.bondIsAcyclic &&
    p.allLeavesInStock &&
    decide (sumAtoms p.reactantAtoms = AtomVec.add p.targetAtoms p.leavingDelta)

def budgetPolicyOK (p : MakeOrBuyProposal) : Bool :=
  match p.budgetCents with
  | none => true
  | some B =>
    match p.priceCents with
    | none => false
    | some c => p.costComplete && p.isUsdPerGram && decide (c ≤ B)

def licensePolicyOK (p : MakeOrBuyProposal) : Bool :=
  if p.commercialMode then
    p.sourceLicenses.all LicenseClass.commercialTrainOK
  else
    p.sourceLicenses.all (fun l => l != .evalOnly)

/-- Declarative specification of a valid L5 procurement proposal. -/
structure MakeOrBuyOK (p : MakeOrBuyProposal) : Prop where
  stoichOK  : routeStoichiometryOK p = true
  budgetOK  : budgetPolicyOK p = true
  licenseOK : licensePolicyOK p = true

/-- Decidable guardrail checker for `buy-or-make`. -/
def checkBuyOrMake (p : MakeOrBuyProposal) : Option RegimeViolation :=
  firstViolation
    [ (routeStoichiometryOK p,
        { repo := "buy-or-make", rule := "acyclic_atom_balanced_route",
          detail := "route violates acyclic (!@) bond constraint, max_steps, stock leaves, or heavy-atom conservation" }),
      (budgetPolicyOK p,
        { repo := "buy-or-make", rule := "strict_homogeneous_budget",
          detail := "missing/incomplete price or non-USD/g unit cannot pass numeric budget gate" }),
      (licensePolicyOK p,
        { repo := "buy-or-make", rule := "transitive_license_gate",
          detail := "target, reaction-DB, or leaf source license incompatible with requested mode" }) ]

/-- Soundness and completeness of `checkBuyOrMake` wrt `MakeOrBuyOK`. -/
theorem checkBuyOrMake_ok_iff (p : MakeOrBuyProposal) :
    checkBuyOrMake p = none ↔ MakeOrBuyOK p := by
  unfold checkBuyOrMake
  simp only [firstViolation_cons, firstViolation_nil, and_true]
  constructor
  · rintro ⟨h1, h2, h3⟩; exact ⟨h1, h2, h3⟩
  · rintro ⟨h1, h2, h3⟩; exact ⟨h1, h2, h3⟩

/-- Hard boundary theorem 1: Endocyclic ring cleavage (`bondIsAcyclic = false`) is rejected. -/
theorem ring_cleavage_rejected (p : MakeOrBuyProposal)
    (hmake : p.isDirectBuy = false) (hring : p.bondIsAcyclic = false) :
    checkBuyOrMake p ≠ none := by
  intro hok
  have hs := ((checkBuyOrMake_ok_iff p).mp hok).stoichOK
  simp [routeStoichiometryOK, hmake, hring] at hs

/-- Hard boundary theorem 2: Unpriced or incomplete-cost candidates NEVER pass an active budget. -/
theorem unpriced_never_passes_budget (p : MakeOrBuyProposal) (B : Nat)
    (hbud : p.budgetCents = some B) (hunpriced : p.priceCents = none ∨ p.costComplete = false) :
    checkBuyOrMake p ≠ none := by
  intro hok
  have hb := ((checkBuyOrMake_ok_iff p).mp hok).budgetOK
  rcases hunpriced with hp | hc
  · simp [budgetPolicyOK, hbud, hp] at hb
  · cases hpc : p.priceCents <;> simp [budgetPolicyOK, hbud, hpc, hc] at hb

/-- Hard boundary theorem 3: Heavy-atom imbalance across reactants and target+leaving group is rejected. -/
theorem atom_imbalance_rejected (p : MakeOrBuyProposal)
    (hmake : p.isDirectBuy = false)
    (himbal : sumAtoms p.reactantAtoms ≠ AtomVec.add p.targetAtoms p.leavingDelta) :
    checkBuyOrMake p ≠ none := by
  intro hok
  have hs := ((checkBuyOrMake_ok_iff p).mp hok).stoichOK
  simp [routeStoichiometryOK, hmake, himbal] at hs

/-- Hard boundary theorem 4: Non-`USD/g` offers cannot pass a numeric per-gram budget gate. -/
theorem non_usd_per_gram_rejected_under_budget (p : MakeOrBuyProposal) (B : Nat)
    (hbud : p.budgetCents = some B) (hunit : p.isUsdPerGram = false) :
    checkBuyOrMake p ≠ none := by
  intro hok
  have hb := ((checkBuyOrMake_ok_iff p).mp hok).budgetOK
  cases hpc : p.priceCents <;> simp [budgetPolicyOK, hbud, hpc, hunit] at hb

/-- Hard boundary theorem 5: Cross-halogen swaps (`F`, `Cl`, `Br`, `I`) are rejected even if
    total lumped halogen count would appear conserved. -/
theorem cross_halogen_swap_rejected (p : MakeOrBuyProposal)
    (hmake : p.isDirectBuy = false)
    (hhal : (sumAtoms p.reactantAtoms).f ≠ p.targetAtoms.f + p.leavingDelta.f ∨
            (sumAtoms p.reactantAtoms).cl ≠ p.targetAtoms.cl + p.leavingDelta.cl ∨
            (sumAtoms p.reactantAtoms).br ≠ p.targetAtoms.br + p.leavingDelta.br ∨
            (sumAtoms p.reactantAtoms).i ≠ p.targetAtoms.i + p.leavingDelta.i) :
    checkBuyOrMake p ≠ none := by
  apply atom_imbalance_rejected p hmake
  intro heq
  rcases hhal with hf | hcl | hbr | hi
  · apply hf; have := congrArg AtomVec.f heq; simpa [AtomVec.add] using this
  · apply hcl; have := congrArg AtomVec.cl heq; simpa [AtomVec.add] using this
  · apply hbr; have := congrArg AtomVec.br heq; simpa [AtomVec.add] using this
  · apply hi; have := congrArg AtomVec.i heq; simpa [AtomVec.add] using this

/-- Hard boundary theorem 6: Missing or unbalanced Boron (`B`) in Suzuki-Miyaura couplings is rejected. -/
theorem suzuki_boron_imbalance_rejected (p : MakeOrBuyProposal)
    (hmake : p.isDirectBuy = false)
    (hb : (sumAtoms p.reactantAtoms).b ≠ p.targetAtoms.b + p.leavingDelta.b) :
    checkBuyOrMake p ≠ none := by
  apply atom_imbalance_rejected p hmake
  intro heq
  apply hb
  have := congrArg AtomVec.b heq
  simpa [AtomVec.add] using this

/-- Hard boundary theorem 7: Unbalanced `P`, `Si`, `metal`, or `otherHeavy` synthons are rejected. -/
theorem main_group_or_metal_imbalance_rejected (p : MakeOrBuyProposal)
    (hmake : p.isDirectBuy = false)
    (hm : (sumAtoms p.reactantAtoms).p ≠ p.targetAtoms.p + p.leavingDelta.p ∨
          (sumAtoms p.reactantAtoms).si ≠ p.targetAtoms.si + p.leavingDelta.si ∨
          (sumAtoms p.reactantAtoms).metal ≠ p.targetAtoms.metal + p.leavingDelta.metal ∨
          (sumAtoms p.reactantAtoms).otherHeavy ≠ p.targetAtoms.otherHeavy + p.leavingDelta.otherHeavy) :
    checkBuyOrMake p ≠ none := by
  apply atom_imbalance_rejected p hmake
  intro heq
  rcases hm with hp | hsi | hmet | hoth
  · apply hp; have := congrArg AtomVec.p heq; simpa [AtomVec.add] using this
  · apply hsi; have := congrArg AtomVec.si heq; simpa [AtomVec.add] using this
  · apply hmet; have := congrArg AtomVec.metal heq; simpa [AtomVec.add] using this
  · apply hoth; have := congrArg AtomVec.otherHeavy heq; simpa [AtomVec.add] using this

/-! ## 2. 3D Cost-LeadTime-Greenness (`PMI`) Pareto Dominance -/

/-- Exact fixed-point 3D procurement objective `(costCentsPerGram, leadTimeDays, pmiPermille)`. -/
structure GreenTriplet where
  costCentsPerGram : Nat
  leadTimeDays     : Nat
  pmiPermille      : Nat
  deriving DecidableEq, Repr

/-- `a` Pareto-dominates `b` iff `a` is no worse in all 3 axes and strictly better in at least one. -/
def paretoDominates (a b : GreenTriplet) : Bool :=
  decide (a.costCentsPerGram ≤ b.costCentsPerGram ∧
          a.leadTimeDays ≤ b.leadTimeDays ∧
          a.pmiPermille ≤ b.pmiPermille ∧
          (a.costCentsPerGram < b.costCentsPerGram ∨
           a.leadTimeDays < b.leadTimeDays ∨
           a.pmiPermille < b.pmiPermille))

/-- Strict irreflexivity: no procurement option Pareto-dominates itself. -/
theorem paretoDominates_irrefl (a : GreenTriplet) :
    paretoDominates a a = false := by
  unfold paretoDominates
  apply decide_eq_false
  omega

/-! ## 3. Discrete Pack-Size MOQ Outlay, Shared-Synthon Pooling & Step-Depth Yield Bounds -/

/-- Minimum integer pack count of size `packUg` (> 0, in micrograms) covering `reqUg` (> 0). -/
def discretePackCount (reqUg packUg : Nat) : Nat :=
  if packUg == 0 || reqUg == 0 then 0
  else (reqUg + packUg - 1) / packUg

/-- Discrete pack cash outlay in cents for single-SKU offer `(packUg, priceCents)`. -/
def discretePackOutlayCents (reqUg packUg priceCents : Nat) : Nat :=
  discretePackCount reqUg packUg * priceCents

/-- Minimum cash outlay in cents across a non-empty list of `(packUg, priceCents)` vendor SKUs. -/
def minSkuOutlayCents (reqUg : Nat) : List (Nat × Nat) → Option Nat
  | [] => none
  | (packUg, priceCents) :: rest =>
    if packUg == 0 then minSkuOutlayCents reqUg rest
    else
      let cur := discretePackOutlayCents reqUg packUg priceCents
      match minSkuOutlayCents reqUg rest with
      | none => some cur
      | some best => some (min cur best)

/-- Helper lemma: unfold `discretePackCount` on positive mass and positive pack size. -/
theorem discretePackCount_pos (reqUg packUg : Nat) (hreq : 0 < reqUg) (hpack : 0 < packUg) :
    discretePackCount reqUg packUg = (reqUg + packUg - 1) / packUg := by
  have hp0 : (packUg == 0) = false := beq_false_of_ne (Nat.ne_of_gt hpack)
  have hr0 : (reqUg == 0) = false := beq_false_of_ne (Nat.ne_of_gt hreq)
  simp [discretePackCount, hp0, hr0]

/-- Helper lemma: ceiling division `(r + p - 1) / p` is bounded above by `k` whenever `r ≤ k * p`. -/
theorem ceil_div_le_of_le_mul (r p k : Nat) (hp : 0 < p) (hle : r ≤ k * p) :
    (r + p - 1) / p ≤ k := by
  apply Nat.le_of_not_lt
  intro hgt
  have hdiv := Nat.div_add_mod (r + p - 1) p
  have hmod := Nat.mod_lt (r + p - 1) hp
  have hk1 : k + 1 ≤ (r + p - 1) / p := hgt
  have hmul : (k + 1) * p ≤ ((r + p - 1) / p) * p := Nat.mul_le_mul_right p hk1
  have hcomm : p * ((r + p - 1) / p) = ((r + p - 1) / p) * p := Nat.mul_comm _ _
  have hexpand : (k + 1) * p = k * p + p := Nat.succ_mul k p
  omega

/-- Hard boundary theorem 8: Discrete pack count always covers the required reagent mass. -/
theorem discrete_pack_covers_required_mass (reqUg packUg : Nat)
    (hreq : 0 < reqUg) (hpack : 0 < packUg) :
    reqUg ≤ discretePackCount reqUg packUg * packUg := by
  rw [discretePackCount_pos reqUg packUg hreq hpack]
  have hdiv := Nat.div_add_mod (reqUg + packUg - 1) packUg
  have hmod := Nat.mod_lt (reqUg + packUg - 1) hpack
  have hcomm : packUg * ((reqUg + packUg - 1) / packUg) =
               ((reqUg + packUg - 1) / packUg) * packUg := Nat.mul_comm _ _
  omega

/-- Hard boundary theorem 9: Pooling a shared building block across two branches of a convergent
    `Retro*` route is subadditive (never requires more packs than independent per-branch orders). -/
theorem shared_synthon_pack_count_subadditive (reqA reqB packUg : Nat)
    (ha : 0 < reqA) (hb : 0 < reqB) (hp : 0 < packUg) :
    discretePackCount (reqA + reqB) packUg ≤
      discretePackCount reqA packUg + discretePackCount reqB packUg := by
  have covA := discrete_pack_covers_required_mass reqA packUg ha hp
  have covB := discrete_pack_covers_required_mass reqB packUg hb hp
  have hsum : reqA + reqB ≤ (discretePackCount reqA packUg + discretePackCount reqB packUg) * packUg := by
    rw [Nat.add_mul]
    omega
  have hab : 0 < reqA + reqB := by omega
  rw [discretePackCount_pos (reqA + reqB) packUg hab hp]
  exact ceil_div_le_of_le_mul (reqA + reqB) packUg
    (discretePackCount reqA packUg + discretePackCount reqB packUg) hp hsum

/-- Hard boundary theorem 10: Shared-synthon MOQ cash outlay across multi-branch `Retro*` trees
    is bounded above by the sum of independent branch outlays. -/
theorem shared_synthon_outlay_subadditive (reqA reqB packUg priceCents : Nat)
    (ha : 0 < reqA) (hb : 0 < reqB) (hp : 0 < packUg) :
    discretePackOutlayCents (reqA + reqB) packUg priceCents ≤
      discretePackOutlayCents reqA packUg priceCents +
      discretePackOutlayCents reqB packUg priceCents := by
  unfold discretePackOutlayCents
  rw [← Nat.add_mul]
  exact Nat.mul_le_mul_right priceCents
    (shared_synthon_pack_count_subadditive reqA reqB packUg ha hb hp)

/-- Fixed-point step-depth yield mass compounding (`yieldPermille ∈ (0, 1000]`). -/
def compoundYieldMassUg (baseMassUg yieldPermille : Nat) : Nat → Nat
  | 0 => baseMassUg
  | d + 1 =>
    let prev := compoundYieldMassUg baseMassUg yieldPermille d
    if yieldPermille == 0 then 0
    else (prev * 1000 + yieldPermille - 1) / yieldPermille

theorem single_step_yield_ge_self (m y : Nat) (hy0 : 0 < y) (hy1 : y ≤ 1000) :
    m ≤ (m * 1000 + y - 1) / y := by
  apply Nat.le_of_not_lt
  intro hlt
  have hdiv := Nat.div_add_mod (m * 1000 + y - 1) y
  have hmod := Nat.mod_lt (m * 1000 + y - 1) hy0
  have hle : (m * 1000 + y - 1) / y + 1 ≤ m := by omega
  have hmul : ((m * 1000 + y - 1) / y + 1) * y ≤ m * y := Nat.mul_le_mul_right y hle
  have hmy : m * y ≤ m * 1000 := Nat.mul_le_mul_left m hy1
  have hcomm : y * ((m * 1000 + y - 1) / y) = ((m * 1000 + y - 1) / y) * y := Nat.mul_comm _ _
  have hexp : ((m * 1000 + y - 1) / y + 1) * y = ((m * 1000 + y - 1) / y) * y + y :=
    Nat.succ_mul _ y
  omega

/-- Hard boundary theorem 11: Yield-compounded mass at any depth `d` is ≥ the 100%-yield lower bound. -/
theorem yield_compounded_ge_lower_bound (baseMassUg yieldPermille d : Nat)
    (hy0 : 0 < yieldPermille) (hy1 : yieldPermille ≤ 1000) :
    baseMassUg ≤ compoundYieldMassUg baseMassUg yieldPermille d := by
  induction d with
  | zero => simp [compoundYieldMassUg]
  | succ k ih =>
    have hyb : (yieldPermille == 0) = false := beq_false_of_ne (Nat.ne_of_gt hy0)
    simp only [compoundYieldMassUg, hyb, Bool.false_eq_true, ↓reduceIte]
    exact Nat.le_trans ih (single_step_yield_ge_self _ yieldPermille hy0 hy1)

/-- Hard boundary theorem 12: Deeper linear synthesis steps require ≥ reagent mass than shallower
    convergent branches for any step yield `yieldPermille ∈ (0, 1000]`. -/
theorem yield_compounded_monotone_depth (baseMassUg yieldPermille d1 d2 : Nat)
    (hy0 : 0 < yieldPermille) (hy1 : yieldPermille ≤ 1000) (hd : d1 ≤ d2) :
    compoundYieldMassUg baseMassUg yieldPermille d1 ≤
      compoundYieldMassUg baseMassUg yieldPermille d2 := by
  induction hd with
  | refl => exact Nat.le_refl _
  | @step m _ ih =>
    have hyb : (yieldPermille == 0) = false := beq_false_of_ne (Nat.ne_of_gt hy0)
    simp only [compoundYieldMassUg, hyb, Bool.false_eq_true, ↓reduceIte]
    exact Nat.le_trans ih (single_step_yield_ge_self _ yieldPermille hy0 hy1)

/-- Discrete MOQ cash-outlay budget gate mirroring `filter_decisions_from_ranked`. -/
def moqOutlayPolicyOK (outlayCents maxOutlayCents : Option Nat) (requireComplete : Bool) : Bool :=
  match maxOutlayCents with
  | none => true
  | some M =>
    match outlayCents with
    | none => !requireComplete
    | some c => decide (c ≤ M)

/-- Hard boundary theorem 13: Over-budget or missing MOQ cash outlay fails strict outlay gating. -/
theorem moq_outlay_gate_sound (outlayCents : Option Nat) (M : Nat)
    (hfail : (outlayCents = none) ∨ (∃ c, outlayCents = some c ∧ M < c)) :
    moqOutlayPolicyOK outlayCents (some M) true = false := by
  rcases hfail with hnone | ⟨c, hsome, hgt⟩
  · simp [moqOutlayPolicyOK, hnone]
  · simp [moqOutlayPolicyOK, hsome]
    omega

/-! ## 4. Compile-Time `#guard` Witnesses -/

def demoValidRoute : MakeOrBuyProposal :=
  { isDirectBuy := false
    steps := 1
    maxSteps := 2
    bondIsAcyclic := true
    targetAtoms := { c := 12, n := 3, o := 1, s := 0 }
    leavingDelta := { br := 1 }
    reactantAtoms := [ { c := 4, n := 2, br := 1 },
                       { c := 8, n := 1, o := 1 } ]
    allLeavesInStock := true
    costComplete := true
    isUsdPerGram := true
    priceCents := some 1450
    budgetCents := some 2500
    sourceLicenses := [.permissive]
    commercialMode := true }

#guard (checkBuyOrMake demoValidRoute).isNone == true

-- Valid 4-fluorobiphenyl Suzuki coupling: C12H9F + {Br:1, B:1, O:2} = FC6H4Br + C6H5B(OH)2
def demoValidSuzuki : MakeOrBuyProposal :=
  { demoValidRoute with
    targetAtoms   := { c := 12, f := 1 }
    leavingDelta  := { o := 2, br := 1, b := 1 }
    reactantAtoms := [ { c := 6, f := 1, br := 1 },
                       { c := 6, o := 2, b := 1 } ] }

#guard (checkBuyOrMake demoValidSuzuki).isNone == true

-- Bogus trans-halogenation + missing Boron witness (C12H9F from C6H5Cl + C6H5IO2) -> DENIED
def bogusTranshalogenSuzuki : MakeOrBuyProposal :=
  { demoValidSuzuki with
    reactantAtoms := [ { c := 6, cl := 1 },
                       { c := 6, o := 2, i := 1 } ] }

#guard (checkBuyOrMake bogusTranshalogenSuzuki).isSome == true

-- Missing Boron on Suzuki boronic acid reactant -> DENIED
#guard (checkBuyOrMake
         { demoValidSuzuki with
           reactantAtoms := [ { c := 6, f := 1, br := 1 },
                              { c := 6, o := 2, b := 0 } ] }).isSome == true

-- Endocyclic ring cleavage (`bondIsAcyclic = false`) -> DENIED
#guard (checkBuyOrMake { demoValidRoute with bondIsAcyclic := false }).isSome == true

-- Strict null price (`priceCents = none`) under active budget -> DENIED
#guard (checkBuyOrMake { demoValidRoute with priceCents := none }).isSome == true

-- Incomplete leaf cost (`costComplete = false`) under active budget -> DENIED
#guard (checkBuyOrMake { demoValidRoute with costComplete := false }).isSome == true

-- Heavy-atom imbalance (`c := 11` instead of `12`) -> DENIED
#guard (checkBuyOrMake
         { demoValidRoute with targetAtoms := { c := 11, n := 3, o := 1 } }).isSome == true

-- Green catalytic route dominates slow high-waste route
#guard paretoDominates
         { costCentsPerGram := 1800, leadTimeDays := 3, pmiPermille := 14000 }
         { costCentsPerGram := 1800, leadTimeDays := 9, pmiPermille := 65000 }
       == true

-- Shared-synthon MOQ pooling: 600 mg + 300 mg = 900 mg needs 1x 1 g pack ($45.00 = 4500c),
-- whereas separate per-branch orders buy 2x 1 g packs ($90.00 = 9000c)
#guard discretePackOutlayCents (600000 + 300000) 1000000 4500 == 4500
#guard discretePackOutlayCents 600000 1000000 4500 +
       discretePackOutlayCents 300000 1000000 4500 == 9000

-- Bench-scale 620 mg benzoic acid: $45 / 1 g vial (4500c) beats $500 / 1 kg drum (50000c) on outlay
#guard minSkuOutlayCents 620000 [(1000000000, 50000), (1000000, 4500)] == some 4500

-- Step-depth yield compounding (70% yield = 700 permille): depth 3 linear > depth 2 convergent > depth 0
#guard compoundYieldMassUg 800000 700 3 > compoundYieldMassUg 800000 700 2
#guard compoundYieldMassUg 800000 700 2 > 800000

-- Strict MOQ outlay gate blocks null and over-budget outlays
#guard moqOutlayPolicyOK none (some 1000) true == false
#guard moqOutlayPolicyOK (some 4600) (some 1000) true == false
#guard moqOutlayPolicyOK (some 4600) (some 5000) true == true

/-! ## 5. Retrosynthesis as Backward Theorem Proving over Stoichiometric & Chemoselective Algebras -/

/-- Commutativity of exact stoichiometric `AtomVec` addition. -/
theorem atomVec_add_comm (a b : AtomVec) : AtomVec.add a b = AtomVec.add b a := by
  cases a; cases b
  simp [AtomVec.add, Nat.add_comm]

/-- Associativity of exact stoichiometric `AtomVec` addition. -/
theorem atomVec_add_assoc (a b c : AtomVec) :
    AtomVec.add (AtomVec.add a b) c = AtomVec.add a (AtomVec.add b c) := by
  cases a; cases b; cases c
  simp [AtomVec.add, Nat.add_assoc]

/-- Right identity of `AtomVec.zero`. -/
@[simp] theorem atomVec_add_zero (a : AtomVec) : AtomVec.add a AtomVec.zero = a := by
  cases a
  simp [AtomVec.add, AtomVec.zero]

/-- Left identity of `AtomVec.zero`. -/
@[simp] theorem atomVec_zero_add (a : AtomVec) : AtomVec.add AtomVec.zero a = a := by
  cases a
  simp [AtomVec.add, AtomVec.zero]

/-- Total heavy-atom count across `C, N, O, F, S, P, Cl, Br, I, B, Si, metal, otherHeavy`. -/
def AtomVec.heavyCount (v : AtomVec) : Nat :=
  v.c + v.n + v.o + v.s + v.f + v.cl + v.br + v.i + v.b + v.p + v.si + v.metal + v.otherHeavy

/-- Formal molecular state pairing exact elemental stoichiometry (`atoms`), unprotected reactive
    functional-group bitmask (`fgMask`), and topological ring count (`rings`). -/
structure MolState where
  atoms  : AtomVec
  fgMask : Nat := 0
  rings  : Nat := 0
  deriving DecidableEq, Repr

/-- Test whether functional group bit `g` is unprotected/active in `fgMask`. -/
def hasFgBit (fgMask g : Nat) : Bool :=
  ((fgMask >>> g) &&& 1) == 1

/-- Mask (protect) functional group bit `g` by clearing bit `g` (e.g. `Boc` / `TBS` / acetal). -/
def protectFgBit (fgMask g : Nat) : Nat :=
  fgMask ^^^ (fgMask &&& (1 <<< g))

/-- Elementary bimolecular reaction step specification checked by the retrosynthetic prover. -/
structure FormalReactionStep where
  reactant1     : MolState
  reactant2     : MolState
  product       : MolState
  leavingGroup  : AtomVec
  targetFg      : Nat
  targetRank    : Nat
  competingFg   : Option (Nat × Nat)  -- optional `(g2, rank_g2)` detected on reactants
  deriving DecidableEq, Repr

/-- Decidable chemoselectivity gate: rejects firing at `targetFg` (`rank = targetRank`) whenever
    an unprotected competing group `g2` with strictly higher reactivity rank (`targetRank < rank2`)
    is present on either reactant. -/
def chemoselectivityOK (s : FormalReactionStep) : Bool :=
  let combinedMask := s.reactant1.fgMask ||| s.reactant2.fgMask
  hasFgBit combinedMask s.targetFg &&
  match s.competingFg with
  | none => true
  | some (g2, rank2) =>
    !(hasFgBit combinedMask g2 && decide (s.targetRank < rank2))

/-- Decidable single-step stoichiometric & chemoselective reaction verifier. -/
def checkFormalReactionStep (s : FormalReactionStep) : Option RegimeViolation :=
  firstViolation
    [ (decide (AtomVec.add s.reactant1.atoms s.reactant2.atoms =
               AtomVec.add s.product.atoms s.leavingGroup),
        { repo := "buy-or-make", rule := "reaction_step_atom_conservation",
          detail := "elementary reaction step violates exact C/H/N/O/F/S/P/Cl/Br/B/Si atom balance" }),
      (chemoselectivityOK s,
        { repo := "buy-or-make", rule := "chemoselective_reactivity_order",
          detail := "unprotected higher-rank competing functional group triggers side reaction" }) ]

/-- Hard retrosynthesis theorem 1 (`reaction_step_atom_conservation`):
    Every accepted reaction step conserves exact stoichiometry across all atom channels:
    `a(reactant_1) + a(reactant_2) = a(product) + a(leaving_group)`. -/
theorem reaction_step_atom_conservation (s : FormalReactionStep)
    (hok : checkFormalReactionStep s = none) :
    AtomVec.add s.reactant1.atoms s.reactant2.atoms =
      AtomVec.add s.product.atoms s.leavingGroup := by
  unfold checkFormalReactionStep at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
  exact hok.1

/-- Hard retrosynthesis theorem 2 (`chemoselectivity_conflict_denied`):
    A transform firing at functional group `g_1` (`s.targetFg`) is provably rejected if an
    unprotected competing group `g_2` with strictly higher reactivity rank (`s.targetRank < rank2`)
    is present on the reactants (`hasFgBit (r1.fgMask ||| r2.fgMask) g2 = true`). -/
theorem chemoselectivity_conflict_denied (s : FormalReactionStep) (g2 rank2 : Nat)
    (hcomp : s.competingFg = some (g2, rank2))
    (hpresent : hasFgBit (s.reactant1.fgMask ||| s.reactant2.fgMask) g2 = true)
    (hrank : s.targetRank < rank2) :
    checkFormalReactionStep s ≠ none := by
  intro hok
  unfold checkFormalReactionStep at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true] at hok
  rcases hok with ⟨_, hchemo⟩
  unfold chemoselectivityOK at hchemo
  simp [hcomp, hpresent, hrank] at hchemo

/-- Inductive multi-step retrosynthetic AND-tree proof certificate rooted at a target molecule
    and terminating exclusively at purchasable stock building blocks (`stockLeaf`). -/
inductive RetroProofTree where
  | stockLeaf (m : MolState) : RetroProofTree
  | stepNode  (product : MolState) (leaving : AtomVec)
              (left right : RetroProofTree) : RetroProofTree
  deriving Repr

/-- Root target molecule synthesized by a `RetroProofTree`. -/
def RetroProofTree.rootMol : RetroProofTree → MolState
  | .stockLeaf m => m
  | .stepNode product _ _ _ => product

/-- Sum of `AtomVec` across all stock building-block leaves of a `RetroProofTree`. -/
def RetroProofTree.stockAtomsSum : RetroProofTree → AtomVec
  | .stockLeaf m => m.atoms
  | .stepNode _ _ left right => AtomVec.add left.stockAtomsSum right.stockAtomsSum

/-- Cumulative sum of `AtomVec` across all leaving groups expelled along internal steps. -/
def RetroProofTree.leavingAtomsSum : RetroProofTree → AtomVec
  | .stockLeaf _ => AtomVec.zero
  | .stepNode _ leaving left right =>
    AtomVec.add leaving (AtomVec.add left.leavingAtomsSum right.leavingAtomsSum)

/-- Total number of reaction steps in a `RetroProofTree`. -/
def RetroProofTree.stepCount : RetroProofTree → Nat
  | .stockLeaf _ => 0
  | .stepNode _ _ left right => 1 + left.stepCount + right.stepCount

/-- Recursive step-by-step stoichiometric conservation check across the entire synthesis tree. -/
def RetroProofTree.validStoichiometry : RetroProofTree → Bool
  | .stockLeaf _ => true
  | .stepNode product leaving left right =>
    decide (AtomVec.add left.rootMol.atoms right.rootMol.atoms =
            AtomVec.add product.atoms leaving) &&
    left.validStoichiometry &&
    right.validStoichiometry

/-- Hard retrosynthesis theorem 3 (`synthesis_dag_stock_atom_conservation`):
    Inductive global conservation law over multi-step retrosynthetic proof trees: if every internal
    disconnection conserves atoms, then the total atom vector summed over all stock building-block
    leaves equals the target molecule's atom vector plus all expelled leaving groups! -/
theorem synthesis_dag_stock_atom_conservation (t : RetroProofTree)
    (hvalid : t.validStoichiometry = true) :
    t.stockAtomsSum = AtomVec.add t.rootMol.atoms t.leavingAtomsSum := by
  induction t with
  | stockLeaf m =>
    simp [RetroProofTree.stockAtomsSum, RetroProofTree.rootMol, RetroProofTree.leavingAtomsSum]
  | stepNode product leaving left right ihL ihR =>
    simp only [RetroProofTree.validStoichiometry, Bool.and_eq_true, decide_eq_true_eq] at hvalid
    rcases hvalid with ⟨⟨hstep, hL⟩, hR⟩
    have eqL := ihL hL
    have eqR := ihR hR
    simp only [RetroProofTree.stockAtomsSum, RetroProofTree.rootMol, RetroProofTree.leavingAtomsSum]
    rw [eqL, eqR]
    -- Rearrange `(rL + leavL) + (rR + leavR)` into `(rL + rR) + (leavL + leavR)` via AtomVec algebra
    calc
      AtomVec.add (AtomVec.add left.rootMol.atoms left.leavingAtomsSum)
                  (AtomVec.add right.rootMol.atoms right.leavingAtomsSum)
        = AtomVec.add left.rootMol.atoms
            (AtomVec.add left.leavingAtomsSum (AtomVec.add right.rootMol.atoms right.leavingAtomsSum)) :=
          atomVec_add_assoc _ _ _
      _ = AtomVec.add left.rootMol.atoms
            (AtomVec.add (AtomVec.add left.leavingAtomsSum right.rootMol.atoms) right.leavingAtomsSum) := by
          rw [← atomVec_add_assoc left.leavingAtomsSum right.rootMol.atoms right.leavingAtomsSum]
      _ = AtomVec.add left.rootMol.atoms
            (AtomVec.add (AtomVec.add right.rootMol.atoms left.leavingAtomsSum) right.leavingAtomsSum) := by
          rw [atomVec_add_comm left.leavingAtomsSum right.rootMol.atoms]
      _ = AtomVec.add left.rootMol.atoms
            (AtomVec.add right.rootMol.atoms (AtomVec.add left.leavingAtomsSum right.leavingAtomsSum)) := by
          rw [atomVec_add_assoc right.rootMol.atoms left.leavingAtomsSum right.leavingAtomsSum]
      _ = AtomVec.add (AtomVec.add left.rootMol.atoms right.rootMol.atoms)
            (AtomVec.add left.leavingAtomsSum right.leavingAtomsSum) := by
          rw [← atomVec_add_assoc left.rootMol.atoms right.rootMol.atoms _]
      _ = AtomVec.add (AtomVec.add product.atoms leaving)
            (AtomVec.add left.leavingAtomsSum right.leavingAtomsSum) := by
          rw [hstep]
      _ = AtomVec.add product.atoms
            (AtomVec.add leaving (AtomVec.add left.leavingAtomsSum right.leavingAtomsSum)) :=
          atomVec_add_assoc _ _ _

/-- Admissible ceiling lower bound `\lceil \Delta / \Delta_{\max} \rceil` on remaining synthesis
    steps required to bridge heavy-atom/ring complexity deficit `deficit` when each step contributes
    at most `deltaMax` net scaffold complexity units. -/
def atomDeficitStepLowerBound (deficit deltaMax : Nat) : Nat :=
  if deltaMax == 0 || deficit == 0 then 0
  else (deficit + deltaMax - 1) / deltaMax

/-- Hard retrosynthesis theorem 4 (`atom_deficit_lower_bound_admissible`):
    If a target molecule has heavy-atom/ring deficit `\Delta` (`deficit`) beyond the largest stock
    building block and each reaction step adds at most `\Delta_{\max} > 0` (`deltaMax`) net units
    so any valid `steps`-step synthesis satisfies `deficit <= steps * deltaMax`, then
    `atomDeficitStepLowerBound deficit deltaMax <= steps` — proving the heuristic is strictly
    admissible (never overestimates minimum remaining synthesis depth)! -/
theorem atom_deficit_lower_bound_admissible (deficit deltaMax steps : Nat)
    (hdmax : 0 < deltaMax)
    (hreach : deficit ≤ steps * deltaMax) :
    atomDeficitStepLowerBound deficit deltaMax ≤ steps := by
  unfold atomDeficitStepLowerBound
  have hd0 : (deltaMax == 0) = false := beq_false_of_ne (Nat.ne_of_gt hdmax)
  cases Nat.eq_zero_or_pos deficit with
  | inl hz =>
    simp [hz]
  | inr hpos =>
    have hf0 : (deficit == 0) = false := beq_false_of_ne (Nat.ne_of_gt hpos)
    simp only [hd0, hf0, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
    exact ceil_div_le_of_le_mul deficit deltaMax steps hdmax hreach

/-- Zero-false-negative `A*` / `Retro*` depth-budget pruning corollary:
    If partial path depth `g` plus admissible bound `atomDeficitStepLowerBound deficit deltaMax`
    exceeds `maxBudgetSteps`, then NO valid completion of `steps` steps (`deficit <= steps * deltaMax`)
    can finish within `maxBudgetSteps` (`maxBudgetSteps < g + steps` -> `0` false negatives!). -/
theorem retro_star_pruning_zero_false_negatives
    (g deficit deltaMax steps maxBudgetSteps : Nat)
    (hdmax : 0 < deltaMax)
    (hreach : deficit ≤ steps * deltaMax)
    (hprune : maxBudgetSteps < g + atomDeficitStepLowerBound deficit deltaMax) :
    maxBudgetSteps < g + steps := by
  have hadm := atom_deficit_lower_bound_admissible deficit deltaMax steps hdmax hreach
  omega

-- Compile-time `#guard` witnesses for backward theorem proving & chemoselectivity
def demoAmideStepClean : FormalReactionStep :=
  { reactant1    := { atoms := { c := 7, h := 6, o := 2 }, fgMask := 0b0010 }  -- carboxylic acid (bit 1)
    reactant2    := { atoms := { c := 6, h := 7, n := 1 }, fgMask := 0b0100 }  -- aniline (bit 2)
    product      := { atoms := { c := 13, h := 11, n := 1, o := 1 }, fgMask := 0 }
    leavingGroup := { h := 2, o := 1 }                                          -- H2O expelled
    targetFg     := 1
    targetRank   := 5
    competingFg  := none }

#guard (checkFormalReactionStep demoAmideStepClean).isNone == true

-- Competing unprotected aliphatic primary amine / aldehyde (`g2 = 4, rank = 9 > 5`) -> DENIED
#guard (checkFormalReactionStep
         { demoAmideStepClean with
           reactant1   := { atoms := { c := 7, h := 6, o := 2 }, fgMask := 0b10010 }
           competingFg := some (4, 9) }).isSome == true

-- Protecting group masks bit 4 (`protectFgBit 0b10010 4 == 0b00010`) -> RESOLVED
#guard hasFgBit (protectFgBit 0b10010 4) 4 == false

-- 2-step convergent/linear `RetroProofTree` witness conserving C/H/N/O/Br/B across leaves
def demoTwoStepRetroTree : RetroProofTree :=
  .stepNode
    { atoms := { c := 19, h := 15, n := 1, o := 1 } }
    { h := 2, o := 1 }
    (.stockLeaf { atoms := { c := 7, h := 6, o := 2 } })
    (.stepNode
      { atoms := { c := 12, h := 11, n := 1 } }
      { h := 2, o := 2, br := 1, b := 1 }
      (.stockLeaf { atoms := { c := 6, h := 6, n := 1, br := 1 } })
      (.stockLeaf { atoms := { c := 6, h := 7, o := 2, b := 1 } }))

#guard demoTwoStepRetroTree.validStoichiometry == true
#guard demoTwoStepRetroTree.stockAtomsSum ==
       AtomVec.add demoTwoStepRetroTree.rootMol.atoms demoTwoStepRetroTree.leavingAtomsSum
#guard atomDeficitStepLowerBound 17 6 == 3

end BuyOrMakeLean
