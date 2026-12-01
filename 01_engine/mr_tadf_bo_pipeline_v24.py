#!/usr/bin/env python3
"""
MR-TADF Pipeline v21 — adaptive reliability-gated inverse design
==========================================================================
v20 = v19 plus three further OOF-R² fixes, each verified by leave-family-out
experiments on this corpus. Everything else from v19 is preserved verbatim.

  (a) GP REGULARISATION / NOISE FLOOR (--gp_alpha, default 0.1). v19 used a
      Tikhonov ridge of 1e-6 and a WhiteKernel lower bound of 1e-6, which let
      the GP interpolate the training set (in-sample R²≈1.0) and overfit,
      collapsing leave-family-out OOF R². Raising the effective noise floor
      regularises the posterior mean — verified to lift OOF R² across targets
      (T2-T1 +0.06, Singlets +0.04, both SOC from negative toward 0).

  (b) TWO-STAGE (HURDLE) SOC MODEL (--soc_hurdle, default ON) + heavy-atom-
      POSITION descriptors (--use_heavy_pos, default ON). The SOC targets are
      zero-spiked + heavy-tailed (T2-S1 skew≈22; 15–42% of rows ≤0.05–0.1
      cm⁻¹), so a single regressor (even asinh) gives negative leave-family-
      out OOF R². v20 factorises SOC into a hurdle:
          E[SOC] = P(active|x) · E[SOC | active, x]
      stage-1 XGBClassifier (heavy-atom presence/position drives WHETHER SOC
      is appreciable) × stage-2 asinh-XGB regressor on the active subset
      (HOW MUCH). New cheap SMILES-only heavy-atom-position descriptors
      (Se/Te/P counts, heavy-in-core fraction, topological distance of heavy
      atoms to the MR core and to the acceptor) feed the classifier — they
      capture WHERE the heavy atom sits, the missing SOC predictor. The
      hurdle returns LINEAR values in the declared SOC units, so the FoM and
      all outputs are unchanged and the SOC CV R² is reported in honest
      LINEAR space.

  (d) CORRECTNESS FIX — residual covariance now uses OUT-OF-FOLD residuals.
      `compute_residual_covariance` (used by adaptive joint feasibility and
      TADF-FoM correlated-MC EI under --enable_residual_cov) previously fit
      residuals IN-SAMPLE (μ̂ on
      the training X), which understates predictive-error magnitude (≈4-5×
      on this corpus; near-0 for an interpolating GP) and distorts the
      cross-target correlation that shapes the acquisition. v20 K-folds the
      training set, refits the DEPLOYED surrogate (with per-fold feature
      selection, linear output space) on each fold, and builds the covariance
      from held-out residuals. The matrix is PSD-projected (Cholesky-safe).
      An in-sample fallback is retained only if no fold trainer is available.

  --- v19 changes (preserved) -------------------------------------------

  (1) sTDA-xTB EXCITED-STATE feature augmentation (--use_stda_descriptors).
      The vertical S1/T1/T2 energies, fS1, and config overlap/entropy
      descriptors from an independent xtb4stda+stda calculation are merged
      by Name for the training set and computed ON THE FLY for candidates
      (RDKit embed → xtb4stda → stda singlet+triplet → the existing
      parse_stda_xtb_important_descriptors parser, cached by a computation
      manifest) — wired exactly like the v18 GS-xTB block. This is the single
      biggest OOF-R² lever (multi-fidelity learning, NOT leakage):
        Singlets 0.37→0.65 · DeltaEST 0.33→0.40 · T2-T1 0.00→0.14 ·
        OscStr -0.30→0.10  (leave-family-out, oof_experiment2.py).
      NAÏVE Δ-LEARNING (subtracting the cheap sTDA estimate) is deliberately
      NOT implemented — it injected bias and hurt ΔEST/T2-T1/Singlets.

  (2) asinh (signed-log) transform for the two heavy-tailed SOC targets
      (--asinh_soc, default ON). Fixes their catastrophic linear-space
      leave-family-out R² (T2-S1: -105 → -0.46; T1-S1: -14 → -0.98).
      Predictions are inverse-transformed (sinh) back to linear values in
      the declared SOC units; FoM/gates convert internally as needed, and
      output columns remain in those declared units.

  (3) SOC targets always modelled with bagged-XGB (--soc_xgb, default ON),
      even under --use_gpr/--enable_stacking, because GPR/stacking
      underperform on the heavy-tailed SOC distribution. Non-SOC targets
      still honour the chosen surrogate. A unified `Surrogate` wrapper makes
      a single global pred_fn handle mixed model types + output transforms
      transparently, so no downstream call site changed.

v18 = v17 minus the deep-generative augmentation module (VAE / Flow /
Diffusion / RL). Everything else from v17 is preserved verbatim:
operator-based candidate generation, chemistry filters, surrogate
ensembles, scoring/ranking/diversity, queues, AD gating, and the
v17 correctness fixes (47-50 plus the seven listed below).

  ── VALIDATION IS EXTERNAL / MANUAL ───────────────────────────────────
    This pipeline performs NO quantum-chemical (DFT/TD-DFT) or
    experimental validation of its own. It is a *proposal* engine:
    it trains surrogate models on the user-supplied labelled data,
    generates candidates, and emits

       • surrogate predictions per target  → validation_tier
                                              "Tier1_surrogate";
       • prioritised candidate queues       → exploit / explore / control
         (`queue` column) — these are "compute/measure these next"
         recommendations, ranked by `validation_priority_score`.

    The actual validation loop is closed OUTSIDE this script and by hand:
      1. Run this pipeline → inspect ranked_candidates.csv / queue_*.csv.
      2. The USER runs DFT/TD-DFT (or experiment) on the chosen
         candidates externally — the pipeline neither launches nor
         schedules any QC job.
      3. Feed the externally-computed labels back via
         `--qc_results_file <csv>` (must contain a 'smiles' column plus
         any of the target columns). Matched rows are re-tagged
         "Tier3_qc_merged"; requested-but-unmatched rows become
         "Tier2_qc_requested"; a QC-vs-surrogate discrepancy report is
         written.
      4. `--validation_history_file <json>` accumulates per-iteration
         top-N predictions ± matched QC labels across runs so the
         active-learning MAE / bias trend can be tracked manually.

    In short: predictions and queues are produced automatically; the
    decision of what to validate, the validation itself, and the
    feedback are all manual/external. metadata.json records this under
    the "validation" key (mode = "external_manual").

  ── what v18 removes ──────────────────────────────────────────────────
    • The PyTorch generative stack (SMILESVAE, RealNVPFlow,
      LatentDiffusion, RLPolicy, GenerativeOrchestrator,
      `_train_and_sample_generative`).
    • The associated `--enable_deep_gen` / `--deep_gen_*` CLI flags.
    • The deep-gen merge step in `main()` and its metadata entries
      in the run-summary JSON.
    The torch and selfies optional imports remain (try/except-guarded,
    harmless if absent) so the rest of the file is unchanged.

  ── v17 fixes (carried into v18) ──────────────────────────────────────
    1. SMILES VAE tokenizer recognises real multi-character atom symbols
       (Br, Cl, Se, Te, Si). v16's vocabulary flattened these to single
       chars, so the greedy 2-char branch never matched. The 'Cl' atom
       was tokenised as ['C','l'], indistinguishable from a C-l(...)
       fragment by the model. Vocab is now split into single-char and
       multi-char lists; greedy 2-char lookup actually works.
       (Now dead code in v18 since the VAE itself is removed; the
       helpers `_build_smiles_vocab` / `_smiles_tokenize` /
       `_smiles_detokenize` are gone with the rest of the block.)
    2. _ann_BN now produces a topologically correct 1,2-azaborine in the
       canonical Kekulé form RDKit returns for N-aryl, B-aryl azaborines
       (`C1=CB(Ph)N(Ph)C=C1`). v16 emitted aromatic bonds plus
       NoImplicit-fixed N/B, which RDKit could not kekulise → the new
       6-ring stayed non-aromatic and the docstring's "Hückel-aromatic"
       claim was false. v17 emits the canonical Kekulé form, demotes
       the shared edge to single, and lets the sanitiser re-perceive
       the parent ring's aromaticity. Note: with N-aryl + B-aryl
       pendants, the BN 6-ring is NOT aromatic per RDKit's perception
       model; the docstring inside _ann_BN now reflects this.
    3. validation-history log uses the actual run count. v16 logged
       `len(json.load(open(...)))` which returns the dict key count
       (always 1 for `{"runs":[...]}`). v17 reads `["runs"]` first.
    4. SAScorer fragment frequency counts molecule-occurrences (per
       Ertl & Schuffenhauer 2009) instead of summing Morgan-bit
       multiplicities. v16's accumulator inflated weights for
       symmetric/repeated cores common in MR-TADF chemistry.
    5. _pinit forwards a SAScorer reference corpus (sa_ref) so workers
       under multiprocessing 'spawn' (macOS default since Py3.8,
       Windows) can re-fit _GLOBAL_SASCORER. Linux fork remains a
       no-op. v16 silently disabled the SA gate in workers under spawn.
    6. predict_benchmark canonicalises BOTH sides of its label-merge
       map via MolToSmiles(MolFromSmiles(...)). v16 used raw SMILES
       strings as join keys, so non-canonical user input
       (e.g. 'C1=CC=CC=C1' vs 'c1ccccc1') silently produced n=0
       benchmark metrics.
    7. _retro_unfeasible matches all positively-charged nitrogens via
       `[#7+]`. v16's `[NX3+]` SMARTS missed the most common ammonium
       form (quaternary [NX4+]); when the charge gate is disabled, the
       retrosynthesis filter let those through.
   47. Operator cumulative-weight CW[-1] clamped to 1.0 so float drift
       from `W=W/W.sum()` cannot leave a rounding gap that wastes a
       generation attempt.
   48. aza / diaza edit tags now carry a directional `<src>><dst>`
       suffix (e.g. 'aza:S>Se') so the novelty signature distinguishes
       substitution direction instead of collapsing all atom swaps
       into a single 'aza' label. `edits_ok` strips the suffix via
       `_edit_cat` for category-level pairwise checks.
   49. _DBHET_PAT matches aromatic Se via both `se` (aromatic symbol)
       and `#34` (atomic number) so DBSe pendant detection survives
       RDKit-version differences in aromaticity perception.
   50. The all_scored.csv / ranked_candidates.csv / top_diverse_*.csv /
       queue_*.csv / validation_merged_results.csv writes route
       through `_stable_csv_columns` against `_SCORED_CSV_SCHEMA` so
       downstream tools see a deterministic header (missing columns
       padded with NaN, post-hoc extras such as qc_* appended at end).

──────────────────────────────────────────────────────────────────────
v16 feature set (carried through):

Builds on v15. v16 implemented four additions; (1) the deep generative
stack has been removed in v18 — see "what v18 removes" above. The
remaining three (correct ν-DABNA topology, SA gate, charge/radical
gate) are unchanged.

  1. [REMOVED in v18] Deep generative models (VAE / Flow / Diffusion
     / RL). See header above.

  2. Correct ν-DABNA topology in `_ann_BN`. v15's atom-substitution
     produced a non-aromatic borinine. v16 fuses a 6-membered
     1,2-azaborine ring across a perimeter aryl edge of the parent
     BN-MR core: pyrrolic N (donates 2 π e) + trivalent B (empty p,
     accepts 0 π e) + 4 ring carbons → 6 π e Hückel-aromatic. Both
     N and B carry phenyl pendants matching ν-DABNA's substitution
     pattern. RDKit's aromaticity perception passes after sanitize.

  3. Synthetic-accessibility gate at `_hard_filter`:
       (a) `SAScorer` — corpus-relative accessibility heuristic
                        (Ertl-Schuffenhauer-INSPIRED, not the canonical
                        SAscore — see SAScorer docstring): Morgan
                        fragment frequency from the LOCAL training corpus
                        + complexity penalty (rings, bridgeheads, spiro,
                        stereocenters, macrocycles). Rejects score
                        > SASCORE_MAX.
       (b) `_retro_unfeasible` — heuristic retrosynthesis gate that
                                  rejects patterns not constructible
                                  by routine cross-coupling /
                                  Buchwald-Hartwig / electrophilic
                                  borylation routes.

  4. Charge / radical / open-shell rejection at `_hard_filter`:
       - any atom formal charge ≠ 0 → reject
       - any atom radical electrons > 0 → reject
       - molecule total formal charge ≠ 0 → reject
       Forbids zwitterions, radicals, anionic boronates, ammonium
       salts, and open-shell species that violate the closed-shell
       ground-state assumption used implicitly by the surrogate.

  All v15 features preserved.

  ── v16.1 additive enhancements (carried through) ──────────────────
  All additions are modular, opt-in (or default-on with documented
  fallbacks), and preserve v16's chemistry filters and output schema.

    1. Mandatory leave-scaffold-family-out AND strict leave-one-Murcko-core-
       out cross-validation. Singleton cores are evaluated as one-row test
       folds; rows without a valid Murcko scaffold are explicitly excluded and
       counted rather than merged into a chemically heterogeneous bucket. Both
       reports are written each run; pooled OOF metrics and per-core MAE are
       reported.
    2. Residual cross-target covariance for joint TADF FoM uncertainty:
       Monte-Carlo sampling in score_cands draws CORRELATED noise via
       a Cholesky factor of the training residual correlation matrix
       instead of independent normals.
    3. Scaffold-aware conformal calibration: per-family κ with global
       fallback for novel/under-represented families.
    4. Active-learning validation history: a persistent JSON appended
       on every run (top-N predictions ± matched QC labels) with a
       per-iteration MAE / bias summary.
    5. Label-source weighting: optional per-row sample weights derived
       from a configurable label-source column (e.g. experimental vs
       DFT) propagated to XGB training.
    6. Stacked ensembles: opt-in XGB-bag → ridge meta-learner stack
       (StackedEnsemble); legacy bagged-XGB pred_unc still default.
    7. Interpretability reports: per-target top-K feature importances
       averaged over the bag (or stack base models).
    8. Three candidate queues for next-round QC: exploitation (top
       final_score, AD-clean), exploration (top novelty, AD-clean),
       control (closest to seeds, AD-clean). Tag column 'queue' added.
    9. Stricter applicability-domain gating: hard-reject candidates
       below AD_HARD_THRESHOLD; trust penalty in the soft band
       [AD_HARD, AD_SOFT].
"""

import os, sys, time, json, logging, argparse, hashlib
from typing import List, Tuple, Dict, Set, FrozenSet
import multiprocessing as mp
from multiprocessing import Pool, Value, Lock
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import norm

from rdkit import RDLogger; RDLogger.logger().setLevel(RDLogger.ERROR)
from rdkit import Chem, DataStructs
from rdkit.Chem import (AllChem, Descriptors, rdMolDescriptors,
                        MolFromSmiles, MolToSmiles, rdmolops)
from rdkit.Chem import RDKFingerprint
from rdkit.Chem.inchi import MolToInchi
from rdkit.Chem.Scaffolds import MurckoScaffold  # v16.1: Murcko-core grouping
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn.model_selection import cross_val_score, KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr
import xgboost as xgb
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

# v16: optional deep-learning stack for generative augmentation.
# All deep generators (VAE / Flow / Diffusion / RL) gracefully no-op if
# torch is unavailable; the pipeline falls back to v15's operator-only
# generator with a logged warning.
try:
    import torch
    import torch.nn as _tnn
    import torch.nn.functional as _tF
    from torch.utils.data import DataLoader as _TDataLoader, Dataset as _TDataset
    _TORCH_OK=True
except Exception:
    torch=None; _tnn=None; _tF=None; _TDataLoader=None; _TDataset=None
    _TORCH_OK=False
# selfies is optional; if available we use it for VAE input (guarantees
# decoded validity). Fall back to character-level SMILES otherwise.
try:
    import selfies as _selfies
    _SELFIES_OK=True
except Exception:
    _selfies=None; _SELFIES_OK=False
# math used by VAE / diffusion noise schedule
import math as _math
import gzip, pickle

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("MR-TADF"); SEED=42; np.random.seed(SEED)

# ═══════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════════
# Atomic-number sets (v15):
#   default      = {B,C,N,O,F,P,S,Se,Te}  — P admitted for PO/PS/PSE
#                  family generated in default mode by `_pinsert`. Si/Ge
#                  remain exploratory-only.
#   exploratory  = default ∪ {Si, Ge} for spiro-silole/germole bridges.
ALLOWED_ATOMS=frozenset({5,6,7,8,9,15,16,34,52})
ALLOWED_ATOMS_EXPLR=frozenset({5,6,7,8,9,14,15,16,32,34,52})
_BORON_SMARTS="[#5X3]"; _CARBONYL_SMARTS="[#6X3](=[OX1])"
_HETERO_SMARTS="[#7,#8,#16,#34,#52]"  # N,O,S,Se,Te count as MR heteroatoms
_SELENO_SMARTS="[#34]"; _TELLURO_SMARTS="[#52]"
_PCHALC_SMARTS="[PX4](=[OX1,SX1,#34])"  # P=O, P=S, P=Se
MIN_AROMATIC_RINGS=3; MAX_ROTATABLE_BONDS=3
# v14: bumped from (12,55) to (12,80) so large helicenic / triple-MR
# scaffolds (e.g. multi-resonance double-helicenes, ν-DABNA dimers) are
# admitted. The hard filter still enforces an MR motif and ≥3 aromatic rings.
# v22: default cap raised 80→100 so ring-adding topology edits (spiro / lock /
# annulation, which add ~7–19 heavy atoms) have headroom on large fused seeds.
# v23: default cap raised 100→200 so large multi-MR-core oligomers (e.g.
# CzB10-Mes-core systems, ~161 heavy atoms) can be admitted as seeds AND retain
# headroom for a ring-adding edit on top.
# Tunable at runtime via --min_heavy_atoms / --max_heavy_atoms; the value is
# threaded into workers through `_pinit` so it is honoured on fork AND spawn.
HEAVY_ATOM_RANGE=(12,200)
# Constraint thresholds. Units assumed eV (energy gaps) and dimensionless (fOSC).
# SOC values assumed in cm⁻¹ (ORCA/Gaussian convention) but unit-aware via CLI.
UNCERTAINTY_THRESHOLD=0.10; T2_T1_CONSTRAINT=0.40; DEST_CONSTRAINT=0.20
SOC1_MIN=0.01; SOC2_MIN=0.05; FOSC_MIN=0.01
# F2 review fix — Expected-Improvement exploration margin ξ for the ΔE_ST
# minimisation-EI objectives (adaptive / dEST), defined in eV and converted to
# the user's --energy_units at use. Previously hard-coded as 0.01 in raw user
# units, so the same physical candidate ranked differently under eV vs meV.
EI_XI_EV = 0.01
# F1 review fix — robust ΔE_ST incumbent percentile. The literal minimum
# training ΔE_ST on this corpus is ~0 (one near-degenerate molecule), which
# collapses the minimisation EI (every feasible positive-gap candidate then has
# improvement ≤ 0, leaving only the σ exploration term). The EI incumbent is
# instead the EI_INCUMBENT_PCT-th percentile of the feasible (≥0) training gaps.
EI_INCUMBENT_PCT = 5.0
# Adaptive inverse-design defaults. Singlet energy is treated as a window
# constraint rather than maximised/minimised blindly; optional fOSC/T2-T1
# axes are used only for candidates inside a well-supported local domain.
SINGLET_MIN_EV=2.0
SINGLET_MAX_EV=3.5
ADAPTIVE_MIN_AD=0.25
ADAPTIVE_MIN_CORE_TRAIN=2
# v20.2 review fix — non-inverted-regime feasibility window for ΔE_ST.
# DEST_GAP_MAX_EV: design ceiling. Gaps above this are physically NOT useful
#   for TADF (k_RISC ∝ exp(-ΔE_ST/kT) drops off; ~0.5 eV is already ~20·kT at
#   300 K). Used both as a posterior-feasibility gate and as a sanity ceiling.
# DEST_GAP_MIN_EV: regime floor. In the default (non-inverted) regime this is
#   0 — negative predictions are infeasible (S1 < T1 is the inverted-singlet
#   regime, a different photophysics that needs different surrogates). Opt in
#   to inverted-singlet design via --allow_inverted_singlet; then we set the
#   floor to -DEST_GAP_MAX_EV and the regime accepts negative gaps as the
#   actual design target.
DEST_GAP_MAX_EV = 0.5
DEST_GAP_MIN_EV = 0.0
# Maximum bond-order sum (≈ valence) accepted for substitution targets.
# Te (group 16) sits at ~3 in tellurophene; Si/Ge tetravalent in spiro-bridges.
_MAX_VALENCE={5:3,6:4,7:3,8:2,9:1,14:4,15:5,16:6,32:4,34:6,52:6}
# v17 (#48): atomic-number → element symbol map used by the aza / diaza
# edit tags so the novelty signature distinguishes substitution direction
# (C→N vs N→C, S→Se vs Se→S, etc.). Without this, all atom swaps collapse
# into a single 'aza' tag and `R{rank}:aza` cannot tell apart e.g. an
# S→Se edit from an Se→Te edit at the same canonical rank.
_ELEM={5:'B',6:'C',7:'N',8:'O',9:'F',14:'Si',15:'P',16:'S',32:'Ge',34:'Se',52:'Te'}
def _aza_tag(prefix,src_z,dst_z):
    """Build a directional aza/diaza tag: '<prefix>:<src>>'<dst>'."""
    s=_ELEM.get(int(src_z),f"Z{int(src_z)}")
    d=_ELEM.get(int(dst_z),f"Z{int(dst_z)}")
    return f"{prefix}:{s}>{d}"
def _edit_cat(t):
    """Strip directional suffix from an edit tag to recover the category
    used by `edits_ok` (e.g. 'aza:C>N' → 'aza', 'diaza:S>N' → 'diaza',
    plain 'F'/'CH3'/'tBu'/... pass through unchanged)."""
    if not isinstance(t,str): return t
    return t.split(":",1)[0]
# Aromatic substitutions: default C↔N and S↔Se (no NEW Te in default mode).
# v15: bidirectional within each chalcogen group and reverse O→S/Se/Te swap
# admitted in exploratory mode. The forward (heavier) direction biases
# generation toward higher SOC; the reverse direction trades SOC for smaller
# ΔE_ST and is occasionally desirable for very-blue MR-TADFs where ΔE_ST
# dominates the FoM.
# v22: in DEFAULT (non-exploratory) mode, →Te is NOT a target — so no operator
# (legacy aza included) introduces tellurium unless --exploratory is set, which
# matches the Phase-2 "no random Te insertion in default mode" rule. Te→S/Se
# (52:[16,34]) is retained because it only REMOVES Te from a Te-bearing seed.
# The full S↔Se↔Te interconversion remains available via SUBSTITUTIONS_EXPLR.
SUBSTITUTIONS={6:[7],7:[6],16:[34],34:[16],52:[16,34]}
SUBSTITUTIONS_EXPLR={
    6:  [7,15],            # C → N or P
    7:  [6],               # N → C
    8:  [16,34,52],        # O → S / Se / Te (heavy-atom enhancement)
    16: [8,34,52],         # S ↔ {O, Se, Te} bidirectional
    34: [8,16,52],         # Se ↔ {O, S, Te} bidirectional
    52: [8,16,34],         # Te ↔ {O, S, Se} bidirectional (v15: full reverse)
}
_BP=Chem.MolFromSmarts(_BORON_SMARTS); _CP=Chem.MolFromSmarts(_CARBONYL_SMARTS)
_HP=Chem.MolFromSmarts(_HETERO_SMARTS); _SeP=Chem.MolFromSmarts(_SELENO_SMARTS)
_TeP=Chem.MolFromSmarts(_TELLURO_SMARTS); _PXP=Chem.MolFromSmarts(_PCHALC_SMARTS)
# Donor-pendant fingerprint SMARTS — used by core_topo_desc to count
# how many auxiliary donor units are attached. Conservative patterns
# avoid matching the MR core itself.
_CZ_PAT=Chem.MolFromSmarts("[#6]-[#7;X3;R](-[#6])(-[#6])")  # tertiary aryl-N (Cz/DPA-like)
# v17 (#49): match aromatic Se via both `se` (lowercase aromatic symbol)
# AND `#34` (atomic number). Older RDKit aromaticity perception sometimes
# emits aromatic Se but `[se]` only matches when the perception flag is
# set, while `[#34]` matches by Z regardless; newer RDKit versions have
# tightened the symbol/atomic-number distinction so neither form is a
# strict superset of the other across versions. Listing both inside the
# bracket OR (`,`) keeps DBSe pendant detection version-stable.
_DBHET_PAT=Chem.MolFromSmarts("c1ccc2c(c1)[o,s,se,#34]c1ccccc12")  # DBF / DBT / DBSe
# v23 fix#3: tert-butyl (a bulky out-of-plane steric shield); used by the
# red-shift steric-shielding high-risk gate.
_TBU_SHIELD_PAT=Chem.MolFromSmarts("[CX4]([CH3])([CH3])[CH3]")
# v23 fix#1: max graph distance from a core boron to a core_shell_boron_insertion
# fusion edge (donor-rich B/N shell must wrap THE boron, not a distant unit of a
# large fused core). 5 keeps boron-ring / adjacent-fused-ring edges while
# excluding distant-unit edges; see the _SC.csbi_e enumeration for the rationale.
_CSBI_MAX_BORON_DIST=5
FP_RADIUS=2; FP_NBITS=2048
MAX_WHOLE_SIM_TRAIN=0.95; MIN_CORE_SIM_TRAIN=0.60
MIN_CORE_SIM_PARENT=0.70; MAX_WHOLE_SIM_PARENT=0.999
BAND_TRAIN_WHOLE_CTR=0.65; BAND_TRAIN_WHOLE_SIG=0.15
BAND_PARENT_CORE_CTR=0.82; BAND_PARENT_CORE_SIG=0.08
AD_ALPHA=0.3; AD_BETA=1.0; AD_GAMMA=1.5; AD_DELTA=1.0
# v20.1 (review fix 2): reference predictive-σ scale for the AD uncertainty
# term, in eV (internal energy unit). ADScorer.score expects its `unc`
# argument ALSO in eV, so the term exp(-AD_DELTA·unc/AD_UNC_REF_EV) is
# invariant to --energy_units (callers convert user-unit σ → eV before
# passing). Previously a bare 0.10 divided a user-unit σ, so e.g.
# --energy_units meV inflated nu ~1000× and collapsed every AD score to 0.
AD_UNC_REF_EV=0.10
# v16.1: stricter applicability-domain (AD) gating.
#   Candidates with AD_score < AD_HARD_THRESHOLD are hard-rejected before
#   ranking (legacy ranking only checked trust gates). Candidates whose
#   AD_score lies in [AD_HARD_THRESHOLD, AD_SOFT_PENALTY] receive a
#   multiplicative trust penalty (down-weight without elimination).
AD_HARD_THRESHOLD=0.15
AD_SOFT_PENALTY=0.40
# v23: applicability-domain EXTRAPOLATION mode (opt-in via --ad_extrapolate).
#   By default a candidate with AD_score < AD_HARD_THRESHOLD is hard-rejected
#   (trust_parent → 0). For genuinely out-of-corpus designs (e.g. multi-MR-core
#   oligomers built by the fused-core assembly operator), that gate removes the
#   whole target class. In extrapolation mode the hard gate is replaced by a
#   steep-but-finite down-weight: candidates in [AD_EXTRAP_FLOOR, hard) survive
#   ranking multiplied by AD_EXTRAP_PENALTY and are flagged AD_extrapolated=1,
#   so they are surfaced with an honest, lower rank rather than silently
#   dropped. Below AD_EXTRAP_FLOOR they are still rejected (no NN support at
#   all → prediction is meaningless, not merely extrapolated).
AD_EXTRAP_PENALTY=0.25
AD_EXTRAP_FLOOR=0.02

# Unit registry — declared once, propagated everywhere.
# DeltaEST and T2-T1 share energy units; SOC has its own; fOSC dimensionless.
ENERGY_UNITS="eV"; SOC_UNITS="cm-1"
# Conversion factors to the *internal* unit (eV for energies, cm-1 for SOC).
_EV_FROM={"eV":1.0,"meV":1e-3,"cm-1":1.239841984e-4,"kcal/mol":4.336410390e-2,
          "kJ/mol":1.036426965e-2,"hartree":27.211386246}
_SOC_FROM={"cm-1":1.0,"meV":8.0655439,"eV":8065.5439,"hartree":2.1947463137e5}

# Concordance threshold (in *internal* units) used when comparing predicted
# vs QC values. Used by QC reconciliation and benchmark.
_CONCORD_DEFAULT={"DeltaEST":0.10,"T2-T1":0.15,"OscStr":0.05,
                  "T1-S1(SOC)":0.05,"T2-S1(SOC)":0.05,"Singlets":0.10}

# TADF figure-of-merit numerical floors — prevent log(0) divergences.
# v17 splits the floor per quantity (was a single 1e-4 in v16) so
# inverted-singlet candidates (|ΔE_ST| ≪ 1 meV) retain rank
# discrimination at the design target. All values are in internal units
# (eV / cm⁻¹ / dimensionless).
#
#   _FOM_FLOOR_DEST  = 1e-6 eV  (= 1 µeV = 0.001 meV).
#       v16's 1e-4 eV floor (0.1 meV) collapsed every candidate with
#       |ΔE_ST| < 0.1 meV to the same FoM, killing resolution exactly
#       where the inverted-singlet target lives. 1 µeV is well below
#       any realistic surrogate σ but preserves ranking.
#   _FOM_FLOOR_SOC   = 1e-4 cm⁻¹.  SOC ≈ 0 means no TADF rate;
#       finer resolution gives no physical signal.
#   _FOM_FLOOR_FOSC  = 1e-6.  Very dark (≈ 1 ppm of allowed). A dark
#       state still ranks below any radiating one.
#   _FOM_FLOOR       = 1e-4 (legacy alias; preserved for any external
#       callers that imported the constant directly).
_FOM_FLOOR_DEST = 1e-6
_FOM_FLOOR_SOC  = 1e-4
_FOM_FLOOR_FOSC = 1e-6
_FOM_FLOOR      = 1e-4   # legacy alias — preserved for backwards-compat

# ═══════════════════════════════════════════════════════════════════
#  SCAFFOLD + SITE ROLES
# ═══════════════════════════════════════════════════════════════════
class SF:
    BN="BN-MR"          # boron-nitrogen (DABNA, ν-DABNA, BCz-BN, …)
    CO="CARBONYL-MR"    # carbonyl-MR (DiKTa, QAO, CzBN-CO, …)
    BO="BO-MR"          # boron-oxygen (BOBO/POBO; Hatakeyama 2022)
    NO="NO-MR"          # nitrogen-oxygen (planar N/O alternation)
    SE="SE-MR"          # selenium MR (heavy-atom-enhanced SOC; SeBN, BSe-MR)
    TE="TE-MR"          # tellurium MR — Z=52 boosts SOC by Z⁴ scaling
    PO="PO-MR"          # phosphine oxide as σ*-acceptor MR
    PS="PS-MR"          # phosphine sulfide
    PSE="PSE-MR"        # phosphine selenide
    N_PAH="N-PAH-MR"    # v23: boron-free N-rich PAH MR-like core
                        #   (indolocarbazole / aza-acene red-shift cores)
    OT="OTHER"
class SR:
    FROZEN=0; NODE_SAFE=1; HOMO=2; LUMO=3; OVERLAP=4
    STERIC=5; PERIM=6; MODERATE=7; FORBIDDEN=8

# v14: corpus-mass priority. BN dominates the empirical MR-TADF corpus;
# heavy-atom enhancers (Se, Te) and phosphine chalcogenides are minority
# but distinguishable. Order: BN > BO > CO > SE > TE > PO > PS > PSE > NO > OT.
_FAMILY_ORDER=[SF.BN,SF.BO,SF.CO,SF.SE,SF.TE,SF.PO,SF.PS,SF.PSE,SF.NO,SF.N_PAH,SF.OT]

# ═══════════════════════════════════════════════════════════════════
#  v16: SYNTHETIC ACCESSIBILITY (corpus-relative heuristic, Ertl &
#       Schuffenhauer 2009-INSPIRED — see SAScorer docstring; NOT canonical)
# ═══════════════════════════════════════════════════════════════════
# Default cap; overrideable via CLI.
SASCORE_MAX=6.0
# Patterns that are very hard to access by routine cross-coupling /
# Buchwald-Hartwig / Yamamoto / electrophilic borylation. Hard reject.
_RETRO_UNFEASIBLE_SMARTS=[
    "[#6]=[#6]=[#6]",                # cumulene/allene in conjugated π
    "[#6]#[#6]#[#6]",                # poly-yne
    "[#7+]",                         # any N+ (ammonium NX3+/NX4+ etc.)
    "[OX1-]",                        # alkoxide / phenoxide (charge gate)
    "[#5-]",                         # boronate anion
    "[#7][#7][#7]",                  # azide / triazide
    "[#52][#6,#7,#8,#16,#15][#52]",  # two Te bridged through any heteroatom — exotic
    "[#34][#34]",                    # Se-Se bond — disulfide-like instability
    "[#52][#52]",                    # Te-Te bond — unstable
    # >12-membered macrocycle (handled by ring-size scan below, not SMARTS)
]
_RETRO_PATS=[Chem.MolFromSmarts(s) for s in _RETRO_UNFEASIBLE_SMARTS]
_RETRO_PATS=[p for p in _RETRO_PATS if p is not None]

class SAScorer:
    """Corpus-relative synthetic-accessibility HEURISTIC, *inspired by*
    Ertl & Schuffenhauer (2009) — NOT the canonical SAscore.

    Important distinction: the canonical Ertl-Schuffenhauer SAscore
    (https://doi.org/10.1186/1758-2946-1-8) uses a FIXED fragment-
    contribution table precomputed from ~1M PubChem molecules, together
    with the paper's specific complexity corrections and symmetry/size
    scaling. This class does NONE of that. Instead it:
       • builds Morgan-radius-2 fragment frequencies from the *local*
         MR-TADF training+seed corpus (no bundled reference table);
       • scores a fragment by log(freq+1)/log(n_ref+1) over that corpus;
       • adds a hand-built complexity penalty (rings, stereocenters,
         spiro, bridgeheads, macrocycles, size);
       • applies custom scaling (raw = -2.5·frag + cplx) clamped to [1,10].

    So the numbers are a self-consistent "is this fragment common in the
    MR-TADF design space?" heuristic, not comparable to published SAscore
    values and not a synthesizability estimate in absolute terms. It is
    used purely as a relative gate (reject > SASCORE_MAX) to down-rank
    candidates dominated by fragments unseen in the corpus.

    The local-corpus choice is deliberate: fragments common in published
    MR-TADF emitters score as "easy", making the gate self-consistent with
    the design space rather than with drug-like chemical space.

    `score(mol)` returns a float ≥ 1.0. Larger ⇒ rarer in the corpus
    / more structurally complex (treated as harder to make).
    """
    def __init__(self, ref_smiles=None):
        self.fp_freq=Counter()
        self.n_ref=0
        self._fitted=False
        if ref_smiles:
            self.fit(ref_smiles)
    def fit(self, smiles_list):
        # Per Ertl & Schuffenhauer (2009), fp_freq counts the number of
        # MOLECULES that contain each Morgan-radius-2 fragment bit, NOT
        # the sum of multiplicities. Counting multiplicities inflates
        # weights for repetitive substructures (common in MR-TADF cores
        # with multiple equivalent rings) and shifts SAscores downward.
        self.fp_freq=Counter()
        self.n_ref=0
        for s in smiles_list:
            m=MolFromSmiles(s) if isinstance(s,str) else None
            if m is None: continue
            try:
                fp=AllChem.GetMorganFingerprint(m, 2)
                for k in fp.GetNonzeroElements().keys():
                    self.fp_freq[k]+=1   # count molecule, not multiplicity
                self.n_ref+=1
            except Exception:
                continue
        self._fitted=(self.n_ref>=1)
        if self._fitted:
            log.info("  SAScorer fit: %d ref mols, %d unique fragment bits",
                     self.n_ref, len(self.fp_freq))
    def _frag_score(self, mol):
        if not self._fitted: return 0.0
        try:
            fp=AllChem.GetMorganFingerprint(mol, 2)
            els=fp.GetNonzeroElements()
            if not els: return 0.0
            tot=0.0; n=0
            for k,v in els.items():
                f=self.fp_freq.get(k,0)
                # log(freq+1)/log(n_ref+1): bounded in [0,1] then scaled
                s=_math.log(f+1)/_math.log(self.n_ref+1)
                tot+=s*v; n+=v
            return tot/max(n,1)
        except Exception:
            return 0.0
    def _complexity_penalty(self, mol):
        nr=rdMolDescriptors.CalcNumRings(mol)
        nstereo=len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        nspiro=rdMolDescriptors.CalcNumSpiroAtoms(mol)
        nbridge=rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        nmacro=sum(1 for r in mol.GetRingInfo().AtomRings() if len(r)>8)
        size_pen=max(0.0, mol.GetNumHeavyAtoms()-50)*0.005
        return (_math.log(nr+1)+_math.log(nstereo+1)+_math.log(nspiro+1)
                +_math.log(nbridge+1)+1.5*_math.log(nmacro+1)+size_pen)
    def score(self, mol):
        if mol is None: return 10.0
        try:
            frag=self._frag_score(mol)        # ∈[0,1] roughly (fitted)
            cplx=self._complexity_penalty(mol)
            # Map: easy frags push down, complexity pushes up.
            raw=-2.5*frag + cplx
            # Re-scale to roughly [1,10] (Ertl's original scaling).
            sa=1.0+raw
            sa=max(1.0, min(10.0, sa))
            return float(sa)
        except Exception:
            return 10.0

# Module-level scorer; populated at run time from training corpus.
_GLOBAL_SASCORER=SAScorer()

def _retro_unfeasible(mol):
    """Heuristic retrosynthesis gate: True ⇔ molecule is rejected.

    Patterns flagged: cumulene/allene/polyyne, charged forms, exotic
    heteroatom dimers (Se-Se, Te-Te), Te-bridged double-heteroatom
    architectures, macrocycles >12 atoms. None of these are reachable
    by the routine cross-coupling / Buchwald-Hartwig / Yamamoto /
    electrophilic borylation sequences typical of MR-TADF synthesis.
    """
    if mol is None: return True
    for p in _RETRO_PATS:
        try:
            if mol.HasSubstructMatch(p): return True
        except Exception:
            continue
    # Macrocycle check (>12-atom ring).
    for r in mol.GetRingInfo().AtomRings():
        if len(r)>12: return True
    # Excessive heavy heteroatom diversity in a single fused-ring system.
    core=_get_core(mol) if mol.GetNumHeavyAtoms()>0 else frozenset()
    if core:
        zs={mol.GetAtomWithIdx(i).GetAtomicNum() for i in core}
        # Heteroatoms in the core (excluding C,H).
        het=zs-{6}
        # ≥4 distinct heteroatom *types* in one fused core is essentially
        # never made in published MR-TADF chemistry.
        if len(het)>=4: return True
        # ≥2 Te or ≥2 Se in core is unusual.
        n_te=sum(1 for i in core if mol.GetAtomWithIdx(i).GetAtomicNum()==52)
        n_se=sum(1 for i in core if mol.GetAtomWithIdx(i).GetAtomicNum()==34)
        if n_te>=2 or n_se>=3: return True
    return False

# ═══════════════════════════════════════════════════════════════════
#  v16: CHARGE / RADICAL / OPEN-SHELL GATE
# ═══════════════════════════════════════════════════════════════════
def _has_charge_or_radical(mol):
    """True ⇔ molecule has any non-zero formal charge or unpaired electron.

    Rejected at the hard filter:
      - any atom with formal charge ≠ 0 (zwitterion, ammonium salt,
        boronate anion, alkoxide, etc.);
      - any atom with radical electrons > 0 (open-shell radical);
      - molecule total formal charge ≠ 0 (anion, cation).

    Justification: the v15 surrogate is trained on closed-shell neutral
    ground-state TDDFT outputs; charged/radical species fall outside
    its applicability domain by construction. Allowing them produces
    silently meaningless predictions.
    """
    if mol is None: return True
    try:
        if Chem.GetFormalCharge(mol)!=0: return True
        for a in mol.GetAtoms():
            if a.GetFormalCharge()!=0: return True
            if a.GetNumRadicalElectrons()>0: return True
        return False
    except Exception:
        return True

def _get_core(mol):
    """Robust MR-TADF core detector (v15).

    Two-stage detection:

      Stage A (legacy, RDKit-aromatic): build the largest fully-aromatic
        fused-ring system via union-find on rings sharing an edge.

      Stage B (v15 fallback, ring-system): for parents whose Stage-A
        result lacks any MR motif (the typical failure mode for B-
        containing central rings that RDKit refuses to aromatise),
        union-find on ALL rings (regardless of aromaticity) and pick the
        largest cluster that contains ≥1 MR motif (B / aromatic-C=O /
        aromatic Se / aromatic Te / P-chalcogenide-neighbour).

    Stage A is always preferred when it covers an MR motif; Stage B is
    triggered specifically when Stage A is "MR-motif-free" — a *single
    pendant aromatic ring* that wins union-find because its 6 atoms
    happen to all be aromatic while the larger B-containing system is
    not aromaticity-perceived.

    Returns a frozenset of atom indices defining the MR core.
    """
    ri = mol.GetRingInfo()
    rings_all = ri.AtomRings()
    if not rings_all: return frozenset()

    # Pre-compute MR-motif atoms once (used by both stages).
    cp = Chem.MolFromSmarts("[#6X3](=[OX1])")
    co_carbons = set()
    if mol.HasSubstructMatch(cp):
        for m in mol.GetSubstructMatches(cp):
            co_carbons.add(m[0])
    p_chalc_neighbors = set()
    for pat_smt in ("[PX4]=[OX1]", "[PX4]=[SX1]", "[PX4]=[#34]"):
        pat = Chem.MolFromSmarts(pat_smt)
        if mol.HasSubstructMatch(pat):
            for m in mol.GetSubstructMatches(pat):
                p_idx = m[0]
                for nb in mol.GetAtomWithIdx(p_idx).GetNeighbors():
                    if nb.GetIdx() != m[1]:
                        p_chalc_neighbors.add(nb.GetIdx())
    def _has_mr_motif(atom_set):
        if any(mol.GetAtomWithIdx(i).GetAtomicNum() in (5,34,52) for i in atom_set):
            return True
        if any(i in co_carbons for i in atom_set): return True
        if any(i in p_chalc_neighbors for i in atom_set): return True
        # v23: boron-free N-PAH MR-like core. A fused cluster carrying ≥2 ring
        # nitrogens (indolocarbazole / aza-acene red cores) is a legitimate
        # MR-like core, not OTHER — so Stage B can select the N-rich ring system
        # instead of collapsing to a single pendant aromatic ring.
        if sum(1 for i in atom_set
               if mol.GetAtomWithIdx(i).GetAtomicNum()==7
               and mol.GetAtomWithIdx(i).IsInRing()) >= 2:
            return True
        return False

    def _union_find_clusters(ring_idx_groups):
        n = len(ring_idx_groups)
        if n == 0: return []
        par = list(range(n))
        def find(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for i in range(n):
            for j in range(i+1, n):
                if len(ring_idx_groups[i] & ring_idx_groups[j]) >= 2:
                    a, b = find(i), find(j)
                    if a != b: par[a] = b
        clusters = defaultdict(set)
        for i in range(n): clusters[find(i)] |= ring_idx_groups[i]
        return list(clusters.values())

    # Stage A
    aro_rings = [set(r) for r in rings_all
                 if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    aro_clusters = _union_find_clusters(aro_rings)
    aro_with_mr = [c for c in aro_clusters if _has_mr_motif(c)]
    if aro_with_mr:
        return frozenset(max(aro_with_mr, key=len))

    # Stage B — fallback to all-rings ring-system detection.
    all_rings = [set(r) for r in rings_all]
    all_clusters = _union_find_clusters(all_rings)
    all_with_mr = [c for c in all_clusters if _has_mr_motif(c)]
    if all_with_mr:
        return frozenset(max(all_with_mr, key=len))

    # No MR motif anywhere — return Stage A's largest cluster (or empty).
    if aro_clusters:
        return frozenset(max(aro_clusters, key=len))
    return frozenset()

def _is_npah_red_core(mol, core):
    """v23 fix#2: stricter N-PAH-MR motif test (used by `_classify`).

    A boron-free fused core is an N-PAH RED core only if it shows a recognisable
    MR-like nitrogen motif, NOT merely "≥2 ring nitrogens" (which over-generates
    unrelated aza-PAHs). Accept if EITHER:
      (a) a carbazole / indolocarbazole-like PYRROLIC N — an aromatic N in a
          5-membered ring whose ring neighbours are ring-fusion carbons (shared
          with a 6-ring), i.e. an N bridging two fused rings; OR
      (b) an N–π–N / aza-acene arrangement — two core ring nitrogens joined by a
          conjugated path of moderate length (graph distance 3..6 through the
          fused system).
    Requires ≥2 core ring nitrogens in all cases.
    """
    if not core:
        return False
    ri=mol.GetRingInfo()
    ring_N=[i for i in core if mol.GetAtomWithIdx(i).GetAtomicNum()==7
            and mol.GetAtomWithIdx(i).IsInRing()]
    if len(ring_N)<2:
        return False
    # (a) carbazole / indolocarbazole-like pyrrolic N
    for i in ring_N:
        a=mol.GetAtomWithIdx(i)
        if a.GetIsAromatic() and a.IsInRingSize(5):
            fused_nbr=sum(1 for nb in a.GetNeighbors()
                          if nb.GetIsAromatic()
                          and ri.NumAtomRings(nb.GetIdx())>=2)
            if fused_nbr>=2:
                return True
    # (b) N–π–N / aza-acene: two core ring N at conjugated separation 3..6
    for _a in range(len(ring_N)):
        for _b in range(_a+1, len(ring_N)):
            d=_gdist(mol, ring_N[_a], {ring_N[_b]})
            if 3<=d<=6:
                return True
    return False

def _classify(mol, core=None):
    """Multi-family MR-TADF scaffold classifier (v14).

    Returns the highest-priority family for which evidence is found in or
    adjacent to the fused-aromatic core. Priority order (corpus-derived):

        BN > BO > CO > SE > TE > PO > PS > PSE > NO > OT

    BN dominates by mass; the heavy-atom enhancers (SE, TE) and phosphine
    chalcogenides (PO/PS/PSE) are minority MR motifs and only claim the
    label when no BN/BO/CO motif is present.

    Definitions:
      - BN  : aromatic B AND aromatic N in core.
      - BO  : aromatic B AND aromatic O in core (no N rules out BN).
      - CO  : aromatic C=O whose carbonyl-C lies in core.
      - SE  : aromatic Se in core (no BN/BO/CO overrides).
      - TE  : aromatic Te in core.
      - PO  : tetracoordinate P=O attached to / inside core.
      - PS  : tetracoordinate P=S.
      - PSE : tetracoordinate P=Se.
      - NO  : aromatic N AND aromatic O in core (no B, no carbonyl).
      - OT  : everything else.
    """
    if core is None: core=_get_core(mol)
    if not core: return SF.OT
    has_B=any(mol.GetAtomWithIdx(i).GetAtomicNum()==5 for i in core)
    has_N=any(mol.GetAtomWithIdx(i).GetAtomicNum()==7 for i in core)
    has_O=any(mol.GetAtomWithIdx(i).GetAtomicNum()==8 for i in core)
    has_Se=any(mol.GetAtomWithIdx(i).GetAtomicNum()==34 for i in core)
    has_Te=any(mol.GetAtomWithIdx(i).GetAtomicNum()==52 for i in core)
    cp=Chem.MolFromSmarts("[#6X3](=[OX1])")
    has_carbonyl=False
    if mol.HasSubstructMatch(cp):
        for m in mol.GetSubstructMatches(cp):
            if m[0] in core: has_carbonyl=True; break
    # Phosphine chalcogenides: P=O / P=S / P=Se where P is bonded to ≥1 core atom
    has_PO=has_PS=has_PSE=False
    pat_PO=Chem.MolFromSmarts("[PX4]=[OX1]")
    pat_PS=Chem.MolFromSmarts("[PX4]=[SX1]")
    pat_PSe=Chem.MolFromSmarts("[PX4]=[#34]")
    def _p_attached_to_core(pat):
        for m in mol.GetSubstructMatches(pat):
            p_idx=m[0]
            for nb in mol.GetAtomWithIdx(p_idx).GetNeighbors():
                if nb.GetIdx() in core: return True
        return False
    if mol.HasSubstructMatch(pat_PO):  has_PO  = _p_attached_to_core(pat_PO)
    if mol.HasSubstructMatch(pat_PS):  has_PS  = _p_attached_to_core(pat_PS)
    if mol.HasSubstructMatch(pat_PSe): has_PSE = _p_attached_to_core(pat_PSe)
    # Priority cascade.
    if has_B and has_N:   return SF.BN
    if has_B and has_O:   return SF.BO
    if has_carbonyl:      return SF.CO
    if has_Se:            return SF.SE
    if has_Te:            return SF.TE
    if has_PO:            return SF.PO
    if has_PS:            return SF.PS
    if has_PSE:           return SF.PSE
    if has_N and has_O:   return SF.NO
    # v23: boron-free N-PAH MR-like core (indolocarbazole / aza-acene red cores).
    # v23 fix#2: do NOT accept any boron-free fused core with ≥2 ring N — that
    # over-generates false-positive aza-PAHs. Require a recognisable MR-like
    # N-PAH MOTIF (carbazole/indolocarbazole-like pyrrolic N, or an N-π-N /
    # aza-acene arrangement) via `_is_npah_red_core`, on a sizeable core.
    if (not has_B) and len(core)>=12 and _is_npah_red_core(mol, core):
        return SF.N_PAH
    return SF.OT

def _gdist(mol,idx,tgt):
    if idx in tgt: return 0
    vis={idx}; fr=[idx]; d=0
    while fr:
        d+=1; nf=[]
        for a in fr:
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                ni=nb.GetIdx()
                if ni in tgt: return d
                if ni not in vis: vis.add(ni); nf.append(ni)
        fr=nf
    return 999

def _label_sites(mol, core=None, scaff=None):
    """Assign HOMO/LUMO/OVERLAP/PERIM/NODE site roles per atom.

    Donor pool (HOMO contributors): aromatic N, O, S, Se, Te in core —
        their np lone pair contributes to π-HOMO (Te included from v14;
        same orbital symmetry as S/Se, just heavier).
    Acceptor pool (LUMO contributors): aromatic B, carbonyl-C in core,
        and P-chalcogenide P (P=O/S/Se) when attached to core.
    """
    if core is None: core=_get_core(mol)
    if scaff is None: scaff=_classify(mol,core)
    donors=set(); acceptors=set()
    for i in core:
        z=mol.GetAtomWithIdx(i).GetAtomicNum()
        # N, O, S, Se, Te → HOMO contributors
        if z in (7,8,16,34,52): donors.add(i)
        if z==5: acceptors.add(i)
    cp=Chem.MolFromSmarts("[#6X3](=[OX1])")
    if mol.HasSubstructMatch(cp):
        for m in mol.GetSubstructMatches(cp):
            if m[0] in core: acceptors.add(m[0])
    # P-chalcogenide acceptors: P atom adjacent to a core atom counts as
    # acceptor surrogate (LUMO contribution via σ*-PO).
    for pat in (Chem.MolFromSmarts("[PX4]=[OX1]"),
                Chem.MolFromSmarts("[PX4]=[SX1]"),
                Chem.MolFromSmarts("[PX4]=[#34]")):
        if mol.HasSubstructMatch(pat):
            for m in mol.GetSubstructMatches(pat):
                p_idx=m[0]
                for nb in mol.GetAtomWithIdx(p_idx).GetNeighbors():
                    if nb.GetIdx() in core:
                        acceptors.add(nb.GetIdx()); break
    perim=set()
    for i in core:
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            if nb.GetIdx() not in core: perim.add(i); break
    L={}
    for atom in mol.GetAtoms():
        idx=atom.GetIdx(); z=atom.GetAtomicNum()
        if idx not in core:
            L[idx]=SR.NODE_SAFE if z==6 else SR.FORBIDDEN; continue
        if z==5: L[idx]=SR.FROZEN; continue
        # Aromatic O, S, Se, Te in core: their lone pair defines the MR HOMO
        # pattern — modifying them destroys the MR character. Frozen.
        if z in (8,16,34,52) and idx in core: L[idx]=SR.FROZEN; continue
        if z==7 and any(mol.GetAtomWithIdx(n.GetIdx()).GetAtomicNum()==5 for n in atom.GetNeighbors()):
            L[idx]=SR.FROZEN; continue
        if z==6:
            is_co=any(b.GetBondTypeAsDouble()==2.0 and mol.GetAtomWithIdx(b.GetOtherAtomIdx(idx)).GetAtomicNum()==8 for b in atom.GetBonds())
            if is_co: L[idx]=SR.FROZEN; continue
        dd=_gdist(mol,idx,donors) if donors else 999
        da=_gdist(mol,idx,acceptors) if acceptors else 999
        if dd<=1 and da<=1: L[idx]=SR.OVERLAP
        elif dd<=2: L[idx]=SR.HOMO
        elif da<=2: L[idx]=SR.LUMO
        elif atom.GetTotalNumHs()>0 and idx in perim:
            L[idx]=SR.STERIC if atom.GetDegree()<=2 else SR.NODE_SAFE
        elif atom.GetTotalNumHs()>0: L[idx]=SR.NODE_SAFE
        else: L[idx]=SR.MODERATE
    for idx in perim:
        a=mol.GetAtomWithIdx(idx)
        if L.get(idx) in (SR.NODE_SAFE,SR.STERIC) and a.GetIsAromatic() and a.GetDegree()==2 and a.GetTotalNumHs()>0:
            for nb in a.GetNeighbors():
                ni=nb.GetIdx()
                if ni in perim and ni in core and nb.GetIsAromatic():
                    L[idx]=SR.PERIM; break
    return L

# ═══════════════════════════════════════════════════════════════════
#  PART 5: TIGHTENED PERMISSION MATRIX
# ═══════════════════════════════════════════════════════════════════
PERM={
    # BN-MR: strictest. F-only at frontier, no aza near it.
    SF.BN:{
        SR.FROZEN:set(), SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','annul'}, SR.MODERATE:{'F'}, SR.FORBIDDEN:set(),
    },
    # CO-MR: similar to BN but tolerates CH3 at MODERATE.
    SF.CO:{
        SR.FROZEN:set(), SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','annul'}, SR.MODERATE:{'F','CH3'}, SR.FORBIDDEN:set(),
    },
    # BO-MR (boron-oxygen): O lone pair on aromatic ring acts as donor;
    # tighter on PERIM/MODERATE because B-O alternation is fragile.
    SF.BO:{
        SR.FROZEN:set(), SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','annul'}, SR.MODERATE:{'F'}, SR.FORBIDDEN:set(),
    },
    # NO-MR: planar N/O alternation. Conservative.
    SF.NO:{
        SR.FROZEN:set(), SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3'},
        SR.PERIM:{'F','annul'}, SR.MODERATE:{'F','CH3'}, SR.FORBIDDEN:set(),
    },
    # SE-MR: Se already provides heavy-atom SOC enhancement, so we keep
    # frontier conservative (F-only) and allow paired_aza at NODE_SAFE.
    # Donor grafts permitted at PERIM (Cz/DPA appended to perimeter aryl).
    SF.SE:{
        SR.FROZEN:set(),
        SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3','paired_aza','graft_D'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','CH3','annul','graft_D','CN'}, SR.MODERATE:{'F','CH3'},
        SR.FORBIDDEN:set(),
    },
    # TE-MR: Te is even heavier (Z=52) — Z⁴-scaled SOC ≈ 4–5× Se. We treat
    # the perimeter as more permissive because the SOC budget is huge,
    # so even moderate frontier perturbation still leaves k_RISC large.
    SF.TE:{
        SR.FROZEN:set(),
        SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3','paired_aza','graft_D'},
        SR.HOMO:{'F','CN'}, SR.LUMO:{'F','CN'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','CH3','annul','graft_D','CN'},
        SR.MODERATE:{'F','CH3','CN'}, SR.FORBIDDEN:set(),
    },
    # PO-MR: phosphine oxide as σ*-acceptor. Frontier behaviour parallels
    # CO-MR. Donor grafts at PERIM are common in published P=O-MR-TADFs.
    SF.PO:{
        SR.FROZEN:set(),
        SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3','graft_D'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','annul','graft_D','CN'},
        SR.MODERATE:{'F','CH3'}, SR.FORBIDDEN:set(),
    },
    # PS-MR: P=S analogue. Same skeleton as PO; SOC slightly higher
    # (S vs O), so a touch more permissive at PERIM.
    SF.PS:{
        SR.FROZEN:set(),
        SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3','graft_D'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','CH3','annul','graft_D','CN'},
        SR.MODERATE:{'F','CH3'}, SR.FORBIDDEN:set(),
    },
    # PSE-MR: P=Se. Highest-SOC member of the P-chalcogenide trio.
    SF.PSE:{
        SR.FROZEN:set(),
        SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3','graft_D'},
        SR.HOMO:{'F','CN'}, SR.LUMO:{'F','CN'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','CH3','annul','graft_D','CN'},
        SR.MODERATE:{'F','CH3','CN'}, SR.FORBIDDEN:set(),
    },
    # N-PAH-MR (v23): boron-free N-rich PAH red cores (indolocarbazole / aza-
    # acene). The pyrrolic/pyridinic N define the donor pattern; treat like an
    # aza-friendly NO/OT hybrid. Frontier stays F-only; aza + donor grafts at
    # perimeter (red cores are routinely donor-extended).
    SF.N_PAH:{
        SR.FROZEN:set(),
        SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3','aza','graft_D'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F','CH3','annul','aza','graft_D','CN'},
        SR.MODERATE:{'F','CH3','aza'}, SR.FORBIDDEN:set(),
    },
    # OTHER: most conservative.
    SF.OT:{
        SR.FROZEN:set(), SR.NODE_SAFE:{'F','CH3','paired_F','paired_CH3'},
        SR.HOMO:{'F'}, SR.LUMO:{'F'},
        SR.OVERLAP:set(), SR.STERIC:{'F','CH3','tBu'},
        SR.PERIM:{'F'}, SR.MODERATE:{'F'}, SR.FORBIDDEN:set(),
    },
}
# Donor-graft and CN are universal across all MR families per corpus
# audit. Granted at PERIM and NODE_SAFE (NODE_SAFE is the fall-through
# label for perimeter aryl-CH atoms when RDKit fails to aromatise the
# MR central ring — common with B-containing ones).
for _fam in (SF.BN, SF.CO, SF.BO, SF.NO, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'graft_D','CN'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'graft_D','CN'}

# v17: aza substitution permissions. Without these, the aza/F+aza/diaza
# operator branches in `_wgen` are dead code (verified in v17 review):
# the W weight (~25% of generation budget) was being silently absorbed
# by the next operator branch via fall-through. The explicit corpus
# logic in SUBSTITUTIONS (C↔N, S↔Se↔Te) is now actually reachable.
#
# Conservative families (BN, CO, BO) intentionally do NOT receive aza
# permission — those scaffolds are designed around the rigid B/N/O
# pattern and aza substitution would dilute the MR character. NO-MR is
# explicitly aza-friendly (designed around N/O alternation). SE/TE/PO/
# PS/PSE/OT receive aza permission at the role labels actually
# assigned in fully-fused MR cores: NODE_SAFE (the dominant label for
# in-core CH atoms when the molecule has no out-of-core pendants),
# plus PERIM and MODERATE for cores that DO have pendants.
for _fam in (SF.NO, SF.SE, SF.TE, SF.PO, SF.PS, SF.PSE, SF.OT):
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'aza'}
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'aza'}
    PERM[_fam][SR.MODERATE] = PERM[_fam][SR.MODERATE] | {'aza'}

# v22: MR-core topology builders (carbonyl_MR_annulation, QAO_DiKTa_extension,
# BON_fused_extension, rim_BON). These FUSE rigid new rings onto perimeter
# aryl-CH edges, so they are granted ONLY at the two roles a true perimeter
# CH atom receives: PERIM and the NODE_SAFE fall-through label (the dominant
# label for in-core perimeter CH atoms when RDKit fails to aromatise a
# B-containing central ring). They are NEVER granted at FROZEN, OVERLAP,
# HOMO, LUMO, STERIC or MODERATE — so they cannot perturb the frontier-
# defining atoms or destroy the HOMO/LUMO localisation pattern.
#   • carbonyl families are universal acceptors → granted across all families;
#   • B/O families extend the boron MR pattern → granted only on B-bearing
#     families (BN/BO/OT, the rim_BN domain). Site enumeration in `_SC`
#     ADDITIONALLY requires an existing boron core (n_boron_in_core ≥ 1) so
#     boron is never invented de novo.
_CARB_TOPO_OPS={'carbonyl_MR_annulation','QAO_DiKTa_extension'}
_BON_TOPO_OPS={'BON_fused_extension','rim_BON'}
# All v22 MR-core topology-operator family names (used for metadata tagging).
_MR_TOPO_FAMILIES=_CARB_TOPO_OPS|_BON_TOPO_OPS
for _fam in (SF.BN, SF.CO, SF.BO, SF.NO, SF.SE, SF.TE, SF.PO, SF.PS, SF.PSE, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | _CARB_TOPO_OPS
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| _CARB_TOPO_OPS
for _fam in (SF.BN, SF.BO, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | _BON_TOPO_OPS
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| _BON_TOPO_OPS

# v22 Phase 2: multi-boron fusion + double borylation extend an EXISTING boron
# MR framework, so they are granted only on boron-bearing families (BN/BO/OT)
# and only at perimeter aryl-CH roles (PERIM + NODE_SAFE) — never on FROZEN/
# OVERLAP/HOMO/LUMO. (Spiro, chalcogen-lock and chalcogen-scan operate on
# biaryl bonds / frozen ring chalcogens and are gated by geometric validators
# in `_SC`, mirroring the existing q4 / chalcogen-aza pattern, so they need no
# PERM role entry.)
_BORON_FUSION_OPS={'multi_boron_fusion','direct_double_borylation'}
for _fam in (SF.BN, SF.BO, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | _BORON_FUSION_OPS
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| _BORON_FUSION_OPS

# v23: non-metal RED-SHIFT-specific MR-core operators. All three FUSE a rigid
# fragment onto a perimeter aryl-CH edge (no floppy pendants, no metals — only
# B/C/N/O/F/P/S/Se/Te, +Si/Ge in exploratory mode). Like every other ring-
# fusion topology builder they are granted ONLY at PERIM and the NODE_SAFE
# fall-through label — NEVER at FROZEN / HOMO / LUMO / OVERLAP / STERIC /
# MODERATE / FORBIDDEN — so they cannot perturb frontier-defining atoms.
#   • core_shell_boron_insertion : wraps an existing boron acceptor in a donor-
#       rich B/N shell → boron-bearing families only (BN/BO/OT); `_SC` ALSO
#       requires n_boron_in_core ≥ 1 so boron is never invented de novo.
#   • rigid_fused_donor_extension: fuses a carbazole/acridine/phenazine donor
#       directly into the skeleton → universal (all MR families + N-PAH).
#   • N_PAH_red_core_fusion      : grows boron-free N-PAH / indolocarbazole red
#       cores → N-containing / catch-all families (N_PAH/OT/CO/NO).
_REDSHIFT_OPS={'core_shell_boron_insertion','rigid_fused_donor_extension',
               'N_PAH_red_core_fusion',
               # v23 Phase 3 dedicated deep-red builders
               'double_outer_sulfur_lock','dibenzo_cg_carbazole_BO_extension',
               'monoborylated_NAICZ_BN_fusion',
               # v23 Phase 4 high-risk NIR exploration operators
               'controlled_MR_CT_NIR_bridge','BNB_three_center_insertion',
               'clar_sextet_anthracene_core_swap',
               'antiaromatic_four_member_ring_perturbation',
               # v23 Phase 5 supporting deep-red/NIR operators
               'phenphosphine_X_lock','Se_regiochemistry_BNSSe_scan',
               'DiKTa_diarylamine_spacer_redshift'}
for _fam in (SF.BN, SF.BO, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'core_shell_boron_insertion'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'core_shell_boron_insertion'}
for _fam in (SF.BN, SF.CO, SF.BO, SF.NO, SF.SE, SF.TE, SF.PO, SF.PS, SF.PSE,
             SF.N_PAH, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'rigid_fused_donor_extension'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'rigid_fused_donor_extension'}
for _fam in (SF.N_PAH, SF.OT, SF.CO, SF.NO):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'N_PAH_red_core_fusion'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'N_PAH_red_core_fusion'}
# v23 Phase 3 deep-red operators (PERIM + NODE_SAFE only):
#   double_outer_sulfur_lock          → B/N MR cores (B-bearing: BN/BO/OT)
#   dibenzo_cg_carbazole_BO_extension → B/O or B/N/O MR cores (BO/BN/OT)
#   monoborylated_NAICZ_BN_fusion     → N-PAH / indolocarbazole cores (N_PAH/OT)
for _fam in (SF.BN, SF.BO, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'double_outer_sulfur_lock'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'double_outer_sulfur_lock'}
for _fam in (SF.BO, SF.BN, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'dibenzo_cg_carbazole_BO_extension'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'dibenzo_cg_carbazole_BO_extension'}
for _fam in (SF.N_PAH, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'monoborylated_NAICZ_BN_fusion'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'monoborylated_NAICZ_BN_fusion'}
# v23 Phase 4 high-risk NIR exploration operators (PERIM + NODE_SAFE only):
#   controlled_MR_CT_NIR_bridge            → broadly applicable (all MR + N-PAH)
#   BNB_three_center_insertion             → B/N MR cores only (BN/BO/OT, B req'd)
#   clar_sextet_anthracene_core_swap       → broadly applicable (all families)
#   antiaromatic_four_member_ring_perturbation → all families (experimental)
_ALL_MR_FAMS=(SF.BN, SF.BO, SF.CO, SF.NO, SF.SE, SF.TE, SF.PO, SF.PS, SF.PSE,
              SF.N_PAH, SF.OT)
for _fam in _ALL_MR_FAMS:
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'controlled_MR_CT_NIR_bridge',
                                                         'clar_sextet_anthracene_core_swap',
                                                         'antiaromatic_four_member_ring_perturbation'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'controlled_MR_CT_NIR_bridge',
                                                         'clar_sextet_anthracene_core_swap',
                                                         'antiaromatic_four_member_ring_perturbation'}
for _fam in (SF.BN, SF.BO, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'BNB_three_center_insertion'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'BNB_three_center_insertion'}
# v23 Phase 5 supporting deep-red/NIR operators (PERIM + NODE_SAFE only):
#   phenphosphine_X_lock              → rigid P=X lock near any MR core (all fams)
#   DiKTa_diarylamine_spacer_redshift → carbonyl-MR (QAO/DiKTa) cores: CO/NO/OT
# (Se_regiochemistry_BNSSe_scan operates on FROZEN ring chalcogens, so — like the
#  other chalcogen scans — it bypasses the per-atom PERM role gate and is gated in
#  `_SC` by scaffold composition (B+N core with a ring S/O) instead.)
for _fam in _ALL_MR_FAMS:
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'phenphosphine_X_lock'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'phenphosphine_X_lock'}
for _fam in (SF.CO, SF.NO, SF.OT):
    PERM[_fam][SR.PERIM]    = PERM[_fam][SR.PERIM]    | {'DiKTa_diarylamine_spacer_redshift'}
    PERM[_fam][SR.NODE_SAFE]= PERM[_fam][SR.NODE_SAFE]| {'DiKTa_diarylamine_spacer_redshift'}

def _allowed(scaff,role,et): return et in PERM.get(scaff,{}).get(role,set())

# ═══════════════════════════════════════════════════════════════════
#  FP HELPERS
# ═══════════════════════════════════════════════════════════════════
def _mfp(mol): return AllChem.GetMorganFingerprintAsBitVect(mol,FP_RADIUS,nBits=FP_NBITS)
def _cfp(mol,core):
    """Core-focused Morgan FP using fromAtoms on the INTACT molecule.
    This avoids kekulization failures from subgraph extraction."""
    if not core or len(core)<4:
        return AllChem.GetMorganFingerprintAsBitVect(mol,FP_RADIUS,nBits=FP_NBITS), False
    # fromAtoms computes FP rooted at core atoms only — no molecule editing needed
    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol, FP_RADIUS, nBits=FP_NBITS, fromAtoms=list(core))
    return fp, True
def _maxtc(fp,fps): return max((DataStructs.TanimotoSimilarity(fp,r) for r in fps),default=0.0)

class FPCache:
    def __init__(self,smiles,label=""):
        self.wfps=[]; self.cfps=[]; self.cval=[]; self.inchis=set()
        self.topo_sigs=[]  # real seed-family topology signatures
        self.core_topos=[]  # core-topology descriptors per seed
        for s in smiles:
            m=MolFromSmiles(s)
            if m is None: continue
            self.wfps.append(_mfp(m)); c=_get_core(m)
            cf,v=_cfp(m,c); self.cfps.append(cf); self.cval.append(v)
            try:
                i=MolToInchi(m)
                if i: self.inchis.add(i)
            except Exception: pass
            # Build real topology signature for this seed
            sig=_build_seed_topo_sig(m,c)
            self.topo_sigs.append(sig)
            rl=_label_sites(m,c)
            self.core_topos.append(core_topo_desc(m,c,rl))
        self.inchis=frozenset(self.inchis)
        # Seed-family topology clusters: group by scaffold family + D/A state
        self.topo_clusters=defaultdict(list)  # cluster_id → list of indices
        for idx,sig in enumerate(self.topo_sigs):
            # Cluster key = first two fields (family|DA counts)
            parts=sig.split("|")
            ckey="|".join(parts[:2]) if len(parts)>=2 else sig
            self.topo_clusters[ckey].append(idx)
        n_real=sum(1 for s in self.topo_sigs if s!="none")
        log.info("  FPCache(%s): %d mol, %d valid core, %d topo sigs, %d clusters",
                 label,len(self.wfps),sum(self.cval),n_real,len(self.topo_clusters))

def _build_seed_topo_sig(mol, core):
    """
    Build a real topology signature for a seed molecule encoding:
    - scaffold family
    - heteroatom types in core (sorted)
    - symmetry index bucket
    - D/A count state
    """
    if not core or len(core)<4: return "none"
    scaff=_classify(mol,core)
    # Heteroatom placement: sorted list of (atomic_num, symmetry_rank) for core heteroatoms
    ranks=list(Chem.CanonicalRankAtoms(mol,breakTies=False))
    hetero_places=[]
    for idx in sorted(core):
        z=mol.GetAtomWithIdx(idx).GetAtomicNum()
        if z!=6:  # non-carbon core atom
            r=ranks[idx] if idx<len(ranks) else 0
            hetero_places.append(f"{z}@R{r}")
    hetero_str=",".join(sorted(hetero_places)) if hetero_places else "C_only"
    # D/A counts
    nd=sum(1 for i in core if mol.GetAtomWithIdx(i).GetAtomicNum() in (7,8))
    na=sum(1 for i in core if mol.GetAtomWithIdx(i).GetAtomicNum()==5)
    # Symmetry index bucket
    core_ranks=[ranks[i] for i in core if i<len(ranks)]
    sym=1.0-len(set(core_ranks))/max(len(core_ranks),1) if core_ranks else 0.0
    sym_bucket="high" if sym>0.3 else ("med" if sym>0.1 else "low")
    return f"{scaff}|D{nd}A{na}|sym_{sym_bucket}|{hetero_str}"

def core_topo_distance(ctd_a, ctd_b):
    """Normalised distance between two core-topology descriptors."""
    d=0.0
    d+=abs(ctd_a.get("n_donor",0)-ctd_b.get("n_donor",0))/max(ctd_a.get("n_donor",1),ctd_b.get("n_donor",1),1)
    d+=abs(ctd_a.get("n_acceptor",0)-ctd_b.get("n_acceptor",0))/max(ctd_a.get("n_acceptor",1),ctd_b.get("n_acceptor",1),1)
    d+=abs(ctd_a.get("core_size",0)-ctd_b.get("core_size",0))/max(ctd_a.get("core_size",10),ctd_b.get("core_size",10),1)
    d+=abs(ctd_a.get("sym_index",0)-ctd_b.get("sym_index",0))
    return min(d/4.0, 1.0)

def _nearest_cluster(edit_sig, sc):
    """Find nearest seed-family topology cluster and distance."""
    if not sc.topo_clusters: return "none", 1.0
    best_cid="none"; best_dist=1.0
    for cid, idxs in sc.topo_clusters.items():
        for idx in idxs:
            d=subst_topo_novelty(edit_sig, sc.topo_sigs[idx])
            if d<best_dist: best_dist=d; best_cid=cid
    return best_cid, best_dist

def predict_benchmark(smiles_list, ensembles_dict, desc_names, imputer,
                      n_workers=4, labels_df=None, pred_fn=None, augment_fn=None,
                      deployment_imputer=None):
    """
    Predict all targets for benchmark molecules.
    If labels_df is provided (with target columns), also compute metrics.
    Returns (predictions_df, metrics_dict).

    `pred_fn` is the active surrogate predictor (defaults to bagged-XGB
    `pred_unc`). It MUST match the trained surrogate mode: `pred_unc_gpr`
    under --use_gpr, `pred_unc_stacked` under --enable_stacking. The
    previous version hardcoded `pred_unc`, which crashed (GPEnsemble /
    StackedEnsemble are not lists of XGB models) or — worse — would have
    silently validated the wrong predictor, making the benchmark report
    meaningless.

    `augment_fn` (v20.1 fix): callable(valid_smiles_list) -> (n × k) array of
    the SAME on-the-fly feature augmentation (xTB / sTDA / heavy-pos / overlap)
    the deployed models were trained with and aligned to the valid SMILES.
    When `deployment_imputer` is supplied, augment_fn must return RAW blocks and
    the complete matrix is transformed once with that exact fitted imputer.
    Otherwise augment_fn returns already-imputed blocks for backward
    compatibility. None → base only.
    """
    if pred_fn is None: pred_fn = pred_unc
    log.info("  Predicting %d benchmark molecules ...", len(smiles_list))
    cands=[{"smiles":s} for s in smiles_list]
    X,sm,vc=comp_desc(cands, desc_names, n_workers)
    if len(sm)==0:
        log.warning("  No valid benchmark molecules!")
        return pd.DataFrame(), {}
    blocks=[X]
    # v20.1 fix: append the same augmented feature blocks the surrogates expect,
    # computed on the SAME valid SMILES `sm` so rows stay aligned with X.
    if augment_fn is not None:
        Xa=augment_fn(sm)
        if Xa is not None:
            Xa=np.asarray(Xa, dtype=np.float64)
            if Xa.ndim==2 and Xa.shape[0]==X.shape[0] and Xa.shape[1]>0:
                blocks.append(Xa)
                log.info("  Benchmark raw features augmented to %d columns",
                         sum(b.shape[1] for b in blocks))
            else:
                log.warning("  Benchmark augment_fn returned shape %s for %d rows; "
                             "using base features only", getattr(Xa,'shape',None), X.shape[0])
    if deployment_imputer is not None:
        X=_transform_deployment_blocks(blocks,deployment_imputer)
    else:
        X=imputer.transform(blocks[0])
        if len(blocks)>1:
            X=np.hstack([X]+blocks[1:])
    # Wide-format predictions
    pred_rows=[]
    for i in range(len(sm)):
        row={"smiles":sm[i]}
        for lb,(ens,sc,_) in ensembles_dict.items():
            mu,sig=pred_fn(ens,sc,X[i:i+1])
            row[f"pred_{lb}"]=mu[0]; row[f"unc_{lb}"]=sig[0]
        pred_rows.append(row)
    pred_df=pd.DataFrame(pred_rows)
    # Compute metrics if labeled
    metrics={}
    if labels_df is not None and len(labels_df)>0:
        # Map labels_df column name → ensembles_dict key. v17 fix: the
        # prediction columns are keyed by ensembles_dict keys (e.g.
        # "OscStr"), but the labels file uses the user-facing column
        # name (e.g. "Oscillator Strengths"). v16 used the same string
        # for both sides → KeyError on `pred_Oscillator Strengths`.
        target_map={"DeltaEST":"DeltaEST","T2-T1":"T2-T1",
                     "T1-S1(SOC)":"T1-S1(SOC)","T2-S1(SOC)":"T2-S1(SOC)",
                     "Oscillator Strengths":"OscStr","Singlets":"Singlets"}
        # Canonicalise both sides before merging so user-supplied
        # SMILES (e.g. C1=CC=CC=C1) reliably matches our internal
        # canonical form (c1ccccc1).
        def _canon(s):
            try:
                m=MolFromSmiles(str(s))
                return MolToSmiles(m) if m else None
            except Exception:
                return None
        smi_col=labels_df.iloc[:,1 if labels_df.shape[1]>1 else 0].astype(str)
        lbl_keys=[_canon(s) for s in smi_col]
        merged=pred_df.copy()
        merged_can=merged["smiles"].map(_canon)
        for tcol, ekey in target_map.items():
            pcol=f"pred_{ekey}"; ucol=f"unc_{ekey}"
            if tcol in labels_df.columns and pcol in merged.columns:
                vals=pd.to_numeric(labels_df[tcol], errors="coerce")
                lbl_map={k:v for k,v in zip(lbl_keys, vals) if k}
                truth_col=f"true_{ekey}"
                merged[truth_col]=merged_can.map(lbl_map)
                valid=merged.dropna(subset=[pcol,truth_col])
                if len(valid)>=3:
                    yt=valid[truth_col].values; yp=valid[pcol].values
                    from sklearn.metrics import mean_squared_error
                    metrics[tcol]={"n":int(len(valid)),
                        "MAE":float(mean_absolute_error(yt,yp)),
                        "RMSE":float(mean_squared_error(yt,yp)**0.5),
                        "R2":float(r2_score(yt,yp)),
                        "mean_unc":float(valid[ucol].mean())}
                    log.info("    %s: MAE=%.4f RMSE=%.4f R²=%.4f (n=%d)",
                             tcol,metrics[tcol]["MAE"],metrics[tcol]["RMSE"],
                             metrics[tcol]["R2"],len(valid))
    return pred_df, metrics

# ═══════════════════════════════════════════════════════════════════
#  PART 3: TRUE SUBSTITUTION-TOPOLOGY NOVELTY
# ═══════════════════════════════════════════════════════════════════
def _subst_topo_vec(edit_sig):
    """Parse edit_sig 'R3:F|R7:aza' into occupancy vector dict {rank: edit_type}."""
    if not edit_sig or edit_sig=="none": return {}
    d={}
    for part in edit_sig.split("|"):
        if ":" in part:
            r,t=part.split(":",1); d[r]=t
    return d

def subst_topo_novelty(sig_a, sig_b):
    """Hamming-like distance between two substitution-topology vectors."""
    va=_subst_topo_vec(sig_a); vb=_subst_topo_vec(sig_b)
    all_keys=set(va)|set(vb)
    if not all_keys: return 0.0
    diff=sum(1 for k in all_keys if va.get(k,"none")!=vb.get(k,"none"))
    return diff/max(len(all_keys),1)

def sym_pattern_sig(edit_sig):
    """Whether edits are symmetry-preserving: count distinct vs total edit ranks."""
    v=_subst_topo_vec(edit_sig)
    if not v: return "no_edit"
    types=list(v.values())
    if len(set(types))==1 and len(types)>1: return "sym_preserving"
    if len(set(types))==len(types): return "sym_breaking"
    return "mixed"

# ═══════════════════════════════════════════════════════════════════
#  PART 8: CORE-TOPOLOGY DESCRIPTOR
# ═══════════════════════════════════════════════════════════════════
def core_topo_desc(mol, core, roles):
    """Lightweight MR-specific core-topology descriptor (v14).

    Beyond the v13 fields it now reports:
      n_boron_in_core    : count of B atoms in core (BNB / multi-B detect)
      is_rim_extended    : True iff n_boron_in_core ≥ 3 (ν-DABNA-like)
      n_Cz_pendants      : aryl-N(C)(C) tertiary nitrogens — Cz/DPA-like
      n_DBhet_pendants   : dibenzofuran/thiophene/selenophene pendant count
      heavy_atom_zsum    : sum of (Z⁴) over heavy heteroatoms (Z>14) — proxy
                           for total heavy-atom-effect SOC budget.
    """
    n_donor=sum(1 for i in core if mol.GetAtomWithIdx(i).GetAtomicNum() in (7,8,16,34,52))
    n_acc=sum(1 for i in core if mol.GetAtomWithIdx(i).GetAtomicNum()==5)
    cp=Chem.MolFromSmarts("[#6X3](=[OX1])")
    if mol.HasSubstructMatch(cp):
        for m in mol.GetSubstructMatches(cp):
            if m[0] in core: n_acc+=1
    n_boron=sum(1 for i in core if mol.GetAtomWithIdx(i).GetAtomicNum()==5)
    rh=Counter(roles.get(i,SR.FORBIDDEN) for i in core)
    ranks=list(Chem.CanonicalRankAtoms(mol,breakTies=False))
    core_ranks=[ranks[i] for i in core if i<len(ranks)]
    sym_idx=1.0-len(set(core_ranks))/max(len(core_ranks),1) if core_ranks else 0.0
    # v14: aux-donor and DB-heterocycle pendant counts. Use module-level
    # SMARTS handles for speed.
    n_cz=len(mol.GetSubstructMatches(_CZ_PAT)) if _CZ_PAT is not None else 0
    n_dbhet=len(mol.GetSubstructMatches(_DBHET_PAT)) if _DBHET_PAT is not None else 0
    # v14: heavy-atom Z⁴ sum (proxy for SOC budget). Uses Z⁴ scaling per
    # Pyykkö–Atsumi heavy-atom-effect approximation, restricted to Z>14
    # (P, S, Se, Te, etc.) and divided by 1e6 to keep magnitudes reasonable.
    heavy_z4=0.0
    for a in mol.GetAtoms():
        z=a.GetAtomicNum()
        if z>14: heavy_z4 += (z**4)/1e6
    return {"n_donor":n_donor,"n_acceptor":n_acc,"core_size":len(core),
            "sym_index":sym_idx,"n_perim_expand":rh.get(SR.PERIM,0),
            "n_overlap":rh.get(SR.OVERLAP,0),
            "n_boron_in_core":n_boron,
            "is_rim_extended":bool(n_boron>=3),
            "n_Cz_pendants":n_cz,
            "n_DBhet_pendants":n_dbhet,
            "heavy_atom_z4sum":float(heavy_z4)}

# ═══════════════════════════════════════════════════════════════════
#  BAND-PASS NOVELTY (Part 4: family-conditioned)
# ═══════════════════════════════════════════════════════════════════
def _gband(x,c,s): return float(np.exp(-0.5*((x-c)/max(s,1e-6))**2))

def compute_novelty(mol_fp,core_fp,cfv,inchi,tc,sc,pfp,pcfp,edit_sig,scaff,
                    seen_sigs=None, cand_ctd=None, parent_ctd=None):
    """
    Band-pass novelty with:
    - family-conditioned FP bands
    - parent-relative substitution-topology (Hamming)
    - REAL seed-family substitution-topology distance (from topo_sigs)
    - core-topology novelty (separate channel)
    - seen-set diversity
    """
    nid=0.0 if (inchi and inchi in tc.inchis) else 1.0
    mtw=_maxtc(mol_fp,tc.wfps); mtc=_maxtc(core_fp,tc.cfps) if cfv else mtw
    msw=_maxtc(mol_fp,sc.wfps) if sc.wfps else mtw
    msc=_maxtc(core_fp,sc.cfps) if (cfv and sc.cfps) else msw
    pw=DataStructs.TanimotoSimilarity(mol_fp,pfp) if pfp else msw
    pc=DataStructs.TanimotoSimilarity(core_fp,pcfp) if (pcfp and cfv) else pw
    pc_ctr=BAND_PARENT_CORE_CTR
    if scaff==SF.BN: pc_ctr=0.85
    elif scaff==SF.CO: pc_ctr=0.80
    ntwb=_gband(1.0-mtw,BAND_TRAIN_WHOLE_CTR,BAND_TRAIN_WHOLE_SIG)
    ntcb=_gband(1.0-mtc,0.30,0.15)
    npcb=_gband(pc,pc_ctr,BAND_PARENT_CORE_SIG)

    # ── CHANNEL A: Substitution-topology novelty (Hamming-based) ──
    # A1: distance to parent (unedited baseline = "none")
    st_dist_parent=subst_topo_novelty(edit_sig, "none")
    # A2: distance to nearest REAL seed-family topo signature
    st_dist_seed=st_dist_parent  # fallback
    if sc.topo_sigs:
        dists=[subst_topo_novelty(edit_sig,s) for s in sc.topo_sigs if s]
        if dists: st_dist_seed=min(dists)
    # A3: distance to nearest already-accepted topology
    st_dist_seen=st_dist_parent
    if seen_sigs:
        dists=[subst_topo_novelty(edit_sig,s) for s in seen_sigs[-200:]]
        if dists: st_dist_seen=min(dists)
    # Combined subst-topo novelty
    st_nov=(0.4*st_dist_parent + 0.35*st_dist_seed + 0.25*st_dist_seen)

    # ── CHANNEL B: Core-topology novelty (descriptor-based) ──
    ct_dist_parent=0.0
    if cand_ctd and parent_ctd:
        ct_dist_parent=core_topo_distance(cand_ctd,parent_ctd)
    ct_dist_seed=0.0
    if cand_ctd and sc.core_topos:
        dists=[core_topo_distance(cand_ctd,sctd) for sctd in sc.core_topos if sctd]
        if dists: ct_dist_seed=min(dists)
    # Bounded: reward small family-consistent changes, penalise large drift
    ct_nov=_gband(ct_dist_parent, 0.15, 0.10)

    # Symmetry pattern + edit depth
    sp_sig=sym_pattern_sig(edit_sig)
    sp_nov={"sym_preserving":0.3,"sym_breaking":0.7,"mixed":0.5,"no_edit":0.0}.get(sp_sig,0.0)
    v=_subst_topo_vec(edit_sig)
    ed_nov=min(1.0, len(v)*0.3) if v else 0.0

    # ── Combined novelty (both channels) ──
    combined=(0.10*nid+0.15*ntwb+0.08*ntcb+0.12*npcb+
              0.18*st_nov+0.10*ct_nov+0.10*sp_nov+0.07*ed_nov+
              0.05*min(1.0,(1.0-pw)*3)+0.05*min(ct_dist_seed*2,1.0))
    # Seed-family cluster assignment
    clust_id, clust_dist = _nearest_cluster(edit_sig, sc)
    return {"novelty_identity":nid,"novelty_train_whole":ntwb,"novelty_train_core":ntcb,
            "novelty_parent_core":npcb,
            # Explainable channels (Part 2)
            "novelty_subst_parent":st_dist_parent,
            "novelty_subst_family":st_dist_seed,
            "novelty_subst_shortlist":st_dist_seen,
            "novelty_core_parent":ct_dist_parent,
            "novelty_core_family":ct_dist_seed,
            "novelty_symmetry":sp_nov,
            "novelty_edit_depth":ed_nov,
            "subst_topo_nov":st_nov,"core_topo_nov":ct_nov,
            "sym_pattern_nov":sp_nov,"novelty_score":combined,
            "nearest_train_tanimoto_whole":mtw,"nearest_train_tanimoto_core":mtc,
            "nearest_seed_tanimoto_whole":msw,"nearest_seed_tanimoto_core":msc,
            "parent_tanimoto_whole":pw,"parent_tanimoto_core":pc,
            "subst_topo_sig":edit_sig,"sym_pattern_sig":sp_sig,
            "subst_topo_dist_parent":st_dist_parent,
            "subst_topo_dist_seed_family":st_dist_seed,
            "subst_topo_dist_shortlist":st_dist_seen,
            "core_topo_dist_parent":ct_dist_parent,
            "core_topo_dist_seed_family":ct_dist_seed,
            "seed_family_cluster_id":clust_id,
            "seed_family_cluster_distance":clust_dist}

# ═══════════════════════════════════════════════════════════════════
#  TRUST REGIONS (Part E, family-conditioned)
# ═══════════════════════════════════════════════════════════════════
def _trust_parent(pw,pc,scaff,cfv,extrapolate=False,extrap_floor=0.0):
    """Family-conditioned parent trust (v14).

    BN-MR is strictest (0.75); BO-MR 0.72; CO-MR 0.70; NO-MR 0.70.
    Heavy-atom enhancers (SE, TE) and phosphine chalcogenides (PO, PS,
    PSE) are more permissive (0.60–0.65) because (a) the HOMO/LUMO
    pattern is dominated by the heavy-atom local lone-pair / σ*-PO
    motif which is *not* destroyed by peripheral edits, and (b) the
    SOC budget is so large that small electronic perturbations leave
    k_RISC essentially unchanged.
    """
    mc=MIN_CORE_SIM_PARENT
    if scaff==SF.BN:           mc=0.75
    elif scaff==SF.BO:         mc=0.72
    elif scaff==SF.CO:         mc=0.70
    elif scaff==SF.NO:         mc=0.70
    elif scaff==SF.SE:         mc=0.65
    elif scaff==SF.TE:         mc=0.60
    elif scaff in (SF.PO,SF.PS,SF.PSE): mc=0.65
    if not cfv: return True,0.6
    # Near-duplicate of the parent is ALWAYS rejected (not novel) — this gate is
    # never relaxed, even in extrapolation mode.
    if pw>MAX_WHOLE_SIM_PARENT: return False,0.0
    # Core dissimilar to the parent. Normally a hard reject; under extrapolation
    # mode (v23) the candidate is a deliberately out-of-domain design (e.g. a
    # fused-core assembled ladder, whose multi-unit core has low Tanimoto to the
    # single-unit parent), so keep it at a small floor trust instead of zeroing.
    if pc<mc:
        if extrapolate: return True,float(extrap_floor)
        return False,0.0
    p=1.0
    if pw>0.98: p*=0.3
    elif pw>0.95: p*=0.6
    return True,p
def _trust_train(tw,tc,cfv,extrapolate=False,extrap_floor=0.0):
    # Core dissimilar to every training molecule: hard reject normally; under
    # extrapolation mode keep at a small floor trust (out-of-corpus by intent).
    if tc<MIN_CORE_SIM_TRAIN and cfv:
        if extrapolate: return True,float(extrap_floor)
        return False,0.0
    p=1.0
    if tw>MAX_WHOLE_SIM_TRAIN: p*=0.3
    if cfv and tc<0.70: p*=0.7
    return True,p

# ═══════════════════════════════════════════════════════════════════
#  PART 6: IMPROVED PAIRWISE EDIT COMPATIBILITY
# ═══════════════════════════════════════════════════════════════════
def _on_same_ring(mol,i,j):
    ri=mol.GetRingInfo()
    for r in ri.AtomRings():
        if i in r and j in r: return True
    return False

def _path_through_frontier(mol,i,j,roles):
    """Check if shortest path between i,j traverses HOMO/LUMO/OVERLAP atoms."""
    # RDKit's GetShortestPath asserts aid1 != aid2 (hard C++ invariant that
    # aborts the process, not a catchable Python error). Identical endpoints
    # have an empty interior path anyway, so short-circuit.
    if i==j: return False
    path=Chem.rdmolops.GetShortestPath(mol,i,j)
    for k in path[1:-1]:
        if roles.get(k,SR.FORBIDDEN) in (SR.HOMO,SR.LUMO,SR.OVERLAP):
            return True
    return False

def edits_ok(mol,edits,roles,scaff):
    """Scaffold-conditional pairwise edit compatibility.

    Edit-tag conventions:
      'aza:<src>><dst>'   — single aromatic-CH → heteroatom substitution
                            (e.g. 'aza:C>N', 'aza:S>Se'). v17 (#48): the
                            directional suffix is tracked so the novelty
                            signature distinguishes substitution direction
                            (C↔N, S↔Se↔Te) instead of collapsing all atom
                            swaps into one tag. `edits_ok` only cares
                            about the category prefix (extracted with
                            `_edit_cat`).
      'diaza:<src>>N'     — symmetry-paired aza substitution; the pair was
                            pre-vetted by `_SC.dz_p` (built only from
                            canonical-rank symmetry groups), so the
                            path-through-frontier check is bypassed for
                            diaza-vs-diaza pairs (the symmetric
                            perturbation cancels at the frontier by
                            construction; without this relaxation the
                            diaza branch is dead code — verified in v17
                            review).
    """
    if len(edits)<=1: return True
    # BN-MR: strictest — reject any multi-edit touching frontier-sensitive sites
    min_dist = 3 if scaff==SF.BN else 2
    for i in range(len(edits)):
        for j in range(i+1,len(edits)):
            ai,ti=edits[i]; aj,tj=edits[j]
            # Two edits targeting the SAME atom index are degenerate (a site
            # cannot be substituted twice). Reject outright — this also keeps
            # GetShortestPath(mol, a, a) in the frontier-path checks below from
            # tripping RDKit's `aid1 != aid2` invariant and aborting the worker
            # (observed with --enable_annulation, which renumbers/adds atoms).
            if ai==aj: return False
            # v17 (#48): collapse directional aza/diaza tags to their
            # category for compatibility checks.
            ci=_edit_cat(ti); cj=_edit_cat(tj)
            ri=roles.get(ai,SR.FORBIDDEN); rj=roles.get(aj,SR.FORBIDDEN)
            if ri==SR.OVERLAP or rj==SR.OVERLAP: return False
            d=_gdist(mol,ai,{aj})
            # BN-MR: reject any multi-edit involving HOMO/LUMO sites
            if scaff==SF.BN and (ri in (SR.HOMO,SR.LUMO) or rj in (SR.HOMO,SR.LUMO)):
                return False
            # Bulky near bulky
            if ci in ('tBu','CH3') and cj in ('tBu','CH3') and d<min_dist: return False
            # diaza+diaza: symmetry-paired, frontier-perturbation cancels.
            # Only the same-ring check is enforced.
            if ci=='diaza' and cj=='diaza':
                if _on_same_ring(mol,ai,aj): return False
                if scaff==SF.CO and d<4: return False
                continue
            # aza+aza: always check ring-sharing and frontier path
            if ci=='aza' and cj=='aza':
                if _on_same_ring(mol,ai,aj): return False
                if _path_through_frontier(mol,ai,aj,roles): return False
                # CARBONYL-MR: extra restriction on aza pairs
                if scaff==SF.CO and d<4: return False
            # F+aza on sensitive segment
            if ('aza' in (ci,cj)) and ('F' in (ci,cj)):
                if _path_through_frontier(mol,ai,aj,roles): return False
            # General minimum distance
            if d<min_dist and ci!=cj: return False
    return True

# ═══════════════════════════════════════════════════════════════════
#  HARD FILTER + MR QUALITY (preserved)
# ═══════════════════════════════════════════════════════════════════
def _hard_filter(mol,aa,sascore_max=None,enable_sa=True,enable_retro=True,
                 enable_charge_radical=True):
    """Hard MR-TADF filter (v16: charge/radical/SA/retrosynthesis gates).

    Accept if at least one MR-defining motif is present:
      - aromatic boron (BN/BO-MR), OR
      - aromatic carbonyl (CO-MR), OR
      - aromatic Se (SE-MR), OR
      - aromatic Te (TE-MR), OR
      - tetracoordinate P=X with X∈{O,S,Se} (P-chalcogenide MR).
    AND the molecule has at least one N/O/S/Se/Te heteroatom anywhere
    (donor pool), and meets ring/heavy-atom/rotatable-bond bounds.

    v16 additions (in evaluation order, cheapest first):
      - charge/radical/open-shell gate (atom & molecule);
      - retrosynthesis-feasibility heuristic (SMARTS + macrocycle +
        excessive-heteroatom-diversity rejection);
      - corpus-relative accessibility gate (Ertl-Schuffenhauer-INSPIRED
        local fragment-frequency + complexity heuristic; not canonical
        SAscore — see SAScorer docstring).

    Rotatable-bond cap is relaxed for molecules carrying a grafted
    auxiliary donor (Cz, DPA, etc.), which inherently add 1–2 rotatable
    bonds at the donor–core junction.
    """
    if mol is None: return False
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in aa: return False
    # ── v16 charge / radical / open-shell gate ────────────────────────
    if enable_charge_radical and _has_charge_or_radical(mol): return False
    # Classic MR motif: aromatic boron, aromatic carbonyl, aromatic Se/Te, or a
    # tetracoordinate P=chalcogenide.
    has_classic_mr_motif=(mol.HasSubstructMatch(_BP) or mol.HasSubstructMatch(_CP)
                          or mol.HasSubstructMatch(_SeP) or mol.HasSubstructMatch(_TeP)
                          or mol.HasSubstructMatch(_PXP))
    # v23 fix: boron-free N-PAH MR-like cores (indolocarbazole / aza-acene red
    # cores) are admitted ONLY when they satisfy the STRICTER N-PAH motif test
    # `_is_npah_red_core` (carbazole/indolocarbazole-like pyrrolic N, or an
    # N–π–N / aza-acene arrangement) on a sizeable fused core — NOT merely
    # because the molecule contains ≥2 aromatic ring nitrogens (which would let
    # generic aza-PAHs through). This keeps `_hard_filter` scientifically
    # consistent with `_classify`'s SF.N_PAH admission.
    has_npah_mr_motif=False
    if not has_classic_mr_motif:
        _npah_core=_get_core(mol)
        has_npah_mr_motif=bool(_npah_core and len(_npah_core)>=12
                               and _is_npah_red_core(mol,_npah_core))
    has_mr_motif=has_classic_mr_motif or has_npah_mr_motif
    if not has_mr_motif: return False
    if not mol.HasSubstructMatch(_HP): return False
    if rdMolDescriptors.CalcNumAromaticRings(mol)<MIN_AROMATIC_RINGS: return False
    nh=mol.GetNumHeavyAtoms()
    if nh<HEAVY_ATOM_RANGE[0] or nh>HEAVY_ATOM_RANGE[1]: return False
    # Donor-graft aware rotatable-bond cap: grafted Cz/DPA contributes one
    # rotatable C–N bond. We accept up to MAX_ROTATABLE_BONDS + n_graft.
    nrot=Descriptors.NumRotatableBonds(mol)
    n_aux=len(mol.GetSubstructMatches(_CZ_PAT)) if _CZ_PAT else 0
    if nrot>MAX_ROTATABLE_BONDS+min(n_aux,3): return False
    c=_get_core(mol)
    if len(c)<6: return False
    # ── v16 retrosynthesis feasibility ────────────────────────────────
    if enable_retro and _retro_unfeasible(mol): return False
    # ── v16 SAscore (last because it is the most expensive) ──────────
    if enable_sa and _GLOBAL_SASCORER._fitted:
        cap=sascore_max if sascore_max is not None else SASCORE_MAX
        try:
            if _GLOBAL_SASCORER.score(mol)>cap: return False
        except Exception:
            return False
    return True

def _mr_quality(mol):
    """Heuristic structural quality score for MR-TADF candidates.

    Rewards:
      - large fused π-core (≥12 atoms ideal)
      - donor + acceptor co-presence (HOMO/LUMO complementarity)
      - planar (low sp3 fraction), rigid (no bi-aryl single bond in core)
      - canonical-rank symmetry (rewards symmetric MR cores)

    Note: Se's heavy-atom enhancement of SOC is *not* rewarded structurally
    here — it propagates physically through the predicted SOC values into
    the TADF figure-of-merit. Including it twice would double-count.
    """
    s=1.0; core=_get_core(mol)
    if len(core)<8: s*=0.3
    elif len(core)<12: s*=0.7
    hd=any(mol.GetAtomWithIdx(i).GetAtomicNum() in (7,8,16,34) for i in core)
    ha=any(mol.GetAtomWithIdx(i).GetAtomicNum()==5 for i in core)
    if not ha:
        cp=Chem.MolFromSmarts("[#6X3](=[OX1])")
        if mol.HasSubstructMatch(cp):
            for m in mol.GetSubstructMatches(cp):
                if m[0] in core: ha=True; break
    # If still no acceptor, treat aromatic Se in core as a weak acceptor
    # surrogate (Se 4p* low-lying LUMO contribution).
    if not ha and any(mol.GetAtomWithIdx(i).GetAtomicNum()==34 for i in core):
        ha=True
    if not (hd and ha): s*=0.5
    f=rdMolDescriptors.CalcFractionCSP3(mol)
    if f>0.35: s*=0.6
    elif f>0.25: s*=0.85
    for b in mol.GetBonds():
        a1,a2=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if a1 in core and a2 in core and not b.IsInRing() and b.GetBondTypeAsDouble()==1.0:
            s*=0.4; break
    rk=list(Chem.CanonicalRankAtoms(mol,breakTies=False))
    nu=len(set(rk)); sr=1.0-nu/max(len(rk),1); s*=(0.8+0.2*sr)
    return max(0.01,min(1.0,s))

# AD scorer
class ADScorer:
    """Applicability-domain scorer (descriptor + fingerprint + uncertainty).

    v17 bug fix: the median nearest-neighbour distance is now computed
    against the SECOND-closest training point (excluding self), not the
    first. v16 fit `n_neighbors=1` and queried the training set against
    itself, so every distance was 0, `self.med = 1e-6` (the floor), and
    every candidate's normalised distance `nd = d/med` exploded to
    O(10⁶). The resulting `exp(-AD_ALPHA * nd)` factor was always 0,
    collapsing AD_score to 0 for every candidate and silently disabling
    the AD gate downstream (verified in v17 review test C-18).
    """
    def __init__(self,Xs,tc):
        n=len(Xs)
        # n_neighbors=2 so we can read the second-closest distance for
        # each training point (the first column is always self-distance=0).
        # When n_train < 2 we fall back to n_neighbors=1 — med is then a
        # sentinel and AD scores will be uncalibrated, but the pipeline
        # still runs without crashing.
        k_fit = 2 if n >= 2 else 1
        self.nn=NearestNeighbors(n_neighbors=k_fit,metric='euclidean')
        self.nn.fit(Xs)
        d,_=self.nn.kneighbors(Xs)
        if d.shape[1] >= 2:
            # d[:,1] is the distance to the true nearest non-self training pt.
            self.med=max(np.median(d[:,1]),1e-6)
        else:
            # 1-sample training: no meaningful median; use a sentinel so
            # AD scores degrade gracefully (rather than divide by ~0).
            self.med=1.0
        self.tc=tc
    def score(self,xr,wfp,cfp,cfv,unc,unc_ref=AD_UNC_REF_EV):
        # Query mode: candidate is NOT in training, so n_neighbors=1 gives
        # the true nearest training point.
        # `unc` is the predictive σ in eV (internal unit) — callers convert
        # from --energy_units first — so AD_UNC_REF_EV (0.10 eV) keeps this
        # term invariant to the declared energy unit (review fix 2).
        d,_=self.nn.kneighbors(xr.reshape(1,-1), n_neighbors=1)
        nd=d[0,0]/self.med; fd=1.0-_maxtc(wfp,self.tc.wfps)
        cd=1.0-_maxtc(cfp,self.tc.cfps) if cfv else fd
        nu=unc/max(float(unc_ref),1e-12)
        return float(np.clip(np.exp(-AD_ALPHA*nd)*np.exp(-AD_BETA*fd)*np.exp(-AD_GAMMA*cd)*np.exp(-AD_DELTA*nu),0,1))

# ═══════════════════════════════════════════════════════════════════
#  v13 — UNIT CONVERSION & TADF FIGURE-OF-MERIT
# ═══════════════════════════════════════════════════════════════════
def to_eV(x, src_unit):
    """Convert energy from src_unit → eV (the internal unit)."""
    if src_unit not in _EV_FROM:
        raise ValueError(f"Unknown energy unit '{src_unit}'. Allowed: {list(_EV_FROM)}")
    return float(x)*_EV_FROM[src_unit]

def to_invcm(x, src_unit):
    """Convert SOC from src_unit → cm⁻¹ (the internal unit)."""
    if src_unit not in _SOC_FROM:
        raise ValueError(f"Unknown SOC unit '{src_unit}'. Allowed: {list(_SOC_FROM)}")
    return float(x)*_SOC_FROM[src_unit]

def tadf_figure_of_merit(dEST, soc1, soc2, fosc, dEST_unit="eV", soc_unit="cm-1",
                         include_soc=True,
                         allow_inverted=False, gap_max_eV=DEST_GAP_MAX_EV):
    """Physics-based scalar objective for MR-TADF inverse design.

    v20.1 (Option 1): ``include_soc=False`` DROPS the SOC magnitude term and
    returns the predictable-axes FoM ``log10(fOSC) − 2·log10(ΔE_ST)`` only.
    Use this when the SOC surrogate is not trustworthy out-of-distribution
    (leave-family-out OOF R² ≤ 0 on this corpus, even with the v20 hurdle +
    heavy-pos + empirical-valence-zeta frontier-density proxies): a squared,
    un-predictable SOC term
    would otherwise dominate the ranking with noise. SOC is then deferred to
    the external DFT-validation step (its prediction and base-rate-corrected
    large-SOC screening score are still reported per candidate, they just
    neither drive nor gate the rank).

    Marcus high-T expression for the TADF rate:
        k_TADF ∝ k_r · k_RISC / (k_r + k_nr)
        k_RISC ∝ |H_SOC|² / (ΔE_ST)²    (after activation prefactor cancellation
                                          when ΔE_ST is small relative to k_B T)
        k_r    ∝ f_OSC · ν³  ≈  f_OSC   (constant emission energy assumption)

    Hence:                  k_TADF ∝ f_OSC · |H_SOC|² / (ΔE_ST)²
    In log10 (numerically well-behaved):
        log10(FoM) = log10(fOSC) + 2·log10(SOC_eff/cm⁻¹) − 2·log10(ΔE_ST/eV)

    SOC_eff is taken as max(SOC(T1↔S1), SOC(T2↔S1)) — whichever dominates
    the upconversion channel. Returns log10(FoM); the caller can take 10**x
    if a linear scale is needed.

    Input contract (v20.2, review fix):
      Regimes (controlled by `allow_inverted`):
        DEFAULT (allow_inverted=False) — non-inverted MR-TADF regime. ΔE_ST is
          PHYSICALLY required to satisfy 0 ≤ ΔE_ST ≤ gap_max_eV. Inputs
          outside this window (e.g. negative gap from a noisy prediction,
          or gap > 0.5 eV outside the TADF design range) are INFEASIBLE
          and return FoM = -inf (worst possible) — they are NOT silently
          clamped to a tiny positive value as in v20.1, because such a
          clamp would assign the BEST possible gap contribution
          (-2·log10(1e-6) = +12) to a wrong prediction, giving uncertain
          candidates a free upside that has no physical basis.
        INVERTED-SINGLET (allow_inverted=True) — opt-in. The design target
          is |ΔE_ST| small (possibly negative). The magnitude |ΔE_ST| is used
          in the FoM and must satisfy |ΔE_ST| ≤ gap_max_eV.

          SCIENTIFIC CAVEAT (review R7 — read before interpreting INVEST
          rankings). The FoM formula
              log10(fOSC) − 2·log10(|ΔE_ST|)   [+ 2·log10(SOC_eff) if include_soc]
          was DERIVED from the Marcus / Englman–Jortner high-T expression
          for THERMALLY ACTIVATED RISC, where S1 lies ABOVE T1 and T1→S1
          upconversion has to climb an ΔE_ST > 0 activation barrier. When
          S1 sits BELOW T1 (allow_inverted=True — the inverted-singlet /
          INVEST regime), the underlying photophysics is qualitatively
          DIFFERENT and the Marcus rate expression has no rigorous
          physical justification here:
            • S1 → T1 ISC is now DOWNHILL (spontaneous; no activation
              barrier);
            • T1 → S1 RISC is also DOWNHILL — no exp(−ΔE_ST/kT) Boltzmann
              factor remains;
            • the dominant emission channel is typically PROMPT
              fluorescence from S1 (often equilibrated with T1 via fast
              ISC/RISC), not the delayed fluorescence that defines TADF;
            • the Englman–Jortner Gaussian factor that motivates the
              −2·log10(ΔE_ST) term breaks down at ΔE_ST ≤ 0 — its small-
              gap expansion assumed ΔE_ST > 0 and an Arrhenius prefactor
              that cancels only in that regime.
          Treat the inverted-regime FoM as a HEURISTIC DESIGN METRIC that
          rewards |ΔE_ST| → 0 (closer-to-degenerate) and high f_OSC; do
          NOT interpret its numerical ranking as a predicted TADF rate.
          For rigorous INVEST scoring, replace this with e.g.
          log10(fOSC) · 1[|ΔE_ST| ≤ ε] plus explicit f_OSC and spin-
          mixing diagnostics evaluated outside the pipeline (TD-DFT/
          spin-orbit single points and an INVEST-specific kinetic model).
      SOC ≥ 0, fOSC ≥ 0 always. Negatives are clamped to 0 then floored.
      NaN inputs return -inf so np.argsort / np.argmax remain meaningful.
    """
    # Coerce to ndarray once so scalar/array inputs share the same code
    # path and so np.where / np.isnan work uniformly.
    dEST_a = np.asarray(dEST, dtype=np.float64)
    soc1_a = np.asarray(soc1, dtype=np.float64)
    soc2_a = np.asarray(soc2, dtype=np.float64)
    fosc_a = np.asarray(fosc, dtype=np.float64)

    # dEST in eV (internal unit), with the regime-dependent feasibility window.
    dEST_eV_raw = dEST_a * _EV_FROM[dEST_unit]
    gap_max = float(gap_max_eV)
    # v20.2 review R3 (defense-in-depth): we NaN-propagate infeasible cells
    # through log10 so the FoM is intrinsically NaN at infeasible inputs. A
    # subsequent NaN→-inf normalisation below converts those NaN FoMs to -inf.
    # The explicit `infeas_mask` check at the end is kept as belt-and-suspenders.
    # The pre-v20.2 path used `np.maximum(raw, 1e-6)` which, for a NEGATIVE raw,
    # returned 1e-6 and silently produced the BEST possible gap contribution
    # (-2·log10(1e-6) = +12). If the final mask is ever bypassed by a future
    # refactor, NaN propagation now fails safely instead of resurrecting that
    # silent free upside.
    if allow_inverted:
        # Inverted-singlet design targets the MAGNITUDE of the signed gap.
        # A large negative gap is not equivalent to degeneracy.
        infeas_mask = (np.abs(dEST_eV_raw) > gap_max)
        dEST_eV = np.where(infeas_mask, np.nan,
                            np.maximum(np.abs(dEST_eV_raw), _FOM_FLOOR_DEST))
    else:
        # Non-inverted regime (default): negatives are INFEASIBLE — they are
        # the inverted-singlet regime which requires a different surrogate.
        # NaN-propagate at infeasible cells; explicit mask below converts NaN
        # FoM to -inf as a redundant safeguard.
        infeas_mask = (dEST_eV_raw < 0.0) | (dEST_eV_raw > gap_max)
        dEST_eV = np.where(infeas_mask, np.nan,
                            np.maximum(dEST_eV_raw, _FOM_FLOOR_DEST))
    soc1_cm  = np.clip(soc1_a, 0.0, None) * _SOC_FROM[soc_unit]
    soc2_cm  = np.clip(soc2_a, 0.0, None) * _SOC_FROM[soc_unit]
    soc_eff  = np.maximum(np.maximum(soc1_cm, soc2_cm), _FOM_FLOOR_SOC)
    fosc_cl  = np.maximum(np.clip(fosc_a, 0.0, None),    _FOM_FLOOR_FOSC)

    if include_soc:
        fom = (np.log10(fosc_cl)
               + 2.0*np.log10(soc_eff)
               - 2.0*np.log10(dEST_eV))
    else:
        # Predictable axes only — SOC magnitude dropped (see docstring).
        fom = (np.log10(fosc_cl)
               - 2.0*np.log10(dEST_eV))

    # Replace NaN FoM (from any NaN input OR the R3 infeasibility NaN-propagation
    # above) with -inf so downstream sort/argmax behave sensibly (rank as worst
    # possible). When SOC is excluded, a NaN SOC must NOT poison the predictable
    # FoM. We OR-in `np.isnan(fom)` so infeasibility-induced NaNs are caught even
    # if the explicit `infeas_mask` step below is ever bypassed (R3 defense-in-
    # depth).
    fom_a = np.asarray(fom)
    if include_soc:
        nan_mask = (np.isnan(dEST_a) | np.isnan(soc1_a)
                    | np.isnan(soc2_a) | np.isnan(fosc_a) | np.isnan(fom_a))
    else:
        nan_mask = (np.isnan(dEST_a) | np.isnan(fosc_a) | np.isnan(fom_a))
    if nan_mask.any() if hasattr(nan_mask, "any") else nan_mask:
        fom = np.where(nan_mask, -np.inf, fom)
    # v20.2 review fix: regime-feasibility mask — gap outside [0, gap_max_eV]
    # (or [-gap_max_eV, gap_max_eV] when allow_inverted) → -inf FoM. This replaces
    # the v20.1 behaviour where a negative gap was clamped+floored to 1 µeV
    # and silently received the BEST possible gap contribution (+12 to FoM).
    if hasattr(infeas_mask, "any") and infeas_mask.any():
        fom = np.where(infeas_mask, -np.inf, fom)
    elif np.ndim(infeas_mask) == 0 and bool(infeas_mask):
        fom = -np.inf
    return fom

# ═══════════════════════════════════════════════════════════════════
#  v13 — CONFORMAL σ CALIBRATION
# ═══════════════════════════════════════════════════════════════════
def _conformal_quantile(z, coverage):
    """Finite-sample split-conformal quantile of nonconformity scores `z`.

    Split conformal calibrates the band to the EXACT ORDER STATISTIC
    s_(k), k = ⌈(n+1)·coverage⌉ — the k-th smallest of the n calibration
    scores. That +1 is what carries the finite-sample marginal guarantee
    P(|y-μ| ≤ κσ) ≥ coverage for an exchangeable new point; plain
    np.quantile(z, coverage) drops it and slightly UNDER-covers for small n.

    We index the sorted scores directly rather than calling np.quantile, whose
    default LINEAR interpolation returns a value *between* order statistics and
    so under-shoots the formal threshold (e.g. n=10, coverage=0.8 ⇒ k=⌈8.8⌉=9,
    the required s_(9)=9.0 for scores 1..10, whereas np.quantile at the inflated
    level 0.88 interpolates to 8.92). When k > n no finite score attains the
    requested guarantee; the formally correct split-conformal interval is
    unbounded, so κ is +infinity.

    The guarantee is *marginal* and assumes exchangeability between calibration
    and an unselected future point. It does NOT formally cover adaptively
    generated candidates, top-ranked/selected candidates, distribution shift,
    or scaffold families unseen at calibration.
    """
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    n = z.size
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1.0) * float(coverage)))   # 1-indexed conformal rank
    if k > n:
        return float("inf")
    z.sort()
    return float(z[k - 1])                             # exact k-th order statistic


def calibrate_sigma(ens, sc, X_cal, y_cal, target_coverage=0.683, pred_fn=None):
    """Hold-out split-conformal scale factor κ for ensemble σ.

    Solves κ = finite-sample conformal quantile of the nonconformity scores
    |y - μ|/σ at level `target_coverage` (see `_conformal_quantile`). With κ
    applied as σ_calib = κ·σ, the band μ ± σ_calib has marginal coverage
    ≳ target_coverage on EXCHANGEABLE held-out points, so the Gaussian factor
    Φ((c - μ)/σ_calib) in constraint-EI is *approximately* calibrated rather
    than a raw ensemble-spread heuristic. Two caveats keep this honest:
      • the Φ(...) shape still assumes roughly Gaussian residuals — κ fixes the
        scale (coverage), not the distributional form;
      • the coverage guarantee is marginal for an unselected exchangeable
        future point. Adaptive generation/ranking, distribution shift, and
        scaffold families absent at calibration make Φ(...) heuristic rather
        than formally covered. Per-family κ can diagnose local support but
        does not repair post-selection coverage.

    The (μ, σ) are obtained through `pred_fn` (defaults to the bagged-XGB
    `pred_unc`) so this is polymorphic across every supported surrogate —
    bagged XGB (list of models), GPR (GPEnsemble), and StackedEnsemble.
    The previous version iterated `for m in ens`, which assumed a bag/list
    and raised TypeError under `--enable_stacking` (StackedEnsemble is not
    iterable) and produced wrong σ under `--use_gpr`.
    """
    if pred_fn is None: pred_fn = pred_unc
    mu, sig = pred_fn(ens, sc, X_cal)
    sig = np.maximum(sig, 1e-8)
    z = np.abs(np.asarray(y_cal) - mu) / sig
    if len(z) < 5:
        return 1.0
    return _conformal_quantile(z, target_coverage)

# v20.1 (review fix 3): `pred_unc_calibrated` was REMOVED. It was dead code
# (never called) that hard-coded `for m in ens: m.predict(...)`, assuming a
# bag/list of XGB models — it would have crashed on GPEnsemble / StackedEnsemble
# / Surrogate, the exact bug the v19 polymorphic refactor fixed in
# calibrate_sigma. Conformal scaling now lives entirely in calibrate_sigma
# (κ via pred_fn) + pred_surrogate, which are surrogate-agnostic.

# ═══════════════════════════════════════════════════════════════════
#  v13 — SCAFFOLD-STRATIFIED CV  &  UNCERTAINTY-ERROR CORRELATION
# ═══════════════════════════════════════════════════════════════════
def scaffold_groups(smiles_list):
    """Assign each training SMILES to a scaffold-family group label."""
    groups=[]
    for s in smiles_list:
        m=MolFromSmiles(s) if isinstance(s,str) else None
        groups.append(_classify(m) if m is not None else SF.OT)
    return groups

# ── v18: surrogate-agnostic leave-group-out CV engine ──────────────────
# The leave-family-out / leave-core-out CV used to hard-code a single
# XGBRegressor regardless of --use_gpr / --enable_stacking, so the reported
# generalization did NOT correspond to the model that actually scores
# candidates. These helpers (a) train the SAME surrogate class as deployed,
# (b) fit the scaler on each train fold only (no cross-fold scaler leak),
# (c) pool out-of-fold predictions for an honest aggregate R²/MAE that can
# be plotted, (d) attach a percentile-bootstrap CI, and (e) optionally run a
# y-scramble (label-permutation) baseline.
def make_cv_surrogate(use_gpr, enable_stacking, n_ensemble, mt, stacking_alpha,
                      sample_weight=None):
    """Return (train_fn, pred_fn) matching the DEPLOYED surrogate so CV
    evaluates the model class actually used for scoring. train_fn accepts
    train_fn(X,y,lb,sample_weight=fold_weights), fits on fold-imputed,
    unscaled features (its own scaler), and returns (model, scaler).

    `sample_weight` is accepted for API clarity but full-dataset weights
    must be passed to the CV driver, which subsets them per fold before
    calling the returned train_fn.
    """
    if use_gpr:
        return (lambda Xtr,ytr,lb="",sample_weight=None: train_gpr(Xtr,ytr,lb)), pred_unc_gpr
    if enable_stacking:
        return (lambda Xtr,ytr,lb="",sample_weight=None:
                    train_stacked(Xtr,ytr,n=n_ensemble,lb=lb,mt=mt,
                                  sample_weight=sample_weight,
                                  meta_alpha=stacking_alpha,quiet=True)), pred_unc_stacked
    return (lambda Xtr,ytr,lb="",sample_weight=None:
                train_ens(Xtr,ytr,n=n_ensemble,lb=lb,mt=mt,
                          sample_weight=sample_weight,quiet=True)), pred_unc

def _default_cv_surrogate():
    """Legacy single-XGB (model, scaler) factory + predictor — fallback when
    no deployed-surrogate factory is supplied to the CV routines."""
    def _train(Xtr, ytr, lb="", sample_weight=None):
        sc=StandardScaler(); Xs=sc.fit_transform(Xtr)
        bp=dict(n_estimators=300,max_depth=6,learning_rate=0.05,subsample=0.8,
                colsample_bytree=0.7,reg_alpha=0.1,reg_lambda=1.0,min_child_weight=3,
                tree_method="hist",random_state=SEED,n_jobs=-1)
        m=xgb.XGBRegressor(**bp)
        if sample_weight is not None:
            m.fit(Xs,ytr,sample_weight=np.asarray(sample_weight, dtype=np.float64))
        else:
            m.fit(Xs,ytr)
        return m,sc
    def _pred(model, sc, Xte):
        Xs=sc.transform(Xte); return model.predict(Xs), np.zeros(len(Xte))
    return _train,_pred

class _MedianImputerKeepEmptyCompat:
    """Median imputer that preserves all feature columns.

    Empty-at-fit columns have no train-fold information, so they are filled
    with 0.0 during both fit_transform and transform. That keeps descriptor
    matrices aligned with feature_names/candidate blocks and prevents unseen
    candidate values in unsupported columns from affecting scaled distances.
    """
    def __init__(self):
        try:
            self._imp=SimpleImputer(strategy="median", keep_empty_features=True)
            self._native_keep_empty=True
        except TypeError:
            self._imp=SimpleImputer(strategy="median")
            self._native_keep_empty=False
        self._nonempty_idx=None
        self._n_features=None
        self._empty_mask=None
        self.statistics_=None

    def fit(self, X, y=None):
        X=np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("Median imputer expects a 2-D feature matrix")
        self._n_features=X.shape[1]
        self._empty_mask=np.isnan(X).all(axis=0) if self._n_features else np.array([], dtype=bool)
        self._nonempty_idx=np.where(~self._empty_mask)[0]
        stats=np.zeros(self._n_features, dtype=np.float64)
        if self._native_keep_empty:
            self._imp.fit(X)
            raw_stats=np.asarray(getattr(self._imp, "statistics_", stats), dtype=np.float64)
            if raw_stats.shape[0] == self._n_features:
                stats=raw_stats.copy()
                stats[self._empty_mask]=0.0
        elif len(self._nonempty_idx):
            self._imp.fit(X[:, self._nonempty_idx])
            stats[self._nonempty_idx]=self._imp.statistics_
        self.statistics_=stats
        self.n_features_in_=self._n_features
        return self

    def transform(self, X):
        X=np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("Median imputer expects a 2-D feature matrix")
        if self._n_features is None:
            raise ValueError("Median imputer has not been fitted")
        if X.shape[1] != self._n_features:
            raise ValueError(
                f"Feature count mismatch: got {X.shape[1]}, expected {self._n_features}")
        if self._native_keep_empty:
            out=np.asarray(self._imp.transform(X), dtype=np.float64)
            if out.shape[1] != self._n_features:
                raise ValueError(
                    f"Imputer output shape mismatch: got {out.shape[1]}, "
                    f"expected {self._n_features}")
            if self._empty_mask is not None and self._empty_mask.any():
                out[:, self._empty_mask]=0.0
            return out
        out=np.zeros((X.shape[0], self._n_features), dtype=np.float64)
        if len(self._nonempty_idx):
            out[:, self._nonempty_idx]=self._imp.transform(X[:, self._nonempty_idx])
        return out

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

def _median_imputer():
    """Median imputer that keeps feature dimensions, including all-NaN cols."""
    return _MedianImputerKeepEmptyCompat()

def _cv_impute_train_test(Xtr, Xte):
    """Fit imputation on a CV train fold only, then transform train/test."""
    imp=_median_imputer()
    Xtr_i=imp.fit_transform(Xtr)
    Xte_i=imp.transform(Xte)
    # If a training fold has an all-missing column under older sklearn, avoid
    # passing NaNs onward. This uses no held-out values.
    Xtr_i=np.nan_to_num(Xtr_i, nan=0.0, posinf=0.0, neginf=0.0)
    Xte_i=np.nan_to_num(Xte_i, nan=0.0, posinf=0.0, neginf=0.0)
    return Xtr_i, Xte_i

def _cv_impute_full(X):
    imp=_median_imputer()
    Xi=imp.fit_transform(X)
    return np.nan_to_num(Xi, nan=0.0, posinf=0.0, neginf=0.0)

def _transform_deployment_blocks(raw_blocks, deployment_imputer):
    """Transform a complete raw serving matrix with the deployed imputer."""
    blocks=[np.asarray(b,dtype=np.float64) for b in raw_blocks]
    if not blocks:
        raise ValueError("No feature blocks supplied for deployment transform")
    n=blocks[0].shape[0]
    if any(b.ndim!=2 or b.shape[0]!=n for b in blocks):
        raise ValueError("Deployment feature blocks must be 2-D and row-aligned")
    out=deployment_imputer.transform(np.hstack(blocks))
    return np.nan_to_num(out,nan=0.0,posinf=0.0,neginf=0.0)

# v20.1 (descriptor-health gate): an optional "physics" block can be ENABLED
# yet be scientifically EMPTY — sTDA candidates go all-NaN when xtb4stda/stda
# are missing; xTB/overlap fail for some geometries. Failed rows are median/0-
# imputed to a CONSTANT, which (a) carries no signal and (b) creates a
# train/serve MISMATCH: the model learns the real descriptor in training/CV but
# every candidate gets the same imputed constant at scoring, so the block is
# inert for ranking while CV still looks good. Previously the only signal was a
# quiet INFO `n_ok` line. We now compute the REAL-value fraction per block, warn
# LOUDLY below _DESC_SUCCESS_WARN, record it for metadata, and (with
# --strict_descriptors) abort. Set from --min_descriptor_success in main().
_DESC_SUCCESS_WARN = 0.5
_DESCRIPTOR_HEALTH = {}   # "name|side" -> {side,n_ok,n,frac,ok}
_TRAIN_DESCRIPTOR_PROVENANCE = {}
# v22.x: provenance/stats for the optional external (Mordred+RDKit+PaDEL)
# candidate descriptor path (--use_external_descriptors). Populated by
# build_external_candidate_descriptor_matrix() and surfaced in the run summary.
_EXTERNAL_DESCRIPTOR_INFO = {}
def _block_health(name, out, n_total, side="", record=True):
    """Multi-axis descriptor-block health check.

    A row-OR test (any column finite) alone can overstate health: a 20-column
    block where every row has 1 real value + 19 NaN would score 100%. We now
    track three complementary axes and gate on the WEAKEST so a block with most
    columns failing cannot pass:

      row_frac    : fraction of ROWS with >=1 finite column (row coverage)
      cell_frac   : fraction of finite CELLS across the whole block (overall density)
      col_frac    : fraction of COLUMNS where >=_DESC_SUCCESS_WARN of rows are finite
                    (per-column coverage — guards against most-columns-empty pathology)

    Health gate uses min(row_frac, cell_frac, col_frac). Returns (row_frac, n_ok_rows)
    for backward compatibility with existing call sites.
    """
    out=np.asarray(out)
    finite=np.isfinite(out) if out.size else np.zeros((0,0),dtype=bool)
    n_cols=int(finite.shape[1]) if finite.ndim==2 else 0
    # row coverage (≥1 finite column)
    n_ok=int(finite.any(axis=1).sum()) if finite.size else 0
    row_frac=(n_ok/n_total) if n_total else 0.0
    # overall finite-cell density
    cell_frac=float(finite.mean()) if finite.size else 0.0
    # per-column row coverage; column is "ok" if it carries enough finite rows
    if n_cols and n_total:
        col_cov=finite.sum(axis=0)/n_total                 # (n_cols,) row-fraction per col
        n_cols_ok=int((col_cov >= _DESC_SUCCESS_WARN).sum())
        col_frac=n_cols_ok/n_cols
        col_med=float(np.median(col_cov))
        col_min=float(col_cov.min())
    else:
        n_cols_ok=0; col_frac=0.0; col_med=0.0; col_min=0.0
    gate=min(row_frac, cell_frac, col_frac)
    ok=gate >= _DESC_SUCCESS_WARN
    tag=f"{name} ({side})" if side else name
    if ok:
        log.info("  %s: %d/%d rows = %.0f%% (cells %.0f%%; %d/%d cols >= %.0f%% coverage; "
                 "col cov min/median %.0f%%/%.0f%%)",
                 tag, n_ok, n_total, 100*row_frac, 100*cell_frac,
                 n_cols_ok, n_cols, 100*_DESC_SUCCESS_WARN, 100*col_min, 100*col_med)
    else:
        # Identify the weakest axis so the warning points to the real failure mode.
        weakest=("rows" if row_frac<=cell_frac and row_frac<=col_frac else
                 ("cells" if cell_frac<=col_frac else "columns"))
        log.warning("  [DESCRIPTOR HEALTH] %s: weak on %s — rows %.0f%% (%d/%d), "
                    "cells %.0f%%, cols >=%.0f%% coverage: %d/%d (col cov min/median "
                    "%.0f%%/%.0f%%). Threshold %.0f%%; block has little/no signal%s.",
                    tag, weakest, 100*row_frac, n_ok, n_total, 100*cell_frac,
                    100*_DESC_SUCCESS_WARN, n_cols_ok, n_cols,
                    100*col_min, 100*col_med, 100*_DESC_SUCCESS_WARN,
                    " for candidate ranking" if side=="candidate" else "")
    if record:
        _DESCRIPTOR_HEALTH[f"{name}|{side}" if side else name]={
            "side":side,
            "n_ok":n_ok,"n":int(n_total),
            "row_frac":float(row_frac),
            "cell_frac":float(cell_frac),
            "col_frac":float(col_frac),
            "n_cols":int(n_cols),"n_cols_ok":int(n_cols_ok),
            "col_cov_min":float(col_min),"col_cov_median":float(col_med),
            "gate":float(gate),
            # backward-compat aliases (older readers expect these names)
            "frac":float(row_frac),"ok":bool(ok)}
    return row_frac, n_ok

def _candidate_descriptor_integrity(blocks, n_total, min_fraction=None):
    """Per-candidate integrity gate for enabled optional descriptor blocks.

    Aggregate block health cannot protect an individual failed calculation:
    a candidate with an all-NaN xTB/sTDA/overlap row was previously imputed
    to training medians and ranked as if the calculation had succeeded.
    Require each enabled block to contain both at least one finite value and
    the configured minimum finite-cell fraction for that candidate.
    """
    threshold=float(_DESC_SUCCESS_WARN if min_fraction is None else min_fraction)
    threshold=max(0.0,min(1.0,threshold))
    ok=np.ones(int(n_total),dtype=bool)
    fail_count=np.zeros(int(n_total),dtype=int)
    failed=[[] for _ in range(int(n_total))]
    min_real=np.ones(int(n_total),dtype=np.float64)
    for name, raw in blocks:
        arr=np.asarray(raw,dtype=np.float64)
        if arr.ndim!=2 or arr.shape[0]!=n_total:
            raise ValueError(f"Candidate descriptor block {name!r} is not row-aligned")
        if arr.shape[1]==0:
            frac=np.zeros(n_total,dtype=np.float64)
            row_ok=np.zeros(n_total,dtype=bool)
        else:
            finite=np.isfinite(arr)
            frac=finite.mean(axis=1)
            # all-NaN rows always fail even if the user sets the threshold to 0.
            row_ok=finite.any(axis=1)&(frac>=threshold)
        min_real=np.minimum(min_real,frac)
        bad=~row_ok
        ok&=row_ok
        fail_count+=bad.astype(int)
        for i in np.where(bad)[0]:
            failed[int(i)].append(str(name))
    return {
        "ok":ok,
        "failure_count":fail_count,
        "failed_blocks":np.array([";".join(x) for x in failed],dtype=object),
        "min_real_fraction":min_real,
        "threshold":threshold,
        "n_blocks":len(blocks),
    }

def _grouped_cv_eval(X, y, groups, train_fn, pred_fn, label="",
                     min_test=2, min_train=5, sample_weight=None, baseline=None):
    """Leave-one-group-out CV with the supplied surrogate factory.
    X should preserve raw missingness; each fold fits median imputation on
    its training rows only. Returns (json_safe_report, pooled_oof_true,
    pooled_oof_pred, pooled_oof_sigma).

    baseline : optional (n,) array enabling Δ-LEARNING. When supplied, each
        fold fits the RESIDUAL (y − baseline) and the per-row baseline is added
        back before scoring, so every reported metric (and the pooled OOF
        arrays) is on the ORIGINAL y scale. None → ordinary direct CV
        (fully backward-compatible)."""
    X=np.asarray(X,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    sw=None
    if sample_weight is not None:
        sw=np.asarray(sample_weight, dtype=np.float64)
        if sw.ndim != 1 or sw.shape[0] != len(y):
            raise ValueError(
                f"_grouped_cv_eval({label}): sample_weight has shape "
                f"{sw.shape}, expected ({len(y)},)")
    base=None
    if baseline is not None:
        base=np.asarray(baseline, dtype=np.float64)
        if base.ndim != 1 or base.shape[0] != len(y):
            raise ValueError(
                f"_grouped_cv_eval({label}): baseline has shape "
                f"{base.shape}, expected ({len(y)},)")
    # Δ-learning baseline (if any) is imputed FOLD-LOCALLY inside the loop below
    # (train-fold median only), so a missing sTDA baseline never leaks the full-
    # dataset distribution into the held-out fold. `base` may contain NaN.
    uniq=sorted(set(groups)); per={}; oof_t=[]; oof_p=[]; oof_s=[]; oof_g=[]; group_maes=[]
    skipped=[]
    for g in uniq:
        tr=[i for i,gg in enumerate(groups) if gg!=g]
        te=[i for i,gg in enumerate(groups) if gg==g]
        if len(te)<min_test or len(tr)<min_train:
            skipped.append({"group":str(g),"n_in_group":int(len(te)),
                            "reason":("test<%d"%min_test if len(te)<min_test
                                      else "train<%d"%min_train)})
            continue
        Xtr_i,Xte_i=_cv_impute_train_test(X[tr], X[te])
        if base is not None:
            b_tr=base[tr].astype(np.float64).copy()
            b_te=base[te].astype(np.float64).copy()
            bmed=np.nanmedian(b_tr)
            if not np.isfinite(bmed): bmed=0.0
            b_tr[~np.isfinite(b_tr)]=bmed       # fill from TRAIN fold only (no leak)
            b_te[~np.isfinite(b_te)]=bmed
            yfit_tr=y[tr]-b_tr                   # Δ-learning residual, this fold
        else:
            b_te=None; yfit_tr=y[tr]
        if sw is not None:
            model,sc=train_fn(Xtr_i, yfit_tr, label, sample_weight=sw[tr])
        else:
            model,sc=train_fn(Xtr_i, yfit_tr, label)
        mu,sig=pred_fn(model, sc, Xte_i)
        mu=np.asarray(mu,dtype=np.float64)
        if base is not None:
            mu = mu + b_te              # add the fold-imputed baseline back → predicts y
        sig=np.asarray(sig,dtype=np.float64)
        if sig.ndim == 0:
            sig=np.full(len(te), float(sig), dtype=np.float64)
        elif sig.shape[0] != len(te):
            sig=np.full(len(te), np.nan, dtype=np.float64)
        mae=float(mean_absolute_error(y[te], mu))
        per[str(g)]={"n_test":int(len(te)),"MAE":mae}
        group_maes.append(mae)
        oof_t.extend(y[te].tolist()); oof_p.extend(mu.tolist()); oof_s.extend(sig.tolist())
        oof_g.extend([str(g)]*len(te))     # per-row group id for the clustered bootstrap
    oof_t=np.asarray(oof_t); oof_p=np.asarray(oof_p); oof_s=np.asarray(oof_s)
    n_rows_eval=int(len(oof_t)); n_rows_total=int(len(y))
    # Loud, explicit disclosure that the pooled-OOF headline metrics cover only
    # the EVALUABLE groups/rows — small groups (test<min_test) and folds with too
    # little training data (train<min_train) are excluded, never silently.
    if skipped:
        log.warning("  CV[%s]: %d group(s) / %d row(s) excluded from OOF as too small "
                    "(min_test=%d, min_train=%d) — headline OOF metrics cover only %d/%d "
                    "groups, %d/%d rows. Excluded: %s", label, len(skipped),
                    n_rows_total-n_rows_eval, min_test, min_train,
                    len(group_maes), len(uniq), n_rows_eval, n_rows_total,
                    ", ".join("%s(n=%d)"%(s["group"],s["n_in_group"]) for s in skipped[:6])
                    + (" …" if len(skipped)>6 else ""))
    rep={"per_group":per,
         "macro_MAE":(float(np.mean(group_maes)) if group_maes else None),
         "n_groups_evaluated":len(group_maes),"n_total_groups":len(uniq),
         "n_groups_skipped":len(skipped),"skipped_groups":skipped,
         "n_rows_evaluated":n_rows_eval,"n_rows_total":n_rows_total,
         "oof_coverage_frac":(n_rows_eval/n_rows_total if n_rows_total else None),
         "coverage_note":("headline OOF metrics cover %d/%d groups and %d/%d rows; "
                          "%d group(s)/%d row(s) excluded as too small "
                          "(min_test=%d, min_train=%d)" % (
                              len(group_maes), len(uniq), n_rows_eval, n_rows_total,
                              len(skipped), n_rows_total-n_rows_eval,
                              min_test, min_train)),
         "oof_n":int(len(oof_t)),
         "oof_MAE":(float(mean_absolute_error(oof_t,oof_p)) if len(oof_t)>=1 else None),
         "oof_R2":(float(r2_score(oof_t,oof_p)) if len(oof_t)>=3 and np.var(oof_t)>0 else None),
         "oof_sigma_mean":(float(np.nanmean(oof_s)) if len(oof_s) else None),
         "oof_sigma_median":(float(np.nanmedian(oof_s)) if len(oof_s) else None),
         "_oof_groups":oof_g}      # popped by callers before serialization
    return rep, oof_t, oof_p, oof_s

def _bootstrap_metric_ci(y_true, y_pred, B=1000, seed=SEED, groups=None):
    """Percentile bootstrap CI for pooled OOF MAE and R².

    groups : optional per-row group labels (scaffold family / Murcko core),
        aligned with y_true/y_pred. When supplied with >=2 distinct values a
        CLUSTERED (block) bootstrap is used: whole GROUPS are resampled with
        replacement and their rows pooled, so the within-family error
        correlation is preserved. A plain row bootstrap (groups=None) treats
        OOF rows as i.i.d. and produces CIs that are too NARROW for grouped CV,
        because predictions from the same left-out family share a training set
        and a systematic error. For leave-family-/leave-core-out CV the
        clustered CI is the honest one to report; the effective sample size is
        the number of GROUPS, not rows, so the interval is correctly wider.
        Falls back to row resampling when groups is None or has <2 distinct
        values. None entries when too few points (<5).
    """
    y_true=np.asarray(y_true,dtype=float); y_pred=np.asarray(y_pred,dtype=float)
    n=len(y_true)
    if n<5:
        return {"MAE":{"point":None,"lo":None,"hi":None},
                "R2":{"point":None,"lo":None,"hi":None},
                "B":0,"n":int(n),"method":"none","n_resample_units":0}
    rng=np.random.RandomState(seed); maes=np.empty(B); r2s=np.empty(B)
    rows_by_unit=None; method="row"; n_units=n
    if groups is not None and len(groups)==n:
        gl=np.asarray([str(x) for x in groups])
        uniq=np.unique(gl)
        if len(uniq)>=2:
            rows_by_unit=[np.where(gl==u)[0] for u in uniq]
            method="clustered"; n_units=len(uniq)
    for b in range(B):
        if rows_by_unit is None:
            idx=rng.randint(0,n,n)                       # i.i.d. rows
        else:
            pick=rng.randint(0,n_units,n_units)          # resample whole groups
            idx=np.concatenate([rows_by_unit[k] for k in pick])
        yt=y_true[idx]; yp=y_pred[idx]
        maes[b]=mean_absolute_error(yt,yp)
        r2s[b]=r2_score(yt,yp) if np.var(yt)>0 else np.nan
    def _ci(a):
        a=a[~np.isnan(a)]
        return (None,None) if len(a)==0 else (float(np.percentile(a,2.5)),
                                              float(np.percentile(a,97.5)))
    mlo,mhi=_ci(maes); rlo,rhi=_ci(r2s)
    return {"MAE":{"point":float(mean_absolute_error(y_true,y_pred)),"lo":mlo,"hi":mhi},
            "R2":{"point":(float(r2_score(y_true,y_pred)) if np.var(y_true)>0 else None),
                  "lo":rlo,"hi":rhi},"B":int(B),"n":int(n),
            "method":method,"n_resample_units":int(n_units)}

def _y_scramble_cv(X, y, groups, train_fn, pred_fn, label="",
                   min_test=2, min_train=5, n_perm=1, seed=SEED,
                   sample_weight=None):
    """Label-permutation (y-scramble) baseline: shuffle y and rerun the SAME
    leave-group-out CV. A model with real signal should clearly beat this
    (scrambled OOF R² should sit near/below 0)."""
    if n_perm<=0: return None
    rng=np.random.RandomState(seed); r2s=[]; maes=[]
    for _ in range(n_perm):
        yp=np.array(y,dtype=np.float64); rng.shuffle(yp)
        rep,_,_,_=_grouped_cv_eval(X,yp,groups,train_fn,pred_fn,label=label,
                                   min_test=min_test,min_train=min_train,
                                   sample_weight=sample_weight)
        if rep["oof_R2"] is not None: r2s.append(rep["oof_R2"])
        if rep["oof_MAE"] is not None: maes.append(rep["oof_MAE"])
    return {"n_perm":int(n_perm),
            "scrambled_R2_mean":(float(np.mean(r2s)) if r2s else None),
            "scrambled_R2_max":(float(np.max(r2s)) if r2s else None),
            "scrambled_MAE_mean":(float(np.mean(maes)) if maes else None),
            "scrambled_R2_values":[float(v) for v in r2s]}

def scaffold_stratified_cv(X, y, smiles_list, label="", train_fn=None, pred_fn=None,
                           min_test=2, min_train=5, n_yscramble=0, bootstrap_B=1000,
                           sample_weight=None):
    """Leave-scaffold-family-out CV with the DEPLOYED surrogate.

    Honest family-transfer estimate. Returns (report, oof_true, oof_pred, oof_sigma):
    `report` keeps the legacy `per_family` / `macro_MAE` keys and adds pooled
    out-of-fold MAE & R², a bootstrap CI, and (if n_yscramble>0) a label-
    permutation baseline. The pooled OOF arrays let the caller draw the
    headline parity plot from out-of-fold (not in-sample) predictions.
    """
    if train_fn is None or pred_fn is None:
        train_fn, pred_fn = _default_cv_surrogate()
    groups=scaffold_groups(smiles_list)
    rep, ot, op, osig = _grouped_cv_eval(X,y,groups,train_fn,pred_fn,label=label,
                                         min_test=min_test,min_train=min_train,
                                         sample_weight=sample_weight)
    rep["per_family"]=rep.pop("per_group")  # legacy key
    rep["sample_weighted_training"]=bool(sample_weight is not None)
    # Clustered (block) bootstrap over families — honest CI for grouped CV.
    rep["bootstrap_CI"]=_bootstrap_metric_ci(ot,op,B=bootstrap_B,
                                             groups=rep.pop("_oof_groups",None))
    if n_yscramble>0:
        rep["y_scramble"]=_y_scramble_cv(X,y,groups,train_fn,pred_fn,label=label,
                                         min_test=min_test,min_train=min_train,
                                         n_perm=n_yscramble,
                                         sample_weight=sample_weight)
    if rep["oof_R2"] is not None:
        _ci=rep["bootstrap_CI"].get("R2",{})
        log.info("    [%s] leave-family-out: OOF R²=%.3f  MAE=%.4f  "
                 "(macro-MAE=%.4f; covers %d/%d families, %d/%d rows; "
                 "R² 95%% %s-CI[%s, %s])",
                 label, rep["oof_R2"], rep["oof_MAE"],
                 rep["macro_MAE"] if rep["macro_MAE"] is not None else float('nan'),
                 rep["n_groups_evaluated"], rep["n_total_groups"],
                 rep["n_rows_evaluated"], rep["n_rows_total"],
                 rep["bootstrap_CI"].get("method","row"),
                 ("%.3f"%_ci["lo"] if _ci.get("lo") is not None else "NA"),
                 ("%.3f"%_ci["hi"] if _ci.get("hi") is not None else "NA"))
    else:
        log.info("    [%s] leave-family-out: insufficient OOF points for R²", label)
    return rep, ot, op, osig

def fit_oscstr_mean_calibrator(oof):
    """v23 (optional): fit a robust LINEAR mean calibrator for OscStr,
        y_true = A + b * y_pred_raw
    on the leave-scaffold-family-out OUT-OF-FOLD predictions ONLY (never
    in-sample). This is a POST-HOC readout correction of OscStr prediction
    COMPRESSION (regression toward the mean shrinks the predicted dynamic
    range); it is NOT a new physical descriptor and NOT a model refit — it only
    rescales the already-trained model's OscStr output at scoring time.

    `oof` is the cv_oof_unc['OscStr'] dict {'true','pred','sigma','target_space'}
    from the leave-family-out CV (same prediction space the candidate OscStr
    mean is produced in, so A/b transfer directly).

    Returns {A, b, sigma_resid, raw_MAE, raw_R2, cal_MAE, cal_R2, residual_RMSE,
    n, method, target_space} or None when the OOF set is missing / too small /
    degenerate (caller then leaves OscStr uncalibrated).
    """
    if not oof:
        return None
    yt=np.asarray(oof.get("true", []), dtype=np.float64)
    yp=np.asarray(oof.get("pred", []), dtype=np.float64)
    m=np.isfinite(yt) & np.isfinite(yp)
    yt=yt[m]; yp=yp[m]
    if len(yt) < 8 or float(np.std(yp)) < 1e-9:
        return None   # too few points or a degenerate (constant) predictor
    Xr=yp.reshape(-1, 1)
    method="huber"
    try:
        from sklearn.linear_model import HuberRegressor
        reg=HuberRegressor().fit(Xr, yt)
    except Exception:
        from sklearn.linear_model import Ridge
        reg=Ridge(alpha=1.0).fit(Xr, yt); method="ridge"
    b=float(np.ravel(reg.coef_)[0]); A=float(reg.intercept_)
    yc=A + b*yp
    resid=yt - yc
    sigma_resid=float(np.sqrt(np.mean(resid**2)))
    def _r2(t, p):
        ss=float(np.sum((t-np.mean(t))**2))
        return float(1.0 - np.sum((t-p)**2)/ss) if ss > 0 else float("nan")
    return {"A":A, "b":b, "sigma_resid":sigma_resid,
            "raw_MAE":float(np.mean(np.abs(yt-yp))), "raw_R2":_r2(yt, yp),
            "cal_MAE":float(np.mean(np.abs(yt-yc))), "cal_R2":_r2(yt, yc),
            "residual_RMSE":sigma_resid, "n":int(len(yt)), "method":method,
            "target_space":str(oof.get("target_space", "linear"))}

def fit_t2t1_mean_calibrator(oof):
    """v23 (optional): fit a robust LINEAR mean calibrator for the T2-T1 gap,
        y_true = A + b * y_pred_raw
    on the leave-scaffold-family-out OUT-OF-FOLD predictions ONLY (never
    in-sample). Identical post-hoc readout correction as
    `fit_oscstr_mean_calibrator` (see its docstring) but for T2-T1: it corrects
    T2-T1 prediction COMPRESSION (regression toward the mean), it is NOT a new
    physical descriptor and NOT a model refit. Kept as a separate function so the
    existing OscStr calibrator is left completely untouched.

    `oof` is cv_oof_unc['T2-T1'] = {'true','pred','sigma','target_space'} from the
    leave-family-out CV (same space the candidate T2-T1 mean is produced in).

    Returns {A, b, sigma_resid, raw_MAE, raw_R2, cal_MAE, cal_R2, residual_RMSE,
    n, method, target_space} or None when the OOF set is missing / too small /
    degenerate (caller then leaves T2-T1 uncalibrated).
    """
    if not oof:
        return None
    yt=np.asarray(oof.get("true", []), dtype=np.float64)
    yp=np.asarray(oof.get("pred", []), dtype=np.float64)
    msk=np.isfinite(yt) & np.isfinite(yp)
    yt=yt[msk]; yp=yp[msk]
    if len(yt) < 8 or float(np.std(yp)) < 1e-9:
        return None
    Xr=yp.reshape(-1, 1)
    method="huber"
    try:
        from sklearn.linear_model import HuberRegressor
        reg=HuberRegressor().fit(Xr, yt)
    except Exception:
        from sklearn.linear_model import Ridge
        reg=Ridge(alpha=1.0).fit(Xr, yt); method="ridge"
    b=float(np.ravel(reg.coef_)[0]); A=float(reg.intercept_)
    yc=A + b*yp
    resid=yt - yc
    sigma_resid=float(np.sqrt(np.mean(resid**2)))
    def _r2(t, p):
        ss=float(np.sum((t-np.mean(t))**2))
        return float(1.0 - np.sum((t-p)**2)/ss) if ss > 0 else float("nan")
    return {"A":A, "b":b, "sigma_resid":sigma_resid,
            "raw_MAE":float(np.mean(np.abs(yt-yp))), "raw_R2":_r2(yt, yp),
            "cal_MAE":float(np.mean(np.abs(yt-yc))), "cal_R2":_r2(yt, yc),
            "residual_RMSE":sigma_resid, "n":int(len(yt)), "method":method,
            "target_space":str(oof.get("target_space", "linear"))}

def uncertainty_error_correlation(mu, sig, y_true, label=""):
    """Spearman ρ between predicted σ and absolute error.

    For publication diagnostics, pass OUT-OF-FOLD predictions and σ. A useful
    uncertainty proxy has ρ > 0 (large σ → large |error|); ρ ≈ 0 means σ is
    uninformative. Returns dict with rho, p, decile-binned MAE table.
    """
    err = np.abs(np.asarray(mu) - np.asarray(y_true))
    sig = np.asarray(sig)
    m=np.isfinite(err) & np.isfinite(sig)
    err=err[m]; sig=sig[m]
    if len(err) < 5:
        return {"spearman_rho": None, "p_value": None, "n": int(len(err))}
    if np.std(err) == 0 or np.std(sig) == 0:
        return {"spearman_rho": None, "p_value": None, "n": int(len(err)),
                "reason": "constant_error_or_sigma"}
    rho, p = spearmanr(sig, err)
    bins = np.quantile(sig, np.linspace(0, 1, 11))
    bin_idx = np.clip(np.digitize(sig, bins) - 1, 0, 9)
    decile_mae = []
    for b in range(10):
        mask = bin_idx == b
        decile_mae.append(float(err[mask].mean()) if mask.any() else None)
    if label: log.info("    [%s] σ–|err| Spearman ρ=%.3f (p=%.3g)", label, rho, p)
    return {"spearman_rho": float(rho), "p_value": float(p), "n": int(len(err)),
            "decile_sigma": [float(x) for x in bins.tolist()],
            "decile_MAE": decile_mae}

# ═══════════════════════════════════════════════════════════════════
#  v13 — OPTIONAL GP SURROGATE
# ═══════════════════════════════════════════════════════════════════
class GPEnsemble:
    """Single Gaussian-process surrogate exposing the same (mean, std) API
    as the bagged-XGBoost ensemble. Used when --use_gpr is supplied.

    For modest training sizes (< ~2000 mol) and high-dimensional descriptor
    spaces, a Matérn-5/2 + WhiteKernel GP gives a principled closed-form
    posterior σ — calibrated only insofar as the GP's kernel + homoscedastic-
    noise assumptions hold (use --calibrate_sigma for a conformal rescale that
    does not rely on those assumptions). A better-motivated σ than the bootstrap
    spread in the constraint-EI factors, not a guaranteed-calibrated one.

    v20 (a): the regularisation/noise floor is raised. v19 used a Tikhonov
    jitter of alpha=1e-6 AND a WhiteKernel lower bound of 1e-6, which let
    the GP interpolate the training points (in-sample R²≈1.0) and overfit,
    collapsing leave-family-out OOF R² (and driving SOC OOF R²<0). A
    larger effective noise floor regularises the posterior mean and was
    verified to lift OOF R² across targets (e.g. T2-T1 +0.06, Singlets
    +0.04, both SOC from negative to ≈0) on the leave-family-out test.
    `gp_alpha` is the Tikhonov ridge added to the kernel diagonal (the
    dominant lever); the WhiteKernel lower bound is also raised so the
    learned homoscedastic noise cannot vanish. Both are configurable via
    --gp_alpha so the value can be re-tuned without code edits.
    """
    def __init__(self, length_scale=1.0, noise_level=1e-1, gp_alpha=0.1,
                 white_lower=1e-3):
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) *
                  Matern(length_scale=length_scale, length_scale_bounds=(1e-2,1e2), nu=2.5) +
                  WhiteKernel(noise_level=noise_level, noise_level_bounds=(white_lower,1e1)))
        self.gpr = GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=2,
            alpha=gp_alpha, random_state=SEED)
    def fit(self, X, y):
        self.gpr.fit(X, y); return self
    def predict_with_std(self, X):
        mu, sig = self.gpr.predict(X, return_std=True)
        return mu.astype(np.float64), sig.astype(np.float64)

# v20: module-level default GP ridge; overridden from --gp_alpha in main()
# before any GP is trained (GPEnsemble reads it lazily via train_gpr).
GP_ALPHA_DEFAULT = 0.1

def train_gpr(X, y, lb="", gp_alpha=None):
    """Fit a single GP. Wrapped to mimic train_ens() return signature.
    v20: gp_alpha (Tikhonov ridge) defaults to GP_ALPHA_DEFAULT (0.1)."""
    if gp_alpha is None:
        gp_alpha = GP_ALPHA_DEFAULT
    log.info("Train GPR %s (n=%d, p=%d, alpha=%.3g)", lb, X.shape[0], X.shape[1], gp_alpha)
    sc = StandardScaler(); Xs = sc.fit_transform(X)
    gp = GPEnsemble(gp_alpha=gp_alpha).fit(Xs, y)
    return [gp], sc

def pred_unc_gpr(model_list, sc, X):
    """Match the (mean, std) signature used by the rest of the pipeline."""
    gp = model_list[0]
    Xs = sc.transform(X)
    return gp.predict_with_std(Xs)

# ═══════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════
def _normalize_name_column(df, label, name_col="Name"):
    """Normalize merge keys before duplicate checks and name-only joins.

    Excel/CSV exports commonly leave invisible leading/trailing whitespace in
    molecule names. Exact-name merging would silently lose those otherwise
    valid rows. Convert non-null keys to stripped strings in both source tables,
    and drop blank/missing keys so two empty cells can never match each other.
    """
    if df is None or name_col not in getattr(df, "columns", []):
        return df
    df=df.copy()
    original=df[name_col].copy()
    normalized=original.map(
        lambda v: str(v).strip() if pd.notna(v) else pd.NA)
    blank=normalized.isna() | normalized.eq("")
    changed=(~blank & original.notna() &
             normalized.ne(original.map(lambda v: str(v) if pd.notna(v) else v)))
    n_changed=int(changed.sum())
    n_blank=int(blank.sum())
    if n_changed:
        examples=[f"{str(original.loc[i])!r} -> {str(normalized.loc[i])!r}"
                  for i in original.index[changed][:5]]
        log.info("  Normalized whitespace in %d '%s' key(s) from %s: %s%s",
                 n_changed,name_col,label,examples,
                 " ..." if n_changed>5 else "")
    if n_blank:
        log.warning("  Dropping %d row(s) with blank/missing '%s' from %s "
                    "before merge.",n_blank,name_col,label)
    df[name_col]=normalized
    return df.loc[~blank].reset_index(drop=True)

def _dedup_on_name(df, label, name_col="Name", conflict_policy="error"):
    """Guard a name-only merge against duplicate keys, AND surface value
    conflicts rather than silently picking the first row.

    A duplicated 'Name' in EITHER table makes pandas Cartesian-expand those rows,
    silently multiplying (and, if values differ, contradicting) training rows.
    We must dedup. But keep-first alone is dangerous when the duplicate rows
    DISAGREE on numeric values — the conflict is the real data problem and the
    user needs to know about it. So we now:
      1. Separate IDENTICAL duplicates (exact-row repeats — safe to drop) from
         CONFLICTING duplicates (same Name, different numeric values).
      2. Fail closed by default when conflicting duplicates exist. Scientific
         records with the same key but different values have no defensible
         implicit resolution.
      3. Permit deterministic keep-first only when the caller explicitly asks
         for conflict_policy="first" (the CLI exposes this as a legacy opt-out).
    """
    if df is None or name_col not in getattr(df, "columns", []):
        return df
    keys=df[name_col].astype(str)
    dup_mask=keys.duplicated(keep=False)        # ALL members of any duplicate group
    n=int(dup_mask.sum())
    if n==0:
        return df
    dup_df=df[dup_mask]
    # Per-Name conflict scan: across the rows sharing this Name, how many columns
    # disagree (non-NaN, non-equal values)?
    other_cols=[c for c in df.columns if c!=name_col]
    conflicts=[]              # [(name, [(col, vals), ...]), ...]
    identical=[]              # names whose dup rows are byte-identical
    for nm, grp in dup_df.groupby(keys[dup_mask], sort=False):
        diff_cols=[]
        for c in other_cols:
            v=grp[c]
            if pd.api.types.is_numeric_dtype(v):
                vv=pd.to_numeric(v,errors="coerce").to_numpy(dtype=np.float64)
                finite=np.isfinite(vv)
                if (finite.any() and not finite.all()) or (
                        finite.all() and len(vv)>=2
                        and not np.allclose(vv, vv[0], equal_nan=True)):
                    diff_cols.append((c, v.tolist()[:4]))
            else:
                # Sentinel-free: count null vs distinct non-null values directly,
                # so the conflict scan is collision-proof for any user string
                # (the previous "__MR_TADF_MISSING__" sentinel was vanishingly
                # unlikely to collide but theoretically reachable). A column
                # is conflicting iff: (a) some rows are null AND some aren't,
                # or (b) two or more rows carry DISTINCT non-null values.
                null_mask=v.isna()
                non_null=v[~null_mask].astype(str)
                uniq_non_null=non_null.unique()
                if (null_mask.any() and (~null_mask).any()) or len(uniq_non_null)>=2:
                    examples=list(uniq_non_null[:4])
                    if null_mask.any():
                        examples.append(None)         # surface the "missing" disagreement
                    diff_cols.append((c, examples[:4]))
        (conflicts if diff_cols else identical).append((nm, diff_cols))
    if conflicts:
        log.error("  Duplicate '%s' in %s: %d Name(s) with CONFLICTING values. "
                  "Examples:", name_col, label, len(conflicts))
        for nm, diffs in conflicts[:5]:
            cols_str="; ".join("%s=%s"%(c, vs) for c,vs in diffs[:3])
            log.error("    %s: %s%s", str(nm)[:60], cols_str,
                      " …" if len(diffs)>3 else "")
        if len(conflicts)>5:
            log.error("    … %d more conflicting Name(s).", len(conflicts)-5)
        if conflict_policy=="error":
            raise ValueError(
                f"{label} contains {len(conflicts)} conflicting duplicate "
                f"{name_col!r} key(s); resolve them upstream or explicitly use "
                "--duplicate_conflict_policy first.")
        if conflict_policy!="first":
            raise ValueError(
                f"Unknown duplicate conflict policy {conflict_policy!r}; "
                "allowed: error, first")
        log.warning("  LEGACY DUPLICATE OPT-OUT: keeping the first conflicting "
                    "row only because conflict_policy='first'.")
    if identical:
        log.warning("  Duplicate '%s' in %s: %d Name(s) with IDENTICAL duplicate "
                    "rows (safe to drop): %s%s", name_col, label, len(identical),
                    [str(n)[:40] for n,_ in identical[:5]],
                    " …" if len(identical)>5 else "")
    # Identical duplicates, and explicitly permitted conflicting duplicates,
    # are deterministically reduced to the first row.
    dup_drop=keys.duplicated(keep="first")
    df=df[~dup_drop].reset_index(drop=True)
    return df

def load_data(dp,tp,return_raw=False,duplicate_conflict_policy="error"):
    """Load descriptor & target tables, merge, and return arrays.

    Descriptor leakage guard (v13): any column whose name matches a target
    column (or a fuzzy variant) is *removed* from the descriptor matrix.
    This prevents the pipeline from "predicting" a target from itself when
    the descriptor file accidentally contains target columns.

    v17 fix: the leakage guard now runs BEFORE the merge. v16 ran the
    guard after merging, but if a descriptor column had the verbatim
    name of a target (e.g. "DeltaEST"), pandas auto-suffixed both sides
    to "DeltaEST_x" / "DeltaEST_y" and the subsequent `df["DeltaEST"]`
    access KeyErrored, crashing the loader entirely. The guard now
    drops leaky descriptor columns up front so the merge is collision-free.

    return_raw=True returns the NaN-preserving descriptor matrix and does not
    fit a full-dataset imputer. Use this for any CV driver so preprocessing can
    be fitted independently inside each training fold. The default deployment
    path retains the globally fitted imputer for final-model/candidate serving;
    split-conformal deployment instead retains and serves with its
    model-training-split imputer.
    """
    dd=pd.read_excel(dp); dd.rename(columns={dd.columns[0]:"Name",dd.columns[1]:"SMILES"},inplace=True)
    dt=pd.read_excel(tp); dt.rename(columns={dt.columns[0]:"Name"},inplace=True)
    # v21: normalize both sides of the exact-name join before deduplication.
    # This recovers valid rows with accidental leading/trailing whitespace and
    # exposes whitespace-created duplicate collisions to _dedup_on_name.
    dd=_normalize_name_column(dd,"descriptor file")
    dt=_normalize_name_column(dt,"target file")
    tc=["DeltaEST","T2-T1","T1-S1(SOC)","T2-S1(SOC)","Oscillator Strengths","Singlets"]
    # ── descriptor leakage guard (v17: runs BEFORE merge) ──────────
    # v20.1 (review fix 4): match by alphanumeric TOKEN (exact) for the
    # single-word target abbreviations, and by punctuation-stripped COMPACT
    # form for the specific multi-token gap patterns — instead of raw
    # substring. This stops legitimate descriptors that merely CONTAIN a
    # keyword (e.g. fr_isocyanate / fr_isothiocyanate contain "soc";
    # "fr_oxime" etc.) from being silently dropped, while still catching any
    # column literally named after a target (SOC, Singlets, T1-S1(SOC), …).
    _TARGET_TOKENS={"soc","singlet","singlets","triplet","triplets",
                    "deltaest","dest","fosc","oscillator","oscillators"}
    _TARGET_PATTERNS={"t2t1","t1s1","t2s1","s1t1","stgap","s1energy","estgap"}
    def _tokset(s):
        out=set(); cur=""
        for ch in s:
            if ch.isalnum(): cur+=ch
            elif cur: out.add(cur); cur=""
        if cur: out.add(cur)
        return out
    tc_norm={"".join(ch for ch in t.lower() if ch.isalnum()) for t in tc}
    blocklist=set()
    for col in dd.columns:
        s=str(col).lower()
        compact="".join(ch for ch in s if ch.isalnum())
        toks=_tokset(s)
        if (col in tc or compact in tc_norm
                or (toks & _TARGET_TOKENS)
                or any(p in compact for p in _TARGET_PATTERNS)):
            blocklist.add(col)
    if blocklist:
        log.warning("  Descriptor leakage guard: blocking %d columns: %s",
                    len(blocklist), sorted(blocklist))
        dd=dd.drop(columns=list(blocklist))
    # v20.1: duplicate-Name guard on BOTH tables before the name-only merge.
    dd=_dedup_on_name(dd, "descriptor file",
                      conflict_policy=duplicate_conflict_policy)
    dt=_dedup_on_name(dt, "target file",
                      conflict_policy=duplicate_conflict_policy)
    df=dd.merge(dt[["Name"]+tc],on="Name",how="inner")
    for c in tc: df[c]=pd.to_numeric(df[c],errors="coerce")
    # Independent target models can use every row carrying at least one label.
    # Complete-case filtering silently discarded otherwise useful supervision
    # (for example a row with DeltaEST/T2-T1/SOC but missing fOSC/Singlets).
    # Target-specific finite masks are applied during fitting, calibration,
    # CV, diagnostics, and covariance estimation below.
    df=df.dropna(subset=tc,how="all").reset_index(drop=True)
    n_complete=int(df[tc].notna().all(axis=1).sum())
    log.info("Merged: %d mol (%d complete-case; per-target labelled counts: %s)",
             len(df),n_complete,{c:int(df[c].notna().sum()) for c in tc})
    smi=df["SMILES"].tolist()
    dc=[c for c in dd.columns if c not in ("Name","SMILES")]
    X=df[dc].values.astype(np.float64)
    if return_raw:
        imp=None
    else:
        imp=_median_imputer(); X=imp.fit_transform(X)
    return (df,X,df["DeltaEST"].values.astype(np.float64),
            df["T2-T1"].values.astype(np.float64),
            df["T1-S1(SOC)"].values.astype(np.float64),
            df["T2-S1(SOC)"].values.astype(np.float64),
            df["Oscillator Strengths"].values.astype(np.float64),
            df["Singlets"].values.astype(np.float64),dc,smi,imp)

def load_seed_smiles(args,smi_train):
    """Part 2: Load seed SMILES from file or fallback to training."""
    if args.seed_file:
        log.info("  Loading seeds from %s",args.seed_file)
        if args.seed_file.endswith(".xlsx"):
            sf=pd.read_excel(args.seed_file); seeds=sf.iloc[:,1 if sf.shape[1]>1 else 0].dropna().tolist()
        else:
            with open(args.seed_file) as f: seeds=[l.strip() for l in f if l.strip()]
        log.info("  Loaded %d seed SMILES",len(seeds))
        return seeds, True
    log.info("  No --seed_file provided; using training set as seeds")
    return smi_train, False

# ═══════════════════════════════════════════════════════════════════
#  v18: OPTIONAL xTB GROUND-STATE FEATURE AUGMENTATION (--use_xtb_descriptors)
# ═══════════════════════════════════════════════════════════════════
# GFN2-xTB ground-state descriptors (HOMO/LUMO/gap, dipole, conceptual-DFT
# reactivity indices, heavy-atom Σ Z^4 SOC proxy) measurably improve the
# leave-family-out generalization for Singlets (gap↔S1, ΔR²≈+0.33) and
# DeltaEST; they do NOT help the SOC targets (excited-state physics + few
# heavy atoms in this corpus). Verified with xtb_cv_compare.py.
#
#   training molecules : read precomputed descriptors from
#                        --xtb_descriptors_file (built by xtb_descriptors.py
#                        over validatedxyz/), merged by molecule Name.
#   candidates         : have no precomputed geometry, so xTB runs ON THE FLY
#                        — RDKit ETKDG embed + MMFF optimise + GFN2 single
#                        point — cached by a geometry/tool/parser manifest. Failed rows
#                        are imputed for audit predictions but excluded from ranking.
def _xtb_numeric_cols(xdf):
    return [c for c in xdf.columns
            if c != "Name" and pd.api.types.is_numeric_dtype(xdf[c])]

def _verify_training_descriptor_csv(csv_path, descriptor_kind,
                                    expected_settings=None,
                                    expected_producer=None,
                                    allow_unverified=False):
    """Require a hash-verified provenance sidecar for a training descriptor CSV."""
    from descriptor_provenance import (
        ProvenanceError, verify_descriptor_csv_manifest,
    )
    try:
        manifest=verify_descriptor_csv_manifest(
            csv_path, expected_kind=descriptor_kind,
            expected_settings=expected_settings or {},
            expected_producer=expected_producer or {})
        _TRAIN_DESCRIPTOR_PROVENANCE[descriptor_kind]={
            "verified":True,
            "manifest_path":os.path.abspath(str(csv_path))+".manifest.json",
            "csv_sha256":(manifest.get("csv") or {}).get("sha256"),
            "producer":manifest.get("producer"),
            "settings":manifest.get("settings"),
            "n_source_files":len(manifest.get("source_files") or []),
            "n_source_batches":len(manifest.get("source_batches") or []),
        }
        log.info("  Verified %s descriptor CSV provenance: %s",
                 descriptor_kind, os.path.abspath(str(csv_path))+".manifest.json")
        return manifest
    except ProvenanceError as exc:
        rec={
            "verified":False,
            "manifest_path":os.path.abspath(str(csv_path))+".manifest.json",
            "error":str(exc),
        }
        _TRAIN_DESCRIPTOR_PROVENANCE[descriptor_kind]=rec
        if allow_unverified:
            log.warning("="*60)
            log.warning("UNVERIFIED TRAINING DESCRIPTOR CSV (%s): %s",
                        descriptor_kind, exc)
            log.warning("Proceeding only because --allow_unverified_descriptor_csv "
                        "was supplied. Scientific provenance is not established.")
            log.warning("="*60)
            return None
        sys.exit(
            f"ABORT: {descriptor_kind} training descriptor provenance verification "
            f"failed: {exc}. Regenerate the CSV with its current producer script "
            "to create a hash-verified .manifest.json sidecar, or explicitly use "
            "--allow_unverified_descriptor_csv for legacy data.")

def load_xtb_train_block(names, csv_path, return_raw=False,
                         duplicate_conflict_policy="error"):
    """Return (Xx, cols, imputer) for training molecules looked up by Name in
    the precomputed xTB descriptor CSV. Missing/failed molecules are median-
    imputed (the imputer is reused for candidates to avoid train/serve skew).
    If return_raw=True, also return the NaN-preserving matrix for fold-local
    CV imputation."""
    xdf=_normalize_name_column(pd.read_csv(csv_path), "xTB descriptor CSV")
    xdf=_dedup_on_name(xdf, "xTB descriptor CSV",
                       conflict_policy=duplicate_conflict_policy)
    cols = _xtb_numeric_cols(xdf); xdf = xdf.set_index("Name")
    key = [str(n).strip() for n in names]
    Xx = xdf.reindex(key)[cols].to_numpy(dtype=np.float64)
    _block_health("xTB", Xx, len(key), side="train")
    imp = _median_imputer().fit(Xx)
    Xi = imp.transform(Xx)
    return (Xi, cols, imp, Xx) if return_raw else (Xi, cols, imp)

# ── v20: candidate-side geometry optimisation (GFN2-xTB) ───────────────
# CANDIDATES (novel molecules) have no DFT geometry, so the v18/19 pipeline
# used RDKit ETKDG + MMFF. But the TRAINING features were computed on
# B3LYP/def2-SVP geometries (validatedxyz/), so there is a train/serve
# geometry skew: model learns f(features @ DFT-geom) but is served
# features @ MMFF-geom. A GFN2-xTB --opt of the candidate is MUCH closer to
# B3LYP than MMFF (ring puckering, donor dihedrals, B–N lengths), shrinking
# that skew at ~the cost of one xtb opt (cheap; xtb already runs per
# candidate anyway). TRAINING geometries are NEVER touched — they remain the
# B3LYP/def2-SVP structures the labels were computed on.
# These module globals are set in main() before candidate feature
# computation; all candidate feature builders use ThreadPoolExecutor
# (threads, same process) so the globals are visible without re-forking.
_CAND_GEOM_OPT = False        # whether to xtb-opt candidate geometries
_CAND_GEOM_XTB_BIN = None     # xtb binary used for the opt
_CAND_GEOM_OPT_TIMEOUT = 600  # per-molecule opt timeout (s)
_CAND_GEOM_CACHE_DIR = None   # v23: shared candidate-geometry cache dir (set in main)

def _xtb_opt_xyz(xyz_in, xtb_bin, xyz_out, omp_threads=2, timeout=600, gfn=2):
    """GFN-xTB geometry optimisation. Reads xyz_in, writes the optimised
    geometry to xyz_out. Returns True on success; on ANY failure leaves
    xyz_out untouched and returns False (caller keeps the MMFF geometry)."""
    import subprocess, tempfile, shutil as _sh
    if not xtb_bin: return False
    work = tempfile.mkdtemp(prefix="xtbopt_")
    try:
        _sh.copy2(xyz_in, os.path.join(work, "mol.xyz"))
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(omp_threads); env["MKL_NUM_THREADS"] = str(omp_threads)
        env["XTBHOME"] = work; env["OMP_STACKSIZE"] = "1G"
        cmd = [xtb_bin, "mol.xyz", "--gfn", str(gfn), "--opt", "normal",
               "--chrg", "0", "--uhf", "0", "--norestart"]
        r=subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=timeout)
        opt = os.path.join(work, "xtbopt.xyz")
        # Explicit success gate: only adopt the optimised geometry when xtb
        # exited 0 AND wrote a non-empty xtbopt.xyz. A nonzero exit (failed /
        # non-converged opt) can still drop a partial xtbopt.xyz; using it would
        # serve a worse geometry than MMFF. On any failure -> keep MMFF.
        if r.returncode == 0 and os.path.isfile(opt) and os.path.getsize(opt) > 0:
            _sh.copy2(opt, xyz_out)
            return True
        return False
    except Exception:
        return False
    finally:
        _sh.rmtree(work, ignore_errors=True)

def _embed_geometry_only(smi, path, seed=SEED):
    """RDKit ETKDGv3 3D embed + MMFF optimise; write a plain .xyz. Returns ok.

    This is the geometry-generation half of _embed_xyz WITHOUT the optional
    GFN2-xTB relaxation, so it can be reused by the shared candidate-geometry
    cache (which performs the xtb opt explicitly, once)."""
    m = MolFromSmiles(smi)
    if m is None: return False
    m = Chem.AddHs(m)
    # v20.1: ETKDGv3 (knowledge-based distance-geometry) first — it gives
    # markedly better starting geometries than plain random coordinates, so the
    # downstream candidate xTB/overlap descriptors are closer to the DFT-geometry
    # features the model trained on. Fall back to random coords only for the
    # hard cases where ETKDG fails to converge (large/strained MR scaffolds).
    embedded = False
    try:
        _params = AllChem.ETKDGv3(); _params.randomSeed = int(seed)
        embedded = (AllChem.EmbedMolecule(m, _params) == 0)
    except Exception:
        embedded = False
    if not embedded:
        if AllChem.EmbedMolecule(m, randomSeed=int(seed), useRandomCoords=True) != 0:
            return False
    try: AllChem.MMFFOptimizeMolecule(m, maxIters=500)
    except Exception: pass
    conf = m.GetConformer()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{m.GetNumAtoms()}\n\n")
        for i, a in enumerate(m.GetAtoms()):
            p = conf.GetAtomPosition(i)
            fh.write(f"{a.GetSymbol()} {p.x:.6f} {p.y:.6f} {p.z:.6f}\n")
    return True

def _embed_xyz(smi, path, seed=SEED):
    """RDKit ETKDG 3D embed + MMFF optimise; write a plain .xyz. Returns ok.

    v20: if candidate geometry optimisation is enabled (module globals
    _CAND_GEOM_OPT / _CAND_GEOM_XTB_BIN, set in main()), the MMFF structure
    is then relaxed with GFN2-xTB so candidate geometries approach the
    B3LYP/def2-SVP level the training features were computed on. The xtb opt
    is best-effort: if it fails, the MMFF geometry is kept (graceful).

    v23: for GENERATED candidates prefer get_or_make_candidate_geometry(), which
    builds this exact geometry ONCE and shares it across the xTB/sTDA/overlap
    descriptor blocks. This wrapper is retained for backward compatibility and
    produces a byte-identical geometry (same embed + same xtb opt)."""
    if not _embed_geometry_only(smi, path, seed=seed):
        return False
    # v20: optional GFN2-xTB relaxation of the candidate geometry.
    if _CAND_GEOM_OPT and _CAND_GEOM_XTB_BIN:
        _xtb_opt_xyz(path, _CAND_GEOM_XTB_BIN, path,
                     timeout=_CAND_GEOM_OPT_TIMEOUT)   # overwrite in place; keeps MMFF on failure
    return True

# ── v23: shared candidate-geometry cache ─────────────────────────────────────
# Generated/inverse-designed candidates need ONE 3D geometry (ETKDG/MMFF, and
# optionally GFN2-xTB --opt) reused across the xTB, sTDA and overlap descriptor
# blocks — previously each block re-embedded (and re-opted) the same molecule up
# to three times. Training molecules do NOT use this cache; they carry their own
# DFT geometries (xyz_dir / precomputed descriptor CSVs).
_CAND_GEOM_SCHEMA = "mr_tadf_candidate_geometry_v1"

def _geom_settings_manifest(xtb_bin, opt_candidate_geom):
    """Geometry-defining settings (everything that changes the produced XYZ)."""
    use_opt = bool(opt_candidate_geom and xtb_bin)
    return {
        "schema": _CAND_GEOM_SCHEMA,
        "rdkit_embed": "ETKDGv3_then_random_fallback",
        "rdkit_seed": int(SEED),
        "mmff_max_iters": 500,
        "charge": 0,
        "uhf": 0,
        "xtb_opt": use_opt,
        "xtb_opt_method": ("GFN2-xTB --opt normal" if use_opt else None),
        "xtb_executable": (_exe_manifest(xtb_bin) if use_opt else None),
    }

def _geom_cache_key(can_smiles, xtb_bin, opt_candidate_geom):
    man = _geom_settings_manifest(xtb_bin, opt_candidate_geom)
    man["canonical_smiles"] = can_smiles
    blob = json.dumps(man, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:40]

def _valid_xyz(path):
    """True iff `path` is a parseable, non-empty XYZ with >= declared atoms."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            n = int(fh.readline().strip())
            fh.readline()  # comment line
            atoms = sum(1 for ln in fh if ln.strip())
        return n > 0 and atoms >= n
    except Exception:
        return False

def _build_candidate_geometry(can_smiles, out_xyz, xtb_bin, opt_candidate_geom,
                              timeout, n_threads, log_path=None):
    """ETKDG/MMFF embed (+ optional GFN2-xTB --opt) into out_xyz. Returns ok."""
    logs = []
    if not _embed_geometry_only(can_smiles, out_xyz):
        if log_path:
            try:
                with open(log_path, "w", encoding="utf-8") as fh:
                    fh.write("rdkit_embed: FAILED\n")
            except Exception: pass
        return False
    logs.append("rdkit_embed: ok (ETKDGv3/MMFF, seed=%d)" % int(SEED))
    if opt_candidate_geom and xtb_bin:
        ok = _xtb_opt_xyz(out_xyz, xtb_bin, out_xyz,
                          omp_threads=n_threads, timeout=timeout)
        logs.append("xtb_opt(GFN2,--opt normal): %s"
                    % ("ok" if ok else "FAILED — kept MMFF geometry"))
    else:
        logs.append("xtb_opt: disabled (MMFF geometry)")
    if log_path:
        try:
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(logs) + "\n")
        except Exception: pass
    return True

def get_or_make_candidate_geometry(smiles, cache_dir, xtb_bin, opt_candidate_geom,
                                   timeout, n_threads, force_recompute=False):
    """Return the path to a cached 3D geometry (opt.xyz) for a GENERATED
    candidate, building it ONCE (ETKDG/MMFF [+ optional GFN2-xTB --opt]) and
    reusing it across the xTB/sTDA/overlap descriptor blocks.

    Keyed by canonical SMILES + charge/UHF + xtb version/path + geometry
    settings + schema, so toggling --opt_candidate_geom or changing the xtb
    binary yields a different entry (never a stale reuse). Multiprocessing-safe:
    each worker builds in a private temp dir and publishes opt.xyz atomically via
    os.replace, so concurrent builders of the same molecule converge on one valid
    entry. The cached XYZ is validated before reuse. Returns None on embed
    failure. Training molecules MUST NOT use this — they have DFT geometries."""
    import tempfile, shutil as _sh
    m = MolFromSmiles(str(smiles))
    if m is None:
        return None
    can = MolToSmiles(m)
    if not cache_dir:
        cache_dir = os.path.join(tempfile.gettempdir(),
                                 "mr_tadf_candidate_geom_cache")
    key = _geom_cache_key(can, xtb_bin, opt_candidate_geom)
    entry = os.path.join(cache_dir, key)
    final_xyz = os.path.join(entry, "opt.xyz")
    # Fast path: a previously-built, still-valid geometry.
    if (not force_recompute) and _valid_xyz(final_xyz):
        return final_xyz
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except Exception:
        pass
    # Build in a private temp dir on the SAME filesystem as the cache so the
    # final os.replace is atomic.
    tmp = tempfile.mkdtemp(prefix=".geombuild_",
                           dir=(cache_dir if os.path.isdir(cache_dir) else None))
    try:
        tmp_xyz = os.path.join(tmp, "opt.xyz")
        tmp_log = os.path.join(tmp, "geom.log")
        if not _build_candidate_geometry(can, tmp_xyz, xtb_bin,
                                         opt_candidate_geom, timeout, n_threads,
                                         log_path=tmp_log):
            return None
        if not _valid_xyz(tmp_xyz):
            return None
        # A concurrent worker may have published a valid geometry meanwhile.
        if (not force_recompute) and _valid_xyz(final_xyz):
            return final_xyz
        man = _geom_settings_manifest(xtb_bin, opt_candidate_geom)
        man["canonical_smiles"] = can
        man["geometry_sha256"] = _sha256_file(tmp_xyz)
        try:
            with open(os.path.join(tmp, "geom_manifest.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(man, fh, indent=2, default=str)
        except Exception: pass
        try:
            os.makedirs(entry, exist_ok=True)
            os.replace(tmp_xyz, final_xyz)            # atomic publish of opt.xyz
            for nm in ("geom_manifest.json", "geom.log"):
                sp = os.path.join(tmp, nm)
                if os.path.isfile(sp):
                    try: os.replace(sp, os.path.join(entry, nm))
                    except Exception: pass
        except Exception:
            # publish failed (e.g. race); reuse a peer's valid geometry if present
            return final_xyz if _valid_xyz(final_xyz) else None
        return final_xyz if _valid_xyz(final_xyz) else None
    finally:
        _sh.rmtree(tmp, ignore_errors=True)

_FILE_SHA256_CACHE={}

def _sha256_file(path, block_size=1<<20):
    try:
        rp=os.path.abspath(path)
        st=os.stat(rp)
        mt=getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))
        key=(rp, st.st_size, mt)
        if key in _FILE_SHA256_CACHE:
            return _FILE_SHA256_CACHE[key]
        h=hashlib.sha256()
        with open(rp, "rb") as fh:
            for chunk in iter(lambda: fh.read(block_size), b""):
                h.update(chunk)
        digest=h.hexdigest()
        _FILE_SHA256_CACHE[key]=digest
        return digest
    except Exception:
        return None

# ════════════════════════════════════════════════════════════════════
#  v23: model/diagnostics cache  (--model_cache)
#  Skip the expensive leave-family-out + Murcko-core CV when only
#  GENERATION / RANKING options change. Auto-keyed on the data files and the
#  model-defining options, so it is impossible to serve a stale diagnostic:
#  any change to the training data or a model-defining option produces a new
#  key and recomputes. Generation/ranking/IO options are excluded from the key
#  on purpose (that is the whole point — sweep them cheaply). The deployed model
#  fits + conformal κ are always recomputed (fast), so the served model is fresh.
# ════════════════════════════════════════════════════════════════════
_MODEL_CACHE_SCHEMA = "mr_tadf_diag_cache_v1"

# Options that do NOT affect the trained model / CV result (generation,
# acquisition/ranking, IO, parallelism, paths). EXCLUDED from the cache key so
# they can be swept without a miss. Everything not listed here IS in the key
# (fail-safe: an unknown new option causes a recompute, never a stale hit).
_MODEL_CACHE_IGNORE_ARGS = frozenset({
    # generation
    "n_candidates","attempts_per_worker","exploratory","novelty_mode",
    "enable_bulky","enable_diaza","enable_annulation","enable_core_assembly",
    "core_assembly_max_units","enable_redshift_operators","redshift_mode","seed_file",
    "max_heavy_atoms","min_heavy_atoms","sascore_max","disable_sa_filter",
    # acquisition / ranking / objective
    "objective","singlet_min_eV","singlet_max_eV","gap_max_eV",
    "adaptive_min_ad","adaptive_min_core_train","adaptive_min_axis_oof_r2",
    "adaptive_max_core_mae_factor","adaptive_min_core_eval",
    "min_core_sim_parent","min_core_sim_train","max_whole_sim_train",
    "diversity_lambda","top_diverse_n","max_per_parent","max_per_scaffold_family",
    "T2_T1_CONSTRAINT","fosc_min","soc1_min","soc2_min","allow_inverted_singlet",
    "ad_extrapolate","ad_extrapolate_penalty","ad_extrapolate_floor",
    "calibrate_oscstr_mean","calibrate_t2t1_mean",
    "enable_nir_ops","experimental_nir_ops",
    "n_exploit","n_explore","n_control",
    # candidate-side serving / IO / parallelism (do not change train CV)
    "output","n_workers","model_cache","refresh_model_cache",
    "allow_missing_unit_contract","allow_unverified_descriptor_csv",
    "use_external_descriptors","descriptor_gen_script","external_descriptor_file",
    "external_descriptor_out","external_padel_batch","external_descriptor_fill",
    "opt_candidate_geom","benchmark_file","qc_results","max_train_threads",
    # paths whose CONTENT is hashed separately, not the string
    "data","target","xtb_descriptors_file","stda_descriptors_file",
})

def _model_cache_key(args):
    """Deterministic key over the model-defining inputs: content hashes of the
    data/target (+aux descriptor CSVs in use) and every CLI option NOT in
    _MODEL_CACHE_IGNORE_ARGS, plus the schema version."""
    payload = {"schema": _MODEL_CACHE_SCHEMA, "seed": int(globals().get("SEED", 0))}
    files = [getattr(args, "data", None), getattr(args, "target", None)]
    if getattr(args, "use_xtb_descriptors", False):
        files.append(getattr(args, "xtb_descriptors_file", None))
    if getattr(args, "use_stda_descriptors", False):
        files.append(getattr(args, "stda_descriptors_file", None))
    payload["files"] = {os.path.basename(str(f)): _sha256_file(f)
                        for f in files if f}
    keyargs = {}
    for k, v in sorted(vars(args).items()):
        if k in _MODEL_CACHE_IGNORE_ARGS:
            continue
        try:
            json.dumps(v); keyargs[k] = v
        except Exception:
            keyargs[k] = str(v)
    payload["args"] = keyargs
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:32]

def _model_cache_paths(cache_dir, key):
    base = os.path.join(cache_dir, f"diag_{key}")
    return base + ".joblib", base + ".meta.json"

def load_model_cache(cache_dir, key, refresh=False, logger=None):
    """Return the cached diagnostics bundle for `key`, or None (miss/refresh)."""
    if not cache_dir or refresh:
        return None
    blob_path, _ = _model_cache_paths(cache_dir, key)
    if not os.path.isfile(blob_path):
        if logger: logger.info("  [model_cache] miss (key=%s)", key)
        return None
    try:
        import joblib
        bundle = joblib.load(blob_path)
        if logger: logger.info("  [model_cache] HIT — reusing CV diagnostics "
                               "from %s", blob_path)
        return bundle
    except Exception as e:
        if logger: logger.warning("  [model_cache] load failed (%s); recomputing", e)
        return None

def save_model_cache(cache_dir, key, bundle, meta=None, logger=None):
    if not cache_dir:
        return
    try:
        os.makedirs(cache_dir, exist_ok=True)
        import joblib
        blob_path, meta_path = _model_cache_paths(cache_dir, key)
        joblib.dump(bundle, blob_path)
        with open(meta_path, "w") as f:
            json.dump(meta or {}, f, indent=2, default=str)
        if logger: logger.info("  [model_cache] saved CV diagnostics → %s", blob_path)
    except Exception as e:
        if logger: logger.warning("  [model_cache] save failed (%s)", e)


def _exe_manifest(path):
    if not path:
        return {"path":None,"sha256":None}
    try:
        rp=os.path.abspath(path)
    except Exception:
        rp=str(path)
    return {"path":rp,"sha256":_sha256_file(rp)}

def _module_manifest(mod, version=None):
    path=getattr(mod, "__file__", None)
    return {"version":version,"path":os.path.abspath(path) if path else None,
            "sha256":_sha256_file(path) if path else None}

def _cache_key_from_manifest(manifest, n=24):
    payload=json.dumps(manifest, sort_keys=True, separators=(",",":"),
                       default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:n]

def _cache_file_for_manifest(cache_dir, manifest):
    return os.path.join(cache_dir, f"{_cache_key_from_manifest(manifest)}.json")

def _read_manifest_cache(cache_path, manifest):
    if not os.path.isfile(cache_path): return None
    try:
        with open(cache_path, encoding="utf-8") as fh:
            rec=json.load(fh)
        if rec.get("_ok") and rec.get("_manifest")==manifest:
            return rec
    except Exception:
        return None
    return None

def _json_safe_value(v):
    if isinstance(v, dict):
        return {str(k):_json_safe_value(x) for k,x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe_value(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, set):
        return sorted(_json_safe_value(x) for x in v)
    return v

_EXTERNAL_TARGET_UNIT_ROLES={
    "DeltaEST":"energy",
    "T2-T1":"energy",
    "Singlets":"energy",
    "T1-S1(SOC)":"soc",
    "T2-S1(SOC)":"soc",
    "Oscillator Strengths":"dimensionless",
    "OscStr":"dimensionless",
}

def _expected_external_units(columns, energy_units, soc_units):
    """Expected unit declarations for labeled columns actually present."""
    out={}
    for col in columns:
        role=_EXTERNAL_TARGET_UNIT_ROLES.get(str(col))
        if role=="energy":
            out[str(col)]=energy_units
        elif role=="soc":
            out[str(col)]=soc_units
        elif role=="dimensionless":
            out[str(col)]="dimensionless"
    return out

def _verify_external_unit_contract(data_path, expected_columns,
                                   allow_missing=False, label="external data"):
    """Verify `<data_path>.units.json` against file content and declared units.

    A missing contract is permitted only through the explicit legacy opt-out.
    A present but stale or contradictory contract always fails.
    """
    expected={str(k):str(v) for k,v in expected_columns.items()}
    if not expected:
        return {"required":False,"status":"not_applicable","columns":{}}
    sidecar=os.path.abspath(str(data_path))+".units.json"
    if not os.path.isfile(sidecar):
        rec={"required":True,"status":"missing","path":sidecar,
             "columns_expected":expected}
        if allow_missing:
            log.warning("="*60)
            log.warning("MISSING UNIT CONTRACT for %s: %s", label, sidecar)
            log.warning("Proceeding only because --allow_missing_unit_contract "
                        "was supplied; label-unit provenance is not established.")
            log.warning("="*60)
            return rec
        raise ValueError(
            f"{label} requires unit contract {sidecar}. Create a "
            "mr_tadf_external_units_v1 sidecar or explicitly use "
            "--allow_missing_unit_contract for legacy data.")
    try:
        with open(sidecar, encoding="utf-8") as fh:
            contract=json.load(fh)
    except Exception as exc:
        raise ValueError(f"Cannot read unit contract {sidecar}: {exc}") from exc
    if contract.get("schema")!="mr_tadf_external_units_v1":
        raise ValueError(
            f"Unsupported unit-contract schema in {sidecar}: "
            f"{contract.get('schema')!r}")
    declared={str(k):str(v) for k,v in (contract.get("columns") or {}).items()}
    missing={k:v for k,v in expected.items() if k not in declared}
    wrong={k:{"expected":v,"declared":declared.get(k)}
           for k,v in expected.items() if k in declared and declared[k]!=v}
    declared_hash=(contract.get("data_file") or {}).get("sha256")
    actual_hash=_sha256_file(data_path)
    if not declared_hash or declared_hash.lower()!=str(actual_hash).lower():
        raise ValueError(
            f"Unit contract {sidecar} is stale or unbound: data SHA256 "
            f"declared={declared_hash!r}, actual={actual_hash!r}")
    if missing or wrong:
        raise ValueError(
            f"Unit contract {sidecar} contradicts requested/model units; "
            f"missing={missing}, mismatched={wrong}")
    return {"required":True,"status":"verified","path":sidecar,
            "sha256":_sha256_file(sidecar),"data_sha256":actual_hash,
            "columns_verified":expected}

def _package_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None

def _build_reproducibility_manifest(args, unit_contracts=None,
                                    executable_paths=None,
                                    extra_input_paths=None):
    """Build a self-contained run manifest for exact-input auditability."""
    import platform
    from datetime import datetime, timezone
    input_paths=[
        getattr(args,"data",None), getattr(args,"target",None),
        getattr(args,"seed_file",None), getattr(args,"benchmark_file",None),
        getattr(args,"qc_results_file",None),
        (getattr(args,"xtb_descriptors_file",None)
         if getattr(args,"use_xtb_descriptors",False) else None),
        (getattr(args,"stda_descriptors_file",None)
         if getattr(args,"use_stda_descriptors",False) else None),
    ] + list(extra_input_paths or [])
    source_root=os.path.dirname(os.path.abspath(__file__))
    source_names=[__file__] + [
        os.path.join(source_root,name) for name in (
            "descriptor_provenance.py", "xtb_descriptors.py",
            "stda_descriptors.py", "parse_stda_xtb_important_descriptors.py",
            "stda_overlap.py")
    ]
    def _file_record(path):
        if not path:
            return None
        ap=os.path.abspath(str(path))
        return {"path":ap,"exists":os.path.isfile(ap),
                "size_bytes":os.path.getsize(ap) if os.path.isfile(ap) else None,
                "sha256":_sha256_file(ap) if os.path.isfile(ap) else None}
    inputs=[r for r in (_file_record(p) for p in input_paths) if r is not None]
    sources=[r for r in (_file_record(p) for p in source_names) if r is not None]
    executables={k:_exe_manifest(v) for k,v in (executable_paths or {}).items()}
    relevant_env={k:os.environ.get(k) for k in (
        "CONDA_DEFAULT_ENV","CONDA_PREFIX","XTBHOME","XTB4STDAHOME",
        "OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
        "OMP_STACKSIZE","SLURM_JOB_ID","SLURM_JOB_PARTITION")}
    return {
        "schema":"mr_tadf_run_reproducibility_v1",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "pipeline_version":"v21",
        "seed":int(SEED),
        "argv":[str(x) for x in sys.argv],
        "arguments":_json_safe_value(vars(args)),
        "runtime":{
            "python_version":sys.version,
            "python_executable":sys.executable,
            "platform":platform.platform(),
            "machine":platform.machine(),
            "processor":platform.processor(),
            "packages":{name:_package_version(name) for name in (
                "numpy","pandas","scipy","scikit-learn","xgboost","rdkit",
                "matplotlib","torch")},
        },
        "environment":relevant_env,
        "input_files":inputs,
        "source_files":sources,
        "executables":executables,
        "unit_contracts":_json_safe_value(unit_contracts or {}),
        "training_descriptor_provenance":_json_safe_value(
            _TRAIN_DESCRIPTOR_PROVENANCE),
    }

def _write_manifest_cache(cache_path, manifest, rec):
    try:
        out={k:_json_safe_value(v) for k,v in rec.items()}
        out["_ok"]=True; out["_manifest"]=manifest
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, sort_keys=True)
    except Exception:
        pass

def _xtb_row_for_smiles(smi, cols, xtb_bin, cache_dir, omp_threads, timeout):
    """Full xTB feature row for one SMILES (cached by computation manifest).
    Returns a list aligned to `cols`, or None on embed/xtb failure."""
    import xtb_descriptors as XTB, tempfile, shutil as _sh
    mm = MolFromSmiles(smi)
    can = MolToSmiles(mm) if mm else smi
    if mm is None: return None
    work = tempfile.mkdtemp(prefix="xtbcand_")
    try:
        xyz = os.path.join(work, "m.xyz")
        # v23: shared candidate geometry — built ONCE, reused by sTDA/overlap.
        _geom = get_or_make_candidate_geometry(
            can, _CAND_GEOM_CACHE_DIR, _CAND_GEOM_XTB_BIN, _CAND_GEOM_OPT,
            _CAND_GEOM_OPT_TIMEOUT, omp_threads)
        if _geom is None: return None
        _sh.copy2(_geom, xyz)
        manifest={
            "schema":"mr_tadf_candidate_xtb_v2",
            "canonical_smiles":can,
            "geometry_sha256":_sha256_file(xyz),
            "geometry_generation":{
                "rdkit_embed":"ETKDGv3_then_random_fallback",
                "rdkit_seed":SEED,
                "mmff_max_iters":500,
                "candidate_xtb_opt":bool(_CAND_GEOM_OPT and _CAND_GEOM_XTB_BIN),
                "candidate_xtb_opt_method":"GFN2-xTB --opt normal" if _CAND_GEOM_OPT else None,
                "candidate_xtb_opt_executable":_exe_manifest(_CAND_GEOM_XTB_BIN),
            },
            "method":"GFN2-xTB single point",
            "gfn":2,
            "xtb_executable":_exe_manifest(xtb_bin),
            "timeout_s":timeout,
            "parser":_module_manifest(XTB, "xtb_descriptors_v3"),
            "columns":list(cols),
        }
        cache=_cache_file_for_manifest(cache_dir, manifest)
        rec=_read_manifest_cache(cache, manifest)
        if rec is not None:
            return [rec.get(c, np.nan) for c in cols]
        out = XTB.run_xtb_raw(xyz, xtb_bin, gfn=2, omp_threads=omp_threads, timeout=timeout)
        parsed = XTB.parse_xtb(out)
        if parsed.get("E_HOMO") is None or parsed.get("E_LUMO") is None:
            return None
        rec = dict(parsed)
        rec.update(XTB.cdft_descriptors(parsed))
        rec.update(XTB.structural_features(xyz))
        rec["gap_recompute"] = parsed["E_LUMO"] - parsed["E_HOMO"]
        rec["E_total_per_atom"] = (parsed["E_total_Eh"]/rec["n_atoms"]
                                   if parsed.get("E_total_Eh") and rec.get("n_atoms") else np.nan)
        _write_manifest_cache(cache, manifest, rec)
        return [rec.get(c, np.nan) for c in cols]
    finally:
        _sh.rmtree(work, ignore_errors=True)

def xtb_features_for_smiles(smiles_list, cols, xtb_bin, cache_dir,
                            n_workers, omp_threads=2, timeout=600):
    """Compute xTB feature rows for a list of SMILES (parallel, cached).
    Returns an (n × len(cols)) array; rows that failed stay NaN (imputed by
    the caller). WARNING: this runs a GFN2 single point per molecule — for
    thousands of candidates it is slow; use a small --n_candidates or rely on
    the cache across runs."""
    os.makedirs(cache_dir, exist_ok=True)
    out = np.full((len(smiles_list), len(cols)), np.nan, dtype=np.float64)
    def _w(i):
        return i, _xtb_row_for_smiles(smiles_list[i], cols, xtb_bin,
                                      cache_dir, omp_threads, timeout)
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as ex:
        for i, row in ex.map(_w, range(len(smiles_list))):
            if row is not None: out[i] = row
    _block_health("xTB", out, len(smiles_list), side="candidate")
    return out

# ═══════════════════════════════════════════════════════════════════
#  v19: OPTIONAL sTDA-xTB EXCITED-STATE FEATURE AUGMENTATION
#       (--use_stda_descriptors)
# ═══════════════════════════════════════════════════════════════════
# sTDA-xTB (xtb4stda → stda) actually computes the vertical singlet/triplet
# spectrum, so its descriptors are cheap *excited-state* physics — far more
# predictive of the excited-state targets than ground-state xTB or 2D
# descriptors. Verified leave-family-out (oof_experiment.py / _experiment2):
#   Singlets   OOF R²  0.37 → 0.65
#   DeltaEST           0.33 → 0.40
#   T2-T1             -0.00 → 0.14
#   OscStr            -0.30 → 0.10
# This is multi-fidelity / feature-augmentation learning — NOT leakage: the
# columns come from an independent sTDA-xTB calculation on the geometry, not
# from the TD-DFT labels. (Naïve Δ-learning — subtracting the cheap sTDA ΔEST
# estimate — is intentionally NOT implemented: it injected bias and *hurt*
# ΔEST/T2-T1/Singlets in testing; only feature augmentation is robust.)
#
#   training molecules : read precomputed sTDA descriptors from
#                        --stda_descriptors_file (produced by a3.sh /
#                        parse_stda_xtb_important_descriptors.py), merged by Name.
#   candidates         : have no precomputed geometry, so the full sTDA chain
#                        runs ON THE FLY — RDKit ETKDG embed + MMFF, then
#                        xtb4stda + stda(singlet) + stda(triplet) + the SAME
#                        parser — cached by a geometry/tool/parser manifest. Failed rows
#                        are imputed for audit predictions but excluded from ranking.
def _stda_numeric_cols(sdf):
    return [c for c in sdf.columns
            if c != "Name" and pd.api.types.is_numeric_dtype(sdf[c])]

_STDA_CONFIG_COLUMN_ALIASES={
    "S1_T1_config_overlap":"S1_T1_config_weight_cosine",
    "S1_T2_config_overlap":"S1_T2_config_weight_cosine",
}
def _canonicalize_stda_descriptor_columns(sdf):
    """Migrate legacy misleading config-overlap names to explicit cosines.

    If a file contains both names, accept it only when their numeric values
    agree exactly within floating-point tolerance; conflicting duplicate
    scientific features fail loudly.
    """
    out=sdf.copy()
    for old,new in _STDA_CONFIG_COLUMN_ALIASES.items():
        if old not in out.columns:
            continue
        if new in out.columns:
            a=pd.to_numeric(out[old],errors="coerce").to_numpy(dtype=np.float64)
            b=pd.to_numeric(out[new],errors="coerce").to_numpy(dtype=np.float64)
            if not np.allclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=True):
                raise ValueError(
                    f"sTDA descriptor CSV contains conflicting legacy/canonical "
                    f"columns: {old!r} and {new!r}")
            out=out.drop(columns=[old])
        else:
            out=out.rename(columns={old:new})
        log.warning("  Migrated legacy sTDA feature name %s -> %s; the value is "
                    "a cosine similarity between squared-amplitude "
                    "configuration-weight distributions, not a signed overlap.",
                    old,new)
    return out

def load_stda_train_block(names, csv_path, return_raw=False,
                          duplicate_conflict_policy="error"):
    """(Xs, cols, imputer) for training molecules looked up by Name in the
    precomputed sTDA-xTB descriptor CSV. Missing/failed rows are median-
    imputed; the imputer is reused for candidates to avoid train/serve skew.
    Mirrors load_xtb_train_block exactly. If return_raw=True, also return the
    NaN-preserving matrix for fold-local CV imputation."""
    sdf=_canonicalize_stda_descriptor_columns(pd.read_csv(csv_path))
    sdf=_normalize_name_column(sdf, "sTDA descriptor CSV")
    sdf=_dedup_on_name(sdf, "sTDA descriptor CSV",
                       conflict_policy=duplicate_conflict_policy)
    cols=_stda_numeric_cols(sdf); sdf=sdf.set_index("Name")
    key=[str(n).strip() for n in names]
    Xs=sdf.reindex(key)[cols].to_numpy(dtype=np.float64)
    _block_health("sTDA", Xs, len(key), side="train")
    imp=_median_imputer().fit(Xs)
    Xi=imp.transform(Xs)
    return (Xi, cols, imp, Xs) if return_raw else (Xi, cols, imp)

def find_stda_exes(xtb4stda_bin=None, stda_bin=None):
    """Locate xtb4stda + stda executables (reuses stda_descriptors._find_exe)."""
    import stda_descriptors as _STDAM
    x=_STDAM._find_exe(["xtb4stda"], xtb4stda_bin)
    s=_STDAM._find_exe(["stda","stda_v1.6.3","stda_v1.6.1"], stda_bin)
    return x, s

def _run_stda_chain(xyz_path, xtb4stda, stda, workdir, ewin=10.0,
                    omp_threads=2, timeout=600):
    """Run the a3.sh chain for one geometry, leaving the four parser inputs
    (tda_singlet.dat, tda_triplet.dat, stda_singlet.out, stda_triplet.out)
    in `workdir`. Returns True on success. xtb4stda needs its parameter
    directory on PATH / XTB4STDAHOME; we add both binary dirs to PATH and
    default XTB4STDAHOME to the xtb4stda install dir if unset."""
    import subprocess, shutil as _sh
    bin_x=os.path.dirname(xtb4stda); bin_s=os.path.dirname(stda)
    env=os.environ.copy()
    env["PATH"]=bin_x+os.pathsep+bin_s+os.pathsep+env.get("PATH","")
    env.setdefault("XTB4STDAHOME", bin_x)
    env["OMP_NUM_THREADS"]=str(omp_threads); env["MKL_NUM_THREADS"]=str(omp_threads)
    env["OMP_STACKSIZE"]="1G"
    _sh.copy2(xyz_path, os.path.join(workdir, "input.xyz"))
    tda_path=os.path.join(workdir, "tda.dat")
    wfn_path=os.path.join(workdir, "wfn.xtb")
    def _remove_if_exists(path):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
    try:
        # 1) wavefunction (xtb4stda → wfn.xtb)
        _remove_if_exists(wfn_path)
        x=subprocess.run([xtb4stda, "input.xyz"], cwd=workdir, env=env,
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout)
        if x.returncode != 0 or not os.path.isfile(wfn_path):
            return False
        # 2) singlets
        _remove_if_exists(tda_path)
        s=subprocess.run([stda, "-xtb", "-e", str(ewin)], cwd=workdir, env=env,
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout)
        with open(os.path.join(workdir,"stda_singlet.out"),"w",encoding="utf-8") as fh:
            fh.write((s.stdout or "")+"\n"+(s.stderr or ""))
        if s.returncode != 0 or not os.path.isfile(tda_path):
            return False
        _sh.copy2(tda_path, os.path.join(workdir,"tda_singlet.dat"))
        # 3) triplets
        _remove_if_exists(tda_path)
        t=subprocess.run([stda, "-xtb", "-t", "-e", str(ewin)], cwd=workdir, env=env,
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout)
        with open(os.path.join(workdir,"stda_triplet.out"),"w",encoding="utf-8") as fh:
            fh.write((t.stdout or "")+"\n"+(t.stderr or ""))
        if t.returncode != 0 or not os.path.isfile(tda_path):
            return False
        _sh.copy2(tda_path, os.path.join(workdir,"tda_triplet.dat"))
        return True
    except Exception:
        return False

def _stda_row_for_smiles(smi, cols, xtb4stda, stda, cache_dir,
                         omp_threads, timeout, ewin):
    """Full sTDA descriptor row for one SMILES (cached by computation manifest).
    Returns a list aligned to `cols`, or None on embed/run/parse failure."""
    import tempfile, shutil as _sh
    import parse_stda_xtb_important_descriptors as _STDAP
    mm=MolFromSmiles(smi); can=MolToSmiles(mm) if mm else smi
    if mm is None: return None
    work=tempfile.mkdtemp(prefix="stdacand_")
    try:
        xyz=os.path.join(work, "m.xyz")
        # v23: reuse the shared candidate geometry (cache hit if xTB block ran).
        _geom = get_or_make_candidate_geometry(
            can, _CAND_GEOM_CACHE_DIR, _CAND_GEOM_XTB_BIN, _CAND_GEOM_OPT,
            _CAND_GEOM_OPT_TIMEOUT, omp_threads)
        if _geom is None: return None
        _sh.copy2(_geom, xyz)
        manifest={
            "schema":"mr_tadf_candidate_stda_v2",
            "canonical_smiles":can,
            "geometry_sha256":_sha256_file(xyz),
            "geometry_generation":{
                "rdkit_embed":"ETKDGv3_then_random_fallback",
                "rdkit_seed":SEED,
                "mmff_max_iters":500,
                "candidate_xtb_opt":bool(_CAND_GEOM_OPT and _CAND_GEOM_XTB_BIN),
                "candidate_xtb_opt_method":"GFN2-xTB --opt normal" if _CAND_GEOM_OPT else None,
                "candidate_xtb_opt_executable":_exe_manifest(_CAND_GEOM_XTB_BIN),
            },
            "method":"xtb4stda+stda",
            "ewin_eV":float(ewin),
            "xtb4stda_executable":_exe_manifest(xtb4stda),
            "stda_executable":_exe_manifest(stda),
            "timeout_s":timeout,
            "parser":_module_manifest(_STDAP, "parse_stda_xtb_important_descriptors_v5"),
            "columns":list(cols),
        }
        cache=_cache_file_for_manifest(cache_dir, manifest)
        rec=_read_manifest_cache(cache, manifest)
        if rec is not None:
            return [rec.get(c, np.nan) for c in cols]
        if not _run_stda_chain(xyz, xtb4stda, stda, work,
                               ewin=ewin, omp_threads=omp_threads, timeout=timeout):
            return None
        rec=_STDAP.parse_one(_cache_key_from_manifest(manifest), work)
        # require at least the core excited-state energies to be parseable
        if not np.isfinite(rec.get("S1_stda_xtb_eV", np.nan)) or \
           not np.isfinite(rec.get("T1_stda_xtb_eV", np.nan)):
            return None
        _write_manifest_cache(cache, manifest, rec)
        return [rec.get(c, np.nan) for c in cols]
    finally:
        _sh.rmtree(work, ignore_errors=True)

def stda_features_for_smiles(smiles_list, cols, xtb4stda, stda, cache_dir,
                             n_workers, omp_threads=2, timeout=600, ewin=10.0):
    """sTDA-xTB feature rows for a list of SMILES (parallel, cached). Returns
    an (n × len(cols)) array; failed rows stay NaN (imputed by the caller).
    WARNING: runs xtb4stda + 2× stda per molecule — much heavier than GS xTB.
    Use a modest --n_candidates; the cache is reused across runs."""
    os.makedirs(cache_dir, exist_ok=True)
    out=np.full((len(smiles_list), len(cols)), np.nan, dtype=np.float64)
    def _w(i):
        return i, _stda_row_for_smiles(smiles_list[i], cols, xtb4stda, stda,
                                       cache_dir, omp_threads, timeout, ewin)
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as ex:
        for i, row in ex.map(_w, range(len(smiles_list))):
            if row is not None: out[i]=row
    _block_health("sTDA", out, len(smiles_list), side="candidate")
    return out

# ═══════════════════════════════════════════════════════════════════
#  v20 (b): HEAVY-ATOM-POSITION DESCRIPTORS (cheap, SMILES-only)
# ═══════════════════════════════════════════════════════════════════
# Spin–orbit coupling of the π-states is large only when a heavy atom sits
# ON (or directly adjacent to) the conjugated MR core — a pendant heavy atom
# far from the frontier density contributes little. The global Σ Z⁴ already
# in the GS-xTB block captures "how heavy" but NOT "where". These topological
# descriptors capture POSITION relative to the MR core and the acceptor
# (B / carbonyl), which is exactly what the SOC hurdle's stage-1 classifier
# needs. All are computed from SMILES via RDKit + the pipeline's own
# `_get_core`, so they are cheap and identical for training and candidates
# (no geometry, no external files, no on-the-fly QC).
_HEAVY_POS_COLS=[
    "hp_n_Se","hp_n_Te","hp_n_P","hp_n_S","hp_maxZ",
    "hp_n_heavy_chalc_in_core","hp_frac_heavy_chalc_in_core",
    "hp_min_dist_heavyZ34_to_core","hp_min_dist_heavyZ34_to_acceptor",
    "hp_n_heavy_adjacent_core","hp_n_heavy_in_aromatic_ring",
    "hp_heavy_on_core_flag",
]
def _acceptor_atoms(mol, core):
    """Indices of LUMO/acceptor atoms in the core: aromatic B + carbonyl-C."""
    acc=set(i for i in core if mol.GetAtomWithIdx(i).GetAtomicNum()==5)
    cp=Chem.MolFromSmarts("[#6X3](=[OX1])")
    if cp is not None and mol.HasSubstructMatch(cp):
        for m in mol.GetSubstructMatches(cp):
            if m[0] in core: acc.add(m[0])
    return acc
def heavy_atom_position_features(smi):
    """Topological heavy-atom-position descriptor dict for one SMILES.
    Returns a dict keyed by _HEAVY_POS_COLS; all-NaN on parse failure."""
    nan=float("nan")
    m=MolFromSmiles(smi) if isinstance(smi,str) else None
    if m is None:
        return {c:nan for c in _HEAVY_POS_COLS}
    Z={a.GetIdx():a.GetAtomicNum() for a in m.GetAtoms()}
    n_Se=sum(1 for z in Z.values() if z==34)
    n_Te=sum(1 for z in Z.values() if z==52)
    n_P =sum(1 for z in Z.values() if z==15)
    n_S =sum(1 for z in Z.values() if z==16)
    maxZ=max(Z.values()) if Z else 0
    try:
        core=_get_core(m)
    except Exception:
        core=frozenset()
    heavy=[i for i,z in Z.items() if z in (34,52)]
    n_heavy=len(heavy)
    n_heavy_in_core=sum(1 for i in heavy if i in core)
    frac_in_core=(n_heavy_in_core/n_heavy) if n_heavy else 0.0
    def _min_dist(targets):
        if not heavy or not targets: return nan
        best=999
        for i in heavy:
            for t in targets:
                d=_gdist(m,i,{t}) if i!=t else 0
                if d<best: best=d
        return float(best) if best<999 else nan
    min_d_core=0.0 if n_heavy_in_core>0 else _min_dist(core)
    acc=_acceptor_atoms(m,core) if core else set()
    min_d_acc=_min_dist(acc)
    n_adj_core=0
    for i in heavy:
        if i in core: continue
        if any(nb.GetIdx() in core for nb in m.GetAtomWithIdx(i).GetNeighbors()):
            n_adj_core+=1
    n_heavy_arom=sum(1 for i in heavy if m.GetAtomWithIdx(i).GetIsAromatic())
    on_core=1.0 if n_heavy_in_core>0 else 0.0
    return {
        "hp_n_Se":float(n_Se),"hp_n_Te":float(n_Te),"hp_n_P":float(n_P),
        "hp_n_S":float(n_S),"hp_maxZ":float(maxZ),
        "hp_n_heavy_chalc_in_core":float(n_heavy_in_core),
        "hp_frac_heavy_chalc_in_core":float(frac_in_core),
        "hp_min_dist_heavyZ34_to_core":(min_d_core if min_d_core==min_d_core else nan),
        "hp_min_dist_heavyZ34_to_acceptor":(min_d_acc if min_d_acc==min_d_acc else nan),
        "hp_n_heavy_adjacent_core":float(n_adj_core),
        "hp_n_heavy_in_aromatic_ring":float(n_heavy_arom),
        "hp_heavy_on_core_flag":float(on_core),
    }
def heavy_pos_block(smiles_list, n_workers=1):
    """(n × len(_HEAVY_POS_COLS)) array of heavy-atom-position features.
    Parse failures stay NaN for the caller's median imputer."""
    out=np.full((len(smiles_list), len(_HEAVY_POS_COLS)), np.nan, dtype=np.float64)
    for i,s in enumerate(smiles_list):
        d=heavy_atom_position_features(s)
        out[i]=[d.get(c, np.nan) for c in _HEAVY_POS_COLS]
    _block_health("heavy-pos", out, len(smiles_list))
    return out

# ═══════════════════════════════════════════════════════════════════
#  v20 (b): Λ (overlap) / Δr (charge-transfer length) DESCRIPTORS
# ═══════════════════════════════════════════════════════════════════
# Frontier HOMO→LUMO coefficient-overlap and CT-length heuristics are fast
# proxies for the canonical Λ/Δr descriptors of ΔE_ST / CT character. They
# atom-condense Molden MO coefficients from `xtb --molden`; no AO overlap
# matrix is used, so they are screening features rather than rigorous
# Mulliken/Löwdin populations or quantitative orbital-overlap analyses. Parsed
# by the standalone, self-checking `stda_overlap` module: ANY inconsistency
# yields NaN → median-imputed, never crashes.
#   training molecules : geometry from --overlap_xyz_dir/<Name>.xyz when
#                        present, else RDKit-embedded from SMILES.
#   candidates         : RDKit-embedded from SMILES.
# Cached by a manifest covering geometry, tool, parser, and descriptor columns.
try:
    import stda_overlap as _STDAOV
    _OVERLAP_COLS=list(_STDAOV.OVERLAP_COLS)
except Exception:
    _STDAOV=None
    # Keep in sync with stda_overlap.OVERLAP_COLS (Λ/Δr frontier + ζ-weighted
    # SOC-proxy + transition-dipole/fOSC columns). Only used if the module
    # fails to import (then the block no-ops anyway since _STDAOV is None).
    _OVERLAP_COLS=["Lambda_HL","dr_HL_ang","Lambda_HLp1","dr_HLp1_ang",
                   "soc_homo_zeta_rho","soc_lumo_zeta_rho",
                   "soc_geom_zeta_rho","soc_max_atom_zeta_rho",
                   "soc_heavy_frontier_frac",
                   "mu_HL_eA","fosc_HL_proxy","qnorm_HL",
                   "mu_HLp1_eA","fosc_HLp1_proxy"]

def _xtb_molden(xyz_path, xtb_bin, workdir, omp_threads=2, timeout=600):
    """Run `xtb <xyz> --molden --sp` in workdir; return path to molden.input
    or None."""
    import subprocess, shutil as _sh
    env=os.environ.copy()
    env["OMP_NUM_THREADS"]=str(omp_threads); env["MKL_NUM_THREADS"]=str(omp_threads)
    env["XTBHOME"]=workdir; env["OMP_STACKSIZE"]="1G"
    _sh.copy2(xyz_path, os.path.join(workdir,"input.xyz"))
    try:
        r=subprocess.run([xtb_bin,"input.xyz","--molden","--sp"], cwd=workdir, env=env,
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout)
    except Exception:
        return None
    mp=os.path.join(workdir,"molden.input")
    # Explicit success gate (matches _run_stda_chain): a nonzero exit means the
    # single point did not converge — a partial/garbage molden would otherwise
    # be parsed into Λ/Δr/SOC-proxy descriptors. Fail -> caller median-imputes.
    if r.returncode != 0 or not os.path.isfile(mp):
        if r.returncode != 0:
            log.warning("xtb --molden exited %d for %s", r.returncode,
                        os.path.basename(str(xyz_path)))
        return None
    return mp

def _overlap_row(can_smiles, name, xtb_bin, cache_dir, xyz_dir=None,
                 omp_threads=2, timeout=600):
    """Λ/Δr row for one molecule (manifest-cached). Geometry preference:
    xyz_dir/<name>.xyz then RDKit embed of can_smiles. Returns list aligned
    to _OVERLAP_COLS or None."""
    if _STDAOV is None or xtb_bin is None: return None
    import tempfile, shutil as _sh
    work=tempfile.mkdtemp(prefix="ovl_")
    try:
        xyz=None; geom_source=None
        if xyz_dir and name:
            cand=os.path.join(xyz_dir, f"{name}.xyz")
            if os.path.isfile(cand):
                xyz=cand; geom_source="xyz_dir"
        if xyz is None:
            # v23: GENERATED candidate (no xyz_dir geometry) → reuse the shared
            # candidate geometry built by the xTB/sTDA blocks. Training molecules
            # take the xyz_dir branch above and never reach here.
            xyz=os.path.join(work,"m.xyz")
            _geom = get_or_make_candidate_geometry(
                can_smiles, _CAND_GEOM_CACHE_DIR, _CAND_GEOM_XTB_BIN,
                _CAND_GEOM_OPT, _CAND_GEOM_OPT_TIMEOUT, omp_threads)
            if _geom is None: return None
            _sh.copy2(_geom, xyz)
            geom_source="rdkit_embed"
        manifest={
            "schema":"mr_tadf_overlap_molden_v3",
            "canonical_smiles":can_smiles,
            "name":str(name) if name is not None else None,
            "geometry_source":geom_source,
            "geometry_sha256":_sha256_file(xyz),
            "geometry_generation":(
                None if geom_source=="xyz_dir" else {
                    "rdkit_embed":"ETKDGv3_then_random_fallback",
                    "rdkit_seed":SEED,
                    "mmff_max_iters":500,
                    "candidate_xtb_opt":bool(_CAND_GEOM_OPT and _CAND_GEOM_XTB_BIN),
                    "candidate_xtb_opt_method":"GFN2-xTB --opt normal" if _CAND_GEOM_OPT else None,
                    "candidate_xtb_opt_executable":_exe_manifest(_CAND_GEOM_XTB_BIN),
                }),
            "method":"xtb --molden --sp",
            "xtb_executable":_exe_manifest(xtb_bin),
            "timeout_s":timeout,
            "parser":_module_manifest(_STDAOV, "stda_overlap_v3"),
            "population_model":getattr(_STDAOV, "POPULATION_MODEL", None),
            "soc_weighting_model":getattr(_STDAOV, "SOC_WEIGHTING_MODEL", None),
            "columns":list(_OVERLAP_COLS),
        }
        cache=_cache_file_for_manifest(cache_dir, manifest)
        rec=_read_manifest_cache(cache, manifest)
        if rec is not None:
            return [rec.get(c, np.nan) for c in _OVERLAP_COLS]
        mp=_xtb_molden(xyz, xtb_bin, work, omp_threads, timeout)
        if mp is None: return None
        d=_STDAOV.overlap_from_molden(mp)
        if not (isinstance(d.get("Lambda_HL"),float) and d["Lambda_HL"]==d["Lambda_HL"]):
            return None
        _write_manifest_cache(cache, manifest, d)
        return [d.get(c, np.nan) for c in _OVERLAP_COLS]
    finally:
        _sh.rmtree(work, ignore_errors=True)

def overlap_block_train(names, smiles_list, xtb_bin, cache_dir, xyz_dir,
                        n_workers=4, omp_threads=2, timeout=600):
    """(n × len(_OVERLAP_COLS)) Λ/Δr array for training molecules (parallel,
    cached). Uses precomputed geometries from xyz_dir when available."""
    os.makedirs(cache_dir, exist_ok=True)
    out=np.full((len(smiles_list), len(_OVERLAP_COLS)), np.nan, dtype=np.float64)
    def _w(i):
        m=MolFromSmiles(smiles_list[i]) if smiles_list[i] else None
        can=MolToSmiles(m) if m else smiles_list[i]
        return i, _overlap_row(can, str(names[i]).strip(), xtb_bin, cache_dir,
                               xyz_dir, omp_threads, timeout)
    with ThreadPoolExecutor(max_workers=max(1,n_workers)) as ex:
        for i,row in ex.map(_w, range(len(smiles_list))):
            if row is not None: out[i]=row
    _block_health("overlap", out, len(smiles_list), side="train")
    return out

def overlap_block_cands(smiles_list, xtb_bin, cache_dir, n_workers=4,
                        omp_threads=2, timeout=600):
    """(n × len(_OVERLAP_COLS)) Λ/Δr for candidates (embed + xtb --molden)."""
    os.makedirs(cache_dir, exist_ok=True)
    out=np.full((len(smiles_list), len(_OVERLAP_COLS)), np.nan, dtype=np.float64)
    def _w(i):
        m=MolFromSmiles(smiles_list[i]) if smiles_list[i] else None
        can=MolToSmiles(m) if m else smiles_list[i]
        return i, _overlap_row(can, None, xtb_bin, cache_dir, None,
                               omp_threads, timeout)
    with ThreadPoolExecutor(max_workers=max(1,n_workers)) as ex:
        for i,row in ex.map(_w, range(len(smiles_list))):
            if row is not None: out[i]=row
    _block_health("overlap", out, len(smiles_list), side="candidate")
    return out

# ═══════════════════════════════════════════════════════════════════
#  MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════
def _dgpu():
    try:
        import subprocess; r=subprocess.run(["nvidia-smi"],capture_output=True,timeout=5)
        if r.returncode!=0: return "cpu"
    except Exception: return "cpu"
    try:
        t=xgb.XGBRegressor(n_estimators=1,max_depth=1,device="cuda",tree_method="hist",verbosity=0)
        t.fit(np.array([[1.,2.],[3.,4.]]),np.array([0.,1.])); t.predict(np.array([[1.,2.]])); return "cuda"
    except Exception: return "cpu"
def _t1(a):
    # v16.1: tuple is (Xs, y, sw, bp, mi, sd) where sw is an optional
    # sample-weight vector or None. Backward-compatible — callers that
    # don't supply weights should pass sw=None.
    Xs,y,sw,bp,mi,sd=a; p=bp.copy(); p["random_state"]=sd+mi
    rng=np.random.RandomState(sd+mi); p["subsample"]=rng.uniform(0.7,0.9)
    p["colsample_bytree"]=rng.uniform(0.6,0.8)
    if p.get("device")=="cuda": p["n_jobs"]=1
    idx=rng.choice(len(Xs),len(Xs),replace=True)
    m=xgb.XGBRegressor(**p)
    if sw is not None:
        m.fit(Xs[idx],y[idx],sample_weight=np.asarray(sw)[idx])
    else:
        m.fit(Xs[idx],y[idx])
    # v20.1 (stacking-leakage fix): record the UNIQUE in-bag training rows so
    # StackedEnsemble can build leakage-free OUT-OF-BAG meta-features (a row is
    # OOB for every bag whose bootstrap did not sample it). In-process threads
    # → the attribute travels with the model; harmless for non-stacking uses.
    m._mr_inbag=np.unique(idx)
    return m
def train_ens(X,y,n=20,lb="",mt=None,sample_weight=None,quiet=False):
    """Train a bagged-XGB ensemble.

    v16.1: optional sample_weight vector (length len(X)) is forwarded
    to the underlying XGBRegressor.fit calls and applied per bootstrap.
    Used by the label-source-weighting pathway. None preserves legacy
    behaviour (uniform weights).

    v17: sample_weight may be any 1-D sequence (list, tuple, ndarray);
    it is normalised to ndarray once and length-checked up front so a
    mis-sized vector produces a clear ValueError instead of an opaque
    IndexError from inside a worker thread.

    v18: `quiet` skips the internal 5-fold cross_val_score diagnostic and
    downgrades logging. Used when train_ens is called repeatedly inside the
    leave-group-out CV (where an extra 5-fold CV per outer fold would be
    pure wasted compute and log spam).
    """
    dev=_dgpu()
    if not quiet: log.info("Train(%d) %s [%s]",n,lb,dev)
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.ndim != 1 or sample_weight.shape[0] != len(X):
            raise ValueError(
                f"train_ens({lb}): sample_weight has shape "
                f"{sample_weight.shape}, expected ({len(X)},)")
    sc=StandardScaler(); Xs=sc.fit_transform(X)
    bp=dict(n_estimators=600,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.7,
            reg_alpha=0.1,reg_lambda=1.0,min_child_weight=3,device=dev,tree_method="hist",
            random_state=SEED,n_jobs=-1)
    if not quiet:
        cv=cross_val_score(xgb.XGBRegressor(**bp),Xs,y,cv=5,scoring="neg_mean_absolute_error")
        log.info("  CV MAE:%.4f±%.4f",-cv.mean(),cv.std())
    if mt is None: mt=min(4 if dev=="cuda" else mp.cpu_count(),n)
    t0=time.time()
    with ThreadPoolExecutor(max_workers=mt) as ex:
        ens=list(ex.map(_t1,[(Xs,y,sample_weight,bp,i,SEED) for i in range(n)]))
    if not quiet: log.info("  Trained in %.1fs",time.time()-t0)
    return ens,sc
def pred_unc(ens,sc,X):
    Xs=sc.transform(X); p=np.empty((len(ens),Xs.shape[0]),dtype=np.float32)
    for i,m in enumerate(ens): p[i]=m.predict(Xs)
    return p.mean(0).astype(np.float64),p.std(0).astype(np.float64)

# ═══════════════════════════════════════════════════════════════════
#  v19: OUTPUT-TRANSFORM-AWARE SURROGATE WRAPPER
# ═══════════════════════════════════════════════════════════════════
# A `Surrogate` bundles (fitted model, fitted scaler, its base (μ,σ)
# predictor, optional monotone OUTPUT transform). Its `.predict(X)` ALWAYS
# returns (μ, σ) in LINEAR target units, regardless of whether the model was
# trained in a transformed space. This lets us:
#   • train the two SOC targets in asinh (signed-log) space — which fixes
#     their catastrophic linear-space leave-family-out R² (heavy-tailed
#     SOC spanning 0→270 cm⁻¹), see oof_experiment2.py — while every
#     downstream consumer (TADF FoM, feasibility gates, output columns)
#     keeps seeing LINEAR predictions in the declared SOC units; and
#   • give every target the SAME prediction interface so a single global
#     `pred_fn = pred_surrogate` works at all call sites unchanged.
# The σ is propagated through the inverse transform by the delta method
# (σ_linear ≈ |g'(μ_t)|·σ_t with g = sinh for the asinh transform).
def _asinh(y): return np.arcsinh(np.asarray(y, dtype=np.float64))
def _sinh(u):  return np.sinh(np.asarray(u, dtype=np.float64))
def _cosh(u):  return np.cosh(np.asarray(u, dtype=np.float64))

# v20.1 (review fix 1b): capped Jensen-corrected inverse of the asinh (signed-log)
# transform. A model trained on u=asinh(y) and predicting (μ_u, σ_u) has a
# median back-transform sinh(μ_u); under an approximate normal model, the mean
# of sinh(U) for
# U~N(μ_u, σ_u²) carries a Jensen term:
#     E[sinh U] = sinh(μ_u) · exp(σ_u²/2)
# (since E[e^{±U}] = e^{±μ_u + σ_u²/2}). Omitting exp(σ_u²/2) systematically
# UNDER-estimates the magnitude (the heavier the tail / larger σ_u, the more).
# We apply the correction but cap σ_u²/2 at _ASINH_BIAS_CAP so a large or
# poorly-calibrated σ_u (common for the heavy-tailed SOC bag) cannot blow the
# mean up. Set _ASINH_MEAN_CORRECT=False to recover the legacy median.
# The delta-method linear σ ( |cosh(μ_u)|·σ_u ) is unchanged and, crucially,
# is computed from μ_u BEFORE it is overwritten.
_ASINH_MEAN_CORRECT = True
# Cap on σ_u²/2. Doubles as SHRINKAGE: the Jensen mean-correction is least
# trustworthy exactly where σ_u is large (low-confidence prediction + the bag
# σ_u under-estimates the true predictive σ), so we bound the factor at
# e^0.5≈1.65. Confident predictions (σ_u≲1) are corrected ~fully; uncertain
# ones are not inflated unboundedly. Raise toward 2.0 for the full parametric
# correction, or set _ASINH_MEAN_CORRECT=False for the legacy median.
_ASINH_BIAS_CAP     = 0.5     # cap on σ_u²/2  ⇒  correction factor ≤ e^0.5 ≈ 1.65
def _asinh_inverse(mu_u, sig_u):
    """Return (mu_linear, sig_linear) from (μ_u, σ_u) in asinh space.
    Capped Jensen-corrected under approximate normality when
    _ASINH_MEAN_CORRECT, else median."""
    mu_u  = np.asarray(mu_u,  dtype=np.float64)
    sig_u = np.asarray(sig_u, dtype=np.float64)
    sig_lin = np.abs(np.cosh(mu_u)) * sig_u           # delta-method (uses μ_u)
    if _ASINH_MEAN_CORRECT:
        corr = np.exp(np.minimum(0.5 * sig_u**2, _ASINH_BIAS_CAP))
    else:
        corr = 1.0
    mu_lin = np.sinh(mu_u) * corr
    return mu_lin, sig_lin

# ── v20 (#7b): per-target feature selection ("denoising") ─────────────
# Some targets (notably OscStr) carry strong signal in a FEW descriptors
# (e.g. fS1_stda ρ=0.61, mu_HL transition dipole ρ=0.55) but are diluted by
# ~190 mostly-irrelevant columns, which lets a flexible model fit noise and
# hurts leave-family-out R². `select_feature_mask` keeps only the top-k most
# important features (by a quick XGB-importance gate fit on the SUPPLIED
# (X,y) — so when called per CV fold it sees only that fold's training data,
# no leakage). Returns a boolean mask over columns.
def select_feature_mask(X, y, top_k=40, n_est=200, seed=SEED):
    """Boolean column mask keeping the top_k XGB-importance features. If
    X has <= top_k columns, keeps all. Robust: any failure → keep all."""
    p=X.shape[1]
    if p<=top_k: return np.ones(p, dtype=bool)
    try:
        sc=StandardScaler().fit(X); Xs=sc.transform(X)
        m=xgb.XGBRegressor(n_estimators=n_est, max_depth=4, learning_rate=0.08,
                           subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
                           reg_lambda=1.0, tree_method="hist", n_jobs=-1,
                           random_state=seed)
        m.fit(Xs, np.asarray(y,dtype=np.float64))
        imp=np.asarray(m.feature_importances_, dtype=np.float64)
        if not np.isfinite(imp).any() or imp.sum()<=0:
            return np.ones(p, dtype=bool)
        keep=np.argsort(-imp)[:top_k]
        mask=np.zeros(p, dtype=bool); mask[keep]=True
        return mask
    except Exception:
        return np.ones(p, dtype=bool)

class Surrogate:
    """Unified per-target surrogate with optional output transform and
    optional feature mask ("denoising").

    model      : fitted model bundle (list[XGB] | [GPEnsemble] | StackedEnsemble | HurdleSOC)
    scaler     : fitted StandardScaler that `base_pred` expects (fit on the
                 MASKED columns when feat_mask is given)
    base_pred  : callable (model, scaler, X) -> (mu, sigma)  [pred_unc / _gpr / _stacked / _hurdle]
    transform  : None  → identity;  "asinh" → model trained on asinh(y),
                 predictions inverse-transformed to linear units via
                 _asinh_inverse (capped Jensen correction; fix 1b).
    feat_mask  : optional boolean column mask; X is sliced to X[:,mask] before
                 prediction so deployment matches training. None → use all cols.
    """
    def __init__(self, model, scaler, base_pred, transform=None, name="",
                 feat_mask=None):
        self.model=model; self.scaler=scaler; self.base_pred=base_pred
        self.transform=transform; self.name=name; self.feat_mask=feat_mask
    def predict(self, X):
        if self.feat_mask is not None:
            X=np.asarray(X)[:, self.feat_mask]
        mu, sig = self.base_pred(self.model, self.scaler, X)
        mu=np.asarray(mu, dtype=np.float64); sig=np.asarray(sig, dtype=np.float64)
        if self.transform=="asinh":
            # v20.1 fix 1b: capped Jensen-corrected inverse + the delta-method
            # linear σ, both via the shared _asinh_inverse helper.
            mu, sig = _asinh_inverse(mu, sig)
        return mu, sig
    @property
    def base_models(self):
        """Underlying tree estimators (for interpretability); [] if none."""
        if isinstance(self.model, StackedEnsemble): return list(self.model.base)
        if isinstance(self.model, HurdleSOC): return self.model.base_models
        if isinstance(self.model, list): return list(self.model)
        return []

def pred_surrogate(surr, _scaler_ignored, X):
    """Drop-in `pred_fn` whose signature matches pred_unc/_gpr/_stacked but
    dispatches to a Surrogate's own (transform-aware) predict. The scaler
    slot is ignored — the Surrogate carries its own fitted scaler."""
    return surr.predict(X)

# ═══════════════════════════════════════════════════════════════════
#  v20 (b): TWO-STAGE (HURDLE) MODEL FOR HEAVY-TAILED SOC TARGETS
# ═══════════════════════════════════════════════════════════════════
# Diagnosis (a4.sh.err + leave-family-out experiment): the SOC targets are
# NOT ordinary regression targets. T2-S1(SOC) has skew≈22, 15% of rows are
# ≤0.05 cm⁻¹ and 27% ≤0.1; T1-S1(SOC) has 42% ≤0.05 cm⁻¹. A single regressor
# (even in asinh space) is dominated by the spike-at-zero and gives negative
# leave-family-out OOF R². Physically, SOC is governed by (1) WHETHER a
# molecule has appreciable spin–orbit coupling — almost entirely a function
# of heavy-atom presence/position and El-Sayed-type state character — and
# (2) the MAGNITUDE given that it is appreciable. This factorises naturally
# into a hurdle (two-part) model:
#
#     E[SOC | x] = P(active|x)·E[SOC|active,x] + P(inactive|x)·E[SOC|inactive]
#
#   Stage 1  classifier  : P(SOC > active_threshold | x)        [XGBClassifier]
#   Stage 2  regressor   : E[g(SOC) | active, x], g = asinh     [bagged XGB]
#
# Predictions are returned in LINEAR target units (the regressor's asinh output
# is inverted internally — mean-CORRECTED via a Jensen term that is CAPPED at
# exp(_ASINH_BIAS_CAP): exact only while σ² ≤ 2·cap and deliberately under-
# applied beyond that to avoid an exp blow-up, so it is APPROXIMATELY — not
# with a capped Jensen correction under approximate normality in asinh space;
# fix 1b), so a HurdleSOC slots into a Surrogate with
# transform=None and every downstream consumer is unchanged.
#
# v20.1 fix 1c: the inactive branch is NOT assumed 0 — it contributes its
# empirical conditional mean m_inactive = E[y|y≤thr] ∈ [0,thr] (and std
# s_inactive). With y = B·R_active + (1−B)·R_inactive, B~Bernoulli(p):
#     E[y]   = p·m_active + (1−p)·m_inactive
#     Var[y] = p·s_active² + (1−p)·s_inactive² + p·(1−p)·(m_active−m_inactive)²
# (recovers the legacy p·s²+p(1−p)·m² when m_inactive=s_inactive=0).
class HurdleSOC:
    """Two-part (hurdle) surrogate for a heavy-tailed, zero-spiked target.

    Operates on ALREADY-SCALED features (the matching scaler is held by the
    enclosing Surrogate, applied by `pred_unc_hurdle`). `predict_mu_sig`
    returns (μ, σ) in LINEAR target units.
    """
    def __init__(self, active_threshold=0.1, n=20, asinh=True, mt=None,
                 seed=SEED):
        self.thr=float(active_threshold); self.n=int(n); self.asinh=bool(asinh)
        self.mt=mt; self.seed=seed
        self.clf=None; self.reg=None
        self.p_active_global=0.0      # fallback P(active)
        self.active_logit_shift=0.0   # scalar base-rate correction for P(active|x)
        self.m_active_global=0.0      # fallback E[g(y)|active]
        self.degenerate=False         # True if too few actives to fit stage-2
        # v20.1 fix 1c: the INACTIVE branch is no longer assumed to be exactly
        # 0. We carry the empirical conditional mean/std of y on the inactive
        # subset (y ≤ thr) so E[y|inactive] = m_inactive ∈ [0, thr] is added
        # back (removes the systematic under-bias, which grows with thr).
        self.m_inactive=0.0           # E[y | y ≤ thr]  (LINEAR units, small)
        self.s_inactive=0.0           # std[y | y ≤ thr] (LINEAR units, small)
    def _g(self, y):
        return np.arcsinh(y) if self.asinh else np.asarray(y, dtype=np.float64)
    def _ginv(self, u):
        return np.sinh(u) if self.asinh else np.asarray(u, dtype=np.float64)
    @staticmethod
    def _mean_std(vals, weights=None):
        vals=np.asarray(vals, dtype=np.float64)
        if vals.size == 0:
            return 0.0, 0.0
        if weights is not None:
            w=np.asarray(weights, dtype=np.float64)
            if w.shape[0] == vals.shape[0] and np.sum(w) > 0:
                mu=float(np.average(vals, weights=w))
                var=float(np.average((vals-mu)**2, weights=w))
                return mu, float(np.sqrt(max(var, 0.0)))
            if w.shape[0] == vals.shape[0]:
                return 0.0, 0.0
        return float(np.mean(vals)), float(np.std(vals))
    @staticmethod
    def _fit_logit_shift(raw_prob, target_mean, weights=None):
        """Shift classifier logits so their weighted mean matches prevalence."""
        q=np.clip(np.asarray(raw_prob,dtype=np.float64),1e-8,1.0-1e-8)
        target=float(np.clip(target_mean,1e-8,1.0-1e-8))
        logits=np.log(q/(1.0-q))
        w=(None if weights is None else np.asarray(weights,dtype=np.float64))
        lo,hi=-30.0,30.0
        for _ in range(80):
            mid=(lo+hi)*0.5
            p=1.0/(1.0+np.exp(-np.clip(logits+mid,-60.0,60.0)))
            avg=float(np.average(p,weights=w)) if w is not None else float(p.mean())
            if avg < target: lo=mid
            else: hi=mid
        return (lo+hi)*0.5
    def _active_probability(self, Xs):
        if self.clf is None:
            return np.full(Xs.shape[0],self.p_active_global,dtype=np.float64)
        q=np.clip(self.clf.predict_proba(Xs)[:,1].astype(np.float64),1e-8,1.0-1e-8)
        logits=np.log(q/(1.0-q)) + float(self.active_logit_shift)
        return 1.0/(1.0+np.exp(-np.clip(logits,-60.0,60.0)))
    def fit(self, Xs, y, sample_weight=None):
        y=np.asarray(y, dtype=np.float64)
        sw=None
        if sample_weight is not None:
            sw=np.asarray(sample_weight, dtype=np.float64)
            if sw.ndim != 1 or sw.shape[0] != len(y):
                raise ValueError(
                    f"HurdleSOC.fit: sample_weight has shape {sw.shape}, "
                    f"expected ({len(y)},)")
            if not np.all(np.isfinite(sw)) or np.any(sw < 0):
                raise ValueError("HurdleSOC.fit: sample_weight must be finite and non-negative")
            if np.sum(sw) <= 0:
                sw=None
        active=(y > self.thr).astype(int)
        self.p_active_global=(float(np.average(active, weights=sw))
                              if sw is not None and len(active) else
                              (float(active.mean()) if len(active) else 0.0))
        n_act=int(active.sum())
        w_pos=(float(sw[active==1].sum()) if sw is not None else float(n_act))
        w_neg=(float(sw[active==0].sum()) if sw is not None else float(len(active)-n_act))
        # v20.1 fix 1c: empirical inactive-branch mean/std (LINEAR), E[y|y≤thr].
        inact_y=y[active==0]
        inact_w=(sw[active==0] if sw is not None else None)
        if inact_y.size:
            self.m_inactive,self.s_inactive=self._mean_std(inact_y, inact_w)
        else:
            self.m_inactive=0.0; self.s_inactive=0.0
        # ── Stage 1: classifier P(active|x) ──
        # Do not class-balance this classifier: scale_pos_weight changes the
        # fitted class prior, so raw predict_proba is not the P(active|x)
        # required by the quantitative hurdle mixture. Label-source weights
        # remain active, and a scalar logit correction aligns the fitted
        # probabilities to the weighted active prevalence.
        if 0 < n_act < len(active) and w_pos > 0 and w_neg > 0:
            self.clf=xgb.XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
                reg_lambda=1.0, min_child_weight=3, tree_method="hist",
                eval_metric="logloss",
                random_state=self.seed, n_jobs=-1)
            if sw is not None:
                self.clf.fit(Xs, active, sample_weight=sw)
            else:
                self.clf.fit(Xs, active)
            raw_train=self.clf.predict_proba(Xs)[:,1]
            self.active_logit_shift=self._fit_logit_shift(
                raw_train,self.p_active_global,weights=sw)
        else:
            self.clf=None   # all-active or all-inactive → use global p
        # ── Stage 2: regressor on the active subset, in g-space ──
        active_mask=(active==1)
        active_fit_n=int(active_mask.sum() if sw is None else np.sum(sw[active_mask] > 0))
        if active_fit_n >= 8:
            Xa=Xs[active_mask]; ya=self._g(y[active_mask])
            wa=(sw[active_mask] if sw is not None else None)
            self.m_active_global=self._mean_std(ya, wa)[0]
            # reuse the bagged-XGB trainer; it fits its OWN scaler, but Xs is
            # already scaled so a second standardisation is a benign no-op-ish
            # affine map. To avoid double-scaling we fit raw XGB bags here.
            self.reg=self._fit_bag(Xa, ya, sample_weight=wa)
        else:
            self.degenerate=True
            self.m_active_global=(self._mean_std(self._g(y[active_mask]),
                                                 sw[active_mask] if sw is not None else None)[0]
                                  if n_act>0 else 0.0)
        return self
    def _fit_bag(self, Xa, ya, sample_weight=None):
        bp=dict(n_estimators=500, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1,
                reg_lambda=1.0, min_child_weight=3, tree_method="hist",
                random_state=self.seed, n_jobs=-1)
        sw=None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        if sw is not None and (sw.ndim != 1 or sw.shape[0] != len(ya)):
            raise ValueError(
                f"HurdleSOC._fit_bag: sample_weight has shape {sw.shape}, "
                f"expected ({len(ya)},)")
        models=[]
        for i in range(self.n):
            rng=np.random.RandomState(self.seed+i)
            idx=rng.choice(len(Xa), len(Xa), replace=True)
            p=bp.copy(); p["random_state"]=self.seed+i
            p["subsample"]=rng.uniform(0.7,0.9); p["colsample_bytree"]=rng.uniform(0.6,0.8)
            m=xgb.XGBRegressor(**p)
            if sw is not None:
                m.fit(Xa[idx], ya[idx], sample_weight=sw[idx])
            else:
                m.fit(Xa[idx], ya[idx])
            models.append(m)
        return models
    def predict_mu_sig(self, Xs):
        n=Xs.shape[0]
        # P(active|x)
        p=self._active_probability(Xs)
        # E[g(y)|active,x] and bag spread, in g-space
        if self.reg is not None:
            P=np.empty((len(self.reg), n), dtype=np.float64)
            for i,m in enumerate(self.reg): P[i]=m.predict(Xs)
            m_g=P.mean(0); s_g=P.std(0)
        else:
            m_g=np.full(n, self.m_active_global, dtype=np.float64)
            s_g=np.full(n, 0.0, dtype=np.float64)
        # invert g → linear conditional mean; delta-method conditional σ
        # v20.1 fix 1b: capped Jensen-corrected asinh inverse.
        if self.asinh:
            m_lin, s_lin = _asinh_inverse(m_g, s_g)
        else:
            m_lin=m_g; s_lin=s_g
        m_lin=np.maximum(m_lin, 0.0)              # SOC ≥ 0
        # v20.1 fix 1c: full two-component mixture y = B·R_active + (1−B)·R_inactive,
        # B~Bernoulli(p), with the inactive branch a (small) constant-mean
        # component m_inactive = E[y|y≤thr] (was assumed 0). Then
        #   E[y]   = p·m_active + (1−p)·m_inactive
        #   Var[y] = p·s_active² + (1−p)·s_inactive²
        #            + p·(1−p)·(m_active − m_inactive)²
        # (recovers the old p·s²+p(1−p)·m² exactly when m_inactive=s_inactive=0).
        m_in=float(self.m_inactive); s_in=float(self.s_inactive)
        mu = p*m_lin + (1.0-p)*m_in
        var = (p*(s_lin**2) + (1.0-p)*(s_in**2)
               + p*(1.0-p)*((m_lin - m_in)**2))
        sig=np.sqrt(np.maximum(var, 1e-12))
        return mu.astype(np.float64), sig.astype(np.float64)
    def predict_active_prob(self, Xs):
        """Base-rate-corrected estimate of P(SOC > active_threshold).

        The scalar logit correction fixes prior distortion but does not prove
        conditional calibration; treat this as a screening probability estimate.
        """
        return self._active_probability(Xs).astype(np.float64)
    @property
    def base_models(self):
        """Stage-2 tree estimators for interpretability ([] if degenerate)."""
        return list(self.reg) if self.reg else []

def train_hurdle_soc(X, y, n=20, lb="", mt=None, active_threshold=0.1,
                     asinh=True, sample_weight=None):
    """Fit a HurdleSOC. Returns (HurdleSOC, scaler) — same shape as
    train_ens/train_gpr so it slots into the Surrogate factory."""
    y=np.asarray(y, dtype=np.float64)
    n_act=int((y>active_threshold).sum())
    log.info("Train HURDLE-SOC %s (n=%d, p=%d, active>%.3g: %d/%d=%.0f%%, asinh=%s%s)",
             lb, X.shape[0], X.shape[1], active_threshold, n_act, len(y),
             100.0*n_act/max(len(y),1), asinh,
             ", weighted" if sample_weight is not None else "")
    sc=StandardScaler(); Xs=sc.fit_transform(X)
    model=HurdleSOC(active_threshold=active_threshold, n=n, asinh=asinh,
                    mt=mt).fit(Xs, y, sample_weight=sample_weight)
    return model, sc

def pred_unc_hurdle(model, sc, X):
    """(μ,σ) predictor for a HurdleSOC — drop-in for pred_unc. Returns LINEAR
    target-unit predictions (the asinh inversion happens inside the hurdle)."""
    Xs=sc.transform(X)
    return model.predict_mu_sig(Xs)

def hurdle_active_prob(surr, X):
    """Stage-1 base-rate-corrected large-SOC probability estimate.
    Applies the Surrogate's feature mask + the hurdle's own scaler, then
    returns the screening probability estimate. Returns None if `surr` is not a
    hurdle-backed Surrogate (so callers can skip non-SOC targets)."""
    try:
        model=getattr(surr, "model", None)
        if not isinstance(model, HurdleSOC): return None
        Xx=np.asarray(X)
        fm=getattr(surr, "feat_mask", None)
        if fm is not None: Xx=Xx[:, fm]
        Xs=surr.scaler.transform(Xx)
        return model.predict_active_prob(Xs)
    except Exception:
        return None
def _plot(yt,yp,lb,od,tag="",subtitle=""):
    """Parity plot. `tag` distinguishes artifact families on disk and in the
    title (e.g. tag="oof" → regression_oof_<lb>.png, "out-of-fold"; tag=
    "insample" → an explicitly-labelled resubstitution plot). Default tag=""
    keeps the legacy `regression_<lb>.png` filename for the headline plot."""
    yt=np.asarray(yt,dtype=float); yp=np.asarray(yp,dtype=float)
    if len(yt)<2:
        log.warning("    _plot(%s%s): <2 points, skipping", lb, f"/{tag}" if tag else "")
        return
    fig,ax=plt.subplots(figsize=(5.5,5))
    ax.scatter(yt,yp,s=22,alpha=0.6,edgecolors='k',linewidths=0.3,c='#2166ac',zorder=3)
    mn,mx=min(yt.min(),yp.min()),max(yt.max(),yp.max()); pad=(mx-mn)*0.08 or 0.1
    ax.plot([mn-pad,mx+pad],[mn-pad,mx+pad],'r--',lw=1.2,alpha=0.7)
    mae=mean_absolute_error(yt,yp)
    r2=r2_score(yt,yp) if len(yt)>=3 and np.var(yt)>0 else float('nan')
    ax.set_xlabel(f"Actual {lb}"); ax.set_ylabel(f"Predicted {lb}")
    head=f"{lb}  (n={len(yt)})"
    if subtitle: head=f"{head}\n{subtitle}"
    ax.set_title(f"{head}\nMAE={mae:.4f}  R²={r2:.4f}")
    ax.set_xlim(mn-pad,mx+pad); ax.set_ylim(mn-pad,mx+pad)
    ax.set_aspect('equal'); ax.grid(True,alpha=0.2); fig.tight_layout()
    base=lb.replace(' ','_').replace('(','').replace(')','')
    stem=f"regression_{tag+'_' if tag else ''}{base}"
    fn=os.path.join(od,f"{stem}.png")
    fig.savefig(fn,dpi=200); plt.close(fig)
    log.info("    Saved %s (MAE=%.4f R²=%.4f)",os.path.basename(fn),mae,r2)

# ═══════════════════════════════════════════════════════════════════
#  SEED CACHE + GENERATION
# ═══════════════════════════════════════════════════════════════════
class _SC:
    __slots__=('smi','mol','core','scaff','csz','roles','f_s','ch3_s','aza_s','tbu_s',
               'sg','pf_g','pc_g','dz_p','ann_e','ne','wfp','cfp','cfv',
               # v14 additions
               'graft_s','cn_s','q4_e','so2_s',
               # v15 additions
               'rim_e','p_e','n_boron_in_core',
               # v22 MR-core topology builders (Phase 1)
               'carb_e','qao_e','bon_e','rbon_e',
               # v22 Phase 2: fusion / spiro lock / chalcogen lock / chalcogen scan
               'mboron_e','dboryl_p','spiro_e','clock_e',
               'chalcscan_s','o2s_s','o2se_s',
               # v22 Phase 2b: de-novo precursor-then-lock anchors
               'lock_dn_e',
               # v23: fused-core assembly anchors (perimeter CH / CH–CH edges)
               'asm_ch','asm_e',
               # v23: red-shift operator anchors (perimeter CH–CH fusion edges)
               'csbi_e','rfde_e','npah_e',
               # v23 Phase 3 deep-red operator anchors
               'dosl_e','dcg_e','mnb_e',
               # v23 Phase 4 NIR-exploration anchors
               'ctnir_s','bnb_e','acene_e','aa4_e',
               # v23 Phase 5 supporting deep-red/NIR anchors
               'php_e','bnsse_s','dkda_s')
    def __init__(self,smi,mol,exp,eb=False,ed=False):
        self.smi=smi; self.mol=mol; self.core=_get_core(mol); self.csz=len(self.core)
        self.scaff=_classify(mol,self.core); self.roles=_label_sites(mol,self.core,self.scaff)
        self.wfp=_mfp(mol); cf,v=_cfp(mol,self.core); self.cfp=cf; self.cfv=v
        subs=SUBSTITUTIONS_EXPLR if exp else SUBSTITUTIONS; sc=self.scaff
        self.f_s=[i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetIsAromatic()
                  and mol.GetAtomWithIdx(i).GetAtomicNum()==6 and mol.GetAtomWithIdx(i).GetTotalNumHs()>0
                  and _allowed(sc,self.roles.get(i,SR.FORBIDDEN),'F')]
        self.ch3_s=[i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetIsAromatic()
                    and mol.GetAtomWithIdx(i).GetAtomicNum()==6 and mol.GetAtomWithIdx(i).GetTotalNumHs()>0
                    and mol.GetAtomWithIdx(i).GetDegree()<=2
                    and _allowed(sc,self.roles.get(i,SR.FORBIDDEN),'CH3')]
        self.tbu_s=([i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetIsAromatic()
                     and mol.GetAtomWithIdx(i).GetAtomicNum()==6 and mol.GetAtomWithIdx(i).GetTotalNumHs()>0
                     and _allowed(sc,self.roles.get(i,SR.FORBIDDEN),'tBu')] if eb else [])
        # Aromatic in-core substitution ("aza") sites — two distinct classes:
        #   • C↔N  : needs an H to remove (CH→N / NH→C) AND family `aza`
        #            permission from the PERM matrix (unchanged behaviour).
        #   • CHALCOGEN swap (v20.1): an isovalent in-core chalcogen→chalcogen
        #            swap per SUBSTITUTIONS (S→Se→Te; O→S/Se/Te in exploratory).
        #            In-core O/S/Se/Te are FROZEN for every OTHER edit (their
        #            lone pair defines the MR HOMO), but a heavier-isovalent
        #            swap PRESERVES the orbital topology and boosts SOC via the
        #            heavy-atom effect — exactly the lever SUBSTITUTIONS
        #            advertises. So it is allowed here, bypassing BOTH the H>0
        #            filter (aromatic chalcogens carry 0 H) and the
        #            FROZEN/_allowed gate. The valence check naturally admits
        #            →S/Se/Te (max valence 6) and blocks →O (max 2); _safe()
        #            sanitisation + _hard_filter (which rejects any candidate
        #            left without an MR motif, e.g. a reverse Se→S that removes
        #            the sole motif) remain the backstops.
        _CHALC=(8,16,34,52)
        self.aza_s=[]
        for atom in mol.GetAtoms():
            idx=atom.GetIdx(); z=atom.GetAtomicNum()
            if not (z in subs and atom.GetIsAromatic() and idx in self.core):
                continue
            tot=sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
            if z in _CHALC:
                # isovalent chalcogen swap (target must also be a chalcogen)
                for nz in subs[z]:
                    if nz in _CHALC and tot<=_MAX_VALENCE.get(nz,0):
                        self.aza_s.append((idx,nz))
            elif (atom.GetTotalNumHs()>0
                    and _allowed(sc,self.roles.get(idx,SR.FORBIDDEN),'aza')):
                # C↔N aromatic substitution
                for nz in subs[z]:
                    if tot<=_MAX_VALENCE.get(nz,0): self.aza_s.append((idx,nz))
        ranks=list(Chem.CanonicalRankAtoms(mol,breakTies=False))
        grp=defaultdict(list)
        for i,r in enumerate(ranks): grp[r].append(i)
        self.sg=[g for g in grp.values() if len(g)>=2]
        fs=set(self.f_s); cs=set(self.ch3_s)
        # diaza pairs are CARBON-only: the diaza operator hard-codes →N, so it
        # must NOT pair the new chalcogen-swap sites (that would destructively
        # convert an in-core S/Se/Te → N). C-only also drops the old no-op
        # N→N diaza pairs. (Single chalcogen swaps go through the `aza`
        # operator, which honours each site's own target atomic number.)
        az=set(a[0] for a in self.aza_s
               if mol.GetAtomWithIdx(a[0]).GetAtomicNum()==6)
        self.pf_g=[g for g in self.sg if sum(1 for i in g if i in fs)>=2]
        self.pc_g=[g for g in self.sg if sum(1 for i in g if i in cs)>=2]
        self.dz_p=([ag[:2] for g in self.sg for ag in [[i for i in g if i in az]] if len(ag)>=2] if ed else [])
        # v15 fix: ann_e enumerates fusable perimeter edges directly from
        # the core (bonded aryl-CH/CH pairs). The v12 PERIM-label check
        # was over-restrictive — for fused MR cores the perimeter atoms
        # often have a neighbour outside core but don't satisfy the
        # degree-2 + aromatic-PERIM-neighbour condition that the labeller
        # required for the SR.PERIM tag.
        self.ann_e=[]
        seen_e=set()
        for i in self.core:
            ai=mol.GetAtomWithIdx(i)
            if not (ai.GetIsAromatic() and ai.GetAtomicNum()==6
                    and ai.GetTotalNumHs()>0): continue
            for nb in ai.GetNeighbors():
                ni=nb.GetIdx()
                if ni not in self.core or ni<=i: continue
                an=mol.GetAtomWithIdx(ni)
                if not (an.GetIsAromatic() and an.GetAtomicNum()==6
                        and an.GetTotalNumHs()>0): continue
                e=(i,ni)
                if e not in seen_e:
                    self.ann_e.append(e); seen_e.add(e)
        # v14: graft sites — aryl-CH at NODE_SAFE or PERIM where the family
        # PERM matrix permits 'graft_D'. Restricted to degree ≤2 to avoid
        # over-substitution at ring junctions.
        self.graft_s=[i for i in range(mol.GetNumAtoms())
                      if mol.GetAtomWithIdx(i).GetIsAromatic()
                      and mol.GetAtomWithIdx(i).GetAtomicNum()==6
                      and mol.GetAtomWithIdx(i).GetTotalNumHs()>0
                      and mol.GetAtomWithIdx(i).GetDegree()<=2
                      and _allowed(sc,self.roles.get(i,SR.FORBIDDEN),'graft_D')]
        # v14: CN sites — same role permission as F but tighter (NODE_SAFE
        # is *not* a CN site; only MODERATE/PERIM where electron withdrawal
        # is desirable).
        self.cn_s=[i for i in range(mol.GetNumAtoms())
                   if mol.GetAtomWithIdx(i).GetIsAromatic()
                   and mol.GetAtomWithIdx(i).GetAtomicNum()==6
                   and mol.GetAtomWithIdx(i).GetTotalNumHs()>0
                   and _allowed(sc,self.roles.get(i,SR.FORBIDDEN),'CN')]
        # v14: q4 candidate edges — biaryl single bonds outside rings.
        # These appear when two aromatic systems are linked by a rotatable
        # single bond. q4 inserts a sp3 C(R)2 spacer to enforce planarity
        # at the molecular junction (DMAC-like).
        self.q4_e=[]
        for b in mol.GetBonds():
            if b.GetBondTypeAsDouble()==1.0 and not b.IsInRing():
                a1=mol.GetAtomWithIdx(b.GetBeginAtomIdx())
                a2=mol.GetAtomWithIdx(b.GetEndAtomIdx())
                if (a1.GetIsAromatic() and a2.GetIsAromatic()
                    and a1.GetAtomicNum()==6 and a2.GetAtomicNum()==6):
                    self.q4_e.append((a1.GetIdx(), a2.GetIdx()))
        # v14: sulfone-oxidation candidates — divalent aromatic S atoms
        # (thiophene-S, dibenzothiophene-S). Only one will be picked per edit.
        self.so2_s=[i for i in range(mol.GetNumAtoms())
                    if mol.GetAtomWithIdx(i).GetAtomicNum()==16
                    and mol.GetAtomWithIdx(i).GetIsAromatic()
                    and mol.GetAtomWithIdx(i).GetDegree()==2]
        # v16: ν-DABNA rim-extension candidate EDGES — perimeter (i, j)
        # pairs of bonded aromatic CH carbons in a B-containing core.
        # Both endpoints must have ≥1 H (consumed by ring fusion) and be
        # connected by an aromatic bond (the new ring's shared edge).
        # Only meaningful for cores that already contain B; otherwise we
        # would be inventing BN-MR character from a non-B parent. The
        # operator (`_ann_BN(rw, i, j)`) fuses a new 1,2-azaborine ring
        # across the (i, j) edge so the parent's central Kekulé pattern
        # remains undisturbed.
        self.rim_e = []   # list of (i, j) perimeter edges
        n_boron_in_core = sum(1 for i in self.core
                              if mol.GetAtomWithIdx(i).GetAtomicNum() == 5)
        self.n_boron_in_core = n_boron_in_core
        # v23 rigor: composition flags for the deep-red/NIR operator gates.
        #   core_has_ring_N : a true B/N MR core needs a ring nitrogen, not just B.
        #   core_has_carbonyl: a carbonyl C=O IN or DIRECTLY FUSED to the core
        #     (QAO/DiKTa/carbonyl-MR), required by DiKTa_diarylamine_spacer.
        _core_has_ring_N = any(mol.GetAtomWithIdx(i).GetAtomicNum()==7
                               and mol.GetAtomWithIdx(i).IsInRing()
                               for i in self.core)
        _core_has_carbonyl = False
        if _CP is not None and mol.HasSubstructMatch(_CP):
            _cset=set(self.core)
            for _m in mol.GetSubstructMatches(_CP):
                _cc=_m[0]
                if _cc in _cset or any(nb.GetIdx() in _cset
                                       for nb in mol.GetAtomWithIdx(_cc).GetNeighbors()):
                    _core_has_carbonyl=True; break
        if n_boron_in_core >= 1 and self.scaff in (SF.BN, SF.BO, SF.OT):
            seen_re=set()
            for i in self.core:
                a = mol.GetAtomWithIdx(i)
                if not (a.GetIsAromatic() and a.GetAtomicNum() == 6
                        and a.GetTotalNumHs() > 0 and a.GetDegree() <= 2):
                    continue
                for nb in a.GetNeighbors():
                    j = nb.GetIdx()
                    if j not in self.core or j <= i: continue
                    aj = mol.GetAtomWithIdx(j)
                    if not (aj.GetIsAromatic() and aj.GetAtomicNum() == 6
                            and aj.GetTotalNumHs() > 0
                            and aj.GetDegree() <= 2):
                        continue
                    bij = mol.GetBondBetweenAtoms(i, j)
                    if bij is None: continue
                    if bij.GetBondType() != Chem.BondType.AROMATIC: continue
                    e=(i, j)
                    if e in seen_re: continue
                    self.rim_e.append(e); seen_re.add(e)
        # v15: P-chalcogenide insertion candidates — same biaryl single
        # bonds that q4 uses, but the resulting molecule must still satisfy
        # the hard filter (handled at edit time).
        self.p_e = list(self.q4_e)
        # v22: MR-core topology-builder candidate EDGES. All four families
        # fuse a rigid ring across a perimeter aromatic C–C edge that passes
        # `_valid_mr_annulation_edge` (genuine fused-perimeter CH/CH bond of a
        # recognisable MR core) AND is PERM-permitted for THIS family at BOTH
        # endpoint roles. We EXTEND an existing core, never invent one.
        self.carb_e=[]; self.qao_e=[]; self.bon_e=[]; self.rbon_e=[]
        if self.core:
            _mr_edges=[]
            seen_me=set()
            for i in self.core:
                ai=mol.GetAtomWithIdx(i)
                if not (ai.GetIsAromatic() and ai.GetAtomicNum()==6
                        and ai.GetTotalNumHs()>0 and ai.GetDegree()<=2):
                    continue
                for nb in ai.GetNeighbors():
                    j=nb.GetIdx()
                    if j not in self.core or j<=i: continue
                    e=(i,j)
                    if e in seen_me: continue
                    seen_me.add(e)
                    if _valid_mr_annulation_edge(mol,i,j,self.core):
                        _mr_edges.append(e)
            for (i,j) in _mr_edges:
                ri=self.roles.get(i,SR.FORBIDDEN); rj=self.roles.get(j,SR.FORBIDDEN)
                if (_allowed(sc,ri,'carbonyl_MR_annulation')
                        and _allowed(sc,rj,'carbonyl_MR_annulation')):
                    self.carb_e.append((i,j))
                if (_allowed(sc,ri,'QAO_DiKTa_extension')
                        and _allowed(sc,rj,'QAO_DiKTa_extension')):
                    self.qao_e.append((i,j))
                # B/O families: require an existing boron core so B is never
                # invented de novo (matches the rim_BN domain gate).
                if n_boron_in_core>=1:
                    if (_allowed(sc,ri,'BON_fused_extension')
                            and _allowed(sc,rj,'BON_fused_extension')):
                        self.bon_e.append((i,j))
            # rim_BON reuses the strict rim_e edge set (the exact perimeter
            # edges rim_BN extends), gated on BON permission — the direct B/O
            # analogue of the B/N rim extension.
            if n_boron_in_core>=1:
                for (i,j) in self.rim_e:
                    ri=self.roles.get(i,SR.FORBIDDEN); rj=self.roles.get(j,SR.FORBIDDEN)
                    if (_allowed(sc,ri,'rim_BON') and _allowed(sc,rj,'rim_BON')):
                        self.rbon_e.append((i,j))
        # ── v22 Phase 2 site enumeration ──────────────────────────────
        self.mboron_e=[]; self.dboryl_p=[]
        self.spiro_e=[]; self.clock_e=[]
        self.chalcscan_s=[]; self.o2s_s=[]; self.o2se_s=[]
        self.lock_dn_e=[]
        # (a) multi-boron fusion + double borylation: valid MR-annulation edges
        #     on a parent that ALREADY has a core boron (extend an existing B
        #     framework, never invent boron).
        if self.core and n_boron_in_core>=1:
            _vedges=[]; seen_ve=set()
            for i in self.core:
                ai=mol.GetAtomWithIdx(i)
                if not (ai.GetIsAromatic() and ai.GetAtomicNum()==6
                        and ai.GetTotalNumHs()>0 and ai.GetDegree()<=2):
                    continue
                for nb in ai.GetNeighbors():
                    j=nb.GetIdx()
                    if j not in self.core or j<=i: continue
                    e=(i,j)
                    if e in seen_ve: continue
                    seen_ve.add(e)
                    if not _valid_mr_annulation_edge(mol,i,j,self.core): continue
                    ri=self.roles.get(i,SR.FORBIDDEN); rj=self.roles.get(j,SR.FORBIDDEN)
                    if (_allowed(sc,ri,'multi_boron_fusion')
                            and _allowed(sc,rj,'multi_boron_fusion')):
                        _vedges.append(e)
            self.mboron_e=list(_vedges)
            # symmetry-distinct, disjoint edge PAIRS for double borylation.
            for a in range(len(_vedges)):
                for b in range(a+1,len(_vedges)):
                    if _valid_borylation_pair(mol,_vedges[a],_vedges[b],self.core):
                        self.dboryl_p.append((_vedges[a],_vedges[b]))
                        if len(self.dboryl_p)>=64: break
                if len(self.dboryl_p)>=64: break
        # (b) spiro + chalcogen lock: rotatable biaryl bonds (q4 sites) that are
        #     ortho-bridgeable on BOTH rings (geometric gating, q4-style).
        for (i,j) in self.q4_e:
            if _valid_spiro_lock_site(mol,i,j): self.spiro_e.append((i,j))
            if _valid_chalcogen_lock_pair(mol,i,j): self.clock_e.append((i,j))
        # (b2) v22 Phase 2b: de-novo precursor-then-lock anchors — perimeter aryl
        #      CH–CH edges of the core. Each endpoint is a CH with an H to spend
        #      (one on the new biaryl, one on the bridge). Lets the spiro/lock
        #      families generate on fully-fused, biaryl-free cores. Geometric
        #      gating only (like q4); `edits_ok` still filters frontier-sensitive
        #      BN edges at dispatch.
        if self.core:
            seen_dn=set()
            for i in self.core:
                ai=mol.GetAtomWithIdx(i)
                if not (ai.GetIsAromatic() and ai.GetAtomicNum()==6
                        and ai.GetTotalNumHs()>0 and ai.GetDegree()<=2): continue
                for nb in ai.GetNeighbors():
                    j=nb.GetIdx()
                    if j not in self.core or j<=i: continue
                    e=(i,j)
                    if e in seen_dn: continue
                    seen_dn.add(e)
                    if _valid_mr_annulation_edge(mol,i,j,self.core):
                        self.lock_dn_e.append((i,j))
        # v23: fused-core assembly anchors. A bis-core is built by joining two
        # copies of THIS core, so we only need this core's perimeter CH atoms
        # (biaryl link) and perimeter CH–CH edges (central-ring fusion). Both
        # are geometry-free graph anchors; the assembly product is validated by
        # _safe + _hard_filter at edit time (no PERM role gate — assembly never
        # touches frontier-sensitive in-core sites).
        self.asm_ch=_perimeter_ch(mol,self.core) if self.core else []
        self.asm_e=_perimeter_chch_edges(mol,self.core) if self.core else []
        # v23: red-shift operator anchors — perimeter MR-annulation CH–CH edges,
        # PERM-gated (PERIM/NODE_SAFE only) per-operator at BOTH endpoints,
        # mirroring the carb_e/qao_e/mboron_e enumeration above. core_shell_boron
        # additionally requires an existing core boron (n_boron_in_core ≥ 1) so
        # boron is never invented de novo.
        self.csbi_e=[]; self.rfde_e=[]; self.npah_e=[]
        # v23 Phase 3 deep-red operator anchors (same perimeter MR-edge basis):
        #   dosl_e = double_outer_sulfur_lock edges (B/N cores)
        #   dcg_e  = dibenzo_cg_carbazole_BO_extension edges (B/O / B/N/O; B req'd)
        #   mnb_e  = monoborylated_NAICZ_BN_fusion edges (N-PAH / indolocarbazole)
        self.dosl_e=[]; self.dcg_e=[]; self.mnb_e=[]
        # v23 Phase 4 NIR-exploration edge anchors (ctnir_s set after the loop)
        self.bnb_e=[]; self.acene_e=[]; self.aa4_e=[]
        # v23 Phase 5 supporting anchors (dkda_s/bnsse_s set after the loop)
        self.php_e=[]; self.bnsse_s=[]; self.dkda_s=[]
        # v23 fix#1: the donor-rich B/N SHELL must wrap the core BORON, so the
        # fusion edge has to be electronically coupled to it — not merely "the
        # core contains a boron somewhere" (which degenerated into generic
        # BN-fragment fusion onto ANY perimeter edge of a B-bearing core,
        # including, on large/assembled cores, edges on a unit far from the
        # boron). We require an edge endpoint within graph distance
        # _CSBI_MAX_BORON_DIST of a core boron.
        # NOTE on the threshold: the operator is already PERM-gated to PERIM /
        # NODE_SAFE, i.e. the OUTER perimeter. In a compact MR core the central
        # boron sits 3 (DABNA) – 4 (DOBNA) bonds from the nearest such edge, so
        # the literal "<=2" suggested in review makes csbi NEVER fire on real MR
        # cores. _CSBI_MAX_BORON_DIST=5 keeps the boron-ring / adjacent-fused-ring
        # edges (the genuine shell sites) while still excluding the distant-unit
        # edges (graph distance ≫5) on large multi-core systems.
        _core_boron=set(idx for idx in self.core
                        if mol.GetAtomWithIdx(idx).GetAtomicNum()==5)
        if self.core:
            _seen_rs=set()
            for i in self.core:
                ai=mol.GetAtomWithIdx(i)
                if not (ai.GetIsAromatic() and ai.GetAtomicNum()==6
                        and ai.GetTotalNumHs()>0 and ai.GetDegree()<=2):
                    continue
                for nb in ai.GetNeighbors():
                    j=nb.GetIdx()
                    if j not in self.core or j<=i: continue
                    e=(i,j)
                    if e in _seen_rs: continue
                    _seen_rs.add(e)
                    if not _valid_mr_annulation_edge(mol,i,j,self.core): continue
                    ri=self.roles.get(i,SR.FORBIDDEN); rj=self.roles.get(j,SR.FORBIDDEN)
                    _edge_near_boron=(bool(_core_boron) and
                                      min(_gdist(mol,i,_core_boron),
                                          _gdist(mol,j,_core_boron))<=_CSBI_MAX_BORON_DIST)
                    if (n_boron_in_core>=1 and _edge_near_boron
                            and _allowed(sc,ri,'core_shell_boron_insertion')
                            and _allowed(sc,rj,'core_shell_boron_insertion')):
                        self.csbi_e.append(e)
                    if (_allowed(sc,ri,'rigid_fused_donor_extension')
                            and _allowed(sc,rj,'rigid_fused_donor_extension')):
                        self.rfde_e.append(e)
                    if (_allowed(sc,ri,'N_PAH_red_core_fusion')
                            and _allowed(sc,rj,'N_PAH_red_core_fusion')):
                        self.npah_e.append(e)
                    # v23 Phase 3 deep-red operators (PERM-gated at both endpoints)
                    # v23 rigor#1: double_outer_sulfur_lock is a B/N-MR peripheral
                    # lock — restrict to TRUE B/N cores (core boron AND core ring
                    # N), not BO-only or generic OTHER cores.
                    if (n_boron_in_core>=1 and _core_has_ring_N
                            and _allowed(sc,ri,'double_outer_sulfur_lock')
                            and _allowed(sc,rj,'double_outer_sulfur_lock')):
                        self.dosl_e.append(e)
                    if (n_boron_in_core>=1
                            and _allowed(sc,ri,'dibenzo_cg_carbazole_BO_extension')
                            and _allowed(sc,rj,'dibenzo_cg_carbazole_BO_extension')):
                        self.dcg_e.append(e)
                    if (_allowed(sc,ri,'monoborylated_NAICZ_BN_fusion')
                            and _allowed(sc,rj,'monoborylated_NAICZ_BN_fusion')):
                        self.mnb_e.append(e)
                    # v23 Phase 4 NIR-exploration edge anchors (PERM-gated)
                    # v23 rigor#2: BNB three-centre insertion needs a B/N MR-
                    # COMPATIBLE core (core boron AND core ring N), not merely any
                    # B-containing scaffold. (Valence / neutrality / preserved-MR
                    # are additionally enforced post-sanitisation in the edit fn.)
                    if (n_boron_in_core>=1 and _core_has_ring_N
                            and _allowed(sc,ri,'BNB_three_center_insertion')
                            and _allowed(sc,rj,'BNB_three_center_insertion')):
                        self.bnb_e.append(e)
                    if (_allowed(sc,ri,'clar_sextet_anthracene_core_swap')
                            and _allowed(sc,rj,'clar_sextet_anthracene_core_swap')):
                        self.acene_e.append(e)
                    if (_allowed(sc,ri,'antiaromatic_four_member_ring_perturbation')
                            and _allowed(sc,rj,'antiaromatic_four_member_ring_perturbation')):
                        self.aa4_e.append(e)
                    # v23 Phase 5: phenphosphine_X_lock edges (perimeter CH-CH)
                    if (_allowed(sc,ri,'phenphosphine_X_lock')
                            and _allowed(sc,rj,'phenphosphine_X_lock')):
                        self.php_e.append(e)
        # v23 Phase 4: controlled_MR_CT_NIR_bridge graft sites — perimeter aromatic
        # CH atoms (degree ≤ 2, ≥1 H) PERM-allowed for the CT bridge (one rigid
        # donor/acceptor-via-alkyne is grafted at one such atom).
        self.ctnir_s=[]
        if self.core:
            for i in self.core:
                ai=mol.GetAtomWithIdx(i)
                if (ai.GetIsAromatic() and ai.GetAtomicNum()==6
                        and ai.GetTotalNumHs()>0 and ai.GetDegree()<=2
                        and _allowed(sc,self.roles.get(i,SR.FORBIDDEN),
                                     'controlled_MR_CT_NIR_bridge')):
                    self.ctnir_s.append(i)
        # v23 Phase 5: DiKTa_diarylamine_spacer_redshift graft sites — perimeter
        # aromatic CH atoms of a carbonyl-MR (QAO/DiKTa) core, PERM-allowed.
        # v23 rigor#4: require an ACTUAL carbonyl C=O in or directly fused to the
        # detected core (not merely a CO/NO/OT scaffold LABEL) — so generic OTHER
        # / N/O cores without a carbonyl are excluded.
        self.dkda_s=[]
        if self.core and _core_has_carbonyl:
            for i in self.core:
                ai=mol.GetAtomWithIdx(i)
                if (ai.GetIsAromatic() and ai.GetAtomicNum()==6
                        and ai.GetTotalNumHs()>0 and ai.GetDegree()<=2
                        and _allowed(sc,self.roles.get(i,SR.FORBIDDEN),
                                     'DiKTa_diarylamine_spacer_redshift')):
                    self.dkda_s.append(i)
        # v23 Phase 5: Se_regiochemistry_BNSSe_scan sites — symmetry-distinct ring
        # O/S atoms in a B/N (BN-MR) core (B/N/S/Se-compatible), converted to Se.
        # Like the other chalcogen scans these in-ring chalcogens are FROZEN, so
        # they BYPASS the per-atom PERM gate and are instead gated by composition.
        if self.core:
            _has_B=any(mol.GetAtomWithIdx(k).GetAtomicNum()==5 for k in self.core)
            _has_N=any(mol.GetAtomWithIdx(k).GetAtomicNum()==7 for k in self.core)
            if _has_B and _has_N:
                _ring_OS=[k for k in self.core
                          if mol.GetAtomWithIdx(k).GetAtomicNum() in (8,16)
                          and mol.GetAtomWithIdx(k).IsInRing()
                          and mol.GetAtomWithIdx(k).GetDegree()==2]
                self.bnsse_s=_symmetry_distinct_sites(mol,_ring_OS)
        # (c) chalcogen scans: symmetry-distinct in-core ring chalcogens. In-core
        #     chalcogens are FROZEN for every other edit, so (like the chalcogen-
        #     aza branch) these bypass the PERM role gate; valence + _hard_filter
        #     backstop. Te targets only in exploratory mode.
        _ring_O=[i for i in self.core
                 if mol.GetAtomWithIdx(i).GetAtomicNum()==8
                 and mol.GetAtomWithIdx(i).IsInRing()
                 and mol.GetAtomWithIdx(i).GetDegree()==2]
        # The three scans are PARTITIONED by source element so they never
        # produce overlapping (duplicate) products: O_to_S / O_to_Se take the
        # ring-oxygen sites; site_specific_chalcogen_scan takes the heavier
        # S/Se sources (S→Se, Se→Te(exp), S→Te(exp)).
        _ring_SSe=[i for i in self.core
                   if mol.GetAtomWithIdx(i).GetAtomicNum() in (16,34)
                   and mol.GetAtomWithIdx(i).IsInRing()]
        self.o2s_s=_symmetry_distinct_sites(mol,_ring_O)
        self.o2se_s=list(self.o2s_s)
        _heavier={16:[34], 34:[52]}
        if exp: _heavier[16]=[34,52]
        for i in _symmetry_distinct_sites(mol,_ring_SSe):
            z=mol.GetAtomWithIdx(i).GetAtomicNum()
            for tz in _heavier.get(z,[]):
                if tz==52 and not exp: continue
                self.chalcscan_s.append((i,tz))
        self.ne = (len(self.f_s)+len(self.ch3_s)+len(self.aza_s)+len(self.tbu_s)+
                   len(self.pf_g)+len(self.pc_g)+len(self.dz_p)
                   + len(self.graft_s) + len(self.cn_s) + len(self.q4_e) + len(self.so2_s)
                   + len(self.rim_e) + len(self.p_e)
                   + len(self.carb_e) + len(self.qao_e) + len(self.bon_e) + len(self.rbon_e)
                   + len(self.mboron_e) + len(self.dboryl_p)
                   + len(self.spiro_e) + len(self.clock_e)
                   + len(self.chalcscan_s) + len(self.o2s_s) + len(self.o2se_s)
                   + len(self.lock_dn_e)
                   + len(self.asm_ch) + len(self.asm_e)
                   + len(self.csbi_e) + len(self.rfde_e) + len(self.npah_e)
                   + len(self.dosl_e) + len(self.dcg_e) + len(self.mnb_e)
                   + len(self.ctnir_s) + len(self.bnb_e) + len(self.acene_e)
                   + len(self.aa4_e)
                   + len(self.php_e) + len(self.bnsse_s) + len(self.dkda_s))

def _safe(rw):
    try:
        Chem.SanitizeMol(rw); s=MolToSmiles(rw.GetMol())
        if not s: return None
        m=MolFromSmiles(s); return (s,m) if m else None
    except Exception: return None
def _af(rw,i):
    a=rw.GetAtomWithIdx(i)
    if a.GetTotalNumHs()<=0: return False
    fi=rw.AddAtom(Chem.Atom(9)); rw.AddBond(i,fi,Chem.BondType.SINGLE)
    if a.GetNoImplicit(): a.SetNumExplicitHs(max(0,a.GetNumExplicitHs()-1))
    return True
def _am(rw,i):
    a=rw.GetAtomWithIdx(i)
    if a.GetTotalNumHs()<=0: return False
    ci=rw.AddAtom(Chem.Atom(6)); rw.AddBond(i,ci,Chem.BondType.SINGLE)
    if a.GetNoImplicit(): a.SetNumExplicitHs(max(0,a.GetNumExplicitHs()-1))
    return True
def _at(rw,i):
    a=rw.GetAtomWithIdx(i)
    if a.GetTotalNumHs()<=0: return False
    c0=rw.AddAtom(Chem.Atom(6)); rw.AddBond(i,c0,Chem.BondType.SINGLE)
    for _ in range(3): ci=rw.AddAtom(Chem.Atom(6)); rw.AddBond(c0,ci,Chem.BondType.SINGLE)
    if a.GetNoImplicit(): a.SetNumExplicitHs(max(0,a.GetNumExplicitHs()-1))
    return True

def _ann(rw,i,j):
    """Real benzannulation across perimeter edge (i,j).

    Adds 4 new aromatic carbons to fuse a benzene ring on the (i,j) bond.
    Both i and j must be perimeter aromatic CH atoms (one H each, sharing
    a ring). After mutation, sanitisation re-aromatises the new ring.

    Returns True on success, False if the edit cannot be applied
    (insufficient H, invalid topology, sanitization failure handled upstream).
    """
    ai=rw.GetAtomWithIdx(i); aj=rw.GetAtomWithIdx(j)
    if ai.GetTotalNumHs()<=0 or aj.GetTotalNumHs()<=0: return False
    # Build the new ring with kekulé alternation (single/double) so RDKit
    # can perceive aromaticity on sanitise. Fused edge (i,j) is the existing
    # aromatic bond; the new path is i — c0 = c1 — c2 = c3 — j.
    c=[rw.AddAtom(Chem.Atom(6)) for _ in range(4)]
    rw.AddBond(i,    c[0], Chem.BondType.SINGLE)
    rw.AddBond(c[0], c[1], Chem.BondType.DOUBLE)
    rw.AddBond(c[1], c[2], Chem.BondType.SINGLE)
    rw.AddBond(c[2], c[3], Chem.BondType.DOUBLE)
    rw.AddBond(c[3], j,    Chem.BondType.SINGLE)
    # Consume the H atoms at i and j: they are now ring junctions.
    if ai.GetNoImplicit(): ai.SetNumExplicitHs(max(0,ai.GetNumExplicitHs()-1))
    if aj.GetNoImplicit(): aj.SetNumExplicitHs(max(0,aj.GetNumExplicitHs()-1))
    return True

# ═══════════════════════════════════════════════════════════════════
#  v14 — DONOR LIBRARY + GRAFT OPERATOR + CN + SULFONE
# ═══════════════════════════════════════════════════════════════════
# Donor library. Each entry is (label, SMILES with one [*:1] mark on the
# atom that will form the new bond, weight in random pick).
# Connection conventions:
#   - Cz / tCz / PXZ / PTZ: connect via the ring-N (lone-pair forms aryl–N).
#   - DPA: connect via the central N (NH → N–aryl).
#   - DBF / DBT / DBSe: connect via aryl-CH (biaryl coupling).
DONOR_LIB=[
    # label,  SMILES with [*:1] marker,                          relative weight
    ('Cz',    'c1ccc2c(c1)[nH:1]c1ccccc12',                       3.0),
    ('tCz',   'CC(C)(C)c1ccc2c(c1)[nH:1]c1cc(C(C)(C)C)ccc12',     2.0),
    ('DPA',   '[NH:1](c1ccccc1)c1ccccc1',                         2.5),
    ('DTPA',  '[NH:1](c1ccc(C(C)(C)C)cc1)c1ccc(C(C)(C)C)cc1',     1.0),
    ('PXZ',   'c1ccc2c(c1)[nH:1]c1ccccc1O2',                      0.6),
    ('PTZ',   'c1ccc2c(c1)[nH:1]c1ccccc1S2',                      0.6),
    ('DBF',   'c1ccc2c(c1)oc1[cH:1]cccc12',                       0.6),
    ('DBT',   'c1ccc2c(c1)sc1[cH:1]cccc12',                       0.6),
    ('DBSe',  'c1ccc2c(c1)[se]c1[cH:1]cccc12',                    0.3),
]
# Pre-parse and resolve marker once (shared by all workers via fork).
_DONOR_CACHE=[]
for _lbl,_smi,_wt in DONOR_LIB:
    _dm=MolFromSmiles(_smi)
    if _dm is None: continue
    _conn=None
    for _ai,_at_obj in enumerate(_dm.GetAtoms()):
        if _at_obj.GetAtomMapNum()==1:
            _conn=_ai; _at_obj.SetAtomMapNum(0); break
    if _conn is None: continue
    _DONOR_CACHE.append((_lbl,_dm,_conn,_wt))
_DONOR_WEIGHTS=np.array([d[3] for d in _DONOR_CACHE],dtype=np.float64)
if _DONOR_WEIGHTS.sum()>0: _DONOR_WEIGHTS/=_DONOR_WEIGHTS.sum()

def _grft(rw, parent_i, donor_idx, rng):
    """Graft donor #donor_idx onto aryl-CH at parent_i.

    Adds donor atoms/bonds to rw and forms the new connection bond.
    Consumes one H on the parent and one H on the donor's connection atom.
    Returns the donor label on success, or None on failure.
    """
    if not _DONOR_CACHE: return None
    pa=rw.GetAtomWithIdx(parent_i)
    if pa.GetTotalNumHs()<=0: return None
    lbl, donor_mol, conn_idx, _ = _DONOR_CACHE[donor_idx]
    da_orig=donor_mol.GetAtomWithIdx(conn_idx)
    if da_orig.GetTotalNumHs()<=0: return None
    # Copy donor atoms into rw, remembering index map.
    map_d2new={}
    for atom in donor_mol.GetAtoms():
        new_idx=rw.AddAtom(Chem.Atom(atom.GetAtomicNum()))
        nat=rw.GetAtomWithIdx(new_idx)
        nat.SetIsAromatic(atom.GetIsAromatic())
        nat.SetFormalCharge(atom.GetFormalCharge())
        # Carry explicit H count for the donor's connection N (it had 1 H);
        # we will subtract 1 below.
        if atom.GetNumExplicitHs()>0:
            nat.SetNumExplicitHs(atom.GetNumExplicitHs())
            nat.SetNoImplicit(True)
        map_d2new[atom.GetIdx()]=new_idx
    for bond in donor_mol.GetBonds():
        rw.AddBond(map_d2new[bond.GetBeginAtomIdx()],
                   map_d2new[bond.GetEndAtomIdx()],
                   bond.GetBondType())
    new_conn=map_d2new[conn_idx]
    # Form the new connection bond (single bond, aryl–donor).
    rw.AddBond(parent_i, new_conn, Chem.BondType.SINGLE)
    # Consume one H on parent (aryl-CH → aryl-C-bonded).
    if pa.GetNoImplicit():
        pa.SetNumExplicitHs(max(0, pa.GetNumExplicitHs()-1))
    # Consume one H on donor connection atom (NH → N or CH → C).
    da_new=rw.GetAtomWithIdx(new_conn)
    if da_new.GetNumExplicitHs()>0:
        da_new.SetNumExplicitHs(max(0, da_new.GetNumExplicitHs()-1))
    # Aryl carbons in donor that lost an H must allow implicit Hs again.
    da_new.SetNoImplicit(False)
    return lbl

def _cn(rw, i):
    """Cyano substitution: aryl-CH at i → aryl-C(-C#N).

    Adds two atoms (one sp C, one N) and the triple bond.
    """
    a=rw.GetAtomWithIdx(i)
    if a.GetTotalNumHs()<=0: return False
    c1=rw.AddAtom(Chem.Atom(6))   # sp carbon of CN
    n1=rw.AddAtom(Chem.Atom(7))   # nitrile N
    rw.GetAtomWithIdx(c1).SetIsAromatic(False)
    rw.GetAtomWithIdx(n1).SetIsAromatic(False)
    rw.AddBond(i,  c1, Chem.BondType.SINGLE)
    rw.AddBond(c1, n1, Chem.BondType.TRIPLE)
    if a.GetNoImplicit(): a.SetNumExplicitHs(max(0, a.GetNumExplicitHs()-1))
    return True

def _so2_oxidize(rw, s_idx):
    """Promote a sulfide-S in the ring to a sulfone S(=O)2.

    The S atom must be aromatic and divalent (typical thiophene/dibenzothiophene
    S). After oxidation the S is no longer aromatic; ring may remain aromatic
    only if other atoms compensate (rare). In practice we expect this to break
    aromaticity of the immediate ring — we therefore mark the molecule as
    requiring the sanitiser to re-perceive aromaticity. Add two =O atoms.
    """
    s=rw.GetAtomWithIdx(s_idx)
    if s.GetAtomicNum()!=16: return False
    if s.GetDegree()!=2: return False
    s.SetIsAromatic(False)
    o1=rw.AddAtom(Chem.Atom(8)); rw.GetAtomWithIdx(o1).SetIsAromatic(False)
    o2=rw.AddAtom(Chem.Atom(8)); rw.GetAtomWithIdx(o2).SetIsAromatic(False)
    rw.AddBond(s_idx, o1, Chem.BondType.DOUBLE)
    rw.AddBond(s_idx, o2, Chem.BondType.DOUBLE)
    # Convert S–C ring bonds from aromatic to single (sulfone S is sp3-like).
    for b in list(s.GetBonds()):
        oi=b.GetOtherAtomIdx(s_idx)
        if rw.GetAtomWithIdx(oi).GetAtomicNum()==6 and b.GetBondType()==Chem.BondType.AROMATIC:
            b.SetBondType(Chem.BondType.SINGLE)
    return True

def _q4(rw, i, j):
    """sp3 quaternary bridge: convert biaryl single bond (i,j) into a
    C(Me)2 bridge by inserting one sp3 carbon between i and j (replacing
    the existing single bond).

    Pre-condition: i,j are aromatic carbons connected by a single bond
    that is *not* in a ring (so removing it doesn't break aromaticity).
    Post: i — Cq(Me)(Me) — j; both aromatic rings preserved; molecule
    becomes locally sp3-bridged (DMAC/9,9-dimethylfluorene-like).
    """
    bond=rw.GetBondBetweenAtoms(i,j)
    if bond is None: return False
    if bond.IsInRing(): return False
    if bond.GetBondType()!=Chem.BondType.SINGLE: return False
    # Add the sp3 quaternary carbon and two methyl carbons.
    cq=rw.AddAtom(Chem.Atom(6))
    rw.GetAtomWithIdx(cq).SetIsAromatic(False)
    me1=rw.AddAtom(Chem.Atom(6)); rw.GetAtomWithIdx(me1).SetIsAromatic(False)
    me2=rw.AddAtom(Chem.Atom(6)); rw.GetAtomWithIdx(me2).SetIsAromatic(False)
    rw.RemoveBond(i,j)
    rw.AddBond(i, cq, Chem.BondType.SINGLE)
    rw.AddBond(cq, j, Chem.BondType.SINGLE)
    rw.AddBond(cq, me1, Chem.BondType.SINGLE)
    rw.AddBond(cq, me2, Chem.BondType.SINGLE)
    return True

# ═══════════════════════════════════════════════════════════════════
#  v15 — ν-DABNA RIM EXTENSION  &  P-CHALCOGENIDE INSERTION
# ═══════════════════════════════════════════════════════════════════
def _ann_BN(rw, i, j, b_sub='Ph'):
    """ν-DABNA-style ring-fusion B/N extension at perimeter edge (i, j).

    v17: emits the canonical Kekulé form RDKit returns for an N-aryl,
    B-aryl 1,2-azaborine. Fuses a NEW 6-membered ring across the
    existing aromatic edge (i, j) of the parent BN-MR core. The new
    ring contains exactly one N and one B at ADJACENT positions
    (1,2-azaborine motif), plus four ring carbons (counting the shared
    edge endpoints i and j).

    Topology (going around the new ring):
        i = c0 — N — B — c1 = j — (back to i via the shared edge,
        which is demoted from AROMATIC to SINGLE so the new ring's
        Kekulé form is locally consistent).

    IMPORTANT — RDKit aromaticity perception:
        With BOTH N and B carrying aryl pendants, RDKit does NOT
        perceive this 6-ring as aromatic. The canonical form RDKit
        returns is `C1=CB(c2ccccc2)N(c2ccccc2)C=C1` — explicit Kekulé,
        non-aromatic. (v16's earlier docstring claimed Hückel-6π
        aromaticity; that claim was incorrect for RDKit's perception
        model.) The π count argument (N lone pair + 4 C contributions
        + 0 from B = 6 e) is chemically defensible but the molecule is
        not flagged aromatic by RDKit.
        DOWNSTREAM IMPACT: `_get_core` Stage A (aromatic-only) will
        not include the new ring, but Stage B (all-rings, MR-motif)
        DOES — so the family classifier still labels these molecules
        as BN-MR and `n_boron_in_core` increments correctly. Verified
        in test ITEM 11.

    Both N and B carry a Kekulé phenyl pendant, matching the canonical
    ν-DABNA / DABNA-extension substitution pattern (N-aryl + B-aryl).
    The new ring bonds are emitted in explicit Kekulé form; the parent's
    i—j edge is demoted from AROMATIC to SINGLE so the sanitiser can
    re-kekulize the parent ring consistently.

    Pre: i and j are aromatic CH atoms on the perimeter of the parent
         core, connected by an aromatic bond, each with ≥1 H. The parent
         must already contain at least one B or BN motif so that the new
         azaborine extends an MR pattern rather than inventing one
         de novo (this is enforced upstream in `_SC.__init__`).

    Returns True on success.
    """
    ai=rw.GetAtomWithIdx(i)
    aj=rw.GetAtomWithIdx(j)
    if ai.GetTotalNumHs()<=0 or aj.GetTotalNumHs()<=0: return False
    if not (ai.GetIsAromatic() and aj.GetIsAromatic()): return False
    if not (ai.GetAtomicNum()==6 and aj.GetAtomicNum()==6): return False
    if ai.GetDegree()>2 or aj.GetDegree()>2: return False
    bond_ij=rw.GetBondBetweenAtoms(i, j)
    if bond_ij is None: return False
    # The shared edge must be aromatic (i.e. lie inside an aromatic ring).
    if bond_ij.GetBondType()!=Chem.BondType.AROMATIC: return False

    # ── New ring atoms ────────────────────────────────────────────────
    # Build the new ring in the canonical Kekulé form RDKit returns for
    # an N-aryl, B-aryl 1,2-azaborine: C=C-B(Ph)-N(Ph)-C=C (the parent
    # i—j bond becomes the SINGLE bond closing the ring). The
    # docstring's earlier "Hückel-aromatic" claim is incorrect: RDKit
    # does NOT perceive this 6-ring as aromatic when N and B both carry
    # aryl pendants, so we explicitly emit the Kekulé form and let the
    # sanitiser re-perceive whatever it can. The bond we ADD between i
    # and the new C must be DOUBLE (to satisfy the carbon valence of c0
    # at degree 2 in the new ring), and likewise c1—j is DOUBLE.
    # Sanitisation will kekulize the parent's adjoining ring so the
    # i—j bond becomes its single-bond Kekulé partner.
    c0=rw.AddAtom(Chem.Atom(6))   # C bonded to i (double) and to nN (single)
    nN=rw.AddAtom(Chem.Atom(7))   # N (no H) — bears N-phenyl pendant
    nB=rw.AddAtom(Chem.Atom(5))   # B (no H) — bears B-phenyl pendant
    c1=rw.AddAtom(Chem.Atom(6))   # C bonded to nB (single) and to j (double)
    aN=rw.GetAtomWithIdx(nN); aN.SetNumExplicitHs(0); aN.SetNoImplicit(True)
    aB=rw.GetAtomWithIdx(nB); aB.SetNumExplicitHs(0); aB.SetNoImplicit(True)
    aB.SetFormalCharge(0)

    # New ring bonds (canonical Kekulé pattern; matches the canonical
    # RDKit output `C1=CB(Ph)N(Ph)C=C1`):
    #     i = c0 — nN — nB — c1 = j  (with the existing i—j as single)
    rw.AddBond(i,   c0, Chem.BondType.DOUBLE)
    rw.AddBond(c0,  nN, Chem.BondType.SINGLE)
    rw.AddBond(nN,  nB, Chem.BondType.SINGLE)
    rw.AddBond(nB,  c1, Chem.BondType.SINGLE)
    rw.AddBond(c1,  j,  Chem.BondType.DOUBLE)

    # The shared edge i—j was AROMATIC; force it to SINGLE so the new
    # ring's Kekulé form is locally consistent. Sanitiser will re-perceive
    # aromaticity in the parent ring after kekulization.
    bond_ij.SetBondType(Chem.BondType.SINGLE)
    bond_ij.SetIsAromatic(False)
    ai.SetIsAromatic(False)
    aj.SetIsAromatic(False)

    # i and j become ring-junctions (degree 3 in the fused system).
    # Their H counts will be re-computed by the sanitiser; only force
    # decrement when the molecule had explicit H tracking.
    if ai.GetNoImplicit():
        ai.SetNumExplicitHs(max(0, ai.GetNumExplicitHs()-1))
    if aj.GetNoImplicit():
        aj.SetNumExplicitHs(max(0, aj.GetNumExplicitHs()-1))

    # ── N-phenyl pendant (Kekulé form; sanitiser will rearomatise) ───
    ph_n=[rw.AddAtom(Chem.Atom(6)) for _ in range(6)]
    rw.AddBond(nN,    ph_n[0], Chem.BondType.SINGLE)
    rw.AddBond(ph_n[0],ph_n[1],Chem.BondType.DOUBLE)
    rw.AddBond(ph_n[1],ph_n[2],Chem.BondType.SINGLE)
    rw.AddBond(ph_n[2],ph_n[3],Chem.BondType.DOUBLE)
    rw.AddBond(ph_n[3],ph_n[4],Chem.BondType.SINGLE)
    rw.AddBond(ph_n[4],ph_n[5],Chem.BondType.DOUBLE)
    rw.AddBond(ph_n[5],ph_n[0],Chem.BondType.SINGLE)

    # ── B-aryl pendant (Kekulé form; sanitiser will rearomatise) ─────
    # b_sub='Ph' → phenyl (rim_BN / DABNA-extension default);
    # b_sub='Mes' → mesityl (2,4,6-trimethylphenyl — the canonical bulky MR
    #   boron of real emitters). The mesityl variant is used by the v22 Phase-2
    #   multi-boron / double-borylation operators so their products are DISTINCT
    #   from rim_BN (and need not be deduped away against it).
    ph_b=[rw.AddAtom(Chem.Atom(6)) for _ in range(6)]
    rw.AddBond(nB,    ph_b[0], Chem.BondType.SINGLE)
    rw.AddBond(ph_b[0],ph_b[1],Chem.BondType.DOUBLE)
    rw.AddBond(ph_b[1],ph_b[2],Chem.BondType.SINGLE)
    rw.AddBond(ph_b[2],ph_b[3],Chem.BondType.DOUBLE)
    rw.AddBond(ph_b[3],ph_b[4],Chem.BondType.SINGLE)
    rw.AddBond(ph_b[4],ph_b[5],Chem.BondType.DOUBLE)
    rw.AddBond(ph_b[5],ph_b[0],Chem.BondType.SINGLE)
    if b_sub=='Mes':
        for k in (1, 3, 5):
            me=rw.AddAtom(Chem.Atom(6)); rw.AddBond(ph_b[k], me, Chem.BondType.SINGLE)

    return True

def _pinsert(rw, i, j, chalcogen=8):
    """P-chalcogenide insertion: replace biaryl single bond (i,j) with a
    P(=X)(Ph) bridge, where X ∈ {O (Z=8), S (Z=16), Se (Z=34)}.

    Result topology: i — P(=X)(Ph) — j   (DPSPO / DPSP=Se motif).
    P is tetravalent (sp³): bonds to i, j, =X, and Ph.

    Pre-condition: (i,j) is a single bond outside any ring between two
    aromatic carbons (same as for q4).
    """
    if chalcogen not in (8, 16, 34): return False
    bond = rw.GetBondBetweenAtoms(i, j)
    if bond is None: return False
    if bond.IsInRing(): return False
    if bond.GetBondType() != Chem.BondType.SINGLE: return False
    # Add P, =X, and a Kekulé-form phenyl pendant on P.
    P_idx = rw.AddAtom(Chem.Atom(15))
    X_idx = rw.AddAtom(Chem.Atom(chalcogen))
    ph = [rw.AddAtom(Chem.Atom(6)) for _ in range(6)]
    rw.RemoveBond(i, j)
    rw.AddBond(i,     P_idx, Chem.BondType.SINGLE)
    rw.AddBond(P_idx, j,     Chem.BondType.SINGLE)
    rw.AddBond(P_idx, X_idx, Chem.BondType.DOUBLE)
    rw.AddBond(P_idx, ph[0], Chem.BondType.SINGLE)
    # Phenyl ring (Kekulé alternation).
    rw.AddBond(ph[0], ph[1], Chem.BondType.DOUBLE)
    rw.AddBond(ph[1], ph[2], Chem.BondType.SINGLE)
    rw.AddBond(ph[2], ph[3], Chem.BondType.DOUBLE)
    rw.AddBond(ph[3], ph[4], Chem.BondType.SINGLE)
    rw.AddBond(ph[4], ph[5], Chem.BondType.DOUBLE)
    rw.AddBond(ph[5], ph[0], Chem.BondType.SINGLE)
    return True

# ═══════════════════════════════════════════════════════════════════
#  v22 — MR-CORE TOPOLOGY BUILDERS (Phase 1)
# ═══════════════════════════════════════════════════════════════════
# Four new edit families that CONSTRUCT rigid, fused MR-compatible ring
# systems rather than decorating the periphery (cf. F / CH3 / graft_D):
#
#   carbonyl_MR_annulation : fuse a 2-quinolinone-style lactam ring
#                            (i–C(=O)–N(H)–C=C–j) across a perimeter aryl
#                            edge → embeds a conjugated carbonyl-MR motif
#                            (DiKTa/carbonyl-MR spirit). The C=O is part of
#                            a fused rigid ring, NEVER an isolated ketone.
#   QAO_DiKTa_extension    : same lactam fusion but the amide N is tertiary
#                            (N-aryl), giving an acridone/QAO-spirit motif.
#   BON_fused_extension    : fuse a 1,2-oxaborine ring (i=c0–O–B(Ar)–c1=j)
#                            → B/O-MR (DOBNA/BOBO/OBO spirit). B stays
#                            tricoordinate-neutral, O divalent-neutral.
#   rim_BON                : the direct B/O analogue of rim_BN — the same
#                            oxaborine fusion restricted to the strict rim
#                            edges of a boron-bearing core (extends the
#                            DABNA-style B/N rim idea to B/O).
#
# All four share the strict edge precondition `_valid_mr_annulation_edge`.
# Carbonyl operators keep the shared aryl edge AROMATIC (the lactam ring is
# the new, non-aromatic conjugated ring, so the parent aromatic system is
# untouched). The oxaborine operators demote the shared edge to SINGLE and
# extend the π system quinoidally across it (identical strategy to
# `_ann_BN`); the B-aryl pendant guarantees the product retains ≥3 aromatic
# rings even for small parents.
def _valid_mr_annulation_edge(mol, i, j, core=None):
    """Strict precondition shared by every v22 topology builder.

    True ⇔ (i, j) is a genuine FUSED-PERIMETER aromatic C–C edge of a
    recognisable MR core that can host a new fused ring:
      • the parent has a non-empty `_get_core` (we EXTEND an MR system, we
        never invent one from a non-MR parent);
      • both endpoints are in-core aromatic carbons, each carrying ≥1 H
        (consumed by the ring fusion) and of degree ≤2 (true perimeter CH,
        not a ring junction);
      • the connecting bond is aromatic and lies in a ring (fused system).
    """
    if mol is None: return False
    if core is None: core=_get_core(mol)
    if not core: return False
    if i not in core or j not in core: return False
    ai=mol.GetAtomWithIdx(i); aj=mol.GetAtomWithIdx(j)
    if not (ai.GetIsAromatic() and aj.GetIsAromatic()): return False
    if not (ai.GetAtomicNum()==6 and aj.GetAtomicNum()==6): return False
    if ai.GetTotalNumHs()<=0 or aj.GetTotalNumHs()<=0: return False
    if ai.GetDegree()>2 or aj.GetDegree()>2: return False
    b=mol.GetBondBetweenAtoms(i, j)
    if b is None or b.GetBondType()!=Chem.BondType.AROMATIC: return False
    if not b.IsInRing(): return False
    return True

def _ann_carbonyl_mr(rw, i, j):
    """Fuse a 2-quinolinone-style lactam ring across aromatic edge (i, j).

    New ring (shares the i–j aromatic edge, which is LEFT aromatic):
        i — C(=O) — N(H) — C = C — j
    The carbonyl carbon is trigonal sp² and conjugated; the amide N keeps
    one H (lactam). Neutral, closed-shell. The parent aromatic ring that
    owns the i–j edge is undisturbed, so the product keeps its aromatic
    rings. Returns True on success.
    """
    ai=rw.GetAtomWithIdx(i); aj=rw.GetAtomWithIdx(j)
    if ai.GetTotalNumHs()<=0 or aj.GetTotalNumHs()<=0: return False
    if not (ai.GetIsAromatic() and aj.GetIsAromatic()): return False
    if not (ai.GetAtomicNum()==6 and aj.GetAtomicNum()==6): return False
    bij=rw.GetBondBetweenAtoms(i, j)
    if bij is None or bij.GetBondType()!=Chem.BondType.AROMATIC: return False
    cC=rw.AddAtom(Chem.Atom(6)); oO=rw.AddAtom(Chem.Atom(8))
    nN=rw.AddAtom(Chem.Atom(7)); c2=rw.AddAtom(Chem.Atom(6)); c3=rw.AddAtom(Chem.Atom(6))
    rw.AddBond(i,  cC, Chem.BondType.SINGLE)
    rw.AddBond(cC, oO, Chem.BondType.DOUBLE)
    rw.AddBond(cC, nN, Chem.BondType.SINGLE)
    rw.AddBond(nN, c2, Chem.BondType.SINGLE)
    rw.AddBond(c2, c3, Chem.BondType.DOUBLE)
    rw.AddBond(c3, j,  Chem.BondType.SINGLE)
    aN=rw.GetAtomWithIdx(nN); aN.SetNumExplicitHs(1); aN.SetNoImplicit(True)
    if ai.GetNoImplicit(): ai.SetNumExplicitHs(max(0, ai.GetNumExplicitHs()-1))
    if aj.GetNoImplicit(): aj.SetNumExplicitHs(max(0, aj.GetNumExplicitHs()-1))
    return True

def _ann_QAO_DiKTa(rw, i, j):
    """Fuse an N-ARYL lactam ring across aromatic edge (i, j) (QAO/acridone
    spirit): like `_ann_carbonyl_mr` but the amide N is tertiary, bearing a
    Kekulé phenyl pendant instead of an H.

        i — C(=O) — N(Ph) — C = C — j

    Returns True on success.
    """
    ai=rw.GetAtomWithIdx(i); aj=rw.GetAtomWithIdx(j)
    if ai.GetTotalNumHs()<=0 or aj.GetTotalNumHs()<=0: return False
    if not (ai.GetIsAromatic() and aj.GetIsAromatic()): return False
    if not (ai.GetAtomicNum()==6 and aj.GetAtomicNum()==6): return False
    bij=rw.GetBondBetweenAtoms(i, j)
    if bij is None or bij.GetBondType()!=Chem.BondType.AROMATIC: return False
    cC=rw.AddAtom(Chem.Atom(6)); oO=rw.AddAtom(Chem.Atom(8))
    nN=rw.AddAtom(Chem.Atom(7)); c2=rw.AddAtom(Chem.Atom(6)); c3=rw.AddAtom(Chem.Atom(6))
    rw.AddBond(i,  cC, Chem.BondType.SINGLE)
    rw.AddBond(cC, oO, Chem.BondType.DOUBLE)
    rw.AddBond(cC, nN, Chem.BondType.SINGLE)
    rw.AddBond(nN, c2, Chem.BondType.SINGLE)
    rw.AddBond(c2, c3, Chem.BondType.DOUBLE)
    rw.AddBond(c3, j,  Chem.BondType.SINGLE)
    aN=rw.GetAtomWithIdx(nN); aN.SetNumExplicitHs(0); aN.SetNoImplicit(True)
    ph=[rw.AddAtom(Chem.Atom(6)) for _ in range(6)]
    rw.AddBond(nN,    ph[0], Chem.BondType.SINGLE)
    rw.AddBond(ph[0], ph[1], Chem.BondType.DOUBLE)
    rw.AddBond(ph[1], ph[2], Chem.BondType.SINGLE)
    rw.AddBond(ph[2], ph[3], Chem.BondType.DOUBLE)
    rw.AddBond(ph[3], ph[4], Chem.BondType.SINGLE)
    rw.AddBond(ph[4], ph[5], Chem.BondType.DOUBLE)
    rw.AddBond(ph[5], ph[0], Chem.BondType.SINGLE)
    if ai.GetNoImplicit(): ai.SetNumExplicitHs(max(0, ai.GetNumExplicitHs()-1))
    if aj.GetNoImplicit(): aj.SetNumExplicitHs(max(0, aj.GetNumExplicitHs()-1))
    return True

def _ann_BON(rw, i, j, b_sub='Ph'):
    """Fuse a 1,2-oxaborine ring across aromatic edge (i, j) — the B/O-MR
    (DOBNA/BOBO) topology and the oxygen analogue of `_ann_BN`.

    New ring (the shared i–j edge is demoted AROMATIC→SINGLE so the new
    ring's Kekulé form is locally consistent, exactly as in `_ann_BN`):

        i = c0 — O — B(R) — c1 = j

    where R is the boron substituent selected by `b_sub`:
        'Ph'  → phenyl  (faithful O-analogue of rim_BN's B-aryl);
        'Mes' → mesityl (2,4,6-trimethylphenyl — the canonical bulky MR
                boron protecting group of real DABNA/DOBNA emitters).
    The boron stays TRICOORDINATE and neutral (bonds: O, c1, R); the oxygen
    is divalent and neutral. The B-aryl pendant additionally guarantees the
    product retains ≥3 aromatic rings. Returns True on success.
    """
    ai=rw.GetAtomWithIdx(i); aj=rw.GetAtomWithIdx(j)
    if ai.GetTotalNumHs()<=0 or aj.GetTotalNumHs()<=0: return False
    if not (ai.GetIsAromatic() and aj.GetIsAromatic()): return False
    if not (ai.GetAtomicNum()==6 and aj.GetAtomicNum()==6): return False
    bij=rw.GetBondBetweenAtoms(i, j)
    if bij is None or bij.GetBondType()!=Chem.BondType.AROMATIC: return False
    c0=rw.AddAtom(Chem.Atom(6)); oO=rw.AddAtom(Chem.Atom(8))
    bB=rw.AddAtom(Chem.Atom(5)); c1=rw.AddAtom(Chem.Atom(6))
    aB=rw.GetAtomWithIdx(bB); aB.SetNoImplicit(True); aB.SetNumExplicitHs(0); aB.SetFormalCharge(0)
    aO=rw.GetAtomWithIdx(oO); aO.SetNoImplicit(True); aO.SetNumExplicitHs(0)
    rw.AddBond(i,  c0, Chem.BondType.DOUBLE)
    rw.AddBond(c0, oO, Chem.BondType.SINGLE)
    rw.AddBond(oO, bB, Chem.BondType.SINGLE)
    rw.AddBond(bB, c1, Chem.BondType.SINGLE)
    rw.AddBond(c1, j,  Chem.BondType.DOUBLE)
    bij.SetBondType(Chem.BondType.SINGLE); bij.SetIsAromatic(False)
    ai.SetIsAromatic(False); aj.SetIsAromatic(False)
    if ai.GetNoImplicit(): ai.SetNumExplicitHs(max(0, ai.GetNumExplicitHs()-1))
    if aj.GetNoImplicit(): aj.SetNumExplicitHs(max(0, aj.GetNumExplicitHs()-1))
    # B-aryl pendant (Kekulé form; sanitiser re-aromatises).
    ph=[rw.AddAtom(Chem.Atom(6)) for _ in range(6)]
    rw.AddBond(bB,    ph[0], Chem.BondType.SINGLE)
    rw.AddBond(ph[0], ph[1], Chem.BondType.DOUBLE)
    rw.AddBond(ph[1], ph[2], Chem.BondType.SINGLE)
    rw.AddBond(ph[2], ph[3], Chem.BondType.DOUBLE)
    rw.AddBond(ph[3], ph[4], Chem.BondType.SINGLE)
    rw.AddBond(ph[4], ph[5], Chem.BondType.DOUBLE)
    rw.AddBond(ph[5], ph[0], Chem.BondType.SINGLE)
    if b_sub=='Mes':
        # 2,4,6-trimethyl substitution (ipso = ph[0], so ortho/para = 1,3,5).
        for k in (1, 3, 5):
            me=rw.AddAtom(Chem.Atom(6)); rw.AddBond(ph[k], me, Chem.BondType.SINGLE)
    return True

# ═══════════════════════════════════════════════════════════════════
#  v22 — PHASE 2: CORE FUSION, SPIRO LOCKING, CHALCOGEN LOCKING
# ═══════════════════════════════════════════════════════════════════
# Rigidification + SOC-relevant topology operators, tightly constrained:
#
#   multi_boron_fusion       : azaborine ring fusion on a parent that ALREADY
#                              has ≥1 core boron → a genuine multi-boron MR
#                              framework (controlled extension, not a random B).
#   direct_double_borylation : azaborine fusion at TWO disjoint, symmetry-
#                              distinct perimeter edges in one edit → a
#                              symmetric double-MR motif.
#   spirofluorene_fusion     : a rotatable biaryl → 9,9'-spirobifluorene
#                              (a TRUE spiro carbon shared by two fluorenes).
#   spiro_lock               : a rotatable biaryl → spiro[fluorene-cyclopentane]
#                              (a lighter true-spiro lock).
#   sulfur_lock / chalcogen_lock : bridge the ortho-CH carbons of a biaryl with
#                              a single divalent S/Se(/Te) → a FUSED dibenzo-
#                              chalcogenophene (intramolecular lock, not a
#                              dangling thioether). Te only with --exploratory.
#   site_specific_chalcogen_scan / O_to_S_position_scan / O_to_Se_position_scan :
#                              symmetry-distinct in-ring chalcogen swaps that
#                              preserve valence, aromaticity and MR-core identity.
#
# Every product is gated by `_safe` + `_hard_filter` (charge/radical/retro/
# macrocycle/heavy-atom/rotatable-bond/MR-motif), so unsafe species cannot
# pass. The builders below additionally enforce strict local preconditions.
def _ortho_ch_neighbor(mol, center, exclude):
    """An aromatic-CH neighbour of `center` other than `exclude` (the carbon
    that will be bridged when rigidifying a biaryl into a fluorene/DBT). None
    if no suitable ortho CH exists."""
    a=mol.GetAtomWithIdx(center)
    for nb in a.GetNeighbors():
        if nb.GetIdx()==exclude: continue
        if (nb.GetAtomicNum()==6 and nb.GetIsAromatic() and nb.GetTotalNumHs()>0):
            return nb.GetIdx()
    return None

def _count_spiro_atoms(mol):
    """Number of true spiro atoms (an atom shared by exactly one atom between
    two distinct rings)."""
    ri=mol.GetRingInfo(); rings=[set(r) for r in ri.AtomRings()]; spiro=set()
    for x in range(mol.GetNumAtoms()):
        mem=[r for r in rings if x in r]
        for a in range(len(mem)):
            for b in range(a+1, len(mem)):
                if len(mem[a]&mem[b])==1: spiro.add(x); break
    return len(spiro)

def _symmetry_distinct_sites(mol, indices):
    """One representative atom index per canonical-rank symmetry class — used
    so the chalcogen scans never enumerate equivalent (duplicate) products."""
    if not indices: return []
    try:
        ranks=list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    except Exception:
        return list(indices)
    seen=set(); out=[]
    for i in indices:
        r=ranks[i] if i<len(ranks) else i
        if r in seen: continue
        seen.add(r); out.append(i)
    return out

def _valid_borylation_pair(mol, e1, e2, core=None):
    """Both edges are valid MR-annulation edges, the four atoms are distinct,
    and the two new rings are not directly adjacent (no bond between them)."""
    if core is None: core=_get_core(mol)
    (i1,j1),(i2,j2)=e1,e2
    if len({i1,j1,i2,j2})<4: return False
    if not _valid_mr_annulation_edge(mol,i1,j1,core): return False
    if not _valid_mr_annulation_edge(mol,i2,j2,core): return False
    for a in (i1,j1):
        for b in (i2,j2):
            if mol.GetBondBetweenAtoms(a,b) is not None: return False
    return True

def _valid_spiro_lock_site(mol, i, j):
    """(i,j) is a non-ring biaryl single bond between two aromatic carbons,
    each carrying an ortho aromatic CH that can be bridged to a spiro centre."""
    b=mol.GetBondBetweenAtoms(i,j)
    if b is None or b.IsInRing(): return False
    if b.GetBondType()!=Chem.BondType.SINGLE: return False
    ai=mol.GetAtomWithIdx(i); aj=mol.GetAtomWithIdx(j)
    if not (ai.GetIsAromatic() and aj.GetIsAromatic()): return False
    if not (ai.GetAtomicNum()==6 and aj.GetAtomicNum()==6): return False
    if _ortho_ch_neighbor(mol,i,j) is None: return False
    if _ortho_ch_neighbor(mol,j,i) is None: return False
    return True

def _valid_chalcogen_lock_pair(mol, i, j):
    """Geometry-compatible peripheral aryl positions for an intramolecular
    chalcogen lock: identical precondition to the spiro lock (ortho-bridgeable
    biaryl), since both rigidify a biaryl into a fused 5-ring."""
    return _valid_spiro_lock_site(mol, i, j)

def _add_kekule_benzene(rw):
    """Append a Kekulé benzene ring; return its six atom indices a0..a5."""
    a=[rw.AddAtom(Chem.Atom(6)) for _ in range(6)]
    rw.AddBond(a[0],a[1],Chem.BondType.DOUBLE)
    rw.AddBond(a[1],a[2],Chem.BondType.SINGLE)
    rw.AddBond(a[2],a[3],Chem.BondType.DOUBLE)
    rw.AddBond(a[3],a[4],Chem.BondType.SINGLE)
    rw.AddBond(a[4],a[5],Chem.BondType.DOUBLE)
    rw.AddBond(a[5],a[0],Chem.BondType.SINGLE)
    return a

def _make_fluorene_bridge(rw, i, j):
    """Bridge the ortho-CH carbons of biaryl bond (i,j) with a new sp³ carbon,
    forming the fluorene central 5-ring  Cstar–iN–i–j–jN. Returns
    (Cstar, iN, jN) on success, else None."""
    bij=rw.GetBondBetweenAtoms(i,j)
    if bij is None or bij.IsInRing(): return None
    if bij.GetBondType()!=Chem.BondType.SINGLE: return None
    iN=_ortho_ch_neighbor(rw,i,j); jN=_ortho_ch_neighbor(rw,j,i)
    if iN is None or jN is None: return None
    cstar=rw.AddAtom(Chem.Atom(6))
    ac=rw.GetAtomWithIdx(cstar); ac.SetNoImplicit(True); ac.SetNumExplicitHs(0)
    rw.AddBond(cstar,iN,Chem.BondType.SINGLE)
    rw.AddBond(cstar,jN,Chem.BondType.SINGLE)
    for k in (iN,jN):
        a=rw.GetAtomWithIdx(k)
        if a.GetNoImplicit(): a.SetNumExplicitHs(max(0,a.GetNumExplicitHs()-1))
    return cstar, iN, jN

def _spirofluorene_fusion(rw, i, j):
    """Biaryl (i,j) → 9,9'-spirobifluorene. The parent biaryl becomes fluorene
    #1; a NEW biphenyl-2,2'-diyl forms fluorene #2; both share the spiro Cstar
    (degree-4 sp³). Returns True on success."""
    br=_make_fluorene_bridge(rw,i,j)
    if br is None: return False
    cstar,_,_=br
    a=_add_kekule_benzene(rw); b=_add_kekule_benzene(rw)
    rw.AddBond(a[0],b[0],Chem.BondType.SINGLE)   # biphenyl bond of fluorene #2
    rw.AddBond(cstar,a[1],Chem.BondType.SINGLE)  # close the 2nd fluorene 5-ring
    rw.AddBond(cstar,b[1],Chem.BondType.SINGLE)
    return True

def _spiro_lock(rw, i, j):
    """Biaryl (i,j) → spiro[fluorene-9,1'-cyclopentane]: a rigid TRUE spiro with
    a compact saturated partner ring. Returns True on success."""
    br=_make_fluorene_bridge(rw,i,j)
    if br is None: return False
    cstar,_,_=br
    p=[rw.AddAtom(Chem.Atom(6)) for _ in range(4)]   # 4 sp³ CH2
    rw.AddBond(cstar,p[0],Chem.BondType.SINGLE)
    rw.AddBond(p[0],p[1],Chem.BondType.SINGLE)
    rw.AddBond(p[1],p[2],Chem.BondType.SINGLE)
    rw.AddBond(p[2],p[3],Chem.BondType.SINGLE)
    rw.AddBond(p[3],cstar,Chem.BondType.SINGLE)
    return True

def _chalcogen_lock(rw, i, j, Z=16):
    """Biaryl (i,j) → dibenzo[b,d]chalcogenophene: bridge the ortho-CH carbons
    with a single divalent chalcogen X (Z∈{16 S,34 Se,52 Te}), forming the
    fused 5-ring  X–iN–i–j–jN. X is neutral & divalent (no X–X bond, no
    overcoordination). Returns True on success."""
    if Z not in (16,34,52): return False
    bij=rw.GetBondBetweenAtoms(i,j)
    if bij is None or bij.IsInRing(): return False
    if bij.GetBondType()!=Chem.BondType.SINGLE: return False
    iN=_ortho_ch_neighbor(rw,i,j); jN=_ortho_ch_neighbor(rw,j,i)
    if iN is None or jN is None: return False
    x=rw.AddAtom(Chem.Atom(Z))
    ax=rw.GetAtomWithIdx(x); ax.SetNoImplicit(True); ax.SetNumExplicitHs(0); ax.SetFormalCharge(0)
    rw.AddBond(x,iN,Chem.BondType.SINGLE)
    rw.AddBond(x,jN,Chem.BondType.SINGLE)
    for k in (iN,jN):
        a=rw.GetAtomWithIdx(k)
        if a.GetNoImplicit(): a.SetNumExplicitHs(max(0,a.GetNumExplicitHs()-1))
    return True

def _sulfur_lock(rw, i, j):
    """Intramolecular sulfur lock (S-specialisation of `_chalcogen_lock`):
    biaryl (i,j) → dibenzothiophene."""
    return _chalcogen_lock(rw, i, j, Z=16)

def _multi_boron_fusion(rw, i, j):
    """Fuse one azaborine ring (reusing the battle-tested `_ann_BN`) onto a
    perimeter edge. Site enumeration restricts this to parents that ALREADY
    contain a core boron, so the product is a genuine multi-boron MR framework
    (controlled resonance extension, not a lone added B). Uses a MESITYL
    boron so the product is distinct from a single rim_BN azaborine (B-phenyl)
    and is not deduped away against it."""
    return _ann_BN(rw, i, j, b_sub='Mes')

def _direct_double_borylation(rw, i1, j1, i2, j2):
    """Fuse azaborine rings at TWO disjoint edges in a single edit → a
    symmetric double-MR motif (mesityl boron). Both fusions must succeed (the
    second uses the parent indices i2,j2, which stay valid because `_ann_BN`
    only appends atoms). Returns True only if both succeed."""
    if not _ann_BN(rw, i1, j1, b_sub='Mes'): return False
    if not _ann_BN(rw, i2, j2, b_sub='Mes'): return False
    return True

def _site_specific_chalcogen_scan(rw, i, target_Z):
    """In-place ring-chalcogen swap at atom i (O/S/Se/Te → heavier chalcogen
    target_Z∈{16,34,52}). Valence/aromaticity are re-derived by the sanitiser;
    MR-core identity is backstopped by `_hard_filter`. Returns True on success."""
    if target_Z not in (16,34,52): return False
    a=rw.GetAtomWithIdx(i)
    if a.GetAtomicNum() not in (8,16,34,52): return False
    a.SetAtomicNum(target_Z); a.SetFormalCharge(0)
    a.SetNumExplicitHs(0); a.SetNoImplicit(False)
    return True

# ── v22 Phase 2b: DE-NOVO precursor-then-lock ─────────────────────────
# The spiro / chalcogen-lock operators above can only RIGIDIFY a biaryl that
# already exists in the parent. The de-novo variants below first attach a fresh
# phenyl to a perimeter aryl-CH of the core (creating the biaryl precursor), then
# immediately bridge it into a CORE-FUSED fluorene / dibenzochalcogenophene — so
# these families can be generated on fully-fused, biaryl-free seeds too. The
# bridge fuses across an existing perimeter CH–CH edge (a, aN), leaving the MR
# core intact; `_hard_filter` (incl. the heavy-atom cap) backstops the product.
def _denovo_fluorene(rw, a, aN):
    """Attach a phenyl to perimeter CH `a` (new biaryl a–p0), then bridge the
    adjacent core CH `aN` and the phenyl's ortho-C (p1) with a new sp³ carbon,
    forming a core-fused fluorene 5-ring (Cstar–aN–a–p0–p1). Returns the spiro
    carbon index, or None on failure."""
    aa=rw.GetAtomWithIdx(a); an=rw.GetAtomWithIdx(aN)
    if aa.GetTotalNumHs()<=0 or an.GetTotalNumHs()<=0: return None
    if not (aa.GetIsAromatic() and an.GetIsAromatic()): return None
    if not (aa.GetAtomicNum()==6 and an.GetAtomicNum()==6): return None
    if rw.GetBondBetweenAtoms(a, aN) is None: return None
    p=_add_kekule_benzene(rw)
    rw.AddBond(a, p[0], Chem.BondType.SINGLE)
    if aa.GetNoImplicit(): aa.SetNumExplicitHs(max(0, aa.GetNumExplicitHs()-1))
    cstar=rw.AddAtom(Chem.Atom(6))
    ac=rw.GetAtomWithIdx(cstar); ac.SetNoImplicit(True); ac.SetNumExplicitHs(0)
    rw.AddBond(cstar, aN, Chem.BondType.SINGLE)
    rw.AddBond(cstar, p[1], Chem.BondType.SINGLE)
    if an.GetNoImplicit(): an.SetNumExplicitHs(max(0, an.GetNumExplicitHs()-1))
    return cstar

def _spirofluorene_fusion_dn(rw, a, aN):
    """De-novo core-fused 9,9'-spirobifluorene (no pre-existing biaryl needed)."""
    cstar=_denovo_fluorene(rw, a, aN)
    if cstar is None: return False
    b1=_add_kekule_benzene(rw); b2=_add_kekule_benzene(rw)
    rw.AddBond(b1[0], b2[0], Chem.BondType.SINGLE)   # 2nd fluorene biphenyl bond
    rw.AddBond(cstar, b1[1], Chem.BondType.SINGLE)
    rw.AddBond(cstar, b2[1], Chem.BondType.SINGLE)
    return True

def _spiro_lock_dn(rw, a, aN):
    """De-novo core-fused spiro[fluorene-9,1'-cyclopentane]."""
    cstar=_denovo_fluorene(rw, a, aN)
    if cstar is None: return False
    p=[rw.AddAtom(Chem.Atom(6)) for _ in range(4)]
    rw.AddBond(cstar, p[0], Chem.BondType.SINGLE); rw.AddBond(p[0], p[1], Chem.BondType.SINGLE)
    rw.AddBond(p[1], p[2], Chem.BondType.SINGLE); rw.AddBond(p[2], p[3], Chem.BondType.SINGLE)
    rw.AddBond(p[3], cstar, Chem.BondType.SINGLE)
    return True

def _denovo_chalcogen_lock(rw, a, aN, Z=16):
    """De-novo core-fused dibenzochalcogenophene: attach phenyl to `a`, bridge
    `aN` and the phenyl ortho with a divalent chalcogen X (Z∈{16,34,52})."""
    if Z not in (16,34,52): return False
    aa=rw.GetAtomWithIdx(a); an=rw.GetAtomWithIdx(aN)
    if aa.GetTotalNumHs()<=0 or an.GetTotalNumHs()<=0: return False
    if not (aa.GetIsAromatic() and an.GetIsAromatic()): return False
    if not (aa.GetAtomicNum()==6 and an.GetAtomicNum()==6): return False
    if rw.GetBondBetweenAtoms(a, aN) is None: return False
    p=_add_kekule_benzene(rw)
    rw.AddBond(a, p[0], Chem.BondType.SINGLE)
    if aa.GetNoImplicit(): aa.SetNumExplicitHs(max(0, aa.GetNumExplicitHs()-1))
    x=rw.AddAtom(Chem.Atom(Z))
    ax=rw.GetAtomWithIdx(x); ax.SetNoImplicit(True); ax.SetNumExplicitHs(0); ax.SetFormalCharge(0)
    rw.AddBond(x, aN, Chem.BondType.SINGLE); rw.AddBond(x, p[1], Chem.BondType.SINGLE)
    if an.GetNoImplicit(): an.SetNumExplicitHs(max(0, an.GetNumExplicitHs()-1))
    return True

# ═══════════════════════════════════════════════════════════════════
#  v23 — FUSED-CORE ASSEMBLY (multi-MR-core oligomer builder)
# ═══════════════════════════════════════════════════════════════════
# All v15–v22 operators are UNARY: they perturb a single seed core (substitute
# an atom, fuse one ring, graft one donor). They cannot assemble the repeating
# multi-core MR-TADF architectures (e.g. m-/pm-CzB10-Mes-coreN: ~160 heavy
# atoms, 10 borons, multiple fused MR units) because reaching those from a
# single-core seed needs O(80) atoms added in one step. This operator closes
# that gap: it joins TWO copies of the parent core into a bis-core, which the
# generator can then re-seed/extend on subsequent passes to reach tris-/tetra-
# core systems. Validity is enforced downstream by `_safe` (SanitizeMol) +
# `_hard_filter`, exactly like every other operator — invalid kekulé/valence
# products are silently dropped, so success rate is modest by design.
def _perimeter_ch(mol, core):
    """Perimeter aromatic CH carbons of the MR core (one H, degree ≤ 2)."""
    out=[]
    for i in core:
        a=mol.GetAtomWithIdx(i)
        if (a.GetIsAromatic() and a.GetAtomicNum()==6
                and a.GetTotalNumHs()>0 and a.GetDegree()<=2):
            out.append(i)
    return out

def _perimeter_chch_edges(mol, core):
    """Perimeter CH–CH aromatic bonds of the core (both endpoints carry an H)."""
    out=[]; seen=set(); chs=set(_perimeter_ch(mol,core))
    for i in chs:
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            j=nb.GetIdx()
            if j in chs and j>i and (i,j) not in seen:
                b=mol.GetBondBetweenAtoms(i,j)
                if b is not None and b.GetBondType()==Chem.BondType.AROMATIC:
                    out.append((i,j)); seen.add((i,j))
    return out

def _consume_perimeter_h(rw, k):
    """Spend one H at a perimeter CH so a new bond can be attached. Mirrors the
    H-bookkeeping in `_ann` (implicit-H atoms are fixed up by SanitizeMol)."""
    a=rw.GetAtomWithIdx(k)
    if a.GetTotalNumHs()<=0: return False
    if a.GetNoImplicit(): a.SetNumExplicitHs(max(0, a.GetNumExplicitHs()-1))
    return True

def _core_assembly_rw(parent_mol, core, rng, mode='biaryl', n_units=2):
    """Assemble a multi-MR-core oligomer from copies of the parent core.

      mode='biaryl'       : single aryl–aryl bond between a perimeter CH of each
                            copy (meta/para-LINKED dimer; adds one rotatable
                            bond — the classic biaryl-linked multi-MR motif).
      mode='fused'        : a NEW central benzene ring fused across a perimeter
                            CH–CH edge of each copy (anthracene-style para fusion
                            → rigid, fully-fused dimer with NO new rotatable
                            bond, but the two cores are BRIDGED by an added ring,
                            not directly fused).
      mode='fused_direct' : true LADDER. Ortho-fuses copies by MERGING a
                            perimeter CH–CH edge of the growing product with one
                            of a fresh seed copy, so adjacent units SHARE that
                            edge's two atoms (naphthalene-style, no added atoms,
                            continuous π-backbone). Iterated up to `n_units`
                            copies — this is the only mode that reproduces the
                            directly-fused multi-unit ladder topology.

    Returns (RWMol, [(atom_idx, tag), …]) on success, else None. The product is
    NOT sanitised here; the caller's `_safe` + `_hard_filter` are the validity
    backstop (identical contract to the other topology operators).
    """
    if mode=='fused_direct':
        return _ladder_rw(parent_mol, core, rng, n_units)
    n=parent_mol.GetNumAtoms()
    try:
        rw=Chem.RWMol(Chem.CombineMols(parent_mol, parent_mol))
    except Exception:
        return None
    if mode=='biaryl':
        chs=_perimeter_ch(parent_mol, core)
        if not chs: return None
        iA=chs[rng.randint(len(chs))]
        iB=n+chs[rng.randint(len(chs))]
        if not (_consume_perimeter_h(rw,iA) and _consume_perimeter_h(rw,iB)):
            return None
        rw.AddBond(iA, iB, Chem.BondType.SINGLE)
        return rw, [(iA,'core_assembly:biaryl'),(iB,'core_assembly:biaryl')]
    # mode == 'fused': central benzene shares its two para edges with one
    # perimeter edge of each copy.  Ring order: iA–jA–p–jB–iB–q–(iA).
    edges=_perimeter_chch_edges(parent_mol, core)
    if not edges: return None
    iA,jA=edges[rng.randint(len(edges))]
    eB=edges[rng.randint(len(edges))]
    iB,jB=n+eB[0], n+eB[1]
    for k in (iA,jA,iB,jB):
        if not _consume_perimeter_h(rw,k): return None
    # Two new aromatic carbons complete a fully-aromatic central ring whose two
    # para edges are the shared parent edges (iA–jA) and (jB–iB). Building the
    # ring as AROMATIC (rather than pinning kekulé single/double, which clashes
    # with the parents' own kekulé assignment at the shared edges) lets
    # SanitizeMol find a globally consistent kekulisation — far higher yield.
    p=rw.AddAtom(Chem.Atom(6)); q=rw.AddAtom(Chem.Atom(6))
    rw.GetAtomWithIdx(p).SetIsAromatic(True)
    rw.GetAtomWithIdx(q).SetIsAromatic(True)
    rw.AddBond(jA, p,  Chem.BondType.AROMATIC)
    rw.AddBond(p,  jB, Chem.BondType.AROMATIC)
    rw.AddBond(iB, q,  Chem.BondType.AROMATIC)
    rw.AddBond(q,  iA, Chem.BondType.AROMATIC)
    return rw, [(iA,'core_assembly:fused'),(jA,'core_assembly:fused'),
                (iB,'core_assembly:fused'),(jB,'core_assembly:fused')]

def _ortho_fuse(rw, iA, jA, iB, jB):
    """Ortho-fuse by MERGING copy-B edge (iB,jB) onto copy-A edge (iA,jA): the
    two atoms become shared, so copy-B's ring is now ortho-fused to copy-A's
    ring (naphthalene-style — no atoms added, the shared bond is the fused
    edge). iB,jB are deleted and their outer ring neighbours re-attached to
    iA,jA. Returns (iA,jA) on success, else None.

    Precondition (guaranteed by `_perimeter_chch_edges`): iA,jA,iB,jB are all
    perimeter aromatic CH atoms of degree 2 (one ring neighbour besides the
    shared-edge partner) carrying an H.
    """
    aiB=rw.GetAtomWithIdx(iB); ajB=rw.GetAtomWithIdx(jB)
    oiB=[nb.GetIdx() for nb in aiB.GetNeighbors() if nb.GetIdx()!=jB]
    ojB=[nb.GetIdx() for nb in ajB.GetNeighbors() if nb.GetIdx()!=iB]
    if len(oiB)!=1 or len(ojB)!=1: return None
    aB, bB = oiB[0], ojB[0]
    if aB==jA or bB==iA or aB==bB: return None
    try:
        bt_a=rw.GetBondBetweenAtoms(iB,aB).GetBondType()
        bt_b=rw.GetBondBetweenAtoms(jB,bB).GetBondType()
    except Exception:
        return None
    # Re-attach copy-B's outer ring bonds onto the shared copy-A atoms, so the
    # B ring closes through iA…aB and jA…bB (the shared edge iA–jA replaces
    # iB–jB). Skip if that bond somehow already exists.
    if rw.GetBondBetweenAtoms(iA,aB) is None: rw.AddBond(iA, aB, bt_a)
    if rw.GetBondBetweenAtoms(jA,bB) is None: rw.AddBond(jA, bB, bt_b)
    # iA,jA become ring-fusion atoms (degree 3, no H). We deliberately do NOT
    # touch H counts here: after AddBond/RemoveAtom the implicit-valence cache
    # is stale (reading GetTotalNumHs would raise), and `_safe`'s SanitizeMol
    # recomputes the correct implicit-H count for the new degree-3 atoms anyway.
    # Delete the merged copy-B atoms (highest index first so the lower index is
    # not shifted underneath us). Bonds not incident to them are preserved and
    # re-indexed by RDKit.
    for idx in sorted((iB, jB), reverse=True):
        rw.RemoveAtom(idx)
    return (iA, jA)

def _ladder_rw(seed_mol, seed_core, rng, n_units):
    """Build a directly-fused multi-unit ladder by iteratively ortho-fusing
    fresh seed copies onto the growing product (see `fused_direct`).

    Each step sanitises the intermediate (via `_safe`) so the next perimeter is
    perceived on a valid molecule; a step that fails to fuse/sanitise simply
    stops the growth and the last good product is returned (so a 4-unit request
    that only reaches 3 still yields the trimer). Returns (RWMol, edits) once at
    least one fusion succeeded, else None.
    """
    target=max(2, int(n_units))
    prod=seed_mol; ea=[]; fused=0
    for _ in range(target-1):
        try:
            pcore=_get_core(prod)
        except Exception:
            pcore=frozenset()
        e_prod=_perimeter_chch_edges(prod, pcore) if pcore else []
        e_seed=_perimeter_chch_edges(seed_mol, seed_core)
        if not e_prod or not e_seed: break
        np_=prod.GetNumAtoms()
        try:
            rw=Chem.RWMol(Chem.CombineMols(prod, seed_mol))
        except Exception:
            break
        iA,jA=e_prod[rng.randint(len(e_prod))]
        eb=e_seed[rng.randint(len(e_seed))]
        iB,jB=np_+eb[0], np_+eb[1]
        if _ortho_fuse(rw, iA, jA, iB, jB) is None: break
        out=_safe(rw)
        if out is None: break
        _smi, prod = out
        ea.append((iA,'core_assembly:fused_direct'))
        ea.append((jA,'core_assembly:fused_direct'))
        fused+=1
    if fused==0: return None
    return Chem.RWMol(prod), ea

# ═══════════════════════════════════════════════════════════════════
#  v23 — NON-METAL RED-SHIFT-SPECIFIC MR-CORE OPERATORS
# ═══════════════════════════════════════════════════════════════════
# Three operators that fuse a rigid, pre-validated fragment DIRECTLY onto a
# perimeter aryl-CH edge of the core (ortho-fusion via `_ortho_fuse`, the same
# verified shared-edge primitive the ladder builder uses), so the addition is a
# continuous fused π-extension — never a floppy pendant. Every fragment uses
# ONLY pipeline-allowed non-metal atoms (B/C/N/O/F/P/S/Se/Te). Validity is
# enforced downstream by `_safe` (SanitizeMol) + `_hard_filter`.
#
# Each library entry is (label, SMILES). Fragments are pre-parsed once (shared
# across workers via fork) into (label, mol, [perimeter CH-CH edges]).
# core_shell_boron_insertion: donor-rich B/N shells (carry B AND N → preserve
#   B/N alternation when fused next to the core boron acceptor).
_CSBI_FRAG_SMILES=[
    ('BN-acridine',  'B1c2ccccc2[nH]c2ccccc21'),       # dibenzo-1,2-azaborine
    ('BN-DABNA',     'B1c2ccccc2N(c2ccccc2)c2ccccc21'), # N-aryl BN dibenzo unit
    ('BN-phenazaB',  'B1c2ccccc2Nc2ccccc2[nH]1'),       # diaza-borine donor shell
]
# rigid_fused_donor_extension: classic rigid donors fused into the skeleton.
_RFDE_FRAG_SMILES=[
    ('Cz',     'c1ccc2c(c1)[nH]c1ccccc12'),             # carbazole
    ('ICz',    'c1ccc2c(c1)[nH]c1cc3[nH]c4ccccc4c3cc12'),# indolo[3,2-b]carbazole
    ('acridine','c1ccc2nc3ccccc3cc2c1'),                # acridine
    ('phenazine','c1ccc2nc3ccccc3nc2c1'),               # phenazine
    ('dihydroacridine','C1c2ccccc2[nH]c2ccccc21'),      # 9,10-dihydroacridine N donor
]
# N_PAH_red_core_fusion: boron-free N-PAH / indolocarbazole red-core fragments.
_NPAH_FRAG_SMILES=[
    ('indole',  'c1ccc2[nH]ccc2c1'),
    ('Cz',      'c1ccc2c(c1)[nH]c1ccccc12'),
    ('ICz',     'c1ccc2c(c1)[nH]c1cc3[nH]c4ccccc4c3cc12'),
    ('quinoline','c1ccc2ncccc2c1'),
    ('phenanthroline','c1ccc2ccc3cccnc3c2n1'),
]
def _prep_frag_lib(smiles_pairs):
    """Pre-parse a fragment library into (label, mol, [perimeter CH-CH edges]).
    Drops any fragment that fails to parse or lacks a fusable CH-CH edge."""
    out=[]
    for lbl,smi in smiles_pairs:
        fm=MolFromSmiles(smi)
        if fm is None: continue
        edges=_perimeter_chch_edges(fm, _get_core(fm) or frozenset(range(fm.GetNumAtoms())))
        if not edges: continue
        out.append((lbl,fm,edges))
    return out
_CSBI_FRAGS=_prep_frag_lib(_CSBI_FRAG_SMILES)
_RFDE_FRAGS=_prep_frag_lib(_RFDE_FRAG_SMILES)
_NPAH_FRAGS=_prep_frag_lib(_NPAH_FRAG_SMILES)

def _fuse_fragment(parent_mol, i, j, frag_lib, rng):
    """Ortho-fuse a random fragment from `frag_lib` onto parent edge (i,j): the
    fragment's perimeter CH-CH edge is MERGED with (i,j) so the fragment ring
    becomes ortho-fused to the core (shared edge, no added linker bond, no
    pendant). Returns (RWMol, frag_label) or None. NOT sanitised here."""
    if not frag_lib: return None
    lbl, frag, fedges = frag_lib[rng.randint(len(frag_lib))]
    n=parent_mol.GetNumAtoms()
    try:
        rw=Chem.RWMol(Chem.CombineMols(parent_mol, frag))
    except Exception:
        return None
    fe=fedges[rng.randint(len(fedges))]
    iB,jB=n+fe[0], n+fe[1]
    if _ortho_fuse(rw, i, j, iB, jB) is None: return None
    return rw, lbl

def _core_shell_boron_insertion(parent_mol, i, j, rng):
    """Wrap an electron-deficient boron acceptor in a donor-rich B/N shell by
    ortho-fusing a BN-donor fragment (carries both B and N → B/N alternation
    preserved) onto a perimeter edge adjacent to the existing core boron."""
    return _fuse_fragment(parent_mol, i, j, _CSBI_FRAGS, rng)

def _rigid_fused_donor_extension(parent_mol, i, j, rng):
    """Fuse a rigid donor (carbazole / indolocarbazole / acridine / phenazine)
    DIRECTLY into the MR skeleton via ortho-fusion (shared edge), instead of
    attaching a floppy rotatable pendant donor."""
    return _fuse_fragment(parent_mol, i, j, _RFDE_FRAGS, rng)

def _N_PAH_red_core_fusion(parent_mol, i, j, rng):
    """Grow a boron-free N-PAH / indolocarbazole-type extended MR-like red core
    by ortho-fusing an N-heteroacene fragment onto a perimeter edge."""
    return _fuse_fragment(parent_mol, i, j, _NPAH_FRAGS, rng)

# ═══════════════════════════════════════════════════════════════════
#  v23 — DEDICATED DEEP-RED MR-TADF TOPOLOGY OPERATORS (Phase 3)
# ═══════════════════════════════════════════════════════════════════
# Three additional deep-red builders that do NOT replace sulfur_lock /
# rigid_fused_donor_extension / N_PAH_red_core_fusion — they are distinct
# operator branches with their own redshift_subtype tags. All use only
# pipeline-allowed non-metal atoms; products are validated by `_safe`
# (SanitizeMol) + `_hard_filter` (charge / radical / metal / over-rotatable /
# non-MR rejection).
#
# dibenzo_cg_carbazole_BO_extension: an angular dibenzo[c,g]carbazole-like
#   N-donor segment fused into B/O (or B/N/O) boron MR cores.
_DBCG_FRAG_SMILES=[
    ('DBcgCz',  'c1ccc2c(c1)c1ccc3[nH]c4ccccc4c3c1cc2'),  # dibenzo[c,g]carbazole-like
    ('benzoCz', 'c1ccc2c(c1)ccc1c2[nH]c2ccccc21'),        # benzo[c]carbazole
    ('DBcgCz2', 'c1ccc2c(c1)c1c(c2)[nH]c2ccc3ccccc3c12'), # angular dibenzocarbazole
]
# monoborylated_NAICZ_BN_fusion: a MONO-boron MR unit (exactly one B) fused onto
#   an N-PAH / (N-annulated) indolocarbazole (NAICZ) core.
_MNB_FRAG_SMILES=[
    ('BNcz',   'B1c2ccccc2[nH]c2ccccc21'),                # dibenzo-1,2-azaborine (1B,1N)
    ('DABNAm', 'B1c2ccccc2N(c2ccccc2)c2ccccc21'),         # N-aryl mono-B BN unit
    ('BNOu',   'B1Oc2ccccc2-c2ccccc2N1'),                 # B/O/N mono-B unit
]
_DBCG_FRAGS=_prep_frag_lib(_DBCG_FRAG_SMILES)
# "monoborylated" → keep only fragments carrying EXACTLY one boron.
_MNB_FRAGS=[(l,fm,e) for (l,fm,e) in _prep_frag_lib(_MNB_FRAG_SMILES)
            if sum(1 for a in fm.GetAtoms() if a.GetAtomicNum()==5)==1]

def _dibenzo_cg_carbazole_BO_extension(parent_mol, i, j, rng):
    """Fuse a dibenzo[c,g]carbazole-like angular N-donor segment into a B/O (or
    B/N/O) MR core via ortho-fusion at a perimeter edge (deep-red extension)."""
    return _fuse_fragment(parent_mol, i, j, _DBCG_FRAGS, rng)

def _monoborylated_NAICZ_BN_fusion(parent_mol, i, j, rng):
    """Fuse a MONO-boron MR unit (exactly one boron) onto an N-PAH /
    indolocarbazole (NAICZ) core via ortho-fusion at a perimeter edge."""
    return _fuse_fragment(parent_mol, i, j, _MNB_FRAGS, rng)

def _double_outer_sulfur_lock(rw, edges, rng):
    """Form ONE or TWO outer aryl–S–aryl (dibenzothiophene-type) locks across
    validated peripheral CH–CH edges of a B/N MR core, rigidifying the periphery
    (deep-red + suppressed non-radiative decay). Applies `_denovo_chalcogen_lock`
    (Z=16) on 1–2 DISJOINT edges of the SAME `rw` (in place; added atoms only, so
    original indices stay valid). Returns the list of locked (i,j) edges, or None
    if no lock could be formed. The implicit-valence cache is refreshed between
    locks so the second `GetTotalNumHs` read does not trip RDKit's precondition.
    """
    if not edges: return None
    order=list(range(len(edges))); rng.shuffle(order)
    used=set(); applied=[]
    want = 2 if (len(edges)>=2 and rng.random()<0.6) else 1
    for k in order:
        if len(applied)>=want: break
        i,j=edges[k]
        if i in used or j in used: continue          # keep the two locks disjoint
        if applied:
            try: rw.UpdatePropertyCache(strict=False)
            except Exception: break
        try:
            ok=_denovo_chalcogen_lock(rw, i, j, Z=16)
        except Exception:
            break
        if ok:
            used.add(i); used.add(j); applied.append((i,j))
    return applied or None

# ═══════════════════════════════════════════════════════════════════
#  v23 — HIGH-RISK NIR EXPLORATION OPERATORS (Phase 4)
# ═══════════════════════════════════════════════════════════════════
# Aggressive S1-lowering operators for NIR. They are PROPOSAL-LEVEL only: every
# product is flagged redshift_high_risk=1 and MUST be validated by external
# TD-DFT — the surrogate is far out of its applicability domain here. Gated by
# --enable_nir_ops; the antiaromatic perturbation additionally needs
# --experimental_nir_ops. Products still pass _safe + _hard_filter (neutral,
# closed-shell, non-metal, MR-or-N-PAH core, rotatable cap).
#
# controlled_MR_CT_NIR_bridge: weak donor–spacer / MR–spacer–acceptor CT coupling
#   via a RIGID alkyne (ethynylene) spacer + a rigid terminal donor/acceptor.
#   The alkyne keeps the spacer rigid (and is excluded from the rotatable count),
#   so coupling stays weak/controlled.
_CTNIR_FRAG_SMILES=[
    # (label, SMILES connecting at atom 0 = the terminal sp carbon, kind)
    ('Cz-yne',   'C#Cc1ccc2c(c1)[nH]c1ccccc12', 'donor'),    # rigid donor, 0 rot
    ('DMA-yne',  'C#Cc1ccc(N(C)C)cc1',          'donor'),    # dimethylamino donor
    ('CN-yne',   'C#Cc1ccc(C#N)cc1',            'acceptor'), # cyano acceptor, 0 rot
]
def _prep_ct_frag_lib(triples):
    out=[]
    for lbl,smi,kind in triples:
        fm=MolFromSmiles(smi)
        if fm is None or Chem.GetFormalCharge(fm)!=0: continue
        out.append((lbl,fm,0,kind))   # conn atom index = 0 (terminal alkyne C)
    return out
_CTNIR_FRAGS=_prep_ct_frag_lib(_CTNIR_FRAG_SMILES)

# BNB_three_center_insertion: a B–N–B (three-centre) unit fused into an existing
#   B/N MR core. Fragments are filtered to actually contain a B~N~B motif and to
#   be neutral closed-shell.
_BNB_FRAG_SMILES=[
    ('dibenzoBNB', 'B1c2ccccc2B3c4ccccc4N13'),   # N bridging two benzo-B (B-N-B)
]
_BNB_PAT=Chem.MolFromSmarts("[#5]~[#7]~[#5]")
_BNB_FRAGS=[(l,fm,e) for (l,fm,e) in _prep_frag_lib(_BNB_FRAG_SMILES)
            if fm is not None and Chem.GetFormalCharge(fm)==0
            and _BNB_PAT is not None and fm.HasSubstructMatch(_BNB_PAT)]

# clar_sextet_anthracene_core_swap: extend an eligible benzene-like segment with
#   an acene fragment. v23 rigor#3 — simple CLAR/aromaticity proxy: ANGULAR
#   acenes (naphthalene, phenanthrene) retain localized Clar sextets and are
#   preferred; the LINEAR acene (anthracene) disrupts sextets / red-shifts less
#   predictably, so it is used sparingly and its products are flagged uncertain
#   (redshift_high_risk=1). Split into angular vs linear sub-libraries.
_ACENE_ANGULAR_SMILES=[
    ('naphthalene',  'c1ccc2ccccc2c1'),     # angular fusion → sextet-preserving
    ('phenanthrene', 'c1ccc2ccc3ccccc3c2c1'),
]
_ACENE_LINEAR_SMILES=[
    ('anthracene',   'c1ccc2cc3ccccc3cc2c1'),  # linear acene → sextet-disrupting
]
_ACENE_ANGULAR_FRAGS=_prep_frag_lib(_ACENE_ANGULAR_SMILES)
_ACENE_LINEAR_FRAGS=_prep_frag_lib(_ACENE_LINEAR_SMILES)
_ACENE_FRAGS=_ACENE_ANGULAR_FRAGS+_ACENE_LINEAR_FRAGS   # back-compat alias

def _graft_ct_bridge(rw, parent_i, frag_lib, rng):
    """Graft a rigid donor-/acceptor-via-alkyne unit onto a perimeter aryl-CH at
    `parent_i` (weak CT coupling through a rigid spacer). Mirrors `_grft`'s atom
    copy. Returns (label, kind) or None. NOT sanitised here."""
    if not frag_lib: return None
    lbl, frag, conn, kind = frag_lib[rng.randint(len(frag_lib))]
    pa=rw.GetAtomWithIdx(parent_i)
    if pa.GetTotalNumHs()<=0: return None
    m2n={}
    for atom in frag.GetAtoms():
        ni=rw.AddAtom(Chem.Atom(atom.GetAtomicNum()))
        nat=rw.GetAtomWithIdx(ni)
        nat.SetIsAromatic(atom.GetIsAromatic())
        nat.SetFormalCharge(atom.GetFormalCharge())
        if atom.GetNumExplicitHs()>0:
            nat.SetNumExplicitHs(atom.GetNumExplicitHs()); nat.SetNoImplicit(True)
        m2n[atom.GetIdx()]=ni
    for b in frag.GetBonds():
        rw.AddBond(m2n[b.GetBeginAtomIdx()], m2n[b.GetEndAtomIdx()], b.GetBondType())
    nc=m2n[conn]
    rw.AddBond(parent_i, nc, Chem.BondType.SINGLE)
    if pa.GetNoImplicit(): pa.SetNumExplicitHs(max(0, pa.GetNumExplicitHs()-1))
    cn=rw.GetAtomWithIdx(nc)
    if cn.GetNumExplicitHs()>0: cn.SetNumExplicitHs(max(0, cn.GetNumExplicitHs()-1))
    cn.SetNoImplicit(False)
    return lbl, kind

def _controlled_MR_CT_NIR_bridge(parent_mol, parent_i, rng):
    """High-risk NIR: weak donor–spacer–MR / MR–spacer–acceptor CT coupling via a
    rigid alkyne spacer onto a perimeter aryl-CH. Builds its OWN RWMol. Returns
    (RWMol, label) or None."""
    rw=Chem.RWMol(Chem.Mol(parent_mol))
    rf=_graft_ct_bridge(rw, parent_i, _CTNIR_FRAGS, rng)
    if rf is None: return None
    return rw, rf[0]

def _BNB_three_center_insertion(parent_mol, i, j, rng):
    """High-risk NIR: ortho-fuse a B–N–B (three-centre) unit into a B/N MR core.

    v23 rigor#2: beyond the shared _safe (valence) + _hard_filter (neutral / MR-
    motif) tail, this explicitly re-sanitises the product and verifies it is
    (a) neutral & radical-free, and (b) still a B/N MR core — boron AND a ring
    nitrogen in the re-detected core — so the B–N–B insertion PRESERVES the MR
    classification. Returns (RWMol, label) or None."""
    rf=_fuse_fragment(parent_mol, i, j, _BNB_FRAGS, rng)
    if rf is None: return None
    rw,lbl=rf
    out=_safe(rw)
    if out is None: return None
    _smi,mol=out
    if _has_charge_or_radical(mol): return None
    core=_get_core(mol)
    if not core: return None
    has_B=any(mol.GetAtomWithIdx(k).GetAtomicNum()==5 for k in core)
    has_N=any(mol.GetAtomWithIdx(k).GetAtomicNum()==7 and mol.GetAtomWithIdx(k).IsInRing()
              for k in core)
    if not (has_B and has_N): return None
    return rw, lbl

def _clar_sextet_anthracene_core_swap(parent_mol, i, j, rng):
    """High-risk NIR: extend an eligible benzene-like segment by ortho-fusing a
    rigid acene. v23 rigor#3 Clar proxy — pick an ANGULAR acene (naphthalene /
    phenanthrene, sextet-preserving) ~80% of the time; use the LINEAR anthracene
    only ~20% and mark those products uncertain. Returns (RWMol, label,
    is_linear_acene) or None; the caller flags is_linear products high-risk."""
    ang=_ACENE_ANGULAR_FRAGS; lin=_ACENE_LINEAR_FRAGS
    use_angular = bool(ang) and (not lin or rng.random()<0.8)
    lib = ang if use_angular else lin
    rf=_fuse_fragment(parent_mol, i, j, lib, rng)
    if rf is None: return None
    rw,lbl=rf
    return rw, lbl, (lib is lin)

def _antiaromatic_four_member_ring_perturbation(rw, i, j):
    """EXPERIMENTAL high-risk NIR: fuse an antiaromatic 4-membered carbocycle
    (benzocyclobutadiene / biphenylene motif) across a perimeter aromatic CH–CH
    edge (i,j) — adds two carbons forming the shared-edge 4-ring i–c1=c2–j. Lowers
    S1 via antiaromatic character. Operates on `rw` in place; returns True/False.
    Disabled unless --experimental_nir_ops. Validity backstopped by _safe."""
    ai=rw.GetAtomWithIdx(i); aj=rw.GetAtomWithIdx(j)
    if ai.GetTotalNumHs()<=0 or aj.GetTotalNumHs()<=0: return False
    if not (ai.GetIsAromatic() and aj.GetIsAromatic()): return False
    if not (ai.GetAtomicNum()==6 and aj.GetAtomicNum()==6): return False
    b=rw.GetBondBetweenAtoms(i,j)
    if b is None or b.GetBondType()!=Chem.BondType.AROMATIC: return False
    c1=rw.AddAtom(Chem.Atom(6)); c2=rw.AddAtom(Chem.Atom(6))
    rw.GetAtomWithIdx(c1).SetIsAromatic(False); rw.GetAtomWithIdx(c2).SetIsAromatic(False)
    rw.AddBond(i,  c1, Chem.BondType.SINGLE)
    rw.AddBond(c1, c2, Chem.BondType.DOUBLE)
    rw.AddBond(c2, j,  Chem.BondType.SINGLE)
    if ai.GetNoImplicit(): ai.SetNumExplicitHs(max(0, ai.GetNumExplicitHs()-1))
    if aj.GetNoImplicit(): aj.SetNumExplicitHs(max(0, aj.GetNumExplicitHs()-1))
    return True

# ═══════════════════════════════════════════════════════════════════
#  v23 — SUPPORTING DEEP-RED / NIR OPERATORS (Phase 5)
# ═══════════════════════════════════════════════════════════════════
# phenphosphine_X_lock: a rigid P=X (X∈{O,S,Se}) dibenzophosphole-type LOCK fused
#   near the MR core. Purpose is RISC / non-radiative-loss control via rigidity,
#   NOT primarily to red-shift — so it is NOT auto-flagged high-risk. Mirrors the
#   de-novo chalcogen lock but bridges with a pentavalent P(=X)(Ph).
def _denovo_phosphine_lock(rw, a, aN, X=8):
    """De-novo dibenzophosphole-X: attach a phenyl to `a`, then bridge `aN` and
    the phenyl ortho with a pentavalent P bearing =X and an exocyclic phenyl
    (X∈{8=O,16=S,34=Se}). Rigid P=X locking motif. Returns True on success."""
    if X not in (8,16,34): return False
    aa=rw.GetAtomWithIdx(a); an=rw.GetAtomWithIdx(aN)
    if aa.GetTotalNumHs()<=0 or an.GetTotalNumHs()<=0: return False
    if not (aa.GetIsAromatic() and an.GetIsAromatic()): return False
    if not (aa.GetAtomicNum()==6 and an.GetAtomicNum()==6): return False
    if rw.GetBondBetweenAtoms(a, aN) is None: return False
    p=_add_kekule_benzene(rw)
    rw.AddBond(a, p[0], Chem.BondType.SINGLE)
    if aa.GetNoImplicit(): aa.SetNumExplicitHs(max(0, aa.GetNumExplicitHs()-1))
    pidx=rw.AddAtom(Chem.Atom(15))
    ap=rw.GetAtomWithIdx(pidx); ap.SetNoImplicit(True); ap.SetNumExplicitHs(0); ap.SetFormalCharge(0)
    rw.AddBond(pidx, aN,   Chem.BondType.SINGLE)
    rw.AddBond(pidx, p[1], Chem.BondType.SINGLE)
    if an.GetNoImplicit(): an.SetNumExplicitHs(max(0, an.GetNumExplicitHs()-1))
    x=rw.AddAtom(Chem.Atom(X))
    ax=rw.GetAtomWithIdx(x); ax.SetNoImplicit(True); ax.SetNumExplicitHs(0); ax.SetFormalCharge(0)
    rw.AddBond(pidx, x, Chem.BondType.DOUBLE)
    ph=_add_kekule_benzene(rw)          # exocyclic P-phenyl (P's 4th substituent)
    rw.AddBond(pidx, ph[0], Chem.BondType.SINGLE)
    return True

def _phenphosphine_X_lock(rw, edges, rng):
    """Apply one rigid P=X dibenzophosphole lock across a perimeter CH–CH edge
    (X picked O:S:Se ≈ 5:2:1, matching the corpus P-chalcogenide mass). Operates
    in place on `rw`. Returns (i, j, X_symbol) for the locked edge, else None."""
    if not edges: return None
    i,j=edges[rng.randint(len(edges))]
    X=int(rng.choice([8,16,34], p=[0.6,0.25,0.15]))
    if _denovo_phosphine_lock(rw, i, j, X):
        return i, j, {8:'O',16:'S',34:'Se'}[X]
    return None

# DiKTa_diarylamine_spacer_redshift: decorate a QAO/DiKTa/carbonyl-MR core with a
#   diarylamine donor through a ONE-ATOM (N) or ARYL (phenylene) spacer, so the
#   long-range CT stays moderate (avoids excessive LRCT broadening). Grafted as a
#   pendant via `_graft_ct_bridge` (same atom-copy machinery as the CT bridge).
_DKDA_FRAG_SMILES=[
    # (label, SMILES connecting at atom 0, kind) — aryl- and one-atom-spacer DPA
    ('DPA-phenylene', 'c1ccc(N(c2ccccc2)c2ccccc2)cc1', 'donor'),   # aryl spacer
    ('DPA-N',         'N(c1ccccc1)c1ccccc1',           'donor'),   # one-atom (N) spacer
    ('DPAc-phenylene','c1ccc(N(c2ccccc2)c2ccc3c(c2)[nH]c2ccccc23)cc1', 'donor'),
]
_DKDA_FRAGS=_prep_ct_frag_lib(_DKDA_FRAG_SMILES)

def _DiKTa_diarylamine_spacer_redshift(parent_mol, parent_i, rng):
    """Graft a diarylamine donor (DPA-type) via a one-atom/aryl spacer onto a
    perimeter CH of a carbonyl-MR (QAO/DiKTa) core. Builds its OWN RWMol."""
    rw=Chem.RWMol(Chem.Mol(parent_mol))
    rf=_graft_ct_bridge(rw, parent_i, _DKDA_FRAGS, rng)
    if rf is None: return None
    return rw, rf[0]

# Phase-2 family-name groupings (used for PERM grants + metadata tagging).
_BORON_TOPO_OPS={'multi_boron_fusion','direct_double_borylation'}
_SPIRO_FAMILIES={'spirofluorene_fusion','spiro_lock'}
# v23 Phase 3: double_outer_sulfur_lock IS a chalcogen-lock builder, so it counts
# as steric shielding (sets has_chalcogen_lock) for the steric-shielding gate.
_CHALC_LOCK_FAMILIES={'sulfur_lock','chalcogen_lock','double_outer_sulfur_lock'}
_CHALC_SCAN_FAMILIES={'site_specific_chalcogen_scan',
                      'O_to_S_position_scan','O_to_Se_position_scan'}
_MR_TOPO_FAMILIES2=(_BORON_TOPO_OPS|_SPIRO_FAMILIES|
                    _CHALC_LOCK_FAMILIES|_CHALC_SCAN_FAMILIES)
# v23: fused-core assembly family (bis-core oligomer builder).
_ASSEMBLY_FAMILIES={'core_assembly'}
# v23 Phase 4: high-risk NIR exploration operators (proposal-level; TD-DFT-only).
_NIR_OPS={'controlled_MR_CT_NIR_bridge','BNB_three_center_insertion',
          'clar_sextet_anthracene_core_swap'}
# Experimental NIR op (only with --experimental_nir_ops).
_NIR_EXPERIMENTAL_OPS={'antiaromatic_four_member_ring_perturbation'}
# v23 Phase 5: supporting deep-red/NIR operators (gred-gated).
_PHASE5_OPS={'phenphosphine_X_lock','Se_regiochemistry_BNSSe_scan',
             'DiKTa_diarylamine_spacer_redshift'}
# v23: non-metal red-shift-specific MR-core operator family (Phase 2 trio +
# Phase 3 dedicated deep-red builders + Phase 4 NIR exploration + Phase 5 support).
_REDSHIFT_FAMILIES=({'core_shell_boron_insertion','rigid_fused_donor_extension',
                    'N_PAH_red_core_fusion',
                    'double_outer_sulfur_lock','dibenzo_cg_carbazole_BO_extension',
                    'monoborylated_NAICZ_BN_fusion'}
                    | _NIR_OPS | _NIR_EXPERIMENTAL_OPS | _PHASE5_OPS)
# Union of all topology-operator families (v22 Phase 1 + Phase 2, v23 assembly +
# v23 red-shift). Defined here (after all subsets exist) and consumed by
# `_wgen`'s metadata tagging so these products are flagged
# mr_topology_operator=True.
_ALL_TOPO_FAMILIES=(_MR_TOPO_FAMILIES|_MR_TOPO_FAMILIES2|_ASSEMBLY_FAMILIES
                    |_REDSHIFT_FAMILIES)

# ═══════════════════════════════════════════════════════════════════
#  v23 — RED / DEEP-RED / NIR RED-SHIFT AWARENESS (non-destructive)
# ═══════════════════════════════════════════════════════════════════
# Opt-in via --redshift_mode {off,red,deep_red,nir}. mode='off' is a strict
# no-op: existing operators keep their names, weights, and behaviour, and the
# redshift_* provenance fields are emitted as ("", "off", 0, ""). When a mode
# is active the SAME operators additionally (a) get a red-shift SUBTYPE tag on
# their product (pure annotation — never renames the operator), (b) for
# core_assembly, are capped to a mode-specific max number of fused MR cores and
# biased toward twisted/non-planar joins, and (c) the steric-shielding operators
# (spiro / spirofluorene / sulfur-lock / chalcogen-lock / tBu) get a weight
# boost so red-shifted cores acquire steric protection.
_REDSHIFT_MODES=('off','red','deep_red','nir')
_REDSHIFT_MAX_CORES={'red':2,'deep_red':3,'nir':3}      # max fused MR cores
_REDSHIFT_SHIELD_BOOST={'red':1.5,'deep_red':2.0,'nir':2.5}
# v23 fix#3: core-size (atoms) at/above which an UNSHIELDED red-shifted product
# is flagged high-risk for planar aggregation (ACQ / excimer). Single MR cores
# are ~20-26 atoms; a fused/extended red core ≥30 without spiro/lock/bulky
# shielding is the risky regime the steric-shielding gate targets.
_REDSHIFT_LARGE_CORE_ATOMS=30
_REDSHIFT_DIBORON={'multi_boron_fusion','direct_double_borylation'}
_REDSHIFT_CARBONYL={'carbonyl_MR_annulation','QAO_DiKTa_extension'}
_REDSHIFT_BON={'BON_fused_extension','rim_BON'}
_REDSHIFT_SHIELD_OPS={'spiro_lock','spirofluorene_fusion','sulfur_lock',
                      'chalcogen_lock'}

def _ring_sep(ri, a, b):
    """Minimum within-ring index separation of atoms a,b across any shared ring
    (1=ortho/adjacent, 2=meta, 3=para on a 6-ring). None if they share no ring."""
    best=None
    for r in ri.AtomRings():
        if a in r and b in r:
            ia=r.index(a); ib=r.index(b)
            d=min(abs(ia-ib), len(r)-abs(ia-ib))
            best=d if best is None else min(best,d)
    return best

def _bond_dist(mol, a, b):
    """Shortest through-bond (graph) distance between atoms a and b, or None."""
    from collections import deque
    seen={a}; q=deque([(a,0)])
    while q:
        u,d=q.popleft()
        if u==b: return d
        for nb in mol.GetAtomWithIdx(u).GetNeighbors():
            ni=nb.GetIdx()
            if ni not in seen: seen.add(ni); q.append((ni,d+1))
    return None

def _diboron_subtype(mol):
    """Classify a multi-boron / double-borylation product's acceptor topology:
      'para_BpiB_NpiN_fusion' : two B at para (1,4) on a ring OR a longer B-pi-B
                                conjugated bridge across fused rings (also two N
                                at para -> N-pi-N alternation-preserving acceptor
                                reinforcement);
      'ortho_diboron_fusion'  : two B ortho / within a couple of bonds;
      '' otherwise. Pure annotation, never mutates."""
    if mol is None: return ''
    ri=mol.GetRingInfo()
    bz=[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()==5]
    nz=[a.GetIdx() for a in mol.GetAtoms()
        if a.GetAtomicNum()==7 and a.GetIsAromatic()]
    def _has_ring_sep(idxs, want):
        for i in range(len(idxs)):
            for j in range(i+1, len(idxs)):
                s=_ring_sep(ri, idxs[i], idxs[j])
                if s is not None and s in want: return True
        return False
    def _min_dist(idxs):
        best=None
        for i in range(len(idxs)):
            for j in range(i+1, len(idxs)):
                d=_bond_dist(mol, idxs[i], idxs[j])
                if d is not None: best=d if best is None else min(best,d)
        return best
    # 1) same-ring para (1,4) for B or N -> para B-pi-B / N-pi-N.
    if (len(bz)>=2 and _has_ring_sep(bz,(3,))) or (len(nz)>=2 and _has_ring_sep(nz,(3,))):
        return 'para_BpiB_NpiN_fusion'
    # 2) same-ring ortho for B -> ortho diboron.
    if len(bz)>=2 and _has_ring_sep(bz,(1,2)):
        return 'ortho_diboron_fusion'
    # 3) cross-fused-ring through-bond classification (the common multi-boron-
    #    fusion case: the two B sit in adjacent fused rings, not one ring).
    if len(bz)>=2:
        d=_min_dist(bz)
        if d is not None:
            if d<=3: return 'ortho_diboron_fusion'
            if d<=8: return 'para_BpiB_NpiN_fusion'   # B-pi-B conjugated bridge
    if len(nz)>=2:
        d=_min_dist(nz)
        if d is not None and 3<=d<=8: return 'para_BpiB_NpiN_fusion'  # N-pi-N
    return ''

def _redshift_subtype(mf, mol):
    """(subtype, notes) for a DETECTION-based red-shift edit (diboron / carbonyl
    / B-O-N families). core_assembly is handled in the dispatcher because the
    subtype depends on the chosen unit count. Pure annotation — never mutates."""
    if mol is None: return '', ''
    if mf in _REDSHIFT_DIBORON:
        return _diboron_subtype(mol), ''
    if mf in _REDSHIFT_CARBONYL:
        ncarb=len(mol.GetSubstructMatches(_CP)) if _CP is not None else 0
        if ncarb>=2:
            return 'DiKTa_QAO_dimer_fusion', 'rigid carbonyl-MR dimer/fused extension'
        return '', ''
    if mf in _REDSHIFT_BON:
        zs={a.GetAtomicNum() for a in mol.GetAtoms()}
        if 5 in zs and 8 in zs and 7 in zs:
            return 'OBOICz_helical_fusion', 'B/O/N fused helical / indolocarbazole-hybrid'
        return '', ''
    return '', ''

# ── Name-based operator-weight construction (replaces fragile raw indices) ──
# The _wgen dispatcher selects an operator by comparing rng.random() to the
# cumulative-weight array CW; the elif branches address CW by POSITION, so the
# weight vector must be produced in EXACTLY this slot order. We encode that order
# ONCE as (operator_name, base_weight) lists — one per --enable_annulation state,
# since the historical arrays differ in more than just the 'annul' slot — then
# apply red-shift boosts/down-weights BY NAME and convert back to a NumPy array.
# These two lists reproduce the historical W arrays byte-for-byte, so
# redshift_mode='off' is exactly the legacy behaviour.
_WGEN_SLOTS_NOANN=[
    ('F',0.17),('paired_F',0.06),('CH3',0.08),('aza',0.11),('F+aza',0.11),
    ('paired_CH3',0.06),('diaza',0.06),('tBu',0.04),
    ('graft_D',0.17),('CN',0.05),('SO2',0.02),('q4',0.02),('rim_BN',0.03),
    ('P_insert',0.02),
    ('carbonyl_MR_annulation',0.04),('QAO_DiKTa_extension',0.04),
    ('BON_fused_extension',0.04),('rim_BON',0.04),
    ('multi_boron_fusion',0.03),('direct_double_borylation',0.03),
    ('spirofluorene_fusion',0.03),('spiro_lock',0.03),('sulfur_lock',0.03),
    ('chalcogen_lock',0.03),('site_specific_chalcogen_scan',0.03),
    ('O_to_S_position_scan',0.03),('O_to_Se_position_scan',0.03),
]
_WGEN_SLOTS_ANN=[
    ('F',0.15),('paired_F',0.06),('CH3',0.08),('aza',0.10),('F+aza',0.10),
    ('paired_CH3',0.05),('diaza',0.05),('tBu',0.04),
    ('annul',0.06),
    ('graft_D',0.15),('CN',0.05),('SO2',0.04),('q4',0.03),('rim_BN',0.02),
    ('P_insert',0.02),
    ('carbonyl_MR_annulation',0.04),('QAO_DiKTa_extension',0.04),
    ('BON_fused_extension',0.04),('rim_BON',0.04),
    ('multi_boron_fusion',0.03),('direct_double_borylation',0.03),
    ('spirofluorene_fusion',0.03),('spiro_lock',0.03),('sulfur_lock',0.03),
    ('chalcogen_lock',0.03),('site_specific_chalcogen_scan',0.03),
    ('O_to_S_position_scan',0.03),('O_to_Se_position_scan',0.03),
]
# The 7 END-of-order extra slots, ALWAYS appended (zero mass when their flag is
# off) so the dispatcher's CW[-7..-1] indices stay valid regardless of flags.
# Order (tail): core_assembly[-7], core_shell_boron_insertion[-6],
# rigid_fused_donor_extension[-5], N_PAH_red_core_fusion[-4],
# double_outer_sulfur_lock[-3], dibenzo_cg_carbazole_BO_extension[-2],
# monoborylated_NAICZ_BN_fusion[-1].
_WGEN_EXTRA_NAMES=['core_assembly','core_shell_boron_insertion',
                   'rigid_fused_donor_extension','N_PAH_red_core_fusion',
                   # v23 Phase 3 dedicated deep-red builders (gred-gated)
                   'double_outer_sulfur_lock','dibenzo_cg_carbazole_BO_extension',
                   'monoborylated_NAICZ_BN_fusion',
                   # v23 Phase 4 high-risk NIR exploration ops (gnir-gated; the
                   # antiaromatic one additionally needs gnirx) — appended LAST so
                   # the dispatcher addresses extras by NAME via `_ci` (below).
                   'controlled_MR_CT_NIR_bridge','BNB_three_center_insertion',
                   'clar_sextet_anthracene_core_swap',
                   'antiaromatic_four_member_ring_perturbation',
                   # v23 Phase 5 supporting deep-red/NIR ops (gred-gated)
                   'phenphosphine_X_lock','Se_regiochemistry_BNSSe_scan',
                   'DiKTa_diarylamine_spacer_redshift']

# Red-shift weight multipliers keyed by OPERATOR name. The spec lists some items
# by SUBTYPE/concept; the mapping to operator names is:
#   controlled_core_assembly / large fused-core assembly -> core_assembly
#   DiKTa_QAO_dimer_fusion -> carbonyl_MR_annulation + QAO_DiKTa_extension
#   steric shielding -> spiro_lock + spirofluorene_fusion + sulfur_lock
#                       + chalcogen_lock + tBu
#   spiro locking -> spiro_lock + spirofluorene_fusion
#   simple aza -> aza ; F+aza -> F+aza ; simple benzannulation -> annul
# Operators not listed keep multiplier 1.0. Down-weights (<1) target the
# blue/green fine-tuning / small peripheral edits.
_REDSHIFT_WEIGHT_RULES={
    'red':{
        'core_shell_boron_insertion':2.0,'multi_boron_fusion':2.0,
        'direct_double_borylation':2.0,'rigid_fused_donor_extension':2.0,
        'QAO_DiKTa_extension':2.0,'carbonyl_MR_annulation':2.0,
        'BON_fused_extension':2.0,'rim_BON':2.0,'graft_D':1.5,'CN':1.5,
        'spiro_lock':1.5,'spirofluorene_fusion':1.5,
        # v23 Phase 5: strongly boost the dedicated deep-red builders.
        'double_outer_sulfur_lock':2.5,'dibenzo_cg_carbazole_BO_extension':2.5,
        'monoborylated_NAICZ_BN_fusion':2.5,
        'DiKTa_diarylamine_spacer_redshift':1.8,
        'F':0.5,'paired_F':0.5,'CH3':0.5,'paired_CH3':0.5,'SO2':0.5,
        'aza':0.6,'F+aza':0.5,'annul':0.6,'diaza':0.6,
    },
    'deep_red':{
        'core_shell_boron_insertion':3.0,'core_assembly':2.5,
        'multi_boron_fusion':2.5,'direct_double_borylation':2.5,
        'rigid_fused_donor_extension':2.5,'N_PAH_red_core_fusion':2.5,
        'carbonyl_MR_annulation':2.0,'QAO_DiKTa_extension':2.5,
        'BON_fused_extension':2.0,'rim_BON':2.0,'graft_D':1.5,'CN':1.3,
        'spiro_lock':2.0,'spirofluorene_fusion':2.0,'sulfur_lock':2.0,
        'chalcogen_lock':2.0,'tBu':2.0,
        # v23 Phase 5: strongly boost the dedicated deep-red builders.
        'double_outer_sulfur_lock':3.0,'dibenzo_cg_carbazole_BO_extension':3.0,
        'monoborylated_NAICZ_BN_fusion':3.0,
        'DiKTa_diarylamine_spacer_redshift':2.0,'phenphosphine_X_lock':1.8,
        'F':0.4,'paired_F':0.4,'CH3':0.4,'paired_CH3':0.4,'SO2':0.4,
        'aza':0.5,'F+aza':0.4,'annul':0.4,'diaza':0.5,'q4':0.6,
    },
    'nir':{
        'core_assembly':3.5,'core_shell_boron_insertion':3.5,
        'N_PAH_red_core_fusion':3.5,'rigid_fused_donor_extension':3.0,
        'carbonyl_MR_annulation':2.0,'QAO_DiKTa_extension':3.0,
        'multi_boron_fusion':2.5,'direct_double_borylation':2.5,
        'BON_fused_extension':2.0,'rim_BON':2.0,'graft_D':1.3,'CN':1.3,
        'spiro_lock':2.5,'spirofluorene_fusion':2.5,'sulfur_lock':2.5,
        'chalcogen_lock':2.5,'tBu':2.5,
        # v23 Phase 5: strongly boost the NIR-defining ops + Se-regio + P-lock.
        'controlled_MR_CT_NIR_bridge':3.5,'BNB_three_center_insertion':3.0,
        'Se_regiochemistry_BNSSe_scan':3.0,'phenphosphine_X_lock':3.0,
        'double_outer_sulfur_lock':2.5,'dibenzo_cg_carbazole_BO_extension':2.5,
        'monoborylated_NAICZ_BN_fusion':2.5,
        'F':0.3,'paired_F':0.3,'CH3':0.3,'paired_CH3':0.3,'SO2':0.3,
        'aza':0.4,'F+aza':0.3,'annul':0.3,'diaza':0.4,'q4':0.5,
    },
}

def _redshift_weight_vector(gann, gasm, gred, mode, gnir=False, gnirx=False):
    """Build (names, W) for `_wgen` in EXACT slot order via a name->weight dict,
    applying red-shift multipliers BY NAME (no raw indices). Always appends the 14
    trailing extra slots (zero mass when their flag is off). mode='off' + gred/
    gnir/gnirx off returns the historical weights unchanged. The caller
    normalises and clamps CW[-1]."""
    slots=list(_WGEN_SLOTS_ANN if gann else _WGEN_SLOTS_NOANN)
    extra_w={'core_assembly':(0.06 if gasm else 0.0),
             'core_shell_boron_insertion':(0.05 if gred else 0.0),
             'rigid_fused_donor_extension':(0.05 if gred else 0.0),
             'N_PAH_red_core_fusion':(0.05 if gred else 0.0),
             'double_outer_sulfur_lock':(0.05 if gred else 0.0),
             'dibenzo_cg_carbazole_BO_extension':(0.05 if gred else 0.0),
             'monoborylated_NAICZ_BN_fusion':(0.05 if gred else 0.0),
             # v23 Phase 4 NIR ops: gnir-gated; the antiaromatic one ALSO gnirx.
             'controlled_MR_CT_NIR_bridge':(0.04 if gnir else 0.0),
             'BNB_three_center_insertion':(0.04 if gnir else 0.0),
             'clar_sextet_anthracene_core_swap':(0.04 if gnir else 0.0),
             'antiaromatic_four_member_ring_perturbation':(0.03 if (gnir and gnirx) else 0.0),
             # v23 Phase 5 supporting ops (gred-gated)
             'phenphosphine_X_lock':(0.05 if gred else 0.0),
             'Se_regiochemistry_BNSSe_scan':(0.05 if gred else 0.0),
             'DiKTa_diarylamine_spacer_redshift':(0.05 if gred else 0.0)}
    names=[n for n,_ in slots]+list(_WGEN_EXTRA_NAMES)
    weights={n:w for n,w in slots}
    for n in _WGEN_EXTRA_NAMES: weights[n]=extra_w[n]
    if mode in _REDSHIFT_WEIGHT_RULES:
        for nm,mult in _REDSHIFT_WEIGHT_RULES[mode].items():
            if nm in weights: weights[nm]*=mult
    W=np.array([weights[n] for n in names],dtype=float)
    return names, W

def _redshift_weight_report(gann, gasm, gred, mode, gnir=False, gnirx=False):
    """name -> NORMALISED final weight, for run metadata (matches what `_wgen`
    actually uses after renormalisation)."""
    names,W=_redshift_weight_vector(gann,gasm,gred,mode,gnir,gnirx)
    s=float(W.sum()) or 1.0
    return {n:round(float(w)/s,5) for n,w in zip(names,W)}

_gc=_gl=_gca=_gn=_ga=_gaa=_gti=_gann=_gexp=_gasm=None
_gasm_units=3
_gred=None
_gredshift='off'
_geb=False
_gnir=False; _gnirx=False     # v23 Phase 4: --enable_nir_ops / --experimental_nir_ops
def _pinit(co,lo,ss,nt,att,exp,ti,eb,ed,ena=False,sa_ref=None,har=None,asm=False,
           asm_units=3,red=False,redmode='off',nir=False,nirx=False):
    global _gc,_gl,_gca,_gn,_ga,_gaa,_gti,_gann,_gexp,_gasm,_gasm_units,_gred,_gredshift,_geb,_gnir,_gnirx,HEAVY_ATOM_RANGE
    _gc=co;_gl=lo;_gn=nt;_ga=att;_gaa=ALLOWED_ATOMS_EXPLR if exp else ALLOWED_ATOMS;_gti=ti
    _gann=bool(ena); _gexp=bool(exp); _gasm=bool(asm); _gred=bool(red); _geb=bool(eb)
    _gnir=bool(nir); _gnirx=bool(nirx)
    _gredshift=redmode if redmode in _REDSHIFT_MODES else 'off'
    _gasm_units=max(2,int(asm_units))
    # Heavy-atom bounds honoured by `_hard_filter` inside this worker. On fork
    # the parent's value is already inherited; on spawn the re-imported module
    # would otherwise revert to the default, so set it explicitly when provided.
    if har is not None: HEAVY_ATOM_RANGE=tuple(har)
    # On macOS (default 'spawn' since Py3.8) and Windows, worker processes
    # re-import the module fresh and see _GLOBAL_SASCORER._fitted == False,
    # silently skipping the SA gate. Re-fit it here from the reference
    # corpus the parent passes in when supplied. On Linux fork, this is a
    # no-op (state is already inherited).
    if sa_ref and not _GLOBAL_SASCORER._fitted:
        try:
            _GLOBAL_SASCORER.fit(list(sa_ref))
        except Exception:
            pass
    _gca=[]
    for s in ss:
        m=MolFromSmiles(s)
        if m:
            try:
                c=_SC(s,m,exp,eb,ed)
                if c.ne>0 or (ena and len(c.ann_e)>0): _gca.append(c)
            except Exception: pass
def _wgen(wid):
    if not _gca: return []
    rng=np.random.RandomState(SEED+wid*1000); found=[]; seen=set(); ns=len(_gca)
    # Operator weights are now built by NAME (not raw array literals/indices) via
    # `_redshift_weight_vector`, which encodes the historical slot order, applies
    # the --redshift_mode boosts/down-weights by operator name, and ALWAYS
    # appends the 4 trailing extra slots so the dispatcher's CW[-4..-1] indices
    # stay valid. The returned `_op_names` is the slot->name map (used for run
    # metadata). mode='off' reproduces the legacy weights exactly. The slot order
    # encoded there is the contract the elif chain's CW[k] indices depend on:
    #   F, paired_F, CH3, aza, F+aza, paired_CH3, diaza, tBu, [annul], graft_D,
    #   CN, SO2, q4, rim_BN, P_insert, carbonyl_MR_annulation, QAO_DiKTa_extension,
    #   BON_fused_extension, rim_BON, multi_boron_fusion, direct_double_borylation,
    #   spirofluorene_fusion, spiro_lock, sulfur_lock, chalcogen_lock,
    #   site_specific_chalcogen_scan, O_to_S_position_scan, O_to_Se_position_scan,
    #   [core_assembly, core_shell_boron_insertion, rigid_fused_donor_extension,
    #    N_PAH_red_core_fusion]  (the last 4 = CW[-4..-1]).
    _op_names, W = _redshift_weight_vector(_gann, _gasm, _gred, _gredshift,
                                           _gnir, _gnirx)
    W=W/W.sum(); CW=np.cumsum(W)
    # v17 (#47): np.cumsum on a renormalised W may leave CW[-1] just below
    # 1.0 due to float drift; if r=rng.random() ∈ [0,1) lands in that gap
    # the elif chain bottoms out with no operator firing (wasted attempt
    # via `else: continue`). Clamp the final cumulative weight to exactly
    # 1.0 so every r ∈ [0,1) maps to some operator branch.
    CW[-1]=1.0
    # v23: name→cumulative-threshold map for the END-of-order extra operators, so
    # their dispatcher branches address CW BY NAME (`_ci['op']`) instead of by
    # fragile negative indices. Adding a new extra operator no longer requires
    # re-indexing every existing extra branch.
    _ci={nm:float(CW[k]) for k,nm in enumerate(_op_names)}
    for att in range(_ga):
        # Lockless read of the shared counter every 2000 attempts: this is
        # safe on POSIX because Python's c_int reads are atomic on word-
        # aligned platforms (x86-64, ARM64). The worst case is a stale read
        # that delays the break by one polling cycle, never an over-shoot
        # of the candidate target — increments still go through `_gc.get_lock`
        # below. This pattern was stress-tested at nw∈{16,24,32}: 19/19
        # repeats produced identical candidate counts (G-31 in v17 review).
        if att%2000==0 and _gc.value>=_gn: break
        c=_gca[rng.randint(ns)]; rw=Chem.RWMol(Chem.Mol(c.mol)); ea=[]; mf=""
        rs_sub=""; rs_hr=0; rs_notes=""   # v23 red-shift provenance (per attempt)
        try:
            r=rng.random()
            if r<CW[0] and c.f_s:
                si=c.f_s[rng.randint(len(c.f_s))]
                if _af(rw,si): ea.append((si,'F')); mf='F'
                else: continue
            elif r<CW[1] and c.pf_g:
                g=c.pf_g[rng.randint(len(c.pf_g))]; fs=set(c.f_s)
                for gi in g:
                    if gi in fs:
                        a=rw.GetAtomWithIdx(gi)
                        if a.GetTotalNumHs()>0:
                            fi=rw.AddAtom(Chem.Atom(9)); rw.AddBond(gi,fi,Chem.BondType.SINGLE)
                            if a.GetNoImplicit(): a.SetNumExplicitHs(max(0,a.GetNumExplicitHs()-1))
                            ea.append((gi,'F'))
                if not ea: continue
                mf='paired_F'
            elif r<CW[2] and c.ch3_s:
                si=c.ch3_s[rng.randint(len(c.ch3_s))]
                if _am(rw,si): ea.append((si,'CH3')); mf='CH3'
                else: continue
            elif r<CW[3] and c.aza_s:
                ai,nz=c.aza_s[rng.randint(len(c.aza_s))]
                a=rw.GetAtomWithIdx(ai); src_z=a.GetAtomicNum()
                a.SetAtomicNum(nz); a.SetFormalCharge(0)
                a.SetNumExplicitHs(0); a.SetNoImplicit(False)
                ea.append((ai,_aza_tag('aza',src_z,nz))); mf='aza'
            elif r<CW[4] and c.f_s and c.aza_s:
                si=c.f_s[rng.randint(len(c.f_s))]
                # v20.1: verify the F edit applied (matches the standalone F
                # branch) instead of appending 'F' unconditionally.
                if not _af(rw,si): continue
                ea.append((si,'F'))
                ai,nz=c.aza_s[rng.randint(len(c.aza_s))]
                a=rw.GetAtomWithIdx(ai); src_z=a.GetAtomicNum()
                a.SetAtomicNum(nz); a.SetFormalCharge(0)
                a.SetNumExplicitHs(0); a.SetNoImplicit(False)
                ea.append((ai,_aza_tag('aza',src_z,nz))); mf='F+aza'
            elif r<CW[5] and c.pc_g:
                g=c.pc_g[rng.randint(len(c.pc_g))]; cs=set(c.ch3_s)
                for gi in g:
                    if gi in cs: _am(rw,gi); ea.append((gi,'CH3'))
                if not ea: continue
                mf='paired_CH3'
            elif r<CW[6] and c.dz_p:
                pair=c.dz_p[rng.randint(len(c.dz_p))]
                for pi in pair:
                    a=rw.GetAtomWithIdx(pi); src_z=a.GetAtomicNum()
                    a.SetAtomicNum(7); a.SetFormalCharge(0)
                    a.SetNumExplicitHs(0); a.SetNoImplicit(False)
                    # tag as 'diaza' (not 'aza') so edits_ok recognises the
                    # symmetry-paired case and skips the path-through-frontier
                    # check (paired aza substitutions cancel by construction).
                    # v17 (#48): tag includes source>target so the novelty
                    # signature distinguishes paired-C>N from paired-S>N etc.
                    ea.append((pi,_aza_tag('diaza',src_z,7)))
                mf='diaza'
            elif r<CW[7] and c.tbu_s:
                si=c.tbu_s[rng.randint(len(c.tbu_s))]
                if _at(rw,si): ea.append((si,'tBu')); mf='tBu'
                else: continue
            elif _gann and len(CW)>=13 and r<CW[8] and c.ann_e:
                # Benzannulation operator (only when --enable_annulation).
                edge=c.ann_e[rng.randint(len(c.ann_e))]
                ai,aj=edge
                if not (_allowed(c.scaff,c.roles.get(ai,SR.FORBIDDEN),'annul')
                        and _allowed(c.scaff,c.roles.get(aj,SR.FORBIDDEN),'annul')):
                    continue
                if _ann(rw,ai,aj):
                    ea.append((ai,'annul')); ea.append((aj,'annul'))
                    mf='annul'
                else: continue
            elif r<CW[8 if not _gann else 9] and c.graft_s and _DONOR_CACHE:
                # Donor-graft operator (v14): aryl-CH → aryl-N(donor) bond.
                si=c.graft_s[rng.randint(len(c.graft_s))]
                # Weighted donor pick.
                d_choice=rng.choice(len(_DONOR_CACHE), p=_DONOR_WEIGHTS)
                lbl=_grft(rw, si, int(d_choice), rng)
                if lbl is None: continue
                ea.append((si,'graft_D'))
                mf=f'graft_D[{lbl}]'
            elif r<CW[9 if not _gann else 10] and c.cn_s:
                # Cyano substitution: aryl-CH → aryl-C#N.
                si=c.cn_s[rng.randint(len(c.cn_s))]
                if _cn(rw, si): ea.append((si,'CN')); mf='CN'
                else: continue
            elif r<CW[10 if not _gann else 11] and c.so2_s:
                # Sulfone oxidation: ring S → S(=O)2.
                si=c.so2_s[rng.randint(len(c.so2_s))]
                if _so2_oxidize(rw, si): ea.append((si,'SO2')); mf='SO2'
                else: continue
            elif r<CW[11 if not _gann else 12] and c.q4_e:
                # sp3 quaternary bridge insertion.
                ai,aj=c.q4_e[rng.randint(len(c.q4_e))]
                if _q4(rw, ai, aj):
                    ea.append((ai,'q4')); ea.append((aj,'q4'))
                    mf='q4_bridge'
                else: continue
            elif r<CW[12 if not _gann else 13] and c.rim_e:
                # v16: ν-DABNA-style rim B/N extension. Fuses a new
                # 1,2-azaborine 6-ring across a perimeter aryl edge
                # (i, j) of the parent BN-MR core. Increases n_B and n_N
                # in the extended core simultaneously, mimicking the real
                # ν-DABNA / DABNA-extension topology.
                ai, aj = c.rim_e[rng.randint(len(c.rim_e))]
                if _ann_BN(rw, ai, aj):
                    ea.append((ai, 'rim_BN'))
                    ea.append((aj, 'rim_BN'))
                    mf = 'rim_BN'
                else: continue
            elif r<CW[13 if not _gann else 14] and c.p_e:
                # v15: P-chalcogenide insertion at biaryl single bond.
                # Pick chalcogen at random with PO:PS:PSe ≈ 5:2:1 (corpus mass).
                chalc = int(rng.choice([8, 16, 34], p=[0.62, 0.25, 0.13]))
                ai, aj = c.p_e[rng.randint(len(c.p_e))]
                if _pinsert(rw, ai, aj, chalcogen=chalc):
                    chalc_sym = {8:'O', 16:'S', 34:'Se'}[chalc]
                    ea.append((ai, f'P={chalc_sym}'))
                    ea.append((aj, f'P={chalc_sym}'))
                    mf = f'P_insert[P={chalc_sym}]'
                else: continue
            elif r<CW[14 if not _gann else 15] and c.carb_e:
                # v22: carbonyl-MR annulation — fuse a 2-quinolinone lactam
                # ring (i-C(=O)-N(H)-C=C-j) onto a perimeter aryl edge.
                ai, aj = c.carb_e[rng.randint(len(c.carb_e))]
                if _ann_carbonyl_mr(rw, ai, aj):
                    ea.append((ai, 'carbonyl_MR_annulation'))
                    ea.append((aj, 'carbonyl_MR_annulation'))
                    mf = 'carbonyl_MR_annulation'
                else: continue
            elif r<CW[15 if not _gann else 16] and c.qao_e:
                # v22: QAO/DiKTa extension — N-aryl lactam fusion (tertiary N).
                ai, aj = c.qao_e[rng.randint(len(c.qao_e))]
                if _ann_QAO_DiKTa(rw, ai, aj):
                    ea.append((ai, 'QAO_DiKTa_extension'))
                    ea.append((aj, 'QAO_DiKTa_extension'))
                    mf = 'QAO_DiKTa_extension'
                else: continue
            elif r<CW[16 if not _gann else 17] and c.bon_e:
                # v22: B/O/N fused extension — fuse a 1,2-oxaborine ring with a
                # MESITYL boron (DOBNA/BOBO-style bulky protected B) onto a
                # perimeter edge of a boron core.
                ai, aj = c.bon_e[rng.randint(len(c.bon_e))]
                if _ann_BON(rw, ai, aj, b_sub='Mes'):
                    ea.append((ai, 'BON_fused_extension'))
                    ea.append((aj, 'BON_fused_extension'))
                    mf = 'BON_fused_extension'
                else: continue
            elif r<CW[17 if not _gann else 18] and c.rbon_e:
                # v22: rim-BON — the direct B/O analogue of rim_BN; oxaborine
                # fusion (B-phenyl, matching rim_BN's B-aryl) restricted to the
                # strict rim edges of a boron core.
                ai, aj = c.rbon_e[rng.randint(len(c.rbon_e))]
                if _ann_BON(rw, ai, aj, b_sub='Ph'):
                    ea.append((ai, 'rim_BON'))
                    ea.append((aj, 'rim_BON'))
                    mf = 'rim_BON'
                else: continue
            elif r<CW[18 if not _gann else 19] and c.mboron_e:
                # v22 P2: multi-boron fusion (azaborine on a parent B-core).
                ai, aj = c.mboron_e[rng.randint(len(c.mboron_e))]
                if _multi_boron_fusion(rw, ai, aj):
                    ea.append((ai,'multi_boron_fusion')); ea.append((aj,'multi_boron_fusion'))
                    mf='multi_boron_fusion'
                else: continue
            elif r<CW[19 if not _gann else 20] and c.dboryl_p:
                # v22 P2: direct double borylation (two disjoint azaborine fusions).
                (i1,j1),(i2,j2)=c.dboryl_p[rng.randint(len(c.dboryl_p))]
                if _direct_double_borylation(rw, i1,j1,i2,j2):
                    for a_ in (i1,j1,i2,j2): ea.append((a_,'direct_double_borylation'))
                    mf='direct_double_borylation'
                else: continue
            elif r<CW[20 if not _gann else 21] and (c.spiro_e or c.lock_dn_e):
                # v22 P2: spirobifluorene fusion. Lock an existing biaryl when
                # present, else build the biaryl precursor DE-NOVO on a core CH
                # edge (Phase 2b) so this family fires on fully-fused seeds too.
                if c.spiro_e and (not c.lock_dn_e or rng.random()<0.5):
                    ai, aj = c.spiro_e[rng.randint(len(c.spiro_e))]
                    ok=_spirofluorene_fusion(rw, ai, aj)
                else:
                    ai, aj = c.lock_dn_e[rng.randint(len(c.lock_dn_e))]
                    ok=_spirofluorene_fusion_dn(rw, ai, aj)
                if ok:
                    ea.append((ai,'spirofluorene_fusion')); ea.append((aj,'spirofluorene_fusion'))
                    mf='spirofluorene_fusion'
                else: continue
            elif r<CW[21 if not _gann else 22] and (c.spiro_e or c.lock_dn_e):
                # v22 P2: spiro lock (spiro[fluorene-cyclopentane]); biaryl or de-novo.
                if c.spiro_e and (not c.lock_dn_e or rng.random()<0.5):
                    ai, aj = c.spiro_e[rng.randint(len(c.spiro_e))]
                    ok=_spiro_lock(rw, ai, aj)
                else:
                    ai, aj = c.lock_dn_e[rng.randint(len(c.lock_dn_e))]
                    ok=_spiro_lock_dn(rw, ai, aj)
                if ok:
                    ea.append((ai,'spiro_lock')); ea.append((aj,'spiro_lock'))
                    mf='spiro_lock'
                else: continue
            elif r<CW[22 if not _gann else 23] and (c.clock_e or c.lock_dn_e):
                # v22 P2: sulfur lock (dibenzothiophene); biaryl or de-novo.
                if c.clock_e and (not c.lock_dn_e or rng.random()<0.5):
                    ai, aj = c.clock_e[rng.randint(len(c.clock_e))]
                    ok=_sulfur_lock(rw, ai, aj)
                else:
                    ai, aj = c.lock_dn_e[rng.randint(len(c.lock_dn_e))]
                    ok=_denovo_chalcogen_lock(rw, ai, aj, Z=16)
                if ok:
                    ea.append((ai,'sulfur_lock')); ea.append((aj,'sulfur_lock'))
                    mf='sulfur_lock'
                else: continue
            elif r<CW[23 if not _gann else 24] and (c.clock_e or c.lock_dn_e):
                # v22 P2: chalcogen lock (dibenzo-chalcogenophene); biaryl or
                # de-novo. Te only under --exploratory; never an X–X bond.
                if _gexp: clz=int(rng.choice([16,34,52],p=[0.5,0.35,0.15]))
                else:     clz=int(rng.choice([16,34],p=[0.6,0.4]))
                if c.clock_e and (not c.lock_dn_e or rng.random()<0.5):
                    ai, aj = c.clock_e[rng.randint(len(c.clock_e))]
                    ok=_chalcogen_lock(rw, ai, aj, Z=clz)
                else:
                    ai, aj = c.lock_dn_e[rng.randint(len(c.lock_dn_e))]
                    ok=_denovo_chalcogen_lock(rw, ai, aj, Z=clz)
                if ok:
                    sym={16:'S',34:'Se',52:'Te'}[clz]
                    ea.append((ai,f'chalcogen_lock:{sym}')); ea.append((aj,f'chalcogen_lock:{sym}'))
                    mf='chalcogen_lock'
                else: continue
            elif r<CW[24 if not _gann else 25] and c.chalcscan_s:
                # v22 P2: site-specific chalcogen scan (symmetry-distinct swap).
                si,tz=c.chalcscan_s[rng.randint(len(c.chalcscan_s))]
                if _site_specific_chalcogen_scan(rw, si, tz):
                    sym={16:'S',34:'Se',52:'Te'}[tz]
                    ea.append((si,f'site_specific_chalcogen_scan:{sym}'))
                    mf='site_specific_chalcogen_scan'
                else: continue
            elif r<CW[25 if not _gann else 26] and c.o2s_s:
                # v22 P2: O→S position scan.
                si=c.o2s_s[rng.randint(len(c.o2s_s))]
                if _site_specific_chalcogen_scan(rw, si, 16):
                    ea.append((si,'O_to_S_position_scan')); mf='O_to_S_position_scan'
                else: continue
            elif r<CW[26 if not _gann else 27] and c.o2se_s:
                # v22 P2: O→Se position scan.
                si=c.o2se_s[rng.randint(len(c.o2se_s))]
                if _site_specific_chalcogen_scan(rw, si, 34):
                    ea.append((si,'O_to_Se_position_scan')); mf='O_to_Se_position_scan'
                else: continue
            elif _gasm and r<_ci['core_assembly'] and (c.asm_e or c.asm_ch):
                # v23: fused-core assembly. Builds its OWN combined RWMol
                # (replaces the per-candidate `rw`); validated by _safe +
                # _hard_filter. Mode preference when perimeter edges exist:
                # 'fused_direct' (true multi-unit ortho-fused LADDER) dominant,
                # 'fused' (added-bridge dimer) and 'biaryl' (linked dimer) kept
                # for diversity. Edge-less cores fall back to biaryl.
                # v23: red-shift mode upgrades core_assembly to a CONTROLLED
                # assembly — cap the number of fused MR cores per mode and bias
                # toward twisted/non-planar joins so we avoid uncontrolled fully
                # planar oligomerization (the steric-shielding weight boost adds
                # spiro/lock protection at the population level). mode='off'
                # leaves the original behaviour untouched.
                _rs_on=(_gredshift!='off')
                if c.asm_e:
                    rp=rng.random()
                    if _rs_on:
                        # favour 'biaryl' (twisted, breaks planarity); demote the
                        # fully-planar 'fused_direct'.
                        if rp<0.50:  amode='biaryl' if c.asm_ch else 'fused'
                        elif rp<0.75:amode='fused'
                        else:        amode='fused_direct'
                    else:
                        if rp<0.6:   amode='fused_direct'
                        elif rp<0.8: amode='fused'
                        else:        amode='biaryl' if c.asm_ch else 'fused_direct'
                else:
                    amode='biaryl'
                _max_u=_gasm_units
                if _rs_on:
                    _max_u=min(_gasm_units, _REDSHIFT_MAX_CORES.get(_gredshift,_gasm_units))
                nu=rng.randint(2,_max_u+1) if amode=='fused_direct' else 2
                asm=_core_assembly_rw(c.mol, c.core, rng, mode=amode, n_units=nu)
                if asm is None: continue
                rw, ea = asm
                mf='core_assembly'
                if _rs_on:
                    rs_sub='controlled_core_assembly'
                    rs_notes=f'{_gredshift}:max_cores={_max_u};join={amode}'
                    if amode=='fused_direct' and nu>=2:
                        rs_notes+=';planar_oligomer_needs_shielding'
                    # nir multi-core is an inherently weak-AD extrapolation;
                    # score_cands refines this with the actual AD_score.
                    if _gredshift=='nir' and nu>=2:
                        rs_hr=1; rs_notes+=';nir_high_risk_extrapolation'
            elif _gred and r<_ci['core_shell_boron_insertion'] and c.csbi_e:
                # v23: core-shell boron insertion — ortho-fuse a donor-rich B/N
                # shell fragment onto a boron-adjacent perimeter edge. Builds its
                # OWN combined RWMol; validated by _safe + _hard_filter.
                ai,aj=c.csbi_e[rng.randint(len(c.csbi_e))]
                rf=_core_shell_boron_insertion(c.mol, ai, aj, rng)
                if rf is None: continue
                rw,_flbl=rf
                ea.append((ai,'core_shell_boron_insertion'))
                ea.append((aj,'core_shell_boron_insertion'))
                mf='core_shell_boron_insertion'
            elif _gred and r<_ci['rigid_fused_donor_extension'] and c.rfde_e:
                # v23: rigid fused donor extension — ortho-fuse a carbazole /
                # acridine / phenazine donor directly into the skeleton.
                ai,aj=c.rfde_e[rng.randint(len(c.rfde_e))]
                rf=_rigid_fused_donor_extension(c.mol, ai, aj, rng)
                if rf is None: continue
                rw,_flbl=rf
                ea.append((ai,'rigid_fused_donor_extension'))
                ea.append((aj,'rigid_fused_donor_extension'))
                mf='rigid_fused_donor_extension'
            elif _gred and r<_ci['N_PAH_red_core_fusion'] and c.npah_e:
                # v23: N-PAH red-core fusion — ortho-fuse a boron-free N-hetero-
                # acene (indole / carbazole / quinoline …) red-core fragment.
                ai,aj=c.npah_e[rng.randint(len(c.npah_e))]
                rf=_N_PAH_red_core_fusion(c.mol, ai, aj, rng)
                if rf is None: continue
                rw,_flbl=rf
                ea.append((ai,'N_PAH_red_core_fusion'))
                ea.append((aj,'N_PAH_red_core_fusion'))
                mf='N_PAH_red_core_fusion'
            elif _gred and r<_ci['double_outer_sulfur_lock'] and c.dosl_e:
                # v23 Phase 3: double outer sulfur lock — 1–2 outer aryl–S–aryl
                # locks across peripheral CH–CH edges of a B/N MR core (operates
                # in place on the per-candidate `rw`). Provides steric shielding.
                locked=_double_outer_sulfur_lock(rw, c.dosl_e, rng)
                if not locked: continue
                for (ai,aj) in locked:
                    ea.append((ai,'double_outer_sulfur_lock'))
                    ea.append((aj,'double_outer_sulfur_lock'))
                mf='double_outer_sulfur_lock'
                rs_sub='double_outer_sulfur_lock'
            elif _gred and r<_ci['dibenzo_cg_carbazole_BO_extension'] and c.dcg_e:
                # v23 Phase 3: dibenzo[c,g]carbazole-like segment fused into a
                # B/O (or B/N/O) MR core (ortho-fusion; own combined RWMol).
                ai,aj=c.dcg_e[rng.randint(len(c.dcg_e))]
                rf=_dibenzo_cg_carbazole_BO_extension(c.mol, ai, aj, rng)
                if rf is None: continue
                rw,_flbl=rf
                ea.append((ai,'dibenzo_cg_carbazole_BO_extension'))
                ea.append((aj,'dibenzo_cg_carbazole_BO_extension'))
                mf='dibenzo_cg_carbazole_BO_extension'
                rs_sub='dibenzo_cg_carbazole_BO_extension'
            elif _gred and r<_ci['monoborylated_NAICZ_BN_fusion'] and c.mnb_e:
                # v23 Phase 3: monoborylated NAICZ BN fusion — fuse a MONO-boron
                # MR unit onto an N-PAH / indolocarbazole core (own combined RWMol).
                ai,aj=c.mnb_e[rng.randint(len(c.mnb_e))]
                rf=_monoborylated_NAICZ_BN_fusion(c.mol, ai, aj, rng)
                if rf is None: continue
                rw,_flbl=rf
                ea.append((ai,'monoborylated_NAICZ_BN_fusion'))
                ea.append((aj,'monoborylated_NAICZ_BN_fusion'))
                mf='monoborylated_NAICZ_BN_fusion'
                rs_sub='monoborylated_NAICZ_BN_fusion'
            elif _gnir and r<_ci['controlled_MR_CT_NIR_bridge'] and c.ctnir_s:
                # v23 Phase 4 NIR: weak donor/acceptor–rigid-spacer CT bridge on a
                # perimeter CH (own RWMol). PROPOSAL-LEVEL: high-risk + TD-DFT only.
                si=c.ctnir_s[rng.randint(len(c.ctnir_s))]
                rf=_controlled_MR_CT_NIR_bridge(c.mol, si, rng)
                if rf is None: continue
                rw,_flbl=rf
                ea.append((si,'controlled_MR_CT_NIR_bridge'))
                mf='controlled_MR_CT_NIR_bridge'
                rs_sub='controlled_MR_CT'; rs_hr=1
                rs_notes='controlled_MR_CT'
            elif _gnir and r<_ci['BNB_three_center_insertion'] and c.bnb_e:
                # v23 Phase 4 NIR: insert a B–N–B three-centre unit into a B/N MR
                # core (ortho-fusion). High-risk + TD-DFT only.
                ai,aj=c.bnb_e[rng.randint(len(c.bnb_e))]
                rf=_BNB_three_center_insertion(c.mol, ai, aj, rng)
                if rf is None: continue
                rw,_flbl=rf
                ea.append((ai,'BNB_three_center_insertion'))
                ea.append((aj,'BNB_three_center_insertion'))
                mf='BNB_three_center_insertion'
                rs_sub='BNB_three_center_insertion'; rs_hr=1
            elif _gnir and r<_ci['clar_sextet_anthracene_core_swap'] and c.acene_e:
                # v23 Phase 4 NIR: Clar-sextet anthracene/phenanthrene π-extension
                # (ortho-fused rigid acene). High-risk + TD-DFT only.
                ai,aj=c.acene_e[rng.randint(len(c.acene_e))]
                rf=_clar_sextet_anthracene_core_swap(c.mol, ai, aj, rng)
                if rf is None: continue
                rw,_flbl,_is_lin=rf
                ea.append((ai,'clar_sextet_anthracene_core_swap'))
                ea.append((aj,'clar_sextet_anthracene_core_swap'))
                mf='clar_sextet_anthracene_core_swap'; rs_sub='clar_sextet_anthracene_core_swap'
                # Clar proxy: all products stay high-risk (NIR proposal-level), but
                # note whether the fusion is a sextet-preserving ANGULAR acene or an
                # uncertain LINEAR acene extension.
                rs_hr=1
                rs_notes=('clar_linear_acene_uncertain' if _is_lin
                          else 'clar_angular_sextet_preserving')
            elif (_gnir and _gnirx) and r<_ci['antiaromatic_four_member_ring_perturbation'] and c.aa4_e:
                # v23 Phase 4 NIR (EXPERIMENTAL, --experimental_nir_ops only):
                # antiaromatic 4-membered-ring perturbation on a perimeter edge.
                ai,aj=c.aa4_e[rng.randint(len(c.aa4_e))]
                if not _antiaromatic_four_member_ring_perturbation(rw, ai, aj): continue
                ea.append((ai,'antiaromatic_four_member_ring_perturbation'))
                ea.append((aj,'antiaromatic_four_member_ring_perturbation'))
                mf='antiaromatic_four_member_ring_perturbation'
                rs_sub='antiaromatic_four_member_ring_perturbation'; rs_hr=1
            elif _gred and r<_ci['phenphosphine_X_lock'] and c.php_e:
                # v23 Phase 5: rigid P=X dibenzophosphole lock near the MR core
                # (RISC / non-radiative control; operates in place on `rw`). NOT
                # auto high-risk — it is a rigidifier, not a red-shifter.
                _res=_phenphosphine_X_lock(rw, c.php_e, rng)
                if _res is None: continue
                ai,aj,_xsym=_res
                ea.append((ai,f'phenphosphine_X_lock:{_xsym}'))
                ea.append((aj,f'phenphosphine_X_lock:{_xsym}'))
                mf='phenphosphine_X_lock'; rs_sub=f'phenphosphine_{_xsym}_lock'
            elif _gred and r<_ci['Se_regiochemistry_BNSSe_scan'] and c.bnsse_s:
                # v23 Phase 5: symmetry-distinct Se placement (O/S→Se) in a B/N/S/Se
                # core (operates in place on `rw`).
                si=c.bnsse_s[rng.randint(len(c.bnsse_s))]
                if not _site_specific_chalcogen_scan(rw, si, 34): continue
                ea.append((si,'Se_regiochemistry_BNSSe_scan'))
                mf='Se_regiochemistry_BNSSe_scan'; rs_sub='Se_regiochemistry_BNSSe_scan'
            elif _gred and r<_ci['DiKTa_diarylamine_spacer_redshift'] and c.dkda_s:
                # v23 Phase 5: graft a diarylamine donor via a one-atom/aryl spacer
                # onto a QAO/DiKTa/carbonyl-MR core (own combined RWMol).
                si=c.dkda_s[rng.randint(len(c.dkda_s))]
                rf=_DiKTa_diarylamine_spacer_redshift(c.mol, si, rng)
                if rf is None: continue
                rw,_flbl=rf
                ea.append((si,'DiKTa_diarylamine_spacer_redshift'))
                mf='DiKTa_diarylamine_spacer_redshift'; rs_sub='DiKTa_diarylamine_spacer_redshift'
            else: continue
            # Assembly edits reference the second copy's atom indices (≥ parent
            # N), which are out of range for `c.mol`; edits_ok (a substitution-
            # compatibility check on the parent) does not apply and would raise.
            # Product validity is fully covered by _safe + _hard_filter below.
            if mf!='core_assembly' and len(ea)>1 and not edits_ok(c.mol,ea,c.roles,c.scaff): continue
            res=_safe(rw)
            if res is None: continue
            ns_,nm=res
            if ns_ in seen: continue
            seen.add(ns_)
            if not _hard_filter(nm,_gaa): continue
            try: inchi=MolToInchi(nm)
            except Exception: inchi=None
            if inchi and inchi in _gti: continue
            ranks=list(Chem.CanonicalRankAtoms(c.mol,breakTies=False))
            ec=[f"R{ranks[ai]}:{et}" for ai,et in ea if ai<len(ranks)]
            ec.sort(); esig="|".join(ec) if ec else "none"
            # v22: MR-core topology-operator provenance metadata (Phase 1 + 2).
            # Record EVERY edge of the edit as consecutive atom pairs, so
            # multi-edge operators (e.g. direct_double_borylation, 4 atoms) report
            # both edges "i1-j1,i2-j2" rather than only the first.
            _is_topo = mf in _ALL_TOPO_FAMILIES
            _ann_edge = (",".join(f"{ea[k][0]}-{ea[k+1][0]}"
                                  for k in range(0, len(ea)-1, 2))
                         if (_is_topo and len(ea)>=2) else "")
            _has_spiro = mf in _SPIRO_FAMILIES
            _has_clock = mf in _CHALC_LOCK_FAMILIES
            _clock_el = ""
            if mf=='sulfur_lock':
                _clock_el='S'
            elif mf=='chalcogen_lock' and ea:
                _clock_el=ea[0][1].split(':')[-1]
            # v23: red-shift subtype tagging. Detection-based families (diboron /
            # carbonyl-MR / B-O-N) are classified from the sanitised product here;
            # core_assembly already set rs_sub/rs_hr/rs_notes in its branch.
            # mode='off' -> all fields stay ("", "off", 0, "") = legacy behaviour.
            rs_mode = _gredshift if _gredshift in _REDSHIFT_MODES else 'off'
            if rs_mode!='off' and not rs_sub:
                _st,_nt=_redshift_subtype(mf,nm)
                if _st: rs_sub=_st
                if _nt and not rs_notes: rs_notes=_nt
            found.append({"smiles":ns_,"parent_smi":c.smi,"parent_scaffold":c.scaff,
                          "parent_core_size":c.csz,"edit_sig":esig,
                          "edit_depth":len(ea),"mut_family":mf,
                          "new_edit_family":(mf if _is_topo else ""),
                          "mr_topology_operator":bool(_is_topo),
                          "annulation_edge":_ann_edge,
                          "has_spiro_lock":bool(_has_spiro),
                          "has_chalcogen_lock":bool(_has_clock),
                          "chalcogen_lock_element":_clock_el,
                          "redshift_subtype":rs_sub,
                          "redshift_mode":rs_mode,
                          "redshift_high_risk":int(rs_hr),
                          "redshift_notes":rs_notes})
            with _gc.get_lock(): _gc.value+=1
        except Exception: continue
    return found

# ═══════════════════════════════════════════════════════════════════
#  v18: DEEP GENERATIVE MODELS — REMOVED
# ═══════════════════════════════════════════════════════════════════
# v17's VAE / Flow / Diffusion / RL stack and the
# `_train_and_sample_generative` helper used to live here. v18 drops
# them entirely (CLI flags, orchestrator class, and the merge step
# in main()). The rest of the pipeline (operator-based generation,
# filters, surrogates, scoring) is unchanged from v17.

# ═══════════════════════════════════════════════════════════════════
#  v16.1 — ENHANCEMENT MODULES (additive on top of v16 base)
# ═══════════════════════════════════════════════════════════════════
# All additions are modular and configurable via CLI flags. They do not
# modify the deep generative stack (which remains disabled by default),
# the chemistry filters, or the legacy output schema. Each block below
# is documented with its purpose, inputs, and outputs.
# ───────────────────────────────────────────────────────────────────

# --- (a) Strict leave-one-Murcko-core-out CV (mandatory) -----------------------
def murcko_scaffold_key(smi):
    """Canonical Murcko scaffold SMILES used as a grouping key.

    Returns "" if the molecule is unparseable or has no Murcko scaffold.
    Strict-CV callers exclude and count such rows rather than merging
    chemically unrelated molecules. Uses no chirality.
    """
    try:
        m=MolFromSmiles(smi) if isinstance(smi,str) else None
        if m is None: return ""
        sc=MurckoScaffold.GetScaffoldForMol(m)
        if sc is None: return ""
        return MolToSmiles(sc) or ""
    except Exception:
        return ""

def candidate_scaffold_family(smi):
    """Classify the generated molecule itself, not its parent provenance."""
    try:
        mol=MolFromSmiles(smi) if isinstance(smi,str) else None
        return _classify(mol,_get_core(mol)) if mol is not None else SF.OT
    except Exception:
        return SF.OT

def core_split_groups(smiles_list, min_per_cluster=None):
    """Strict Murcko-core group label per row.

    Every valid canonical Murcko scaffold is retained verbatim, including
    singleton cores. Rows without a valid/non-empty scaffold receive unique
    ``__invalid_core_<row>`` groups so unrelated structures are never combined.
    ``min_per_cluster`` is accepted only for backward call compatibility and is
    intentionally ignored.
    """
    raw=[murcko_scaffold_key(s) for s in smiles_list]
    return [r if r else f"__invalid_core_{i}" for i,r in enumerate(raw)]

def adaptive_optional_axis_policy(murcko_keys, ad_scores, known_core_counts,
                                  min_ad=ADAPTIVE_MIN_AD,
                                  min_core_train=ADAPTIVE_MIN_CORE_TRAIN):
    """Return auditable candidate-level eligibility for fOSC/T2-T1 use.

    A core is "known" only when its exact canonical Murcko key occurs in at
    least ``min_core_train`` labelled training rows. This intentionally does
    not treat invalid-core audit groups as known cores.
    """
    counts=np.asarray([int((known_core_counts or {}).get(k,0))
                       if k and k!="_misc_" and
                       not str(k).startswith("__invalid_core_") else 0
                       for k in murcko_keys],dtype=int)
    ad_scores=np.asarray(ad_scores,dtype=float)
    known=counts>=int(min_core_train)
    high_ad=ad_scores>=float(min_ad)
    return counts, known, high_ad, known&high_ad

def adaptive_target_axis_policy(murcko_keys, ad_scores, core_counts,
                                reliable_cores, min_ad=ADAPTIVE_MIN_AD,
                                min_core_train=ADAPTIVE_MIN_CORE_TRAIN):
    """Target-specific optional-axis eligibility.

    Eligibility requires all three:
      1. enough labelled model-training rows for the exact core;
      2. target-specific AD based on that target's predictive uncertainty;
      3. acceptable held-out error for that exact core and positive global
         strict-core OOF signal, encoded by ``reliable_cores``.
    """
    counts,known,high_ad,_=adaptive_optional_axis_policy(
        murcko_keys,ad_scores,core_counts,min_ad=min_ad,
        min_core_train=min_core_train)
    reliable_set=set(reliable_cores or [])
    reliable=np.asarray([k in reliable_set for k in murcko_keys],dtype=bool)
    return counts,known,high_ad,reliable,known&high_ad&reliable

def build_adaptive_axis_reliability(core_cv_report, smiles_list,
                                    targets_by_axis,
                                    min_oof_r2=0.0,
                                    max_core_mae_factor=1.5,
                                    min_core_eval_rows=2):
    """Build target-specific exact-core reliability evidence for adaptive BO."""
    out={}
    core_keys=np.asarray([murcko_scaffold_key(s) for s in smiles_list],dtype=object)
    for axis,(label,y) in targets_by_axis.items():
        ya=np.asarray(y,dtype=np.float64)
        valid=np.isfinite(ya)&np.asarray([bool(k) for k in core_keys],dtype=bool)
        counts=Counter(core_keys[valid].tolist())
        rep=(core_cv_report or {}).get(label) or {}
        global_r2=rep.get("oof_R2")
        global_mae=rep.get("oof_MAE")
        signal_ok=(global_r2 is not None and np.isfinite(global_r2)
                   and float(global_r2)>float(min_oof_r2))
        mae_limit=(float(global_mae)*float(max_core_mae_factor)
                   if global_mae is not None and np.isfinite(global_mae)
                   else None)
        reliable=set()
        if signal_ok and mae_limit is not None:
            for core,rec in (rep.get("per_core") or {}).items():
                mae=rec.get("MAE") if isinstance(rec,dict) else None
                n_test=rec.get("n_test",0) if isinstance(rec,dict) else 0
                if (int(n_test)>=int(min_core_eval_rows) and
                        mae is not None and np.isfinite(mae) and
                        float(mae)<=mae_limit):
                    reliable.add(core)
        out[axis]={
            "label":label,
            "core_counts":counts,
            "reliable_cores":reliable,
            "global_oof_R2":global_r2,
            "global_oof_MAE":global_mae,
            "unc_ref":(max(float(global_mae),1e-12)
                       if global_mae is not None and np.isfinite(global_mae)
                       else 1.0),
            "min_oof_R2":float(min_oof_r2),
            "max_core_mae_factor":float(max_core_mae_factor),
            "min_core_eval_rows":int(min_core_eval_rows),
            "core_mae_limit":mae_limit,
            "n_reliable_cores":len(reliable),
        }
    return out

def adaptive_optional_axis_factors(enabled_t2t1, enabled_fosc,
                                   p_t2t1, p_fosc):
    """Neutralise each optional constraint outside its own validated AD."""
    et=np.asarray(enabled_t2t1,dtype=bool)
    ef=np.asarray(enabled_fosc,dtype=bool)
    return (np.where(et,np.asarray(p_t2t1,dtype=float),1.0),
            np.where(ef,np.asarray(p_fosc,dtype=float),1.0))

def adaptive_constraint_ei(ei, p_dest, p_singlet, enabled_t2t1, enabled_fosc,
                           p_t2t1, p_fosc, joint_feasibility=None):
    """Candidate-specific constrained EI for the adaptive objective."""
    pt_applied,pf_applied=adaptive_optional_axis_factors(
        enabled_t2t1,enabled_fosc,p_t2t1,p_fosc)
    if joint_feasibility is None:
        feas=(np.asarray(p_dest,dtype=float)*np.asarray(p_singlet,dtype=float)*
              pt_applied*pf_applied)
    else:
        feas=np.asarray(joint_feasibility,dtype=float)
    cei=np.asarray(ei,dtype=float)*feas
    return cei,pt_applied,pf_applied

def core_split_cv(X, y, smiles_list, label="", train_fn=None, pred_fn=None,
                  min_test_size=1, min_train_size=5, bootstrap_B=1000,
                  sample_weight=None):
    """Strict leave-one-Murcko-core-out CV with the deployed surrogate.

    Valid singleton cores are evaluated as one-row test folds. Per-core R² is
    intentionally not reported for singleton folds, but their predictions
    contribute to pooled OOF R²/MAE and each fold has a valid per-core MAE.
    Rows without a valid/non-empty Murcko scaffold are excluded and counted.
    """
    if train_fn is None or pred_fn is None:
        train_fn, pred_fn = _default_cv_surrogate()
    groups=core_split_groups(smiles_list)
    n_total=len(groups)
    valid_idx=np.asarray([i for i,g in enumerate(groups)
                          if not str(g).startswith("__invalid_core_")],dtype=int)
    n_invalid=n_total-len(valid_idx)
    n_real_clusters=len({g for g in groups if not str(g).startswith("__invalid_core_")})
    X_valid=np.asarray(X)[valid_idx]
    y_valid=np.asarray(y)[valid_idx]
    groups_valid=[groups[i] for i in valid_idx]
    sw_valid=(np.asarray(sample_weight)[valid_idx]
              if sample_weight is not None else None)
    rep, ot, op, _osig = _grouped_cv_eval(
        X_valid,y_valid,groups_valid,train_fn,pred_fn,label=label,
        min_test=min_test_size,min_train=min_train_size,
        sample_weight=sw_valid)
    rep["per_core"]=rep.pop("per_group")  # legacy key
    rep["sample_weighted_training"]=bool(sample_weight is not None)
    rep["n_clusters_evaluated"]=rep["n_groups_evaluated"]
    rep["n_total_clusters"]=rep["n_total_groups"]
    rep["scheme"]="strict leave-one-Murcko-core-out"
    rep["misc_rows"]=0
    rep["misc_fraction"]=0.0
    rep["misc_in_evaluated"]=False
    rep["misc_per_core_MAE"]=None
    rep["invalid_core_rows_excluded"]=int(n_invalid)
    rep["n_input_rows"]=int(n_total)
    rep["valid_core_row_fraction"]=float(len(valid_idx)/n_total) if n_total else 0.0
    rep["n_real_cores_total"]=int(n_real_clusters)
    # Clustered (block) bootstrap over Murcko cores — honest CI for grouped CV.
    rep["bootstrap_CI"]=_bootstrap_metric_ci(ot,op,B=bootstrap_B,
                                             groups=rep.pop("_oof_groups",None))
    if rep["oof_R2"] is not None:
        _ci=rep["bootstrap_CI"].get("R2",{})
        log.info("    [%s] strict leave-one-Murcko-core-out CV: OOF R²=%.3f  MAE=%.4f  "
                 "(macro-MAE=%.4f; covers %d/%d exact cores; %d invalid-core "
                 "row(s) excluded; R² 95%% %s-CI[%s, %s])",
                 label, rep["oof_R2"], rep["oof_MAE"],
                 rep["macro_MAE"] if rep["macro_MAE"] is not None else float('nan'),
                 rep["n_groups_evaluated"], rep["n_total_groups"],
                 rep["invalid_core_rows_excluded"],
                 rep["bootstrap_CI"].get("method","row"),
                 ("%.3f"%_ci["lo"] if _ci.get("lo") is not None else "NA"),
                 ("%.3f"%_ci["hi"] if _ci.get("hi") is not None else "NA"))
    else:
        log.info("    [%s] strict leave-one-Murcko-core-out CV: insufficient OOF points for R²", label)
    return rep

# --- (b) Scaffold-aware conformal calibration ---
def calibrate_sigma_by_scaffold(ens, scaler_obj, X_cal, y_cal, smi_cal,
                                target_coverage=0.683, min_per_family=5,
                                pred_fn=None):
    """Compute global κ AND per-scaffold-family κ.

    Returns (kappa_global, kappa_by_family) where kappa_by_family is a
    dict[family → κ]. Families with fewer than `min_per_family` calibration
    points are intentionally absent from the family map and fall back to the
    global κ in `score_cands`. Family-specific and global intervals are
    diagnostics for unselected exchangeable future points; neither has a
    formal coverage guarantee after adaptive generation or top-candidate
    selection.
    """
    if pred_fn is None: pred_fn=pred_unc
    if len(X_cal)==0: return float("inf"), {}
    mu, sig = pred_fn(ens, scaler_obj, X_cal)
    sig=np.maximum(sig, 1e-8)
    z=np.abs(np.asarray(y_cal)-mu)/sig
    # Finite-sample split-conformal quantile (the (n+1)/n-inflated level), both
    # globally and per family. A family needs >= min_per_family target-labelled
    # calibration points for its own κ. Sparse, singleton, and novel families
    # fall back to the global diagnostic scale; this fallback does not create a
    # family-conditional or post-selection coverage guarantee.
    kappa_global=_conformal_quantile(z, target_coverage)
    fams=scaffold_groups(smi_cal)
    kappa_by_fam={}
    for fam in sorted(set(fams)):
        idx=[i for i,g in enumerate(fams) if g==fam]
        if len(idx)>=min_per_family:
            kappa_by_fam[fam]=_conformal_quantile(z[idx], target_coverage)
    return kappa_global, kappa_by_fam

def conformal_required_targets_for_objective(objective):
    """Targets whose family-specific scales are active in an objective."""
    if objective=="adaptive":
        return ("DeltaEST","T2-T1","OscStr","Singlets")
    if objective=="TADF_FoM":
        return ("DeltaEST","T2-T1","T1-S1(SOC)","T2-S1(SOC)","OscStr")
    if objective=="dEST_fOSC":
        return ("DeltaEST","T2-T1","OscStr")
    return ("DeltaEST","T2-T1","T1-S1(SOC)","T2-S1(SOC)","OscStr")

def conformal_support_summary(fams_full, cal_idx, cal_targets,
                              kappa, kappa_by_family,
                              min_per_family=5):
    """Machine-readable disclosure of conformal support and its limitations."""
    fams=list(fams_full)
    counts=Counter(fams)
    cal_idx=np.asarray(cal_idx if cal_idx is not None else [],dtype=int)
    cal_fams=[fams[i] for i in cal_idx] if len(cal_idx) else []
    per_target={}
    for target,yy in (cal_targets or {}).items():
        ya=np.asarray(yy,dtype=np.float64)
        valid=np.isfinite(ya)
        labelled_fams=[cal_fams[i] for i in np.where(valid)[0]]
        labelled_counts=Counter(labelled_fams)
        supported=sorted(
            f for f,rec in (kappa_by_family or {}).items()
            if target in rec)
        per_target[target]={
            "n_calibration_labels":int(valid.sum()),
            "global_kappa":((kappa or {}).get(target)),
            "family_label_counts":dict(sorted(labelled_counts.items())),
            "families_with_at_least_min_labels":sorted(
                f for f,n in labelled_counts.items()
                if n>=int(min_per_family)),
            "families_with_family_specific_kappa":supported,
        }
    return {
        "calibrated":bool(kappa),
        "split_method":"random-within-scaffold-family calibration split",
        "min_family_calibration_labels":int(min_per_family),
        "n_full_families":int(len(counts)),
        "n_calibration_families":int(len(set(cal_fams))),
        "singleton_families_excluded_from_calibration":sorted(
            f for f,n in counts.items() if n==1 and f not in set(cal_fams)),
        "families_absent_from_calibration":sorted(set(counts)-set(cal_fams)),
        "per_target":per_target,
        "formal_scope":(
            "the standard finite-sample marginal guarantee requires an "
            "unselected future point exchangeable with the relevant calibration "
            "scores; the scaffold-stratified split and deployment distribution "
            "must be assessed before invoking that guarantee"),
        "not_guaranteed_for":(
            "adaptively generated candidates, distribution-shifted candidates, "
            "or candidates selected/ranked using these predictions"),
        "fallback_note":(
            "sparse, singleton, and novel families use the global scale; this "
            "does not imply family-conditional coverage"),
    }

# --- (c) Residual covariance for joint target uncertainty ---
def _psd_project(cov, n_target, eps=1e-8):
    """Project a (k×k) matrix onto the PSD cone and add a conservative
    diagonal margin so a downstream Cholesky cannot fail.
      1. Symmetrise.  2. Eigen-clip λ_i<ε → ε.  3. Diagonal jitter.
    """
    cov=np.asarray(cov, dtype=np.float64)
    if cov.ndim==0: cov=np.array([[float(cov)]])
    cov=(cov+cov.T)*0.5
    try:
        w,V=np.linalg.eigh(cov); w=np.maximum(w, eps)
        cov=(V*w)@V.T; cov=(cov+cov.T)*0.5
    except np.linalg.LinAlgError:
        tr=float(np.trace(cov)) if cov.size else 1.0
        cov=(max(tr,eps)/max(n_target,1))*np.eye(n_target)
    diag=np.maximum(np.diag(cov), eps)
    return (cov + 1e-6*np.diag(diag)).astype(np.float64)

def compute_residual_covariance(ensembles_dict, X, target_keys, pred_fn=None,
                                oof=True, cv_train_fns=None, smiles_list=None,
                                n_splits=5, seed=SEED, X_deployed=None,
                                sample_weight=None):
    """Cross-target covariance of residuals (y - μ̂), in the user-supplied
    units (unit conversion to internal MC units happens in `score_cands`).

    target_keys : ordered list of labels in `ensembles_dict`; the returned
                  matrix's row/column order matches this list.

    v20 (correctness fix): by default this now uses OUT-OF-FOLD residuals.
    In-sample residuals (μ̂ on the same X the model was trained on) badly
    understate the true predictive-error magnitude — for a near-interpolating
    GPR they collapse toward 0 — and distort the cross-target CORRELATION
    structure that feeds the FoM Monte-Carlo EI. We instead K-fold the
    training set, refit each target's surrogate on each fold's train split
    with `cv_train_fns[label]`, and collect held-out residuals. This yields
    an honest predictive-residual covariance.

      oof          : True → out-of-fold residuals (recommended, default).
                     False → legacy in-sample residuals (kept for speed /
                     when no train_fn is available).
      cv_train_fns : dict[label → train_fn(X,y,label)->(model,scaler)] used
                     to refit per fold. REQUIRED for oof=True; if missing or
                     a target lacks an entry, that target falls back to
                     in-sample for its column (with a warning) so the routine
                     never crashes.
      pred_fn      : (model, scaler, X) -> (μ, σ); defaults to pred_unc.
      n_splits     : K for the KFold (clamped to ≤ n_samples).
      X_deployed   : optional already-imputed matrix matching the deployed
                     ensembles, used only for legacy/fallback in-sample
                     residuals. OOF folds always impute from their train split.
      sample_weight: optional full training-row weights; OOF refits receive
                     the fold-specific subset.

    Returns a (k×k) PSD np.ndarray (Cholesky-safe). Identity fallback if
    there are too few samples.
    """
    if pred_fn is None: pred_fn=pred_unc
    k=len(target_keys)
    Xa_full=np.asarray(X, dtype=np.float64)
    n_full=int(Xa_full.shape[0])
    y_full={}
    for lb in target_keys:
        y_full[lb]=np.asarray(ensembles_dict[lb][2],dtype=np.float64)
        if len(y_full[lb])!=n_full:
            raise ValueError(
                f"compute_residual_covariance: {lb} has {len(y_full[lb])} "
                f"targets, expected {n_full}")
    # Covariance needs aligned residual vectors, so estimate it on rows where
    # every requested target is labelled. Each OOF target model is nevertheless
    # trained on ALL of that target's finite labels outside the held-out common
    # rows, including useful partial-label rows.
    common=np.ones(n_full,dtype=bool)
    for lb in target_keys:
        common&=np.isfinite(y_full[lb])
    eval_idx=np.where(common)[0]
    Xa_eval=Xa_full[eval_idx]
    n=int(len(eval_idx))
    if n<5:
        return np.eye(k)

    sw_full=None
    if sample_weight is not None:
        sw_full=np.asarray(sample_weight, dtype=np.float64)
        if sw_full.ndim != 1 or sw_full.shape[0] != n_full:
            raise ValueError(
                f"compute_residual_covariance: sample_weight has shape "
                f"{sw_full.shape}, expected ({n_full},)")
    if X_deployed is not None:
        Xdep=np.asarray(X_deployed,dtype=np.float64)
        if len(Xdep)!=n_full:
            raise ValueError(
                f"compute_residual_covariance: X_deployed has {len(Xdep)} rows, "
                f"expected {n_full}")
        Xin=Xdep[eval_idx]
    else:
        Xin=_cv_impute_full(Xa_eval)

    def _insample_resid(lb):
        ens, sc, _ = ensembles_dict[lb]
        mu, _ = pred_fn(ens, sc, Xin)
        return y_full[lb][eval_idx] - np.asarray(mu, dtype=np.float64)

    if not oof or not cv_train_fns:
        res=[_insample_resid(lb) for lb in target_keys]
    else:
        nsplit=max(2, min(int(n_splits), n))
        kf=KFold(n_splits=nsplit, shuffle=True, random_state=seed)
        res=[]
        for lb in target_keys:
            tfn=cv_train_fns.get(lb) if isinstance(cv_train_fns, dict) else None
            if tfn is None:
                log.warning("  residual_cov: no CV trainer for %s; "
                            "using in-sample residual for its column.", lb)
                res.append(_insample_resid(lb)); continue
            oof_pred=np.full(n, np.nan, dtype=np.float64)
            ok=True
            for _tr_eval,te_eval in kf.split(Xa_eval):
                try:
                    held_out=eval_idx[te_eval]
                    train_mask=np.isfinite(y_full[lb])
                    train_mask[held_out]=False
                    Xtr_i,Xte_i=_cv_impute_train_test(
                        Xa_full[train_mask],Xa_full[held_out])
                    ytr=y_full[lb][train_mask]
                    if sw_full is not None:
                        model, scaler = tfn(
                            Xtr_i,ytr,lb,sample_weight=sw_full[train_mask])
                    else:
                        model, scaler = tfn(Xtr_i,ytr,lb)
                    mu, _ = pred_fn(model, scaler, Xte_i)
                    oof_pred[te_eval]=np.asarray(mu, dtype=np.float64)
                except Exception as _e:
                    log.warning("  residual_cov OOF fold failed for %s (%s); "
                                "falling back to in-sample.", lb, _e)
                    ok=False; break
            if ok and np.all(np.isfinite(oof_pred)):
                res.append(y_full[lb][eval_idx] - oof_pred)
            else:
                res.append(_insample_resid(lb))

    R=np.vstack(res).T  # (n, k)
    cov=np.cov(R, rowvar=False)
    return _psd_project(cov, k)

# --- (d) Active-learning validation history ---
def update_validation_history(history_path, run_id, scored_df, qc_df=None,
                              top_n=50):
    """Append the current run's top-N predictions (and QC values, if any)
    to a persistent JSON history file, atomically.

    Schema:
        {"runs": [
            {"run_id": str,
             "timestamp": str,
             "n_top": int,
             "top": [
                {"smiles": str,
                 "pred":  {tgt: μ},
                 "unc":   {tgt: σ},
                 "qc":    {tgt: y}     # only if QC merged for this row
                }, ...]
            }, ...]
        }

    The history is meant to be loaded by future runs (via
    `summarize_validation_history`) to compute a per-iteration MAE / bias
    curve and surface drift across active-learning rounds.
    """
    payload={"run_id":str(run_id),
             "timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
             "n_top":int(min(top_n, len(scored_df))),
             "top":[]}
    pred_cols=[c for c in scored_df.columns if c.startswith("pred_")]
    unc_cols =[c for c in scored_df.columns if c.startswith("unc_")]
    qc_map={}
    if qc_df is not None and len(qc_df)>0 and "smiles" in qc_df.columns:
        for _,row in qc_df.iterrows():
            try:
                cs=MolToSmiles(MolFromSmiles(str(row["smiles"])))
                qc_map[cs]=row.to_dict()
            except Exception:
                continue
    df_top=scored_df.head(top_n)
    for _,row in df_top.iterrows():
        rec={"smiles":str(row.get("smiles","")),
             "pred":{c.replace("pred_",""):float(row[c]) for c in pred_cols
                     if pd.notna(row[c])},
             "unc": {c.replace("unc_","") :float(row[c]) for c in unc_cols
                     if pd.notna(row[c])}}
        try:
            cs=MolToSmiles(MolFromSmiles(str(rec["smiles"])))
        except Exception:
            cs=rec["smiles"]
        if cs in qc_map:
            qc_rec={}
            for k,v in qc_map[cs].items():
                if k=="smiles": continue
                if isinstance(v,(int,float)) and pd.notna(v):
                    qc_rec[k]=float(v)
            if qc_rec: rec["qc"]=qc_rec
        payload["top"].append(rec)
    history={"runs":[]}
    if os.path.isfile(history_path):
        try:
            with open(history_path) as fh:
                history=json.load(fh)
                if not isinstance(history, dict) or "runs" not in history:
                    history={"runs":[]}
        except Exception:
            history={"runs":[]}
    history["runs"].append(payload)
    tmp=history_path+".tmp"
    with open(tmp,"w") as fh: json.dump(history, fh, indent=2)
    os.replace(tmp, history_path)
    return payload

def summarize_validation_history(history_path):
    """Return a list of per-run summary dicts (MAE / bias per target),
    computed only over rows where matched QC values exist. Empty list if
    the file is absent or has no QC-tagged rows.
    """
    if not os.path.isfile(history_path): return []
    try:
        with open(history_path) as fh: history=json.load(fh)
    except Exception:
        return []
    rows=[]
    for run in history.get("runs",[]):
        per_tgt=defaultdict(list)
        for rec in run.get("top",[]):
            qc=rec.get("qc",{}); pred=rec.get("pred",{})
            for k,vk in qc.items():
                if k in pred:
                    per_tgt[k].append((float(pred[k]), float(vk)))
        if not per_tgt: continue
        summary={"run_id":run.get("run_id",""),
                 "timestamp":run.get("timestamp",""),
                 "n_with_qc":sum(len(v) for v in per_tgt.values()),
                 "per_target":{}}
        for k,pairs in per_tgt.items():
            if not pairs: continue
            arr=np.array(pairs)
            summary["per_target"][k]={
                "n":int(len(arr)),
                "MAE":float(np.mean(np.abs(arr[:,0]-arr[:,1]))),
                "bias":float(np.mean(arr[:,0]-arr[:,1]))}
        rows.append(summary)
    return rows

# --- (e) Label-source weighting ---
def compute_label_source_weights(df, source_col=None, source_weights=None):
    """Per-row sample weights from a label-source column.

    df             : DataFrame in the same row order as X, y arrays.
    source_col     : column name to read; if None or absent, weights=1.
    source_weights : dict mapping source-column value → weight.

    Used by XGB/stacked-XGB and SOC hurdle training, including CV fold
    refits, to up- or down-weight rows from different label sources
    (e.g. experimental vs DFT). Pure-GP targets are untouched because
    sklearn GPR does not natively support sample weights, so a warning is
    logged at the call site.
    """
    n=len(df)
    if not source_col or source_col not in df.columns:
        return np.ones(n, dtype=np.float64), {}
    def _source_key(v):
        if pd.isna(v) or not str(v).strip():
            return "__missing__"
        return str(v).strip()
    sw={_source_key(k):float(v) for k,v in (source_weights or {}).items()}
    bad={k:v for k,v in sw.items() if not np.isfinite(v) or v<=0}
    if bad:
        raise ValueError(
            "Label-source weights must be finite and > 0; invalid entries: "
            f"{bad}")
    vals=np.array([_source_key(v) for v in df[source_col].values], dtype=object)
    out=np.array([float(sw.get(v, 1.0)) for v in vals], dtype=np.float64)
    counts=Counter(vals)
    summary={"col":source_col,
             "n_rows":int(n),
             "value_counts":{k:int(v) for k,v in counts.items()},
             "weights_applied":{k:float(sw.get(k, 1.0)) for k in counts}}
    return out, summary

# --- (f) Stacked ensemble (XGB bag → ridge meta-learner) ---
class StackedEnsemble:
    """One-level stacking surrogate for a bagged base ensemble.

    Inner: a list of base XGB bags (each trained on a bootstrap of the data).
    Meta : a sklearn Ridge that affine-recalibrates the bag's prediction.

    v20.1 (stacking-leakage fix): the meta-learner is fit on OUT-OF-BAG base
    predictions, NOT on in-sample ones. For each training row, the meta-feature
    is the mean prediction over ONLY the bags whose bootstrap did not sample
    that row (its OOB bags) — a leakage-free, generalization-honest estimate
    of the bag's prediction on an unseen point. Previously `fit_meta` predicted
    every bag on the SAME data it was trained on (each bag ≈ interpolates), so
    the Ridge over-trusted memorised values and could generalise WORSE than a
    plain bag average. At inference, candidates are unseen by every bag, so the
    full-bag mean is itself the all-OOB estimate — the meta-feature is therefore
    semantically identical at fit and predict time (only the # of averaged bags
    differs: ~37%/row at fit vs 100% at predict — a variance, not bias, gap that
    the affine Ridge absorbs). Inference σ is transformed by the absolute Ridge
    slope, which is the exact propagation of the base-bag spread through the
    fitted affine map. Predictive coverage remains a separate conformal-
    calibration question; no unsupported independent-error term is mixed in.

    The fix reuses the already-trained bags (their `_mr_inbag` row-index set from
    `_t1`) — it adds NO refitting, so it is free in both deployment and CV. If
    the bags lack `_mr_inbag` (e.g. an externally supplied ensemble), it falls
    back to the legacy in-sample meta with a logged warning.
    """
    def __init__(self, base_models, meta_alpha=1.0):
        from sklearn.linear_model import Ridge
        self.base=list(base_models)
        self.meta=Ridge(alpha=meta_alpha, fit_intercept=True)
        self._fitted_meta=False
        self._oob_meta=False     # True if fit on out-of-bag features
    def fit_meta(self, X_scaled, y, sample_weight=None):
        n=X_scaled.shape[0]; nb=len(self.base)
        Pred=np.empty((nb, n), dtype=np.float64)          # full per-bag preds
        inbag=np.zeros((nb, n), dtype=bool)
        have_idx=True
        for i,m in enumerate(self.base):
            Pred[i]=m.predict(X_scaled)
            bi=getattr(m, "_mr_inbag", None)
            if bi is None: have_idx=False
            else:
                bi=np.asarray(bi); bi=bi[(bi>=0)&(bi<n)]
                inbag[i, bi]=True
        if have_idx:
            # OOB meta-feature: per-row mean over bags that did NOT see the row.
            oob=~inbag                                    # (nb,n) True where OOB
            cnt=oob.sum(axis=0)                           # (n,) #OOB bags / row
            oob_sum=np.where(oob, Pred, 0.0).sum(axis=0)
            oob_mean=oob_sum/np.maximum(cnt, 1)
            full_mean=Pred.mean(axis=0)
            # rows with no OOB bag (rare, tiny n) fall back to the full mean
            meta_feat=np.where(cnt>0, oob_mean, full_mean).reshape(-1, 1)
            self._oob_meta=True
        else:
            log.warning("  StackedEnsemble: base bags lack bootstrap indices; "
                        "falling back to in-sample meta (no OOB available).")
            meta_feat=Pred.mean(axis=0).reshape(-1, 1)
            self._oob_meta=False
        if sample_weight is not None:
            self.meta.fit(meta_feat, y, sample_weight=sample_weight)
        else:
            self.meta.fit(meta_feat, y)
        self._fitted_meta=True
        return self
    def predict_mu_sig(self, X_scaled):
        # Candidates are unseen by all bags → the full-bag mean is the all-OOB
        # estimate, matching the meta-feature the Ridge was fit on.
        P=np.empty((len(self.base), X_scaled.shape[0]), dtype=np.float64)
        for i,m in enumerate(self.base):
            P[i]=m.predict(X_scaled)
        mean=P.mean(axis=0)
        bag_sig=P.std(axis=0)
        if self._fitted_meta:
            mu=self.meta.predict(mean.reshape(-1, 1))
            coef=np.asarray(self.meta.coef_,dtype=np.float64).reshape(-1)
            slope=float(coef[0]) if len(coef) and np.isfinite(coef[0]) else 0.0
            sig=abs(slope)*bag_sig
        else:
            mu=mean
            sig=bag_sig
        return mu.astype(np.float64), sig.astype(np.float64)

def train_stacked(X, y, n=20, lb="", mt=None, sample_weight=None,
                  meta_alpha=1.0, quiet=False):
    """Train a StackedEnsemble. Same call signature as `train_ens`.

    Returns (StackedEnsemble, scaler) — the StackedEnsemble plays the
    role of `ens` everywhere; `pred_unc_stacked` is the matching
    prediction function. `quiet` is forwarded to train_ens (used by the
    leave-group-out CV).
    """
    ens, sc = train_ens(X, y, n=n, lb=lb, mt=mt, sample_weight=sample_weight,
                        quiet=quiet)
    Xs=sc.transform(X)
    stacker=StackedEnsemble(ens, meta_alpha=meta_alpha).fit_meta(
        Xs, y, sample_weight=sample_weight)
    if not quiet:
        log.info("  Stacked meta-learner fit (ridge α=%.2f) for %s", meta_alpha, lb)
    return stacker, sc

def pred_unc_stacked(stacker, sc, X):
    """Predict (μ, σ) from a StackedEnsemble, drop-in for `pred_unc`."""
    Xs=sc.transform(X)
    return stacker.predict_mu_sig(Xs)

# --- (g) Interpretability reports ---
def interpretability_report(ensembles_dict, desc_names, output_dir,
                            top_k=20, pred_fn=None):
    """Per-target top-feature importance summary.

    For each target's ensemble, aggregates `feature_importances_` across
    the bag (works for plain XGB list AND StackedEnsemble). GPEnsemble
    has no such attribute and is skipped with `available=False`.

    Outputs:
      <output_dir>/interpretability/<target>_top_features.csv
      <output_dir>/interpretability/feature_importance_summary.json

    Returns a dict suitable for embedding in metadata.
    """
    out_dir=os.path.join(output_dir, "interpretability")
    os.makedirs(out_dir, exist_ok=True)
    summary={}
    for lb,(en, _sc, _y) in ensembles_dict.items():
        bases=None; feat_mask=None
        # v19: unwrap the Surrogate to reach its underlying tree estimators.
        if isinstance(en, Surrogate):
            bases=[m for m in en.base_models if hasattr(m, "feature_importances_")]
            feat_mask=getattr(en, "feat_mask", None)
        elif isinstance(en, list):
            bases=[m for m in en if hasattr(m, "feature_importances_")]
        elif isinstance(en, StackedEnsemble):
            bases=[m for m in en.base if hasattr(m, "feature_importances_")]
        if not bases:
            summary[lb]={"available":False, "reason":"no_tree_estimators"}
            continue
        try:
            imps=np.stack([m.feature_importances_ for m in bases], axis=0)
        except Exception as _e:
            summary[lb]={"available":False, "reason":f"stack_failed:{_e}"}
            continue
        mean_imp=imps.mean(axis=0); std_imp=imps.std(axis=0)
        order=np.argsort(-mean_imp)
        top_idx=order[:top_k]
        # v20.1 fix: when the target was feature-selected, the model's
        # importance vector is indexed over the SELECTED (masked) columns, not
        # the full feature list. Map each masked-column position back to its
        # ORIGINAL feature index via the Surrogate's feat_mask, otherwise the
        # reported names are wrong (they were the first-k of the full list).
        orig_idx=(np.where(np.asarray(feat_mask))[0]
                  if feat_mask is not None else None)
        def _fname(i):
            fi=int(orig_idx[i]) if (orig_idx is not None and i<len(orig_idx)) else int(i)
            return desc_names[fi] if fi<len(desc_names) else f"f{fi}"
        rows=[{"feature":_fname(i),
               "mean_importance":float(mean_imp[i]),
               "std_importance":float(std_imp[i])}
              for i in top_idx]
        safe_lb=lb.replace(' ','_').replace('(','').replace(')','').replace('-','_')
        pd.DataFrame(rows).to_csv(
            os.path.join(out_dir, f"{safe_lb}_top_features.csv"),
            index=False)
        summary[lb]={"available":True,
                     "top_features":[r["feature"] for r in rows[:10]],
                     "n_features":int(len(mean_imp))}
    with open(os.path.join(out_dir, "feature_importance_summary.json"),"w") as fh:
        json.dump(summary, fh, indent=2)
    log.info("  Interpretability report: %d targets",
             sum(1 for v in summary.values() if v.get("available")))
    return summary

# --- (h) Exploitation / Exploration / Control candidate queues ---
def make_candidate_queues(df_scored, n_exploit=30, n_explore=30, n_control=20,
                          ad_hard_threshold=AD_HARD_THRESHOLD):
    """Partition scored candidates into three disjoint queues.

    Exploitation : highest final_score among AD-clean, trust>0 candidates.
                   These are high-confidence "QC me next" recommendations.
    Exploration  : highest novelty_score among AD-clean, trust>0 candidates
                   not already in Exploitation. Drives diversity of
                   subsequent training data.
    Control      : highest parent_tanimoto_core among AD-clean, trust>0
                   candidates not already in Exploitation/Exploration.
                   Sanity check; QC disagreement on the control set
                   indicates the surrogate is mis-calibrated even on
                   familiar chemistry.

    A 'queue' column is added (values: 'exploit', 'explore', 'control', or
    '' for ineligible / leftover). Assignment is unique.
    """
    df=df_scored.copy()
    df["queue"]=""
    if "AD_score" not in df.columns: return df
    trust_p=df["trust_parent"] if "trust_parent" in df.columns else pd.Series(1.0, index=df.index)
    trust_t=df["trust_train"]  if "trust_train"  in df.columns else pd.Series(1.0, index=df.index)
    eligible=df[(df["AD_score"]>=ad_hard_threshold)
                & (trust_p>0) & (trust_t>0)].copy()
    if len(eligible)==0: return df
    # Exploitation. v20.2 review fix: NEVER tag zero/non-positive final_score
    # rows as 'exploit'. When every eligible candidate has final_score == 0
    # (e.g. all failed at least one feasibility gate so cei == 0 and final =
    # cei^0.6 * ... == 0), the previous head(n_exploit) would silently promote
    # the first n_exploit rows by index order — labelling arbitrary garbage as
    # the "high-confidence QC me next" set. Now the exploit queue is restricted
    # to candidates with final_score > 0 and is intentionally EMPTY when none
    # qualify (the all-infeasible abort path in main writes the diagnostic CSV).
    if "final_score" in eligible.columns:
        exploit_pool=eligible[eligible["final_score"]>0]
        if len(exploit_pool)==0:
            log.warning("  make_candidate_queues: no eligible candidate has "
                        "final_score > 0; exploit queue intentionally EMPTY "
                        "(would otherwise tag zero-score rows). See "
                        "infeasible_candidates.csv for the diagnostic.")
            rest=eligible
        else:
            exploit=exploit_pool.sort_values("final_score", ascending=False).head(n_exploit)
            df.loc[exploit.index, "queue"]="exploit"
            rest=eligible.drop(exploit.index)
    else:
        rest=eligible
    # Exploration
    if len(rest)>0 and "novelty_score" in rest.columns:
        explore=rest.sort_values("novelty_score", ascending=False).head(n_explore)
        df.loc[explore.index, "queue"]="explore"
        rest=rest.drop(explore.index)
    # Control
    if len(rest)>0 and "parent_tanimoto_core" in rest.columns:
        control=rest.sort_values("parent_tanimoto_core", ascending=False).head(n_control)
        df.loc[control.index, "queue"]="control"
    return df

# --- v17 (#50): stable CSV output schema --------------------------------
# `score_cands` (which now folds in the strict-AD gate) plus the post-score
# steps (`make_candidate_queues`, `div_select`) build up the candidate
# DataFrame incrementally, so the column count and order can drift if any step
# is skipped (e.g. AD_score absent → no AD_hard_rejected; queue gate empty
# → no `queue` column). Downstream tooling that joins on column index or
# expects a fixed header would silently break. The list below is the
# canonical schema for the `all_scored.csv` / `ranked_candidates.csv` /
# `top_diverse_candidates.csv` / `top50_candidates.csv` / `queue_*.csv`
# family of outputs. `_stable_csv_columns` reindexes the DataFrame to this
# schema (filling missing columns with NaN) and appends any post-hoc
# extras (e.g. `qc_*` from QC reconciliation) AFTER the canonical block,
# preserving their relative order. Callers writing CSVs route their
# DataFrame through this helper so the on-disk header is identical
# across runs and code paths.
_SCORED_CSV_SCHEMA=[
    "smiles",
    "pred_DeltaEST","unc_DeltaEST","pred_T2_T1","unc_T2_T1",
    "pred_T1S1_SOC","unc_T1S1_SOC","pred_T2S1_SOC","unc_T2S1_SOC",
    # Hurdle stage-1 large-SOC score columns. These are no longer class-balanced
    # raw probabilities: a scalar logit correction aligns them to the weighted
    # active prevalence. They remain screening estimates, not proof of
    # conditional calibration, so the conservative score_* names are retained.
    "score_large_T1S1_SOC","score_large_T2S1_SOC",
    "pred_OscStr","unc_OscStr","pred_Singlets","unc_Singlets",
    # v23: raw + post-hoc-OOF-calibrated OscStr (always present; cal==raw when
    # --calibrate_oscstr_mean is off, so legacy CSVs gain only inert columns).
    "OscStr_raw","OscStr_cal","OscStr_sigma_raw","OscStr_sigma_cal",
    # v23: raw + post-hoc-OOF-calibrated T2-T1 (always present; cal==raw when
    # --calibrate_t2t1_mean is off).
    "T2-T1_raw","T2-T1_cal","T2-T1_sigma_raw","T2-T1_sigma_cal",
    "MR_quality","novelty_score",
    "subst_topo_novelty","core_topo_novelty",
    "sym_pattern_novelty","AD_score",
    "trust_parent","trust_train",
    "nearest_train_tanimoto_whole","nearest_train_tanimoto_core",
    "nearest_seed_tanimoto_whole","nearest_seed_tanimoto_core",
    "parent_tanimoto_whole","parent_tanimoto_core",
    "core_fp_valid","core_invalid_risk",
    "core_n_donor","core_n_acceptor","core_sym_index",
    "core_size","core_n_perim_expand","core_n_overlap",
    "core_n_boron","core_is_rim_extended",
    "n_Cz_pendants","n_DBhet_pendants","heavy_atom_z4sum",
    "core_topology_distance_to_parent",
    "core_topology_distance_to_seed_family",
    "subst_topo_dist_parent","subst_topo_dist_seed_family",
    "subst_topo_dist_shortlist",
    "parent_seed_smiles","parent_scaffold_type",
    "candidate_scaffold_type",
    "murcko_core_key","murcko_core_train_count",
    "known_core","high_AD","optional_axes_enabled","adaptive_objective_mode",
    "T2T1_axis_AD","fOSC_axis_AD",
    "T2T1_core_train_count","fOSC_core_train_count",
    "T2T1_core_reliable","fOSC_core_reliable",
    "T2T1_axis_enabled","fOSC_axis_enabled",
    "subst_topo_sig","sym_pattern_sig",
    "edit_depth","mutation_family",
    # v22: MR-core topology-operator provenance + structural counts.
    "new_edit_family","mr_topology_operator","annulation_edge",
    "n_B_after","n_O_after","n_carbonyl_after",
    # v22 Phase 2: chalcogen counts, lock flags, heavy-atom distances.
    "n_S_after","n_Se_after",
    "has_spiro_lock","has_chalcogen_lock","chalcogen_lock_element",
    "heavy_atom_core_distance","heavy_atom_acceptor_distance",
    "log_TADF_FoM","log_FoM_predictable","EI_acquisition",
    # v20.2 review fix: per-candidate feasibility factors that multiply into cei
    # (T2-T1, fOSC, ΔE_ST-regime, SOC1, SOC2) plus cei itself. Surfaced for the
    # infeasible-candidate diagnostic CSV and for downstream gate-selectivity audit.
    "p_T2T1","p_fOSC","p_Singlet_window",
    "p_T2T1_applied","p_fOSC_applied",
    "p_dEST_feas","p_adaptive_joint","adaptive_feasibility_method",
    "p_SOC1","p_SOC2","cei",
    "final_score","score_no_novelty","score_no_trust",
    "validation_priority_score",
    # post-score gating columns
    "AD_hard_rejected","AD_extrapolated",
    # v23: red/deep-red/NIR red-shift provenance (always present; "off"/""/0 when
    # --redshift_mode=off so legacy CSVs gain only inert columns).
    "redshift_subtype","redshift_mode","redshift_high_risk","redshift_notes",
    "descriptor_blocks_ok","descriptor_integrity_rejected",
    "descriptor_failure_count","descriptor_failed_blocks",
    "descriptor_min_real_fraction",
    "conformal_family_supported","conformal_required_targets",
    "conformal_interval_scope",
    "queue",
    # ranking provenance (rank_cands): "strict" vs relaxed-property fallback
    "ranking_filter_level",
    # diversity / validation tier (added downstream of dfs)
    "diversity_selected","validation_tier",
]
def _stable_csv_columns(df, schema=_SCORED_CSV_SCHEMA):
    """Return df reindexed onto `schema` (missing→NaN), then any extra
    columns (not in schema) appended in their original order. The output
    header is a deterministic function of `schema` plus the set of post-
    hoc additions, regardless of which optional gates fired."""
    out=df.copy()
    for c in schema:
        if c not in out.columns: out[c]=pd.NA
    extras=[c for c in df.columns if c not in schema]
    return out[list(schema)+extras]

# --- (i) Stricter applicability-domain gating ---
# v20.1 (review cleanup): `apply_strict_ad_gate` was REMOVED. It was dead code
# (never called) — the identical hard-reject + soft-band trust penalty now runs
# INSIDE `score_cands` (before final_score is formed) so the soft penalty
# actually affects ranking, and the 'AD_hard_rejected' flag column it used to
# add is emitted there directly. The historical note inside `score_cands`
# explains the move.

# ═══════════════════════════════════════════════════════════════════
def gen_cands(seeds,nt=5000,nw=16,att=500_000,exp=False,eb=False,ed=False,
             train_smiles=None, enable_annulation=False, enable_core_assembly=False,
             core_assembly_max_units=3, enable_redshift_operators=False,
             redshift_mode='off', enable_nir_ops=False, experimental_nir_ops=False):
    """Generate candidates. Rejects exact duplicates to both seed and training sets.

    PORTABILITY (updated v20.1):
        Uses multiprocessing.Pool with a shared Value/Lock passed via
        `initargs=`. On Linux ('fork') the workers inherit them copy-on-write.
        On 'spawn' platforms (Windows; macOS ≥3.8) the Pool sends `initargs`
        through multiprocessing's ForkingPickler, which DOES have reducers for
        synchronization primitives passed to its own children — so this path
        runs on Windows too (verified: a Windows spawn run generated candidates
        normally). The earlier "Linux only" claim was over-cautious.
        Robustness either way: even if the shared counter were unavailable,
        each worker still honours its local `att` cap and the final
        `len(cs) >= nt` truncation guarantees a correct candidate count — the
        counter is only an early-stop optimisation, never a correctness
        dependency.
    """
    log.info("Generate (target=%d, workers=%d, annul=%s, core_assembly=%s)",
             nt,nw,enable_annulation,enable_core_assembly)
    # Build combined InChI set from seeds + training
    all_inchis=set()
    for smi_list in [seeds, train_smiles or []]:
        for s in smi_list:
            m=MolFromSmiles(s)
            if m:
                try:
                    i=MolToInchi(m)
                    if i: all_inchis.add(i)
                except Exception: pass
    log.info("  Dedup InChI set: %d (seed+training)", len(all_inchis))
    ti=frozenset(all_inchis); co=Value('i',0); lo=Lock()
    # Forward the SAScorer reference corpus so spawn-based workers (macOS,
    # Windows) can re-fit it. Linux fork inherits state automatically and
    # the worker re-fit becomes a no-op.
    sa_ref=list(dict.fromkeys(list(seeds)+list(train_smiles or []))) \
           if _GLOBAL_SASCORER._fitted else None
    t0=time.time()
    with Pool(processes=nw,initializer=_pinit,
              initargs=(co,lo,seeds,nt,att,exp,ti,eb,ed,enable_annulation,sa_ref,
                        HEAVY_ATOM_RANGE,enable_core_assembly,
                        core_assembly_max_units,enable_redshift_operators,
                        redshift_mode,enable_nir_ops,experimental_nir_ops)) as pool:
        res=pool.map(_wgen,list(range(nw)))
    cs=[]; ss=set(); si=set(all_inchis)
    for wl in res:
        for rec in wl:
            sm=rec["smiles"]
            if sm in ss: continue
            m=MolFromSmiles(sm)
            if m is None: continue
            try: i=MolToInchi(m)
            except Exception: i=None
            if i and i in si: continue
            if i: si.add(i)
            ss.add(sm); rec["mol"]=m; cs.append(rec)
            if len(cs)>=nt: break
        if len(cs)>=nt: break
    log.info("  Generated %d in %.1fs",len(cs),time.time()-t0)
    return cs

# Descriptors
_RN=[d[0] for d in Descriptors.descList]; _RC=MolecularDescriptorCalculator(_RN)
def _c1(sn):
    s,dn=sn; m=MolFromSmiles(s)
    if m is None: return None
    try:
        v=_RC.CalcDescriptors(m); rd=dict(zip(_RN,v))
        ef=AllChem.GetMorganFingerprintAsBitVect(m,2,nBits=1024)
        ae=np.zeros(1024,dtype=np.int8); DataStructs.ConvertToNumpyArray(ef,ae)
        sf=RDKFingerprint(m,fpSize=1024)
        asf=np.zeros(1024,dtype=np.int8); DataStructs.ConvertToNumpyArray(sf,asf)
        gf=AllChem.GetMorganFingerprintAsBitVect(m,3,nBits=1024)
        ag=np.zeros(1024,dtype=np.int8); DataStructs.ConvertToNumpyArray(gf,ag)
        o=np.empty(len(dn),dtype=np.float64)
        for k,nm in enumerate(dn):
            if nm.startswith("ExtFP"): i=int(nm[5:]); o[k]=ae[i] if i<1024 else np.nan
            elif nm.startswith("GraphFP"): i=int(nm[7:]); o[k]=ag[i] if i<1024 else np.nan
            elif nm.startswith("FP") and not nm.startswith("FpDensity"): i=int(nm[2:]); o[k]=asf[i] if i<1024 else np.nan
            elif nm in rd: v2=rd[nm]; o[k]=float(v2) if v2 is not None else np.nan
            else: o[k]=np.nan
        return o
    except Exception: return None
def comp_desc(cands,dn,nw=16):
    log.info("Descriptors for %d mol",len(cands))
    t0=time.time(); tasks=[(c["smiles"],dn) for c in cands]
    cs=max(32,len(tasks)//(nw*4)); vi=[]; va=[]
    with Pool(processes=nw) as pool:
        for i,r in enumerate(pool.imap(_c1,tasks,chunksize=cs)):
            if r is not None: vi.append(i); va.append(r)
    if not va: return np.empty((0,len(dn))),[],[]
    X=np.vstack(va); vc=[cands[i] for i in vi]; sm=[cands[i]["smiles"] for i in vi]
    log.info("  %d×%d in %.1fs",X.shape[0],X.shape[1],time.time()-t0)
    return X,sm,vc

# ═══════════════════════════════════════════════════════════════════
#  v22.x: OPTIONAL EXTERNAL (Mordred + RDKit + PaDEL) BASE DESCRIPTORS
#         (--use_external_descriptors)
# ═══════════════════════════════════════════════════════════════════
# The TRAINING descriptors in --data (e.g. final_updated_data.xlsx) are produced
# by the external descriptor-generation workflow
#       https://github.com/ph7klw76/descriptor_generation
# (robust_descriptor_pipeline_1.run_pipeline) — Mordred + RDKit + PaDEL
# fingerprints/2-D descriptors aligned to a reference Excel header.
#
# v22's internal comp_desc() can ONLY recompute the RDKit-descriptor family and
# the three fingerprint families (ExtFP/GraphFP/FP). Every Mordred-only or
# PaDEL-only column in the model's descriptor list `dn` is therefore NaN on the
# candidate side and gets *median-imputed* — a train/serve mismatch that
# replaces real descriptor physics with a placeholder constant. This OPTIONAL
# higher-fidelity path regenerates (or loads) the SAME external descriptor set
# for the generated candidates and uses it as the base feature matrix Xc_base
# *before* surrogate prediction / ranking, so those columns carry real values
# instead of imputed placeholders.
#
# Convention parity with the descriptor-generation workflow:
#   * descriptor columns are taken in EXACTLY the model's training order (`dn`);
#   * candidate rows are aligned by CANONICAL SMILES (MolToSmiles(MolFromSmiles))
#     — the same key comp_desc()/the xTB/sTDA caches use;
#   * missing / non-finite descriptor cells are filled with 0.0 (the workflow's
#     own convention) and the result is STILL passed through the trained median
#     imputer downstream (a no-op for filled cells; a safety net for any
#     candidate that falls back to the internal comp_desc block).
# comp_desc() remains the default and the per-candidate fallback whenever the
# external set cannot supply a row, so no candidate is ever dropped.

_EXTERNAL_SMILES_COL_CANDIDATES = ("smile","smiles","SMILES","Smiles",
                                   "canonical_smiles","smi")

def _external_smiles_column(df):
    """First SMILES-like column present in an external descriptor table, else None.
    Mirrors the descriptor-generation workflow's own SMILES-column priority."""
    for c in _EXTERNAL_SMILES_COL_CANDIDATES:
        if c in df.columns:
            return c
    return None

def _canon_smiles_or_none(s):
    """RDKit canonical SMILES (matches comp_desc / descriptor caches), else None."""
    try:
        m = MolFromSmiles(str(s))
        return MolToSmiles(m) if m is not None else None
    except Exception:
        return None

def load_external_descriptor_table(path):
    """Read a precomputed external descriptor table (.xlsx/.xls or .csv)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"external descriptor file not found: {path}")
    if str(path).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)

def generate_external_descriptor_table(smiles_list, reference_xlsx, out_csv,
                                       script_path, padel_batch_size=25,
                                       max_molecules=None):
    """Run the external descriptor-generation workflow on candidate SMILES.

    Imports ``run_pipeline`` from `script_path`
    (https://github.com/ph7klw76/descriptor_generation/robust_descriptor_pipeline_1.py),
    feeds it a CANONICAL-SMILES input table (Name,smiles), and uses --data as
    the reference header so the generated columns line up with the training
    descriptor columns. Returns the resulting descriptor DataFrame with an
    attached canonical-SMILES key column ('__canon_smiles__').
    """
    import importlib, importlib.util, tempfile, sys
    # 1. Deterministic Name -> canonical-SMILES input. Feeding canonical SMILES
    #    makes candidate alignment use the SAME key as comp_desc()/the caches.
    rows=[]; name_to_canon={}
    for i, s in enumerate(smiles_list):
        can=_canon_smiles_or_none(s)
        if can is None:
            continue
        name=f"cand_{i:06d}"
        rows.append({"Name":name, "smiles":can})
        name_to_canon[name]=can
    if not rows:
        raise ValueError("no parseable candidate SMILES for external descriptors")
    work=tempfile.mkdtemp(prefix="extdesc_")
    in_csv=os.path.join(work, "candidate_input.csv")
    pd.DataFrame(rows).to_csv(in_csv, index=False)
    # 2. Import run_pipeline from the descriptor-generation script. Import it by
    #    its REAL module name (and register it in sys.modules) so the
    #    multiprocessing 'spawn' workers spawned inside run_pipeline's
    #    TimeoutExecutor can re-import it — a synthetic spec name breaks pickling
    #    on Windows. Falls back to a plain file-spec load.
    script_dir=os.path.dirname(os.path.abspath(script_path))
    mod_name=os.path.splitext(os.path.basename(script_path))[0]
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        mod=importlib.import_module(mod_name)
    except Exception:
        spec=importlib.util.spec_from_file_location(mod_name, script_path)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[mod_name]=mod
        spec.loader.exec_module(mod)
    if not hasattr(mod, "run_pipeline"):
        raise AttributeError(f"{script_path} exposes no run_pipeline(); "
                             "cannot generate external descriptors.")
    db_path=os.path.join(os.path.dirname(os.path.abspath(out_csv)) or ".",
                         "external_descriptor_checkpoint.db")
    log.info("  Generating external descriptors for %d candidate SMILES via %s "
             "(reference header=%s) ...",
             len(rows), os.path.basename(script_path), os.path.basename(reference_xlsx))
    # padel_restrict_to_ref=True is REQUIRED for the fused-ring MR-TADF
    # candidates: running all PaDEL 2D groups triggers CDK's AllRingsFinder
    # timeout (RingCount/PubchemFingerprinter) -> the whole PaDEL stage fails ->
    # every PaDEL column becomes 0 -> silent train/serve mismatch. Pass it
    # explicitly so this holds even against an older pipeline copy whose default
    # is False. (Newer pipeline also adds Chem.AddHs + the maxruntime-ms fix,
    # both needed to reproduce the training descriptors.)
    _kw=dict(qm9_csv=in_csv, reference_xlsx=reference_xlsx, output_csv=out_csv,
             checkpoint_db=db_path, max_molecules=max_molecules,
             padel_batch_size=padel_batch_size)
    import inspect as _inspect
    if "padel_restrict_to_ref" in _inspect.signature(mod.run_pipeline).parameters:
        _kw["padel_restrict_to_ref"]=True
    mod.run_pipeline(**_kw)
    ext=pd.read_csv(out_csv)
    # 3. Re-attach the canonical-SMILES key by Name (run_pipeline preserves the
    #    Name column but does not emit a SMILES column).
    if "Name" in ext.columns:
        ext["__canon_smiles__"]=ext["Name"].map(name_to_canon)
    return ext

def align_external_descriptors(ext_df, candidate_smiles, dn,
                               fill_value=0.0, fallback=None):
    """Align an external descriptor table to candidate order & training columns.

    Returns (X, stats) where X has shape (len(candidate_smiles), len(dn)) with
    descriptor columns in EXACTLY `dn` order. Alignment key is canonical SMILES.

      * matched rows  : external values coerced to float; missing / non-finite
                        cells -> `fill_value` (descriptor-gen convention, 0.0).
      * unmatched rows: `fallback[i]` (the internal comp_desc row) if provided,
                        else an all-NaN row left for the median imputer.
    """
    # canonical-SMILES -> external row index (first occurrence wins on dupes)
    if "__canon_smiles__" in ext_df.columns:
        canon_series=ext_df["__canon_smiles__"]
    else:
        sc=_external_smiles_column(ext_df)
        if sc is None:
            raise ValueError(
                "external descriptor table has no SMILES-like column "
                f"{_EXTERNAL_SMILES_COL_CANDIDATES} and no '__canon_smiles__' key; "
                "cannot align candidates by canonical SMILES.")
        canon_series=ext_df[sc].map(_canon_smiles_or_none)
    lut={}
    for ridx, canon in enumerate(canon_series.tolist()):
        if canon and canon not in lut:
            lut[canon]=ridx
    # restrict to dn columns present in the table; absent ones -> fill_value
    present=[c for c in dn if c in ext_df.columns]
    missing_cols=[c for c in dn if c not in ext_df.columns]
    sub_vals=(ext_df[present].apply(pd.to_numeric, errors="coerce")
              .values.astype(np.float64)) if present else np.empty((len(ext_df),0))
    col_pos={c:j for j,c in enumerate(dn)}
    present_pos=np.array([col_pos[c] for c in present], dtype=int)
    missing_pos=np.array([col_pos[c] for c in missing_cols], dtype=int)
    n=len(candidate_smiles); d=len(dn)
    X=np.full((n, d), np.nan, dtype=np.float64)
    n_matched=0; n_fallback=0
    for i, s in enumerate(candidate_smiles):
        can=_canon_smiles_or_none(s) or s
        ridx=lut.get(can)
        if ridx is None:
            if fallback is not None:
                X[i]=fallback[i]
            n_fallback+=1
            continue
        if present_pos.size:
            rowvals=sub_vals[ridx]
            # descriptor-gen convention: non-finite descriptor cells -> fill_value
            X[i, present_pos]=np.where(np.isfinite(rowvals), rowvals, fill_value)
        if missing_pos.size:
            X[i, missing_pos]=fill_value
        n_matched+=1
    stats={"n":int(n), "n_matched":int(n_matched), "n_fallback":int(n_fallback),
           "n_missing_cols":int(len(missing_cols)), "missing_cols":list(missing_cols),
           "fill_value":float(fill_value)}
    return X, stats

_DESCRIPTOR_GEN_SCRIPT_NAMES = ("robust_descriptor_pipeline_1.py",
                                "robust_descriptor_pipeline.py")

def _autodetect_descriptor_gen_script():
    """Locate robust_descriptor_pipeline_1.py (exposes run_pipeline) so the
    external descriptor path works out-of-the-box without --descriptor_gen_script.

    Mirrors test_descriptor_generation_match.py._find_descriptor_script: searches
    next to this file, the cwd, a sibling/child 'descriptor_generation' folder and
    ~/descriptor_generation, then a bounded recursive scan. Returns an absolute
    path or None.
    """
    import glob
    try:
        here=os.path.dirname(os.path.abspath(__file__))
    except NameError:
        here=os.getcwd()
    home=os.path.expanduser("~")
    roots=[here, os.getcwd(),
           os.path.join(here, "descriptor_generation"),
           os.path.join(os.getcwd(), "descriptor_generation"),
           os.path.join(home, "descriptor_generation"),
           os.path.join(home, "descriptor_generation", "descriptor_generation"),
           home]
    for root in roots:
        for nm in _DESCRIPTOR_GEN_SCRIPT_NAMES:
            p=os.path.join(root, nm)
            if os.path.isfile(p):
                return os.path.abspath(p)
    for root in (os.getcwd(), here, os.path.join(home, "descriptor_generation")):
        if not os.path.isdir(root):
            continue
        for nm in _DESCRIPTOR_GEN_SCRIPT_NAMES:
            hits=glob.glob(os.path.join(root, "**", nm), recursive=True)
            if hits:
                return os.path.abspath(sorted(hits, key=len)[0])
    return None

def build_external_candidate_descriptor_matrix(candidate_smiles, dn, args,
                                               fallback=None, output_dir="."):
    """Build candidate base descriptor matrix Xc_base from external descriptors.

    Loads --external_descriptor_file if given, else generates the table on the
    fly with --descriptor_gen_script (reference header = --data). Returns the
    (n_candidates x len(dn)) matrix to use in place of comp_desc()'s output;
    `fallback` (comp_desc's Xc_base) backs any candidate the external set cannot
    supply. Provenance/stats are recorded in _EXTERNAL_DESCRIPTOR_INFO.
    """
    fill_value=float(getattr(args, "external_descriptor_fill", 0.0))
    ext_path=getattr(args, "external_descriptor_file", None)
    if ext_path:
        log.info("  External descriptors: loading precomputed table %s", ext_path)
        ext_df=load_external_descriptor_table(ext_path)
        source={"mode":"precomputed", "file":str(ext_path)}
    else:
        script=getattr(args, "descriptor_gen_script", None)
        if not script or not os.path.isfile(script):
            raise FileNotFoundError(
                "--use_external_descriptors needs either --external_descriptor_file "
                "or a valid --descriptor_gen_script "
                "(robust_descriptor_pipeline_1.py).")
        out_csv=(getattr(args, "external_descriptor_out", None)
                 or os.path.join(output_dir, "candidate_external_descriptors.csv"))
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
        ext_df=generate_external_descriptor_table(
            candidate_smiles, args.data, out_csv, script,
            padel_batch_size=int(getattr(args, "external_padel_batch", 25)))
        source={"mode":"generated", "script":str(script),
                "reference_xlsx":str(args.data), "output_csv":str(out_csv)}
    X, stats=align_external_descriptors(
        ext_df, candidate_smiles, dn, fill_value=fill_value, fallback=fallback)
    log.info("  External descriptor alignment: %d/%d candidates matched by "
             "canonical SMILES (%d fell back to internal comp_desc).",
             stats["n_matched"], stats["n"], stats["n_fallback"])
    if stats["n_missing_cols"]:
        log.warning("  External table missing %d of %d training descriptor "
                    "column(s) (filled with %.1f): %s%s",
                    stats["n_missing_cols"], len(dn), fill_value,
                    ", ".join(map(str, stats["missing_cols"][:12])),
                    " ..." if stats["n_missing_cols"]>12 else "")
    # Health line (parity with the xTB/sTDA blocks); informational only — the
    # base block is always served, so record=False keeps it out of the
    # --strict_descriptors gate.
    _block_health("external", X, stats["n"], side="candidate", record=False)
    _EXTERNAL_DESCRIPTOR_INFO.clear()
    _EXTERNAL_DESCRIPTOR_INFO.update({**source, **stats, "n_dn_columns":int(len(dn))})
    return X

def normal_interval_probability(mu, sigma, lower, upper):
    """Gaussian probability for a finite physical interval [lower, upper].

    Raises ValueError if `lower > upper` — silently returning 0 for a swapped
    pair would wipe out a feasibility gate without surfacing the typo, which
    has the same downstream effect as a real infeasibility and is impossible
    to debug after the fact. The check is cheap and runs once per call.
    """
    lo_f=float(lower); hi_f=float(upper)
    # Reject NaN bounds unconditionally — a single NaN bound makes the CDF
    # difference NaN and the gate silently 0/NaN downstream. ±inf bounds are OK
    # (∓inf at the lower/upper bound just integrates that tail of the Gaussian).
    if np.isnan(lo_f) or np.isnan(hi_f):
        raise ValueError(
            f"normal_interval_probability: NaN bound (lower={lower}, upper={upper}).")
    if hi_f < lo_f:
        raise ValueError(
            f"normal_interval_probability: lower={lower!r} > upper={upper!r}; "
            "feasibility intervals must satisfy lower <= upper. A swapped pair "
            "would silently return 0 and wipe out the gate.")
    mu=np.asarray(mu,dtype=np.float64)
    sig=np.maximum(np.asarray(sigma,dtype=np.float64),1e-12)
    lo=norm.cdf((lo_f-mu)/sig)
    hi=norm.cdf((hi_f-mu)/sig)
    return np.clip(hi-lo,0.0,1.0)

def _residual_correlation(residual_cov, residual_cov_order, target_order):
    """Extract a PSD correlation matrix for ``target_order`` or return None."""
    if residual_cov is None or residual_cov_order is None:
        return None
    try:
        cov=np.asarray(residual_cov,dtype=np.float64)
        order=list(residual_cov_order)
        idx=[order.index(t) for t in target_order]
        sub=cov[np.ix_(idx,idx)]
        diag=np.maximum(np.diag(sub),1e-12)
        rho=sub/np.sqrt(np.outer(diag,diag))
        rho=np.clip((rho+rho.T)*0.5,-1.0,1.0)
        np.fill_diagonal(rho,1.0)
        return _psd_project(rho,len(target_order),eps=1e-10)
    except Exception:
        return None

def adaptive_joint_feasibility_probability(
        mu_dest,sig_dest,mu_t2t1,sig_t2t1,mu_fosc,sig_fosc,
        mu_singlet,sig_singlet,enabled_t2t1,enabled_fosc,
        dest_lower,dest_upper,t2t1_upper,fosc_lower,
        singlet_lower,singlet_upper,residual_cov=None,
        residual_cov_order=None,n_mc=4096,seed=SEED):
    """Correlated posterior probability of all active adaptive constraints.

    n_mc controls the Monte Carlo sample count. The standard error on a
    feasibility probability p is sqrt(p(1-p)/n_mc):
        p≈0.50, n_mc=4096 → SE≈0.008   (1.5% relative)
        p≈0.05, n_mc=4096 → SE≈0.003   (~7% relative)
        p≈0.01, n_mc=4096 → SE≈0.0016  (~16% relative)
    The v20.2 default (n_mc=1024) gave 2× larger SE — material for narrow
    feasibility windows where p << 0.1. n_mc scales runtime linearly; the
    --adaptive_joint_mc_samples CLI arg lets users tune it per run.
    """
    mus=np.column_stack([mu_dest,mu_t2t1,mu_fosc,mu_singlet]).astype(float)
    sigs=np.maximum(np.column_stack(
        [sig_dest,sig_t2t1,sig_fosc,sig_singlet]).astype(float),1e-12)
    n=len(mus)
    rho=_residual_correlation(
        residual_cov,residual_cov_order,
        ["DeltaEST","T2-T1","OscStr","Singlets"])
    if rho is None:
        return None
    try:
        L=np.linalg.cholesky(rho+1e-10*np.eye(4))
    except np.linalg.LinAlgError:
        return None
    rng=np.random.RandomState(seed)
    z=rng.normal(size=(int(n_mc),n,4))
    z=np.einsum("mni,ji->mnj",z,L)
    samples=mus[None,:,:]+sigs[None,:,:]*z
    ok=((samples[:,:,0]>=float(dest_lower))&
        (samples[:,:,0]<=float(dest_upper))&
        (samples[:,:,3]>=float(singlet_lower))&
        (samples[:,:,3]<=float(singlet_upper)))
    et=np.asarray(enabled_t2t1,dtype=bool)
    ef=np.asarray(enabled_fosc,dtype=bool)
    ok&=((~et)[None,:]|
         ((samples[:,:,1]>=0.0)&(samples[:,:,1]<=float(t2t1_upper))))
    ok&=((~ef)[None,:]|(samples[:,:,2]>=float(fosc_lower)))
    return ok.mean(axis=0).astype(np.float64)

# ═══════════════════════════════════════════════════════════════════
#  SCORING (Part 1: integrated final score)
# ═══════════════════════════════════════════════════════════════════
def score_cands(Xc,cands,smiles,ed,sd,et,st,e1,s1,e2,s2,ef,sf,esg,ssg,
                yb,tc,sc,adsc,Xsc,nov_mode,
                kappa=None, objective="dEST", energy_units="eV", soc_units="cm-1",
                pred_fn=None, fom_best=None,
                residual_cov=None, residual_cov_order=None,
                kappa_by_family=None,
                ad_hard_threshold=AD_HARD_THRESHOLD,
                ad_soft_threshold=AD_SOFT_PENALTY,
                ad_extrapolate=False,
                ad_extrapolate_penalty=AD_EXTRAP_PENALTY,
                ad_extrapolate_floor=AD_EXTRAP_FLOOR,
                allow_inverted_singlet=False, gap_max_eV=DEST_GAP_MAX_EV,
                known_core_counts=None,
                adaptive_min_ad=ADAPTIVE_MIN_AD,
                adaptive_min_core_train=ADAPTIVE_MIN_CORE_TRAIN,
                singlet_min_eV=SINGLET_MIN_EV,
                singlet_max_eV=SINGLET_MAX_EV,
                descriptor_integrity=None,
                adaptive_axis_reliability=None,
                adaptive_axis_ad=None,
                adaptive_joint_mc_samples=4096,
                oscstr_calibrator=None,
                t2t1_calibrator=None):
    """Score candidates with constrained Bayesian optimisation acquisition.

    objective:
      "dEST"      — single-objective Expected Improvement on ΔE_ST
                    (legacy v12 behaviour).
      "TADF_FoM"  — scalarised EI on the full physics FoM
                    log10(fOSC) + 2·log10(SOC) − 2·log10(ΔE_ST). Trustworthy
                    only where SOC is predictable. SOC also gates via p1,p2.
      "dEST_fOSC" — (v20.1 legacy option) scalarised EI on the
                    PREDICTABLE-axes FoM log10(fOSC) − 2·log10(ΔE_ST): the SOC
                    magnitude term is DROPPED and the SOC feasibility gates
                    (p1,p2) are NOT applied, because SOC leave-family-out OOF
                    R² ≤ 0 on this corpus. SOC is reported (pred_*/unc_*/
                    base-rate-corrected score_large_* screening estimates) for the external DFT step but neither
                     optimised nor gated. fom_best must be computed with the
                     matching include_soc=False (see main()).
      "adaptive"   — default candidate-specific objective. DeltaEST EI and a
                     singlet-energy-window feasibility factor are always used.
                     fOSC and T2-T1 feasibility factors are enabled only when
                     the candidate has an exact Murcko core represented by at
                     least adaptive_min_core_train training rows AND
                     AD_score >= adaptive_min_ad. SOC remains diagnostic only.
    kappa : dict[str → float] of conformal scale factors keyed by target name.
            If supplied, σ is multiplied by κ before being used in EI/feasibility.
    pred_fn: prediction callable taking (ens, sc, X) → (μ, σ). Defaults to
             `pred_unc` (bagged-XGB); replaced by `pred_unc_gpr` when --use_gpr.

    v16.1 additions:
      residual_cov : optional 4×4 covariance matrix of training residuals over
                     the FoM-contributing targets in the order
                     [DeltaEST, T1-S1(SOC), T2-S1(SOC), OscStr] in the user's
                     declared units. When provided, the TADF_FoM Monte-Carlo
                     sampler draws CORRELATED noise via the Cholesky factor of
                     the implied residual correlation matrix instead of
                     independent normals. Tighter, more honest FoM EI.
      kappa_by_family : optional dict[scaffold_family → dict[target → κ]].
                     When provided, the per-target σ multiplier is selected
                     from the generated candidate's own scaffold family, with
                     fallback to the global scalar `kappa` for novel families.
    """
    log.info("Scoring %d candidates [objective=%s]",len(Xc),objective); t0=time.time()
    if pred_fn is None: pred_fn = pred_unc
    md,sd_=pred_fn(ed,sd,Xc); mt,st_=pred_fn(et,st,Xc)
    ms1,ss1=pred_fn(e1,s1,Xc); ms2,ss2=pred_fn(e2,s2,Xc)
    mf,sf_=pred_fn(ef,sf,Xc); msg,ssg_=pred_fn(esg,ssg,Xc)
    # For hurdle-backed SOC surrogates, expose the base-rate-corrected stage-1
    # estimate that SOC exceeds the active threshold. It is useful for
    # screening, but the scalar correction does not prove conditional
    # calibration. None for non-hurdle surrogates (column stays NaN).
    p_soc1=hurdle_active_prob(e1, Xc) if isinstance(e1, Surrogate) else None
    p_soc2=hurdle_active_prob(e2, Xc) if isinstance(e2, Surrogate) else None
    n_c=len(Xc)
    if descriptor_integrity is None:
        descriptor_ok=np.ones(n_c,dtype=bool)
        descriptor_failure_count=np.zeros(n_c,dtype=int)
        descriptor_failed_blocks=np.array([""]*n_c,dtype=object)
        descriptor_min_real_fraction=np.ones(n_c,dtype=np.float64)
    else:
        descriptor_ok=np.asarray(descriptor_integrity["ok"],dtype=bool)
        descriptor_failure_count=np.asarray(
            descriptor_integrity["failure_count"],dtype=int)
        descriptor_failed_blocks=np.asarray(
            descriptor_integrity["failed_blocks"],dtype=object)
        descriptor_min_real_fraction=np.asarray(
            descriptor_integrity["min_real_fraction"],dtype=np.float64)
        if any(len(x)!=n_c for x in (
                descriptor_ok,descriptor_failure_count,
                descriptor_failed_blocks,descriptor_min_real_fraction)):
            raise ValueError("descriptor_integrity arrays must match candidate rows")
    score_large_soc1=p_soc1 if p_soc1 is not None else np.full(n_c, np.nan)
    score_large_soc2=p_soc2 if p_soc2 is not None else np.full(n_c, np.nan)
    cand_scaff=[candidate_scaffold_family(s) for s in smiles]
    conformal_required=conformal_required_targets_for_objective(objective)
    conformal_family_supported=np.asarray([
        bool(kappa_by_family and f in kappa_by_family and
             all(t in kappa_by_family[f] for t in conformal_required))
        for f in cand_scaff],dtype=bool)
    # ── v16.1: scaffold-aware (or scalar) conformal κ ─────────────────
    # When kappa_by_family is supplied, σ is rescaled per-candidate using
    # the generated candidate's own scaffold κ; if the family is missing, fall back to the
    # global scalar κ from `kappa`. When only `kappa` is supplied (legacy),
    # apply uniformly. When neither is supplied, σ is unchanged.
    if kappa or kappa_by_family:
        fams=cand_scaff
        kbf=kappa_by_family or {}
        kg =kappa or {}
        def _kvec(tgt):
            return np.array([float(kbf.get(f,{}).get(tgt, kg.get(tgt, 1.0)))
                              for f in fams], dtype=np.float64)
        sd_  = sd_  * _kvec("DeltaEST")
        st_  = st_  * _kvec("T2-T1")
        ss1  = ss1  * _kvec("T1-S1(SOC)")
        ss2  = ss2  * _kvec("T2-S1(SOC)")
        sf_  = sf_  * _kvec("OscStr")
        ssg_ = ssg_ * _kvec("Singlets")
    for s in [sd_,st_,ss1,ss2,sf_,ssg_]: s[:]=np.maximum(s,1e-8)

    # ── v23 (optional): POST-HOC OOF MEAN CALIBRATION of OscStr ───────────
    # Linear readout correction  OscStr_cal = max(0, A + b·OscStr_raw)  with a
    # conservative uncertainty propagation
    #     sigma_cal = sqrt((|b|·sigma_raw)^2 + sigma_resid^2).
    # (A, b, sigma_resid) were fit ONLY on leave-scaffold-family-out OUT-OF-FOLD
    # predictions (see fit_oscstr_mean_calibrator). This corrects OscStr
    # prediction COMPRESSION (regression toward the mean) at scoring time — it is
    # NOT a new physical descriptor and NOT a model refit. We ALWAYS record the
    # raw and calibrated mean/σ as explicit columns; we only SUBSTITUTE the
    # calibrated values into ranking/feasibility/FoM when the calibrator is
    # present (--calibrate_oscstr_mean). When it is None, mf/sf_ are untouched
    # and every downstream number is byte-for-byte identical to before.
    osc_raw=np.array(mf, dtype=np.float64); osc_sig_raw=np.array(sf_, dtype=np.float64)
    if oscstr_calibrator is not None:
        _Ac=float(oscstr_calibrator["A"]); _bc=float(oscstr_calibrator["b"])
        _src=float(oscstr_calibrator["sigma_resid"])
        osc_cal=np.maximum(0.0, _Ac + _bc*osc_raw)
        osc_sig_cal=np.maximum(np.sqrt((abs(_bc)*osc_sig_raw)**2 + _src**2), 1e-8)
        mf=osc_cal; sf_=osc_sig_cal   # ranking/feasibility/FoM now use calibrated
    else:
        osc_cal=osc_raw.copy(); osc_sig_cal=osc_sig_raw.copy()

    # ── v23 (optional): POST-HOC OOF MEAN CALIBRATION of T2-T1 ────────────
    # Same post-hoc readout correction as OscStr above, applied to the T2-T1
    # gap:  T2_T1_cal = max(0, A + b·T2_T1_raw)  with conservative σ propagation
    #     sigma_cal = sqrt((|b|·sigma_raw)^2 + sigma_resid^2).
    # (A, b, sigma_resid) were fit ONLY on leave-scaffold-family-out OUT-OF-FOLD
    # predictions (see fit_t2t1_mean_calibrator). This corrects T2-T1 prediction
    # COMPRESSION (regression toward the mean) — it is NOT a new physical
    # descriptor and NOT a model refit. Raw + calibrated mean/σ are ALWAYS
    # recorded; the calibrated values are SUBSTITUTED into the T2-T1 feasibility /
    # AD / ranking only when --calibrate_t2t1_mean is on (calibrator present).
    # When it is None, mt/st_ are untouched and behaviour is byte-for-byte equal.
    t2t1_raw=np.array(mt, dtype=np.float64); t2t1_sig_raw=np.array(st_, dtype=np.float64)
    if t2t1_calibrator is not None:
        _At=float(t2t1_calibrator["A"]); _bt=float(t2t1_calibrator["b"])
        _srt=float(t2t1_calibrator["sigma_resid"])
        t2t1_cal=np.maximum(0.0, _At + _bt*t2t1_raw)
        t2t1_sig_cal=np.maximum(np.sqrt((abs(_bt)*t2t1_sig_raw)**2 + _srt**2), 1e-8)
        mt=t2t1_cal; st_=t2t1_sig_cal   # feasibility/AD/ranking now use calibrated
    else:
        t2t1_cal=t2t1_raw.copy(); t2t1_sig_cal=t2t1_sig_raw.copy()

    # ── Acquisition: single-obj EI(ΔE_ST) or scalarised multi-obj EI ──
    #   "adaptive"   -> DeltaEST EI, always constrained by singlet energy;
    #                   fOSC/T2-T1 constraints only with target-specific
    #                   labelled-core, AD, and held-out-core reliability
    #   "TADF_FoM"   → log10(fOSC) + 2·log10(SOC) − 2·log10(ΔE_ST)  (full physics)
    #   "dEST_fOSC"  → log10(fOSC)               − 2·log10(ΔE_ST)  (predictable
    #                  axes only; SOC magnitude DROPPED — Option 1, v20.1)
    #   "dEST"       → single-target ΔE_ST minimisation EI
    if objective in ("TADF_FoM","dEST_fOSC"):
        # v20.1: include the SOC magnitude term ONLY for the full FoM. Under
        # dEST_fOSC the SOC term is dropped because its leave-family-out OOF
        # R² ≤ 0 (squared, it would dominate the rank with noise); SOC is
        # deferred to external DFT validation.
        _soc_in_fom = (objective=="TADF_FoM")
        # Sample-based EI: Monte-Carlo over Gaussian posteriors of the
        # contributing predictions. The FoM is non-linear in (μ_i, σ_i), so
        # closed-form EI is unavailable; MC with N=64 samples is sufficient.
        n_mc=64; rng=np.random.RandomState(SEED)
        # Convert μ/σ for ΔE_ST and SOCs to internal units once.
        mu_d = md * _EV_FROM[energy_units];  sg_d = sd_ * _EV_FROM[energy_units]
        mu_s1= ms1 * _SOC_FROM[soc_units];   sg_s1= ss1 * _SOC_FROM[soc_units]
        mu_s2= ms2 * _SOC_FROM[soc_units];   sg_s2= ss2 * _SOC_FROM[soc_units]
        N=len(md)
        # ── v16.1: correlated noise via residual covariance ──
        # Order: [DeltaEST, T1-S1(SOC), T2-S1(SOC), OscStr]. residual_cov is
        # in user-supplied units; we convert to internal (eV, cm-1) by
        # element-wise scaling Σ_int = S Σ_user S where S is diag of
        # unit-conversion factors. We use the implied correlation matrix
        # only — magnitudes come from per-row σ from the surrogate.
        zd=z1=z2=zf=None
        if residual_cov is not None:
            try:
                rc=np.asarray(residual_cov, dtype=np.float64)
                rho=_residual_correlation(
                    rc,residual_cov_order,
                    ["DeltaEST","T1-S1(SOC)","T2-S1(SOC)","OscStr"])
                if rho is not None:
                    L=np.linalg.cholesky(rho + 1e-6*np.eye(4))
                    eps=rng.normal(size=(n_mc, N, 4))
                    eps=np.einsum('mnk,jk->mnj', eps, L)
                    zd=eps[:,:,0]; z1=eps[:,:,1]
                    z2=eps[:,:,2]; zf=eps[:,:,3]
            except Exception as _e:
                log.warning("  residual_cov MC failed (%s); falling back to "
                            "independent sampling", _e)
                zd=z1=z2=zf=None
        if zd is None:
            zd=rng.normal(size=(n_mc,N)); z1=rng.normal(size=(n_mc,N))
            z2=rng.normal(size=(n_mc,N)); zf=rng.normal(size=(n_mc,N))
        fom_samples=np.empty((n_mc,N))
        # v20.2 review fix: regime-aware feasibility for ΔE_ST samples in the
        # MC loop. The v20.1 path used `d_s = max(mu_d + sg_d*z, 1 µeV)`,
        # which turned every NEGATIVE draw into the BEST possible gap
        # contribution (-2·log10(1e-6)=+12). Candidates with wide σ_d
        # straddling zero therefore got a free FoM boost. Now:
        #   default regime: samples with d_s ∉ [0, gap_max_eV_u] → FoM = -inf.
        #   inverted regime: samples with |d_s| > gap_max_eV → FoM = -inf;
        #                    feasible samples use |d_s| in the FoM.
        # mu_d/sg_d were converted to eV above, so the feasibility bound must
        # remain in eV too.
        gap_max_mc_eV = float(gap_max_eV)
        for k in range(n_mc):
            d_raw = mu_d  + sg_d * zd[k]
            if allow_inverted_singlet:
                # Inverted-singlet design: |d| → 0 is the target. Large
                # negative gaps remain large gaps rather than becoming zero.
                d_s = np.maximum(np.abs(d_raw), _FOM_FLOOR_DEST)
                dest_infeas = (np.abs(d_raw) > gap_max_mc_eV)
            else:
                # Non-inverted (default): negative gaps are INFEASIBLE samples.
                # Use a safe placeholder for log10 then mask the FoM at the end.
                d_s = np.maximum(d_raw, _FOM_FLOOR_DEST)
                dest_infeas = (d_raw < 0.0) | (d_raw > gap_max_mc_eV)
            s1_s= np.maximum(mu_s1 + sg_s1* z1[k],  _FOM_FLOOR_SOC)
            s2_s= np.maximum(mu_s2 + sg_s2* z2[k],  _FOM_FLOOR_SOC)
            f_s = np.maximum(mf    + sf_  * zf[k],  _FOM_FLOOR_FOSC)
            soc_eff=np.maximum(s1_s, s2_s)
            if _soc_in_fom:
                fom_k = np.log10(f_s) + 2.0*np.log10(soc_eff) - 2.0*np.log10(d_s)
            else:
                fom_k = np.log10(f_s) - 2.0*np.log10(d_s)
            # Sample-level infeasibility → -inf so this draw makes ZERO
            # contribution to the EI expectation (no improvement over fom_best).
            if dest_infeas.any():
                fom_k = np.where(dest_infeas, -np.inf, fom_k)
            fom_samples[k] = fom_k
        if fom_best is None: fom_best=float(np.median(fom_samples.max(axis=0)))
        improvement=np.maximum(fom_samples - fom_best, 0.0)
        ei=improvement.mean(axis=0)
    else:
        # Minimisation EI on ΔE_ST (adaptive / dEST objectives). Review fixes:
        #  F1a — `yb` (passed in) is a ROBUST small-gap incumbent, not the
        #        degenerate min(~0) that flattened the EI for every feasible
        #        positive-gap candidate.
        #  F1b — clamp the predicted mean at the feasibility lower bound so a
        #        predicted-negative (inverted) gap earns NO reward beyond the
        #        boundary; the pf_dest factor below handles the real
        #        infeasibility. Non-inverted floor is 0; inverted floor is
        #        -gap_max (|ΔE_ST| ≤ gap_max design window).
        #  F2  — exploration margin ξ is defined in eV (EI_XI_EV) and converted
        #        to the user's units, so ranking is invariant to --energy_units.
        xi_u = EI_XI_EV / _EV_FROM[energy_units]
        dest_lower_ei = (-(float(gap_max_eV)/_EV_FROM[energy_units])
                         if allow_inverted_singlet else 0.0)
        md_eff = np.maximum(md, dest_lower_ei)
        imp = yb - md_eff - xi_u; Z = imp/sd_
        ei = np.maximum(imp*norm.cdf(Z)+sd_*norm.pdf(Z), 0.0)
    # Feasibility probabilities. The adaptive objective always applies the
    # DeltaEST regime and singlet window; fOSC/T2-T1 are candidate-specific.
    # The surrogate predictions (mt, ms1, ms2, mf) are in the user-declared
    # training-data units, but the constraint constants are defined in
    # internal units (T2_T1/ΔE_ST in eV, SOC in cm⁻¹). Convert each
    # threshold INTO the user's units before the comparison so that
    # changing only --energy_units / --soc_units never alters which
    # candidates are deemed feasible. (FOSC_MIN is dimensionless.)
    t2t1_constraint_u = T2_T1_CONSTRAINT / _EV_FROM[energy_units]
    soc1_min_u        = SOC1_MIN        / _SOC_FROM[soc_units]
    soc2_min_u        = SOC2_MIN        / _SOC_FROM[soc_units]
    # State ordering requires T2-T1 >= 0. Use a bounded feasibility interval
    # rather than rewarding negative, physically invalid predictions.
    pt=normal_interval_probability(mt,st_,0.0,t2t1_constraint_u)
    p1=1.0-norm.cdf((soc1_min_u-ms1)/ss1); p2=1.0-norm.cdf((soc2_min_u-ms2)/ss2)
    pf=1.0-norm.cdf((FOSC_MIN-mf)/sf_)
    # Singlet energy is always used by the adaptive objective as a target
    # window. It is an absolute excitation energy, so convert the eV-defined
    # window to the user's declared energy units before evaluating the
    # posterior window probability.
    singlet_min_u = float(singlet_min_eV) / _EV_FROM[energy_units]
    singlet_max_u = float(singlet_max_eV) / _EV_FROM[energy_units]
    p_singlet=normal_interval_probability(msg,ssg_,singlet_min_u,singlet_max_u)
    # v20.2 review fix: posterior-feasibility gate on ΔE_ST.
    #   default regime:  pf_dest = P(0 ≤ ΔE_ST ≤ gap_max_eV)
    #   inverted regime: pf_dest = P(|ΔE_ST| ≤ gap_max_eV)
    # under the predicted-Gaussian posterior. Multiplies into the constraint-EI
    # so candidates whose ΔE_ST posterior straddles the wrong regime are
    # explicitly penalised — they can no longer get a free upside from the
    # negative-sample clamp that was removed in the MC loop above.
    dest_max_u = float(gap_max_eV) / _EV_FROM[energy_units]
    if allow_inverted_singlet:
        pf_dest=normal_interval_probability(md,sd_,-dest_max_u,dest_max_u)
    else:
        pf_dest=normal_interval_probability(md,sd_,0.0,dest_max_u)
    Xs=Xsc.transform(Xc); n=len(smiles)
    axis_ad=adaptive_axis_ad or {}
    def _axis_ad_state(axis):
        rec=axis_ad.get(axis) or {}
        scorer=rec.get("scorer",adsc)
        scaler=rec.get("scaler")
        return scorer,(scaler.transform(Xc) if scaler is not None else Xs)
    t2_adsc,t2_Xs=_axis_ad_state("T2-T1")
    fosc_adsc,fosc_Xs=_axis_ad_state("fOSC")
    mrq=np.ones(n); nov=np.zeros(n); ad=np.ones(n)
    ad_t2t1=np.zeros(n); ad_fosc=np.zeros(n)
    trp=np.ones(n); trt=np.ones(n); cfv_arr=np.zeros(n)
    # Output columns
    out={k:np.zeros(n) for k in ["nttw","nttc","nstw","nstc","ptw","ptc","ns","stn","spn",
                                    "stdp","stdsf","stdsl","ctdsf","ctn"]}
    ps=[""]*n; psc=[""]*n; esig=[""]*n; edep=np.zeros(n,dtype=int); mfam=[""]*n
    # v22: MR-core topology-operator provenance + structural counts.
    new_fam=[""]*n; mr_topo=np.zeros(n,dtype=bool); ann_edge=[""]*n
    nB_after=np.zeros(n,dtype=int); nO_after=np.zeros(n,dtype=int)
    ncarb_after=np.zeros(n,dtype=int)
    # v22 Phase 2: chalcogen counts, lock flags, heavy-atom distances.
    nS_after=np.zeros(n,dtype=int); nSe_after=np.zeros(n,dtype=int)
    has_spiro=np.zeros(n,dtype=bool); has_clock=np.zeros(n,dtype=bool)
    clock_el=[""]*n
    # v23 fix#3: per-candidate bulky steric protection (tBu present) — counts as
    # shielding alongside spiro / chalcogen locks for the steric-shielding gate.
    has_bulky=np.zeros(n,dtype=bool)
    # v23: red-shift provenance (pulled from the generation record; mode='off'
    # rows stay ("", "off", 0, "") so legacy output is byte-for-byte equivalent).
    rs_subtype=[""]*n; rs_mode=["off"]*n; rs_highrisk=np.zeros(n,dtype=int); rs_notes_a=[""]*n
    hac_dist=np.full(n,np.nan); haa_dist=np.full(n,np.nan)
    # Candidate's own scaffold family was computed before conformal scaling and
    # is reused here for audit output and downstream policy.
    murcko_keys=[""]*n
    murcko_train_count=np.zeros(n,dtype=int)
    spsig=[""]*n; cir=np.zeros(n)
    ctd_nd=np.zeros(n); ctd_na=np.zeros(n); ctd_sym=np.zeros(n)
    ctd_csz=np.zeros(n); ctd_pe=np.zeros(n); ctd_ov=np.zeros(n); ctd_dist_par=np.zeros(n)
    # v14 additions
    ctd_nB=np.zeros(n,dtype=int); ctd_rim=np.zeros(n,dtype=bool)
    ctd_cz=np.zeros(n,dtype=int); ctd_dbhet=np.zeros(n,dtype=int)
    ctd_z4=np.zeros(n)
    seen_sigs=[]
    axis_rel=adaptive_axis_reliability or {}
    t2_rel=axis_rel.get("T2-T1") or {}
    fosc_rel=axis_rel.get("fOSC") or {}
    _pfpc={}; _pctd={}
    for s in set(c.get("parent_smi","") for c in cands):
        if s and s not in _pfpc:
            m=MolFromSmiles(s)
            if m:
                w=_mfp(m); co=_get_core(m); cf,v=_cfp(m,co); _pfpc[s]=(w,cf,v)
                rl=_label_sites(m,co); _pctd[s]=core_topo_desc(m,co,rl)
    for i in range(n):
        rec=cands[i] if i<len(cands) else {}; smi=smiles[i]; mol=MolFromSmiles(smi)
        if mol is None: mrq[i]=0.01; ad[i]=0.01; continue
        mrq[i]=_mr_quality(mol); core=_get_core(mol); wfp=_mfp(mol)
        murcko_keys[i]=murcko_scaffold_key(smi)
        cfp,cv=_cfp(mol,core); cfv_arr[i]=float(cv)
        if not cv:
            if nov_mode=="conservative": trp[i]=0.0; continue
            elif nov_mode=="balanced":
                mf_=rec.get("mut_family","")
                if mf_ in ("aza","diaza","F+aza"): trp[i]=0.0; continue
                mrq[i]*=0.3; cir[i]=1.0
            else: cir[i]=1.0
        try: inchi=MolToInchi(mol)
        except Exception: inchi=None
        psmi=rec.get("parent_smi",""); ps[i]=psmi; psc[i]=rec.get("parent_scaffold","")
        esig[i]=rec.get("edit_sig",""); edep[i]=rec.get("edit_depth",0); mfam[i]=rec.get("mut_family","")
        # v22 topology metadata: provenance from the generation record, plus
        # structural counts recomputed from the actual product molecule.
        new_fam[i]=rec.get("new_edit_family",""); ann_edge[i]=rec.get("annulation_edge","")
        mr_topo[i]=bool(rec.get("mr_topology_operator",False))
        nB_after[i]=sum(1 for a in mol.GetAtoms() if a.GetAtomicNum()==5)
        nO_after[i]=sum(1 for a in mol.GetAtoms() if a.GetAtomicNum()==8)
        ncarb_after[i]=len(mol.GetSubstructMatches(_CP)) if _CP is not None else 0
        # v22 Phase 2 metadata.
        nS_after[i]=sum(1 for a in mol.GetAtoms() if a.GetAtomicNum()==16)
        nSe_after[i]=sum(1 for a in mol.GetAtoms() if a.GetAtomicNum()==34)
        has_spiro[i]=bool(rec.get("has_spiro_lock",False))
        has_clock[i]=bool(rec.get("has_chalcogen_lock",False))
        clock_el[i]=rec.get("chalcogen_lock_element","")
        # v23 fix#3: bulky tBu shielding present? (cheap SMARTS; used by the
        # steric-shielding high-risk gate below).
        has_bulky[i]=bool(_TBU_SHIELD_PAT is not None and mol.HasSubstructMatch(_TBU_SHIELD_PAT))
        # v23: red-shift provenance carried from the generation record.
        rs_subtype[i]=rec.get("redshift_subtype",""); rs_mode[i]=rec.get("redshift_mode","off")
        rs_highrisk[i]=int(rec.get("redshift_high_risk",0)); rs_notes_a[i]=rec.get("redshift_notes","")
        # Reuse the existing heavy-atom-position descriptors for the audit
        # distances (Z∈{Se,Te}-to-core / -to-acceptor; NaN when none present).
        try:
            _hp=heavy_atom_position_features(smi)
            hac_dist[i]=_hp.get("hp_min_dist_heavyZ34_to_core",np.nan)
            haa_dist[i]=_hp.get("hp_min_dist_heavyZ34_to_acceptor",np.nan)
        except Exception:
            pass
        spsig[i]=sym_pattern_sig(esig[i])
        pfp=pcfp=None
        if psmi in _pfpc: pfp,pcfp,_=_pfpc[psmi]
        scaff=psc[i] if psc[i] else SF.OT
        roles=_label_sites(mol,core,scaff)
        ctd=core_topo_desc(mol,core,roles)
        ctd_nd[i]=ctd["n_donor"]; ctd_na[i]=ctd["n_acceptor"]; ctd_sym[i]=ctd["sym_index"]
        ctd_csz[i]=ctd["core_size"]; ctd_pe[i]=ctd["n_perim_expand"]; ctd_ov[i]=ctd["n_overlap"]
        ctd_nB[i]=ctd.get("n_boron_in_core",0)
        ctd_rim[i]=ctd.get("is_rim_extended",False)
        ctd_cz[i]=ctd.get("n_Cz_pendants",0)
        ctd_dbhet[i]=ctd.get("n_DBhet_pendants",0)
        ctd_z4[i]=ctd.get("heavy_atom_z4sum",0.0)
        par_ctd=_pctd.get(psmi) if psmi else None
        nv=compute_novelty(wfp,cfp,cv,inchi,tc,sc,pfp,pcfp,esig[i],scaff,
                           seen_sigs=seen_sigs[-200:] if seen_sigs else None,
                           cand_ctd=ctd, parent_ctd=par_ctd)
        nov[i]=nv["novelty_score"]; out["nttw"][i]=nv["nearest_train_tanimoto_whole"]
        out["nttc"][i]=nv["nearest_train_tanimoto_core"]; out["nstw"][i]=nv["nearest_seed_tanimoto_whole"]
        out["nstc"][i]=nv["nearest_seed_tanimoto_core"]; out["ptw"][i]=nv["parent_tanimoto_whole"]
        out["ptc"][i]=nv["parent_tanimoto_core"]; out["stn"][i]=nv["subst_topo_nov"]
        out["spn"][i]=nv["sym_pattern_nov"]; out["ns"][i]=nv["novelty_score"]
        out["stdp"][i]=nv["subst_topo_dist_parent"]
        out["stdsf"][i]=nv["subst_topo_dist_seed_family"]  # REAL subst-topo distance
        out["stdsl"][i]=nv["subst_topo_dist_shortlist"]
        out["ctdsf"][i]=nv["core_topo_dist_seed_family"]
        out["ctn"][i]=nv["core_topo_nov"]
        seen_sigs.append(esig[i])
        ok1,p1_=_trust_parent(out["ptw"][i],out["ptc"][i],scaff,cv,
                              extrapolate=ad_extrapolate,
                              extrap_floor=ad_extrapolate_penalty); trp[i]=p1_ if ok1 else 0.0
        ok2,p2_=_trust_train(out["nttw"][i],out["nttc"][i],cv,
                             extrapolate=ad_extrapolate,
                             extrap_floor=ad_extrapolate_penalty); trt[i]=p2_ if ok2 else 0.0
        # Adaptive AD must not depend on an axis that is disabled outside the
        # local reliable domain. Use the two always-active energy targets for
        # adaptive scoring; preserve the legacy DeltaEST/T2-T1 summary for
        # legacy objectives. Both summaries are converted to eV below.
        ad_unc=(sd_[i]+ssg_[i])/2 if objective=="adaptive" else (sd_[i]+st_[i])/2
        ad[i]=adsc.score(Xs[i],wfp,cfp,cv,
                         ad_unc*_EV_FROM[energy_units])
        ad_t2t1[i]=t2_adsc.score(
            t2_Xs[i],wfp,cfp,cv,st_[i],
            unc_ref=t2_rel.get("unc_ref",1.0))
        ad_fosc[i]=fosc_adsc.score(
            fosc_Xs[i],wfp,cfp,cv,sf_[i],
            unc_ref=fosc_rel.get("unc_ref",1.0))
        if par_ctd:
            ctd_dist_par[i]=nv["core_topo_dist_parent"]
            da_shift=abs(ctd["n_donor"]-par_ctd["n_donor"])+abs(ctd["n_acceptor"]-par_ctd["n_acceptor"])
            if da_shift>2: trp[i]*=0.5
            elif da_shift>0: trp[i]*=0.85
    # ── v16.1 strict applicability-domain gate (applied HERE, before
    #    `final`/`val_pri` are formed) ──────────────────────────────────
    # Hard-reject candidates below ad_hard_threshold (trust_parent→0, so
    # the rank_cands `trust_parent>0` gate drops them) and halve
    # trust_parent in the soft band [ad_hard_threshold, ad_soft_threshold).
    # This MUST precede the score computation: the previous design ran the
    # equivalent logic in a post-hoc `apply_strict_ad_gate(dfs)` pass that
    # mutated trust_parent AFTER final_score was already computed, so the
    # soft penalty never influenced ranking (it only changed the reported
    # trust_parent column). Folding it in here makes the penalty real.
    ad_hard = ad < ad_hard_threshold
    ad_soft = (ad >= ad_hard_threshold) & (ad < ad_soft_threshold)
    if ad_extrapolate:
        # v23 extrapolation mode: keep out-of-domain candidates eligible instead
        # of zeroing trust. Truly reject only those below the no-support FLOOR
        # (nearest-neighbour distance so large the prediction is meaningless).
        # Candidates in [floor, hard) are flagged and steeply down-weighted so
        # the assembled multi-core / out-of-corpus designs surface with an
        # honest, lower rank rather than being silently discarded.
        ad_reject = ad < ad_extrapolate_floor
        ad_extrap = ad_hard & (~ad_reject)
        trp[ad_reject] = 0.0
        trp[ad_extrap] = trp[ad_extrap] * float(ad_extrapolate_penalty)
        trp[ad_soft] = trp[ad_soft] * 0.5
    else:
        ad_extrap = np.zeros_like(ad_hard, dtype=bool)
        trp[ad_hard] = 0.0
        trp[ad_soft] = trp[ad_soft] * 0.5
    # Scientific integrity gate: a failed enabled calculation must not be
    # promoted merely because median imputation produced a plausible feature
    # vector. Keep the row for auditing, but make it ineligible for ranking.
    trp[~descriptor_ok]=0.0
    # v23: refine nir red-shift high-risk with the ACTUAL applicability domain.
    # Any nir-mode row whose AD support is weak — AD_score below the hard
    # threshold OR AD_extrapolated=1 — is flagged high-risk extrapolation;
    # existing flags (set at generation for nir multi-core) are preserved (OR).
    for _i in range(n):
        if rs_mode[_i]=='nir' and (ad[_i]<ad_hard_threshold or bool(ad_extrap[_i])):
            if not rs_highrisk[_i]:
                rs_highrisk[_i]=1
                rs_notes_a[_i]=(rs_notes_a[_i]+";" if rs_notes_a[_i] else "")+"weak_AD_extrapolation"
        # v23 fix#3: steric-shielding gate. A LARGE red-shifted core that did NOT
        # receive any steric protection (spiro / chalcogen lock / bulky tBu) is a
        # planar-aggregation (ACQ / excimer) risk — flag it high-risk and note
        # the reason. The weight boost increases shielded candidates at the
        # POPULATION level; this gate guarantees the unshielded large red cores
        # that still slip through are at least surfaced. Pure annotation — the
        # candidate is NOT dropped. Applies to any red-shift-subtype product
        # (rs_subtype set, i.e. a red-shift mode is active).
        if (rs_subtype[_i] and ctd_csz[_i]>=_REDSHIFT_LARGE_CORE_ATOMS
                and not (has_spiro[_i] or has_clock[_i] or has_bulky[_i])):
            rs_highrisk[_i]=1
            if "large_red_core_without_steric_shield" not in rs_notes_a[_i]:
                rs_notes_a[_i]=(rs_notes_a[_i]+";" if rs_notes_a[_i] else
                                "")+"large_red_core_without_steric_shield"
    (t2_core_count,t2_known,t2_high_ad,t2_core_reliable,t2_axis_enabled)=(
        adaptive_target_axis_policy(
            murcko_keys,ad_t2t1,t2_rel.get("core_counts"),
            t2_rel.get("reliable_cores"),
            min_ad=adaptive_min_ad,min_core_train=adaptive_min_core_train))
    (fosc_core_count,fosc_known,fosc_high_ad,fosc_core_reliable,
     fosc_axis_enabled)=adaptive_target_axis_policy(
        murcko_keys,ad_fosc,fosc_rel.get("core_counts"),
        fosc_rel.get("reliable_cores"),
        min_ad=adaptive_min_ad,min_core_train=adaptive_min_core_train)
    murcko_train_count=np.maximum(t2_core_count,fosc_core_count)
    known_core=t2_known|fosc_known
    high_ad=t2_high_ad|fosc_high_ad
    optional_axes_enabled=t2_axis_enabled|fosc_axis_enabled
    # Diagnostic FoMs use the same signed-gap regime contract as acquisition.
    log_fom=tadf_figure_of_merit(
        md,ms1,ms2,mf,dEST_unit=energy_units,soc_unit=soc_units,
        include_soc=True,allow_inverted=allow_inverted_singlet,
        gap_max_eV=gap_max_eV)
    # v20.1: predictable-axes FoM actually OPTIMISED under --objective dEST_fOSC
    # (log10(fOSC) − 2·log10(ΔE_ST); SOC excluded). Reported alongside the full
    # `log_TADF_FoM` so the CSV shows both "what was ranked on" and "the full
    # physics FoM if SOC were trustworthy".
    log_fom_pred=tadf_figure_of_merit(
        md,ms1,ms2,mf,dEST_unit=energy_units,soc_unit=soc_units,
        include_soc=False,allow_inverted=allow_inverted_singlet,
        gap_max_eV=gap_max_eV)
    # INTEGRATED FINAL SCORE
    # Magic exponents below are empirically tuned; ranking is sensitive
    # to all six (Spearman ρ vs the reference ranking drops below 0.7
    # under independent ±50% perturbations to ANY single exponent —
    # measured in the v17 review test ITEM 12). They are NOT calibrated
    # against held-out experimental TADF rate data; expect 1-2 rank
    # positions of jitter from this source. If you re-tune, retain the
    # ablation columns `score_no_novelty` / `score_no_trust` below so
    # the relative impact of each factor remains auditable.
    nov_boost=1.0+0.15*np.clip(nov,0,0.7)
    # v20.1 (Option 1): under dEST_fOSC the SOC feasibility gates p1,p2 are
    # DROPPED — they are P(SOC>min) from the OOF-R²≤0 SOC regression, so gating
    # on them would re-inject the same un-trustworthy SOC into the rank. SOC is
    # neither optimised nor gated; it is reported (pred_*/unc_* and the
    # base-rate-corrected score_large_* screening estimates) for the external DFT step.
    # The T2-T1 (pt) and fOSC (pf) gates are kept.
    if objective=="adaptive":
        # Candidate-specific reliability policy:
        #   always: DeltaEST EI, DeltaEST regime, singlet-energy window
        #   target-specific reliable local domain only: fOSC/T2-T1 constraints
        # For all other rows the optional factors are exactly neutral, avoiding
        # optimisation pressure from targets that do not transfer reliably.
        dest_lower=(-dest_max_u if allow_inverted_singlet else 0.0)
        p_adaptive_joint=adaptive_joint_feasibility_probability(
            md,sd_,mt,st_,mf,sf_,msg,ssg_,
            t2_axis_enabled,fosc_axis_enabled,
            dest_lower,dest_max_u,t2t1_constraint_u,FOSC_MIN,
            singlet_min_u,singlet_max_u,
            residual_cov=residual_cov,
            residual_cov_order=residual_cov_order,
            n_mc=int(adaptive_joint_mc_samples))
        cei,pt_applied,pf_applied=adaptive_constraint_ei(
            ei,pf_dest,p_singlet,t2_axis_enabled,fosc_axis_enabled,pt,pf,
            joint_feasibility=p_adaptive_joint)
    elif objective=="dEST_fOSC":
        p_adaptive_joint=np.full(n,np.nan)
        pt_applied=pt
        pf_applied=pf
        cei=ei*pt*pf*pf_dest
    else:
        p_adaptive_joint=np.full(n,np.nan)
        pt_applied=pt
        pf_applied=pf
        cei=ei*pt*p1*p2*pf*pf_dest
    final=(cei**0.6 * mrq**0.2 * ad**0.15 * trp**0.3 * trt**0.2 * nov_boost**0.1)
    fmax=final.max()
    if fmax>0: final/=fmax
    # Ablation columns (Part 5)
    final_no_nov=(cei**0.6 * mrq**0.2 * ad**0.15 * trp**0.3 * trt**0.2)
    fn=final_no_nov.max(); final_no_nov=final_no_nov/fn if fn>0 else final_no_nov
    final_no_trust=(cei**0.6 * mrq**0.2 * ad**0.15 * nov_boost**0.1)
    fn=final_no_trust.max(); final_no_trust=final_no_trust/fn if fn>0 else final_no_trust
    # Validation priority
    val_pri=(final**0.5 * np.clip(nov,0.01,1.0)**0.3 *
             np.clip(trp,0.01,1.0)**0.2 * np.clip(ad,0.01,1.0)**0.2)
    vmax=val_pri.max()
    if vmax>0: val_pri/=vmax
    log.info("  Done in %.1fs",time.time()-t0)
    return pd.DataFrame({
        "pred_DeltaEST":md,"unc_DeltaEST":sd_,"pred_T2_T1":mt,"unc_T2_T1":st_,
        # v23: raw vs post-hoc-OOF-calibrated T2-T1 mean/σ (cal==raw when the
        # --calibrate_t2t1_mean calibrator is absent). pred_T2_T1/unc_T2_T1
        # mirror whichever is in effect for ranking (calibrated iff enabled).
        "T2-T1_raw":t2t1_raw,"T2-T1_cal":t2t1_cal,
        "T2-T1_sigma_raw":t2t1_sig_raw,"T2-T1_sigma_cal":t2t1_sig_cal,
        "pred_T1S1_SOC":ms1,"unc_T1S1_SOC":ss1,"pred_T2S1_SOC":ms2,"unc_T2S1_SOC":ss2,
        # Stage-1 base-rate-corrected screening estimate that SOC >
        # active_threshold ("large SOC"). Screening-useful (AUC≈0.7) where
        # the regression value is not.
        "score_large_T1S1_SOC":score_large_soc1,"score_large_T2S1_SOC":score_large_soc2,
        "pred_OscStr":mf,"unc_OscStr":sf_,"pred_Singlets":msg,"unc_Singlets":ssg_,
        # v23: raw vs post-hoc-OOF-calibrated OscStr mean/σ (cal==raw when the
        # --calibrate_oscstr_mean calibrator is absent). pred_OscStr/unc_OscStr
        # mirror whichever is in effect for ranking (calibrated iff enabled).
        "OscStr_raw":osc_raw,"OscStr_cal":osc_cal,
        "OscStr_sigma_raw":osc_sig_raw,"OscStr_sigma_cal":osc_sig_cal,
        "MR_quality":mrq,"novelty_score":out["ns"],
        "subst_topo_novelty":out["stn"],"core_topo_novelty":out["ctn"],
        "sym_pattern_novelty":out["spn"],"AD_score":ad,
        "trust_parent":trp,"trust_train":trt,
        "nearest_train_tanimoto_whole":out["nttw"],"nearest_train_tanimoto_core":out["nttc"],
        "nearest_seed_tanimoto_whole":out["nstw"],"nearest_seed_tanimoto_core":out["nstc"],
        "parent_tanimoto_whole":out["ptw"],"parent_tanimoto_core":out["ptc"],
        "core_fp_valid":cfv_arr,"core_invalid_risk":cir,
        "core_n_donor":ctd_nd,"core_n_acceptor":ctd_na,"core_sym_index":ctd_sym,
        "core_size":ctd_csz,"core_n_perim_expand":ctd_pe,"core_n_overlap":ctd_ov,
        # v14: pattern-derived structural annotations
        "core_n_boron":ctd_nB,
        "core_is_rim_extended":ctd_rim,
        "n_Cz_pendants":ctd_cz,
        "n_DBhet_pendants":ctd_dbhet,
        "heavy_atom_z4sum":ctd_z4,
        "core_topology_distance_to_parent":ctd_dist_par,
        "core_topology_distance_to_seed_family":out["ctdsf"],
        "subst_topo_dist_parent":out["stdp"],
        "subst_topo_dist_seed_family":out["stdsf"],
        "subst_topo_dist_shortlist":out["stdsl"],
        "parent_seed_smiles":ps,"parent_scaffold_type":psc,
        "candidate_scaffold_type":cand_scaff,
        "murcko_core_key":murcko_keys,
        "murcko_core_train_count":murcko_train_count,
        "known_core":known_core.astype(int),
        "high_AD":high_ad.astype(int),
        "optional_axes_enabled":optional_axes_enabled.astype(int),
        "T2T1_axis_AD":ad_t2t1,
        "fOSC_axis_AD":ad_fosc,
        "T2T1_core_train_count":t2_core_count,
        "fOSC_core_train_count":fosc_core_count,
        "T2T1_core_reliable":t2_core_reliable.astype(int),
        "fOSC_core_reliable":fosc_core_reliable.astype(int),
        "T2T1_axis_enabled":t2_axis_enabled.astype(int),
        "fOSC_axis_enabled":fosc_axis_enabled.astype(int),
        "adaptive_objective_mode":[
            ("DeltaEST+Singlet+T2-T1+fOSC" if t and f else
             "DeltaEST+Singlet+T2-T1" if t else
             "DeltaEST+Singlet+fOSC" if f else
             "DeltaEST+Singlet")
            for t,f in zip(t2_axis_enabled,fosc_axis_enabled)],
        "subst_topo_sig":esig,"sym_pattern_sig":spsig,
        "edit_depth":edep,"mutation_family":mfam,
        # v22: MR-core topology-operator provenance + structural counts.
        "new_edit_family":new_fam,"mr_topology_operator":mr_topo,
        "annulation_edge":ann_edge,
        "n_B_after":nB_after,"n_O_after":nO_after,"n_carbonyl_after":ncarb_after,
        # v22 Phase 2: chalcogen counts, lock flags, heavy-atom distances.
        "n_S_after":nS_after,"n_Se_after":nSe_after,
        "has_spiro_lock":has_spiro,"has_chalcogen_lock":has_clock,
        "chalcogen_lock_element":clock_el,
        "heavy_atom_core_distance":hac_dist,
        "heavy_atom_acceptor_distance":haa_dist,
        "log_TADF_FoM":log_fom,
        "log_FoM_predictable":log_fom_pred,
        "EI_acquisition":ei,
        # v20.2 review fix: surface the per-candidate feasibility factors that
        # multiply into cei, so an infeasible-candidate report can point at the
        # binding constraint (and downstream analysis can audit gate selectivity).
        # p_T2T1 = P(T2-T1 < T2_T1_CONSTRAINT); p_fOSC = P(fOSC > FOSC_MIN);
        # p_dEST_feas = P(ΔE_ST in regime window — see --allow_inverted_singlet);
        # p_SOC1 / p_SOC2 = P(SOC > SOC_MIN) (not applied for adaptive/dEST_fOSC).
        "p_T2T1":pt, "p_fOSC":pf, "p_Singlet_window":p_singlet,
        "p_T2T1_applied":pt_applied, "p_fOSC_applied":pf_applied,
        "p_adaptive_joint":(
            p_adaptive_joint if p_adaptive_joint is not None
            else np.full(n,np.nan)),
        "adaptive_feasibility_method":(
            "correlated_joint_mc" if
            (objective=="adaptive" and p_adaptive_joint is not None) else
            "independent_marginal_product" if objective=="adaptive" else
            "not_adaptive"),
        "p_dEST_feas":pf_dest,
        "p_SOC1":p1, "p_SOC2":p2, "cei":cei,
        "final_score":final,"score_no_novelty":final_no_nov,
        "score_no_trust":final_no_trust,
        "validation_priority_score":val_pri,
        "AD_hard_rejected":ad_hard.astype(int),
        "AD_extrapolated":ad_extrap.astype(int),
        "redshift_subtype":rs_subtype,
        "redshift_mode":rs_mode,
        "redshift_high_risk":rs_highrisk.astype(int),
        "redshift_notes":rs_notes_a,
        "descriptor_blocks_ok":descriptor_ok.astype(int),
        "descriptor_integrity_rejected":(~descriptor_ok).astype(int),
        "descriptor_failure_count":descriptor_failure_count,
        "descriptor_failed_blocks":descriptor_failed_blocks,
        "descriptor_min_real_fraction":descriptor_min_real_fraction,
        "conformal_family_supported":conformal_family_supported.astype(int),
        "conformal_required_targets":";".join(conformal_required),
        "conformal_interval_scope":np.where(
            conformal_family_supported,
            "family_marginal_diagnostic_no_postselection_guarantee",
            ("global_marginal_fallback_no_postselection_guarantee"
             if kappa else "uncalibrated")),
    })

# ═══════════════════════════════════════════════════════════════════
#  Infeasibility diagnostics (review #1): when no candidate is rankable, say
#  WHY — name the binding feasibility gate instead of writing silent-empty CSVs.
# ═══════════════════════════════════════════════════════════════════
def _objective_feasibility_cols(objective):
    """The feasibility-probability columns actually applied for an objective."""
    if objective == "adaptive":
        return ("p_T2T1_applied", "p_fOSC_applied", "p_Singlet_window", "p_dEST_feas")
    if objective == "dEST_fOSC":
        return ("p_T2T1", "p_fOSC", "p_dEST_feas")
    return ("p_T2T1", "p_fOSC", "p_dEST_feas", "p_SOC1", "p_SOC2")


def write_infeasible_report(df, output_dir, objective,
                            filename="infeasible_candidates.csv"):
    """Write per-candidate predictions + applied feasibility factors + the
    per-row binding (smallest) factor. Returns (path, n_rows, gate_max) where
    gate_max[col] is the MAX of each gate across candidates — a gate whose max
    is ~0 is excluding (nearly) every candidate."""
    feas_cols = [c for c in _objective_feasibility_cols(objective) if c in df.columns]
    diag_cols = (["smiles", "parent_seed_smiles", "parent_scaffold_type",
                  "pred_DeltaEST", "unc_DeltaEST", "pred_T2_T1", "unc_T2_T1",
                  "pred_Singlets", "unc_Singlets", "pred_OscStr", "unc_OscStr",
                  "pred_T1S1_SOC", "unc_T1S1_SOC", "pred_T2S1_SOC", "unc_T2S1_SOC"]
                 + feas_cols
                 + ["cei", "EI_acquisition", "AD_score", "AD_hard_rejected",
                    "trust_parent", "trust_train", "final_score"])
    diag_cols = [c for c in diag_cols if c in df.columns]
    out = df[diag_cols].copy()
    if feas_cols:
        Fa = df[feas_cols].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            Fa_safe = np.where(np.isfinite(Fa), Fa, np.inf)
        bind = np.argmin(Fa_safe, axis=1)
        out["binding_constraint"] = [feas_cols[i] for i in bind]
        out["binding_value"] = Fa[np.arange(len(Fa)), bind]
    sort_cols = [c for c in ("cei", "binding_value") if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, ascending=False)
    path = os.path.join(output_dir, filename)
    out.to_csv(path, index=False)
    gate_max = {}
    for c in feas_cols:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        gate_max[c] = float(v.max()) if v.size else 0.0
    return path, len(out), gate_max


def diagnose_rank_filters(df, energy_units, objective, singlet_min_eV,
                          singlet_max_eV, allow_inverted_singlet, gap_max_eV):
    """Per-filter pass counts for the rank_cands STRICT property filter, sorted
    fewest-first so the binding (0-pass) constraint is obvious when ranking is
    empty. Returns [(filter_name, n_pass, n_total), ...]."""
    n = len(df)
    ev = _EV_FROM[energy_units]
    unc_u = UNCERTAINTY_THRESHOLD / ev
    t2_u = T2_T1_CONSTRAINT / ev
    dest_c_u = DEST_CONSTRAINT / ev
    gap_u = float(gap_max_eV) / ev
    smin = float(singlet_min_eV) / ev
    smax = float(singlet_max_eV) / ev
    pd_ = pd.to_numeric(df["pred_DeltaEST"], errors="coerce")
    checks = [("unc_DeltaEST < %.3g" % unc_u, int((df["unc_DeltaEST"] < unc_u).sum()))]
    if allow_inverted_singlet:
        checks.append(("|dEST| <= gap_max (%.3g)" % gap_u, int((pd_.abs() <= gap_u).sum())))
    else:
        checks.append(("0 <= dEST <= gap_max (%.3g)" % gap_u,
                       int(((pd_ >= 0) & (pd_ <= gap_u)).sum())))
        checks.append(("dEST < DEST_CONSTRAINT (%.3g)" % dest_c_u,
                       int(((pd_ >= 0) & (pd_ < dest_c_u)).sum())))
    checks.append(("0 <= T2-T1 < %.3g" % t2_u,
                   int(((df["pred_T2_T1"] >= 0) & (df["pred_T2_T1"] < t2_u)).sum())))
    if objective == "adaptive" and "pred_Singlets" in df.columns:
        psg = pd.to_numeric(df["pred_Singlets"], errors="coerce")
        checks.append(("Singlets in [%.2f, %.2f] eV" % (smin, smax),
                       int(((psg >= smin) & (psg <= smax)).sum())))
    checks.append(("trust_parent > 0", int((df["trust_parent"] > 0).sum())))
    checks.append(("trust_train > 0", int((df["trust_train"] > 0).sum())))
    if "AD_hard_rejected" in df.columns:
        checks.append(("NOT AD_hard_rejected", int((df["AD_hard_rejected"] != 1).sum())))
    checks.sort(key=lambda x: x[1])
    return [(name, npass, n) for name, npass in checks]


# ═══════════════════════════════════════════════════════════════════
#  PART 1: RANKING BY INTEGRATED SCORE
# ═══════════════════════════════════════════════════════════════════
def rank_cands(df, energy_units="eV", objective="dEST",
               singlet_min_eV=SINGLET_MIN_EV, singlet_max_eV=SINGLET_MAX_EV,
               allow_inverted_singlet=False, gap_max_eV=DEST_GAP_MAX_EV):
    # pred_*/unc_* columns are in the user-declared training-data units;
    # the constraint constants are in internal units (eV for energy gaps,
    # cm⁻¹ for SOC). Convert each threshold INTO the user's units so the
    # ranking filter is invariant to the --energy_units / --soc_units flags.
    unc_dest_u        = UNCERTAINTY_THRESHOLD / _EV_FROM[energy_units]
    t2t1_constraint_u = T2_T1_CONSTRAINT      / _EV_FROM[energy_units]
    dest_constraint_u = DEST_CONSTRAINT       / _EV_FROM[energy_units]
    gap_max_u         = float(gap_max_eV)      / _EV_FROM[energy_units]
    pred_dest=df["pred_DeltaEST"]
    if allow_inverted_singlet:
        dest_physical_ok=pred_dest.abs()<=gap_max_u
        dest_strict_ok=pred_dest.abs()<dest_constraint_u
    else:
        dest_physical_ok=(pred_dest>=0.0)&(pred_dest<=gap_max_u)
        dest_strict_ok=(pred_dest>=0.0)&(pred_dest<dest_constraint_u)
    # Under the adaptive objective, T2-T1 is a strict property filter only for
    # rows where that optional axis was enabled. Singlet energy remains a
    # universal strict filter for adaptive rows. Legacy output tables do not
    # carry optional_axes_enabled and preserve their historical filters.
    if objective=="adaptive" and "optional_axes_enabled" in df.columns:
        t2_enabled=(df["T2T1_axis_enabled"].astype(bool)
                    if "T2T1_axis_enabled" in df.columns
                    else df["optional_axes_enabled"].astype(bool))
        t2_physical_ok=(~t2_enabled)|(df["pred_T2_T1"]>=0.0)
        t2_ok=(~t2_enabled)|((df["pred_T2_T1"]>=0.0)&
                              (df["pred_T2_T1"]<t2t1_constraint_u))
        singlet_min_u=float(singlet_min_eV)/_EV_FROM[energy_units]
        singlet_max_u=float(singlet_max_eV)/_EV_FROM[energy_units]
        singlet_ok=((df["pred_Singlets"]>=singlet_min_u)&
                    (df["pred_Singlets"]<=singlet_max_u))
    else:
        t2_physical_ok=df["pred_T2_T1"]>=0.0
        t2_ok=t2_physical_ok&(df["pred_T2_T1"]<t2t1_constraint_u)
        singlet_ok=np.ones(len(df),dtype=bool)
    df_f=df[(df["unc_DeltaEST"]<unc_dest_u)&
            t2_ok&singlet_ok&
            dest_physical_ok&dest_strict_ok&
            (df["trust_parent"]>0)&(df["trust_train"]>0)].copy()
    df_f["ranking_filter_level"]="strict"
    if len(df_f)==0:
        # Relax only the PROPERTY filters (uncertainty / gap constraints).
        # The trust and AD gates are integrity gates, not preferences:
        # relaxing them (as the old fallback did — it kept only the σ
        # filter) let hard-AD-rejected / parent-untrusted candidates
        # re-enter ranked_candidates.csv, contradicting the metadata that
        # flags them as out-of-domain. Those gates stay enforced here.
        log.warning("  Relaxing property filters (trust/AD gates preserved)")
        relaxed=((df["unc_DeltaEST"]<unc_dest_u*3)&
                  dest_physical_ok&t2_physical_ok&
                  (df["trust_parent"]>0)&(df["trust_train"]>0))
        if objective=="adaptive":
            # Singlet energy is an always-active design axis, not an optional
            # property filter, so retain its window even in the fallback.
            relaxed=relaxed&singlet_ok
        if "AD_hard_rejected" in df.columns:
            relaxed=relaxed&(df["AD_hard_rejected"]!=1)
        df_f=df[relaxed].copy()
        df_f["ranking_filter_level"]="relaxed_property_filters_AD_preserved"
    df_f.sort_values("final_score",ascending=False,inplace=True)
    df_f.reset_index(drop=True,inplace=True); df_f.index.name="Rank"; df_f.index+=1
    return df_f

# ═══════════════════════════════════════════════════════════════════
#  PART 9: PARENT-AWARE FAMILY-AWARE DIVERSITY
# ═══════════════════════════════════════════════════════════════════
def div_select(df,top_n=50,lam=0.3,ww=0.35,wc=0.20,we=0.15,wp=0.15,wct=0.15,
               max_per_parent=10,max_per_family=30):
    """Multi-view diversity with core-topology distance.

    v17 bug fix: the per-parent and per-family caps are now respected
    even when len(df) ≤ top_n. v16 took an early-return path that
    set every candidate to `diversity_selected=True`, silently
    bypassing the user-supplied caps and allowing concentrated parents
    or families to dominate the shortlist (verified in v17 review
    test C-14).
    """
    if len(df)<=top_n:
        # Apply caps even when the full pool would otherwise be selected.
        df=df.copy()
        df["diversity_selected"]=False
        if "parent_seed_smiles" in df.columns and "parent_scaffold_type" in df.columns:
            par_count=Counter(); fam_count=Counter()
            sort_col="final_score" if "final_score" in df.columns else df.columns[0]
            order=df.sort_values(sort_col, ascending=False).index
            for idx in order:
                p=df.at[idx,"parent_seed_smiles"]; f=df.at[idx,"parent_scaffold_type"]
                if par_count[p]>=max_per_parent or fam_count[f]>=max_per_family:
                    continue
                df.at[idx,"diversity_selected"]=True
                par_count[p]+=1; fam_count[f]+=1
        else:
            df["diversity_selected"]=True
        return df
    log.info("  Diversity: %d→%d (λ=%.2f)",len(df),top_n,lam)
    fps=[]; cfps=[]; ctds=[]
    for _,row in df.iterrows():
        m=MolFromSmiles(row["smiles"])
        fps.append(_mfp(m) if m else None)
        if m:
            c=_get_core(m); cf,_=_cfp(m,c); cfps.append(cf)
            rl=_label_sites(m,c); ctds.append(core_topo_desc(m,c,rl))
        else: cfps.append(None); ctds.append(None)
    esigs=df["subst_topo_sig"].tolist()
    pcols=["pred_DeltaEST","pred_T2_T1","pred_OscStr"]
    pvals=df[pcols].values.astype(float)
    pmn=pvals.min(0); pmx=pvals.max(0); prng=np.maximum(pmx-pmn,1e-12)
    pnorm=(pvals-pmn)/prng
    parents=df["parent_seed_smiles"].tolist()
    families=df["parent_scaffold_type"].tolist()

    quality=df["final_score"].values; quality=quality/max(quality.max(),1e-12)
    selected=[0]; remaining=set(range(1,len(df)))
    par_count=Counter({parents[0]:1}); fam_count=Counter({families[0]:1})
    for _ in range(top_n-1):
        if not remaining: break
        best_i,best_s=-1,-1.0
        for ci in remaining:
            if fps[ci] is None: continue
            if par_count.get(parents[ci],0)>=max_per_parent: continue
            if fam_count.get(families[ci],0)>=max_per_family: continue
            min_d=1.0
            for si in selected:
                if fps[si] is None: continue
                dw=1.0-DataStructs.TanimotoSimilarity(fps[ci],fps[si])
                dc=1.0-(DataStructs.TanimotoSimilarity(cfps[ci],cfps[si]) if cfps[ci] and cfps[si] else 0.0)
                de=subst_topo_novelty(esigs[ci],esigs[si])
                dprop=np.linalg.norm(pnorm[ci]-pnorm[si])/(len(pcols)**0.5)
                dct=core_topo_distance(ctds[ci],ctds[si]) if (ctds[ci] and ctds[si]) else 0.0
                dt=ww*dw+wc*dc+we*de+wp*dprop+wct*dct
                min_d=min(min_d,dt)
            sc=(1.0-lam)*quality[ci]+lam*min_d
            if sc>best_s: best_s=sc; best_i=ci
        if best_i<0: break
        selected.append(best_i); remaining.discard(best_i)
        par_count[parents[best_i]]+=1; fam_count[families[best_i]]+=1
    df["diversity_selected"]=False
    for si in selected: df.iloc[si,df.columns.get_loc("diversity_selected")]=True
    return df

# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════
def _cgroup_cpu_limit():
    """Return the effective CPU quota imposed by cgroups (containers,
    Slurm, k8s), or None if unbounded / not in a cgroup.

    Checks cgroups v2 (`/sys/fs/cgroup/cpu.max`, single file with
    "<quota> <period>") and falls back to cgroups v1
    (`cpu.cfs_quota_us` + `cpu.cfs_period_us`). Both express the limit
    in microseconds per period; effective CPU count = quota / period.
    """
    # cgroups v2
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            parts = fh.read().split()
        if len(parts) >= 2 and parts[0] != "max":
            q = int(parts[0]); p = int(parts[1])
            if q > 0 and p > 0:
                return max(1, q // p)
    except Exception:
        pass
    # cgroups v1
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fh:
            q = int(fh.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fh:
            p = int(fh.read().strip())
        if q > 0 and p > 0:
            return max(1, q // p)
    except Exception:
        pass
    return None

def _pc():
    """Effective process CPU count.

    Order:
      1. cgroup CPU quota (containers, Slurm, k8s) — when set, return
         the smaller of (physical core count, quota).
      2. psutil physical-core count.
      3. /proc/cpuinfo physical-id / core-id parsing.
      4. mp.cpu_count() fallback.
    """
    base = None
    try:
        import psutil
        base = psutil.cpu_count(logical=False) or mp.cpu_count()
    except Exception:
        try:
            with open("/proc/cpuinfo") as f:
                cs=set(); p=c=None
                for l in f:
                    if l.startswith("physical id"): p=l.split(":")[1].strip()
                    elif l.startswith("core id"): c=l.split(":")[1].strip()
                    elif l.strip()=="" and p: cs.add((p,c)); p=c=None
                base = len(cs) if cs else mp.cpu_count()
        except Exception:
            base = mp.cpu_count()
    quota = _cgroup_cpu_limit()
    if quota is not None and quota < base:
        return quota
    return base

def main():
    global MAX_WHOLE_SIM_TRAIN,MIN_CORE_SIM_TRAIN,MIN_CORE_SIM_PARENT
    global BAND_TRAIN_WHOLE_CTR,BAND_PARENT_CORE_CTR
    global HEAVY_ATOM_RANGE   # v22: tunable via --min/--max_heavy_atoms
    global GP_ALPHA_DEFAULT   # v20 (a): set from --gp_alpha after parse
    global _DESC_SUCCESS_WARN  # v20.1: set from --min_descriptor_success
    ap=argparse.ArgumentParser(description="MR-TADF Pipeline v21 — adaptive reliability-gated inverse design")
    ap.add_argument("--data",default="updated_data.xlsx")
    ap.add_argument("--target",default="target5.xlsx")
    ap.add_argument("--seed_file",default=None,help="Separate seed SMILES file (.txt or .xlsx)")
    ap.add_argument("--benchmark_file",default=None,help="External benchmark SMILES for validation")
    ap.add_argument("--n_candidates",type=int,default=10000)
    ap.add_argument("--n_workers",type=int,default=0)
    ap.add_argument("--attempts_per_worker",type=int,default=500_000)
    ap.add_argument("--n_ensemble",type=int,default=20)
    ap.add_argument("--output",default="results")
    ap.add_argument("--model_cache",default=None,
                    help="v23: directory to cache the expensive leave-family-out "
                         "+ Murcko-core CV diagnostics. On a later run with the SAME "
                         "data and SAME model-defining options, the CV is loaded "
                         "instead of recomputed — so sweeping GENERATION/RANKING "
                         "options (n_candidates, novelty_mode, objective, singlet "
                         "window, diversity, ...) skips the ~minutes-to-hours CV. "
                         "Auto-keyed on data-file content + model-defining options, "
                         "so any model-relevant change recomputes (never stale). "
                         "Model fits + conformal κ are always refit (fast).")
    ap.add_argument("--refresh_model_cache",action="store_true",
                    help="v23: ignore any existing --model_cache entry, recompute "
                         "the CV diagnostics, and overwrite the cache (use after "
                         "changing training/CV code that the auto-key cannot see).")
    ap.add_argument("--exploratory",action="store_true")
    ap.add_argument("--max_train_threads",type=int,default=0)
    ap.add_argument("--min_core_sim_parent",type=float,default=MIN_CORE_SIM_PARENT)
    ap.add_argument("--min_core_sim_train",type=float,default=MIN_CORE_SIM_TRAIN)
    ap.add_argument("--max_whole_sim_train",type=float,default=MAX_WHOLE_SIM_TRAIN)
    # v22: heavy-atom bounds for the hard filter (default cap raised to 100).
    # Raise --max_heavy_atoms (e.g. 120) to admit ring-adding topology edits on
    # large fused seeds; lower it to keep products small/synthesisable.
    ap.add_argument("--min_heavy_atoms",type=int,default=HEAVY_ATOM_RANGE[0],
                    help="Min heavy atoms for a candidate to pass the hard filter (default %(default)s).")
    ap.add_argument("--max_heavy_atoms",type=int,default=HEAVY_ATOM_RANGE[1],
                    help="Max heavy atoms for a candidate to pass the hard filter (default %(default)s).")
    ap.add_argument("--diversity_lambda",type=float,default=0.3)
    ap.add_argument("--top_diverse_n",type=int,default=50)
    ap.add_argument("--max_per_parent",type=int,default=10)
    ap.add_argument("--max_per_scaffold_family",type=int,default=30)
    ap.add_argument("--enable_bulky",action="store_true")
    ap.add_argument("--enable_diaza",action="store_true")
    ap.add_argument("--enable_annulation",action="store_true",
                    help="Activate the real benzannulation operator (v13: implemented).")
    ap.add_argument("--enable_core_assembly",action="store_true",
                    help="v23: activate the fused-core assembly operator. Assembles "
                         "multi-MR-core oligomers/ladders from a seed core (the "
                         "m-/pm-/CzB10-Mes-coreN class) via biaryl link, added-bridge "
                         "fusion, or direct ortho-fused ladders. Products are large "
                         "(2-N x seed heavy atoms) and out-of-corpus, so pair with a "
                         "raised --max_heavy_atoms and --ad_extrapolate.")
    ap.add_argument("--core_assembly_max_units",type=int,default=3,
                    help="v23: max number of seed copies fused into one ladder by the "
                         "fused_direct mode of --enable_core_assembly (each attempt "
                         "picks 2..this). 2 = dimers only; raise for longer ladders "
                         "(needs --max_heavy_atoms headroom: ~units x seed heavy).")
    ap.add_argument("--redshift_mode",choices=list(_REDSHIFT_MODES),default="off",
                    help="v23: red/deep-red/NIR red-shift awareness for the EXISTING "
                         "topology operators (multi_boron_fusion, direct_double_"
                         "borylation, core_assembly, carbonyl_MR_annulation, "
                         "QAO_DiKTa_extension, BON_fused_extension, rim_BON, spiro_"
                         "lock, spirofluorene_fusion, sulfur_lock, chalcogen_lock). "
                         "'off' (default) preserves existing behaviour exactly. A "
                         "mode adds a redshift_subtype tag, caps core_assembly to "
                         "2 (red), 3 (deep_red/nir) fused cores, flags nir multi-core "
                         "as high-risk, and boosts steric-shielding operators. Does "
                         "NOT rename any operator (mut_family is unchanged).")
    ap.add_argument("--enable_redshift_operators",action="store_true",
                    help="v23: activate the three non-metal RED-SHIFT MR-core "
                         "operators — core_shell_boron_insertion (donor-rich B/N "
                         "shell around a core boron), rigid_fused_donor_extension "
                         "(carbazole/acridine/phenazine fused, not pendant), and "
                         "N_PAH_red_core_fusion (boron-free indolocarbazole / N-PAH "
                         "red cores). All fuse rigid non-metal fragments onto "
                         "perimeter edges; products are larger than the seed, so "
                         "pair with a raised --max_heavy_atoms (and --ad_extrapolate "
                         "for the N-PAH/out-of-corpus cores).")
    ap.add_argument("--enable_nir_ops",action="store_true",
                    help="v23 Phase 4: activate the HIGH-RISK NIR exploration "
                         "operators controlled_MR_CT_NIR_bridge / "
                         "BNB_three_center_insertion / clar_sextet_anthracene_core_"
                         "swap. They deliberately lower S1 toward NIR while keeping "
                         "MR character as far as possible. All products are flagged "
                         "redshift_high_risk=1 and are PROPOSAL-LEVEL ONLY — they "
                         "require external TD-DFT validation (the surrogate is well "
                         "outside its applicability domain here).")
    ap.add_argument("--experimental_nir_ops",action="store_true",
                    help="v23 Phase 4 (EXPERIMENTAL): additionally enable "
                         "antiaromatic_four_member_ring_perturbation (needs "
                         "--enable_nir_ops too). Off by default. Antiaromatic 4-ring "
                         "fusion is aggressive and strictly proposal-level / TD-DFT.")
    ap.add_argument("--qc_results_file",default=None,
                    help="CSV with QC results to merge (must have 'smiles' column)")
    ap.add_argument("--novelty_mode",choices=["conservative","balanced","exploratory"],default="balanced")
    # ── v13 NEW FLAGS ───────────────────────────────────────────────
    ap.add_argument("--objective",choices=["adaptive","dEST","TADF_FoM","dEST_fOSC"],
                    default="adaptive",
                    help="Acquisition objective. 'adaptive' (default): always minimise "
                         "DeltaEST and enforce the singlet-energy window; enable fOSC "
                         "and T2-T1 constraint optimisation independently only when "
                         "target-labelled exact-core, target-specific AD, and held-out-"
                         "core reliability evidence agree. 'dEST_fOSC' (legacy v20.1): rank "
                         "on the PREDICTABLE axes only — maximise fOSC, minimise "
                         "ΔE_ST  [log10(fOSC) − 2·log10(ΔE_ST)] — with SOC DEFERRED "
                         "to external DFT validation (its leave-family-out OOF R² ≤ 0 "
                         "on this corpus, so optimising its squared magnitude injects "
                         "noise; SOC pred + base-rate-corrected large-SOC screening "
                         "scores are still reported per "
                         "candidate). 'TADF_FoM': full physics FoM incl. SOC² "
                         "(legacy; trustworthy only where SOC is predictable). "
                         "'dEST': single-target ΔE_ST minimisation EI (legacy).")
    ap.add_argument("--singlet_min_eV",type=float,default=SINGLET_MIN_EV,
                    help="Lower edge of the singlet-energy target window in eV. "
                         "Always applied under --objective adaptive.")
    ap.add_argument("--singlet_max_eV",type=float,default=SINGLET_MAX_EV,
                    help="Upper edge of the singlet-energy target window in eV. "
                         "Always applied under --objective adaptive.")
    ap.add_argument("--adaptive_min_ad",type=float,default=ADAPTIVE_MIN_AD,
                    help="Minimum AD_score required before adaptive optimisation "
                         "may use fOSC and T2-T1. DeltaEST and singlet energy remain "
                         "active below this threshold.")
    ap.add_argument("--adaptive_min_core_train",type=int,
                    default=ADAPTIVE_MIN_CORE_TRAIN,
                    help="Minimum number of exact-Murcko-core training rows required "
                         "before adaptive optimisation may use fOSC and T2-T1.")
    ap.add_argument("--adaptive_min_axis_oof_r2",type=float,default=0.0,
                    help="Minimum strict leave-one-Murcko-core-out pooled R2 "
                         "required before an optional target axis can influence "
                         "adaptive ranking. Applied separately to fOSC and T2-T1.")
    ap.add_argument("--adaptive_max_core_mae_factor",type=float,default=1.5,
                    help="Maximum held-out exact-core MAE as a multiple of that "
                         "target's pooled strict-core OOF MAE. Optional axes are "
                         "enabled only for cores meeting this target-specific "
                         "reliability test.")
    ap.add_argument("--adaptive_min_core_eval",type=int,default=2,
                    help="Minimum target-labelled rows in a held-out exact-core "
                         "fold before that core can be considered locally reliable "
                         "for an optional adaptive axis.")
    # v20.2 review R5: MC sample count for the correlated joint feasibility
    # probability under --objective adaptive. Standard error on a feasibility
    # probability p scales as sqrt(p(1-p)/n_mc): n_mc=4096 keeps SE <= 1% for
    # p>=0.4 and ~7% relative for p=0.05; n_mc=1024 (the v20.2 default) was
    # tight for narrow feasibility windows. Runtime scales linearly. Drop to
    # 1024 for fast smoke runs, raise to 16384 for high-precision rankings.
    ap.add_argument("--adaptive_joint_mc_samples",type=int,default=4096,
                    help="Number of Monte Carlo samples for the correlated joint "
                         "feasibility probability under --objective adaptive "
                         "(applies only when --enable_residual_cov is also on). "
                         "Default 4096; SE(p=0.5)~0.008. Runtime scales linearly.")
    # v20.2 review fix: expose the constraint-EI gate thresholds as CLI args so
    # users (and the all-infeasible remediation hint) can tune them. Previously
    # T2_T1_CONSTRAINT / FOSC_MIN / SOC*_MIN were hard-coded module constants —
    # the only way to change them was to edit the source. They are the same
    # numbers the constraint gates already use internally; no behavioural change
    # when omitted.
    ap.add_argument("--T2_T1_CONSTRAINT", type=float, default=T2_T1_CONSTRAINT,
                    help="Upper bound on T2-T1 (eV) for the constraint-EI gate "
                         "pt = P(T2-T1 < threshold). Small T2-T1 favours T2-mediated "
                         "RISC (El-Sayed-permitted SOC). Default 0.40 eV ≈ 16·kT(300K).")
    ap.add_argument("--fosc_min", type=float, default=FOSC_MIN,
                    help="Lower bound on fOSC for the constraint-EI gate "
                         "pf = P(fOSC > threshold). Radiative-rate floor.")
    ap.add_argument("--soc1_min", type=float, default=SOC1_MIN,
                    help="Lower bound on |H_SOC(T1↔S1)| (cm⁻¹) for the p_SOC1 gate. "
                         "NOT applied under --objective dEST_fOSC (SOC deferred).")
    ap.add_argument("--soc2_min", type=float, default=SOC2_MIN,
                    help="Lower bound on |H_SOC(T2↔S1)| (cm⁻¹) for the p_SOC2 gate. "
                         "NOT applied under --objective dEST_fOSC.")
    # v20.2 review fix: explicit non-inverted ΔE_ST regime with posterior gate.
    ap.add_argument("--gap_max_eV", type=float, default=DEST_GAP_MAX_EV,
                    help="Upper feasibility bound for ΔE_ST (eV). Used both as "
                         "a posterior-feasibility gate P(0 ≤ ΔE_ST ≤ gap_max_eV) "
                         "multiplied into the constraint-EI, AND as a sample-level "
                         "infeasibility threshold in the FoM MC. Gaps above this "
                         "do not undergo efficient RISC at room T (default 0.5 eV "
                         "≈ 20·kT). Set per design target.")
    ap.add_argument("--allow_inverted_singlet", action="store_true", default=False,
                    help="OPT-IN: design for the inverted-singlet (INVEST) regime "
                         "(S1 below T1, with small |ΔE_ST|). Default OFF: the non-"
                         "inverted regime is enforced via 0 ≤ ΔE_ST ≤ gap_max_eV, "
                         "both as a posterior-feasibility gate and as sample-level "
                         "infeasibility in the MC. When ON, |ΔE_ST| is used and "
                         "must remain ≤ gap_max_eV — appropriate ONLY when the "
                         "surrogate is trained on inverted-singlet data. "
                         "SCIENTIFIC CAVEAT (R7): the Marcus-derived FoM "
                         "log10(fOSC)−2·log10(|ΔE_ST|) has NO rigorous rate-theory "
                         "justification in this regime (RISC becomes downhill; the "
                         "exp(−ΔE_ST/kT) barrier vanishes; the dominant emission is "
                         "prompt fluorescence, not TADF). Treat the inverted-regime "
                         "ranking as a HEURISTIC design metric for |ΔE_ST|→0, NOT "
                         "as a predicted rate. See tadf_figure_of_merit docstring.")
    ap.add_argument("--energy_units",default="eV",
                    help="Units of ΔE_ST/T2-T1/Singlets columns in --target file. "
                         "Choices: eV, meV, cm-1, kcal/mol, kJ/mol, hartree.")
    ap.add_argument("--soc_units",default="cm-1",
                    help="Units of SOC columns. Choices: cm-1, meV, eV, hartree.")
    ap.add_argument("--use_gpr",action="store_true",
                    help="Use Gaussian-process surrogate (Matern-5/2 + WhiteKernel) "
                         "instead of bagged-XGB. Recommended for n_train < 500 to "
                         "obtain calibrated posterior σ.")
    ap.add_argument("--calibrate_sigma",action="store_true",
                    help="Hold out 20%% of training data and compute conformal κ "
                         "to scale ensemble σ to honest predictive bands.")
    ap.add_argument("--calibrate_oscstr_mean",action="store_true",
                    help="v23 (OFF by default): fit a robust LINEAR post-hoc mean "
                         "calibrator OscStr_cal=max(0,A+b*OscStr_raw) on the "
                         "leave-scaffold-family-out OUT-OF-FOLD predictions and "
                         "apply it to candidate OscStr (mean + conservative σ "
                         "propagation). Corrects OscStr prediction COMPRESSION; "
                         "NOT a new descriptor / model refit. Raw + calibrated "
                         "columns are always written; ranking uses the calibrated "
                         "OscStr ONLY when this flag is set (else behaviour is "
                         "byte-for-byte unchanged).")
    ap.add_argument("--calibrate_t2t1_mean",action="store_true",
                    help="v23 (OFF by default): same post-hoc OOF mean calibration "
                         "as --calibrate_oscstr_mean but for the T2-T1 gap "
                         "(T2_T1_cal=max(0,A+b*T2_T1_raw), conservative σ "
                         "propagation). Corrects T2-T1 prediction COMPRESSION; NOT "
                         "a new descriptor / model refit. Raw + calibrated columns "
                         "always written; ranking uses calibrated T2-T1 ONLY when "
                         "this flag is set (else behaviour is byte-for-byte "
                         "unchanged).")
    ap.add_argument("--scaffold_cv",action="store_true",
                    help="Run leave-family-out cross-validation per target and write "
                         "scaffold_stratified_cv.json — measures family-transfer.")
    # ── v16 NEW FLAGS ────────────────────────────────────────────────
    ap.add_argument("--sascore_max",type=float,default=SASCORE_MAX,
                    help="v16: cap for the corpus-relative accessibility "
                         "heuristic (Ertl-Schuffenhauer-INSPIRED, not canonical "
                         "SAscore). Reject candidates scoring > this.")
    ap.add_argument("--disable_sa_filter",action="store_true",
                    help="v16: skip the accessibility-heuristic gate at hard "
                         "filter (testing only).")
    ap.add_argument("--disable_retro_filter",action="store_true",
                    help="v16: skip retrosynthesis-feasibility gate (testing only).")
    ap.add_argument("--disable_charge_radical_filter",action="store_true",
                    help="v16: skip charge/radical/open-shell gate (testing only).")
    # v18: --enable_deep_gen and --deep_gen_* flags removed with the
    # deep-generative stack. The CLI is otherwise byte-identical to v17.
    # ── v16.1 NEW FLAGS ──────────────────────────────────────────────
    ap.add_argument("--enable_stacking",action="store_true",
                    help="v16.1: train a stacked surrogate (XGB bag → ridge "
                         "meta-learner) instead of plain bagging, for non-SOC "
                         "targets (SOC always uses the hurdle). v20.1: the meta "
                         "is fit on OUT-OF-BAG base predictions (leakage-free), "
                         "an OOB-calibrated recalibration of the bag mean; "
                         "σ is propagated through the affine Ridge as "
                         "|slope|×bag-std. Mutually exclusive with "
                         "--use_gpr.")
    ap.add_argument("--stacking_alpha",type=float,default=1.0,
                    help="v16.1: ridge α for the stacking meta-learner.")
    ap.add_argument("--scaffold_conformal",action="store_true",
                    help="v16.1: per-scaffold-family conformal κ in addition "
                         "to the global κ (requires --calibrate_sigma). Sparse/"
                         "singleton/novel families fall back to global κ; neither "
                         "scale guarantees coverage after adaptive generation or "
                         "top-candidate selection.")
    ap.add_argument("--enable_residual_cov",action="store_true",
                    help="Use out-of-fold residual covariance for correlated "
                         "joint-feasibility sampling under --objective adaptive "
                         "and correlated MC sampling in scalarised FoM EI. "
                         "Without this flag, adaptive feasibility uses the "
                         "product of marginal constraint probabilities.")
    ap.add_argument("--label_source_col",default=None,
                    help="v16.1: column in --target file containing the "
                         "label-source identifier (e.g. 'source' or "
                         "'method'). Per-row sample weights are derived "
                         "via --label_source_weights and applied during "
                         "XGB training.")
    ap.add_argument("--label_source_weights",default=None,
                    help="v16.1: JSON dict mapping source-column value → "
                         "weight, e.g. '{\"experimental\":2.0,\"DFT\":1.0}'. "
                         "Missing values default to weight=1.")
    ap.add_argument("--ad_hard_threshold",type=float,default=AD_HARD_THRESHOLD,
                    help="v16.1: hard AD-rejection threshold. Candidates "
                         "with AD_score below this are rejected before "
                         "ranking.")
    ap.add_argument("--ad_soft_threshold",type=float,default=AD_SOFT_PENALTY,
                    help="v16.1: soft AD-penalty threshold. Candidates in "
                         "[hard, soft] receive a 0.5× trust_parent penalty.")
    ap.add_argument("--ad_extrapolate",action="store_true",
                    help="v23: applicability-domain EXTRAPOLATION mode. Instead "
                         "of hard-rejecting candidates below --ad_hard_threshold, "
                         "keep them eligible (down-weighted by "
                         "--ad_extrapolate_penalty, flagged AD_extrapolated=1) so "
                         "out-of-corpus designs (e.g. fused-core assembled multi-"
                         "MR-core oligomers) are surfaced with an honest lower "
                         "rank. Predictions remain extrapolations — treat as "
                         "screening hypotheses for DFT, not calibrated values.")
    ap.add_argument("--ad_extrapolate_penalty",type=float,default=AD_EXTRAP_PENALTY,
                    help="v23: multiplicative trust_parent down-weight applied to "
                         "extrapolated candidates in [ad_extrapolate_floor, "
                         "ad_hard_threshold) when --ad_extrapolate is set.")
    ap.add_argument("--ad_extrapolate_floor",type=float,default=AD_EXTRAP_FLOOR,
                    help="v23: AD_score below which a candidate is rejected even "
                         "in --ad_extrapolate mode (no nearest-neighbour support "
                         "at all → prediction is meaningless, not extrapolated).")
    ap.add_argument("--n_exploit",type=int,default=30,
                    help="v16.1: size of the exploitation queue.")
    ap.add_argument("--n_explore",type=int,default=30,
                    help="v16.1: size of the exploration queue.")
    ap.add_argument("--n_control",type=int,default=20,
                    help="v16.1: size of the control queue.")
    ap.add_argument("--validation_history_file",default=None,
                    help="v16.1: path to persistent JSON validation history. "
                         "Defaults to <output>/validation_history.json. "
                         "Pass an absolute path to share across runs.")
    ap.add_argument("--core_split_cv_min_test",type=int,default=1,
                    help="Minimum held-out core size for strict leave-one-Murcko-"
                         "core-out CV. Default 1 includes singleton cores; values "
                         ">1 explicitly exclude smaller cores from pooled OOF metrics.")
    ap.add_argument("--cv_n_ensemble",type=int,default=8,
                    help="v18: ensemble/bag size used INSIDE the leave-group-out "
                         "CV (and y-scramble). The CV now trains the same "
                         "surrogate class as deployed; set equal to --n_ensemble "
                         "for full fidelity, lower for speed. Ignored under "
                         "--use_gpr (GP has no bag).")
    ap.add_argument("--y_scramble_n",type=int,default=1,
                    help="v18: number of label-permutation (y-scramble) baselines "
                         "for the leave-family-out CV. 0 disables. A trustworthy "
                         "model's real OOF R² should clearly exceed the scrambled "
                         "baseline (which should sit near/below 0).")
    ap.add_argument("--use_xtb_descriptors",action="store_true",
                    help="v18: augment the feature matrix with GFN2-xTB ground-state "
                         "descriptors. Training molecules are read from "
                         "--xtb_descriptors_file by Name; candidates are computed on "
                         "the fly (RDKit embed + xtb, manifest-cached). Improves Singlets/"
                         "DeltaEST generalization; no effect on SOC. NOTE: on-the-fly "
                         "candidate xTB is slow — use a small --n_candidates or warm cache.")
    ap.add_argument("--xtb_descriptors_file",default="xtb_out/xtb_descriptors.csv",
                    help="v18: precomputed training-set xTB descriptors (xtb_descriptors.py).")
    ap.add_argument("--xtb_bin",default=None,
                    help="v18: path to the xtb executable (auto-detected if omitted).")
    ap.add_argument("--xtb_cache",default="xtb_out/xtb_cache_cand",
                    help="v18: manifest-keyed cache dir for on-the-fly candidate xTB descriptors.")
    # ── v19 NEW FLAGS ────────────────────────────────────────────────
    # (1) sTDA-xTB excited-state feature augmentation
    ap.add_argument("--use_stda_descriptors",action="store_true",
                    help="v19: augment the feature matrix with sTDA-xTB EXCITED-STATE "
                         "descriptors (S1/T1/T2, fS1, configuration-weight "
                         "cosine similarities, and entropies). "
                         "Training molecules read from --stda_descriptors_file by Name; "
                         "candidates run the full xtb4stda+stda chain on the fly (manifest-cached). "
                         "Biggest single OOF-R² gain (multi-fidelity, not leakage). "
                         "Heavier than GS xTB — use a modest --n_candidates / warm cache.")
    ap.add_argument("--stda_descriptors_file",default="stda_xtb_important_descriptors.csv",
                    help="v19: precomputed training-set sTDA-xTB descriptors "
                         "(produced by a3.sh / parse_stda_xtb_important_descriptors.py).")
    ap.add_argument("--stda_cache",default="stda_out/stda_cache_cand",
                    help="v19: manifest-keyed cache dir for on-the-fly candidate sTDA-xTB descriptors.")
    ap.add_argument("--xtb4stda_bin",default=None,
                    help="v19: path to xtb4stda (auto-detected if omitted).")
    ap.add_argument("--stda_bin",default=None,
                    help="v19: path to stda (auto-detected if omitted).")
    ap.add_argument("--stda_ewin",type=float,default=10.0,
                    help="v19: sTDA energy window (eV) for excited-state search.")
    ap.add_argument("--stda_timeout",type=int,default=600,
                    help="v19: per-molecule timeout (s) for the sTDA chain.")
    # ── v22.x: optional EXTERNAL (Mordred+RDKit+PaDEL) base descriptors ──
    # Give generated candidates the SAME external descriptor set as the
    # training file (--data) BEFORE surrogate prediction / ranking, so the
    # Mordred/PaDEL-only columns carry real values instead of median-imputed
    # placeholders. See build_external_candidate_descriptor_matrix().
    ap.add_argument("--use_external_descriptors",dest="use_external_descriptors",
                    action="store_true",default=True,
                    help="v22.x (DEFAULT ON): build the candidate BASE descriptor "
                         "matrix Xc_base with the SAME external descriptor-generation "
                         "workflow used for --data (Mordred+RDKit+PaDEL; "
                         "https://github.com/ph7klw76/descriptor_generation), in the "
                         "exact same column order as the model's training descriptors, "
                         "BEFORE score_cands/ranking — so novel molecules are scored on "
                         "real descriptor physics, not median-imputed placeholders. The "
                         "robust_descriptor_pipeline_1.py script is AUTO-DETECTED (next "
                         "to this file / cwd / ./descriptor_generation / "
                         "~/descriptor_generation) unless --descriptor_gen_script or "
                         "--external_descriptor_file is given. comp_desc() stays the "
                         "per-candidate fallback, and the whole path falls back to "
                         "comp_desc() if the script/Java is unavailable.")
    ap.add_argument("--no_use_external_descriptors",dest="use_external_descriptors",
                    action="store_false",
                    help="v22.x: DISABLE the external path and use the internal "
                         "comp_desc() only (RDKit descriptors + ExtFP/GraphFP/FP "
                         "fingerprints; every Mordred-only / PaDEL-only training "
                         "column is median-imputed — a train/serve mismatch).")
    ap.add_argument("--external_descriptor_file",default=None,
                    help="v22.x: precomputed externally-generated CANDIDATE "
                         "descriptor table (.csv/.xlsx) in --data's format "
                         "(Name + smile-like + descriptor columns). Aligned to "
                         "candidates by canonical SMILES.")
    ap.add_argument("--descriptor_gen_script",default=None,
                    help="v22.x: path to robust_descriptor_pipeline_1.py "
                         "(exposes run_pipeline). Used to GENERATE candidate "
                         "descriptors on the fly when --external_descriptor_file "
                         "is not given; reference header = --data. If omitted it is "
                         "AUTO-DETECTED next to this file / cwd / ./descriptor_"
                         "generation / ~/descriptor_generation.")
    ap.add_argument("--external_descriptor_out",default=None,
                    help="v22.x: where to write the generated candidate "
                         "descriptor CSV (default <output>/candidate_external_"
                         "descriptors.csv).")
    ap.add_argument("--external_padel_batch",type=int,default=25,
                    help="v22.x: PaDEL micro-batch size forwarded to the "
                         "descriptor-generation run_pipeline().")
    ap.add_argument("--external_descriptor_fill",type=float,default=0.0,
                    help="v22.x: numeric fill for missing/non-finite external "
                         "descriptor cells (descriptor-gen convention = 0.0); "
                         "the matrix is still passed through the trained median "
                         "imputer afterwards for safety.")
    # (2) asinh transform for the heavy-tailed SOC targets
    ap.add_argument("--asinh_soc",dest="asinh_soc",action="store_true",default=True,
                    help="v19 (default ON): train the two SOC targets in asinh "
                         "(signed-log) space — fixes their catastrophic linear-space "
                         "leave-family-out R². Predictions are inverse-transformed back "
                         "to linear values in --soc_units; FoM/gates convert "
                         "internally as needed.")
    ap.add_argument("--no_asinh_soc",dest="asinh_soc",action="store_false",
                    help="v19: disable the SOC asinh transform (legacy linear targets).")
    # (3) force XGB for SOC targets even under --use_gpr / --enable_stacking
    ap.add_argument("--soc_xgb",dest="soc_xgb",action="store_true",default=True,
                    help="v19 (default ON): always model the two SOC targets with a "
                         "bagged-XGB surrogate (robust to heavy tails) even when the "
                         "other targets use GPR/stacking. The non-SOC targets still "
                         "honour --use_gpr/--enable_stacking.")
    ap.add_argument("--no_soc_xgb",dest="soc_xgb",action="store_false",
                    help="v19: model SOC with the same surrogate as the other targets.")
    # ── v20 NEW FLAGS ────────────────────────────────────────────────
    # (a) GPR regularisation / noise floor
    ap.add_argument("--gp_alpha",type=float,default=GP_ALPHA_DEFAULT,
                    help="v20 (default %.2g): Tikhonov ridge added to the GP "
                         "kernel diagonal. v19 used 1e-6, which let the GP "
                         "interpolate the training set and overfit (collapsing "
                         "leave-family-out OOF R²). ~0.1 regularises the "
                         "posterior mean and lifts OOF R² across targets."
                         % GP_ALPHA_DEFAULT)
    # v20.1: descriptor-health gate. An ENABLED optional block (xTB/sTDA/
    # overlap/heavy-pos) is scientifically inert when most rows are NaN→median/
    # 0-imputed (e.g. sTDA with missing binaries). Below this real-value
    # fraction the run logs a LOUD warning per block (and records it in
    # metadata); --strict_descriptors turns that into a hard abort.
    ap.add_argument("--min_descriptor_success",type=float,default=0.5,
                    help="v20.1 (default 0.5): minimum fraction of rows a "
                         "descriptor block must compute with REAL (non-imputed) "
                         "values before it is trusted; below it a loud DESCRIPTOR "
                         "HEALTH warning is emitted and recorded in metadata.")
    ap.add_argument("--strict_descriptors",action="store_true",
                    help="v20.1: ABORT the run if any enabled descriptor block "
                         "falls below --min_descriptor_success (instead of only "
                         "warning) — prevents a mostly-imputed block from "
                         "masquerading as a physics block.")
    ap.add_argument("--allow_unverified_descriptor_csv",action="store_true",
                    help="LEGACY OPT-OUT: permit xTB/sTDA training descriptor CSVs "
                         "without a valid hash-verified .manifest.json sidecar. "
                         "Default is to abort because filename-only descriptor "
                         "provenance cannot establish geometry/method/settings.")
    ap.add_argument("--duplicate_conflict_policy",choices=["error","first"],
                    default="error",
                    help="How to handle duplicate Name keys with conflicting "
                         "scientific values. Default 'error' aborts. 'first' is "
                         "an explicit legacy opt-out that keeps the first row.")
    ap.add_argument("--allow_missing_unit_contract",action="store_true",
                    help="LEGACY OPT-OUT: permit labeled target/QC/benchmark "
                         "files without a hash-bound <file>.units.json sidecar. "
                         "Present but stale or contradictory contracts always abort.")
    # (b) two-stage hurdle SOC model
    ap.add_argument("--soc_hurdle",dest="soc_hurdle",action="store_true",default=True,
                    help="v20 (default ON): model the two SOC targets as a "
                         "two-stage hurdle — XGBClassifier P(SOC>threshold) × "
                         "bagged-XGB regressor on the active subset (asinh "
                         "space). Returns linear values in --soc_units. Supersedes the v19 "
                         "single-regressor SOC path; fixes negative SOC OOF R² "
                         "caused by the zero-spike. SOC CV R² is then reported "
                         "in LINEAR --soc_units space.")
    ap.add_argument("--no_soc_hurdle",dest="soc_hurdle",action="store_false",
                    help="v20: disable the hurdle; fall back to the v19 "
                         "single-regressor SOC path (--soc_xgb / --asinh_soc).")
    ap.add_argument("--soc_active_threshold",type=float,default=0.5,
                    help="v20: SOC value (cm⁻¹) defining 'large SOC' for the "
                         "hurdle stage-1 classifier and the score_large_*_SOC "
                         "base-rate-corrected screening-score columns; converted to --soc_units before "
                         "training. Default raised 0.1→0.5 in v20: the "
                         "classifier is only predictive where 'large' is "
                         "physically meaningful (leave-family-out AUC≈0.66 at "
                         "0.5, ≈0.75 at 1.0; near-random at 0.1). Raise to 1.0 "
                         "for the highest-confidence large-SOC screen.")
    ap.add_argument("--use_heavy_pos",dest="use_heavy_pos",action="store_true",default=True,
                    help="v20 (default ON): append cheap SMILES-only heavy-atom-"
                         "POSITION descriptors (Se/Te/P counts, heavy-in-core "
                         "fraction, topological distance of heavy atoms to the MR "
                         "core and to the acceptor). Captures WHERE the heavy "
                         "atom sits — the missing SOC predictor — and feeds the "
                         "hurdle classifier. No geometry/QC; identical for "
                         "training and candidates.")
    ap.add_argument("--no_heavy_pos",dest="use_heavy_pos",action="store_false",
                    help="v20: disable the heavy-atom-position descriptor block.")
    ap.add_argument("--use_overlap_descriptors",dest="use_overlap",action="store_true",default=False,
                    help="v20: append frontier atom-condensed coefficient "
                         "heuristics for Λ_HL-like overlap, Δr_HL-like "
                         "charge-transfer length, transition-dipole proxies, "
                         "and ζ_A-weighted frontier-density descriptors using "
                         "empirical valence SOC constants where tabulated and "
                         "a Z² fallback otherwise, from a text MOLDEN via "
                         "`xtb --molden`. These "
                         "are screening features, not Mulliken/Löwdin population "
                         "analyses. OFF by default because "
                         "it adds one GFN2 molden run per molecule (training "
                         "and candidates cached by geometry/tool/parser "
                         "manifest).")
    ap.add_argument("--no_overlap_descriptors",dest="use_overlap",action="store_false",
                    help="v20: disable Λ/Δr overlap descriptors (default).")
    ap.add_argument("--overlap_xyz_dir",default="validatedxyz",
                    help="v20: directory of training-set <Name>.xyz geometries "
                         "for Λ/Δr (falls back to RDKit embedding if missing).")
    ap.add_argument("--overlap_cache",default="overlap_out/overlap_cache",
                    help="v20: manifest-keyed cache dir for Λ/Δr molden descriptors.")
    ap.add_argument("--candidate_geom_cache",default="candidate_geom_out/geom_cache",
                    help="v23: shared 3D-geometry cache dir for GENERATED candidates. "
                         "The ETKDG/MMFF (+optional GFN2-xTB --opt) geometry is built "
                         "ONCE per candidate and reused across the xTB, sTDA and overlap "
                         "descriptor blocks (was rebuilt up to 3×). Keyed on canonical "
                         "SMILES + geometry settings; persists across runs. Training "
                         "molecules are unaffected (they use their DFT geometries).")
    # (d) candidate-side GFN2-xTB geometry optimisation
    ap.add_argument("--opt_candidate_geom",dest="opt_candidate_geom",
                    action="store_true",default=None,
                    help="v20: GFN2-xTB --opt each CANDIDATE geometry (after the "
                         "RDKit/MMFF embed, before xTB/sTDA/molden feature "
                         "computation). Candidates otherwise use MMFF, while the "
                         "training features were computed on B3LYP/def2-SVP "
                         "geometries (validatedxyz/) — this shrinks that "
                         "train/serve geometry skew (helps OscStr and ΔE_ST). "
                         "TRAINING geometries are NEVER re-optimised. Adds one "
                         "xtb opt per candidate (cheap relative to the descriptor "
                         "run; falls back to MMFF on failure). DEFAULT POLICY "
                         "(v20.1): AUTO-ENABLED whenever a geometry-dependent "
                         "descriptor (--use_xtb/stda/overlap) is active AND an xtb "
                         "binary is available, so the default run is train/serve-"
                         "consistent. Pass this flag to force it on regardless; "
                         "pass --no_opt_candidate_geom to force MMFF.")
    ap.add_argument("--no_opt_candidate_geom",dest="opt_candidate_geom",
                    action="store_false",
                    help="v20: force candidate geometries to stay at MMFF (no xtb "
                         "opt) even when geometry descriptors are active. Leaves a "
                         "train/serve geometry skew (logged as a loud warning).")
    # (#7b) per-target feature selection ("denoising")
    ap.add_argument("--select_features_targets",
                    default="DeltaEST,T2-T1,OscStr,T1-S1(SOC),T2-S1(SOC)",
                    help="v20: comma-separated target names whose surrogate is "
                         "trained on only the top-k most important descriptors "
                         "(--select_top_k). Denoises targets whose signal lives "
                         "in a few columns but is diluted by ~200 features. "
                         "Leave-family-out gains (verified): DeltaEST 0.35→0.45, "
                         "OscStr 0.08→0.16, T1-S1(SOC) -0.17→-0.06, T2-S1(SOC) "
                         "-0.13→-0.10. Singlets is DELIBERATELY EXCLUDED (its "
                         "signal is distributed; selection HURTS it 0.69→0.66). "
                         "Selection is per CV fold on training rows only "
                         "(leakage-free) and on the full set for deployment. "
                         "Empty string disables.")
    ap.add_argument("--select_top_k",default="DeltaEST:40,T2-T1:40,OscStr:40,"
                    "T1-S1(SOC):20,T2-S1(SOC):20",
                    help="v20: top-k features to keep, PER TARGET. Accepts either "
                         "a single integer (applied to all selected targets) OR "
                         "comma-separated 'Target:k' pairs with a bare integer as "
                         "the fallback default, e.g. '40' or "
                         "'DeltaEST:40,T1-S1(SOC):20,30' (30=fallback). Verified "
                         "optimum: energy-difference/fOSC targets want k=40, "
                         "heavy-tailed SOC targets want k=20.")
    args=ap.parse_args()
    if args.use_gpr and args.enable_stacking:
        sys.exit("--use_gpr and --enable_stacking are mutually exclusive.")
    # v23 fix#4: --redshift_mode only reweights/annotates the EXISTING operators;
    # the three NEW red-shift operators (core_shell_boron_insertion,
    # rigid_fused_donor_extension, N_PAH_red_core_fusion) carry zero weight unless
    # --enable_redshift_operators is ALSO set. Warn so this is not missed.
    if args.redshift_mode!="off" and not args.enable_redshift_operators:
        log.warning("--redshift_mode=%s is active, but the three NEW red-shift "
                    "operators are DISABLED. Add --enable_redshift_operators to "
                    "activate core_shell_boron_insertion / rigid_fused_donor_"
                    "extension / N_PAH_red_core_fusion (red-shift mode is still "
                    "reweighting + subtype-tagging the existing operators).",
                    args.redshift_mode)
    # v23 Phase 4: --experimental_nir_ops only adds the antiaromatic 4-ring op,
    # which also needs --enable_nir_ops to fire.
    if args.experimental_nir_ops and not args.enable_nir_ops:
        log.warning("--experimental_nir_ops is set but --enable_nir_ops is NOT; "
                    "antiaromatic_four_member_ring_perturbation will stay disabled. "
                    "Add --enable_nir_ops to activate the NIR exploration operators.")
    if args.enable_nir_ops:
        log.warning("--enable_nir_ops is active: high-risk NIR operators generate "
                    "PROPOSAL-LEVEL candidates (redshift_high_risk=1). They REQUIRE "
                    "external TD-DFT validation; surrogate predictions are far "
                    "out-of-domain and must not be trusted as-is.")
    # v22.x: fail fast on a mis-specified external-descriptor path BEFORE the
    # expensive generation/training stages run.
    if args.use_external_descriptors:
        if args.external_descriptor_file:
            if not os.path.isfile(args.external_descriptor_file):
                sys.exit(f"--external_descriptor_file not found: "
                         f"{args.external_descriptor_file}")
        else:
            # DEFAULT path: auto-detect robust_descriptor_pipeline_1.py when no
            # explicit script/file is given so the external method works out of
            # the box (this is the same script used to build --data).
            if not args.descriptor_gen_script:
                args.descriptor_gen_script=_autodetect_descriptor_gen_script()
                if args.descriptor_gen_script:
                    log.info("  Auto-detected descriptor-generation script: %s",
                             args.descriptor_gen_script)
            if not args.descriptor_gen_script:
                # Neither a precomputed table nor a script is available. Do NOT
                # abort — the candidate descriptor step falls back to comp_desc()
                # (logged), so the run still completes (with the imputation
                # caveat). Pass --no_use_external_descriptors to silence.
                log.warning("--use_external_descriptors is ON (default) but no "
                            "--external_descriptor_file / --descriptor_gen_script "
                            "and robust_descriptor_pipeline_1.py was not found "
                            "nearby; candidate descriptors will fall back to "
                            "comp_desc() (Mordred/PaDEL-only columns imputed).")
            elif not os.path.isfile(args.descriptor_gen_script):
                sys.exit(f"--descriptor_gen_script not found: "
                         f"{args.descriptor_gen_script}")
    # v20 (a): propagate the GP ridge so EVERY GP (deployed + leave-group-out
    # CV, which calls train_gpr with its default) uses the regularised value.
    # (GP_ALPHA_DEFAULT is declared global at the top of main().)
    GP_ALPHA_DEFAULT=float(args.gp_alpha)
    _DESC_SUCCESS_WARN=float(args.min_descriptor_success)
    _DESCRIPTOR_HEALTH.clear()
    _TRAIN_DESCRIPTOR_PROVENANCE.clear()
    _EXTERNAL_DESCRIPTOR_INFO.clear()
    # Validate units up-front to avoid late surprises.
    if args.energy_units not in _EV_FROM:
        sys.exit(f"--energy_units must be one of {list(_EV_FROM)}")
    if args.soc_units not in _SOC_FROM:
        sys.exit(f"--soc_units must be one of {list(_SOC_FROM)}")
    unit_contracts={}
    try:
        target_columns=pd.read_excel(args.target,nrows=0).columns
        unit_contracts["target"]=_verify_external_unit_contract(
            args.target,
            _expected_external_units(target_columns,args.energy_units,args.soc_units),
            allow_missing=args.allow_missing_unit_contract,
            label="target label file")
    except Exception as exc:
        sys.exit(f"ABORT: target-file unit contract verification failed: {exc}")
    if not (0.0 <= args.adaptive_min_ad <= 1.0):
        sys.exit("--adaptive_min_ad must lie in [0, 1].")
    if args.adaptive_min_core_train < 1:
        sys.exit("--adaptive_min_core_train must be >= 1.")
    if args.adaptive_max_core_mae_factor <= 0:
        sys.exit("--adaptive_max_core_mae_factor must be > 0.")
    if args.adaptive_min_core_eval < 2:
        sys.exit("--adaptive_min_core_eval must be >= 2.")
    if args.core_split_cv_min_test < 1:
        sys.exit("--core_split_cv_min_test must be >= 1.")
    if not (args.singlet_min_eV < args.singlet_max_eV):
        sys.exit("--singlet_min_eV must be smaller than --singlet_max_eV.")
    # CLI threshold is always specified in cm-1. Convert it to the units of
    # the SOC labels before the hurdle does y > threshold.
    soc_active_threshold_model = float(args.soc_active_threshold) / _SOC_FROM[args.soc_units]
    MAX_WHOLE_SIM_TRAIN=args.max_whole_sim_train
    MIN_CORE_SIM_TRAIN=args.min_core_sim_train
    MIN_CORE_SIM_PARENT=args.min_core_sim_parent
    # v22: heavy-atom hard-filter bounds (set before gen_cands so fork workers
    # inherit; also threaded via _pinit for spawn). Validate ordering.
    if args.max_heavy_atoms < args.min_heavy_atoms:
        sys.exit("--max_heavy_atoms must be >= --min_heavy_atoms.")
    HEAVY_ATOM_RANGE=(int(args.min_heavy_atoms), int(args.max_heavy_atoms))
    log.info("  Heavy-atom hard-filter range: %s", HEAVY_ATOM_RANGE)
    if args.novelty_mode=="conservative":
        MAX_WHOLE_SIM_TRAIN=0.98; MIN_CORE_SIM_PARENT=0.80; BAND_TRAIN_WHOLE_CTR=0.55
    elif args.novelty_mode=="exploratory":
        MAX_WHOLE_SIM_TRAIN=0.90; MIN_CORE_SIM_PARENT=0.60; BAND_TRAIN_WHOLE_CTR=0.75
    ph=_pc(); lo=mp.cpu_count()
    if args.n_workers<=0: args.n_workers=min(ph,128)
    if args.max_train_threads<=0: args.max_train_threads=None
    log.info("="*60); log.info("MR-TADF v16.1 — v16 + Hardened OOF / AD / Stacking / Queues")
    log.info("="*60)
    surr_label=("GPR" if args.use_gpr
                else ("Stacked-XGB+Ridge" if args.enable_stacking
                      else "bagged-XGB"))
    log.info("  Workers:%d  Mode:%s  Objective:%s  Surrogate:%s",
             args.n_workers, args.novelty_mode, args.objective, surr_label)
    log.info("  Units: energy=%s, SOC=%s", args.energy_units, args.soc_units)
    if args.soc_hurdle:
        log.info("  SOC hurdle threshold: %.4g cm-1 = %.4g %s",
                 args.soc_active_threshold, soc_active_threshold_model,
                 args.soc_units)
    log.info("  Strict AD gate: hard=%.2f  soft=%.2f",
             args.ad_hard_threshold, args.ad_soft_threshold)
    if args.objective=="adaptive":
        log.info("  Adaptive objective: always DeltaEST + Singlet[%.2f, %.2f] eV; "
                 "enable fOSC/T2-T1 only at AD>=%.2f and exact core count>=%d",
                 args.singlet_min_eV, args.singlet_max_eV,
                 args.adaptive_min_ad, args.adaptive_min_core_train)
    log.info("  Queues: exploit=%d  explore=%d  control=%d",
             args.n_exploit, args.n_explore, args.n_control)
    t0=time.time(); os.makedirs(args.output,exist_ok=True)

    # v20.2 review fix: apply constraint-EI gate thresholds from CLI. score_cands
    # and rank_cands read T2_T1_CONSTRAINT / FOSC_MIN / SOC*_MIN as module globals,
    # so we mutate them here ONCE before scoring (same pattern as _CAND_GEOM_OPT).
    # Defaults preserve previous behaviour.
    globals()["T2_T1_CONSTRAINT"] = float(args.T2_T1_CONSTRAINT)
    globals()["FOSC_MIN"]         = float(args.fosc_min)
    globals()["SOC1_MIN"]         = float(args.soc1_min)
    globals()["SOC2_MIN"]         = float(args.soc2_min)
    log.info("  Constraint thresholds: T2_T1<%.3f eV  fOSC>%.3f  SOC1>%.3f cm-1  "
             "SOC2>%.3f cm-1  gap_max<%.3f eV  allow_inverted=%s",
             T2_T1_CONSTRAINT, FOSC_MIN, SOC1_MIN, SOC2_MIN,
             args.gap_max_eV, args.allow_inverted_singlet)

    # Data
    (df,X,yd,yt,ys1,ys2,yf,ysg,dn,smi_train,imp)=load_data(
        args.data,args.target,
        duplicate_conflict_policy=args.duplicate_conflict_policy)
    X_cv=df[dn].values.astype(np.float64)  # raw, NaN-preserving; imputed inside CV folds
    smi_seeds,seeds_separate=load_seed_smiles(args,smi_train)
    tc=FPCache(smi_train,"train"); sc=FPCache(smi_seeds,"seed")
    # ── v18: optional xTB ground-state feature augmentation ──────────
    # `dn` stays the BASE descriptor list (comp_desc computes those for
    # candidates); `feature_names` is the full augmented list used for
    # interpretability. X (training) is augmented here; candidate Xc is
    # augmented after comp_desc with on-the-fly xTB.
    feature_names=list(dn); xtb_cols=None; xtb_imp=None; xtb_bin=None
    if args.use_xtb_descriptors:
        log.info("="*60); log.info("v18: xTB ground-state feature augmentation"); log.info("="*60)
        import xtb_descriptors as _XTBM
        xtb_bin=_XTBM.find_xtb(args.xtb_bin)
        log.info("  xtb binary: %s", xtb_bin)
        if not os.path.isfile(args.xtb_descriptors_file):
            sys.exit(f"--use_xtb_descriptors: {args.xtb_descriptors_file} not found "
                     f"(run xtb_descriptors.py first).")
        _verify_training_descriptor_csv(
            args.xtb_descriptors_file, "xtb",
            expected_settings={
                "gfn":2,
                "xtb_executable_sha256":_sha256_file(xtb_bin),
            },
            expected_producer={
                "schema":"xtb_descriptors_training_v3",
                "script_sha256":_sha256_file(_XTBM.__file__),
            },
            allow_unverified=args.allow_unverified_descriptor_csv)
        Xx_tr, xtb_cols, xtb_imp, Xx_raw = load_xtb_train_block(
            df["Name"].tolist(), args.xtb_descriptors_file, return_raw=True,
            duplicate_conflict_policy=args.duplicate_conflict_policy)
        X=np.hstack([X, Xx_tr]); X_cv=np.hstack([X_cv, Xx_raw])
        feature_names=list(dn)+list(xtb_cols)
        log.info("  Feature matrix augmented: %d base + %d xTB = %d total",
                 len(dn), len(xtb_cols), X.shape[1])
        log.warning("  On-the-fly candidate xTB is SLOW for many candidates; "
                    "consider a smaller --n_candidates (cache reused across runs).")

    # ── v19: sTDA-xTB excited-state feature augmentation ─────────────
    # Mirrors the GS-xTB block: merge precomputed training descriptors by
    # Name; candidates are computed on the fly after comp_desc. This is the
    # single biggest OOF-R² lever (multi-fidelity, not leakage).
    stda_cols=None; stda_imp=None; stda_x4=None; stda_s=None
    if args.use_stda_descriptors:
        log.info("="*60); log.info("v19: sTDA-xTB excited-state feature augmentation"); log.info("="*60)
        stda_x4, stda_s = find_stda_exes(args.xtb4stda_bin, args.stda_bin)
        log.info("  xtb4stda: %s", stda_x4); log.info("  stda    : %s", stda_s)
        if not os.path.isfile(args.stda_descriptors_file):
            sys.exit(f"--use_stda_descriptors: {args.stda_descriptors_file} not found "
                     f"(run a3.sh / parse_stda_xtb_important_descriptors.py first).")
        if (stda_x4 is None or stda_s is None):
            # Training-side merge still works from the CSV; only on-the-fly
            # candidate computation needs the binaries. Warn but continue.
            log.warning("  xtb4stda/stda not found on PATH — candidate sTDA "
                        "features will be median-imputed. Set --xtb4stda_bin/"
                        "--stda_bin or load the conda env to enable on-the-fly.")
        _stda_expected={"ewin_eV":float(args.stda_ewin)}
        if stda_x4 is not None:
            _stda_expected["xtb4stda_executable_sha256"]=_sha256_file(stda_x4)
        if stda_s is not None:
            _stda_expected["stda_executable_sha256"]=_sha256_file(stda_s)
        import parse_stda_xtb_important_descriptors as _STDAPM
        _verify_training_descriptor_csv(
            args.stda_descriptors_file, "stda",
            expected_settings=_stda_expected,
            expected_producer={
                "schema":"stda_xtb_important_descriptors_v5",
                "script_sha256":_sha256_file(_STDAPM.__file__),
            },
            allow_unverified=args.allow_unverified_descriptor_csv)
        Xs_tr, stda_cols, stda_imp, Xs_raw = load_stda_train_block(
            df["Name"].tolist(), args.stda_descriptors_file, return_raw=True,
            duplicate_conflict_policy=args.duplicate_conflict_policy)
        X=np.hstack([X, Xs_tr]); X_cv=np.hstack([X_cv, Xs_raw])
        feature_names=list(feature_names)+list(stda_cols)
        log.info("  Feature matrix augmented: +%d sTDA = %d total",
                 len(stda_cols), X.shape[1])

    # ── v20 (b): heavy-atom-position descriptors (SMILES-only, cheap) ──
    heavy_pos_imp=None
    if args.use_heavy_pos:
        log.info("="*60); log.info("v20: heavy-atom-position feature augmentation"); log.info("="*60)
        Xh_raw=heavy_pos_block(df["SMILES"].tolist())
        heavy_pos_imp=_median_imputer().fit(Xh_raw)
        Xh_tr=heavy_pos_imp.transform(Xh_raw)
        X=np.hstack([X, Xh_tr]); X_cv=np.hstack([X_cv, Xh_raw])
        feature_names=list(feature_names)+list(_HEAVY_POS_COLS)
        log.info("  Feature matrix augmented: +%d heavy-pos = %d total",
                 len(_HEAVY_POS_COLS), X.shape[1])

    # ── v20 (c): Λ/Δr overlap descriptors (xtb --molden) ─────────────
    overlap_imp=None; overlap_xtb_bin=None
    if args.use_overlap:
        log.info("="*60); log.info("v20: Λ/Δr overlap feature augmentation"); log.info("="*60)
        if _STDAOV is None:
            log.warning("  stda_overlap module unavailable; skipping Λ/Δr.")
        else:
            import xtb_descriptors as _XTBM2
            overlap_xtb_bin=_XTBM2.find_xtb(args.xtb_bin)
            log.info("  xtb binary (molden): %s", overlap_xtb_bin)
            Xo_tr=overlap_block_train(df["Name"].tolist(), df["SMILES"].tolist(),
                                      overlap_xtb_bin, args.overlap_cache,
                                      args.overlap_xyz_dir, n_workers=args.n_workers,
                                      timeout=args.stda_timeout)
            overlap_imp=_median_imputer().fit(Xo_tr)
            Xo_raw=Xo_tr
            Xo_tr=overlap_imp.transform(Xo_tr)
            X=np.hstack([X, Xo_tr]); X_cv=np.hstack([X_cv, Xo_raw])
            feature_names=list(feature_names)+list(_OVERLAP_COLS)
            log.info("  Feature matrix augmented: +%d overlap = %d total",
                     len(_OVERLAP_COLS), X.shape[1])

    cv_missing=int(np.isnan(X_cv).sum())
    log.info("  CV feature matrix keeps raw missingness: %d cells; "
             "median imputation is fit inside each CV fold only.", cv_missing)

    # ── v16: fit global SAScorer on the training+seed corpus ─────────
    # Skipped only if the user explicitly disabled the SA filter.
    if not args.disable_sa_filter:
        log.info("="*60); log.info("v16: SAScorer fit"); log.info("="*60)
        ref=list(dict.fromkeys(list(smi_train)+list(smi_seeds)))
        _GLOBAL_SASCORER.fit(ref)
        # Sanity: log accessibility-heuristic stats over the training set so
        # the user can see the distribution and pick a sensible --sascore_max.
        # (These are corpus-relative scores, NOT canonical SAscore values.)
        sa_train=[]
        for s in smi_train:
            m=MolFromSmiles(s) if isinstance(s,str) else None
            if m is not None: sa_train.append(_GLOBAL_SASCORER.score(m))
        if sa_train:
            log.info("  Accessibility heuristic on training set: mean=%.2f  "
                     "q50=%.2f  q90=%.2f  max=%.2f  cap=%.2f",
                     float(np.mean(sa_train)), float(np.median(sa_train)),
                     float(np.quantile(sa_train, 0.90)),
                     float(np.max(sa_train)), float(args.sascore_max))
    # Module-level mirror so worker processes inherit it via fork.
    globals()["SASCORE_MAX"]=float(args.sascore_max)

    # ── v16.1: label-source weights ───────────────────────────────────
    # If --label_source_col is set, compute per-row sample weights from
    # the configured column in the target file. Weights are propagated to
    # XGB, stacked-XGB, SOC hurdle training, and matching CV refits. Pure
    # sklearn GPR targets ignore weights because GPR has no sample_weight.
    label_source_summary=None
    sample_weight_full=None
    if args.label_source_col:
        try:
            _dt_raw=pd.read_excel(args.target)
            _dt_raw.rename(columns={_dt_raw.columns[0]:"Name"}, inplace=True)
            if args.label_source_col not in _dt_raw.columns:
                raise ValueError(
                    f"--label_source_col {args.label_source_col!r} is absent "
                    "from the target file")
            _dt_raw=_normalize_name_column(_dt_raw,"target label-source table")
            _dt_raw=_dedup_on_name(
                _dt_raw,"target label-source table",
                conflict_policy=args.duplicate_conflict_policy)
            src_map=dict(zip(_dt_raw["Name"],_dt_raw[args.label_source_col]))
            df_for_weights=df.copy()
            df_for_weights["__src__"]=df_for_weights["Name"].map(src_map)
            _sw_dict=(json.loads(args.label_source_weights)
                      if args.label_source_weights else {})
            if not isinstance(_sw_dict,dict):
                raise ValueError("--label_source_weights must decode to a JSON object")
            sample_weight_full, label_source_summary = (
                compute_label_source_weights(df_for_weights, "__src__", _sw_dict))
            if args.use_gpr:
                log.warning("  --use_gpr ignores label-source weights "
                            "for pure-GPR targets (sklearn GPR has no "
                            "sample_weight). Weights still affect XGB, "
                            "stacked-XGB, and SOC hurdle targets.")
            else:
                log.info("  Label-source weights: col='%s', mean=%.2f, "
                         "range=%.2f-%.2f, distinct=%d",
                         args.label_source_col,
                         float(sample_weight_full.mean()),
                         float(sample_weight_full.min()),
                         float(sample_weight_full.max()),
                         len(set(sample_weight_full)))
        except Exception as _e:
            sys.exit(f"ABORT: label-source weighting failed: {_e}")

    # ── (optional) Hold out a calibration split for conformal σ ──
    X_cal=y_cal_d=y_cal_t=y_cal_1=y_cal_2=y_cal_f=y_cal_g=None
    cal_idx=tr_idx=None
    sw_tr=None
    deployment_imp=None
    if args.calibrate_sigma and len(X)>=20:
        rng=np.random.RandomState(SEED)
        # Scaffold-stratified calibration split (review fix): hold out ~20% of
        # EACH scaffold family into the calibration set, instead of a random row
        # split that can drop whole (small) families from calibration. This makes
        # the conformal κ — and the per-family κ under --scaffold_conformal —
        # representative of the family mix the model is deployed on, and keeps
        # every family present in the deployed training set. Singleton families
        # stay in training (a 1-member family cannot be split without vanishing
        # from one side); a random top-up guarantees the calibration set reaches
        # ~20% if per-family rounding falls short.
        fams_full=scaffold_groups(smi_train)
        cal_sel=[]
        for _fam in sorted(set(fams_full)):
            g_idx=[i for i,g in enumerate(fams_full) if g==_fam]
            if len(g_idx)<2: continue
            rng.shuffle(g_idx)
            cal_sel.extend(g_idx[:max(1,int(round(0.2*len(g_idx))))])
        cal_idx=np.array(sorted(set(cal_sel)),dtype=int)
        ncal_target=max(5,int(0.2*len(X)))
        if len(cal_idx)<ncal_target:
            # Random top-up to reach ~20% — but (review fix) NEVER empty a family
            # from the TRAINING side. A row is eligible only while its family still
            # has >=2 members in training, and we draw greedily (decrementing the
            # per-family training count) so the last training member of any family
            # — including singletons and small families — is always retained.
            cal_set=set(int(i) for i in cal_idx)
            tr_count=Counter(fams_full[i] for i in range(len(X)) if i not in cal_set)
            pool=[i for i in range(len(X)) if i not in cal_set]; rng.shuffle(pool)
            need=ncal_target-len(cal_set); add=[]
            for i in pool:
                if need<=0: break
                if tr_count[fams_full[i]]>=2:
                    add.append(i); tr_count[fams_full[i]]-=1; need-=1
            if add:
                cal_idx=np.union1d(cal_idx,np.array(add,dtype=int)).astype(int)
        tr_mask=np.ones(len(X),dtype=bool); tr_mask[cal_idx]=False
        tr_idx=np.where(tr_mask)[0]
        # Conformal preprocessing INDEPENDENCE (review fix): impute the two halves
        # from the RAW matrix (X_cv) with a median imputer fit on the TRAINING
        # split ONLY — instead of slicing the globally-imputed X, whose medians
        # were computed over all rows INCLUDING X_cal. This keeps the deployed
        # model's features and the calibration nonconformity scores independent of
        # the calibration covariates. The fitted imputer is also retained as the
        # deployment imputer for candidates and benchmarks so train, calibration,
        # and serving use one identical feature map.
        _imp_cal=_median_imputer()
        X_tr =np.nan_to_num(_imp_cal.fit_transform(X_cv[tr_idx]),
                            nan=0.0,posinf=0.0,neginf=0.0)
        X_cal=np.nan_to_num(_imp_cal.transform(X_cv[cal_idx]),
                            nan=0.0,posinf=0.0,neginf=0.0)
        deployment_imp=_imp_cal
        y_cal_d=yd[cal_idx]; y_cal_t=yt[cal_idx]
        y_cal_1=ys1[cal_idx]; y_cal_2=ys2[cal_idx]
        y_cal_f=yf[cal_idx]; y_cal_g=ysg[cal_idx]
        y_tr_d=yd[tr_idx]; y_tr_t=yt[tr_idx]
        y_tr_1=ys1[tr_idx]; y_tr_2=ys2[tr_idx]
        y_tr_f=yf[tr_idx]; y_tr_g=ysg[tr_idx]
        if sample_weight_full is not None:
            sw_tr=sample_weight_full[tr_idx]
        log.info("  Conformal split (scaffold-stratified): %d train / %d calib across %d families",
                 len(tr_idx), len(cal_idx), len(set(fams_full)))
    else:
        X_tr=X; y_tr_d=yd; y_tr_t=yt; y_tr_1=ys1; y_tr_2=ys2; y_tr_f=yf; y_tr_g=ysg
        if sample_weight_full is not None: sw_tr=sample_weight_full
    smi_model_train=([smi_train[i] for i in tr_idx]
                     if tr_idx is not None else list(smi_train))
    known_core_counts=Counter(
        k for k in (murcko_scaffold_key(s) for s in smi_model_train) if k)

    # Train surrogates — v19 unified per-target Surrogate factory.
    # Every target becomes a Surrogate exposing a transform-aware
    # predict(); a single global pred_fn = pred_surrogate therefore works
    # at all downstream call sites unchanged. Two SOC-specific behaviours:
    #   • --soc_xgb  (default ON): SOC always uses a bagged-XGB base model,
    #     even under --use_gpr / --enable_stacking (GPR/stacking underperform
    #     on the heavy-tailed SOC distribution).
    #   • --asinh_soc(default ON): SOC trained in asinh space; predictions are
    #     inverse-transformed (sinh) back to linear --soc_units inside the Surrogate.
    log.info("="*60); log.info("Training surrogates"); log.info("="*60)
    SOC_LABELS={"T1-S1(SOC)","T2-S1(SOC)"}
    base_mode=("GPR" if args.use_gpr else
               ("Stacked-XGB+Ridge" if args.enable_stacking else "bagged-XGB"))
    log.info("  Base surrogate (non-SOC): %s | SOC: %s%s", base_mode,
             "bagged-XGB" if args.soc_xgb else base_mode,
             " (asinh)" if args.asinh_soc else "")
    # v20 (#7b): per-target feature selection ("denoising"). Targets listed
    # in --select_features_targets keep only their top-k most important
    # columns (selected on TRAINING data only — here the full set for the
    # deployed model, and per-fold inside CV so OOF R² stays leakage-free).
    fs_targets=set((args.select_features_targets or "").replace(" ","").split(",")) \
               if args.select_features_targets else set()
    # v20: parse --select_top_k into a per-target dict + a global fallback.
    # Accepts "40"  → fallback 40 (all selected targets);
    #         "DeltaEST:40,T1-S1(SOC):20,30" → per-target map, 30 = fallback.
    def _parse_topk(spec, default=40):
        per={}; fallback=default
        for tok in str(spec).replace(" ","").split(","):
            if not tok: continue
            if ":" in tok:
                name,val=tok.rsplit(":",1)
                try: per[name]=int(val)
                except ValueError: pass
            else:
                try: fallback=int(tok)
                except ValueError: pass
        return per, fallback
    _topk_per,_topk_default=_parse_topk(args.select_top_k)
    def _topk_for(lb):
        return int(_topk_per.get(lb, _topk_default))
    log.info("  Feature selection: targets=%s | top_k per-target=%s default=%d",
             sorted(fs_targets) if fs_targets else "(none)", _topk_per, _topk_default)
    def _target_mask(lb, y_lin):
        valid=np.isfinite(np.asarray(y_lin,dtype=np.float64))
        if valid.sum()<5:
            raise ValueError(f"{lb}: only {int(valid.sum())} finite training labels")
        if lb in fs_targets:
            k=_topk_for(lb)
            mask=select_feature_mask(X_tr[valid], np.asarray(y_lin)[valid], top_k=k)
            log.info("  [%s] feature selection: keep %d/%d columns (top_k=%d)",
                     lb, int(mask.sum()), X_tr.shape[1], k)
            return mask
        return None
    def _fit_target_on(lb, Xtr, y_tr_lin, fmask=None, sw=None):
        """Fit the DEPLOYED surrogate for target `lb` on (Xtr, y_tr_lin), with
        LINEAR target semantics — the returned Surrogate.predict() always
        yields linear-unit (μ, σ). Factored out of `_fit_target` so the
        out-of-fold residual-covariance routine can refit the identical
        surrogate on fold subsets. `fmask` is applied to Xtr here when given."""
        y_tr_lin=np.asarray(y_tr_lin,dtype=np.float64)
        valid=np.isfinite(y_tr_lin)
        if valid.sum()<5:
            raise ValueError(f"{lb}: only {int(valid.sum())} finite training labels")
        Xtr=np.asarray(Xtr)[valid]
        y_tr_lin=y_tr_lin[valid]
        sw=(np.asarray(sw)[valid] if sw is not None else None)
        is_soc=lb in SOC_LABELS
        Xt = Xtr[:, fmask] if fmask is not None else Xtr
        if is_soc and args.soc_hurdle:
            model,scaler=train_hurdle_soc(
                Xt,y_tr_lin,args.n_ensemble,lb,args.max_train_threads,
                active_threshold=soc_active_threshold_model,
                asinh=args.asinh_soc, sample_weight=sw)
            return Surrogate(model,scaler,pred_unc_hurdle,transform=None,name=lb,
                             feat_mask=fmask)
        use_asinh=is_soc and args.asinh_soc
        y_fit=_asinh(y_tr_lin) if use_asinh else y_tr_lin
        tag=lb+(" [asinh]" if use_asinh else "")
        if is_soc and args.soc_xgb:
            model,scaler=train_ens(Xt,y_fit,args.n_ensemble,tag,
                                   args.max_train_threads,sample_weight=sw)
            base_pred=pred_unc
        elif args.use_gpr:
            model,scaler=train_gpr(Xt,y_fit,tag,gp_alpha=args.gp_alpha)
            base_pred=pred_unc_gpr
        elif args.enable_stacking:
            model,scaler=train_stacked(Xt,y_fit,args.n_ensemble,tag,
                                       args.max_train_threads,sample_weight=sw,
                                       meta_alpha=args.stacking_alpha)
            base_pred=pred_unc_stacked
        else:
            model,scaler=train_ens(Xt,y_fit,args.n_ensemble,tag,
                                   args.max_train_threads,sample_weight=sw)
            base_pred=pred_unc
        return Surrogate(model,scaler,base_pred,
                         transform=("asinh" if use_asinh else None),name=lb,
                         feat_mask=fmask)
    def _fit_target(lb, y_tr_lin):
        # v20 (b): SOC → hurdle; non-SOC → GPR/stacking/XGB. Feature mask is
        # selected on the FULL training set here (deployment); the CV/residual
        # paths re-select per fold (leakage-free). See `_fit_target_on`.
        fmask=_target_mask(lb, y_tr_lin)
        return _fit_target_on(lb, X_tr, y_tr_lin, fmask=fmask, sw=sw_tr)
    ed =_fit_target("DeltaEST",   y_tr_d); sd =None
    et =_fit_target("T2-T1",      y_tr_t); st =None
    e1 =_fit_target("T1-S1(SOC)", y_tr_1); s1 =None
    e2 =_fit_target("T2-S1(SOC)", y_tr_2); s2 =None
    ef =_fit_target("OscStr",     y_tr_f); sf =None
    esg=_fit_target("Singlets",   y_tr_g); ssg=None
    pred_fn=pred_surrogate
    # edict stores LINEAR targets; each Surrogate returns LINEAR predictions.
    edict={"DeltaEST":(ed,sd,yd),"T2-T1":(et,st,yt),"T1-S1(SOC)":(e1,s1,ys1),
           "T2-S1(SOC)":(e2,s2,ys2),"OscStr":(ef,sf,yf),"Singlets":(esg,ssg,ysg)}
    # IN-SAMPLE (resubstitution) metrics: predict the SAME rows each model was
    # fit on. Under --calibrate_sigma the deployed models are trained on X_tr
    # (the 80% training split; the held-out 20% X_cal feeds only the conformal
    # κ), so the resubstitution diagnostic MUST be evaluated on X_tr / y_tr_* —
    # predicting full X would fold the held-out calibration rows into an
    # "in-sample" number that is actually out-of-sample for them and mislabels
    # the plot. When --calibrate_sigma is off, X_tr IS X and y_tr_* IS the full
    # y, so this is identical to plain resubstitution on every row. For an
    # interpolating surrogate (GPR) this still drives R²→1 and is NOT a
    # generalization estimate — the trustworthy R² comes from the out-of-fold CV
    # below (Fix 1).
    insample_y={"DeltaEST":y_tr_d,"T2-T1":y_tr_t,"T1-S1(SOC)":y_tr_1,
                "T2-S1(SOC)":y_tr_2,"OscStr":y_tr_f,"Singlets":y_tr_g}
    _is_split=(tr_idx is not None and X_cal is not None)
    _is_tag=(" on X_tr only (%d rows; %d calibration rows held out)"
             % (len(X_tr), len(X)-len(X_tr))) if _is_split else ""
    log.info("  In-sample (resubstitution) fit — NOT generalization%s:", _is_tag)
    for lb,(en,sc_,_yf) in edict.items():
        y_all=np.asarray(insample_y[lb],dtype=np.float64)
        valid=np.isfinite(y_all); y_in=y_all[valid]
        mu,_=pred_fn(en,sc_,X_tr[valid])
        log.info("    %s in-sample MAE=%.4f R²=%.4f (resubstitution)",
                 lb,mean_absolute_error(y_in,mu),r2_score(y_in,mu))
    log.info("  In-sample parity plots (regression_insample_*.png) ...")
    for lb,(en,sc_,_yf) in edict.items():
        y_all=np.asarray(insample_y[lb],dtype=np.float64)
        valid=np.isfinite(y_all); y_in=y_all[valid]
        mu,_=pred_fn(en,sc_,X_tr[valid])
        _plot(y_in,mu,lb,args.output,tag="insample",
              subtitle=("IN-SAMPLE (resubstitution — NOT generalization)"
                        +("; X_tr only, X_cal held out" if _is_split else "")))
    # AD must use the same rows and feature representation as the deployed
    # model. Under split conformal, calibration rows are not model-training
    # references and the training-only imputer defines the serving space.
    tc_model=FPCache(smi_model_train,"model-train")
    Xsc=StandardScaler(); Xsc.fit(X_tr)
    adsc=ADScorer(Xsc.transform(X_tr),tc_model)
    # Optional adaptive axes use target-specific AD references. A molecule
    # lacking an fOSC/T2-T1 label did not train that target and therefore must
    # not make its descriptor/fingerprint neighbourhood look better supported.
    adaptive_axis_ad={}
    for _axis,_yy in (("T2-T1",y_tr_t),("fOSC",y_tr_f)):
        _valid=np.isfinite(np.asarray(_yy,dtype=np.float64))
        _axis_smi=[smi_model_train[i] for i in np.where(_valid)[0]]
        _axis_sc=StandardScaler(); _axis_sc.fit(X_tr[_valid])
        _axis_tc=FPCache(_axis_smi,f"{_axis}-model-train")
        adaptive_axis_ad[_axis]={
            "scaler":_axis_sc,
            "scorer":ADScorer(_axis_sc.transform(X_tr[_valid]),_axis_tc),
            "n_target_labelled_train":int(_valid.sum()),
        }

    # ── Conformal κ per target (scalar, legacy) + per-scaffold (v16.1) ──
    kappa={}
    kappa_by_family=None
    cal_targets_for_support={}
    conformal_support_report={
        "calibrated":False,
        "formal_scope":"no conformal calibration requested",
    }
    if args.calibrate_sigma and X_cal is not None:
        log.info("="*60); log.info("Conformal σ calibration"); log.info("="*60)
        cal_targets={"DeltaEST":(ed,sd,y_cal_d),"T2-T1":(et,st,y_cal_t),
                     "T1-S1(SOC)":(e1,s1,y_cal_1),"T2-S1(SOC)":(e2,s2,y_cal_2),
                     "OscStr":(ef,sf,y_cal_f),"Singlets":(esg,ssg,y_cal_g)}
        cal_targets_for_support={lb:rec[2] for lb,rec in cal_targets.items()}
        smi_cal_list=[smi_train[i] for i in cal_idx] if cal_idx is not None else []
        if args.scaffold_conformal:
            kappa_by_family={}
        # v19: `en` is a Surrogate; pred_fn=pred_surrogate returns LINEAR,
        # transform-corrected (μ,σ). All branches go through pred_fn so SOC
        # asinh / GPR / stacking are handled uniformly. y_cal_* are LINEAR.
        for lb,(en,sc_,yy) in cal_targets.items():
            yy=np.asarray(yy,dtype=np.float64)
            valid=np.isfinite(yy)
            X_cal_t=X_cal[valid]; yy_t=yy[valid]
            smi_cal_t=[smi_cal_list[i] for i in np.where(valid)[0]]
            if len(yy_t)<5:
                sys.exit(f"Conformal calibration for {lb} has only "
                         f"{len(yy_t)} finite labels; at least 5 are required.")
            if args.scaffold_conformal:
                kg, kfam = calibrate_sigma_by_scaffold(
                    en, sc_, X_cal_t, yy_t, smi_cal_t, pred_fn=pred_fn)
                kappa[lb]=kg
                for fam,kv in kfam.items():
                    kappa_by_family.setdefault(fam,{})[lb]=kv
            else:
                kappa[lb]=calibrate_sigma(en,sc_,X_cal_t,yy_t,pred_fn=pred_fn)
            if not np.isfinite(kappa[lb]):
                sys.exit(
                    f"Conformal calibration for {lb} requires an infinite interval: "
                    "the requested finite-sample coverage rank exceeds the available "
                    "calibration rows. Add calibration rows or lower the requested "
                    "coverage before acquisition scoring.")
            if args.scaffold_conformal and any(
                    not np.isfinite(v) for v in kfam.values()):
                sys.exit(
                    f"Scaffold conformal calibration for {lb} requires an infinite "
                    "interval in at least one family. Add family calibration rows or "
                    "lower the requested coverage.")
            log.info("  κ[%s] = %.3f", lb, kappa[lb])
        with open(os.path.join(args.output,"conformal_kappa.json"),"w") as fjs:
            json.dump(kappa,fjs,indent=2)
        if kappa_by_family:
            with open(os.path.join(args.output,"conformal_kappa_by_scaffold.json"),"w") as fjs:
                json.dump(kappa_by_family, fjs, indent=2)
            log.info("  Scaffold-aware κ written for %d families",
                     len(kappa_by_family))
        conformal_support_report=conformal_support_summary(
            scaffold_groups(smi_train),cal_idx,cal_targets_for_support,
            kappa,kappa_by_family)
        with open(os.path.join(args.output,"conformal_support.json"),"w") as fjs:
            json.dump(conformal_support_report,fjs,indent=2)
        log.warning("  Conformal intervals are marginal diagnostics for an "
                    "unselected exchangeable future point; adaptive generation "
                    "and top-candidate selection have no formal coverage guarantee.")

    # ── Surrogate-agnostic CV factory (Fix 3): the leave-group-out CV now
    #    trains the SAME model class that scores candidates, so the reported
    #    generalization actually corresponds to the deployed surrogate. ──
    cv_train_fn, cv_pred_fn = make_cv_surrogate(
        args.use_gpr, args.enable_stacking, args.cv_n_ensemble,
        args.max_train_threads, args.stacking_alpha,
        sample_weight=sample_weight_full)
    # v19: SOC-specific CV surrogate (bagged-XGB) so the leave-group-out CV
    # for SOC matches the deployed SOC model when --soc_xgb. SOC CV runs in
    # the SAME space the SOC model is trained in (asinh when --asinh_soc),
    # so the reported SOC R² is the honest, transform-consistent value.
    def soc_cv_train(Xtr, ytr, lb="", sample_weight=None):
        return train_ens(Xtr,ytr,n=args.cv_n_ensemble,lb=lb,
                         mt=args.max_train_threads,
                         sample_weight=sample_weight,quiet=True)
    # v20: hurdle CV trainer (takes LINEAR y, returns linear predictions), so
    # the SOC leave-group-out R² is reported in honest LINEAR --soc_units space.
    def soc_hurdle_cv_train(Xtr, ytr, lb="", sample_weight=None):
        return train_hurdle_soc(
            Xtr,ytr,n=args.cv_n_ensemble,lb=lb,
            mt=args.max_train_threads,
            active_threshold=soc_active_threshold_model,
            asinh=args.asinh_soc,
            sample_weight=sample_weight)
    def _cv_for(lb, yy_lin):
        is_soc=lb in SOC_LABELS
        if is_soc and args.soc_hurdle:
            # hurdle handles asinh internally; CV runs & is scored in LINEAR.
            tfn,pfn,y_used,lbl,ua = soc_hurdle_cv_train, pred_unc_hurdle, yy_lin, lb, False
        else:
            use_asinh=is_soc and args.asinh_soc
            if is_soc and args.soc_xgb:
                tfn,pfn=soc_cv_train, pred_unc
            else:
                tfn,pfn=cv_train_fn, cv_pred_fn
            y_used=_asinh(yy_lin) if use_asinh else yy_lin
            lbl=lb+(" [asinh]" if use_asinh else "")
            ua=use_asinh
        # v20 (#7b): leakage-free per-fold feature selection. When `lb` is in
        # --select_features_targets, wrap the fold trainer so the top-k mask
        # is computed on THAT FOLD's training rows only, stored in a Surrogate,
        # and applied at predict — exactly mirroring the deployed model.
        if lb in fs_targets:
            base_tfn=tfn; base_pfn=pfn; _k=_topk_for(lb)
            def _tfn(Xtr,ytr,_lbl="",sample_weight=None,
                     _btf=base_tfn,_bpf=base_pfn,_kk=_k):
                mask=select_feature_mask(Xtr,ytr,top_k=_kk)
                model,scaler=_btf(Xtr[:,mask],ytr,_lbl,
                                  sample_weight=sample_weight)
                return Surrogate(model,scaler,_bpf,transform=None,
                                 name=_lbl,feat_mask=mask), scaler
            return _tfn, pred_surrogate, y_used, lbl, ua
        return tfn,pfn,y_used,lbl,ua

    # ── MANDATORY scaffold-stratified CV (leave-family-out) ──
    # Headline / trustworthy metric. Plots are drawn from OUT-OF-FOLD
    # predictions (Fix 1); R² carries a bootstrap CI + y-scramble baseline
    # (Fix 4). SOC targets are evaluated in asinh space (see oof_experiment2).
    # v23: skip the expensive leave-family-out + Murcko-core CV when only
    # generation/ranking options changed (see --model_cache). Auto-keyed on
    # data content + model-defining options, so a model change recomputes.
    _diag_key = _model_cache_key(args)
    _diag_bundle = load_model_cache(args.model_cache, _diag_key,
                                    refresh=args.refresh_model_cache, logger=log)
    if _diag_bundle is None:
        log.info("="*60); log.info("Scaffold-stratified CV (leave-family-out) — HEADLINE metric"); log.info("="*60)
        cv_report={}
        cv_oof_unc={}
        for lb,(_,_,yy) in edict.items():
            tfn,pfn,y_used,lbl,use_asinh=_cv_for(lb,yy)
            valid=np.isfinite(np.asarray(y_used,dtype=np.float64))
            X_cv_t=X_cv[valid]; y_used=np.asarray(y_used)[valid]
            smi_t=[smi_train[i] for i in np.where(valid)[0]]
            sw_t=(sample_weight_full[valid] if sample_weight_full is not None else None)
            rep, oof_t, oof_p, oof_s = scaffold_stratified_cv(
                X_cv_t, y_used, smi_t, label=lbl,
                train_fn=tfn, pred_fn=pfn,
                n_yscramble=args.y_scramble_n,
                sample_weight=sw_t)
            if use_asinh: rep["target_space"]="asinh"
            cv_report[lb]=rep
            cv_oof_unc[lb]={"true":oof_t, "pred":oof_p, "sigma":oof_s,
                            "target_space":("asinh" if use_asinh else "linear")}
            # Headline parity plot = out-of-fold (regression_<lb>.png).
            if rep.get("oof_n",0) >= 2:
                _plot(oof_t, oof_p, lb, args.output,
                      subtitle="OUT-OF-FOLD (leave-scaffold-family-out)"
                               + (" [asinh space]" if use_asinh else ""))
            ys=rep.get("y_scramble") or {}
            if rep.get("oof_R2") is not None and ys.get("scrambled_R2_mean") is not None:
                log.info("    [%s] signal check: OOF R²=%.3f vs y-scramble R²=%.3f",
                         lbl, rep["oof_R2"], ys["scrambled_R2_mean"])
        with open(os.path.join(args.output,"scaffold_stratified_cv.json"),"w") as fjs:
            json.dump(cv_report,fjs,indent=2)

        # ── MANDATORY strict leave-one-Murcko-core-out CV ──
        log.info("="*60)
        log.info("Strict leave-one-Murcko-core-out CV (singletons included when min_test=1)")
        log.info("="*60)
        core_cv_report={}
        for lb,(_,_,yy) in edict.items():
            tfn,pfn,y_used,lbl,use_asinh=_cv_for(lb,yy)
            valid=np.isfinite(np.asarray(y_used,dtype=np.float64))
            X_cv_t=X_cv[valid]; y_used=np.asarray(y_used)[valid]
            smi_t=[smi_train[i] for i in np.where(valid)[0]]
            sw_t=(sample_weight_full[valid] if sample_weight_full is not None else None)
            rep=core_split_cv(X_cv_t,y_used,smi_t,label=lbl,
                              train_fn=tfn, pred_fn=pfn,
                              min_test_size=args.core_split_cv_min_test,
                              sample_weight=sw_t)
            if use_asinh and isinstance(rep,dict): rep["target_space"]="asinh"
            core_cv_report[lb]=rep
        with open(os.path.join(args.output,"core_split_cv.json"),"w") as fjs:
            json.dump(core_cv_report,fjs,indent=2)

        # Candidate-ranking policy must not inspect held-out conformal responses.
        # When a conformal split exists, estimate optional-axis core reliability
        # using only the deployed model-training partition. The full-data report
        # above remains the publication/generalization diagnostic.
        adaptive_core_cv_report=core_cv_report
        if tr_idx is not None:
            adaptive_core_cv_report={}
            X_model_raw=X_cv[tr_idx]
            for _lb,_yy in (("T2-T1",y_tr_t),("OscStr",y_tr_f)):
                _tfn,_pfn,_y_used,_lbl,_use_asinh=_cv_for(_lb,_yy)
                _valid=np.isfinite(np.asarray(_y_used,dtype=np.float64))
                _smi=[smi_model_train[i] for i in np.where(_valid)[0]]
                _sw=(sw_tr[_valid] if sw_tr is not None else None)
                _rep=core_split_cv(
                    X_model_raw[_valid],np.asarray(_y_used)[_valid],_smi,
                    label=_lbl,train_fn=_tfn,pred_fn=_pfn,
                    min_test_size=args.core_split_cv_min_test,
                    sample_weight=_sw)
                if _use_asinh: _rep["target_space"]="asinh"
                adaptive_core_cv_report[_lb]=_rep
            with open(os.path.join(args.output,
                                   "adaptive_axis_training_only_core_cv.json"),"w") as fjs:
                json.dump(adaptive_core_cv_report,fjs,indent=2)
        save_model_cache(args.model_cache, _diag_key,
                         {"cv_report": cv_report, "cv_oof_unc": cv_oof_unc,
                          "core_cv_report": core_cv_report,
                          "adaptive_core_cv_report": adaptive_core_cv_report},
                         meta={"key": _diag_key, "data": getattr(args,'data',None),
                               "target": getattr(args,'target',None)}, logger=log)
    else:
        cv_report = _diag_bundle["cv_report"]
        cv_oof_unc = _diag_bundle["cv_oof_unc"]
        core_cv_report = _diag_bundle["core_cv_report"]
        adaptive_core_cv_report = _diag_bundle["adaptive_core_cv_report"]
        for _nm, _obj in (("scaffold_stratified_cv.json", cv_report),
                          ("core_split_cv.json", core_cv_report),
                          ("adaptive_axis_training_only_core_cv.json", adaptive_core_cv_report)):
            try:
                with open(os.path.join(args.output, _nm), "w") as _fjs:
                    json.dump(_obj, _fjs, indent=2)
            except Exception:
                pass
        log.info("  [model_cache] reused CV diagnostics; skipped "
                 "leave-family-out + Murcko-core CV (model fits + κ still refit).")

    # ── v23 (optional): post-hoc OOF MEAN CALIBRATION for OscStr ──────────
    # Fit a robust linear calibrator from the leave-scaffold-family-out OUT-OF-
    # FOLD OscStr predictions (cv_oof_unc['OscStr'], available from either the
    # fresh CV or the cached diagnostics bundle — never in-sample). This is a
    # post-hoc readout correction for OscStr prediction COMPRESSION, applied at
    # candidate scoring time; it is NOT a new physical descriptor and does not
    # retrain the model. Default OFF -> oscstr_calibrator stays None and scoring/
    # ranking/outputs are byte-for-byte identical to the existing pipeline.
    oscstr_calibrator=None
    if getattr(args,"calibrate_oscstr_mean",False):
        oscstr_calibrator=fit_oscstr_mean_calibrator(cv_oof_unc.get("OscStr"))
        if oscstr_calibrator is not None:
            log.info("  OscStr OOF mean calibration [%s]: y_true ≈ %.4f + %.4f·y_pred "
                     "| R² %.3f→%.3f  MAE %.4f→%.4f  resid_RMSE=%.4f  (n=%d, OOF)",
                     oscstr_calibrator["method"],oscstr_calibrator["A"],
                     oscstr_calibrator["b"],oscstr_calibrator["raw_R2"],
                     oscstr_calibrator["cal_R2"],oscstr_calibrator["raw_MAE"],
                     oscstr_calibrator["cal_MAE"],oscstr_calibrator["sigma_resid"],
                     oscstr_calibrator["n"])
            try:
                with open(os.path.join(args.output,"oscstr_mean_calibration.json"),"w") as _fjs:
                    json.dump(oscstr_calibrator,_fjs,indent=2)
            except Exception:
                pass
        else:
            log.warning("  --calibrate_oscstr_mean set but OscStr OOF is "
                        "unavailable/insufficient; calibration DISABLED (raw "
                        "OscStr used, unchanged behaviour).")

    # ── v23 (optional): post-hoc OOF MEAN CALIBRATION for T2-T1 ───────────
    # Mirrors the OscStr calibration above (post-hoc readout correction of T2-T1
    # prediction COMPRESSION from leave-scaffold-family-out OUT-OF-FOLD preds;
    # NOT a physical descriptor / model refit). Default OFF -> t2t1_calibrator
    # stays None and scoring/ranking/outputs are byte-for-byte identical.
    t2t1_calibrator=None
    if getattr(args,"calibrate_t2t1_mean",False):
        t2t1_calibrator=fit_t2t1_mean_calibrator(cv_oof_unc.get("T2-T1"))
        if t2t1_calibrator is not None:
            log.info("  T2-T1 OOF mean calibration [%s]: y_true ≈ %.4f + %.4f·y_pred "
                     "| R² %.3f→%.3f  MAE %.4f→%.4f  resid_RMSE=%.4f  (n=%d, OOF)",
                     t2t1_calibrator["method"],t2t1_calibrator["A"],
                     t2t1_calibrator["b"],t2t1_calibrator["raw_R2"],
                     t2t1_calibrator["cal_R2"],t2t1_calibrator["raw_MAE"],
                     t2t1_calibrator["cal_MAE"],t2t1_calibrator["sigma_resid"],
                     t2t1_calibrator["n"])
            try:
                with open(os.path.join(args.output,"t2t1_mean_calibration.json"),"w") as _fjs:
                    json.dump(t2t1_calibrator,_fjs,indent=2)
            except Exception:
                pass
        else:
            log.warning("  --calibrate_t2t1_mean set but T2-T1 OOF is "
                        "unavailable/insufficient; calibration DISABLED (raw "
                        "T2-T1 used, unchanged behaviour).")

    adaptive_axis_reliability=build_adaptive_axis_reliability(
        adaptive_core_cv_report,smi_model_train,
        {"T2-T1":("T2-T1",y_tr_t),"fOSC":("OscStr",y_tr_f)},
        min_oof_r2=args.adaptive_min_axis_oof_r2,
        max_core_mae_factor=args.adaptive_max_core_mae_factor,
        min_core_eval_rows=args.adaptive_min_core_eval)
    for axis,rec in adaptive_axis_reliability.items():
        log.info("  Adaptive %s evidence: strict-core OOF R2=%s, MAE=%s, "
                 "%d reliable exact cores (MAE limit=%s).",
                 axis,rec["global_oof_R2"],rec["global_oof_MAE"],
                 rec["n_reliable_cores"],rec["core_mae_limit"])

    # ── (v16.1) Residual cross-target covariance for joint MC ──
    residual_cov=None
    residual_cov_order=None
    if args.enable_residual_cov:
        log.info("="*60); log.info("Residual cross-target covariance (out-of-fold)"); log.info("="*60)
        cov_keys=["DeltaEST","T2-T1","T1-S1(SOC)","T2-S1(SOC)",
                  "OscStr","Singlets"]
        # v20 fix: per-target OOF trainers refit the DEPLOYED surrogate (with
        # per-fold feature selection) on each fold's train split, in LINEAR
        # output space — so the covariance is built from honest predictive
        # residuals, not optimistic in-sample ones. `pred_surrogate` reads
        # each fold-Surrogate's own scaler/mask, so the scaler arg is ignored.
        def _make_cov_trainer(_lb):
            def _t(Xtr, ytr, _label="", sample_weight=None, _l=_lb):
                fm=select_feature_mask(Xtr, ytr, top_k=_topk_for(_l)) if _l in fs_targets else None
                surr=_fit_target_on(_l, Xtr, ytr, fmask=fm, sw=sample_weight)
                return surr, surr.scaler
            return _t
        cov_train_fns={lb:_make_cov_trainer(lb) for lb in cov_keys}
        try:
            cov_edict={lb:(edict[lb][0],edict[lb][1],insample_y[lb])
                       for lb in cov_keys}
            cov_X_raw=(X_cv[tr_idx] if tr_idx is not None else X_cv)
            residual_cov=compute_residual_covariance(
                cov_edict, cov_X_raw, cov_keys, pred_fn=pred_surrogate,
                oof=True, cv_train_fns=cov_train_fns, n_splits=5,
                X_deployed=X_tr, sample_weight=sw_tr)
            residual_cov_order=list(cov_keys)
            with open(os.path.join(args.output,"residual_covariance.json"),"w") as fjs:
                json.dump({"target_order":cov_keys,
                           "residual_type":"out_of_fold_5fold",
                           "covariance":residual_cov.tolist(),
                           "units":{"DeltaEST":args.energy_units,
                                    "T2-T1":args.energy_units,
                                    "T1-S1(SOC)":args.soc_units,
                                    "T2-S1(SOC)":args.soc_units,
                                    "OscStr":"dimensionless",
                                    "Singlets":args.energy_units}}, fjs, indent=2)
            log.info("  Residual covariance computed and saved.")
            log.info("  Diag (variance) per target: %s",
                     {k:float(np.diag(residual_cov)[i])
                      for i,k in enumerate(cov_keys)})
        except Exception as _e:
            log.warning("  Residual covariance failed: %s", _e)
            residual_cov=None
            residual_cov_order=None

    # ── Honest uncertainty-error correlation from leave-family-out OOF ──
    log.info("="*60); log.info("Uncertainty-error correlation (leave-family-out OOF)"); log.info("="*60)
    unc_err_report={}
    for lb in edict:
        d=cv_oof_unc.get(lb)
        if not d:
            unc_err_report[lb]={"spearman_rho":None,"p_value":None,"n":0,
                                "diagnostic_basis":"unavailable"}
            continue
        sg=np.asarray(d["sigma"], dtype=np.float64)
        if lb in kappa:
            sg=sg*float(kappa[lb])
        rep=uncertainty_error_correlation(d["pred"],sg,d["true"],label=lb)
        rep["diagnostic_basis"]="leave_scaffold_family_out_oof"
        rep["target_space"]=d["target_space"]
        rep["sigma_scaled_by_global_kappa"]=bool(lb in kappa)
        unc_err_report[lb]=rep
    with open(os.path.join(args.output,"uncertainty_error_correlation.json"),"w") as fjs:
        json.dump(unc_err_report,fjs,indent=2)

    # Generate
    log.info("="*60); log.info("Generating"); log.info("="*60)
    cands=gen_cands(smi_seeds,args.n_candidates,args.n_workers,
                    args.attempts_per_worker,args.exploratory,
                    args.enable_bulky,args.enable_diaza,
                    train_smiles=smi_train,
                    enable_annulation=args.enable_annulation,
                    enable_core_assembly=args.enable_core_assembly,
                    core_assembly_max_units=args.core_assembly_max_units,
                    enable_redshift_operators=args.enable_redshift_operators,
                    redshift_mode=args.redshift_mode,
                    enable_nir_ops=args.enable_nir_ops,
                    experimental_nir_ops=args.experimental_nir_ops)
    if not cands: log.error("No candidates!"); sys.exit(1)

    # v18: deep-generative augmentation (VAE / Flow / Diffusion / RL)
    # block removed. The candidate pool is now exclusively operator-
    # generated. Run-summary JSON no longer reports a "deep_generative"
    # section.

    # ── v20 (d): candidate-side GFN2-xTB geometry optimisation ──────────
    # Geometry-dependent descriptors (xTB / sTDA / Λ-Δr overlap) are computed
    # for TRAINING on B3LYP/def2-SVP geometries (validatedxyz/), but candidates
    # are built from an RDKit/MMFF embed — a train/serve geometry skew that
    # biases exactly those features. Policy (tri-state args.opt_candidate_geom):
    #   None  → AUTO: enable iff a geometry descriptor is active AND an xtb
    #           binary is available (so the default run is consistent);
    #   True  → force on;  False (--no_opt_candidate_geom) → force MMFF.
    # TRAINING geometries are never re-optimised either way.
    _geom_desc_on = bool(args.use_xtb_descriptors or args.use_stda_descriptors
                         or args.use_overlap)
    _opt_bin = (xtb_bin if ('xtb_bin' in dir() and xtb_bin)
                else (overlap_xtb_bin if ('overlap_xtb_bin' in dir() and overlap_xtb_bin)
                      else None))
    if _opt_bin is None and (_geom_desc_on or args.opt_candidate_geom):
        try:
            import xtb_descriptors as _XTBM3
            _opt_bin=_XTBM3.find_xtb(args.xtb_bin)
        except Exception as _e:
            _opt_bin=None
            log.warning("  Candidate geom-opt: no xtb binary found: %s", _e)
    if args.opt_candidate_geom is None:        # unspecified → auto policy
        _do_opt=bool(_geom_desc_on and _opt_bin); _auto=True
    else:                                       # explicitly forced on/off
        _do_opt=bool(args.opt_candidate_geom);  _auto=False
    # v23: shared candidate-geometry cache (built once, reused by xTB/sTDA/overlap).
    # Set unconditionally — the ETKDG/MMFF geometry is shared even when xtb-opt is
    # off; toggling opt yields a distinct cache key so geometries never get mixed.
    globals()["_CAND_GEOM_CACHE_DIR"]=getattr(args,"candidate_geom_cache",None)
    if _geom_desc_on and _CAND_GEOM_CACHE_DIR:
        log.info("  Candidate geometry cache (shared across xTB/sTDA/overlap): %s",
                 _CAND_GEOM_CACHE_DIR)
    if _do_opt and _opt_bin:
        globals()["_CAND_GEOM_OPT"]=True
        globals()["_CAND_GEOM_XTB_BIN"]=_opt_bin
        globals()["_CAND_GEOM_OPT_TIMEOUT"]=int(args.stda_timeout)
        log.info("="*60)
        log.info("v20: candidate geometry = GFN2-xTB --opt relaxed (%sxtb=%s)",
                 "auto — geometry descriptors active; " if _auto else "", _opt_bin)
        log.info("  (training geometries untouched — remain B3LYP/def2-SVP)")
        log.info("="*60)
    else:
        globals()["_CAND_GEOM_OPT"]=False
        globals()["_CAND_GEOM_XTB_BIN"]=None
        if _geom_desc_on:
            _why=("disabled via --no_opt_candidate_geom" if args.opt_candidate_geom is False
                  else ("no xtb binary available" if _opt_bin is None else "off"))
            log.warning("="*60)
            log.warning("TRAIN/SERVE GEOMETRY SKEW: xTB/sTDA/overlap TRAINING features use "
                        "B3LYP/def2-SVP geometries, but candidates will use RDKit/MMFF "
                        "(candidate geom-opt %s).", _why)
            log.warning("  Geometry-sensitive descriptors (OscStr, ΔE_ST, Λ/Δr) are biased; "
                        "install xtb and/or pass --opt_candidate_geom to remove the skew.")
            log.warning("="*60)

    # Descriptors
    log.info("="*60); log.info("Descriptors"); log.info("="*60)
    Xc_base,sm,vc=comp_desc(cands,dn,args.n_workers)
    # ── v22.x: optional EXTERNAL higher-fidelity BASE descriptors ─────────
    # Swap the internally-recomputed base block for the SAME external
    # (Mordred+RDKit+PaDEL) descriptor set as --data, computed/loaded HERE —
    # after valid candidates are fixed (sm/vc) but BEFORE the imputer,
    # score_cands and ranking. comp_desc's Xc_base is retained as the
    # per-candidate fallback so no candidate is dropped; the external matrix
    # follows the descriptor-gen 0.0-fill convention and is still passed through
    # the trained imputer below for safety. See
    # build_external_candidate_descriptor_matrix().
    if args.use_external_descriptors and len(sm):
        log.info("="*60)
        log.info("v22.x: EXTERNAL base descriptors (Mordred+RDKit+PaDEL) "
                 "— DEFAULT method (same as --data; candidate columns in training "
                 "order `dn`)")
        log.info("="*60)
        # Auto-detect robust_descriptor_pipeline_1.py so this works out-of-the-box
        # (unless a precomputed table or explicit script was supplied).
        if (not getattr(args, "external_descriptor_file", None)
                and not getattr(args, "descriptor_gen_script", None)):
            args.descriptor_gen_script=_autodetect_descriptor_gen_script()
            if args.descriptor_gen_script:
                log.info("  Auto-detected descriptor-generation script: %s",
                         args.descriptor_gen_script)
        # Never let descriptor generation crash the run: on any failure (no
        # script found, no Java/JVM, PaDEL error, ...) keep comp_desc()'s Xc_base
        # so candidates are still scored/ranked (with the documented imputation
        # caveat). align_external_descriptors already returns columns in `dn`
        # order, so train/serve column order is identical either way.
        try:
            Xc_base=build_external_candidate_descriptor_matrix(
                sm, dn, args, fallback=Xc_base, output_dir=args.output)
        except Exception as _ext_err:
            log.warning("="*60)
            log.warning("  EXTERNAL descriptor generation unavailable/failed "
                        "(%s: %s).", type(_ext_err).__name__, str(_ext_err)[:200])
            log.warning("  Falling back to internal comp_desc() base descriptors "
                        "— Mordred-only / PaDEL-only training columns will be "
                        "median-imputed (train/serve mismatch). Provide "
                        "--descriptor_gen_script / --external_descriptor_file and a "
                        "JRE>=8, or pass --no_use_external_descriptors to silence.")
            log.warning("="*60)
    Xc_raw_blocks=[Xc_base]
    candidate_optional_blocks=[]
    Xc=(imp.transform(Xc_base) if deployment_imp is None else None)
    if args.use_xtb_descriptors:
        log.info("  Computing xTB descriptors for %d candidates (on the fly)...", len(sm))
        Xx_raw=xtb_features_for_smiles(sm, xtb_cols, xtb_bin, args.xtb_cache,
                                       args.n_workers, timeout=600)
        Xc_raw_blocks.append(Xx_raw)
        candidate_optional_blocks.append(("xTB",Xx_raw))
        if deployment_imp is None:
            Xc=np.hstack([Xc, xtb_imp.transform(Xx_raw)])
    if args.use_stda_descriptors:
        log.info("  Computing sTDA-xTB descriptors for %d candidates (on the fly)...", len(sm))
        if stda_x4 is not None and stda_s is not None:
            Xs_raw=stda_features_for_smiles(sm, stda_cols, stda_x4, stda_s,
                                            args.stda_cache, args.n_workers,
                                            timeout=args.stda_timeout, ewin=args.stda_ewin)
        else:
            # binaries unavailable: all-NaN → training-median imputation
            Xs_raw=np.full((len(sm), len(stda_cols)), np.nan, dtype=np.float64)
            # record the 0%-real health explicitly (stda_features_for_smiles,
            # which would log it, is skipped on the missing-binary path).
            _block_health("sTDA", Xs_raw, len(sm), side="candidate")
        Xc_raw_blocks.append(Xs_raw)
        candidate_optional_blocks.append(("sTDA",Xs_raw))
        if deployment_imp is None:
            Xc=np.hstack([Xc, stda_imp.transform(Xs_raw)])
    if args.use_heavy_pos and heavy_pos_imp is not None:
        log.info("  Computing heavy-atom-position descriptors for %d candidates...", len(sm))
        Xh_raw=heavy_pos_block(sm)
        Xc_raw_blocks.append(Xh_raw)
        candidate_optional_blocks.append(("heavy-pos",Xh_raw))
        if deployment_imp is None:
            Xc=np.hstack([Xc, heavy_pos_imp.transform(Xh_raw)])
    if args.use_overlap and overlap_imp is not None:
        log.info("  Computing Λ/Δr overlap descriptors for %d candidates (on the fly)...", len(sm))
        Xo_raw=overlap_block_cands(sm, overlap_xtb_bin, args.overlap_cache,
                                   n_workers=args.n_workers, timeout=args.stda_timeout)
        Xc_raw_blocks.append(Xo_raw)
        candidate_optional_blocks.append(("overlap",Xo_raw))
        if deployment_imp is None:
            Xc=np.hstack([Xc, overlap_imp.transform(Xo_raw)])
    if deployment_imp is not None:
        Xc=_transform_deployment_blocks(Xc_raw_blocks,deployment_imp)
        log.info("  Candidate matrix transformed with deployed training-split imputer.")
    log.info("  Candidate feature matrix: %d columns", Xc.shape[1])
    candidate_integrity=_candidate_descriptor_integrity(
        candidate_optional_blocks,len(sm),min_fraction=_DESC_SUCCESS_WARN)
    n_integrity_fail=int((~candidate_integrity["ok"]).sum())
    if n_integrity_fail:
        log.warning("  [CANDIDATE DESCRIPTOR INTEGRITY] %d/%d candidates failed "
                    "at least one enabled optional block and will be excluded "
                    "from ranking (retained in audit CSVs).",
                    n_integrity_fail,len(sm))
    else:
        log.info("  Candidate descriptor integrity: all %d candidates pass %d "
                 "enabled optional block(s).",
                 len(sm),candidate_integrity["n_blocks"])

    # ── v20.1: descriptor-health summary + optional strict abort ──────────
    # Any block below --min_descriptor_success is mostly median/0-imputed
    # CONSTANTS — little/no signal, and on the CANDIDATE side it is inert for
    # ranking (train/serve mismatch). Surface it prominently so it can't pose
    # as a physics block; --strict_descriptors makes it a hard failure.
    _bad=[k for k,v in _DESCRIPTOR_HEALTH.items() if not v["ok"]]
    if _bad:
        log.warning("  [DESCRIPTOR HEALTH] %d block(s) below %.0f%% real values:",
                    len(_bad), 100*_DESC_SUCCESS_WARN)
        for k in sorted(_bad):
            v=_DESCRIPTOR_HEALTH[k]
            log.warning("      %-22s %.0f%% real (%d/%d) — mostly imputed CONSTANTS",
                        k, 100*v["frac"], v["n_ok"], v["n"])
        if args.strict_descriptors:
            sys.exit("ABORT (--strict_descriptors): descriptor block(s) below "
                     f"--min_descriptor_success={_DESC_SUCCESS_WARN:.2f}: "
                     f"{', '.join(sorted(_bad))}. They are mostly median/0-imputed "
                     "and would masquerade as a physics block. Fix the binaries / "
                     "geometries, drop the block, or lower the threshold to proceed.")
    elif _DESCRIPTOR_HEALTH:
        log.info("  Descriptor health OK: all %d enabled block(s) ≥ %.0f%% real values",
                 len(_DESCRIPTOR_HEALTH), 100*_DESC_SUCCESS_WARN)

    # ── Compute training FoM incumbent for the scalarised multi-objective EI ──
    # v20.1: the incumbent MUST be computed with the same formula the candidate
    # MC-EI uses, so dEST_fOSC drops the SOC term here too (include_soc=False).
    fom_best=None
    if args.objective in ("TADF_FoM","dEST_fOSC"):
        _inc_soc=(args.objective=="TADF_FoM")
        fom_train=tadf_figure_of_merit(y_tr_d,y_tr_1,y_tr_2,y_tr_f,
                                       dEST_unit=args.energy_units,
                                       soc_unit=args.soc_units,
                                       include_soc=_inc_soc,
                                       allow_inverted=args.allow_inverted_singlet,
                                       gap_max_eV=args.gap_max_eV)
        # Training rows whose dEST is outside the regime window receive
        # fom_train=-inf above. Take max over FINITE FoMs only so the
        # incumbent reflects the rankable training set, not -inf.
        _finite=np.isfinite(fom_train)
        fom_best=float(np.max(fom_train[_finite])) if _finite.any() else 0.0
        log.info("  Objective=%s | SOC %s | training FoM incumbent (max log10)=%.3f",
                 args.objective,
                 "included (SOC²)" if _inc_soc else
                 "EXCLUDED — deferred to external DFT (OOF R²≤0)",
                 fom_best)

    # F1 review fix: robust ΔE_ST incumbent for the minimisation-EI objectives
    # (adaptive / dEST). The literal min training ΔE_ST is ~0 (a near-degenerate
    # outlier) which collapses the EI's exploitation signal for every feasible
    # positive-gap candidate. Use the EI_INCUMBENT_PCT-th percentile of the
    # feasible (≥0, finite) training gaps instead; fall back to the literal min
    # if there are too few labelled rows.
    _dest_feas = y_tr_d[np.isfinite(y_tr_d) & (y_tr_d >= 0.0)]
    yb_dest = (float(np.percentile(_dest_feas, EI_INCUMBENT_PCT))
               if _dest_feas.size >= 20 else float(np.nanmin(y_tr_d)))
    log.info("  ΔE_ST EI incumbent = %.4f %s  (robust %g-th pct of %d feasible "
             "training gaps; literal min = %.4f)",
             yb_dest, args.energy_units, EI_INCUMBENT_PCT, _dest_feas.size,
             float(np.nanmin(y_tr_d)))

    # Score
    log.info("="*60); log.info("Scoring"); log.info("="*60)
    dfs=score_cands(Xc,vc,sm,ed,sd,et,st,e1,s1,e2,s2,ef,sf,esg,ssg,
                    yb_dest,tc,sc,adsc,Xsc,args.novelty_mode,
                    kappa=kappa, objective=args.objective,
                    energy_units=args.energy_units, soc_units=args.soc_units,
                    pred_fn=pred_fn, fom_best=fom_best,
                    residual_cov=residual_cov,
                    residual_cov_order=residual_cov_order,
                    kappa_by_family=kappa_by_family,
                    ad_hard_threshold=args.ad_hard_threshold,
                    ad_soft_threshold=args.ad_soft_threshold,
                    ad_extrapolate=args.ad_extrapolate,
                    ad_extrapolate_penalty=args.ad_extrapolate_penalty,
                    ad_extrapolate_floor=args.ad_extrapolate_floor,
                    allow_inverted_singlet=args.allow_inverted_singlet,
                    gap_max_eV=args.gap_max_eV,
                    known_core_counts=known_core_counts,
                    adaptive_min_ad=args.adaptive_min_ad,
                    adaptive_min_core_train=args.adaptive_min_core_train,
                    singlet_min_eV=args.singlet_min_eV,
                    singlet_max_eV=args.singlet_max_eV,
                    descriptor_integrity=candidate_integrity,
                    adaptive_axis_reliability=adaptive_axis_reliability,
                    adaptive_axis_ad=adaptive_axis_ad,
                    adaptive_joint_mc_samples=args.adaptive_joint_mc_samples,
                    oscstr_calibrator=oscstr_calibrator,
                    t2t1_calibrator=t2t1_calibrator)
    dfs.insert(0,"smiles",sm)
    dfs=dfs[dfs["smiles"].notna()&(dfs["smiles"]!="")].reset_index(drop=True)
    log.info("  Scored: %d",len(dfs))
    if args.objective=="adaptive":
        n_optional=int(dfs["optional_axes_enabled"].sum())
        log.info("  Adaptive optional axes: either=%d/%d, T2-T1=%d, fOSC=%d "
                 "(target-labelled exact core + target-specific AD + held-out "
                 "core reliability); DeltaEST/Singlet active for all.",
                 n_optional,len(dfs),int(dfs["T2T1_axis_enabled"].sum()),
                 int(dfs["fOSC_axis_enabled"].sum()))

    # ── (v16.1) Stricter applicability-domain gating ─────────────────
    # Hard-reject candidates with AD_score < ad_hard_threshold (zeroes
    # trust_parent so legacy rank_cands drops them naturally). Soft band
    # gets a 0.5× trust penalty. Reports counts via 'AD_hard_rejected'.
    # Strict AD gate is now applied INSIDE score_cands (before final_score
    # is formed) so the soft-band penalty genuinely affects ranking. Here we
    # only report the counts from the AD_hard_rejected flag it produced.
    n_before_ad=len(dfs)
    n_ad_hard=int(dfs.get("AD_hard_rejected", pd.Series([0]*len(dfs))).sum())
    if args.ad_extrapolate:
        n_extrap=int(dfs.get("AD_extrapolated", pd.Series([0]*len(dfs))).sum())
        log.info("  AD EXTRAPOLATION mode: %d/%d below hard threshold (AD<%.2f) "
                 "kept & down-weighted x%.2f as extrapolations (flag "
                 "AD_extrapolated); only AD<%.2f (floor) rejected; soft band "
                 "[%.2f, %.2f). Predictions for extrapolated rows are screening "
                 "hypotheses, NOT calibrated values.",
                 n_extrap, n_before_ad, args.ad_hard_threshold,
                 args.ad_extrapolate_penalty, args.ad_extrapolate_floor,
                 args.ad_hard_threshold, args.ad_soft_threshold)
    else:
        log.info("  Strict AD gate (applied in scoring): %d/%d hard-rejected "
                 "(AD<%.2f); soft-penalty band [%.2f, %.2f).",
                 n_ad_hard, n_before_ad, args.ad_hard_threshold,
                 args.ad_hard_threshold, args.ad_soft_threshold)

    # ── v20.2 review fix: feasibility audit + all-infeasible abort ──
    # If NO candidate has positive acquisition (cei == 0 everywhere) or
    # positive final_score, ranking is meaningless — the previous head(n_exploit)
    # would have silently labelled arbitrary zero-score rows as "exploit". We
    # detect that case, emit infeasible_candidates.csv with the binding
    # feasibility factor for each row, and SKIP the misleading exploit/explore/
    # control CSV writes.
    n_total = len(dfs)
    has_cei  = "cei" in dfs.columns
    has_fs   = "final_score" in dfs.columns
    n_cei_pos   = int((dfs["cei"] > 0).sum()) if has_cei else None
    n_fs_pos    = int((dfs["final_score"] > 0).sum()) if has_fs else None
    log.info("  Feasibility audit: %d/%d cei>0, %d/%d final_score>0",
             (n_cei_pos if n_cei_pos is not None else -1), n_total,
             (n_fs_pos  if n_fs_pos  is not None else -1), n_total)
    _all_infeasible = (has_fs and n_fs_pos == 0) or (has_cei and n_cei_pos == 0)
    if _all_infeasible:
        log.warning("="*60)
        log.warning("ABORT RANKING: every candidate failed at least one feasibility")
        log.warning("  gate (final_score == 0 for all %d candidates).", n_total)
        log.warning("  The exploit/explore/control queues would have promoted arbitrary")
        log.warning("  zero-score rows; they are SKIPPED. See infeasible_candidates.csv")
        log.warning("  for per-candidate diagnostics (the binding feasibility factor).")
        log.warning("="*60)
        if args.objective=="adaptive":
            _feas_candidates=("p_T2T1_applied","p_fOSC_applied",
                              "p_Singlet_window","p_dEST_feas")
        elif args.objective=="dEST_fOSC":
            _feas_candidates=("p_T2T1","p_fOSC","p_dEST_feas")
        else:
            _feas_candidates=("p_T2T1","p_fOSC","p_dEST_feas","p_SOC1","p_SOC2")
        feas_cols = [c for c in _feas_candidates if c in dfs.columns]
        diag_cols = ["smiles","parent_seed_smiles","parent_scaffold_type",
                     "pred_DeltaEST","unc_DeltaEST","pred_T2_T1","unc_T2_T1",
                     "pred_OscStr","unc_OscStr",
                     "pred_T1S1_SOC","unc_T1S1_SOC","pred_T2S1_SOC","unc_T2S1_SOC",
                     ] + feas_cols + ["cei","EI_acquisition","AD_score","AD_hard_rejected",
                     "descriptor_integrity_rejected","descriptor_failed_blocks",
                     "descriptor_min_real_fraction",
                     "trust_parent","trust_train","final_score"]
        diag_cols = [c for c in diag_cols if c in dfs.columns]
        infeas_df = dfs[diag_cols].copy()
        # Binding-constraint annotation: the smallest feasibility factor among
        # the ones actually applied for this objective.
        if feas_cols:
            Fa = dfs[feas_cols].to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                Fa_safe = np.where(np.isfinite(Fa), Fa, np.inf)
            bind_idx = np.argmin(Fa_safe, axis=1)
            infeas_df["binding_constraint"] = [feas_cols[i] for i in bind_idx]
            infeas_df["binding_value"] = Fa[np.arange(len(Fa)), bind_idx]
        # Sort least-bad first (highest cei, then highest binding_value) so the
        # CSV head shows candidates closest to feasibility.
        sort_cols = [c for c in ("cei","binding_value") if c in infeas_df.columns]
        if sort_cols:
            infeas_df = infeas_df.sort_values(sort_cols, ascending=False)
        infeas_path = os.path.join(args.output, "infeasible_candidates.csv")
        infeas_df.to_csv(infeas_path, index=False)
        log.warning("  Wrote %s (%d rows).", infeas_path, len(infeas_df))
        # Write all_scored.csv for full audit (with cei/feasibility columns), then
        # short-circuit downstream queue/diversity/QC/plotting (they would all
        # operate on zero-score data and produce misleading 'top' rankings).
        _stable_csv_columns(dfs).to_csv(
            os.path.join(args.output,"all_scored.csv"), index=False)
        log.warning("  Wrote all_scored.csv (full diagnostic). Skipping ranked_candidates / "
                    "top_diverse / queue_exploit / queue_explore / queue_control.")
        log.warning("  Likely remediation:")
        log.warning("    • Loosen --gap_max_eV (currently %.3f eV) if all candidates have "
                    "dEST predicted above the ceiling.", args.gap_max_eV)
        log.warning("    • Try --allow_inverted_singlet if you actually target the inverted regime.")
        log.warning("    • Check --T2_T1_CONSTRAINT (now %.3f eV) / --fosc_min (%.3f) / "
                    "--soc1_min (%.3f cm-1) / --soc2_min (%.3f cm-1) are not too strict.",
                    T2_T1_CONSTRAINT, FOSC_MIN, SOC1_MIN, SOC2_MIN)
        if args.objective=="adaptive":
            log.warning("    • Check adaptive Singlet window [%.3f, %.3f] eV.",
                        args.singlet_min_eV, args.singlet_max_eV)
        log.warning("    • Inspect infeasible_candidates.csv 'binding_constraint' column to see "
                    "WHICH gate is rejecting every candidate.")
        sys.exit(0)

    # ── (v16.1) Candidate queues (exploitation / exploration / control) ──
    # v23: in extrapolation mode the queue eligibility gate must match the
    # scoring gate — lower it to the extrapolation floor so the surfaced
    # out-of-domain candidates (trust>0, AD≥floor) can populate the queues
    # rather than being filtered out by the default hard threshold.
    _queue_ad_gate=(args.ad_extrapolate_floor if args.ad_extrapolate
                    else args.ad_hard_threshold)
    dfs=make_candidate_queues(dfs,
                              n_exploit=args.n_exploit,
                              n_explore=args.n_explore,
                              n_control=args.n_control,
                              ad_hard_threshold=_queue_ad_gate)
    if "queue" in dfs.columns:
        qcounts=dfs["queue"].value_counts().to_dict()
        log.info("  Queues: exploit=%d  explore=%d  control=%d",
                 int(qcounts.get("exploit",0)),
                 int(qcounts.get("explore",0)),
                 int(qcounts.get("control",0)))

    # Rank + diversity
    log.info("="*60); log.info("Ranking + Diversity"); log.info("="*60)
    dfr=rank_cands(dfs, energy_units=args.energy_units, objective=args.objective,
                   singlet_min_eV=args.singlet_min_eV,
                   singlet_max_eV=args.singlet_max_eV,
                   allow_inverted_singlet=args.allow_inverted_singlet,
                   gap_max_eV=args.gap_max_eV)
    log.info("  Ranked: %d",len(dfr))
    # review #1: if ranking is EMPTY, self-report which hard filter blocked every
    # candidate (instead of silently writing header-only ranked/top50/top_diverse
    # CSVs). This is exactly the failure mode of a misconfigured Singlet window
    # (e.g. a NIR window on blue-green chemistry).
    if len(dfr)==0:
        log.warning("="*60)
        log.warning("EMPTY RANKING: rank_cands kept 0/%d candidates — every candidate "
                    "failed at least one HARD property filter.", len(dfs))
        log.warning("  Per-filter pass counts (fewest first = the binding constraint):")
        for _name,_np,_nt in diagnose_rank_filters(
                dfs, args.energy_units, args.objective, args.singlet_min_eV,
                args.singlet_max_eV, args.allow_inverted_singlet, args.gap_max_eV):
            _flag = "  <<< BLOCKS ALL" if _np==0 else ""
            log.warning("      %-34s %5d/%d pass%s", _name, _np, _nt, _flag)
        try:
            _ipath,_in,_gm=write_infeasible_report(dfs, args.output, args.objective)
            log.warning("  Wrote %s (%d rows) with per-candidate 'binding_constraint'.",
                        _ipath, _in)
        except Exception as _e:
            log.warning("  (could not write infeasible_candidates.csv: %s)", _e)
        log.warning("  ranked_candidates / top50 / top_diverse will be EMPTY until the "
                    "0-pass filter above is relaxed (e.g. widen the Singlet window to "
                    "overlap the predicted S1 range, or lower --gap_max_eV/T2-T1 limits).")
        log.warning("="*60)
    dfr=div_select(dfr,args.top_diverse_n,args.diversity_lambda,
                   max_per_parent=args.max_per_parent,
                   max_per_family=args.max_per_scaffold_family)
    nd=dfr["diversity_selected"].sum(); log.info("  Diverse: %d",nd)

    # Save core outputs.
    # v17 (#50): route through _stable_csv_columns so the on-disk header
    # is identical across runs (missing columns padded with NaN, extras
    # appended at the end). Downstream tools can pin to the canonical
    # schema in _SCORED_CSV_SCHEMA without breaking when an optional
    # gate (AD, queue, QC, …) is skipped or its output column is absent.
    _stable_csv_columns(dfs).to_csv(
        os.path.join(args.output,"all_scored.csv"),index=False)
    _stable_csv_columns(dfr).to_csv(os.path.join(args.output,"ranked_candidates.csv"))
    dfd=dfr[dfr["diversity_selected"]].head(args.top_diverse_n)
    _stable_csv_columns(dfd).to_csv(os.path.join(args.output,"top_diverse_candidates.csv"))
    _stable_csv_columns(dfr.head(50)).to_csv(
        os.path.join(args.output,"top50_candidates.csv"))

    # ── (v16.1) Per-queue CSVs ───────────────────────────────────────
    queue_summary={}
    if "queue" in dfs.columns:
        for qtag in ("exploit","explore","control"):
            qsub=dfs[dfs["queue"]==qtag].copy()
            if len(qsub)>0:
                qsub=qsub.sort_values("final_score" if qtag!="explore" else "novelty_score",
                                       ascending=False)
                _stable_csv_columns(qsub).to_csv(
                    os.path.join(args.output, f"queue_{qtag}.csv"), index=False)
            queue_summary[qtag]={"n":int(len(qsub))}
        log.info("  queue_*.csv saved (%s)", queue_summary)

    # ─── Validation export (Part 6) ───
    if len(dfd)>0:
        vq_cols=["smiles","parent_seed_smiles","parent_scaffold_type",
                 "final_score","validation_priority_score","novelty_score",
                 "subst_topo_novelty","core_topology_distance_to_parent",
                 "AD_score","trust_parent","trust_train",
                 "descriptor_integrity_rejected","descriptor_failed_blocks",
                 "descriptor_min_real_fraction",
                  "known_core","murcko_core_train_count","high_AD",
                  "optional_axes_enabled","adaptive_objective_mode",
                  "pred_DeltaEST","pred_T2_T1","pred_OscStr",
                 "pred_T1S1_SOC","pred_T2S1_SOC","pred_Singlets",
                 "score_large_T1S1_SOC","score_large_T2S1_SOC",
                 "unc_DeltaEST","unc_T2_T1",
                 "core_n_donor","core_n_acceptor","core_size","core_sym_index",
                 "subst_topo_sig","sym_pattern_sig"]
        vq_cols=[c for c in vq_cols if c in dfd.columns]
        vq=dfd[vq_cols].copy()
        vq["validation_priority"]=range(1,len(vq)+1)
        vq.to_csv(os.path.join(args.output,"export_validation_queue.csv"),index=False)
        log.info("  Validation queue: %d molecules exported",len(vq))

    # ─── Topology summary (Part 11) ───
    if len(dfd)>0:
        topo_cols=["smiles","subst_topo_sig","sym_pattern_sig",
                   "subst_topo_dist_parent","subst_topo_dist_seed_family",
                   "subst_topo_dist_shortlist","subst_topo_novelty",
                   "core_topology_distance_to_parent","core_topology_distance_to_seed_family",
                   "core_topo_novelty","core_n_donor",
                   "core_n_acceptor","core_size","core_sym_index",
                   "core_n_perim_expand","core_n_overlap","parent_scaffold_type"]
        topo_cols=[c for c in topo_cols if c in dfd.columns]
        dfd[topo_cols].to_csv(os.path.join(args.output,"topology_summary.csv"),index=False)

    # ─── QC results reimport (Part 4: reconciliation) ───
    qc_merged=False
    # Validation tier tags
    dfd["validation_tier"]="Tier1_surrogate"
    if args.qc_results_file:
        log.info("="*60); log.info("QC Reconciliation"); log.info("="*60)
        try:
            _qc_header=pd.read_csv(args.qc_results_file,nrows=0).columns
            unit_contracts["qc_results"]=_verify_external_unit_contract(
                args.qc_results_file,
                _expected_external_units(_qc_header,args.energy_units,args.soc_units),
                allow_missing=args.allow_missing_unit_contract,
                label="QC results file")
        except Exception as exc:
            sys.exit(f"ABORT: QC-results unit contract verification failed: {exc}")
        try:
            qcdf=pd.read_csv(args.qc_results_file)
            if "smiles" in qcdf.columns:
                qc_can={}
                for _,row in qcdf.iterrows():
                    m=MolFromSmiles(str(row["smiles"]))
                    if m: qc_can[MolToSmiles(m)]=row.to_dict()
                qc_cols=[c for c in qcdf.columns if c!="smiles"]
                for qc in qc_cols: dfd[f"qc_{qc}"]=None
                n_matched=0
                for idx,row in dfd.iterrows():
                    m=MolFromSmiles(row["smiles"])
                    if m:
                        csmi=MolToSmiles(m)
                        if csmi in qc_can:
                            for qc in qc_cols:
                                dfd.at[idx,f"qc_{qc}"]=qc_can[csmi].get(qc)
                            n_matched+=1
                            dfd.at[idx,"validation_tier"]="Tier3_qc_merged"
                log.info("  Matched %d / %d to QC",n_matched,len(dfd))
                # Discrepancy + concordance flags. Threshold is unit-aware
                # via _CONCORD_DEFAULT (interpreted in the user-declared units
                # of the corresponding column).
                #
                # v17 fixes:
                #   (1) score_cands writes prediction columns with
                #       *underscored* identifier-safe names (pred_T2_T1,
                #       pred_T1S1_SOC, pred_T2S1_SOC) — but this loop
                #       previously built `pred_{tgt}` directly, producing
                #       pred_T2-T1 etc. that NEVER matched. The fix uses
                #       an explicit mapping.
                #   (2) The concordance flag was never assigned True
                #       because the prior "if cur is None: cur=True"
                #       reassigned a LOCAL variable, then the
                #       "if cur is None: dfd[...]=True" branch was dead.
                #       Rewritten as a clean per-row verdict that
                #       monotonically combines per-target outcomes
                #       (False overrides marginal overrides True).
                _PRED_COL_FOR={"DeltaEST":"pred_DeltaEST","T2-T1":"pred_T2_T1",
                               "T1-S1(SOC)":"pred_T1S1_SOC",
                               "T2-S1(SOC)":"pred_T2S1_SOC",
                               "OscStr":"pred_OscStr","Singlets":"pred_Singlets"}
                disc={}; dfd["qc_concordant"]=None
                for tgt in ["DeltaEST","T2-T1","OscStr","T1-S1(SOC)","T2-S1(SOC)","Singlets"]:
                    pcol=_PRED_COL_FOR.get(tgt, f"pred_{tgt}")
                    qcol=f"qc_{tgt}"
                    if pcol in dfd.columns and qcol in dfd.columns:
                        valid=dfd.dropna(subset=[pcol,qcol])
                        if len(valid)>0:
                            delta=(valid[pcol].astype(float)-valid[qcol].astype(float)).abs()
                            disc[tgt]={"n":int(len(valid)),
                                "mean_abs_discrepancy":float(delta.mean()),
                                "max_abs_discrepancy":float(delta.max())}
                            # v20.1: _CONCORD_DEFAULT is in INTERNAL units
                            # (eV for energy targets, cm⁻¹ for SOC). Convert the
                            # threshold INTO the user-declared units so the
                            # concordance verdict is invariant to
                            # --energy_units / --soc_units (pred & qc are both in
                            # user units). OscStr is dimensionless.
                            thresh=_CONCORD_DEFAULT.get(tgt,0.15)
                            if tgt in ("DeltaEST","T2-T1","Singlets"):
                                thresh/= _EV_FROM[args.energy_units]
                            elif tgt in ("T1-S1(SOC)","T2-S1(SOC)"):
                                thresh/= _SOC_FROM[args.soc_units]
                            for vi in valid.index:
                                d=abs(float(dfd.at[vi,pcol])-float(dfd.at[vi,qcol]))
                                # Per-target verdict for this row.
                                if d>thresh*2:    verdict=False
                                elif d>thresh:    verdict="marginal"
                                else:             verdict=True
                                cur=dfd.at[vi,"qc_concordant"]
                                # Monotone combine: False > marginal > True.
                                if cur is None:
                                    dfd.at[vi,"qc_concordant"]=verdict
                                elif cur is False:
                                    pass
                                elif verdict is False:
                                    dfd.at[vi,"qc_concordant"]=False
                                elif cur=="marginal":
                                    pass
                                elif verdict=="marginal":
                                    dfd.at[vi,"qc_concordant"]="marginal"
                                # else: cur==True and verdict==True → stays True
                # v17 (#50): canonical-schema-first ordering; qc_* and
                # other extras appear after the canonical block in their
                # original order.
                _stable_csv_columns(dfd).to_csv(
                    os.path.join(args.output,"validation_merged_results.csv"),index=False)
                if disc:
                    with open(os.path.join(args.output,"qc_discrepancy_summary.json"),"w") as f:
                        json.dump(disc,f,indent=2)
                    log.info("  QC discrepancy summary saved (%d targets)",len(disc))
                qc_merged=True
            else:
                log.warning("  QC file lacks 'smiles' column")
        except Exception as e:
            log.warning("  QC merge failed: %s",e)
    # Mark unmatched as Tier2 if QC was requested but not matched
    if args.qc_results_file and qc_merged:
        dfd.loc[dfd["validation_tier"]=="Tier1_surrogate","validation_tier"]="Tier2_qc_requested"

    # ─── Benchmark predictions (Part 4: labeled evaluation) ───
    bench_summary={}; bench_metrics={}
    if args.benchmark_file:
        log.info("="*60); log.info("Benchmark evaluation"); log.info("="*60)
        if args.benchmark_file.endswith(".xlsx"):
            try:
                _bench_header=pd.read_excel(args.benchmark_file,nrows=0).columns
                unit_contracts["benchmark"]=_verify_external_unit_contract(
                    args.benchmark_file,
                    _expected_external_units(
                        _bench_header,args.energy_units,args.soc_units),
                    allow_missing=args.allow_missing_unit_contract,
                    label="labeled benchmark file")
            except Exception as exc:
                sys.exit(
                    f"ABORT: benchmark unit contract verification failed: {exc}")
        try:
            if args.benchmark_file.endswith(".xlsx"):
                bf=pd.read_excel(args.benchmark_file)
                bsmi=bf.iloc[:,1 if bf.shape[1]>1 else 0].dropna().astype(str).tolist()
            else:
                bf=None
                with open(args.benchmark_file) as f:
                    bsmi=[l.strip() for l in f if l.strip()]
            log.info("  Loaded %d benchmark SMILES",len(bsmi))
            # Check if benchmark file has labeled targets
            labels_df=bf if (bf is not None and bf.shape[1]>2) else None
            if labels_df is not None:
                log.info("  Labeled benchmark detected (%d columns)",bf.shape[1])
            # v20.1 fix: apply the SAME on-the-fly augmentation (xTB / sTDA /
            # heavy-pos / overlap) the deployed surrogates were trained with, so
            # the benchmark feature matrix matches the model's column space.
            # Mirrors the candidate augmentation block exactly.
            def _augment_bench(_smi):
                blocks=[]
                if args.use_xtb_descriptors and xtb_cols is not None and xtb_imp is not None:
                    Xx=xtb_features_for_smiles(_smi, xtb_cols, xtb_bin, args.xtb_cache,
                                               args.n_workers, timeout=600)
                    blocks.append(Xx if deployment_imp is not None else xtb_imp.transform(Xx))
                if args.use_stda_descriptors and stda_cols is not None and stda_imp is not None:
                    if stda_x4 is not None and stda_s is not None:
                        Xs=stda_features_for_smiles(_smi, stda_cols, stda_x4, stda_s,
                                                    args.stda_cache, args.n_workers,
                                                    timeout=args.stda_timeout, ewin=args.stda_ewin)
                    else:
                        Xs=np.full((len(_smi), len(stda_cols)), np.nan, dtype=np.float64)
                    blocks.append(Xs if deployment_imp is not None else stda_imp.transform(Xs))
                if args.use_heavy_pos and heavy_pos_imp is not None:
                    Xh=heavy_pos_block(_smi)
                    blocks.append(Xh if deployment_imp is not None else heavy_pos_imp.transform(Xh))
                if args.use_overlap and overlap_imp is not None:
                    Xo=overlap_block_cands(_smi, overlap_xtb_bin, args.overlap_cache,
                                           n_workers=args.n_workers, timeout=args.stda_timeout)
                    blocks.append(Xo if deployment_imp is not None else overlap_imp.transform(Xo))
                return np.hstack(blocks) if blocks else None
            bdf,bench_metrics=predict_benchmark(bsmi,edict,dn,imp,
                                                min(args.n_workers,4),labels_df,
                                                pred_fn=pred_fn, augment_fn=_augment_bench,
                                                deployment_imputer=deployment_imp)
            if len(bdf)>0:
                bdf.to_csv(os.path.join(args.output,"benchmark_predictions.csv"),index=False)
                log.info("  Predictions saved: %d rows",len(bdf))
            if bench_metrics:
                with open(os.path.join(args.output,"benchmark_metrics.json"),"w") as f:
                    json.dump(bench_metrics,f,indent=2)
                log.info("  benchmark_metrics.json saved with %d targets",len(bench_metrics))
            bench_summary=bench_metrics
        except Exception as e:
            log.warning("  Benchmark failed: %s",e)

    if len(dfd)>0:
        log.info("\n"+"="*60); log.info("TOP 10 DIVERSE"); log.info("="*60)
        for i,row in dfd.head(10).iterrows():
            log.info("  #%2d │ ΔEST=%.3f T2T1=%.3f fOSC=%.3f Nov=%.2f AD=%.2f │ %s",
                     i,row["pred_DeltaEST"],row["pred_T2_T1"],row["pred_OscStr"],
                     row["novelty_score"],row["AD_score"],row["smiles"][:35])

    # ─── (v16.1) Interpretability report ────────────────────────────
    log.info("="*60); log.info("Interpretability report"); log.info("="*60)
    try:
        interp_summary=interpretability_report(edict, feature_names, args.output,
                                                top_k=20, pred_fn=pred_fn)
    except Exception as _e:
        log.warning("  Interpretability report failed: %s", _e)
        interp_summary={}

    # ─── (v16.1) Active-learning validation history ─────────────────
    log.info("="*60); log.info("Active-learning validation history"); log.info("="*60)
    history_path=(args.validation_history_file
                  or os.path.join(args.output, "validation_history.json"))
    try:
        # Build a QC dataframe for matching (if QC was supplied this run).
        _qc_for_history=None
        if args.qc_results_file:
            try:
                _qc_for_history=pd.read_csv(args.qc_results_file)
            except Exception:
                _qc_for_history=None
        run_id=time.strftime("%Y%m%dT%H%M%S")
        update_validation_history(history_path, run_id, dfd if len(dfd)>0 else dfr,
                                   qc_df=_qc_for_history,
                                   top_n=max(args.top_diverse_n, 50))
        history_summary=summarize_validation_history(history_path)
        if history_summary:
            n_runs=len(history_summary)
        elif os.path.isfile(history_path):
            try:
                with open(history_path) as _hf:
                    n_runs=len(json.load(_hf).get("runs",[]))
            except Exception:
                n_runs=0
        else:
            n_runs=0
        log.info("  History updated: %s (runs=%d)", history_path, n_runs)
    except Exception as _e:
        log.warning("  Validation history update failed: %s", _e)
        history_summary=[]

    # ─── Publication diagnostic plots (Part 6) ───
    try:
        if len(dfs)>10:
            # Novelty vs AD scatter
            fig,ax=plt.subplots(figsize=(5,4))
            ax.scatter(dfs["AD_score"],dfs["novelty_score"],s=8,alpha=0.4,c='#2166ac')
            ax.set_xlabel("AD Score"); ax.set_ylabel("Novelty Score")
            ax.set_title("Novelty vs Applicability Domain"); ax.grid(True,alpha=0.2)
            fig.tight_layout()
            fig.savefig(os.path.join(args.output,"novelty_vs_AD.png"),dpi=150)
            plt.close(fig)
            # Parent-core similarity vs final_score
            fig,ax=plt.subplots(figsize=(5,4))
            ax.scatter(dfs["parent_tanimoto_core"],dfs["final_score"],s=8,alpha=0.4,c='#b2182b')
            ax.set_xlabel("Parent Core Similarity"); ax.set_ylabel("Final Score")
            ax.set_title("Parent-Core Similarity vs Final Score"); ax.grid(True,alpha=0.2)
            fig.tight_layout()
            fig.savefig(os.path.join(args.output,"parent_core_vs_score.png"),dpi=150)
            plt.close(fig)
            # Scaffold family barplot for diverse shortlist
            if len(dfd)>0 and "parent_scaffold_type" in dfd.columns:
                fig,ax=plt.subplots(figsize=(5,3))
                dfd["parent_scaffold_type"].value_counts().plot.bar(ax=ax,color='#4393c3')
                ax.set_ylabel("Count"); ax.set_title("Scaffold Families in Shortlist")
                fig.tight_layout()
                fig.savefig(os.path.join(args.output,"scaffold_family_barplot.png"),dpi=150)
                plt.close(fig)
            log.info("  Diagnostic plots saved")
    except Exception as e:
        log.warning("  Diagnostic plots failed: %s",e)

    elapsed=time.time()-t0
    log.info("\n"+"="*60); log.info("DONE (%.1f min)",elapsed/60); log.info("="*60)

    # ─── Metadata (Part 11) ───
    npr=int((dfs["trust_parent"]==0).sum()); ntr=int((dfs["trust_train"]==0).sum())
    ncf=int((dfs["core_fp_valid"]==0).sum())
    ncir=int((dfs["core_invalid_risk"]>0).sum())
    usig=dfd["subst_topo_sig"].nunique() if len(dfd)>0 else 0
    sfam=dfd["parent_scaffold_type"].value_counts().to_dict() if len(dfd)>0 else {}
    # Unique core-topology states
    uctopo=0
    if len(dfd)>0:
        ct_cols=[c for c in ["core_n_donor","core_n_acceptor","core_size"] if c in dfd.columns]
        if ct_cols: uctopo=dfd[ct_cols].drop_duplicates().shape[0]
    adaptive_reliability_meta={
        axis:{
            "target":rec["label"],
            "strict_core_oof_R2":rec["global_oof_R2"],
            "strict_core_oof_MAE":rec["global_oof_MAE"],
            "core_MAE_limit":rec["core_mae_limit"],
            "min_strict_core_oof_R2":rec["min_oof_R2"],
            "min_held_out_core_rows":rec["min_core_eval_rows"],
            "n_target_labelled_model_train":int(sum(rec["core_counts"].values())),
            "n_reliable_exact_cores":rec["n_reliable_cores"],
            "reliable_exact_cores":sorted(rec["reliable_cores"]),
            "evidence_partition":(
                "deployed model-training partition only"
                if tr_idx is not None else "full training data"),
        }
        for axis,rec in adaptive_axis_reliability.items()
    }
    training_label_counts={
        "rows_with_any_target":int(len(yd)),
        "complete_case_rows":int(np.isfinite(
            np.column_stack([yd,yt,ys1,ys2,yf,ysg])).all(axis=1).sum()),
        "per_target":{
            "DeltaEST":int(np.isfinite(yd).sum()),
            "T2-T1":int(np.isfinite(yt).sum()),
            "T1-S1(SOC)":int(np.isfinite(ys1).sum()),
            "T2-S1(SOC)":int(np.isfinite(ys2).sum()),
            "OscStr":int(np.isfinite(yf).sum()),
            "Singlets":int(np.isfinite(ysg).sum()),
        },
        "model_policy":"independent per-target finite-label training",
    }
    reproducibility_manifest=_build_reproducibility_manifest(
        args,
        unit_contracts=unit_contracts,
        executable_paths={
            "xtb":xtb_bin,
            "xtb4stda":stda_x4,
            "stda":stda_s,
            "overlap_xtb":overlap_xtb_bin,
            "candidate_geometry_xtb":_CAND_GEOM_XTB_BIN,
        })
    reproducibility_path=os.path.join(args.output,"reproducibility_manifest.json")
    with open(reproducibility_path,"w",encoding="utf-8") as f:
        json.dump(reproducibility_manifest,f,indent=2)
    reproducibility_summary={
        "schema":reproducibility_manifest["schema"],
        "path":os.path.abspath(reproducibility_path),
        "sha256":_sha256_file(reproducibility_path),
        "input_file_count":len(reproducibility_manifest["input_files"]),
        "source_file_count":len(reproducibility_manifest["source_files"]),
    }

    meta={"version":"v21","novelty_mode":args.novelty_mode,
          "objective":args.objective,
          "acquisition":{
              "objective":args.objective,
              "formula":("EI(DeltaEST) * joint probability of active constraints; "
                         "fOSC/T2-T1 are active independently only with target-"
                         "specific labelled-core, AD, and held-out-core evidence"
                         if args.objective=="adaptive" else
                         "log10(fOSC) + 2*log10(SOC) - 2*log10(dEST)"
                         if args.objective=="TADF_FoM" else
                         "log10(fOSC) - 2*log10(dEST)  [SOC excluded]"
                         if args.objective=="dEST_fOSC" else
                         "ΔE_ST minimisation EI"),
              "soc_role":("DEFERRED to external DFT validation - neither optimised "
                          "nor gated; pred_*/unc_* and base-rate-corrected score_large_* "
                          "screening estimates reported only"
                          if args.objective=="adaptive" else
                          "optimised (SOC^2 term + large-SOC classifier-score gates)"
                          if args.objective=="TADF_FoM" else
                          "DEFERRED to external DFT validation — neither optimised "
                          "nor gated; pred_*/unc_* and base-rate-corrected score_large_* "
                          "screening estimates reported only"
                          if args.objective=="dEST_fOSC" else "n/a"),
              "rationale":("Adaptive reliability policy: DeltaEST and Singlets are "
                           "used for every candidate. fOSC and T2-T1 are enabled "
                           "independently only when their own target-labelled exact "
                           "Murcko core, target-specific AD, positive strict-core OOF "
                           "signal, and held-out exact-core MAE support them. Outside "
                           "that local domain their factors are neutral. SOC remains "
                           "deferred."
                           if args.objective=="adaptive" else
                           "Legacy objective selected; see objective-specific formula."),
              "adaptive_policy":{
                  "active":bool(args.objective=="adaptive"),
                  "singlet_window_eV":[float(args.singlet_min_eV),
                                       float(args.singlet_max_eV)],
                  "min_AD":float(args.adaptive_min_ad),
                  "min_exact_core_training_rows":int(args.adaptive_min_core_train),
                  "min_held_out_core_rows":int(args.adaptive_min_core_eval),
                  "known_core_definition":"exact canonical Murcko scaffold key",
                  "AD_reference":"separate target-labelled descriptor/fingerprint "
                                 "reference and predictive uncertainty per optional axis",
                  "optional_axes":["fOSC","T2-T1"],
                  "always_active_axes":["DeltaEST","Singlets"],
                  "n_known_core":int(dfs["known_core"].sum()),
                  "n_high_AD":int(dfs["high_AD"].sum()),
                  "n_optional_axes_enabled":int(dfs["optional_axes_enabled"].sum()),
                  "n_T2T1_axis_enabled":int(dfs["T2T1_axis_enabled"].sum()),
                  "n_fOSC_axis_enabled":int(dfs["fOSC_axis_enabled"].sum()),
                  "reliability_evidence":adaptive_reliability_meta,
                  "fraction_optional_axes_enabled":float(
                      dfs["optional_axes_enabled"].mean()) if len(dfs) else 0.0}},
          "surrogate":("GPR" if args.use_gpr
                       else ("Stacked-XGB+Ridge" if args.enable_stacking
                             else "bagged-XGB")),
          "units":{"energy":args.energy_units,"soc":args.soc_units},
          "unit_contracts":unit_contracts,
          "reproducibility":reproducibility_summary,
          "training_labels":training_label_counts,
          "seeds_separate":seeds_separate,
          "benchmark_provided":args.benchmark_file is not None,
          "ranking_mode":"integrated_final_score",
          "xtb_descriptors":{"enabled":bool(args.use_xtb_descriptors),
                             "file":(args.xtb_descriptors_file if args.use_xtb_descriptors else None),
                             "n_features":(len(xtb_cols) if xtb_cols else 0),
                             "training_csv_provenance":_TRAIN_DESCRIPTOR_PROVENANCE.get("xtb")},
          "stda_descriptors":{"enabled":bool(args.use_stda_descriptors),
                              "file":(args.stda_descriptors_file if args.use_stda_descriptors else None),
                              "n_features":(len(stda_cols) if stda_cols else 0),
                              "ewin_eV":args.stda_ewin,
                              "configuration_similarity_definition":(
                                  "cosine similarity between normalised squared-"
                                  "amplitude configuration-weight distributions; "
                                  "not a signed CI-vector, wavefunction, or "
                                  "transition-density overlap"
                                  if args.use_stda_descriptors else None),
                              "training_csv_provenance":_TRAIN_DESCRIPTOR_PROVENANCE.get("stda")},
          "external_descriptors":{"enabled":bool(args.use_external_descriptors),
                                  "source":("precomputed_file" if args.external_descriptor_file
                                            else ("generated" if args.use_external_descriptors
                                                  else None)),
                                  "file":args.external_descriptor_file,
                                  "descriptor_gen_script":args.descriptor_gen_script,
                                  "reference_xlsx":(args.data if args.use_external_descriptors else None),
                                  "fill_value":float(args.external_descriptor_fill),
                                  "alignment":"canonical_smiles",
                                  "note":("external Mordred+RDKit+PaDEL base descriptors "
                                          "aligned to training columns BEFORE prediction/"
                                          "ranking; missing cells 0.0-filled then passed "
                                          "through the trained median imputer; unmatched "
                                          "candidates fall back to internal comp_desc"
                                          if args.use_external_descriptors else None),
                                  "stats":(dict(_EXTERNAL_DESCRIPTOR_INFO)
                                           if _EXTERNAL_DESCRIPTOR_INFO else None)},
          "soc_modeling":{"hurdle":bool(args.soc_hurdle),
                          "active_threshold_cm1":float(args.soc_active_threshold),
                          "active_threshold_model_units":float(soc_active_threshold_model),
                          "model_units":args.soc_units,
                          "asinh_transform":bool(args.asinh_soc),
                          "force_xgb":bool(args.soc_xgb),
                          "score_large_columns":("base-rate-corrected XGBClassifier screening "
                                                 "estimates for P(SOC>active_threshold); class-prior "
                                                 "distortion is removed, but conditional calibration "
                                                 "is not guaranteed"),
                          "note":("v20: SOC = two-stage hurdle "
                                  "[base-rate-corrected classifier estimate for SOC>thr "
                                  "× asinh-XGB regressor on active "
                                  "subset], returns linear values in --soc_units; "
                                  "SOC CV R² reported in LINEAR space. Set --no_soc_hurdle "
                                  "for the v19 single-regressor path.")},
          "gp_alpha":float(args.gp_alpha),
          "heavy_pos_features":{"enabled":bool(args.use_heavy_pos),
                                "n_features":(len(_HEAVY_POS_COLS) if args.use_heavy_pos else 0)},
          "overlap_descriptors":{"enabled":bool(args.use_overlap),
                                 "available":(_STDAOV is not None),
                                 "n_features":(len(_OVERLAP_COLS) if args.use_overlap else 0),
                                 "xyz_dir":(args.overlap_xyz_dir if args.use_overlap else None),
                                 "population_model":(getattr(_STDAOV,"POPULATION_MODEL",None)
                                                     if args.use_overlap and _STDAOV is not None else None),
                                 "soc_weighting_model":(
                                     getattr(_STDAOV,"SOC_WEIGHTING_MODEL",None)
                                     if args.use_overlap and _STDAOV is not None else None),
                                 "note":("Atom-condensed MO-coefficient screening heuristics; "
                                         "no AO overlap matrix, not Mulliken/Lowdin "
                                         "populations. SOC-density features use "
                                         "empirical valence zeta constants where "
                                         "tabulated and a Z^2 fallback, never Z^4.")
                                        if args.use_overlap else None},
          "candidate_geom_opt":{"enabled":bool(_CAND_GEOM_OPT),
                                "auto_default":(args.opt_candidate_geom is None),
                                "user_override":(None if args.opt_candidate_geom is None
                                                 else bool(args.opt_candidate_geom)),
                                "method":("GFN2-xTB --opt normal" if _CAND_GEOM_OPT else None),
                                "xtb_bin":(_CAND_GEOM_XTB_BIN if _CAND_GEOM_OPT else None),
                                "train_serve_geometry_skew":bool(
                                    (args.use_xtb_descriptors or args.use_stda_descriptors
                                     or args.use_overlap) and not _CAND_GEOM_OPT),
                                "note":("Candidate geometries xtb-opt'd toward "
                                        "the B3LYP/def2-SVP level used for "
                                        "training features; training geometries "
                                        "untouched. When geometry descriptors are "
                                        "active but this is off, train/serve "
                                        "geometry skew remains (flagged above).")},
          "feature_selection":{"targets":sorted(fs_targets) if fs_targets else [],
                               "top_k_per_target":{t:_topk_for(t) for t in sorted(fs_targets)} if fs_targets else {},
                               "top_k_default":int(_topk_default),
                               "note":("Per-target top-k XGB-importance feature "
                                       "selection; chosen per CV fold (leakage-"
                                       "free) and on the full set for deployment. "
                                       "Energy-difference/fOSC targets use k=40; "
                                       "heavy-tailed SOC targets use k=20; "
                                       "Singlets excluded (selection hurts it).")},
          "cv_preprocessing":{"imputation":"median fitted inside each CV train fold",
                              "raw_missing_cells":int(cv_missing),
                              "deployment_imputation":(
                                  "median fitted on conformal model-training split; "
                                  "same imputer used for candidates/benchmarks"
                                  if deployment_imp is not None else
                                  "per-block median fitted on full training matrix for final models/candidates")},
          "total_features":int(X.shape[1]),
          # v20.1: per-block real-value fraction (train & candidate). A block
          # with ok=False is mostly median/0-imputed — scientifically inert and
          # (candidate side) a train/serve mismatch. min_real_fraction is the
          # --min_descriptor_success gate; strict aborts when any block fails.
          "descriptor_health":{
              "min_real_fraction":float(_DESC_SUCCESS_WARN),
              "strict":bool(args.strict_descriptors),
              "blocks":{k:v for k,v in _DESCRIPTOR_HEALTH.items()},
              "any_below_threshold":any(not v["ok"] for v in _DESCRIPTOR_HEALTH.values()),
              "candidate_integrity_gate":{
                  "enabled_optional_blocks":int(candidate_integrity["n_blocks"]),
                  "n_rejected":int((~candidate_integrity["ok"]).sum()),
                  "fraction_rejected":float((~candidate_integrity["ok"]).mean())
                      if len(candidate_integrity["ok"]) else 0.0,
                  "rule":"each enabled optional block must contain at least one "
                         "finite value and meet min_real_fraction per candidate; "
                         "failed rows remain in audit CSVs but are excluded from ranking"}},
          "validation":{
              "mode":"external_manual",
              "note":("Pipeline performs NO QC/DFT/experimental validation. "
                      "It emits surrogate predictions (Tier1_surrogate) and "
                      "prioritised candidate queues; the user validates "
                      "selected candidates externally and feeds results back "
                      "via --qc_results_file (merged as Tier3_qc_merged) and "
                      "--validation_history_file (cross-run active-learning "
                      "MAE tracking)."),
              "qc_results_file":args.qc_results_file,
              "validation_history_file":history_path,
              "qc_merged_this_run":bool(args.qc_results_file and qc_merged),
              "tiers":["Tier1_surrogate","Tier2_qc_requested","Tier3_qc_merged"]},
          "annulation_active":bool(args.enable_annulation),
          "core_assembly_active":bool(args.enable_core_assembly),
          "redshift_operators_active":bool(args.enable_redshift_operators),
          "redshift_mode":args.redshift_mode,
          "redshift_operator_weights":_redshift_weight_report(
              args.enable_annulation, args.enable_core_assembly,
              args.enable_redshift_operators, args.redshift_mode,
              args.enable_nir_ops, args.experimental_nir_ops),
          "nir_ops_active":bool(args.enable_nir_ops),
          "experimental_nir_ops_active":bool(args.experimental_nir_ops),
          "redshift_subtype_counts":(
              {str(k):int(v) for k,v in dfs["redshift_subtype"].value_counts().items() if str(k)}
              if "redshift_subtype" in dfs.columns else {}),
          "redshift_high_risk_count":(
              int(dfs["redshift_high_risk"].sum())
              if "redshift_high_risk" in dfs.columns else 0),
          # v23: post-hoc OOF mean calibration of OscStr (post-hoc readout
          # correction of prediction compression, NOT a physical descriptor).
          # None when --calibrate_oscstr_mean is off or OOF was insufficient.
          "oscstr_mean_calibration":oscstr_calibrator,
          # v23: post-hoc OOF mean calibration of T2-T1 (post-hoc readout
          # correction of prediction compression, NOT a physical descriptor).
          # None when --calibrate_t2t1_mean is off or OOF was insufficient.
          "t2t1_mean_calibration":t2t1_calibrator,
          "ad_extrapolate_active":bool(args.ad_extrapolate),
          "conformal_kappa":kappa if kappa else None,
          "scaffold_families_supported":[SF.BN,SF.BO,SF.CO,SF.SE,SF.TE,
                                          SF.PO,SF.PS,SF.PSE,SF.NO,SF.N_PAH,SF.OT],
          "donor_library":[d[0] for d in _DONOR_CACHE],
          "trust":{"max_whole_sim_train":MAX_WHOLE_SIM_TRAIN,
                   "min_core_sim_train":MIN_CORE_SIM_TRAIN,
                   "min_core_sim_parent":MIN_CORE_SIM_PARENT},
          "diversity":{"lambda":args.diversity_lambda,"top_n":args.top_diverse_n,
                       "max_per_parent":args.max_per_parent,
                       "max_per_family":args.max_per_scaffold_family},
          "rejections":{"parent_drift":npr,"train_drift":ntr,
                        "invalid_core_fp":ncf,"core_invalid_risk_kept":ncir},
          "novelty_stats":{"mean":float(dfs["novelty_score"].mean()),
                           "q25":float(dfs["novelty_score"].quantile(0.25)),
                           "q75":float(dfs["novelty_score"].quantile(0.75))},
          "AD_stats":{"mean":float(dfs["AD_score"].mean()),
                      "q25":float(dfs["AD_score"].quantile(0.25)),
                      "q75":float(dfs["AD_score"].quantile(0.75))},
          "parent_core_stats":{"mean":float(dfs["parent_tanimoto_core"].mean()),
                               "q25":float(dfs["parent_tanimoto_core"].quantile(0.25))},
          "shortlist":{"unique_subst_topo_sigs":usig,
                       "unique_core_topo_states":uctopo,
                       "scaffold_families":sfam},
          "benchmark":bench_summary,
          "n_scored":len(dfs),"n_ranked":len(dfr),"n_diverse":int(nd),
          "elapsed_s":elapsed,
          # v16 additions (deep_generative removed in v18)
          "v16":{
              "sa_filter":{"enabled":not args.disable_sa_filter,
                           "cap":float(args.sascore_max),
                           "fitted_n_ref":int(_GLOBAL_SASCORER.n_ref)},
              "retro_filter":{"enabled":not args.disable_retro_filter},
              "charge_radical_filter":{"enabled":not args.disable_charge_radical_filter},
              "ann_BN_topology":"1,2-azaborine_ring_fusion_with_N-Ph_and_B-Ph",
          },
          # v16.1 additions (deep_gen_* keys removed in v18)
          "v16_1":{
              "stacking":{"enabled":bool(args.enable_stacking),
                          "alpha":float(args.stacking_alpha),
                          "uncertainty_model":"abs(ridge_slope) * bag_std",
                          "coverage_note":(
                              "Affine propagation only; predictive coverage "
                              "requires separate conformal calibration.")},
              "scaffold_conformal":{"enabled":bool(args.scaffold_conformal),
                                     "n_families":(len(kappa_by_family)
                                                   if kappa_by_family else 0),
                                     "support_and_scope":conformal_support_report},
              "residual_covariance":{"enabled":bool(args.enable_residual_cov),
                                      "available":residual_cov is not None,
                                      "target_order":residual_cov_order,
                                      "adaptive_effect":(
                                          "correlated joint feasibility probability"
                                          if (args.objective=="adaptive" and
                                              residual_cov is not None) else
                                          "independent marginal feasibility product"
                                          if args.objective=="adaptive" else
                                          "objective-specific correlated MC when available")},
              "label_source_weighting":{"col":args.label_source_col,
                                         "summary":label_source_summary,
                                         "applied_to":(
                                             [] if sample_weight_full is None else
                                             ["xgb", "stacked_xgb",
                                              "soc_hurdle",
                                              "scaffold_cv",
                                              "core_cv",
                                              "residual_covariance_oof"]),
                                         "pure_gpr_targets_ignore_weights":bool(
                                             sample_weight_full is not None and args.use_gpr)},
              "ad_gating":{"hard":float(args.ad_hard_threshold),
                            "soft":float(args.ad_soft_threshold),
                            "extrapolate":bool(args.ad_extrapolate),
                            "extrapolate_penalty":float(args.ad_extrapolate_penalty),
                            "extrapolate_floor":float(args.ad_extrapolate_floor),
                            "n_hard_rejected":int(n_ad_hard),
                            "n_extrapolated":int(dfs.get("AD_extrapolated",
                                                 pd.Series([0]*len(dfs))).sum())},
              "queues":queue_summary,
              "interpretability":interp_summary,
              "validation_history":{
                  "path":history_path,
                  "n_runs":len(history_summary),
                  "latest_summary":(history_summary[-1] if history_summary else None)},
              # v18: headline generalization is the OUT-OF-FOLD R² (with
              # bootstrap CI + y-scramble baseline), not the in-sample R².
              "generalization_note":("Headline metric = leave-scaffold-family-out "
                  "out-of-fold R² (oof_R2) from the deployed surrogate. The "
                  "regression_<target>.png plots are OUT-OF-FOLD; "
                  "regression_insample_*.png are resubstitution (NOT "
                  "generalization). See scaffold_stratified_cv.json / "
                  "core_split_cv.json for per-fold detail, CIs and y-scramble."),
              "scaffold_stratified_cv":{
                  lb:({"oof_R2":r.get("oof_R2"),"oof_MAE":r.get("oof_MAE"),
                       "macro_MAE":r.get("macro_MAE"),"oof_n":r.get("oof_n"),
                       "R2_CI":(r.get("bootstrap_CI") or {}).get("R2"),
                       "y_scramble_R2_mean":(r.get("y_scramble") or {}).get("scrambled_R2_mean")}
                      if isinstance(r,dict) else None)
                  for lb,r in cv_report.items()},
              "core_split_cv":{
                  lb:({"oof_R2":r.get("oof_R2"),"oof_MAE":r.get("oof_MAE"),
                       "macro_MAE":r.get("macro_MAE"),"oof_n":r.get("oof_n"),
                       "R2_CI":(r.get("bootstrap_CI") or {}).get("R2")}
                      if isinstance(r,dict) else None)
                  for lb,r in core_cv_report.items()},
          }}
    with open(os.path.join(args.output,"metadata.json"),"w") as f:
        json.dump(meta,f,indent=2)

    # ─── Publication diagnostics (Part 6/11) ───
    pub_diag={
        "pipeline_version":"v21",
        "n_training":int(X.shape[0]),
        "n_candidates_generated":len(cands),
        "n_scored":len(dfs),
        "n_ranked":len(dfr),
        "n_diverse_selected":int(nd),
        "unique_subst_topo_sigs_in_shortlist":usig,
        "unique_core_topo_states_in_shortlist":uctopo,
        "scaffold_family_distribution":sfam,
        "novelty_summary":{
            "mean":float(dfs["novelty_score"].mean()),
            "median":float(dfs["novelty_score"].median()),
            "q10":float(dfs["novelty_score"].quantile(0.10)),
            "q90":float(dfs["novelty_score"].quantile(0.90))},
        "AD_summary":{
            "mean":float(dfs["AD_score"].mean()),
            "median":float(dfs["AD_score"].median()),
            "q10":float(dfs["AD_score"].quantile(0.10)),
            "q90":float(dfs["AD_score"].quantile(0.90))},
        "parent_core_sim_summary":{
            "mean":float(dfs["parent_tanimoto_core"].mean()),
            "median":float(dfs["parent_tanimoto_core"].median())},
        "invalid_core_rejections":ncf,
        "core_invalid_risk_retained":ncir,
        "trust_parent_rejections":npr,
        "trust_train_rejections":ntr,
        "benchmark":bench_summary,
        "annulation_status":("active" if args.enable_annulation
                             else "metadata_only_deferred"),
        "objective":args.objective,
        "surrogate":("GPR" if args.use_gpr
                     else ("Stacked-XGB+Ridge" if args.enable_stacking
                           else "bagged-XGB")),
        "units":{"energy":args.energy_units,"soc":args.soc_units},
        "TADF_FoM_summary":{
            "mean":float(dfs["log_TADF_FoM"].mean()) if "log_TADF_FoM" in dfs else None,
            "q90":float(dfs["log_TADF_FoM"].quantile(0.90)) if "log_TADF_FoM" in dfs else None,
            "note":"full physics FoM incl. SOC^2 - diagnostic only when "
                   "objective is adaptive or dEST_fOSC (SOC not ranked on).",
        },
        "FoM_predictable_summary":{
            "mean":float(dfs["log_FoM_predictable"].mean()) if "log_FoM_predictable" in dfs else None,
            "q90":float(dfs["log_FoM_predictable"].quantile(0.90)) if "log_FoM_predictable" in dfs else None,
            "note":"log10(fOSC) - 2*log10(DeltaEST): legacy dEST_fOSC objective; "
                   "diagnostic only under the adaptive objective.",
        },
        "uncertainty_error_correlation":{
            "basis":"leave_scaffold_family_out_oof",
            "spearman_rho":{
                lb:r.get("spearman_rho") for lb,r in unc_err_report.items()
                if isinstance(r,dict)}},
    }
    with open(os.path.join(args.output,"publication_diagnostics.json"),"w") as f:
        json.dump(pub_diag,f,indent=2)
    log.info("  publication_diagnostics.json saved")

if __name__=="__main__": main()
