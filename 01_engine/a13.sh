#!/bin/bash -l
#SBATCH -p cpu-epyc-genoa
#SBATCH -N 1
#SBATCH --ntasks-per-node 16
#SBATCH --mem 32G
#SBATCH --output=%x.out
#SBATCH --error=%x.err
#SBATCH --nodes=1
#SBATCH --time=2-23:59:59
#SBATCH --qos=long
# ============================================================================
# a13.sh  —  DEEP-RED / NIR MR-TADF exploration campaign (v24)
# ----------------------------------------------------------------------------
# PURPOSE: inverse-design of DEEP-RED (~600-700 nm) and NIR (>700 nm) MR-TADF
#          emitters. Unlike a12.sh (fused-core LADDER assembly), a13.sh drives
#          the v24 dedicated RED-SHIFT + NIR OPERATORS and steers the objective's
#          singlet window down into the deep-red/NIR band.
#
# WHAT IT TURNS ON vs a11/a12 (everything else — data/target/CV/descriptor
# blocks — is IDENTICAL, and every flag below is in the pipeline's cache-IGNORE
# set, so the trained surrogate in model_cache_1 is REUSED: no retrain, only
# generation + scoring):
#
#   RED-SHIFT / DEEP-RED operators  (--enable_redshift_operators):
#     core_shell_boron_insertion, rigid_fused_donor_extension,
#     N_PAH_red_core_fusion, double_outer_sulfur_lock,
#     dibenzo_cg_carbazole_BO_extension, monoborylated_NAICZ_BN_fusion,
#     phenphosphine_X_lock (X=O/S/Se), Se_regiochemistry_BNSSe_scan,
#     DiKTa_diarylamine_spacer_redshift.
#
#   HIGH-RISK NIR operators  (--enable_nir_ops):
#     controlled_MR_CT_NIR_bridge, BNB_three_center_insertion,
#     clar_sextet_anthracene_core_swap.
#     (antiaromatic_four_member_ring_perturbation is EXPERIMENTAL and stays OFF
#      unless you also add --experimental_nir_ops — see the commented line.)
#
#   --redshift_mode nir     # reweights generation toward the deep-red/NIR ops
#                           #   and downweights blue/green fine-tuning edits
#                           #   (F/CH3/aza/SO2/annul). Also caps core_assembly to
#                           #   <=3 cores and flags nir multi-core as high-risk.
#                           #   For a deep-red-only sweep use: --redshift_mode deep_red
#   --singlet_min_eV 1.2    # KEY: shift the adaptive S1 feasibility WINDOW into
#   --singlet_max_eV 2.0    #   the deep-red(->2.0 eV,~620 nm) / NIR(1.2 eV,~1030 nm)
#                           #   band. Without this the objective still favours
#                           #   blue-green S1 and none of the red-shift edits pay off.
#   --ad_extrapolate        # ESSENTIAL. These edits push far out-of-corpus (novel
#                           #   B/N/S/Se/P/CT motifs); normal mode hard-zeros their
#                           #   AD- and core-sim trust gates. Extrapolate keeps them
#                           #   eligible, DOWN-WEIGHTED and flagged AD_extrapolated=1.
#   --sascore_max 8.5       # fused red cores score high on the corpus-relative SA
#                           #   heuristic; the 6.0 default would reject them.
#   --enable_bulky          # allow tBu shielding — the steric-shielding gate flags
#                           #   large unshielded red cores as redshift_high_risk;
#                           #   bulky groups let shielded variants be generated.
#
# ⚠ PROPOSAL-LEVEL: deep-red/NIR products are far outside the surrogate's
#   applicability domain. Every NIR-operator product is flagged
#   redshift_high_risk=1; predictions are SCREENING HYPOTHESES and MUST be
#   confirmed by external TD-DFT before any claim. The pipeline logs this too.
#
# READ THE RESULT:
#   results_v24-nir/ranked_candidates.csv — columns to watch:
#     mutation_family / new_edit_family   (which red-shift/NIR op produced it)
#     redshift_subtype                    (controlled_MR_CT, DiKTa_QAO_dimer_fusion,
#                                          phenphosphine_S_lock, OBOICz_helical_fusion, …)
#     redshift_high_risk == 1             (needs TD-DFT; NIR ops + large unshielded cores)
#     redshift_notes                      (e.g. large_red_core_without_steric_shield,
#                                          weak_AD_extrapolation)
#     AD_extrapolated == 1                (out-of-corpus, down-weighted)
#     pred_Singlets                       (target the 1.2-2.0 eV band)
#   Run metadata (metadata.json): redshift_mode, nir_ops_active,
#     redshift_operator_weights, redshift_subtype_counts, redshift_high_risk_count.
#
#   If too FEW red-shift/NIR rows survive: lower --min_core_sim_train (a11=0.55),
#   raise --max_per_scaffold_family, or widen the singlet window slightly
#   (--singlet_max_eV 2.2). To also grow multi-core red cores, add
#   --enable_core_assembly --core_assembly_max_units 3 (boosted in nir mode).
# ============================================================================

module load miniconda/24.1.2

source ~/.bashrc

conda activate inverteddesign

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export SLURM_CPU_BIND=none
export OMP_STACKSIZE=4G
ulimit -s unlimited
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"

# xtb4stda needs its parameter directory; make it explicit & robust.
export XTB4STDAHOME="${CONDA_PREFIX}/software/xtb4stda"
XTB4STDA_BIN="${CONDA_PREFIX}/software/xtb4stda/xtb4stda"
STDA_BIN="${CONDA_PREFIX}/software/xtb4stda/stda"

python mr_tadf_bo_pipeline_v24.py \
  --data final_updated_data.xlsx \
  --target target5-new1_reordered.xlsx \
  --n_candidates 300 \
  --n_workers 0 \
  --attempts_per_worker 1500000 \
  --n_ensemble 13 \
  --output results_v24-nir \
  --model_cache model_cache_1 \
  --max_train_threads 8 \
  --exploratory \
  --enable_bulky \
  --enable_diaza \
  --enable_annulation \
  --enable_redshift_operators \
  --enable_nir_ops \
  --redshift_mode nir \
  --ad_extrapolate \
  --sascore_max 8.5 \
  --cv_n_ensemble 13 \
  --objective adaptive \
  --singlet_min_eV 1.2 \
  --singlet_max_eV 2.0 \
  --adaptive_min_ad 0.25 \
  --adaptive_min_core_train 2 \
  --core_split_cv_min_test 1 \
  --min_core_sim_train 0.55 \
  --min_core_sim_parent 0.60 \
  --max_whole_sim_train 0.90 \
  --max_heavy_atoms 250 \
  --diversity_lambda 0.80 \
  --top_diverse_n 100 \
  --max_per_parent 3 \
  --max_per_scaffold_family 8\
  --use_xtb_descriptors --xtb_descriptors_file xtb_descriptors.csv \
  --xtb_cache xtb_out/xtb_cache_cand \
  --use_stda_descriptors --stda_descriptors_file stda_xtb_important_descriptors.csv \
  --stda_cache stda_out/stda_cache_cand \
  --xtb4stda_bin "${XTB4STDA_BIN}" \
  --stda_bin "${STDA_BIN}" \
  --stda_ewin 10.0 \
  --stda_timeout 1200 \
  --soc_hurdle \
  --soc_active_threshold 0.302 \
  --no_soc_xgb \
  --select_features_targets '' \
  --use_heavy_pos \
  --use_overlap_descriptors \
  --overlap_xyz_dir validatedxyz \
  --overlap_cache overlap_out/overlap_cache \
  --opt_candidate_geom \
  --enable_residual_cov \
  --gap_max_eV 0.3 \
  --novelty_mode exploratory
  # DEEP-RED-only sweep (less aggressive): swap "--redshift_mode nir" -> "deep_red".
  # ENABLE the experimental antiaromatic 4-ring NIR op (needs --enable_nir_ops):
  #   --experimental_nir_ops
  # ADD multi-core red-core assembly (boosted in nir mode; larger/slower):
  #   --enable_core_assembly --core_assembly_max_units 3
  # TARGET a specific monomer family: --seed_file nir_monomers.smi
