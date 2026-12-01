# Collaborator handoff for MR-TADF molecular inverse design

Paths and commands below refer to the extracted full handoff. For the GitHub source checkout, see [the project README](README.md).

Open the 14-slide research briefing (`05_publication/latest/MR-TADF-inverse-design-briefing.pptx`). It covers the v24 workflow, the three-record audit, external benchmark, model limitations and instructions for continuing the work.

This handoff contains the code and evidence for proposing red and near-infrared multiple-resonance emitters, scoring them with the v24 surrogate, and checking those scores against published optical data. The working baseline is the archived 300-candidate run. To read the findings, start with the current paper (`05_publication/latest/MR-TADF-source-audit-and-benchmark.pdf`). To reproduce a numerical result, use the benchmark instructions below. To generate new molecules, prepare a fresh design workspace.

## What the project established

The production run combined workbook descriptors, GFN2-xTB and sTDA-xTB calculations, descriptors of heavy-atom positions and orbital overlap, and ensemble predictions. It proposed and scored 300 structures. Its final ranked shortlist was empty. The audit found 525 finite training singlet energies among 526 molecular records. Three singlets fell between 1.20 and 2.00 eV. Only one workbook record also had a gap below 0.20 eV. Its published comparator is a calculation at 2.10 eV. The other two low-energy records have molecular-representation problems.

In the retrospective, label-masked optical benchmark, two of three external molecules passed the paper's joint rule. The model missed 2S-BN and BNS on singlet energy and correctly excluded S-BN. Reproducing those numbers is a practical installation test. These are screening predictions. Independent candidate measurements or excited-state calculations are still needed for a discovery claim.

## Where each file belongs

| Directory or file | Contents and reason to keep it |
|---|---|
| 01_engine (`01_engine/`) | Production code and launchers. `mr_tadf_bo_pipeline_v24.py` handles training, molecular edits, scoring and selection. `xtb_descriptors.py` and `stda_descriptors.py` calculate electronic features. `parse_stda_xtb_important_descriptors.py` reads excited-state outputs. `stda_overlap.py` derives orbital features and `descriptor_provenance.py` checks descriptor metadata. The v24 manifest fingerprints all six files. `robust_descriptor_pipeline_1.py` generates Mordred, RDKit and PaDEL descriptors. Its companion test checks descriptor generation. `a13.sh` is the historical Slurm recipe. `run_archived.py` and `continue_v24.slurm` are relocation helpers added for this handoff. |
| 02_inputs (`02_inputs/`) | The two authoritative Excel files are `final_updated_data.xlsx` for structures and molecular descriptors and `target5-new1_reordered.xlsx` for target labels. Join them using the pipeline's normalized molecule identifiers. The adjacent `.units.json` records target units and workbook hash. `xtb_descriptors.csv` and `stda_xtb_important_descriptors.csv` are the exact training feature tables. `validatedxyz/` holds 526 molecular geometries. `nir_seeds.smi` is a historical seed library for future experiments. The original argument list records whether a seed file was used. |
| 03_raw_and_caches (`03_raw_and_caches/`) | `xtb_out.zip` packages the candidate xTB cache. `stda_out.zip` and `overlap.zip` are original archives of parsed electronic and overlap records. A cache can hold several settings or geometries for the same molecule. Keep the embedded manifests and match the producer, executable, geometry and calculation settings before reusing an entry. `model_cache_1/` holds diagnostics. The saved two-endpoint benchmark ensemble is in the publication reproduction tree. |
| Production environment (`03_raw_and_caches/production_environment/`) | `dicc-runtime-linux-64.tar.gz` contains the three Linux programs whose binary hashes match the original campaign, sTDA parameters and environment records. `binaries.sha256` verifies the unpacked executables. `conda-spec-linux-64.txt` captures installed conda builds and `python-distributions.tsv` captures the versions visible to Python on DICC at handoff. `../benchmark_tools/` holds the alternative workstation tools used during preparation. Use the production archive for historical compatibility. |
| Raw benchmark job files (`03_raw_and_caches/DICC_benchmark_raw.zip`) | The two completed DICC job directories contain the optimization and single-point logs, coordinates, Molden and xTB wavefunctions, singlet/triplet output, transition tables and parsed JSON. Job 518444 used the standard starting geometries for three emitters and an internal control. Job 518447 tested BNS with its published starting geometry. The embedded SHA-256 index covers all 132 collected files, including the available scheduler logs. |
| 04_campaigns (`04_campaigns/`) | `results_v24-nir/reproducibility_manifest.json` records the original arguments, software, hashes and units. `metadata.json` gives counts and settings. `all_scored.csv` is the 300-row output. `ranked_candidates.csv`, `top50_candidates.csv` and `top_diverse_candidates.csv` are shortlist outputs. The three queue files are follow-up queues. `candidate_external_descriptors.csv` and the external descriptor SQLite database with its sidecars link candidate structures and features. Keep the database, WAL, SHM and PaDEL metadata together. The CV, residual covariance and interpretability files describe model diagnostics. `launch_logs/` contains original stdout and stderr from multiple campaigns. |
| 05_publication (`05_publication/`) | `latest/` contains the current editable Word paper, its PDF and the benchmark evidence ZIP. `figures/` contains Figures 1–6 as PDF and PNG. `tables/` contains CSV sources for Tables 1–7. `earlier/` contains prior manuscripts and the critique/roadmap. `background_slides/` is an introductory MR-TADF presentation. The current benchmark results are in the paper. |
| Publication reproduction (`05_publication/reproduction/`) | This is the original build layout. `.build/manuscript/` contains the article source. `.build/review3/` contains three editorial cycles, plotting code and paired source data. `.build/audit/` contains the source audit, structures, external measurements, masked predictions, 298-candidate replay, fitted `surrogates.pkl`, training/score scripts, base descriptors and local raw intermediates. `output/` keeps the prior documents required by the final manuscript builder. Most original scripts retain the authors' absolute paths. The workspace helper relocates the benchmark scorer. |
| 06_history (`06_history/`) | `production_siblings/` preserves earlier versions and launchers found beside v24. `finaldata/` preserves legacy scripts, tests, workbooks, two v23 manuscript files and their supporting material. Its `folders/` archives retain older results, candidate geometries, tuning studies and version-specific caches. `early_project/` contains earlier target workbooks and models. Its `mydata.zip` includes original measurements/extractions as supplied, author supplements, figures, structures, Excel files and early results. `data extraction.zip` includes extracted literature text and filled/blank workbooks. `test.zip` and `test2.zip` preserve descriptor comparisons. `upstream_MR-TADF_calculations.zip` contains older molecular inputs, logs, workbooks and coordinates, including an R-TBN input/geometry. Confirm source and observable before promoting any historical row into training. |
| 07_verification (`07_verification/`) | `FILE_INDEX.csv` maps package paths to roles. The source ledgers map individual copies and newly archived members to source paths, byte counts and SHA-256. `SHA256SUMS.csv` supports end-to-end transfer checks. `xtb_mtimes.csv` preserves ordering information used by the historical cache replay. `validation.json` records the scientific-content checks and replay results. |

### Figures and tables

For a storage or transfer decision, open the archive index (`07_verification/ARCHIVE_INDEX.csv`). It lists the member count, packed size, unpacked size and purpose of each ZIP. The large early-project archive contains the literature and extraction trail. A benchmark replay reads the saved model and descriptors without unpacking that archive.

The runtime capture came from DICC job 518465. All three executable hashes agree with the original v24 manifest. The current source audit and benchmark address two actions proposed in the earlier review roadmap. Use Tables 5–7 for their outcomes.

| Scientific question | Figure | Tables and underlying records |
|---|---|---|
| How many workbook records support the low-energy region? | 1, paired workbook and raw values | 1, confusion counts. The individual pairs are in `reproduction/.build/review3/paired_training_energies.csv`. |
| How does performance transfer to unfamiliar families? | 2, family holdout errors | 2, property-wise cross-validation summary. |
| What happened in the inverse-design campaigns? | 3, final distributions and paired estimates | 3, historical settings and results. |
| Which molecules are sensitive to the energy cutoff? | 4, threshold sensitivity | 4, IDs and candidate-specific values. The full canonical structures are in the reproduction data. |
| Do the three low-energy training records match their sources? | 5, source and workbook values | 5, primary-source DOI, observable and identity finding. |
| Does the screen recover optical positives? | 6, external optical and predicted values | 6, per-emitter and per-method values in long format. 7, joint pass/fail counts. |

## Verify a transferred copy

Run these commands from this folder with Python 3.10 or newer. The default check hashes every payload file. The deep check also reads inside the ZIP archives and validates the individual source hashes recorded during packaging.

```sh
python verify_bundle.py
python verify_bundle.py --deep
```

## Reproduce the external benchmark

With a scientific Python environment containing the archived model dependencies, start in the handoff root and choose a new destination outside it. The preparation script works with a Python standard library. Scoring uses XGBoost 3.2.0, scikit-learn, RDKit and the other imports from the archived pipeline.

```sh
python prepare_workspace.py benchmark ../mr-replay
cd ../mr-replay
python run_archived.py --check-only
python benchmark/score.py
```

Open `benchmark/masked_electronic_predictions.csv`. Expected v24 singlet/gap pairs in eV are S-BN **2.634281 / 0.133036**, 2S-BN **2.333758 / 0.134451**, BNS **2.060001 / 0.122214** and the archived control **2.055952 / 0.104339**. In the reported optical comparison the gate was 1.20 ≤ singlet ≤ 2.00 eV and 0 ≤ gap < 0.20 eV. The historical launcher's `--gap_max_eV 0.3` is a separate configuration value. Read the original arguments for the design run and the frozen protocol for the paper's endpoint.

The benchmark reuses stored descriptors. To refit its two ensembles, run `python benchmark/model.py` within that working copy, then score again. For the 298-candidate replay, prepare a benchmark workspace **with** `--with-caches`, then run `python benchmark/archive_replay.py`. To check BNS sensitivity on Linux, run `MR_BNS_REFERENCE=1 python benchmark/score.py`. Keep this separate from the standard geometry results.

## Start a new inverse-design run

1. **Prepare a working directory.** From the handoff root run `python prepare_workspace.py design ../mr-design --with-caches`. Omitting the cache switch gives a cold start for new calculations. The helper restores the cache trees to the relative paths used by v24. It leaves the archived result directory in the handoff and gives the new campaign its own output directory.
2. **Prepare the Linux chemistry environment.** On DICC the original environment was named `inverteddesign`. On another Linux x86-64 system use the records in `03_raw_and_caches/production_environment/`. In a disposable conda environment, restore the recorded conda builds, then reconcile versions with `python-distributions.tsv` and the campaign manifest. The conda record for NumPy is 2.2.6 while the Python runtime and original manifest report **1.26.4**. The capture reports Mordred 1.2.0, PaDELpy 0.1.14, NetworkX 2.8.8, RDKit 2026.3.1 and XGBoost 3.2.0. The descriptor generator documents separate historical reference versions. Java is required for PaDEL. This is a record of the environment and executables, not a self-contained container image.
3. **Install the matching electronic programs.** In a new runtime directory unpack `dicc-runtime-linux-64.tar.gz` with `tar -xzf`. From that directory run `sha256sum -c binaries.sha256`. With the chemistry conda environment active, put the unpacked `bin` first on `PATH` and export `XTB4STDAHOME` as the absolute path to the unpacked `xtb4stda` directory. Preserve both hidden parameter files. The Linux executables require their compatible shared libraries.
4. **Check the frozen inputs.** In the new design directory run `python run_archived.py --check-only`. This checks the six production source files, four inputs, target-unit sidecar and the archived verification of both descriptor CSV hashes.
5. **Run the campaign on compute resources.** On DICC, activate the environment, export the tool paths and from the new design directory submit `sbatch continue_v24.slurm`. Adapt the resource directives for another cluster. On a compute node `python run_archived.py` runs the recorded arguments with the local binary paths. Output is written to `results_v24-nir/`. Inspect the manifest, scored table, filter counts and queues before interpreting the shortlist. For changed training data use the original pipeline entry point and regenerate its producer sidecars. The archived-input helper deliberately checks the frozen dataset.

For a clean Linux installation, the following commands illustrate the environment setup. Set `HANDOFF` to the absolute handoff directory and run inside an environment you are creating specifically for this project. The conda specification is platform-specific. Availability of the recorded builds depends on the configured channels.

```sh
ENVFILES="$HANDOFF/03_raw_and_caches/production_environment"
conda create -n mr-v24 -c conda-forge -c pytorch -c nvidia --file "$ENVFILES/conda-spec-linux-64.txt"
conda activate mr-v24
python -m pip install --no-deps numpy==1.26.4 networkx==2.8.8 padelpy==0.1.14
mkdir -p "$CONDA_PREFIX/mr-tools"
tar -xzf "$ENVFILES/dicc-runtime-linux-64.tar.gz" -C "$CONDA_PREFIX/mr-tools"
export PATH="$CONDA_PREFIX/mr-tools/bin:$PATH"
export XTB4STDAHOME="$CONDA_PREFIX/mr-tools/xtb4stda"
python "$HANDOFF/01_engine/check_environment.py"
```

The environment check compares installed Python distribution versions and binary hashes with the production manifest and locates Java. The benchmark smoke test above exercises the fitted predictor after installation. Figure and manuscript rebuilding additionally uses packages such as python-docx, ReportLab, pypdfium2 and Pillow. The final manuscript builder consumes the earlier revised Word file from the preserved publication output directory.

### Rebuild training features with full per-calculation provenance

Use a fresh calculation directory containing the v24 modules, the relevant target workbook and the intended XYZ files. The supplied generators create new scientific outputs. For GFN2-xTB, run `python xtb_descriptors.py --xyz_dir validatedxyz --target target5-new1_reordered.xlsx --out rebuilt_xtb --gfn 2 --workers 4 --omp_threads 1 --timeout 600` on allocated compute resources. The CSV and its new sidecar are in `rebuilt_xtb/`. For sTDA, inspect `01_engine/run_stda_xtb_important_folder.sh`, set `STDA_EWIN=10.0`, `XTB4STDA_BIN` and `STDA_BIN` to the matching programs, and submit the script from that working directory with the XYZ directory and output CSV as its two arguments. Supply the new CSVs alongside their generated sidecars to the v24 pipeline. Compare molecule coverage, hashes and energy distributions before using the rebuilt features for training.

### Provenance and limits of the handoff

The production run recorded successful verification of both training descriptor CSVs. Its summary includes the CSV hashes, producer hashes and settings, plus original source-record counts. The two full per-source `.csv.manifest.json` files could not be recovered. For the unchanged CSVs, the relocation helper checks the recorded hashes and explicitly uses v24's existing `--allow_unverified_descriptor_csv` option if a sidecar is absent. Rebuilding that full provenance requires the original producer inputs or a newly documented calculation. The original v24 code, launcher and manifest are preserved byte for byte.

The active sTDA and overlap ZIPs contain parsed JSON cache records. The project mirrors did not yield a complete set of original quantum stdout and spectral files for every training molecule. Full raw output is available for the two external benchmark jobs. Earlier inputs, logs and source-extraction assets are preserved under the historical project that produced them.

The benchmark ensemble is the documented reconstruction of the two energy models. No saved full production ensemble was found. A repeat run can vary with geometry generation, paths used in cache keys, compiled libraries and hardware. The handoff smoke test re-scored the frozen panel. It did not generate another 300 candidates. Publisher supplements in the historical archive retain their original distribution terms.

For model development, start with the identity issues in Table 5. Keep optical onsets, emission maxima and calculated vertical excitations as distinct targets. Add matched chemical series on both sides of 2.00 eV, and reserve fresh papers and scaffold families before fitting another model. The three external structures in this handoff have already been examined and are useful regression cases.
