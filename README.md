# MR-TADF molecular inverse design · v24

The v24 pipeline proposes molecular edits, computes electronic and structural descriptors, and ranks multiple-resonance thermally activated delayed fluorescence (MR-TADF) candidates. The archived red and near-infrared campaign scored 300 candidates. Every predicted singlet energy exceeded 2.00 eV, leaving the final shortlist empty.

## How v24 works

To score a new molecule, v24 applies models fitted to known molecules to the new structure’s calculated descriptors. The [campaign launcher](01_engine/a13.sh) records the molecular edits, descriptor blocks and selection rules used in the archived red and near-infrared run.

```mermaid
flowchart TD
    subgraph training["Learn from known molecules"]
        A["Descriptor and target workbooks"] --> B["Match molecule IDs and check units"]
        B --> C["Assemble training features from workbook descriptors,<br/>validated geometries and electronic calculations"]
        C --> D["Fit one surrogate per property<br/>using its available labels"]
        C --> E["Test transfer with scaffold-family<br/>and molecular-core holdouts"]
    end
    subgraph proposals["Build candidate molecules"]
        F["Seed structures"] --> G["Apply allowed molecular edits,<br/>including red-shift operators"]
        G --> H["Generate candidate geometries<br/>and optimize with GFN2-xTB"]
        H --> I["Assemble matching candidate features<br/>using cached calculations when available"]
    end
    D --> J["Predict properties and uncertainties"]
    I --> J
    J --> K["Score candidates for the design objective<br/>and check applicability to the training set"]
    K --> L["Save all_scored.csv"]
    K --> M{"Any candidates pass<br/>the ranking filters?"}
    M -->|Yes| N["Rank candidates and select a diverse subset"]
    M -->|No| O["Report the blocking filters<br/>and an empty shortlist"]
    K --> Q["Assign eligible candidates to<br/>exploit, explore and control queues"]
```

In the archived run, all 300 structures reached `all_scored.csv`. The closest predicted singlet was **2.049 eV**, above the **2.00 eV** upper limit, so none reached the ranked shortlist. The queues can still identify molecules for follow-up, including exploration and controls.

If the entire pool fails the earlier feasibility check, v24 writes `infeasible_candidates.csv` and `all_scored.csv`, then exits before queue assignment and ranking.

## Start here

| Task | Entry point |
|---|---|
| Inspect generation, training and ranking | [v24 pipeline](01_engine/mr_tadf_bo_pipeline_v24.py) |
| Recreate the chemistry environment | [Linux conda builds](03_raw_and_caches/production_environment/conda-spec-linux-64.txt) and [observed Python versions](03_raw_and_caches/production_environment/python-distributions.tsv) |
| Inspect the exact options, inputs, units and hashes of the archived run | [Production manifest](04_campaigns/results_v24-nir/reproducibility_manifest.json) |
| Generate electronic descriptors or inspect the original Slurm command | [Engine and launch scripts](01_engine/) |
| Inspect the external benchmark, source audit and training replay | [Benchmark source](05_publication/reproduction/.build/audit/) |
| Restore a full collaborator handoff or run the frozen benchmark | [Handoff README](README.handoff.md) |
| Understand earlier versions | [Previous v23 README](README.v23.md) and [v23 reliability guide](reliability_gated_mr_tadf_v23.md) |

## Use the source checkout

From the repository root, with the scientific Python environment active, inspect the command-line interface:

```sh
python 01_engine/mr_tadf_bo_pipeline_v24.py --help
```

The recorded run used Python 3.10.20, RDKit 2026.3.1, XGBoost 3.2.0 and scikit-learn 1.7.2. Match the packages visible to Python after creating the conda environment. For example, the conda records show NumPy 2.2.6 while the original runtime recorded 1.26.4. The electronic feature workflow also requires Java for PaDEL and working Linux installations of xTB, xtb4stda and sTDA. With the tools configured, run `python 01_engine/check_environment.py` to compare the environment against the production manifest.

## Reproduce the archived campaign

The complete collaborator handoff supplies the training inputs, raw results, fitted benchmark models, caches, paper, figures and presentation. Its primary workbooks are `02_inputs/final_updated_data.xlsx` and `02_inputs/target5-new1_reordered.xlsx`. The older `updated_data.xlsx` and `target5.xlsx` at the root of this GitHub repository belong to earlier workflows.

From the **extracted handoff root**, a quick numerical check uses saved descriptors and models:

```sh
python verify_bundle.py
python prepare_workspace.py benchmark ../mr-replay
cd ../mr-replay
python run_archived.py --check-only
python benchmark/score.py
```

Expected singlet energies are **2.634281 eV** for S-BN, **2.333758 eV** for 2S-BN and **2.060001 eV** for BNS. For a new campaign, prepare a separate workspace with `python prepare_workspace.py design ../mr-design --with-caches` from the handoff root. The handoff guide describes environment setup, provenance checks, appropriate Slurm resources and regeneration of the input features.

## What the benchmark established

The paper evaluated a joint window of 1.20–2.00 eV for the singlet and 0–<0.20 eV for the singlet–triplet gap. Only three of 525 finite workbook singlet labels fell in the singlet window. In a retrospective, label-masked test, two of three external structures met the authors’ optical criteria. The reconstructed v24 model missed both on singlet energy. Two structures belong to one sulfur-locked series, and the published optical assignments differ in definition. The panel is a reproducibility check and a small test of threshold decisions. [Sulfur-locked emitters](https://doi.org/10.1038/s41467-024-55680-2) · [BNS photophysics](https://doi.org/10.1002/anie.202303093)

The original manifest records successful verification of the two training descriptor CSVs. Their individual provenance sidecars could not be recovered. The handoff helper checks the frozen CSV hashes before using the pipeline’s compatibility option. Changed data require newly generated provenance records.
