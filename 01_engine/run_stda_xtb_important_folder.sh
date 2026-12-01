#!/bin/bash -l
#SBATCH -p cpu-epyc-genoa
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2-23:59:59
#SBATCH --output=stda_xtb_folder_%j.out
#SBATCH --error=stda_xtb_folder_%j.err
#SBATCH --qos=long

set -o pipefail

module load miniconda/24.1.2
source ~/.bashrc
conda activate inverteddesign

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
export OMP_STACKSIZE=8G
ulimit -s unlimited

# Usage:
#   sbatch run_stda_xtb_important_folder.sh
#   sbatch run_stda_xtb_important_folder.sh validatedxyz stda_xtb_important_descriptors.csv
#
# Environment overrides:
#   STDA_EWIN=10.0
#   XTB4STDA_BIN=/path/to/xtb4stda
#   STDA_BIN=/path/to/stda
#   PYTHON_BIN=/path/to/python
#
# The script writes one provenance-verified temporary CSV per molecule.
# Reruns reuse only parts generated with the current parser, executable hashes,
# and energy window. The final combined CSV also receives a hash-bound
# provenance manifest required by mr_tadf_bo_pipeline_v21.py.

XYZ_DIR="${1:-validatedxyz}"
OUT_CSV="${2:-stda_xtb_important_descriptors.csv}"
STDA_EWIN="${STDA_EWIN:-10.0}"

ROOT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$ROOT_DIR" || exit 1

PARSER="$ROOT_DIR/parse_stda_xtb_important_descriptors.py"
PROVENANCE_MODULE="$ROOT_DIR/descriptor_provenance.py"

case "$XYZ_DIR" in
    /*) XYZ_PATH="$XYZ_DIR" ;;
    *)  XYZ_PATH="$ROOT_DIR/$XYZ_DIR" ;;
esac
case "$OUT_CSV" in
    /*) OUT_PATH="$OUT_CSV" ;;
    *)  OUT_PATH="$ROOT_DIR/$OUT_CSV" ;;
esac

WORK_ROOT="$ROOT_DIR/stda_xtb_test"
PARTS_DIR="$ROOT_DIR/stda_xtb_important_parts"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || true)}"
XTB4STDA_BIN="${XTB4STDA_BIN:-$(command -v xtb4stda || true)}"
STDA_BIN="${STDA_BIN:-$(command -v stda || true)}"

require_executable() {
    local label="$1"
    local path="$2"
    if [ -z "$path" ] || [ ! -x "$path" ]; then
        echo "ERROR: $label executable not found or not executable: ${path:-<unset>}"
        exit 1
    fi
}

require_executable "python" "$PYTHON_BIN"
require_executable "xtb4stda" "$XTB4STDA_BIN"
require_executable "stda" "$STDA_BIN"

export XTB4STDAHOME="${XTB4STDAHOME:-$(dirname "$XTB4STDA_BIN")}"

if [ ! -d "$XYZ_PATH" ]; then
    echo "ERROR: xyz folder not found: $XYZ_PATH"
    exit 1
fi
if [ ! -f "$PARSER" ]; then
    echo "ERROR: parser not found: $PARSER"
    exit 1
fi
if [ ! -f "$PROVENANCE_MODULE" ]; then
    echo "ERROR: provenance module not found: $PROVENANCE_MODULE"
    exit 1
fi

shopt -s nullglob
XYZ_FILES=("$XYZ_PATH"/*.xyz)
if [ ${#XYZ_FILES[@]} -eq 0 ]; then
    echo "ERROR: no .xyz files found in $XYZ_PATH"
    exit 1
fi

mkdir -p "$WORK_ROOT" "$PARTS_DIR"

echo "============================================================"
echo "Folder-level stda-xTB important descriptors"
echo "============================================================"
echo "XYZ folder      : $XYZ_PATH"
echo "No. xyz files   : ${#XYZ_FILES[@]}"
echo "Work root       : $WORK_ROOT"
echo "Parts dir       : $PARTS_DIR"
echo "Final output CSV: $OUT_PATH"
echo "Energy window   : $STDA_EWIN eV"
echo "python          : $PYTHON_BIN"
echo "xtb4stda        : $XTB4STDA_BIN"
echo "stda            : $STDA_BIN"
echo "XTB4STDAHOME    : $XTB4STDAHOME"
echo "============================================================"

part_manifest_is_valid() {
    "$PYTHON_BIN" - "$1" "$2" "$PARSER" "$STDA_EWIN" "$XTB4STDA_BIN" "$STDA_BIN" <<'PY'
import sys
import math
import pandas as pd
from descriptor_provenance import sha256_file, verify_descriptor_csv_manifest

csv_path, expected_name, parser_path, ewin, xtb4stda, stda = sys.argv[1:]
verify_descriptor_csv_manifest(
    csv_path,
    expected_kind="stda",
    expected_settings={
        "ewin_eV": float(ewin),
        "xtb4stda_executable_sha256": sha256_file(xtb4stda),
        "stda_executable_sha256": sha256_file(stda),
    },
    expected_producer={
        "schema": "stda_xtb_important_descriptors_v5",
        "script_sha256": sha256_file(parser_path),
    },
)
frame = pd.read_csv(csv_path)
if len(frame) != 1:
    raise ValueError(f"expected exactly one row, found {len(frame)}")
if str(frame.iloc[0]["Name"]).strip() != expected_name:
    raise ValueError(
        f"row Name {frame.iloc[0]['Name']!r} does not match {expected_name!r}")
required = [
    "S1_stda_xtb_eV", "T1_stda_xtb_eV", "T2_stda_xtb_eV",
    "DeltaEST_stda_xtb_eV", "T2_T1_stda_xtb_eV",
]
def finite(value):
    try:
        return math.isfinite(float(pd.to_numeric(value, errors="raise")))
    except Exception:
        return False
bad = [col for col in required
       if col not in frame.columns
       or not finite(frame.iloc[0][col])]
if bad:
    raise ValueError(f"missing or non-finite required descriptors: {bad}")
PY
}

N_DONE=0
N_FAIL=0

for XYZ in "${XYZ_FILES[@]}"; do
    NAME="$(basename "$XYZ" .xyz)"
    WORKDIR="$WORK_ROOT/$NAME"
    PART_CSV="$PARTS_DIR/${NAME}.csv"

    echo
    echo "------------------------------------------------------------"
    echo "Molecule: $NAME"
    echo "XYZ     : $XYZ"
    echo "WORKDIR : $WORKDIR"
    echo "PART CSV: $PART_CSV"
    echo "------------------------------------------------------------"

    # Reuse only hash-verified parts produced by the current parser and exact
    # executable/settings combination. Legacy or stale parts are recomputed.
    if [ -s "$PART_CSV" ] && [ -s "$PART_CSV.manifest.json" ]; then
        if part_manifest_is_valid "$PART_CSV" "$NAME"; then
            echo "Already completed and provenance-verified, skipping: $NAME"
            N_DONE=$((N_DONE + 1))
            continue
        fi
        echo "Stale or incompatible part detected; recomputing: $NAME"
    fi
    rm -f "$PART_CSV" "$PART_CSV.manifest.json"

    rm -rf "$WORKDIR"
    mkdir -p "$WORKDIR"
    cp "$XYZ" "$WORKDIR/input.xyz"

    cd "$WORKDIR" || {
        echo "ERROR: cannot cd to $WORKDIR"
        N_FAIL=$((N_FAIL + 1))
        cd "$ROOT_DIR"
        continue
    }

    echo "[1/4] xtb4stda wavefunction generation"
    if ! "$XTB4STDA_BIN" input.xyz > gs.stda-xtb.out 2> gs.stda-xtb.err; then
        echo "WARNING: xtb4stda failed for $NAME"
        N_FAIL=$((N_FAIL + 1))
        cd "$ROOT_DIR"
        continue
    fi
    if [ ! -s "wfn.xtb" ]; then
        echo "WARNING: xtb4stda did not produce a nonempty wfn.xtb for $NAME"
        N_FAIL=$((N_FAIL + 1))
        cd "$ROOT_DIR"
        continue
    fi

    echo "[2/4] stda singlets"
    rm -f tda.dat
    if ! "$STDA_BIN" -xtb -e "$STDA_EWIN" > stda_singlet.out 2> stda_singlet.err; then
        echo "WARNING: stda singlet run failed for $NAME"
        N_FAIL=$((N_FAIL + 1))
        cd "$ROOT_DIR"
        continue
    fi
    if [ ! -s "tda.dat" ]; then
        echo "WARNING: singlet run did not produce a nonempty tda.dat for $NAME"
        N_FAIL=$((N_FAIL + 1))
        cd "$ROOT_DIR"
        continue
    fi
    cp tda.dat tda_singlet.dat

    echo "[3/4] stda triplets"
    rm -f tda.dat
    if ! "$STDA_BIN" -xtb -t -e "$STDA_EWIN" > stda_triplet.out 2> stda_triplet.err; then
        echo "WARNING: stda triplet run failed for $NAME"
        N_FAIL=$((N_FAIL + 1))
        cd "$ROOT_DIR"
        continue
    fi
    if [ ! -s "tda.dat" ]; then
        echo "WARNING: triplet run did not produce a nonempty tda.dat for $NAME"
        N_FAIL=$((N_FAIL + 1))
        cd "$ROOT_DIR"
        continue
    fi
    cp tda.dat tda_triplet.dat

    echo "[4/4] parse important descriptors"
    cd "$ROOT_DIR" || exit 1
    if "$PYTHON_BIN" "$PARSER" \
        --name "$NAME" \
        --workdir "$WORKDIR" \
        --out "$PART_CSV" \
        --ewin "$STDA_EWIN" \
        --xtb4stda "$XTB4STDA_BIN" \
        --stda "$STDA_BIN"; then
        if part_manifest_is_valid "$PART_CSV" "$NAME"; then
            echo "Completed and provenance-verified: $NAME"
            N_DONE=$((N_DONE + 1))
        else
            echo "WARNING: parser output failed descriptor validation for $NAME"
            rm -f "$PART_CSV" "$PART_CSV.manifest.json"
            N_FAIL=$((N_FAIL + 1))
        fi
    else
        echo "WARNING: parser failed for $NAME"
        rm -f "$PART_CSV" "$PART_CSV.manifest.json"
        N_FAIL=$((N_FAIL + 1))
    fi
done

cd "$ROOT_DIR" || exit 1

echo
echo "============================================================"
echo "Combining provenance-verified per-molecule CSV files"
echo "============================================================"

"$PYTHON_BIN" - "$XYZ_PATH" "$PARTS_DIR" "$OUT_PATH" "$PARSER" "$STDA_EWIN" \
    "$XTB4STDA_BIN" "$STDA_BIN" <<'PY'
import glob
import math
import os
import sys

import pandas as pd

from descriptor_provenance import (
    sha256_file,
    verify_descriptor_csv_manifest,
    write_descriptor_csv_manifest,
)

xyz_dir, parts_dir, out_csv, parser_path, ewin, xtb4stda, stda = sys.argv[1:]
producer = {
    "script": os.path.abspath(parser_path),
    "script_sha256": sha256_file(parser_path),
    "schema": "stda_xtb_important_descriptors_v5",
}
settings = {
    "method": "xtb4stda+stda parsed outputs",
    "ewin_eV": float(ewin),
    "xtb4stda_executable": {
        "path": os.path.abspath(xtb4stda),
        "sha256": sha256_file(xtb4stda),
    },
    "stda_executable": {
        "path": os.path.abspath(stda),
        "sha256": sha256_file(stda),
    },
    "xtb4stda_executable_sha256": sha256_file(xtb4stda),
    "stda_executable_sha256": sha256_file(stda),
}

expected_names = {
    os.path.splitext(os.path.basename(path))[0]
    for path in glob.glob(os.path.join(xyz_dir, "*.xyz"))
}
files = [
    os.path.join(parts_dir, name + ".csv")
    for name in sorted(expected_names)
    if os.path.isfile(os.path.join(parts_dir, name + ".csv"))
]
frames = []
source_batches = []
source_files = []

for path in files:
    try:
        manifest = verify_descriptor_csv_manifest(
            path,
            expected_kind="stda",
            expected_settings={
                "ewin_eV": settings["ewin_eV"],
                "xtb4stda_executable_sha256":
                    settings["xtb4stda_executable_sha256"],
                "stda_executable_sha256":
                    settings["stda_executable_sha256"],
            },
            expected_producer={
                "schema": producer["schema"],
                "script_sha256": producer["script_sha256"],
            },
        )
        frame = pd.read_csv(path)
        if len(frame) != 1:
            raise ValueError(f"expected exactly one row, found {len(frame)}")
        expected_name = os.path.splitext(os.path.basename(path))[0]
        if str(frame.iloc[0]["Name"]).strip() != expected_name:
            raise ValueError(
                f"row Name {frame.iloc[0]['Name']!r} does not match "
                f"{expected_name!r}")
        required = [
            "S1_stda_xtb_eV", "T1_stda_xtb_eV", "T2_stda_xtb_eV",
            "DeltaEST_stda_xtb_eV", "T2_T1_stda_xtb_eV",
        ]
        def finite(value):
            try:
                return math.isfinite(float(pd.to_numeric(value, errors="raise")))
            except Exception:
                return False
        bad = [col for col in required
               if col not in frame.columns
               or not finite(frame.iloc[0][col])]
        if bad:
            raise ValueError(f"missing or non-finite required descriptors: {bad}")
        frames.append(frame)
        source_batches.extend(manifest.get("source_batches") or [])
        source_files.extend([path, path + ".manifest.json"])
    except Exception as exc:
        raise SystemExit(f"Invalid part descriptor CSV {path}: {exc}") from exc

if not frames:
    raise SystemExit("No valid part CSV files found.")

out = pd.concat(frames, ignore_index=True)
if "Name" in out.columns:
    duplicates = out.loc[out["Name"].duplicated(keep=False), "Name"].tolist()
    if duplicates:
        raise SystemExit(f"Duplicate molecule names in part CSVs: {duplicates}")
    out = out.sort_values("Name", kind="stable").reset_index(drop=True)

os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
tmp_csv = out_csv + ".tmp"
out.to_csv(tmp_csv, index=False)
os.replace(tmp_csv, out_csv)
write_descriptor_csv_manifest(
    out_csv,
    descriptor_kind="stda",
    producer=producer,
    settings=settings,
    source_files=source_files,
    source_batches=source_batches,
)

print(f"Combined part files: {len(files)}")
print(f"Final rows: {len(out)}")
print(f"Saved: {out_csv}")
print(f"Manifest: {out_csv}.manifest.json")
PY
COMBINE_RC=$?
if [ "$COMBINE_RC" -ne 0 ]; then
    echo "ERROR: final descriptor aggregation or manifest verification failed."
    exit "$COMBINE_RC"
fi

echo "============================================================"
echo "Summary"
echo "============================================================"
echo "Completed/skipped : $N_DONE"
echo "Failed            : $N_FAIL"
echo "Final CSV         : $OUT_PATH"
echo "Final manifest    : $OUT_PATH.manifest.json"
echo "============================================================"

if [ "$N_FAIL" -gt 0 ]; then
    echo "ERROR: $N_FAIL molecule(s) failed; final CSV is incomplete."
    exit 2
fi
