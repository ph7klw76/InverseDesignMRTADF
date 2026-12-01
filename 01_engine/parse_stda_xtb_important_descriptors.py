#!/usr/bin/env python3
"""
Minimal stda-xTB excited-state descriptor parser for MR-TADF SOC modeling.

Outputs only the important numeric descriptors for predicting:
  T1-S1(SOC) and T2-S1(SOC)

It does NOT output raw transition strings, reference labels, errors, or SOC columns.
SOC remains the target in your target Excel file.

Important naming note:
  S1_T1_config_weight_cosine and S1_T2_config_weight_cosine are cosine
  similarities between normalised squared-amplitude configuration-weight
  distributions. They are character-similarity metrics, not signed CI-vector,
  wavefunction, or transition-density overlaps.

Expected files in each workdir:
  tda_singlet.dat
  tda_triplet.dat
  stda_singlet.out
  stda_triplet.out

Usage for one molecule:
  python parse_stda_xtb_important_descriptors.py --name 44-OQAO --workdir stda_xtb_test/44-OQAO --out stda_xtb_important_descriptors.csv --append --ewin 10 --xtb4stda /path/to/xtb4stda --stda /path/to/stda

Usage for many molecule folders:
  python parse_stda_xtb_important_descriptors.py --root stda_xtb_test --out stda_xtb_important_descriptors.csv --ewin 10 --xtb4stda /path/to/xtb4stda --stda /path/to/stda

The parser writes <out>.manifest.json with the CSV, parser, executable, and
source-output hashes plus the declared sTDA energy window.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from descriptor_provenance import (
    file_records,
    sha256_file,
    verify_descriptor_csv_manifest,
    write_descriptor_csv_manifest,
)

FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
TRANS_PAT = re.compile(rf"({FLOAT_RE})\s*\(\s*(\d+)\s*->\s*(\d+)\s*\)")
_TDA_DATXY_ROW = re.compile(
    rf"^\s*(\d+)\s+({FLOAT_RE})\s+({FLOAT_RE})\s+({FLOAT_RE})"
    rf"\s+({FLOAT_RE})\s+({FLOAT_RE})\s*$")


def _parse_float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "E"))

IMPORTANT_COLUMNS = [
    "Name",
    "S1_stda_xtb_eV",
    "fS1_stda_xtb",
    "T1_stda_xtb_eV",
    "T2_stda_xtb_eV",
    "DeltaEST_stda_xtb_eV",
    "T2_T1_stda_xtb_eV",
    "S1_T1_config_weight_cosine",
    "S1_T2_config_weight_cosine",
    "S1_T1_character_mismatch",
    "S1_T2_character_mismatch",
    "S1_config_entropy",
    "T1_config_entropy",
    "T2_config_entropy",
    "S1_dominant_weight",
    "T1_dominant_weight",
    "T2_dominant_weight",
    "S1_n_configs_ge_0p02",
    "T1_n_configs_ge_0p02",
    "T2_n_configs_ge_0p02",
]


def numeric_tokens(line: str) -> List[float]:
    vals = []
    for tok in line.replace("D", "E").replace("d", "E").split():
        try:
            vals.append(float(tok))
        except ValueError:
            pass
    return vals


def parse_tda_dat(path: str | Path) -> List[Dict[str, float]]:
    """Parse the official sTDA ``tda.dat`` DATXY block.

    ``print_tdadat`` in the sTDA source writes exactly:
    ``state energy_eV f_length f_velocity R_length R_velocity``.
    Only six-field rows after the literal ``DATXY`` marker are accepted, state
    indices must form 1..N, and the length-form oscillator strength is used.
    This fails closed instead of interpreting unrelated numeric diagnostics or
    an unrecognised future output layout as excited states.
    """
    path = Path(path)
    if not path.is_file():
        return []

    indexed: List[Tuple[int, Dict[str, float]]] = []
    in_datxy = False
    for line in path.read_text(errors="ignore").splitlines():
        raw = line.strip()
        if not raw:
            continue
        if raw.upper()=="DATXY":
            in_datxy=True
            continue
        if not in_datxy:
            continue
        m=_TDA_DATXY_ROW.fullmatch(raw)
        if m:
            state=int(m.group(1))
            energy=_parse_float(m.group(2))
            fosc_length=_parse_float(m.group(3))
            remaining=[_parse_float(m.group(i)) for i in range(4,7)]
            if state>=1 and all(math.isfinite(v) for v in (
                    [energy,fosc_length]+remaining)) and (
                    0.0 < energy < 30.0 and fosc_length >= 0.0):
                indexed.append((state,{"energy_eV":float(energy),
                                       "fosc":float(fosc_length)}))
        elif numeric_tokens(raw):
            # A numeric row with an unexpected width/layout means the producer
            # contract changed or the file is corrupt. Fail the whole parse.
            return []

    if indexed:
        ids=[state for state,_ in indexed]
        if ids != list(range(1,len(ids)+1)):
            return []
        return [row for _,row in indexed]
    return []


def _normalize(vec: Dict[Tuple[int, int], float]) -> Dict[Tuple[int, int], float]:
    # Use squared amplitudes as configuration weights.
    weights = {k: abs(v) ** 2 for k, v in vec.items()}
    total = sum(weights.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in weights.items()}


def _cosine(v1: Dict[Tuple[int, int], float], v2: Dict[Tuple[int, int], float]) -> float:
    a = _normalize(v1)
    b = _normalize(v2)
    if not a or not b:
        return np.nan
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    n1 = math.sqrt(sum(x * x for x in a.values()))
    n2 = math.sqrt(sum(x * x for x in b.values()))
    if n1 <= 0 or n2 <= 0:
        return np.nan
    return float(dot / (n1 * n2))


def _entropy(vec: Dict[Tuple[int, int], float]) -> float:
    w = _normalize(vec)
    if not w:
        return np.nan
    return float(-sum(p * math.log(p + 1e-12) for p in w.values()))


def _dominant_weight(vec: Dict[Tuple[int, int], float]) -> float:
    w = _normalize(vec)
    if not w:
        return np.nan
    return float(max(w.values()))


def _n_configs(vec: Dict[Tuple[int, int], float], threshold: float = 0.02) -> int:
    w = _normalize(vec)
    return int(sum(1 for p in w.values() if p >= threshold))


def parse_stda_out(path: str | Path) -> List[Dict[str, object]]:
    """Parse stda .out states and transition amplitudes such as 0.95(53->54)."""
    path = Path(path)
    if not path.is_file():
        return []

    states: List[Dict[str, object]] = []
    in_table = False
    col_idx = None

    for line in path.read_text(errors="ignore").splitlines():
        raw = line.strip()
        if not raw:
            continue

        if "excitation energies" in raw.lower() and "tda amplitudes" in raw.lower():
            in_table = True
            continue
        if not in_table:
            continue

        parts=raw.split()
        low_parts=[p.lower() for p in parts]
        if "state" in low_parts and "ev" in low_parts:
            try:
                col_idx=(low_parts.index("state"), low_parts.index("ev"),
                         next(i for i,p in enumerate(low_parts) if p.startswith("fl")))
            except (ValueError, StopIteration):
                col_idx=None
            continue

        # Typical row starts: state energy wavelength fL ... transitions...
        vals = numeric_tokens(raw)
        trans = TRANS_PAT.findall(raw)
        if trans and ((col_idx is not None and max(col_idx)<len(parts))
                      or len(vals) >= 4):
            try:
                if col_idx is not None and max(col_idx)<len(parts):
                    state = int(parts[col_idx[0]])
                    energy = _parse_float(parts[col_idx[1]])
                    fosc = _parse_float(parts[col_idx[2]])
                else:
                    # Fallback for old outputs without a parseable header.
                    state = int(round(vals[0]))
                    energy = float(vals[1])
                    fosc = float(vals[3])
            except Exception:
                state = len(states) + 1
                energy = np.nan
                fosc = np.nan

            vec: Dict[Tuple[int, int], float] = {}
            for coeff, occ, virt in trans:
                key = (int(occ), int(virt))
                vec[key] = vec.get(key, 0.0) + _parse_float(coeff)

            states.append({"state": state, "energy_eV": energy, "fosc": fosc, "vec": vec})

    return sorted(states, key=lambda x: int(x.get("state", 999)))


def parse_one(name: str, workdir: str | Path) -> Dict[str, object]:
    workdir = Path(workdir)

    singlet_dat = parse_tda_dat(workdir / "tda_singlet.dat")
    triplet_dat = parse_tda_dat(workdir / "tda_triplet.dat")

    S1 = singlet_dat[0]["energy_eV"] if len(singlet_dat) >= 1 else np.nan
    fS1 = singlet_dat[0]["fosc"] if len(singlet_dat) >= 1 else np.nan
    T1 = triplet_dat[0]["energy_eV"] if len(triplet_dat) >= 1 else np.nan
    T2 = triplet_dat[1]["energy_eV"] if len(triplet_dat) >= 2 else np.nan

    DeltaEST = S1 - T1 if np.isfinite(S1) and np.isfinite(T1) else np.nan
    T2_T1 = T2 - T1 if np.isfinite(T2) and np.isfinite(T1) else np.nan

    singlet_out = parse_stda_out(workdir / "stda_singlet.out")
    triplet_out = parse_stda_out(workdir / "stda_triplet.out")

    S1_vec = singlet_out[0]["vec"] if len(singlet_out) >= 1 else {}
    T1_vec = triplet_out[0]["vec"] if len(triplet_out) >= 1 else {}
    T2_vec = triplet_out[1]["vec"] if len(triplet_out) >= 2 else {}

    ov_11 = _cosine(S1_vec, T1_vec)
    ov_12 = _cosine(S1_vec, T2_vec)

    return {
        "Name": name,
        "S1_stda_xtb_eV": S1,
        "fS1_stda_xtb": fS1,
        "T1_stda_xtb_eV": T1,
        "T2_stda_xtb_eV": T2,
        "DeltaEST_stda_xtb_eV": DeltaEST,
        "T2_T1_stda_xtb_eV": T2_T1,
        "S1_T1_config_weight_cosine": ov_11,
        "S1_T2_config_weight_cosine": ov_12,
        "S1_T1_character_mismatch": 1.0 - ov_11 if np.isfinite(ov_11) else np.nan,
        "S1_T2_character_mismatch": 1.0 - ov_12 if np.isfinite(ov_12) else np.nan,
        "S1_config_entropy": _entropy(S1_vec),
        "T1_config_entropy": _entropy(T1_vec),
        "T2_config_entropy": _entropy(T2_vec),
        "S1_dominant_weight": _dominant_weight(S1_vec),
        "T1_dominant_weight": _dominant_weight(T1_vec),
        "T2_dominant_weight": _dominant_weight(T2_vec),
        "S1_n_configs_ge_0p02": _n_configs(S1_vec),
        "T1_n_configs_ge_0p02": _n_configs(T1_vec),
        "T2_n_configs_ge_0p02": _n_configs(T2_vec),
    }


def write_rows(rows: List[Dict[str, object]], out: str | Path, append: bool = False) -> None:
    out = Path(out)
    mode = "a" if append and out.is_file() else "w"
    with out.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=IMPORTANT_COLUMNS, extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in IMPORTANT_COLUMNS})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="Molecule name, without .xyz")
    ap.add_argument("--workdir", help="Calculation folder for one molecule")
    ap.add_argument("--root", help="Root folder containing one subfolder per molecule")
    ap.add_argument("--out", default="stda_xtb_important_descriptors.csv")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--ewin", type=float, required=True,
                    help="sTDA energy window (eV) used to create the parsed outputs.")
    ap.add_argument("--xtb4stda", required=True,
                    help="xtb4stda executable used to create the parsed outputs.")
    ap.add_argument("--stda", required=True,
                    help="stda executable used to create the parsed outputs.")
    args = ap.parse_args()

    rows: List[Dict[str, object]] = []
    if args.workdir:
        name = args.name or Path(args.workdir).name
        rows.append(parse_one(name, args.workdir))
    elif args.root:
        for d in sorted(glob.glob(os.path.join(args.root, "*"))):
            if os.path.isdir(d):
                rows.append(parse_one(os.path.basename(d), d))
    else:
        raise SystemExit("Provide either --workdir or --root")

    producer = {
        "script": os.path.abspath(__file__),
        "script_sha256": sha256_file(__file__),
        "schema": "stda_xtb_important_descriptors_v5",
    }
    settings = {
        "method": "xtb4stda+stda parsed outputs",
        "ewin_eV": float(args.ewin),
        "xtb4stda_executable": {
            "path": os.path.abspath(args.xtb4stda),
            "sha256": sha256_file(args.xtb4stda),
        },
        "stda_executable": {
            "path": os.path.abspath(args.stda),
            "sha256": sha256_file(args.stda),
        },
        "xtb4stda_executable_sha256": sha256_file(args.xtb4stda),
        "stda_executable_sha256": sha256_file(args.stda),
    }
    prior_batches = []
    if args.append and os.path.isfile(args.out):
        # Do not let appending one newly-provenanced row "launder" a legacy or
        # stale CSV whose earlier rows have no verifiable source history.
        prior = verify_descriptor_csv_manifest(
            args.out,
            expected_kind="stda",
            expected_settings={
                "ewin_eV": settings["ewin_eV"],
                "xtb4stda_executable_sha256":
                    settings["xtb4stda_executable_sha256"],
                "stda_executable_sha256": settings["stda_executable_sha256"],
            },
            expected_producer={
                "schema": producer["schema"],
                "script_sha256": producer["script_sha256"],
            },
        )
        prior_batches = list(prior.get("source_batches") or [])
    write_rows(rows, args.out, append=args.append)
    source_paths = []
    roots = [args.workdir] if args.workdir else [
        d for d in sorted(glob.glob(os.path.join(args.root, "*")))
        if os.path.isdir(d)
    ]
    for root in roots:
        for name in ("tda_singlet.dat", "tda_triplet.dat",
                     "stda_singlet.out", "stda_triplet.out"):
            source_paths.append(os.path.join(root, name))
    batch = {
        "mode": "workdir" if args.workdir else "root",
        "root": os.path.abspath(args.workdir or args.root),
        "files": file_records(source_paths),
    }
    write_descriptor_csv_manifest(
        args.out,
        descriptor_kind="stda",
        producer=producer,
        settings=settings,
        source_batches=prior_batches + [batch],
    )
    print(f"Wrote {len(rows)} row(s) to {args.out}")
    if rows:
        # Print compact first row summary.
        r = rows[-1]
        print("Name=", r["Name"])
        print("S1,T1,T2=", r["S1_stda_xtb_eV"], r["T1_stda_xtb_eV"], r["T2_stda_xtb_eV"])
        print("config-weight cosine S1-T1,S1-T2=",
              r["S1_T1_config_weight_cosine"],
              r["S1_T2_config_weight_cosine"])


if __name__ == "__main__":
    main()
