#!/usr/bin/env python3
"""
xtb_descriptors.py — GFN2-xTB ground-state descriptors for MR-TADF molecules
============================================================================
Runs the **standalone xTB binary** (GFN2-xTB single point) on every geometry
in a folder of .xyz files, parses ground-state electronic-structure
quantities, derives conceptual-DFT reactivity descriptors, adds cheap
heavy-atom structural features (a Z^4 spin-orbit proxy), then measures how
well each descriptor correlates with the TD-DFT target columns
(DeltaEST, T2-T1, T1-S1(SOC), T2-S1(SOC), Oscillator Strengths, Singlets).

This is a TEST / screening tool: it tells you which xTB-derived features are
worth adding to the surrogate's feature matrix, BEFORE wiring them into the
training pipeline.

xTB is ground-state only: it does NOT compute excited states or SOC directly.
The descriptors are physically-motivated *predictors*:
  • frontier orbitals / gap  -> singlet/triplet energies, ΔE_ST
  • dipole                    -> charge-transfer character (small ΔE_ST)
  • Σ Z^4, heavy-atom counts  -> spin-orbit coupling magnitude
  • electronegativity/hardness/electrophilicity (Koopmans/CDFT)

Outputs (in --out dir):
  xtb_descriptors.csv          one row per molecule, all descriptors
  xtb_descriptors.csv.manifest.json
                               hash-verified geometry/method/tool provenance
  xtb_target_correlations.csv  Pearson r + Spearman ρ of every descriptor
                               vs every target (the headline result)
  xtb_failures.txt             molecules xTB could not process
  xtb_cache/<manifest-hash>.json
                               per-molecule parsed cache (re-run is instant)

Usage
-----
  # quick test on 6 molecules:
  python xtb_descriptors.py --limit 6

  # full run:
  python xtb_descriptors.py --workers 6

  # custom paths:
  python xtb_descriptors.py --xyz_dir validatedxyz \
      --target target5-new1_reordered.xlsx --out xtb_out --workers 6

Requires the standalone xtb binary (the `descriptor` conda env has xtb 6.7).
"""
import os, sys, re, json, shutil, argparse, tempfile, subprocess, logging, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from descriptor_provenance import sha256_file, write_descriptor_csv_manifest

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("xtb-desc")

TARGETS = ["DeltaEST", "T2-T1", "T1-S1(SOC)", "T2-S1(SOC)",
           "Oscillator Strengths", "Singlets"]

# Atomic numbers for elements that appear in MR-TADF chemistry.
_Z = {"H":1,"B":5,"C":6,"N":7,"O":8,"F":9,"Si":14,"P":15,"S":16,"Cl":17,
      "Ge":32,"As":33,"Se":34,"Br":35,"Sb":51,"Te":52,"I":53}


# ─────────────────────────────────────────────────────────────────────
#  xTB binary discovery + invocation
# ─────────────────────────────────────────────────────────────────────
def find_xtb(explicit=None):
    """Locate the xtb executable. Order: --xtb arg, PATH, the conda env that
    is running this interpreter, the known anaconda 'descriptor' env."""
    cands = []
    if explicit:
        cands.append(explicit)
    w = shutil.which("xtb")
    if w:
        cands.append(w)
    envbin = os.path.join(os.path.dirname(sys.executable), "Library", "bin", "xtb.exe")
    cands.append(envbin)
    cands.append(r"C:\Users\Woon\anaconda3\envs\descriptor\Library\bin\xtb.exe")
    for c in cands:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError(
        "xtb executable not found. Pass --xtb <path-to-xtb.exe>. Tried: "
        + "; ".join(str(c) for c in cands))


def _xtb_env(xtb_path, omp_threads=2):
    env = os.environ.copy()
    bindir = os.path.dirname(xtb_path)
    env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)
    env["OMP_STACKSIZE"] = "1G"
    # xtb parameter data (harmless if unused — GFN2 params are compiled in)
    share = os.path.join(os.path.dirname(bindir), "share", "xtb")
    if os.path.isdir(share):
        env.setdefault("XTBPATH", share)
    return env


_FILE_SHA256_CACHE = {}

def _sha256_file(path, block_size=1<<20):
    try:
        rp = os.path.abspath(path)
        st = os.stat(rp)
        mt = getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))
        key = (rp, st.st_size, mt)
        if key in _FILE_SHA256_CACHE:
            return _FILE_SHA256_CACHE[key]
        h = hashlib.sha256()
        with open(rp, "rb") as fh:
            for chunk in iter(lambda: fh.read(block_size), b""):
                h.update(chunk)
        digest = h.hexdigest()
        _FILE_SHA256_CACHE[key] = digest
        return digest
    except Exception:
        return None


def _exe_manifest(path):
    if not path:
        return {"path": None, "sha256": None}
    try:
        rp = os.path.abspath(path)
    except Exception:
        rp = str(path)
    return {"path": rp, "sha256": _sha256_file(rp)}


def _cache_key_from_manifest(manifest, n=24):
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                         default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:n]


def _cache_file_for_manifest(cache_dir, manifest):
    return os.path.join(cache_dir, f"{_cache_key_from_manifest(manifest)}.json")


def _read_manifest_cache(cache_path, manifest):
    if not os.path.isfile(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as fh:
            rec = json.load(fh)
        if rec.get("_ok") and rec.get("_manifest") == manifest:
            return rec
    except Exception:
        return None
    return None


def _json_safe(v):
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


def _write_manifest_cache(cache_path, manifest, rec):
    try:
        out = _json_safe(rec)
        out["_ok"] = True
        out["_manifest"] = manifest
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, sort_keys=True)
    except Exception:
        pass


def run_xtb_raw(xyz_path, xtb_path, gfn=2, chrg=0, uhf=0, omp_threads=2, timeout=600):
    """Run a GFN-xTB single point in an isolated scratch dir; return stdout."""
    work = tempfile.mkdtemp(prefix="xtb_")
    try:
        # Copy the geometry to an ASCII scratch name and run xtb on the
        # relative path. The xtb C binary cannot open file paths containing
        # non-ASCII characters on Windows (Greek-named molecules like
        # ω-/γ-/ν- otherwise fail with "no HOMO/LUMO"). The scratch dir is
        # under %TEMP% (ASCII), so the path xtb sees is always ASCII.
        local = os.path.join(work, "mol.xyz")
        shutil.copy2(xyz_path, local)
        cmd = [xtb_path, "mol.xyz", "--gfn", str(gfn),
               "--sp", "--chrg", str(chrg), "--uhf", str(uhf), "--norestart"]
        p = subprocess.run(cmd, cwd=work, env=_xtb_env(xtb_path, omp_threads),
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        # Explicit success gate: a NONZERO xtb exit means the single point did
        # not terminate normally (SCF failure, geometry/atom-overlap error, …).
        # Returning the (possibly partial) output would let parse_xtb pick up
        # orbital energies from a non-converged run as if they were valid. We
        # return "" instead so the caller's "no HOMO/LUMO" check imputes this
        # molecule — matching the returncode discipline used in the sTDA chain.
        if p.returncode != 0:
            tail=(p.stderr or p.stdout or "").strip().splitlines()
            log.warning("xtb exited %d for %s: %s", p.returncode,
                        os.path.basename(str(xyz_path)), tail[-1] if tail else "")
            return ""
        return (p.stdout or "") + "\n" + (p.stderr or "")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────
#  parsers
# ─────────────────────────────────────────────────────────────────────
# Robust scientific-number atom: accepts +/- sign, optional integer/fraction,
# and optional E/e or Fortran D/d exponent.
# Previous (-?\d+\.\d+) regex rejected exponent forms — if a future xtb build
# (or a localised build) ever emits scientific notation, the silent miss would
# zero out HL-gap / total-energy / orbital-energy. Accept those forms and
# identify the eV orbital column from its Eh-to-eV relationship.
_NUM = r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?"
_re_gap   = re.compile(r"HL-Gap\s+(" + _NUM + r")\s+Eh\s+(" + _NUM + r")\s+eV",
                       re.IGNORECASE)
_re_etot  = re.compile(r"total energy\s+(" + _NUM + r")\s+Eh", re.IGNORECASE)
_re_orb   = re.compile(r"^\s*\d+\s+(?:" + _NUM + r")?\s*" + _NUM + r"\s+(" + _NUM + r")")

def _parse_num(text):
    return float(str(text).replace("D", "E").replace("d", "e"))

def _orbital_ev_from_line(line):
    """Extract eV from an xTB orbital row without fixed token positions.

    Prefer the numeric pair satisfying E_eV ~= 27.211386 * E_Eh. This remains
    correct if a future table inserts/reorders other numeric columns.
    """
    prefix=re.split(r"\((?:HOMO|LUMO)\)", line, maxsplit=1,
                    flags=re.IGNORECASE)[0]
    vals=re.findall(_NUM, prefix)
    if len(vals) < 3 or not re.match(r"^\s*\d+\b", prefix):
        return None
    try:
        nums=[_parse_num(v) for v in vals[1:]]  # exclude orbital index
        for eh in nums:
            expected=eh*27.211386
            for ev in nums:
                if abs(ev-expected) <= max(0.03, 0.002*abs(expected)):
                    return ev
        # Two numeric fields after the index can legitimately mean
        # occupation+eV in a compact table. With >2 unmatched fields the eV
        # column is ambiguous, so fail closed instead of silently choosing one.
        return nums[-1] if len(nums)==2 else None
    except ValueError:
        return None

def parse_xtb(out):
    """Extract frontier orbitals (eV), HL-gap, dipole, total energy."""
    d = {}
    homo_ev = lumo_ev = None
    homo1_ev = lumo1_ev = None
    # Frontier orbitals from explicitly tagged orbital-table rows and their
    # neighbours. Do not match summary text such as "HOMO-LUMO gap": older
    # logic matched those words too and overwrote correctly parsed energies
    # with None near the end of otherwise successful xTB 6.7.1 output.
    lines = out.splitlines()
    for i, ln in enumerate(lines):
        if re.search(r"\(\s*HOMO\s*\)", ln, re.IGNORECASE):
            value = _orbital_ev_from_line(ln)
            if value is not None:
                homo_ev = value
            # HOMO-1 = previous orbital line
            for j in range(i-1, max(i-4, -1), -1):
                v = _orbital_ev_from_line(lines[j])
                if v is not None: homo1_ev = v; break
        if re.search(r"\(\s*LUMO\s*\)", ln, re.IGNORECASE):
            value = _orbital_ev_from_line(ln)
            if value is not None:
                lumo_ev = value
            for j in range(i+1, min(i+4, len(lines))):
                v = _orbital_ev_from_line(lines[j])
                if v is not None: lumo1_ev = v; break
    m = _re_gap.search(out)
    gap_ev = _parse_num(m.group(2)) if m else (
        (lumo_ev - homo_ev) if (homo_ev is not None and lumo_ev is not None) else None)
    m = _re_etot.search(out)
    etot = _parse_num(m.group(1)) if m else None
    # dipole: first "full:" line after "molecular dipole:" (4 columns -> last=tot)
    dip = None
    try:
        k = next(i for i, ln in enumerate(lines) if "molecular dipole" in ln.lower())
        for ln in lines[k+1:k+6]:
            if "full:" in ln.lower():
                nums = re.findall(_NUM, ln)   # robust scientific-number atom
                if len(nums) >= 4:
                    dip = _parse_num(nums[-1]); break
    except StopIteration:
        pass
    d.update(E_HOMO=homo_ev, E_LUMO=lumo_ev, E_HOMO_1=homo1_ev, E_LUMO_1=lumo1_ev,
             gap=gap_ev, dipole=dip, E_total_Eh=etot)
    return d


def cdft_descriptors(d):
    """Conceptual-DFT reactivity descriptors from frontier orbitals (eV)."""
    H, L = d.get("E_HOMO"), d.get("E_LUMO")
    if H is None or L is None:
        return {}
    ip, ea = -H, -L                     # Koopmans
    chi = 0.5 * (ip + ea)               # electronegativity (= -μ)
    eta = 0.5 * (L - H)                 # chemical hardness (= gap/2)
    out = {"IP_koop": ip, "EA_koop": ea, "electronegativity": chi,
           "chem_potential": -chi, "hardness": eta,
           "softness": (1.0/eta if eta not in (0, None) else np.nan),
           "electrophilicity": (chi*chi/(2*eta) if eta else np.nan)}
    if d.get("E_HOMO_1") is not None:
        out["E_HOMO_1"] = d["E_HOMO_1"]
    if d.get("E_LUMO_1") is not None:
        out["E_LUMO_1"] = d["E_LUMO_1"]
    return out


def structural_features(xyz_path):
    """Heavy-atom / composition features straight from the .xyz coordinates.
    Σ Z^4 is a simple heuristic heavy-atom proxy for spin-orbit coupling."""
    elems = []
    with open(xyz_path, "r", encoding="utf-8", errors="ignore") as fh:
        lines = fh.read().splitlines()
    try:
        n = int(lines[0].split()[0])
    except Exception:
        n = len(lines) - 2
    for ln in lines[2:2+n]:
        p = ln.split()
        if len(p) >= 4:
            elems.append(p[0])
    zs = np.array([_Z.get(e, _Z.get(e.capitalize(), 0)) for e in elems], dtype=float)
    zs = zs[zs > 0]
    heavy = zs[zs > 1]
    zheavy = zs[zs > 10]      # true heavy atoms (Si,P,S,Cl,Se,Br,Te,I) — excludes C/N/O/F/B/H
    cnt = lambda Z: int(np.sum(zs == Z))
    return {"n_atoms": int(len(zs)), "n_heavy": int(len(heavy)),
            "Zmax": float(zs.max()) if len(zs) else 0.0,
            "sum_Z2": float(np.sum(zs**2)),
            "sum_Z4": float(np.sum(zs**4)),          # all-atom: ~ molecular size (carbon-dominated)
            # Heavy-atom-only Z^4 — a more targeted heuristic SOC proxy.
            # Σ Z^4 over all atoms is swamped by the many carbons (6^4 each)
            # and so just tracks size; restricting to Z>10 isolates the
            # actual heavy-atom contribution that drives SOC.
            "sum_Z4_heavy": float(np.sum(zheavy**4)),
            "n_heavy10": int(len(zheavy)),
            "max_Z4": float((zs**4).max()) if len(zs) else 0.0,
            "n_B": cnt(5), "n_N": cnt(7), "n_O": cnt(8), "n_F": cnt(9),
            "n_S": cnt(16), "n_Se": cnt(34), "n_Te": cnt(52),
            "has_heavy_chalcogen": int(cnt(16)+cnt(34)+cnt(52) > 0)}


# ─────────────────────────────────────────────────────────────────────
#  per-molecule driver (with on-disk cache)
# ─────────────────────────────────────────────────────────────────────
def featurize_one(name, xyz_path, xtb_path, cache_dir, gfn, omp_threads,
                  timeout, use_cache=True):
    manifest = {
        "schema": "xtb_descriptors_training_v3",
        "name": str(name),
        "xyz_path": os.path.abspath(xyz_path),
        "geometry_sha256": _sha256_file(xyz_path),
        "method": "GFN-xTB single point",
        "gfn": int(gfn),
        "charge": 0,
        "uhf": 0,
        "xtb_executable": _exe_manifest(xtb_path),
        "timeout_s": int(timeout),
        "omp_threads": int(omp_threads),
        "parser": {
            "version": "xtb_descriptors_v3",
            "path": os.path.abspath(__file__),
            "sha256": _sha256_file(__file__),
        },
        "payload": "parsed_xTB_stdout_only",
    }
    cache = _cache_file_for_manifest(cache_dir, manifest)
    _PK = ("E_HOMO", "E_LUMO", "E_HOMO_1", "E_LUMO_1", "gap", "dipole", "E_total_Eh")
    parsed = None
    # Cache stores ONLY the expensive xTB parse; cheap structural/CDFT
    # descriptors are always recomputed fresh, so changing them needs no
    # xTB rerun. Old name-only caches are intentionally ignored because they
    # cannot prove which geometry, binary, or parser produced them.
    if use_cache and os.path.isfile(cache):
        cj = _read_manifest_cache(cache, manifest)
        if cj is not None:
            parsed = cj.get("parsed") or {k: cj.get(k) for k in _PK}
            if not isinstance(parsed, dict) or \
               parsed.get("E_HOMO") is None or parsed.get("E_LUMO") is None:
                parsed = None
    if parsed is None:
        try:
            out = run_xtb_raw(xyz_path, xtb_path, gfn=gfn, omp_threads=omp_threads,
                              timeout=timeout)
        except subprocess.TimeoutExpired:
            return name, None, "timeout"
        except Exception as e:
            return name, None, f"{type(e).__name__}: {e}"
        parsed = parse_xtb(out)
        if parsed.get("E_HOMO") is None or parsed.get("E_LUMO") is None:
            return name, None, "xtb produced no HOMO/LUMO (see stdout)"
        _write_manifest_cache(cache, manifest, {"parsed": parsed})
    rec = {}
    rec.update(parsed)
    rec.update(cdft_descriptors(parsed))
    rec.update(structural_features(xyz_path))
    rec["gap_recompute"] = (parsed["E_LUMO"] - parsed["E_HOMO"])
    rec["E_total_per_atom"] = (parsed["E_total_Eh"]/rec["n_atoms"]
                               if parsed.get("E_total_Eh") and rec.get("n_atoms") else np.nan)
    return name, rec, None


def _safe(s):
    return re.sub(r'[^\w.+-]', '_', str(s))


# ─────────────────────────────────────────────────────────────────────
#  correlation analysis
# ─────────────────────────────────────────────────────────────────────
def _safe_corr(x, y, method):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return np.nan, int(m.sum())
    from scipy.stats import pearsonr, spearmanr
    try:
        r = pearsonr(x[m], y[m])[0] if method == "pearson" else spearmanr(x[m], y[m])[0]
        return float(r), int(m.sum())
    except Exception:
        return np.nan, int(m.sum())


def correlation_report(feat_df, tgt_df, out_dir):
    """feat_df keyed by 'Name'; tgt_df has 'Name' + TARGET columns."""
    # v20.1: drop duplicate-Name rows (keep first) before the name-only merge —
    # a repeated key Cartesian-expands those rows and distorts the correlations.
    for _nm, _d in (("feature", feat_df), ("target", tgt_df)):
        if "Name" in _d.columns:
            _dup = int(_d["Name"].astype(str).duplicated().sum())
            if _dup:
                log.warning("Dropping %d duplicate-Name row(s) in %s table (keep first)",
                            _dup, _nm)
    if "Name" in feat_df.columns:
        feat_df = feat_df.drop_duplicates(subset="Name", keep="first")
    if "Name" in tgt_df.columns:
        tgt_df = tgt_df.drop_duplicates(subset="Name", keep="first")
    merged = feat_df.merge(tgt_df, on="Name", how="inner")
    log.info("Correlation set: %d molecules with both xTB descriptors and targets",
             len(merged))
    desc_cols = [c for c in feat_df.columns
                 if c != "Name" and pd.api.types.is_numeric_dtype(feat_df[c])]
    rows = []
    for d in desc_cols:
        row = {"descriptor": d}
        for t in TARGETS:
            if t not in merged.columns:
                continue
            yt = pd.to_numeric(merged[t], errors="coerce")
            r, n = _safe_corr(merged[d], yt, "pearson")
            rho, _ = _safe_corr(merged[d], yt, "spearman")
            row[f"{t}|pearson"] = r
            row[f"{t}|spearman"] = rho
            row[f"{t}|n"] = n
        rows.append(row)
    corr = pd.DataFrame(rows)
    path = os.path.join(out_dir, "xtb_target_correlations.csv")
    corr.to_csv(path, index=False)
    log.info("Wrote %s", path)

    # console summary: top-3 |Spearman| descriptors per target
    log.info("=" * 70)
    log.info("TOP xTB DESCRIPTORS BY |Spearman rho| PER TARGET")
    log.info("=" * 70)
    for t in TARGETS:
        col = f"{t}|spearman"
        if col not in corr.columns:
            continue
        sub = corr[["descriptor", col]].dropna()
        sub = sub.reindex(sub[col].abs().sort_values(ascending=False).index).head(3)
        parts = [f"{row['descriptor']}={row[col]:+.3f}" for _, row in sub.iterrows()]
        log.info("  %-22s : %s", t, "   ".join(parts) if parts else "(no signal)")
    return corr, merged


# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="GFN2-xTB ground-state descriptors + target correlation")
    ap.add_argument("--xyz_dir", default="validatedxyz")
    ap.add_argument("--target", default="target5-new1_reordered.xlsx")
    ap.add_argument("--out", default="xtb_out")
    ap.add_argument("--xtb", default=None, help="path to xtb.exe (auto-detected if omitted)")
    ap.add_argument("--gfn", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4, help="parallel xtb processes")
    ap.add_argument("--omp_threads", type=int, default=2, help="OMP threads per xtb process")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0, help="only process first N xyz (0=all)")
    ap.add_argument("--no_cache", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cache_dir = os.path.join(args.out, "xtb_cache")
    os.makedirs(cache_dir, exist_ok=True)

    xtb_path = find_xtb(args.xtb)
    log.info("xtb binary: %s", xtb_path)
    try:
        v = subprocess.run([xtb_path, "--version"], env=_xtb_env(xtb_path),
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
        ver = next((l.strip() for l in (v.stdout+v.stderr).splitlines()
                    if "version" in l.lower()), "?")
        log.info("xtb %s", ver)
    except Exception as e:
        log.warning("could not query xtb version: %s", e)

    xyz_files = sorted(f for f in os.listdir(args.xyz_dir) if f.lower().endswith(".xyz"))
    if args.limit:
        xyz_files = xyz_files[:args.limit]
    log.info("Geometries to process: %d (from %s)", len(xyz_files), args.xyz_dir)

    results = {}; failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for f in xyz_files:
            name = f[:-4]
            futs[ex.submit(featurize_one, name, os.path.join(args.xyz_dir, f),
                           xtb_path, cache_dir, args.gfn, args.omp_threads,
                           args.timeout, not args.no_cache)] = name
        done = 0
        for fut in as_completed(futs):
            name, rec, err = fut.result()
            done += 1
            if rec is not None:
                results[name] = rec
            else:
                failures.append((name, err))
                log.warning("  [%d/%d] FAILED %s: %s", done, len(xyz_files), name, err)
            if done % 25 == 0:
                log.info("  progress: %d/%d (ok=%d, fail=%d)",
                         done, len(xyz_files), len(results), len(failures))

    log.info("xTB done: %d ok, %d failed", len(results), len(failures))
    if failures:
        with open(os.path.join(args.out, "xtb_failures.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(f"{n}\t{e}" for n, e in failures) + "\n")

    if not results:
        log.error("No successful xTB runs — aborting."); sys.exit(1)

    feat_df = pd.DataFrame([dict(Name=n, **{k: v for k, v in rec.items() if k != "_ok"})
                            for n, rec in results.items()])
    feat_df = feat_df.sort_values("Name").reset_index(drop=True)
    fpath = os.path.join(args.out, "xtb_descriptors.csv")
    feat_df.to_csv(fpath, index=False)
    write_descriptor_csv_manifest(
        fpath,
        descriptor_kind="xtb",
        producer={
            "script": os.path.abspath(__file__),
            "script_sha256": sha256_file(__file__),
            "schema": "xtb_descriptors_training_v3",
        },
        settings={
            "method": "GFN-xTB single point",
            "gfn": int(args.gfn),
            "charge": 0,
            "uhf": 0,
            "xtb_executable": _exe_manifest(xtb_path),
            "xtb_executable_sha256": sha256_file(xtb_path),
            "timeout_s": int(args.timeout),
            "omp_threads": int(args.omp_threads),
        },
        source_files=[os.path.join(args.xyz_dir, f) for f in xyz_files],
    )
    log.info("Wrote %s  (%d molecules, %d descriptors)",
             fpath, len(feat_df), feat_df.shape[1]-1)

    # load targets
    t = pd.read_excel(args.target)
    t = t.rename(columns={t.columns[0]: "Name"})
    t["Name"] = t["Name"].astype(str).str.strip()
    keep = ["Name"] + [c for c in TARGETS if c in t.columns]
    correlation_report(feat_df, t[keep], args.out)
    log.info("Done.")


if __name__ == "__main__":
    main()
