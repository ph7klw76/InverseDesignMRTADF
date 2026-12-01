#!/usr/bin/env python3
"""
stda_descriptors.py — sTDA-xTB excited-state descriptors for MR-TADF molecules
==============================================================================
Runs sTDA-xTB (xtb4stda → stda) on every geometry in validatedxyz/ to obtain
the VERTICAL singlet and triplet excitation spectra, then derives low-cost
semiempirical excited-state correlates of the supervised TD-DFT targets and
measures their correlation with target5-new1_reordered.xlsx.

Unlike ground-state xTB (xtb_descriptors.py), sTDA-xTB computes
semiempirical excited states, so it can provide useful correlates of the
excited-state targets:

  Singlets   ≈ S1_eV               (vertical S1)
  DeltaEST   ≈ dEST_stda = S1 - T1
  T2-T1      ≈ T2T1_stda = T2 - T1
  OscStr     ≈ fL_S1               (S0->S1 oscillator strength)
  SOC (both) : NOT available from sTDA (needs SOC matrix elements / PySOC)

These columns double as the Δ-learning baseline used by
mr_tadf_bo_pipeline_v18.py --delta_learning.

Workflow per molecule (in an isolated ASCII scratch dir):
  xtb4stda mol.xyz            -> wfn.xtb            (GFN-xTB wavefunction)
  stda -xtb -e <ewin>         -> singlet states
  stda -xtb -t -e <ewin>      -> triplet states

Outputs (in --out dir):
  stda_descriptors.csv           one row per molecule
  stda_descriptors.csv.manifest.json
                                 hash-verified geometry/method/tool provenance
  stda_target_correlations.csv   Pearson r + Spearman rho vs each target
  stda_failures.txt
  stda_cache/<manifest-hash>.json

Requires `stda` (and `xtb4stda`):  conda install -n descriptor -c conda-forge stda

Usage:
  python stda_descriptors.py --limit 5            # quick test
  python stda_descriptors.py --workers 6          # full run
"""
import os, sys, re, json, shutil, argparse, tempfile, subprocess, logging, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from descriptor_provenance import sha256_file, write_descriptor_csv_manifest

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("stda-desc")

TARGETS = ["DeltaEST", "T2-T1", "T1-S1(SOC)", "T2-S1(SOC)",
           "Oscillator Strengths", "Singlets"]


# ─────────────────────────────────────────────────────────────────────
#  executable discovery
# ─────────────────────────────────────────────────────────────────────
def _find_exe(names, explicit=None):
    cands = []
    if explicit:
        cands.append(explicit)
    for n in names:
        w = shutil.which(n)
        if w:
            cands.append(w)
        cands.append(os.path.join(os.path.dirname(sys.executable), "Library", "bin", n + ".exe"))
        cands.append(os.path.join(os.path.dirname(sys.executable), "bin", n))
        cands.append(rf"C:\Users\Woon\anaconda3\envs\descriptor\Library\bin\{n}.exe")
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def _env(*bindirs, omp_threads=2):
    env = os.environ.copy()
    for b in bindirs:
        if b:
            env["PATH"] = b + os.pathsep + env.get("PATH", "")
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)
    env["OMP_STACKSIZE"] = "1G"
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
        with open(cache_path, encoding="utf-8") as fh:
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
        out = {k: _json_safe(v) for k, v in rec.items()}
        out["_ok"] = True
        out["_manifest"] = manifest
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, sort_keys=True)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────
#  run + parse  (VERIFY format against real stda output after install)
# ─────────────────────────────────────────────────────────────────────
def run_stda(xyz_path, xtb4stda, stda, ewin=10.0, omp_threads=2, timeout=600):
    """Run xtb4stda then stda for singlets and triplets in an ASCII scratch
    dir. Returns (singlet_stdout, triplet_stdout)."""
    work = tempfile.mkdtemp(prefix="stda_")
    bin_x = os.path.dirname(xtb4stda); bin_s = os.path.dirname(stda)
    env = _env(bin_x, bin_s, omp_threads=omp_threads)
    env.setdefault("XTB4STDAHOME", bin_x)
    def _tail(proc, n=2000):
        msg = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return msg[-n:] if msg else "(no stdout/stderr)"
    def _remove_if_exists(path):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
    try:
        local = os.path.join(work, "mol.xyz")
        shutil.copy2(xyz_path, local)
        # 1) wavefunction
        wfn = os.path.join(work, "wfn.xtb")
        _remove_if_exists(wfn)
        r = subprocess.run([xtb4stda, "mol.xyz"], cwd=work, env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"xtb4stda failed: {_tail(r)}")
        if not os.path.isfile(wfn):
            raise RuntimeError("xtb4stda did not produce wfn.xtb")
        # 2) singlets, 3) triplets
        tda = os.path.join(work, "tda.dat")
        _remove_if_exists(tda)
        s = subprocess.run([stda, "-xtb", "-e", str(ewin)], cwd=work, env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        if s.returncode != 0:
            raise RuntimeError(f"singlet stda failed: {_tail(s)}")
        if not parse_states((s.stdout or "") + "\n" + (s.stderr or ""), 1):
            raise RuntimeError(f"singlet stda produced no parseable states: {_tail(s)}")
        _remove_if_exists(tda)
        t = subprocess.run([stda, "-xtb", "-t", "-e", str(ewin)], cwd=work, env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        if t.returncode != 0:
            raise RuntimeError(f"triplet stda failed: {_tail(t)}")
        if not parse_states((t.stdout or "") + "\n" + (t.stderr or ""), 1):
            raise RuntimeError(f"triplet stda produced no parseable states: {_tail(t)}")
        return (s.stdout or "") + "\n" + (s.stderr or ""), \
               (t.stdout or "") + "\n" + (t.stderr or "")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# State table line in stda output looks like (to be verified):
#    state    eV      nm       fL        Rv(corr)
#       1    3.2345   383.2   0.0021    ...
# All numeric columns accept the full scientific-number form (sign, optional
# integer/fraction, optional E/e or Fortran D/d exponent). Previously only the fL column did,
# so an eV/nm column emitted as 3.2345E+00 / 1.E3 by a non-default stda build
# (or a localised numeric printer) would silently fail the line match.
_NUM = r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?"
_re_state = re.compile(
    r"^\s*(\d+)\s+(" + _NUM + r")\s+(" + _NUM + r")\s+(" + _NUM + r")")

def _parse_num(text):
    return float(str(text).replace("D", "E").replace("d", "e"))

def parse_states(out, max_n=5):
    """Parse (energy_eV, oscillator_strength) for the first max_n states from
    an stda stdout. Returns list of (E_eV, fL)."""
    states = []
    in_block = False
    col_idx = None
    for ln in out.splitlines():
        low = ln.lower()
        if "state" in low and "ev" in low and ("fl" in low or "nm" in low):
            in_block = True
            toks=low.split()
            try:
                col_idx=(toks.index("state"), toks.index("ev"),
                         next(i for i,t in enumerate(toks) if t.startswith("fl")))
            except (ValueError, StopIteration):
                col_idx=None
            continue
        if in_block:
            parts=ln.split()
            parsed=None
            if col_idx is not None and max(col_idx)<len(parts):
                try:
                    int(parts[col_idx[0]])
                    parsed=(_parse_num(parts[col_idx[1]]),
                            _parse_num(parts[col_idx[2]]))
                except ValueError:
                    parsed=None
            if parsed is None:
                m = _re_state.match(ln)
                if m:
                    parsed=(_parse_num(m.group(2)), _parse_num(m.group(4)))
            if parsed is not None:
                states.append(parsed)
            elif states and ln.strip() == "":
                break
    # fallback: if header not found, scan all matching lines
    if not states:
        for ln in out.splitlines():
            m = _re_state.match(ln)
            if m:
                states.append((_parse_num(m.group(2)), _parse_num(m.group(4))))
    return states[:max_n]


def featurize(s_out, t_out):
    s = parse_states(s_out, 5)
    t = parse_states(t_out, 5)
    if not s or not t:
        return None
    d = {}
    for i, (e, f) in enumerate(s[:3], 1):
        d[f"S{i}_eV"] = e; d[f"fL_S{i}"] = f
    for i, (e, f) in enumerate(t[:3], 1):
        d[f"T{i}_eV"] = e
    S1 = s[0][0]; T1 = t[0][0]
    d["fL_S1"] = s[0][1]
    d["fL_max5"] = max(f for _, f in s)
    d["sum_fL5"] = float(sum(f for _, f in s))
    d["dEST_stda"] = S1 - T1                          # ≈ DeltaEST
    d["T2T1_stda"] = (t[1][0] - T1) if len(t) > 1 else np.nan   # ≈ T2-T1
    d["S1T1_count_T_below_S1"] = int(sum(1 for e, _ in t if e < S1))
    if len(s) > 1: d["S2S1_gap"] = s[1][0] - S1
    return d


# ─────────────────────────────────────────────────────────────────────
#  per-molecule driver with cache
# ─────────────────────────────────────────────────────────────────────
def _safe(s):
    return re.sub(r'[^\w.+-]', '_', str(s))

def featurize_one(name, xyz_path, xtb4stda, stda, cache_dir, ewin,
                  omp_threads, timeout, use_cache=True):
    manifest = {
        "schema": "stda_descriptors_training_v3",
        "name": str(name),
        "xyz_path": os.path.abspath(xyz_path),
        "geometry_sha256": _sha256_file(xyz_path),
        "method": "xtb4stda+stda",
        "ewin_eV": float(ewin),
        "xtb4stda_executable": _exe_manifest(xtb4stda),
        "stda_executable": _exe_manifest(stda),
        "timeout_s": int(timeout),
        "omp_threads": int(omp_threads),
        "parser": {
            "version": "stda_descriptors_v3",
            "path": os.path.abspath(__file__),
            "sha256": _sha256_file(__file__),
        },
    }
    cache = _cache_file_for_manifest(cache_dir, manifest)
    if use_cache and os.path.isfile(cache):
        rec = _read_manifest_cache(cache, manifest)
        if rec is not None:
            return name, {k: v for k, v in rec.items()
                          if k not in ("_ok", "_manifest")}, None
    try:
        s_out, t_out = run_stda(xyz_path, xtb4stda, stda, ewin=ewin,
                                omp_threads=omp_threads, timeout=timeout)
    except subprocess.TimeoutExpired:
        return name, None, "timeout"
    except Exception as e:
        return name, None, f"{type(e).__name__}: {e}"
    rec = featurize(s_out, t_out)
    if rec is None:
        return name, None, "stda produced no parseable states"
    try:
        _write_manifest_cache(cache, manifest, rec)
    except Exception:
        pass
    return name, rec, None


# ─────────────────────────────────────────────────────────────────────
#  correlation report  (same convention as xtb_descriptors.py)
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
    log.info("Correlation set: %d molecules", len(merged))
    desc_cols = [c for c in feat_df.columns
                 if c != "Name" and pd.api.types.is_numeric_dtype(feat_df[c])]
    rows = []
    for d in desc_cols:
        row = {"descriptor": d}
        for t in TARGETS:
            if t not in merged.columns:
                continue
            yt = pd.to_numeric(merged[t], errors="coerce")
            row[f"{t}|pearson"], row[f"{t}|n"] = _safe_corr(merged[d], yt, "pearson")
            row[f"{t}|spearman"], _ = _safe_corr(merged[d], yt, "spearman")
        rows.append(row)
    corr = pd.DataFrame(rows)
    corr.to_csv(os.path.join(out_dir, "stda_target_correlations.csv"), index=False)
    log.info("=" * 72)
    log.info("sTDA-xTB descriptor correlation with TD-DFT targets")
    log.info("=" * 72)
    for t in TARGETS:
        col = f"{t}|spearman"
        if col not in corr.columns:
            continue
        sub = corr[["descriptor", col]].dropna()
        sub = sub.reindex(sub[col].abs().sort_values(ascending=False).index).head(3)
        parts = [f"{r['descriptor']}={r[col]:+.3f}" for _, r in sub.iterrows()]
        log.info("  %-22s : %s", t, "   ".join(parts) if parts else "(no signal)")
    return corr


# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="sTDA-xTB excited-state descriptors + target correlation")
    ap.add_argument("--xyz_dir", default="validatedxyz")
    ap.add_argument("--target", default="target5-new1_reordered.xlsx")
    ap.add_argument("--out", default="stda_out")
    ap.add_argument("--stda", default=None, help="path to stda executable")
    ap.add_argument("--xtb4stda", default=None, help="path to xtb4stda executable")
    ap.add_argument("--ewin", type=float, default=10.0, help="energy window (eV) for stda")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp_threads", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no_cache", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cache_dir = os.path.join(args.out, "stda_cache"); os.makedirs(cache_dir, exist_ok=True)

    stda = _find_exe(["stda", "stda_v1.6.3", "stda_v1.6.1"], args.stda)
    xtb4stda = _find_exe(["xtb4stda"], args.xtb4stda)
    if not stda:
        sys.exit("stda executable not found. Install: conda install -n descriptor -c conda-forge stda")
    if not xtb4stda:
        sys.exit("xtb4stda executable not found (usually ships with the stda package).")
    log.info("stda     : %s", stda)
    log.info("xtb4stda : %s", xtb4stda)

    xyz_files = sorted(f for f in os.listdir(args.xyz_dir) if f.lower().endswith(".xyz"))
    if args.limit:
        xyz_files = xyz_files[:args.limit]
    log.info("Geometries to process: %d", len(xyz_files))

    results = {}; failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(featurize_one, f[:-4], os.path.join(args.xyz_dir, f),
                          xtb4stda, stda, cache_dir, args.ewin, args.omp_threads,
                          args.timeout, not args.no_cache): f[:-4] for f in xyz_files}
        done = 0
        for fut in as_completed(futs):
            name, rec, err = fut.result(); done += 1
            if rec is not None:
                results[name] = rec
            else:
                failures.append((name, err))
                log.warning("  [%d/%d] FAILED %s: %s", done, len(xyz_files), name, err)
            if done % 25 == 0:
                log.info("  progress %d/%d (ok=%d fail=%d)", done, len(xyz_files), len(results), len(failures))

    log.info("sTDA done: %d ok, %d failed", len(results), len(failures))
    if failures:
        with open(os.path.join(args.out, "stda_failures.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(f"{n}\t{e}" for n, e in failures) + "\n")
    if not results:
        log.error("No successful sTDA runs — aborting."); sys.exit(1)

    feat_df = pd.DataFrame([dict(Name=n, **rec) for n, rec in results.items()]).sort_values("Name")
    fpath = os.path.join(args.out, "stda_descriptors.csv")
    feat_df.to_csv(fpath, index=False)
    write_descriptor_csv_manifest(
        fpath,
        descriptor_kind="stda",
        producer={
            "script": os.path.abspath(__file__),
            "script_sha256": sha256_file(__file__),
            "schema": "stda_descriptors_training_v3",
        },
        settings={
            "method": "xtb4stda+stda",
            "ewin_eV": float(args.ewin),
            "xtb4stda_executable": _exe_manifest(xtb4stda),
            "stda_executable": _exe_manifest(stda),
            "xtb4stda_executable_sha256": sha256_file(xtb4stda),
            "stda_executable_sha256": sha256_file(stda),
            "timeout_s": int(args.timeout),
            "omp_threads": int(args.omp_threads),
        },
        source_files=[os.path.join(args.xyz_dir, f) for f in xyz_files],
    )
    log.info("Wrote stda_descriptors.csv (%d molecules, %d descriptors)",
             len(feat_df), feat_df.shape[1]-1)

    t = pd.read_excel(args.target); t = t.rename(columns={t.columns[0]: "Name"})
    t["Name"] = t["Name"].astype(str).str.strip()
    keep = ["Name"] + [c for c in TARGETS if c in t.columns]
    correlation_report(feat_df, t[keep], args.out)
    log.info("Done.")


if __name__ == "__main__":
    main()
