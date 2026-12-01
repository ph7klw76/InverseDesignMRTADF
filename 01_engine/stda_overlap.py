#!/usr/bin/env python3
"""
stda_overlap.py — frontier-orbital coefficient-overlap and charge-transfer
screening heuristics from a MOLDEN file written by modern `xtb --molden`.

WHY: ΔE_ST and (to a lesser extent) SOC are governed by the spatial overlap
and charge-transfer character of the frontier excitation. Rigorous Λ
(Peach/Tozer 2008) and Δr (Guido/Adamo 2013) require orbital densities or
transition densities in a basis with the AO overlap matrix. The fast v20
screening block instead uses atom-condensed MO-coefficient heuristics from
one Molden file: useful model features, not quantitative population analysis.

These are the HOMO→LUMO (frontier) Λ/Δr, NOT state-resolved S1/T1/T2 values —
computing the latter rigorously needs the sTDA transition density mapped onto
the xtb4stda basis, whose binary AO ordering is undocumented. The frontier
Λ_HL/Δr_HL are low-cost proxies for the frontier-overlap component of the
MR-TADF design principle. Their reliability should be assessed by
out-of-fold performance on the target corpus.

ROBUSTNESS: the Molden format (`[Atoms]`, `[GTO]`, `[MO]`) is documented and
text-based, so the parse is reliable. The descriptor self-checks that
coefficient-condensed vectors normalise and that the heuristic Λ lies in
[0,1]. ANY inconsistency or exception returns NaN so the pipeline
median-imputes it. Never raises.

Important limitation:
  Molden does not contain an AO overlap matrix S, and this lightweight parser
  does not compute one from the GTO primitives. Therefore these are NOT
  Mulliken, Löwdin, or rigorous orbital-overlap populations.

Atom-condensed coefficient heuristic:
  per MO p, atom score P_pA = Σ_{μ∈A} c_{μp}²  (normalised)
  Λ_HL  = Σ_A √(P_HOMO,A · P_LUMO,A)            ∈ [0,1]
  Δr_HL = | Σ_A P_LUMO,A r_A − Σ_A P_HOMO,A r_A |  (Å)
"""
from __future__ import annotations
import os, re
import numpy as np

_BOHR2ANG = 0.52917721067
# Molden's documented default, when no convention keyword is present, is
# Cartesian 6D/10F/15G. Spherical shells must be requested by a convention
# keyword such as [5D], [7F], [9G], or a combined keyword.
_NAO_DEFAULT = {"s":1,"p":3,"sp":4,"d":6,"f":10,"g":15}

def _molden_headers(lines):
    headers=set()
    for line in lines:
        m=re.match(r"\s*\[([^\]]+)\]", line)
        if m:
            headers.add(m.group(1).strip().lower())
    return headers

def _ao_count_map(lines):
    """Infer AO counts from Molden convention keywords.

    Molden convention keywords are cumulative only across D/F: [5D] means
    5D/7F, while [7F] leaves D Cartesian. G remains Cartesian unless [9G]
    is present. Explicit Cartesian tokens override only their shell.
    Contradictory declarations for one shell fail closed.
    """
    counts=dict(_NAO_DEFAULT)
    headers=_molden_headers(lines)
    convention_headers=[
        re.sub(r"\s+","",h)
        for h in headers
        if re.fullmatch(r"(?:5d|6d|7f|10f|9g|15g)+", re.sub(r"\s+","",h))
    ]
    tokens=set()
    for h in convention_headers:
        tokens.update(re.findall(r"5d|6d|7f|10f|9g|15g", h))
    for sph, cart in (("5d","6d"),("7f","10f"),("9g","15g")):
        if sph in tokens and cart in tokens:
            return None
    if "5d" in tokens: counts["d"]=5
    elif "6d" in tokens: counts["d"]=6
    if "7f" in tokens: counts["f"]=7
    elif "10f" in tokens: counts["f"]=10
    elif "5d" in tokens: counts["f"]=7
    if "9g" in tokens: counts["g"]=9
    elif "15g" in tokens: counts["g"]=15
    return counts

# v20: ζ-weighted frontier coefficient-density SOC proxy.
#   The molecular SOC between frontier states is large only when frontier-
#   orbital density sits ON a heavy atom, so a geometry-free proxy is the
#   frontier density weighted by the atomic SOC constant ζ_A:
#       soc_homo  = Σ_A ζ_A · ρ_A^HOMO
#       soc_lumo  = Σ_A ζ_A · ρ_A^LUMO
#       soc_geom  = Σ_A ζ_A · √(ρ_A^HOMO · ρ_A^LUMO)   (hole·electron co-loc.)
#   Here ρ_A is the normalised atom-condensed MO-coefficient score, not a
#   Mulliken/Löwdin population.
#
#   v20.1 (review fix): ζ_A is now the EMPIRICAL VALENCE one-electron SOC
#   constant ζ_np (the quantity that actually governs SOC between π/n frontier
#   orbitals), NOT the hydrogenic Z⁴ core-electron limit. Z⁴ over-weights heavy
#   atoms by 1–2 orders of magnitude vs the physical valence trend — e.g.
#   ζ(Te 5p)/ζ(C 2p) ≈ 121 empirically, but (52/6)⁴ ≈ 5640 — which desensitises
#   the proxy to everything but the single heaviest atom. The tabulated np
#   values (cm⁻¹) below sit ≈ Z²–Z²·⁵; unlisted elements fall back to a Z²
#   estimate (still far below Z⁴). Computed from the SAME molden the Λ/Δr
#   parser reads — no extra QC, <1 ms. Heavy atoms still raise the proxy
#   strongly (Se ~60× C, Te ~121× C), just not unphysically.
_ZETA_C = 28.0   # ζ(C 2p) ≈ 28 cm⁻¹ (normalisation reference)
_ZETA_CM = {     # empirical valence np one-electron SOC constants, cm⁻¹
    1:0.4, 5:11.0, 6:28.0, 7:76.0, 8:151.0, 9:270.0,
    14:149.0, 15:230.0, 16:382.0, 17:587.0,
    32:940.0, 34:1690.0, 35:2460.0, 52:3380.0, 53:5060.0,
}
_Z_CARBON = 6.0
def _zeta(Z):
    """Valence one-electron SOC-constant proxy ζ_A, normalised to carbon.
    Empirical atomic ζ_np where tabulated; Z² fallback for unlisted elements
    (NOT the hydrogenic Z⁴, which grossly over-weights heavy atoms)."""
    try:
        Zi=int(round(float(Z)))
    except Exception:
        return 1.0
    z=_ZETA_CM.get(Zi)
    if z is not None:
        return z/_ZETA_C
    return (float(Zi)/_Z_CARBON)**2

SOC_WEIGHTING_MODEL = (
    "zeta_A-weighted atom-condensed frontier coefficient density, normalized "
    "to carbon; empirical valence np SOC constants where tabulated, Z^2 "
    "fallback otherwise"
)
SOC_PROXY_COLS = ["soc_homo_zeta_rho", "soc_lumo_zeta_rho",
                  "soc_geom_zeta_rho", "soc_max_atom_zeta_rho",
                  "soc_heavy_frontier_frac"]
# v20 (#7): coefficient-condensed transition-dipole / NTO-style descriptors
# for fOSC.
#   fOSC = (2/3)·ΔE·|μ|²; the bottleneck for predicting OscStr is the
#   transition dipole μ and the hole–electron separation, which these
#   capture directly (vs only the sTDA fS1 scalar). Computed from atom
#   monopoles built from MO coefficient products without AO overlap; useful as
#   screening features, not absolute transition moments.
TDIP_COLS = ["mu_HL_eA", "fosc_HL_proxy", "qnorm_HL",
             "mu_HLp1_eA", "fosc_HLp1_proxy"]
OVERLAP_COLS = (["Lambda_HL", "dr_HL_ang", "Lambda_HLp1", "dr_HLp1_ang"]
                + SOC_PROXY_COLS + TDIP_COLS)
POPULATION_MODEL = "atom-condensed MO-coefficient heuristic; no AO overlap matrix"


def _f(tok):
    return float(tok.replace("D","E").replace("d","E"))


def parse_molden(path):
    """Parse a Molden file. Returns dict(coords_ang(n_atom,3),
    ao_atom(n_ao,), C(n_mo,n_ao), occ(n_mo,), ener(n_mo,)) or None.
    Returns None on shell-convention ambiguity or MO coefficient-count
    mismatch; scientific descriptors should fail closed, not pad/truncate."""
    if not os.path.isfile(path): return None
    try:
        with open(path, errors="replace") as fh:
            lines=fh.read().splitlines()
    except Exception:
        return None
    # section index
    secs={}
    for i,l in enumerate(lines):
        m=re.match(r"\s*\[([^\]]+)\]", l)
        if m: secs.setdefault(m.group(1).strip().lower(), i)
    if "atoms" not in secs or "gto" not in secs or "mo" not in secs:
        return None
    ao_counts=_ao_count_map(lines)
    if ao_counts is None:
        return None
    # ── [Atoms] : "<sym> <idx> <Z> x y z" ; AU or Angs from header ──
    ah=lines[secs["atoms"]].lower()
    to_ang = _BOHR2ANG if ("au" in ah or "a.u" in ah) else 1.0
    coords=[]; zatom=[]
    i=secs["atoms"]+1
    while i<len(lines) and not lines[i].lstrip().startswith("["):
        t=lines[i].split()
        if len(t)>=6:
            try:
                coords.append((_f(t[3])*to_ang,_f(t[4])*to_ang,_f(t[5])*to_ang))
                zatom.append(int(float(t[2])))   # atomic number (col 3)
            except Exception: pass
        i+=1
    if not coords: return None
    coords=np.array(coords,dtype=np.float64); n_atom=len(coords)
    zatom=np.array(zatom,dtype=int) if len(zatom)==n_atom else None
    # ── [GTO] : per-atom shell blocks → AO-per-atom (count shells×naos) ──
    # block: "<atom_idx> 0"  then repeated "<l> <nprim> <scale>" + nprim lines
    ao_atom=[]
    i=secs["gto"]+1
    cur_atom=-1
    while i<len(lines) and not lines[i].lstrip().startswith("["):
        s=lines[i].strip()
        if not s: i+=1; continue
        t=s.split()
        # atom header: two ints "<idx> 0"
        if len(t)==2 and t[0].lstrip("-").isdigit() and t[1].lstrip("-").isdigit():
            cur_atom=int(t[0])-1; i+=1; continue
        # shell header: "<l> <nprim> <scale>"
        if t[0].lower() in ao_counts and len(t)>=2 and t[1].isdigit():
            l=t[0].lower(); nprim=int(t[1])
            if 0<=cur_atom<n_atom:
                ao_atom.extend([cur_atom]*ao_counts[l])
            i+=1+nprim; continue
        i+=1
    if not ao_atom: return None
    ao_atom=np.array(ao_atom,dtype=int); n_ao=len(ao_atom)
    # ── [MO] : repeated  Sym=/Ene=/Spin=/Occup= header then n_ao coeffs ──
    C=[]; occ=[]; ener=[]
    i=secs["mo"]+1
    while i<len(lines):
        s=lines[i].strip()
        if s.startswith("["): break
        low=s.lower()
        if low.startswith("ene="):
            ener.append(_f(s.split("=",1)[1])); i+=1; continue
        if low.startswith("occup="):
            occ.append(_f(s.split("=",1)[1])); i+=1; continue
        if low.startswith("sym=") or low.startswith("spin="):
            i+=1; continue
        # coefficient lines: "<ao_idx> <coeff>"
        t=s.split()
        if len(t)==2 and t[0].isdigit():
            coeffs=[]; indices=[]
            while i<len(lines):
                ts=lines[i].split()
                if len(ts)==2 and ts[0].isdigit():
                    try:
                        idx=int(ts[0]); coeff=_f(ts[1])
                    except Exception:
                        return None
                    if not np.isfinite(coeff):
                        return None
                    indices.append(idx); coeffs.append(coeff)
                    i+=1
                else:
                    break
            if len(coeffs)!=n_ao or indices!=list(range(1,n_ao+1)):
                return None
            C.append(coeffs); continue
        i+=1
    if not C: return None
    C=np.array(C,dtype=np.float64)                 # (n_mo, n_ao)
    occ=np.array(occ) if len(occ)==C.shape[0] else None
    ener=np.array(ener) if len(ener)==C.shape[0] else None
    return {"coords_ang":coords,"ao_atom":ao_atom,"C":C,"occ":occ,"ener":ener,
            "n_atom":n_atom,"n_ao":n_ao,"zatom":zatom}


def _homo_lumo_idx(wfn):
    occ=wfn.get("occ"); ener=wfn.get("ener"); C=wfn["C"]
    n=C.shape[0]
    if occ is not None and np.any(occ>0) and np.any(occ<=0):
        occ_idx=np.where(occ>0.5)[0]
        homo=int(occ_idx.max())
        vir=np.where(occ<=0.5)[0]
        lumo=int(vir.min()) if len(vir) else min(homo+1,n-1)
    elif ener is not None:
        # fallback: assume aufbau, n_elec unknown → use sign change heuristic
        homo=n//2-1; lumo=homo+1
    else:
        homo=n//2-1; lumo=homo+1
    homo=max(0,min(homo,n-1)); lumo=max(0,min(lumo,n-1))
    return homo,lumo


def _atom_pop(C_row, ao_atom, n_atom):
    """Normalised atom-condensed MO-coefficient score Σ c_mu^2.

    This deliberately does not claim to be Mulliken/Löwdin: no AO overlap
    matrix is available in the lightweight Molden parse.
    """
    p=np.zeros(n_atom)
    c2=C_row**2
    for a in range(n_atom):
        cols=np.where(ao_atom==a)[0]
        if cols.size: p[a]=c2[cols].sum()
    s=p.sum()
    return p/s if s>0 else None


def _lambda_dr(p_h, p_e, coords):
    if p_h is None or p_e is None: return (float("nan"),float("nan"))
    Lam=float(np.sum(np.sqrt(np.clip(p_h*p_e,0,None))))
    if not (0.0<=Lam<=1.05): return (float("nan"),float("nan"))
    rc_h=(p_h[:,None]*coords).sum(axis=0)
    rc_e=(p_e[:,None]*coords).sum(axis=0)
    return (min(Lam,1.0), float(np.linalg.norm(rc_e-rc_h)))


def _atom_trans_charge(C_i, C_a, ao_atom, n_atom):
    """Atom-condensed transition-charge heuristic for an i→a excitation:
    q_A = Σ_{μ∈A} c_{μi}·c_{μa}. No AO-overlap terms are included."""
    prod=C_i*C_a                               # (n_ao,)
    q=np.zeros(n_atom)
    for A in range(n_atom):
        cols=np.where(ao_atom==A)[0]
        if cols.size: q[A]=prod[cols].sum()
    return q


def _trans_dipole(C_i, C_a, ao_atom, coords, n_atom, dE_eV):
    """Monopole transition dipole for i→a: μ = Σ_A q_A·r_A (coords in Å →
    e·Å), its magnitude, the oscillator-strength proxy f = (2/3)·ΔE·|μ|²
    (atomic-unit-consistent up to a constant — used as a feature, not an
    absolute fOSC), and the total transition-charge norm Σ_A|q_A| (a heuristic
    measure of how 'allowed'/delocalised the transition is).
    Returns (|mu|_eA, fosc_proxy, qnorm)."""
    nan=float("nan")
    if C_i is None or C_a is None: return (nan,nan,nan)
    q=_atom_trans_charge(C_i, C_a, ao_atom, n_atom)
    # v20.1 (review fix): the monopole transition density should integrate to
    # zero (Σ_A q_A = 0) by MO orthogonality, but xtb's AOs are NON-orthonormal
    # so the raw atom monopoles carry a small residual net charge → an
    # origin-DEPENDENT dipole. Enforce neutrality (q → q − mean q); this removes
    # exactly the (Σ_A q_A)·r_origin term, making μ strictly origin-independent.
    q=q-q.mean()
    # μ in e·Å (coords already Å).
    mu_vec=(q[:,None]*coords).sum(axis=0)
    mu=float(np.linalg.norm(mu_vec))
    qnorm=float(np.sum(np.abs(q)))
    # f ∝ ΔE·|μ|² ; ΔE in eV, |μ|² in (e·Å)². Constant prefactor dropped —
    # this is a monotonic proxy feature, not a calibrated fOSC.
    fosc=float(max(dE_eV,0.0)*mu*mu) if dE_eV==dE_eV else nan
    return (mu, fosc, qnorm)


def _soc_proxy(p_h, p_l, zatom):
    """ζ-weighted frontier-density SOC proxy from HOMO/LUMO atom-condensed
    coefficient scores and atomic numbers. Returns dict over SOC_PROXY_COLS;
    NaN if scores or Z are unavailable."""
    nan=float("nan"); out={c:nan for c in SOC_PROXY_COLS}
    if p_h is None or p_l is None or zatom is None: return out
    if len(zatom)!=len(p_h): return out
    zeta=np.array([_zeta(z) for z in zatom], dtype=np.float64)
    soc_h=float(np.sum(zeta*p_h))
    soc_l=float(np.sum(zeta*p_l))
    geom=zeta*np.sqrt(np.clip(p_h*p_l,0,None))
    soc_g=float(np.sum(geom))
    out["soc_homo_zeta_rho"]=soc_h
    out["soc_lumo_zeta_rho"]=soc_l
    out["soc_geom_zeta_rho"]=soc_g
    out["soc_max_atom_zeta_rho"]=float(np.max(geom)) if geom.size else nan
    # fraction of frontier (hole+electron) density carried by heavy (Z>14) atoms
    heavy=np.array([1.0 if z>14 else 0.0 for z in zatom])
    fdens=0.5*(p_h+p_l)
    tot=float(fdens.sum())
    out["soc_heavy_frontier_frac"]=float(np.sum(heavy*fdens)/tot) if tot>0 else 0.0
    return out

def overlap_from_molden(molden_path):
    """Frontier coefficient-overlap/Δr heuristics (HOMO→LUMO,
    HOMO→LUMO+1) and ζ-weighted SOC-proxy descriptors. dict keyed by
    OVERLAP_COLS; NaN on any failure."""
    nan=float("nan"); res={c:nan for c in OVERLAP_COLS}
    try:
        wfn=parse_molden(molden_path)
        if wfn is None: return res
        C=wfn["C"]; aoa=wfn["ao_atom"]; na=wfn["n_atom"]; coords=wfn["coords_ang"]
        zatom=wfn.get("zatom")
        if C.shape[1]!=len(aoa): return res
        homo,lumo=_homo_lumo_idx(wfn)
        p_h=_atom_pop(C[homo],aoa,na); p_l=_atom_pop(C[lumo],aoa,na)
        L,dr=_lambda_dr(p_h,p_l,coords); res["Lambda_HL"]=L; res["dr_HL_ang"]=dr
        ener=wfn.get("ener")
        dE_HL = (float(ener[lumo]-ener[homo])*27.211386
                 if ener is not None and len(ener)>max(homo,lumo) else nan)
        # v20 (#7): monopole transition dipole / fOSC proxy for HOMO→LUMO
        mu,fo,qn=_trans_dipole(C[homo],C[lumo],aoa,coords,na,dE_HL)
        res["mu_HL_eA"]=mu; res["fosc_HL_proxy"]=fo; res["qnorm_HL"]=qn
        if lumo+1<C.shape[0]:
            p_l1=_atom_pop(C[lumo+1],aoa,na)
            L1,dr1=_lambda_dr(p_h,p_l1,coords)
            res["Lambda_HLp1"]=L1; res["dr_HLp1_ang"]=dr1
            dE_HL1 = (float(ener[lumo+1]-ener[homo])*27.211386
                      if ener is not None and len(ener)>lumo+1 else nan)
            mu1,fo1,_=_trans_dipole(C[homo],C[lumo+1],aoa,coords,na,dE_HL1)
            res["mu_HLp1_eA"]=mu1; res["fosc_HLp1_proxy"]=fo1
        # v20: ζ-weighted SOC proxy (heavy-atom-effect on frontier density)
        res.update(_soc_proxy(p_h, p_l, zatom))
    except Exception:
        return {c:nan for c in OVERLAP_COLS}
    return res


if __name__=="__main__":
    import sys, json
    print(json.dumps(overlap_from_molden(sys.argv[1] if len(sys.argv)>1
                                          else "molden.input"), indent=2))
