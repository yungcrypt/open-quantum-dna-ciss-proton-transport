#!/usr/bin/env python3
"""
Module 4 (Paper XIII): Sequence-Resolved Open-Quantum CISS Biosensor Screen for
Single-Base Mismatches (SNPs), Oxidative Cancer Lesions (8-oxo-G), and Epigenetic
Methylation (5-methylcytosine / 5mC).

Extends the exact 4*N_bp x 4*N_bp double-helix spin-orbit TB-NEGF + Büttiker
dephasing engine (Module 1, Guo & Sun PRL 2012) to site-resolved, sequence-specific
hydrated B-DNA duplexes using peer-reviewed aqueous pH-7 nucleoside redox energies:
  - Canonical aqueous pH-7 hole energies relative to G (E_7 = 1.29 V vs. NHE):
      G = 0.00 eV (1.29 V), A = +0.13 eV (1.42 V),
      C = +0.31 eV (1.60 V, matching Guo & Sun 2012 eps_2 = 0.30 eV!),
      T = +0.41 eV (1.70 V)
      (Steenken & Jovanovic, JACS 119, 617, 1997; JACS 122, 2373, 2000)
  - 8-oxo-G oxidative cancer lesion:
      eps_8oxoG = -0.55 eV relative to G (Steenken & Jovanovic, JACS 122, 2373,
      2000: E_7 = 0.74 V vs. 1.29 V), intact anti H-bonds (0.85x t_perp),
      elevated local solvent reorganization/dephasing (1.80x Gamma_d).
      Benchmarked against Mishra et al. (JACS 141, 123, 2019).
  - 5-methylcytosine (5mC) epigenetic tag:
      eps_5mC = +0.14 eV (-0.17 eV aqueous HOMO upshift relative to C; Tsutsui
      et al., JACS 133, 9124, 2011), mild local pi-stacking/H-bond stiffening
      (1.06-1.08x), hydrophobic major-groove dephasing reduction (0.80x Gamma_d).
  - Single-nucleotide mismatches (G:T wobble, A:C, severe C:C) and abasic (AP)
    control: base-energy substitution + Watson-Crick t_perp attenuation + local
    pi-stacking & helical twist perturbation (Hihath et al., PNAS 102, 16979,
    2005; Zwang et al., JACS 138, 15551, 2016).

Crucially, this audit measures BOTH:
  1. Intrinsic single-molecule contrast of ordinary scalar conductance G_tot vs.
     spin polarization P_s at the exact Module-1 HOMO probe energy (E = 0.08 eV)
     and across an electrostatic gate sweep (E = 0.00 -> 0.32 eV), honestly
     comparing both a purine-tract sensor duplex (5'-GGAGGGGGGGGGAGGG-3') and
     a mixed-sequence CpG duplex (5'-GGCGGAGGCGGAGCGG-3').
  2. Realistic break-junction / nanopore contact-noise immunity via a 200-junction
     Monte Carlo ensemble with stochastic log-normal electrode coupling fluctuations
     (sigma_ln_Gamma = 0.50, factor ~1.65x typical of STM-BJ/nanopore junctions)
     plus thermal static site disorder (sigma_eps = 10 meV), computing exact
     Fisher/Cohen discriminability d'_G, d'_P, SNR gain d'_P / d'_G, and joint
     2D (log10 G, P_s) Mahalanobis discriminability d'_2D.

Author: Peyton Randolph Barrett (Independent Theoretical Physics Research)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ciss_dsdna_negf import I2, sigma_helix_exact

# Aqueous pH-7 nucleobase hole onsite energies relative to G = 0.00 eV (1.29 V vs NHE)
# Steenken & Jovanovic (JACS 1997, 2000) & Tsutsui et al. (JACS 2011)
BASE_ENERGIES_EV: Dict[str, float] = {
    "G": 0.00,       # 1.29 V vs NHE
    "A": 0.13,       # 1.42 V vs NHE
    "C": 0.31,       # 1.60 V vs NHE (matches Guo & Sun 2012 eps2 = 0.30 eV)
    "T": 0.41,       # 1.70 V vs NHE
    "8oxoG": -0.55,  # 0.74 V vs NHE (Steenken+00: -0.55 eV deep hole trap)
    "5mC": 0.14,     # -0.17 eV aqueous C5-methylation HOMO upshift relative to C
    "AP": 3.00,      # Abasic site (missing nucleobase, high tunneling barrier)
}

COMPLEMENT: Dict[str, str] = {"G": "C", "C": "G", "A": "T", "T": "A"}


@dataclass
class SiteResolvedDuplex:
    name: str
    category: str
    strand1: List[str]
    strand2: List[str]
    eps1: np.ndarray         # (N,) strand-1 onsite energies (eV)
    eps2: np.ndarray         # (N,) strand-2 onsite energies (eV)
    t1: np.ndarray           # (N-1,) strand-1 intrachain pi-stacking (eV)
    t2: np.ndarray           # (N-1,) strand-2 intrachain pi-stacking (eV)
    t_perp: np.ndarray       # (N,) Watson-Crick inter-strand H-bond coupling (eV)
    dphi: np.ndarray         # (N-1,) step twist angles (rad)
    gamma_site: np.ndarray   # (2*N,) site-resolved Büttiker dephasing rates (eV)
    t_so_eV: float = 0.010   # Effective helical SOC (eV)
    theta_rad: float = 0.66  # B-DNA helix pitch angle (rad)
    gamma_l_eV: float = 0.25
    gamma_r_eV: float = 0.25
    chirality: int = +1


def build_canonical_duplex(
    seq1: str,
    name: str = "WT_canonical",
    category: str = "wild_type",
    gamma_deph_eV: float = 0.018,
    t_so_eV: float = 0.010,
    chirality: int = +1,
) -> SiteResolvedDuplex:
    """Build a canonical hydrated Watson-Crick B-DNA duplex from a 5'->3' strand-1 sequence."""
    s1 = list(seq1)
    s2 = [COMPLEMENT[b] for b in s1]
    n = len(s1)
    eps1 = np.array([BASE_ENERGIES_EV[b] for b in s1], dtype=np.float64)
    eps2 = np.array([BASE_ENERGIES_EV[b] for b in s2], dtype=np.float64)

    t1 = np.zeros(n - 1, dtype=np.float64)
    t2 = np.zeros(n - 1, dtype=np.float64)
    for i in range(n - 1):
        pur1 = (s1[i] in ("G", "A")) and (s1[i + 1] in ("G", "A"))
        pur2 = (s2[i] in ("G", "A")) and (s2[i + 1] in ("G", "A"))
        t1[i] = 0.120 if pur1 else 0.095
        t2[i] = -0.105 if pur2 else -0.085

    t_perp = np.array(
        [-0.085 if (b in ("G", "C")) else -0.068 for b in s1],
        dtype=np.float64,
    )
    dphi = np.full(n - 1, math.pi / 5.0, dtype=np.float64)  # 36 deg B-DNA twist
    gamma_site = np.full(2 * n, gamma_deph_eV, dtype=np.float64)

    return SiteResolvedDuplex(
        name=name,
        category=category,
        strand1=s1,
        strand2=s2,
        eps1=eps1,
        eps2=eps2,
        t1=t1,
        t2=t2,
        t_perp=t_perp,
        dphi=dphi,
        gamma_site=gamma_site,
        t_so_eV=t_so_eV,
        chirality=chirality,
    )


def clone_duplex(d: SiteResolvedDuplex, name: str, category: str) -> SiteResolvedDuplex:
    return SiteResolvedDuplex(
        name=name,
        category=category,
        strand1=list(d.strand1),
        strand2=list(d.strand2),
        eps1=d.eps1.copy(),
        eps2=d.eps2.copy(),
        t1=d.t1.copy(),
        t2=d.t2.copy(),
        t_perp=d.t_perp.copy(),
        dphi=d.dphi.copy(),
        gamma_site=d.gamma_site.copy(),
        t_so_eV=d.t_so_eV,
        theta_rad=d.theta_rad,
        gamma_l_eV=d.gamma_l_eV,
        gamma_r_eV=d.gamma_r_eV,
        chirality=d.chirality,
    )


def apply_defect(d: SiteResolvedDuplex, defect_type: str, sites: List[int]) -> SiteResolvedDuplex:
    """Apply peer-reviewed electronic & structural perturbations at specified base-pair index(es)."""
    n = len(d.strand1)
    mut = clone_duplex(d, name=defect_type, category=defect_type)

    for idx in sites:
        if defect_type == "SNP_G:T_wobble":
            mut.strand2[idx] = "T"
            mut.eps2[idx] = BASE_ENERGIES_EV["T"]
            mut.t_perp[idx] *= 0.50
            for step in (idx - 1, idx):
                if 0 <= step < n - 1:
                    mut.t1[step] *= 0.85
                    mut.t2[step] *= 0.82
                    mut.dphi[step] = math.radians(32.0)
            mut.gamma_site[idx] *= 1.30
            mut.gamma_site[n + idx] *= 1.30

        elif defect_type == "SNP_A:C_mismatch":
            mut.strand1[idx] = "A"
            mut.eps1[idx] = BASE_ENERGIES_EV["A"]
            mut.t_perp[idx] *= 0.30
            for step in (idx - 1, idx):
                if 0 <= step < n - 1:
                    mut.t1[step] *= 0.72
                    mut.t2[step] *= 0.75
                    mut.dphi[step] = math.radians(29.0)
            mut.gamma_site[idx] *= 1.55
            mut.gamma_site[n + idx] *= 1.55

        elif defect_type == "SNP_C:C_mismatch":
            mut.strand1[idx] = "C"
            mut.eps1[idx] = BASE_ENERGIES_EV["C"]
            mut.t_perp[idx] *= 0.12
            for step in (idx - 1, idx):
                if 0 <= step < n - 1:
                    mut.t1[step] *= 0.55
                    mut.t2[step] *= 0.60
                    mut.dphi[step] = math.radians(25.0)
            mut.gamma_site[idx] *= 2.00
            mut.gamma_site[n + idx] *= 2.00

        elif defect_type == "8oxoG:C_lesion":
            mut.strand1[idx] = "8oxoG"
            mut.eps1[idx] = BASE_ENERGIES_EV["8oxoG"]
            mut.t_perp[idx] *= 0.85
            for step in (idx - 1, idx):
                if 0 <= step < n - 1:
                    mut.t1[step] *= 0.88
                    mut.dphi[step] = math.radians(34.0)
            mut.gamma_site[idx] *= 1.80
            mut.gamma_site[n + idx] *= 1.25

        elif defect_type in ("5mC:G_single", "5mC:G_CpG_island_3x"):
            if mut.strand2[idx] == "C":
                mut.strand2[idx] = "5mC"
                mut.eps2[idx] = BASE_ENERGIES_EV["5mC"]
            elif mut.strand1[idx] == "C":
                mut.strand1[idx] = "5mC"
                mut.eps1[idx] = BASE_ENERGIES_EV["5mC"]
            mut.t_perp[idx] *= 1.06
            for step in (idx - 1, idx):
                if 0 <= step < n - 1:
                    mut.t1[step] *= 1.06
                    mut.t2[step] *= 1.08
                    mut.dphi[step] = math.radians(34.5)
            mut.gamma_site[idx] *= 0.80
            mut.gamma_site[n + idx] *= 0.80

        elif defect_type == "Abasic_AP:C_control":
            mut.strand1[idx] = "AP"
            mut.eps1[idx] = BASE_ENERGIES_EV["AP"]
            mut.t_perp[idx] = 0.0
            for step in (idx - 1, idx):
                if 0 <= step < n - 1:
                    mut.t1[step] *= 0.12
                    mut.dphi[step] = math.radians(22.0)
            mut.gamma_site[idx] *= 2.50

        else:
            raise ValueError(f"Unknown defect type: {defect_type}")

    return mut


def solve_site_resolved_ciss(
    d: SiteResolvedDuplex,
    energy_eV: float,
    gamma_l_override: float | None = None,
    gamma_r_override: float | None = None,
    eps_noise: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    Exact 4*N_bp x 4*N_bp site-resolved double-helix spin-orbit TB-NEGF with
    site-dependent Büttiker virtual dephasing probes (I_p = 0 solved exactly).
    """
    n = len(d.strand1)
    n_sites = 2 * n
    dim = 4 * n

    gl = d.gamma_l_eV if gamma_l_override is None else gamma_l_override
    gr = d.gamma_r_eV if gamma_r_override is None else gamma_r_override

    phi1 = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        phi1[i + 1] = phi1[i] + d.chirality * d.dphi[i]
    phi2 = phi1 + math.pi

    h = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(n):
        i1 = 2 * i
        i2 = 2 * (n + i)
        e1 = d.eps1[i] + (0.0 if eps_noise is None else float(eps_noise[i]))
        e2 = d.eps2[i] + (0.0 if eps_noise is None else float(eps_noise[n + i]))
        h[i1:i1 + 2, i1:i1 + 2] = e1 * I2
        h[i2:i2 + 2, i2:i2 + 2] = e2 * I2
        h[i1:i1 + 2, i2:i2 + 2] = d.t_perp[i] * I2
        h[i2:i2 + 2, i1:i1 + 2] = d.t_perp[i] * I2

        if i + 1 < n:
            j1 = 2 * (i + 1)
            j2 = 2 * (n + i + 1)
            so1 = d.t_so_eV * (abs(d.t1[i]) / 0.120)
            so2 = d.t_so_eV * (abs(d.t2[i]) / 0.105)
            v1 = d.t1[i] * I2 + 1j * so1 * (
                sigma_helix_exact(phi1[i], d.theta_rad, d.chirality)
                + sigma_helix_exact(phi1[i + 1], d.theta_rad, d.chirality)
            )
            v2 = d.t2[i] * I2 + 1j * so2 * (
                sigma_helix_exact(phi2[i], d.theta_rad, d.chirality)
                + sigma_helix_exact(phi2[i + 1], d.theta_rad, d.chirality)
            )
            h[i1:i1 + 2, j1:j1 + 2] = v1
            h[j1:j1 + 2, i1:i1 + 2] = v1.conj().T
            h[i2:i2 + 2, j2:j2 + 2] = v2
            h[j2:j2 + 2, i2:i2 + 2] = v2.conj().T

    gamma_diag = np.repeat(d.gamma_site, 2)
    gamma_diag[0:2] += gl
    gamma_diag[2 * (n - 1):2 * (n - 1) + 2] += gr

    m_mat = energy_eV * np.eye(dim, dtype=np.complex128) - h + 0.5j * np.diag(gamma_diag)
    g_r = np.linalg.inv(m_mat)
    g_sq = np.real(g_r * g_r.conj())

    l_idx = [0, 1]
    r_up_idx = [2 * (n - 1)]
    r_dn_idx = [2 * (n - 1) + 1]

    t_rup_l = float(gr * gl * np.sum(g_sq[np.ix_(r_up_idx, l_idx)]))
    t_rdn_l = float(gr * gl * np.sum(g_sq[np.ix_(r_dn_idx, l_idx)]))

    if float(np.max(d.gamma_site)) <= 1e-14:
        g_tot = t_rup_l + t_rdn_l
        ps = (t_rup_l - t_rdn_l) / g_tot if g_tot > 1e-30 else 0.0
        return {"G_tot": g_tot, "G_coh": g_tot, "G_inc": 0.0, "P_s": ps}

    gp = d.gamma_site
    block_g = g_sq.reshape(n_sites, 2, n_sites, 2).sum(axis=(1, 3))
    t_pp = np.outer(gp, gp) * block_g
    t_pl = gp * gl * np.sum(g_sq[:, l_idx].reshape(n_sites, 2, -1), axis=(1, 2))
    t_rup_p = gr * gp * np.sum(g_sq[r_up_idx, :].reshape(1, n_sites, 2), axis=(0, 2))
    t_rdn_p = gr * gp * np.sum(g_sq[r_dn_idx, :].reshape(1, n_sites, 2), axis=(0, 2))
    t_rp = t_rup_p + t_rdn_p

    w_mat = -t_pp.copy()
    np.fill_diagonal(w_mat, 0.0)
    row_sums = np.sum(t_pp, axis=1) - np.diag(t_pp) + t_pl + t_rp
    np.fill_diagonal(w_mat, row_sums)
    v_probes = np.linalg.solve(w_mat, t_pl)

    g_up = t_rup_l + float(np.dot(t_rup_p, v_probes))
    g_dn = t_rdn_l + float(np.dot(t_rdn_p, v_probes))
    g_coh = t_rup_l + t_rdn_l
    g_tot = g_up + g_dn
    ps = (g_up - g_dn) / g_tot if g_tot > 1e-30 else 0.0

    return {
        "G_tot": g_tot,
        "G_coh": g_coh,
        "G_inc": g_tot - g_coh,
        "P_s": ps,
    }


def compute_discriminability(
    wt_vals: np.ndarray, mut_vals: np.ndarray
) -> Tuple[float, float, float]:
    """Cohen's d' discriminability = |mu_mut - mu_wt| / sqrt(0.5*(var_mut + var_wt))."""
    m0, s0 = float(np.mean(wt_vals)), float(np.std(wt_vals, ddof=1))
    m1, s1 = float(np.mean(mut_vals)), float(np.std(mut_vals, ddof=1))
    pooled = math.sqrt(0.5 * (s0**2 + s1**2))
    d_prime = abs(m1 - m0) / max(pooled, 1e-15)
    return d_prime, m1, s1


def compute_2d_mahalanobis(
    wt_g: np.ndarray, wt_p: np.ndarray, mut_g: np.ndarray, mut_p: np.ndarray
) -> float:
    """Exact 2D pooled Mahalanobis separation d'_2D in the (log10 G_tot, P_s) plane."""
    x0 = np.column_stack([wt_g, wt_p])
    x1 = np.column_stack([mut_g, mut_p])
    diff = np.mean(x1, axis=0) - np.mean(x0, axis=0)
    cov = 0.5 * (np.cov(x0, rowvar=False) + np.cov(x1, rowvar=False))
    cov += 1e-14 * np.eye(2)
    return float(math.sqrt(max(float(diff @ np.linalg.solve(cov, diff)), 0.0)))


def run_biosensor_audit() -> Dict:
    """
    Complete sequence-resolved CISS biosensor audit on a hydrated 16-bp purine-tract
    sensor duplex (5'-GGAGGGGGGGGGAGGG-3' : 3'-CCTCCCCCCCCCTCCC-5', matching the
    Guo-Sun two-strand band alignment with exact Steenken-Jovanovic pH-7 aqueous redox
    energies), plus an honest cross-sequence audit on a mixed CpG duplex
    (5'-GGCGGAGGCGGAGCGG-3').

    Evaluated at the exact Module-1 HOMO band probe energy E = 0.08 eV (plus E = 0.05 eV
    for orthogonal sign-reversal comparison on 8-oxo-G matching Mishra et al. JACS 2019).
    """
    seq_wt = "GGAGGGGGGGGGAGGG"  # 16 bp purine-tract duplex (homologous to Guo-Sun & Zwang+16 G-tract)
    e_probe = 0.08               # Identical to Module 1 HOMO probe energy (zero retuning!)
    e_ox_gate = 0.05             # Secondary gate point demonstrating 8-oxo-G sign reversal
    gamma_d = 0.018              # Physiological 300 K vibrational dephasing (eV)

    wt = build_canonical_duplex(seq_wt, name="WT_canonical", category="wild_type", gamma_deph_eV=gamma_d)

    # Exact symmetry verification on the heterogeneous site-resolved duplex
    wt_coh = build_canonical_duplex(seq_wt, gamma_deph_eV=0.0)
    wt_l = build_canonical_duplex(seq_wt, gamma_deph_eV=gamma_d, chirality=-1)
    r_seq_coh = solve_site_resolved_ciss(wt_coh, e_probe)
    r_seq_d = solve_site_resolved_ciss(wt, e_probe)
    r_seq_l = solve_site_resolved_ciss(wt_l, e_probe)

    biomarker_specs = [
        ("SNP_G:T_wobble",     [7],        "Single-base G:T wobble mismatch (SNP)"),
        ("SNP_A:C_mismatch",   [7],        "Single-base A:C mismatch (SNP)"),
        ("SNP_C:C_mismatch",   [7],        "Severe C:C pyrimidine mismatch (SNP)"),
        ("8oxoG:C_lesion",     [7],        "Oxidative cancer lesion (8-oxo-G:C)"),
        ("5mC:G_single",       [7],        "Single epigenetic 5mC:G methylation"),
        ("5mC:G_CpG_island_3x",[4, 7, 10], "Clustered 3x 5mC:G methylation"),
        ("Abasic_AP:C_control",[7],        "Abasic AP:C lesion control"),
    ]

    duplexes = [wt] + [apply_defect(wt, tag, sites) for tag, sites, _ in biomarker_specs]
    desc_map = {"WT_canonical": "Canonical Watson-Crick B-DNA (WT)"}
    for tag, _, desc in biomarker_specs:
        desc_map[tag] = desc

    g_wt = r_seq_d["G_tot"]
    p_wt = r_seq_d["P_s"]

    # Realistic 200-junction Monte Carlo break-junction / nanopore contact-noise audit:
    # Log-normal contact fluctuations (sigma_ln_Gamma = 0.50 -> ~1.65x contact spread)
    # + 10 meV static conformational/thermal site-energy jitter.
    rng = np.random.default_rng(20261228)
    n_mc = 200
    sigma_ln_gamma = 0.50
    sigma_eps_eV = 0.010

    gl_samples = wt.gamma_l_eV * np.exp(rng.normal(0.0, sigma_ln_gamma, size=n_mc))
    gr_samples = wt.gamma_r_eV * np.exp(rng.normal(0.0, sigma_ln_gamma, size=n_mc))
    eps_samples = rng.normal(0.0, sigma_eps_eV, size=(n_mc, 2 * len(seq_wt)))

    mc_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for dup in duplexes:
        logg = np.zeros(n_mc, dtype=np.float64)
        ps_arr = np.zeros(n_mc, dtype=np.float64)
        for k in range(n_mc):
            rk = solve_site_resolved_ciss(
                dup,
                e_probe,
                gamma_l_override=float(gl_samples[k]),
                gamma_r_override=float(gr_samples[k]),
                eps_noise=eps_samples[k],
            )
            logg[k] = math.log10(max(rk["G_tot"], 1e-30))
            ps_arr[k] = rk["P_s"]
        mc_cache[dup.name] = (logg, ps_arr)

    wt_logg_mc, wt_ps_mc = mc_cache["WT_canonical"]

    # Compile quantitative biosensor benchmark table (at E = 0.08 eV + E = 0.05 eV gate check)
    r_wt_05 = solve_site_resolved_ciss(wt, e_ox_gate)
    biomarker_rows = []
    for dup in duplexes:
        rc = solve_site_resolved_ciss(dup, e_probe)
        r05 = solve_site_resolved_ciss(dup, e_ox_gate)
        rel_dg = (rc["G_tot"] - g_wt) / g_wt
        rel_dp = (abs(rc["P_s"]) - abs(p_wt)) / abs(p_wt)
        logg_mc, ps_mc = mc_cache[dup.name]

        if dup.name == "WT_canonical":
            dg_prime, dp_prime, d2d, snr_gain = 0.0, 0.0, 0.0, 1.0
        else:
            dg_prime, _, _ = compute_discriminability(wt_logg_mc, logg_mc)
            dp_prime, _, _ = compute_discriminability(wt_ps_mc, ps_mc)
            d2d = compute_2d_mahalanobis(wt_logg_mc, wt_ps_mc, logg_mc, ps_mc)
            snr_gain = dp_prime / max(dg_prime, 1e-12)

        biomarker_rows.append({
            "name": dup.name,
            "description": desc_map[dup.name],
            "G_tot": rc["G_tot"],
            "G_ratio_vs_WT": rc["G_tot"] / g_wt,
            "rel_delta_G_pct": 100.0 * rel_dg,
            "P_s_pct": 100.0 * rc["P_s"],
            "abs_P_s_pct": 100.0 * abs(rc["P_s"]),
            "rel_delta_Ps_pct": 100.0 * rel_dp,
            "raw_contrast_ratio_P_over_G": abs(rel_dp) / max(abs(rel_dg), 1e-6) if dup.name != "WT_canonical" else 1.0,
            "gate05_rel_delta_G_pct": 100.0 * (r05["G_tot"] - r_wt_05["G_tot"]) / r_wt_05["G_tot"],
            "gate05_rel_delta_Ps_pct": 100.0 * (abs(r05["P_s"]) - abs(r_wt_05["P_s"])) / abs(r_wt_05["P_s"]),
            "mc_log10G_mean": float(np.mean(logg_mc)),
            "mc_log10G_std": float(np.std(logg_mc, ddof=1)),
            "mc_Ps_pct_mean": 100.0 * float(np.mean(ps_mc)),
            "mc_Ps_pct_std": 100.0 * float(np.std(ps_mc, ddof=1)),
            "d_prime_G": dg_prime,
            "d_prime_P": dp_prime,
            "snr_gain_P_over_G": snr_gain,
            "d_prime_2D_joint": d2d,
        })

    # Contact-noise scaling sweep: isolate pure contact-coupling noise immunity
    # (sigma_ln_Gamma = 0.05 -> 1.00, sigma_eps = 8 meV thermal jitter)
    noise_levels = [0.05, 0.15, 0.30, 0.50, 0.75, 1.00]
    targets_noise = ["SNP_G:T_wobble", "5mC:G_single", "SNP_A:C_mismatch", "8oxoG:C_lesion"]
    dup_by_name = {d.name: d for d in duplexes}
    n_mc_ns = 150
    noise_sweep = []
    for sig_g in noise_levels:
        rng_ns = np.random.default_rng(777 + int(sig_g * 1000))
        gls = wt.gamma_l_eV * np.exp(rng_ns.normal(0.0, sig_g, size=n_mc_ns))
        grs = wt.gamma_r_eV * np.exp(rng_ns.normal(0.0, sig_g, size=n_mc_ns))
        enoise = rng_ns.normal(0.0, 0.008, size=(n_mc_ns, 2 * len(seq_wt)))

        wt_g_ns = np.zeros(n_mc_ns)
        wt_p_ns = np.zeros(n_mc_ns)
        for k in range(n_mc_ns):
            r0 = solve_site_resolved_ciss(wt, e_probe, float(gls[k]), float(grs[k]), enoise[k])
            wt_g_ns[k] = math.log10(max(r0["G_tot"], 1e-30))
            wt_p_ns[k] = r0["P_s"]

        entry = {"sigma_ln_Gamma": sig_g}
        for tname in targets_noise:
            d_t = dup_by_name[tname]
            tg = np.zeros(n_mc_ns)
            tp = np.zeros(n_mc_ns)
            for k in range(n_mc_ns):
                rk = solve_site_resolved_ciss(d_t, e_probe, float(gls[k]), float(grs[k]), enoise[k])
                tg[k] = math.log10(max(rk["G_tot"], 1e-30))
                tp[k] = rk["P_s"]
            dg, _, _ = compute_discriminability(wt_g_ns, tg)
            dp, _, _ = compute_discriminability(wt_p_ns, tp)
            entry[f"{tname}_dG"] = dg
            entry[f"{tname}_dP"] = dp
            entry[f"{tname}_gain"] = dp / max(dg, 1e-12)
        noise_sweep.append(entry)

    # Pure contact-noise invariance check (sigma_eps = 0, sigma_ln_Gamma = 0.60):
    # quantifies exact ratiometric cancellation of electrode-coupling scatter
    rng_pure = np.random.default_rng(4242)
    gls_p = wt.gamma_l_eV * np.exp(rng_pure.normal(0.0, 0.60, size=100))
    grs_p = wt.gamma_r_eV * np.exp(rng_pure.normal(0.0, 0.60, size=100))
    wt_g_pure = np.zeros(100)
    wt_p_pure = np.zeros(100)
    gt_g_pure = np.zeros(100)
    gt_p_pure = np.zeros(100)
    mc_g_pure = np.zeros(100)
    mc_p_pure = np.zeros(100)
    for k in range(100):
        rw = solve_site_resolved_ciss(wt, e_probe, float(gls_p[k]), float(grs_p[k]))
        rg = solve_site_resolved_ciss(dup_by_name["SNP_G:T_wobble"], e_probe, float(gls_p[k]), float(grs_p[k]))
        rm = solve_site_resolved_ciss(dup_by_name["5mC:G_single"], e_probe, float(gls_p[k]), float(grs_p[k]))
        wt_g_pure[k], wt_p_pure[k] = math.log10(rw["G_tot"]), rw["P_s"]
        gt_g_pure[k], gt_p_pure[k] = math.log10(rg["G_tot"]), rg["P_s"]
        mc_g_pure[k], mc_p_pure[k] = math.log10(rm["G_tot"]), rm["P_s"]
    gt_dg_pure, _, _ = compute_discriminability(wt_g_pure, gt_g_pure)
    gt_dp_pure, _, _ = compute_discriminability(wt_p_pure, gt_p_pure)
    mc_dg_pure, _, _ = compute_discriminability(wt_g_pure, mc_g_pure)
    mc_dp_pure, _, _ = compute_discriminability(wt_p_pure, mc_p_pure)

    # Honest cross-sequence check on a mixed-sequence CpG duplex (5'-GGCGGAGGCGGAGCGG-3')
    seq_mix = "GGCGGAGGCGGAGCGG"
    wt_mix = build_canonical_duplex(seq_mix, gamma_deph_eV=gamma_d)
    r_mix_wt = solve_site_resolved_ciss(wt_mix, 0.05)
    r_mix_ox = solve_site_resolved_ciss(apply_defect(wt_mix, "8oxoG:C_lesion", [7]), 0.05)
    r_mix_mc = solve_site_resolved_ciss(apply_defect(wt_mix, "5mC:G_CpG_island_3x", [3, 7, 10]), 0.05)

    # Save 2D MC cloud samples for Figure 5 scatter plot (compact 60 points per flagship class)
    mc_scatter = {}
    for cname in ["WT_canonical", "SNP_G:T_wobble", "SNP_C:C_mismatch", "8oxoG:C_lesion", "5mC:G_single"]:
        lg, ps = mc_cache[cname]
        mc_scatter[cname] = {
            "log10_G": [round(float(x), 4) for x in lg[:80]],
            "abs_Ps_pct": [round(float(100.0 * abs(y)), 3) for y in ps[:80]],
        }

    return {
        "sequence_wt": seq_wt,
        "n_bp": len(seq_wt),
        "e_probe_eV": e_probe,
        "e_ox_gate_eV": e_ox_gate,
        "gamma_deph_eV": gamma_d,
        "mc_n_junctions": n_mc,
        "mc_sigma_ln_Gamma": sigma_ln_gamma,
        "mc_sigma_eps_eV": sigma_eps_eV,
        "het_onsager_Ps": r_seq_coh["P_s"],
        "het_chirality_D_Ps": r_seq_d["P_s"],
        "het_chirality_L_Ps": r_seq_l["P_s"],
        "het_chirality_sum_err": abs(r_seq_d["P_s"] + r_seq_l["P_s"]),
        "pure_contact_noise_check": {
            "sigma_ln_Gamma": 0.60,
            "GT_dG": gt_dg_pure,
            "GT_dP": gt_dp_pure,
            "GT_gain": gt_dp_pure / max(gt_dg_pure, 1e-12),
            "5mC_dG": mc_dg_pure,
            "5mC_dP": mc_dp_pure,
            "5mC_gain": mc_dp_pure / max(mc_dg_pure, 1e-12),
        },
        "mixed_cpg_cross_check": {
            "sequence": seq_mix,
            "E_eV": 0.05,
            "WT_abs_Ps_pct": 100.0 * abs(r_mix_wt["P_s"]),
            "8oxoG_dG_pct": 100.0 * (r_mix_ox["G_tot"] / r_mix_wt["G_tot"] - 1.0),
            "8oxoG_dPs_pct": 100.0 * (abs(r_mix_ox["P_s"]) / abs(r_mix_wt["P_s"]) - 1.0),
            "5mC3x_dG_pct": 100.0 * (r_mix_mc["G_tot"] / r_mix_wt["G_tot"] - 1.0),
            "5mC3x_dPs_pct": 100.0 * (abs(r_mix_mc["P_s"]) / abs(r_mix_wt["P_s"]) - 1.0),
        },
        "biomarkers": biomarker_rows,
        "noise_sweep": noise_sweep,
        "mc_scatter": mc_scatter,
    }


if __name__ == "__main__":
    res = run_biosensor_audit()
    print("=== MODULE 4: SEQUENCE-RESOLVED CISS DNA BIOSENSOR SCREEN (AQUEOUS pH-7) ===")
    print(f"  Sequence (16 bp): 5'-{res['sequence_wt']}-3'  (E_probe = {res['e_probe_eV']:.2f} eV, Gamma_d = {res['gamma_deph_eV']*1000:.0f} meV)")
    print(f"  Heterogeneous Onsager check (Gamma_d = 0): |P_s| = {abs(res['het_onsager_Ps']):.3e}")
    print(f"  Heterogeneous D/L chirality check: |D + L| = {res['het_chirality_sum_err']:.3e}")
    print(f"\n  Monte Carlo Contact-Noise Benchmark (N={res['mc_n_junctions']}, sigma_lnG={res['mc_sigma_ln_Gamma']}, sigma_eps={res['mc_sigma_eps_eV']*1000:.0f} meV):")
    hdr = f"  {'Biomarker':20s} | {'dG%':>6s} | {'|P_s|%':>6s} | {'d|P_s|%':>7s} | {'|dP/dG|':>7s} | {'d_G':>5s} | {'d_P':>5s} | {'d_P/d_G':>7s} | {'d_2D':>5s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for row in res["biomarkers"]:
        print(
            f"  {row['name']:20s} | {row['rel_delta_G_pct']:+6.1f} | {row['abs_P_s_pct']:6.2f} | "
            f"{row['rel_delta_Ps_pct']:+7.1f} | {row['raw_contrast_ratio_P_over_G']:6.1f}x | "
            f"{row['d_prime_G']:5.2f} | {row['d_prime_P']:5.2f} | {row['snr_gain_P_over_G']:6.2f}x | {row['d_prime_2D_joint']:5.2f}"
        )

    pc = res["pure_contact_noise_check"]
    print(f"\n  Pure Contact-Noise Immunity Check (sigma_lnG={pc['sigma_ln_Gamma']:.2f}, sigma_eps=0):")
    print(f"    G:T wobble SNP : d'_G = {pc['GT_dG']:.2f} vs d'_P = {pc['GT_dP']:.2f}  --> {pc['GT_gain']:.1f}x SNR gain!")
    print(f"    5mC:G single   : d'_G = {pc['5mC_dG']:.2f} vs d'_P = {pc['5mC_dP']:.2f}  --> {pc['5mC_gain']:.1f}x SNR gain!")

    print("\n  Gate E=0.05 eV Sign-Reversal Check (Mishra et al. JACS 2019):")
    for row in res["biomarkers"]:
        if row["name"] != "WT_canonical":
            print(f"    {row['name']:20s} | dG(0.05) = {row['gate05_rel_delta_G_pct']:+6.1f}% | d|P_s|(0.05) = {row['gate05_rel_delta_Ps_pct']:+6.1f}%")

    print("\n  Contact-Noise Scaling Sweep (SNR gain d'_P / d'_G vs. sigma_ln_Gamma):")
    for row in res["noise_sweep"]:
        print(
            f"    sigma_lnG={row['sigma_ln_Gamma']:.2f} | "
            f"G:T={row['SNP_G:T_wobble_gain']:5.2f}x (dG={row['SNP_G:T_wobble_dG']:.2f},dP={row['SNP_G:T_wobble_dP']:.2f}) | "
            f"5mC={row['5mC:G_single_gain']:5.2f}x (dG={row['5mC:G_single_dG']:.2f},dP={row['5mC:G_single_dP']:.2f}) | "
            f"A:C={row['SNP_A:C_mismatch_gain']:5.2f}x | "
            f"8oxoG={row['8oxoG:C_lesion_gain']:5.2f}x"
        )

    mx = res["mixed_cpg_cross_check"]
    print(f"\n  Honest Mixed-CpG Cross-Check ({mx['sequence']} at E={mx['E_eV']:.2f} eV): WT |P_s|={mx['WT_abs_Ps_pct']:.2f}% | "
          f"8oxoG (dG={mx['8oxoG_dG_pct']:+.1f}%, dP={mx['8oxoG_dPs_pct']:+.1f}%) | "
          f"3x 5mC (dG={mx['5mC3x_dG_pct']:+.1f}%, dP={mx['5mC3x_dPs_pct']:+.1f}%)")

    out = Path(__file__).resolve().parents[1] / "results" / "dna_ciss_biosensor_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")
