#!/usr/bin/env python3
"""
Unified Automated Verification Suite for Paper XIII (Local Reproduction Package):
  - 8 tests on Module 1 (CISS in dsDNA: Bardarson/Onsager reciprocity, chirality reversal,
    single-strand null, dephasing turnover, magnitude paradox, length scaling, substrate-Z)
  - 8 tests on Module 2 (Giese 2001 superexchange -> hopping crossover & Co-Arising purity law)
  - 8 tests on Module 3 (Slocombe+22 G-C open-quantum proton tunneling, KMS detailed balance,
    fs purity collapse, quantum boost, H/D kinetic isotope effect, helicase timescale)
  - 8 tests on Module 4 (Sequence-resolved CISS DNA biosensor screen for SNPs, 8-oxo-G,
    and 5mC methylation: heterogeneous symmetries, contact-noise SNR immunity, Mishra+19
    sign reversal, and 2D Mahalanobis complementarity)
  - 8 tests on Module 5 (2D asynchronous double-proton tunneling in methylated 5mC-G,
    8-oxo-G-C, and DNA polymerase electric fields: DVR grid convergence, 2D async vs
    1D sync speedup, field polarity switch, 5mC+field synergy, D2O isotope quench)
Total: 40 automated verification tests.

Author: Peyton Randolph Barrett (Independent Theoretical Physics Research)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ciss_dsdna_negf import run_ciss_audit
from dna_superexchange_hopping import run_giese_hopping_audit
from gc_proton_tunneling import run_gc_proton_audit
from dna_ciss_biosensor import run_biosensor_audit
from gc_2d_hotspot_tunneling import run_2d_hotspot_audit


def run_all_tests() -> bool:
    print("Running Paper XIII Open-Quantum DNA Biophysics Verification Suite (40 Tests)...")
    ciss = run_ciss_audit()
    hop = run_giese_hopping_audit()
    prot = run_gc_proton_audit()
    bio = run_biosensor_audit()
    hot = run_2d_hotspot_audit()

    # Export all 5 fresh JSON files
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "ciss_dsdna_audit.json").write_text(json.dumps(ciss, indent=2), encoding="utf-8")
    (res_dir / "dna_hopping_audit.json").write_text(json.dumps(hop, indent=2), encoding="utf-8")
    (res_dir / "gc_proton_audit.json").write_text(json.dumps(prot, indent=2), encoding="utf-8")
    (res_dir / "dna_ciss_biosensor_audit.json").write_text(json.dumps(bio, indent=2), encoding="utf-8")
    (res_dir / "gc_2d_hotspot_audit.json").write_text(json.dumps(hot, indent=2), encoding="utf-8")

    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str):
        nonlocal passed, total
        total += 1
        tag = "PASS" if cond else "FAIL"
        print(f"  [{tag}] {name}: {detail}")
        if cond:
            passed += 1

    # --- MODULE 1: CISS IN dsDNA (8 TESTS) ---
    check("C01_Bardarson_Onsager_Reciprocity_Zero_Dephasing",
          abs(ciss["onsager_coherent_Ps"]) < 1e-13,
          f"|P_s(Gamma_d=0)| = {abs(ciss['onsager_coherent_Ps']):.2e}")

    check("C02_Exact_Enantiomer_Chirality_Antisymmetry",
          ciss["chirality_sum_err"] < 1e-13 and abs(ciss["chirality_D_Ps"]) > 0.05,
          f"P_s(D)={ciss['chirality_D_Ps']*100:+.3f}%, P_s(L)={ciss['chirality_L_Ps']*100:+.3f}%, |D+L|={ciss['chirality_sum_err']:.2e}")

    check("C03_Single_Strand_Null_Two_Path_Required",
          abs(ciss["single_strand_Ps"]) < 1e-13,
          f"|P_s(t_perp=0)| = {abs(ciss['single_strand_Ps']):.2e}")

    ds = ciss["deph_sweep"]
    ps_vals = [abs(r["P_s_guosun_10meV"]) for r in ds]
    peak_idx = max(range(len(ps_vals)), key=lambda i: ps_vals[i])
    check("C04_NonMonotonic_Dephasing_Zeno_Turnover",
          ps_vals[0] < 1e-13 and 0 < peak_idx < len(ps_vals) - 1 and ps_vals[-1] < 0.25 * ps_vals[peak_idx],
          f"0 -> peak {ps_vals[peak_idx]*100:.2f}% at Gamma_d={ds[peak_idx]['gamma_deph_eV']*1000:.0f} meV -> Zeno {ps_vals[-1]*100:.2f}%")

    ls = ciss["length_sweep"]
    p26_bare = abs(next(r["P_s_bare_2meV"] for r in ls if r["n_bp"] == 26))
    p26_gs = abs(next(r["P_s_guosun_10meV"] for r in ls if r["n_bp"] == 26))
    check("C05_Honest_CISS_Magnitude_Paradox_Bare_2meV",
          0.005 <= p26_bare <= 0.08 and p26_gs > 2.0 * p26_bare,
          f"Bare DNA 2meV={p26_bare*100:.2f}% (too small for 60%) vs Guo-Sun 10meV={p26_gs*100:.2f}%")

    p6_au = abs(ls[0]["P_s_au_spint_from_2meV"])
    p50_au = abs(next(r["P_s_au_spint_from_2meV"] for r in ls if r["n_bp"] == 50))
    p78_au = abs(next(r["P_s_au_spint_from_2meV"] for r in ls if r["n_bp"] == 78))
    check("C06_Au_Spinterface_Length_Growth_Gohler2011",
          p6_au < p50_au < p78_au and 0.35 <= p78_au <= 0.68,
          f"Au spint |P_s|: 6bp={p6_au*100:.1f}% -> 50bp={p50_au*100:.1f}% -> 78bp={p78_au*100:.1f}% (Göhler+11: ~60%)")

    sub = {r["substrate"]: abs(r["P_s_50bp_bare2meV_plus_spint"]) for r in ciss["substrate_sweep"]}
    check("C07_Falsifiable_Substrate_Z_Ordering",
          sub["Graphene (C)"] < sub["Al"] < sub["Cu"] < sub["Ag"] < sub["Pt"] < sub["Au"] and sub["Au"] > 5.0 * sub["Al"],
          f"C={sub['Graphene (C)']*100:.1f}% < Al={sub['Al']*100:.1f}% < Cu={sub['Cu']*100:.1f}% < Ag={sub['Ag']*100:.1f}% < Au={sub['Au']*100:.1f}%")

    check("C08_Strict_Unitarity_Polarization_Bound",
          all(abs(r["P_s_au_spint_from_10meV"]) < 1.0 for r in ls),
          f"max |P_s| = {max(abs(r['P_s_au_spint_from_10meV']) for r in ls):.4f} < 1.0")

    # --- MODULE 2: GIESE SUPEREXCHANGE -> HOPPING CROSSOVER (8 TESTS) ---
    check("H01_Short_Bridge_Exponential_Beta_Giese2001",
          0.55 <= hop["beta_short_invA"] <= 0.90,
          f"beta(n=1..3) = {hop['beta_short_invA']:.3f} A^-1 (Giese+01: 0.6-0.8 A^-1)")

    check("H02_Pure_Coherent_Decay_Exceeds_Open_Bath",
          hop["beta_pure_coh_invA"] > hop["beta_short_invA"],
          f"beta_coh = {hop['beta_pure_coh_invA']:.3f} > beta_open = {hop['beta_short_invA']:.3f} A^-1")

    check("H03_Exact_Crossover_Knee_At_n3_to_4",
          hop["n_crossover_coh_to_inc"] in (3, 4),
          f"f_coh drops below 0.5 at n_AT = {hop['n_crossover_coh_to_inc']} bp (Giese+01: n=3 -> 4)")

    check("H04_Long_Bridge_Algebraic_Hopping_Exponent",
          0.90 <= hop["eta_long_hopping"] <= 2.00,
          f"Long-bridge (n=5..16) G ~ N^(-{hop['eta_long_hopping']:.2f})")

    rows_h = {r["n_at"]: r for r in hop["bridge_rows"]}
    check("H05_Bath_Assisted_10bp_Enhancement_Over_Coherent",
          rows_h[10]["G_tot"] > 1e6 * rows_h[10]["G_pure_coherent"],
          f"n=10: G_open={rows_h[10]['G_tot']:.2e} >> G_coh={rows_h[10]['G_pure_coherent']:.2e} ({rows_h[10]['G_tot']/rows_h[10]['G_pure_coherent']:.1e}x)")

    check("H06_Short_Bridge_Coherence_Dominance",
          rows_h[1]["f_coh"] > 0.55 and rows_h[6]["f_coh"] < 0.01,
          f"f_coh(n=1)={rows_h[1]['f_coh']:.3f} -> f_coh(n=6)={rows_h[6]['f_coh']:.5f}")

    cs = hop["coherence_scaling"]
    check("H07_CoArising_Rational_Purity_Law_Fit",
          cs["rmse_best_p2"] < 0.05,
          f"p=2 rational law (Gamma*={cs['best_gstar_p2_eV']*1000:.1f} meV) RMSE={cs['rmse_best_p2']:.4f}; free p={cs['best_p_free']:.2f} RMSE={cs['rmse_best_free']:.4f}")

    check("H08_Conductance_Strict_Positivity_Monotonicity",
          all(hop["bridge_rows"][i]["G_tot"] > hop["bridge_rows"][i + 1]["G_tot"] > 0.0 for i in range(len(hop["bridge_rows"]) - 1)),
          f"Strictly positive & monotonically decreasing across n=1..16")

    # --- MODULE 3: G-C OPEN-QUANTUM PROTON TUNNELING (8 TESTS) ---
    r300 = prot["rate_300K_H"]
    lm = prot["landmarks_H"]
    check("P01_Exact_KMS_Detailed_Balance_Machine_Precision",
          r300["detailed_balance_err"] < 1e-10,
          f"max detailed-balance rel err = {r300['detailed_balance_err']:.2e}")

    check("P02_GC_Double_Well_Potential_DFT_Scale",
          0.50 <= lm["V_forward_eV"] <= 0.68 and 0.20 <= lm["Delta_E_wells_eV"] <= 0.35,
          f"V_f={lm['V_forward_eV']:.3f} eV, V_r={lm['V_reverse_eV']:.3f} eV, Delta_E={lm['Delta_E_wells_eV']:.3f} eV")

    check("P03_300K_Tautomer_Population_Slocombe2022_Order",
          3e-5 <= r300["P_eq_taut"] <= 5e-4,
          f"P_eq(300K)={r300['P_eq_taut']:.2e} (Slocombe+22: 1.73e-4)")

    check("P04_Quantum_Tunneling_Beats_Classical_Arrhenius_300K",
          r300["quantum_enhancement_ratio"] > 100.0,
          f"k_f^Q / k_f^cl (300 K) = {r300['quantum_enhancement_ratio']:.1e}x")

    check("P05_Large_Kinetic_Isotope_Effect_H_to_D",
          prot["KIE_300K"] > 10.0,
          f"KIE(300K) = k_H / k_D = {prot['KIE_300K']:.1f}x")

    check("P06_Honest_Sub100fs_Phase_Decoherence_No_Mysticism",
          1.0 <= prot["purity_sim"]["tau_decohere_fs"] <= 100.0,
          f"1/e phase decoherence time tau_coh = {prot['purity_sim']['tau_decohere_fs']:.1f} fs (purely bath-assisted tunneling)")

    pur = prot["purity_sim"]["purity"]
    check("P07_Purity_Bounds_And_Thermal_Collapse",
          abs(pur[0] - 1.0) < 1e-9 and 0.25 <= min(pur) <= 0.60 and 0.95 <= pur[-1] <= 1.0 + 1e-9,
          f"Tr(rho^2): t=0 -> {pur[0]:.4f}, transient min={min(pur):.4f}, Gibbs t=100ns -> {pur[-1]:.4f}")

    tsw = prot["temp_sweep"]
    check("P08_Quantum_Over_Classical_Enhancement_Decreases_With_T",
          tsw[0]["q_over_cl_H"] > tsw[4]["q_over_cl_H"] > tsw[-1]["q_over_cl_H"] and tsw[0]["KIE_H_over_D"] > tsw[-1]["KIE_H_over_D"],
          f"Q/cl: 150K={tsw[0]['q_over_cl_H']:.1e} -> 300K={tsw[4]['q_over_cl_H']:.1e} -> 450K={tsw[-1]['q_over_cl_H']:.1e}")

    # --- MODULE 4: SEQUENCE-RESOLVED CISS DNA BIOSENSOR SCREEN (8 TESTS) ---
    bmap = {r["name"]: r for r in bio["biomarkers"]}
    check("B01_Heterogeneous_Onsager_Reciprocity_Zero_Dephasing",
          abs(bio["het_onsager_Ps"]) < 1e-13,
          f"Heterogeneous 16bp |P_s(Gamma_d=0)| = {abs(bio['het_onsager_Ps']):.2e}")

    check("B02_Heterogeneous_Enantiomer_Chirality_Antisymmetry",
          bio["het_chirality_sum_err"] < 1e-13 and abs(bio["het_chirality_D_Ps"]) > 0.03,
          f"P_s(D)={bio['het_chirality_D_Ps']*100:+.2f}%, |D+L|={bio['het_chirality_sum_err']:.2e}")

    r_5mc = bmap["5mC:G_single"]
    check("B03_Stealth_5mC_Methylation_Spin_SNR_Over_10x",
          r_5mc["snr_gain_P_over_G"] > 10.0 and r_5mc["d_prime_P"] > 2.0 and r_5mc["d_prime_G"] < 0.5,
          f"5mC:G single: d'_G={r_5mc['d_prime_G']:.2f} vs d'_P={r_5mc['d_prime_P']:.2f} ({r_5mc['snr_gain_P_over_G']:.1f}x SNR gain)")

    r_gt = bmap["SNP_G:T_wobble"]
    check("B04_Stealth_GT_Wobble_SNP_Spin_SNR_Over_5x",
          r_gt["snr_gain_P_over_G"] > 5.0 and r_gt["d_prime_P"] > 2.0 and r_gt["d_prime_G"] < 0.6,
          f"G:T wobble: d'_G={r_gt['d_prime_G']:.2f} vs d'_P={r_gt['d_prime_P']:.2f} ({r_gt['snr_gain_P_over_G']:.1f}x SNR gain)")

    pc = bio["pure_contact_noise_check"]
    check("B05_Pure_Contact_Noise_Ratiometric_Immunity",
          pc["GT_gain"] > 10.0 and pc["5mC_gain"] > 15.0,
          f"sigma_lnG=0.60: G:T={pc['GT_gain']:.1f}x, 5mC={pc['5mC_gain']:.1f}x SNR gain")

    r_ox = bmap["8oxoG:C_lesion"]
    r_cc = bmap["SNP_C:C_mismatch"]
    check("B06_Mishra2019_8oxoG_Opposite_Sign_Spin_Enhancement",
          r_ox["gate05_rel_delta_G_pct"] < -50.0 and r_ox["gate05_rel_delta_Ps_pct"] > 50.0
          and r_cc["gate05_rel_delta_G_pct"] < -50.0 and r_cc["gate05_rel_delta_Ps_pct"] < -20.0,
          f"E=0.05 eV: 8-oxo-G (dG={r_ox['gate05_rel_delta_G_pct']:+.1f}%, dP={r_ox['gate05_rel_delta_Ps_pct']:+.1f}%) vs C:C (dG={r_cc['gate05_rel_delta_G_pct']:+.1f}%, dP={r_cc['gate05_rel_delta_Ps_pct']:+.1f}%)")

    check("B07_Joint_2D_Mahalanobis_Beats_1D_Readouts",
          all(r["d_prime_2D_joint"] >= max(r["d_prime_G"], r["d_prime_P"]) - 1e-6 for r in bio["biomarkers"] if r["name"] != "WT_canonical"),
          f"2D (log G, P_s) >= max(d'_G, d'_P) across all 7 cancer/epigenetic defect classes")

    check("B08_Severe_Blockers_Conductance_Drop_Hihath2005",
          r_cc["rel_delta_G_pct"] < -60.0 and bmap["Abasic_AP:C_control"]["rel_delta_G_pct"] < -60.0,
          f"C:C dG={r_cc['rel_delta_G_pct']:+.1f}%, Abasic dG={bmap['Abasic_AP:C_control']['rel_delta_G_pct']:+.1f}% (matches Hihath+05)")

    # --- MODULE 5: 2D ASYNCHRONOUS PROTON TUNNELING & MUTATION HOTSPOTS (8 TESTS) ---
    hmap = {r["label"]: r for r in hot["hotspot_rows"]}
    wt2 = hmap["GC_bare_F0"]
    check("M01_2D_SincDVR_Grid_Convergence",
          hot["dvr_convergence_rel_err_20_vs_24"] < 0.01,
          f"2D sinc-DVR n=20 vs n=24 rel err = {hot['dvr_convergence_rel_err_20_vs_24']*100:.4f}%")

    check("M02_2D_Davies_Exact_KMS_Detailed_Balance",
          all(r["detailed_balance_err"] < 1e-10 for r in hot["hotspot_rows"]),
          f"max 2D KMS rel err = {max(r['detailed_balance_err'] for r in hot['hotspot_rows']):.2e}")

    check("M03_2D_Asynchronous_Corner_Cutting_Beats_1D_Sync",
          hot["async_over_sync_speedup"] > 100.0 and wt2["landmarks"]["async_barrier_lowering_eV"] > 0.10,
          f"2D async/1D sync speedup = {hot['async_over_sync_speedup']:.1f}x, barrier lowered by {wt2['landmarks']['async_barrier_lowering_eV']*1000:.0f} meV")

    check("M04_Bare_2D_GC_Matches_1D_And_Slocombe2022",
          5e-5 <= wt2["P_eq_tautomer"] <= 3e-4 and 0.50 <= wt2["landmarks"]["V_async_barrier_eV"] <= 0.65,
          f"310 K bare 2D G-C: V_asy={wt2['landmarks']['V_async_barrier_eV']:.3f} eV, P_taut={wt2['P_eq_tautomer']:.2e}")

    fneg = hmap["GC_Fneg2.5_MgN7"]
    fpos = hmap["GC_Fpos2.5_pol"]
    check("M05_Polymerase_Electric_Field_Polarity_Switch",
          fneg["k_f_taut_s"] < 0.25 * wt2["k_f_taut_s"] and fpos["k_f_taut_s"] > 10.0 * wt2["k_f_taut_s"],
          f"Mg2+@N7 (F=-2.5): {fneg['rate_ratio_vs_WT']:.2f}x WT vs Pol (F=+2.5): {fpos['rate_ratio_vs_WT']:.1f}x WT")

    m5_f0 = hmap["5mC_G_F0"]
    m5_fp = hmap["5mC_G_Fpos2.5_pol"]
    check("M06_SuperMultiplicative_5mC_Plus_Field_Synergy",
          m5_fp["rate_ratio_vs_WT"] > 500.0 and m5_fp["rate_ratio_vs_WT"] > 2.0 * m5_f0["rate_ratio_vs_WT"] * fpos["rate_ratio_vs_WT"],
          f"5mC+Pol={m5_fp['rate_ratio_vs_WT']:.0f}x >> 5mC({m5_f0['rate_ratio_vs_WT']:.1f}x)*Pol({fpos['rate_ratio_vs_WT']:.1f}x)={m5_f0['rate_ratio_vs_WT']*fpos['rate_ratio_vs_WT']:.0f}x, P_taut={m5_fp['P_eq_tautomer']:.2e}")

    m5_d = hmap["5mC_G_Fpos2.5_D2O"]
    kie_hot = m5_fp["k_f_taut_s"] / m5_d["k_f_taut_s"]
    check("M07_D2O_Isotope_Quench_On_Hotspot",
          kie_hot > 10.0 and m5_d["P_eq_zwitterion"] < 0.6 * m5_fp["P_eq_zwitterion"],
          f"5mC+Pol D2O KIE = {kie_hot:.1f}x, zwitterion suppressed {m5_fp['P_eq_zwitterion']:.2e} -> {m5_d['P_eq_zwitterion']:.2e}")

    ox_fp = hmap["8oxoG_C_Fpos2.5_pol"]
    check("M08_Oxidative_8oxoG_And_Acidic_Hotspot_Ordering",
          ox_fp["k_f_taut_s"] > m5_fp["k_f_taut_s"] and hmap["5mC_G_Fpos2.5_acidic"]["k_f_taut_s"] > m5_fp["k_f_taut_s"],
          f"8oxoG+Pol={ox_fp['rate_ratio_vs_WT']:.0f}x, 5mC+Pol+Acid={hmap['5mC_G_Fpos2.5_acidic']['rate_ratio_vs_WT']:.0f}x WT")

    print(f"\nPAPER XIII SUMMARY: {passed}/{total} tests PASSED.")
    return passed == total


if __name__ == "__main__":
    ok = run_all_tests()
    sys.exit(0 if ok else 1)
