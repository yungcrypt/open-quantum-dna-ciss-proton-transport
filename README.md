# Decoherence-Mediated Open-Quantum Dynamics in Double-Stranded DNA: Unified Keldysh–Büttiker–Lindblad Theory of CISS, Charge Transport, 2D Mutagenic Proton Hotspots, and Spin-Based Biosensing (Paper XIII)

**Author:** Peyton Randolph Barrett (`p@eftc.us`, Independent Theoretical Physics Research)  
**Repository:** `https://github.com/yungcrypt/open-quantum-dna-ciss-proton-transport`

## Overview

This standalone reproduction package implements five peer-reviewed, experimentally benchmarked open-quantum DNA biophysics and applied biosensor/mutagenesis engines inside one unified Keldysh–Büttiker–Lindblad architecture, using strictly molecular DNA parameters (zero cosmological constants, zero quantum-mysticism overclaims):

1. **Module 1 (`src/ciss_dsdna_negf.py`) — Chirality-Induced Spin Selectivity (CISS) in dsDNA:**
   - Exact $4N_{\rm bp}\times 4N_{\rm bp}$ double-helix spin–orbit TB-NEGF with exact tangent–radial helical SOC ($\hat{t}\times\hat{e}_r$), $5'$-thiolated single-channel leads, and $2N_{\rm bp}$ Büttiker virtual dephasing probes ($I_p = 0$).
   - Machine-precision proofs: Bardarson–Onsager reciprocity $|P_s(\Gamma_d=0)| = 2.10\times 10^{-15}$, enantiomer chirality reversal $|P_s(\mathrm{D}) + P_s(\mathrm{L})| = 4.16\times 10^{-16}$, and single-strand null $|P_s(t_\perp=0)| = 9.39\times 10^{-17}$.
   - Honest diagnosis of the CISS magnitude paradox (`t_so = 2 meV` bare DNA saturates at `6.9%`) paired with relativistic heavy-atom $5d$ Au spinterface orbital-to-spin conversion (`13.9%` at 6 bp $\to$ `46.9%` at 50 bp $\to$ `52.6%` at 78 bp, matching Göhler et al. *Science* 2011) and a falsifiable substrate-$Z$ discriminant (`Graphene 6.9% < Al 6.9% < Cu 9.5% < Ag 18.7% < Pt 44.1% < Au 46.9%`).

2. **Module 2 (`src/dna_superexchange_hopping.py`) — Giese (2001) Superexchange-to-Hopping Crossover:**
   - Identical Büttiker-dephasing Keldysh engine applied to $\mathrm{G\text{--}(A:T)}_n\text{--}\mathrm{GGG}$ ($n = 1\text{--}16$) with Voityuk et al. (2001) DFT hole parameters.
   - Reproduces Giese et al. (*Nature* **412**, 318, 2001): exponential superexchange ($\beta = 0.798\;\text{\AA}^{-1}$) for $n = 1\text{--}3$, sharp crossover knee at $n = 3 \to 4$, and algebraic A-hopping ($G \propto N^{-1.66}$, $7.7\times 10^8\times$ above coherent tunneling at $n=10$).
   - Tests the Co-Arising rational coherence-purity scaling law $f_{\rm coh} = [1 + (\Gamma_d/\Gamma_*)^2]^{-1}$ against exact Büttiker-NEGF on $\mathrm{G}_4$ ($\mathrm{RMSE} = 0.037$ at $\Gamma_* = 28.7\;\mathrm{meV}$; free exponent $p = 1.58$, $\mathrm{RMSE} = 0.023$).

3. **Module 3 (`src/gc_proton_tunneling.py`) — Open-Quantum G–C Proton Tunneling (Löwdin Mechanism):**
   - Exact Colbert–Miller sinc-DVR 1D Schrödinger solver ($V_f = 0.582\;\mathrm{eV}$, $V_r = 0.322\;\mathrm{eV}$, $\Delta E = 0.260\;\mathrm{eV}$, calibrated to Slocombe, Sacchi & Al-Khalili, *Commun. Phys.* **5**, 109, 2022) coupled to a $300\;\mathrm{K}$ Ohmic–Drude water bath via a secular Davies–Lindblad master equation (KMS detailed balance error $2.99\times 10^{-12}$).
   - Demonstrates $6.1\;\mathrm{fs}$ phase decoherence alongside a $4.6\times 10^3\times$ quantum tunneling speedup over classical Arrhenius transfer at $300\;\mathrm{K}$, $\mathrm{H/D}$ kinetic isotope effect $252.9\times$, and equilibrium tautomer population $P_{\rm eq}(300\text{--}310\;\mathrm{K}) = 1.03\text{--}1.33\times 10^{-4}$ continuously maintained on picosecond timescales ($\tau_{\rm rev} = 1.87\;\mathrm{ps}$) for millisecond helicase sampling.

4. **Module 4 (`src/dna_ciss_biosensor.py`) — Spin-Based DNA Biosensors for Cancer Mutations, Oxidative Lesions & Epigenetic Tags:**
   - Exact sequence-resolved $4N_{\rm bp}\times 4N_{\rm bp}$ double-helix TB-NEGF screen anchored to Steenken & Jovanovic (1997, 2000) pH-7 aqueous redox potentials across single-base mismatches (G:T wobble, A:C, C:C), oxidative cancer lesions (8-oxo-G:C), and epigenetic methylation (5mC:G single & 3x clustered) under a 200-junction STM-BJ/nanopore contact-noise Monte Carlo ensemble ($\sigma_{\ln\Gamma}=0.50$, $\sigma_\varepsilon=10\;\mathrm{meV}$).
   - Proves **8.1–24.5× SNR gain** of ratiometric spin readout $P_s$ over scalar conductance $G_{\rm tot}$ on stealth complementary-strand defects (single 5mC:G: $d'_G=0.11 \to d'_P=2.79$; G:T wobble: $d'_G=0.32 \to d'_P=2.57$), explains Mishra et al. (*JACS* 2019) via an opposite-sign spin fingerprint at $E = 0.05\;\mathrm{eV}$ separating 8-oxo-G ($\Delta G = -84.1\%, \Delta|P_s| = +80.7\%$) from conductance-degenerate C:C mismatches ($\Delta G = -84.5\%, \Delta|P_s| = -41.8\%$), and derives a concrete purine-flanked stem design rule for label-free 2D $(\log_{10} G, P_s)$ diagnostic chips.

5. **Module 5 (`src/gc_2d_hotspot_tunneling.py`) — 2D Asynchronous Double-Proton Tunneling in Methylated 5mC–G & Polymerase Electric Fields:**
   - Exact 2D Colbert–Miller sinc-DVR ($20\times 20$ converged to $0.001\%$ vs. $24\times 24$, 48 eigenstates) + two-bath secular Davies–Lindblad master equation with exact multi-exponential integral rate extraction at $310\;\mathrm{K}$.
   - Proves **693× 2D asynchronous corner-cutting speedup** over constrained 1D synchronous transfer, a **$3365\text{--}7384\times$ polymerase electric field polarity switch** across $F = -3.0 \to +3.5\;\mathrm{V/nm}$ (protective $\mathrm{Mg}^{2+}$@N7 vs. mutagenic active-site field), **super-multiplicative $1433\times$ synergy** for methylated 5mC–G inside a $+2.5\;\mathrm{V/nm}$ polymerase pocket ($P_{\rm taut} = 2.15\times 10^{-3}$; $4538\times$ for 8-oxo-G; $5682\times$ in acidic microenvironments), and a **$22.9\times$ $\mathrm{D}_2\mathrm{O}$ kinetic isotope quench**.

## Quick Local Reproduction (40/40 Automated Tests)

```bash
python3 scripts/run_all_tests.py
python3 scripts/generate_figures.py
```
