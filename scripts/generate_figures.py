#!/usr/bin/env python3
"""Generate 6 publication-grade vector PDF 1.4 figures for Paper XIII (zero external plot deps)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class PDFCanvas:
    """Zero-dependency vector PDF 1.4 canvas (Helvetica / Helvetica-Bold)."""

    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.cmds: List[str] = []

    @staticmethod
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def set_stroke(self, r: float, g: float, b: float, lw: float = 1.0) -> None:
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} RG {lw:.2f} w")

    def set_fill(self, r: float, g: float, b: float) -> None:
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def set_dash(self, pattern: str = "") -> None:
        self.cmds.append(f"[{pattern}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def polyline(self, pts: List[Tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        buf = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            buf.append(f"{x:.2f} {y:.2f} l")
        buf.append("S")
        self.cmds.append(" ".join(buf))

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def text(self, x: float, y: float, s: str, size: float = 8.5, bold: bool = False,
             align: str = "left", rotate: float = 0.0) -> None:
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * 0.50
        if align == "center":
            x -= est_w * 0.5
        elif align == "right":
            x -= est_w
        if abs(rotate) < 1e-3:
            self.cmds.append(f"BT {font} {size:.1f} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm ({self._esc(s)}) Tj ET")
        else:
            rad = math.radians(rotate)
            ca, sa = math.cos(rad), math.sin(rad)
            self.cmds.append(
                f"BT {font} {size:.1f} Tf {ca:.4f} {sa:.4f} {-sa:.4f} {ca:.4f} {x:.2f} {y:.2f} Tm ({self._esc(s)}) Tj ET"
            )

    def save(self, path: Path) -> None:
        stream = "\n".join(self.cmds).encode("latin-1", errors="replace")
        objs: List[bytes] = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            (
                f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.1f} {self.h:.1f}] "
                f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n"
            ).encode(),
            b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
            f"6 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream\nendobj\n",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n".encode())
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode())
        out.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
        path.write_bytes(bytes(out))


def make_fig1(ciss: Dict):
    """Fig 1: CISS Dephasing-Mediated Turnover (Onsager -> Peak -> Zeno) & Exact Symmetries."""
    W, H = 680.0, 272.0
    c = PDFCanvas(W, H)

    # Panel (a): |P_s| vs Gamma_deph (log x, linear y)
    x0, y0, pw, ph = 52.0, 44.0, 272.0, 194.0
    lx_min, lx_max = -0.3, 2.7  # 0.5 to 500 meV
    y_min, y_max = 0.0, 46.0

    def mx1(g_meV):
        lg = max(lx_min, min(lx_max, math.log10(max(g_meV, 0.5))))
        return x0 + pw * (lg - lx_min) / (lx_max - lx_min)

    def my1(p_pct):
        return y0 + ph * (min(max(p_pct, y_min), y_max) - y_min) / (y_max - y_min)

    c.set_fill(0.99, 0.995, 1.0); c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    # Optimal physiological dephasing band [10, 30] meV
    c.set_fill(0.87, 0.96, 0.89)
    c.rect(mx1(10.0), y0 + 0.5, mx1(30.0) - mx1(10.0), ph - 1.0, fill=True, stroke=False)
    c.set_fill(0.10, 0.40, 0.20)
    c.text(mx1(17.5), y0 + ph - 12, "300 K Bath", size=6.8, bold=True, align="center")
    c.text(mx1(17.5), y0 + ph - 21, "Window", size=6.8, bold=True, align="center")

    c.set_stroke(0.84, 0.86, 0.89, 0.5); c.set_dash("2 2")
    for gv in (1, 3, 10, 30, 100, 300):
        gx = mx1(gv)
        c.line(gx, y0, gx, y0 + ph)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(gx, y0 - 12, f"{gv}", size=7.3, align="center")
    for pv in (0, 10, 20, 30, 40):
        gy = my1(pv)
        c.line(x0, gy, x0 + pw, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x0 - 5, gy - 2.5, f"{pv}%", size=7.3, align="right")

    ds = [r for r in ciss["deph_sweep"] if r["gamma_deph_eV"] > 0]
    curves = [
        ("P_s_au_spinterface", (0.10, 0.21, 0.36), "",    2.1, "Au 5d spinterface + 2 meV DNA"),
        ("P_s_guosun_10meV",   (0.17, 0.42, 0.69), "4 2", 1.8, "Guo-Sun effective SOC (10 meV)"),
        ("P_s_bare_2meV",      (0.77, 0.19, 0.19), "2 2", 1.7, "Bare light-atom DNA SOC (2 meV)"),
    ]
    for key, col, dash, lw, _ in curves:
        pts = [(mx1(r["gamma_deph_eV"] * 1000.0), my1(abs(r[key]) * 100.0)) for r in ds]
        c.set_stroke(*col, lw); c.set_dash(dash); c.polyline(pts)
        c.set_dash("")
        for px, py in pts:
            c.set_fill(*col); c.set_stroke(0.1, 0.1, 0.1, 0.4); c.circle(px, py, 2.3, fill=True, stroke=True)

    # Legend in upper right
    lx, ly = x0 + 114, y0 + 140
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx, ly, 152, 48, fill=True, stroke=True)
    for idx, (_, col, dash, lw, lbl) in enumerate(curves):
        yy = ly + 38 - idx * 13
        c.set_stroke(*col, lw); c.set_dash(dash); c.line(lx + 5, yy, lx + 20, yy)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx + 24, yy - 2.3, lbl, size=6.4, bold=(idx == 0))

    c.set_dash(""); c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) Dephasing-Activated CISS & Zeno Turnover (26 bp)", size=9.0, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Büttiker Vibrational Dephasing Strength Gamma_d (meV)", size=8.0, align="center")
    c.text(x0 - 34, y0 + ph / 2 - 42, "Spin Polarization |P_s| (%)", size=8.0, rotate=90)

    # Panel (b): Exact Symmetry & Regime Bar Comparison (D-DNA, L-DNA, Onsager Gamma_d=0, Single-Strand)
    x2, y2, pw2, ph2 = 392.0, 44.0, 270.0, 194.0
    c.set_fill(0.99, 0.995, 1.0); c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=True, stroke=True)

    y2_min, y2_max = -24.0, +24.0

    def my2(v):
        return y2 + ph2 * (v - y2_min) / (y2_max - y2_min)

    c.set_stroke(0.84, 0.86, 0.89, 0.5); c.set_dash("2 2")
    for pv in (-20, -10, 0, 10, 20):
        gy = my2(pv)
        c.line(x2, gy, x2 + pw2, gy)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x2 - 5, gy - 2.5, f"{pv:+d}%" if pv != 0 else "0%", size=7.3, align="right")
    c.set_dash(""); c.set_stroke(0.25, 0.25, 0.25, 0.9); c.line(x2, my2(0.0), x2 + pw2, my2(0.0))

    bars = [
        ("D-DNA\n(open)",   ciss["chirality_D_Ps"] * 100.0, (0.17, 0.42, 0.69)),
        ("L-DNA\n(open)",   ciss["chirality_L_Ps"] * 100.0, (0.72, 0.20, 0.50)),
        ("Coherent\nGd=0",  ciss["onsager_coherent_Ps"] * 100.0, (0.45, 0.48, 0.54)),
        ("1-Strand\ntp=0",  ciss["single_strand_Ps"] * 100.0, (0.86, 0.42, 0.13)),
    ]
    bw = 36.0
    for idx, (lbl, val, col) in enumerate(bars):
        cx = x2 + 38.0 + idx * 62.0
        y_zero = my2(0.0)
        y_val = my2(val)
        h_bar = max(2.0, abs(y_val - y_zero))
        yb = y_zero if val >= 0 else y_val
        c.set_fill(*col); c.set_stroke(0.1, 0.1, 0.1, 0.7)
        c.rect(cx - bw / 2, yb, bw, h_bar, fill=True, stroke=True)
        c.set_fill(0.10, 0.10, 0.10)
        v_txt = f"{val:+.1f}%" if abs(val) > 0.1 else f"{abs(val):.1e}"
        c.text(cx, (y_val + 5 if val >= 0 else y_val - 10), v_txt, size=6.8, bold=True, align="center")
        l1, l2 = lbl.split("\n")
        c.text(cx, y2 - 12, l1, size=7.0, align="center")
        c.text(cx, y2 - 21, l2, size=6.7, align="center")

    # Machine precision symmetry proof box
    c.set_fill(0.95, 0.98, 0.95); c.set_stroke(0.18, 0.52, 0.35, 0.8)
    c.rect(x2 + 115, y2 + 135, 148, 50, fill=True, stroke=True)
    c.set_fill(0.08, 0.32, 0.16)
    c.text(x2 + 121, y2 + 173, "Exact Machine-Precision Proofs:", size=6.7, bold=True)
    c.text(x2 + 121, y2 + 162, f"Onsager (Gd=0): |P_s|={abs(ciss['onsager_coherent_Ps']):.1e}", size=6.4)
    c.text(x2 + 121, y2 + 151, f"Chirality |D+L|: {ciss['chirality_sum_err']:.1e}", size=6.4)
    c.text(x2 + 121, y2 + 140, f"1-Strand (tp=0): {abs(ciss['single_strand_Ps']):.1e}", size=6.4)

    c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) Exact Symmetry & Reciprocity Verification", size=9.0, bold=True, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 42, "Spin Polarization P_s (%)", size=8.0, rotate=90)

    out = OUT_DIR / "fig1_ciss_onsager_and_dephasing.pdf"
    c.save(out)
    print("Wrote", out)


def make_fig2(ciss: Dict):
    """Fig 2: CISS Length Scaling vs Göhler+11 & Falsifiable Substrate-Z Discriminant."""
    W, H = 680.0, 272.0
    c = PDFCanvas(W, H)

    # Panel (a): |P_s(N_bp)| length scaling
    x0, y0, pw, ph = 52.0, 44.0, 272.0, 194.0
    x_min, x_max = 0.0, 82.0
    y_min, y_max = 0.0, 68.0

    def mx1(nb):
        return x0 + pw * (nb - x_min) / (x_max - x_min)

    def my1(p):
        return y0 + ph * (p - y_min) / (y_max - y_min)

    c.set_fill(0.99, 0.995, 1.0); c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    c.set_stroke(0.84, 0.86, 0.89, 0.5); c.set_dash("2 2")
    for nv in (10, 20, 30, 40, 50, 60, 70, 80):
        gx = mx1(nv); c.line(gx, y0, gx, y0 + ph)
        c.set_fill(0.15, 0.15, 0.15); c.text(gx, y0 - 12, f"{nv}", size=7.3, align="center")
    for pv in (0, 15, 30, 45, 60):
        gy = my1(pv); c.line(x0, gy, x0 + pw, gy)
        c.set_fill(0.15, 0.15, 0.15); c.text(x0 - 5, gy - 2.5, f"{pv}%", size=7.3, align="right")

    ls = ciss["length_sweep"]
    series = [
        ("P_s_au_spint_from_10meV", (0.18, 0.52, 0.35), "4 2", 1.8, "Au spinterface + 10 meV SOC"),
        ("P_s_au_spint_from_2meV",  (0.10, 0.21, 0.36), "",    2.2, "Au spinterface + bare 2 meV DNA"),
        ("P_s_guosun_10meV",        (0.17, 0.42, 0.69), "6 2 2 2", 1.6, "Bare Guo-Sun (10 meV, no Au)"),
        ("P_s_bare_2meV",           (0.77, 0.19, 0.19), "2 2", 1.7, "Bare light-atom DNA (2 meV)"),
    ]
    for key, col, dash, lw, _ in series:
        pts = [(mx1(r["n_bp"]), my1(abs(r[key]) * 100.0)) for r in ls]
        c.set_stroke(*col, lw); c.set_dash(dash); c.polyline(pts)
        c.set_dash("")
        for px, py in pts:
            c.set_fill(*col); c.set_stroke(0.1, 0.1, 0.1, 0.5); c.circle(px, py, 2.5, fill=True, stroke=True)

    # Göhler+11 experimental scale marker (~60% at 78 bp on Au)
    c.set_fill(0.85, 0.50, 0.05); c.set_stroke(0.2, 0.1, 0.0, 0.8)
    c.rect(mx1(78) - 3.5, my1(60.0) - 3.5, 7.0, 7.0, fill=True, stroke=True)
    c.set_fill(0.65, 0.30, 0.0); c.text(mx1(78) - 8, my1(60.0) - 2.5, "Göhler+11 Au (~60%)", size=6.6, bold=True, align="right")

    lx, ly = x0 + 6, y0 + 132
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx, ly, 152, 57, fill=True, stroke=True)
    for idx, (_, col, dash, lw, lbl) in enumerate(series):
        yy = ly + 47 - idx * 12.2
        c.set_stroke(*col, lw); c.set_dash(dash); c.line(lx + 5, yy, lx + 20, yy)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx + 24, yy - 2.3, lbl, size=6.3, bold=(idx == 1))

    c.set_dash(""); c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) Length Scaling & CISS Magnitude Paradox", size=9.0, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "dsDNA Duplex Length N_bp (base pairs)", size=8.0, align="center")
    c.text(x0 - 34, y0 + ph / 2 - 42, "Spin Polarization |P_s| (%)", size=8.0, rotate=90)

    # Panel (b): Substrate-Z Falsification Discriminant (50 bp)
    x2, y2, pw2, ph2 = 392.0, 44.0, 270.0, 194.0
    c.set_fill(0.99, 0.995, 1.0); c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=True, stroke=True)

    z_min, z_max = 0.0, 86.0
    p2_min, p2_max = 0.0, 56.0

    def mx2(zv):
        return x2 + pw2 * (zv - z_min) / (z_max - z_min)

    def my2(pv):
        return y2 + ph2 * (pv - p2_min) / (p2_max - p2_min)

    c.set_stroke(0.84, 0.86, 0.89, 0.5); c.set_dash("2 2")
    for zv in (10, 20, 30, 40, 50, 60, 70, 80):
        gx = mx2(zv); c.line(gx, y2, gx, y2 + ph2)
        c.set_fill(0.15, 0.15, 0.15); c.text(gx, y2 - 12, f"{zv}", size=7.3, align="center")
    for pv in (0, 10, 20, 30, 40, 50):
        gy = my2(pv); c.line(x2, gy, x2 + pw2, gy)
        c.set_fill(0.15, 0.15, 0.15); c.text(x2 - 5, gy - 2.5, f"{pv}%", size=7.3, align="right")

    subs = ciss["substrate_sweep"]
    pts_sub = [(mx2(r["Z"]), my2(abs(r["P_s_50bp_bare2meV_plus_spint"]) * 100.0)) for r in subs]
    c.set_dash(""); c.set_stroke(0.10, 0.21, 0.36, 2.0); c.polyline(pts_sub)

    offsets = {
        "Graphene (C)": (6, 4), "Al": (6, -8), "Cu": (6, -5),
        "Ag": (-26, 6), "Pt": (-34, -8), "Au": (-34, 6),
    }
    for r in subs:
        px, py = mx2(r["Z"]), my2(abs(r["P_s_50bp_bare2meV_plus_spint"]) * 100.0)
        col = (0.18, 0.52, 0.35) if r["Z"] >= 70 else ((0.17, 0.42, 0.69) if r["Z"] >= 40 else (0.77, 0.19, 0.19))
        c.set_fill(*col); c.set_stroke(0.1, 0.1, 0.1, 0.7); c.circle(px, py, 3.6, fill=True, stroke=True)
        dx, dy = offsets[r["substrate"]]
        c.set_fill(*col)
        c.text(px + dx, py + dy, f"{r['substrate'].split()[0]} ({abs(r['P_s_50bp_bare2meV_plus_spint'])*100:.1f}%)", size=6.9, bold=True)

    c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) Falsifiable Substrate-Z Discriminant (50 bp)", size=9.0, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Electrode Atomic Number Z (Relativistic Spinterface)", size=8.0, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 42, "Spin Polarization |P_s| (%)", size=8.0, rotate=90)

    out = OUT_DIR / "fig2_ciss_length_and_spinterface_z.pdf"
    c.save(out)
    print("Wrote", out)


def make_fig3(hop: Dict):
    """Fig 3: Giese (2001) Superexchange -> Hopping Crossover & Co-Arising Rational Purity Law."""
    W, H = 680.0, 272.0
    c = PDFCanvas(W, H)

    # Panel (a): G_tot, G_coh, G_inc vs n_AT (log y)
    x0, y0, pw, ph = 54.0, 44.0, 270.0, 194.0
    n_min, n_max = 0.5, 16.5
    ly_min, ly_max = -12.5, -0.5

    def mx1(nv):
        return x0 + pw * (nv - n_min) / (n_max - n_min)

    def my1(g):
        lg = max(ly_min, min(ly_max, math.log10(max(g, 1e-14))))
        return y0 + ph * (lg - ly_min) / (ly_max - ly_min)

    c.set_fill(0.99, 0.995, 1.0); c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    # Shading: Coherent Superexchange (n <= 3) vs Incoherent A-Hopping (n >= 4)
    c.set_fill(0.91, 0.94, 0.99)
    c.rect(x0 + 0.5, y0 + 0.5, mx1(3.5) - x0 - 0.5, ph - 1.0, fill=True, stroke=False)
    c.set_fill(0.10, 0.28, 0.55)
    c.text(mx1(2.0), y0 + 18, "Coherent", size=6.6, bold=True, align="center")
    c.text(mx1(2.0), y0 + 9, "Tunnel", size=6.6, bold=True, align="center")

    c.set_fill(0.90, 0.97, 0.91)
    c.rect(mx1(3.5), y0 + 0.5, x0 + pw - mx1(3.5) - 0.5, ph - 1.0, fill=True, stroke=False)
    c.set_fill(0.10, 0.42, 0.20)
    c.text(mx1(10.0), y0 + ph - 14, "Incoherent A-Hopping (G ~ N^-1.66)", size=6.9, bold=True, align="center")

    c.set_stroke(0.84, 0.86, 0.89, 0.5); c.set_dash("2 2")
    for nv in (1, 2, 3, 4, 6, 8, 10, 12, 16):
        gx = mx1(nv); c.line(gx, y0, gx, y0 + ph)
        c.set_fill(0.15, 0.15, 0.15); c.text(gx, y0 - 12, f"{nv}", size=7.3, align="center")
    for p in (-12, -9, -6, -3):
        gy = my1(10**p); c.line(x0, gy, x0 + pw, gy)
        c.set_fill(0.15, 0.15, 0.15); c.text(x0 - 5, gy - 2.5, f"10^{p}", size=7.2, align="right")

    rows = hop["bridge_rows"]
    pts_tot = [(mx1(r["n_at"]), my1(r["G_tot"])) for r in rows]
    pts_inc = [(mx1(r["n_at"]), my1(r["G_inc"])) for r in rows]
    pts_coh = [(mx1(r["n_at"]), my1(r["G_coh"])) for r in rows if r["G_coh"] >= 1e-13]

    c.set_stroke(0.77, 0.19, 0.19, 1.7); c.set_dash("4 2"); c.polyline(pts_coh)
    c.set_stroke(0.18, 0.52, 0.35, 1.7); c.set_dash("2 2"); c.polyline(pts_inc)
    c.set_stroke(0.10, 0.21, 0.36, 2.2); c.set_dash(""); c.polyline(pts_tot)
    for px, py in pts_tot:
        c.set_fill(0.10, 0.21, 0.36); c.set_stroke(0.1, 0.1, 0.1, 0.5); c.circle(px, py, 2.8, fill=True, stroke=True)

    # Legend in lower right
    lx, ly = x0 + 124, y0 + 12
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx, ly, 140, 48, fill=True, stroke=True)
    leg = [
        ((0.10, 0.21, 0.36), "",    2.0, "Total G_tot (beta=0.80/A)"),
        ((0.18, 0.52, 0.35), "2 2", 1.7, "Incoherent hopping G_inc"),
        ((0.77, 0.19, 0.19), "4 2", 1.7, "Coherent tunnel G_coh"),
    ]
    for idx, (col, dash, lw, lbl) in enumerate(leg):
        yy = ly + 38 - idx * 13
        c.set_stroke(*col, lw); c.set_dash(dash); c.line(lx + 5, yy, lx + 20, yy)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx + 24, yy - 2.3, lbl, size=6.4, bold=(idx == 0))

    c.set_dash(""); c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) Giese (2001) G-(A:T)_n-GGG Crossover", size=9.0, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Number of A:T Bridge Base Pairs n", size=8.0, align="center")
    c.text(x0 - 36, y0 + ph / 2 - 44, "Dimensionless Conductance G", size=8.0, rotate=90)

    # Panel (b): Co-Arising Rational Purity Law Test f_coh(Gamma_d)
    x2, y2, pw2, ph2 = 392.0, 44.0, 270.0, 194.0
    lx2_min, lx2_max = -0.5, 2.75  # 0.3 to 560 meV
    y2_min, y2_max = -0.04, 1.06

    def mx2(g_meV):
        lg = max(lx2_min, min(lx2_max, math.log10(max(g_meV, 0.3))))
        return x2 + pw2 * (lg - lx2_min) / (lx2_max - lx2_min)

    def my2(fc):
        return y2 + ph2 * (fc - y2_min) / (y2_max - y2_min)

    c.set_fill(0.99, 0.995, 1.0); c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=True, stroke=True)

    c.set_stroke(0.84, 0.86, 0.89, 0.5); c.set_dash("2 2")
    for gv in (1, 3, 10, 30, 100, 300):
        gx = mx2(gv); c.line(gx, y2, gx, y2 + ph2)
        c.set_fill(0.15, 0.15, 0.15); c.text(gx, y2 - 12, f"{gv}", size=7.3, align="center")
    for fv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = my2(fv); c.line(x2, gy, x2 + pw2, gy)
        c.set_fill(0.15, 0.15, 0.15); c.text(x2 - 5, gy - 2.5, f"{fv:.1f}", size=7.3, align="right")

    cs = hop["coherence_scaling"]
    curve = cs["curve"]
    g_p2 = cs["best_gstar_p2_eV"] * 1000.0
    g_pf = cs["best_gstar_free_eV"] * 1000.0
    p_free = cs["best_p_free"]

    g_dense = np.logspace(lx2_min, lx2_max, 180)
    pts_p2 = [(mx2(float(g)), my2(1.0 / (1.0 + (g / g_p2)**2))) for g in g_dense]
    pts_pf = [(mx2(float(g)), my2(1.0 / (1.0 + (g / g_pf)**p_free))) for g in g_dense]

    c.set_stroke(0.10, 0.21, 0.36, 2.0); c.set_dash(""); c.polyline(pts_p2)
    c.set_stroke(0.18, 0.52, 0.35, 1.6); c.set_dash("4 2"); c.polyline(pts_pf)

    c.set_dash("")
    for r in curve[::2]:
        px, py = mx2(r["gamma_deph_eV"] * 1000.0), my2(r["f_coh_exact_negf"])
        c.set_fill(0.77, 0.19, 0.19); c.set_stroke(0.2, 0.05, 0.05, 0.6); c.circle(px, py, 2.8, fill=True, stroke=True)

    lx2, ly2 = x2 + 106, y2 + 130
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx2, ly2, 158, 56, fill=True, stroke=True)
    c.set_fill(0.77, 0.19, 0.19); c.set_stroke(0.2, 0.05, 0.05, 0.6); c.circle(lx2 + 12, ly2 + 45, 2.8, fill=True, stroke=True)
    c.set_fill(0.1, 0.1, 0.1); c.text(lx2 + 22, ly2 + 42.5, "Exact Büttiker-NEGF (G_4)", size=6.5)
    c.set_stroke(0.10, 0.21, 0.36, 2.0); c.line(lx2 + 5, ly2 + 30, lx2 + 19, ly2 + 30)
    c.text(lx2 + 22, ly2 + 27.5, f"p=2 rational (RMSE={cs['rmse_best_p2']:.3f})", size=6.4, bold=True)
    c.set_stroke(0.18, 0.52, 0.35, 1.6); c.set_dash("4 2"); c.line(lx2 + 5, ly2 + 15, lx2 + 19, ly2 + 15)
    c.text(lx2 + 22, ly2 + 12.5, f"p={p_free:.2f} free (RMSE={cs['rmse_best_free']:.3f})", size=6.4)

    c.set_dash(""); c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) Co-Arising Rational Coherence-Purity Test", size=9.0, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Dephasing Strength Gamma_d (meV)", size=8.0, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 44, "Coherent Fraction f_coh", size=8.0, rotate=90)

    out = OUT_DIR / "fig3_giese_superexchange_hopping_crossover.pdf"
    c.save(out)
    print("Wrote", out)


def make_fig4(prot: Dict):
    """Fig 4: Open-Quantum G-C Proton Tunneling Arrhenius/KIE & Femtosecond Purity Collapse."""
    W, H = 680.0, 272.0
    c = PDFCanvas(W, H)

    # Panel (a): Arrhenius plot log10(k_f) vs 1000/T (Quantum H, Quantum D, Classical H)
    x0, y0, pw, ph = 54.0, 44.0, 270.0, 194.0
    invt_min, invt_max = 2.1, 6.8  # 450 K -> 150 K
    lk_min, lk_max = -6.5, 10.0

    def mx1(invt):
        return x0 + pw * (invt - invt_min) / (invt_max - invt_min)

    def my1(k):
        lk = max(lk_min, min(lk_max, math.log10(max(k, 1e-8))))
        return y0 + ph * (lk - lk_min) / (lk_max - lk_min)

    c.set_fill(0.99, 0.995, 1.0); c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    # 300 K vertical marker
    c.set_stroke(0.18, 0.52, 0.35, 1.1); c.set_dash("3 2")
    c.line(mx1(1000.0 / 300.0), y0, mx1(1000.0 / 300.0), y0 + ph)
    c.set_fill(0.10, 0.42, 0.20)
    c.text(mx1(1000.0 / 300.0) + 3, y0 + 10, "300 K (4600x Q/cl)", size=6.5, bold=True)

    c.set_stroke(0.84, 0.86, 0.89, 0.5); c.set_dash("2 2")
    for iv in (2.5, 3.33, 4.0, 5.0, 6.0):
        gx = mx1(iv); c.line(gx, y0, gx, y0 + ph)
        c.set_fill(0.15, 0.15, 0.15); c.text(gx, y0 - 12, f"{iv:.1f}", size=7.2, align="center")
    for p in (-6, -3, 0, 3, 6, 9):
        gy = my1(10**p); c.line(x0, gy, x0 + pw, gy)
        c.set_fill(0.15, 0.15, 0.15); c.text(x0 - 5, gy - 2.5, f"10^{p}", size=7.1, align="right")

    ts = prot["temp_sweep"]
    pts_qh = [(mx1(1000.0 / r["T_K"]), my1(r["k_f_Q_H"])) for r in ts]
    pts_qd = [(mx1(1000.0 / r["T_K"]), my1(r["k_f_Q_D"])) for r in ts]
    pts_cl = [(mx1(1000.0 / r["T_K"]), my1(r["k_f_cl_H"])) for r in ts]

    c.set_stroke(0.10, 0.21, 0.36, 2.2); c.set_dash(""); c.polyline(pts_qh)
    c.set_stroke(0.50, 0.35, 0.84, 1.8); c.set_dash("4 2"); c.polyline(pts_qd)
    c.set_stroke(0.77, 0.19, 0.19, 1.7); c.set_dash("2 2"); c.polyline(pts_cl)
    c.set_dash("")
    for px, py in pts_qh:
        c.set_fill(0.10, 0.21, 0.36); c.set_stroke(0.1, 0.1, 0.1, 0.4); c.circle(px, py, 2.5, fill=True, stroke=True)

    # Legend in lower left
    lx, ly = x0 + 6, y0 + 28
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx, ly, 128, 48, fill=True, stroke=True)
    for idx, (col, dash, lw, lbl) in enumerate([
        ((0.10, 0.21, 0.36), "",    2.0, "Quantum H (Open Bath)"),
        ((0.50, 0.35, 0.84), "4 2", 1.8, "Quantum D (KIE=253x)"),
        ((0.77, 0.19, 0.19), "2 2", 1.7, "Classical Arrhenius H"),
    ]):
        yy = ly + 38 - idx * 13
        c.set_stroke(*col, lw); c.set_dash(dash); c.line(lx + 5, yy, lx + 19, yy)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx + 23, yy - 2.3, lbl, size=6.3, bold=(idx == 0))

    c.set_dash(""); c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) G-C Proton Tunneling vs. Classical Arrhenius", size=9.0, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Inverse Temperature 1000 / T (K^-1)", size=8.0, align="center")
    c.text(x0 - 36, y0 + ph / 2 - 42, "Forward Rate k_f (s^-1)", size=8.0, rotate=90)

    # Panel (b): Femtosecond Purity Collapse Tr(rho^2(t)) & Coherence Decay at 300 K
    x2, y2, pw2, ph2 = 392.0, 44.0, 270.0, 194.0
    lt_min, lt_max = -15.0, -9.0  # 1 fs -> 1 ns
    y2_min, y2_max = -0.04, 1.06

    def mx2(ts_val):
        lt = max(lt_min, min(lt_max, math.log10(max(ts_val, 1e-15))))
        return x2 + pw2 * (lt - lt_min) / (lt_max - lt_min)

    def my2(v):
        return y2 + ph2 * (v - y2_min) / (y2_max - y2_min)

    c.set_fill(0.99, 0.995, 1.0); c.set_stroke(0.2, 0.2, 0.2, 0.9)
    c.rect(x2, y2, pw2, ph2, fill=True, stroke=True)

    # Sub-100 fs decoherence zone shading
    c.set_fill(1.0, 0.94, 0.94)
    c.rect(x2 + 0.5, y2 + 0.5, mx2(1e-13) - x2 - 0.5, ph2 - 1.0, fill=True, stroke=False)
    c.set_fill(0.68, 0.14, 0.14)
    c.text(mx2(1e-14), y2 + 12, "Decoherence (<100 fs)", size=6.5, bold=True, align="center")

    c.set_stroke(0.84, 0.86, 0.89, 0.5); c.set_dash("2 2")
    for lp, lbl in ((-15, "1 fs"), (-14, "10 fs"), (-13, "100 fs"), (-12, "1 ps"), (-11, "10 ps"), (-10, "100 ps"), (-9, "1 ns")):
        gx = mx2(10**lp); c.line(gx, y2, gx, y2 + ph2)
        c.set_fill(0.15, 0.15, 0.15); c.text(gx, y2 - 12, lbl, size=6.8, align="center")
    for fv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = my2(fv); c.line(x2, gy, x2 + pw2, gy)
        c.set_fill(0.15, 0.15, 0.15); c.text(x2 - 5, gy - 2.5, f"{fv:.1f}", size=7.2, align="right")

    psim = prot["purity_sim"]
    t_arr = psim["t_s"][1:]
    pur = psim["purity"][1:]
    coh = psim["coherence_l1"][1:]
    ptaut = psim["P_taut_t"][1:]

    pts_pur = [(mx2(t), my2(v)) for t, v in zip(t_arr, pur) if t <= 1e-9]
    pts_coh = [(mx2(t), my2(v)) for t, v in zip(t_arr, coh) if t <= 1e-9]
    pts_pt = [(mx2(t), my2(v)) for t, v in zip(t_arr, ptaut) if t <= 1e-9]

    c.set_stroke(0.10, 0.21, 0.36, 2.2); c.set_dash(""); c.polyline(pts_pur)
    c.set_stroke(0.77, 0.19, 0.19, 1.8); c.set_dash("4 2"); c.polyline(pts_coh)
    c.set_stroke(0.18, 0.52, 0.35, 1.7); c.set_dash("2 2"); c.polyline(pts_pt)

    # Legend in middle right
    lx2, ly2 = x2 + 126, y2 + 54
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx2, ly2, 138, 48, fill=True, stroke=True)
    for idx, (col, dash, lw, lbl) in enumerate([
        ((0.10, 0.21, 0.36), "",    2.0, "Purity Tr(rho^2(t))"),
        ((0.77, 0.19, 0.19), "4 2", 1.8, f"Coherence (tau={psim['tau_decohere_fs']:.1f} fs)"),
        ((0.18, 0.52, 0.35), "2 2", 1.7, "Tautomer Pop. P_taut(t)"),
    ]):
        yy = ly2 + 38 - idx * 13
        c.set_stroke(*col, lw); c.set_dash(dash); c.line(lx2 + 5, yy, lx2 + 19, yy)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx2 + 23, yy - 2.3, lbl, size=6.3, bold=(idx == 0))

    c.set_dash(""); c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) 300 K Purity Collapse & Thermal Relaxation", size=9.0, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Elapsed Time t (fs -> ns, logarithmic)", size=8.0, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 42, "Purity / Coherence / Pop.", size=8.0, rotate=90)

    out = OUT_DIR / "fig4_gc_proton_tunneling_and_purity.pdf"
    c.save(out)
    print("Wrote", out)


def make_fig5(bio: Dict):
    """Fig 5: CISS DNA Biosensor 2D (log10 G, |P_s|) Cloud & Contact-Noise SNR Discriminability."""
    W, H = 680.0, 276.0
    c = PDFCanvas(W, H)

    # Panel (a): 2D Monte Carlo Break-Junction Cloud (log10 G_tot vs |P_s|%)
    x0, y0, pw, ph = 52.0, 44.0, 274.0, 196.0
    gx_min, gx_max = -1.60, 0.25
    py_min, py_max = 0.0, 8.8

    def sx(g: float) -> float:
        return x0 + pw * (g - gx_min) / (gx_max - gx_min)

    def sy(p: float) -> float:
        return y0 + ph * (p - py_min) / (py_max - py_min)

    # Gridlines
    c.set_stroke(0.90, 0.90, 0.90, 0.5)
    for xv in [-1.5, -1.0, -0.5, 0.0]:
        c.line(sx(xv), y0, sx(xv), y0 + ph)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(sx(xv), y0 - 12, f"{xv:.1f}", size=7.2, align="center")
    for yv in [0, 2, 4, 6, 8]:
        c.line(x0, sy(yv), x0 + pw, sy(yv))
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x0 - 5, sy(yv) - 2.5, f"{yv}%", size=7.2, align="right")

    # Scatter clouds (60 junctions each)
    cloud_styles = [
        ("WT_canonical",     (0.10, 0.21, 0.36), "WT (canonical G:C)"),
        ("SNP_G:T_wobble",   (0.85, 0.48, 0.05), "G:T wobble SNP (8.1x SNR)"),
        ("5mC:G_single",     (0.14, 0.56, 0.36), "5mC:G epigen. (24.5x SNR)"),
        ("8oxoG:C_lesion",   (0.54, 0.20, 0.62), "8-oxo-G:C lesion"),
        ("SNP_C:C_mismatch", (0.77, 0.19, 0.19), "C:C severe mismatch"),
    ]
    scat = bio["mc_scatter"]
    for key, col, _ in cloud_styles:
        xs = scat[key]["log10_G"]
        ys = scat[key]["abs_Ps_pct"]
        c.set_fill(*col)
        c.set_stroke(*col, 0.4)
        for gv, pv in zip(xs[:65], ys[:65]):
            if gx_min <= gv <= gx_max and py_min <= pv <= py_max:
                c.circle(sx(gv), sy(pv), 1.85, fill=True, stroke=False)

    # Highlight stealth overlap bracket along conductance axis vs vertical spin separation
    bmap = {r["name"]: r for r in bio["biomarkers"]}
    wt_g = bmap["WT_canonical"]["mc_log10G_mean"]
    wt_p = abs(bmap["WT_canonical"]["mc_Ps_pct_mean"])
    mc_p = abs(bmap["5mC:G_single"]["mc_Ps_pct_mean"])
    c.set_stroke(0.12, 0.12, 0.12, 1.0); c.set_dash("3 2")
    c.line(sx(wt_g), sy(mc_p), sx(wt_g), sy(wt_p))
    c.set_dash("")
    c.set_fill(0.12, 0.45, 0.28)
    c.text(sx(wt_g) - 6, sy(0.5 * (wt_p + mc_p)) - 2, "Stealth G:T & 5mC:", size=6.3, bold=True, align="right")
    c.text(sx(wt_g) - 6, sy(0.5 * (wt_p + mc_p)) - 10, "overlap in G, split in P_s!", size=6.1, align="right")

    # Legend top-left inside panel (a)
    lx, ly = x0 + 5, y0 + ph - 74
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx, ly, 134, 69, fill=True, stroke=True)
    for idx, (_, col, lbl) in enumerate(cloud_styles):
        yy = ly + 60 - idx * 12.5
        c.set_fill(*col); c.circle(lx + 8, yy + 1.5, 2.4, fill=True, stroke=False)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx + 15, yy - 1.0, lbl, size=6.1, bold=(idx in (0, 2)))

    c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) 2D Break-Junction Cloud (N=200, sigma_lnG=0.5)", size=8.6, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Log Conductance log10(G_tot) [G_0]", size=7.8, align="center")
    c.text(x0 - 36, y0 + ph / 2 - 42, "Spin Polarization |P_s| (%)", size=7.8, rotate=90)

    # Panel (b): Grouped Bar Chart of Discriminability d'_G vs d'_P vs d'_2D
    x2, y2, pw2, ph2 = 384.0, 44.0, 276.0, 196.0
    d_max = 9.2

    def sy2(v: float) -> float:
        return y2 + ph2 * min(v, d_max) / d_max

    c.set_stroke(0.90, 0.90, 0.90, 0.5)
    for yv in [0, 2, 4, 6, 8]:
        c.line(x2, sy2(yv), x2 + pw2, sy2(yv))
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x2 - 5, sy2(yv) - 2.5, f"{yv}", size=7.2, align="right")

    # Detection threshold line d' = 2.0
    c.set_stroke(0.45, 0.45, 0.45, 0.9); c.set_dash("3 2")
    c.line(x2, sy2(2.0), x2 + pw2, sy2(2.0))
    c.set_dash("")
    c.set_fill(0.35, 0.35, 0.35)
    c.text(x2 + 4, sy2(2.0) + 3.0, "d' = 2 detection threshold", size=6.0)

    bar_items = [
        ("5mC:G_single",     "5mC (1x)"),
        ("SNP_G:T_wobble",   "G:T SNP"),
        ("SNP_A:C_mismatch", "A:C SNP"),
        ("8oxoG:C_lesion",   "8-oxo-G"),
        ("SNP_C:C_mismatch", "C:C SNP"),
        ("Abasic_AP:C_control", "Abasic"),
    ]
    n_grp = len(bar_items)
    grp_w = pw2 / n_grp
    bw = 9.5

    for idx, (key, short_lbl) in enumerate(bar_items):
        r = bmap[key]
        cx = x2 + (idx + 0.5) * grp_w
        vals = [
            (r["d_prime_G"],        (0.68, 0.72, 0.78)),  # Conductance only (cool gray)
            (r["d_prime_P"],        (0.10, 0.46, 0.68)),  # Spin P_s only (blue)
            (r["d_prime_2D_joint"], (0.10, 0.21, 0.36)),  # Joint 2D (deep navy)
        ]
        for j, (val, col) in enumerate(vals):
            bx = cx + (j - 1.5) * (bw + 1.2)
            bh = sy2(val) - y2
            c.set_fill(*col); c.set_stroke(0.2, 0.2, 0.2, 0.5)
            c.rect(bx, y2, bw, max(bh, 1.0), fill=True, stroke=True)

        # Annotate SNR gain above stealth targets
        if key in ("5mC:G_single", "SNP_G:T_wobble"):
            gain = r["snr_gain_P_over_G"]
            top_y = sy2(r["d_prime_2D_joint"]) + 4
            c.set_fill(0.12, 0.48, 0.30)
            c.text(cx, top_y, f"{gain:.1f}x", size=7.0, bold=True, align="center")

        c.set_fill(0.12, 0.12, 0.12)
        c.text(cx, y2 - 12, short_lbl, size=6.7, bold=(key in ("5mC:G_single", "SNP_G:T_wobble")), align="center")

    # Legend top-left inside panel (b)
    lx2, ly2 = x2 + 6, y2 + ph2 - 58
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx2, ly2, 138, 52, fill=True, stroke=True)
    for idx, (col, lbl) in enumerate([
        ((0.68, 0.72, 0.78), "Conductance only (d'_G)"),
        ((0.10, 0.46, 0.68), "Spin CISS only (d'_P)"),
        ((0.10, 0.21, 0.36), "Joint 2D (log G, P_s) d'_2D"),
    ]):
        yy = ly2 + 39 - idx * 14
        c.set_fill(*col); c.set_stroke(0.2, 0.2, 0.2, 0.5)
        c.rect(lx2 + 6, yy - 2.5, 10, 7, fill=True, stroke=True)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx2 + 20, yy - 1.5, lbl, size=6.2, bold=(idx == 1))

    # Compact sign-reversal note box
    c.set_fill(0.97, 0.96, 1.0); c.set_stroke(0.54, 0.20, 0.62, 0.7)
    c.rect(x2 + 6, y2 + ph2 - 96, 138, 33, fill=True, stroke=True)
    c.set_fill(0.35, 0.10, 0.45)
    c.text(x2 + 11, y2 + ph2 - 74, "Gate E=0.05 eV Sign Reversal:", size=6.0, bold=True)
    c.text(x2 + 11, y2 + ph2 - 84, "C:C: dG=-85%, d|P_s|=-42%", size=5.9)
    c.text(x2 + 11, y2 + ph2 - 92, "8-oxoG: dG=-84%, d|P_s|=+81%", size=5.9, bold=True)

    c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) Contact-Noise-Limited SNR (d'_G vs d'_P vs d'_2D)", size=8.6, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Cancer Mutation / Epigenetic Biomarker Class", size=7.8, align="center")
    c.text(x2 - 30, y2 + ph2 / 2 - 44, "Discriminability SNR (Cohen d')", size=7.8, rotate=90)

    out = OUT_DIR / "fig5_ciss_dna_biosensor_contrast.pdf"
    c.save(out)
    print("Wrote", out)


def make_fig6(hot: Dict):
    """Fig 6: 2D Asynchronous Double-Proton MEP vs 1D Sync & Polymerase Electric Field Hotspot Switch."""
    W, H = 680.0, 276.0
    c = PDFCanvas(W, H)

    # Panel (a): 2D Asynchronous MEP vs 1D Synchronous Slice along s = (q1 + q2)/2
    x0, y0, pw, ph = 52.0, 44.0, 274.0, 196.0
    s_min, s_max = -0.46, 0.46
    v_min, v_max = 0.0, 0.88

    def sx(sv: float) -> float:
        return x0 + pw * (sv - s_min) / (s_max - s_min)

    def sy(vv: float) -> float:
        return y0 + ph * (vv - v_min) / (v_max - v_min)

    c.set_stroke(0.90, 0.90, 0.90, 0.5)
    for xv in [-0.4, -0.2, 0.0, 0.2, 0.4]:
        c.line(sx(xv), y0, sx(xv), y0 + ph)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(sx(xv), y0 - 12, f"{xv:+.1f}", size=7.2, align="center")
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8]:
        c.line(x0, sy(yv), x0 + pw, sy(yv))
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x0 - 5, sy(yv) - 2.5, f"{yv:.1f}", size=7.2, align="right")

    meps = hot["mep_profiles"]
    wt_mep = meps["GC_bare_F0"]
    neg_mep = meps["GC_Fneg2.5_MgN7"]
    pos_mep = meps["5mC_G_Fpos2.5_pol"]

    # 1D synchronous diagonal (high hilltop ~0.72 eV)
    pts_sync = [(sx(s), sy(min(v, v_max))) for s, v in zip(wt_mep["s_A"], wt_mep["V_sync_eV"])]
    c.set_stroke(0.55, 0.55, 0.55, 1.5); c.set_dash("3 2"); c.polyline(pts_sync)

    # Mg2+@N7 suppressing field F = -2.5 V/nm
    pts_neg = [(sx(s), sy(min(v, v_max))) for s, v in zip(neg_mep["s_A"], neg_mep["V_async_eV"])]
    c.set_stroke(0.18, 0.46, 0.72, 1.7); c.set_dash("5 2"); c.polyline(pts_neg)

    # Bare G-C 2D asynchronous MEP
    pts_wt = [(sx(s), sy(min(v, v_max))) for s, v in zip(wt_mep["s_A"], wt_mep["V_async_eV"])]
    c.set_stroke(0.10, 0.21, 0.36, 2.1); c.set_dash(""); c.polyline(pts_wt)

    # Synergistic cancer hotspot 5mC-G + F = +2.5 V/nm
    pts_pos = [(sx(s), sy(min(v, v_max))) for s, v in zip(pos_mep["s_A"], pos_mep["V_async_eV"])]
    c.set_stroke(0.77, 0.19, 0.19, 2.2); c.set_dash(""); c.polyline(pts_pos)

    # Well labels
    c.set_fill(0.15, 0.15, 0.15)
    c.text(sx(-0.36), sy(0.05), "G-C", size=7.2, bold=True, align="center")
    c.text(sx(+0.36), sy(0.05), "G*-C*", size=7.2, bold=True, align="center")

    # Legend top-right inside panel (a)
    lx, ly = x0 + 114, y0 + ph - 66
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx, ly, 155, 61, fill=True, stroke=True)
    for idx, (col, dash, lw, lbl) in enumerate([
        ((0.55, 0.55, 0.55), "3 2", 1.5, "1D Sync (q1=q2, 0.78 eV)"),
        ((0.18, 0.46, 0.72), "5 2", 1.7, "G-C + Mg2+@N7 (-2.5 V/nm)"),
        ((0.10, 0.21, 0.36), "",    2.1, "Bare 2D Async G-C (0.58 eV)"),
        ((0.77, 0.19, 0.19), "",    2.2, "5mC-G + Pol (+2.5 V/nm, 0.43 eV)"),
    ]):
        yy = ly + 50 - idx * 13.5
        c.set_stroke(*col, lw); c.set_dash(dash); c.line(lx + 5, yy, lx + 19, yy)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx + 23, yy - 2.3, lbl, size=5.9, bold=(idx == 3))

    c.set_dash(""); c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x0, y0, pw, ph, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x0 + pw / 2, y0 + ph + 10, "(a) 2D Asynchronous MEP vs 1D Synchronous Barrier", size=8.6, bold=True, align="center")
    c.text(x0 + pw / 2, y0 - 27, "Collective Reaction Coordinate s = (q1 + q2)/2 (A)", size=7.8, align="center")
    c.text(x0 - 34, y0 + ph / 2 - 42, "Minimum Energy V_MEP (eV)", size=7.8, rotate=90)

    # Panel (b): Polymerase Electric Field Polarity Sweep (log10 k_f vs F in V/nm)
    x2, y2, pw2, ph2 = 386.0, 44.0, 274.0, 196.0
    f_min, f_max = -3.2, 3.7
    lk_min, lk_max = 4.8, 10.2

    def sx2(fv: float) -> float:
        return x2 + pw2 * (fv - f_min) / (f_max - f_min)

    def sy2(lk: float) -> float:
        return y2 + ph2 * (lk - lk_min) / (lk_max - lk_min)

    # Shaded polymerase active-site field band (+1.5 to +3.5 V/nm)
    c.set_fill(1.0, 0.94, 0.94); c.set_stroke(1.0, 0.94, 0.94, 0.0)
    c.rect(sx2(1.5), y2, sx2(3.5) - sx2(1.5), ph2, fill=True, stroke=False)
    # Shaded suppressing Mg2+@N7 field band (-3.0 to -1.5 V/nm)
    c.set_fill(0.93, 0.96, 1.0); c.set_stroke(0.93, 0.96, 1.0, 0.0)
    c.rect(sx2(-3.0), y2, sx2(-1.5) - sx2(-3.0), ph2, fill=True, stroke=False)

    c.set_stroke(0.88, 0.88, 0.88, 0.5)
    for fv in [-3, -2, -1, 0, 1, 2, 3]:
        c.line(sx2(fv), y2, sx2(fv), y2 + ph2)
        c.set_fill(0.15, 0.15, 0.15)
        c.text(sx2(fv), y2 - 12, f"{fv:+d}" if fv != 0 else "0", size=7.2, align="center")
    for lkv in [5, 6, 7, 8, 9, 10]:
        c.line(x2, sy2(lkv), x2 + pw2, sy2(lkv))
        c.set_fill(0.15, 0.15, 0.15)
        c.text(x2 - 5, sy2(lkv) - 2.5, f"1e{lkv}", size=7.0, align="right")

    # Zero-field vertical dashed line
    c.set_stroke(0.45, 0.45, 0.45, 0.8); c.set_dash("2 2")
    c.line(sx2(0.0), y2, sx2(0.0), y2 + ph2)
    c.set_dash("")

    fsw = hot["field_sweep"]
    pts_gc = [(sx2(r["field_V_nm"]), sy2(math.log10(max(r["GC_k_f_s"], 1e4)))) for r in fsw]
    pts_5m = [(sx2(r["field_V_nm"]), sy2(math.log10(max(r["5mC_k_f_s"], 1e4)))) for r in fsw]
    pts_5d = [
        (sx2(r["field_V_nm"]), sy2(math.log10(max(r["5mC_k_f_s"] / max(r["5mC_KIE_H_over_D"], 1e-6), 1e4))))
        for r in fsw
    ]

    c.set_stroke(0.10, 0.21, 0.36, 2.0); c.set_dash(""); c.polyline(pts_gc)
    for px, py in pts_gc:
        c.set_fill(0.10, 0.21, 0.36); c.circle(px, py, 2.2, fill=True, stroke=False)

    c.set_stroke(0.77, 0.19, 0.19, 2.1); c.set_dash(""); c.polyline(pts_5m)
    for px, py in pts_5m:
        c.set_fill(0.77, 0.19, 0.19); c.circle(px, py, 2.4, fill=True, stroke=False)

    c.set_stroke(0.54, 0.20, 0.62, 1.7); c.set_dash("4 2"); c.polyline(pts_5d)

    # Highlight 8-oxo-G + Pol and Acidic + Pol markers at F = +2.5 V/nm
    hmap = {r["label"]: r for r in hot["hotspot_rows"]}
    ox_y = sy2(math.log10(hmap["8oxoG_C_Fpos2.5_pol"]["k_f_taut_s"]))
    c.set_fill(0.85, 0.48, 0.05); c.set_stroke(0.1, 0.1, 0.1, 0.6)
    c.rect(sx2(2.5) - 3.2, ox_y - 3.2, 6.4, 6.4, fill=True, stroke=True)

    c.set_fill(0.65, 0.12, 0.12)
    c.text(sx2(2.5), y2 + ph2 - 12, "Pol Active Site", size=6.2, bold=True, align="center")
    c.text(sx2(2.5), y2 + ph2 - 20, "(+1.5..+3.5 V/nm)", size=5.7, align="center")
    c.set_fill(0.14, 0.36, 0.60)
    c.text(sx2(-2.25), y2 + 12, "Mg2+@N7", size=6.1, bold=True, align="center")
    c.text(sx2(-2.25), y2 + 4, "(suppressed)", size=5.6, align="center")

    # Legend top-left inside panel (b)
    lx2, ly2 = x2 + 6, y2 + ph2 - 64
    c.set_fill(1.0, 1.0, 1.0); c.set_stroke(0.7, 0.7, 0.7, 0.7)
    c.rect(lx2, ly2, 146, 58, fill=True, stroke=True)
    for idx, (col, dash, lw, lbl) in enumerate([
        ((0.77, 0.19, 0.19), "",    2.1, "5mC-G (H, 1433x at +2.5)"),
        ((0.54, 0.20, 0.62), "4 2", 1.7, "5mC-G (D2O quench)"),
        ((0.10, 0.21, 0.36), "",    2.0, "Canonical G-C (H)"),
        ((0.85, 0.48, 0.05), "",    0.0, "8-oxo-G + Pol (4538x, sq.)"),
    ]):
        yy = ly2 + 47 - idx * 13
        if lw > 0:
            c.set_stroke(*col, lw); c.set_dash(dash); c.line(lx2 + 5, yy, lx2 + 19, yy)
        else:
            c.set_fill(*col); c.set_stroke(0.1, 0.1, 0.1, 0.6); c.rect(lx2 + 9, yy - 2.5, 5, 5, fill=True, stroke=True)
        c.set_fill(0.1, 0.1, 0.1); c.text(lx2 + 23, yy - 2.3, lbl, size=5.9, bold=(idx == 0))

    c.set_dash(""); c.set_stroke(0.2, 0.2, 0.2, 0.9); c.rect(x2, y2, pw2, ph2, fill=False, stroke=True)
    c.set_fill(0.05, 0.05, 0.05)
    c.text(x2 + pw2 / 2, y2 + ph2 + 10, "(b) Polymerase Field Polarity Switch (310 K)", size=8.6, bold=True, align="center")
    c.text(x2 + pw2 / 2, y2 - 27, "Active-Site Electric Field F along G -> C (V/nm)", size=7.8, align="center")
    c.text(x2 - 36, y2 + ph2 / 2 - 44, "2D Forward Rate k_f (s^-1)", size=7.8, rotate=90)

    out = OUT_DIR / "fig6_2d_proton_hotspots_polymerase_field.pdf"
    c.save(out)
    print("Wrote", out)


if __name__ == "__main__":
    ciss = json.loads((RES_DIR / "ciss_dsdna_audit.json").read_text(encoding="utf-8"))
    hop = json.loads((RES_DIR / "dna_hopping_audit.json").read_text(encoding="utf-8"))
    prot = json.loads((RES_DIR / "gc_proton_audit.json").read_text(encoding="utf-8"))
    bio = json.loads((RES_DIR / "dna_ciss_biosensor_audit.json").read_text(encoding="utf-8"))
    hot = json.loads((RES_DIR / "gc_2d_hotspot_audit.json").read_text(encoding="utf-8"))
    make_fig1(ciss)
    make_fig2(ciss)
    make_fig3(hop)
    make_fig4(prot)
    make_fig5(bio)
    make_fig6(hot)
    print("All 6 Paper XIII vector PDF figures generated cleanly.")
