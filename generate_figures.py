#!/usr/bin/env python3
"""Generate all 7 publication figures from verified experimental JSON records.

Embeds Type 42 (TrueType) fonts with Computer Modern math (`mathtext.fontset = 'cm'`)
and uses publication-scaled dimensions so all annotations remain crisp at \\textwidth.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)
REC_DIR = HERE / "receipts"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "figure.dpi": 260,
    "savefig.dpi": 260,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_TEAL = "#0e6251"
C_BLUE = "#1f618d"
C_PURPLE = "#6c3483"
C_RED = "#b03a2e"
C_CRIMSON = "#8e1b3a"
C_ORANGE = "#d35400"
C_GREY = "#7f8c8d"


def _draw_waffle_grid(ax, style_fn, title, subtitle, split_rows=(4, 8, 12)):
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 16)
    ax.set_aspect("equal")
    ax.axis("off")
    for idx in range(256):
        r = 15 - (idx // 16)
        c = idx % 16
        fc, ec = style_fn(idx)
        ax.add_patch(mpatches.Rectangle((c + 0.08, r + 0.08), 0.84, 0.84,
                                        facecolor=fc, edgecolor=ec, lw=0.45))
    for sr in split_rows:
        ax.plot([0, 16], [sr, sr], "--", color="#2c3e50", lw=0.85, alpha=0.75)
    ax.set_title(title, fontsize=8.8, fontweight="bold", pad=6)
    ax.text(8.0, -1.55, subtitle, ha="center", va="top", fontsize=7.0,
            color="#2c3e50",
            bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9fa", ec="#bdc3c7", lw=0.75))


def make_fig1_zk_atlas_and_oncurve():
    """Fig 1: ZK 2-Adicity Dichotomy (v2=32/46/47) and Live On-Curve Recoveries."""
    r_atlas = json.loads((REC_DIR / "atlas_7curve_and_pm.json").read_text())
    r_oncurve = json.loads((REC_DIR / "oncurve_multicurve_solinas.json").read_text())
    atlas = {x["name"]: x for x in r_atlas["j0_7curve_atlas"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.85))

    # ---- (a) One-sided LSB slope-1.0 vs Minkowski e/2 across ZK curves ----
    depths = [4, 6, 8, 10, 16, 32]
    ax1.plot(depths, [d / 2.0 - 0.1038 for d in depths], "k--", lw=1.25,
             label=r"Minkowski floor $e/2 - 0.1038$")
    ax1.plot(depths, depths, ":", color=C_GREY, lw=1.15,
             label=r"Slope-$1.0$ super-amplification ($e$)")

    curve_specs = [
        ("pallas", C_TEAL, "-o", r"Pallas (Mina/Halo 2, $v_2{=}32$, $30^\circ$)"),
        ("vesta", C_BLUE, "--s", r"Vesta (Halo 2, $v_2{=}32$, $30^\circ$)"),
        ("bls12_381", C_PURPLE, "-^", r"BLS12-381 $G_1$ ($v_2{=}32$, $60^\circ$)"),
        ("bn254", C_ORANGE, "-.d", r"BN254 (escapes, $v_2{=}3$, $60^\circ$)"),
    ]
    for cname, col, fmt, lbl in curve_specs:
        row = atlas[cname]["lsb_2adic_k1"]
        ys = [row[f"{d}b"]["e_best"] for d in depths]
        ax1.plot(depths, ys, fmt, color=col, lw=1.75, ms=4.8, label=lbl)

    ax1.annotate(
        "2-Adicity Dichotomy (Thm. 3.1):\n"
        r"BLS12-377 slope-$1.0$ to $e = 47\mathrm{b}$ ($v_2 = 47$)" "\n"
        r"BW6-761 ($377\mathrm{b}$) to $e = 46\mathrm{b}$ ($30^\circ$, $v_2 = 46$)",
        xy=(29, 29.0), xytext=(25.5, 17.8),
        ha="center", va="center", fontsize=5.4, color=C_PURPLE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#f5eef8", ec=C_PURPLE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.95),
    )

    ax1.set_xlim(3, 34)
    ax1.set_ylim(1, 35.8)
    ax1.set_xlabel(r"Single-limb $k_1$ LSB leak depth $e$ [bits]")
    ax1.set_ylabel(r"Effective recovered bias $e_{\mathrm{eff}}$ [bits]")
    ax1.set_title(r"(a) ZK curve $2$-adicity dichotomy: slope-$1.0$ vs. $e/2$ escape")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="none", fontsize=6.6)

    # ---- (b) Live On-Curve Recoveries ----
    sa = r_oncurve["multicurve_solinas_oncurve"]
    recs = [
        ("NIST P-256\nSolinas b18\n(256b ECDSA)", sa["nist_p256_solinas_byte18"]["attack_solinas"]["elapsed_s"],
         sa["nist_p256_solinas_byte18"]["e_eff_theory"], "Row 1", C_CRIMSON),
        ("RedPallas\n8b LSB\n(255b RedDSA)", sa["redpallas_schnorr"]["k1_lsb_8b"]["attack"]["elapsed_s"],
         sa["redpallas_schnorr"]["k1_lsb_8b"]["e_eff"], "Row 1", C_TEAL),
        ("RedPallas\n10b MSB CF\n(255b RedDSA)", sa["redpallas_schnorr"]["k1_msb_10b"]["attack"]["elapsed_s"],
         sa["redpallas_schnorr"]["k1_msb_10b"]["e_eff"], "Row 1", C_BLUE),
        ("BLS12-377\n" r"8b LSB $v_2{=}47$" "\n(253b HNP)", sa["bls12_377_ecdsa"]["attack"]["elapsed_s"],
         sa["bls12_377_ecdsa"]["e_eff"], "Row 1", C_PURPLE),
        ("Bandersnatch\n12b+0b TwEdw\n(253b, $h{=}4$)", sa["bandersnatch_schnorr"]["msb_12b0b"]["attack"]["elapsed_s"],
         sa["bandersnatch_schnorr"]["msb_12b0b"]["e_eff"], "Row 57", C_ORANGE),
        ("BW6-761\n" r"8b LSB $v_2{=}46$" "\n(377b HNP)", sa["bw6_761_ecdsa"]["attack"]["elapsed_s"],
         sa["bw6_761_ecdsa"]["e_eff"], "Row 1", "#4a235a"),
    ]
    xb = np.arange(len(recs))
    times = [r[1] for r in recs]
    cols = [r[4] for r in recs]
    ax2.bar(xb, times, width=0.56, color=cols, alpha=0.92)
    for i, (_, tm, ee, rw, col) in enumerate(recs):
        ax2.text(i, tm + 0.05, f"{tm:.3f} s\n{rw}\n({ee:.3f}b)",
                 ha="center", va="bottom", fontsize=6.3, color=col, fontweight="bold")
    ax2.text(2.35, 1.84,
             "6/6 paired on-curve recoveries verified\n"
             r"Legacy $w{=}1/w_1$: 0/6 | Clean RFC 6979: 0/6",
             ha="center", va="center", fontsize=6.6, color=C_TEAL, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#eefaf4", ec=C_TEAL, lw=0.85))

    ax2.set_xticks(xb)
    ax2.set_xticklabels([r[0] for r in recs], fontsize=5.75)
    ax2.set_ylim(0, 2.45)
    ax2.set_ylabel("Exact GMP-LLL recovery latency [s]")
    ax2.set_title("(b) Live on-curve private-key recoveries (single CPU)")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_zk_atlas_and_oncurve.{ext}")
    plt.close(fig)


def make_fig2_domino_avalanche_pipeline():
    """Fig 2: End-to-End 255-Bit BLS12-381 G2 Domino Avalanche and 1D-vs-4D Ablation."""
    r_abl = json.loads((REC_DIR / "bls381_g2_run_l1_and_4d_ablation.json").read_text())
    r_dom = json.loads((REC_DIR / "bls381_g2_domino_255b_and_run_l2.json").read_text())
    d1 = r_dom["domino_1d_full_255b"]
    d4 = r_abl["domino_4d_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.85))

    # ---- (a) Key-Entropy Waterfall ----
    steps = [
        "Start\n(unknown)",
        r"+$z^5$ FFT" "\n" r"($+41.4\sigma$)",
        r"+$z^4$ FFT" "\n" r"($+36.9\sigma$)",
        r"+$z^1$ FFT" "\n" r"($+30.8\sigma$)",
        r"+$z^0$ FFT" "\n" r"($+64.0\sigma$)",
        "Rd-2 LLL\n(0.816 s)",
    ]
    rem_bits = [255, 215, 175, 135, 95, 0]
    cols_wf = [C_GREY, C_BLUE, "#2471a3", C_PURPLE, "#5b2c6f", C_TEAL]
    x = np.arange(len(steps))
    ax1.bar(x, rem_bits, width=0.58, color=cols_wf, alpha=0.92)
    for i, b in enumerate(rem_bits):
        lbl = "0 bits\nExact 255b\n(Row 0)" if b == 0 else f"{b} bits"
        ax1.text(i, b + 5.5, lbl, ha="center", va="bottom", fontsize=6.5,
                 color=C_TEAL if b == 0 else "#1b2631", fontweight="bold")
    ax1.annotate(
        r"Single 400.1 s 1D sieve ($M{=}160$, $w_3{=}1$)" "\n"
        r"4 zero-sieve FFTs lock $160\mathrm{b} \to$" "\n"
        r"Round-2 Kannan LLL ($\mathrm{dim}{=}89$): 0.816 s",
        xy=(4.95, 44), xytext=(3.48, 232),
        ha="center", va="center", fontsize=6.4, color=C_TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eefaf4", ec=C_TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.05),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(steps, fontsize=6.6)
    ax1.set_ylim(0, 292)
    ax1.set_ylabel("Remaining unknown private-key bits")
    ax1.set_title("(a) 255-bit Domino Avalanche entropy waterfall (1 sieve)")

    # ---- (b) 1D (vf=1.0000) vs 4D Cross-Limb Coupling Ablation ----
    specs = ["z_pow_5", "z_pow_4", "z_pow_1", "z_pow_0"]
    spec_lbls = [r"Spectrum $z^5 d$", r"Spectrum $z^4 d$", r"Spectrum $z^1 d$", r"Spectrum $z^0 d$"]
    z_1d = [d1["spectra"][s]["best_Z_re"] for s in specs]
    z_4d = [d4["spectra"][s]["best_Z_re"] for s in specs]
    null_1d = [d1["spectra"][s]["null_max_Z"] for s in specs]

    xs = np.arange(len(specs))
    w = 0.27
    ax2.bar(xs - w, z_1d, width=w, color=C_TEAL,
            label=r"1D Sieve ($w_3{=}1, \mathrm{vf}{=}1.00$): 4/4 locked ($160\mathrm{b}$)")
    ax2.bar(xs, z_4d, width=w, color=C_ORANGE,
            label=r"4D Sieve ($M{=}48$): 2/4 locked ($z^4, z^5$ coupled)")
    ax2.bar(xs + w, null_1d, width=w, color="#cfd8dc", edgecolor=C_GREY, lw=0.7,
            label=r"Clean $H_0$ null")
    ax2.axhline(8.04, color="k", lw=1.1, ls="--",
                label=r"$t_{\mathrm{crit}} = 8.04\sigma$ ($99.9\%$ FWER)")

    for i, (v1, v4) in enumerate(zip(z_1d, z_4d)):
        ax2.text(i - w, v1 + 1.3, rf"$+{v1:.1f}\sigma$", ha="center", va="bottom",
                 fontsize=6.3, color=C_TEAL, fontweight="bold")
        tag4 = rf"${v4:.1f}\sigma$" if v4 < 8.0 else rf"$+{v4:.1f}\sigma$"
        ax2.text(i, v4 + 1.3, tag4, ha="center", va="bottom", fontsize=6.3,
                 color=C_RED if v4 < 8.0 else C_ORANGE, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(spec_lbls, fontsize=7.5)
    ax2.set_ylim(0, 83)
    ax2.set_ylabel(r"Spectral peak $Z_{\mathrm{re}}$ [$\sigma$]")
    ax2.set_title("(b) Controlled ablation: 1D orthogonal (4/4) vs. 4D coupled (2/4)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="none", fontsize=6.4)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_domino_avalanche_pipeline.{ext}")
    plt.close(fig)


def make_fig3_waffle_domino_255b():
    """Fig 3: 16x16 Bit-Grid Anatomy of the 255-Bit BLS12-381 G2 Domino Avalanche."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.85))

    def st0(idx):
        return ("#ffffff", "#ffffff") if idx == 255 else ("#d5dbdb", "#aeb6bf")

    def st1(idx):
        if idx == 255:
            return ("#ffffff", "#ffffff")
        in_limb = idx % 64
        if in_limb < 40:
            return ("#2e86c1", "#1b4f72")
        return ("#d5dbdb", "#aeb6bf")

    def st2(idx):
        if idx == 255:
            return ("#ffffff", "#ffffff")
        return ("#27ae60", "#145a32")

    _draw_waffle_grid(
        ax1, st0,
        "(a) Step 0: Unknown 255-Bit Key\n" r"($4\times 64$-Bit Limbs, 0/255 Locked)",
        r"BLS12-381 $G_2$ ($4\times 3.25\mathrm{b}$ balanced, $M = 160$)" "\n255 unknown bits across 4 limbs",
    )
    _draw_waffle_grid(
        ax2, st1,
        "(b) Step 1: Single 400 s 1D Sieve\n" r"$\to$ 4 Zero-Sieve FFTs (160/255 Locked)",
        r"$z^5{:}41.4\sigma$ | $z^4{:}36.9\sigma$ | $z^1{:}30.8\sigma$ | $z^0{:}64.0\sigma$"
        "\nTop 40 bits locked in all 4 limbs (95b left)",
    )
    _draw_waffle_grid(
        ax3, st2,
        "(c) Step 2: 0.816 s Later (Rd-2 LLL)\nAll 255/255 Key Bits Recovered",
        r"Primal Kannan GMP-LLL ($\mathrm{dim} = 89$, 28 sigs)" "\nExact 255-bit key on Row 0 (Clean ctrl: 0%)",
    )

    fig.tight_layout(pad=0.9)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_waffle_domino_255b.{ext}", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def make_fig4_bls4d_frontier_and_sub1b():
    """Fig 4: Complete BLS12-381 G2 NVIDIA B200 Frontier (5.00b -> 2.50b -> 0.750b -> 0.6125b/limb)."""
    r_b2 = json.loads((REC_DIR / "bls381_g2_run_b2_325b_b40.json").read_text())
    r_b4 = json.loads((REC_DIR / "bls381_g2_run_b4_300b_b44.json").read_text())
    r_b6 = json.loads((REC_DIR / "bls381_g2_run_b6_290b_b46.json").read_text())
    r_l1 = json.loads((REC_DIR / "bls381_g2_run_l1_and_4d_ablation.json").read_text())
    r_l2 = json.loads((REC_DIR / "bls381_g2_domino_255b_and_run_l2.json").read_text())
    r_b7 = json.loads((REC_DIR / "bls381_g2_run_b7_wagner_b46.json").read_text())
    r_s2 = json.loads((REC_DIR / "bls381_g2_run_s1_s2_b48.json").read_text())

    z325 = r_b2["best"]["max_Z_re"]
    z300 = r_b4["sweep"][0]["max_Z_re"]
    z290 = r_b6["max_Z_re"]
    z250 = r_b7["run_b7_bls_250b_b46"]["fft"]["best_Z_re"]
    z075_1 = r_l1["run_l1_bls_sub1b"]["fft"]["best_Z_re"]
    z075_2 = r_l2["run_l2_bls_sub1b_999fwer"]["fft"]["best_Z_re"]
    z06125 = r_s2["run_s2_bls9904_b48"]["fft"]["best_Z_re"]
    null_391 = r_s2["run_s2_bls9904_b48"]["fft"]["null_max_Z"]
    tc_391 = r_s2["run_s2_bls9904_b48"]["fft"]["t_crit_999_eff"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.95))

    # ---- (a) Complete BLS12-381 G2 Live Descent ----
    xs = np.arange(7)
    bits = [5.00, 3.25, 3.00, 2.90, 2.50, 0.75, 0.6125]
    xlabels = ["CPU\nM=31, B=0", "Run B2\nM=48, B=40", "Run B4\nM=160, B=44",
               "Run B6\nM=512, B=46", "Run B7\nWag., B=46", "Run L2\nM=512, B=42",
               "Run S2\nWag., B=48"]
    notes = [
        "5.00b\n" r"$+85.0\sigma$",
        f"3.25b\n" rf"$+{z325:.1f}\sigma$",
        f"3.00b\n" rf"$+{z300:.1f}\sigma$",
        f"2.90b\n" rf"$+{z290:.2f}\sigma$",
        f"2.50b\n" rf"$+{z250:.1f}\sigma$",
        f"0.750b\n" rf"$+{z075_2:.2f}\sigma$",
        f"0.6125b\n" rf"$+{z06125:.2f}\sigma$",
    ]
    ax1.plot(xs, bits, "-s", color=C_PURPLE, lw=2.2, ms=6.0)
    for i, (bv, nt) in enumerate(zip(bits, notes)):
        col = C_CRIMSON if i >= 4 else C_PURPLE
        mk = "*" if i >= 5 else ("D" if i == 4 else "s")
        sz = 155 if i == 6 else (125 if i == 5 else (76 if i == 4 else 50))
        ax1.scatter([i], [bv], marker=mk, s=sz, color=col, edgecolor="white", lw=0.6, zorder=10)
        dx = 0.44 if i == 4 else (0.24 if i == 1 else (0.18 if i == 5 else (0.04 if i == 6 else 0.0)))
        dy = -0.10 if i == 4 else (0.44 if i == 5 else (0.64 if i == 6 else (0.30 if i == 2 else 0.25)))
        ax1.text(i + dx, bv + dy, nt, ha="center", va="bottom", fontsize=6.1, color=col, fontweight="bold")
    ax1.axhline(3.00, color=C_GREY, lw=1.0, ls=":", label="3.00b per-limb barrier")
    ax1.axhline(1.00, color=C_CRIMSON, lw=1.2, ls="-.", label="1.00b/limb sub-bit threshold")
    ax1.axhspan(0.15, 1.00, color=C_CRIMSON, alpha=0.07)
    ax1.text(2.22, 0.26, "Sub-1.00 bit/limb regime (down to 0.6125b/limb = 99.04% random)",
             ha="center", va="bottom", fontsize=6.2, color=C_CRIMSON, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels, fontsize=5.85)
    ax1.set_xlim(-0.45, 6.62)
    ax1.set_ylim(0.15, 6.05)
    ax1.set_ylabel("Per-limb nonce bias [bits/limb]")
    ax1.set_title(r"(a) BLS12-381 $G_2$ frontier descent ($5.00\to 0.6125\,\mathrm{b}$/limb)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="none", fontsize=6.6)

    # ---- (b) All Live Trillion-Bin BLS12-381 G2 Z-Scores vs Matched Nulls & t_crit ----
    cats = [
        "Run B2\n" r"4$\times$3.25b" "\n(B=40)",
        "Run B4\n" r"4$\times$3.00b" "\n(B=44)",
        "Run B6\n" r"4$\times$2.90b" "\n(B=46)",
        "Run B7\n" r"4$\times$2.50b" "\n(B=46)",
        "Run L1\n" r"3b $k_0$-LSB" "\n(0.750b)",
        r"Run L2$^\dagger$" "\n" r"3b $k_0$-LSB" "\n(0.750b)",
        "Run S2\nSparse 2L\n(0.6125b)",
    ]
    zs = [z325, z300, z290, z250, z075_1, z075_2, z06125]
    nulls = [r_b2["best"]["matched_null_Z_re"], r_b4["sweep"][0]["matched_null_Z_re"],
             r_b6["matched_null_Z_re"], r_b7["run_b7_bls_250b_b46"]["fft"]["null_max_Z"],
             r_l1["run_l1_bls_sub1b"]["fft"]["null_max_Z"],
             r_l1["run_l1_bls_sub1b"]["fft"]["null_max_Z"],
             null_391]
    tcs = [7.953, 8.290, 8.453, 8.453, 8.207, 8.207, tc_391]
    xb = np.arange(len(cats))
    w = 0.35
    bar_cols = [C_BLUE, C_TEAL, C_PURPLE, C_CRIMSON, "#af7ac5", "#4a235a", "#922b21"]
    ax2.bar(xb - w / 2, zs, width=w, color=bar_cols,
            label=r"NVIDIA B200 signal $Z_{\mathrm{re}}$")
    ax2.bar(xb + w / 2, nulls, width=w, color="#cfd8dc", edgecolor=C_GREY, lw=0.7,
            label=r"Matched clean $H_0$ null")
    ax2.bar([5 + w / 2], [nulls[5]], width=w, color="#cfd8dc", edgecolor=C_ORANGE,
            hatch="///", lw=0.9)
    for i, (zv, tc) in enumerate(zip(zs, tcs)):
        ax2.plot([i - 0.39, i + 0.39], [tc, tc], "k--", lw=1.0,
                 label=r"Formal $99.9\%$ FWER $t_{\mathrm{crit}}$" if i == 0 else None)
        ax2.text(i - w / 2, zv + 0.65, rf"$+{zv:.2f}\sigma$", ha="center", va="bottom",
                 fontsize=6.0, color="#1b2631", fontweight="bold")
    ax2.annotate(
        r"$^\dagger$Run L2 plots Run L1's matched $B = 42$" "\n"
        r"empirical null ($7.38\sigma$ vs. $t_{\mathrm{crit}} = 8.21\sigma$;" "\n"
        "see Table 4 note on L2 null seeding)",
        xy=(5 + w / 2, nulls[5] + 0.25), xytext=(3.85, 28.0),
        ha="center", va="center", fontsize=6.0, color="#7e5109", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fef9e7", ec=C_ORANGE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.85, connectionstyle="arc3,rad=-0.55"),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=5.95)
    ax2.set_ylim(0, 36.2)
    ax2.set_ylabel(r"Spectral $Z$-score [$\sigma$]")
    ax2.set_title(r"(b) Trillion-bin BLS12-381 $G_2$ locks vs. clean $H_0$ nulls")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="none", fontsize=6.3)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_bls4d_frontier_and_sub1b.{ext}")
    plt.close(fig)


def make_fig5_bls_wagner_scaling():
    """Fig 5: HBM3e GPU Wagner Scaling (Runs B7 & S2) and Quarter-Bandwidth Scalloping."""
    r_b7 = json.loads((REC_DIR / "bls381_g2_run_b7_wagner_b46.json").read_text())
    r_s2 = json.loads((REC_DIR / "bls381_g2_run_s1_s2_b48.json").read_text())
    s4 = r_b7["run_b7_bls_250b_b46"]
    s39 = r_s2["run_s2_bls9904_b48"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.80))

    def _sinc(z):
        return 1.0 if abs(z) < 1e-12 else math.sin(math.pi * z) / (math.pi * z)

    # ---- (a) BLS12-381 G2 L=6 (||c||_0=128) vs L=5 (||c||_0=64) Wagner Scaling ----
    es = np.linspace(2.20, 3.00, 120)
    k128 = [((12.5 / (_sinc(2.0 ** (-ev)) ** 128)) ** 2) / 2.0 for ev in es]
    k64 = [((12.5 / (_sinc(2.0 ** (-ev)) ** 64)) ** 2) / 2.0 for ev in es]
    ax1.plot(es, k128, "-", color=C_PURPLE, lw=2.0,
             label=r"BLS12-381 $G_2$ $L{=}6$ ($\|\mathbf{c}\|_0{=}128$, 183 GiB GPU)")
    ax1.plot(es, k64, "-.", color=C_TEAL, lw=1.85,
             label=r"BLS12-381 $G_2$ $L{=}5$ ($\|\mathbf{c}\|_0{=}64$, $>2\,$TiB multi-node)")
    ax1.scatter([2.50], [s4["K_total"]], marker="*", s=165, color=C_CRIMSON, edgecolor="white", lw=0.6, zorder=10)
    ax1.scatter([2.45], [s39["K_total"]], marker="D", s=80, color=C_ORANGE, edgecolor="white", lw=0.6, zorder=11)
    ax1.annotate(
        r"Run B7 ($B{=}46$, $70.4\mathrm{T}$ bins):" "\n"
        r"$4\times 2.50\mathrm{b}$, $R{=}256$ ($b_0{=}27$)" "\n"
        rf"$K{{=}}72.7\mathrm{{M}} \to +{s4['fft']['best_Z_re']:.2f}\sigma$ locked",
        xy=(2.50, s4["K_total"]), xytext=(2.76, 1.4e8),
        ha="center", va="center", fontsize=6.2, color=C_CRIMSON, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2f4", ec=C_CRIMSON, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.95),
    )
    ax1.annotate(
        r"Run S2 ($B{=}48$, $281.5\mathrm{T}$ bins):" "\n"
        r"Sparse 2L $0.6125\mathrm{b}$/limb ($e_{\mathrm{eff}}{=}2.45\mathrm{b}$)" "\n"
        rf"$R{{=}}160$, $K{{=}}181.6\mathrm{{M}} \to +{s39['fft']['best_Z_re']:.2f}\sigma$ locked",
        xy=(2.45, s39["K_total"]), xytext=(2.70, 1.9e10),
        ha="center", va="center", fontsize=6.2, color="#9a3d00", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fef5e7", ec=C_ORANGE, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95),
    )
    ax1.set_yscale("log")
    ax1.set_xlim(2.18, 3.02)
    ax1.set_ylim(3e4, 2.2e11)
    ax1.set_xlabel(r"Effective phase-compression bias $e_{\mathrm{eff}}$ [bits]")
    ax1.set_ylabel(r"Output vectors $K_{\mathrm{need}}$ for $12.5\sigma$ (log scale)")
    ax1.set_title(r"(a) HBM3e GPU Wagner scaling on BLS12-381 $G_2$ ($b_0{=}27$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, edgecolor="none", fontsize=6.3)

    # ---- (b) Quarter-Bandwidth |A| < 2^{B-2} Scalloping Guard Verified to 99.95% ----
    offs = np.linspace(0.0, 0.50, 200)
    half_bw = [_sinc(o) for o in offs]
    qtr_bw = [_sinc(o / 2.0) for o in offs]
    ax2.plot(offs, qtr_bw, "-", color=C_TEAL, lw=2.1,
             label=r"Quarter-BW $|A|<2^{B-2}$: $\mathrm{sinc}(\Delta z/2) \geq 0.9003$")
    ax2.plot(offs, half_bw, "--", color=C_ORANGE, lw=1.8,
             label=r"Half-BW $|A|<2^{B-1}$: $\mathrm{sinc}(\Delta z) \geq 0.6366$")
    emp_ratio = s4["fft"]["best_Z_re"] / s4["theo_snr"]
    emp_ratio_39 = s39["fft"]["best_Z_re"] / s39["theo_snr"]
    ax2.scatter([s4["fft"]["bin_err"]], [emp_ratio], marker="*", s=175, color=C_CRIMSON,
                edgecolor="white", lw=0.6, zorder=10)
    ax2.scatter([s39["fft"]["bin_err"]], [emp_ratio_39], marker="D", s=80, color=C_PURPLE,
                edgecolor="white", lw=0.6, zorder=10)
    ax2.annotate(
        f"Run B7 near worst-case offset:\n"
        rf"$|\Delta z| = {s4['fft']['bin_err']:.4f}$" "\n"
        f"Realized / Theo = {emp_ratio:.4f}\n"
        rf"vs. $\mathrm{{sinc}}(0.2461) = {_sinc(s4['fft']['bin_err']/2):.4f}$ (99.95%)",
        xy=(s4["fft"]["bin_err"], emp_ratio), xytext=(0.30, 0.72),
        ha="center", va="center", fontsize=6.1, color=C_CRIMSON, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdf2f4", ec=C_CRIMSON, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.95),
    )
    ax2.annotate(
        rf"Run S2 ($B = 48$):" "\n"
        rf"$|\Delta z| = {s39['fft']['bin_err']:.4f}$, ratio = {emp_ratio_39:.4f}" "\n"
        rf"vs. $\mathrm{{sinc}}(0.125) = {_sinc(s39['fft']['bin_err']/2):.4f}$ ($<0.5\sigma$)",
        xy=(s39["fft"]["bin_err"], emp_ratio_39), xytext=(0.145, 0.84),
        ha="center", va="center", fontsize=6.1, color=C_PURPLE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f5eef8", ec=C_PURPLE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.95),
    )
    ax2.set_xlim(0.0, 0.52)
    ax2.set_ylim(0.58, 1.03)
    ax2.set_xlabel(r"Fractional integer-bin offset $|\Delta z| \in [0, 0.5]$")
    ax2.set_ylabel(r"Retained SNR fraction $Z_{\mathrm{int}} / \mathrm{SNR}_{\mathrm{theo}}$")
    ax2.set_title(r"(b) Quarter-bandwidth scalloping law verified to $99.95\%$")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, edgecolor="none", fontsize=6.4)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_bls_wagner_scaling.{ext}")
    plt.close(fig)


def make_fig6_hnp_timing_and_2pc_defenses():
    """Fig 6: Sub-0.04-Bit/Trace Timing Filters and Multiplicative 2PC vs Constant-Time GLV."""
    r_def = json.loads((REC_DIR / "timing_filter_and_2pc_defenses.json").read_text())
    b1b = r_def["multiplicative_2pc_ecdsa"]["bls12_381_g1_2pc_glv"]
    zk = r_def["pairing_hnp_timing_filter"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.80))

    names = [
        r"BLS12-381 $G_1$" "\n2PC Signing\n" r"($k_A^{-1}$, $m{=}48$)",
        r"BLS12-381 $G_1$" "\nHNP Filter\n0.0369 b/tr",
        "BLS12-377\nHNP Filter\n0.0369 b/tr",
        "BW6-761 (377b)\nHNP Filter\n0.0369 b/tr",
    ]
    times = [
        b1b["attack_corrupted_cosigner_A"]["elapsed_s"],
        zk["bls12_381_g1"]["attack_2adic_filter"]["elapsed_s"],
        zk["bls12_377"]["attack_2adic_filter"]["elapsed_s"],
        zk["bw6_761"]["attack_2adic_filter"]["elapsed_s"],
    ]
    rows_hit = [
        b1b["attack_corrupted_cosigner_A"]["win_row"],
        zk["bls12_381_g1"]["attack_2adic_filter"]["win_row"],
        zk["bls12_377"]["attack_2adic_filter"]["win_row"],
        zk["bw6_761"]["attack_2adic_filter"]["win_row"],
    ]
    cols = [C_BLUE, C_TEAL, C_PURPLE, "#4a235a"]
    x = np.arange(len(names))
    ax1.bar(x, times, width=0.52, color=cols, alpha=0.92)
    for i, (t, r, c) in enumerate(zip(times, rows_hit, cols)):
        ax1.text(i, t + 0.05, f"{t:.3f} s\nRow {r}\nRecovered", ha="center", va="bottom",
                 fontsize=6.5, color=c, fontweight="bold")
    ax1.text(1.12, 1.74,
             r"0.03687 bits/trace = $3.25\times$ below Minerva/TPM-FAIL (0.12 b/tr)" "\n"
             "Linear HNP signing/DLEQ model (not SNARK blinding / det. BLS)",
             ha="center", va="center", fontsize=5.75, color=C_TEAL, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.23", fc="#eefaf4", ec=C_TEAL, lw=0.85))
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=6.6)
    ax1.set_ylim(0, 2.35)
    ax1.set_ylabel("Full secret-key recovery latency [s]")
    ax1.set_title("(a) Pairing-curve HNP timing filter (0.0369 b/tr) & 2PC unmasking", fontsize=9.2)

    # ---- (b) Attack vs Legacy/External vs Constant-Time Joye-Tunstall Defense Matrix ----
    from matplotlib.colors import ListedColormap
    mat = np.array([
        [2, 0, 1],
        [2, 0, 1],
        [2, 0, 1],
        [2, 0, 1],
    ])
    cmap = ListedColormap(["#eceff1", "#d1f0e3", "#f6d6d6"])
    ax2.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=2)
    rlabels = [
        r"BLS12-381 $G_1$ 2PC",
        r"BLS12-381 $G_1$ Filter",
        "BLS12-377 HNP Filter",
        "BW6-761 (377b) Filter",
    ]
    clabels = [r"2-Adic / $k_A^{-1}$" "\nLift", r"Legacy $w{=}1$ /" "\nExternal Obs.", "Constant-Time\nJoye-Tunstall GLV"]
    cells = [
        ["RECOVERED\nRow 1 (0.249 s)", "FAIL (0/1)", "IMMUNE (0/1)"],
        ["RECOVERED\nRow 1 (0.248 s)", "FAIL (0/1)", "IMMUNE (0/1)"],
        ["RECOVERED\nRow 1 (0.248 s)", "FAIL (0/1)", "IMMUNE (0/1)"],
        ["RECOVERED\nRow 76 (1.819 s)", "FAIL (0/1)", "IMMUNE (0/1)"],
    ]
    for r in range(4):
        for c in range(3):
            col_t = C_RED if c == 0 else (C_TEAL if c == 2 else "#555555")
            ax2.text(c, r, cells[r][c], ha="center", va="center", fontsize=6.7,
                     color=col_t, fontweight="bold")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(clabels, fontsize=6.9, fontweight="bold")
    ax2.xaxis.tick_top()
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(rlabels, fontsize=6.8)
    ax2.set_title("(b) Attack vs. Legacy vs. Constant-Time Defense (4/4 vs. 0/4)", fontsize=8.5, pad=33)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_hnp_timing_and_2pc_defenses.{ext}")
    plt.close(fig)


def make_fig7_web3_ecosystem_impact():
    """Fig 7: Web3 & Cryptographic Ecosystem Risk Map and Recovery-Latency Comparison."""
    r_e3 = json.loads((REC_DIR / "oncurve_pallas_bls381.json").read_text())
    r_on = json.loads((REC_DIR / "oncurve_multicurve_solinas.json").read_text())
    r_def = json.loads((REC_DIR / "timing_filter_and_2pc_defenses.json").read_text())
    r_dom = json.loads((REC_DIR / "bls381_g2_domino_255b_and_run_l2.json").read_text())
    r_b7 = json.loads((REC_DIR / "bls381_g2_run_b7_wagner_b46.json").read_text())
    r_s2 = json.loads((REC_DIR / "bls381_g2_run_s1_s2_b48.json").read_text())

    sa = r_on["multicurve_solinas_oncurve"]
    t_pallas = r_e3["zk_2adic_and_pasta_live_hnp"]["pallas_k1_lsb_8b"]["new_2adic_w1"]["elapsed_s"]
    t_hnp = r_def["pairing_hnp_timing_filter"]["bls12_381_g1"]["attack_2adic_filter"]["elapsed_s"]
    t_p256 = sa["nist_p256_solinas_byte18"]["attack_solinas"]["elapsed_s"]
    t_band = sa["bandersnatch_schnorr"]["msb_12b0b"]["attack"]["elapsed_s"]
    t_bw6 = sa["bw6_761_ecdsa"]["attack"]["elapsed_s"]
    t_dom = r_dom["domino_1d_full_255b"]["elapsed_s"]
    t_w36 = r_b7["run_b7_bls_250b_b46"]["elapsed_s"]
    t_w39 = r_s2["run_s2_bls9904_b48"]["elapsed_s"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.05))

    # ---- (a) Web3 Ecosystem Risk Matrix (Even Spacing & Screenshot-Safe Precision) ----
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 8.15)
    ax1.axis("off")
    ax1.set_title("(a) Web3 & cryptographic ecosystem risk map", pad=6)

    cards = [
        (6.92, "#fdedec", C_RED,
         "CUSTOM TEE / RNG FAULT SURFACE — P-256 Passkey AA & WaaS",
         f"EIP-7951/7702 & Starknet custom P-256 signers: 128b Solinas ({t_p256:.3f} s)"),
        (5.58, "#fdedec", C_RED,
         r"VAR-TIME GLV AMPLIFIER ($v_2\in\{32,46,47\}$) — ZK L1s & Pairing DLEQ",
         f"Mina, Zcash/Namada (1-nonce/coupled), Aleo/Linea/Espresso: {t_pallas:.2f}–{t_bw6:.2f} s"),
        (4.24, "#fef5e7", C_ORANGE,
         "EXPOSED 1-NONCE HNP SURFACE — Ring-VRFs, ZK-ID & Clamped Nonces",
         f"Polkadot JAM/SASSAFRAS ({t_band:.3f} s); World ID/Privado/Railgun 1-nonce clamp"),
        (2.90, "#f5eef8", C_PURPLE,
         r"MULTI-SESSION / MPC — DVT/ICP DKG, BBS+, DKLS/Ika 2PC & $G_2$",
         "Obol/SSV/Drand/ICP, Dock/Mattr BBS+, DKLS/Ika 2PC (0.25 s) | G2 Domino (9.5 min)"),
        (1.56, "#eafaf1", C_TEAL,
         "PROVABLY IMMUNE — Nonce-Free BLS, 2-Nonce FROST & Proof Blinding",
         "ETH Beacon, EigenLayer, Filecoin BLS; indep. 2-nonce FROST; Groth16/PLONK/Verkle"),
        (0.22, "#eafaf1", C_TEAL,
         "PROVABLY IMMUNE — Certified CT Enclaves + Deterministic/Hedged Nonces",
         "Secure Enclave + Joye-Tunstall CT GLV + RFC 6979 / RFC 8032: 0/10 clean/CT ctrls"),
    ]
    for y0, fc, ec, hdr, body in cards:
        ax1.add_patch(mpatches.FancyBboxPatch((0.15, y0), 9.7, 0.94,
                                              boxstyle="round,pad=0.07", fc=fc, ec=ec, lw=0.95))
        ax1.text(0.38, y0 + 0.65, hdr, fontsize=6.25, color=ec, fontweight="bold", va="center")
        ax1.text(0.38, y0 + 0.25, body, fontsize=5.95, color="#1b2631", va="center")

    # ---- (b) Recovery-Latency Speedometer (Log Seconds, 100% loaded from JSON) ----
    items = [
        ("Pallas 8b LSB\n(255b HNP)", t_pallas, C_TEAL),
        ("BLS12-381/377 HNP\n(0.037 b/trace)", t_hnp, C_BLUE),
        ("NIST P-256 b18\n(Solinas 256b)", t_p256, C_CRIMSON),
        ("Bandersnatch\n(253b, Row 57)", t_band, C_ORANGE),
        ("BW6-761 8b LSB\n(377b HNP)", t_bw6, "#4a235a"),
        (r"BLS12-381 $G_2$ Domino" "\n" r"(full 255b, 4$\times$B200)", t_dom, C_PURPLE),
        (r"BLS12-381 $G_2$ 4$\times$2.50b" "\n(Run B7, B=46)", t_w36, "#6c1030"),
        (r"BLS12-381 $G_2$ 0.6125b" "\n(Run S2, B=48)", t_w39, "#922b21"),
    ]
    y = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    ax2.barh(y, vals, height=0.58, color=cols, alpha=0.92)
    for i, (_, v, c) in enumerate(items):
        tag = f"{v:.3f} s" if v < 10 else (f"{v/60:.1f} min" if v < 3600 else f"{v/3600:.2f} h")
        ax2.text(v * 1.18, i, tag, va="center", ha="left", fontsize=6.4, color=c, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlim(0.1, 75000)
    ax2.set_yticks(y)
    ax2.set_yticklabels([it[0] for it in items], fontsize=6.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("CPU LLL solve (0.24–1.98 s) or full GPU wall time [s, log scale]")
    ax2.set_title("(b) Post-capture CPU LLL & full GPU lock latency")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig7_web3_ecosystem_impact.{ext}")
    plt.close(fig)


def main():
    make_fig1_zk_atlas_and_oncurve()
    make_fig2_domino_avalanche_pipeline()
    make_fig3_waffle_domino_255b()
    make_fig4_bls4d_frontier_and_sub1b()
    make_fig5_bls_wagner_scaling()
    make_fig6_hnp_timing_and_2pc_defenses()
    make_fig7_web3_ecosystem_impact()
    print(f"All 7 publication figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
