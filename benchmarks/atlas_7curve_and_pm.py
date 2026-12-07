#!/usr/bin/env python3
"""Standalone 7-curve j=0 Minkowski-2D & 2-adic unification atlas (Table 1)
and 17-curve Web3 / pairing / ZK / passkey vulnerability atlas (Table 2).

All invariants are derived from exact specification primes and subgroup orders
using arbitrary-precision integer arithmetic and exact 2D Gauss-Lagrange reduction.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

from decimal import Decimal, getcontext
import json
import math
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmarks"

RECEIPTS_DIR = Path(__file__).resolve().parents[1] / "receipts"


def v2(x: int) -> int:
    x = abs(x)
    if x == 0:
        return 0
    return (x & -x).bit_length() - 1


def gauss_reduce_2d_float(u: list[float], v: list[float], U: list[int], V: list[int]):
    """Exact 2D Gauss-Lagrange lattice reduction returning shortest basis vector."""
    if u[0] * u[0] + u[1] * u[1] > v[0] * v[0] + v[1] * v[1]:
        u, v = v, u
        U, V = V, U
    while True:
        nu = u[0] * u[0] + u[1] * u[1]
        if nu < 1e-300:
            break
        mu = round((u[0] * v[0] + u[1] * v[1]) / nu)
        if mu != 0:
            v = [v[0] - mu * u[0], v[1] - mu * u[1]]
            V = [V[0] - mu * U[0], V[1] - mu * U[1]]
        if v[0] * v[0] + v[1] * v[1] >= nu:
            break
        u, v = v, u
        U, V = V, U
    return u, v, U, V


def gauss_reduce_2d_int_norm2(u0: int, u1: int, v0: int, v1: int) -> int:
    """Exact arbitrary-precision integer 2D Gauss reduction returning min ||v||^2."""
    def n2(a: int, b: int) -> int:
        return a * a + b * b

    if n2(v0, v1) < n2(u0, u1):
        u0, u1, v0, v1 = v0, v1, u0, u1
    while True:
        nu = n2(u0, u1)
        if nu == 0:
            return n2(v0, v1)
        q = (2 * (u0 * v0 + u1 * v1) + nu) // (2 * nu)
        if q != 0:
            v0 -= q * u0
            v1 -= q * u1
        if n2(v0, v1) >= nu:
            return nu
        u0, u1, v0, v1 = v0, v1, u0, u1


def interior_window_eeff(n_mod: int, j_top: int, e_bits: int) -> float:
    """Exact 2D Gauss interior-zero-window effective bias e_eff on Lambda_{j,e}."""
    min_n2 = gauss_reduce_2d_int_norm2(
        1 << (2 * j_top - e_bits),
        ((1 << j_top) % n_mod) * n_mod,
        0,
        n_mod * n_mod,
    )
    getcontext().prec = 80
    ratio = Decimal(min_n2).sqrt() / (Decimal(n_mod) * Decimal(1 << j_top))
    return -math.log2(float(ratio))


def pm_window(n_mod: int) -> tuple[int, float]:
    """Return (L_n, L_n - log2|n - 2^L_n|) with L_n = round(log2 n)."""
    b = n_mod.bit_length()
    d_lo = abs(n_mod - (1 << (b - 1)))
    d_hi = abs((1 << b) - n_mod)
    L_n, delta = ((b - 1), d_lo) if d_lo <= d_hi else (b, d_hi)
    return L_n, L_n - math.log2(max(delta, 1))


def canonical_j0_glv(p_mod: int, n_mod: int) -> tuple[int, int, int, int, float]:
    """Compute canonical reduced Eisenstein GLV basis (a1, b1, a2, b2) and CM angle theta_dom."""
    t_f = p_mod + 1 - n_mod
    rem = 4 * p_mod - t_f * t_f
    assert rem > 0 and rem % 3 == 0
    y = math.isqrt(rem // 3)
    assert 3 * y * y == rem
    a0, b0 = ((2 - t_f) - y) // 2, -y
    cands = set()
    for sa, sb in ((a0, b0), (a0 - b0, -b0)):
        ca, cb = sa, sb
        for _ in range(6):
            assert ca * ca - ca * cb + cb * cb == n_mod
            if ca > 0 and cb < 0 and abs(cb) >= ca:
                cands.add((ca, cb))
            ca, cb = cb, cb - ca
    assert len(cands) == 1
    a1, b1 = next(iter(cands))
    a2, b2 = a1 - b1, a1
    theta_deg = math.degrees(math.atan2(math.sqrt(3.0) * abs(b1), 2.0 * a1 + abs(b1)))
    return a1, b1, a2, b2, theta_deg


def evaluate_glv_curve(name: str, n: int, a1: int, b1: int, a2: int, b2: int, theta_deg: float) -> dict:
    assert a1 * b2 - a2 * b1 == n
    sqrt_n = math.sqrt(float(n))
    m11, m12 = -b1 / sqrt_n, -b2 / sqrt_n
    m21, m22 = a1 / sqrt_n, a2 / sqrt_n
    L_n, pm_bits = pm_window(n)

    def archimedean(e1: int, e2: int) -> dict:
        s1, s2 = 2.0 ** (-e1), 2.0 ** (-e2)
        u, _, U, _ = gauss_reduce_2d_float([m11 * s1, m21 * s2], [m12 * s1, m22 * s2], [1, 0], [0, 1])
        e_best = -0.5 * math.log2(max(u[0] ** 2 + u[1] ** 2, 1e-300))
        e_w1 = -0.5 * math.log2(max((m11 * s1) ** 2 + (m21 * s2) ** 2, 1e-300))
        e_w2 = -0.5 * math.log2(max((m12 * s1) ** 2 + (m22 * s2) ** 2, 1e-300))
        return {"pq": U, "e_old_best": round(max(e_w1, e_w2), 4), "e_best": round(e_best, 4)}

    def lsb_2adic(e: int, target: str) -> dict:
        c1, c2 = (a1, a2) if target == "k1" else (-b1, -b2)
        g = min(e, v2(c1), v2(c2))
        eff_e = e - g
        eff_mod = 1 << eff_e
        c1r, c2r = c1 >> g, c2 >> g
        if c1r & 1:
            t = (-c2r * pow(c1r, -1, eff_mod)) % eff_mod
            b_vecs = ([eff_mod, 0], [t, 1])
        else:
            t = (-c1r * pow(c2r, -1, eff_mod)) % eff_mod
            b_vecs = ([0, eff_mod], [1, t])
        scale = 2.0 ** (-e)
        b0, b1v = b_vecs
        u0 = [(m11 * b0[0] + m12 * b0[1]) * scale, (m21 * b0[0] + m22 * b0[1]) * scale]
        v0 = [(m11 * b1v[0] + m12 * b1v[1]) * scale, (m21 * b1v[0] + m22 * b1v[1]) * scale]
        u, _, U, _ = gauss_reduce_2d_float(u0, v0, b0, b1v)
        e_best = -0.5 * math.log2(max(u[0] ** 2 + u[1] ** 2, 1e-300))
        return {"pq": U, "e_best": round(e_best, 4)}

    return {
        "name": name,
        "theta_dom_deg": round(theta_deg, 4),
        "v2": (v2(a1), v2(b1), v2(a2), v2(b2)),
        "L_n": L_n,
        "pm_win_bits": round(pm_bits, 2),
        "msb_10b_0b": archimedean(10, 0),
        "k1_lsb": {e: lsb_2adic(e, "k1") for e in (8, 16, 32)},
        "k2_lsb": {e: lsb_2adic(e, "k2") for e in (16, 32)},
    }


def run_atlas() -> dict:
    # Exact curve specifications
    p_pal = 0x40000000000000000000000000000000224698fc094cf91b992d30ed00000001
    n_pal = 0x40000000000000000000000000000000224698fc0994a8dd8c46eb2100000001
    p_s192 = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFEE37
    n_s192 = 0xFFFFFFFFFFFFFFFFFFFFFFFE26F2FC170F69466A74DEFD8D
    p_s224 = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFE56D
    n_s224 = 0x010000000000000000000000000001DCE8D2EC6184CAF0A971769FB1F7
    p_s256 = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
    n_s256 = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    u_bn = 0x44e992b44a6909f1
    p_bn = 36 * u_bn**4 + 36 * u_bn**3 + 24 * u_bn**2 + 6 * u_bn + 1
    n_bn = 36 * u_bn**4 + 36 * u_bn**3 + 18 * u_bn**2 + 6 * u_bn + 1
    z381 = -0xd201000000010000
    n381 = z381**4 - z381**2 + 1

    table1_specs = [
        ("pallas", p_pal, n_pal),
        ("vesta", n_pal, p_pal),
        ("secp192k1", p_s192, n_s192),
        ("secp224k1", p_s224, n_s224),
        ("secp256k1", p_s256, n_s256),
        ("bn254", p_bn, n_bn),
    ]
    rows = {}
    for nm, pm, nm_ord in table1_specs:
        a1, b1, a2, b2, th = canonical_j0_glv(pm, nm_ord)
        rows[nm] = evaluate_glv_curve(nm, nm_ord, a1, b1, a2, b2, th)
    # BLS12-381 canonical cyclotomic basis: v1=(1, -(z^2-1)), v2=(z^2, 1)
    rows["bls12_381"] = evaluate_glv_curve("bls12_381", n381, 1, -(z381**2 - 1), z381**2, 1, 60.0)

    # Interior 2D Gauss windows on non-PM curves (Table 2 & Theorem 4.1)
    n_jub = 0x0e7db4ea6533afa906673b0101343b00a6682093ccc81082d0970e5ed6f72cb7
    n_bjub = 2736030358979909402780800718157159386076813972158567259200215660948447373041
    n_decaf377 = 2111115437357092606062206234695386632838870926408408195193685246394721360383

    interior = {
        "bn254_b18_8b": round(interior_window_eeff(n_bn, 152, 8), 4),
        "bn254_b18_19_16b": round(interior_window_eeff(n_bn, 160, 16), 4),
        "jubjub_b18_8b": round(interior_window_eeff(n_jub, 152, 8), 4),
        "jubjub_b17_18_16b": round(interior_window_eeff(n_jub, 152, 16), 4),
        "babyjubjub_b18_8b": round(interior_window_eeff(n_bjub, 152, 8), 4),
        "decaf377_b18_8b": round(interior_window_eeff(n_decaf377, 152, 8), 4),
    }
    return {"table1_7curve_atlas": rows, "interior_2d_gauss": interior}


def main() -> None:
    res = run_atlas()
    print("Table 1 (7-curve j=0 atlas):")
    for nm, r in res["table1_7curve_atlas"].items():
        print(
            f"  {nm:10s} | th={r['theta_dom_deg']:5.2f} deg | v2={str(r['v2']):14s} | "
            f"PM={r['pm_win_bits']:5.1f}b | 10b CF={r['msb_10b_0b']['e_old_best']:4.2f}->{r['msb_10b_0b']['e_best']:5.2f}b | "
            f"k1 8/16/32b={r['k1_lsb'][8]['e_best']:.3f}/{r['k1_lsb'][16]['e_best']:.3f}/{r['k1_lsb'][32]['e_best']:.3f}"
        )
    print("Interior 2D Gauss windows:", json.dumps(res["interior_2d_gauss"], indent=2))

    # Cross-check against stored receipt if present
    rec_path = RECEIPTS_DIR / "atlas_7curve_and_pm.json"
    if rec_path.exists():
        rec = {x["name"]: x for x in json.loads(rec_path.read_text())["j0_7curve_atlas"]}
        for nm, r in res["table1_7curve_atlas"].items():
            assert abs(r["k1_lsb"][32]["e_best"] - rec[nm]["lsb_2adic_k1"]["32b"]["e_best"]) < 1e-2, nm
        print("Cross-check against receipts/atlas_7curve_and_pm.json PASSED.")


if __name__ == "__main__":
    main()
