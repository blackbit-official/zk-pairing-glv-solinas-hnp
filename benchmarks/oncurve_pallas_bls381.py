#!/usr/bin/env python3
"""Standalone live on-curve GMP-LLL private-key recoveries on BLS12-381 G1 and Pallas
(Table 3 baseline rows with paired legacy w=1 controls, local synthetic keys only).
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import hashlib
import random
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmarks"

from .oncurve_multicurve_solinas import (
    build_gmp_lll_lib,
    ec_mul_weierstrass_fast,
    solve_hnp_const,
)

# BLS12-381 G1: y^2 = x^3 + 4 over F_p
BLS_P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
BLS_Z = -0xD201000000010000
BLS_N = BLS_Z**4 - BLS_Z**2 + 1
BLS_G = (
    0x17F1D3A73197D7942695638C4FA9AC0FC3688C4F9774B905A14E3A3F171BAC586C55E83FF97A1AEFFB3AF00ADB22C6BB,
    0x08B3F481E3AAA0F1A09E30ED741D8AE4FCF5E095D5D00AF600DB18CB2C04B3EDD03CC744A2888AE40CAA232946C5E7E1,
)
BLS_LAM = (-BLS_Z**2) % BLS_N  # Canonical root: a2 + b2*lam = z^2 + 1*(-z^2) == 0 mod n
BLS_W2 = (-1) % BLS_N          # Canonical v2 = (z^2, 1) => w2 = -b2 = -1 mod n, w2*lam == z^2 (2^32 | z^2)

# Pallas: y^2 = x^3 + 5 over F_p
PAL_P = 0x40000000000000000000000000000000224698FC094CF91B992D30ED00000001
PAL_N = 0x40000000000000000000000000000000224698FC0994A8DD8C46EB2100000001
PAL_G = (PAL_P - 1, 2)


def _pallas_glv_params() -> tuple[int, int, int, int, int]:
    t_f = PAL_P + 1 - PAL_N
    y = (4 * PAL_P - t_f * t_f) // 3
    import math
    ys = math.isqrt(y)
    a0, b0 = ((2 - t_f) - ys) // 2, -ys
    for sa, sb in ((a0, b0), (a0 - b0, -b0)):
        ca, cb = sa, sb
        for _ in range(6):
            if ca > 0 and cb < 0 and abs(cb) >= ca:
                a1, b1 = ca, cb
                a2, b2 = a1 - b1, a1
                lam = (-a1 * pow(b1, -1, PAL_N)) % PAL_N
                return a1, b1, a2, b2, lam
            ca, cb = cb, cb - ca
    raise RuntimeError("Failed to compute Pallas GLV basis")


def _sign_ecdsa(d: int, k: int, msg: bytes, p: int, n: int, G: tuple[int, int], a: int, b: int) -> tuple[int, int, int]:
    R = ec_mul_weierstrass_fast(k % n, G, p, a, b)
    assert R is not None
    r = R[0] % n
    h = int.from_bytes(hashlib.sha256(msg).digest(), "big") % n
    s = (pow(k, -1, n) * (h + r * d)) % n
    u = (h * pow(s, -1, n)) % n
    t = (r * pow(s, -1, n)) % n
    return u, t, r


def run_benchmark(m: int = 48, seed: int = 2026) -> dict:
    lib = build_gmp_lll_lib()
    rng = random.Random(seed)
    results = {}

    # 1. BLS12-381 G1: 8-bit one-sided k1 LSB (e_eff = 8.000b via 2^-8 * w2)
    d_bls = rng.randrange(1, BLS_N)
    half_bls = int(BLS_N**0.5) // 2
    u_l, t_l = [], []
    for i in range(m):
        k1 = (rng.randrange(-half_bls, half_bls) >> 8) << 8
        k2 = rng.randrange(-half_bls, half_bls)
        k = (k1 + k2 * BLS_LAM) % BLS_N
        if k == 0:
            continue
        u, t, _ = _sign_ecdsa(d_bls, k, f"bls381-{i}".encode(), BLS_P, BLS_N, BLS_G, 0, 4)
        u_l.append(u)
        t_l.append(t)
    w_bls = (pow(1 << 8, -1, BLS_N) * BLS_W2) % BLS_N
    results["bls12_381_k1_lsb_8b"] = {
        "old_w1": solve_hnp_const(lib, BLS_N, u_l, t_l, 1, 7.5, d_bls),
        "new_2adic_w2": solve_hnp_const(lib, BLS_N, u_l, t_l, w_bls, 7.5, d_bls),
    }

    # 2. Pallas: 8-bit k1 LSB (2^-8 * w1) and 10-bit k1 MSB (-2*w1 + w2)
    a1, b1, a2, b2, pal_lam = _pallas_glv_params()
    w1_pal = (-b1) % PAL_N
    w2_pal = (-b2) % PAL_N
    d_pal = rng.randrange(1, PAL_N)
    half_pal = int(PAL_N**0.5) // 2

    u_l, t_l = [], []
    for i in range(m):
        k1 = (rng.randrange(-half_pal, half_pal) >> 8) << 8
        k2 = rng.randrange(-half_pal, half_pal)
        k = (k1 + k2 * pal_lam) % PAL_N
        u, t, _ = _sign_ecdsa(d_pal, k, f"pal-lsb-{i}".encode(), PAL_P, PAL_N, PAL_G, 0, 5)
        u_l.append(u)
        t_l.append(t)
    w_pal_lsb = (pow(1 << 8, -1, PAL_N) * w1_pal) % PAL_N
    results["pallas_k1_lsb_8b"] = {
        "old_w1": solve_hnp_const(lib, PAL_N, u_l, t_l, w1_pal, 7.7, d_pal),
        "new_2adic_w1": solve_hnp_const(lib, PAL_N, u_l, t_l, w_pal_lsb, 7.7, d_pal),
    }

    u_l, t_l = [], []
    for i in range(m):
        k1 = rng.randrange(-(half_pal >> 10), half_pal >> 10)
        k2 = rng.randrange(-half_pal, half_pal)
        k = (k1 + k2 * pal_lam) % PAL_N
        u, t, _ = _sign_ecdsa(d_pal, k, f"pal-msb-{i}".encode(), PAL_P, PAL_N, PAL_G, 0, 5)
        u_l.append(u)
        t_l.append(t)
    w_pal_cf = (-2 * w1_pal + w2_pal) % PAL_N
    results["pallas_k1_msb_10b"] = {
        "old_w1": solve_hnp_const(lib, PAL_N, u_l, t_l, w1_pal, 8.6, d_pal),
        "new_pasta_cf": solve_hnp_const(lib, PAL_N, u_l, t_l, w_pal_cf, 8.6, d_pal),
    }
    return results


def main() -> None:
    res = run_benchmark()
    for name, rec in res.items():
        print(f"{name}:")
        for k, v in rec.items():
            print(f"  {k:16s}: recovered={v['recovered']} row={v['win_row']} elapsed={v['elapsed_s']:.3f}s")


if __name__ == "__main__":
    main()
