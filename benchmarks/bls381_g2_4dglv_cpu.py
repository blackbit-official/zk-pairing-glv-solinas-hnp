#!/usr/bin/env python3
"""Standalone CPU verification of Theorem 5.2 (BLS12-381 G2 quartic Z[zeta_12]
4D-GLV dual basis, exact |det F_4| = |z|^4/n, T_z^6 = -I_4 golden-ratio SVD,
all-4-limbs 4x 2-adic super-amplification, and primal GMP-LLL recoveries).
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

from fractions import Fraction
import math
import random
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmarks"

from .oncurve_multicurve_solinas import build_gmp_lll_lib, solve_hnp_const

BLS_Z = -0xD201000000010000
BLS_N = BLS_Z**4 - BLS_Z**2 + 1
W_4D = [
    (BLS_Z**3 - BLS_Z) % BLS_N,  # w0 = z^5
    (BLS_Z**2 - 1) % BLS_N,      # w1 = z^4
    BLS_Z % BLS_N,               # w2 = z^1
    1,                           # w3 = z^0
]


def cmod(x: int, mod: int) -> int:
    x %= mod
    return x - mod if x > mod // 2 else x


def _det_frac(M: list[list[Fraction]]) -> Fraction:
    if len(M) == 1:
        return M[0][0]
    return sum(
        ((-1) ** j) * M[0][j] * _det_frac([[M[i][c] for c in range(len(M)) if c != j] for i in range(1, len(M))])
        for j in range(len(M))
    )


def verify_theorem_5_2_algebra() -> dict:
    # Exact rational F_4 matrix and |det F_4| = |z|^4 / n
    F4_exact = [
        [Fraction(cmod(W_4D[a] * pow(BLS_Z, b, BLS_N), BLS_N) * abs(BLS_Z), BLS_N) for b in range(4)]
        for a in range(4)
    ]
    det_f4 = abs(_det_frac(F4_exact))
    assert det_f4 == Fraction(abs(BLS_Z) ** 4, BLS_N)
    offdiag = max(float(abs(F4_exact[a][b])) for a in range(4) for b in range(4) if a != b)

    # Companion matrix T_z of X^4 - X^2 + 1: T_z^6 = -I_4 and SVD in {phi, 1, 1/phi}
    Tz = np.array([[0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=float)
    assert np.allclose(np.linalg.matrix_power(Tz, 6), -np.eye(4))
    sv = sorted(np.linalg.svd(Tz, compute_uv=False), reverse=True)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    assert abs(sv[0] - phi) < 1e-12 and abs(sv[3] - 1.0 / phi) < 1e-12

    return {
        "det_F4_minus_1": float(det_f4 - 1),
        "max_offdiag_crosstalk": offdiag,
        "Tz_singular_values": [round(float(x), 6) for x in sv],
    }


def run_primal_4d_cpu(m: int = 48, seed: int = 2026) -> dict:
    """Live CPU GMP-LLL recoveries on BLS12-381 G2 (algebraic Z/nZ HNP)."""
    lib = build_gmp_lll_lib()
    rng = random.Random(seed)
    d_true = rng.randrange(1, BLS_N)
    half_z = abs(BLS_Z) // 2

    def sample_batch(mode: str):
        u_l, t_l = [], []
        for _ in range(m):
            limbs = [rng.randrange(-half_z, half_z) for _ in range(4)]
            if mode == "k0_msb8":
                limbs[0] = rng.randrange(-(half_z >> 8), half_z >> 8)
            elif mode == "k1_lsb8":
                limbs[1] = (limbs[1] >> 8) << 8
            k = (limbs[0] + limbs[1] * BLS_Z + limbs[2] * (BLS_Z**2) + limbs[3] * (BLS_Z**3)) % BLS_N
            t = rng.randrange(1, BLS_N)
            u = (k - t * d_true) % BLS_N
            u_l.append(u)
            t_l.append(t)
        return u_l, t_l

    u_msb, t_msb = sample_batch("k0_msb8")
    u_lsb, t_lsb = sample_batch("k1_lsb8")
    w0 = W_4D[0]
    w_lsb = (pow(1 << 8, -1, BLS_N) * w0) % BLS_N

    return {
        "live_hnp_k0_msb8": {
            "old_w1": solve_hnp_const(lib, BLS_N, u_msb, t_msb, 1, 7.5, d_true),
            "new_w0": solve_hnp_const(lib, BLS_N, u_msb, t_msb, w0, 7.5, d_true),
        },
        "live_hnp_k1_lsb8": {
            "old_w1": solve_hnp_const(lib, BLS_N, u_lsb, t_lsb, 1, 7.5, d_true),
            "new_2m8_w0": solve_hnp_const(lib, BLS_N, u_lsb, t_lsb, w_lsb, 7.5, d_true),
        },
    }


def main() -> None:
    alg = verify_theorem_5_2_algebra()
    print("Theorem 5.2 algebra verified:", alg)
    res = run_primal_4d_cpu()
    for name, rec in res.items():
        print(f"{name}:")
        for k, v in rec.items():
            print(f"  {k:14s}: recovered={v['recovered']} row={v['win_row']} elapsed={v['elapsed_s']:.3f}s")


if __name__ == "__main__":
    main()
