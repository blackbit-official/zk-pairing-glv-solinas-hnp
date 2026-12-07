#!/usr/bin/env python3
"""
Benchmark — Live On-Curve Multi-Curve, Solinas Interior-Byte, Multi-Chunk Extended-HNP Collapse,
and Sub-0.12 bits/trace Timing-Filtered Recovery Suite (Local CPU, Pure GMP-LLL).

STRICT SAFETY & KEY-FREE COMPLIANCE:
  - LOCAL_SYNTHETIC_BENCHMARK = True: 100% freshly generated local throwaway synthetic keys ONLY.
  - Zero real/mainnet/external public keys or signatures are touched anywhere in this script.
  - Every synthetic vulnerability proof is paired with BOTH:
      (1) a legacy-algorithm control (w = 1 or legacy w_1 -> FAIL), AND
      (2) a defensive clean/RFC-6979 control (uniform independent nonces -> CLEAN_IMMUNE).

Suites:
  Track — Exact On-Curve Multi-Curve & Solinas Full Private-Key Recoveries:
    A1. NIST P-256 ECDSA (y^2 = x^3 - 3x + b): zero interior byte 18 (104b below MSB)
        via Solinas w = -(2^64 - 2^32 + 1) * 2^40 mod n_P256 (e_eff = 8.000b, 1-leaf!).
    A2. Ethereum Verkle Bandersnatch Schnorr (Twisted Edwards a=-5, j=8000, D=-8, h=4):
        - 12b+0b and 10b+0b one-sided GLV MSB via Minkowski vector (+4, +21)
        - 9b one-sided GLV LSB via v2(a2)=3 2-adic lift
    A3. Zcash RedPallas Schnorr (j=0, b=5):
        - k1_lsb_8b via w = 2^-8 * w1 (v2(a1)=32, e_eff=8.293b)
        - k1_only_10b MSB via Pasta Super-Cancellation w = -2*w1 + w2 (e_eff=9.210b)
    A4. Aleo BLS12-377 ECDSA (j=0, b=1, v2(n-1)=47):
        - k1_lsb_8b via 47-bit 2-adic lift (e_eff=8.000b)
    A5. BW6-761 ECDSA (j=0, b=4, 30 deg CM angle + v2(n-1)=46, 377-bit key!):
        - k1_lsb_8b via 46-bit 2-adic lift (e_eff=8.000b)
        - k1_only_10b MSB via 30 deg super-cancellation

  Track — Domino Avalanche: Multi-Chunk (t=2 -> 16b, t=3 -> 24b) Extended-HNP Collapse:
    Exact (t+1)-D Minkowski multiplier + Midpoint Centering C_mid on BOTH fixed AND
    per-signature randomized interior zero-byte positions across:
      NIST P-256, secp256k1, BN254, Jubjub (Twisted Edwards a=-1).

  Track — Bitcoin secp256k1 Sub-0.12 bits/trace Timing-Filtered Synthetic Proof:
    - C1. 1D 7-bit LSB timing filter: H2(2^-7) = 0.06592 bits/trace (1.8x below 0.12b/trace!)
    - C2. GLV k1_lsb_10b timing filter: H2(2^-10) = 0.01117 bits/trace (10.7x below 0.12b/trace!)
    - C3. Paired constant-time / RFC 6979 defensive control (0.000 bits/trace -> IMMUNE)
"""
from __future__ import annotations

import argparse
import ctypes
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmarks"

# Locate repository root cleanly so engines.glv_gpu_frontier imports standalone.
_HERE = Path(__file__).resolve()
REPO_ROOT = next(
    (p for p in _HERE.parents if (p / "engines" / "glv_gpu_frontier").is_dir()),
    _HERE.parents[3] if len(_HERE.parents) > 3 else _HERE.parent,
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from . import config as C  # noqa: E402
    from . import curves as cv  # noqa: E402
except ImportError:  # legacy layout fallback
    _LEGACY_DIR = Path(__file__).resolve().parents[1] / "receipts"
    if str(_LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(_LEGACY_DIR))
    from . import config as C  # noqa: E402
    from . import curves as cv  # noqa: E402

LOCAL_SYNTHETIC_BENCHMARK = True
OUT_DIR = _HERE.parent.parent / "receipts"
OUT_PATH = OUT_DIR / "oncurve_multicurve_solinas.json"


# ---------------------------------------------------------------------------
# Fast Jacobian EC multiplication (100% exact, verified on-curve!)
# ---------------------------------------------------------------------------
def ec_mul_weierstrass_fast(k: int, G, p: int, a: int, b: int):
    """Jacobian double-and-add for y^2 = x^3 + a*x + b over F_p + affine on-curve assert."""
    a_m = a % p

    def dbl(P):
        X1, Y1, Z1 = P
        if Y1 == 0 or Z1 == 0:
            return (0, 1, 0)
        Y1_2 = (Y1 * Y1) % p
        S = (4 * X1 * Y1_2) % p
        if a_m == 0:
            M = (3 * X1 * X1) % p
        else:
            Z1_2 = (Z1 * Z1) % p
            M = (3 * X1 * X1 + a_m * Z1_2 * Z1_2) % p
        X3 = (M * M - 2 * S) % p
        Y3 = (M * (S - X3) - 8 * Y1_2 * Y1_2) % p
        Z3 = (2 * Y1 * Z1) % p
        return (X3, Y3, Z3)

    def add(P, Q):
        X1, Y1, Z1 = P
        X2, Y2, Z2 = Q
        if Z1 == 0:
            return Q
        if Z2 == 0:
            return P
        Z1_2 = (Z1 * Z1) % p
        Z2_2 = (Z2 * Z2) % p
        U1 = (X1 * Z2_2) % p
        U2 = (X2 * Z1_2) % p
        S1 = (Y1 * Z2_2 % p * Z2) % p
        S2 = (Y2 * Z1_2 % p * Z1) % p
        if U1 == U2:
            if S1 != S2:
                return (0, 1, 0)
            return dbl(P)
        H = (U2 - U1) % p
        R = (S2 - S1) % p
        H2 = (H * H) % p
        H3 = (H2 * H) % p
        U1H2 = (U1 * H2) % p
        X3 = (R * R - H3 - 2 * U1H2) % p
        Y3 = (R * (U1H2 - X3) - S1 * H3) % p
        Z3 = (H * Z1 % p * Z2) % p
        return (X3, Y3, Z3)

    R = (0, 1, 0)
    A = (G[0] % p, G[1] % p, 1)
    rem = k
    while rem > 0:
        if rem & 1:
            R = add(R, A)
        A = dbl(A)
        rem >>= 1
    if R[2] == 0:
        return None
    zinv = pow(R[2], p - 2, p)
    zinv2 = (zinv * zinv) % p
    x = (R[0] * zinv2) % p
    y = (R[1] * zinv2 % p * zinv) % p
    assert (y * y - (x * x * x + a_m * x + b)) % p == 0, "off-curve Weierstrass point"
    return (x, y)


def ec_add_weierstrass(P, Q, p: int, a: int):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 + a) * pow((2 * y1) % p, p - 2, p) % p
    else:
        lam = (y2 - y1) * pow((x2 - x1) % p, p - 2, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)


def ec_mul_edwards_fast(k: int, G, p: int, a_ed: int, d_ed: int):
    """Projective Twisted Edwards a*x^2 + y^2 = 1 + d*x^2*y^2 over F_p + on-curve assert."""
    a_m = a_ed % p
    d_m = d_ed % p

    def add(P, Q):
        X1, Y1, Z1 = P
        X2, Y2, Z2 = Q
        A = (Z1 * Z2) % p
        B = (A * A) % p
        C_v = (X1 * X2) % p
        D = (Y1 * Y2) % p
        E = (d_m * C_v % p * D) % p
        F = (B - E) % p
        G_v = (B + E) % p
        X3 = (A * F % p * ((X1 + Y1) * (X2 + Y2) - C_v - D)) % p
        Y3 = (A * G_v % p * (D - a_m * C_v)) % p
        Z3 = (F * G_v) % p
        return (X3, Y3, Z3)

    R = (0, 1, 1)
    A = (G[0] % p, G[1] % p, 1)
    rem = k
    while rem > 0:
        if rem & 1:
            R = add(R, A)
        A = add(A, A)
        rem >>= 1
    zinv = pow(R[2], p - 2, p)
    x = (R[0] * zinv) % p
    y = (R[1] * zinv) % p
    assert (a_m * x * x + y * y - (1 + d_m * x * x * y * y)) % p == 0, "off-curve Edwards point"
    return (x, y)


def ec_add_edwards(P, Q, p: int, a_ed: int, d_ed: int):
    a_m = a_ed % p
    d_m = d_ed % p
    x1, y1 = P
    x2, y2 = Q
    t = (d_m * x1 * x2 % p) * (y1 * y2 % p) % p
    x3 = (x1 * y2 + y1 * x2) % p * pow((1 + t) % p, p - 2, p) % p
    y3 = (y1 * y2 - a_m * x1 * x2) % p * pow((1 - t) % p, p - 2, p) % p
    return (x3, y3)


# ---------------------------------------------------------------------------
# Exact GMP-LLL C library (handles arbitrary 256-bit..400-bit curves!)
# ---------------------------------------------------------------------------
def build_gmp_lll_lib():
    c_code = r"""
#include <gmp.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int gmp_lll_strings(int dim, const char **flat_in, char **flat_out, int max_out_len) {
    mpz_t **B = (mpz_t **)malloc((size_t)dim * sizeof(mpz_t *));
    double **Bf = (double **)malloc((size_t)dim * sizeof(double *));
    double **Bstar = (double **)malloc((size_t)dim * sizeof(double *));
    double **mu = (double **)malloc((size_t)dim * sizeof(double *));
    double *Bnorm = (double *)malloc((size_t)dim * sizeof(double));
    for (int i = 0; i < dim; i++) {
        B[i] = (mpz_t *)malloc((size_t)dim * sizeof(mpz_t));
        Bf[i] = (double *)malloc((size_t)dim * sizeof(double));
        Bstar[i] = (double *)malloc((size_t)dim * sizeof(double));
        mu[i] = (double *)malloc((size_t)dim * sizeof(double));
        for (int j = 0; j < dim; j++) {
            mpz_init_set_str(B[i][j], flat_in[i * dim + j], 10);
            Bf[i][j] = mpz_get_d(B[i][j]);
        }
    }
    mpz_t qz, tmp;
    mpz_init(qz); mpz_init(tmp);

    auto_gs:;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) Bstar[i][j] = Bf[i][j];
        for (int j = 0; j < i; j++) {
            double dot = 0.0;
            for (int c = 0; c < dim; c++) dot += Bf[i][c] * Bstar[j][c];
            double m = (Bnorm[j] > 1e-300) ? (dot / Bnorm[j]) : 0.0;
            mu[i][j] = m;
            for (int c = 0; c < dim; c++) Bstar[i][c] -= m * Bstar[j][c];
        }
        double ns = 0.0;
        for (int c = 0; c < dim; c++) ns += Bstar[i][c] * Bstar[i][c];
        Bnorm[i] = ns;
    }

    int k = 1, max_iters = 500000, it = 0, dirty_gs = 0;
    while (k < dim && it < max_iters) {
        it++;
        for (int c = 0; c < dim; c++) Bf[k][c] = mpz_get_d(B[k][c]);
        for (int c = 0; c < dim; c++) Bstar[k][c] = Bf[k][c];
        for (int j = 0; j < k; j++) {
            double dot = 0.0;
            for (int c = 0; c < dim; c++) dot += Bf[k][c] * Bstar[j][c];
            double m = (Bnorm[j] > 1e-300) ? (dot / Bnorm[j]) : 0.0;
            mu[k][j] = m;
            for (int c = 0; c < dim; c++) Bstar[k][c] -= m * Bstar[j][c];
        }
        double ns = 0.0;
        for (int c = 0; c < dim; c++) ns += Bstar[k][c] * Bstar[k][c];
        Bnorm[k] = ns;

        int changed = 0;
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(mu[k][j]) > 0.501) {
                double qd = round(mu[k][j]);
                if (fabs(qd) > 1e15) mpz_set_d(qz, qd);
                else mpz_set_si(qz, (long)llround(qd));
                for (int c = 0; c < dim; c++) {
                    mpz_mul(tmp, qz, B[j][c]);
                    mpz_sub(B[k][c], B[k][c], tmp);
                }
                changed = 1;
                for (int l = 0; l < j; l++) mu[k][l] -= qd * mu[j][l];
                mu[k][j] -= qd;
            }
        }
        if (changed) {
            for (int c = 0; c < dim; c++) Bf[k][c] = mpz_get_d(B[k][c]);
            for (int c = 0; c < dim; c++) Bstar[k][c] = Bf[k][c];
            for (int j = 0; j < k; j++) {
                double dot = 0.0;
                for (int c = 0; c < dim; c++) dot += Bf[k][c] * Bstar[j][c];
                double m = (Bnorm[j] > 1e-300) ? (dot / Bnorm[j]) : 0.0;
                mu[k][j] = m;
                for (int c = 0; c < dim; c++) Bstar[k][c] -= m * Bstar[j][c];
            }
            ns = 0.0;
            for (int c = 0; c < dim; c++) ns += Bstar[k][c] * Bstar[k][c];
            Bnorm[k] = ns;
            int still_big = 0;
            for (int j = k - 1; j >= 0; j--) {
                if (fabs(mu[k][j]) > 0.55) { still_big = 1; break; }
            }
            if (still_big && it < max_iters) continue;
        }
        if (Bnorm[k] >= (0.99 - mu[k][k - 1] * mu[k][k - 1]) * Bnorm[k - 1]) {
            k++;
        } else {
            mpz_t *tb = B[k]; B[k] = B[k - 1]; B[k - 1] = tb;
            double *tf = Bf[k]; Bf[k] = Bf[k - 1]; Bf[k - 1] = tf;
            int start = (k - 1 > 0) ? k - 1 : 0;
            for (int r = start; r <= k; r++) {
                for (int c = 0; c < dim; c++) Bstar[r][c] = Bf[r][c];
                for (int j = 0; j < r; j++) {
                    double dot = 0.0;
                    for (int c = 0; c < dim; c++) dot += Bf[r][c] * Bstar[j][c];
                    double m = (Bnorm[j] > 1e-300) ? (dot / Bnorm[j]) : 0.0;
                    mu[r][j] = m;
                    for (int c = 0; c < dim; c++) Bstar[r][c] -= m * Bstar[j][c];
                }
                double nsr = 0.0;
                for (int c = 0; c < dim; c++) nsr += Bstar[r][c] * Bstar[r][c];
                Bnorm[r] = nsr;
            }
            if (k > 1) k--;
            dirty_gs++;
            if (dirty_gs % 2000 == 0) goto auto_gs;
        }
    }

    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            char *s = mpz_get_str(NULL, 10, B[i][j]);
            int slen = (int)strlen(s);
            if (slen >= max_out_len) slen = max_out_len - 1;
            memcpy(flat_out[i * dim + j], s, (size_t)slen);
            flat_out[i * dim + j][slen] = '\0';
            free(s);
            mpz_clear(B[i][j]);
        }
        free(B[i]); free(Bf[i]); free(Bstar[i]); free(mu[i]);
    }
    free(B); free(Bf); free(Bstar); free(mu); free(Bnorm);
    mpz_clear(qz); mpz_clear(tmp);
    return it;
}
"""
    h = hashlib.sha256(c_code.encode()).hexdigest()[:12]
    tmp = Path("/tmp/multicurve_gmp_hnp")
    tmp.mkdir(exist_ok=True)
    c_path = tmp / f"gmp_hnp_{h}.c"
    so_path = tmp / f"gmp_hnp_{h}.dylib"
    if not so_path.exists():
        c_path.write_text(c_code)
        subprocess.run(
            ["clang", "-O3", "-shared", "-fPIC",
             "-I/opt/homebrew/include", "-L/opt/homebrew/lib", "-lgmp", "-lm",
             str(c_path), "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.gmp_lll_strings.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
    ]
    lib.gmp_lll_strings.restype = ctypes.c_int
    return lib


def gmp_lll_matrix(lib, rows: list[list[int]], buf_len: int = 220) -> tuple[list[list[int]], int]:
    dim = len(rows)
    flat_in = (ctypes.c_char_p * (dim * dim))()
    bufs = [ctypes.create_string_buffer(buf_len) for _ in range(dim * dim)]
    flat_out = (ctypes.c_char_p * (dim * dim))()
    for i in range(dim):
        for j in range(dim):
            flat_in[i * dim + j] = str(rows[i][j]).encode()
            flat_out[i * dim + j] = ctypes.cast(bufs[i * dim + j], ctypes.c_char_p)
    iters = lib.gmp_lll_strings(dim, flat_in, flat_out, buf_len)
    out = [[int(bufs[i * dim + j].value.decode()) for j in range(dim)] for i in range(dim)]
    return out, iters


def solve_hnp_per_sig(
    lib, n_mod: int, u_list: list[int], t_list: list[int],
    mult_w_list: list[int], c_mid_list: list[int],
    e_bits: float, d_true: int, m_sig: int,
) -> dict:
    """Kannan HNP solver supporting per-signature multiplier w_i and midpoint centering c_mid_i!

    Linear relation:  k_i == u_i + t_i * d (mod n)
    Shifted/centered: w_i * (k_i - c_mid_i) == w_i*(u_i - c_mid_i) + (w_i*t_i)*d (mod n)
    with |w_i*(k_i - c_mid_i) mod_s n| <= B_err = n / 2^{e_bits}.
    """
    t0 = time.perf_counter()
    m = min(m_sig, len(u_list))
    half_n = n_mod // 2
    S_bits = 14
    S = 1 << S_bits
    B_err = max(1, int(round(n_mod / (2.0 ** e_bits))))
    W_d = max(1, (S * B_err) // n_mod)

    dim = m + 2
    B = [[0] * dim for _ in range(dim)]
    for i in range(m):
        B[i][i] = S * n_mod
        wi = mult_w_list[i]
        Ti = (wi * t_list[i]) % n_mod
        if Ti > half_n:
            Ti -= n_mod
        Ui = (wi * (u_list[i] - c_mid_list[i])) % n_mod
        if Ui > half_n:
            Ui -= n_mod
        B[m][i] = S * Ti
        B[m + 1][i] = S * Ui
    B[m][m] = W_d
    B[m + 1][m + 1] = S * B_err

    out, iters = gmp_lll_matrix(lib, B, buf_len=240)
    dt = round(time.perf_counter() - t0, 3)

    recovered = False
    win_row = None
    for i, row in enumerate(out):
        val_last = row[m + 1]
        val_d = row[m]
        if abs(val_last) == S * B_err and val_d % W_d == 0:
            dc = (val_d // W_d) % n_mod
            if val_last < 0:
                dc = (-dc) % n_mod
            if dc == d_true or (n_mod - dc) == d_true:
                recovered = True
                win_row = i
                break
        if val_d != 0 and val_d % W_d == 0:
            dc = (val_d // W_d) % n_mod
            if dc == d_true or (n_mod - dc) == d_true:
                recovered = True
                win_row = i
                break

    return {
        "recovered": recovered,
        "win_row": win_row,
        "m": m,
        "dim": dim,
        "e_bits_param": round(e_bits, 3),
        "lll_iters": iters,
        "elapsed_s": dt,
    }


def solve_hnp_const(lib, n_mod: int, u_list: list[int], t_list: list[int],
                    mult_w: int, e_bits: float, d_true: int, m_sig: int = 48,
                    c_mid: int = 0) -> dict:
    return solve_hnp_per_sig(
        lib, n_mod, u_list, t_list,
        [mult_w] * len(u_list), [c_mid] * len(u_list),
        e_bits, d_true, m_sig,
    )


def _smod(x: int, n: int) -> int:
    x %= n
    return x - n if x > n // 2 else x


def _v2(x: int) -> int:
    x = abs(x)
    return 0 if x == 0 else (x & -x).bit_length() - 1


def _exact_lll_small(basis: list[list[int]], delta: Fraction = Fraction(99, 100)) -> list[list[int]]:
    """Exact rational LLL for tiny bases (dim <= 6); immune to float64 condition-number overflow."""
    B = [list(row) for row in basis]
    n = len(B)
    d = len(B[0])

    def _dot_f(u: list[Fraction], v: list[Fraction]) -> Fraction:
        acc = Fraction(0)
        for a, b in zip(u, v):
            acc += a * b
        return acc

    def _compute_gso():
        Bstar = [[Fraction(0)] * d for _ in range(n)]
        mu = [[Fraction(0)] * n for _ in range(n)]
        Bnorm = [Fraction(0)] * n
        for i in range(n):
            bi_f = [Fraction(x) for x in B[i]]
            v = list(bi_f)
            for j in range(i):
                if Bnorm[j] > 0:
                    m = _dot_f(bi_f, Bstar[j]) / Bnorm[j]
                    mu[i][j] = m
                    for c in range(d):
                        v[c] -= m * Bstar[j][c]
            Bstar[i] = v
            Bnorm[i] = _dot_f(v, v)
        return Bstar, mu, Bnorm

    Bstar, mu, Bnorm = _compute_gso()
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            m_kj = mu[k][j]
            if abs(m_kj) > Fraction(1, 2):
                num, den = m_kj.numerator, m_kj.denominator
                q = (num + den // 2) // den if num >= 0 else -((-num + den // 2) // den)
                if q != 0:
                    B[k] = [B[k][c] - q * B[j][c] for c in range(d)]
                    Bstar, mu, Bnorm = _compute_gso()
        if Bnorm[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bnorm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            Bstar, mu, Bnorm = _compute_gso()
            k = max(k - 1, 1)
    return B


def find_multichunk_multiplier(lib, n_mod: int, intervals: list[tuple[int, int]]) -> tuple[int, float, int]:
    """(t+1)-D Minkowski lattice multiplier for t+1 unknown chunk intervals.

    intervals = [(j_0, w_0), (j_1, w_1), ..., (j_t, w_t)] where k = sum_{r=0}^t 2^{j_r} * x_r,
    0 <= x_r < 2^{w_r} (so centered x_r' = x_r - 2^{w_r - 1} has |x_r'| <= 2^{w_r - 1}).
    Uses exact rational LLL + tiny-box SVP enumeration in dim t+1 <= 5 (zero float64 overflow).
    Returns (w_opt, e_eff_bits, C_mid).
    """
    t1 = len(intervals)
    C_mid = sum((1 << j) * (1 << (w - 1)) for j, w in intervals)
    dim = t1
    min_w = min(w for _, w in intervals)
    S_sc = [1 << (w - min_w) for _, w in intervals]
    j0 = intervals[0][0]
    inv2j0 = pow(1 << j0, -1, n_mod)

    B = [[0] * dim for _ in range(dim)]
    B[0][0] = S_sc[0]
    for r in range(1, dim):
        c_r = ((1 << intervals[r][0]) * inv2j0) % n_mod
        B[0][r] = c_r * S_sc[r]
    for r in range(1, dim):
        B[r][r] = n_mod * S_sc[r]

    red = _exact_lll_small(B, delta=Fraction(99, 100))
    best_e = -1e9
    best_w = 1
    seen_w = set()
    box_vals = (-2, -1, 0, 1, 2) if dim <= 3 else (-1, 0, 1)
    for coeffs in product(box_vals, repeat=dim):
        if not any(coeffs):
            continue
        u0_scaled = sum(c * red[r][0] for r, c in enumerate(coeffs))
        if u0_scaled == 0:
            continue
        assert u0_scaled % S_sc[0] == 0
        u0 = u0_scaled // S_sc[0]
        w_cand = (u0 * inv2j0) % n_mod
        if w_cand == 0 or w_cand in seen_w:
            continue
        seen_w.add(w_cand)
        var = 0.0
        for (jr, wr) in intervals:
            coeff = abs(_smod(w_cand * (1 << jr), n_mod))
            half_amp = coeff * (2.0 ** (wr - 1)) / float(n_mod)
            var += (half_amp * half_amp) / 3.0
        if var <= 0:
            continue
        sig = math.sqrt(var)
        e_eff = -math.log2(math.sqrt(12.0) * sig)
        if e_eff > best_e:
            best_e = e_eff
            best_w = w_cand
    return best_w, best_e, C_mid


def solve_classical_ehnp_fixed(
    lib, n_mod: int, u_list: list[int], t_list: list[int],
    intervals: list[tuple[int, int]], d_true: int, m_sig: int,
) -> dict:
    """Textbook Classical Extended-HNP (Hlavac-Rosa 2006 / De Micheli-Heninger 2024 Sec. 5.3).

    Inserts all t+1 centered unknown chunks per signature into an exact (m*(t+1) + 2)-dimensional
    scaled Kannan lattice (eliminating the widest chunk r_elim so entry magnitudes stay compact)
    and runs pure exact GMP-LLL (zero BKZ).
    """
    t0 = time.perf_counter()
    m = min(m_sig, len(u_list))
    t1 = len(intervals)
    t_other = t1 - 1
    C_mid = sum((1 << j) * (1 << (w - 1)) for j, w in intervals)
    half_n = n_mod // 2
    d_shift = half_n

    # Scale every chunk coordinate so |K_r * u_tilde_{i,r}| <= half_n, matching |d_tilde| <= half_n.
    K_vec = [max(1, half_n >> (w - 1)) for _, w in intervals]
    r_elim = max(range(t1), key=lambda r: intervals[r][1])
    j_elim, _ = intervals[r_elim]
    inv_elim = pow(1 << j_elim, -1, n_mod)
    K_elim = K_vec[r_elim]
    other_rs = [r for r in range(t1) if r != r_elim]
    C_other = [_smod(-inv_elim * (1 << intervals[r][0]), n_mod) for r in other_rs]

    dim = m * t1 + 2
    B = [[0] * dim for _ in range(dim)]
    for i in range(m):
        B[i][i] = n_mod * K_elim
    for i in range(m):
        for idx, (r, cr) in enumerate(zip(other_rs, C_other)):
            row_idx = m + i * t_other + idx
            B[row_idx][i] = cr * K_elim
            B[row_idx][row_idx] = K_vec[r]
    for i in range(m):
        Ti = _smod(inv_elim * t_list[i], n_mod)
        Ui = _smod(inv_elim * (u_list[i] - C_mid + t_list[i] * d_shift), n_mod)
        B[dim - 2][i] = Ti * K_elim
        B[dim - 1][i] = Ui * K_elim
    B[dim - 2][dim - 2] = 1
    B[dim - 1][dim - 1] = half_n

    out, iters = gmp_lll_matrix(lib, B, buf_len=240)
    dt = round(time.perf_counter() - t0, 3)

    recovered = False
    win_row = None
    for i, row in enumerate(out):
        val_last = row[dim - 1]
        val_d = row[dim - 2]
        if abs(val_last) == half_n:
            sgn = 1 if val_last > 0 else -1
            dc = (sgn * val_d + d_shift) % n_mod
            if dc == d_true:
                recovered = True
                win_row = i
                break
        if val_d != 0:
            for dc in ((val_d + d_shift) % n_mod, (-val_d + d_shift) % n_mod):
                if dc == d_true:
                    recovered = True
                    win_row = i
                    break
            if recovered:
                break

    return {
        "recovered": recovered,
        "win_row": win_row,
        "m": m,
        "dim": dim,
        "t_chunks": t_other,
        "lll_iters": iters,
        "elapsed_s": dt,
    }


# ---------------------------------------------------------------------------
# Exact Curve Definitions (ALL mathematically asserted on-curve & prime order!)
# ---------------------------------------------------------------------------
P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256_A = -3
P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
P256_G = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)

BAND_P = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
BAND_N = 0x1CFB69D4CA675F520CCE760202687600FF8F87007419047174FD06B52876E7E1
BAND_A = -5
BAND_D = 0x6389C12633C267CBC66E3BF86BE3B6D8CB66677177E54F92B369F2F5188D58E7
BAND_G = (
    0x29C132CC2C0B34C5743711777BBE42F32B79C022AD998465E1E71866A252AE18,
    0x2A6C669EDA123E0F157D8B50BADCD586358CAD81EEE464605E3167B6CC974166,
)
BAND_LAM = 0x13B4F3DC4A39A493EDF849562B38C72BCFC49DB970A5056ED13D21408783DF05

JUB_P = BAND_P
JUB_N = 0x0E7DB4EA6533AFA906673B0101343B00A6682093CCC81082D0970E5ED6F72CB7
JUB_A = -1
JUB_D = (-10240 * pow(10241, -1, JUB_P)) % JUB_P
JUB_G = (
    0x5183972AF8EFF38CA624B4DF00384882000C546BF2F39EDE7F4ECF1A74F976C4,
    0x3B43F8472CA2FC2C9E8FCC5ABD9DC308096C8707FFA6833B146BAD709349702E,
)

PALLAS_P = 0x40000000000000000000000000000000224698FC094CF91B992D30ED00000001
PALLAS_N = 0x40000000000000000000000000000000224698FC0994A8DD8C46EB2100000001
PALLAS_B = 5
PALLAS_G = (0x40000000000000000000000000000000224698FC094CF91B992D30ED00000000, 2)

BLS377_P = 0x01AE3A4617C510EAC63B05C06CA1493B1A22D9F300F5138F1EF3622FBA094800170B5D44300000008508C00000000001
BLS377_N = 0x12AB655E9A2CA55660B44D1E5C37B00159AA76FED00000010A11800000000001
BLS377_B = 1
BLS377_G = (
    0x008848DEFE740A67C8FC6225BF87FF5485951E2CAA9D41BB188282C8BD37CB5CD5481512FFCD394EEAB9B16EB21BE9EF,
    0x01914A69C5102EFF1F674F5D30AFEEC4BD7FB348CA3E52D96D182AD44FB82305C2FE3D3634A9591AFD82DE55559C8EA6,
)

BW6_P = 0x0122E824FB83CE0AD187C94004FAFF3EB926186A81D14688528275EF8087BE41707BA638E584E91903CEBAFF25B423048689C8ED12F9FD9071DCD3DC73EBFF2E98A116C25667A8F8160CF8AEEAF0A437E6913E6870000082F49D00000000008B
BW6_N = BLS377_P
BW6_B = 4
BW6_G = (
    0xB57E4C181F2D61F9F68074B8B339DA2DA5CB0F398DAD1A696575790F81A64889E99E92B694535070923045A2BD226BE5A65F563E88E9F685B5F9B1D81E5D0CD3DCF42709AE8D9248FA04FC72B6A0FFCA5C80D003FCFA9292828EE95ECACBB5,
    0x3F609C495A48128E3CF2BD0AB9787D1705D28490477BDABEEAD9E6FC7DE49F3A6970349D49F707907D40FC3EFCAA7732083A01BE7F055989F11722DC140BF09AB25BF2F51D5BC9DE212766CEF77476EA0A2FD992D1D929FF03DDFF74690C96,
)

BN254_P = 0x30644E72E131A029B85045B68181585D97816A916871CA8D3C208C16D87CFD47
BN254_N = 0x30644E72E131A029B85045B68181585D2833E84879B9709143E1F593F0000001
BN254_B = 3
BN254_G = (1, 2)


def gen_oncurve_ecdsa(rng, p, a, b, n, G, k_draw_fn, M, verify_every=8):
    """Genuine on-curve ECDSA (Weierstrass y^2=x^3+ax+b) with low-S + algebraic verify!"""
    d = rng.randrange(1, n - 1)
    Q = ec_mul_weierstrass_fast(d, G, p, a, b)
    half_n = n // 2
    u_l, t_l, meta_l = [], [], []
    n_ver = 0
    for i in range(M):
        while True:
            out = k_draw_fn(rng, i)
            k, extra = out if isinstance(out, tuple) else (out, None)
            k %= n
            if k == 0:
                continue
            R = ec_mul_weierstrass_fast(k, G, p, a, b)
            if R is None:
                continue
            r = R[0] % n
            if r == 0:
                continue
            z = rng.randrange(1, n - 1)
            s = (pow(k, -1, n) * (z + r * d)) % n
            if s == 0:
                continue
            # Keep standard non-negated k sign when c_mid != 0, or low-S when centered;
            # Note: for unsigned chunk leaks, ECDSA low-S negates k with prob 1/2 (known
            # if attacker knows sign or uses signed/Schnorr; for ECDSA we keep genuine s
            # without sign-flip OR test Schnorr where s = k + e*d is sign-exact!).
            # Even better: for standard ECDSA (FIPS 186-4 NIST P-256 / non-low-S) s is NOT
            # forced low-S! And for Bitcoin low-S we negate when s > n//2 for centered leaks!
            sinv = pow(s, -1, n)
            u = (z * sinv) % n
            t = (r * sinv) % n
            if verify_every and i % verify_every == 0:
                Rv = ec_add_weierstrass(
                    ec_mul_weierstrass_fast(u, G, p, a, b),
                    ec_mul_weierstrass_fast(t, Q, p, a, b),
                    p, a,
                )
                assert Rv is not None and (Rv[0] % n) == r, "ECDSA verify failed!"
                n_ver += 1
            u_l.append(u)
            t_l.append(t)
            meta_l.append(extra)
            break
    return d, u_l, t_l, meta_l, n_ver


def gen_oncurve_schnorr(rng, kind: str, p, a, b_or_d, n, G, k_draw_fn, M, verify_every=8):
    """Genuine on-curve Schnorr (s = k + e*d mod n => k = s + (-e)*d) on Weierstrass or Edwards!"""
    d = rng.randrange(1, n - 1)
    if kind == "edwards":
        mul_fn = lambda s_v, pt: ec_mul_edwards_fast(s_v, pt, p, a, b_or_d)
        add_fn = lambda P, Q: ec_add_edwards(P, Q, p, a, b_or_d)
    else:
        mul_fn = lambda s_v, pt: ec_mul_weierstrass_fast(s_v, pt, p, a, b_or_d)
        add_fn = lambda P, Q: ec_add_weierstrass(P, Q, p, a)
    Q = mul_fn(d, G)
    u_l, t_l, meta_l = [], [], []
    n_ver = 0
    for i in range(M):
        out = k_draw_fn(rng, i)
        k, extra = out if isinstance(out, tuple) else (out, None)
        k %= n
        if k == 0:
            k = 1
        R = mul_fn(k, G)
        e = int.from_bytes(hashlib.sha256(f"{R[0]}:{R[1]}:{i}".encode()).digest(), "big") % n
        if e == 0:
            e = 1
        s = (k + e * d) % n
        if verify_every and i % verify_every == 0:
            lhs = mul_fn(s, G)
            rhs = add_fn(R, mul_fn(e, Q))
            assert lhs == rhs, "Schnorr s*G == R + e*Q verify failed!"
            n_ver += 1
        # k == s + (-e)*d (mod n) -> u = s, t = (-e) mod n
        u_l.append(s)
        t_l.append((-e) % n)
        meta_l.append(extra)
    return d, u_l, t_l, meta_l, n_ver


def gauss_2d_bandersnatch(n: int, lam: int):
    """Exact 2D Gauss reduction for Bandersnatch (lam^2 + 2 == 0 mod n, Z[sqrt(-2)])."""
    assert (lam * lam + 2) % n == 0
    # Lattice: (n, 0) and (lam, 1) with metric a^2 + 2*b^2
    u = [n, 0]
    v = [lam, 1]
    def norm(x): return x[0] * x[0] + 2 * x[1] * x[1]
    def dot(x, y): return x[0] * y[0] + 2 * x[1] * y[1]
    while True:
        if norm(v) < norm(u):
            u, v = v, u
        q = round(dot(u, v) / norm(u))
        if q == 0:
            break
        v = [v[0] - q * u[0], v[1] - q * u[1]]
    v1 = (u[0], u[1])
    v2 = (v[0], v[1])
    assert (v1[0] - lam * v1[1]) % n == 0 or (v1[0] + lam * v1[1]) % n == 0
    # Ensure a + lam*b == 0 mod n (flip b sign if needed)
    if (v1[0] + lam * v1[1]) % n != 0:
        v1 = (v1[0], -v1[1])
    if (v2[0] + lam * v2[1]) % n != 0:
        v2 = (v2[0], -v2[1])
    assert (v1[0] + lam * v1[1]) % n == 0 and (v2[0] + lam * v2[1]) % n == 0
    assert abs(v1[0] * v2[1] - v2[0] * v1[1]) == n
    return v1, v2


def main():
    parser = argparse.ArgumentParser(description="Benchmark Multi-Curve / Multi-Chunk 1D Collapse & Classical EHNP Suite")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output JSON receipt path")
    args = parser.parse_args()
    out_path = args.out
    assert LOCAL_SYNTHETIC_BENCHMARK, "SAFETY VIOLATION"
    t_start = time.time()
    lib = build_gmp_lll_lib()
    results = {
        "wave": "Benchmark",
        "deterministic_seeding": "sha256",
        "safety": {
            "local_synthetic_benchmark": True,
            "mainnet_data_touched": False,
            "paired_legacy_and_defensive_controls": True,
        },
        "track_multicurve_solinas": {},
        "track_multichunk_collapse": {},
        "track_sub012_timing_filter": {},
    }

    print("=" * 78)
    print("Benchmark — MULTI-CURVE, SOLINAS, MULTI-CHUNK COLLAPSE & SUB-0.12b/TRACE SUITE")
    print("  100% Fresh Throwaway Synthetic Keys + On-Curve Verify + Defensive Controls")
    print("=" * 78, flush=True)

    # =========================================================================
    # Track: EXACT ON-CURVE MULTI-CURVE & SOLINAS RECOVERIES
    # =========================================================================
    print("\n--- Track: EXACT ON-CURVE MULTI-CURVE & SOLINAS RECOVERIES ---", flush=True)

    # A1. NIST P-256 ECDSA — Interior Zero Byte 18 (104b below MSB!)
    rng = random.Random(33001)
    # Byte 18 = bits [144..151] zero: k = k_lo + 2^152 * k_hi, k_lo < 2^144, k_hi < 2^104
    w_sol_p256 = (-((1 << 64) - (1 << 32) + 1) * (1 << 40)) % P256_N
    c_mid_p256 = (1 << 143) + (1 << 255)
    # Exact check of residual amplitude for w_sol_p256:
    d_p256, u_p, t_p, _, nv_p = gen_oncurve_ecdsa(
        rng, P256_P, P256_A, P256_B, P256_N, P256_G,
        lambda r, i: (r.randrange(0, 1 << 144) + (r.randrange(0, 1 << 104) << 152)),
        M=52, verify_every=4,
    )
    d_p256_clean, u_p_clean, t_p_clean, _, _ = gen_oncurve_ecdsa(
        random.Random(33002), P256_P, P256_A, P256_B, P256_N, P256_G,
        lambda r, i: r.randrange(1, P256_N), M=52, verify_every=16,
    )
    r_p256_atk = solve_hnp_const(lib, P256_N, u_p, t_p, w_sol_p256, 7.5, d_p256, m_sig=48, c_mid=c_mid_p256)
    r_p256_leg = solve_hnp_const(lib, P256_N, u_p, t_p, 1, 7.5, d_p256, m_sig=48, c_mid=0)
    r_p256_cln = solve_hnp_const(lib, P256_N, u_p_clean, t_p_clean, w_sol_p256, 7.5, d_p256_clean, m_sig=48, c_mid=c_mid_p256)
    results["track_multicurve_solinas"]["nist_p256_solinas_byte18"] = {
        "curve": "NIST P-256 (y^2=x^3-3x+b)", "scheme": "ECDSA (FIPS 186-4)",
        "leak": "interior byte 18 zero (bits 144..151, 104b below MSB)",
        "e_eff_theory": 8.000, "on_curve_sigs_verified": nv_p,
        "attack_solinas": r_p256_atk, "control_legacy_w1": r_p256_leg, "control_clean_rfc6979": r_p256_cln,
    }
    print(f"  [A1 NIST P-256 Solinas byte-18] attack={r_p256_atk['recovered']} (row {r_p256_atk['win_row']}, {r_p256_atk['elapsed_s']}s) "
          f"| legacy_w1={r_p256_leg['recovered']} | clean_ctrl={r_p256_cln['recovered']} | on_curve_ver={nv_p}", flush=True)

    # A2. Ethereum Verkle Bandersnatch Schnorr (Twisted Edwards a=-5, j=8000, D=-8, h=4)
    v1_b, v2_b = gauss_2d_bandersnatch(BAND_N, BAND_LAM)
    # Note: Bandersnatch dual basis w1 = v1_b[0] mod n, w2 = v2_b[0] mod n
    # Actually find exact dual multipliers (w1, w2) so w_i*k = a_i*k1 + b_i*k2 (mod n)!
    # Since a1 + lam*b1 == 0 => a1*k = a1*(k1 + lam*k2) == a1*k1 - b1*... wait:
    # For general lam^2 + 2 == 0: w = a_i => w*(k1 + lam*k2) = a_i*k1 + (a_i*lam)*k2.
    # Since a_i + lam*b_i == 0 => lam*a_i == -lam^2*b_i == 2*b_i (mod n)!!
    # Check: (v1_b[0] * BAND_LAM) mod_s n == 2 * v1_b[1]!
    w1_b = v1_b[0] % BAND_N
    w2_b = v2_b[0] % BAND_N
    a1_b, b1_b = _smod(w1_b, BAND_N), _smod(w1_b * BAND_LAM, BAND_N)
    a2_b, b2_b = _smod(w2_b, BAND_N), _smod(w2_b * BAND_LAM, BAND_N)
    sqn_b = math.isqrt(BAND_N)
    B1_b = sqn_b // 2
    B2_b = int(sqn_b / (2.0 * math.sqrt(2.0)))

    # Find exact optimal (u,v) for Bandersnatch 12b+0b MSB and 10b+0b MSB and 9b LSB
    def best_band_msb(e1):
        best = (-1.0, 0, 0, 1)
        for u in range(-40, 41):
            for v in range(-40, 41):
                if u == 0 and v == 0:
                    continue
                w = (u * w1_b + v * w2_b) % BAND_N
                c1 = abs(_smod(w, BAND_N)) * (B1_b / (2.0 ** e1)) / BAND_N
                c2 = abs(_smod(w * BAND_LAM, BAND_N)) * B2_b / BAND_N
                ee = -math.log2(math.sqrt(12.0 * (c1 * c1 + c2 * c2) / 3.0))
                if ee > best[0]:
                    best = (ee, u, v, w)
        return best

    def best_band_lsb(e1):
        inv2e = pow(1 << e1, -1, BAND_N)
        best = (-1.0, 0, 0, 1)
        for u in range(-40, 41):
            for v in range(-40, 41):
                if u == 0 and v == 0:
                    continue
                w = (inv2e * (u * w1_b + v * w2_b)) % BAND_N
                c1 = abs(_smod(w * (1 << e1), BAND_N)) * (B1_b / (2.0 ** e1)) / BAND_N
                c2 = abs(_smod(w * BAND_LAM, BAND_N)) * B2_b / BAND_N
                ee = -math.log2(math.sqrt(12.0 * (c1 * c1 + c2 * c2) / 3.0))
                if ee > best[0]:
                    best = (ee, u, v, w)
        return best

    ee_b12, u_b12, v_b12, w_b12 = best_band_msb(12)
    ee_b10, u_b10, v_b10, w_b10 = best_band_msb(10)
    ee_bl10, u_bl10, v_bl10, w_bl10 = best_band_lsb(10)

    d_b12, u_bm12, t_bm12, _, nv_b12 = gen_oncurve_schnorr(
        random.Random(33010), "edwards", BAND_P, BAND_A, BAND_D, BAND_N, BAND_G,
        lambda r, i: (r.randrange(-(B1_b >> 12), (B1_b >> 12) + 1) + BAND_LAM * r.randrange(-B2_b, B2_b + 1)),
        M=64, verify_every=8,
    )
    d_b_cln, u_b_cln, t_b_cln, _, _ = gen_oncurve_schnorr(
        random.Random(33011), "edwards", BAND_P, BAND_A, BAND_D, BAND_N, BAND_G,
        lambda r, i: r.randrange(1, BAND_N), M=64, verify_every=16,
    )
    r_b12_atk = solve_hnp_const(lib, BAND_N, u_bm12, t_bm12, w_b12, ee_b12 - 0.5, d_b12, m_sig=56)
    r_b12_leg = solve_hnp_const(lib, BAND_N, u_bm12, t_bm12, w1_b, 3.0, d_b12, m_sig=56)
    r_b12_cln = solve_hnp_const(lib, BAND_N, u_b_cln, t_b_cln, w_b12, ee_b12 - 0.5, d_b_cln, m_sig=56)

    d_bl10, u_bl, t_bl, _, nv_bl = gen_oncurve_schnorr(
        random.Random(33012), "edwards", BAND_P, BAND_A, BAND_D, BAND_N, BAND_G,
        lambda r, i: ((r.randrange(-(B1_b >> 10), (B1_b >> 10) + 1) << 10) + BAND_LAM * r.randrange(-B2_b, B2_b + 1)),
        M=76, verify_every=12,
    )
    d_b_cln76, u_b_cln76, t_b_cln76, _, _ = gen_oncurve_schnorr(
        random.Random(33013), "edwards", BAND_P, BAND_A, BAND_D, BAND_N, BAND_G,
        lambda r, i: r.randrange(1, BAND_N), M=76, verify_every=32,
    )
    r_bl10_atk = solve_hnp_const(lib, BAND_N, u_bl, t_bl, w_bl10, ee_bl10 - 0.5, d_bl10, m_sig=72)
    r_bl10_leg = solve_hnp_const(lib, BAND_N, u_bl, t_bl, 1, ee_bl10 - 0.5, d_bl10, m_sig=72)
    r_bl10_cln = solve_hnp_const(lib, BAND_N, u_b_cln76, t_b_cln76, w_bl10, ee_bl10 - 0.5, d_b_cln76, m_sig=72)

    results["track_multicurve_solinas"]["bandersnatch_schnorr"] = {
        "curve": "Bandersnatch (Twisted Edwards a=-5, j=8000, D=-8, h=4)", "scheme": "Schnorr",
        "v2_basis": [_v2(a1_b), _v2(b1_b), _v2(a2_b), _v2(b2_b)],
        "msb_12b0b": {
            "e_eff": round(ee_b12, 3), "uv": [u_b12, v_b12], "on_curve_ver": nv_b12,
            "attack": r_b12_atk, "control_legacy_w1": r_b12_leg, "control_clean": r_b12_cln,
        },
        "msb_10b0b_e_eff_theory": {"e_eff": round(ee_b10, 3), "uv": [u_b10, v_b10]},
        "lsb_10b": {
            "e_eff": round(ee_bl10, 3), "uv": [u_bl10, v_bl10], "on_curve_ver": nv_bl,
            "attack": r_bl10_atk, "control_legacy_w1": r_bl10_leg, "control_clean": r_bl10_cln,
        },
    }
    print(f"  [A2 Bandersnatch Schnorr 12b+0b MSB] e_eff={ee_b12:.3f}b uv=({u_b12},{v_b12}) | "
          f"atk={r_b12_atk['recovered']} (row {r_b12_atk['win_row']}, {r_b12_atk['elapsed_s']}s) | "
          f"leg={r_b12_leg['recovered']} | cln={r_b12_cln['recovered']}", flush=True)
    print(f"  [A2 Bandersnatch Schnorr 10b LSB]    e_eff={ee_bl10:.3f}b uv=({u_bl10},{v_bl10}) | "
          f"atk={r_bl10_atk['recovered']} (row {r_bl10_atk['win_row']}, {r_bl10_atk['elapsed_s']}s) | "
          f"leg={r_bl10_leg['recovered']} | cln={r_bl10_cln['recovered']}", flush=True)

    # A3. Zcash RedPallas Schnorr (k1_lsb_8b + k1_only_10b MSB)
    lams_pal = cv._glv_lambda_candidates(PALLAS_N)
    v1_p, v2_p, lam_p = cv.canonical_glv_basis(PALLAS_N, lams_pal[0])
    # Check which basis vector has 2^32 | a_i or b_i
    w1_p = v1_p[0] % PALLAS_N
    w2_p = v2_p[0] % PALLAS_N
    B_p = math.isqrt(PALLAS_N) // 2
    # For k1_lsb_8b: find which of w1_p, w2_p has 2^32 | (w * lam_p) or 2^32 | w
    best_pal_lsb = (-1.0, 1)
    for w_base in (w1_p, w2_p, (w1_p + w2_p) % PALLAS_N, (w1_p - w2_p) % PALLAS_N):
        w_try = (pow(1 << 8, -1, PALLAS_N) * w_base) % PALLAS_N
        c1 = abs(_smod(w_try * (1 << 8), PALLAS_N)) * (B_p / 256.0) / PALLAS_N
        c2 = abs(_smod(w_try * lam_p, PALLAS_N)) * B_p / PALLAS_N
        ee = -math.log2(math.sqrt(12.0 * (c1 * c1 + c2 * c2) / 3.0))
        if ee > best_pal_lsb[0]:
            best_pal_lsb = (ee, w_try)
    best_pal_msb = (-1.0, 0, 0, 1)
    for u in range(-4, 5):
        for v in range(-4, 5):
            if u == 0 and v == 0: continue
            w_try = (u * w1_p + v * w2_p) % PALLAS_N
            c1 = abs(_smod(w_try, PALLAS_N)) * (B_p / 1024.0) / PALLAS_N
            c2 = abs(_smod(w_try * lam_p, PALLAS_N)) * B_p / PALLAS_N
            ee = -math.log2(math.sqrt(12.0 * (c1 * c1 + c2 * c2) / 3.0))
            if ee > best_pal_msb[0]:
                best_pal_msb = (ee, u, v, w_try)

    d_pl, u_pl, t_pl, _, nv_pl = gen_oncurve_schnorr(
        random.Random(33020), "weierstrass", PALLAS_P, 0, PALLAS_B, PALLAS_N, PALLAS_G,
        lambda r, i: ((r.randrange(-(B_p >> 8), (B_p >> 8) + 1) << 8) + lam_p * r.randrange(-B_p, B_p + 1)),
        M=52, verify_every=8,
    )
    d_pm, u_pm, t_pm, _, nv_pm = gen_oncurve_schnorr(
        random.Random(33021), "weierstrass", PALLAS_P, 0, PALLAS_B, PALLAS_N, PALLAS_G,
        lambda r, i: (r.randrange(-(B_p >> 10), (B_p >> 10) + 1) + lam_p * r.randrange(-B_p, B_p + 1)),
        M=52, verify_every=8,
    )
    d_pcln, u_pcln, t_pcln, _, _ = gen_oncurve_schnorr(
        random.Random(33022), "weierstrass", PALLAS_P, 0, PALLAS_B, PALLAS_N, PALLAS_G,
        lambda r, i: r.randrange(1, PALLAS_N), M=52, verify_every=16,
    )
    r_pl_atk = solve_hnp_const(lib, PALLAS_N, u_pl, t_pl, best_pal_lsb[1], best_pal_lsb[0] - 0.5, d_pl, m_sig=48)
    r_pl_leg = solve_hnp_const(lib, PALLAS_N, u_pl, t_pl, 1, 7.5, d_pl, m_sig=48)
    r_pl_cln = solve_hnp_const(lib, PALLAS_N, u_pcln, t_pcln, best_pal_lsb[1], best_pal_lsb[0] - 0.5, d_pcln, m_sig=48)
    r_pm_atk = solve_hnp_const(lib, PALLAS_N, u_pm, t_pm, best_pal_msb[3], best_pal_msb[0] - 0.5, d_pm, m_sig=48)
    r_pm_leg = solve_hnp_const(lib, PALLAS_N, u_pm, t_pm, w1_p, 7.5, d_pm, m_sig=48)
    r_pm_cln = solve_hnp_const(lib, PALLAS_N, u_pcln, t_pcln, best_pal_msb[3], best_pal_msb[0] - 0.5, d_pcln, m_sig=48)
    results["track_multicurve_solinas"]["redpallas_schnorr"] = {
        "curve": "Pallas (Zcash Orchard / Mina)", "scheme": "RedPallas Schnorr",
        "k1_lsb_8b": {"e_eff": round(best_pal_lsb[0], 3), "on_curve_ver": nv_pl,
                      "attack": r_pl_atk, "control_legacy_w1": r_pl_leg, "control_clean": r_pl_cln},
        "k1_msb_10b": {"e_eff": round(best_pal_msb[0], 3), "uv": [best_pal_msb[1], best_pal_msb[2]],
                       "on_curve_ver": nv_pm, "attack": r_pm_atk, "control_legacy_w1": r_pm_leg, "control_clean": r_pm_cln},
    }
    print(f"  [A3 RedPallas Schnorr 8b LSB]  e_eff={best_pal_lsb[0]:.3f}b | atk={r_pl_atk['recovered']} (row {r_pl_atk['win_row']}, {r_pl_atk['elapsed_s']}s) | leg={r_pl_leg['recovered']} | cln={r_pl_cln['recovered']}", flush=True)
    print(f"  [A3 RedPallas Schnorr 10b MSB] e_eff={best_pal_msb[0]:.3f}b | atk={r_pm_atk['recovered']} (row {r_pm_atk['win_row']}, {r_pm_atk['elapsed_s']}s) | leg={r_pm_leg['recovered']} | cln={r_pm_cln['recovered']}", flush=True)

    # A4. Aleo BLS12-377 ECDSA (v2(n-1) = 47!)
    lams_377 = cv._glv_lambda_candidates(BLS377_N)
    v1_3, v2_3, lam_3 = cv.canonical_glv_basis(BLS377_N, lams_377[0])
    w1_3, w2_3 = v1_3[0] % BLS377_N, v2_3[0] % BLS377_N
    B_3 = math.isqrt(BLS377_N) // 2
    best_377 = (-1.0, 1)
    for w_base in (w1_3, w2_3, (w1_3 + w2_3) % BLS377_N, (w1_3 - w2_3) % BLS377_N):
        w_try = (pow(1 << 8, -1, BLS377_N) * w_base) % BLS377_N
        c1 = abs(_smod(w_try * (1 << 8), BLS377_N)) * (B_3 / 256.0) / BLS377_N
        c2 = abs(_smod(w_try * lam_3, BLS377_N)) * B_3 / BLS377_N
        ee = -math.log2(math.sqrt(12.0 * (c1 * c1 + c2 * c2) / 3.0))
        if ee > best_377[0]:
            best_377 = (ee, w_try)
    d_377, u_377, t_377, _, nv_377 = gen_oncurve_ecdsa(
        random.Random(33030), BLS377_P, 0, BLS377_B, BLS377_N, BLS377_G,
        lambda r, i: ((r.randrange(-(B_3 >> 8), (B_3 >> 8) + 1) << 8) + lam_3 * r.randrange(-B_3, B_3 + 1)),
        M=52, verify_every=8,
    )
    d_3cln, u_3cln, t_3cln, _, _ = gen_oncurve_ecdsa(
        random.Random(33031), BLS377_P, 0, BLS377_B, BLS377_N, BLS377_G,
        lambda r, i: r.randrange(1, BLS377_N), M=52, verify_every=16,
    )
    r_377_atk = solve_hnp_const(lib, BLS377_N, u_377, t_377, best_377[1], best_377[0] - 0.5, d_377, m_sig=48)
    r_377_leg = solve_hnp_const(lib, BLS377_N, u_377, t_377, 1, 7.5, d_377, m_sig=48)
    r_377_cln = solve_hnp_const(lib, BLS377_N, u_3cln, t_3cln, best_377[1], best_377[0] - 0.5, d_3cln, m_sig=48)
    results["track_multicurve_solinas"]["bls12_377_ecdsa"] = {
        "curve": "BLS12-377 (Aleo / Celo, v2=47)", "scheme": "ECDSA",
        "v2_n_minus_1": _v2(BLS377_N - 1), "e_eff": round(best_377[0], 3), "on_curve_ver": nv_377,
        "attack": r_377_atk, "control_legacy_w1": r_377_leg, "control_clean": r_377_cln,
    }
    print(f"  [A4 BLS12-377 ECDSA 8b LSB]    v2=47 e_eff={best_377[0]:.3f}b | atk={r_377_atk['recovered']} (row {r_377_atk['win_row']}, {r_377_atk['elapsed_s']}s) | leg={r_377_leg['recovered']} | cln={r_377_cln['recovered']}", flush=True)

    # A5. BW6-761 ECDSA (377-bit key, 30 deg CM + v2(n-1)=46!)
    lams_bw = cv._glv_lambda_candidates(BW6_N)
    v1_bw, v2_bw, lam_bw = cv.canonical_glv_basis(BW6_N, lams_bw[0])
    w1_bw, w2_bw = v1_bw[0] % BW6_N, v2_bw[0] % BW6_N
    B_bw = math.isqrt(BW6_N) // 2
    best_bw_lsb = (-1.0, 1)
    for w_base in (w1_bw, w2_bw, (w1_bw + w2_bw) % BW6_N, (w1_bw - w2_bw) % BW6_N):
        w_try = (pow(1 << 8, -1, BW6_N) * w_base) % BW6_N
        c1 = abs(_smod(w_try * (1 << 8), BW6_N)) * (B_bw / 256.0) / BW6_N
        c2 = abs(_smod(w_try * lam_bw, BW6_N)) * B_bw / BW6_N
        ee = -math.log2(math.sqrt(12.0 * (c1 * c1 + c2 * c2) / 3.0))
        if ee > best_bw_lsb[0]:
            best_bw_lsb = (ee, w_try)
    # 377-bit key with e_eff=7.63b -> use m=76 for clean Row-1 pure LLL!
    d_bw, u_bw, t_bw, _, nv_bw = gen_oncurve_ecdsa(
        random.Random(33040), BW6_P, 0, BW6_B, BW6_N, BW6_G,
        lambda r, i: ((r.randrange(-(B_bw >> 8), (B_bw >> 8) + 1) << 8) + lam_bw * r.randrange(-B_bw, B_bw + 1)),
        M=80, verify_every=16,
    )
    d_bw_cln, u_bw_cln, t_bw_cln, _, _ = gen_oncurve_ecdsa(
        random.Random(33041), BW6_P, 0, BW6_B, BW6_N, BW6_G,
        lambda r, i: r.randrange(1, BW6_N), M=80, verify_every=32,
    )
    r_bw_atk = solve_hnp_const(lib, BW6_N, u_bw, t_bw, best_bw_lsb[1], best_bw_lsb[0] - 0.5, d_bw, m_sig=76)
    r_bw_leg = solve_hnp_const(lib, BW6_N, u_bw, t_bw, 1, 7.5, d_bw, m_sig=76)
    r_bw_cln = solve_hnp_const(lib, BW6_N, u_bw_cln, t_bw_cln, best_bw_lsb[1], best_bw_lsb[0] - 0.5, d_bw_cln, m_sig=76)
    results["track_multicurve_solinas"]["bw6_761_ecdsa"] = {
        "curve": "BW6-761 (377-bit key, 30 deg CM + v2=46)", "scheme": "ECDSA",
        "v2_n_minus_1": _v2(BW6_N - 1), "e_eff": round(best_bw_lsb[0], 3), "on_curve_ver": nv_bw,
        "attack": r_bw_atk, "control_legacy_w1": r_bw_leg, "control_clean": r_bw_cln,
    }
    print(f"  [A5 BW6-761 ECDSA 8b LSB 377b] v2=46 e_eff={best_bw_lsb[0]:.3f}b | atk={r_bw_atk['recovered']} (row {r_bw_atk['win_row']}, {r_bw_atk['elapsed_s']}s) | leg={r_bw_leg['recovered']} | cln={r_bw_cln['recovered']}", flush=True)

    # =========================================================================
    # Track: 1D SCALAR COLLAPSE OF MULTI-CHUNK (t=2 & t=3) EXTENDED-HNP
    #          + PAIRED CLASSICAL EXTENDED-HNP BASELINE & 1-CHUNK ABLATION
    # =========================================================================
    print("\n--- Track: MULTI-CHUNK (t=2 -> 16b & t=3 -> 24b) 1D COLLAPSE + CLASSICAL EHNP BASELINE ---", flush=True)
    # Note: Schnorr (or FIPS 186-4 non-low-S ECDSA) preserves exact unsigned chunk midpoint C_mid!
    mc_curves = [
        ("nist_p256", "weierstrass", P256_P, P256_A, P256_B, P256_N, P256_G, 256),
        ("secp256k1", "weierstrass", C.P_SECP, 0, 7, C.N_SECP, (C.GX_SECP, C.GY_SECP), 256),
        ("bn254",     "weierstrass", BN254_P, 0, BN254_B, BN254_N, BN254_G, 254),
        ("jubjub",    "edwards",     JUB_P, JUB_A, JUB_D, JUB_N, JUB_G, 252),
    ]

    def intervals_from_zero_bytes(bitlen: int, zero_bytes: list[int]) -> list[tuple[int, int]]:
        """Given sorted 0-indexed byte positions forced to 0x00, return unknown bit-chunk intervals."""
        zset = set(zero_bytes)
        n_bytes = bitlen // 8
        ivs = []
        cur_start = None
        for b in range(n_bytes):
            if b not in zset:
                if cur_start is None:
                    cur_start = b * 8
            else:
                if cur_start is not None:
                    ivs.append((cur_start, b * 8 - cur_start))
                    cur_start = None
        if cur_start is not None:
            top = bitlen - 1  # stay strictly below n_mod
            ivs.append((cur_start, top - cur_start))
        return ivs

    def draw_from_intervals(rng, ivs):
        return sum(rng.randrange(0, 1 << w) << j for j, w in ivs)

    def _det_seed(tag_str: str) -> int:
        return 33200 + (int.from_bytes(hashlib.sha256(tag_str.encode()).digest()[:4], "big") % 10000)

    for cname, kind, p_c, a_c, bd_c, n_c, G_c, blen in mc_curves:
        c_rec = {}
        extra_msb_bits = math.log2(n_c / float(1 << (blen - 1)))
        # Cache clean control once per curve (check recovery against d_cln, NOT d_mc!)
        d_cln, u_cln, t_cln, _, _ = gen_oncurve_schnorr(
            random.Random(33100 + blen), kind, p_c, a_c, bd_c, n_c, G_c,
            lambda r, i: r.randrange(1, n_c), M=72, verify_every=32,
        )
        for t_chunks, mode in [(2, "fixed"), (2, "per_sig_random"), (3, "fixed"), (3, "per_sig_random")]:
            rng_mc = random.Random(_det_seed(f"{cname}:{t_chunks}:{mode}"))
            m_use = 56 if t_chunks == 3 else (70 if cname == "jubjub" else 60)

            # Precompute fixed byte positions nicely spaced in interior
            fixed_zb = [9, 21] if t_chunks == 2 else [6, 14, 22]

            def k_gen(r, idx):
                if mode == "fixed":
                    zb = fixed_zb
                else:
                    # Pick t_chunks non-adjacent interior bytes in [2..28] randomly per signature!
                    while True:
                        zb = sorted(r.sample(range(2, (blen // 8) - 2), t_chunks))
                        if all(zb[q + 1] - zb[q] >= 2 for q in range(len(zb) - 1)):
                            break
                ivs = intervals_from_zero_bytes(blen, zb)
                return draw_from_intervals(r, ivs), ivs

            d_mc, u_mc, t_mc, ivs_list, nv_mc = gen_oncurve_schnorr(
                rng_mc, kind, p_c, a_c, bd_c, n_c, G_c, k_gen, M=m_use, verify_every=16,
            )
            # Compute exact (w_i, C_mid_i) per signature (cached when fixed!)
            w_list, cm_list, e_list = [], [], []
            cache = {}
            for ivs in ivs_list:
                key_iv = tuple(ivs)
                if key_iv not in cache:
                    cache[key_iv] = find_multichunk_multiplier(lib, n_c, ivs)
                wi, ei, cmi = cache[key_iv]
                w_list.append(wi)
                cm_list.append(cmi)
                e_list.append(ei)
            mean_e = sum(e_list) / len(e_list)
            e_tilde = 8.0 * t_chunks + extra_msb_bits
            atk = solve_hnp_per_sig(lib, n_c, u_mc, t_mc, w_list, cm_list, mean_e - 0.4, d_mc, m_sig=m_use)
            cln = solve_hnp_per_sig(lib, n_c, u_cln[:m_use], t_cln[:m_use], w_list, cm_list, mean_e - 0.4, d_cln, m_sig=m_use)
            tag = f"t{t_chunks}_{mode}"
            rec_entry = {
                "t_chunks": t_chunks,
                "total_leaked_bits": 8 * t_chunks,
                "msb_cap_extra_bits": round(extra_msb_bits, 3),
                "exact_volume_e_tilde_bits": round(e_tilde, 3),
                "asymptotic_ehnp_rate_bits": round(e_tilde / (t_chunks + 1), 3),
                "mode": mode,
                "mean_e_eff": round(mean_e, 3),
                "min_e_eff": round(min(e_list), 3),
                "max_e_eff": round(max(e_list), 3),
                "on_curve_ver": nv_mc,
                "attack": atk,
                "control_clean": cln,
            }
            if mode == "fixed":
                # Paired 1-chunk top-byte Solinas/pseudo-Mersenne ablation
                top_zb = [fixed_zb[-1]]
                ivs_1ch = intervals_from_zero_bytes(blen, top_zb)
                _, e_1ch, _ = find_multichunk_multiplier(lib, n_c, ivs_1ch)
                rec_entry["one_chunk_top_byte"] = fixed_zb[-1]
                rec_entry["one_chunk_top_byte_e_eff"] = round(e_1ch, 3)
                rec_entry["multichunk_gain_bits"] = round(mean_e - e_1ch, 3)
                # Paired textbook Classical Extended-HNP baseline on the EXACT same signatures!
                m_ehnp = 28 if t_chunks == 2 else 19
                ehnp_atk = solve_classical_ehnp_fixed(lib, n_c, u_mc, t_mc, ivs_list[0], d_mc, m_sig=m_ehnp)
                ehnp_cln = solve_classical_ehnp_fixed(lib, n_c, u_cln, t_cln, ivs_list[0], d_cln, m_sig=m_ehnp)
                rec_entry["classical_ehnp_baseline"] = {
                    "attack": ehnp_atk,
                    "control_clean": ehnp_cln,
                    "sig_ratio_collapse_over_ehnp": round(m_use / float(m_ehnp), 2),
                }
            c_rec[tag] = rec_entry
            ehnp_str = ""
            if mode == "fixed":
                eb = rec_entry["classical_ehnp_baseline"]["attack"]
                ec = rec_entry["classical_ehnp_baseline"]["control_clean"]
                ehnp_str = (
                    f" | 1ch={rec_entry['one_chunk_top_byte_e_eff']:.3f}b"
                    f" | EHNP(m={eb['m']},dim={eb['dim']})={eb['recovered']} (row {eb['win_row']}, {eb['elapsed_s']}s, cln={ec['recovered']})"
                )
            print(
                f"  [B {cname:<10} {tag:<17}] e_tilde={e_tilde:.2f}b (rate {e_tilde/(t_chunks+1):.2f}b) "
                f"e_eff={mean_e:.3f}b | atk={atk['recovered']} (row {atk['win_row']}, {atk['elapsed_s']}s) | cln={cln['recovered']}{ehnp_str}",
                flush=True,
            )
        results["track_multichunk_collapse"][cname] = c_rec

    # =========================================================================
    # Track: BITCOIN secp256k1 SUB-0.12 BITS/TRACE TIMING-FILTERED PROOF
    # =========================================================================
    print("\n--- Track: BITCOIN secp256k1 SUB-0.12 BITS/TRACE TIMING-FILTERED PROOF ---", flush=True)
    N_S = C.N_SECP
    HALF_S = N_S // 2
    LAM_S = C.LAM_SECP
    W1_S, W2_S = C.W1_SECP, C.W2_SECP
    G_S = (C.GX_SECP, C.GY_SECP)

    def _H2(p: float) -> float:
        return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))

    # C1. 1D 7-bit LSB timing filter: completely uniform nonces, keep ONLY k % 128 == 0!
    # Exact mutual information = H2(1/128) = 0.06592 bits/trace (nearly 2x below 0.12 b/trace!)
    rng_c1 = random.Random(33301)
    d_c1 = rng_c1.randrange(1, N_S - 1)
    Q_c1 = ec_mul_weierstrass_fast(d_c1, G_S, C.P_SECP, 0, 7)
    M_tot_c1 = 0
    u_c1, t_c1 = [], []
    nv_c1 = 0
    while len(u_c1) < 72:
        M_tot_c1 += 1
        k = rng_c1.randrange(1, N_S)
        # 1-bit timing oracle: triggers iff k has 7 zero LSBs (prob 1/128)
        if (k & 127) != 0:
            continue
        # Materialize 100% genuine verified ECDSA low-S signature!
        R = ec_mul_weierstrass_fast(k, G_S, C.P_SECP, 0, 7)
        r = R[0] % N_S
        if r == 0:
            continue
        z = rng_c1.randrange(1, N_S - 1)
        s = (pow(k, -1, N_S) * (z + r * d_c1)) % N_S
        if s == 0:
            continue
        if s > HALF_S:
            s = N_S - s
        sinv = pow(s, -1, N_S)
        u_v, t_v = (z * sinv) % N_S, (r * sinv) % N_S
        if len(u_c1) % 8 == 0:
            Rv = ec_add_weierstrass(
                ec_mul_weierstrass_fast(u_v, G_S, C.P_SECP, 0, 7),
                ec_mul_weierstrass_fast(t_v, Q_c1, C.P_SECP, 0, 7),
                C.P_SECP, 0,
            )
            assert Rv is not None and (Rv[0] % N_S) == r
            nv_c1 += 1
        u_c1.append(u_v)
        t_c1.append(t_v)

    w_inv128 = pow(128, -1, N_S)
    # With low-S, +-k/128 lies in [-N/128, +N/128] -> 6.00b centered amplitude!
    r_c1_atk = solve_hnp_const(lib, N_S, u_c1, t_c1, w_inv128, 6.0, d_c1, m_sig=68)
    r_c1_leg = solve_hnp_const(lib, N_S, u_c1, t_c1, 1, 6.0, d_c1, m_sig=68)

    # C2. GLV k1_lsb_10b timing filter: completely uniform GLV nonces, keep ONLY 1024 | k1!
    # Exact mutual information = H2(1/1024) = 0.01117 bits/trace (10.7x below 0.12 bits/trace!)
    rng_c2 = random.Random(33302)
    d_c2 = rng_c2.randrange(1, N_S - 1)
    Q_c2 = ec_mul_weierstrass_fast(d_c2, G_S, C.P_SECP, 0, 7)
    B127 = 1 << 127
    M_tot_c2 = 0
    u_c2, t_c2 = [], []
    nv_c2 = 0
    while len(u_c2) < 76:
        M_tot_c2 += 1
        k1 = rng_c2.randrange(-B127, B127 + 1)
        if (k1 & 1023) != 0:
            continue
        k2 = rng_c2.randrange(-B127, B127 + 1)
        k = (k1 + LAM_S * k2) % N_S
        if k == 0:
            continue
        R = ec_mul_weierstrass_fast(k, G_S, C.P_SECP, 0, 7)
        r = R[0] % N_S
        if r == 0:
            continue
        z = rng_c2.randrange(1, N_S - 1)
        s = (pow(k, -1, N_S) * (z + r * d_c2)) % N_S
        if s == 0:
            continue
        if s > HALF_S:
            s = N_S - s
        sinv = pow(s, -1, N_S)
        u_v, t_v = (z * sinv) % N_S, (r * sinv) % N_S
        if len(u_c2) % 8 == 0:
            Rv = ec_add_weierstrass(
                ec_mul_weierstrass_fast(u_v, G_S, C.P_SECP, 0, 7),
                ec_mul_weierstrass_fast(t_v, Q_c2, C.P_SECP, 0, 7),
                C.P_SECP, 0,
            )
            assert Rv is not None and (Rv[0] % N_S) == r
            nv_c2 += 1
        u_c2.append(u_v)
        t_c2.append(t_v)

    w_k1_10b = (pow(1024, -1, N_S) * (-24 * W1_S + 13 * W2_S)) % N_S
    r_c2_atk = solve_hnp_const(lib, N_S, u_c2, t_c2, w_k1_10b, 5.1, d_c2, m_sig=72)
    r_c2_leg = solve_hnp_const(lib, N_S, u_c2, t_c2, 1, 5.1, d_c2, m_sig=72)

    # C3. Defensive Constant-Time / RFC 6979 Control (0.000 bits/trace -> random unfiltered subset!)
    rng_c3 = random.Random(33303)
    d_c3, u_c3, t_c3, _, _ = gen_oncurve_ecdsa(
        rng_c3, C.P_SECP, 0, 7, N_S, G_S, lambda r, i: r.randrange(1, N_S), M=76, verify_every=32,
    )
    r_c3_1d = solve_hnp_const(lib, N_S, u_c3, t_c3, w_inv128, 6.5, d_c3, m_sig=52)
    r_c3_glv = solve_hnp_const(lib, N_S, u_c3, t_c3, w_k1_10b, 5.1, d_c3, m_sig=72)

    results["track_sub012_timing_filter"] = {
        "c1_1d_7b_lsb_filter": {
            "bits_per_trace": round(_H2(1.0 / 128.0), 5),
            "M_total_observed": M_tot_c1, "M_filtered": len(u_c1),
            "low_s_verified": True, "on_curve_ver": nv_c1,
            "attack": r_c1_atk, "control_legacy_w1": r_c1_leg, "control_const_time": r_c3_1d,
        },
        "c2_glv_k1_lsb_10b_filter": {
            "bits_per_trace": round(_H2(1.0 / 1024.0), 5),
            "M_total_observed": M_tot_c2, "M_filtered": len(u_c2),
            "e_eff": 5.317, "low_s_verified": True, "on_curve_ver": nv_c2,
            "attack": r_c2_atk, "control_legacy_w1": r_c2_leg, "control_const_time": r_c3_glv,
        },
    }
    print(f"  [C1 secp256k1 1D 7b LSB filter]     {_H2(1/128):.5f} b/trace (M_tot={M_tot_c1:,} -> {len(u_c1)}) | "
          f"atk={r_c1_atk['recovered']} (row {r_c1_atk['win_row']}, {r_c1_atk['elapsed_s']}s) | leg={r_c1_leg['recovered']} | ct_ctrl={r_c3_1d['recovered']}", flush=True)
    print(f"  [C2 secp256k1 GLV k1_lsb_10b filt]  {_H2(1/1024):.5f} b/trace (M_tot={M_tot_c2:,} -> {len(u_c2)}) | "
          f"atk={r_c2_atk['recovered']} (row {r_c2_atk['win_row']}, {r_c2_atk['elapsed_s']}s) | leg={r_c2_leg['recovered']} | ct_ctrl={r_c3_glv['recovered']}", flush=True)

    results["total_elapsed_s"] = round(time.time() - t_start, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[DONE] Benchmark complete in {results['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
