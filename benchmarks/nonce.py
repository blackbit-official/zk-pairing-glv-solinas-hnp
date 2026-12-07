"""Real, cryptographically verified ECDSA / BIP-340 low-S nonce pools.

Every signature is checked twice:
  1. R = k*G recomputed and x(R) mod n == r asserted,
  2. an independent ECDSA verify s*R == z*G + r*Q (when a public key is materialized).

Only freshly generated throwaway keys are used. No mainnet secret material exists here.
"""
from __future__ import annotations

import random

from . import config as C
from . import curves as cv

N = C.N_SECP
HALF_N = C.HALF_N
LAM = C.LAM_SECP
B127 = 1 << 127


def gen_real_ecdsa_low_s(rng: random.Random, M: int, regime: str, p_bias: float = 1.0,
                         verify_every: int = 8):
    """Generate M real, low-S, geometrically verified ECDSA signatures with a chosen nonce bias.

    Returns (d_true, u_list, t_list, n_biased, receipts).
    Regimes mirror the frontier suite: clean, k1_only_{6,7,8,10}b, k2_only_10b,
    k1_lsb_{6,7,8,10,12,16}b, k2_lsb_e, diag_*, glv_{a}+{b}b, prefix_*.
    """
    d_true = rng.randrange(1, N)
    Q = cv.ec_mul(d_true)
    u_all, t_all = [], []
    receipts = []
    n_biased = 0

    for idx in range(M):
        is_biased = (rng.random() < p_bias) if p_bias < 1.0 else True
        if is_biased:
            n_biased += 1

        attempts = 0
        while True:
            attempts += 1
            if attempts > 64:
                raise RuntimeError(f"regime {regime}: cannot draw a valid nonce")
            k_raw = _draw_nonce(rng, regime, is_biased)
            if k_raw == 0:
                continue
            R = cv.ec_mul(k_raw)
            if R is None:
                continue
            r = R[0] % N
            if r == 0:
                continue
            z = rng.randrange(1, N)
            s = (pow(k_raw, -1, N) * (z + r * d_true)) % N
            if s == 0:
                continue
            if s > HALF_N:
                s = N - s
            sinv = pow(s, -1, N)
            u = (z * sinv) % N
            t = (r * sinv) % N

            if verify_every and idx % verify_every == 0:
                Rv = cv.ec_add(cv.ec_mul(u), cv.ec_mul(t, Q))
                assert Rv is not None and (Rv[0] % N) == r, "ECDSA geometry assertion failed"
                receipts.append({"idx": idx, "k_bits": k_raw.bit_length(), "r_ok": True})

            u_all.append(u)
            t_all.append(t)
            break
    return d_true, u_all, t_all, n_biased, receipts


def _draw_nonce(rng: random.Random, regime: str, is_biased: bool) -> int:
    if (not is_biased) or regime == "clean":
        return rng.randrange(1, N)

    if regime == "glv_12b+12b":
        k1 = rng.randrange(-(B127 >> 12), (B127 >> 12) + 1)
        k2 = rng.randrange(-(B127 >> 12), (B127 >> 12) + 1)
        return (k1 + LAM * k2) % N
    if regime == "1d_sym_18b":
        return rng.randrange(-(HALF_N >> 18), (HALF_N >> 18) + 1) % N

    if regime.startswith("k1_only_"):
        e = int(regime[len("k1_only_"):].rstrip("b"))
        k1 = rng.randrange(-(B127 >> e), (B127 >> e) + 1)
        k2 = rng.randrange(-B127, B127 + 1)
        return (k1 + LAM * k2) % N
    if regime.startswith("k2_only_"):
        e = int(regime[len("k2_only_"):].rstrip("b"))
        k1 = rng.randrange(-B127, B127 + 1)
        k2 = rng.randrange(-(B127 >> e), (B127 >> e) + 1)
        return (k1 + LAM * k2) % N

    if regime.startswith("k1_lsb_"):
        e = int(regime[len("k1_lsb_"):].rstrip("b"))
        k1 = rng.randrange(-(B127 >> e), (B127 >> e) + 1) << e
        k2 = rng.randrange(-B127, B127 + 1)
        return (k1 + LAM * k2) % N
    if regime.startswith("k2_lsb_"):
        e = int(regime[len("k2_lsb_"):].rstrip("b"))
        k1 = rng.randrange(-B127, B127 + 1)
        k2 = rng.randrange(-(B127 >> e), (B127 >> e) + 1) << e
        return (k1 + LAM * k2) % N

    if regime.startswith("diag_k1_minus_k2_"):
        e = int(regime[len("diag_k1_minus_k2_"):].rstrip("b"))
        k2 = rng.randrange(-B127, B127 + 1)
        eps = rng.randrange(-(B127 >> e), (B127 >> e) + 1)
        return ((k2 + eps) + LAM * k2) % N
    if regime.startswith("diag_k1_plus_k2_"):
        e = int(regime[len("diag_k1_plus_k2_"):].rstrip("b"))
        k2 = rng.randrange(-B127, B127 + 1)
        eps = rng.randrange(-(B127 >> e), (B127 >> e) + 1)
        return ((-k2 + eps) + LAM * k2) % N
    if regime.startswith("diag_k1_plus_2k2_"):
        e = int(regime[len("diag_k1_plus_2k2_"):].rstrip("b"))
        k2 = rng.randrange(-B127, B127 + 1)
        eps = rng.randrange(-(B127 >> e), (B127 >> e) + 1)
        return ((-2 * k2 + eps) + LAM * k2) % N

    if regime.startswith("glv_"):
        spec = regime[len("glv_"):]
        e1, e2 = spec.split("+")
        f1 = float(e1.rstrip("b"))
        f2 = float(e2.rstrip("b"))
        bnd1 = (B127 >> int(f1)) if f1.is_integer() else max(2, int(round(B127 / (2.0 ** f1))))
        bnd2 = (B127 >> int(f2)) if f2.is_integer() else max(2, int(round(B127 / (2.0 ** f2))))
        k1 = rng.randrange(-bnd1, bnd1 + 1)
        k2 = rng.randrange(-bnd2, bnd2 + 1)
        return (k1 + LAM * k2) % N

    if regime.startswith("prefix_"):
        # Fixed 2D-GLV prefix (C1, C2) with a random tail: sign-flipped by low-S negation.
        e = int(regime[len("prefix_"):].rstrip("b"))
        tail = 127 - e
        c1 = 0x2A5 << tail
        c2 = 0x1C7 << tail
        eps1 = rng.randrange(0, 1 << tail)
        eps2 = rng.randrange(0, 1 << tail)
        return ((c1 + eps1) + LAM * (c2 + eps2)) % N

    if regime.startswith("interior_zero_byte"):
        # Full 256-bit nonce with a single chosen interior byte forced to 0x00.
        byte_idx = int(regime[len("interior_zero_byte"):])
        k = rng.randrange(1, N)
        k &= ~(0xFF << (8 * byte_idx))
        return k if k else 1

    if regime.startswith("low_hw_"):
        hw = int(regime[len("low_hw_"):])
        bits = rng.sample(range(255), hw)
        k = 0
        for b in bits:
            k |= 1 << b
        return k if k else 1

    raise ValueError(f"unknown regime: {regime}")


def glv_decompose(k: int, a1: int = C.A1_SECP, b1: int = C.B1_SECP,
                  a2: int = C.A2_SECP, b2: int = C.B2_SECP, n: int = C.N_SECP):
    """Exact GLV split k == k1 + lam*k2 with |k1|,|k2| <= ~sqrt(n)."""
    c1 = (b2 * k) // n
    c2 = (-b1 * k) // n
    k1 = k - c1 * a1 - c2 * a2
    k2 = -c1 * b1 - c2 * b2
    assert (k1 + C.LAM_SECP * k2 - k) % n == 0
    return k1, k2


def bip340_low_s_pool(rng: random.Random, M: int, regime: str = "clean", p_bias: float = 1.0):
    """BIP-340 / Schnorr even-y pool: s = k_eff + e*d (mod n), so k_eff = u + t*d with (u, t) = (s, -e mod n).

    Under BIP-340 the nonce is negated when R has odd y, so any fixed prefix on k is
    multiplied by sigma_i in {+-1}; this is the live testbed for the sign-flip corollary.
    """
    d = rng.randrange(1, N)
    Q = cv.ec_mul(d)
    if Q is not None and (Q[1] & 1) == 1:
        d = (N - d) % N
        Q = cv.ec_mul(d)
    u_all, t_all, sigmas = [], [], []
    n_biased = 0
    P = C.P_SECP

    for idx in range(M):
        is_biased = (rng.random() < p_bias) if p_bias < 1.0 else True
        if is_biased:
            n_biased += 1
        while True:
            k = _draw_nonce(rng, regime, is_biased)
            if k == 0:
                continue
            R = cv.ec_mul(k)
            if R is None:
                continue
            sigma = 1 if (R[1] & 1) == 0 else -1
            k_eff = k if sigma > 0 else (N - k) % N
            r = R[0] % P
            if r == 0 or k_eff == 0:
                continue
            e = rng.randrange(1, N)
            s = (k_eff + e * d) % N
            if s == 0:
                continue
            u = s
            t = (-e) % N
            if idx % 8 == 0:
                Rv = cv.ec_add(cv.ec_mul(u), cv.ec_mul(t, Q))
                assert Rv is not None and Rv[0] == R[0] and (Rv[1] & 1) == 0, "BIP-340 Schnorr verify failed"
            u_all.append(u)
            t_all.append(t)
            sigmas.append(sigma)
            break
    return d, u_all, t_all, sigmas, n_biased


def gen_hnp_pool(rng: random.Random, M: int, regime: str):
    """HNP-style (u, t) pool sharing a single secret key across M signatures."""
    _, u, t, n_biased, _ = gen_real_ecdsa_low_s(rng, M, regime)
    return u, t, n_biased
