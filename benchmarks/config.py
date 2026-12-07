"""Configuration, curve tables, and multiplier banks for Modal GPU GLV Frontier."""
from __future__ import annotations

import math

APP_NAME = "glv-frontier-gpu"
VOLUME_NAME = "glv-frontier-results"
REMOTE_RESULTS_DIR = "/results"

# secp256k1 exact constants
P_SECP = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
N_SECP = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
HALF_N = N_SECP // 2
GX_SECP = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY_SECP = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
BETA_SECP = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE
LAM_SECP = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72

# Reduced GLV basis of secp256k1: a_j + b_j * lam == 0 (mod n), a1*b2 - a2*b1 = n
A1_SECP = 0x3086D221A7D46BCDE86C90E49284EB15
B1_SECP = -0xE4437ED6010E88286F547FA90ABFE4C3
A2_SECP = 0x114CA50F7A8E2F3F657C1108D9D44CFD8
B2_SECP = 0x3086D221A7D46BCDE86C90E49284EB15

W1_SECP = (-B1_SECP) % N_SECP
W2_SECP = (-B2_SECP) % N_SECP
SQ_N_SECP = math.sqrt(float(N_SECP))

# Normalized 2D-GLV frequency matrix M for secp256k1 (det M = 1)
M11_SECP = -B1_SECP / SQ_N_SECP
M12_SECP = -B2_SECP / SQ_N_SECP
M21_SECP = A1_SECP / SQ_N_SECP
M22_SECP = A2_SECP / SQ_N_SECP


def gauss_reduce_2d(u: list[float], v: list[float], U: list[int], V: list[int]):
    """Exact 2D Gauss lattice reduction returning shortest (u, v) and coords (U, V)."""
    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1]

    u, v = [float(u[0]), float(u[1])], [float(v[0]), float(v[1])]
    U, V = [int(U[0]), int(U[1])], [int(V[0]), int(V[1])]
    if dot(v, v) < dot(u, u):
        u, v = v, u
        U, V = V, U
    for _ in range(256):
        nu = dot(u, u)
        if nu <= 0.0:
            break
        mu = round(dot(u, v) / nu)
        if mu == 0:
            break
        v = [v[0] - mu * u[0], v[1] - mu * u[1]]
        V = [V[0] - mu * U[0], V[1] - mu * U[1]]
        if dot(v, v) < dot(u, u):
            u, v = v, u
            U, V = V, U
    return u, v, U, V


def v2(x: int) -> int:
    if x == 0:
        return 999
    x = abs(x)
    return (x & -x).bit_length() - 1


def build_2adic_k1_mult(e: int) -> tuple[int, tuple[int, int], float]:
    m2 = 1 << e
    p0 = (-A2_SECP * pow(A1_SECP, -1, m2)) % m2
    def to_vec(p, q):
        return [(-p * B1_SECP - q * B2_SECP) / (m2 * SQ_N_SECP),
                ((p * A1_SECP + q * A2_SECP) // m2) / SQ_N_SECP]
    u, _, U, _ = gauss_reduce_2d(to_vec(p0, 1), to_vec(m2, 0), [p0, 1], [m2, 0])
    p, q = int(U[0]), int(U[1])
    assert (p * A1_SECP + q * A2_SECP) % m2 == 0
    w_mod = ((p * W1_SECP + q * W2_SECP) * pow(m2, -1, N_SECP)) % N_SECP
    e_eff = -math.log2(max(math.hypot(u[0], u[1]), 1e-300))
    return w_mod, (p, q), e_eff


def build_2adic_k2_mult(e: int) -> tuple[int, tuple[int, int], float]:
    m2 = 1 << e
    p0 = (B2_SECP * pow(-B1_SECP, -1, m2)) % m2
    def to_vec(p, q):
        return [((-p * B1_SECP - q * B2_SECP) // m2) / SQ_N_SECP,
                (p * A1_SECP + q * A2_SECP) / (m2 * SQ_N_SECP)]
    u, _, U, _ = gauss_reduce_2d(to_vec(p0, 1), to_vec(m2, 0), [p0, 1], [m2, 0])
    p, q = int(U[0]), int(U[1])
    assert (-p * B1_SECP - q * B2_SECP) % m2 == 0
    w_mod = ((p * W1_SECP + q * W2_SECP) * pow(m2, -1, N_SECP)) % N_SECP
    e_eff = -math.log2(max(math.hypot(u[0], u[1]), 1e-300))
    return w_mod, (p, q), e_eff


def weighted_lsb_dual_multiplier(r1: int, r2: int) -> int:
    alpha = (pow(2, r2, N_SECP) * LAM_SECP * pow(pow(2, r1, N_SECP), -1, N_SECP)) % N_SECP
    w1_s, w2_s = 1 << r2, 1 << r1
    b1 = [0, N_SECP * w2_s]
    b2 = [w1_s, alpha * w2_s]
    while True:
        n1 = b1[0] * b1[0] + b1[1] * b1[1]
        n2 = b2[0] * b2[0] + b2[1] * b2[1]
        if n2 < n1:
            b1, b2 = b2, b1
            n1, n2 = n2, n1
        q = int(round((b1[0] * b2[0] + b1[1] * b2[1]) / n1))
        if q == 0:
            break
        b2 = [b2[0] - q * b1[0], b2[1] - q * b1[1]]
    u = b1[0] // w1_s
    return (u * pow(pow(2, r1, N_SECP), -1, N_SECP)) % N_SECP


def build_secp256k1_channel_bank() -> list[tuple[str, int, str]]:
    """Full 29-channel Minkowski-2D / 2-Adic / Diagonal secp256k1 forensic bank."""
    bank = [
        ("OLD_1d_msb", 1, "baseline"),
        ("OLD_glv_w1", W1_SECP, "baseline"),
        ("OLD_glv_w2", W2_SECP, "baseline"),
        ("OLD_glv_lsb_4_1", weighted_lsb_dual_multiplier(4, 1), "baseline"),
        # Archimedean CF k1-only MSB
        ("CF_k1_(-6,+1)", (-6 * W1_SECP + 1 * W2_SECP) % N_SECP, "cf_k1"),
        ("CF_k1_(-17,+3)", (-17 * W1_SECP + 3 * W2_SECP) % N_SECP, "cf_k1"),
        ("CF_k1_(-40,+7)", (-40 * W1_SECP + 7 * W2_SECP) % N_SECP, "cf_k1"),
        ("CF_k1_(-57,+10)", (-57 * W1_SECP + 10 * W2_SECP) % N_SECP, "cf_k1"),
        ("CF_k1_(+154,-27)", (154 * W1_SECP - 27 * W2_SECP) % N_SECP, "cf_k1"),
        ("CF_k1_(+1175,-206)", (1175 * W1_SECP - 206 * W2_SECP) % N_SECP, "cf_k1"),
        # Archimedean CF k2-only MSB
        ("CF_k2_(+1,+5)", (1 * W1_SECP + 5 * W2_SECP) % N_SECP, "cf_k2"),
        ("CF_k2_(-3,-14)", (-3 * W1_SECP - 14 * W2_SECP) % N_SECP, "cf_k2"),
        ("CF_k2_(+7,+33)", (7 * W1_SECP + 33 * W2_SECP) % N_SECP, "cf_k2"),
        ("CF_k2_(+10,+47)", (10 * W1_SECP + 47 * W2_SECP) % N_SECP, "cf_k2"),
        ("CF_k2_(+27,+127)", (27 * W1_SECP + 127 * W2_SECP) % N_SECP, "cf_k2"),
        # Correlated diagonals
        ("DIAG_k1-k2", (-14 * W1_SECP + 17 * W2_SECP) % N_SECP, "diag"),
        ("DIAG_k1+k2", (38 * W1_SECP + 21 * W2_SECP) % N_SECP, "diag"),
        ("DIAG_k1-2k2", (21 * W1_SECP - 59 * W2_SECP) % N_SECP, "diag"),
        ("DIAG_k1+2k2", (11 * W1_SECP + 12 * W2_SECP) % N_SECP, "diag"),
        ("DIAG_2k1-k2", (-14 * W1_SECP + 9 * W2_SECP) % N_SECP, "diag"),
        ("DIAG_2k1+k2", (23 * W1_SECP + 5 * W2_SECP) % N_SECP, "diag"),
    ]
    for e in (6, 7, 8, 10, 12, 16):
        w1e, _, _ = build_2adic_k1_mult(e)
        bank.append((f"LSB2_k1_{e}b", w1e, "lsb_k1"))
    for e in (6, 8, 10, 12):
        w2e, _, _ = build_2adic_k2_mult(e)
        bank.append((f"LSB2_k2_{e}b", w2e, "lsb_k2"))
    return bank


def build_angular_prefix_bank(n_angles: int = 64, max_radius: float = 16.0) -> list[dict]:
    """64-angle Gauss-reduced bank cancelling sign-flipped 2D prefixes (C1, C2)."""
    seen = set()
    bank = []
    S_par = 24.0
    for idx in range(n_angles):
        theta = math.pi * idx / n_angles
        ct, st = math.cos(theta), math.sin(theta)
        def proj(ma, mb):
            return [S_par * (ma * ct + mb * st), -ma * st + mb * ct]
        _, _, U, _ = gauss_reduce_2d(proj(M11_SECP, M21_SECP), proj(M12_SECP, M22_SECP), [1, 0], [0, 1])
        p, q = int(U[0]), int(U[1])
        if p < 0 or (p == 0 and q < 0):
            p, q = -p, -q
        g = math.gcd(abs(p), abs(q))
        if g > 1:
            p //= g
            q //= g
        if (p, q) in seen:
            continue
        seen.add((p, q))
        f1 = p * M11_SECP + q * M12_SECP
        f2 = p * M21_SECP + q * M22_SECP
        fn = math.hypot(f1, f2)
        if fn > max_radius:
            continue
        bank.append({
            "name": f"ANG({p:+d},{q:+d})",
            "pq": (p, q),
            "w": (p * W1_SECP + q * W2_SECP) % N_SECP,
            "f1": f1,
            "f2": f2,
            "fnorm": round(fn, 4),
            "angle_deg": round(math.degrees(math.atan2(f2, f1)) % 180.0, 2),
        })
    bank.sort(key=lambda x: x["angle_deg"])
    return bank


def build_dyadic_pseudo_mersenne_bank():
    """Pseudo-Mersenne dyadic multipliers on secp256k1 (2^256 - n ~ 2^128.404)."""
    byte_bank = []
    for b in range(16, 32):
        shift = 256 - 8 * (b + 1)
        byte_bank.append({
            "name": f"PM_BYTE_{b:02d}",
            "byte_idx": b,
            "shift": shift,
            "w": (1 << shift) % N_SECP,
        })
    bit_bank = []
    for j in range(136, 256):
        shift = 255 - j
        bit_bank.append({
            "name": f"PM_BIT_{j:03d}",
            "bit_idx": j,
            "shift": shift,
            "w": (1 << shift) % N_SECP,
        })
    return byte_bank, bit_bank


def fft_1dof_tcrit(B_bits: int, alpha_fwer: float = 0.001) -> float:
    """Exact 1-DOF Gaussian extreme-value threshold for W = 2^B - 1 bins."""
    # P(max_{1..W-1} Z_z > t) ~ W * Phi(-t) = alpha => t = Phi^{-1}(1 - alpha/W)
    # Using accurate asymptotic / erfc inverse via binary search
    W = float((1 << B_bits) - 1)
    target = alpha_fwer / W
    lo, hi = 4.0, 12.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p = 0.5 * math.erfc(mid / math.sqrt(2.0))
        if p > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
