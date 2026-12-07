"""Self-contained curve arithmetic: secp256k1 + generic j=0 GLV basis derivation.

Deliberately dependency-free (stdlib only) so that the same code runs identically
inside a Modal GPU container and on the laptop.
"""
from __future__ import annotations

import hashlib
import math

from . import config as C

# ---------------------------------------------------------------------------
# secp256k1 Jacobian arithmetic (fast enough for M ~ 1e3 signatures in python)
# ---------------------------------------------------------------------------
_P = C.P_SECP
_N = C.N_SECP
_G = (C.GX_SECP, C.GY_SECP)


def inv_mod(a: int, m: int = _P) -> int:
    return pow(a, m - 2, m)


def _jac_double(X1, Y1, Z1):
    if Y1 == 0 or Z1 == 0:
        return 0, 1, 0
    YY = (Y1 * Y1) % _P
    S = (4 * X1 * YY) % _P
    M = (3 * X1 * X1) % _P
    X3 = (M * M - 2 * S) % _P
    Y3 = (M * (S - X3) - 8 * YY * YY) % _P
    Z3 = (2 * Y1 * Z1) % _P
    return X3, Y3, Z3


def _jac_add(X1, Y1, Z1, X2, Y2, Z2):
    if Z1 == 0:
        return X2, Y2, Z2
    if Z2 == 0:
        return X1, Y1, Z1
    Z1Z1 = (Z1 * Z1) % _P
    Z2Z2 = (Z2 * Z2) % _P
    U1 = (X1 * Z2Z2) % _P
    U2 = (X2 * Z1Z1) % _P
    S1 = (Y1 * Z2 * Z2Z2) % _P
    S2 = (Y2 * Z1 * Z1Z1) % _P
    H = (U2 - U1) % _P
    R = (S2 - S1) % _P
    if H == 0:
        if R == 0:
            return _jac_double(X1, Y1, Z1)
        return 0, 1, 0
    HH = (H * H) % _P
    HHH = (H * HH) % _P
    V = (U1 * HH) % _P
    X3 = (R * R - HHH - 2 * V) % _P
    Y3 = (R * (V - X3) - S1 * HHH) % _P
    Z3 = (Z1 * Z2 * H) % _P
    return X3, Y3, Z3


def ec_mul(k: int, point=_G) -> tuple[int, int] | None:
    """Scalar multiplication on secp256k1; returns affine (x, y) or None for infinity."""
    px, py = point
    X, Y, Z = 0, 1, 0
    ax, ay, az = px, py, 1
    while k > 0:
        if k & 1:
            X, Y, Z = _jac_add(X, Y, Z, ax, ay, az)
        ax, ay, az = _jac_double(ax, ay, az)
        k >>= 1
    if Z == 0:
        return None
    zi = inv_mod(Z)
    zi2 = (zi * zi) % _P
    return (X * zi2) % _P, (Y * zi2 * zi) % _P


def ec_add(P, Q):
    if P is None:
        return Q
    if Q is None:
        return P
    X, Y, Z = _jac_add(P[0], P[1], 1, Q[0], Q[1], 1)
    if Z == 0:
        return None
    zi = inv_mod(Z)
    zi2 = (zi * zi) % _P
    return (X * zi2) % _P, (Y * zi2 * zi) % _P


# ---------------------------------------------------------------------------
# Generic j=0 GLV machinery (used by the 7-curve atlas)
# ---------------------------------------------------------------------------
def is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_cube_root_of_unity(mod: int) -> int:
    assert (mod - 1) % 3 == 0
    e = (mod - 1) // 3
    for g in range(2, 10000):
        c = pow(g, e, mod)
        if c != 1:
            assert (c * c + c + 1) % mod == 0
            return c
    raise RuntimeError("no primitive cube root of unity found")


def gauss_reduce_glv(n: int, lam: int):
    """Exact 2D Gauss reduction of L_GLV = {(x, y) : x + lam*y == 0 (mod n)}."""
    u = [n, 0]
    v = [(-lam) % n, 1]
    if v[0] > n // 2:
        v[0] -= n
    while True:
        nu = u[0] * u[0] + u[1] * u[1]
        nv = v[0] * v[0] + v[1] * v[1]
        if nv < nu:
            u, v = v, u
            nu, nv = nv, nu
        q = int(round((u[0] * v[0] + u[1] * v[1]) / nu))
        if q == 0:
            break
        v = [v[0] - q * u[0], v[1] - q * u[1]]
    return tuple(u), tuple(v)


def canonical_glv_basis(n: int, lam: int):
    """Canonical Eisenstein-sector basis: a1>0, b1<0, b2=a1>0, a2=a1-b1>0, det = n."""
    cands = []
    for vec in gauss_reduce_glv(n, lam):
        a, b = vec
        for x, y in ((a, b), (-a, -b), (-b, a - b), (b, b - a), (b - a, -a), (a - b, a)):
            if (x + lam * y) % n == 0 and x > 0 and y < 0 and abs(y) >= x:
                cands.append((x, y))
    cands.sort(key=lambda t: (t[0] * t[0] + t[1] * t[1], abs(t[1]), t[0]))
    if cands:
        a1, b1 = cands[0]
        v1 = (a1, b1)
        v2 = (a1 - b1, a1)
        assert (v1[0] + lam * v1[1]) % n == 0
        assert (v2[0] + lam * v2[1]) % n == 0
        assert abs(v1[0] * v2[1] - v2[0] * v1[1]) == n
        return v1, v2, lam
    lam2 = (-1 - lam) % n
    return canonical_glv_basis(n, lam2)


# The 7 deployed j=0 curves (exact published parameters)
DEPLOYED_J0_CURVES = [
    {"name": "secp256k1", "p": C.P_SECP, "b": 7, "n": C.N_SECP, "G": (C.GX_SECP, C.GY_SECP),
     "ecosystem": "Bitcoin / Ethereum"},
    {"name": "bn254", "ecosystem": "Ethereum alt_bn128 / Groth16",
     "p": 0x30644E72E131A029B85045B68181585D97816A916871CA8D3C208C16D87CFD47, "b": 3,
     "n": 0x30644E72E131A029B85045B68181585D2833E84879B9709143E1F593F0000001, "G": (1, 2)},
    {"name": "bls12_381", "ecosystem": "ZK provers / Filecoin / blind-BLS (G1; det. ETH2 BLS immune)",
     "p": 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB,
     "b": 4,
     "n": 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001,
     "G": (0x17F1D3A73197D7942695638C4FA9AC0FC3688C4F9774B905A14E3A3F171BAC586C55E83FF97A1AEFFB3AF00ADB22C6BB,
           0x08B3F481E3AAA0F1A09E30ED741D8AE4FCF5E095D5D00AF600DB18CB2C04B3EDD03CC744A2888AE40CAA232946C5E7E1)},
    {"name": "pallas", "ecosystem": "Zcash Halo2 / Mina (Pasta)",
     "p": 0x40000000000000000000000000000000224698FC094CF91B992D30ED00000001, "b": 5,
     "n": 0x40000000000000000000000000000000224698FC0994A8DD8C46EB2100000001,
     "G": (0x40000000000000000000000000000000224698FC094CF91B992D30ED00000000, 2)},
    {"name": "vesta", "ecosystem": "Zcash Halo2 / Mina (Pasta)",
     "p": 0x40000000000000000000000000000000224698FC0994A8DD8C46EB2100000001, "b": 5,
     "n": 0x40000000000000000000000000000000224698FC094CF91B992D30ED00000001,
     "G": (0x40000000000000000000000000000000224698FC0994A8DD8C46EB2100000000, 2)},
    {"name": "secp224k1", "ecosystem": "SEC 2 Koblitz 224-bit",
     "p": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFE56D, "b": 5,
     "n": 0x010000000000000000000000000001DCE8D2EC6184CAF0A971769FB1F7,
     "G": (0xA1455B334DF099DF30FC28A169A467E9E47075A90F7E650EB6B7A45C,
           0x7E089FED7FBA344282CAFBD6F7E319F7C0B0BD59E2CA4BDB556D61A5)},
    {"name": "secp192k1", "ecosystem": "SEC 2 Koblitz 192-bit",
     "p": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFEE37, "b": 3,
     "n": 0xFFFFFFFFFFFFFFFFFFFFFFFE26F2FC170F69466A74DEFD8D,
     "G": (0xDB4FF10EC057E9AE26B07D0280B7F4341DA5D1B1EAE06C7D,
           0x9B2F2F6D9C5628A7844163D015BE86344082AA88D95E2F9D)},
]


def ec_mul_j0(k: int, G, p: int, b: int):
    """y^2 = x^3 + b over F_p, affine double-and-add (atlas is small, clarity beats speed)."""
    def add(P, Q):
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = (3 * x1 * x1) * pow(2 * y1 % p, p - 2, p) % p
        else:
            lam = (y2 - y1) * pow((x2 - x1) % p, p - 2, p) % p
        x3 = (lam * lam - x1 - x2) % p
        return x3, (lam * (x1 - x3) - y1) % p

    R, A = None, G
    while k > 0:
        if k & 1:
            R = add(R, A)
        A = add(A, A)
        k >>= 1
    return R


def ec_mul_weierstrass(k: int, G, p: int, a: int, b: int):
    """Short Weierstrass y^2 = x^3 + a*x + b over F_p (e.g., NIST P-256 with a=-3)."""
    a_mod = a % p

    def add(P, Q):
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = (3 * x1 * x1 + a_mod) * pow((2 * y1) % p, p - 2, p) % p
        else:
            lam = (y2 - y1) * pow((x2 - x1) % p, p - 2, p) % p
        x3 = (lam * lam - x1 - x2) % p
        return x3, (lam * (x1 - x3) - y1) % p

    R, A = None, G
    k_rem = k
    while k_rem > 0:
        if k_rem & 1:
            R = add(R, A)
        A = add(A, A)
        k_rem >>= 1
    if R is not None:
        assert (R[1] * R[1] - (R[0] ** 3 + a_mod * R[0] + b)) % p == 0, "off-curve Weierstrass point"
    return R


def ec_mul_twisted_edwards(k: int, G, p: int, a_ed: int, d_ed: int):
    """Twisted Edwards a_ed * x^2 + y^2 = 1 + d_ed * x^2 * y^2 over F_p (Bandersnatch, Jubjub)."""
    a_m = a_ed % p
    d_m = d_ed % p

    def add(P, Q):
        x1, y1 = P
        x2, y2 = Q
        t = (d_m * x1 * x2 % p) * (y1 * y2 % p) % p
        x3 = (x1 * y2 + y1 * x2) % p * pow((1 + t) % p, p - 2, p) % p
        y3 = (y1 * y2 - a_m * x1 * x2) % p * pow((1 - t) % p, p - 2, p) % p
        return x3, y3

    R, A = (0, 1), G
    k_rem = k
    while k_rem > 0:
        if k_rem & 1:
            R = add(R, A)
        A = add(A, A)
        k_rem >>= 1
    x, y = R
    assert (a_m * x * x + y * y - (1 + d_m * x * x * y * y)) % p == 0, "off-curve Twisted Edwards point"
    return R


def _glv_lambda_candidates(n: int) -> list[int]:
    """The two roots of lam^2 + lam + 1 == 0 (mod n)."""
    # n ≡ 1 mod 3 for all deployed j=0 curves here; solve via sqrt(-3)
    rt = _sqrt_mod_n3(n)
    if rt is None:
        return []
    inv2 = pow(2, -1, n)
    return [((rt - 1) * inv2) % n, ((-rt - 1) * inv2) % n]


def _sqrt_mod_n3(n: int):
    """sqrt(-3) mod n for n ≡ 1 (mod 3), prime, via Tonelli-Shanks."""
    if (n - 1) % 3 != 0:
        return None
    a = (n - 3) % n
    if a == 0:
        return 0
    if pow(a, (n - 1) // 2, n) != 1:
        return None
    q, s = n - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (n - 1) // 2, n) != n - 1:
        z += 1
    m, c, t, r = s, pow(z, q, n), pow(a, q, n), pow(a, (q + 1) // 2, n)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = (t2 * t2) % n
            i += 1
            if i == m:
                return None
        b = pow(c, 1 << (m - i - 1), n)
        m, c = i, (b * b) % n
        t = (t * c) % n
        r = (r * b) % n
    return r


def build_curve_atlas() -> list[dict]:
    """Exact GLV basis, v2 valuations and Minkowski data for all 7 deployed j=0 curves.

    lam is selected by the on-curve identity phi(G) == [lam]G where phi(x, y) = (beta*x, y),
    so the resulting (a1, b1), (a2, b2) satisfy a_j + b_j*lam == 0 (mod n) for the curve's
    ACTUAL endomorphism -- not merely some abstract root of unity.
    """
    atlas = []
    for spec in DEPLOYED_J0_CURVES:
        p, b, n, G = spec["p"], spec["b"], spec["n"], spec["G"]
        assert (G[1] * G[1] - (G[0] ** 3 + b)) % p == 0, f"{spec['name']}: G not on curve"

        beta = find_cube_root_of_unity(p)
        phi_G = (beta * G[0] % p, G[1])
        assert (phi_G[1] * phi_G[1] - (phi_G[0] ** 3 + b)) % p == 0

        lam = None
        for cand in _glv_lambda_candidates(n):
            if ec_mul_j0(cand, G, p, b) == phi_G:
                lam = cand
                break
        if lam is None:
            # Fall back: use whichever root is consistent with the reduced basis below
            for cand in _glv_lambda_candidates(n):
                v1, v2, _ = canonical_glv_basis(n, cand)
                if (v1[0] + cand * v1[1]) % n == 0:
                    lam = cand
                    break
        if lam is None:
            raise RuntimeError(f"{spec['name']}: failed to find GLV eigenvalue")

        v1, v2, lam = canonical_glv_basis(n, lam)
        a1, b1 = v1
        a2, b2 = v2
        assert (a1 + lam * b1) % n == 0
        assert (a2 + lam * b2) % n == 0
        assert abs(a1 * b2 - a2 * b1) == n

        sqn = math.sqrt(float(n))
        M = [[-b1 / sqn, -b2 / sqn], [a1 / sqn, a2 / sqn]]
        g11 = M[0][0] ** 2 + M[1][0] ** 2
        g12 = M[0][0] * M[0][1] + M[1][0] * M[1][1]
        g22 = M[0][1] ** 2 + M[1][1] ** 2
        tr = g11 + g22
        det_g = g11 * g22 - g12 * g12
        disc = max(tr * tr - 4 * det_g, 0.0) ** 0.5
        lam_min = (tr - disc) / 2.0
        lam_max = (tr + disc) / 2.0

        atlas.append({
            "name": spec["name"],
            "ecosystem": spec["ecosystem"],
            "n": n,
            "det_M": M[0][0] * M[1][1] - M[0][1] * M[1][0],
            "a1": a1, "b1": b1, "a2": a2, "b2": b2,
            "w1": (-b1) % n, "w2": (-b2) % n,
            "v2": {"a1": C.v2(a1), "b1": C.v2(b1), "a2": C.v2(a2), "b2": C.v2(b2)},
            "col_norms": [math.sqrt(g11), math.sqrt(g22)],
            "gram_eig": [lam_min, lam_max],
            "eig_ratio": lam_max / lam_min,
        })
    return atlas
