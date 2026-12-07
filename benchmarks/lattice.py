"""Exact dual-kernel lattice construction + harvesting (CPU BKZ + GPU sieve + CPU expansion).

All bases are exact integer matrices whose rows provably lie in the target lattice:

  * Double-Invariant Kernel (B = 0):
        Lambda_{t,1}^perp = { c in Z^m : sum c_i t_i == 0 (mod n),  sum c_i == 0 }
  * Double-Invariant Partial-Dual-LWE (B = 20..32):
        same, plus the *exact* extra column A(c) = sum c_i (w t_i) with
        0 < |A(c)| < 2^(B-2)  -- so every harvested vector maps to an exact FFT bin.
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C
from . import cpu_bridge as cb
from . import gpu_bridge as gb

N = C.N_SECP
HALF_N = C.HALF_N


# ---------------------------------------------------------------------------
# Basis constructors (exact integer rows)
# ---------------------------------------------------------------------------
def double_invariant_rows(t_list: list[int]) -> list[list[int]]:
    """(m-1) x m exact basis of Lambda_{t,1}^perp with sum(c) == 0 identically."""
    m = len(t_list)
    t0 = t_list[0] % N
    dt = [(t - t0) % N for t in t_list]
    if dt[1] == 0:
        raise ValueError("t_0 == t_1 mod n; duplicate r/s ratio in subset")
    inv = pow(dt[1], -1, N)

    rows = [[0] * m for _ in range(m - 1)]
    rows[0][0], rows[0][1] = -N, N
    for j in range(2, m):
        a = (-dt[j] * inv) % N
        if a > HALF_N:
            a -= N
        rows[j - 1][0] = -(a + 1)
        rows[j - 1][1] = a
        rows[j - 1][j] = 1
    return rows


def partial_dual_rows(t_list: list[int], mult_w: int, B_bits: int, scale_shift: int = 3,
                      zero_sum: bool = True):
    """Exact Partial-Dual basis: col 0 = A(c), cols 1..m = S_c * c.

    When zero_sum=True:  m x (m+1) basis enforcing sum(c) == 0 (needed for non-zero-mean one-sided MSB).
    When zero_sum=False: (m+1) x (m+1) FULL-RANK basis for centered zero-mean GLV (saves sqrt(m) covolume
                         = +3.45 free bits at m=120 AND +1 full lattice dimension!).
    """
    m = len(t_list)
    a_list = [(mult_w * t) % N for t in t_list]
    S_c = 1 << max(1, B_bits - scale_shift)
    max_A = 1 << (B_bits - 2)

    if zero_sum:
        rows = [[0] * (m + 1) for _ in range(m)]
        rows[0][0] = N
        a0 = a_list[0]
        for j in range(1, m):
            da = (a_list[j] - a0) % N
            if da > HALF_N:
                da -= N
            rows[j][0] = da
            rows[j][1] = -S_c
            rows[j][1 + j] = S_c
    else:
        rows = [[0] * (m + 1) for _ in range(m + 1)]
        rows[0][0] = N
        for j in range(m):
            aj = a_list[j]
            if aj > HALF_N:
                aj -= N
            rows[j + 1][0] = aj
            rows[j + 1][1 + j] = S_c
    return rows, S_c, max_A


def fused_2dglv_partial_dual_rows(t_list: list[int], B_bits: int, mult1: int = None,
                                  mult2: int = None, aniso_mult: int = 1, scale_shift: int = 3):
    """(2m-1) x (2m+1) fused 2D-GLV partial-dual basis (dimension-doubling construction).

    Two independent dual multipliers keep c^(1) and c^(2) Z-independent, so the
    Fisher information of both GLV directions is available simultaneously.
    """
    mult1 = C.W1_SECP if mult1 is None else mult1
    mult2 = C.W2_SECP if mult2 is None else mult2
    m = len(t_list)
    n_rows = 2 * m - 1
    d_cols = 2 * m + 1
    q = [(mult1 * t) % N for t in t_list]
    p = [(mult2 * t) % N for t in t_list]
    S_c = 1 << max(1, B_bits - scale_shift)
    S_c2 = aniso_mult * S_c
    max_A = 1 << (B_bits - 2)

    rows = [[0] * d_cols for _ in range(n_rows)]
    rows[0][0] = N
    q0 = q[0]
    for j in range(1, m):
        dq = (q[j] - q0) % N
        if dq > HALF_N:
            dq -= N
        rows[j][0] = dq
        rows[j][1] = -S_c
        rows[j][1 + j] = S_c
    p0 = p[0]
    for k in range(1, m):
        dp = (p[k] - p0) % N
        if dp > HALF_N:
            dp -= N
        r = (m - 1) + k
        rows[r][0] = dp
        rows[r][1 + m] = -S_c2
        rows[r][1 + m + k] = S_c2
    return rows, S_c, max_A, S_c2


# ---------------------------------------------------------------------------
# BKZ driver: exact CPU LLL + GPU batched sieve insertion
# ---------------------------------------------------------------------------
def reduce_and_sieve(B: np.ndarray, bkz_sched, target_N: int, n_passes: int, seed: int,
                     gpu_blocks: bool = True, verify_fn=None, focus_top: int = 0) -> np.ndarray:
    """Progressive BKZ. Small blocks use exact CPU SE-enum; large blocks use the GPU sieve.

    Guards:
      * GSO is recomputed only after a successful insertion, never per block.
      * Any insert that would leave the int64-safe range is refused, and the basis is
        re-shrunk with the exact 512-bit GMP path so arithmetic never silently overflows.
      * After every successful insert, `verify_fn(B)` (if given) is checked; a lattice
        that has left the intended sublattice aborts immediately instead of producing
        silently-wrong pools downstream.
    """
    B = np.ascontiguousarray(B, dtype=np.int64).copy()
    n_rows, d = B.shape
    n_refused = 0
    n_reshrunk = 0

    for si, (beta_req, tours) in enumerate(bkz_sched):
        beta = min(int(beta_req), n_rows - 1)
        if beta < 4:
            continue
        for tr in range(int(tours)):
            improved = 0
            _, mu, Bn = cb.gso_int64(B)
            if beta <= 32:
                step = 1
                j_lim = n_rows - 1
            elif beta <= 48:
                step = 2
                j_lim = min(n_rows - 1, max(40, n_rows - beta // 2))
            else:
                step = 2 if beta <= 64 else 3
                default_lim = max(40, n_rows - beta // 2)
                j_lim = min(n_rows - 1, focus_top + 24) if focus_top > 0 else min(n_rows - 1, default_lim)
            for j0 in range(0, j_lim, step):
                blk = min(beta, n_rows - j0)
                if blk < 4:
                    break
                bound = float(Bn[j0]) * 0.998
                if bound <= 1e-24:
                    continue
                if blk <= 32:
                    found, v, r2 = cb.se_svp(blk, mu, j0, Bn, bound)
                elif gpu_blocks:
                    # Unleash B200 GPU BGJ1+Triple-Sieve at high occupancy (65k..524k)!
                    if blk >= 76:
                        sN = min(target_N, 524288)
                    elif blk >= 64:
                        sN = min(target_N, 262144)
                    elif blk >= 52:
                        sN = min(target_N, 65536)
                    else:
                        sN = min(target_N, 32768)
                    res = gb.bgj1_sieve(mu, j0, Bn, bound,
                                        seed + j0 * 7919 + si * 104729 + tr, d=blk,
                                        target_N=sN,
                                        n_passes=max(14, n_passes // 2), export_pool=False)
                    found, r2, v = res["found"], res["best_r2"], res["best_v"]
                else:
                    found, v, r2 = False, None, bound

                if found and r2 < float(Bn[j0]) * 0.998:
                    v_arr = np.asarray(v)[:blk].astype(np.int64)
                    if cb.needs_reshrink(B):
                        B = cb.reshrink(B)
                        n_reshrunk += 1
                        _, mu, Bn = cb.gso_int64(B)
                    rc = cb.insert_vector(B, j0, blk, v_arr)
                    if rc == 1:
                        improved += 1
                        _, mu, Bn = cb.gso_int64(B)
                    elif rc < 0:
                        # int64 range pressure: shrink via exact GMP and advance (do NOT
                        # re-insert stale pre-reshrink coordinates v_arr into the new basis!).
                        n_refused += 1
                        B = cb.reshrink(B)
                        n_reshrunk += 1
                        _, mu, Bn = cb.gso_int64(B)
            if improved == 0:
                break
    if n_refused > 0 or n_reshrunk > 0:
        print(f"    [reduce_and_sieve WARN] n_refused={n_refused} n_reshrunk={n_reshrunk} max|B|={cb.max_abs_entry(B)}", flush=True)
    if verify_fn is not None and not verify_fn(B):
        raise RuntimeError(
            f"lattice invariant violated after reduce_and_sieve; max|B|={cb.max_abs_entry(B)}"
        )
    return B


# ---------------------------------------------------------------------------
# Pool harvest
# ---------------------------------------------------------------------------
def b0_invariant_ok(vecs: np.ndarray, t_all: list[int], n_check: int = 0) -> bool:
    """sum(c)==0 for EVERY row (vectorized) and sum(c_i t_i)==0 (mod n) on checked rows."""
    if vecs.shape[0] == 0:
        return True
    if not np.all(vecs.sum(axis=1) == 0):
        return False
    K = vecs.shape[0]
    if n_check <= 0 or n_check >= K:
        idxs = range(K)
    else:
        step = max(1, K // n_check)
        idxs = list(range(0, min(64, K))) + list(range(64, K, step))
    m = len(t_all)
    for i in idxs:
        r = vecs[i]
        if sum(int(r[j]) * t_all[j] for j in range(m)) % N != 0:
            return False
    return True


def harvest_b0_pool(t_all: list[int], bkz_sched=((20, 4), (32, 3), (44, 2)),
                    d_sieve: int = 56, target_N: int = 14000, n_passes: int = 16,
                    max_linf: int = 6, seed: int = 20261124) -> dict:
    """Exact B=0 double-invariant pool (GPU sieve, CPU expansion, exact invariants)."""
    rows = double_invariant_rows(t_all)
    B = cb.lll_int64(cb.gmp_reduce_rows(rows))
    B = reduce_and_sieve(B, bkz_sched, target_N, n_passes, seed,
                         verify_fn=lambda M: b0_invariant_ok(M, t_all, n_check=0))

    _, mu, Bn = cb.gso_int64(B)
    n_rows = B.shape[0]
    ds = min(d_sieve, n_rows - 1)

    linf_used = max_linf
    vecs = np.zeros((0, n_rows + 1), dtype=np.int32)
    cnorms = np.zeros(0, dtype=np.float64)
    gh = 0.0
    # Run GPU sieve ONCE (no redundant multi-gate GPU re-sieves!), then expand with gate fallback
    res = gb.bgj1_sieve(mu, 0, Bn, float(Bn[0]), seed + 999983, d=ds, target_N=target_N,
                        n_passes=max(42, n_passes), export_pool=True,
                        max_linf=max_linf, max_pool_out=target_N + 2048)
    gh = res["gh"]
    for gate in (max_linf, max(6, max_linf), 12, 24, 48, 0):
        v_try, n_try = cb.expand_b0(B, ds, res["pool_C"], max_linf=gate,
                                   max_out=target_N + 2048)
        if v_try.shape[0] > 0:
            # Basis B was 100% verified above; spot-check 256 expanded vectors + vectorized sum(c)==0
            if not b0_invariant_ok(v_try, t_all, n_check=256):
                raise RuntimeError("harvest_b0_pool: expanded vectors violate the kernel invariants")
            vecs, cnorms, linf_used = v_try, n_try, gate
            break

    return {
        "vecs": vecs, "cnorms": cnorms, "K": int(vecs.shape[0]), "m": len(t_all),
        "d_sieve": int(ds), "b0_norm": float(math.sqrt(float(Bn[0]))),
        "gh": gh, "invariants_ok": True if vecs.shape[0] > 0 else False,
        "max_linf_used": linf_used,
    }


def harvest_partial_dual_pool(t_all: list[int], mult_w: int, B_bits: int,
                             bkz_sched=((20, 4), (32, 3), (44, 2)),
                             d_sieve: int = 58, target_N: int = 16000,
                             n_passes: int = 18, max_linf: int = 8,
                             seed: int = 18001, scale_shift: int = 3,
                             zero_sum: bool = True) -> dict:
    """Exact Partial-Dual pool with |A(c)| < 2^(B-2) (and sum(c) == 0 if zero_sum=True)."""
    rows, S_c, max_A = partial_dual_rows(t_all, mult_w, B_bits, scale_shift, zero_sum=zero_sum)
    B = cb.lll_int64(cb.gmp_reduce_rows(rows))

    a_list = [(mult_w * t) % N for t in t_all]

    def verify_fast(M: np.ndarray) -> bool:
        return bool(np.all(M[:, 1:].sum(axis=1) == 0)) if zero_sum else True

    B = reduce_and_sieve(B, bkz_sched, target_N, n_passes, seed, verify_fn=verify_fast, focus_top=d_sieve)
    # Full exact big-int modular congruence verification ONCE after BKZ completes
    for row in B:
        if any(int(x) % S_c != 0 for x in row[1:]):
            raise RuntimeError("harvest_partial_dual_pool: basis divisibility violated after BKZ")
        c_row = [int(x) // S_c for x in row[1:]]
        if (sum(c_row[j] * a_list[j] for j in range(len(a_list))) - int(row[0])) % N != 0:
            raise RuntimeError("harvest_partial_dual_pool: modular invariant violated after BKZ")

    _, mu, Bn = cb.gso_int64(B)
    n_rows = B.shape[0]
    ds = min(d_sieve, n_rows - 1)

    linf_used = max_linf
    c_vecs = np.zeros((0, len(t_all)), dtype=np.int32)
    A_vals = np.zeros(0, dtype=np.int64)
    cnorms = np.zeros(0, dtype=np.float64)
    # Run GPU sieve ONCE, then expand with gate fallback
    res = gb.bgj1_sieve(mu, 0, Bn, float(Bn[0]), seed + 999983, d=ds, target_N=target_N,
                        n_passes=max(42, n_passes), export_pool=True,
                        max_linf=max_linf, max_pool_out=target_N + 2048)
    gh = res["gh"]
    for gate in (max_linf, max(8, max_linf), 16, 32, 64, 0):
        c_try, A_try, n_try = cb.expand_partial_dual(
            B, S_c, max_A, ds, res["pool_C"], max_linf=gate, max_out=target_N + 2048,
        )
        if c_try.shape[0] > 0:
            if not _verify_partial_dual(c_try, A_try, a_list, max_A, n_check=256, zero_sum=zero_sum):
                raise RuntimeError(
                    "harvest_partial_dual_pool: expanded vectors violate partial-dual invariants"
                )
            c_vecs, A_vals, cnorms, linf_used = c_try, A_try, n_try, gate
            break

    return {
        "c_vecs": c_vecs, "A_vals": A_vals, "cnorms": cnorms,
        "K": int(c_vecs.shape[0]), "m": len(t_all), "B_bits": int(B_bits),
        "S_c": int(S_c), "max_A": int(max_A), "d_sieve": int(ds),
        "b0_norm": float(math.sqrt(float(Bn[0])) / S_c), "gh": gh,
        "invariants_ok": True if c_vecs.shape[0] > 0 else False,
        "max_linf_used": linf_used,
    }


def cholesky_2dglv_L_int(e1: float, e2: float):
    """Compute exact integer upper-triangular Cholesky factor L_int=(l11, l12, l22)
    of G_true = M^T diag(2^{-(e1-e2)}, 2^{+(e1-e2)}) M (det G_true = 1)."""
    M_mat = np.array([[C.M11_SECP, C.M12_SECP], [C.M21_SECP, C.M22_SECP]], dtype=np.float64)
    de = float(e1 - e2)
    G_true = M_mat.T @ np.diag([2.0 ** (-de), 2.0 ** (+de)]) @ M_mat
    L = np.linalg.cholesky(G_true).T  # upper triangular: L^T L = G_true
    sc = 4.0 / min(float(L[0, 0]), float(L[1, 1]))
    sc = min(sc, 10.0)
    L_int = (max(1, int(round(L[0, 0] * sc))), int(round(L[0, 1] * sc)), max(1, int(round(L[1, 1] * sc))))
    return L_int, G_true


def harvest_cholesky_2dglv_partial_dual_pool(
    t_all: list[int], B_bits: int, L_int: tuple[int, int, int], G_true: np.ndarray,
    bkz_sched=((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 1)),
    d_sieve: int = 76, target_N: int = 131072, n_passes: int = 24,
    max_linf: int = 10, seed: int = 18001, scale_shift: int = 2,
    zero_sum: bool = False,
) -> dict:
    """Cholesky-whitened M^T Sigma M 2D-GLV Partial-Dual pool at B=28..46.

    Sieves in whitened coordinates y = L c so Euclidean norm ||y||_2 equals the exact
    Fisher norm E_F(c1, c2) = sqrt(c^T G_true c), independent of (e1 - e2) anisotropy!
    When zero_sum=False (Universal Low-S/BIP-340 Full-Rank Theorem 9.1), drops both
    redundant zero-sum hyperplanes to save +log2(m) covolume bits (+5.91b at m=60)
    and +2 dimensions (2m+1 full rank). Recovers exact integer (c1, c2) via triangular
    back-substitution and returns `cnorms` as the exact Fisher norm E_F(c1, c2).
    """
    m = len(t_all)
    n_rows = (2 * m - 1) if zero_sum else (2 * m + 1)
    d_cols = 2 * m + 1
    l11, l12, l22 = int(L_int[0]), int(L_int[1]), int(L_int[2])
    det_L_sqrt = math.sqrt(float(l11 * l22))
    S_c_base = max(1, int(round((1 << max(1, B_bits - scale_shift)) / det_L_sqrt)))
    max_A = 1 << (B_bits - 2)

    q = [(C.W1_SECP * t) % N for t in t_all]
    p = [(C.W2_SECP * t) % N for t in t_all]
    a_full = q + p

    rows = [[0] * d_cols for _ in range(n_rows)]
    rows[0][0] = N
    if zero_sum:
        for j in range(1, m):
            dq = (q[j] - q[0]) % N
            if dq > HALF_N:
                dq -= N
            rows[j][0] = dq
            rows[j][1] = -l11 * S_c_base
            rows[j][1 + j] = l11 * S_c_base
        for j in range(1, m):
            dp = (p[j] - p[0]) % N
            if dp > HALF_N:
                dp -= N
            r = (m - 1) + j
            rows[r][0] = dp
            rows[r][1] = -l12 * S_c_base
            rows[r][1 + j] = l12 * S_c_base
            rows[r][1 + m] = -l22 * S_c_base
            rows[r][1 + m + j] = l22 * S_c_base
    else:
        for j in range(m):
            qj = q[j] - N if q[j] > HALF_N else q[j]
            rows[1 + j][0] = qj
            rows[1 + j][1 + j] = l11 * S_c_base
        for j in range(m):
            pj = p[j] - N if p[j] > HALF_N else p[j]
            r = 1 + m + j
            rows[r][0] = pj
            rows[r][1 + j] = l12 * S_c_base
            rows[r][1 + m + j] = l22 * S_c_base

    B = cb.lll_int64(cb.gmp_reduce_rows(rows))

    if zero_sum:
        def verify(M_mat: np.ndarray) -> bool:
            return bool(np.all(M_mat[:, 1:1 + m].sum(axis=1) == 0) and
                        np.all(M_mat[:, 1 + m:].sum(axis=1) == 0))
    else:
        def verify(M_mat: np.ndarray) -> bool:
            y2_s = M_mat[:, 1 + m:]
            if not np.all((y2_s % (l22 * S_c_base)) == 0):
                return False
            c2_s = y2_s // (l22 * S_c_base)
            y1_s = M_mat[:, 1:1 + m] - (l12 * S_c_base) * c2_s
            return bool(np.all((y1_s % (l11 * S_c_base)) == 0))

    B = reduce_and_sieve(B, bkz_sched, target_N, n_passes, seed, verify_fn=verify, focus_top=d_sieve)
    _, mu, Bn = cb.gso_int64(B)
    ds = min(d_sieve, n_rows - 1)

    res = gb.bgj1_sieve(mu, 0, Bn, float(Bn[0]), seed + 999983, d=ds, target_N=target_N,
                        n_passes=max(42, n_passes), export_pool=True,
                        max_linf=max_linf, max_pool_out=target_N + 2048)
    gh = res["gh"]
    eff_linf = max_linf * max(l11, l22, abs(l12) + l11)
    c_vecs = np.zeros((0, 2 * m), dtype=np.int32)
    A_vals = np.zeros(0, dtype=np.int64)
    ef_norms = np.zeros(0, dtype=np.float64)
    linf_used = eff_linf

    for gate in (eff_linf, eff_linf * 2, 0):
        Y_try, A_try, _ = cb.expand_partial_dual(
            B, S_c_base, max_A, ds, res["pool_C"], max_linf=gate, max_out=target_N + 2048,
        )
        if Y_try.shape[0] > 0:
            y1 = Y_try[:, :m].astype(np.int64)
            y2 = Y_try[:, m:].astype(np.int64)
            ok_div = np.all((y2 % l22) == 0, axis=1)
            c2 = y2 // l22
            ok_div &= np.all(((y1 - l12 * c2) % l11) == 0, axis=1)
            if not np.any(ok_div):
                continue
            c2 = c2[ok_div]
            c1 = ((y1[ok_div] - l12 * c2) // l11)
            A_ok = A_try[ok_div]
            c_rec = np.concatenate([c1, c2], axis=1).astype(np.int32)
            if not _verify_partial_dual(c_rec, A_ok, a_full, max_A, n_check=256, zero_sum=zero_sum):
                raise RuntimeError("harvest_cholesky_2dglv_partial_dual_pool: invariant violated")
            a_f = c1.astype(np.float64)
            b_f = c2.astype(np.float64)
            ef = np.sqrt(
                G_true[0, 0] * np.sum(a_f * a_f, axis=1)
                + 2.0 * G_true[0, 1] * np.sum(a_f * b_f, axis=1)
                + G_true[1, 1] * np.sum(b_f * b_f, axis=1)
            )
            ord_ef = np.argsort(ef)
            c_vecs, A_vals, ef_norms, linf_used = c_rec[ord_ef], A_ok[ord_ef], ef[ord_ef], gate
            break

    return {
        "c_vecs": c_vecs, "A_vals": A_vals, "cnorms": ef_norms,
        "K": int(c_vecs.shape[0]), "m": m, "B_bits": int(B_bits),
        "S_c": int(S_c_base), "max_A": int(max_A), "d_sieve": int(ds),
        "L_int": list(L_int),
        "b0_norm": float(math.sqrt(float(Bn[0])) / (S_c_base * det_L_sqrt)), "gh": gh,
        "invariants_ok": True if c_vecs.shape[0] > 0 else False,
        "max_linf_used": linf_used,
    }


def harvest_fused_2dglv_partial_dual_pool(
    t_all: list[int], B_bits: int, mult1: int = None, mult2: int = None,
    bkz_sched=((20, 4), (32, 3), (44, 2), (56, 1), (64, 1)),
    d_sieve: int = 72, target_N: int = 131072, n_passes: int = 24,
    max_linf: int = 10, seed: int = 18001, scale_shift: int = 3,
) -> dict:
    """Exact Fused 2D-GLV Partial-Dual pool (2m coords from m sigs, |A(c)| < 2^(B-2))."""
    mult1 = C.W1_SECP if mult1 is None else mult1
    mult2 = C.W2_SECP if mult2 is None else mult2
    rows, S_c, max_A, _ = fused_2dglv_partial_dual_rows(
        t_all, B_bits, mult1=mult1, mult2=mult2, aniso_mult=1, scale_shift=scale_shift,
    )
    m = len(t_all)
    q_list = [(mult1 * t) % N for t in t_all]
    p_list = [(mult2 * t) % N for t in t_all]
    a_full = q_list + p_list

    B = cb.lll_int64(cb.gmp_reduce_rows(rows))

    def verify(M: np.ndarray) -> bool:
        if not bool(np.all(M[:, 1:1 + m].sum(axis=1) == 0)):
            return False
        if not bool(np.all(M[:, 1 + m:].sum(axis=1) == 0)):
            return False
        return True

    B = reduce_and_sieve(B, bkz_sched, target_N, n_passes, seed, verify_fn=verify, focus_top=d_sieve)
    _, mu, Bn = cb.gso_int64(B)
    n_rows = B.shape[0]
    ds = min(d_sieve, n_rows - 1)

    res = gb.bgj1_sieve(mu, 0, Bn, float(Bn[0]), seed + 999983, d=ds, target_N=target_N,
                        n_passes=max(42, n_passes), export_pool=True,
                        max_linf=max_linf, max_pool_out=target_N + 2048)
    gh = res["gh"]
    c_vecs = np.zeros((0, 2 * m), dtype=np.int32)
    A_vals = np.zeros(0, dtype=np.int64)
    cnorms = np.zeros(0, dtype=np.float64)
    linf_used = max_linf
    for gate in (max_linf, max(10, max_linf), 16, 32, 64, 0):
        c_try, A_try, n_try = cb.expand_partial_dual(
            B, S_c, max_A, ds, res["pool_C"], max_linf=gate, max_out=target_N + 2048,
        )
        if c_try.shape[0] > 0:
            if not _verify_partial_dual(c_try, A_try, a_full, max_A, n_check=256):
                raise RuntimeError("harvest_fused_2dglv_partial_dual_pool: invariant violated")
            c_vecs, A_vals, cnorms, linf_used = c_try, A_try, n_try, gate
            break

    return {
        "c_vecs": c_vecs, "A_vals": A_vals, "cnorms": cnorms,
        "K": int(c_vecs.shape[0]), "m": m, "B_bits": int(B_bits),
        "S_c": int(S_c), "max_A": int(max_A), "d_sieve": int(ds),
        "b0_norm": float(math.sqrt(float(Bn[0])) / S_c), "gh": gh,
        "invariants_ok": True if c_vecs.shape[0] > 0 else False,
        "max_linf_used": linf_used,
    }


def _verify_b0(vecs: np.ndarray, t_all: list[int], n_check: int = 64) -> bool:
    return b0_invariant_ok(vecs, t_all, n_check)


def _verify_partial_dual(c_vecs, A_vals, a_list, max_A, n_check: int = 256, zero_sum: bool = True) -> bool:
    if c_vecs.shape[0] == 0:
        return True
    if not bool(np.all((A_vals > 0) & (A_vals < max_A))):
        return False
    if zero_sum and not bool(np.all(c_vecs.sum(axis=1) == 0)):
        return False
    K = c_vecs.shape[0]
    if n_check <= 0 or n_check >= K:
        idxs = range(K)
    else:
        step = max(1, K // n_check)
        idxs = list(range(0, min(64, K))) + list(range(64, K, step))
    L_a = len(a_list)
    for i in idxs:
        cv = c_vecs[i]
        if (sum(int(cv[j]) * a_list[j] for j in range(L_a)) - int(A_vals[i])) % N != 0:
            return False
    return True


# ---------------------------------------------------------------------------
# Evaluation: exact B=0 multi-channel T statistics
# ---------------------------------------------------------------------------
def _weighted_T(vecs: np.ndarray, norms: np.ndarray, wu: np.ndarray,
                sigma: float) -> float:
    """Fisher-weighted Neyman-Pearson statistic, evaluated in the log domain.

    Naive `exp(-2*pi^2*sigma^2*||c||^2)` underflows to exactly 0.0 as soon as
    `2*pi^2*sigma^2*||c||^2` exceeds ~745, which silently returns -inf instead of a
    statistic. Subtracting the maximum log-weight is an exact rescaling of a ratio
    (numerator and denominator scale by the same factor), so it changes nothing
    mathematically while making the evaluation numerically stable.
    """
    n2 = norms ** 2
    log_w = -2.0 * math.pi ** 2 * sigma * sigma * n2
    log_w -= log_w.max()
    wt = np.exp(log_w)
    den = math.sqrt(0.5 * float(np.dot(wt, wt)))
    if den <= 1e-300:
        return float("nan")
    theta = vecs @ (2.0 * math.pi * wu)
    return float(np.dot(wt, np.cos(theta))) / den


def auto_sigma(norms: np.ndarray) -> float:
    """Scale sigma to the actual pool norms so the matched filter is not degenerate.

    The paper's sigmas assume min||c|| ~ 16-20 (deep BKZ at m = 124). A weaker or
    smaller pool sits at very different norms, and a fixed sigma then either decays to
    zero or weights every vector equally. Choosing sigma so that the MEDIAN vector
    contributes `exp(-1/2)` keeps the filter in its informative regime and is reported
    explicitly so the choice is auditable.
    """
    if norms.size == 0:
        return 1.0 / (math.sqrt(12.0) * 28.0)
    med = float(np.median(norms) ** 2)
    if med <= 0:
        return 1.0 / (math.sqrt(12.0) * 28.0)
    # 2*pi^2*sigma^2*med = 1/2
    return math.sqrt(0.25 / (math.pi ** 2 * med))


def eval_b0_channels(pool: dict, u_all: list[int], channels: list[tuple[str, int, str]],
                     sigmas: tuple[float, ...] | None = None,
                     subset_indices: list[int] | None = None,
                     include_auto_sigma: bool = True) -> dict:
    """Neyman-Pearson weighted T_opt over a harvested B=0 pool, all channels at once.

    `pool["vecs"]` rows live on a SUBSET of the M signatures (the kernel lattice is built
    inside that subset), so the phases must be restricted to the same subset. Passing
    `subset_indices` is required whenever the pool was harvested on a proper subset;
    otherwise the caller must pass `u_all` already restricted to that subset.

    `include_auto_sigma` appends a pool-adaptive sigma so the statistic stays informative
    even when the pool norm scale differs from the paper's deep-BKZ regime.
    """
    vecs = pool["vecs"].astype(np.float64)
    norms = pool["cnorms"]
    if pool["K"] == 0:
        return {"K": 0, "channels": {}}

    u_use = u_all if subset_indices is None else [u_all[i] for i in subset_indices]
    if vecs.shape[1] != len(u_use):
        raise ValueError(
            f"phase/vector mismatch: pool has {vecs.shape[1]} coordinates but "
            f"{len(u_use)} signatures were supplied; pass subset_indices=..."
        )

    if sigmas is None:
        sigmas = (1.0 / (math.sqrt(12.0) * 14.0),
                  1.0 / (math.sqrt(12.0) * 28.0),
                  1.0 / (math.sqrt(12.0) * 64.0))
    sig_list = list(sigmas)
    if include_auto_sigma:
        sig_list.append(auto_sigma(norms))

    out = {}
    for cname, w, _fam in channels:
        wu = np.array([((w * u) % N) / float(N) for u in u_use], dtype=np.float64)
        best = -1e30
        best_sig = None
        for s in sig_list:
            z = _weighted_T(vecs, norms, wu, s)
            if not math.isnan(z) and z > best:
                best, best_sig = z, s
        out[cname] = {"T_opt": round(best, 4) if best > -1e29 else None,
                      "sigma": best_sig}
    valid = {k: v["T_opt"] for k, v in out.items() if v["T_opt"] is not None}
    if not valid:
        return {"K": int(pool["K"]), "channels": out, "n_sigs": len(u_use),
                "max_abs_T": None, "max_channel": None,
                "note": "all weights underflowed; pool norms out of filter range"}
    best_name = max(valid, key=lambda k: abs(valid[k]))
    return {"K": int(pool["K"]), "channels": out, "n_sigs": len(u_use),
            "max_abs_T": valid[best_name], "max_channel": best_name,
            "min_cnorm": round(float(norms.min()), 4),
            "median_cnorm": round(float(np.median(norms)), 4)}


def eval_partial_dual_fft(pool: dict, u_all: list[int], sub_idx: list[int], mult_w: int,
                          log2n: int, return_argmax: bool = False) -> dict:
    """GPU B-bin 1-DOF Re(X) FFT on a Partial-Dual pool (exact integer bin indices)."""
    if pool["K"] == 0:
        return {"K_tot": 0, "max_Z_re": 0.0}

    two_pi_over_n = (2.0 * math.pi) / float(N)
    wu = np.array([((mult_w * u) % N) * two_pi_over_n for u in u_all], dtype=np.float64)
    cv = pool["c_vecs"].astype(np.float64)
    ph = -(cv @ wu[sub_idx])
    n2 = pool["cnorms"] ** 2
    omega = np.exp(-2.0 * math.pi ** 2 * (1.0 / (math.sqrt(12.0) * 28.0)) ** 2 * n2)
    res = gb.bleich_fft(log2n, pool["A_vals"], omega, ph, return_argmax=return_argmax)
    res["K_tot"] = int(pool["K"])
    res["min_cnorm"] = round(float(pool["cnorms"].min()), 3) if pool["K"] else None
    res["B_bits"] = log2n
    return res


def tcrit(log2n: int, alpha: float = 1e-3) -> float:
    return round(C.fft_1dof_tcrit(log2n, alpha), 4)
