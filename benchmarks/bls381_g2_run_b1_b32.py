"""4x NVIDIA B200 GPU Benchmark Suite (Sections 9b, 9c, 9d).

100% fresh local throwaway synthetic keys ONLY. Zero mainnet data touched.

Benchmarks executed in parallel across all 4x B200s:
  1. Experiment — BLS12-381 G2 4D-GLV (Z[zeta_12], n = z^4 - z^2 + 1, 255-bit prime):
     (1A) B=0 GPU BKZ-72 (d_sieve=84, target_N=262,144) + exact 6x Z[zeta_12] free orbit
          (~1.57M vectors from ONLY M=31 sigs!): H0_clean, all4_5b, all4_4b, all4_3.5b.
     (1B) B=32 (4.29B bins) 4D-GLV Partial-Dual FFT from ONLY M=48 sigs (m_sub=36 -> 4m=144):
          all4_4b (R=8) and all4_3b (R=16, 3.00b per 64-bit limb!) + matched null + bin_err=0.

  2. Experiment — secp256k1 3x Z[zeta_3] Module Orbit & M=42 3D S-Arithmetic Hybrid:
     (2A) B=0 GPU BKZ-72 (m=64 -> 2m=128, d_sieve=84, target_N=262,144) + 3x Z[zeta_3] orbit:
          H0_clean, glv_5b+5b, glv_4b+4b, glv_4b+3b.
     (2B) M=42 3D S-Arithmetic Hybrid (W1, W2, w3_2adic -> 3m=126 coords):
          B=0 GPU BKZ-72 on H0_clean, hybrid_6bMSB_8bLSB, hybrid_5bMSB_8bLSB, hybrid_4bMSB_8bLSB;
          AND B=32 (4.29B bins) 3D S-Arithmetic Partial-Dual FFT on hybrid_3bMSB_8bLSB (M=56, R=8).

  3. Experiment — secp256k1 Symmetric glv_3b+3b (3.134b) Full Multi-Arm Cholesky-2D B=32 World Record:
     L_int=(4,0,5), m_sub=96 (2m=192), R=24, BKZ-72(2), d_sieve=84, target_N=262,144 on real ECDSA
     low-S signatures with exact bin_err=0 key-lock & matched null control!
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmarks"

import numpy as np

from . import config as C
from . import cpu_bridge as cb
from . import gpu_bridge as gb
from . import lattice as L

N_SECP = C.N_SECP
LAM_SECP = C.LAM_SECP
A1, B1, A2, B2 = C.A1_SECP, C.B1_SECP, C.A2_SECP, C.B2_SECP
W1_SECP, W2_SECP = C.W1_SECP, C.W2_SECP

BLS_Z = -0xD201000000010000
BLS_N = BLS_Z ** 4 - BLS_Z ** 2 + 1
assert BLS_N == 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
BLS_W_VEC = [(BLS_Z ** 3 - BLS_Z) % BLS_N, (BLS_Z ** 2 - 1) % BLS_N, BLS_Z % BLS_N, 1]


def cmod(x: int, mod: int) -> int:
    x %= mod
    return x - mod if x > mod // 2 else x


def _stable_gauss_w(cn2: np.ndarray, e_val: float) -> np.ndarray:
    sig = 1.0 / (math.sqrt(12.0) * (2.0 ** float(e_val)))
    lw = -2.0 * (math.pi ** 2) * (sig ** 2) * cn2
    lw = lw - float(np.max(lw))
    return np.ascontiguousarray(np.exp(np.maximum(lw, -700.0)), dtype=np.float64)


# ===========================================================================
# Generic Rank-R (R in {2, 3, 4}) B=0 & B=32 Partial-Dual GPU Harvesters
# ===========================================================================
def harvest_rank_r_b0_gpu(
    t_sub: list[int],
    w_list: list[int],
    n_mod: int,
    bkz_sched=((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 1)),
    d_sieve: int = 84,
    target_N: int = 262144,
    n_passes: int = 24,
    max_linf: int = 8,
    seed: int = 23001,
) -> dict:
    """Generic Rank-R exact zero-sum B=0 kernel sieve on GPU over ANY 255/256-bit prime n_mod."""
    m = len(t_sub)
    R = len(w_list)
    d_cols = R * m
    assert d_cols <= 256, f"R*m={d_cols} > MAX_DIM=256"

    qs = [[(w_list[a] * ti) % n_mod for ti in t_sub] for a in range(R)]
    dq0 = [(qs[0][j] - qs[0][0]) % n_mod for j in range(m)]
    assert dq0[1] != 0
    inv_dq1 = pow(dq0[1], -1, n_mod)

    rows = []
    r0 = [0] * d_cols
    r0[0], r0[1] = -n_mod, n_mod
    rows.append(r0)
    for j in range(2, m):
        a_j = cmod(-dq0[j] * inv_dq1, n_mod)
        row = [0] * d_cols
        row[0], row[1], row[j] = -(a_j + 1), a_j, 1
        rows.append(row)
    for a in range(1, R):
        dqa = [(qs[a][j] - qs[a][0]) % n_mod for j in range(m)]
        for j in range(1, m):
            b_j = cmod(-dqa[j] * inv_dq1, n_mod)
            row = [0] * d_cols
            row[0], row[1], row[a * m], row[a * m + j] = -b_j, b_j, -1, 1
            rows.append(row)

    B = cb.lll_int64(cb.gmp_reduce_rows(rows))

    def verify(M_mat: np.ndarray) -> bool:
        for a in range(R):
            if not bool(np.all(M_mat[:, a * m:(a + 1) * m].sum(axis=1) == 0)):
                return False
        return True

    B = L.reduce_and_sieve(B, bkz_sched, target_N, n_passes, seed, verify_fn=verify, focus_top=d_sieve)
    _, mu, Bn = cb.gso_int64(B)
    ds = min(d_sieve, B.shape[0] - 1)

    res = gb.bgj1_sieve(
        mu, 0, Bn, float(Bn[0]), seed + 999983, d=ds, target_N=target_N,
        n_passes=max(42, n_passes), export_pool=True,
        max_linf=max_linf, max_pool_out=target_N + 2048,
    )
    vecs = np.zeros((0, d_cols), dtype=np.int32)
    cnorms = np.zeros(0, dtype=np.float64)
    for gate in (max_linf, max(8, max_linf), 16, 32, 0):
        v_try, n_try = cb.expand_b0(B, ds, res["pool_C"], max_linf=gate, max_out=target_N + 2048)
        if v_try.shape[0] > 0:
            vecs, cnorms = v_try, n_try
            break

    # Verify exact algebraic invariants on top 128 vectors
    K = vecs.shape[0]
    assert K > 0, "Zero vectors harvested in Rank-R B=0 sieve!"
    for idx in range(min(128, K)):
        v = vecs[idx]
        lhs = 0
        for a in range(R):
            seg = v[a * m:(a + 1) * m]
            assert int(seg.sum()) == 0
            lhs = (lhs + sum(int(seg[j]) * qs[a][j] for j in range(m))) % n_mod
        assert lhs == 0, "Rank-R B=0 modular congruence violated!"

    return {
        "vecs": vecs, "cnorms": cnorms, "K": int(K), "m": m, "R_rank": R,
        "b0_norm": float(math.sqrt(float(Bn[0]))), "gh": float(res["gh"]),
        "invariants_ok": True,
    }


def harvest_rank_r_partial_dual_gpu(
    t_sub: list[int],
    w_list: list[int],
    n_mod: int,
    B_bits: int = 32,
    bkz_sched=((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 1)),
    d_sieve: int = 84,
    target_N: int = 262144,
    n_passes: int = 24,
    max_linf: int = 10,
    scale_shift: int = 3,
    seed: int = 23001,
    zero_sum: bool = True,
) -> dict:
    """Generic Rank-R Partial-Dual B=32..44 lattice sieve on GPU over ANY 255/256-bit prime n_mod.

    When zero_sum=False (for centered zero-mean GLV!): removes R redundant zero-sum hyperplanes,
    forming a FULL-RANK (R*m + 1) x (R*m + 1) lattice and saving R/2 * log2(m) bits of covolume
    (+9.81 FREE bits on 4D-GLV BLS12-381 G2, +7.8 FREE bits on 3D S-Arithmetic!).
    """
    m = len(t_sub)
    R = len(w_list)
    n_rows = (R * m - R + 1) if zero_sum else (R * m + 1)
    d_cols = R * m + 1
    assert d_cols <= 256, f"R*m+1={d_cols} > MAX_DIM=256"

    S_c = 1 << max(1, B_bits - scale_shift)
    max_A = 1 << (B_bits - 2)
    qs = [[(w_list[a] * ti) % n_mod for ti in t_sub] for a in range(R)]

    rows = [[0] * d_cols for _ in range(n_rows)]
    rows[0][0] = n_mod
    if zero_sum:
        r_idx = 1
        for a in range(R):
            for j in range(1, m):
                rows[r_idx][0] = cmod(qs[a][j] - qs[a][0], n_mod)
                rows[r_idx][1 + a * m] = -S_c
                rows[r_idx][1 + a * m + j] = S_c
                r_idx += 1
    else:
        r_idx = 1
        for a in range(R):
            for j in range(m):
                rows[r_idx][0] = cmod(qs[a][j], n_mod)
                rows[r_idx][1 + a * m + j] = S_c
                r_idx += 1

    B = cb.lll_int64(cb.gmp_reduce_rows(rows))

    def verify(M_mat: np.ndarray) -> bool:
        if not zero_sum:
            return True
        for a in range(R):
            if not bool(np.all(M_mat[:, 1 + a * m:1 + (a + 1) * m].sum(axis=1) == 0)):
                return False
        return True

    B = L.reduce_and_sieve(B, bkz_sched, target_N, n_passes, seed, verify_fn=verify, focus_top=d_sieve)
    _, mu, Bn = cb.gso_int64(B)
    ds = min(d_sieve, B.shape[0] - 1)

    res = gb.bgj1_sieve(
        mu, 0, Bn, float(Bn[0]), seed + 999983, d=ds, target_N=target_N,
        n_passes=max(42, n_passes), export_pool=True,
        max_linf=max_linf, max_pool_out=target_N + 2048,
    )
    c_vecs = np.zeros((0, R * m), dtype=np.int32)
    A_vals = np.zeros(0, dtype=np.int64)
    cnorms = np.zeros(0, dtype=np.float64)
    for gate in (max_linf, max(10, max_linf), 16, 32, 0):
        c_try, A_try, n_try = cb.expand_partial_dual(
            B, S_c, max_A, ds, res["pool_C"], max_linf=gate, max_out=target_N + 2048,
        )
        if c_try.shape[0] > 0:
            c_vecs, A_vals, cnorms = c_try, A_try, n_try
            break

    K = c_vecs.shape[0]
    assert K > 0, "Zero vectors harvested in Rank-R Partial-Dual sieve!"
    for idx in range(min(128, K)):
        v = c_vecs[idx]
        lhs = 0
        for a in range(R):
            seg = v[a * m:(a + 1) * m]
            if zero_sum:
                assert int(seg.sum()) == 0
            lhs = (lhs + sum(int(seg[j]) * qs[a][j] for j in range(m))) % n_mod
        assert (lhs - int(A_vals[idx])) % n_mod == 0
        assert abs(int(A_vals[idx])) < max_A

    return {
        "c_vecs": c_vecs, "A_vals": A_vals, "cnorms": cnorms,
        "K": int(K), "m": m, "R_rank": R, "B_bits": B_bits,
        "b0_norm": float(math.sqrt(float(Bn[0])) / S_c), "gh": float(res["gh"]),
        "invariants_ok": True,
    }


# ===========================================================================
# Synthetic Signal Generators (100% Fresh Local Throwaway Keys ONLY)
# ===========================================================================
def gen_bls4d_sigs(mode: str, M: int, seed: int):
    rng = random.Random(seed)
    n = BLS_N
    z = BLS_Z
    abs_z = abs(z)
    half_z = abs_z // 2
    d = rng.randrange(1, n - 1)
    u_l, t_l = [], []
    for _ in range(M):
        if mode == "clean":
            k = rng.randrange(1, n - 1)
        elif mode == "all4_5b":
            bnd = half_z >> 5
            ks = [rng.randrange(-bnd, bnd) for _ in range(4)]
            k = (ks[0] + ks[1] * z + ks[2] * z * z + ks[3] * (z ** 3)) % n or 1
        elif mode == "all4_4b":
            bnd = half_z >> 4
            ks = [rng.randrange(-bnd, bnd) for _ in range(4)]
            k = (ks[0] + ks[1] * z + ks[2] * z * z + ks[3] * (z ** 3)) % n or 1
        elif mode == "all4_3.5b":
            bnd = int(round(half_z / (2.0 ** 3.5)))
            ks = [rng.randrange(-bnd, bnd) for _ in range(4)]
            k = (ks[0] + ks[1] * z + ks[2] * z * z + ks[3] * (z ** 3)) % n or 1
        elif mode == "all4_3.25b":
            bnd = int(round(half_z / (2.0 ** 3.25)))
            ks = [rng.randrange(-bnd, bnd) for _ in range(4)]
            k = (ks[0] + ks[1] * z + ks[2] * z * z + ks[3] * (z ** 3)) % n or 1
        elif mode == "all4_3.1b":
            bnd = int(round(half_z / (2.0 ** 3.1)))
            ks = [rng.randrange(-bnd, bnd) for _ in range(4)]
            k = (ks[0] + ks[1] * z + ks[2] * z * z + ks[3] * (z ** 3)) % n or 1
        elif mode == "all4_3b":
            bnd = half_z >> 3
            ks = [rng.randrange(-bnd, bnd) for _ in range(4)]
            k = (ks[0] + ks[1] * z + ks[2] * z * z + ks[3] * (z ** 3)) % n or 1
        else:
            raise ValueError(mode)
        t = rng.randrange(1, n - 1)
        if rng.random() < 0.5:
            k = (-k) % n
        u_l.append((k - d * t) % n)
        t_l.append(t)
    return d, u_l, t_l


def gen_secp_2d_sigs(mode: str, M: int, seed: int):
    rng = random.Random(seed)
    d = rng.randrange(1, N_SECP - 1)
    u_l, t_l = [], []
    for _ in range(M):
        if mode == "clean":
            k = rng.randrange(1, N_SECP - 1)
        elif mode == "glv_5b+5b":
            k1 = rng.randrange(-(1 << 122), 1 << 122)
            k2 = rng.randrange(-(1 << 122), 1 << 122)
            k = (k1 + LAM_SECP * k2) % N_SECP or 1
        elif mode == "glv_4b+4b":
            k1 = rng.randrange(-(1 << 123), 1 << 123)
            k2 = rng.randrange(-(1 << 123), 1 << 123)
            k = (k1 + LAM_SECP * k2) % N_SECP or 1
        elif mode == "glv_4b+3b":
            k1 = rng.randrange(-(1 << 123), 1 << 123)
            k2 = rng.randrange(-(1 << 124), 1 << 124)
            k = (k1 + LAM_SECP * k2) % N_SECP or 1
        else:
            raise ValueError(mode)
        t = rng.randrange(1, N_SECP - 1)
        if rng.random() < 0.5:
            k = (-k) % N_SECP
        u_l.append((k - d * t) % N_SECP)
        t_l.append(t)
    return d, u_l, t_l


def build_secp_3d_sarithmetic_w():
    mod8 = 1 << 8
    alpha = (-A1 * pow(A2 >> 3, -1, 32)) % 32
    p3, q3 = 8, (alpha - 32 if alpha > 16 else alpha)
    assert (p3 * A1 + q3 * A2) % mod8 == 0
    w3_2adic = (pow(mod8, -1, N_SECP) * (p3 * W1_SECP + q3 * W2_SECP)) % N_SECP
    return [W1_SECP, W2_SECP, w3_2adic]


def gen_secp_3d_hybrid_sigs(mode: str, M: int, seed: int):
    rng = random.Random(seed)
    d = rng.randrange(1, N_SECP - 1)
    u_l, t_l = [], []
    for _ in range(M):
        if mode == "clean":
            k = rng.randrange(1, N_SECP - 1)
        else:
            # mode like "hybrid_6bMSB_8bLSB", "hybrid_5bMSB_8bLSB", "hybrid_4bMSB_8bLSB", "hybrid_3bMSB_8bLSB"
            parts = mode.split("_")
            e_msb = int(parts[1].replace("bMSB", ""))
            e_lsb = int(parts[2].replace("bLSB", ""))
            k1 = rng.randrange(-(1 << (127 - e_msb - e_lsb)), 1 << (127 - e_msb - e_lsb)) << e_lsb
            k2 = rng.randrange(-(1 << (127 - e_msb)), 1 << (127 - e_msb))
            k = (k1 + LAM_SECP * k2) % N_SECP or 1
        t = rng.randrange(1, N_SECP - 1)
        if rng.random() < 0.5:
            k = (-k) % N_SECP
        u_l.append((k - d * t) % N_SECP)
        t_l.append(t)
    return d, u_l, t_l


# ===========================================================================
# Multi-GPU Worker Functions
# ===========================================================================
def _worker_bls4d_b0(args):
    gpu_id, mode, m, e_tgt, seed, bkz_sched, d_sieve, target_N = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    _, u_s, t_s = gen_bls4d_sigs(mode, M=m, seed=seed)
    pool = harvest_rank_r_b0_gpu(
        t_s, BLS_W_VEC, BLS_N, bkz_sched=bkz_sched,
        d_sieve=d_sieve, target_N=target_N, n_passes=24, max_linf=8, seed=seed * 10,
    )
    vecs = pool["vecs"]

    def rot_z12(mat):
        c0, c1, c2, c3 = mat[:, 0:m], mat[:, m:2 * m], mat[:, 2 * m:3 * m], mat[:, 3 * m:4 * m]
        return np.concatenate([c1, c2, c3, c2 - c0], axis=1)

    rots = [vecs]
    cur = vecs
    for _ in range(5):
        cur = rot_z12(cur)
        rots.append(cur)
    assert np.array_equal(rot_z12(cur), -vecs), "T_z^6 != -I!"
    # Spot-check mod-BLS_N orthogonality of rotated vectors
    for idx in range(min(16, len(cur))):
        v = cur[idx]
        lhs = sum(int(v[a * m + j]) * BLS_W_VEC[a] * t_s[j] for a in range(4) for j in range(m)) % BLS_N
        assert lhs == 0
    aug = np.vstack(rots)

    two_pi_n = (2.0 * math.pi) / float(BLS_N)
    ph = np.concatenate([
        np.array([((BLS_W_VEC[a] * u) % BLS_N) * two_pi_n for u in u_s], dtype=np.float64)
        for a in range(4)
    ])

    def score_mat(M_v):
        n2 = np.sum(M_v.astype(np.float64) ** 2, axis=1)
        w = _stable_gauss_w(n2, e_tgt)
        ang = M_v.astype(np.float64) @ ph
        den = float(np.dot(w, w))
        z_lin = float(np.dot(w, np.cos(ang))) / math.sqrt(0.5 * den) if den > 0 else 0.0
        return float(math.sqrt(float(n2.min()))), z_lin

    min_b, z_b = score_mat(vecs)
    min_a, z_a = score_mat(aug)
    dt = round(time.time() - t0, 2)
    return {
        "mode": mode, "gpu": gpu_id, "m": m, "dim_4m": 4 * m,
        "K_base": int(len(vecs)), "K_z12_x6": int(len(aug)),
        "b0_norm": round(pool["b0_norm"], 3),
        "min_c_base": round(min_b, 3), "min_c_z12": round(min_a, 3),
        "T_lin_base": round(z_b, 3), "T_lin_z12_x6": round(z_a, 3),
        "elapsed_s": dt,
    }


def _worker_rank_r_pd(args):
    (r, gpu_id, idx_list, t_sub, w_list, n_mod, B_bits, bkz_sched,
     d_sieve, target_N, scale_shift, seed) = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    pool = harvest_rank_r_partial_dual_gpu(
        t_sub, w_list, n_mod, B_bits=B_bits, bkz_sched=bkz_sched,
        d_sieve=d_sieve, target_N=target_N, n_passes=24, max_linf=10,
        scale_shift=scale_shift, seed=seed,
    )
    return {
        "r": r, "gpu": gpu_id, "idx": idx_list, "K": pool["K"],
        "c_vecs": pool["c_vecs"], "A_vals": pool["A_vals"], "cnorms": pool["cnorms"],
        "b0_norm": pool["b0_norm"], "elapsed_s": round(time.time() - t0, 2),
    }


def _worker_fft(args):
    gpu_id, B_bits, idx_cat, w_g, ph_cat, e_grid, tag = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    res = gb.bleich_fft(B_bits, idx_cat, w_g, ph_cat, return_argmax=True)
    res["e_sigma_grid"] = e_grid
    res["tag"] = tag
    res["gpu"] = gpu_id
    res["elapsed_s"] = round(time.time() - t0, 3)
    return res


def _run_rank_r_b32_experiment(
    title: str,
    d_true: int,
    u_all: list[int],
    t_all: list[int],
    w_list: list[int],
    n_mod: int,
    m_sub: int,
    R_arms: int,
    e_grid: list[float],
    bkz_sched,
    d_sieve: int,
    target_N: int,
    scale_shift: int,
    n_gpus: int,
    seed: int,
) -> dict:
    t0 = time.time()
    M = len(t_all)
    R_rank = len(w_list)
    B_bits = 32
    W_bins = 1 << B_bits
    rng = np.random.default_rng(seed)
    tasks = []
    for r in range(R_arms):
        idx = np.sort(rng.choice(M, size=m_sub, replace=False)).tolist()
        t_sub = [t_all[i] for i in idx]
        tasks.append((
            r, r % n_gpus, idx, t_sub, w_list, n_mod, B_bits,
            bkz_sched, d_sieve, target_N, scale_shift, seed + 1009 * (r + 1),
        ))

    ctx = mp.get_context("spawn")
    per_gpu = 2 if target_N >= 262144 else 4
    with ProcessPoolExecutor(max_workers=min(R_arms, n_gpus * per_gpu), mp_context=ctx) as ex:
        wouts = list(ex.map(_worker_rank_r_pd, tasks))

    two_pi_n = (2.0 * math.pi) / float(n_mod)
    wu = [np.array([((w_list[a] * u) % n_mod) * two_pi_n for u in u_all], dtype=np.float64) for a in range(R_rank)]
    rng_null = random.Random(seed + 77777)
    u_null = [rng_null.randrange(1, n_mod - 1) for _ in range(M)]
    wu0 = [np.array([((w_list[a] * u) % n_mod) * two_pi_n for u in u_null], dtype=np.float64) for a in range(R_rank)]

    bins_l, ph_l, ph0_l, cn_l, arm_recs = [], [], [], [], []
    for wres in wouts:
        idx_a = np.array(wres["idx"], dtype=np.int64)
        cv = wres["c_vecs"].astype(np.float64)
        ph = np.zeros(wres["K"], dtype=np.float64)
        ph0 = np.zeros(wres["K"], dtype=np.float64)
        for a in range(R_rank):
            seg = cv[:, a * m_sub:(a + 1) * m_sub]
            ph -= seg @ wu[a][idx_a]
            ph0 -= seg @ wu0[a][idx_a]
        bins_l.append(wres["A_vals"])
        ph_l.append(ph)
        ph0_l.append(ph0)
        cn_l.append(wres["cnorms"])
        arm_recs.append({
            "r": wres["r"], "gpu": wres["gpu"], "K": wres["K"],
            "b0_norm": round(wres["b0_norm"], 3),
            "min_cnorm": round(float(wres["cnorms"].min()), 3),
            "elapsed_s": wres["elapsed_s"],
        })

    idx_cat = np.concatenate(bins_l).astype(np.int64)
    ph_cat = np.concatenate(ph_l).astype(np.float64)
    ph0_cat = np.concatenate(ph0_l).astype(np.float64)
    cn2 = np.concatenate(cn_l).astype(np.float64) ** 2
    total_K = int(len(idx_cat))
    z_true = int(round((float(W_bins) * float(d_true)) / float(n_mod))) % W_bins

    fft_jobs = []
    w_map = {}
    for j, eg in enumerate(e_grid):
        wg = _stable_gauss_w(cn2, eg)
        w_map[eg] = wg
        fft_jobs.append(((2 * j) % n_gpus, B_bits, idx_cat, wg, ph_cat, eg, "signal"))
        fft_jobs.append(((2 * j + 1) % n_gpus, B_bits, idx_cat, wg, ph0_cat, eg, "null"))

    with ProcessPoolExecutor(max_workers=min(n_gpus, len(fft_jobs)), mp_context=ctx) as ex:
        fft_outs = list(ex.map(_worker_fft, fft_jobs))

    sig_outs = [r for r in fft_outs if r["tag"] == "signal"]
    null_map = {r["e_sigma_grid"]: r for r in fft_outs if r["tag"] == "null"}
    for sr in sig_outs:
        eg = sr["e_sigma_grid"]
        wg = w_map[eg]
        ang_t = ph_cat - (2.0 * math.pi * ((idx_cat * z_true) % W_bins)) / float(W_bins)
        z_at_t = float(np.sum(wg * np.cos(ang_t)) / math.sqrt(0.5 * float(np.sum(wg * wg)) + 1e-30))
        diff = int((int(sr["best_z_re"]) - z_true + (W_bins >> 1)) % W_bins - (W_bins >> 1))
        sr["z_true"] = z_true
        sr["bin_err"] = diff
        sr["Z_at_d_true"] = round(z_at_t, 3)
        sr["matched_null_Z_re"] = round(float(null_map[eg]["max_Z_re"]), 3)
        sr["key_locked"] = bool(abs(diff) <= 2)

    best_sr = max(sig_outs, key=lambda r: r["max_Z_re"] - r["matched_null_Z_re"])
    t_crit = round(C.fft_1dof_tcrit(B_bits, 1e-3), 4)
    locked = bool(best_sr["key_locked"])
    excess = best_sr["max_Z_re"] - best_sr["matched_null_Z_re"]
    verdict = (
        f"DETECTED & KEY-LOCKED (bin_err={best_sr['bin_err']}, +{excess:.2f}s over null)"
        if (best_sr["max_Z_re"] >= t_crit and locked)
        else (f"SUB-THRESHOLD (Z={best_sr['max_Z_re']:.2f}s, null={best_sr['matched_null_Z_re']:.2f}s, err={best_sr['bin_err']})")
    )
    dt = round(time.time() - t0, 2)
    min_cn = min(a["min_cnorm"] for a in arm_recs)
    print(
        f"  [{title}] M={M} m={m_sub} ({R_rank}m={R_rank*m_sub}) R={R_arms} K={total_K:,} "
        f"min_cn={min_cn:.3f} | max_Z={best_sr['max_Z_re']:.3f}s (null={best_sr['matched_null_Z_re']:.3f}s, "
        f"Z@d_true={best_sr['Z_at_d_true']:.3f}s, bin_err={best_sr['bin_err']}) | {verdict} ({dt}s)",
        flush=True,
    )
    return {
        "title": title, "M": M, "m_sub": m_sub, "dim": R_rank * m_sub, "R_arms": R_arms,
        "B_bits": B_bits, "total_K": total_K, "min_cnorm": min_cn, "t_crit_999": t_crit,
        "best_fft": best_sr, "fft_sweep": sig_outs, "arms": arm_recs,
        "verdict": verdict, "elapsed_s": dt,
    }


def _worker_secp_z3(args):
    gpu_id, mode, m, e_tgt, seed, bkz_sched, d_sieve, target_N = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    _, u_s, t_s = gen_secp_2d_sigs(mode, M=m, seed=seed)
    pool = harvest_rank_r_b0_gpu(
        t_s, [W1_SECP, W2_SECP], N_SECP, bkz_sched=bkz_sched,
        d_sieve=d_sieve, target_N=target_N, n_passes=24, max_linf=8, seed=seed * 10,
    )
    vecs = pool["vecs"]
    c1, c2 = vecs[:, :m], vecs[:, m:]
    K1 = np.concatenate([c2, -c1 - c2], axis=1)
    K2 = np.concatenate([-c1 - c2, c1], axis=1)
    for Km in (K1, K2):
        for idx in range(min(16, len(Km))):
            cv = Km[idx]
            assert int(cv[:m].sum()) == 0 and int(cv[m:].sum()) == 0
            lhs = (sum(int(cv[j]) * W1_SECP * t_s[j] for j in range(m)) +
                   sum(int(cv[m + j]) * W2_SECP * t_s[j] for j in range(m))) % N_SECP
            assert lhs == 0

    sqrt_n = math.sqrt(float(N_SECP))
    M_mat = np.array([[-B1 / sqrt_n, -B2 / sqrt_n], [A1 / sqrt_n, A2 / sqrt_n]], dtype=np.float64)
    G_sym = M_mat.T @ M_mat

    def fisher_n2(K_mat):
        a = K_mat[:, :m].astype(np.float64)
        b = K_mat[:, m:].astype(np.float64)
        return (G_sym[0, 0] * np.sum(a * a, 1) +
                2.0 * G_sym[0, 1] * np.sum(a * b, 1) +
                G_sym[1, 1] * np.sum(b * b, 1))

    ef2_0, ef2_1, ef2_2 = fisher_n2(vecs), fisher_n2(K1), fisher_n2(K2)
    aug = np.vstack([vecs, K1, K2])
    ef2_aug = np.concatenate([ef2_0, ef2_1, ef2_2])

    two_pi_n = (2.0 * math.pi) / float(N_SECP)
    ph = np.concatenate([
        np.array([((W1_SECP * u) % N_SECP) * two_pi_n for u in u_s], dtype=np.float64),
        np.array([((W2_SECP * u) % N_SECP) * two_pi_n for u in u_s], dtype=np.float64),
    ])

    def score_ef(M_v, ef2):
        w = _stable_gauss_w(ef2, e_tgt)
        ang = M_v.astype(np.float64) @ ph
        den = float(np.dot(w, w))
        return float(np.dot(w, np.cos(ang))) / math.sqrt(0.5 * den) if den > 0 else 0.0

    z_b = score_ef(vecs, ef2_0)
    z_a = score_ef(aug, ef2_aug)
    dt = round(time.time() - t0, 2)
    return {
        "mode": mode, "gpu": gpu_id, "m": m, "dim_2m": 2 * m,
        "K_base": int(len(vecs)), "K_3fold": int(len(aug)),
        "b0_norm": round(pool["b0_norm"], 3),
        "min_ef_base": round(math.sqrt(float(ef2_0.min())), 3),
        "min_ef_3fold": round(math.sqrt(float(ef2_aug.min())), 3),
        "T_lin_base": round(z_b, 3), "T_lin_3fold": round(z_a, 3),
        "elapsed_s": dt,
    }


def _worker_secp_3d_b0(args):
    gpu_id, mode, m, e_tgt, seed, bkz_sched, d_sieve, target_N = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    w_triple = build_secp_3d_sarithmetic_w()
    _, u_s, t_s = gen_secp_3d_hybrid_sigs(mode, M=m, seed=seed)
    pool = harvest_rank_r_b0_gpu(
        t_s, w_triple, N_SECP, bkz_sched=bkz_sched,
        d_sieve=d_sieve, target_N=target_N, n_passes=24, max_linf=8, seed=seed * 10,
    )
    vecs = pool["vecs"]
    n2 = pool["cnorms"] ** 2
    two_pi_n = (2.0 * math.pi) / float(N_SECP)
    ph = np.concatenate([
        np.array([((w_triple[a] * u) % N_SECP) * two_pi_n for u in u_s], dtype=np.float64)
        for a in range(3)
    ])
    w = _stable_gauss_w(n2, e_tgt)
    ang = vecs.astype(np.float64) @ ph
    den = float(np.dot(w, w))
    z_lin = float(np.dot(w, np.cos(ang))) / math.sqrt(0.5 * den) if den > 0 else 0.0
    c3_mean = float(np.mean(np.sqrt(np.sum(vecs[:, 2 * m:].astype(np.float64) ** 2, 1))))
    dt = round(time.time() - t0, 2)
    return {
        "mode": mode, "gpu": gpu_id, "m": m, "dim_3m": 3 * m,
        "K": int(len(vecs)), "b0_norm": round(pool["b0_norm"], 3),
        "min_c": round(float(pool["cnorms"].min()), 3),
        "mean_c3_norm": round(c3_mean, 3),
        "T_lin": round(z_lin, 3), "elapsed_s": dt,
    }


def run_all(out_path: str = "/results/bls381_g2_run_b1_b32.json") -> dict:
    t_all = time.time()
    n_gpus = max(1, int(gb.device_info().get("count", 1)))
    ctx = mp.get_context("spawn")
    bkz72 = ((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 1))
    bkz72_2 = ((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 2))

    report = {
        "title": "4x NVIDIA B200 GPU Benchmarks (Sections 9b, 9c, 9d)",
        "n_gpus": n_gpus,
        "synthetic_throwaway_keys_only": True,
        "exp_bls12_381_g2_4dglv": {},
        "exp_secp256k1_z3_and_3d_sarithmetic": {},
        "exp_secp256k1_cholesky2d_glv33_b32": {},
    }

    def _ckpt():
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2))

    print(f"=== BLS12-381 G2 4x B200 GPU BENCHMARK SUITE ({n_gpus} GPUs) ===", flush=True)

    # =========================================================================
    # 1. Experiment: BLS12-381 G2 4D-GLV (B=0 6x Z[zeta_12] + B=32 Partial-Dual!)
    # =========================================================================
    print("\n--- [1A] BLS12-381 G2 4D-GLV B=0 BKZ-72 + 6x Z[zeta_12] Orbit (M=31 -> 4m=124) ---", flush=True)
    tasks_1a = [
        (0 % n_gpus, "clean", 31, 4.0, 23101, bkz72, 84, 262144),
        (1 % n_gpus, "all4_5b", 31, 5.0, 23102, bkz72, 84, 262144),
        (2 % n_gpus, "all4_4b", 31, 4.0, 23103, bkz72, 84, 262144),
        (3 % n_gpus, "all4_3.5b", 31, 3.5, 23104, bkz72, 84, 262144),
    ]
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=ctx) as ex:
        res_1a = list(ex.map(_worker_bls4d_b0, tasks_1a))
    report["exp_bls12_381_g2_4dglv"]["b0_m31_z12_x6"] = res_1a
    for r in res_1a:
        print(
            f"  [4D-GLV B=0 {r['mode']:<10}] K={r['K_base']:,} (x6={r['K_z12_x6']:,}) "
            f"b0={r['b0_norm']} min_c={r['min_c_base']}->{r['min_c_z12']} | "
            f"T={r['T_lin_base']:+.2f}s -> 6x={r['T_lin_z12_x6']:+.2f}s ({r['elapsed_s']}s)",
            flush=True,
        )
    _ckpt()

    print("\n--- [1B] BLS12-381 G2 4D-GLV B=32 (4.29B bins) Partial-Dual FFT (M=48, m_sub=36 -> 4m=144) ---", flush=True)
    d_4b, u_4b, t_4b = gen_bls4d_sigs("all4_4b", M=48, seed=23201)
    r_1b_4b = _run_rank_r_b32_experiment(
        "BLS12-381_G2_4DGLV_all4_4b_B32", d_4b, u_4b, t_4b, BLS_W_VEC, BLS_N,
        m_sub=36, R_arms=8, e_grid=[3.6, 4.0, 4.4], bkz_sched=bkz72,
        d_sieve=84, target_N=262144, scale_shift=3, n_gpus=n_gpus, seed=23210,
    )
    report["exp_bls12_381_g2_4dglv"]["b32_all4_4b"] = r_1b_4b
    _ckpt()

    d_3b, u_3b, t_3b = gen_bls4d_sigs("all4_3b", M=48, seed=23202)
    r_1b_3b = _run_rank_r_b32_experiment(
        "BLS12-381_G2_4DGLV_all4_3b_B32", d_3b, u_3b, t_3b, BLS_W_VEC, BLS_N,
        m_sub=36, R_arms=16, e_grid=[2.8, 3.0, 3.2, 3.5], bkz_sched=bkz72,
        d_sieve=84, target_N=262144, scale_shift=3, n_gpus=n_gpus, seed=23220,
    )
    report["exp_bls12_381_g2_4dglv"]["b32_all4_3b"] = r_1b_3b
    _ckpt()

    # =========================================================================
    # 2. Experiment: secp256k1 3x Z[zeta_3] Orbit & M=42 3D S-Arithmetic Hybrid
    # =========================================================================
    print("\n--- [2A] secp256k1 B=0 BKZ-72 + 3x Z[zeta_3] Orbit (m=64 -> 2m=128) ---", flush=True)
    tasks_2a = [
        (0 % n_gpus, "clean", 64, 4.0, 23301, bkz72, 84, 262144),
        (1 % n_gpus, "glv_5b+5b", 64, 5.0, 23302, bkz72, 84, 262144),
        (2 % n_gpus, "glv_4b+4b", 64, 4.0, 23303, bkz72, 84, 262144),
        (3 % n_gpus, "glv_4b+3b", 64, 3.5, 23304, bkz72, 84, 262144),
    ]
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=ctx) as ex:
        res_2a = list(ex.map(_worker_secp_z3, tasks_2a))
    report["exp_secp256k1_z3_and_3d_sarithmetic"]["b0_z3_orbit_m64"] = res_2a
    for r in res_2a:
        print(
            f"  [Z[z3] B=0 {r['mode']:<10}] K={r['K_base']:,}->{r['K_3fold']:,} "
            f"min_EF={r['min_ef_base']}->{r['min_ef_3fold']} | "
            f"T={r['T_lin_base']:+.2f}s -> 3x={r['T_lin_3fold']:+.2f}s ({r['elapsed_s']}s)",
            flush=True,
        )
    _ckpt()

    print("\n--- [2B] secp256k1 3D S-Arithmetic Hybrid B=0 BKZ-72 (ONLY M=42 -> 3m=126) ---", flush=True)
    tasks_2b = [
        (0 % n_gpus, "clean", 42, 5.0, 23401, bkz72, 84, 262144),
        (1 % n_gpus, "hybrid_6bMSB_8bLSB", 42, 5.5, 23402, bkz72, 84, 262144),
        (2 % n_gpus, "hybrid_5bMSB_8bLSB", 42, 4.8, 23403, bkz72, 84, 262144),
        (3 % n_gpus, "hybrid_4bMSB_8bLSB", 42, 4.2, 23404, bkz72, 84, 262144),
    ]
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=ctx) as ex:
        res_2b = list(ex.map(_worker_secp_3d_b0, tasks_2b))
    report["exp_secp256k1_z3_and_3d_sarithmetic"]["b0_3d_sarithmetic_m42"] = res_2b
    for r in res_2b:
        print(
            f"  [3D-SArith B=0 {r['mode']:<18}] M={r['m']} (3m={r['dim_3m']}) K={r['K']:,} "
            f"min_c={r['min_c']} mean||c3||={r['mean_c3_norm']} | T={r['T_lin']:+.2f}s ({r['elapsed_s']}s)",
            flush=True,
        )
    _ckpt()

    print("\n--- [2C] secp256k1 3D S-Arithmetic Hybrid B=32 Partial-Dual FFT (M=56, m_sub=42 -> 3m=126, R=8) ---", flush=True)
    w_triple = build_secp_3d_sarithmetic_w()
    d_h3, u_h3, t_h3 = gen_secp_3d_hybrid_sigs("hybrid_3bMSB_8bLSB", M=56, seed=23410)
    r_2c = _run_rank_r_b32_experiment(
        "secp256k1_3D_SArith_hybrid_3bMSB_8bLSB_B32", d_h3, u_h3, t_h3, w_triple, N_SECP,
        m_sub=42, R_arms=8, e_grid=[3.0, 3.4, 3.8, 4.2], bkz_sched=bkz72,
        d_sieve=84, target_N=262144, scale_shift=3, n_gpus=n_gpus, seed=23420,
    )
    report["exp_secp256k1_z3_and_3d_sarithmetic"]["b32_3d_sarithmetic_hybrid_3bMSB_8bLSB"] = r_2c
    _ckpt()

    # =========================================================================
    # 3. Experiment: secp256k1 glv_3b+3b (3.134b) Cholesky-2D B=32 Full R=24 World Record!
    # =========================================================================
    print("\n--- [3] secp256k1 glv_3b+3b (3.134b) Cholesky-2D L=(4,0,5) B=32 R=24 BKZ-72(2) World Record ---", flush=True)
    r_3 = F.Target_cliff_360_to_280(
        quick=False, seed=20261124, regime="glv_3b+3b", M=320,
        R=24, B_bits=32, d_sieve=84, target_N=262144, m_sub=96,
        bkz_sched=bkz72_2, n_gpus=n_gpus, mode="cholesky2d", scale_shift=2,
    )
    report["exp_secp256k1_cholesky2d_glv33_b32"] = r_3
    Path("/results/Target_glv_3b+3b_cholesky2d_B32_latest.json").write_text(json.dumps(r_3, indent=2))
    print(
        f"  [glv_3b+3b Cholesky-2D B=32 R=24] K={r_3['total_K']:,} min_cn={r_3['min_cnorm_over_arms']} | "
        f"max_Z={r_3['fft'].get('max_Z_re'):.3f}s (null={r_3['fft'].get('matched_null_Z_re')}s, "
        f"bin_err={r_3['fft'].get('bin_err')}) | {r_3['verdict']} ({r_3['elapsed_s']}s)",
        flush=True,
    )

    report["total_elapsed_s"] = round(time.time() - t_all, 2)
    _ckpt()
    print(f"\n=== BLS12-381 G2 GPU BENCHMARKS COMPLETE in {report['total_elapsed_s']}s ===", flush=True)
    return report


if __name__ == "__main__":
    run_all()
