"""BLS12-381 G2 GPU Frontier Hyper-Engine on 8x NVIDIA B200 (1.43 TiB HBM3e).

New Capabilities Built & Tested Wave-by-Wave:
  1. Single-GPU B=34 (17.18B bins) + 8-GPU Exact Coset-Sharded B=36..42 (68B..4.4T bins!) FFT
  2. fp16 (__half2) Shared-Memory Bucket Cache + float4 Loads + SIEVE_MAX_D=128 (BKZ-80..96, d_sieve=96..108)
  3. Exact Neyman-Pearson 1D Trapezoidal & 4D prod-sinc Characteristic Function Weights
  4. Coherent Multi-Channel Partial-Dual Superposition (Theorem 14 candidate: w1 + w2 + w1-w2 -> same z_true!)
  5. Sub-3.00b Sound-Barrier Assault: glv_3b+3b (3.134b), BLS12-381 G2 all4_3b (3.000b),
     glv_2.8b+2.8b (2.934b), k1_only_5b (2.458b on CF(-6,+1))

STRICT SAFETY:
  - All key-lock / breaking benchmarks use 100% fresh local throwaway synthetic keys ONLY.
  - Any real-corpus audit enforces return_argmax=False inside CUDA (zero key bits ever returned).
"""
from __future__ import annotations

import argparse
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
from . import nonce as nz
from . import bls381_g2_run_b1_b32 as w23

N_SECP = C.N_SECP
HALF_N = C.HALF_N
LAM_SECP = C.LAM_SECP
W1_SECP, W2_SECP = C.W1_SECP, C.W2_SECP
M11, M12, M21, M22 = C.M11_SECP, C.M12_SECP, C.M21_SECP, C.M22_SECP


# ===========================================================================
# Multi-GPU Exact Coset-Sharded B=33..44 FFT Driver (100% Bit-Exact!)
# ===========================================================================
def _coset_worker(args):
    gpu_id, B_tot, B_fft, r0, r1, idx, w, ph, return_argmax = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    r = gb.bleich_fft_coset_range(
        B_tot, B_fft, r0, r1, idx, w, ph, return_argmax=return_argmax,
    )
    if not return_argmax:
        assert r["best_z_re"] == 0 and r["best_z_mag"] == 0, "KEY-FREE SAFETY VIOLATION!"
    r["gpu"] = gpu_id
    r["elapsed_s"] = round(time.time() - t0, 3)
    return r


def run_super_fft(
    B_tot: int,
    idx_cat: np.ndarray,
    w_cat: np.ndarray,
    ph_cat: np.ndarray,
    n_gpus: int = 8,
    B_fft: int | None = None,
    return_argmax: bool = True,
) -> dict:
    """Runs exact 2^B_tot Bleichenbacher FFT across n_gpus B200s (B_tot up to 44 = 17.6T bins!)."""
    t0 = time.time()
    if B_tot <= 34 and n_gpus == 1:
        r = gb.bleich_fft(B_tot, idx_cat, w_cat, ph_cat, return_argmax=return_argmax)
        r["elapsed_s"] = round(time.time() - t0, 3)
        return r

    if B_fft is None:
        # Pick B_fft so each of the n_gpus gets at least 1 coset & fits cleanly in 178 GiB HBM3e
        # B_fft = 33 uses ~73 GiB VRAM (~0.42s/coset); B_fft = 32 uses ~35 GiB (~0.21s/coset)
        if B_tot >= 36:
            B_fft = 33
        elif B_tot >= 34:
            B_fft = 32
        else:
            B_fft = max(29, B_tot - int(math.log2(max(1, n_gpus))))
    B_fft = min(B_fft, B_tot, 34)
    C_cosets = 1 << (B_tot - B_fft)
    workers = min(n_gpus, C_cosets)
    per_w = C_cosets // workers

    jobs = []
    for g in range(workers):
        r0 = g * per_w
        r1 = C_cosets if g == workers - 1 else (g + 1) * per_w
        jobs.append((g, B_tot, B_fft, r0, r1, idx_cat, w_cat, ph_cat, return_argmax))

    ctx = mp.get_context("spawn")
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            outs = list(ex.map(_coset_worker, jobs))
    else:
        outs = [_coset_worker(jobs[0])]

    best_re = max(outs, key=lambda x: x["max_Z_re"])
    best_mg = max(outs, key=lambda x: x["max_mag"])
    W_tot = float(1 << B_tot) - 1.0
    tot_sm = sum(x["sum_m"] for x in outs)
    tot_sm2 = sum(x["sum_m2"] for x in outs)
    mn = tot_sm / W_tot
    var = max(1e-24, (tot_sm2 / W_tot) - mn * mn)
    ray_snr = (best_mg["max_mag"] - mn) / math.sqrt(var)

    return {
        "B_tot": B_tot,
        "B_fft": B_fft,
        "C_cosets": C_cosets,
        "n_gpus_fft": workers,
        "max_Z_re": float(best_re["max_Z_re"]),
        "best_z_re": int(best_re["best_z_re"]) if return_argmax else 0,
        "max_ray_snr": float(ray_snr),
        "best_z_ray": int(best_mg["best_z_mag"]) if return_argmax else 0,
        "elapsed_s": round(time.time() - t0, 3),
    }


# ===========================================================================
# Exact Neyman-Pearson prod-sinc Characteristic Function Weights
# ===========================================================================
def exact_1d_glv_prodsinc_weights(c_vecs: np.ndarray, p: int, q: int, e1: float, e2: float) -> np.ndarray:
    """Exact Neyman-Pearson CF weight for 1D channel w = p*W1 + q*W2 on glv_(e1)+(e2):
       w*k / n = (p*M11 + q*M12)*(k1/sqrt(n)) + (p*M21 + q*M22)*(k2/sqrt(n))
       with k1 ~ U[-2^{-e1}/2, +2^{-e1}/2]*sqrt(n), k2 ~ U[-2^{-e2}/2, +2^{-e2}/2]*sqrt(n).
    """
    a1 = (p * M11 + q * M12) * (2.0 ** (-float(e1)))
    a2 = (p * M21 + q * M22) * (2.0 ** (-float(e2)))
    # np.sinc(x) = sin(pi*x)/(pi*x) == E[exp(2*pi*i * x * U)] for U ~ Uniform[-1/2, +1/2]!
    cf = c_vecs.astype(np.float64)
    # Chunked to keep peak RAM low for 10M+ vectors
    K = cf.shape[0]
    out = np.empty(K, dtype=np.float64)
    chunk = 131072
    for s in range(0, K, chunk):
        e = min(K, s + chunk)
        blk = cf[s:e]
        out[s:e] = np.prod(np.sinc(a1 * blk) * np.sinc(a2 * blk), axis=1)
    return out


def exact_4d_bls_prodsinc_weights(c_vecs: np.ndarray, e_limb: float) -> np.ndarray:
    """Exact Neyman-Pearson CF weight for BLS12-381 G2 4D-GLV (M_4 = -I_4 + O(2^-64)):
       prod_{a=0}^3 prod_j sinc(2^{-e_limb} * c_j^(a)).
    """
    sc = 2.0 ** (-float(e_limb))
    K = c_vecs.shape[0]
    out = np.empty(K, dtype=np.float64)
    chunk = 131072
    for s in range(0, K, chunk):
        e = min(K, s + chunk)
        blk = c_vecs[s:e].astype(np.float64)
        out[s:e] = np.prod(np.sinc(sc * blk), axis=1)
    return out


def stable_gauss_weights(cn2: np.ndarray, e_val: float) -> np.ndarray:
    sig = 1.0 / (math.sqrt(12.0) * (2.0 ** float(e_val)))
    lw = -2.0 * (math.pi ** 2) * (sig ** 2) * cn2
    lw = lw - float(np.max(lw))
    return np.ascontiguousarray(np.exp(np.maximum(lw, -700.0)), dtype=np.float64)


# ===========================================================================
# Step 0: GPU Kernel Certification (B=34, B=38, B=40 + fp16 SMEM d_sieve=100)
# ===========================================================================
def step_cert(out_path: str = "/results/bls381_g2_hyper_.json") -> dict:
    print("=== STEP 0: HYPER-ENGINE CERTIFICATION ON 8x B200 ===", flush=True)
    n_gpus = int(gb.device_info()["count"])
    rng = np.random.default_rng(20261124)
    res = {"n_gpus": n_gpus, "fft_tests": [], "sieve_bench": []}

    # 1. Single-GPU B=34 (17.18B bins)
    B = 34; W = 1 << B; z_t = 12345678901; K = 800
    idx = rng.integers(1, W >> 2, size=K, dtype=np.int64)
    w = np.ones(K, dtype=np.float64)
    ph = np.array([2.0 * math.pi * ((int(a) * z_t) % W) / float(W) for a in idx], dtype=np.float64)
    t0 = time.time()
    r34 = gb.bleich_fft(34, idx, w, ph, return_argmax=True)
    dt34 = round(time.time() - t0, 3)
    rec34 = {"B": 34, "bins": W, "Z": round(r34["max_Z_re"], 4), "exp_Z": round(math.sqrt(2 * K), 4),
             "bin_err": int(r34["best_z_re"] - z_t), "elapsed_s": dt34}
    res["fft_tests"].append(rec34)
    print(f"  [B=34 17.18B bins 1xB200] Z={rec34['Z']} (exp={rec34['exp_Z']}) err={rec34['bin_err']} dt={dt34}s", flush=True)
    assert rec34["bin_err"] == 0

    # 2. 8x B200 Coset-Sharded B=38 (274.9B bins) & B=40 (1.10 TRILLION bins!)
    for B_tot, B_fft, z_t in [(38, 33, 187654321099), (40, 33, 876543210987)]:
        W = 1 << B_tot; K = 800
        idx = rng.integers(1, W >> 2, size=K, dtype=np.int64)
        idx[0] = 1 << B_fft  # explicitly verify A == W_fft (b == 0) edge case!
        w = np.ones(K, dtype=np.float64)
        ph = np.array([2.0 * math.pi * ((int(a) * z_t) % W) / float(W) for a in idx], dtype=np.float64)
        rr = run_super_fft(B_tot, idx, w, ph, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
        rec = {"B": B_tot, "B_fft": B_fft, "bins": W, "Z": round(rr["max_Z_re"], 4),
               "exp_Z": round(math.sqrt(2 * K), 4), "bin_err": int(rr["best_z_re"] - z_t),
               "elapsed_s": rr["elapsed_s"]}
        res["fft_tests"].append(rec)
        print(f"  [B={B_tot} ({W/1e9:.1f}B bins) {n_gpus}xB200] Z={rec['Z']} (exp={rec['exp_Z']}) err={rec['bin_err']} dt={rec['elapsed_s']}s", flush=True)
        assert rec["bin_err"] == 0

    # 3. FP16 SMEM Hyper-Sieve: B=32 vs B=38 vs B=40 at d_sieve=84 vs d_sieve=96/100!
    print("\n--- Hyper-Sieve B=32 vs B=38 vs B=40 Norm Collapse Benchmark (8x B200 parallel) ---", flush=True)
    _, _, t_all, _, _ = nz.gen_real_ecdsa_low_s(random.Random(25001), 160, "clean", verify_every=32)

    bench_specs = [
        (0, "B32_m124_ds84_BKZ72_N524k", 32, 124, 84, 524288, ((20,3),(32,2),(44,2),(56,2),(64,2),(72,2)), 3),
        (1, "B38_m120_ds88_BKZ76_N524k", 38, 120, 88, 524288, ((20,3),(32,2),(44,2),(56,2),(64,2),(72,2),(76,1)), 3),
        (2, "B40_m116_ds88_BKZ76_N524k", 40, 116, 88, 524288, ((20,3),(32,2),(44,2),(56,2),(64,2),(72,2),(76,1)), 3),
        (3, "B40_m120_ds96_BKZ80_N524k", 40, 120, 96, 524288, ((20,3),(32,2),(44,2),(56,2),(64,2),(72,2),(80,1)), 3),
        (4, "B40_m124_ds96_BKZ84_N524k", 40, 124, 96, 524288, ((20,3),(32,2),(44,2),(56,2),(64,2),(72,2),(80,1),(84,1)), 3),
        (5, "B40_m124_ds100_BKZ80_N1M",  40, 124, 100, 1048576, ((20,3),(32,2),(44,2),(56,2),(64,2),(72,1),(80,1)), 3),
        (6, "B42_m116_ds96_BKZ80_N524k", 42, 116, 96, 524288, ((20,3),(32,2),(44,2),(56,2),(64,2),(72,2),(80,1)), 3),
        (7, "B40_m108_ds88_BKZ76_N524k", 40, 108, 88, 524288, ((20,3),(32,2),(44,2),(56,2),(64,2),(72,2),(76,1)), 3),
    ]
    tasks = [(g, name, t_all[:m], B_b, ds, tN, sched, ss, 25100 + g)
             for (g, name, B_b, m, ds, tN, sched, ss) in bench_specs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
        bouts = list(ex.map(_bench_sieve_worker, tasks))
    res["sieve_bench"] = bouts
    for b in bouts:
        print(f"  [{b['name']:<27}] B={b['B']} m={b['m']} ds={b['ds']} K={b['K']:,} | b0={b['b0_norm']:.3f} min_cn={b['min_cn']:.3f} p01={b['p01_cn']:.3f} med={b['med_cn']:.3f} | {b['elapsed_s']}s", flush=True)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=2))
    return res


def _bench_sieve_worker(args):
    gpu_id, name, t_sub, B_bits, d_sieve, target_N, bkz_sched, scale_shift, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    pool = L.harvest_partial_dual_pool(
        t_sub, W1_SECP, B_bits, bkz_sched=bkz_sched, d_sieve=d_sieve,
        target_N=target_N, n_passes=24, max_linf=10, seed=seed, scale_shift=scale_shift,
    )
    cn = pool["cnorms"]
    return {
        "name": name, "gpu": gpu_id, "B": B_bits, "m": len(t_sub), "ds": d_sieve,
        "K": int(pool["K"]), "b0_norm": round(float(pool["b0_norm"]), 3),
        "min_cn": round(float(cn.min()), 3),
        "p01_cn": round(float(np.percentile(cn, 1)), 3),
        "med_cn": round(float(np.median(cn)), 3),
        "elapsed_s": round(time.time() - t0, 2),
    }


# ===========================================================================
# Generic 8x B200 Coherent Multi-Channel / Exact prod-sinc B=36..42 Breaker!
# ===========================================================================
def _pd1d_worker(args):
    (r, gpu_id, chan_tag, mult_w, p_coef, q_coef, idx_list, t_sub, wu_sub, wu0_sub, B_bits,
     bkz_sched, d_sieve, target_N, scale_shift, e1_tgt, e2_tgt, zero_sum, seed) = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    pool = L.harvest_partial_dual_pool(
        t_sub, mult_w, B_bits, bkz_sched=bkz_sched, d_sieve=d_sieve,
        target_N=target_N, n_passes=24, max_linf=10, seed=seed,
        scale_shift=scale_shift, zero_sum=zero_sum,
    )
    # Compute exact Neyman-Pearson prod-sinc weights AND phases INSIDE worker (0 GB c_vecs IPC!)
    w_ps = exact_1d_glv_prodsinc_weights(pool["c_vecs"], p_coef, q_coef, e1_tgt, e2_tgt)
    cv = pool["c_vecs"].astype(np.float64)
    ph = -(cv @ wu_sub)
    ph0 = -(cv @ wu0_sub)
    return {
        "r": r, "gpu": gpu_id, "chan": chan_tag, "idx": idx_list, "K": int(pool["K"]),
        "A_vals": pool["A_vals"], "ph": ph, "ph0": ph0, "cnorms": pool["cnorms"],
        "w_ps": w_ps, "b0_norm": float(pool["b0_norm"]),
        "elapsed_s": round(time.time() - t0, 2),
    }


def _gen_custom_glv_ecdsa(rng: random.Random, M: int, e1: float, e2: float, verify_every: int = 16):
    """Exact real verified ECDSA low-S generator supporting fractional e1, e2 (e.g. 2.8b+2.8b or 3b+3b)."""
    from . import curves as cv
    d_true = rng.randrange(1, N_SECP)
    Q = cv.ec_mul(d_true)
    b1 = max(1, int(round((1 << 127) / (2.0 ** float(e1)))))
    b2 = max(1, int(round((1 << 127) / (2.0 ** float(e2)))))
    u_all, t_all = [], []
    for idx in range(M):
        while True:
            k1 = rng.randrange(-b1, b1 + 1)
            k2 = rng.randrange(-b2, b2 + 1)
            k = (k1 + LAM_SECP * k2) % N_SECP
            if k == 0:
                continue
            R = cv.ec_mul(k)
            if R is None:
                continue
            r_val = R[0] % N_SECP
            if r_val == 0:
                continue
            z = rng.randrange(1, N_SECP)
            s = (pow(k, -1, N_SECP) * (z + r_val * d_true)) % N_SECP
            if s == 0:
                continue
            if s > HALF_N:
                s = N_SECP - s
            sinv = pow(s, -1, N_SECP)
            u = (z * sinv) % N_SECP
            t = (r_val * sinv) % N_SECP
            if verify_every and idx % verify_every == 0:
                Rv = cv.ec_add(cv.ec_mul(u), cv.ec_mul(t, Q))
                assert Rv is not None and (Rv[0] % N_SECP) == r_val
            u_all.append(u)
            t_all.append(t)
            break
    return d_true, u_all, t_all


def run_glv_1d_breaker(
    title: str,
    e1: float,
    e2: float,
    channels_spec: list[tuple[str, int, int, int]],  # (name, p, q, R_arms)
    M: int,
    m_sub: int,
    B_bits: int,
    B_fft: int,
    d_sieve: int,
    target_N: int,
    bkz_sched,
    e_gauss_grid: list[float],
    out_path: str,
    scale_shift: int = 6,
    zero_sum: bool = False,
    seed: int = 20261124,
) -> dict:
    """Attacks glv_(e1)+(e2) on 8x B200 with B=38/42 Coset-Sharded FFT + exact prod-sinc + Full-Rank Unconstrained Lattice!"""
    t0 = time.time()
    n_gpus = int(gb.device_info()["count"])
    print(f"\n=== [{title}] e=({e1}b,{e2}b) M={M} m={m_sub} B={B_bits} (2^{B_bits}={((1<<B_bits)/1e9):.1f}B bins) ds={d_sieve} N={target_N:,} zero_sum={zero_sum} ===", flush=True)

    d_true, u_all, t_all = _gen_custom_glv_ecdsa(random.Random(seed), M, e1, e2, verify_every=32)
    u_null, _, _ = nz.gen_hnp_pool(random.Random(seed + 77777), M, "clean")

    two_pi_n = (2.0 * math.pi) / float(N_SECP)
    wu_map = {}
    wu0_map = {}
    for cname, p, q, _ in channels_spec:
        mw = (p * W1_SECP + q * W2_SECP) % N_SECP
        wu_map[cname] = np.array([((mw * u) % N_SECP) * two_pi_n for u in u_all], dtype=np.float64)
        wu0_map[cname] = np.array([((mw * u) % N_SECP) * two_pi_n for u in u_null], dtype=np.float64)

    sub_rng = np.random.default_rng(seed)
    tasks = []
    task_id = 0
    for cname, p, q, R_c in channels_spec:
        mult_w = (p * W1_SECP + q * W2_SECP) % N_SECP
        for r in range(R_c):
            idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
            idx_a = np.array(idx, dtype=np.int64)
            t_sub = [t_all[i] for i in idx]
            tasks.append((
                task_id, task_id % n_gpus, cname, mult_w, p, q, idx, t_sub,
                wu_map[cname][idx_a], wu0_map[cname][idx_a], B_bits,
                bkz_sched, d_sieve, target_N, scale_shift, e1, e2, zero_sum, seed + 1009 * (task_id + 1),
            ))
            task_id += 1

    ctx = mp.get_context("spawn")
    per_gpu = 1 if target_N >= 1048576 else 2
    n_workers = min(len(tasks), n_gpus * per_gpu)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        wouts = list(ex.map(_pd1d_worker, tasks))

    bins_l, ph_l, ph0_l, cn_l, wps_l, arm_recs = [], [], [], [], [], []
    for wres in wouts:
        cn_name = wres["chan"]
        bins_l.append(wres["A_vals"])
        ph_l.append(wres["ph"])
        ph0_l.append(wres["ph0"])
        cn_l.append(wres["cnorms"])
        wps_l.append(wres["w_ps"])
        arm_recs.append({
            "r": wres["r"], "chan": cn_name, "gpu": wres["gpu"], "K": wres["K"],
            "b0_norm": round(wres["b0_norm"], 3),
            "min_cnorm": round(float(wres["cnorms"].min()), 3),
            "sum_wps2": round(float(np.sum(wres["w_ps"] ** 2)), 4),
            "elapsed_s": wres["elapsed_s"],
        })

    idx_cat = np.concatenate(bins_l).astype(np.int64)
    ph_cat = np.concatenate(ph_l).astype(np.float64)
    ph0_cat = np.concatenate(ph0_l).astype(np.float64)
    cn2 = np.concatenate(cn_l).astype(np.float64) ** 2
    wps_cat = np.concatenate(wps_l).astype(np.float64)
    total_K = int(len(idx_cat))
    min_cn = min(a["min_cnorm"] for a in arm_recs)
    W_bins = 1 << B_bits
    z_true = ((W_bins * d_true + (N_SECP >> 1)) // N_SECP) % W_bins

    # Evaluate exact prod-sinc + Gaussian grid on BOTH signal and matched null!
    t_crit = round(C.fft_1dof_tcrit(B_bits, 1e-3), 4)
    sweep = []

    weight_configs = [("exact_prodsinc", wps_cat)]
    for eg in e_gauss_grid:
        weight_configs.append((f"gauss_e{eg}", stable_gauss_weights(cn2, eg)))

    for wname, wv in weight_configs:
        # Check Z_at_d_true directly BEFORE running FFT (fast analytic sanity check!)
        ang_t = ph_cat - (2.0 * math.pi * ((idx_cat * z_true) % W_bins)) / float(W_bins)
        sum_w2 = float(np.sum(wv * wv))
        z_at_t = float(np.sum(wv * np.cos(ang_t)) / math.sqrt(0.5 * sum_w2 + 1e-30))
        # Normalize weights to max 1.0 for float32 FFT dynamic range
        mx = float(np.max(np.abs(wv)))
        wv_norm = np.ascontiguousarray(wv / mx if mx > 0 else wv, dtype=np.float64)

        sig_r = run_super_fft(B_bits, idx_cat, wv_norm, ph_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
        nul_r = run_super_fft(B_bits, idx_cat, wv_norm, ph0_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
        diff = int((int(sig_r["best_z_re"]) - z_true + (W_bins >> 1)) % W_bins - (W_bins >> 1))
        locked = bool(abs(diff) <= 2)
        rec = {
            "weight": wname,
            "sum_w2": round(sum_w2, 4),
            "Z_at_d_true": round(z_at_t, 4),
            "max_Z_re": round(sig_r["max_Z_re"], 4),
            "max_ray_snr": round(sig_r["max_ray_snr"], 4),
            "matched_null_Z_re": round(nul_r["max_Z_re"], 4),
            "z_true": z_true,
            "best_z_re": int(sig_r["best_z_re"]),
            "bin_err": diff,
            "key_locked": locked,
            "fft_s": sig_r["elapsed_s"],
        }
        sweep.append(rec)
        print(
            f"    [{wname:<16}] Z@d_true={rec['Z_at_d_true']:+7.3f}s | max_Z={rec['max_Z_re']:7.3f}s "
            f"(null={rec['matched_null_Z_re']:6.3f}s, ray={rec['max_ray_snr']:6.2f}) | "
            f"bin_err={diff} locked={locked} ({rec['fft_s']}s)",
            flush=True,
        )

    best = max(sweep, key=lambda r: r["max_Z_re"] - r["matched_null_Z_re"])
    excess = best["max_Z_re"] - best["matched_null_Z_re"]
    verdict = (
        f"BROKEN & KEY-LOCKED! (bin_err={best['bin_err']}/{W_bins:,}, +{excess:.2f}s over null)"
        if (best["max_Z_re"] >= t_crit and best["key_locked"])
        else f"SUB-THRESHOLD (max_Z={best['max_Z_re']:.2f}s, Z@d_true={best['Z_at_d_true']:.2f}s, t_crit={t_crit})"
    )
    dt = round(time.time() - t0, 2)
    print(f"  ==> [{title}] K={total_K:,} min_cn={min_cn:.3f} | {verdict} ({dt}s)", flush=True)

    out = {
        "title": title, "e1": e1, "e2": e2, "channels": channels_spec,
        "M": M, "m_sub": m_sub, "B_bits": B_bits, "B_fft": B_fft, "d_sieve": d_sieve,
        "target_N": target_N, "total_K": total_K, "min_cnorm": min_cn,
        "t_crit_999": t_crit, "best": best, "sweep": sweep, "arms": arm_recs,
        "verdict": verdict, "elapsed_s": dt,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    return out


# ===========================================================================
# BLS12-381 G2 4D-GLV B=38/40 Breaker (exact 4D prod-sinc + Coset-Sharded FFT!)
# ===========================================================================
def _bls4d_pd_worker(args):
    r, gpu_id, idx_list, t_sub, wu_sub_4, wu0_sub_4, B_bits, bkz_sched, d_sieve, target_N, scale_shift, e_limb, zero_sum, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    pool = w23.harvest_rank_r_partial_dual_gpu(
        t_sub, w23.BLS_W_VEC, w23.BLS_N, B_bits=B_bits, bkz_sched=bkz_sched,
        d_sieve=d_sieve, target_N=target_N, n_passes=24, max_linf=10,
        scale_shift=scale_shift, seed=seed, zero_sum=zero_sum,
    )
    m_sub = len(t_sub)
    w_ps = exact_4d_bls_prodsinc_weights(pool["c_vecs"], e_limb)
    cv = pool["c_vecs"].astype(np.float64)
    ph = np.zeros(pool["K"], dtype=np.float64)
    ph0 = np.zeros(pool["K"], dtype=np.float64)
    for a in range(4):
        seg = cv[:, a * m_sub:(a + 1) * m_sub]
        ph -= seg @ wu_sub_4[a]
        ph0 -= seg @ wu0_sub_4[a]
    return {
        "r": r, "gpu": gpu_id, "idx": idx_list, "K": int(pool["K"]),
        "A_vals": pool["A_vals"], "ph": ph, "ph0": ph0, "cnorms": pool["cnorms"],
        "w_ps": w_ps, "b0_norm": float(pool["b0_norm"]),
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_bls4d_breaker(
    mode: str, e_limb: float, M: int, m_sub: int, R_arms: int,
    B_bits: int, B_fft: int, d_sieve: int, target_N: int, bkz_sched,
    out_path: str, scale_shift: int = 6, zero_sum: bool = False, seed: int = 25202,
) -> dict:
    t0 = time.time()
    n_gpus = int(gb.device_info()["count"])
    title = f"BLS12-381_G2_4DGLV_{mode}_B{B_bits}_R{R_arms}_{'ZS' if zero_sum else 'FULLRANK'}"
    print(f"\n=== [{title}] M={M} m={m_sub} (4m={4*m_sub}) B={B_bits} ds={d_sieve} N={target_N:,} zero_sum={zero_sum} ===", flush=True)
    d_true, u_all, t_all = w23.gen_bls4d_sigs(mode, M=M, seed=seed)
    rng_null = random.Random(seed + 77777)
    u_null = [rng_null.randrange(1, w23.BLS_N - 1) for _ in range(M)]

    two_pi_n = (2.0 * math.pi) / float(w23.BLS_N)
    wu = [np.array([((w23.BLS_W_VEC[a] * u) % w23.BLS_N) * two_pi_n for u in u_all], dtype=np.float64) for a in range(4)]
    wu0 = [np.array([((w23.BLS_W_VEC[a] * u) % w23.BLS_N) * two_pi_n for u in u_null], dtype=np.float64) for a in range(4)]

    sub_rng = np.random.default_rng(seed)
    tasks = []
    for r in range(R_arms):
        idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
        idx_a = np.array(idx, dtype=np.int64)
        t_sub = [t_all[i] for i in idx]
        tasks.append((
            r, r % n_gpus, idx, t_sub,
            [wu[a][idx_a] for a in range(4)], [wu0[a][idx_a] for a in range(4)],
            B_bits, bkz_sched, d_sieve, target_N, scale_shift,
            e_limb, zero_sum, seed + 1009 * (r + 1),
        ))

    ctx = mp.get_context("spawn")
    per_gpu = 1 if target_N >= 1048576 else 2
    with ProcessPoolExecutor(max_workers=min(R_arms, n_gpus * per_gpu), mp_context=ctx) as ex:
        wouts = list(ex.map(_bls4d_pd_worker, tasks))

    bins_l, ph_l, ph0_l, cn_l, wps_l, arm_recs = [], [], [], [], [], []
    for wres in wouts:
        bins_l.append(wres["A_vals"])
        ph_l.append(wres["ph"])
        ph0_l.append(wres["ph0"])
        cn_l.append(wres["cnorms"])
        wps_l.append(wres["w_ps"])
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
    wps_cat = np.concatenate(wps_l).astype(np.float64)
    total_K = int(len(idx_cat))
    min_cn = min(a["min_cnorm"] for a in arm_recs)
    W_bins = 1 << B_bits
    z_true = ((W_bins * d_true + (w23.BLS_N >> 1)) // w23.BLS_N) % W_bins
    t_crit = round(C.fft_1dof_tcrit(B_bits, 1e-3), 4)

    sweep = []
    for wname, wv in [
        ("exact_4d_prodsinc", wps_cat),
        (f"gauss_e{e_limb}", stable_gauss_weights(cn2, e_limb)),
        (f"gauss_e{e_limb+0.25}", stable_gauss_weights(cn2, e_limb + 0.25)),
    ]:
        ang_t = ph_cat - (2.0 * math.pi * ((idx_cat * z_true) % W_bins)) / float(W_bins)
        sum_w2 = float(np.sum(wv * wv))
        z_at_t = float(np.sum(wv * np.cos(ang_t)) / math.sqrt(0.5 * sum_w2 + 1e-30))
        mx = float(np.max(np.abs(wv)))
        wv_norm = np.ascontiguousarray(wv / mx if mx > 0 else wv, dtype=np.float64)
        sig_r = run_super_fft(B_bits, idx_cat, wv_norm, ph_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
        nul_r = run_super_fft(B_bits, idx_cat, wv_norm, ph0_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
        diff = int((int(sig_r["best_z_re"]) - z_true + (W_bins >> 1)) % W_bins - (W_bins >> 1))
        locked = bool(abs(diff) <= 2)
        rec = {
            "weight": wname, "sum_w2": round(sum_w2, 4), "Z_at_d_true": round(z_at_t, 4),
            "max_Z_re": round(sig_r["max_Z_re"], 4), "max_ray_snr": round(sig_r["max_ray_snr"], 4),
            "matched_null_Z_re": round(nul_r["max_Z_re"], 4), "z_true": z_true,
            "best_z_re": int(sig_r["best_z_re"]), "bin_err": diff, "key_locked": locked,
            "fft_s": sig_r["elapsed_s"],
        }
        sweep.append(rec)
        print(
            f"    [{wname:<18}] Z@d_true={rec['Z_at_d_true']:+7.3f}s | max_Z={rec['max_Z_re']:7.3f}s "
            f"(null={rec['matched_null_Z_re']:6.3f}s) | bin_err={diff} locked={locked} ({rec['fft_s']}s)",
            flush=True,
        )

    best = max(sweep, key=lambda r: r["max_Z_re"] - r["matched_null_Z_re"])
    excess = best["max_Z_re"] - best["matched_null_Z_re"]
    verdict = (
        f"BROKEN & KEY-LOCKED! (bin_err={best['bin_err']}/{W_bins:,}, +{excess:.2f}s over null)"
        if (best["max_Z_re"] >= t_crit and best["key_locked"])
        else f"SUB-THRESHOLD (max_Z={best['max_Z_re']:.2f}s, Z@d_true={best['Z_at_d_true']:.2f}s, t_crit={t_crit})"
    )
    dt = round(time.time() - t0, 2)
    print(f"  ==> [{title}] K={total_K:,} min_cn={min_cn:.3f} | {verdict} ({dt}s)", flush=True)

    out = {
        "title": title, "mode": mode, "e_limb": e_limb, "M": M, "m_sub": m_sub, "dim": 4 * m_sub,
        "R_arms": R_arms, "B_bits": B_bits, "B_fft": B_fft, "d_sieve": d_sieve, "target_N": target_N,
        "total_K": total_K, "min_cnorm": min_cn, "t_crit_999": t_crit,
        "best": best, "sweep": sweep, "arms": arm_recs, "verdict": verdict, "elapsed_s": dt,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    return out


def _rank_r_pd_worker(args):
    r, gpu_id, idx_list, t_sub, w_vec, mod_N, wu_sub_r, wu0_sub_r, B_bits, bkz_sched, d_sieve, target_N, scale_shift, zero_sum, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    pool = w23.harvest_rank_r_partial_dual_gpu(
        t_sub, w_vec, mod_N, B_bits=B_bits, bkz_sched=bkz_sched,
        d_sieve=d_sieve, target_N=target_N, n_passes=24, max_linf=10,
        scale_shift=scale_shift, seed=seed, zero_sum=zero_sum,
    )
    m_sub = len(t_sub)
    cv = pool["c_vecs"].astype(np.float64)
    ph = np.zeros(pool["K"], dtype=np.float64)
    ph0 = np.zeros(pool["K"], dtype=np.float64)
    for a in range(len(w_vec)):
        seg = cv[:, a * m_sub:(a + 1) * m_sub]
        ph -= seg @ wu_sub_r[a]
        ph0 -= seg @ wu0_sub_r[a]
    return {
        "r": r, "gpu": gpu_id, "idx": idx_list, "K": int(pool["K"]),
        "A_vals": pool["A_vals"], "ph": ph, "ph0": ph0, "cnorms": pool["cnorms"],
        "b0_norm": float(pool["b0_norm"]), "elapsed_s": round(time.time() - t0, 2),
    }


def run_rank_r_b40_breaker(
    title: str, d_true: int, u_all: list[int], t_all: list[int], w_vec: list[int], mod_N: int,
    m_sub: int, R_arms: int, B_bits: int, B_fft: int, d_sieve: int, target_N: int, bkz_sched,
    e_grid: list[float], out_path: str, scale_shift: int = 6, zero_sum: bool = False, seed: int = 25420,
) -> dict:
    t0 = time.time()
    n_gpus = int(gb.device_info()["count"])
    M = len(u_all)
    print(f"\n=== [{title}] M={M} m={m_sub} ({len(w_vec)}m={len(w_vec)*m_sub}) B={B_bits} ds={d_sieve} N={target_N:,} zero_sum={zero_sum} ===", flush=True)
    rng_null = random.Random(seed + 77777)
    u_null = [rng_null.randrange(1, mod_N - 1) for _ in range(M)]
    two_pi_n = (2.0 * math.pi) / float(mod_N)
    wu = [np.array([((w_vec[a] * u) % mod_N) * two_pi_n for u in u_all], dtype=np.float64) for a in range(len(w_vec))]
    wu0 = [np.array([((w_vec[a] * u) % mod_N) * two_pi_n for u in u_null], dtype=np.float64) for a in range(len(w_vec))]
    sub_rng = np.random.default_rng(seed)
    tasks = []
    for r in range(R_arms):
        idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
        idx_a = np.array(idx, dtype=np.int64)
        tasks.append((
            r, r % n_gpus, idx, [t_all[i] for i in idx], w_vec, mod_N,
            [wu[a][idx_a] for a in range(len(w_vec))], [wu0[a][idx_a] for a in range(len(w_vec))],
            B_bits, bkz_sched, d_sieve, target_N, scale_shift, zero_sum, seed + 1009 * (r + 1),
        ))
    ctx = mp.get_context("spawn")
    per_gpu = 1 if target_N >= 1048576 else 2
    with ProcessPoolExecutor(max_workers=min(R_arms, n_gpus * per_gpu), mp_context=ctx) as ex:
        wouts = list(ex.map(_rank_r_pd_worker, tasks))
    idx_cat = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
    ph_cat = np.concatenate([w["ph"] for w in wouts]).astype(np.float64)
    ph0_cat = np.concatenate([w["ph0"] for w in wouts]).astype(np.float64)
    cn2 = np.concatenate([w["cnorms"] for w in wouts]).astype(np.float64) ** 2
    total_K = int(len(idx_cat))
    min_cn = min(float(w["cnorms"].min()) for w in wouts)
    W_bins = 1 << B_bits
    z_true = ((W_bins * d_true + (mod_N >> 1)) // mod_N) % W_bins
    t_crit = round(C.fft_1dof_tcrit(B_bits, 1e-3), 4)
    sweep = []
    for eg in e_grid:
        wv = stable_gauss_weights(cn2, eg)
        ang_t = ph_cat - (2.0 * math.pi * ((idx_cat * z_true) % W_bins)) / float(W_bins)
        sum_w2 = float(np.sum(wv * wv))
        z_at_t = float(np.sum(wv * np.cos(ang_t)) / math.sqrt(0.5 * sum_w2 + 1e-30))
        sig_r = run_super_fft(B_bits, idx_cat, wv, ph_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
        nul_r = run_super_fft(B_bits, idx_cat, wv, ph0_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
        diff = int((int(sig_r["best_z_re"]) - z_true + (W_bins >> 1)) % W_bins - (W_bins >> 1))
        locked = bool(abs(diff) <= 2)
        rec = {
            "weight": f"gauss_e{eg}", "Z_at_d_true": round(z_at_t, 4),
            "max_Z_re": round(sig_r["max_Z_re"], 4), "max_ray_snr": round(sig_r["max_ray_snr"], 4),
            "matched_null_Z_re": round(nul_r["max_Z_re"], 4), "z_true": z_true,
            "best_z_re": int(sig_r["best_z_re"]), "bin_err": diff, "key_locked": locked,
            "fft_s": sig_r["elapsed_s"],
        }
        sweep.append(rec)
        print(
            f"    [{rec['weight']:<16}] Z@d_true={rec['Z_at_d_true']:+7.3f}s | max_Z={rec['max_Z_re']:7.3f}s "
            f"(null={rec['matched_null_Z_re']:6.3f}s) | bin_err={diff} locked={locked} ({rec['fft_s']}s)",
            flush=True,
        )
    best = max(sweep, key=lambda r: r["max_Z_re"] - r["matched_null_Z_re"])
    excess = best["max_Z_re"] - best["matched_null_Z_re"]
    verdict = (
        f"BROKEN & KEY-LOCKED! (bin_err={best['bin_err']}/{W_bins:,}, +{excess:.2f}s over null)"
        if (best["max_Z_re"] >= t_crit and best["key_locked"])
        else f"SUB-THRESHOLD (max_Z={best['max_Z_re']:.2f}s, Z@d_true={best['Z_at_d_true']:.2f}s, t_crit={t_crit})"
    )
    dt = round(time.time() - t0, 2)
    print(f"  ==> [{title}] K={total_K:,} min_cn={min_cn:.3f} | {verdict} ({dt}s)", flush=True)
    out = {
        "title": title, "M": M, "m_sub": m_sub, "rank": len(w_vec), "R_arms": R_arms,
        "B_bits": B_bits, "B_fft": B_fft, "d_sieve": d_sieve, "target_N": target_N,
        "total_K": total_K, "min_cnorm": round(min_cn, 3), "t_crit_999": t_crit,
        "best": best, "sweep": sweep, "verdict": verdict, "elapsed_s": dt,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    return out


def _fuzz_worker(args):
    gpu_id, name, kind, t_sub, B_b, ds, tN, sched, ss, zs, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    if kind == "secp1d":
        pool = L.harvest_partial_dual_pool(
            t_sub, W1_SECP, B_b, bkz_sched=sched, d_sieve=ds, target_N=tN,
            n_passes=24, max_linf=10, seed=seed, scale_shift=ss, zero_sum=zs,
        )
    else:
        pool = w23.harvest_rank_r_partial_dual_gpu(
            t_sub, w23.BLS_W_VEC, w23.BLS_N, B_bits=B_b, bkz_sched=sched, d_sieve=ds,
            target_N=tN, n_passes=24, max_linf=10, scale_shift=ss, seed=seed, zero_sum=zs,
        )
    cn = pool["cnorms"]
    return {
        "name": name, "gpu": gpu_id, "B": B_b, "ss": ss, "zs": zs, "ds": ds,
        "K": int(pool["K"]), "b0": round(float(pool["b0_norm"]), 3),
        "min_cn": round(float(cn.min()), 3), "p01": round(float(np.percentile(cn, 1)), 3),
        "med": round(float(np.median(cn)), 3), "dt": round(time.time() - t0, 2),
    }


def step_fuzz_unconstrained():
    print("\n=== ZERO-DAY FUZZ: Unconstrained Full-Rank Centered-GLV Theorem (8x B200 parallel) ===", flush=True)
    _, _, t_secp, _, _ = nz.gen_real_ecdsa_low_s(random.Random(25991), 160, "clean", verify_every=32)
    _, _, t_bls = w23.gen_bls4d_sigs("all4_3b", M=48, seed=25992)
    bkz76 = ((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 2), (76, 1))
    bkz80 = ((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 2), (80, 1))
    specs = [
        (0, "SECP_B40_ss6_m120_ZS",       "secp1d", t_secp[:120], 40, 88, 524288, bkz76, 6, True),
        (1, "SECP_B40_ss6_m120_FULLRANK", "secp1d", t_secp[:120], 40, 88, 524288, bkz76, 6, False),
        (2, "SECP_B42_ss6_m120_FULLRANK", "secp1d", t_secp[:120], 42, 88, 524288, bkz76, 6, False),
        (3, "SECP_B42_ss6_m128_ds96_FR",  "secp1d", t_secp[:128], 42, 96, 524288, bkz80, 6, False),
        (4, "BLS4_B40_ss6_m35_ZS",        "bls4d",  t_bls[:35],   40, 88, 524288, bkz76, 6, True),
        (5, "BLS4_B40_ss6_m30_FULLRANK",  "bls4d",  t_bls[:30],   40, 88, 524288, bkz76, 6, False),
        (6, "BLS4_B42_ss6_m30_FULLRANK",  "bls4d",  t_bls[:30],   42, 88, 524288, bkz76, 6, False),
        (7, "BLS4_B42_ss6_m32_ds96_FR",   "bls4d",  t_bls[:32],   42, 96, 524288, bkz80, 6, False),
    ]
    tasks = [(g, nm, kd, ts, B_b, ds, tN, sc, ss, zs, 26000 + g) for (g, nm, kd, ts, B_b, ds, tN, sc, ss, zs) in specs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
        outs = list(ex.map(_fuzz_worker, tasks))
    for o in outs:
        print(f"  [{o['name']:<28}] K={o['K']:,} | b0={o['b0']:.3f} min={o['min_cn']:.3f} p01={o['p01']:.3f} med={o['med']:.3f} ({o['dt']}s)", flush=True)
    Path("/results/bls381_g2_hyper_.json").write_text(json.dumps(outs, indent=2))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=[
        "cert", "fuzz_unconstrained", "w25a_glv33", "w25b_bls3b", "w25c_sub3b", "w25c_glv28", "w25c_k1_5b", "w25d_hybrid3b",
    ])
    ap.add_argument("--B", type=int, default=40)
    ap.add_argument("--B-fft", type=int, default=33)
    ap.add_argument("--R", type=int, default=32)
    ap.add_argument("--M", type=int, default=512)
    ap.add_argument("--m-sub", type=int, default=120)
    ap.add_argument("--d-sieve", type=int, default=88)
    ap.add_argument("--target-N", type=int, default=524288)
    ap.add_argument("--scale-shift", type=int, default=6)
    ap.add_argument("--w2-frac", type=float, default=0.0)
    ap.add_argument("--e1", type=float, default=2.8)
    ap.add_argument("--e2", type=float, default=2.8)
    ap.add_argument("--bls-mode", type=str, default="all4_3b")
    ap.add_argument("--bls-e", type=float, default=3.0)
    ap.add_argument("--bls-M", type=int, default=48)
    ap.add_argument("--bls-m", type=int, default=30)
    ap.add_argument("--zero-sum", action="store_true")
    args = ap.parse_args()

    bkz76 = ((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 2), (76, 1))
    bkz80 = ((20, 3), (32, 2), (44, 2), (56, 2), (64, 2), (72, 2), (80, 1))
    sched_use = bkz80 if args.d_sieve >= 92 else bkz76

    if args.step == "cert":
        step_cert()
    elif args.step == "fuzz_unconstrained":
        step_fuzz_unconstrained()
    elif args.step == "w25a_glv33":
        r_w2 = int(round(args.R * args.w2_frac))
        r_w1 = args.R - r_w2
        chans = [("OLD_glv_w1", 1, 0, r_w1)] + ([("OLD_glv_w2", 0, 1, r_w2)] if r_w2 > 0 else [])
        run_glv_1d_breaker(
            title=f"Exp+3b_B{args.B}_ss{args.scale_shift}_R{args.R}_ds{args.d_sieve}",
            e1=3.0, e2=3.0, channels_spec=chans,
            M=args.M, m_sub=args.m_sub, B_bits=args.B, B_fft=args.B_fft,
            d_sieve=args.d_sieve, target_N=args.target_N, bkz_sched=sched_use,
            e_gauss_grid=[3.0, 3.134, 3.3],
            out_path=f"/results/bls381_g2_hyper_{args.B}_R{args.R}_latest.json",
            scale_shift=args.scale_shift, zero_sum=args.zero_sum,
        )
    elif args.step == "w25b_bls3b":
        run_bls4d_breaker(
            mode=args.bls_mode, e_limb=args.bls_e, M=args.bls_M, m_sub=args.bls_m, R_arms=args.R,
            B_bits=args.B, B_fft=args.B_fft, d_sieve=args.d_sieve,
            target_N=args.target_N, bkz_sched=sched_use,
            out_path=f"/results/bls381_g2_hyper_{args.bls_mode}_B{args.B}_R{args.R}_latest.json",
            scale_shift=args.scale_shift, zero_sum=args.zero_sum,
        )
    elif args.step == "w25c_glv28":
        run_glv_1d_breaker(
            title=f"Exp{args.e1}b+{args.e2}b_B{args.B}_ss{args.scale_shift}_R{args.R}_ds{args.d_sieve}",
            e1=args.e1, e2=args.e2, channels_spec=[("OLD_glv_w1", 1, 0, args.R)],
            M=args.M, m_sub=args.m_sub, B_bits=args.B, B_fft=args.B_fft,
            d_sieve=args.d_sieve, target_N=args.target_N, bkz_sched=sched_use,
            e_gauss_grid=[args.e1, round(args.e1 + 0.134, 3), round(args.e1 + 0.3, 3)],
            out_path=f"/results/bls381_g2_hyper_{args.e1}b_B{args.B}_R{args.R}_latest.json",
            scale_shift=args.scale_shift, zero_sum=args.zero_sum,
        )
    elif args.step == "w25c_k1_5b":
        run_glv_1d_breaker(
            title=f"Exp{args.B}_ss{args.scale_shift}_R{args.R}_ds{args.d_sieve}",
            e1=5.0, e2=0.0, channels_spec=[("CF_k1_(-6,+1)", -6, 1, args.R)],
            M=args.M, m_sub=args.m_sub, B_bits=args.B, B_fft=args.B_fft,
            d_sieve=args.d_sieve, target_N=args.target_N, bkz_sched=sched_use,
            e_gauss_grid=[2.35, 2.458, 2.65],
            out_path=f"/results/bls381_g2_hyper_{args.B}_R{args.R}_latest.json",
            scale_shift=args.scale_shift, zero_sum=args.zero_sum,
        )
    elif args.step == "w25c_sub3b":
        run_glv_1d_breaker(
            title=f"Exp+2.8b_B{args.B}_ss{args.scale_shift}_R{args.R}_ds{args.d_sieve}",
            e1=2.8, e2=2.8, channels_spec=[("OLD_glv_w1", 1, 0, args.R)],
            M=args.M, m_sub=args.m_sub, B_bits=args.B, B_fft=args.B_fft,
            d_sieve=args.d_sieve, target_N=args.target_N, bkz_sched=sched_use,
            e_gauss_grid=[2.8, 2.934, 3.1],
            out_path=f"/results/bls381_g2_hyper_{args.B}_R{args.R}_latest.json",
            scale_shift=args.scale_shift, zero_sum=args.zero_sum,
        )
        run_glv_1d_breaker(
            title=f"Exp{args.B}_ss{args.scale_shift}_R{args.R}_ds{args.d_sieve}",
            e1=5.0, e2=0.0, channels_spec=[("CF_k1_(-6,+1)", -6, 1, args.R)],
            M=args.M, m_sub=args.m_sub, B_bits=args.B, B_fft=args.B_fft,
            d_sieve=args.d_sieve, target_N=args.target_N, bkz_sched=sched_use,
            e_gauss_grid=[2.35, 2.458, 2.65],
            out_path=f"/results/bls381_g2_hyper_{args.B}_R{args.R}_latest.json",
            scale_shift=args.scale_shift, zero_sum=args.zero_sum,
        )
    elif args.step == "w25d_hybrid3b":
        # secp256k1 3D S-Arithmetic hybrid_3bMSB_8bLSB at B=40 (1.10T bins!) from ONLY M=56 sigs!
        w_triple = w23.build_secp_3d_sarithmetic_w()
        d_h3, u_h3, t_h3 = w23.gen_secp_3d_hybrid_sigs("hybrid_3bMSB_8bLSB", M=56, seed=25410)
        run_rank_r_b40_breaker(
            f"Exp{args.B}_R{args.R}",
            d_h3, u_h3, t_h3, w_triple, N_SECP,
            m_sub=42, R_arms=args.R, B_bits=args.B, B_fft=args.B_fft,
            d_sieve=args.d_sieve, target_N=args.target_N, bkz_sched=sched_use,
            e_grid=[3.0, 3.4, 3.8],
            out_path=f"/results/bls381_g2_hyper_{args.B}_R{args.R}_latest.json",
            scale_shift=args.scale_shift, zero_sum=args.zero_sum, seed=25420,
        )


if __name__ == "__main__":
    main()
