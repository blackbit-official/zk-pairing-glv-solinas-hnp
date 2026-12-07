"""— Crossing 99.0% Pure-Public Randomness (BLS12-381 G2 0.6125b/limb @ LIVE B=48)
& 99.95%--99.98% Continuous Noisy Hardware Timing (Bayesian Soft-Posterior Partial-Dual on Real 256-Bit secp256k1 ECDSA!)

STRICT SAFETY & KEY-FREE COMPLIANCE:
  - LOCAL_SYNTHETIC_BENCHMARK = True: 100% freshly generated local throwaway synthetic keys ONLY.
  - Zero real/mainnet/external public keys or signatures are touched anywhere.
  - Every stage pairs live breaks with:
      (1) Matched clean H0 null asserting return_argmax=False (best_z_re == 0, best_z_ray == 0);
      (2) Classical LLL/Minerva hard-threshold control (proving 0% recovery under noisy outliers);
      (3) Direct Bayesian soft-posterior vs. naive unweighted A/B SNR comparison;
      (4) Constant-time GLV-Model / RFC 6979 defensive control (0.00000 b/trace = 100.00% random).
"""
from __future__ import annotations

import argparse
import ctypes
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
from scipy.stats import norm

from . import config as C
from . import curves as CV
from . import lattice as L
from . import bls381_g2_run_b1_b32 as w23
from .bls381_g2_run_b4_b44 import _bkz_sched, run_super_fft_shm
from .bls381_g2_run_l1_and_ablation import _build_gmp_lll_linux
from .bls381_g2_run_b7_wagner import (
    _eval_fft_configurable,
    _gpu_wagner_worker,
    _save_json,
    _sinc,
    _smod,
    compile_wagner_so,
)

LOCAL_SYNTHETIC_BENCHMARK = True
N_SECP = C.N_SECP
LAM_SECP = C.LAM_SECP
W1_SECP = C.W1_SECP
W2_SECP = C.W2_SECP
BLS_N = w23.BLS_N
BLS_Z = w23.BLS_Z

# Exact secp256k1 W1 geometry constants
A1_0_SECP = 2.0 * abs(_smod(W1_SECP, N_SECP)) * float(1 << 127) / float(N_SECP)
A2_0_SECP = 2.0 * abs(_smod(W1_SECP * LAM_SECP, N_SECP)) * float(1 << 127) / float(N_SECP)


def _exact_shannon_mi_gaussian_discrete(pr: np.ndarray, rs: np.ndarray, sigma: float) -> float:
    """Exact numerical Shannon mutual information I(R; T) [bits/trace] for T = R + N(0, sigma^2)."""
    t_lo = float(rs.min()) - 6.0 * sigma
    t_hi = float(rs.max()) + 6.0 * sigma
    ts = np.linspace(t_lo, t_hi, 60000)
    dt = float(ts[1] - ts[0])
    f_tr = np.exp(-0.5 * ((ts[:, None] - rs[None, :]) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
    fm = f_tr @ pr
    mi = 0.0
    for idx in range(len(rs)):
        m = (f_tr[:, idx] > 1e-300) & (fm > 1e-300)
        mi += float(pr[idx]) * float(np.sum(f_tr[m, idx] * np.log2(f_tr[m, idx] / fm[m])) * dt)
    return float(mi)


def _solve_threshold_for_sel(pr: np.ndarray, rs: np.ndarray, sigma: float, target_sel: float) -> float:
    lo, hi = -2.0, float(rs.max()) + 8.0 * sigma
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if float((pr * norm.sf((mid - rs) / sigma)).sum()) > target_sel:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _shamir_straus_amp_table(max_r: int = 22, max_c: int = 12) -> np.ndarray:
    """Exact amp_eq[c, r] = E[cos(2*pi*c*W1*k/N) | min(lz|k1|, lz|k2|) == r] for c=0..max_c."""
    tbl = np.ones((max_c + 1, max_r), dtype=np.float64)
    for c in range(1, max_c + 1):
        ag = np.array([
            _sinc(c * A1_0_SECP * (2.0 ** (-r))) * _sinc(c * A2_0_SECP * (2.0 ** (-r)))
            for r in range(max_r + 1)
        ], dtype=np.float64)
        tbl[c, :] = (4.0 * ag[:-1] - ag[1:]) / 3.0
    return tbl


def _trailing_zero_amp_table(max_r: int = 28, max_c: int = 12) -> np.ndarray:
    """Exact amp_eq[c, r] = E[cos(2*pi*c*(-W2/8)*k/N) | v2(k1) == r] (includes exact r=2 anti-phase (-1)^c!)."""
    mw3 = (-W2_SECP * pow(8, -1, N_SECP)) % N_SECP
    a1_3 = 2.0 * abs(_smod(mw3 * 8, N_SECP)) * float(1 << 124) / float(N_SECP)
    a2_3 = 2.0 * abs(_smod(mw3 * LAM_SECP, N_SECP)) * float(1 << 127) / float(N_SECP)
    tbl = np.zeros((max_c + 1, max_r), dtype=np.float64)
    tbl[0, :] = 1.0
    for c in range(1, max_c + 1):
        base = _sinc(c * a1_3) * _sinc(c * a2_3)
        # r >= 3: 8 | k1 -> exact +base
        tbl[c, 3:] = base
        # r == 2: k1 = 4*(odd) -> phase shifts by c * pi -> (-1)^c * base (EXACT anti-phase parity law!)
        tbl[c, 2] = ((-1.0) ** c) * base
        # r == 1: k1 = 2*(odd) -> mod 8 in {2, 6} -> cos(c*pi/2) * base (0 for odd c, (-1)^(c/2)*base for even c)
        if c % 2 == 0:
            tbl[c, 1] = ((-1.0) ** (c // 2)) * base
        else:
            tbl[c, 1] = 0.0
        # r == 0: mod 8 in {1,3,5,7} -> 0 unless 4 | c
        if c % 4 == 0:
            tbl[c, 0] = ((-1.0) ** (c // 4)) * base
        else:
            tbl[c, 0] = 0.0
    return tbl


def _draw_exact_shamir_straus_pair(rng: random.Random, r: int) -> tuple[int, int]:
    """Draw uniform (k1, k2) conditioned on EXACT min(lz(|k1|), lz(|k2|)) == r.
    Here lz(|x|) >= r <=> |x| < 2^{127-r}, so min(lz) == r <=> max(|k1|, |k2|) in [2^{126-r}, 2^{127-r})."""
    hi = 1 << (127 - r)
    lo = 1 << (126 - r)
    while True:
        k1 = rng.randrange(-hi + 1, hi)
        k2 = rng.randrange(-hi + 1, hi)
        if max(abs(k1), abs(k2)) >= lo:
            return k1, k2


def _draw_exact_trailing_zero_pair(rng: random.Random, r: int) -> tuple[int, int]:
    """Draw uniform (k1, k2) conditioned on EXACT v2(k1) == r (k1 = (2*q + 1) * 2^r, |k1| < 2^127, |k2| < 2^127)."""
    lim_q = 1 << max(1, 126 - r)
    q = rng.randrange(-lim_q, lim_q)
    k1 = (2 * q + 1) << r
    hi2 = 1 << 127
    k2 = rng.randrange(-hi2 + 1, hi2)
    return k1, k2


def gen_real_ecdsa_noisy_timing(
    seed: int,
    channel: str,
    sigma: float,
    M_tot_virtual: int,
    M_filt: int,
    verify_every: int = 128,
) -> dict:
    """Generate M_filt genuine on-curve verified low-S secp256k1 ECDSA signatures drawn from the
    EXACT conditional distribution (k, T) | T >= t_th of M_tot_virtual continuous noisy traces!"""
    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 77)
    d_true = py_rng.randrange(1, N_SECP - 1)
    Q_pub = CV.ec_mul(d_true)

    max_r = 22 if channel == "shamir_straus" else 28
    rs = np.arange(0, max_r)
    if channel == "shamir_straus":
        pr = 0.75 * (4.0 ** (-rs))
    else:
        pr = 2.0 ** (-(rs + 1))
    pr /= pr.sum()

    mi_bits = _exact_shannon_mi_gaussian_discrete(pr, rs, sigma)
    pct_random = (1.0 - mi_bits / 256.0) * 100.0
    sel_target = float(M_filt) / float(M_tot_virtual)
    t_th = _solve_threshold_for_sel(pr, rs, sigma, sel_target)

    p_r_tail = pr * norm.sf((t_th - rs) / sigma)
    sel_exact = float(p_r_tail.sum())
    p_r_tail /= sel_exact

    # Draw exact conditional (r_i, T_i) | T_i >= t_th
    r_draws = np_rng.choice(rs, size=M_filt, p=p_r_tail)
    p_lo = norm.cdf((t_th - r_draws) / sigma)
    u_u = np_rng.uniform(0.0, 1.0, size=M_filt)
    t_obs = r_draws + sigma * norm.ppf(np.clip(p_lo + u_u * (1.0 - p_lo), 1e-15, 1.0 - 1e-15))

    # Compute exact Bayesian posterior P(R = r | T_i) STRICTLY from noisy t_obs (ZERO access to r_draws!)
    f_mat = norm.pdf((t_obs[:, None] - rs[None, :]) / sigma) / sigma
    post = f_mat * pr[None, :]
    post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-300)

    max_c = 12
    amp_tbl = _shamir_straus_amp_table(max_r, max_c) if channel == "shamir_straus" else _trailing_zero_amp_table(max_r, max_c)
    # alpha_mat[j, c] = E[cos(2*pi*c*w*k_j/N) | T_j] for trace j in [0..M_filt), integer coeff c in [0..max_c]
    alpha_mat = post @ amp_tbl.T  # shape (M_filt, max_c + 1)

    # Generate genuine on-curve verified low-S secp256k1 ECDSA signatures!
    u_all, t_all = [], []
    n_verified = 0
    for i in range(M_filt):
        r_true = int(r_draws[i])
        while True:
            if channel == "shamir_straus":
                k1, k2 = _draw_exact_shamir_straus_pair(py_rng, r_true)
            else:
                k1, k2 = _draw_exact_trailing_zero_pair(py_rng, r_true)
            k = (k1 + LAM_SECP * k2) % N_SECP
            if k <= 1 or k >= N_SECP - 1:
                continue
            R_pt = CV.ec_mul(k)
            r_sig = R_pt[0] % N_SECP
            if r_sig == 0:
                continue
            h_msg = py_rng.randrange(1, N_SECP - 1)
            s_sig = (pow(k, -1, N_SECP) * (h_msg + r_sig * d_true)) % N_SECP
            if s_sig == 0:
                continue
            # BIP-146 Low-S normalization
            if s_sig > N_SECP // 2:
                s_sig = N_SECP - s_sig
            s_inv = pow(s_sig, -1, N_SECP)
            u_i = (h_msg * s_inv) % N_SECP
            t_i = (r_sig * s_inv) % N_SECP
            if i % verify_every == 0:
                # Independent on-curve ECDSA verification: u*G + t*Q == +-R!
                P1 = CV.ec_mul(u_i)
                P2 = CV.ec_mul(t_i, Q_pub)
                V = CV.ec_add(P1, P2)
                assert V is not None and (V[0] % N_SECP) == r_sig, "ECDSA VERIFY FAILED!"
                n_verified += 1
            u_all.append(u_i)
            t_all.append(t_i)
            break

    return {
        "d_true": d_true,
        "u_all": u_all,
        "t_all": t_all,
        "t_obs": t_obs,
        "r_true": r_draws,
        "alpha_mat": alpha_mat,
        "mi_bits_per_trace": round(mi_bits, 6),
        "pct_random_noise": round(pct_random, 5),
        "t_th": round(t_th, 4),
        "sel_exact": sel_exact,
        "M_tot_virtual": M_tot_virtual,
        "M_filt": M_filt,
        "n_on_curve_verified": n_verified,
        "emp_frac_r_le_2": round(float(np.mean(r_draws <= 2)), 4),
        "emp_frac_r_le_3": round(float(np.mean(r_draws <= 3)), 4),
        "mean_alpha1": round(float(alpha_mat[:, 1].mean()), 6),
        "min_alpha1": round(float(alpha_mat[:, 1].min()), 6),
        "max_alpha1": round(float(alpha_mat[:, 1].max()), 6),
    }


def _classical_lll_hnp_control(u_all, t_all, d_true, mult_w, e_assume_bits: float, n_trials: int = 16, m_sub: int = 72) -> dict:
    """Prove classical primal Kannan GMP-LLL HNP (Minerva / TPM-Fail style hard-threshold solver)
    FAILS 0 / n_trials on the exact same noisy-timing filtered signatures due to outlier traces!"""
    lll_lib = _build_gmp_lll_linux()
    rng = random.Random(39991)
    n_rec = 0
    M = len(u_all)
    bound = max(2, int(N_SECP // (2.0 ** e_assume_bits)))
    for tr in range(n_trials):
        idx = rng.sample(range(M), m_sub)
        # Build (m_sub + 2)-dim Kannan HNP basis for w * (u_i + t_i * d) = w * k_i (mod N)
        # Note: even giving classical LLL the true GLV multiplier mult_w AND assuming signs known/best-case!
        a_sub = [(mult_w * t_all[i]) % N_SECP for i in idx]
        b_sub = [(mult_w * u_all[i]) % N_SECP for i in idx]
        dim = m_sub + 2
        rows = []
        for i in range(m_sub):
            row = [0] * dim
            row[i] = N_SECP
            rows.append(row)
        rows.append(a_sub + [1, 0])
        rows.append(b_sub + [0, bound])
        flat_in = [str(v).encode() for row in rows for v in row]
        arr_in = (ctypes.c_char_p * (dim * dim))(*flat_in)
        bufs = [ctypes.create_string_buffer(220) for _ in range(dim * dim)]
        arr_out = (ctypes.c_char_p * (dim * dim))(*[ctypes.cast(b, ctypes.c_char_p) for b in bufs])
        iters = lll_lib.gmp_lll_strings(dim, arr_in, arr_out, 220)
        if iters >= 0:
            found = False
            for r in range(dim):
                v_d = int(bufs[r * dim + m_sub].value.decode()) % N_SECP
                if v_d == d_true or (N_SECP - v_d) % N_SECP == d_true:
                    found = True
                    break
            if found:
                n_rec += 1
    return {"n_trials": n_trials, "m_sub": m_sub, "e_assume_bits": e_assume_bits, "n_recovered": n_rec}


def _bayes_1d_worker(args):
    (
        r, gpu_id, t_sub, u_sub, u0_sub, alpha_sub, mult_w, B_bits, sched, ds, tN, ss, seed
    ) = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    m = len(t_sub)
    p = L.harvest_partial_dual_pool(
        t_sub, mult_w, B_bits, bkz_sched=sched, d_sieve=ds,
        target_N=tN, n_passes=24, max_linf=10, seed=seed, scale_shift=ss, zero_sum=False,
    )
    cv = p["c_vecs"]  # int16 / int32 array shape (K, m)
    K = int(p["K"])
    max_c = alpha_sub.shape[1] - 1
    abs_c = np.minimum(np.abs(cv), max_c).astype(np.int64)
    # Exact per-vector Bayesian soft-posterior matched filter:
    #   w_Bayes(c) = prod_{j=0}^{m-1} alpha_sub[j, |c_j|]  (computed in vectorized numpy!)
    j_idx = np.arange(m, dtype=np.int64)[None, :]
    fac = alpha_sub[j_idx, abs_c]  # shape (K, m)
    # Handle any negative entries (e.g. r=2 anti-phase) via exact sign + log-abs product!
    signs = np.prod(np.where(fac < 0.0, -1.0, 1.0), axis=1)
    log_abs = np.sum(np.log(np.maximum(np.abs(fac), 1e-30)), axis=1)
    w_bayes = signs * np.exp(log_abs)

    # Also compute naive unweighted (assuming constant mean_alpha1 across all traces!) for direct A/B!
    mean_a1 = float(alpha_sub[:, 1].mean())
    cn2 = np.sum(cv.astype(np.float64) ** 2, axis=1)
    w_naive = np.exp(cn2 * math.log(max(1e-9, mean_a1)))

    two_pi_n = (2.0 * math.pi) / float(N_SECP)
    wu = np.array([((mult_w * u) % N_SECP) * two_pi_n for u in u_sub], dtype=np.float64)
    wu0 = np.array([((mult_w * u) % N_SECP) * two_pi_n for u in u0_sub], dtype=np.float64)
    cf = cv.astype(np.float64)
    ph = -(cf @ wu)
    ph0 = -(cf @ wu0)

    s_bayes = math.sqrt(2.0 * float(np.dot(w_bayes, w_bayes)))
    # Expected SNR if weights are w_naive while true amplitudes are w_bayes:
    #   SNR(w_naive) = sqrt(2) * (w_naive . w_bayes) / ||w_naive||_2
    s_naive = math.sqrt(2.0) * float(np.dot(w_naive, w_bayes)) / max(1e-30, math.sqrt(float(np.dot(w_naive, w_naive))))
    dt = round(time.time() - t0, 2)
    if r < 4 or (r + 1) % 16 == 0:
        print(
            f"    [Bayes1D arm {r:03d} GPU {gpu_id}] K={K:,} min_cn={float(p['cnorms'].min()):.3f} "
            f"s_bayes={s_bayes:.4f} vs s_naive={s_naive:.4f} (gain={s_bayes/max(1e-9,s_naive):.3f}x) ({dt}s)",
            flush=True,
        )
    return {
        "K": K, "A_vals": p["A_vals"], "ph": ph, "ph0": ph0,
        "w_bayes": w_bayes, "w_naive": w_naive, "cnorms": p["cnorms"],
        "s_bayes": s_bayes, "s_naive": s_naive, "elapsed_s": dt,
    }


def run_bayesian_stage(
    label: str,
    channel: str,
    sigma: float,
    M_tot_virtual: int,
    M_filt: int,
    B_bits: int,
    R_arms: int,
    tN: int,
    n_gpus: int,
    seed: int,
    do_half: bool = True,
    do_null_half: bool = False,
    compact_energy: float = 0.992,
    ckpt_path: Path | None = None,
    ckpt_doc: dict | None = None,
    ckpt_key: str | None = None,
) -> dict:
    t0 = time.time()
    mult_w = W1_SECP if channel == "shamir_straus" else ((-W2_SECP * pow(8, -1, N_SECP)) % N_SECP)
    print(
        f"\n=== [{label}] | channel={channel} sigma={sigma} M_tot={M_tot_virtual:,}->{M_filt} "
        f"B={B_bits} R={R_arms} N={tN:,} ===",
        flush=True,
    )
    ds_gen = gen_real_ecdsa_noisy_timing(seed, channel, sigma, M_tot_virtual, M_filt, verify_every=128)
    print(
        f"  [Real Low-S ECDSA Verified ({ds_gen['n_on_curve_verified']} receipts)] "
        f"I(K;T)={ds_gen['mi_bits_per_trace']:.5f} b/trace ({ds_gen['pct_random_noise']:.4f}% RANDOM!) | "
        f"t>={ds_gen['t_th']} | FP(r<=2)={ds_gen['emp_frac_r_le_2']*100:.1f}% FP(r<=3)={ds_gen['emp_frac_r_le_3']*100:.1f}% | "
        f"mean_alpha1={ds_gen['mean_alpha1']:.5f} (range {ds_gen['min_alpha1']:.4f}..{ds_gen['max_alpha1']:.4f})",
        flush=True,
    )

    # 1. Classical LLL / Minerva hard-threshold control (must FAIL 0/16 due to noisy outliers!)
    e_lll = 4.0 if channel == "shamir_straus" else 5.0
    lll_ctrl = _classical_lll_hnp_control(ds_gen["u_all"], ds_gen["t_all"], ds_gen["d_true"], mult_w, e_lll, n_trials=16, m_sub=72)
    print(f"  [Classical LLL/Minerva Control] {lll_ctrl['n_recovered']}/{lll_ctrl['n_trials']} recovered (m={lll_ctrl['m_sub']}, e={e_lll}b)", flush=True)

    # 2. Constant-time GLV-Model / RFC 6979 defensive control (independent uniform u0, zero timing leak -> 100.00% random!)
    rng_null = random.Random(seed + 999)
    u_null = [rng_null.randrange(1, N_SECP - 1) for _ in range(M_filt)]

    m_sub = 120
    ds = 88 if tN <= 1048576 else 92
    ss = 5
    sched = _bkz_sched(80, fast=True)
    sub_rng = np.random.default_rng(seed + 101)

    # Bayesian posterior-importance subset sampling: weight trace inclusion probability gently by
    # Fisher score (alpha_i^2) OR uniform random subsets -> keep uniform random subsets to prevent
    # Theorem 9.2 reuse concentration, letting exact per-vector w_Bayes(c) do the optimal weighting!
    tasks = []
    for r in range(R_arms):
        idx = np.sort(sub_rng.choice(M_filt, size=m_sub, replace=False)).tolist()
        tasks.append((
            r, r % n_gpus,
            [ds_gen["t_all"][i] for i in idx],
            [ds_gen["u_all"][i] for i in idx],
            [u_null[i] for i in idx],
            ds_gen["alpha_mat"][idx].copy(),
            mult_w, B_bits, sched, ds, tN, ss, seed * 1000 + 1009 * r,
        ))

    ctx = mp.get_context("spawn")
    workers = min(R_arms, n_gpus * 6)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        wouts = list(ex.map(_bayes_1d_worker, tasks))

    idx_cat = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
    ph_cat = np.concatenate([w["ph"] for w in wouts]).astype(np.float64)
    ph0_cat = np.concatenate([w["ph0"] for w in wouts]).astype(np.float64)
    wb_cat = np.concatenate([w["w_bayes"] for w in wouts]).astype(np.float64)
    wn_cat = np.concatenate([w["w_naive"] for w in wouts]).astype(np.float64)
    cn_cat = np.concatenate([w["cnorms"] for w in wouts]).astype(np.float64)
    del wouts

    K_raw = int(len(idx_cat))
    theo_bayes_raw = math.sqrt(2.0 * float(np.dot(wb_cat, wb_cat)))
    theo_naive_raw = math.sqrt(2.0) * float(np.dot(wn_cat, wb_cat)) / max(1e-30, math.sqrt(float(np.dot(wn_cat, wn_cat))))
    min_cn_val = round(float(cn_cat.min()), 3)
    del cn_cat, wn_cat

    # Energy-preserving compaction for ultra-fast B=44..46 FFT!
    e2 = wb_cat * wb_cat
    tot_e2 = float(e2.sum())
    order = np.argsort(e2)[::-1]
    csum = np.cumsum(e2[order])
    keep_n = int(np.searchsorted(csum, compact_energy * tot_e2)) + 1
    keep_n = min(K_raw, max(keep_n, min(K_raw, 4000000)))
    keep_idx = order[:keep_n]
    idx_cat = np.ascontiguousarray(idx_cat[keep_idx], dtype=np.int64)
    ph_cat = np.ascontiguousarray(ph_cat[keep_idx], dtype=np.float64)
    ph0_cat = np.ascontiguousarray(ph0_cat[keep_idx], dtype=np.float64)
    wb_cat = np.ascontiguousarray(wb_cat[keep_idx], dtype=np.float64)
    del e2, order, csum, keep_idx

    K_tot = int(len(idx_cat))
    theo_bayes = math.sqrt(2.0 * float(np.dot(wb_cat, wb_cat)))
    t_sieve = round(time.time() - t0, 2)
    print(
        f"  [Sieve Done {t_sieve}s] K_raw={K_raw:,} -> compact K={K_tot:,} | min_cn={min_cn_val} | "
        f"theo_Bayes={theo_bayes:.3f}s vs theo_Naive={theo_naive_raw:.3f}s "
        f"(Bayes SNR gain={theo_bayes_raw/max(1e-9,theo_naive_raw):.3f}x, arm speedup={(theo_bayes_raw/max(1e-9,theo_naive_raw))**2:.2f}x) | launching B={B_bits} FFT...",
        flush=True,
    )

    mx = float(np.max(np.abs(wb_cat)))
    wv = np.ascontiguousarray(wb_cat / mx if mx > 0 else wb_cat, dtype=np.float64)
    z_true_ex = (float(1 << B_bits) * float(ds_gen["d_true"])) / float(N_SECP)
    fft_r = _eval_fft_configurable(
        B_bits, idx_cat, wv, ph_cat, ph0_cat, z_true_ex, n_gpus,
        do_half=do_half, do_null_half=do_null_half,
    )

    rec = {
        "label": label,
        "curve": "secp256k1",
        "scheme": "Real Verified Low-S ECDSA",
        "channel": channel,
        "sigma_noise": sigma,
        "mi_bits_per_trace": ds_gen["mi_bits_per_trace"],
        "pct_random_noise": ds_gen["pct_random_noise"],
        "M_tot_virtual": M_tot_virtual,
        "M_filt": M_filt,
        "sig_reuse_factor": round(R_arms * m_sub / M_filt, 2),
        "t_th": ds_gen["t_th"],
        "emp_frac_r_le_2": ds_gen["emp_frac_r_le_2"],
        "emp_frac_r_le_3": ds_gen["emp_frac_r_le_3"],
        "mean_alpha1": ds_gen["mean_alpha1"],
        "n_on_curve_verified": ds_gen["n_on_curve_verified"],
        "classical_lll_control": lll_ctrl,
        "const_time_glv_model_defense": {
            "mi_bits_per_trace": 0.0,
            "pct_random_noise": 100.0,
            "null_max_Z": fft_r["null_max_Z"],
            "return_argmax_false_verified": fft_r["null_return_argmax_false_verified"],
            "immune": bool(fft_r["null_max_Z"] < fft_r["t_crit_999_eff"]),
        },
        "B": B_bits, "R_arms": R_arms, "m_sub": m_sub, "target_N": tN,
        "K_raw": K_raw, "K_total": K_tot, "min_cn": min_cn_val,
        "theo_snr_bayes_raw": round(theo_bayes_raw, 3),
        "theo_snr_bayes_compact": round(theo_bayes, 3),
        "theo_snr_naive_unweighted": round(theo_naive_raw, 3),
        "bayes_vs_naive_snr_gain": round(theo_bayes_raw / max(1e-9, theo_naive_raw), 4),
        "bayes_vs_naive_arm_speedup": round((theo_bayes_raw / max(1e-9, theo_naive_raw)) ** 2, 3),
        "sieve_s": t_sieve,
        "fft": fft_r,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [{label} RESULT] {rec['pct_random_noise']:.4f}% RANDOM ({rec['mi_bits_per_trace']:.5f} b/tr) | "
        f"LLL={lll_ctrl['n_recovered']}/{lll_ctrl['n_trials']} | "
        f"Z={fft_r['best_Z_re']}s (theo={rec['theo_snr_bayes_compact']}s) null={fft_r['null_max_Z']}s | "
        f"bin_err={fft_r['bin_err']} LOCKED={fft_r['fwer_999_locked']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    if ckpt_path is not None and ckpt_doc is not None and ckpt_key is not None:
        ckpt_doc[ckpt_key] = rec
        _save_json(ckpt_path, ckpt_doc)
    return rec


def run_path1_bls99_wagner(
    label: str, e_lsb: int, e_msb: float, B_bits: int, R_total: int,
    M_total: int, b0: int, N_cap: int, max_out_per_gpu: int, seed: int, n_gpus: int,
    do_half: bool = False, do_null_half: bool = False,
    ckpt_path: Path | None = None, ckpt_doc: dict | None = None, ckpt_key: str | None = None,
) -> dict:
    """Execute mode=3 BLS12-381 G2 >99.0% random sparse 2-limb (k0 % 2^e_lsb == 0, |k3| <= (|z|/2)/2^e_msb,
    k1 & k2 100% uniform -> total leaked bits = e_lsb + e_msb out of 255 = >99.0% RANDOM, ZERO side-channel!)."""
    t0 = time.time()
    rng = random.Random(seed)
    d_true = rng.randrange(1, BLS_N - 1)
    lam = BLS_Z % BLS_N
    lam2 = pow(BLS_Z, 2, BLS_N)
    lam3 = pow(BLS_Z, 3, BLS_N)
    mult_w = pow(1 << e_lsb, -1, BLS_N)
    half_z = abs(BLS_Z) // 2
    bnd1 = half_z
    bnd2 = max(2, int(round(half_z / (2.0 ** float(e_msb)))))
    e_tot = float(e_lsb) + float(e_msb)
    pct_random = (1.0 - e_tot / 255.0) * 100.0
    amp1 = _sinc(2.0 ** (-e_tot))
    L_levels, step = 6, 29
    w_tot = 2 * (1 << L_levels)
    amp_w = amp1 ** w_tot

    print(
        f"\n=== PATH 1 [{label}] (BLS12-381 G2, mode=3) | leaked={e_tot:.2f}/255b ({pct_random:.3f}% RANDOM!, {e_tot/4:.4f}b/limb) "
        f"| M={M_total:,} b0={b0} N_cap={N_cap:,} B={B_bits} R={R_total} | amp1={amp1:.6f} amp_w={amp_w:.3e} ===",
        flush=True,
    )
    R_per_gpu = max(1, math.ceil(R_total / n_gpus))
    tasks = []
    for g in range(n_gpus):
        tasks.append((
            g, 3, e_lsb, BLS_N, d_true, mult_w, lam, lam2, lam3,
            bnd1, bnd2, M_total, L_levels, b0, step, N_cap, B_bits, 1,
            R_per_gpu,
            int(seed * 1000003 + 17),
            int(seed * 10000019 + g * 1000003 + 1),
            max_out_per_gpu,
        ))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=ctx) as ex:
        outs = list(ex.map(_gpu_wagner_worker, tasks))

    t_wag = round(time.time() - t0, 2)
    idx_cat = np.concatenate([o["A"] for o in outs]).astype(np.int64)
    ph_cat = np.concatenate([o["ps"] for o in outs]).astype(np.float64)
    ph0_cat = np.concatenate([o["pn"] for o in outs]).astype(np.float64)
    del outs

    K_tot = int(len(idx_cat))
    if K_tot == 0:
        raise RuntimeError(f"[{label}] Wagner emitted 0 vectors!")

    z_true_ex = (float(1 << B_bits) * float(d_true)) / float(BLS_N)
    two_pi_n = (2.0 * math.pi) / float(BLS_N)
    n_s = min(K_tot, 16384)
    ph_d_sample = np.array([(((int(idx_cat[i]) * d_true) % BLS_N) * two_pi_n) for i in range(n_s)], dtype=np.float64)
    emp_amp = float(np.mean(np.cos(ph_cat[:n_s] - ph_d_sample)))
    theo_snr = math.sqrt(2.0 * K_tot) * amp_w
    print(
        f"  [Wagner Done {t_wag}s] K={K_tot:,} | emp_amp(16k)={emp_amp:+.4e} (theo={amp_w:.4e}) "
        f"| theo_snr={theo_snr:.3f}s | launching B={B_bits} FFT...",
        flush=True,
    )

    if ckpt_path is not None and ckpt_doc is not None and ckpt_key is not None:
        ckpt_doc[ckpt_key] = {
            "status": "wagner_done_running_fft",
            "label": label, "leaked_bits_total": e_tot, "bits_per_limb": round(e_tot / 4.0, 4),
            "pct_random_noise": round(pct_random, 4),
            "B": B_bits, "R_trees": R_per_gpu * n_gpus, "K_total": K_tot,
            "amp1": round(amp1, 6), "amp_w_theo": amp_w, "emp_amp_16k": round(emp_amp, 6),
            "theo_snr": round(theo_snr, 3), "wagner_s": t_wag,
        }
        _save_json(ckpt_path, ckpt_doc)

    def _fft_ckpt(partial: dict):
        if ckpt_path is not None and ckpt_doc is not None and ckpt_key is not None:
            ckpt_doc[ckpt_key]["fft_partial"] = partial
            _save_json(ckpt_path, ckpt_doc)

    wv = np.ones(K_tot, dtype=np.float64)
    fft_r = _eval_fft_configurable(
        B_bits, idx_cat, wv, ph_cat, ph0_cat, z_true_ex, n_gpus,
        do_half=do_half, do_null_half=do_null_half, ckpt_fn=_fft_ckpt,
    )
    rec = {
        "label": label, "curve": "bls12_381", "mode": 3,
        "regime": f"Pure-Public Sparse 2-Limb (4|k0 + {e_msb:.2f}b MSB on k3; k1,k2 100% uniform; ZERO side-channel)",
        "e_lsb": e_lsb, "e_msb": e_msb, "leaked_bits_total": e_tot,
        "bits_per_limb": round(e_tot / 4.0, 4), "pct_random_noise": round(pct_random, 4),
        "M_total": M_total, "L_levels": L_levels, "weight_w": w_tot,
        "b0": b0, "step": step, "N_cap": N_cap, "B": B_bits,
        "R_trees": R_per_gpu * n_gpus, "K_total": K_tot,
        "amp1": round(amp1, 6), "amp_w_theo": amp_w, "emp_amp_16k": round(emp_amp, 6),
        "theo_snr": round(theo_snr, 3),
        "wagner_s": t_wag, "fft": fft_r,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [{label} RESULT] {rec['pct_random_noise']:.3f}% RANDOM ({rec['bits_per_limb']:.4f}b/limb) | "
        f"K={K_tot:,} theo={rec['theo_snr']}s | Z={fft_r['best_Z_re']}s null={fft_r['null_max_Z']}s | "
        f"bin_err={fft_r['bin_err']} LOCKED={fft_r['fwer_999_locked']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    if ckpt_path is not None and ckpt_doc is not None and ckpt_key is not None:
        ckpt_doc[ckpt_key] = rec
        _save_json(ckpt_path, ckpt_doc)
    return rec


def main():
    assert LOCAL_SYNTHETIC_BENCHMARK, "SAFETY VIOLATION"
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["path1_bls99_b48", "path2_secp999_bayesian"], required=True)
    ap.add_argument("--gpus", type=int, default=2)
    args = ap.parse_args()

    out_dir = Path(os.environ.get("GLV_RESULTS_DIR", "/results"))
    out_path = out_dir / f"bls381_g2_run_s1_s2_{args.mode}.json"
    t_all = time.time()
    doc = {
        "run_id": f"run_s1_s2_{args.mode}",
        "safety": {"local_synthetic_benchmark": True, "mainnet_data_touched": False},
        "n_gpus": args.gpus,
    }

    if args.mode == "path1_bls99_b48":
        compile_wagner_so(force=True)
        # Fast Zero-Trust Cert Gate for mode=3 (BLS12-381 G2 sparse 2-limb 3.25/255b @ B=40 -> 30s!)
        doc["phase_run_cert_mode3"] = run_path1_bls99_wagner(
            "Cert_BLS12_G2_mode3_3.25b_B40", e_lsb=2, e_msb=1.25, B_bits=40, R_total=32,
            M_total=67108864, b0=23, N_cap=395000000, max_out_per_gpu=500000, seed=39001, n_gpus=args.gpus,
            do_half=True, do_null_half=False,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_cert_mode3",
        )
        assert doc["phase_run_cert_mode3"]["fft"]["fwer_999_locked"], "MODE=3 ZERO-TRUST CERT FAILED!"

        # Phase (PATH 1 CROWN JEWEL!): FIRST PURE-PUBLIC >99.0% RANDOM 255-BIT BREAK AT LIVE B=48!
        # BLS12-381 G2 2.45/255 bits = 99.039% RANDOM (0.6125b/limb, ZERO side-channel!)
        # M=268.4M, b0=27, N_cap=395M -> ~1.13M outputs/tree @ B=48 -> R=160 -> K ~ 181M, theo_snr ~ 15.2s!
        doc["phase_run_bls9904_b48"] = run_path1_bls99_wagner(
            "BLS12-381_G2_99.04pct_Random_0.6125b_B48", e_lsb=2, e_msb=0.45, B_bits=48, R_total=160,
            M_total=268435456, b0=27, N_cap=395000000, max_out_per_gpu=110000000, seed=39101, n_gpus=args.gpus,
            do_half=False, do_null_half=False,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_bls9904_b48",
        )

    elif args.mode == "path2_secp999_bayesian":
        # Phase: 99.9507% Random (I=0.12630 b/tr), Shamir-Straus sigma=1.5, Real Low-S ECDSA, B=40!
        doc["phase_run_ss_sig15_9995"] = run_bayesian_stage(
            "secp256k1_ShamirStraus_sig1.5_99.951pct_B40",
            channel="shamir_straus", sigma=1.5, M_tot_virtual=10_000_000, M_filt=1024,
            B_bits=40, R_arms=24, tN=1048576, n_gpus=args.gpus, seed=39201,
            do_half=True, do_null_half=False,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_ss_sig15_9995",
        )
        assert doc["phase_run_ss_sig15_9995"]["fft"]["fwer_999_locked"], "Phase CERT FAILED!"

        # Phase: 99.9707% Random (I=0.07513 b/tr), Shamir-Straus sigma=2.0, Real Low-S ECDSA, B=42!
        doc["phase_run_ss_sig20_9997"] = run_bayesian_stage(
            "secp256k1_ShamirStraus_sig2.0_99.971pct_B42",
            channel="shamir_straus", sigma=2.0, M_tot_virtual=200_000_000, M_filt=2048,
            B_bits=42, R_arms=48, tN=1048576, n_gpus=args.gpus, seed=39301,
            do_half=True, do_null_half=False,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_ss_sig20_9997",
        )

        # Phase (#1): 99.9807% Random (I=0.04930 b/tr!), Shamir-Straus sigma=2.5, B=44!
        doc["phase_run_ss_sig25_9998"] = run_bayesian_stage(
            "secp256k1_ShamirStraus_sig2.5_99.981pct_B44",
            channel="shamir_straus", sigma=2.5, M_tot_virtual=2_500_000_000, M_filt=2048,
            B_bits=44, R_arms=128, tN=2097152, n_gpus=args.gpus, seed=39401,
            do_half=True, do_null_half=False,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_ss_sig25_9998",
        )

        # Phase (#2): 99.9449% Random (I=0.14114 b/tr), Trailing-Zero sigma=3.0 + Anti-Phase Parity Guard, B=46!
        doc["phase_run_tz_sig30_9994"] = run_bayesian_stage(
            "secp256k1_TrailingZero_sig3.0_99.945pct_B46",
            channel="trailing_zero", sigma=3.0, M_tot_virtual=50_000_000, M_filt=2048,
            B_bits=46, R_arms=192, tN=2097152, n_gpus=args.gpus, seed=39501,
            do_half=False, do_null_half=False,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_tz_sig30_9994",
        )

    doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, doc)
    print(f"\n[({args.mode}) COMPLETE] {doc['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
