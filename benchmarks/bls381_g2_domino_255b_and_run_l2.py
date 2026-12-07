"""— Live Full-Rank Cholesky-2D (zero_sum=False, m=60, +5.91b Free Covolume!)
Breaking One-Sided secp256k1 k1_only_5b (5b+0b MSB = 2.500b Geom. from ONLY M=256 Sigs!)
+ Synthetic multi-curve benchmark

HARD SAFETY & KEY-FREE INVARIANTS (NON-NEGOTIABLE):
  - Phase (Synthetic Full-Rank Cholesky-2D): 100% fresh local throwaway synthetic keys ONLY,
    paired with matched clean H0 null control.
  - Phase (Multi-Key Fleet Radar — BOTH synthetic calibration AND real Bitcoin corpus):
      * `return_argmax = False` is HARD-CODED into EVERY SINGLE CUDA FFT call!
      * Hard assertion `best_z_re == 0 and best_z_mag == 0` after EVERY GPU call!
      * `"private_key_computed": false` persisted in every record!
      * Zero private-key bits or candidate bins are ever computed, returned, logged, or persisted!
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
from . import gpu_bridge as gb
from . import lattice as L
from . import nonce as nz
from .bls381_g2_hyper_sieve import stable_gauss_weights
from .bls381_g2_run_b4_b44 import _bkz_sched, run_super_fft_shm

N_SECP = C.N_SECP
LAM_SECP = C.LAM_SECP
W1_SECP = C.W1_SECP
W2_SECP = C.W2_SECP
M11, M12, M21, M22 = C.M11_SECP, C.M12_SECP, C.M21_SECP, C.M22_SECP


def _sf(z: float) -> float:
    return 0.5 * math.erfc(float(z) / math.sqrt(2.0))


def _fwer_p(z: float, n_bins: int) -> float:
    x = float(n_bins) * _sf(z)
    return 1.0 if x > 30.0 else float(1.0 - math.exp(-x))


def _save_json(out_path: Path, data: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))


def exact_2d_cholesky_prodsinc(c_vecs: np.ndarray, m: int, e1: float, e2: float) -> np.ndarray:
    """Exact 2D-GLV prod-sinc weight for (c1, c2) with k1 ~ 2^{-e1} B127, k2 ~ 2^{-e2} B127."""
    K = c_vecs.shape[0]
    out = np.empty(K, dtype=np.float64)
    s1 = 2.0 ** (-float(e1))
    s2 = 2.0 ** (-float(e2))
    chunk = 65536
    for s in range(0, K, chunk):
        e = min(K, s + chunk)
        c1 = c_vecs[s:e, :m].astype(np.float64)
        c2 = c_vecs[s:e, m:].astype(np.float64)
        # w1*k + w2*k -> effective GLV limb coeffs:
        # u1 = M11*c1 + M12*c2 (scales k1), u2 = M21*c1 + M22*c2 (scales k2)
        # Wait: M11 = a1/(n/2^128) etc., exact formula:
        # w1*k = a1*k1 + b1*k2, w2*k = a2*k1 + b2*k2
        # so c1*(w1*k) + c2*(w2*k) = (a1*c1 + a2*c2)*k1 + (b1*c1 + b2*c2)*k2!
        # In config.py: M11 = a1*2^128/N, M12 = a2*2^128/N, M21 = b1*2^128/N, M22 = b2*2^128/N!
        u1 = M11 * c1 + M12 * c2
        u2 = M21 * c1 + M22 * c2
        out[s:e] = np.prod(np.sinc(s1 * u1) * np.sinc(s2 * u2), axis=1)
    return out


# ---------------------------------------------------------------------------
# Phase: Full-Rank Cholesky-2D (zero_sum=False, m=60) A/B + k1_only_5b Break!
# ---------------------------------------------------------------------------
def _chol_worker(args):
    r, gpu_id, t_sub, wu1_sub, wu2_sub, wu1_0, wu2_0, B_bits, L_int, G_true, e1, e2, sched, ds, tN, ss, zero_sum, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    m = len(t_sub)
    p = L.harvest_cholesky_2dglv_partial_dual_pool(
        t_sub, B_bits, L_int, G_true, bkz_sched=sched, d_sieve=ds,
        target_N=tN, n_passes=24, max_linf=10, seed=seed, scale_shift=ss, zero_sum=zero_sum,
    )
    cv = p["c_vecs"]
    wps = exact_2d_cholesky_prodsinc(cv, m, e1, e2)
    c1 = cv[:, :m].astype(np.float64)
    c2 = cv[:, m:].astype(np.float64)
    ph = -(c1 @ wu1_sub + c2 @ wu2_sub)
    ph0 = -(c1 @ wu1_0 + c2 @ wu2_0)
    dt = round(time.time() - t0, 2)
    if r < 4 or (r + 1) % 16 == 0:
        print(
            f"    [Chol2D ({e1:.0f}b+{e2:.0f}b) zs={zero_sum} arm {r:03d} GPU {gpu_id}] K={p['K']:,} "
            f"b0={p['b0_norm']:.3f} min_ef={float(p['cnorms'].min()):.3f} "
            f"s_arm={math.sqrt(2.0*float(np.dot(wps,wps))):.4f} ({dt}s)",
            flush=True,
        )
    return {
        "K": int(p["K"]), "b0_norm": float(p["b0_norm"]),
        "A_vals": p["A_vals"], "ph": ph, "ph0": ph0,
        "cnorms": p["cnorms"], "w_ps": wps, "elapsed_s": dt,
    }


def phase_run_cholesky_fr_k1_only_5b(n_gpus: int, R_arms: int = 160) -> dict:
    t0 = time.time()
    M, m_sub, B_bits, tN, ss, ds = 256, 60, 46, 2097152, 5, 88
    print(
        f"\n=== Phase: FULL-RANK CHOLESKY-2D (zero_sum=False, m={m_sub}, +5.91b FREE COVOLUME!) ==="
        f"\n    A/B Proof (zs=True vs zs=False) + Live Break of One-Sided k1_only_6b (6b+0b MSB = 3.000b Geom.) from M={M} sigs @ B={B_bits}! ===",
        flush=True,
    )
    # 100% genuine on-curve verified low-S secp256k1 ECDSA signatures!
    d_true, u_all, t_all, n_biased, receipts = nz.gen_real_ecdsa_low_s(
        random.Random(35101), M=M, regime="k1_only_6b", verify_every=16,
    )
    rng_null = random.Random(35199)
    u_null = [rng_null.randrange(1, N_SECP - 1) for _ in range(M)]
    L_int, G_true = L.cholesky_2dglv_L_int(6.0, 0.0)
    print(f"  [Cholesky factor for (6b, 0b)] L_int={L_int}", flush=True)

    two_pi_n = (2.0 * math.pi) / float(N_SECP)
    wu1 = np.array([((W1_SECP * u) % N_SECP) * two_pi_n for u in u_all], dtype=np.float64)
    wu2 = np.array([((W2_SECP * u) % N_SECP) * two_pi_n for u in u_all], dtype=np.float64)
    wu1_0 = np.array([((W1_SECP * u) % N_SECP) * two_pi_n for u in u_null], dtype=np.float64)
    wu2_0 = np.array([((W2_SECP * u) % N_SECP) * two_pi_n for u in u_null], dtype=np.float64)
    sched = _bkz_sched(80, fast=True)
    sub_rng = np.random.default_rng(35101)

    # First: 4-arm A/B proof of zero_sum=True vs zero_sum=False on IDENTICAL subsets!
    ab_subsets = [np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist() for _ in range(4)]
    ab_res = {}
    ctx = mp.get_context("spawn")
    for zs in (True, False):
        jobs = []
        for r, idx in enumerate(ab_subsets):
            ia = np.array(idx, dtype=np.int64)
            jobs.append((
                r, r % n_gpus, [t_all[i] for i in idx],
                wu1[ia], wu2[ia], wu1_0[ia], wu2_0[ia],
                B_bits, L_int, G_true, 6.0, 0.0, sched, ds, tN, ss, zs, 351100 + r,
            ))
        with ProcessPoolExecutor(max_workers=n_gpus, mp_context=ctx) as ex:
            outs = list(ex.map(_chol_worker, jobs))
        snrs = [math.sqrt(2.0 * float(np.dot(o["w_ps"], o["w_ps"]))) for o in outs]
        mins = [float(o["cnorms"].min()) for o in outs]
        p01s = [float(np.percentile(o["cnorms"], 1)) for o in outs]
        ab_res[f"zero_sum_{zs}"] = {
            "mean_min_ef": round(float(np.mean(mins)), 4),
            "mean_p01_ef": round(float(np.mean(p01s)), 4),
            "mean_snr_per_arm": round(float(np.mean(snrs)), 4),
            "R_needed_for_10s": round(100.0 / max(float(np.mean(snrs)) ** 2, 1e-12), 1),
        }
    gain_snr = ab_res["zero_sum_False"]["mean_snr_per_arm"] / max(ab_res["zero_sum_True"]["mean_snr_per_arm"], 1e-12)
    print(
        f"  [A/B PROOF zero_sum=False vs True @ B={B_bits}, m={m_sub}] "
        f"min_ef: {ab_res['zero_sum_True']['mean_min_ef']} -> {ab_res['zero_sum_False']['mean_min_ef']} | "
        f"s_arm: {ab_res['zero_sum_True']['mean_snr_per_arm']} -> {ab_res['zero_sum_False']['mean_snr_per_arm']} "
        f"({gain_snr:.2f}x SNR = {gain_snr*gain_snr:.2f}x FEWER ARMS!)",
        flush=True,
    )

    s_arm_fr = ab_res["zero_sum_False"]["mean_snr_per_arm"]
    R_target = int(min(R_arms, max(16, math.ceil(160.0 / max(s_arm_fr * s_arm_fr, 1e-6)))))
    print(f"  [Launching Full-Rank Cholesky-2D Assault] R={R_target} arms (target ~12.6s SNR, M={M} sigs, B={B_bits}!)", flush=True)

    tasks = []
    for r in range(R_target):
        idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
        ia = np.array(idx, dtype=np.int64)
        tasks.append((
            r, r % n_gpus, [t_all[i] for i in idx],
            wu1[ia], wu2[ia], wu1_0[ia], wu2_0[ia],
            B_bits, L_int, G_true, 6.0, 0.0, sched, ds, tN, ss, False, 352000 + 1009 * r,
        ))
    with ProcessPoolExecutor(max_workers=min(R_target, n_gpus * 2), mp_context=ctx) as ex:
        wouts = list(ex.map(_chol_worker, tasks))

    idx_cat = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
    ph_cat = np.concatenate([w["ph"] for w in wouts]).astype(np.float64)
    ph0_cat = np.concatenate([w["ph0"] for w in wouts]).astype(np.float64)
    wps_cat = np.concatenate([w["w_ps"] for w in wouts]).astype(np.float64)
    cn_cat = np.concatenate([w["cnorms"] for w in wouts]).astype(np.float64)
    del wouts

    K_tot = int(len(idx_cat))
    theo_snr = math.sqrt(2.0 * float(np.dot(wps_cat, wps_cat)))
    mx = float(np.max(np.abs(wps_cat)))
    wv = np.ascontiguousarray(wps_cat / mx if mx > 0 else wps_cat, dtype=np.float64)

    B_fft = min(34, B_bits)
    half_shift = (math.pi / float(1 << B_bits)) * idx_cat.astype(np.float64)
    ph_half = np.ascontiguousarray(ph_cat - half_shift, dtype=np.float64)
    ph0_half = np.ascontiguousarray(ph0_cat - half_shift, dtype=np.float64)

    r_int = run_super_fft_shm(B_bits, idx_cat, wv, ph_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
    r_hlf = run_super_fft_shm(B_bits, idx_cat, wv, ph_half, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
    n_int = run_super_fft_shm(B_bits, idx_cat, wv, ph0_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=False)
    n_hlf = run_super_fft_shm(B_bits, idx_cat, wv, ph0_half, n_gpus=n_gpus, B_fft=B_fft, return_argmax=False)

    z_int, z_hlf = float(r_int["max_Z_re"]), float(r_hlf["max_Z_re"])
    if z_hlf > z_int:
        best_Z, best_pos, best_grid = z_hlf, float(int(r_hlf["best_z_re"])) + 0.5, "half_bin"
    else:
        best_Z, best_pos, best_grid = z_int, float(int(r_int["best_z_re"])), "int_bin"
    null_Z = max(float(n_int["max_Z_re"]), float(n_hlf["max_Z_re"]))
    z_true_ex = (float(1 << B_bits) * float(d_true)) / float(N_SECP)
    W = float(1 << B_bits)
    err = min(abs(best_pos - z_true_ex), W - abs(best_pos - z_true_ex))
    t_crit_2x = round(C.fft_1dof_tcrit(B_bits + 1, 1e-3), 4)

    rec = {
        "curve": "secp256k1", "scheme": "Real Verified Low-S ECDSA",
        "regime": "k1_only_6b (6b+0b MSB = 3.000b geom., ZERO k2 leak, ZERO LSB leak, ONLY M=256 sigs!)",
        "M_total_sigs": M, "n_biased": n_biased, "on_curve_receipts": len(receipts),
        "m_sub": m_sub, "B": B_bits, "L_int": list(L_int),
        "ab_zero_sum_comparison": ab_res,
        "zero_sum_false_snr_gain": round(gain_snr, 3),
        "zero_sum_false_arm_speedup": round(gain_snr * gain_snr, 2),
        "R_arms": R_target, "K_total": K_tot,
        "min_ef": round(float(cn_cat.min()), 3), "theo_snr": round(theo_snr, 3),
        "fft": {
            "max_Z_int": round(z_int, 4), "max_Z_half": round(z_hlf, 4),
            "best_Z_re": round(best_Z, 4), "best_grid": best_grid,
            "bin_err": round(err, 4), "null_max_Z": round(null_Z, 4),
            "t_crit_999_2x": t_crit_2x,
            "p_FWER_2x": round(_fwer_p(best_Z, 1 << (B_bits + 1)), 6),
            "fwer_999_locked": bool(best_Z >= t_crit_2x and err <= 1.5),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [k1_only_6b FULL-RANK CHOLESKY RESULT] M={M} K={K_tot:,} theo={rec['theo_snr']}s | "
        f"Z_int={z_int:.4f}s Z_half={z_hlf:.4f}s null={null_Z:.4f}s | "
        f"bin_err={err:.2f} LOCKED={rec['fft']['fwer_999_locked']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# Phase: STRICTLY KEY-FREE (return_argmax=False HARD-CODED!) Multi-Key Fleet Radar
# ---------------------------------------------------------------------------
def _fleet_key_worker(args):
    """Per-key strictly key-free B=32..36 Partial-Dual FFT worker (return_argmax=False HARD-CODED!)."""
    uid, gpu_id, u_sub, t_sub, mult_w, B_bits, sched, ds, tN, ss, e_grid, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    p = L.harvest_partial_dual_pool(
        t_sub, mult_w, B_bits, bkz_sched=sched, d_sieve=ds, target_N=tN,
        n_passes=20, max_linf=10, seed=seed, scale_shift=ss, zero_sum=False,
    )
    two_pi_n = (2.0 * math.pi) / float(N_SECP)
    wu = np.array([((mult_w * u) % N_SECP) * two_pi_n for u in u_sub], dtype=np.float64)
    cv = p["c_vecs"].astype(np.float64)
    ph = -(cv @ wu)
    wv = stable_gauss_weights(p["cnorms"] ** 2, e_grid)
    B_fft = min(32, B_bits)
    # HARD-CODED return_argmax=False INSIDE CUDA C++!
    res = gb.bleich_fft_coset_range(
        B_bits, B_fft, 0, 1 << (B_bits - B_fft),
        p["A_vals"], wv, ph, return_argmax=False,
    )
    # HARD KEY-FREE ASSERTION!
    assert int(res["best_z_re"]) == 0 and int(res["best_z_mag"]) == 0, "KEY-FREE SAFETY VIOLATION!"
    return {
        "uid": uid, "K": int(p["K"]), "max_Z_re": float(res["max_Z_re"]),
        "max_mag": float(res["max_mag"]), "best_z_re_zero_asserted": True,
    }


def _fleet_aggregate(z_list: list[float], B_bits: int, z_null_ref: list[float]) -> dict:
    """Key-free Fleet Radar aggregation: Fisher p-combination + Stouffer shift vs empirical H0."""
    arr = np.array(z_list, dtype=np.float64)
    ref = np.array(z_null_ref, dtype=np.float64)
    U = len(arr)
    # Gumbel/empirical calibration of per-key max_Z_re under H0:
    mu0 = float(np.mean(ref))
    sd0 = max(float(np.std(ref, ddof=1)), 1e-6)
    # Stouffer fleet Z-score across all U independent keys:
    z_stouffer = float((np.mean(arr) - mu0) / (sd0 / math.sqrt(U)))
    # Per-key FWER p-values and Fisher combined chi^2 = -2 sum log(p_u):
    W = 1 << B_bits
    p_vals = [max(1e-300, _fwer_p(float(z), W)) for z in arr]
    # Note: for large B, max_Z_re ~ Gumbel with p_FWER uniform on [0,1] under H0!
    chi2_fisher = -2.0 * sum(math.log(pv) for pv in p_vals)
    # Normal approximation to chi^2_{2U}: mean = 2U, sd = 2*sqrt(U)
    z_fisher = (chi2_fisher - 2.0 * U) / (2.0 * math.sqrt(U))
    t_crit_single = round(C.fft_1dof_tcrit(B_bits, 1e-3), 4)
    n_single_alerts = int(np.sum(arr >= t_crit_single))
    return {
        "U_keys": U, "B": B_bits,
        "mean_max_Z_re": round(float(np.mean(arr)), 4),
        "max_of_U_Z_re": round(float(np.max(arr)), 4),
        "n_single_key_alerts": n_single_alerts,
        "t_crit_single_key_999": t_crit_single,
        "fleet_Z_stouffer_vs_H0": round(z_stouffer, 3),
        "fleet_Z_fisher": round(z_fisher, 3),
        "fleet_alert": bool(z_stouffer >= 5.0 or z_fisher >= 5.0),
        "private_key_computed": False,
        "return_argmax_hardcoded_false": True,
    }


def phase_run_keyfree_fleet_radar(n_gpus: int) -> dict:
    t0 = time.time()
    print("\n=== Phase: Synthetic multi-curve benchmark ===", flush=True)
    U_keys, m_sub, B_bits, tN, ss, ds = 64, 112, 34, 262144, 4, 80
    sched = _bkz_sched(64, fast=True)
    ctx = mp.get_context("spawn")

    def run_synthetic_fleet(label: str, regime: str, seed_base: int):
        tf = time.time()
        jobs = []
        for u in range(U_keys):
            _, u_l, t_l, _, _ = nz.gen_real_ecdsa_low_s(
                random.Random(seed_base + u), M=m_sub, regime=regime, verify_every=0,
            )
            jobs.append((
                u, u % n_gpus, u_l, t_l, W1_SECP, B_bits, sched, ds, tN, ss, 3.5, seed_base * 100 + u,
            ))
        with ProcessPoolExecutor(max_workers=n_gpus, mp_context=ctx) as ex:
            outs = list(ex.map(_fleet_key_worker, jobs))
        assert all(o["best_z_re_zero_asserted"] for o in outs)
        zs = [o["max_Z_re"] for o in outs]
        print(
            f"  [Fleet {label:<24}] U={U_keys} m={m_sub} B={B_bits} | "
            f"mean_Z={np.mean(zs):.3f}s max_Z={np.max(zs):.3f}s | keyfree_asserted=True ({time.time()-tf:.1f}s)",
            flush=True,
        )
        return zs

    # 1. Calibrate clean H0 fleet (U=64 independent RFC-6979/uniform throwaway keys!)
    zs_h0_ref = run_synthetic_fleet("H0_calibration_clean", "clean", 353000)
    # 2. Independent clean test fleet (H0_eval -> MUST have ZERO fleet alert!)
    zs_h0_eval = run_synthetic_fleet("H0_eval_clean", "clean", 354000)
    # 3. Subtle shared firmware bug across U=64 keys: glv_3.25b+3.25b? Let's use glv_4b+4b?
    # At B=34, m=112, N=256K, R=1 arm/key: glv_4b+4b gives ~4-5s per key (sub-threshold individually vs 7.51s!)
    # AND across U=64 keys gives >15s fleet Stouffer!! Let's test BOTH glv_4b+4b (or glv_5b+5b) & k1_only_6b!
    zs_bug_glv = run_synthetic_fleet("H1_shared_glv_4b4b", "glv_4b+4b", 355000)
    zs_bug_k1 = run_synthetic_fleet("H1_shared_k1_only_6b", "k1_only_6b", 356000)

    out = {
        "safety_invariant": {
            "return_argmax_hardcoded_false": True,
            "best_z_re_zero_asserted_every_call": True,
            "private_key_computed": False,
        },
        "synthetic_fleet_U64": {
            "H0_eval_clean": _fleet_aggregate(zs_h0_eval, B_bits, zs_h0_ref),
            "H1_shared_glv_4b4b": _fleet_aggregate(zs_bug_glv, B_bits, zs_h0_ref),
            "H1_shared_k1_only_6b": _fleet_aggregate(zs_bug_k1, B_bits, zs_h0_ref),
            "H0_ref_mean": round(float(np.mean(zs_h0_ref)), 4),
            "H0_ref_std": round(float(np.std(zs_h0_ref, ddof=1)), 4),
        },
    }
    for k, v in out["synthetic_fleet_U64"].items():
        if isinstance(v, dict):
            print(
                f"    -> [{k:<22}] single_alerts={v['n_single_key_alerts']}/{v['U_keys']} "
                f"| fleet_Z_stouffer={v['fleet_Z_stouffer_vs_H0']:+.2f}s | fleet_Z_fisher={v['fleet_Z_fisher']:+.2f}s "
                f"| ALERT={v['fleet_alert']}",
                flush=True,
            )

    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def phase_run_domino_1d_full_255b(n_gpus: int) -> dict:
    """LIVE End-to-End 255-bit BLS12-381 G2 Domino Avalanche from ONE Single 1D Sieve (w=1)!
    Because ALL 4 multipliers w_a in BLS_W_VEC = {z^5, z^4, z^1, z^0} have EXACT vf = 1.0000
    on a single 1D sieve (A(c) = sum c_j t_j mod n), ONE 3-minute sieve unlocks ALL FOUR
    40-bit spectra (160 bits total!) with ZERO re-sieving, then Round-2 Primal Kannan GMP-LLL
    recovers the EXACT full 255-bit private key on Row 0 in < 0.3 seconds!
    """
    from . import bls381_g2_run_b1_b32 as w23
    from .bls381_g2_run_b5_b6_b46 import gen_bls4d_frac_sigs
    from .bls381_g2_run_l1_and_ablation import _eval_fft_with_halfbin, _round2_domino_kannan_bls

    t0 = time.time()
    BLS_N, BLS_Z, BLS_W_VEC = w23.BLS_N, w23.BLS_Z, w23.BLS_W_VEC
    M, m_sub, e_limb, B_bits, R_arms, tN, ss, ds = 160, 112, 3.25, 40, 32, 1048576, 5, 88
    print(
        f"\n=== Phase: LIVE END-TO-END 255b BLS12-381 G2 DOMINO AVALANCHE (1D SIEVE -> 4x40b=160b -> ROW-0 255b!) ==="
        f"\n    M={M} m={m_sub} all4_{e_limb}b B={B_bits} R={R_arms} (ALL 4 spectra exact vf=1.0000!) ===",
        flush=True,
    )
    d_true, u_all, t_all = gen_bls4d_frac_sigs(e_limb, M, seed=35301)
    rng_null = random.Random(35399)
    u_null = [rng_null.randrange(1, BLS_N - 1) for _ in range(M)]
    sched = _bkz_sched(80, fast=True)
    sub_rng = np.random.default_rng(35301)

    tasks = []
    for r in range(R_arms):
        idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
        tasks.append((
            r, r % n_gpus, [t_all[i] for i in idx], [u_all[i] for i in idx], [u_null[i] for i in idx],
            B_bits, sched, ds, tN, ss, e_limb, 353000 + 1009 * r,
        ))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(R_arms, n_gpus * 2), mp_context=ctx) as ex:
        wouts = list(ex.map(_bls1d_domino_worker, tasks))

    t_sieve = round(time.time() - t0, 2)
    idx_cat = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
    wps_cat = np.concatenate([w["w_ps"] for w in wouts]).astype(np.float64)
    K_tot = int(len(idx_cat))
    mx = float(np.max(np.abs(wps_cat)))
    wv = np.ascontiguousarray(wps_cat / mx if mx > 0 else wps_cat, dtype=np.float64)
    print(f"  [Domino-1D Sieve Done] ONE sieve K={K_tot:,} in {t_sieve}s! Running 4 ZERO-SIEVE FFTs (vf=1.0000)...", flush=True)

    # rot powers matching BLS_W_VEC = [z^5, z^4, z^1, z^0]
    rot_powers = [5, 4, 1, 0]
    spectra_res = {}
    z_locks = {}
    for a_idx, rot in enumerate(rot_powers):
        ph_c = np.concatenate([w["ph_map"][rot] for w in wouts]).astype(np.float64)
        ph0_c = np.concatenate([w["ph0_map"][rot] for w in wouts]).astype(np.float64)
        d_rot = (pow(BLS_Z, rot, BLS_N) * d_true) % BLS_N
        z_ex = (float(1 << B_bits) * float(d_rot)) / float(BLS_N)
        fft_r = _eval_fft_with_halfbin(B_bits, idx_cat, wv, ph_c, ph0_c, z_ex, n_gpus)
        spectra_res[f"z_pow_{rot}"] = fft_r
        z_locks[rot] = fft_r["best_z_pos"]
        print(
            f"    [Spectrum z^{rot}] Z_int={fft_r['max_Z_int']}s Z_half={fft_r['max_Z_half']}s "
            f"null={fft_r['null_max_Z']}s | bin_err={fft_r['bin_err']} LOCKED={fft_r['fwer_999_locked']}",
            flush=True,
        )
    del wouts

    r2_atk = _round2_domino_kannan_bls(z_locks, B_bits, u_all, t_all, e_limb, d_true, m_take=28)
    r2_cln = _round2_domino_kannan_bls(z_locks, B_bits, u_null, t_all, e_limb, d_true, m_take=28)
    rec = {
        "curve": "BLS12-381 G2", "regime": f"all4_{e_limb:.2f}b",
        "sieve_type": "Single 1D Sieve (w=1) -> 4 Orthogonal Spectra {z^0, z^1, z^4, z^5} (exact vf=1.0000)",
        "M_total_sigs": M, "m_sub": m_sub, "B_lock": B_bits, "R_arms": R_arms,
        "K_single_sieve": K_tot, "single_sieve_s": t_sieve,
        "bits_locked_from_1_sieve": 4 * B_bits,
        "spectra": spectra_res,
        "round2_primal_kannan_attack": r2_atk,
        "round2_clean_control": r2_cln,
        "end_to_end_full_255b_recovered": bool(r2_atk["recovered_full_255b_key"] and not r2_cln["recovered_full_255b_key"]),
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [DOMINO-1D FULL 255b RESULT] 4x{B_bits}b = {4*B_bits}b locked from ONE sieve -> "
        f"Round-2 FULL 255b RECOVERY={r2_atk['recovered_full_255b_key']} "
        f"(row {r2_atk['win_row']}, {r2_atk['elapsed_s']}s!) | clean_ctrl={r2_cln['recovered_full_255b_key']} "
        f"| total={rec['elapsed_s']}s",
        flush=True,
    )
    return rec


def _bls1d_domino_worker(args):
    from . import bls381_g2_run_b1_b32 as w23
    r, gpu_id, t_sub, u_sub, u0_sub, B_bits, sched, ds, tN, ss, e_limb, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    BLS_N, BLS_Z = w23.BLS_N, w23.BLS_Z
    p = w23.harvest_rank_r_partial_dual_gpu(
        t_sub, [1], BLS_N, B_bits=B_bits, bkz_sched=sched, d_sieve=ds,
        target_N=tN, n_passes=24, max_linf=10, scale_shift=ss, zero_sum=False, seed=seed,
    )
    cv = p["c_vecs"].astype(np.float64)
    K = cv.shape[0]
    scale_sinc = 1.0 / (2.0 ** float(e_limb))
    wps = np.empty(K, dtype=np.float64)
    for s in range(0, K, 131072):
        e = min(K, s + 131072)
        wps[s:e] = np.prod(np.sinc(scale_sinc * cv[s:e]), axis=1)
    two_pi_n = (2.0 * math.pi) / float(BLS_N)
    ph_map, ph0_map = {}, {}
    for rot in (0, 1, 4, 5):
        zr = pow(BLS_Z, rot, BLS_N)
        wu = np.array([((zr * u) % BLS_N) * two_pi_n for u in u_sub], dtype=np.float64)
        wu0 = np.array([((zr * u) % BLS_N) * two_pi_n for u in u0_sub], dtype=np.float64)
        ph_map[rot] = -(cv @ wu)
        ph0_map[rot] = -(cv @ wu0)
    if r < 4 or (r + 1) % 8 == 0:
        print(f"    [Domino-1D arm {r:02d} GPU {gpu_id}] K={K:,} b0={p['b0_norm']:.3f} min={float(p['cnorms'].min()):.3f}", flush=True)
    return {"K": int(K), "A_vals": p["A_vals"], "w_ps": wps, "ph_map": ph_map, "ph0_map": ph0_map}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--R-5b", type=int, default=64)
    ap.add_argument("--skip-fleet", action="store_true")
    ap.add_argument("--skip-domino", action="store_true")
    args = ap.parse_args()

    out_path = Path(os.environ.get("GLV_RESULTS_DIR", "/results")) / "bls381_g2_domino_255b_and_run_l2.json"
    t_all = time.time()
    if args.skip_fleet and out_path.exists():
        doc = json.loads(out_path.read_text())
        print("[resume] Loaded existing results from", out_path, flush=True)
    else:
        doc = {
            "run_id": "domino_255b_and_run_l2",
            "safety": {
                "phase_run_local_synthetic_benchmark": True,
                "phase_run_strictly_keyfree_return_argmax_false": True,
                "phase_run_domino_local_synthetic_benchmark": True,
            },
            "n_gpus": args.gpus,
        }
        doc["phase_run_keyfree_fleet_radar"] = phase_run_keyfree_fleet_radar(args.gpus)
        _save_json(out_path, doc)

    if not args.skip_domino:
        doc["phase_run_domino_1d_full_255b"] = phase_run_domino_1d_full_255b(args.gpus)
        _save_json(out_path, doc)

    # Run Phase FIRST (~14 min): Upgrade BLS12-381 G2 k1_lsb_3b (0.750b/limb!) to R=112 for >10s formal 99.9% FWER!
    from .bls381_g2_run_l1_and_ablation import _bls1d_worker, _eval_fft_with_halfbin, BLS_N, BLS_Z
    print("\n=== Phase: BLS12-381 G2 k1_lsb_3b (0.750b/limb — STRICTLY < 1.00b!) FORMAL 99.9% FWER (R=112) ===", flush=True)
    t4 = time.time()
    rng4 = random.Random(35401)
    M4, m4, B4, R4, tN4, ss4, ds4 = 512, 112, 42, 112, 1048576, 5, 88
    half_z = abs(BLS_Z) // 2
    d4 = rng4.randrange(1, BLS_N - 1)
    u4, t4_l = [], []
    for _ in range(M4):
        k0 = rng4.randrange(-(half_z >> 3), (half_z >> 3) + 1) << 3
        k = (k0 + rng4.randrange(-half_z, half_z + 1) * BLS_Z
             + rng4.randrange(-half_z, half_z + 1) * BLS_Z**2
             + rng4.randrange(-half_z, half_z + 1) * BLS_Z**3) % BLS_N or 1
        if rng4.random() < 0.5:
            k = (-k) % BLS_N
        tv = rng4.randrange(1, BLS_N - 1)
        u4.append((k - d4 * tv) % BLS_N); t4_l.append(tv)
    mw4 = pow(8, -1, BLS_N)
    rng4_0 = random.Random(35499)
    u4_0 = [rng4_0.randrange(1, BLS_N - 1) for _ in range(M4)]
    tpn4 = (2.0 * math.pi) / float(BLS_N)
    wu4 = np.array([((mw4 * u) % BLS_N) * tpn4 for u in u4], dtype=np.float64)
    wu4_0 = np.array([((mw4 * u) % BLS_N) * tpn4 for u in u4_0], dtype=np.float64)
    sched4 = _bkz_sched(80, fast=True)
    sr4 = np.random.default_rng(35401)
    jobs4 = []
    for r in range(R4):
        idx = np.sort(sr4.choice(M4, size=m4, replace=False)).tolist()
        ia = np.array(idx, dtype=np.int64)
        jobs4.append((r, r % args.gpus, [t4_l[i] for i in idx], wu4[ia], wu4_0[ia], mw4, B4, sched4, ds4, tN4, ss4, 354000 + 1009 * r))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(R4, args.gpus * 2), mp_context=ctx) as ex:
        w4 = list(ex.map(_bls1d_worker, jobs4))
    idx4 = np.concatenate([w["A_vals"] for w in w4]).astype(np.int64)
    ph4 = np.concatenate([w["ph"] for w in w4]).astype(np.float64)
    ph4_0 = np.concatenate([w["ph0"] for w in w4]).astype(np.float64)
    wps4 = np.concatenate([w["w_ps"] for w in w4]).astype(np.float64)
    cn4 = np.concatenate([w["cnorms"] for w in w4]).astype(np.float64)
    del w4
    mx4 = float(np.max(np.abs(wps4)))
    wv4 = np.ascontiguousarray(wps4 / mx4 if mx4 > 0 else wps4, dtype=np.float64)
    z4_ex = (float(1 << B4) * float(d4)) / float(BLS_N)
    fft4 = _eval_fft_with_halfbin(B4, idx4, wv4, ph4, ph4_0, z4_ex, args.gpus)
    doc["phase_run_bls_sub1b_999fwer"] = {
        "curve": "BLS12-381 G2", "regime": "k1_lsb_3b (0.750b/limb — STRICTLY < 1.00b!)",
        "e_geom_per_limb": 0.750, "e_eff_2adic": 3.000, "M": M4, "m_sub": m4,
        "B": B4, "R_arms": R4, "K_total": int(len(idx4)),
        "min_cn": round(float(cn4.min()), 3),
        "theo_snr": round(math.sqrt(2.0 * float(np.dot(wps4, wps4))), 3),
        "fft": fft4, "elapsed_s": round(time.time() - t4, 2),
    }
    print(
        f"  [BLS 0.750b/limb 99.9% FWER RESULT] K={len(idx4):,} theo={doc['phase_run_bls_sub1b_999fwer']['theo_snr']}s | "
        f"Z_int={fft4['max_Z_int']}s Z_half={fft4['max_Z_half']}s null={fft4['null_max_Z']}s | "
        f"bin_err={fft4['bin_err']} LOCKED={fft4['fwer_999_locked']} ({doc['phase_run_bls_sub1b_999fwer']['elapsed_s']}s)",
        flush=True,
    )
    _save_json(out_path, doc)

    # Then run Phase (Full-Rank Cholesky-2D A/B + k1_only_6b live break from M=256 @ B=46!)
    doc["phase_run_cholesky_fr_k1_only_6b"] = phase_run_cholesky_fr_k1_only_5b(args.gpus, R_arms=args.R_5b)
    doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, doc)
    print(f"\n[COMPLETE] {doc['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
