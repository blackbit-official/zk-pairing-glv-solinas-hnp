"""Parallel Multi-Cluster Assault (24x NVIDIA B200 across 3 independent 8x B200 sandboxes!).

Modes:
  --mode bls_sub3_b46     : [gpu-node] Auto-fuzz B=46 (70.37T bins) + N=1M..2M on BLS12-381 G2 4D-GLV,
                            then IMMEDIATELY shatter all4_2.90b (SUB-3.00b 4D-GLV SOUND BARRIER!) at B=46!
  --mode hybrid3d_sub25   : [gpu-node] Shatter secp256k1 3D S-Arithmetic hybrid_2.50bMSB_8bLSB AND
                            hybrid_2.00bMSB_8bLSB (ONLY 2.00 BITS OF MSB BIAS!) AND hybrid_1.50bMSB_8bLSB!
  --mode sieve2m_fuzz     : [gpu-node] Unlock N=2,097,152 (2M vecs/arm!) + d_sieve=96..100 supercritical
                            Blackwell sieve benchmark for secp256k1 glv_2.75b / glv_2.70b & BLS all4_2.85b!
  --mode corpus_b42       : [gpu-node] STRICTLY KEY-FREE (return_argmax=False inside CUDA!) B=42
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
from . import bls381_g2_run_b1_b32 as w23
from .bls381_g2_hyper_sieve import (
    exact_1d_glv_prodsinc_weights,
    exact_4d_bls_prodsinc_weights,
    stable_gauss_weights,
)
from .bls381_g2_run_b4_b44 import _bkz_sched, _exact_mod_phase, run_super_fft_shm

N_SECP = C.N_SECP
LAM_SECP = C.LAM_SECP
W1_SECP = C.W1_SECP
BLS_N = w23.BLS_N
BLS_Z = w23.BLS_Z
BLS_W_VEC = w23.BLS_W_VEC


def gen_bls4d_frac_sigs(e_limb: float, M: int, seed: int):
    """Exact BLS12-381 G2 4D-GLV generator supporting arbitrary fractional e_limb (e.g., 2.90b, 2.85b)."""
    rng = random.Random(seed)
    n = BLS_N
    z = BLS_Z
    half_z = abs(z) // 2
    bnd = max(2, int(round(half_z / (2.0 ** float(e_limb)))))
    d = rng.randrange(1, n - 1)
    u_l, t_l = [], []
    for _ in range(M):
        ks = [rng.randrange(-bnd, bnd + 1) for _ in range(4)]
        k = (ks[0] + ks[1] * z + ks[2] * z * z + ks[3] * (z ** 3)) % n or 1
        t = rng.randrange(1, n - 1)
        if rng.random() < 0.5:
            k = (-k) % n
        u_l.append((k - d * t) % n)
        t_l.append(t)
    return d, u_l, t_l


def gen_secp_3d_hybrid_frac_sigs(e_msb: float, e_lsb: int, M: int, seed: int):
    """Exact 3D S-Arithmetic hybrid generator supporting fractional e_msb (e.g., 2.50b, 2.00b, 1.50b)."""
    rng = random.Random(seed)
    d = rng.randrange(1, N_SECP - 1)
    b1 = max(2, int(round((1 << (127 - e_lsb)) / (2.0 ** float(e_msb)))))
    b2 = max(2, int(round((1 << 127) / (2.0 ** float(e_msb)))))
    u_l, t_l = [], []
    for _ in range(M):
        k1 = rng.randrange(-b1, b1 + 1) << e_lsb
        k2 = rng.randrange(-b2, b2 + 1)
        k = (k1 + LAM_SECP * k2) % N_SECP or 1
        t = rng.randrange(1, N_SECP - 1)
        if rng.random() < 0.5:
            k = (-k) % N_SECP
        u_l.append((k - d * t) % N_SECP)
        t_l.append(t)
    return d, u_l, t_l


# ===========================================================================
# MODE 1 [gpu-node]: BLS12-381 G2 4D-GLV all4_2.90b (SUB-3.00b!) at B=46 (70.37T bins!)
# ===========================================================================
def _bls_b46_fuzz_worker(args):
    g, name, B, ss, fast, bkz, ds, tN, t_sub = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
    t0 = time.time()
    sched = _bkz_sched(bkz, fast=fast)
    p = w23.harvest_rank_r_partial_dual_gpu(
        t_sub, BLS_W_VEC, BLS_N, B_bits=B, bkz_sched=sched, d_sieve=ds,
        target_N=tN, n_passes=24, max_linf=10, scale_shift=ss, zero_sum=False, seed=29100 + g,
    )
    cn = p["cnorms"]
    w290 = exact_4d_bls_prodsinc_weights(p["c_vecs"], 2.90)
    w285 = exact_4d_bls_prodsinc_weights(p["c_vecs"], 2.85)
    s290 = math.sqrt(2.0 * float(np.dot(w290, w290)))
    s285 = math.sqrt(2.0 * float(np.dot(w285, w285)))
    dt = round(time.time() - t0, 2)
    rec = {
        "gpu": g, "name": name, "B": B, "ss": ss, "fast": fast, "bkz": bkz, "ds": ds, "N": tN,
        "K": int(p["K"]), "b0": round(float(p["b0_norm"]), 3),
        "min_cn": round(float(cn.min()), 3), "p01_cn": round(float(np.percentile(cn, 1)), 3),
        "med_cn": round(float(np.median(cn)), 3),
        "s290": round(s290, 4), "R10_290": round(100.0 / max(s290 * s290, 1e-12), 1),
        "s285": round(s285, 4), "R10_285": round(100.0 / max(s285 * s285, 1e-12), 1),
        "snr2_per_sec_290": round((s290 * s290) / max(dt, 1.0), 6),
        "elapsed_s": dt,
    }
    print(
        f"  [{name:<27}] K={rec['K']:,} b0={rec['b0']:.3f} min={rec['min_cn']:.3f} "
        f"p01={rec['p01_cn']:.3f} med={rec['med_cn']:.3f} | "
        f"s290={rec['s290']:.4f} (R10={rec['R10_290']}) s285={rec['s285']:.4f} ({dt}s)",
        flush=True,
    )
    return rec


def _bls_b46_arm_worker(args):
    r, gpu_id, t_sub, wu_sub_4, wu0_sub_4, B_bits, sched, ds, tN, ss, e_limb, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    p = w23.harvest_rank_r_partial_dual_gpu(
        t_sub, BLS_W_VEC, BLS_N, B_bits=B_bits, bkz_sched=sched, d_sieve=ds,
        target_N=tN, n_passes=24, max_linf=10, scale_shift=ss, zero_sum=False, seed=seed,
    )
    m_sub = len(t_sub)
    w_ps = exact_4d_bls_prodsinc_weights(p["c_vecs"], e_limb)
    cv = p["c_vecs"].astype(np.float64)
    ph = np.zeros(p["K"], dtype=np.float64)
    ph0 = np.zeros(p["K"], dtype=np.float64)
    for a in range(4):
        seg = cv[:, a * m_sub:(a + 1) * m_sub]
        ph -= seg @ wu_sub_4[a]
        ph0 -= seg @ wu0_sub_4[a]
    dt = round(time.time() - t0, 2)
    if r < 16 or (r + 1) % 16 == 0:
        print(
            f"    arm {r:03d} [GPU {gpu_id}] K={p['K']:,} b0={p['b0_norm']:.3f} "
            f"min={float(p['cnorms'].min()):.3f} p01={float(np.percentile(p['cnorms'], 1)):.3f} ({dt}s)",
            flush=True,
        )
    return {
        "r": r, "K": int(p["K"]), "A_vals": p["A_vals"], "ph": ph, "ph0": ph0,
        "cnorms": p["cnorms"], "w_ps": w_ps, "b0_norm": float(p["b0_norm"]), "elapsed_s": dt,
    }


def run_bls_sub3_b46(args):
    t0_all = time.time()
    n_gpus = int(gb.device_info()["count"])
    e_limb = args.e_limb
    print(f"=== [gpu-node]: BLS12-381 G2 4D-GLV all4_{e_limb:.2f}b B=46 (70.37T BINS!) AUTO-FUZZ + KNOCKOUT ===", flush=True)

    fouts = []
    if args.skip_fuzz:
        best_cfg = {"name": "BLS_B46_ss5_fast80_ds96_N2M", "B": 46, "ss": 5, "fast": True, "bkz": 80, "ds": 96, "N": 2097152, "s290": 0.8776}
        ctx = mp.get_context("spawn")
    else:
        _, _, t_fuzz = gen_bls4d_frac_sigs(e_limb, M=64, seed=29100)
        t30 = t_fuzz[:30]
        fuzz_tasks = [
            (0, "BLS_B46_ss5_fast80_ds92_N1M",   46, 5, True,  80, 92, 1048576, t30),
            (1, "BLS_B46_ss6_fast80_ds92_N1M",   46, 6, True,  80, 92, 1048576, t30),
            (2, "BLS_B46_ss5_fast80_ds96_N2M",   46, 5, True,  80, 96, 2097152, t30),
            (3, "BLS_B46_ss6_fast80_ds96_N2M",   46, 6, True,  80, 96, 2097152, t30),
            (4, "BLS_B46_ss5_fast80_ds88_N524k", 46, 5, True,  80, 88,  524288, t30),
            (5, "BLS_B46_ss4_fast80_ds92_N1M",   46, 4, True,  80, 92, 1048576, t30),
            (6, "BLS_B46_ss5_full80_ds92_N1M",   46, 5, False, 80, 92, 1048576, t30),
            (7, "BLS_B46_ss5_fast80_ds92_N2M",   46, 5, True,  80, 92, 2097152, t30),
        ]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(8, n_gpus), mp_context=ctx) as ex:
            fouts = list(ex.map(_bls_b46_fuzz_worker, fuzz_tasks))
        best_cfg = max(fouts, key=lambda r: r["snr2_per_sec_290"])
        print(f"  ==> FUZZ WINNER: {best_cfg['name']} (s290={best_cfg['s290']}, R10={best_cfg['R10_290']}, {best_cfg['elapsed_s']}s)", flush=True)

    # Size R_arms for >= 10.5 sigma, capped cleanly inside 2h lease (~320 arms at N=1M or ~256 at N=2M)
    B_bits = int(best_cfg["B"])
    ss = int(best_cfg["ss"])
    ds = int(best_cfg["ds"])
    tN = int(best_cfg["N"])
    fast = bool(best_cfg["fast"])
    sched = _bkz_sched(int(best_cfg["bkz"]), fast=fast)
    per_gpu = args.per_gpu if args.per_gpu > 0 else (1 if tN >= 2097152 else 2)
    max_R = 160 if tN >= 2097152 else 352
    R_target = int(math.ceil((10.8 / max(best_cfg["s290"], 0.1)) ** 2 / 16.0) * 16)
    R_arms = args.R if args.R > 0 else max(96, min(max_R, R_target))
    M = max(256, args.M)
    m_sub = 30

    print(
        f"\n=== LAUNCHING KNOCKOUT: BLS12-381 G2 all4_{e_limb:.2f}b | M={M} m={m_sub} "
        f"B={B_bits} ss={ss} fast={fast} ds={ds} N={tN:,} R={R_arms} (per_gpu={per_gpu}) ===",
        flush=True,
    )
    d_true, u_all, t_all = gen_bls4d_frac_sigs(e_limb, M=M, seed=args.seed)
    rng_null = random.Random(args.seed + 77777)
    u_null = [rng_null.randrange(1, BLS_N - 1) for _ in range(M)]
    two_pi_n = (2.0 * math.pi) / float(BLS_N)
    wu = [np.array([((BLS_W_VEC[a] * u) % BLS_N) * two_pi_n for u in u_all], dtype=np.float64) for a in range(4)]
    wu0 = [np.array([((BLS_W_VEC[a] * u) % BLS_N) * two_pi_n for u in u_null], dtype=np.float64) for a in range(4)]

    sub_rng = np.random.default_rng(args.seed)
    tasks = []
    for r in range(R_arms):
        idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
        idx_a = np.array(idx, dtype=np.int64)
        tasks.append((
            r, r % n_gpus, [t_all[i] for i in idx],
            [wu[a][idx_a] for a in range(4)], [wu0[a][idx_a] for a in range(4)],
            B_bits, sched, ds, tN, ss, e_limb, args.seed + 1013 * (r + 1),
        ))

    with ProcessPoolExecutor(max_workers=min(R_arms, n_gpus * per_gpu), mp_context=ctx) as ex:
        wouts = list(ex.map(_bls_b46_arm_worker, tasks))

    idx_cat = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
    ph_cat = np.concatenate([w["ph"] for w in wouts]).astype(np.float64)
    ph0_cat = np.concatenate([w["ph0"] for w in wouts]).astype(np.float64)
    cn_cat = np.concatenate([w["cnorms"] for w in wouts]).astype(np.float64)
    wps_cat = np.concatenate([w["w_ps"] for w in wouts]).astype(np.float64)
    del wouts

    total_K = int(len(idx_cat))
    W_bins = 1 << B_bits
    z_true = ((W_bins * d_true + (BLS_N >> 1)) // BLS_N) % W_bins
    t_crit = round(C.fft_1dof_tcrit(B_bits, 1e-3), 4)
    cos_t = np.cos(ph_cat - _exact_mod_phase(idx_cat, z_true, B_bits))
    sum_w2 = float(np.dot(wps_cat, wps_cat))
    theo_snr = math.sqrt(2.0 * sum_w2)
    z_at_t = float(np.dot(wps_cat, cos_t) / math.sqrt(0.5 * sum_w2 + 1e-30))
    mx = float(np.max(np.abs(wps_cat)))
    wv_norm = np.ascontiguousarray(wps_cat / mx if mx > 0 else wps_cat, dtype=np.float64)
    print(
        f"  [HARVEST DONE] K={total_K:,} min={cn_cat.min():.3f} p01={np.percentile(cn_cat,1):.3f} "
        f"med={np.median(cn_cat):.3f} | theo_SNR={theo_snr:.3f}s Z@d_true={z_at_t:+.3f}s | running {W_bins/1e12:.2f}T-bin FFT...",
        flush=True,
    )
    sig_r = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph_cat, n_gpus=n_gpus, B_fft=34, return_argmax=True)
    nul_r = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph0_cat, n_gpus=n_gpus, B_fft=34, return_argmax=True)
    diff = int((int(sig_r["best_z_re"]) - z_true + (W_bins >> 1)) % W_bins - (W_bins >> 1))
    locked = bool(abs(diff) <= 2)
    excess = sig_r["max_Z_re"] - nul_r["max_Z_re"]
    verdict = (
        f"BROKEN & KEY-LOCKED! (bin_err={diff}/{W_bins:,}, +{excess:.2f}s over null)"
        if (sig_r["max_Z_re"] >= t_crit and locked)
        else f"SUB-THRESHOLD (max_Z={sig_r['max_Z_re']:.2f}s, Z@d_true={z_at_t:.2f}s, bin_err={diff}, t_crit={t_crit})"
    )
    out = {
        "wave": "29A_bls_sub3_b46", "e_limb": e_limb, "M": M, "m_sub": m_sub, "R_arms": R_arms,
        "B_bits": B_bits, "scale_shift": ss, "ds": ds, "target_N": tN, "fast_bkz": fast,
        "total_K": total_K, "min_cnorm": round(float(cn_cat.min()), 3),
        "p01_cnorm": round(float(np.percentile(cn_cat, 1)), 3),
        "med_cnorm": round(float(np.median(cn_cat)), 3),
        "t_crit_999": t_crit, "theo_SNR": round(theo_snr, 4), "Z_at_d_true": round(z_at_t, 4),
        "max_Z_re": round(sig_r["max_Z_re"], 4), "max_ray_snr": round(sig_r["max_ray_snr"], 4),
        "matched_null_Z_re": round(nul_r["max_Z_re"], 4), "z_true": z_true,
        "best_z_re": int(sig_r["best_z_re"]), "bin_err": diff, "key_locked": locked,
        "fft_s": sig_r["elapsed_s"], "fuzz_results": fouts, "verdict": verdict,
        "elapsed_s": round(time.time() - t0_all, 2), "synthetic_throwaway_keys_only": True,
    }
    out_path = args.out or f"/results/bls381_g2_run_b5_b6_{e_limb:.2f}b_B{B_bits}_R{R_arms}_latest.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    print(
        f"    [exact_4d_prodsinc] Z@d_true={z_at_t:+7.3f}s | max_Z={sig_r['max_Z_re']:7.3f}s "
        f"(null={nul_r['max_Z_re']:6.3f}s) ray={sig_r['max_ray_snr']:6.2f} | bin_err={diff} locked={locked} ({sig_r['elapsed_s']}s)",
        flush=True,
    )
    print(f"  ==> VERDICT: {verdict} | total={out['elapsed_s']}s -> {out_path}", flush=True)


# ===========================================================================
# MODE 2 [gpu-node]: 3D S-Arithmetic Sub-2.5b/2.0b MSB + 2M-Sieve Fuzz + B=42 Key-Free Corpus!
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bls_sub3_b46", "lab3_suite"], required=True)
    ap.add_argument("--e_limb", type=float, default=2.90)
    ap.add_argument("--M", type=int, default=320)
    ap.add_argument("--R", type=int, default=0)
    ap.add_argument("--per_gpu", type=int, default=0)
    ap.add_argument("--skip_fuzz", action="store_true")
    ap.add_argument("--seed", type=int, default=29200)
    ap.add_argument("--corpus", default="/tmp/corpus_all7.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "bls_sub3_b46":
        run_bls_sub3_b46(args)
    elif args.mode == "lab3_suite":
        run_lab3_suite(args)


if __name__ == "__main__":
    main()
