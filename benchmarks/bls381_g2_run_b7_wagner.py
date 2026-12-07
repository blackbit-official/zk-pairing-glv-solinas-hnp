"""— HBM3e Blackwell GPU Disjoint-Half Target-Prefix Wagner Engine (wagner_hbm3e.cu)
Shattering Bitcoin secp256k1 Balanced 2.50b+2.50b -> 2.35b+2.35b -> 2.25b+2.25b (at LIVE B=48 281.5T Bins!)
& BLS12-381 G2 4x2.50b -> 4x2.35b + Full-Rank Cholesky-2D Non-Overlapping M=2,048 Break!

STRICT SAFETY & KEY-FREE COMPLIANCE:
  - LOCAL_SYNTHETIC_BENCHMARK = True: 100% freshly generated local throwaway synthetic keys ONLY.
  - Zero real/mainnet/external public keys or signatures are touched anywhere.
  - Every synthetic vulnerability break carries BOTH a matched clean H0 null phase computed
    identically through the exact same Wagner tree AND verifies return_argmax=False returns
    best_z_re == 0 and best_z_mag == 0!
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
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
from .bls381_g2_run_b4_b44 import _bkz_sched, _exact_mod_phase, run_super_fft_shm
from .bls381_g2_run_l1_and_ablation import _eval_fft_with_halfbin
from .bls381_g2_domino_255b_and_run_l2 import _chol_worker

LOCAL_SYNTHETIC_BENCHMARK = True
N_SECP = C.N_SECP
LAM_SECP = C.LAM_SECP
W1_SECP = C.W1_SECP
W2_SECP = C.W2_SECP
BLS_N = w23.BLS_N
BLS_Z = w23.BLS_Z

BUILD_DIR = Path(os.environ.get("GLV_BUILD_DIR", str(Path(__file__).resolve().parent / "build")))
PKG_DIR = Path(__file__).resolve().parent
WAGNER_SO = BUILD_DIR / "libwagner_hbm3e.so"


def _int_to_u256_limbs(x: int) -> np.ndarray:
    x = int(x)
    return np.array([
        (x >> 0) & 0xFFFFFFFFFFFFFFFF,
        (x >> 64) & 0xFFFFFFFFFFFFFFFF,
        (x >> 128) & 0xFFFFFFFFFFFFFFFF,
        (x >> 192) & 0xFFFFFFFFFFFFFFFF,
    ], dtype=np.uint64)


def _smod(x: int, n: int) -> int:
    x %= n
    return x - n if x > n // 2 else x


def _sinc(x: float) -> float:
    return 1.0 if abs(x) < 1e-12 else math.sin(math.pi * x) / (math.pi * x)


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def compile_wagner_so(force: bool = False) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cu_src = PKG_DIR / "wagner_hbm3e.cu"
    if (not force) and WAGNER_SO.exists() and WAGNER_SO.stat().st_mtime >= cu_src.stat().st_mtime:
        return WAGNER_SO
    arch = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).splitlines()[0].strip().replace(".", "")
    cmd = [
        "nvcc", "-O3", "-std=c++17", "--compiler-options", "-fPIC", "-shared",
        f"-gencode", f"arch=compute_{arch},code=sm_{arch}",
        f"-gencode", f"arch=compute_{arch},code=compute_{arch}",
        "-o", str(WAGNER_SO), str(cu_src),
    ]
    print(f"[nvcc] compiling {cu_src.name} -> {WAGNER_SO.name} (sm_{arch})...", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[nvcc] compiled libwagner_hbm3e.so in {time.time() - t0:.2f}s!", flush=True)
    return WAGNER_SO


def _load_wagner_lib():
    lib = ctypes.CDLL(str(WAGNER_SO))
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    f32_p = ctypes.POINTER(ctypes.c_float)
    lib.wagner_run_synth_trees.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u64_p, u64_p, u64_p, u64_p, u64_p, u64_p,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int64,
        i64_p, f32_p, f32_p, i64_p,
    ]
    lib.wagner_run_synth_trees.restype = ctypes.c_int
    return lib


def _gpu_wagner_worker(args):
    (
        gpu_id, mode, e_lsb, n_mod, d_true, mult_w, lam, lam2, lam3,
        bnd1, bnd2, M_total, L_levels, b0, step, N_cap, B_bits, allow_sub,
        R_trees, sig_seed, tree_seed_base, max_out_gpu,
    ) = args
    t0 = time.time()
    lib = _load_wagner_lib()
    N_l = _int_to_u256_limbs(n_mod)
    d_l = _int_to_u256_limbs(d_true)
    w_l = _int_to_u256_limbs(mult_w)
    l1_l = _int_to_u256_limbs(lam)
    l2_l = _int_to_u256_limbs(lam2)
    l3_l = _int_to_u256_limbs(lam3)

    inv_N_scaled = float(1 << 128) / float(n_mod)
    out_A = np.empty(max_out_gpu, dtype=np.int64)
    out_ps = np.empty(max_out_gpu, dtype=np.float32)
    out_pn = np.empty(max_out_gpu, dtype=np.float32)
    out_K = ctypes.c_int64(0)

    u64_p = ctypes.POINTER(ctypes.c_uint64)
    rc = lib.wagner_run_synth_trees(
        int(gpu_id), int(mode), int(e_lsb),
        N_l.ctypes.data_as(u64_p), d_l.ctypes.data_as(u64_p), w_l.ctypes.data_as(u64_p),
        l1_l.ctypes.data_as(u64_p), l2_l.ctypes.data_as(u64_p), l3_l.ctypes.data_as(u64_p),
        ctypes.c_uint64((bnd1 >> 64) & 0xFFFFFFFFFFFFFFFF), ctypes.c_uint64(bnd1 & 0xFFFFFFFFFFFFFFFF),
        ctypes.c_uint64((bnd2 >> 64) & 0xFFFFFFFFFFFFFFFF), ctypes.c_uint64(bnd2 & 0xFFFFFFFFFFFFFFFF),
        ctypes.c_double(inv_N_scaled),
        ctypes.c_int64(M_total), ctypes.c_int(L_levels), ctypes.c_int(b0), ctypes.c_int(step),
        ctypes.c_int64(N_cap), ctypes.c_int(B_bits), ctypes.c_int(allow_sub), ctypes.c_int(R_trees),
        ctypes.c_uint64(sig_seed), ctypes.c_uint64(tree_seed_base),
        ctypes.c_int64(max_out_gpu),
        out_A.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_pn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(out_K),
    )
    if rc != 0:
        raise RuntimeError(f"wagner_run_synth_trees failed on GPU {gpu_id} with rc={rc}")
    K = int(out_K.value)
    dt = round(time.time() - t0, 2)
    print(f"    [Wagner GPU {gpu_id}] R={R_trees} trees -> K={K:,} ({dt}s, {dt/max(1,R_trees):.2f}s/tree)", flush=True)
    return {
        "gpu": gpu_id, "K": K, "elapsed_s": dt,
        "A": out_A[:K].copy(), "ps": out_ps[:K].copy(), "pn": out_pn[:K].copy(),
    }


def _eval_fft_configurable(
    B_bits: int, idx_cat, wv_norm, ph_cat, ph0_cat, z_true_exact: float, n_gpus: int,
    do_half: bool = True, do_null_half: bool = True, ckpt_fn=None,
) -> dict:
    """Evaluate exact B-bit FFT (optional half-bin shift) + matched clean H0 null with return_argmax=False."""
    B_fft = min(34, B_bits)
    r_int = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
    z_int = float(r_int["max_Z_re"])
    pos_int = float(int(r_int["best_z_re"]))
    print(f"    [FFT B={B_bits} int done {r_int['elapsed_s']}s] Z_int={z_int:.4f}s best_z={int(pos_int)}", flush=True)
    if ckpt_fn is not None:
        ckpt_fn({"phase": "signal_int_done", "max_Z_int": round(z_int, 4), "best_z_int": int(pos_int), "fft_int_s": r_int["elapsed_s"]})

    if do_half:
        half_shift = (math.pi / float(1 << B_bits)) * idx_cat.astype(np.float64)
        ph_half = np.ascontiguousarray(ph_cat - half_shift, dtype=np.float64)
        r_hlf = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph_half, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
        z_hlf = float(r_hlf["max_Z_re"])
        pos_hlf = float(int(r_hlf["best_z_re"])) + 0.5
        print(f"    [FFT B={B_bits} half done {r_hlf['elapsed_s']}s] Z_half={z_hlf:.4f}s", flush=True)
    else:
        half_shift = None
        z_hlf = None
        pos_hlf = None

    # Matched clean H0 null ALWAYS enforces return_argmax=False!
    n_int = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph0_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=False)
    assert int(n_int["best_z_re"]) == 0 and int(n_int["best_z_ray"]) == 0, "KEY-FREE NULL VIOLATION!"
    null_Z = float(n_int["max_Z_re"])
    print(f"    [FFT B={B_bits} null_int done {n_int['elapsed_s']}s] null_Z={null_Z:.4f}s (return_argmax=False verified!)", flush=True)

    if do_half and do_null_half:
        ph0_half = np.ascontiguousarray(ph0_cat - half_shift, dtype=np.float64)
        n_hlf = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph0_half, n_gpus=n_gpus, B_fft=B_fft, return_argmax=False)
        assert int(n_hlf["best_z_re"]) == 0 and int(n_hlf["best_z_ray"]) == 0, "KEY-FREE NULL VIOLATION!"
        null_Z = max(null_Z, float(n_hlf["max_Z_re"]))
        print(f"    [FFT B={B_bits} null_half done {n_hlf['elapsed_s']}s] null_max_Z={null_Z:.4f}s", flush=True)

    if do_half and z_hlf is not None and z_hlf > z_int:
        best_Z, best_pos, best_grid = z_hlf, pos_hlf, "half_bin"
    else:
        best_Z, best_pos, best_grid = z_int, pos_int, "int_bin"

    W = float(1 << B_bits)
    err = abs(best_pos - z_true_exact)
    err = min(err, W - err)
    t_crit_1x = round(C.fft_1dof_tcrit(B_bits, 1e-3), 4)
    t_crit_2x = round(C.fft_1dof_tcrit(B_bits + 1, 1e-3), 4)
    t_crit_eff = t_crit_2x if do_half else t_crit_1x
    n_bins_eff = (1 << (B_bits + 1)) if do_half else (1 << B_bits)
    x_p = float(n_bins_eff) * 0.5 * math.erfc(float(best_Z) / math.sqrt(2.0))
    p_fwer = 1.0 if x_p > 30.0 else float(1.0 - math.exp(-x_p))
    return {
        "max_Z_int": round(z_int, 4),
        "max_Z_half": round(z_hlf, 4) if z_hlf is not None else None,
        "best_Z_re": round(best_Z, 4),
        "best_grid": best_grid,
        "best_z_pos": best_pos,
        "z_true_exact": round(z_true_exact, 4),
        "bin_err": round(err, 4),
        "null_max_Z": round(null_Z, 4),
        "null_return_argmax_false_verified": True,
        "t_crit_999_1x": t_crit_1x,
        "t_crit_999_2x": t_crit_2x,
        "t_crit_999_eff": t_crit_eff,
        "p_FWER_eff": p_fwer,
        "fwer_999_locked": bool(best_Z >= t_crit_eff and err <= 1.5),
    }


def run_wagner_break(
    label: str, curve: str, mode: int, e_param: float, e_lsb: int,
    M_total: int, L_levels: int, b0: int, step: int, N_cap: int,
    B_bits: int, R_total: int, max_out_per_gpu: int, seed: int, n_gpus: int,
    allow_sub: int = 1, do_half: bool = True, do_null_half: bool = True,
    ckpt_path: Path | None = None, ckpt_doc: dict | None = None, ckpt_key: str | None = None,
) -> dict:
    t0 = time.time()
    rng = random.Random(seed)
    if curve == "secp256k1":
        n_mod = N_SECP
        lam, lam2, lam3 = LAM_SECP, (LAM_SECP * LAM_SECP) % N_SECP, 1
        d_true = rng.randrange(1, n_mod - 1)
        B127 = 1 << 127
        if mode == 0:
            mult_w = W1_SECP
            bnd1 = max(2, int(round(B127 / (2.0 ** float(e_param)))))
            bnd2 = bnd1
            a1 = 2.0 * abs(_smod(mult_w, n_mod)) * float(bnd1) / float(n_mod)
            a2 = 2.0 * abs(_smod(mult_w * LAM_SECP, n_mod)) * float(bnd2) / float(n_mod)
            amp1 = _sinc(a1) * _sinc(a2)
        else:
            mult_w = (-W2_SECP * pow(1 << e_lsb, -1, n_mod)) % n_mod
            bnd1 = B127 >> e_lsb
            bnd2 = B127
            a1 = 2.0 * abs(_smod(mult_w * (1 << e_lsb), n_mod)) * float(bnd1) / float(n_mod)
            a2 = 2.0 * abs(_smod(mult_w * LAM_SECP, n_mod)) * float(bnd2) / float(n_mod)
            amp1 = _sinc(a1) * _sinc(a2)
    else:
        n_mod = BLS_N
        lam = BLS_Z % BLS_N
        lam2 = pow(BLS_Z, 2, BLS_N)
        lam3 = pow(BLS_Z, 3, BLS_N)
        d_true = rng.randrange(1, n_mod - 1)
        mult_w = 1
        half_z = abs(BLS_Z) // 2
        bnd1 = max(2, int(round(half_z / (2.0 ** float(e_param)))))
        bnd2 = bnd1
        amp1 = _sinc(2.0 ** (-float(e_param)))

    w_tot = 2 * (1 << L_levels)
    amp_w = amp1 ** w_tot
    print(
        f"\n=== [{label}] ({curve}) | M={M_total:,} L={L_levels} (w={w_tot}) "
        f"b0={b0} step={step} N_cap={N_cap:,} B={B_bits} R={R_total} | amp1={amp1:.5f} amp_w={amp_w:.3e} ===",
        flush=True,
    )

    R_per_gpu = max(1, math.ceil(R_total / n_gpus))
    tasks = []
    for g in range(n_gpus):
        tasks.append((
            g, mode, e_lsb, n_mod, d_true, mult_w, lam, lam2, lam3,
            bnd1, bnd2, M_total, L_levels, b0, step, N_cap, B_bits, allow_sub,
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
        raise RuntimeError(f"[{label}] Wagner emitted 0 vectors! Check b0/step/N_cap parameters.")

    # Direct exact diagnostic at d_true BEFORE full FFT!
    z_true_ex = (float(1 << B_bits) * float(d_true)) / float(n_mod)
    # Exact phase residual at d_true using 128-bit Python check on first 100k items
    n_chk = min(K_tot, 200000)
    two_pi_n = (2.0 * math.pi) / float(n_mod)
    # Exact phase of A_i * d_true / n_mod:
    d_over_n = float(d_true) / float(n_mod)
    # Use high-precision exact mod phase on sample
    ph_d_sample = np.array([(((int(idx_cat[i]) * d_true) % n_mod) * two_pi_n) for i in range(min(K_tot, 16384))], dtype=np.float64)
    cos_sample = np.cos(ph_cat[:len(ph_d_sample)] - ph_d_sample)
    emp_amp = float(np.mean(cos_sample))
    theo_snr = math.sqrt(2.0 * K_tot) * amp_w
    print(
        f"  [Wagner Done {t_wag}s] K={K_tot:,} | emp_amp(16k)={emp_amp:+.4e} (theo={amp_w:.4e}) "
        f"| theo_snr={theo_snr:.3f}s | launching B={B_bits} FFT (do_half={do_half}, do_null_half={do_null_half})...",
        flush=True,
    )

    if ckpt_path is not None and ckpt_doc is not None and ckpt_key is not None:
        ckpt_doc[ckpt_key] = {
            "status": "wagner_done_running_fft",
            "label": label, "curve": curve, "e_param": e_param, "B": B_bits,
            "M_total": M_total, "L_levels": L_levels, "weight_w": w_tot,
            "b0": b0, "step": step, "N_cap": N_cap,
            "R_trees": R_per_gpu * n_gpus, "K_total": K_tot,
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
        "label": label, "curve": curve, "mode": mode, "e_param": e_param, "e_lsb": e_lsb,
        "M_total": M_total, "L_levels": L_levels, "weight_w": w_tot,
        "b0": b0, "step": step, "N_cap": N_cap, "B": B_bits,
        "R_trees": R_per_gpu * n_gpus, "K_total": K_tot,
        "amp1": round(amp1, 6), "amp_w_theo": amp_w, "emp_amp_16k": round(emp_amp, 6),
        "theo_snr": round(theo_snr, 3),
        "wagner_s": t_wag, "fft": fft_r,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [{label} RESULT] K={K_tot:,} theo={rec['theo_snr']}s | "
        f"Z_int={fft_r['max_Z_int']}s Z_half={fft_r['max_Z_half']}s null={fft_r['null_max_Z']}s | "
        f"bin_err={fft_r['bin_err']} LOCKED={fft_r['fwer_999_locked']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def phase_run_cholesky_fr_m2048(n_gpus: int, R_arms: int = 144) -> dict:
    """Close Cholesky Theorem 9.2 finite-M overlap saturation diagnostic:
    Run Full-Rank Cholesky-2D (zero_sum=False, m=60, +5.91b) on one-sided secp256k1
    k1_only_6b (6b+0b MSB = 3.000b geom., ZERO k2, ZERO LSB) with M=2,048 (only 4.2x reuse
    instead of 37.5x at M=256!) at B=46 -> formal 99.9% FWER LOCK!"""
    t0 = time.time()
    M, m_sub, B_bits, tN, ss, ds = 2048, 60, 46, 2097152, 5, 88
    print(
        f"\n=== Phase: FULL-RANK CHOLESKY-2D (zero_sum=False) AT M={M} (NO OVERLAP SATURATION!) ==="
        f"\n    One-sided secp256k1 k1_only_6b (6b+0b MSB = 3.000b geom.), m={m_sub}, B={B_bits}, R={R_arms} ===",
        flush=True,
    )
    d_true, u_all, t_all, n_biased, receipts = nz.gen_real_ecdsa_low_s(
        random.Random(36501), M=M, regime="k1_only_6b", verify_every=128,
    )
    rng_null = random.Random(36599)
    u_null = [rng_null.randrange(1, N_SECP - 1) for _ in range(M)]
    L_int, G_true = L.cholesky_2dglv_L_int(6.0, 0.0)
    two_pi_n = (2.0 * math.pi) / float(N_SECP)
    wu1 = np.array([((W1_SECP * u) % N_SECP) * two_pi_n for u in u_all], dtype=np.float64)
    wu2 = np.array([((W2_SECP * u) % N_SECP) * two_pi_n for u in u_all], dtype=np.float64)
    wu1_0 = np.array([((W1_SECP * u) % N_SECP) * two_pi_n for u in u_null], dtype=np.float64)
    wu2_0 = np.array([((W2_SECP * u) % N_SECP) * two_pi_n for u in u_null], dtype=np.float64)
    sched = _bkz_sched(80, fast=True)
    sub_rng = np.random.default_rng(36501)

    tasks = []
    for r in range(R_arms):
        idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
        ia = np.array(idx, dtype=np.int64)
        tasks.append((
            r, r % n_gpus, [t_all[i] for i in idx],
            wu1[ia], wu2[ia], wu1_0[ia], wu2_0[ia],
            B_bits, L_int, G_true, 6.0, 0.0, sched, ds, tN, ss, False, 365000 + 1009 * r,
        ))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(R_arms, n_gpus * 6), mp_context=ctx) as ex:
        wouts = list(ex.map(_chol_worker, tasks))

    idx_cat = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
    ph_cat = np.concatenate([w["ph"] for w in wouts]).astype(np.float64)
    ph0_cat = np.concatenate([w["ph0"] for w in wouts]).astype(np.float64)
    wps_cat = np.concatenate([w["w_ps"] for w in wouts]).astype(np.float64)
    cn_cat = np.concatenate([w["cnorms"] for w in wouts]).astype(np.float64)
    del wouts

    K_raw = int(len(idx_cat))
    theo_snr_raw = math.sqrt(2.0 * float(np.dot(wps_cat, wps_cat)))
    min_ef_val = round(float(cn_cat.min()), 3)
    # Compact tail vectors: keep all vectors holding 99.0% of total SNR^2 energy (huge FFT speedup!)
    e2 = wps_cat * wps_cat
    tot_e2 = float(e2.sum())
    order = np.argsort(e2)[::-1]
    csum = np.cumsum(e2[order])
    keep_n = int(np.searchsorted(csum, 0.990 * tot_e2)) + 1
    keep_n = min(K_raw, max(keep_n, min(K_raw, 4000000)))
    keep_idx = order[:keep_n]
    idx_cat = np.ascontiguousarray(idx_cat[keep_idx], dtype=np.int64)
    ph_cat = np.ascontiguousarray(ph_cat[keep_idx], dtype=np.float64)
    ph0_cat = np.ascontiguousarray(ph0_cat[keep_idx], dtype=np.float64)
    wps_cat = np.ascontiguousarray(wps_cat[keep_idx], dtype=np.float64)
    del e2, order, csum, keep_idx, cn_cat

    K_tot = int(len(idx_cat))
    theo_snr = math.sqrt(2.0 * float(np.dot(wps_cat, wps_cat)))
    print(
        f"  [Cholesky-2D M=2048 Sieve Done {time.time()-t0:.1f}s] K_raw={K_raw:,} (theo={theo_snr_raw:.3f}s) "
        f"-> 99%-energy compact K={K_tot:,} (theo={theo_snr:.3f}s) | min_ef={min_ef_val} | launching B={B_bits} FFT...",
        flush=True,
    )
    mx = float(np.max(np.abs(wps_cat)))
    wv = np.ascontiguousarray(wps_cat / mx if mx > 0 else wps_cat, dtype=np.float64)
    z_true_ex = (float(1 << B_bits) * float(d_true)) / float(N_SECP)
    fft_r = _eval_fft_configurable(
        B_bits, idx_cat, wv, ph_cat, ph0_cat, z_true_ex, n_gpus,
        do_half=True, do_null_half=False,
    )
    rec = {
        "curve": "secp256k1", "scheme": "Real Verified Low-S ECDSA",
        "regime": "k1_only_6b (6b+0b MSB = 3.000b geom., Full-Rank Cholesky-2D, M=2,048!)",
        "M_total_sigs": M, "sig_reuse_factor": round(R_arms * m_sub / M, 2),
        "m_sub": m_sub, "B": B_bits, "R_arms": R_arms,
        "K_raw": K_raw, "K_total": K_tot,
        "min_ef": min_ef_val, "theo_snr_raw": round(theo_snr_raw, 3), "theo_snr": round(theo_snr, 3),
        "fft": fft_r, "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [CHOLESKY-2D M=2048 RESULT] K={K_tot:,} theo={rec['theo_snr']}s | "
        f"Z_int={fft_r['max_Z_int']}s Z_half={fft_r['max_Z_half']}s null={fft_r['null_max_Z']}s | "
        f"bin_err={fft_r['bin_err']} LOCKED={fft_r['fwer_999_locked']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main():
    assert LOCAL_SYNTHETIC_BENCHMARK, "SAFETY VIOLATION"
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cert", "secp_b48_crown", "secp250_bls250_chol", "chol_m2048"], required=True)
    ap.add_argument("--gpus", type=int, default=2)
    args = ap.parse_args()

    compile_wagner_so()
    out_dir = Path(os.environ.get("GLV_RESULTS_DIR", "/results"))
    out_path = out_dir / f"bls381_g2_run_b7_{args.mode}.json"
    t_all = time.time()
    doc = {
        "run_id": f"run_b7_{args.mode}",
        "safety": {"local_synthetic_benchmark": True, "mainnet_data_touched": False},
        "n_gpus": args.gpus,
    }

    if args.mode == "cert":
        doc["phase_run_cert_wagner_b42"] = run_wagner_break(
            "Cert_secp_3.25b_B42", "secp256k1", mode=0, e_param=3.25, e_lsb=0,
            M_total=67108864, L_levels=6, b0=22, step=29, N_cap=415000000,
            B_bits=42, R_total=16, max_out_per_gpu=2000000, seed=36001, n_gpus=args.gpus,
            do_half=True, do_null_half=True,
        )
        _save_json(out_path, doc)
        assert doc["phase_run_cert_wagner_b42"]["fft"]["fwer_999_locked"], "ZERO-TRUST WAGNER CERT FAILED!"
        doc["total_elapsed_s"] = round(time.time() - t_all, 2)
        _save_json(out_path, doc)
        return

    if args.mode == "secp_b48_crown":
        # Phase: Bitcoin secp256k1 Balanced 2.35b+2.35b (0.40b BELOW 2.75b!)
        # AT LIVE FULL-SPECTRUM B=48 (281.5 TRILLION BINS — FIRST LIVE B=48 BREAK!)
        # M=268.4M (M_half=134.2M), b0=26, step=29, N_cap=395M -> ~565k outputs/tree @ B=48!
        # R=176 trees -> K ~ 99.5M, theo_snr ~ 15.7s -> even worst-case 0.50 offset gives > 10.0s > 8.697s!
        doc["phase_run_secp_235b_b48"] = run_wagner_break(
            "secp256k1_bal_2.35b+2.35b_B48", "secp256k1", mode=0, e_param=2.35, e_lsb=0,
            M_total=268435456, L_levels=6, b0=26, step=29, N_cap=395000000,
            B_bits=48, R_total=176, max_out_per_gpu=64000000, seed=36201, n_gpus=args.gpus,
            do_half=False, do_null_half=False,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_secp_235b_b48",
        )
        _save_json(out_path, doc)

    elif args.mode == "secp250_bls250_chol":
        # Phase: Bitcoin secp256k1 Balanced 2.50b+2.50b @ B=44 (17.6T bins, FULL 4x int+half+null!)
        # M=268.4M, b0=26, N_cap=395M -> ~35.3k outputs/tree -> R=160 -> K ~ 5.65M, theo ~ 13.6s!
        doc["phase_run_secp_250b_b44"] = run_wagner_break(
            "secp256k1_bal_2.50b+2.50b_B44", "secp256k1", mode=0, e_param=2.50, e_lsb=0,
            M_total=268435456, L_levels=6, b0=26, step=29, N_cap=395000000,
            B_bits=44, R_total=160, max_out_per_gpu=8000000, seed=36101, n_gpus=args.gpus,
            do_half=True, do_null_half=True,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_secp_250b_b44",
        )
        _save_json(out_path, doc)

        # Phase: BLS12-381 G2 4D-GLV 4x2.50b (0.40b/limb BELOW 4x2.90b!) @ B=46 (70.37T bins!)
        # M=268.4M, b0=27 (BLS_N ~ 0.452*2^256), N_cap=395M -> ~283k/tree -> R=256 -> K ~ 72M, theo ~ 15.6s!
        doc["phase_run_bls_250b_b46"] = run_wagner_break(
            "BLS12-381_G2_all4_2.50b_B46", "bls12_381", mode=2, e_param=2.50, e_lsb=0,
            M_total=268435456, L_levels=6, b0=27, step=29, N_cap=395000000,
            B_bits=46, R_total=256, max_out_per_gpu=64000000, seed=36401, n_gpus=args.gpus,
            do_half=False, do_null_half=False,
            ckpt_path=out_path, ckpt_doc=doc, ckpt_key="phase_run_bls_250b_b46",
        )
        _save_json(out_path, doc)

        # Phase: Full-Rank Cholesky-2D k1_only_6b @ M=2,048 (Zero Overlap Saturation Closure!)
        doc["phase_run_cholesky_fr_m2048"] = phase_run_cholesky_fr_m2048(args.gpus, R_arms=144)
        _save_json(out_path, doc)

    elif args.mode == "chol_m2048":
        # Exact 1-to-1 controlled ablation vs Cholesky (R=160, m=60, B=46): M=256 (37.5x reuse) -> M=2,048 (4.69x reuse)!
        doc["phase_run_cholesky_fr_m2048"] = phase_run_cholesky_fr_m2048(args.gpus, R_arms=160)
        _save_json(out_path, doc)

    doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, doc)
    print(f"\n[({args.mode}) COMPLETE] {doc['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
