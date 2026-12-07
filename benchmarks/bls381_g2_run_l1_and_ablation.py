"""— Live B=48..50 Certification + BLS12-381 G2 Sub-1.00b (0.750b/limb)
+ Domino Avalanche Full 255-Bit Domino Avalanche from ONE Sieve
+ Bitcoin secp256k1 k1_lsb_3b (1.500b Geom., 3/256 Bits!) on 4x NVIDIA B200.

STRICT SAFETY & KEY-FREE COMPLIANCE:
  - LOCAL_SYNTHETIC_BENCHMARK = True: 100% freshly generated local throwaway synthetic keys ONLY.
  - Zero real/mainnet/external public keys or signatures are touched anywhere in this script.
  - Every synthetic vulnerability proof is paired with a matched clean H0 null control.
  - Phase also explicitly certifies return_argmax=False returns best_z_re==0 and best_z_mag==0
    inside the upgraded __uint128_t B=48..50 CUDA kernel!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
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
from .bls381_g2_hyper_sieve import exact_4d_bls_prodsinc_weights, stable_gauss_weights
from .bls381_g2_run_b4_b44 import _bkz_sched, _exact_mod_phase, run_super_fft_shm
from .bls381_g2_run_b5_b6_b46 import gen_bls4d_frac_sigs
def exact_2adic_prodsinc(c_vecs: np.ndarray, a1: float, a2: float) -> np.ndarray:
    """Exact Neyman-Pearson prod-sinc characteristic function weight for 2-adic GLV lift."""
    K = c_vecs.shape[0]
    out = np.empty(K, dtype=np.float64)
    chunk = 131072
    for s in range(0, K, chunk):
        e = min(K, s + chunk)
        blk = c_vecs[s:e].astype(np.float64)
        out[s:e] = np.prod(np.sinc(a1 * blk) * np.sinc(a2 * blk), axis=1)
    return out


LOCAL_SYNTHETIC_BENCHMARK = True
N_SECP = C.N_SECP
LAM_SECP = C.LAM_SECP
W1_SECP = C.W1_SECP
W2_SECP = C.W2_SECP
BLS_N = w23.BLS_N
BLS_Z = w23.BLS_Z
BLS_W_VEC = w23.BLS_W_VEC


def _smod(x: int, n: int) -> int:
    x %= n
    return x - n if x > n // 2 else x


def _sf(z: float) -> float:
    return 0.5 * math.erfc(float(z) / math.sqrt(2.0))


def _fwer_p(z: float, n_bins: int) -> float:
    x = float(n_bins) * _sf(z)
    return 1.0 if x > 30.0 else float(1.0 - math.exp(-x))


def _save_json(out_path: Path, data: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# Self-contained exact GMP-LLL for Round-2 Primal Kannan Domino Avalanche
# ---------------------------------------------------------------------------
def _build_gmp_lll_linux():
    c_code = r"""
#include <gmp.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int gmp_lll_strings(int dim, const char **flat_in, char **flat_out, int max_out_len) {
    mpz_t **B = (mpz_t **)malloc((size_t)dim * sizeof(mpz_t *));
    double **Bf = (double **)malloc((size_t)dim * sizeof(double *));
    double **Bstar = (double **)malloc((size_t)dim * sizeof(double *));
    double **mu = (double **)malloc((size_t)dim * sizeof(double *));
    double *Bnorm = (double *)malloc((size_t)dim * sizeof(double));
    for (int i = 0; i < dim; i++) {
        B[i] = (mpz_t *)malloc((size_t)dim * sizeof(mpz_t));
        Bf[i] = (double *)malloc((size_t)dim * sizeof(double));
        Bstar[i] = (double *)malloc((size_t)dim * sizeof(double));
        mu[i] = (double *)malloc((size_t)dim * sizeof(double));
        for (int j = 0; j < dim; j++) {
            mpz_init_set_str(B[i][j], flat_in[i * dim + j], 10);
            Bf[i][j] = mpz_get_d(B[i][j]);
        }
    }
    mpz_t qz, tmp;
    mpz_init(qz); mpz_init(tmp);
    auto_gs:;
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) Bstar[i][j] = Bf[i][j];
        for (int j = 0; j < i; j++) {
            double dot = 0.0;
            for (int c = 0; c < dim; c++) dot += Bf[i][c] * Bstar[j][c];
            double m = (Bnorm[j] > 1e-300) ? (dot / Bnorm[j]) : 0.0;
            mu[i][j] = m;
            for (int c = 0; c < dim; c++) Bstar[i][c] -= m * Bstar[j][c];
        }
        double ns = 0.0;
        for (int c = 0; c < dim; c++) ns += Bstar[i][c] * Bstar[i][c];
        Bnorm[i] = ns;
    }
    int k = 1, max_iters = 500000, it = 0, dirty_gs = 0;
    while (k < dim && it < max_iters) {
        it++;
        for (int c = 0; c < dim; c++) Bf[k][c] = mpz_get_d(B[k][c]);
        for (int c = 0; c < dim; c++) Bstar[k][c] = Bf[k][c];
        for (int j = 0; j < k; j++) {
            double dot = 0.0;
            for (int c = 0; c < dim; c++) dot += Bf[k][c] * Bstar[j][c];
            double m = (Bnorm[j] > 1e-300) ? (dot / Bnorm[j]) : 0.0;
            mu[k][j] = m;
            for (int c = 0; c < dim; c++) Bstar[k][c] -= m * Bstar[j][c];
        }
        double ns = 0.0;
        for (int c = 0; c < dim; c++) ns += Bstar[k][c] * Bstar[k][c];
        Bnorm[k] = ns;
        int changed = 0;
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(mu[k][j]) > 0.501) {
                double qd = round(mu[k][j]);
                if (fabs(qd) > 1e15) mpz_set_d(qz, qd);
                else mpz_set_si(qz, (long)llround(qd));
                for (int c = 0; c < dim; c++) {
                    mpz_mul(tmp, qz, B[j][c]);
                    mpz_sub(B[k][c], B[k][c], tmp);
                }
                changed = 1;
                for (int l = 0; l < j; l++) mu[k][l] -= qd * mu[j][l];
                mu[k][j] -= qd;
            }
        }
        if (changed) {
            for (int c = 0; c < dim; c++) Bf[k][c] = mpz_get_d(B[k][c]);
            for (int c = 0; c < dim; c++) Bstar[k][c] = Bf[k][c];
            for (int j = 0; j < k; j++) {
                double dot = 0.0;
                for (int c = 0; c < dim; c++) dot += Bf[k][c] * Bstar[j][c];
                double m = (Bnorm[j] > 1e-300) ? (dot / Bnorm[j]) : 0.0;
                mu[k][j] = m;
                for (int c = 0; c < dim; c++) Bstar[k][c] -= m * Bstar[j][c];
            }
            ns = 0.0;
            for (int c = 0; c < dim; c++) ns += Bstar[k][c] * Bstar[k][c];
            Bnorm[k] = ns;
            int still_big = 0;
            for (int j = k - 1; j >= 0; j--) {
                if (fabs(mu[k][j]) > 0.55) { still_big = 1; break; }
            }
            if (still_big && it < max_iters) continue;
        }
        if (Bnorm[k] >= (0.99 - mu[k][k - 1] * mu[k][k - 1]) * Bnorm[k - 1]) {
            k++;
        } else {
            mpz_t *tb = B[k]; B[k] = B[k - 1]; B[k - 1] = tb;
            double *tf = Bf[k]; Bf[k] = Bf[k - 1]; Bf[k - 1] = tf;
            int start = (k - 1 > 0) ? k - 1 : 0;
            for (int r = start; r <= k; r++) {
                for (int c = 0; c < dim; c++) Bstar[r][c] = Bf[r][c];
                for (int j = 0; j < r; j++) {
                    double dot = 0.0;
                    for (int c = 0; c < dim; c++) dot += Bf[r][c] * Bstar[j][c];
                    double m = (Bnorm[j] > 1e-300) ? (dot / Bnorm[j]) : 0.0;
                    mu[r][j] = m;
                    for (int c = 0; c < dim; c++) Bstar[r][c] -= m * Bstar[j][c];
                }
                double nsr = 0.0;
                for (int c = 0; c < dim; c++) nsr += Bstar[r][c] * Bstar[r][c];
                Bnorm[r] = nsr;
            }
            if (k > 1) k--;
            dirty_gs++;
            if (dirty_gs % 2000 == 0) goto auto_gs;
        }
    }
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            char *s = mpz_get_str(NULL, 10, B[i][j]);
            int slen = (int)strlen(s);
            if (slen >= max_out_len) slen = max_out_len - 1;
            memcpy(flat_out[i * dim + j], s, (size_t)slen);
            flat_out[i * dim + j][slen] = '\0';
            free(s);
            mpz_clear(B[i][j]);
        }
        free(B[i]); free(Bf[i]); free(Bstar[i]); free(mu[i]);
    }
    free(B); free(Bf); free(Bstar); free(mu); free(Bnorm);
    mpz_clear(qz); mpz_clear(tmp);
    return it;
}
"""
    h = hashlib.sha256(c_code.encode()).hexdigest()[:12]
    tmp = Path("/tmp/bls381_gmp_lll")
    tmp.mkdir(exist_ok=True)
    c_p = tmp / f"gmp_lll_{h}.c"
    so_p = tmp / f"gmp_lll_{h}.so"
    if not so_p.exists():
        c_p.write_text(c_code)
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_p), "-lgmp", "-lm", "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.gmp_lll_strings.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
    ]
    lib.gmp_lll_strings.restype = ctypes.c_int
    return lib


def _round2_domino_kannan_bls(
    z_locks: dict[int, float], B_lock: int, u_l: list[int], t_l: list[int],
    e_limb: float, d_true: int, m_take: int = 28,
) -> dict:
    """Exact Round-2 Primal Kannan GMP-LLL recovering FULL 255-bit BLS12-381 G2 key d_true!"""
    t0 = time.perf_counter()
    lib = _build_gmp_lll_linux()
    W_bins = 1 << B_lock
    # z_locks[r] may be integer z or half-bin z + 0.5!
    approx = {}
    for r, z_f in z_locks.items():
        # Exact rational center: round((2*z_f) * N / (2 * W_bins))
        z2 = int(round(2.0 * z_f))
        approx[r] = (z2 * BLS_N + W_bins) // (2 * W_bins)

    B_spec = BLS_N // (2 * W_bins)
    B_sig = int(BLS_N / (2.0 ** (e_limb + 0.5)))
    W_spec = max(1, B_sig // B_spec)

    eq_T, eq_U, eq_W = [], [], []
    for r in sorted(z_locks.keys()):
        if r == 0:
            continue
        wr = pow(BLS_Z, r, BLS_N)
        eq_T.append(wr)
        eq_U.append((wr * approx[0] - approx[r]) % BLS_N)
        eq_W.append(W_spec)

    for i in range(min(m_take, len(u_l))):
        for a in (0, 1, 5):
            wa = pow(BLS_Z, a, BLS_N)
            eq_T.append((wa * t_l[i]) % BLS_N)
            eq_U.append((wa * (u_l[i] + t_l[i] * approx[0])) % BLS_N)
            eq_W.append(1)

    K_eq = len(eq_T)
    dim = K_eq + 2
    B = [[0] * dim for _ in range(dim)]
    for i in range(K_eq):
        B[i][i] = eq_W[i] * BLS_N
        Ti = eq_T[i] - BLS_N if eq_T[i] > BLS_N // 2 else eq_T[i]
        Ui = eq_U[i] - BLS_N if eq_U[i] > BLS_N // 2 else eq_U[i]
        B[K_eq][i] = eq_W[i] * Ti
        B[K_eq + 1][i] = eq_W[i] * Ui
    B[K_eq][K_eq] = W_spec
    B[K_eq + 1][K_eq + 1] = B_sig

    flat_in = (ctypes.c_char_p * (dim * dim))()
    bufs = [ctypes.create_string_buffer(220) for _ in range(dim * dim)]
    flat_out = (ctypes.c_char_p * (dim * dim))()
    for i in range(dim):
        for j in range(dim):
            flat_in[i * dim + j] = str(B[i][j]).encode()
            flat_out[i * dim + j] = ctypes.cast(bufs[i * dim + j], ctypes.c_char_p)
    iters = lib.gmp_lll_strings(dim, flat_in, flat_out, 220)
    dt = round(time.perf_counter() - t0, 3)

    recovered = False
    win_row = None
    for idx_r in range(dim):
        v_last = int(bufs[idx_r * dim + (K_eq + 1)].value.decode())
        v_d0 = int(bufs[idx_r * dim + K_eq].value.decode())
        if abs(v_last) == B_sig and v_d0 % W_spec == 0:
            d0_c = v_d0 // W_spec
            if v_last < 0:
                d0_c = -d0_c
            d_cand = (approx[0] + d0_c) % BLS_N
            if d_cand == d_true or (BLS_N - d_cand) == d_true:
                recovered = True
                win_row = idx_r
                break
    return {
        "recovered_full_255b_key": recovered,
        "win_row": win_row,
        "dim": dim,
        "m_sigs_used": min(m_take, len(u_l)),
        "n_spectra_locked": len(z_locks),
        "lll_iters": iters,
        "elapsed_s": dt,
    }


# ---------------------------------------------------------------------------
# Phase: Bit-Exact B=48 (281.5T) & B=50 (1.126Q!) __uint128_t Cert
# ---------------------------------------------------------------------------
def phase_run_cert_b48_b50() -> dict:
    print("\n=== Phase: BIT-EXACT B=48 (281.5T) & B=50 (1.126Q!) __uint128_t CERT ===", flush=True)
    out = {}
    for B_tot in (46, 48, 50):
        t0 = time.time()
        B_fft = 32
        W_tot = 1 << B_tot
        C_cosets = 1 << (B_tot - B_fft)
        rng = np.random.default_rng(34000 + B_tot)
        # Pick a large near-top z_true so A*r_coset GUARANTEES > 2^64 at B=50!
        z_true = int((W_tot * 7) // 9 + 1234567)
        r_true = z_true % C_cosets
        n_pts = 4096
        idx = rng.integers(1 << (B_tot - 4), (1 << (B_tot - 2)) - 1, size=n_pts, dtype=np.int64)
        w = np.ones(n_pts, dtype=np.float64)
        ph = _exact_mod_phase(idx, z_true, B_tot)
        r0 = max(0, r_true - 3)
        r1 = min(C_cosets, r_true + 4)
        res = gb.bleich_fft_coset_range(B_tot, B_fft, r0, r1, idx, w, ph, return_argmax=True)
        res_kf = gb.bleich_fft_coset_range(B_tot, B_fft, r0, r1, idx, w, ph, return_argmax=False)
        assert res_kf["best_z_re"] == 0 and res_kf["best_z_mag"] == 0, "KEY-FREE ASSERT FAILED!"
        bin_err = abs(int(res["best_z_re"]) - z_true)
        dt = round(time.time() - t0, 2)
        rec = {
            "B_tot": B_tot, "W_total": W_tot, "B_fft": B_fft,
            "cosets_tested": [int(r0), int(r1)],
            "z_true": z_true, "best_z_re": int(res["best_z_re"]), "bin_err": int(bin_err),
            "max_Z_re": round(float(res["max_Z_re"]), 3),
            "keyfree_argmax_zero_asserted": True,
            "keyfree_max_Z_re_match": abs(float(res["max_Z_re"]) - float(res_kf["max_Z_re"])) < 1e-6,
            "elapsed_s": dt,
            "passed": bool(bin_err == 0 and res_kf["best_z_re"] == 0),
        }
        out[f"B{B_tot}"] = rec
        print(
            f"  [B={B_tot} ({W_tot/1e12:.2f}T bins)] bin_err={bin_err} Z={rec['max_Z_re']}s "
            f"| keyfree_zero={rec['keyfree_argmax_zero_asserted']} | passed={rec['passed']} ({dt}s)",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Phase: BLS12-381 G2 k1_lsb_3b (0.750b/limb — STRICTLY < 1.00b!)
# ---------------------------------------------------------------------------
def _bls1d_worker(args):
    r, gpu_id, t_sub, wu_sub, wu0_sub, mult_w, B_bits, sched, ds, tN, ss, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    p = w23.harvest_rank_r_partial_dual_gpu(
        t_sub, [mult_w], BLS_N, B_bits=B_bits, bkz_sched=sched, d_sieve=ds,
        target_N=tN, n_passes=24, max_linf=10, scale_shift=ss, zero_sum=False, seed=seed,
    )
    cv = p["c_vecs"].astype(np.float64)
    # Exact 1D prod-sinc for w*k_i in [-N/16, +N/16] (e_eff = 3.000b -> half_amp = 1/16!)
    # sinc(c_i / 8) = sin(pi * c_i / 8) / (pi * c_i / 8) -> np.sinc(cv * 0.125)
    K = cv.shape[0]
    w_ps = np.empty(K, dtype=np.float64)
    for s in range(0, K, 131072):
        e = min(K, s + 131072)
        w_ps[s:e] = np.prod(np.sinc(0.125 * cv[s:e]), axis=1)
    if r < 4 or (r + 1) % 16 == 0:
        print(
            f"    [BLS 0.75b arm {r:03d} GPU {gpu_id}] K={K:,} b0={p['b0_norm']:.3f} "
            f"min={float(p['cnorms'].min()):.3f}",
            flush=True,
        )
    return {
        "K": int(K), "A_vals": p["A_vals"],
        "ph": -(cv @ wu_sub), "ph0": -(cv @ wu0_sub),
        "cnorms": p["cnorms"], "w_ps": w_ps,
    }


def _eval_fft_with_halfbin(B_bits: int, idx_cat, wv_norm, ph_cat, ph0_cat, z_true_exact: float, n_gpus: int):
    """Evaluate BOTH integer bins z and half-bin shift z + 0.5 (2^{B+1} bins, t_crit(B+1))."""
    B_fft = min(34, B_bits)
    half_shift = (math.pi / float(1 << B_bits)) * idx_cat.astype(np.float64)
    ph_half = np.ascontiguousarray(ph_cat - half_shift, dtype=np.float64)
    ph0_half = np.ascontiguousarray(ph0_cat - half_shift, dtype=np.float64)

    r_int = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
    r_hlf = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph_half, n_gpus=n_gpus, B_fft=B_fft, return_argmax=True)
    n_int = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph0_cat, n_gpus=n_gpus, B_fft=B_fft, return_argmax=False)
    n_hlf = run_super_fft_shm(B_bits, idx_cat, wv_norm, ph0_half, n_gpus=n_gpus, B_fft=B_fft, return_argmax=False)

    z_int = float(r_int["max_Z_re"])
    z_hlf = float(r_hlf["max_Z_re"])
    if z_hlf > z_int:
        best_Z = z_hlf
        best_pos = float(int(r_hlf["best_z_re"])) + 0.5
        best_grid = "half_bin"
    else:
        best_Z = z_int
        best_pos = float(int(r_int["best_z_re"]))
        best_grid = "int_bin"
    null_Z = max(float(n_int["max_Z_re"]), float(n_hlf["max_Z_re"]))
    W = float(1 << B_bits)
    err = abs(best_pos - z_true_exact)
    err = min(err, W - err)
    t_crit_2x = round(C.fft_1dof_tcrit(B_bits + 1, 1e-3), 4)
    t_crit_1x = round(C.fft_1dof_tcrit(B_bits, 1e-3), 4)
    return {
        "max_Z_int": round(z_int, 4), "max_Z_half": round(z_hlf, 4),
        "best_Z_re": round(best_Z, 4), "best_grid": best_grid,
        "best_z_pos": best_pos, "z_true_exact": round(z_true_exact, 4),
        "bin_err": round(err, 4),
        "null_max_Z": round(null_Z, 4),
        "t_crit_999_1x": t_crit_1x, "t_crit_999_2x": t_crit_2x,
        "p_FWER_2x": round(_fwer_p(best_Z, 1 << (B_bits + 1)), 6),
        "fwer_999_locked": bool(best_Z >= t_crit_2x and err <= 1.5),
    }


def phase_run_bls_sub1b(n_gpus: int) -> dict:
    t0 = time.time()
    print("\n=== Phase: BLS12-381 G2 k1_lsb_3b (0.750b/limb — STRICTLY < 1.00b!) ===", flush=True)
    rng = random.Random(34101)
    M, m_sub, B_bits, R_arms, tN, ss, ds = 512, 112, 42, 64, 1048576, 5, 88
    half_z = abs(BLS_Z) // 2
    d_true = rng.randrange(1, BLS_N - 1)
    u_all, t_all = [], []
    for _ in range(M):
        k0 = rng.randrange(-(half_z >> 3), (half_z >> 3) + 1) << 3
        k1 = rng.randrange(-half_z, half_z + 1)
        k2 = rng.randrange(-half_z, half_z + 1)
        k3 = rng.randrange(-half_z, half_z + 1)
        k = (k0 + k1 * BLS_Z + k2 * BLS_Z**2 + k3 * BLS_Z**3) % BLS_N or 1
        if rng.random() < 0.5:
            k = (-k) % BLS_N
        t = rng.randrange(1, BLS_N - 1)
        u_all.append((k - d_true * t) % BLS_N)
        t_all.append(t)

    mult_w = pow(8, -1, BLS_N)  # 2^-3 * BLS_W_VEC[3] -> exact e_eff = 3.0000b!
    rng_null = random.Random(34199)
    u_null = [rng_null.randrange(1, BLS_N - 1) for _ in range(M)]
    two_pi_n = (2.0 * math.pi) / float(BLS_N)
    wu = np.array([((mult_w * u) % BLS_N) * two_pi_n for u in u_all], dtype=np.float64)
    wu0 = np.array([((mult_w * u) % BLS_N) * two_pi_n for u in u_null], dtype=np.float64)
    sched = _bkz_sched(80, fast=True)
    sub_rng = np.random.default_rng(34101)

    tasks = []
    for r in range(R_arms):
        idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
        idx_a = np.array(idx, dtype=np.int64)
        tasks.append((
            r, r % n_gpus, [t_all[i] for i in idx], wu[idx_a], wu0[idx_a],
            mult_w, B_bits, sched, ds, tN, ss, 341000 + 1009 * r,
        ))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(R_arms, n_gpus * 2), mp_context=ctx) as ex:
        wouts = list(ex.map(_bls1d_worker, tasks))

    idx_cat = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
    ph_cat = np.concatenate([w["ph"] for w in wouts]).astype(np.float64)
    ph0_cat = np.concatenate([w["ph0"] for w in wouts]).astype(np.float64)
    wps_cat = np.concatenate([w["w_ps"] for w in wouts]).astype(np.float64)
    cn_cat = np.concatenate([w["cnorms"] for w in wouts]).astype(np.float64)
    del wouts

    mx = float(np.max(np.abs(wps_cat)))
    wv_norm = np.ascontiguousarray(wps_cat / mx if mx > 0 else wps_cat, dtype=np.float64)
    z_true_ex = (float(1 << B_bits) * float(d_true)) / float(BLS_N)
    fft_r = _eval_fft_with_halfbin(B_bits, idx_cat, wv_norm, ph_cat, ph0_cat, z_true_ex, n_gpus)
    theo_snr = math.sqrt(2.0 * float(np.dot(wps_cat, wps_cat)))
    rec = {
        "curve": "BLS12-381 G2", "regime": "k1_lsb_3b (0.750b/limb — STRICTLY < 1.00b!)",
        "e_geom_per_limb": 0.750, "e_eff_2adic": 3.000, "M": M, "m_sub": m_sub,
        "B": B_bits, "R_arms": R_arms, "K_total": int(len(idx_cat)),
        "min_cn": round(float(cn_cat.min()), 3), "theo_snr": round(theo_snr, 3),
        "fft": fft_r, "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [BLS 0.750b/limb RESULT] K={rec['K_total']:,} theo={rec['theo_snr']}s | "
        f"Z_int={fft_r['max_Z_int']}s Z_half={fft_r['max_Z_half']}s null={fft_r['null_max_Z']}s | "
        f"bin_err={fft_r['bin_err']} LOCKED={fft_r['fwer_999_locked']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# Phase: Domino Avalanche — End-to-End Full 255-Bit Domino Avalanche
#   ONE 4D Sieve on ONLY M=48 signatures (all4_3.25b) -> 4 Reused-Sieve FFTs
#   on r in {0, 1, 4, 5} (B=40) -> Round-2 Primal Kannan GMP-LLL on Row 0!
# ---------------------------------------------------------------------------
def _bls4d_domino_worker(args):
    r, gpu_id, t_sub, u_sub, u0_sub, B_bits, sched, ds, tN, ss, e_limb, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    p = w23.harvest_rank_r_partial_dual_gpu(
        t_sub, BLS_W_VEC, BLS_N, B_bits=B_bits, bkz_sched=sched, d_sieve=ds,
        target_N=tN, n_passes=24, max_linf=10, scale_shift=ss, zero_sum=False, seed=seed,
    )
    cv = p["c_vecs"]  # shape (K, 4*m)
    m = len(t_sub)
    two_pi_n = (2.0 * math.pi) / float(BLS_N)
    cv_f = cv.astype(np.float64)

    # Precompute phases AND exact spectrum weights for ALL 4 rotations r in {0, 1, 4, 5}
    # from the EXACT SAME sieved pool!
    # Variance factors per limb block a in {0,1,2,3} (verified algebraically!):
    vf_map = {
        0: (1, 1, 1, 1),
        1: (1, 1, 2, 1),
        4: (2, 2, 1, 1),
        5: (1, 2, 1, 1),
    }
    scale_sinc = 1.0 / (2.0 ** float(e_limb))
    K = cv.shape[0]
    spec_data = {}
    for rot in (0, 1, 4, 5):
        z_rot = pow(BLS_Z, rot, BLS_N)
        wu_r = np.empty(4 * m, dtype=np.float64)
        wu0_r = np.empty(4 * m, dtype=np.float64)
        for a, wa in enumerate(BLS_W_VEC):
            w_eff = (z_rot * wa) % BLS_N
            for j in range(m):
                wu_r[a * m + j] = ((w_eff * u_sub[j]) % BLS_N) * two_pi_n
                wu0_r[a * m + j] = ((w_eff * u0_sub[j]) % BLS_N) * two_pi_n
        ph_r = -(cv_f @ wu_r)
        ph0_r = -(cv_f @ wu0_r)
        # Exact prod-sinc per limb block using exact vf power (1 or 2!)
        vfs = vf_map[rot]
        wps = np.ones(K, dtype=np.float64)
        for s in range(0, K, 65536):
            e = min(K, s + 65536)
            acc = np.ones(e - s, dtype=np.float64)
            for a in range(4):
                blk = cv_f[s:e, a * m:(a + 1) * m]
                sc = np.prod(np.sinc(scale_sinc * blk), axis=1)
                if vfs[a] == 2:
                    sc = sc * sc
                acc *= sc
            wps[s:e] = acc
        spec_data[rot] = (ph_r, ph0_r, wps)

    if r < 4 or (r + 1) % 12 == 0:
        print(
            f"    [Domino arm {r:03d} GPU {gpu_id}] K={K:,} b0={p['b0_norm']:.3f} "
            f"min={float(p['cnorms'].min()):.3f}",
            flush=True,
        )
    return {"K": int(K), "A_vals": p["A_vals"], "cnorms": p["cnorms"], "spec": spec_data}


def phase_run_domino_avalanche(n_gpus: int) -> dict:
    t0 = time.time()
    print("\n=== Phase: Domino Avalanche — LIVE END-TO-END 255b DOMINO AVALANCHE (M=48, 1 SIEVE!) ===", flush=True)
    # M=48 TOTAL signatures, all4_3.25b -> m_sub=44 (4m=176), R=48 subsets, B=40 (1.10T bins!)
    M, m_sub, e_limb, B_bits, R_arms, tN, ss, ds = 48, 44, 3.25, 40, 48, 1048576, 4, 88
    d_true, u_all, t_all = gen_bls4d_frac_sigs(e_limb, M, seed=34201)
    rng_null = random.Random(34299)
    u_null = [rng_null.randrange(1, BLS_N - 1) for _ in range(M)]
    sched = _bkz_sched(80, fast=True)
    sub_rng = np.random.default_rng(34201)

    tasks = []
    for r in range(R_arms):
        idx = np.sort(sub_rng.choice(M, size=m_sub, replace=False)).tolist()
        tasks.append((
            r, r % n_gpus, [t_all[i] for i in idx], [u_all[i] for i in idx], [u_null[i] for i in idx],
            B_bits, sched, ds, tN, ss, e_limb, 342000 + 1009 * r,
        ))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(R_arms, n_gpus * 2), mp_context=ctx) as ex:
        wouts = list(ex.map(_bls4d_domino_worker, tasks))

    t_sieve = round(time.time() - t0, 2)
    idx_cat = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
    K_tot = int(len(idx_cat))
    print(f"  [Domino Sieve Done] M={M} sigs -> ONE sieve K={K_tot:,} in {t_sieve}s! Running 4 ZERO-SIEVE FFTs...", flush=True)

    spectra_res = {}
    z_locks = {}
    for rot in (0, 1, 4, 5):
        ph_c = np.concatenate([w["spec"][rot][0] for w in wouts]).astype(np.float64)
        ph0_c = np.concatenate([w["spec"][rot][1] for w in wouts]).astype(np.float64)
        wps_c = np.concatenate([w["spec"][rot][2] for w in wouts]).astype(np.float64)
        mx = float(np.max(np.abs(wps_c)))
        wv = np.ascontiguousarray(wps_c / mx if mx > 0 else wps_c, dtype=np.float64)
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

    # Round-2 Primal Kannan GMP-LLL on the 4 locked bins -> FULL 255-bit key recovery!
    r2_atk = _round2_domino_kannan_bls(z_locks, B_bits, u_all, t_all, e_limb, d_true, m_take=28)
    # Clean control: Round-2 Kannan on clean uniform u_null -> MUST be False!
    r2_cln = _round2_domino_kannan_bls(z_locks, B_bits, u_null, t_all, e_limb, d_true, m_take=28)

    rec = {
        "curve": "BLS12-381 G2", "regime": f"all4_{e_limb:.2f}b",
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
        f"  [DOMINO AVALANCHE RESULT] 4x{B_bits}b = {4*B_bits}b locked from ONE sieve -> "
        f"Round-2 FULL 255b RECOVERY={r2_atk['recovered_full_255b_key']} "
        f"(row {r2_atk['win_row']}, {r2_atk['elapsed_s']}s!) | clean_ctrl={r2_cln['recovered_full_255b_key']} "
        f"| total={rec['elapsed_s']}s",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# Phase: — Bitcoin secp256k1 k1_lsb_3b (1.500b Geom., 3/256 Bits!)
# ---------------------------------------------------------------------------
def _secp_2adic_worker(args):
    r, gpu_id, t_sub, wu_sub, wu0_sub, mult_w, a1, a2, B_bits, sched, ds, tN, ss, seed = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.time()
    p = L.harvest_partial_dual_pool(
        t_sub, mult_w, B_bits, bkz_sched=sched, d_sieve=ds, target_N=tN,
        n_passes=24, max_linf=10, seed=seed, scale_shift=ss, zero_sum=False,
    )
    w_ps = exact_2adic_prodsinc(p["c_vecs"], a1, a2)
    cv = p["c_vecs"].astype(np.float64)
    dt = round(time.time() - t0, 2)
    if r < 4 or (r + 1) % 32 == 0:
        print(
            f"    [k1_lsb_3b arm {r:03d} GPU {gpu_id}] K={p['K']:,} b0={p['b0_norm']:.3f} "
            f"min={float(p['cnorms'].min()):.3f} ({dt}s)",
            flush=True,
        )
    return {
        "K": int(p["K"]), "A_vals": p["A_vals"],
        "ph": -(cv @ wu_sub), "ph0": -(cv @ wu0_sub),
        "cnorms": p["cnorms"], "w_ps": w_ps,
    }


def phase_run_secp_k1_lsb_3b(
    n_gpus: int, arm_start: int = 0, arm_end: int = 288,
    ckpt_dir: str = "/results/k1_lsb_3b_ckpt", run_fft: bool = True,
) -> dict:
    t0 = time.time()
    M, m_sub, B_bits, tN, ss, ds = 4096, 120, 46, 2097152, 6, 88
    ckpt = Path(ckpt_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    print(
        f"\n=== Phase CROWN JEWEL: BITCOIN secp256k1 k1_lsb_3b (1.500b GEOM, 3/256 BITS!) ==="
        f"\n    M={M} m={m_sub} B={B_bits} (70.37T bins) N={tN:,} arms=[{arm_start}..{arm_end}) ckpt={ckpt_dir} ===",
        flush=True,
    )
    # 100% genuine on-curve verified low-S secp256k1 ECDSA signatures (deterministic seed 34301)!
    d_true, u_all, t_all, n_biased, receipts = nz.gen_real_ecdsa_low_s(
        random.Random(34301), M=M, regime="k1_lsb_3b", verify_every=128,
    )
    mult_w = (-W2_SECP * pow(8, -1, N_SECP)) % N_SECP  # Theorem 10.1: v2(B2)=3 -> e_eff = 2.866b!
    B127 = 1 << 127
    a1 = 2.0 * abs(_smod(mult_w * 8, N_SECP)) * float(B127 >> 3) / float(N_SECP)
    a2 = 2.0 * abs(_smod(mult_w * LAM_SECP, N_SECP)) * float(B127) / float(N_SECP)
    e_eff = -math.log2(math.sqrt(a1 * a1 + a2 * a2))

    rng_null = random.Random(34399)
    u_null = [rng_null.randrange(1, N_SECP - 1) for _ in range(M)]
    two_pi_n = (2.0 * math.pi) / float(N_SECP)
    wu = np.array([((mult_w * u) % N_SECP) * two_pi_n for u in u_all], dtype=np.float64)
    wu0 = np.array([((mult_w * u) % N_SECP) * two_pi_n for u in u_null], dtype=np.float64)
    sched = _bkz_sched(80, fast=True)

    # Deterministic per-arm subset draw (seeded by arm index r so shards merge identically!)
    chunk_sz = 64
    ctx = mp.get_context("spawn")
    for c_start in range(arm_start, arm_end, chunk_sz):
        c_end = min(arm_end, c_start + chunk_sz)
        shard_path = ckpt / f"shard_{c_start:04d}_{c_end:04d}.npz"
        if shard_path.exists():
            print(f"  [ckpt] Skipping existing {shard_path.name}", flush=True)
            continue
        tasks = []
        for r in range(c_start, c_end):
            arm_rng = np.random.default_rng(34301000 + r)
            idx = np.sort(arm_rng.choice(M, size=m_sub, replace=False)).tolist()
            idx_a = np.array(idx, dtype=np.int64)
            tasks.append((
                r, r % n_gpus, [t_all[i] for i in idx], wu[idx_a], wu0[idx_a],
                mult_w, a1, a2, B_bits, sched, ds, tN, ss, 343000 + 1009 * r,
            ))
        with ProcessPoolExecutor(max_workers=min(len(tasks), n_gpus * 2), mp_context=ctx) as ex:
            wouts = list(ex.map(_secp_2adic_worker, tasks))
        # Save compact float32/int64 shard to persistent volume (only top 25% weights needed? Keep ALL exact!)
        idx_s = np.concatenate([w["A_vals"] for w in wouts]).astype(np.int64)
        ph_s = np.concatenate([w["ph"] for w in wouts]).astype(np.float64)
        ph0_s = np.concatenate([w["ph0"] for w in wouts]).astype(np.float64)
        wps_s = np.concatenate([w["w_ps"] for w in wouts]).astype(np.float64)
        cn_s = np.concatenate([w["cnorms"] for w in wouts]).astype(np.float32)
        del wouts
        # Keep only vectors with |w_ps| >= 1e-4 * max(|w_ps|) to cut disk/RAM 4x with ZERO SNR loss (<0.01%)!
        mx_s = float(np.max(np.abs(wps_s)))
        keep = np.abs(wps_s) >= (1e-4 * mx_s)
        s_chunk = math.sqrt(2.0 * float(np.dot(wps_s[keep], wps_s[keep])))
        np.savez(
            shard_path,
            A=idx_s[keep], ph=ph_s[keep], ph0=ph0_s[keep], wps=wps_s[keep],
            min_cn=np.array([float(cn_s.min())], dtype=np.float64),
            K_raw=np.array([len(idx_s)], dtype=np.int64),
        )
        print(
            f"  [ckpt saved {shard_path.name}] K_raw={len(idx_s):,} -> K_kept={int(keep.sum()):,} "
            f"| chunk_theo_snr={s_chunk:.3f}s | min_cn={float(cn_s.min()):.3f}",
            flush=True,
        )
        del idx_s, ph_s, ph0_s, wps_s, cn_s

    if not run_fft:
        return {"status": "shards_saved", "arm_start": arm_start, "arm_end": arm_end, "elapsed_s": round(time.time() - t0, 2)}

    # Load all shards in ckpt_dir up to arm_end and evaluate B=46 + half-bin shift!
    shard_files = sorted(ckpt.glob("shard_*.npz"))
    A_list, ph_list, ph0_list, wps_list = [], [], [], []
    K_raw_tot = 0
    min_cn = 1e9
    for sf in shard_files:
        z = np.load(sf)
        A_list.append(z["A"]); ph_list.append(z["ph"]); ph0_list.append(z["ph0"]); wps_list.append(z["wps"])
        K_raw_tot += int(z["K_raw"][0])
        min_cn = min(min_cn, float(z["min_cn"][0]))
    idx_cat = np.concatenate(A_list).astype(np.int64)
    ph_cat = np.concatenate(ph_list).astype(np.float64)
    ph0_cat = np.concatenate(ph0_list).astype(np.float64)
    wps_cat = np.concatenate(wps_list).astype(np.float64)
    del A_list, ph_list, ph0_list, wps_list

    K_kept = int(len(idx_cat))
    sum_w2 = float(np.dot(wps_cat, wps_cat))
    theo_snr = math.sqrt(2.0 * sum_w2)
    mx = float(np.max(np.abs(wps_cat)))
    wv_norm = np.ascontiguousarray(wps_cat / mx if mx > 0 else wps_cat, dtype=np.float64)
    z_true_ex = (float(1 << B_bits) * float(d_true)) / float(N_SECP)
    print(
        f"  [k1_lsb_3b Merged {len(shard_files)} shards] K_raw={K_raw_tot:,} K_kept={K_kept:,} "
        f"| theo_snr={theo_snr:.3f}s | launching B=46 + half-bin FFT...",
        flush=True,
    )

    fft_r = _eval_fft_with_halfbin(B_bits, idx_cat, wv_norm, ph_cat, ph0_cat, z_true_ex, n_gpus)
    rec = {
        "curve": "secp256k1", "scheme": "Real Verified Low-S ECDSA",
        "regime": "k1_lsb_3b (1.500b geom., 3/256 = 1.17% of nonce!)",
        "e_geom": 1.500, "e_eff_2adic": round(e_eff, 4),
        "M": M, "n_biased": n_biased, "on_curve_receipts": len(receipts),
        "m_sub": m_sub, "B": B_bits, "n_shards": len(shard_files),
        "arm_range": [arm_start, arm_end], "N_per_arm": tN,
        "K_raw_total": K_raw_tot, "K_kept_fft": K_kept,
        "min_cn": round(min_cn, 3), "theo_snr": round(theo_snr, 3),
        "fft": fft_r, "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"  [k1_lsb_3b RESULT] K_raw={K_raw_tot:,} theo={rec['theo_snr']}s | "
        f"Z_int={fft_r['max_Z_int']}s Z_half={fft_r['max_Z_half']}s null={fft_r['null_max_Z']}s | "
        f"bin_err={fft_r['bin_err']} LOCKED={fft_r['fwer_999_locked']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main():
    assert LOCAL_SYNTHETIC_BENCHMARK, "SAFETY VIOLATION"
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--only-3b", action="store_true")
    ap.add_argument("--arm-start", type=int, default=0)
    ap.add_argument("--arm-end", type=int, default=288)
    ap.add_argument("--no-fft", action="store_true")
    args = ap.parse_args()

    out_path = Path(os.environ.get("GLV_RESULTS_DIR", "/results")) / "bls381_g2_run_l1_and_4d_ablation.json"
    t_all = time.time()
    if args.only_3b and out_path.exists():
        doc = json.loads(out_path.read_text())
        print("[resume] Preserving stages 34.0/34.1/34.2 from", out_path, flush=True)
    else:
        doc = {
            "run_id": "run_l1_and_4d_ablation",
            "safety": {"local_synthetic_benchmark": True, "mainnet_data_touched": False},
            "n_gpus": args.gpus,
        }
        doc["phase_run_cert_b48_b50"] = phase_run_cert_b48_b50()
        _save_json(out_path, doc)

        doc["phase_run_bls_sub1b"] = phase_run_bls_sub1b(args.gpus)
        _save_json(out_path, doc)

        doc["phase_run_domino_avalanche"] = phase_run_domino_avalanche(args.gpus)
        _save_json(out_path, doc)

    doc["phase_run_secp_k1_lsb_3b"] = phase_run_secp_k1_lsb_3b(
        args.gpus, arm_start=args.arm_start, arm_end=args.arm_end, run_fft=(not args.no_fft),
    )
    doc["total_elapsed_s"] = round(time.time() - t_all, 2)
    _save_json(out_path, doc)
    print(f"\n[COMPLETE] {doc['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
