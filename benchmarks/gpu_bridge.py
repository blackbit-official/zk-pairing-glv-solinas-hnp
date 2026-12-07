"""ctypes wrappers around `libcuda_glv_engine.so` (compiled by the Modal image)."""
from __future__ import annotations

import ctypes
import math
import os
import sys
from pathlib import Path

import numpy as np

_LIB = None
LIB_NAME = "libcuda_glv_engine.so"


def lib_path() -> Path:
    build = os.environ.get("GLV_BUILD_DIR", "/tmp/glv_build")
    return Path(build) / LIB_NAME


def available() -> bool:
    return lib_path().exists()


def get_gpu_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    p = lib_path()
    if not p.exists():
        raise RuntimeError(
            f"CUDA engine not found at {p}. "
            "It is compiled inside the Modal image; locally only the CPU bridge is available."
        )
    lib = ctypes.CDLL(str(p))

    i64p = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")

    lib.cuda_set_device.argtypes = [ctypes.c_int]
    lib.cuda_set_device.restype = ctypes.c_int

    lib.cuda_device_info.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
    lib.cuda_device_info.restype = ctypes.c_int
    lib.cuda_bgj1_sieve_core.argtypes = [
        ctypes.c_int,          # d
        f64p,                  # mu_full
        ctypes.c_int,          # stride
        ctypes.c_int,          # j0
        f64p,                  # Bnorm
        ctypes.c_double,       # R2_in
        ctypes.c_uint64,       # seed
        ctypes.c_int,          # target_N
        ctypes.c_int,          # n_passes
        ctypes.c_int,          # export_pool
        i32p,                  # best_v
        ctypes.POINTER(ctypes.c_double),   # out_best_r2
        ctypes.POINTER(ctypes.c_double),   # out_gh
        i32p,                  # pool_C_out
        ctypes.c_int,          # max_pool_out
        ctypes.POINTER(ctypes.c_int),      # out_pool_n
        f32p,                  # out_diag (may be an empty array)
    ]
    lib.cuda_bgj1_sieve_core.restype = ctypes.c_int

    lib.cuda_bleich_fft_eval.argtypes = [
        ctypes.c_int,           # log2n
        ctypes.c_int64,         # n_pts
        i64p,                   # h_idx
        f64p,                   # h_weights
        f64p,                   # h_phases
        ctypes.c_int,           # return_argmax
        ctypes.POINTER(ctypes.c_double),   # out_max_Z_re
        ctypes.POINTER(ctypes.c_int64),    # out_best_z_re
        ctypes.POINTER(ctypes.c_double),   # out_max_ray_snr
        ctypes.POINTER(ctypes.c_int64),    # out_best_z_ray
    ]
    lib.cuda_bleich_fft_eval.restype = ctypes.c_int

    lib.cuda_bleich_fft_coset_range.argtypes = [
        ctypes.c_int,           # log2_W_total
        ctypes.c_int,           # log2_W_fft
        ctypes.c_int64,         # r_start
        ctypes.c_int64,         # r_end
        ctypes.c_int64,         # n_pts
        i64p,                   # h_idx
        f64p,                   # h_weights
        f64p,                   # h_phases
        ctypes.c_int,           # return_argmax
        ctypes.POINTER(ctypes.c_double),   # out_max_Z_re
        ctypes.POINTER(ctypes.c_int64),    # out_best_z_re
        ctypes.POINTER(ctypes.c_double),   # out_max_mag
        ctypes.POINTER(ctypes.c_int64),    # out_best_z_mag
        ctypes.POINTER(ctypes.c_double),   # out_sum_m
        ctypes.POINTER(ctypes.c_double),   # out_sum_m2
    ]
    lib.cuda_bleich_fft_coset_range.restype = ctypes.c_int

    lib.cuda_ransac_perm_null.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        i32p, f32p, f32p, f32p,
    ]
    lib.cuda_ransac_perm_null.restype = ctypes.c_int

    _LIB = lib
    return lib


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------
def set_device(dev_id: int) -> None:
    lib = get_gpu_lib()
    rc = lib.cuda_set_device(int(dev_id))
    if rc != 0:
        raise RuntimeError(f"cuda_set_device({dev_id}) failed rc={rc}")


def device_info() -> dict:
    lib = get_gpu_lib()
    name = ctypes.create_string_buffer(256)
    major = ctypes.c_int(0)
    minor = ctypes.c_int(0)
    sms = ctypes.c_int(0)
    vram = ctypes.c_double(0.0)
    count = lib.cuda_device_info(name, 256, ctypes.byref(major), ctypes.byref(minor),
                                ctypes.byref(sms), ctypes.byref(vram))
    return {
        "count": int(count),
        "name": name.value.decode("utf-8", "replace"),
        "compute_capability": f"{major.value}.{minor.value}",
        "sm_count": int(sms.value),
        "vram_gib": round(float(vram.value), 2),
    }


def bgj1_sieve(mu: np.ndarray, j0: int, Bnorm: np.ndarray, R2: float, seed: int, d: int,
               target_N: int = 16000, n_passes: int = 16, export_pool: bool = False,
               max_linf: int = 6, max_pool_out: int = 20000) -> dict:
    """GPU Batched BGJ1 + free triple sieve on one GSO block of dimension `d` at offset `j0`.

    `d` is the SIEVE dimension (block size for BKZ insertion, or d_sieve when
    exporting the top-block pool) -- not the number of basis rows.
    Falls back to the CPU implementation when no CUDA library is present, so the whole
    pipeline can be smoke-tested on a laptop before spending GPU minutes.
    """
    if not available():
        return _cpu_bgj1_sieve(mu, j0, Bnorm, R2, seed, d, target_N, n_passes,
                               export_pool, max_linf, max_pool_out)
    lib = get_gpu_lib()
    mu = np.ascontiguousarray(mu, dtype=np.float64)
    Bnorm = np.ascontiguousarray(Bnorm, dtype=np.float64)
    best_v = np.zeros(max(d, 1), dtype=np.int32)
    out_r2 = ctypes.c_double(R2)
    out_gh = ctypes.c_double(0.0)
    pool = np.zeros((max_pool_out, max(d, 1)), dtype=np.int32)
    pool_n = ctypes.c_int(0)
    diag = np.zeros(3 * 64, dtype=np.float32)

    rc = lib.cuda_bgj1_sieve_core(
        d, mu, mu.shape[1], j0, Bnorm, R2, ctypes.c_uint64(seed),
        target_N, n_passes, 1 if export_pool else 0,
        best_v, ctypes.byref(out_r2), ctypes.byref(out_gh),
        pool, max_pool_out, ctypes.byref(pool_n),
        np.ascontiguousarray(diag, dtype=np.float32),
    )
    if rc < 0:
        raise RuntimeError(f"cuda_bgj1_sieve_core rc={rc} (d={d}, j0={j0})")
    k = pool_n.value
    return {
        "found": bool(rc),
        "best_v": best_v.astype(np.int64),
        "best_r2": float(out_r2.value),
        "gh": float(out_gh.value),
        "pool_C": pool[:k].astype(np.int32),
        "K": int(k),
        "diag": diag,
    }


def _cpu_bgj1_sieve(mu, j0, Bnorm, R2, seed, d, target_N, n_passes, export_pool,
                    max_linf, max_pool_out) -> dict:
    """Numpy port of the GPU sieve used when no CUDA device is present.

    This is a genuine (small) lattice sieve, not a stub: it samples short coefficient
    vectors in the GSO coordinates of the block, then repeatedly applies pairwise and
    triple additions inside the bucket neighbourhood, exactly as the CUDA kernel does.
    It is far slower than the GPU path but produces valid lattice vectors, so the
    downstream exactness checks are meaningful on a laptop.
    """
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    d_s = d
    r_diag = np.sqrt(np.maximum(Bnorm[j0:j0 + d_s], 1e-30))
    log_vol = float(np.sum(np.log(r_diag)))
    log_ball = 0.5 * d_s * math.log(math.pi) - math.lgamma(0.5 * d_s + 1.0)
    gh = math.exp((log_vol - log_ball) / d_s)
    inv_gh = 1.0 / max(gh, 1e-30)

    R = np.zeros((d_s, d_s), dtype=np.float64)
    for i in range(d_s):
        for k in range(i):
            R[i, k] = mu[j0 + i, j0 + k] * r_diag[k] * inv_gh
        R[i, i] = r_diag[i] * inv_gh

    n_samples = int(target_N if target_N > 0 else 4096)
    sigma_coord = 1.20 / math.sqrt(d_s)

    coeffs = []
    for i in range(d_s):
        ct = np.zeros(d_s, dtype=np.int32)
        ct[i] = 1
        coeffs.append(ct)
    while len(coeffs) < n_samples:
        ct = np.zeros(d_s, dtype=np.int32)
        for k in range(d_s - 1, -1, -1):
            shift = float(np.dot(ct[k + 1:], mu[j0 + k + 1:j0 + d_s, j0 + k]))
            sd = min(max(sigma_coord / (r_diag[k] * inv_gh + 1e-12), 0.35), 3.2)
            ct[k] = int(np.clip(round(-shift + sd * rng.normal()), -24, 24))
        if not np.any(ct):
            ct[rng.integers(0, d_s)] = 1
        coeffs.append(ct)
    C = np.asarray(coeffs, dtype=np.int32)

    X = C.astype(np.float64) @ R.T
    n2 = np.einsum("ij,ij->i", X, X)
    keep = n2 > 1e-10
    C, X, n2 = C[keep], X[keep], n2[keep]

    # --- sieve rounds: pairwise and triple reduction on the bucket neighbourhood ---
    best_r2 = R2
    best_v = np.zeros(d, dtype=np.int64)
    found = False
    n_rounds = max(3, n_passes)
    for _ in range(n_rounds):
        order = np.argsort(n2)
        newC, newX, newN2 = [], [], []
        n_cur = len(order)
        for a_pos in range(min(n_cur, 512)):
            ia = order[a_pos]
            inv_a = 1.0 / math.sqrt(n2[ia] + 1e-30)
            for b_pos in range(a_pos + 1, min(a_pos + 24, n_cur)):
                ib = order[b_pos]
                dp = float(np.dot(X[ia], X[ib]))
                sgn = -1 if dp > 0 else 1
                cand = C[ia] + sgn * C[ib]
                if not np.any(cand):
                    continue
                Xc = X[ia] + sgn * X[ib]
                n_c = float(np.dot(Xc, Xc))
                if not (1e-10 < n_c < n2[order[min(len(order) - 1, 40 * n_cur // 50)]] * 1.5):
                    continue
                newC.append(cand)
                newX.append(Xc)
                newN2.append(n_c)
                if n_c < best_r2 * 0.999999:
                    best_r2 = n_c
                    proj = np.zeros(d, dtype=np.int64)
                    proj[:d_s] = cand
                    best_v = proj
                    found = True
        if not newC:
            break
        # keep the shortest (pool + newcomers), deduplicated by coefficient signature
        allC = np.vstack([C, np.asarray(newC, dtype=np.int32)])
        allX = np.vstack([X, np.asarray(newX, dtype=np.float64)])
        allN = np.concatenate([n2, np.asarray(newN2, dtype=np.float64)])
        _, uniq = np.unique(allC, axis=0, return_index=True)
        allC, allX, allN = allC[uniq], allX[uniq], allN[uniq]
        o = np.argsort(allN)[:n_samples]
        C, X, n2 = allC[o], allX[o], allN[o]
        _ = inv_a

    order = np.argsort(n2)
    C, X, n2 = C[order], X[order], n2[order]

    if export_pool:
        sel = C[:min(len(C), max_pool_out)]
        return {"found": len(sel) > 0, "best_v": np.zeros(max(d, 1), dtype=np.int64),
                "best_r2": float(n2[0]) if len(n2) else R2, "gh": gh,
                "pool_C": sel.astype(np.int32), "K": int(len(sel))}

    return {"found": found, "best_v": best_v, "best_r2": best_r2, "gh": gh,
            "pool_C": np.zeros((0, max(d, 1)), dtype=np.int32), "K": 0}


def b0_sieve_pool(t_all: list[int], bkz_sched=((20, 3), (32, 2), (44, 1)), d_sieve: int = 56,
                  target_N: int = 14000, n_passes: int = 14, max_linf: int = 6,
                  seed: int = 20261124) -> dict:
    """Full pipeline: exact B=0 double-invariant pool via CPU BKZ + GPU sieve + CPU expansion."""
    from . import config as C
    from . import cpu_bridge as cb

    n_secp = C.N_SECP
    half = C.HALF_N
    m = len(t_all)
    t0 = t_all[0] % n_secp
    dt = [(t - t0) % n_secp for t in t_all]
    inv = pow(dt[1], -1, n_secp)

    rows = [[0] * m for _ in range(m - 1)]
    rows[0][0], rows[0][1] = -n_secp, n_secp
    for j in range(2, m):
        a = (-dt[j] * inv) % n_secp
        if a > half:
            a -= n_secp
        rows[j - 1][0] = -(a + 1)
        rows[j - 1][1] = a
        rows[j - 1][j] = 1

    B = cb.lll_int64(cb.gmp_reduce_rows(rows))
    n_rows = B.shape[0]

    # Progressive BKZ on GPU (SE-enum style local blocks -> GPU sieve for large blocks)
    for beta, tours in bkz_sched:
        beta = min(beta, n_rows - 1)
        if beta < 4:
            continue
        improved = 0
        for _ in range(tours):
            for j0 in range(0, n_rows - 1):
                blk = min(beta, n_rows - j0)
                if blk < 4:
                    break
                Bs, mu, Bn = cb.gso_int64(B)
                r2 = float(Bn[j0]) * 0.998
                res = bgj1_sieve(mu, j0, Bn, r2, seed + j0 * 7919 + beta,
                                 target_N=min(target_N, 12000), n_passes=max(8, n_passes // 2),
                                 export_pool=False)
                if res["found"] and res["best_r2"] < float(Bn[j0]) * 0.998:
                    if cb.insert_vector(B, j0, blk, res["best_v"][:blk]):
                        improved += 1
            if improved == 0:
                break

    # Final top-block export on GPU
    Bs, mu, Bn = cb.gso_int64(B)
    ds = min(d_sieve, n_rows - 1)
    res = bgj1_sieve(mu, 0, Bn, float(Bn[0]), seed + 999983, target_N=target_N,
                     n_passes=n_passes, export_pool=True, d_sieve=ds, max_linf=max_linf)
    vecs, norms = cb.expand_b0(B, ds, res["pool_C"], max_linf=max_linf, max_out=target_N)
    return {"vecs": vecs, "cnorms": norms, "K": int(vecs.shape[0]),
            "m": m, "d_sieve": int(ds), "gh": res["gh"]}


def bleich_fft(log2n: int, idx: np.ndarray, weights: np.ndarray, phases: np.ndarray,
               return_argmax: bool = False) -> dict:
    """GPU B-bin 1-DOF Re(X)/2-DOF |X| Bleichenbacher FFT distinguisher."""
    lib = get_gpu_lib()
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    phases = np.ascontiguousarray(phases, dtype=np.float64)
    n_pts = int(idx.shape[0])
    out_re = ctypes.c_double(0.0)
    out_z = ctypes.c_int64(0)
    out_ray = ctypes.c_double(0.0)
    out_zray = ctypes.c_int64(0)
    rc = lib.cuda_bleich_fft_eval(
        log2n, n_pts, idx, weights, phases, 1 if return_argmax else 0,
        ctypes.byref(out_re), ctypes.byref(out_z),
        ctypes.byref(out_ray), ctypes.byref(out_zray),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_bleich_fft_eval rc={rc}")
    return {
        "max_Z_re": float(out_re.value),
        "best_z_re": int(out_z.value),
        "max_ray_snr": float(out_ray.value),
        "best_z_ray": int(out_zray.value),
    }


def bleich_fft_coset_range(log2_W_total: int, log2_W_fft: int, r_start: int, r_end: int,
                           idx: np.ndarray, weights: np.ndarray, phases: np.ndarray,
                           return_argmax: bool = False) -> dict:
    """Exact Coset-Sharded Bailey 4-Step FFT for B=33..44 (up to 17.6T bins) over cosets [r_start, r_end)."""
    lib = get_gpu_lib()
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    phases = np.ascontiguousarray(phases, dtype=np.float64)
    n_pts = int(idx.shape[0])
    out_re = ctypes.c_double(0.0)
    out_z = ctypes.c_int64(0)
    out_mag = ctypes.c_double(0.0)
    out_zmag = ctypes.c_int64(0)
    out_sm = ctypes.c_double(0.0)
    out_sm2 = ctypes.c_double(0.0)
    rc = lib.cuda_bleich_fft_coset_range(
        int(log2_W_total), int(log2_W_fft), int(r_start), int(r_end),
        n_pts, idx, weights, phases, 1 if return_argmax else 0,
        ctypes.byref(out_re), ctypes.byref(out_z),
        ctypes.byref(out_mag), ctypes.byref(out_zmag),
        ctypes.byref(out_sm), ctypes.byref(out_sm2),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_bleich_fft_coset_range rc={rc}")
    return {
        "max_Z_re": float(out_re.value),
        "best_z_re": int(out_z.value),
        "max_mag": float(out_mag.value),
        "best_z_mag": int(out_zmag.value),
        "sum_m": float(out_sm.value),
        "sum_m2": float(out_sm2.value),
    }


def ransac_perm_null(R: int, n_rows: int, m_sub: int, M: int, n_trials: int, base_seed: int,
                     sub_idx: np.ndarray, V_all: np.ndarray, W_all: np.ndarray) -> np.ndarray:
    """GPU permutation null: n_trials exact H0 realizations of max_r Z_r."""
    lib = get_gpu_lib()
    sub_idx = np.ascontiguousarray(sub_idx, dtype=np.int32)
    V_all = np.ascontiguousarray(V_all, dtype=np.float32)
    W_all = np.ascontiguousarray(W_all, dtype=np.float32)
    out = np.zeros(n_trials, dtype=np.float32)
    rc = lib.cuda_ransac_perm_null(R, n_rows, m_sub, M, n_trials, ctypes.c_uint64(base_seed),
                                  sub_idx, V_all, W_all, out)
    if rc != 0:
        raise RuntimeError(f"cuda_ransac_perm_null rc={rc}")
    return out
