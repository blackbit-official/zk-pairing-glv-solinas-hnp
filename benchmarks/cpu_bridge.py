"""ctypes wrappers for the CPU reference bridge (GMP LLL + int64 LLL/GSO + expansion)."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_LIB = None
_SRC_HASH = ""


def _det_flag(compiler: str) -> str | None:
    """Return `-ftrivial-auto-var-init=zero` only if this compiler supports it."""
    try:
        out = subprocess.run([compiler, "-Q", "--help=optimizers"],
                             capture_output=True, text=True, timeout=30)
        blob = (out.stdout or "") + (out.stderr or "")
        return "-ftrivial-auto-var-init=zero" if "ftrivial-auto-var-init" in blob else None
    except Exception:
        return None


def _build_command(c_path: Path, so_path: Path, gpu_image: bool) -> list[str]:
    if gpu_image:
        # Modal CUDA image: GCC + system libgmp.
        cmd = ["gcc", "-O3", "-std=c11", "-fPIC", "-shared"]
        det = _det_flag("gcc")
        if det:
            cmd.append(det)
        return cmd + [str(c_path), "-lgmp", "-lm", "-o", str(so_path)]
    # macOS laptop: clang + Homebrew GMP.
    cmd = ["clang", "-O3", "-std=c11", "-fPIC", "-shared", "-mcpu=native"]
    det = _det_flag("clang")
    if det:
        cmd.insert(5, det)
    return cmd + [
        str(c_path), "-I/opt/homebrew/include", "-L/opt/homebrew/lib",
        "-lgmp", "-lm", "-o", str(so_path),
    ]


def _prebuilt_paths() -> list[Path]:
    """Library locations produced by the Modal image build (no runtime compilation)."""
    build = Path(os.environ.get("GLV_BUILD_DIR", "/tmp/glv_build"))
    return [build / "libglv_bridge_static.so", _HERE / "libglv_bridge_static.so"]


def get_cpu_lib():
    """Load the CPU bridge library, compiling on demand when no prebuilt copy exists."""
    global _LIB, _SRC_HASH
    if _LIB is not None:
        return _LIB

    c_path = _HERE / "gmp_lll_bridge.c"
    src = c_path.read_text()
    _SRC_HASH = hashlib.sha256(src.encode()).hexdigest()[:12]

    lib = None
    for pre in _prebuilt_paths():
        if pre.exists() and pre.stat().st_size > 0:
            try:
                lib = ctypes.CDLL(str(pre))
                break
            except OSError:
                continue

    if lib is None:
        sandbox = Path(os.environ.get("GLV_BUILD_DIR", "/tmp/glv_cpu_bridge"))
        sandbox.mkdir(parents=True, exist_ok=True)
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        so_path = sandbox / f"libglv_bridge_{_SRC_HASH}{suffix}"
        tmp = sandbox / f"libglv_bridge_{_SRC_HASH}.{os.getpid()}.tmp"
        if not so_path.exists() or so_path.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            cmd = _build_command(c_path, tmp, sys.platform.startswith("linux"))
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"GCC/Clang build failed (rc={res.returncode})\n"
                    f"cmd: {' '.join(cmd)}\n"
                    f"stdout:\n{res.stdout[-4000:]}\nstderr:\n{res.stderr[-4000:]}"
                )
            try:
                os.link(tmp, so_path)
            except FileExistsError:
                pass
            finally:
                tmp.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path))
    i64p = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

    lib.gmp_lll_rect.argtypes = [ctypes.c_int, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_char_p), i64p]
    lib.gmp_lll_rect.restype = ctypes.c_int

    lib.bridge_lll.argtypes = [ctypes.c_int, ctypes.c_int, i64p, f64p, f64p, f64p]
    lib.bridge_lll.restype = None

    lib.bridge_lll_range.argtypes = [ctypes.c_int, ctypes.c_int, i64p, f64p, f64p, f64p,
                                     ctypes.c_int, ctypes.c_int]
    lib.bridge_lll_range.restype = None

    lib.bridge_gso.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i64p, f64p, f64p, f64p]
    lib.bridge_gso.restype = None

    lib.bridge_insert.argtypes = [ctypes.c_int, ctypes.c_int, i64p, f64p, f64p, f64p,
                                  ctypes.c_int, ctypes.c_int, i32p]
    lib.bridge_insert.restype = ctypes.c_int

    lib.bridge_max_abs_entry.argtypes = [ctypes.c_int, ctypes.c_int, i64p]
    lib.bridge_max_abs_entry.restype = ctypes.c_int64

    lib.gmp_reshrink_i64.argtypes = [ctypes.c_int, ctypes.c_int, i64p, i64p]
    lib.gmp_reshrink_i64.restype = ctypes.c_int

    lib.se_enum_svp_c.argtypes = [ctypes.c_int, f64p, ctypes.c_int, ctypes.c_int, f64p,
                                  ctypes.c_double, ctypes.c_int64, i32p,
                                  ctypes.POINTER(ctypes.c_double)]
    lib.se_enum_svp_c.restype = ctypes.c_int

    lib.expand_partial_dual_pool.argtypes = [
        ctypes.c_int, ctypes.c_int, i64p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, i32p, ctypes.c_int, ctypes.c_int,
        i32p, i64p, f64p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.expand_partial_dual_pool.restype = ctypes.c_int

    lib.expand_b0_pool.argtypes = [
        ctypes.c_int, ctypes.c_int, i64p, ctypes.c_int, i32p, ctypes.c_int, ctypes.c_int,
        i32p, f64p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.expand_b0_pool.restype = ctypes.c_int

    _LIB = lib
    return lib


def gmp_reduce_rows(rows: list[list[int]]) -> np.ndarray:
    """Exact GMP prefix-LLL + Babai shrink of a (n x d) integer basis."""
    lib = get_cpu_lib()
    n_rows = len(rows)
    d_cols = len(rows[0])
    flat = (ctypes.c_char_p * (n_rows * d_cols))()
    for i, row in enumerate(rows):
        assert len(row) == d_cols
        for j, val in enumerate(row):
            flat[i * d_cols + j] = str(int(val)).encode()
    out = np.zeros((n_rows, d_cols), dtype=np.int64)
    rc = lib.gmp_lll_rect(n_rows, d_cols, flat, out)
    if rc != 0:
        raise RuntimeError(f"gmp_lll_rect failed rc={rc} n={n_rows} d={d_cols}")
    return out


def lll_int64(B: np.ndarray) -> np.ndarray:
    """Native int64 LLL on a (n x d) basis (in place over a copy)."""
    lib = get_cpu_lib()
    B = np.ascontiguousarray(B, dtype=np.int64).copy()
    n, d = B.shape
    Bs = np.zeros((n, d), dtype=np.float64)
    mu = np.zeros((n, n), dtype=np.float64)
    Bn = np.zeros(n, dtype=np.float64)
    lib.bridge_lll(n, d, B, Bs, mu, Bn)
    return B


def gso_int64(B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = get_cpu_lib()
    B = np.ascontiguousarray(B, dtype=np.int64)
    n, d = B.shape
    Bs = np.zeros((n, d), dtype=np.float64)
    mu = np.zeros((n, n), dtype=np.float64)
    Bn = np.zeros(n, dtype=np.float64)
    lib.bridge_gso(n, n, d, B, Bs, mu, Bn)
    return Bs, mu, Bn


def se_svp(blk_d: int, mu: np.ndarray, j0: int, Bn: np.ndarray, r2_bound: float):
    """Exact Schnorr-Euchner SVP enumeration on one GSO block. Returns (found, v, r2)."""
    lib = get_cpu_lib()
    mu = np.ascontiguousarray(mu, dtype=np.float64)
    Bn = np.ascontiguousarray(Bn, dtype=np.float64)
    stride = mu.shape[1]
    best = np.zeros(blk_d, dtype=np.int32)
    out_r2 = ctypes.c_double(r2_bound)
    found = lib.se_enum_svp_c(blk_d, mu, stride, j0, Bn, r2_bound, 400000, best, ctypes.byref(out_r2))
    return bool(found), best.astype(np.int64), float(out_r2.value)


def insert_vector(B: np.ndarray, j0: int, blk_d: int, v: np.ndarray) -> int:
    """Insert a short coefficient vector into the block.

    Returns 1 on success, 0 if skipped (trivial/degenerate), -1 if the current basis is
    already too large for safe int64 arithmetic, -2 if the insertion overflowed int64.
    Callers must treat any negative code as "re-shrink exactly, then optionally retry".
    """
    lib = get_cpu_lib()
    n, d = B.shape
    Bs = np.zeros((n, d), dtype=np.float64)
    mu = np.zeros((n, n), dtype=np.float64)
    Bn = np.zeros(n, dtype=np.float64)
    lib.bridge_gso(n, n, d, B, Bs, mu, Bn)
    vv = np.ascontiguousarray(v[:blk_d], dtype=np.int32)
    return int(lib.bridge_insert(n, d, B, Bs, mu, Bn, j0, blk_d, vv))


def max_abs_entry(B: np.ndarray) -> int:
    lib = get_cpu_lib()
    n, d = B.shape
    return int(lib.bridge_max_abs_entry(n, d, np.ascontiguousarray(B, dtype=np.int64)))


SAFE_ENTRY_BOUND = 1 << 56


def needs_reshrink(B: np.ndarray) -> bool:
    """True when the int64 basis is too large for safe 64-bit LLL arithmetic."""
    return max_abs_entry(B) > SAFE_ENTRY_BOUND


def reshrink(B: np.ndarray) -> np.ndarray:
    """Re-run the exact 512-bit GMP prefix-LLL + Babai shrink to restore int64 safety."""
    lib = get_cpu_lib()
    B = np.ascontiguousarray(B, dtype=np.int64)
    n, d = B.shape
    out = np.zeros((n, d), dtype=np.int64)
    rc = lib.gmp_reshrink_i64(n, d, B, out)
    if rc != 0:
        raise RuntimeError(f"gmp_reshrink_i64 failed rc={rc}")
    return out


def expand_partial_dual(B: np.ndarray, S_c: int, max_A: int, d_s: int,
                        raw_C: np.ndarray, max_linf: int = 8, max_out: int = 20000):
    """Expand raw top-block sieve vectors into full exact (c, A) partial-dual pool."""
    lib = get_cpu_lib()
    n, d = B.shape
    m = d - 1
    raw_C = np.ascontiguousarray(raw_C, dtype=np.int32)
    raw_n, ds = raw_C.shape
    out_c = np.zeros((max_out, m), dtype=np.int32)
    out_A = np.zeros(max_out, dtype=np.int64)
    out_n = np.zeros(max_out, dtype=np.float64)
    cnt = ctypes.c_int(0)
    rc = lib.expand_partial_dual_pool(
        n, d, np.ascontiguousarray(B, dtype=np.int64), int(S_c), int(max_A),
        ds, raw_C, raw_n, max_linf,
        out_c, out_A, out_n, max_out, ctypes.byref(cnt),
    )
    if rc != 0:
        raise RuntimeError(f"expand_partial_dual_pool failed rc={rc}")
    k = cnt.value
    return out_c[:k], out_A[:k], out_n[:k]


def expand_b0(B: np.ndarray, d_s: int, raw_C: np.ndarray, max_linf: int = 6, max_out: int = 20000):
    """Expand raw top-block sieve vectors into full exact B=0 double-invariant pool."""
    lib = get_cpu_lib()
    n, d = B.shape
    raw_C = np.ascontiguousarray(raw_C, dtype=np.int32)
    raw_n, ds = raw_C.shape
    out_v = np.zeros((max_out, d), dtype=np.int32)
    out_n = np.zeros(max_out, dtype=np.float64)
    cnt = ctypes.c_int(0)
    rc = lib.expand_b0_pool(
        n, d, np.ascontiguousarray(B, dtype=np.int64),
        ds, raw_C, raw_n, max_linf,
        out_v, out_n, max_out, ctypes.byref(cnt),
    )
    if rc != 0:
        raise RuntimeError(f"expand_b0_pool failed rc={rc}")
    k = cnt.value
    return out_v[:k], out_n[:k]
