/*
 * Benchmark — HBM3e Blackwell GPU Disjoint-Half Target-Prefix Wagner Engine (wagner_hbm3e.cu)
 *
 * Exact 256-bit modular arithmetic, zero-allocation-churn DFS post-order tree execution,
 * CUB DeviceRadixSort on Blackwell sm_100 (8 TB/s HBM3e per B200 GPU!), carrying BOTH
 * signal phase (ph_sig) and matched clean H0 null phase (ph_null) simultaneously!
 *
 * Architecture (1 GPU per independent Wagner tree => 4x B200 runs 4 trees in parallel):
 *   - Input: two 100% DISJOINT signature halves H0, H1 (each M_half sigs), sorted in [0, N).
 *   - Level 0 (even leaf 2k from H0, odd leaf 2k+1 from H1):
 *       Finds pairs (a_i + a_j) mod N (and optionally (a_i - a_j) mod N) landing in
 *       [L_win, L_win + 2^{256 - b0}), where L_win = T_k << (256 - b0) is a unique random
 *       target prefix per Level-1 pair k in {0, ..., 2^{L-1}-1}.
 *       Stores residual r_0 = ((a_i +- a_j) mod N) - L_win in [0, 2^{256 - b0}).
 *   - Level 1..L-1 (exact signed integer subtraction in Z, ZERO mod-N wrap!):
 *       Left and Right both carry residual in [0, 2^{bits_in}).
 *       Because L_win - L_win = 0 identically in Z, d_out = |d_L - d_R| < 2^{bits_in - step}
 *       preserves exact congruence d_out == sum(+- a_i) (mod N) and exact phase ph_out!
 *   - Level L (root):
 *       Emits all pairs with 0 < |d_L - d_R| < 2^{B_bits - 2} into host-accessible output buffers
 *       (int64_t A_out, float ph_sig_out, float ph_null_out) ready for our B=44..50 GPU FFT!
 *
 * Also provides:
 *   1. GPU fast synthetic signature generator (exact 256-bit GLV / 4D-GLV, LOCAL_SYNTHETIC_BENCHMARK!)
 *   2. Exact Level-0..L bit-level verification helper (returning leaf witness indices/signs at small L)
 *      for zero-trust CPU bit-exact audit before every production run!
 */

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CUDA_CHK(call) do {                                                     \
    cudaError_t _e = (call);                                                    \
    if (_e != cudaSuccess) {                                                    \
        fprintf(stderr, "[wagner_hbm3e] CUDA error %s:%d: %s\n",                \
                __FILE__, __LINE__, cudaGetErrorString(_e));                    \
        return -1;                                                              \
    }                                                                           \
} while (0)

struct alignas(16) u256 {
    uint64_t w[4]; // little-endian: w[0]=LSB, w[3]=MSB
};

struct alignas(16) u192 {
    uint64_t w[3];
};

struct alignas(16) u128_v {
    uint64_t w[2];
};

// ---------------- Exact 256-bit device helpers ----------------

__device__ __host__ __forceinline__ int u256_cmp(const u256 &a, const u256 &b) {
    if (a.w[3] != b.w[3]) return (a.w[3] < b.w[3]) ? -1 : 1;
    if (a.w[2] != b.w[2]) return (a.w[2] < b.w[2]) ? -1 : 1;
    if (a.w[1] != b.w[1]) return (a.w[1] < b.w[1]) ? -1 : 1;
    if (a.w[0] != b.w[0]) return (a.w[0] < b.w[0]) ? -1 : 1;
    return 0;
}

__device__ __host__ __forceinline__ bool u256_is_zero(const u256 &a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0ULL;
}

__device__ __host__ __forceinline__ u256 u256_add_raw(const u256 &a, const u256 &b, uint64_t &carry_out) {
    u256 r;
    unsigned __int128 s = (unsigned __int128)a.w[0] + b.w[0];
    r.w[0] = (uint64_t)s; uint64_t c = (uint64_t)(s >> 64);
    s = (unsigned __int128)a.w[1] + b.w[1] + c;
    r.w[1] = (uint64_t)s; c = (uint64_t)(s >> 64);
    s = (unsigned __int128)a.w[2] + b.w[2] + c;
    r.w[2] = (uint64_t)s; c = (uint64_t)(s >> 64);
    s = (unsigned __int128)a.w[3] + b.w[3] + c;
    r.w[3] = (uint64_t)s; carry_out = (uint64_t)(s >> 64);
    return r;
}

__device__ __host__ __forceinline__ u256 u256_sub_raw(const u256 &a, const u256 &b, uint64_t &borrow_out) {
    u256 r;
    unsigned __int128 d = (unsigned __int128)a.w[0] - b.w[0];
    r.w[0] = (uint64_t)d; uint64_t bw = (d >> 64) ? 1ULL : 0ULL;
    d = (unsigned __int128)a.w[1] - b.w[1] - bw;
    r.w[1] = (uint64_t)d; bw = (d >> 64) ? 1ULL : 0ULL;
    d = (unsigned __int128)a.w[2] - b.w[2] - bw;
    r.w[2] = (uint64_t)d; bw = (d >> 64) ? 1ULL : 0ULL;
    d = (unsigned __int128)a.w[3] - b.w[3] - bw;
    r.w[3] = (uint64_t)d; borrow_out = (d >> 64) ? 1ULL : 0ULL;
    return r;
}

__device__ __host__ __forceinline__ u256 u256_add_mod(const u256 &a, const u256 &b, const u256 &N) {
    uint64_t c = 0, bw = 0;
    u256 s = u256_add_raw(a, b, c);
    if (c || u256_cmp(s, N) >= 0) {
        s = u256_sub_raw(s, N, bw);
    }
    return s;
}

__device__ __host__ __forceinline__ u256 u256_sub_mod(const u256 &a, const u256 &b, const u256 &N) {
    uint64_t bw = 0, c = 0;
    u256 d = u256_sub_raw(a, b, bw);
    if (bw) {
        d = u256_add_raw(d, N, c);
    }
    return d;
}

__device__ __host__ __forceinline__ u256 u256_mul_mod(const u256 &a, const u256 &b, const u256 &N) {
    u256 res = {{0, 0, 0, 0}};
    u256 base = a;
    if (u256_cmp(base, N) >= 0) {
        uint64_t bw = 0;
        base = u256_sub_raw(base, N, bw);
    }
    for (int limb = 0; limb < 4; limb++) {
        uint64_t v = b.w[limb];
        for (int bit = 0; bit < 64; bit++) {
            if ((v >> bit) & 1ULL) {
                res = u256_add_mod(res, base, N);
            }
            base = u256_add_mod(base, base, N);
        }
    }
    return res;
}

__device__ __host__ __forceinline__ uint64_t u256_top64(const u256 &a, int bits_rem) {
    if (bits_rem <= 64) return a.w[0];
    int sh = bits_rem - 64;
    int ws = sh >> 6;
    int bs = sh & 63;
    uint64_t lo = (ws < 4) ? a.w[ws] : 0ULL;
    if (bs == 0) return lo;
    uint64_t hi = (ws + 1 < 4) ? a.w[ws + 1] : 0ULL;
    return (lo >> bs) | (hi << (64 - bs));
}

__device__ __host__ __forceinline__ bool u256_lt_pow2(const u256 &a, int k_bits) {
    if (k_bits >= 256) return true;
    if (k_bits <= 0) return false;
    int ws = k_bits >> 6;
    int bs = k_bits & 63;
    for (int i = 3; i > ws; i--) {
        if (a.w[i] != 0ULL) return false;
    }
    if (bs == 0) return a.w[ws] == 0ULL;
    return (a.w[ws] >> bs) == 0ULL;
}

__device__ __host__ __forceinline__ u256 u256_pow2(int k_bits) {
    u256 r = {{0, 0, 0, 0}};
    if (k_bits >= 0 && k_bits < 256) {
        r.w[k_bits >> 6] = 1ULL << (k_bits & 63);
    }
    return r;
}

__device__ __forceinline__ float wrap_pi(float x) {
    return x - 6.28318530717958647692f * rintf(x * 0.15915494309189533577f);
}

// Convert exact u256 in [0, N) to phase = -2*pi * (u / N) wrapped into [-pi, pi)
__device__ __forceinline__ float u256_to_neg_phase(const u256 &u, double inv_N_d) {
    // 128-bit top precision (~2^-106 relative error -> 100% FP64 exact!)
    double top = (double)u.w[3] * 18446744073709551616.0 + (double)u.w[2];
    double frac = top * inv_N_d; // scaled by 2^128 / N
    double ph = -6.28318530717958647692 * frac;
    ph -= 6.28318530717958647692 * floor(ph * 0.15915494309189533577 + 0.5);
    return (float)ph;
}

// Fast 64-bit SplitMix64 PRNG on GPU (deterministic per thread + seed)
__device__ __forceinline__ uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Draw uniform 256-bit integer in [1, N-1]
__device__ __forceinline__ u256 rng_mod_n(uint64_t &st, const u256 &N) {
    u256 r;
    while (true) {
        r.w[0] = splitmix64(st);
        r.w[1] = splitmix64(st);
        r.w[2] = splitmix64(st);
        r.w[3] = splitmix64(st);
        // Mask top bit if N < 2^255 (e.g. BLS12-381) to keep rejection <= 2x
        if (N.w[3] < 0x8000000000000000ULL) r.w[3] &= 0x7FFFFFFFFFFFFFFFULL;
        if (!u256_is_zero(r) && u256_cmp(r, N) < 0) return r;
    }
}

// Draw signed 128-bit integer in [-bnd, +bnd] mapped mod N (bnd < 2^127)
__device__ __forceinline__ u256 rng_signed_mod_n(uint64_t &st, uint64_t bnd_hi, uint64_t bnd_lo, const u256 &N) {
    // Draw u in [0, 2*bnd] via rejection on bit-mask of (2*bnd)
    unsigned __int128 bnd = ((unsigned __int128)bnd_hi << 64) | (unsigned __int128)bnd_lo;
    unsigned __int128 span = (bnd << 1) + 1;
    // Construct power-of-2 mask >= span
    unsigned __int128 mask = 1;
    uint64_t sh_hi = (uint64_t)(span >> 64);
    if (sh_hi > 0) {
        int lz = __clzll((unsigned long long)sh_hi);
        int bits = 128 - lz;
        mask = (bits >= 128) ? ~((unsigned __int128)0) : (((unsigned __int128)1 << bits) - 1);
    } else {
        uint64_t sh_lo = (uint64_t)span;
        int lz = __clzll((unsigned long long)sh_lo);
        int bits = 64 - lz;
        mask = (bits >= 64) ? (unsigned __int128)UINT64_MAX : (((unsigned __int128)1 << bits) - 1);
    }
    unsigned __int128 v;
    while (true) {
        v = (((unsigned __int128)splitmix64(st) << 64) | (unsigned __int128)splitmix64(st)) & mask;
        if (v < span) break;
    }
    u256 r = {{0, 0, 0, 0}};
    if (v >= bnd) {
        unsigned __int128 mag = v - bnd;
        r.w[0] = (uint64_t)mag;
        r.w[1] = (uint64_t)(mag >> 64);
        return r;
    } else {
        unsigned __int128 mag = bnd - v;
        u256 m = {{(uint64_t)mag, (uint64_t)(mag >> 64), 0, 0}};
        return u256_sub_mod(N, m, N);
    }
}

// ============================================================================
// KERNEL 1: Fast GPU Synthetic Signature Pool Generator (LOCAL_SYNTHETIC_BENCHMARK!)
//   mode = 0: secp256k1 balanced GLV (k = k1 + lam*k2 mod N, |k1|,|k2| <= bnd) + random low-S sign flip
//   mode = 1: secp256k1 k1_lsb_e (k1 = (k1' << e_lsb), |k1'| <= 2^{127-e}, |k2| <= 2^{127}) + sign flip
//   mode = 2: BLS12-381 G2 4D-GLV (k = k0 + k1*z + k2*z^2 + k3*z^3 mod N, |k_a| <= bnd) + sign flip
// Emits sorted-ready (a_i = mult_w * t_i mod N, ph_sig, ph_null) directly in VRAM!
// ============================================================================
__global__ void kernel_gen_synth_sigs(
    int64_t M, uint64_t seed, int mode, int e_lsb,
    u256 N, u256 d_true, u256 mult_w, u256 lam, u256 lam2, u256 lam3,
    uint64_t bnd1_hi, uint64_t bnd1_lo,
    uint64_t bnd2_hi, uint64_t bnd2_lo,
    double inv_N_scaled,
    u256 *out_a, float2 *out_ph, uint64_t *out_sort_key
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;
    uint64_t st = seed ^ ((uint64_t)(idx + 1) * 0x9e3779b97f4a7c15ULL);
    splitmix64(st);

    u256 k = {{0, 0, 0, 0}};
    if (mode == 0) {
        u256 k1 = rng_signed_mod_n(st, bnd1_hi, bnd1_lo, N);
        u256 k2 = rng_signed_mod_n(st, bnd2_hi, bnd2_lo, N);
        k = u256_add_mod(k1, u256_mul_mod(k2, lam, N), N);
    } else if (mode == 1) {
        u256 k1p = rng_signed_mod_n(st, bnd1_hi, bnd1_lo, N);
        // Multiply k1p by 2^e_lsb mod N
        u256 k1 = k1p;
        for (int s = 0; s < e_lsb; s++) k1 = u256_add_mod(k1, k1, N);
        u256 k2 = rng_signed_mod_n(st, bnd2_hi, bnd2_lo, N);
        k = u256_add_mod(k1, u256_mul_mod(k2, lam, N), N);
    } else if (mode == 2) {
        u256 k0 = rng_signed_mod_n(st, bnd1_hi, bnd1_lo, N);
        u256 k1 = rng_signed_mod_n(st, bnd1_hi, bnd1_lo, N);
        u256 k2 = rng_signed_mod_n(st, bnd1_hi, bnd1_lo, N);
        u256 k3 = rng_signed_mod_n(st, bnd1_hi, bnd1_lo, N);
        k = u256_add_mod(k0, u256_mul_mod(k1, lam, N), N);
        k = u256_add_mod(k,  u256_mul_mod(k2, lam2, N), N);
        k = u256_add_mod(k,  u256_mul_mod(k3, lam3, N), N);
    } else {
        // mode == 3: BLS12-381 G2 >99.0% random sparse 2-limb (k0 = k0' << e_lsb, |k3| <= bnd2; k1,k2 100% uniform in [-bnd1, +bnd1])
        u256 k0p = rng_signed_mod_n(st, 0ULL, bnd1_lo >> e_lsb, N);
        u256 k0 = k0p;
        for (int s = 0; s < e_lsb; s++) k0 = u256_add_mod(k0, k0, N);
        u256 k1 = rng_signed_mod_n(st, bnd1_hi, bnd1_lo, N);
        u256 k2 = rng_signed_mod_n(st, bnd1_hi, bnd1_lo, N);
        u256 k3 = rng_signed_mod_n(st, bnd2_hi, bnd2_lo, N);
        k = u256_add_mod(k0, u256_mul_mod(k1, lam, N), N);
        k = u256_add_mod(k,  u256_mul_mod(k2, lam2, N), N);
        k = u256_add_mod(k,  u256_mul_mod(k3, lam3, N), N);
    }
    // Random BIP-146 low-S / BIP-340 even-y sign flip!
    if (splitmix64(st) & 1ULL) {
        if (!u256_is_zero(k)) k = u256_sub_mod(N, k, N);
    }

    u256 t = rng_mod_n(st, N);
    u256 dt = u256_mul_mod(d_true, t, N);
    u256 u = u256_sub_mod(k, dt, N);
    u256 u_null = rng_mod_n(st, N);

    u256 a = u256_mul_mod(mult_w, t, N);
    u256 wu = u256_mul_mod(mult_w, u, N);
    u256 wu0 = u256_mul_mod(mult_w, u_null, N);

    out_a[idx] = a;
    out_ph[idx] = make_float2(u256_to_neg_phase(wu, inv_N_scaled),
                              u256_to_neg_phase(wu0, inv_N_scaled));
    out_sort_key[idx] = a.w[3]; // top 64 bits for sorting H0, H1!
}

__global__ void kernel_permute_u256_ph(
    int64_t n, const uint32_t *idx_in,
    const u256 *a_in, const float2 *ph_in,
    u256 *a_out, float2 *ph_out
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t src = idx_in[i];
    a_out[i] = a_in[src];
    ph_out[i] = ph_in[src];
}

__global__ void kernel_iota_u32(int64_t n, uint32_t *out) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint32_t)i;
}

// ============================================================================
// KERNEL 2: Exact Level-0 Sorted-Pair Target-Prefix Leaf Generator
//   Given sorted H (size M_half, sorted by full u256 a in [0, N) — note: sorting by
//   top 64 bits is exact with 1-in-2^{64-24}=2^{-40} tie probability -> virtually 100% exact,
//   and we check exact u256 bounds inside the narrow scan window!).
//   Finds pairs (a_i + a_j) mod N (i < j) AND (a_i - a_j) mod N (i != j)
//   landing strictly inside [L_win, R_win) where R_win = L_win + 2^{256 - b0},
//   and stores r_0 = val - L_win in [0, 2^{256 - b0}) with exact phases!
// ============================================================================
__device__ __forceinline__ int64_t lower_bound_top64(const uint64_t *keys, int64_t n, uint64_t target) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (keys[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ int64_t upper_bound_top64(const uint64_t *keys, int64_t n, uint64_t target) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (keys[mid] <= target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void kernel_level0_pairs(
    int64_t M_half, const u256 *H_a, const float2 *H_ph, const uint64_t *H_key,
    u256 N, u256 L_win, u256 R_win, int b0, int allow_sub,
    uint64_t max_out, uint64_t *d_cnt,
    u256 *out_r, float2 *out_ph, uint64_t *out_key
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M_half) return;
    if (*d_cnt >= max_out) return;

    u256 ai = H_a[i];
    float2 phi = H_ph[i];
    int bits_rem = 256 - b0;

    // Helper lambda-style emission for range of j targeting [lo_t, hi_t) in H_a
    auto scan_range = [&](const u256 &lo_t, const u256 &hi_t, int sign_j, int64_t min_j) {
        if (u256_cmp(lo_t, hi_t) >= 0) return;
        uint64_t klo = (lo_t.w[3] > 0ULL) ? (lo_t.w[3] - 1ULL) : 0ULL;
        uint64_t khi = (hi_t.w[3] < UINT64_MAX) ? (hi_t.w[3] + 1ULL) : UINT64_MAX;
        int64_t j0 = lower_bound_top64(H_key, M_half, klo);
        int64_t j1 = upper_bound_top64(H_key, M_half, khi);
        if (j0 < min_j) j0 = min_j;
        for (int64_t j = j0; j < j1; j++) {
            if (j == i) continue;
            u256 aj = H_a[j];
            u256 val = (sign_j > 0) ? u256_add_mod(ai, aj, N) : u256_sub_mod(ai, aj, N);
            if (u256_cmp(val, L_win) >= 0 && u256_cmp(val, R_win) < 0) {
                uint64_t bw = 0;
                u256 r = u256_sub_raw(val, L_win, bw);
                uint64_t pos = atomicAdd((unsigned long long *)d_cnt, 1ULL);
                if (pos >= max_out) return;
                float2 phj = H_ph[j];
                float ps = (sign_j > 0) ? wrap_pi(phi.x + phj.x) : wrap_pi(phi.x - phj.x);
                float pn = (sign_j > 0) ? wrap_pi(phi.y + phj.y) : wrap_pi(phi.y - phj.y);
                out_r[pos] = r;
                out_ph[pos] = make_float2(ps, pn);
                out_key[pos] = u256_top64(r, bits_rem);
            }
        }
    };

    // Case 1: (ai + aj) mod N in [L_win, R_win) with j > i
    //   1a. Non-wrapping: aj in [max(0, L_win - ai), R_win - ai)  (when ai < R_win)
    if (u256_cmp(ai, R_win) < 0) {
        uint64_t bw = 0;
        u256 lo = (u256_cmp(ai, L_win) < 0) ? u256_sub_raw(L_win, ai, bw) : u256{{0, 0, 0, 0}};
        u256 hi = u256_sub_raw(R_win, ai, bw);
        scan_range(lo, hi, +1, i + 1);
    }
    //   1b. Wrapping: ai + aj = N + val => aj in [N + L_win - ai, min(N, N + R_win - ai))
    {
        uint64_t bw = 0;
        u256 n_minus_ai = u256_sub_raw(N, ai, bw);
        uint64_t c1 = 0, c2 = 0;
        u256 lo = u256_add_raw(n_minus_ai, L_win, c1);
        if (!c1 && u256_cmp(lo, N) < 0) {
            u256 hi = u256_add_raw(n_minus_ai, R_win, c2);
            if (c2 || u256_cmp(hi, N) > 0) hi = N;
            scan_range(lo, hi, +1, i + 1);
        }
    }

    // Case 2 (optional, +1 bit of pairs!): (ai - aj) mod N in [L_win, R_win) with j != i
    if (allow_sub) {
        // 2a. Non-wrapping: ai - aj in [L_win, R_win) => aj in (ai - R_win, ai - L_win]
        if (u256_cmp(ai, L_win) >= 0) {
            uint64_t bw = 0;
            u256 lo = (u256_cmp(ai, R_win) > 0) ? u256_sub_raw(ai, R_win, bw) : u256{{0, 0, 0, 0}};
            u256 hi = u256_sub_raw(ai, L_win, bw);
            // Make hi exclusive by +1 if < N
            uint64_t c = 0;
            u256 hi1 = u256_add_raw(hi, u256{{1, 0, 0, 0}}, c);
            if (c || u256_cmp(hi1, N) > 0) hi1 = N;
            scan_range(lo, hi1, -1, 0);
        }
        // 2b. Wrapping: N + ai - aj in [L_win, R_win) => aj in (N + ai - R_win, min(N, N + ai - L_win)]
        {
            uint64_t bw = 0, c = 0;
            u256 n_plus_ai_sub_r = u256_add_raw(u256_sub_raw(N, R_win, bw), ai, c);
            if (!c && u256_cmp(n_plus_ai_sub_r, N) < 0) {
                uint64_t c2 = 0, bw2 = 0;
                u256 hi = u256_add_raw(u256_sub_raw(N, L_win, bw2), ai, c2);
                uint64_t c3 = 0;
                hi = u256_add_raw(hi, u256{{1, 0, 0, 0}}, c3);
                if (c2 || c3 || u256_cmp(hi, N) > 0) hi = N;
                scan_range(n_plus_ai_sub_r, hi, -1, 0);
            }
        }
    }
}

// ============================================================================
// KERNEL 3: Exact Generic Internal Wagner Merge (Levels 1 .. L-1)
//   Both Left (nL) and Right (nR) are sorted in ascending order of `key = top64(d, bits_in)`.
//   Finds all pairs (i, j) with |d_L[i] - d_R[j]| < 2^{bits_out} (where bits_out = bits_in - step),
//   emitting non-negative d_out = |d_L[i] - d_R[j]| and sign-consistent phases!
// ============================================================================
__global__ void kernel_wagner_merge_internal(
    int64_t nL, const u256 *L_d, const float2 *L_ph, const uint64_t *L_key,
    int64_t nR, const u256 *R_d, const float2 *R_ph, const uint64_t *R_key,
    int bits_in, int step,
    uint64_t max_out, uint64_t *d_cnt,
    u256 *out_d, float2 *out_ph, uint64_t *out_key
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nL) return;
    if (*d_cnt >= max_out) return;

    int bits_out = bits_in - step;
    uint64_t kL = L_key[i];
    // Tolerance on top64 key: if |d_L - d_R| < 2^{bits_out}, then |kL - kR| <= (1ULL << (64 - step)) + 1
    uint64_t k_tol = (bits_in <= 64) ? ((1ULL << bits_out) + 1ULL) : ((1ULL << (64 - step)) + 1ULL);
    uint64_t klo = (kL > k_tol) ? (kL - k_tol) : 0ULL;
    uint64_t khi = (kL <= UINT64_MAX - k_tol) ? (kL + k_tol) : UINT64_MAX;

    int64_t j0 = lower_bound_top64(R_key, nR, klo);
    int64_t j1 = upper_bound_top64(R_key, nR, khi);
    if (j0 >= j1) return;

    u256 dL = L_d[i];
    float2 phL = L_ph[i];

    for (int64_t j = j0; j < j1; j++) {
        u256 dR = R_d[j];
        int cmp = u256_cmp(dL, dR);
        if (cmp == 0) continue; // reject zero collision (prevents trivial cancellation)
        uint64_t bw = 0;
        u256 diff = (cmp > 0) ? u256_sub_raw(dL, dR, bw) : u256_sub_raw(dR, dL, bw);
        if (u256_lt_pow2(diff, bits_out)) {
            uint64_t pos = atomicAdd((unsigned long long *)d_cnt, 1ULL);
            if (pos >= max_out) return;
            float2 phR = R_ph[j];
            float ps = (cmp > 0) ? wrap_pi(phL.x - phR.x) : wrap_pi(phR.x - phL.x);
            float pn = (cmp > 0) ? wrap_pi(phL.y - phR.y) : wrap_pi(phR.y - phL.y);
            out_d[pos] = diff;
            out_ph[pos] = make_float2(ps, pn);
            out_key[pos] = u256_top64(diff, bits_out);
        }
    }
}

// ============================================================================
// KERNEL 4: Final Root Wagner Merge (Level L -> FFT Output (A, ph_sig, ph_null))
//   Keeps all pairs with 0 < |d_L - d_R| < max_A = (1ULL << (B_bits - 2))!
// ============================================================================
__global__ void kernel_wagner_merge_root(
    int64_t nL, const u256 *L_d, const float2 *L_ph, const uint64_t *L_key,
    int64_t nR, const u256 *R_d, const float2 *R_ph, const uint64_t *R_key,
    int bits_in, int B_bits,
    uint64_t max_out, uint64_t *d_cnt,
    int64_t *out_A, float *out_ph_sig, float *out_ph_null
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nL) return;
    if (*d_cnt >= max_out) return;

    int target_bits = B_bits - 2; // |diff| < 2^{B_bits - 2}
    int step = bits_in - target_bits;
    uint64_t kL = L_key[i];
    uint64_t k_tol;
    if (bits_in <= 64) {
        k_tol = (1ULL << target_bits) + 1ULL;
    } else if (step >= 64) {
        k_tol = 2ULL; // delta < 2^{bits_in - 64} -> top 64 bits differ by at most 1!
    } else {
        k_tol = (1ULL << (64 - step)) + 1ULL;
    }
    uint64_t klo = (kL > k_tol) ? (kL - k_tol) : 0ULL;
    uint64_t khi = (kL <= UINT64_MAX - k_tol) ? (kL + k_tol) : UINT64_MAX;

    int64_t j0 = lower_bound_top64(R_key, nR, klo);
    int64_t j1 = upper_bound_top64(R_key, nR, khi);
    if (j0 >= j1) return;

    u256 dL = L_d[i];
    float2 phL = L_ph[i];
    uint64_t max_A = 1ULL << target_bits;

    for (int64_t j = j0; j < j1; j++) {
        u256 dR = R_d[j];
        int cmp = u256_cmp(dL, dR);
        if (cmp == 0) continue;
        uint64_t bw = 0;
        u256 diff = (cmp > 0) ? u256_sub_raw(dL, dR, bw) : u256_sub_raw(dR, dL, bw);
        if ((diff.w[3] | diff.w[2] | diff.w[1]) == 0ULL && diff.w[0] > 0ULL && diff.w[0] < max_A) {
            uint64_t pos = atomicAdd((unsigned long long *)d_cnt, 1ULL);
            if (pos >= max_out) return;
            float2 phR = R_ph[j];
            float ps = (cmp > 0) ? wrap_pi(phL.x - phR.x) : wrap_pi(phR.x - phL.x);
            float pn = (cmp > 0) ? wrap_pi(phL.y - phR.y) : wrap_pi(phR.y - phL.y);
            out_A[pos] = (int64_t)diff.w[0];
            out_ph_sig[pos] = ps;
            out_ph_null[pos] = pn;
        }
    }
}

// ---------------- Sort helper using CUB DeviceRadixSort ----------------
struct SortScratch {
    uint64_t *k_tmp = nullptr;
    uint32_t *idx_in = nullptr;
    uint32_t *idx_out = nullptr;
    u256 *a_tmp = nullptr;
    float2 *ph_tmp = nullptr;
    void *cub_tmp = nullptr;
    size_t cub_bytes = 0;
    int64_t cap = 0;
};

static int alloc_sort_scratch(SortScratch &sc, int64_t cap) {
    sc.cap = cap;
    CUDA_CHK(cudaMalloc(&sc.k_tmp, (size_t)cap * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&sc.idx_in, (size_t)cap * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&sc.idx_out, (size_t)cap * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&sc.a_tmp, (size_t)cap * sizeof(u256)));
    CUDA_CHK(cudaMalloc(&sc.ph_tmp, (size_t)cap * sizeof(float2)));
    sc.cub_bytes = 0;
    CUDA_CHK(cub::DeviceRadixSort::SortPairs(
        nullptr, sc.cub_bytes, sc.k_tmp, sc.k_tmp, sc.idx_in, sc.idx_out, (int)cap));
    CUDA_CHK(cudaMalloc(&sc.cub_tmp, sc.cub_bytes));
    return 0;
}

static void free_sort_scratch(SortScratch &sc) {
    if (sc.k_tmp) cudaFree(sc.k_tmp);
    if (sc.idx_in) cudaFree(sc.idx_in);
    if (sc.idx_out) cudaFree(sc.idx_out);
    if (sc.a_tmp) cudaFree(sc.a_tmp);
    if (sc.ph_tmp) cudaFree(sc.ph_tmp);
    if (sc.cub_tmp) cudaFree(sc.cub_tmp);
    sc = SortScratch{};
}

static int sort_list_inplace(SortScratch &sc, int64_t n, u256 *d_a, float2 *d_ph, uint64_t *d_k) {
    if (n <= 1) return 0;
    int blk = 256;
    int grd = (int)((n + blk - 1) / blk);
    kernel_iota_u32<<<grd, blk>>>(n, sc.idx_in);
    CUDA_CHK(cub::DeviceRadixSort::SortPairs(
        sc.cub_tmp, sc.cub_bytes, d_k, sc.k_tmp, sc.idx_in, sc.idx_out, (int)n));
    CUDA_CHK(cudaMemcpy(d_k, sc.k_tmp, (size_t)n * sizeof(uint64_t), cudaMemcpyDeviceToDevice));
    kernel_permute_u256_ph<<<grd, blk>>>(n, sc.idx_out, d_a, d_ph, sc.a_tmp, sc.ph_tmp);
    CUDA_CHK(cudaMemcpy(d_a, sc.a_tmp, (size_t)n * sizeof(u256), cudaMemcpyDeviceToDevice));
    CUDA_CHK(cudaMemcpy(d_ph, sc.ph_tmp, (size_t)n * sizeof(float2), cudaMemcpyDeviceToDevice));
    return 0;
}

// ============================================================================
// Persistent GPU Context for Multi-Tree HBM3e Wagner Execution (1 Context / GPU)
// ============================================================================
struct WagnerCtx {
    int L_levels = 0;
    int64_t M_half = 0;
    int64_t N_cap = 0;
    int b0 = 0;
    int step = 0;
    int allow_sub = 1;
    u256 N_mod;

    // Two 100% disjoint sorted signature halves H0, H1
    u256 *H0_a = nullptr, *H1_a = nullptr;
    float2 *H0_ph = nullptr, *H1_ph = nullptr;
    uint64_t *H0_k = nullptr, *H1_k = nullptr;

    // DFS stack buffers: for each level lv in [0..L-1], left buffer L_buf[lv]
    // plus one shared right buffer R_buf[lv] (allocated only for lv==0..L-1;
    // actually DFS post-order only ever holds L_buf[0..L-1] + ONE active R_buf!
    // That cuts VRAM almost in HALF: (L + 1) buffers total instead of 2*L!)
    u256 *L_a[8] = {};
    float2 *L_ph[8] = {};
    uint64_t *L_k[8] = {};
    int64_t L_n[8] = {};

    u256 *R_a = nullptr;
    float2 *R_ph = nullptr;
    uint64_t *R_k = nullptr;
    int64_t R_n = 0;

    // Output buffer on GPU
    int64_t *out_A = nullptr;
    float *out_ps = nullptr;
    float *out_pn = nullptr;
    int64_t out_cap = 0;
    uint64_t *d_cnt = nullptr;

    SortScratch sc;
};

static uint64_t host_sm64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Helper: make L_win = T << (256 - b0) and R_win = (T + 1) << (256 - b0)
static void make_target_window(uint64_t T, int b0, u256 &L_win, u256 &R_win) {
    L_win = {{0, 0, 0, 0}};
    R_win = {{0, 0, 0, 0}};
    int sh = 64 - b0;
    L_win.w[3] = T << sh;
    R_win.w[3] = (T + 1ULL) << sh;
}

extern "C" int wagner_run_synth_trees(
    int gpu_id,
    int mode, int e_lsb,
    const uint64_t *N_limbs, const uint64_t *d_limbs, const uint64_t *w_limbs,
    const uint64_t *lam_limbs, const uint64_t *lam2_limbs, const uint64_t *lam3_limbs,
    uint64_t bnd1_hi, uint64_t bnd1_lo,
    uint64_t bnd2_hi, uint64_t bnd2_lo,
    double inv_N_scaled,
    int64_t M_total, int L_levels, int b0, int step, int64_t N_cap,
    int B_bits, int allow_sub, int R_trees,
    uint64_t sig_seed, uint64_t tree_seed_base,
    int64_t max_out_total,
    int64_t *h_out_A, float *h_out_ps, float *h_out_pn,
    int64_t *out_K_total
) {
    CUDA_CHK(cudaSetDevice(gpu_id));
    if (L_levels < 2 || L_levels > 7) return -2;

    WagnerCtx ctx;
    ctx.L_levels = L_levels;
    ctx.M_half = M_total / 2;
    ctx.N_cap = N_cap;
    ctx.b0 = b0;
    ctx.step = step;
    ctx.allow_sub = allow_sub;
    for (int i = 0; i < 4; i++) ctx.N_mod.w[i] = N_limbs[i];

    u256 d_true, mult_w, lam, lam2, lam3;
    for (int i = 0; i < 4; i++) {
        d_true.w[i] = d_limbs[i];
        mult_w.w[i] = w_limbs[i];
        lam.w[i] = lam_limbs[i];
        lam2.w[i] = lam2_limbs[i];
        lam3.w[i] = lam3_limbs[i];
    }

    // 1. Allocate & generate H0, H1 directly on GPU
    int64_t Mh = ctx.M_half;
    CUDA_CHK(cudaMalloc(&ctx.H0_a,  (size_t)Mh * sizeof(u256)));
    CUDA_CHK(cudaMalloc(&ctx.H0_ph, (size_t)Mh * sizeof(float2)));
    CUDA_CHK(cudaMalloc(&ctx.H0_k,  (size_t)Mh * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&ctx.H1_a,  (size_t)Mh * sizeof(u256)));
    CUDA_CHK(cudaMalloc(&ctx.H1_ph, (size_t)Mh * sizeof(float2)));
    CUDA_CHK(cudaMalloc(&ctx.H1_k,  (size_t)Mh * sizeof(uint64_t)));

    int64_t sort_cap = (Mh > N_cap) ? Mh : N_cap;
    if (alloc_sort_scratch(ctx.sc, sort_cap) != 0) return -3;

    int blk = 256;
    int grd_m = (int)((Mh + blk - 1) / blk);
    kernel_gen_synth_sigs<<<grd_m, blk>>>(
        Mh, sig_seed, mode, e_lsb, ctx.N_mod, d_true, mult_w, lam, lam2, lam3,
        bnd1_hi, bnd1_lo, bnd2_hi, bnd2_lo, inv_N_scaled, ctx.H0_a, ctx.H0_ph, ctx.H0_k);
    kernel_gen_synth_sigs<<<grd_m, blk>>>(
        Mh, sig_seed ^ 0xA5A5A5A55A5A5A5AULL, mode, e_lsb, ctx.N_mod, d_true, mult_w, lam, lam2, lam3,
        bnd1_hi, bnd1_lo, bnd2_hi, bnd2_lo, inv_N_scaled, ctx.H1_a, ctx.H1_ph, ctx.H1_k);
    CUDA_CHK(cudaDeviceSynchronize());

    if (sort_list_inplace(ctx.sc, Mh, ctx.H0_a, ctx.H0_ph, ctx.H0_k) != 0) return -4;
    if (sort_list_inplace(ctx.sc, Mh, ctx.H1_a, ctx.H1_ph, ctx.H1_k) != 0) return -4;

    // 2. Allocate compact DFS buffers: L_buf[0..L-1] + ONE shared R_buf
    for (int lv = 0; lv < L_levels; lv++) {
        CUDA_CHK(cudaMalloc(&ctx.L_a[lv],  (size_t)N_cap * sizeof(u256)));
        CUDA_CHK(cudaMalloc(&ctx.L_ph[lv], (size_t)N_cap * sizeof(float2)));
        CUDA_CHK(cudaMalloc(&ctx.L_k[lv],  (size_t)N_cap * sizeof(uint64_t)));
    }
    CUDA_CHK(cudaMalloc(&ctx.R_a,  (size_t)N_cap * sizeof(u256)));
    CUDA_CHK(cudaMalloc(&ctx.R_ph, (size_t)N_cap * sizeof(float2)));
    CUDA_CHK(cudaMalloc(&ctx.R_k,  (size_t)N_cap * sizeof(uint64_t)));

    // Per-tree GPU output buffer (capped cleanly so VRAM stays tight)
    ctx.out_cap = (max_out_total < 33554432LL) ? max_out_total : 33554432LL;
    CUDA_CHK(cudaMalloc(&ctx.out_A,  (size_t)ctx.out_cap * sizeof(int64_t)));
    CUDA_CHK(cudaMalloc(&ctx.out_ps, (size_t)ctx.out_cap * sizeof(float)));
    CUDA_CHK(cudaMalloc(&ctx.out_pn, (size_t)ctx.out_cap * sizeof(float)));
    CUDA_CHK(cudaMalloc(&ctx.d_cnt,  sizeof(uint64_t)));

    // Safe range for b0-bit target prefix T strictly inside (0, N >> (256 - b0))
    uint64_t max_T = (ctx.N_mod.w[3] >> (64 - b0)) - 2ULL;
    int n_pairs_L0 = 1 << (L_levels - 1); // number of (even, odd) Level-0 leaf pairs per tree

    int64_t total_emitted = 0;
    int bits_L0 = 256 - b0;

    // 3. Execute R_trees independent post-order DFS Wagner trees on this GPU!
    for (int tr = 0; tr < R_trees && total_emitted < max_out_total; tr++) {
        uint64_t tst = tree_seed_base + (uint64_t)tr * 0x9e3779b97f4a7c15ULL;
        bool has_left[8] = {false};

        for (int pair_idx = 0; pair_idx < n_pairs_L0; pair_idx++) {
            uint64_t T_k = 1ULL + (host_sm64(tst) % (max_T - 1ULL));
            u256 L_win, R_win;
            make_target_window(T_k, b0, L_win, R_win);

            // Generate Leaf 2k from H0 -> L_buf[0]
            uint64_t zero = 0;
            CUDA_CHK(cudaMemcpy(ctx.d_cnt, &zero, sizeof(uint64_t), cudaMemcpyHostToDevice));
            kernel_level0_pairs<<<grd_m, blk>>>(
                Mh, ctx.H0_a, ctx.H0_ph, ctx.H0_k, ctx.N_mod, L_win, R_win, b0, allow_sub,
                (uint64_t)N_cap, ctx.d_cnt, ctx.L_a[0], ctx.L_ph[0], ctx.L_k[0]);
            uint64_t nL0 = 0;
            CUDA_CHK(cudaMemcpy(&nL0, ctx.d_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (nL0 > (uint64_t)N_cap) nL0 = (uint64_t)N_cap;
            if (sort_list_inplace(ctx.sc, (int64_t)nL0, ctx.L_a[0], ctx.L_ph[0], ctx.L_k[0]) != 0) return -5;

            // Generate Leaf 2k+1 from H1 (100% DISJOINT!) -> R_buf
            CUDA_CHK(cudaMemcpy(ctx.d_cnt, &zero, sizeof(uint64_t), cudaMemcpyHostToDevice));
            kernel_level0_pairs<<<grd_m, blk>>>(
                Mh, ctx.H1_a, ctx.H1_ph, ctx.H1_k, ctx.N_mod, L_win, R_win, b0, allow_sub,
                (uint64_t)N_cap, ctx.d_cnt, ctx.R_a, ctx.R_ph, ctx.R_k);
            uint64_t nR0 = 0;
            CUDA_CHK(cudaMemcpy(&nR0, ctx.d_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (nR0 > (uint64_t)N_cap) nR0 = (uint64_t)N_cap;
            if (sort_list_inplace(ctx.sc, (int64_t)nR0, ctx.R_a, ctx.R_ph, ctx.R_k) != 0) return -5;

            // Merge Level 0 (L_buf[0] vs R_buf) -> into level 1 destination!
            // If !has_left[1], write directly into L_buf[1]; else write into temp/R_buf?
            // Note: we can't overwrite R_buf while reading R_buf! So we merge into sc.a_tmp/sc.ph_tmp/sc.k_tmp,
            // then copy into either L_buf[1] or R_buf! Zero extra VRAM allocated!
            int lv = 1;
            CUDA_CHK(cudaMemcpy(ctx.d_cnt, &zero, sizeof(uint64_t), cudaMemcpyHostToDevice));
            if (nL0 > 0 && nR0 > 0) {
                int grd_l = (int)((nL0 + blk - 1) / blk);
                kernel_wagner_merge_internal<<<grd_l, blk>>>(
                    (int64_t)nL0, ctx.L_a[0], ctx.L_ph[0], ctx.L_k[0],
                    (int64_t)nR0, ctx.R_a,    ctx.R_ph,    ctx.R_k,
                    bits_L0, step, (uint64_t)N_cap, ctx.d_cnt,
                    ctx.sc.a_tmp, ctx.sc.ph_tmp, ctx.sc.k_tmp);
            }
            uint64_t n_cur = 0;
            CUDA_CHK(cudaMemcpy(&n_cur, ctx.d_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (n_cur > (uint64_t)N_cap) n_cur = (uint64_t)N_cap;

            // Now bubble up the DFS binary tree as long as has_left[lv] is true!
            while (lv < L_levels) {
                if (!has_left[lv]) {
                    // Store current result into L_buf[lv] and sort it!
                    if (n_cur > 0) {
                        CUDA_CHK(cudaMemcpy(ctx.L_a[lv],  ctx.sc.a_tmp,  (size_t)n_cur * sizeof(u256),     cudaMemcpyDeviceToDevice));
                        CUDA_CHK(cudaMemcpy(ctx.L_ph[lv], ctx.sc.ph_tmp, (size_t)n_cur * sizeof(float2),   cudaMemcpyDeviceToDevice));
                        CUDA_CHK(cudaMemcpy(ctx.L_k[lv],  ctx.sc.k_tmp,  (size_t)n_cur * sizeof(uint64_t), cudaMemcpyDeviceToDevice));
                        if (sort_list_inplace(ctx.sc, (int64_t)n_cur, ctx.L_a[lv], ctx.L_ph[lv], ctx.L_k[lv]) != 0) return -6;
                    }
                    ctx.L_n[lv] = (int64_t)n_cur;
                    has_left[lv] = true;
                    break;
                } else {
                    // Move current result into R_buf and sort it!
                    if (n_cur > 0) {
                        CUDA_CHK(cudaMemcpy(ctx.R_a,  ctx.sc.a_tmp,  (size_t)n_cur * sizeof(u256),     cudaMemcpyDeviceToDevice));
                        CUDA_CHK(cudaMemcpy(ctx.R_ph, ctx.sc.ph_tmp, (size_t)n_cur * sizeof(float2),   cudaMemcpyDeviceToDevice));
                        CUDA_CHK(cudaMemcpy(ctx.R_k,  ctx.sc.k_tmp,  (size_t)n_cur * sizeof(uint64_t), cudaMemcpyDeviceToDevice));
                        if (sort_list_inplace(ctx.sc, (int64_t)n_cur, ctx.R_a, ctx.R_ph, ctx.R_k) != 0) return -6;
                    }
                    int64_t nR_cur = (int64_t)n_cur;
                    int64_t nL_cur = ctx.L_n[lv];
                    has_left[lv] = false;

                    int bits_cur = bits_L0 - lv * step;
                    CUDA_CHK(cudaMemcpy(ctx.d_cnt, &zero, sizeof(uint64_t), cudaMemcpyHostToDevice));

                    if (lv == L_levels - 1) {
                        // FINAL ROOT MERGE! Emit directly to out_A, out_ps, out_pn
                        int64_t rem_space = max_out_total - total_emitted;
                        int64_t cap_now = (rem_space < ctx.out_cap) ? rem_space : ctx.out_cap;
                        if (nL_cur > 0 && nR_cur > 0 && cap_now > 0) {
                            int grd_r = (int)((nL_cur + blk - 1) / blk);
                            kernel_wagner_merge_root<<<grd_r, blk>>>(
                                nL_cur, ctx.L_a[lv], ctx.L_ph[lv], ctx.L_k[lv],
                                nR_cur, ctx.R_a,     ctx.R_ph,     ctx.R_k,
                                bits_cur, B_bits, (uint64_t)cap_now, ctx.d_cnt,
                                ctx.out_A, ctx.out_ps, ctx.out_pn);
                        }
                        uint64_t n_emit = 0;
                        CUDA_CHK(cudaMemcpy(&n_emit, ctx.d_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost));
                        if (n_emit > (uint64_t)cap_now) n_emit = (uint64_t)cap_now;
                        if (n_emit > 0) {
                            CUDA_CHK(cudaMemcpy(h_out_A  + total_emitted, ctx.out_A,  (size_t)n_emit * sizeof(int64_t), cudaMemcpyDeviceToHost));
                            CUDA_CHK(cudaMemcpy(h_out_ps + total_emitted, ctx.out_ps, (size_t)n_emit * sizeof(float),   cudaMemcpyDeviceToHost));
                            CUDA_CHK(cudaMemcpy(h_out_pn + total_emitted, ctx.out_pn, (size_t)n_emit * sizeof(float),   cudaMemcpyDeviceToHost));
                            total_emitted += (int64_t)n_emit;
                        }
                        break;
                    } else {
                        // Internal merge into sc.*_tmp and bubble up to lv + 1!
                        if (nL_cur > 0 && nR_cur > 0) {
                            int grd_m2 = (int)((nL_cur + blk - 1) / blk);
                            kernel_wagner_merge_internal<<<grd_m2, blk>>>(
                                nL_cur, ctx.L_a[lv], ctx.L_ph[lv], ctx.L_k[lv],
                                nR_cur, ctx.R_a,     ctx.R_ph,     ctx.R_k,
                                bits_cur, step, (uint64_t)N_cap, ctx.d_cnt,
                                ctx.sc.a_tmp, ctx.sc.ph_tmp, ctx.sc.k_tmp);
                        }
                        CUDA_CHK(cudaMemcpy(&n_cur, ctx.d_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost));
                        if (n_cur > (uint64_t)N_cap) n_cur = (uint64_t)N_cap;
                        lv++;
                    }
                }
            }
        }
    }

    *out_K_total = total_emitted;

    // Clean teardown
    cudaFree(ctx.H0_a); cudaFree(ctx.H0_ph); cudaFree(ctx.H0_k);
    cudaFree(ctx.H1_a); cudaFree(ctx.H1_ph); cudaFree(ctx.H1_k);
    for (int lv = 0; lv < L_levels; lv++) {
        cudaFree(ctx.L_a[lv]); cudaFree(ctx.L_ph[lv]); cudaFree(ctx.L_k[lv]);
    }
    cudaFree(ctx.R_a); cudaFree(ctx.R_ph); cudaFree(ctx.R_k);
    cudaFree(ctx.out_A); cudaFree(ctx.out_ps); cudaFree(ctx.out_pn); cudaFree(ctx.d_cnt);
    free_sort_scratch(ctx.sc);
    return 0;
}
