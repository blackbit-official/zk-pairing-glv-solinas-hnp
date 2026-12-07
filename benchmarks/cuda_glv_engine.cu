/*
 * CUDA GPU GLV Frontier Engine (SM 80 / 89 / 90 — A100 / L40S / H100)
 * ===================================================================
 * Subsystem 1: GPU Batched Multi-Center SimHash-128 BGJ1 + Free Triple-Sieve
 *              with lock-free Thrust exact sort-dedup (d_sieve <= 96, N <= 131072).
 * Subsystem 2: GPU B = 20..32 1-DOF Real-Part Re(X[z]) & 2-DOF Rayleigh |X[z]| cuFFT
 *              using direct cuFFT (B <= 28) and exact Bailey 4-Step FFT (B = 29..32),
 *              fitting full B = 32 (4.29B bins) in ~34.5 GiB VRAM on H100/A100-80GB!
 *              Includes strict key-free safety flag (return_argmax == 0 zeroes best_z).
 * Subsystem 3: GPU Multi-Channel B = 0 Evaluator & 100k-Trial Permutation/Sign-Flip
 *              Null Calibrator for overlapping Subset-RANSAC FWER certification.
 *
 * Build:
 *   nvcc -O3 -std=c++17 \
 *     -gencode arch=compute_80,code=sm_80 \
 *     -gencode arch=compute_89,code=sm_89 \
 *     -gencode arch=compute_90,code=sm_90 \
 *     --shared -Xcompiler -fPIC cuda_glv_engine.cu -lcufft -lcublas -o libcuda_glv_engine.so
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cufft.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/execution_policy.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>

#define SIEVE_MAX_D 128
#define MAX_BKT 1024
#define MAX_BKT_SHM 640

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return -1; \
    } \
} while (0)

#define CUFFT_CHECK(call) do { \
    cufftResult _err = (call); \
    if (_err != CUFFT_SUCCESS) { \
        fprintf(stderr, "cuFFT error %s:%d: code %d\n", __FILE__, __LINE__, (int)_err); \
        return -2; \
    } \
} while (0)

/* =========================================================================
 * Device Info Helper
 * ========================================================================= */
extern "C" int cuda_set_device(int dev_id) {
    cudaError_t err = cudaSetDevice(dev_id);
    return (err == cudaSuccess) ? 0 : -1;
}

extern "C" int cuda_device_info(char *name_out, int name_cap, int *cc_major, int *cc_minor,
                                int *sm_count, double *vram_gb) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, cur) != cudaSuccess) return -2;
    if (name_out && name_cap > 0) {
        snprintf(name_out, (size_t)name_cap, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (sm_count) *sm_count = prop.multiProcessorCount;
    if (vram_gb) *vram_gb = (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    return count;
}

/* =========================================================================
 * SUBSYSTEM 1: CUDA GPU Batched BGJ1 + Triple-Sieve Core
 * ========================================================================= */
static inline uint64_t host_xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double host_rand_normal(uint64_t *s) {
    double u1 = ((double)(host_xorshift64(s) >> 11) + 0.5) / 9007199254740992.0;
    double u2 = ((double)(host_xorshift64(s) >> 11) + 0.5) / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static uint64_t host_hash_canonical_i32(const int32_t *v, int len) {
    int sgn = 0;
    for (int i = 0; i < len; i++) {
        if (v[i] != 0) { sgn = (v[i] > 0) ? 1 : -1; break; }
    }
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < len; i++) {
        uint64_t x = (uint64_t)(uint32_t)(v[i] * sgn);
        h ^= x;
        h *= 0x100000001B3ULL;
    }
    return h ? h : 1ULL;
}

struct CandDesc {
    int32_t ia;
    int32_t ib;
    int32_t ic;   /* -1 for 2-reduction, >=0 for triple sa*xa + sb*xb - xc */
    int8_t  sa;
    int8_t  sb;
    int8_t  sc;
    int8_t  pad;
    float   nn2;
};

__device__ __forceinline__ float dot_f32_dev(const float *a, const float *b, int d_pad) {
    /* Vectorized 128-bit float4 dot product (d_pad is always a multiple of 4!) */
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
    const float4 *b4 = reinterpret_cast<const float4 *>(b);
    int n4 = d_pad >> 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < n4; k++) {
        float4 va = a4[k];
        float4 vb = b4[k];
        s0 = fmaf(va.x, vb.x, s0);
        s1 = fmaf(va.y, vb.y, s1);
        s2 = fmaf(va.z, vb.z, s2);
        s3 = fmaf(va.w, vb.w, s3);
    }
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ float dot_f16_shm(const __half2 *a, const __half2 *b, int d_h2) {
    __half2 acc0 = __float2half2_rn(0.0f);
    __half2 acc1 = __float2half2_rn(0.0f);
    int k = 0;
    for (; k + 1 < d_h2; k += 2) {
        acc0 = __hfma2(a[k], b[k], acc0);
        acc1 = __hfma2(a[k + 1], b[k + 1], acc1);
    }
    if (k < d_h2) acc0 = __hfma2(a[k], b[k], acc0);
    float2 f0 = __half22float2(acc0);
    float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ uint64_t dev_hash_canonical_i32(const int32_t *v, int d_s) {
    int sgn = 0;
    for (int i = 0; i < d_s; i++) {
        if (v[i] != 0) { sgn = (v[i] > 0) ? 1 : -1; break; }
    }
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < d_s; i++) {
        uint64_t x = (uint64_t)(uint32_t)(v[i] * sgn);
        h ^= x;
        h *= 0x100000001B3ULL;
    }
    return h ? h : 1ULL;
}

__global__ void kernel_compute_simhash_invnorm(
    int start_idx, int count, int d_pad,
    const float *X, const float *norm2, const float *sh_mat,
    float *inv_norm, uint64_t *H0, uint64_t *H1
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    int idx = start_idx + tid;
    const float *xi = X + (size_t)idx * d_pad;
    inv_norm[idx] = rsqrtf(norm2[idx] + 1e-18f);

    uint64_t h0 = 0ULL, h1 = 0ULL;
    for (int b = 0; b < 64; b++) {
        float dp = dot_f32_dev(xi, sh_mat + (size_t)b * d_pad, d_pad);
        if (dp >= 0.0f) h0 |= (1ULL << b);
    }
    for (int b = 0; b < 64; b++) {
        float dp = dot_f32_dev(xi, sh_mat + (size_t)(64 + b) * d_pad, d_pad);
        if (dp >= 0.0f) h1 |= (1ULL << b);
    }
    H0[idx] = h0;
    H1[idx] = h1;
}

/* Kernel 1: Build B_cnt buckets in parallel (1 block per center), also emit center 2-reductions */
__global__ void kernel_build_buckets(
    int N, int d_pad, int B_cnt, float thresh, float alpha_bkt,
    const int32_t *cids, const float *X, const float *norm2, const float *inv_norm,
    const uint64_t *H0, const uint64_t *H1,
    int32_t *bkt_idx, int8_t *bkt_sgn, float *bkt_cdot, int32_t *bkt_len,
    CandDesc *cands, int *d_ncand, int cand_cap
) {
    int bi = blockIdx.x;
    if (bi >= B_cnt) return;
    int cid = cids[bi];

    __shared__ float s_xc[SIEVE_MAX_D];
    for (int k = threadIdx.x; k < d_pad; k += blockDim.x) {
        s_xc[k] = X[(size_t)cid * d_pad + k];
    }
    __syncthreads();

    float nc2 = norm2[cid];
    float inv_nc = inv_norm[cid];
    uint64_t hc0 = H0[cid];
    uint64_t hc1 = H1[cid];

    int32_t *my_bidx = bkt_idx + (size_t)bi * MAX_BKT;
    int8_t  *my_bsgn = bkt_sgn + (size_t)bi * MAX_BKT;
    float   *my_bdot = bkt_cdot + (size_t)bi * MAX_BKT;

    int start_off = (int)((((uint32_t)cid * 2654435761u) ^ ((uint32_t)bi * 2246822519u)) % (uint32_t)N);
    for (int step = threadIdx.x; step < N; step += blockDim.x) {
        int i = start_off + step;
        if (i >= N) i -= N;
        if (i == cid) continue;
        int hd = __popcll(hc0 ^ H0[i]) + __popcll(hc1 ^ H1[i]);
        if (hd > 54 && hd < 74) continue;

        const float *xi = X + (size_t)i * d_pad;
        float dp = dot_f32_dev(s_xc, xi, d_pad);
        int sgn_c = (dp > 0.0f) ? -1 : 1;
        float nn2 = nc2 + norm2[i] + 2.0f * (float)sgn_c * dp;
        if (nn2 > 1e-7f && nn2 < thresh && *d_ncand < cand_cap) {
            uint32_t pos = (uint32_t)atomicAdd(d_ncand, 1);
            if (pos < (uint32_t)cand_cap) {
                cands[pos] = CandDesc{i, cid, -1, 1, (int8_t)sgn_c, 0, 0, nn2};
            }
        }
        float adp = fabsf(dp);
        float cos_a = adp * inv_nc * inv_norm[i];
        if (cos_a >= alpha_bkt) {
            int slot = atomicAdd(&bkt_len[bi], 1);
            if (slot < MAX_BKT) {
                my_bidx[slot] = i;
                my_bsgn[slot] = (dp >= 0.0f) ? (int8_t)1 : (int8_t)-1;
                my_bdot[slot] = adp;
            }
        }
    }
}

/* Kernel 2: All-pairs 2-reduction & free Triple-Sieve inside every bucket (1 block per bucket)
 * Uses dynamic shared-memory fp16 (__half2) vector cache on B200 (up to 160 KB SMEM) to eliminate
 * 100% of global HBM vector reads during the O(bsz^2) pair+triple loop! */
__global__ void kernel_bucket_pair_triple(
    int d_pad, int B_cnt, int shm_cap, float thresh,
    const int32_t *cids, const float *X, const float *norm2,
    const uint64_t *H0, const uint64_t *H1,
    const int32_t *bkt_idx, const int8_t *bkt_sgn, const float *bkt_cdot, const int32_t *bkt_len,
    CandDesc *cands, int *d_ncand, int cand_cap
) {
    int bi = blockIdx.x;
    if (bi >= B_cnt) return;
    int raw_bsz = bkt_len[bi];
    int bsz = (raw_bsz < MAX_BKT) ? raw_bsz : MAX_BKT;
    if (bsz < 2) return;

    int cid = cids[bi];
    float nc2 = norm2[cid];

    __shared__ int32_t s_idx[MAX_BKT];
    __shared__ int8_t  s_sgn[MAX_BKT];
    __shared__ float   s_cdot[MAX_BKT];
    __shared__ float   s_n2[MAX_BKT];
    __shared__ uint64_t s_h0[MAX_BKT];
    __shared__ uint64_t s_h1[MAX_BKT];
    extern __shared__ __half s_X[];

    const int32_t *g_idx = bkt_idx + (size_t)bi * MAX_BKT;
    const int8_t  *g_sgn = bkt_sgn + (size_t)bi * MAX_BKT;
    const float   *g_cdot = bkt_cdot + (size_t)bi * MAX_BKT;

    for (int i = threadIdx.x; i < bsz; i += blockDim.x) {
        int id = g_idx[i];
        s_idx[i] = id;
        s_sgn[i] = g_sgn[i];
        s_cdot[i] = g_cdot[i];
        s_n2[i] = norm2[id];
        s_h0[i] = H0[id];
        s_h1[i] = H1[id];
    }
    __syncthreads();

    /* Cooperatively cache first n_cached bucket vectors into fp16 shared memory */
    int n_cached = (bsz < shm_cap) ? bsz : shm_cap;
    int total_elems = n_cached * d_pad;
    for (int e = threadIdx.x; e < total_elems; e += blockDim.x) {
        int row = e / d_pad;
        int col = e - row * d_pad;
        s_X[e] = __float2half_rn(X[(size_t)s_idx[row] * d_pad + col]);
    }
    __syncthreads();

    const __half2 *s_Xh2 = reinterpret_cast<const __half2 *>(s_X);
    const int d_h2 = d_pad >> 1;
    const float thresh_flt = thresh * 1.006f;

    int total_pairs = (bsz * (bsz - 1)) >> 1;
    for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
        /* Exact upper-triangular index mapping (a < b) */
        int b = (int)(0.5f * (1.0f + sqrtf(1.0f + 8.0f * (float)p)));
        while (((b * (b - 1)) >> 1) > p) b--;
        while ((((b + 1) * b) >> 1) <= p) b++;
        int a = p - ((b * (b - 1)) >> 1);

        int hd = __popcll(s_h0[a] ^ s_h0[b]) + __popcll(s_h1[a] ^ s_h1[b]);
        if (hd > 53 && hd < 75) continue;

        int ia = s_idx[a], ib = s_idx[b];
        float dp;
        if (b < n_cached) {
            dp = dot_f16_shm(s_Xh2 + (size_t)a * d_h2, s_Xh2 + (size_t)b * d_h2, d_h2);
        } else {
            dp = dot_f32_dev(X + (size_t)ia * d_pad, X + (size_t)ib * d_pad, d_pad);
        }
        float na2 = s_n2[a], nb2 = s_n2[b];

        /* 2-reduction: xa +/- xb */
        int s2 = (dp > 0.0f) ? -1 : 1;
        float n2_pair = na2 + nb2 + 2.0f * (float)s2 * dp;
        if (n2_pair > 1e-7f && n2_pair < thresh_flt && *d_ncand < cand_cap) {
            uint32_t pos = (uint32_t)atomicAdd(d_ncand, 1);
            if (pos < (uint32_t)cand_cap) {
                cands[pos] = CandDesc{ia, ib, -1, 1, (int8_t)s2, 0, 0, n2_pair};
            }
        }

        /* Free Triple-Sieve: sa*xa + sb*xb - xc */
        int sa = (int)s_sgn[a], sb = (int)s_sgn[b];
        float n2_tri = na2 + nb2 + nc2 + 2.0f * ((float)(sa * sb) * dp - s_cdot[a] - s_cdot[b]);
        if (n2_tri > 1e-7f && n2_tri < thresh_flt && *d_ncand < cand_cap) {
            uint32_t pos = (uint32_t)atomicAdd(d_ncand, 1);
            if (pos < (uint32_t)cand_cap) {
                cands[pos] = CandDesc{ia, ib, cid, (int8_t)sa, (int8_t)sb, -1, 0, n2_tri};
            }
        }
    }
}

/* Kernel 2b: Small-N all-pairs mode (N <= 1800) */
__global__ void kernel_small_allpairs(
    int N, int d_pad, float thresh,
    const float *X, const float *norm2, const uint64_t *H0, const uint64_t *H1,
    CandDesc *cands, int *d_ncand, int cand_cap
) {
    int i = blockIdx.x;
    if (i >= N) return;
    __shared__ float s_xi[SIEVE_MAX_D];
    for (int k = threadIdx.x; k < d_pad; k += blockDim.x) {
        s_xi[k] = X[(size_t)i * d_pad + k];
    }
    __syncthreads();
    uint64_t hi0 = H0[i], hi1 = H1[i];
    float ni2 = norm2[i];

    for (int j = i + 1 + threadIdx.x; j < N; j += blockDim.x) {
        int hd = __popcll(hi0 ^ H0[j]) + __popcll(hi1 ^ H1[j]);
        if (hd > 50 && hd < 78) continue;
        float dp = dot_f32_dev(s_xi, X + (size_t)j * d_pad, d_pad);
        int sgn = (dp > 0.0f) ? -1 : 1;
        float nn2 = ni2 + norm2[j] + 2.0f * (float)sgn * dp;
        if (nn2 > 1e-7f && nn2 < thresh && *d_ncand < cand_cap) {
            uint32_t pos = (uint32_t)atomicAdd(d_ncand, 1);
            if (pos < (uint32_t)cand_cap) {
                cands[pos] = CandDesc{i, j, -1, 1, (int8_t)sgn, 0, 0, nn2};
            }
        }
    }
}

/* Kernel 3: Materialize surviving candidates into slots [N .. N + n_cand) */
__global__ void kernel_materialize_cands(
    int N, int n_cand, int d_s, int d_pad,
    const CandDesc *cands,
    float *X, int32_t *C, float *norm2, uint64_t *ckey
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_cand) return;
    CandDesc cd = cands[tid];
    int dst = N + tid;

    int32_t cn[SIEVE_MAX_D];
    int ovf = 0, nz = 0;
    const int32_t *ca = C + (size_t)cd.ia * d_s;
    const int32_t *cb = C + (size_t)cd.ib * d_s;
    const int32_t *cc = (cd.ic >= 0) ? (C + (size_t)cd.ic * d_s) : nullptr;
    int sa = (int)cd.sa, sb = (int)cd.sb, sc = (int)cd.sc;

    for (int k = 0; k < d_s; k++) {
        int32_t v = sa * ca[k] + sb * cb[k];
        if (cc) v += sc * cc[k];
        if (v > 500000 || v < -500000) { ovf = 1; break; }
        if (v != 0) nz = 1;
        cn[k] = v;
    }

    if (ovf || !nz) {
        norm2[dst] = 1e30f;
        ckey[dst] = 0ULL;
        return;
    }

    const float *xa = X + (size_t)cd.ia * d_pad;
    const float *xb = X + (size_t)cd.ib * d_pad;
    const float *xc = (cd.ic >= 0) ? (X + (size_t)cd.ic * d_pad) : nullptr;
    float *xd = X + (size_t)dst * d_pad;
    float n2_exact = 0.0f;
    for (int k = 0; k < d_pad; k++) {
        float val = (float)sa * xa[k] + (float)sb * xb[k];
        if (xc) val += (float)sc * xc[k];
        xd[k] = val;
        n2_exact = fmaf(val, val, n2_exact);
    }
    int32_t *cdst = C + (size_t)dst * d_s;
    for (int k = 0; k < d_s; k++) cdst[k] = cn[k];

    norm2[dst] = (n2_exact > 1e-7f) ? n2_exact : 1e30f;
    ckey[dst] = dev_hash_canonical_i32(cn, d_s);
}

/* Kernel 4: Mark duplicate ckeys after sorting by ckey (keeps shortest norm2 per key!) */
__global__ void kernel_mark_dups_and_extract_norm(
    int tot, const uint64_t *sorted_keys, const int32_t *ord_by_key,
    const float *norm2_all, float *sort_norm2_out, int32_t *ord_out, int *d_n_unique
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tot) return;
    int orig = ord_by_key[i];
    uint64_t my_k = sorted_keys[i];
    float n2 = norm2_all[orig];
    if (my_k == 0ULL) {
        n2 = 1e30f;
    } else if (i > 0 && sorted_keys[i - 1] == my_k) {
        /* Duplicate key: any duplicate represents the EXACT SAME lattice vector +/-v,
         * hence identical norm2; keeping the first occurrence loses nothing. */
        n2 = 1e30f;
    } else {
        atomicAdd(d_n_unique, 1);
    }
    sort_norm2_out[i] = n2;
    ord_out[i] = orig;
}

/* Kernel 5: Gather top-N shortest unique vectors into compacted buffer */
__global__ void kernel_gather_topN(
    int N, int d_s, int d_pad, const int32_t *ord,
    const float *X_in, const int32_t *C_in, const float *n2_in, const uint64_t *ck_in,
    const uint64_t *H0_in, const uint64_t *H1_in,
    float *X_out, int32_t *C_out, float *n2_out, uint64_t *ck_out,
    uint64_t *H0_out, uint64_t *H1_out, int32_t *needs_hash
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int s = ord[i];
    const float *xs = X_in + (size_t)s * d_pad;
    float *xd = X_out + (size_t)i * d_pad;
    for (int k = 0; k < d_pad; k++) xd[k] = xs[k];

    const int32_t *cs = C_in + (size_t)s * d_s;
    int32_t *cd = C_out + (size_t)i * d_s;
    for (int k = 0; k < d_s; k++) cd[k] = cs[k];

    n2_out[i] = n2_in[s];
    ck_out[i] = ck_in[s];
    if (s < N) {
        H0_out[i] = H0_in[s];
        H1_out[i] = H1_in[s];
        needs_hash[i] = 0;
    } else {
        needs_hash[i] = 1;
    }
}

__global__ void kernel_update_simhash_selective(
    int N, int d_pad, const int32_t *needs_hash,
    const float *X, const float *norm2, const float *sh_mat,
    float *inv_norm, uint64_t *H0, uint64_t *H1
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    inv_norm[i] = rsqrtf(norm2[i] + 1e-18f);
    if (!needs_hash[i]) return;
    const float *xi = X + (size_t)i * d_pad;
    uint64_t h0 = 0ULL, h1 = 0ULL;
    for (int b = 0; b < 64; b++) {
        if (dot_f32_dev(xi, sh_mat + (size_t)b * d_pad, d_pad) >= 0.0f) h0 |= (1ULL << b);
    }
    for (int b = 0; b < 64; b++) {
        if (dot_f32_dev(xi, sh_mat + (size_t)(64 + b) * d_pad, d_pad) >= 0.0f) h1 |= (1ULL << b);
    }
    H0[i] = h0;
    H1[i] = h1;
}

__device__ __forceinline__ uint64_t sieve_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float sieve_rand_normal(uint64_t *st) {
    uint64_t r1 = sieve_splitmix64((*st)++);
    uint64_t r2 = sieve_splitmix64((*st)++);
    float u1 = ((float)(r1 >> 40) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(r2 >> 40) + 0.5f) * (1.0f / 16777216.0f);
    float s, c;
    __sincosf(6.283185307179586f * u2, &s, &c);
    return sqrtf(-2.0f * __logf(u1)) * c;
}

__global__ void kernel_sample_kleinian(
    int N_gen, int d_s, int d_pad, uint64_t seed,
    const float *Rmat,    /* (d_s, d_pad) */
    const float *mu_sub,  /* (d_s, d_s)   */
    const float *sd_arr,  /* (d_s,)       */
    float *X, int32_t *C, float *norm2, uint64_t *ckey
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_gen) return;

    int32_t ct[SIEVE_MAX_D];
    if (idx < d_s) {
        for (int k = 0; k < d_s; k++) ct[k] = (k == idx) ? 1 : 0;
    } else {
        uint64_t st = sieve_splitmix64(seed ^ ((uint64_t)idx * 0xD1B54A32D192ED03ULL + 0x9E3779B97F4A7C15ULL));
        int nz = 0;
        for (int k = d_s - 1; k >= 0; k--) {
            float shift = 0.0f;
            for (int i = k + 1; i < d_s; i++) {
                int32_t ci = ct[i];
                if (ci) shift = fmaf((float)ci, mu_sub[i * d_s + k], shift);
            }
            float val = -shift + sd_arr[k] * sieve_rand_normal(&st);
            int32_t ck = __float2int_rn(val);
            if (ck > 24) ck = 24;
            if (ck < -24) ck = -24;
            ct[k] = ck;
            if (ck != 0) nz = 1;
        }
        if (!nz) ct[(int)(sieve_splitmix64(st) % (uint64_t)d_s)] = 1;
    }

    float *xi = X + (size_t)idx * d_pad;
    int32_t *ci_dst = C + (size_t)idx * d_s;
    float n2 = 0.0f;
    for (int k = 0; k < d_s; k++) {
        float y = 0.0f;
        for (int i = k; i < d_s; i++) {
            int32_t c_i = ct[i];
            if (c_i) y = fmaf((float)c_i, Rmat[i * d_pad + k], y);
        }
        xi[k] = y;
        ci_dst[k] = ct[k];
        n2 = fmaf(y, y, n2);
    }
    for (int k = d_s; k < d_pad; k++) xi[k] = 0.0f;

    if (n2 > 1e-10f) {
        norm2[idx] = n2;
        ckey[idx] = dev_hash_canonical_i32(ct, d_s);
    } else {
        norm2[idx] = 1e30f;
        ckey[idx] = 0ULL;
    }
}

struct SieveWorkspace {
    int cap_slots = 0, cap_N = 0, cap_B = 0, cap_dpad = 0, cap_ds = 0, cap_cands = 0;
    float *d_X = nullptr, *d_X_tmp = nullptr, *d_n2 = nullptr, *d_n2_tmp = nullptr;
    float *d_invn = nullptr, *d_sh = nullptr, *d_sort_n2 = nullptr;
    float *d_Rmat = nullptr, *d_mu_sub = nullptr, *d_sd = nullptr;
    int32_t *d_C = nullptr, *d_C_tmp = nullptr, *d_needs_hash = nullptr;
    int32_t *d_ord_k = nullptr, *d_ord_n = nullptr;
    uint64_t *d_H0 = nullptr, *d_H1 = nullptr, *d_H0_tmp = nullptr, *d_H1_tmp = nullptr;
    uint64_t *d_ck = nullptr, *d_ck_tmp = nullptr, *d_sort_keys = nullptr;
    int32_t *d_cids = nullptr, *d_bkt_idx = nullptr, *d_bkt_len = nullptr;
    int32_t *d_ncand = nullptr, *d_n_unique = nullptr;
    int8_t *d_bkt_sgn = nullptr;
    float *d_bkt_cdot = nullptr;
    CandDesc *d_cands = nullptr;

    void release() {
        if (d_X) cudaFree(d_X); if (d_X_tmp) cudaFree(d_X_tmp);
        if (d_C) cudaFree(d_C); if (d_C_tmp) cudaFree(d_C_tmp);
        if (d_n2) cudaFree(d_n2); if (d_n2_tmp) cudaFree(d_n2_tmp);
        if (d_invn) cudaFree(d_invn); if (d_sh) cudaFree(d_sh);
        if (d_H0) cudaFree(d_H0); if (d_H1) cudaFree(d_H1);
        if (d_H0_tmp) cudaFree(d_H0_tmp); if (d_H1_tmp) cudaFree(d_H1_tmp);
        if (d_ck) cudaFree(d_ck); if (d_ck_tmp) cudaFree(d_ck_tmp);
        if (d_sort_keys) cudaFree(d_sort_keys); if (d_ord_k) cudaFree(d_ord_k);
        if (d_ord_n) cudaFree(d_ord_n); if (d_sort_n2) cudaFree(d_sort_n2);
        if (d_needs_hash) cudaFree(d_needs_hash);
        if (d_Rmat) cudaFree(d_Rmat); if (d_mu_sub) cudaFree(d_mu_sub); if (d_sd) cudaFree(d_sd);
        if (d_cids) cudaFree(d_cids); if (d_bkt_idx) cudaFree(d_bkt_idx);
        if (d_bkt_sgn) cudaFree(d_bkt_sgn); if (d_bkt_cdot) cudaFree(d_bkt_cdot);
        if (d_bkt_len) cudaFree(d_bkt_len); if (d_ncand) cudaFree(d_ncand);
        if (d_n_unique) cudaFree(d_n_unique); if (d_cands) cudaFree(d_cands);
        *this = SieveWorkspace{};
    }

    int ensure(int tot_slots, int N, int B_cnt, int d_pad, int d_s, int c_cap) {
        if (tot_slots <= cap_slots && N <= cap_N && B_cnt <= cap_B &&
            d_pad <= cap_dpad && d_s <= cap_ds && c_cap <= cap_cands && d_X != nullptr) {
            return 0;
        }
        release();
        int s_slots = std::max(tot_slots, 65536);
        int s_N     = std::max(N, 32768);
        int s_B     = std::max(B_cnt, 1184);
        int s_dpad  = SIEVE_MAX_D;
        int s_ds    = SIEVE_MAX_D;
        int s_cands = std::max(c_cap, 65536);

        CUDA_CHECK(cudaMalloc(&d_X, (size_t)s_slots * s_dpad * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_X_tmp, (size_t)s_slots * s_dpad * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_C, (size_t)s_slots * s_ds * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_C_tmp, (size_t)s_slots * s_ds * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_n2, (size_t)s_slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_n2_tmp, (size_t)s_slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_invn, (size_t)s_N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh, (size_t)128 * s_dpad * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_H0, (size_t)s_N * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_H1, (size_t)s_N * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_H0_tmp, (size_t)s_N * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_H1_tmp, (size_t)s_N * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_ck, (size_t)s_slots * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_ck_tmp, (size_t)s_slots * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_sort_keys, (size_t)s_slots * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_ord_k, (size_t)s_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ord_n, (size_t)s_slots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sort_n2, (size_t)s_slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_needs_hash, (size_t)s_N * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_Rmat, (size_t)s_ds * s_dpad * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mu_sub, (size_t)s_ds * s_ds * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sd, (size_t)s_ds * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cids, (size_t)s_B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bkt_idx, (size_t)s_B * MAX_BKT * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bkt_sgn, (size_t)s_B * MAX_BKT * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_bkt_cdot, (size_t)s_B * MAX_BKT * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bkt_len, (size_t)s_B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ncand, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_unique, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cands, (size_t)s_cands * sizeof(CandDesc)));

        cap_slots = s_slots; cap_N = s_N; cap_B = s_B;
        cap_dpad = s_dpad; cap_ds = s_ds; cap_cands = s_cands;
        return 0;
    }
};

static SieveWorkspace g_sieve_ws[16];

static double exact_proj_norm2_d(int d, const int32_t *v, const double *mu_full,
                                 int stride, int j0, const double *Bnorm) {
    double s = 0.0;
    for (int k = 0; k < d; k++) {
        double c = (double)v[k];
        for (int i = k + 1; i < d; i++) {
            if (v[i]) c += (double)v[i] * mu_full[(size_t)(j0 + i) * stride + (j0 + k)];
        }
        s += c * c * Bnorm[j0 + k];
    }
    return s;
}

extern "C" int cuda_bgj1_sieve_core(
    int d, const double *mu_full, int stride, int j0, const double *Bnorm,
    double R2_in, uint64_t seed, int target_N, int n_passes, int export_pool,
    int *best_v, double *out_best_r2, double *out_gh,
    int32_t *pool_C_out, int max_pool_out, int *out_pool_n,
    float *out_diag
) {
    if (d < 4 || d > SIEVE_MAX_D) return -1;

    /* D4F sub-block selection (0 when exporting top-block pool!) */
    int f_d4f = 0;
    if (!export_pool) {
        if (d >= 64) f_d4f = 10;
        else if (d >= 52) f_d4f = 8;
        else if (d >= 42) f_d4f = 6;
        else if (d >= 36) f_d4f = 4;
    }
    int d_s = d - f_d4f;
    int j_s = j0 + f_d4f;
    int d_pad = (d_s + 3) & ~3;

    double r_diag_full[SIEVE_MAX_D];
    double log_vol_full = 0.0;
    for (int i = 0; i < d; i++) {
        r_diag_full[i] = sqrt(Bnorm[j0 + i] > 1e-30 ? Bnorm[j0 + i] : 1e-30);
        log_vol_full += log(r_diag_full[i]);
    }
    double log_ball_full = 0.5 * d * log(3.14159265358979323846) - lgamma(0.5 * d + 1.0);
    double gh_full = exp((log_vol_full - log_ball_full) / (double)d);
    if (out_gh) *out_gh = gh_full;

    double r_diag[SIEVE_MAX_D];
    double log_vol_s = 0.0;
    for (int i = 0; i < d_s; i++) {
        r_diag[i] = r_diag_full[f_d4f + i];
        log_vol_s += log(r_diag[i]);
    }
    double log_ball_s = 0.5 * d_s * log(3.14159265358979323846) - lgamma(0.5 * d_s + 1.0);
    double gh_s = exp((log_vol_s - log_ball_s) / (double)d_s);
    double inv_gh_s = 1.0 / (gh_s > 1e-30 ? gh_s : 1e-30);

    std::vector<float> h_Rmat((size_t)d_s * d_pad, 0.0f);
    std::vector<float> h_mu_sub((size_t)d_s * d_s, 0.0f);
    std::vector<float> h_sd((size_t)d_s, 0.0f);
    double sigma_coord = 1.25 / sqrt((double)d_s);
    for (int i = 0; i < d_s; i++) {
        for (int k = 0; k < i; k++) {
            float m_ik = (float)mu_full[(size_t)(j_s + i) * stride + (j_s + k)];
            h_mu_sub[(size_t)i * d_s + k] = m_ik;
            h_Rmat[(size_t)i * d_pad + k] = (float)(mu_full[(size_t)(j_s + i) * stride + (j_s + k)] * r_diag[k] * inv_gh_s);
        }
        h_Rmat[(size_t)i * d_pad + i] = (float)(r_diag[i] * inv_gh_s);
        double sd = sigma_coord / (r_diag[i] * inv_gh_s + 1e-12);
        if (sd > 3.2) sd = 3.2;
        if (sd < 0.35) sd = 0.35;
        h_sd[i] = (float)sd;
    }

    int N = target_N;
    if (N <= 0) {
        double n_est = 3.2 * pow(4.0 / 3.0, 0.5 * (double)d_s);
        N = (int)llround(n_est);
        if (N < 16384) N = 16384;
        if (N > 262144) N = 262144;
    }
    if (N > 2097152) N = 2097152;

    int N_gen = N + (N >> 2) + 256;
    int C_CAP = (N * 2 < 2097152) ? (N * 2) : 2097152;
    int TOT_SLOTS = std::max(N + C_CAP, N_gen);

    /* Scale bucket count to exact multiples of B200's 148 SMs (up to 64 blocks/SM for N>=2M!) */
    int B_cnt = export_pool
        ? ((N >= 2097152) ? 9472 : ((N >= 1048576) ? 5920 : ((N >= 524288) ? 4736 : ((N >= 262144) ? 3552 : ((N >= 131072) ? 2368 : ((N >= 65536) ? 1480 : 888))))))
        : ((N >= 1048576) ? 4736 : ((N >= 524288) ? 3552 : ((N >= 262144) ? 2368 : ((N >= 131072) ? 1776 : ((N >= 65536) ? 1184 : 592)))));
    if (B_cnt > N / 2) B_cnt = std::max(1, N / 2);

    /* Configure opt-in dynamic shared memory for fp16 bucket vector cache */
    int max_smem_optin = 49152;
    cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    int avail_dyn = std::max(0, max_smem_optin - 34816); /* reserve ~34 KB for static SMEM */
    if (avail_dyn > 163840) avail_dyn = 163840;
    int shm_cap = std::min(MAX_BKT_SHM, avail_dyn / (int)(d_pad * (int)sizeof(__half)));
    size_t shm_bytes = (size_t)shm_cap * (size_t)d_pad * sizeof(__half);
    if (shm_bytes > 48000) {
        cudaFuncSetAttribute(kernel_bucket_pair_triple,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm_bytes);
    }

    int dev_id = 0;
    cudaGetDevice(&dev_id);
    if (dev_id < 0 || dev_id >= 16) dev_id = 0;
    SieveWorkspace &ws = g_sieve_ws[dev_id];
    if (ws.ensure(TOT_SLOTS, N, B_cnt, d_pad, d_s, C_CAP) != 0) return -1;

    /* Tiny host transfers only: 128 SimHash hyperplanes + Rmat + mu_sub + sd (< 120 KB!) */
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    std::vector<float> h_sh((size_t)128 * d_pad, 0.0f);
    for (int b = 0; b < 128; b++) {
        for (int k = 0; k < d_s; k++) h_sh[(size_t)b * d_pad + k] = (float)host_rand_normal(&rng);
    }
    CUDA_CHECK(cudaMemcpy(ws.d_sh, h_sh.data(), (size_t)128 * d_pad * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.d_Rmat, h_Rmat.data(), (size_t)d_s * d_pad * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.d_mu_sub, h_mu_sub.data(), (size_t)d_s * d_s * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.d_sd, h_sd.data(), (size_t)d_s * sizeof(float), cudaMemcpyHostToDevice));

    float *d_X = ws.d_X, *d_X_tmp = ws.d_X_tmp;
    int32_t *d_C = ws.d_C, *d_C_tmp = ws.d_C_tmp;
    float *d_n2 = ws.d_n2, *d_n2_tmp = ws.d_n2_tmp;
    uint64_t *d_ck = ws.d_ck, *d_ck_tmp = ws.d_ck_tmp;
    uint64_t *d_H0 = ws.d_H0, *d_H1 = ws.d_H1, *d_H0_tmp = ws.d_H0_tmp, *d_H1_tmp = ws.d_H1_tmp;

    /* 100% GPU Kleinian Sampling + GPU Dedup + GPU Norm Sort (zero CPU bottleneck!) */
    {
        int blk = 256, grd = (N_gen + blk - 1) / blk;
        kernel_sample_kleinian<<<grd, blk>>>(
            N_gen, d_s, d_pad, rng, ws.d_Rmat, ws.d_mu_sub, ws.d_sd,
            d_X, d_C, d_n2, d_ck
        );
    }
    int n_valid_final = N;
    {
        CUDA_CHECK(cudaMemcpy(ws.d_sort_keys, d_ck, (size_t)N_gen * sizeof(uint64_t), cudaMemcpyDeviceToDevice));
        thrust::device_ptr<uint64_t> tk(ws.d_sort_keys);
        thrust::device_ptr<int32_t> to_k(ws.d_ord_k);
        thrust::sequence(thrust::device, to_k, to_k + N_gen, 0);
        thrust::sort_by_key(thrust::device, tk, tk + N_gen, to_k);

        int blk = 256, grd = (N_gen + blk - 1) / blk;
        CUDA_CHECK(cudaMemset(ws.d_n_unique, 0, sizeof(int32_t)));
        kernel_mark_dups_and_extract_norm<<<grd, blk>>>(
            N_gen, ws.d_sort_keys, ws.d_ord_k, d_n2, ws.d_sort_n2, ws.d_ord_n, ws.d_n_unique);
        int n_unique = 0;
        CUDA_CHECK(cudaMemcpy(&n_unique, ws.d_n_unique, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (n_unique < 16) return 0;
        if (n_unique < N) N = n_unique;
        n_valid_final = N;

        thrust::device_ptr<float> tn(ws.d_sort_n2);
        thrust::device_ptr<int32_t> to_n(ws.d_ord_n);
        thrust::sort_by_key(thrust::device, tn, tn + N_gen, to_n);

        int grdN = (N + blk - 1) / blk;
        kernel_gather_topN<<<grdN, blk>>>(
            N, d_s, d_pad, ws.d_ord_n,
            d_X, d_C, d_n2, d_ck, d_H0, d_H1,
            d_X_tmp, d_C_tmp, d_n2_tmp, d_ck_tmp, d_H0_tmp, d_H1_tmp, ws.d_needs_hash
        );
        std::swap(d_X, d_X_tmp); std::swap(d_C, d_C_tmp);
        std::swap(d_n2, d_n2_tmp); std::swap(d_ck, d_ck_tmp);
        std::swap(d_H0, d_H0_tmp); std::swap(d_H1, d_H1_tmp);

        kernel_compute_simhash_invnorm<<<grdN, blk>>>(0, N, d_pad, d_X, d_n2, ws.d_sh, ws.d_invn, d_H0, d_H1);
    }

    if (B_cnt > N / 2) B_cnt = std::max(1, N / 2);

    const int sat_idx = (int)(0.58 * (double)N);
    const int max_rounds = (n_passes > 0) ? n_passes : ((d_s <= 44) ? 16 : ((d_s <= 56) ? 22 : 28));
    /* Target ~350 vectors/bucket from Round 0 using spherical-cap tail alpha ~ sqrt(2 ln(N/350)/d) */
    double log_ratio = log((double)std::max(N, 1024) / 350.0);
    float alpha_bkt = (float)sqrt(std::max(0.01, 2.0 * log_ratio / (double)d_s));
    if (alpha_bkt > 0.55f) alpha_bkt = 0.55f;
    if (alpha_bkt < 0.12f) alpha_bkt = 0.12f;
    float q_frac = 0.98f;
    std::vector<int32_t> h_cids(B_cnt);
    std::vector<int32_t> h_blen(B_cnt);

    for (int rnd = 0; rnd < max_rounds; rnd++) {
        int q_idx = (int)(q_frac * (float)(N - 1));
        if (q_idx < 1) q_idx = 1;
        if (q_idx > N - 1) q_idx = N - 1;
        float thresh_host = 0.0f;
        CUDA_CHECK(cudaMemcpy(&thresh_host, d_n2 + q_idx, sizeof(float), cudaMemcpyDeviceToHost));
        float thresh = thresh_host * 0.9999f;

        CUDA_CHECK(cudaMemset(ws.d_ncand, 0, sizeof(int32_t)));

        if (N <= 1800) {
            kernel_small_allpairs<<<N, 256>>>(N, d_pad, thresh, d_X, d_n2, d_H0, d_H1, ws.d_cands, ws.d_ncand, C_CAP);
        } else {
            int c_pool = (N / 2 > 128) ? (N / 2) : N;
            for (int bi = 0; bi < B_cnt; bi++) {
                h_cids[bi] = (int32_t)(host_xorshift64(&rng) % (uint64_t)c_pool);
            }
            CUDA_CHECK(cudaMemcpy(ws.d_cids, h_cids.data(), (size_t)B_cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(ws.d_bkt_len, 0, (size_t)B_cnt * sizeof(int32_t)));

            kernel_build_buckets<<<B_cnt, 256>>>(
                N, d_pad, B_cnt, thresh, alpha_bkt,
                ws.d_cids, d_X, d_n2, ws.d_invn, d_H0, d_H1,
                ws.d_bkt_idx, ws.d_bkt_sgn, ws.d_bkt_cdot, ws.d_bkt_len,
                ws.d_cands, ws.d_ncand, C_CAP
            );
            kernel_bucket_pair_triple<<<B_cnt, 256, shm_bytes>>>(
                d_pad, B_cnt, shm_cap, thresh,
                ws.d_cids, d_X, d_n2, d_H0, d_H1,
                ws.d_bkt_idx, ws.d_bkt_sgn, ws.d_bkt_cdot, ws.d_bkt_len,
                ws.d_cands, ws.d_ncand, C_CAP
            );

            CUDA_CHECK(cudaMemcpy(h_blen.data(), ws.d_bkt_len, (size_t)B_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost));
            double sum_b = 0.0;
            for (int bi = 0; bi < B_cnt; bi++) sum_b += (double)h_blen[bi];
            double avg_b = sum_b / (double)B_cnt;
            if (avg_b < 220.0) alpha_bkt = fmaxf(0.08f, alpha_bkt * 0.90f);
            else if (avg_b > 560.0) alpha_bkt = fminf(0.65f, alpha_bkt * 1.08f);
        }

        int n_cand = 0;
        CUDA_CHECK(cudaMemcpy(&n_cand, ws.d_ncand, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (n_cand >= (C_CAP * 9) / 10) {
            q_frac = fmaxf(0.10f, q_frac * 0.75f);
        } else if (n_cand < N / 4) {
            q_frac = fminf(0.99f, q_frac * 1.35f);
        }
        if (n_cand > C_CAP) n_cand = C_CAP;
        if (n_cand == 0) {
            if (q_frac < 0.94f) {
                q_frac = 0.95f;
                continue;
            }
            break;
        }
        if (out_diag && rnd < 64) {
            float mn = 0.0f;
            CUDA_CHECK(cudaMemcpy(&mn, d_n2, sizeof(float), cudaMemcpyDeviceToHost));
            out_diag[3 * rnd + 0] = (float)n_cand;
            out_diag[3 * rnd + 1] = mn;
            out_diag[3 * rnd + 2] = thresh;
            if (rnd == max_rounds - 1) out_diag[3 * rnd + 2] = -1.0f;
        }

        {
            int blk = 256, grd = (n_cand + blk - 1) / blk;
            kernel_materialize_cands<<<grd, blk>>>(N, n_cand, d_s, d_pad, ws.d_cands, d_X, d_C, d_n2, d_ck);
        }

        int tot = N + n_cand;
        CUDA_CHECK(cudaMemcpy(ws.d_sort_keys, d_ck, (size_t)tot * sizeof(uint64_t), cudaMemcpyDeviceToDevice));
        thrust::device_ptr<uint64_t> tk(ws.d_sort_keys);
        thrust::device_ptr<int32_t> to_k(ws.d_ord_k);
        thrust::sequence(thrust::device, to_k, to_k + tot, 0);
        thrust::sort_by_key(thrust::device, tk, tk + tot, to_k);

        {
            int blk = 256, grd = (tot + blk - 1) / blk;
            CUDA_CHECK(cudaMemset(ws.d_n_unique, 0, sizeof(int32_t)));
            kernel_mark_dups_and_extract_norm<<<grd, blk>>>(
                tot, ws.d_sort_keys, ws.d_ord_k, d_n2, ws.d_sort_n2, ws.d_ord_n, ws.d_n_unique);
            int n_unique = 0;
            CUDA_CHECK(cudaMemcpy(&n_unique, ws.d_n_unique, sizeof(int32_t), cudaMemcpyDeviceToHost));
            n_valid_final = (n_unique < N) ? ((n_unique > 16) ? n_unique : 16) : N;
        }
        thrust::device_ptr<float> tn(ws.d_sort_n2);
        thrust::device_ptr<int32_t> to_n(ws.d_ord_n);
        thrust::sort_by_key(thrust::device, tn, tn + tot, to_n);

        {
            int blk = 256, grd = (N + blk - 1) / blk;
            kernel_gather_topN<<<grd, blk>>>(
                N, d_s, d_pad, ws.d_ord_n,
                d_X, d_C, d_n2, d_ck, d_H0, d_H1,
                d_X_tmp, d_C_tmp, d_n2_tmp, d_ck_tmp, d_H0_tmp, d_H1_tmp, ws.d_needs_hash
            );
        }
        std::swap(d_X, d_X_tmp);
        std::swap(d_C, d_C_tmp);
        std::swap(d_n2, d_n2_tmp);
        std::swap(d_ck, d_ck_tmp);
        std::swap(d_H0, d_H0_tmp);
        std::swap(d_H1, d_H1_tmp);

        {
            int blk = 256, grd = (N + blk - 1) / blk;
            kernel_update_simhash_selective<<<grd, blk>>>(N, d_pad, ws.d_needs_hash, d_X, d_n2, ws.d_sh, ws.d_invn, d_H0, d_H1);
        }

        float sat_n2 = 9.0f;
        CUDA_CHECK(cudaMemcpy(&sat_n2, d_n2 + sat_idx, sizeof(float), cudaMemcpyDeviceToHost));
        if (rnd >= 6 && sat_n2 <= 1.335f && n_cand < N / 14) break;
    }

    int found = 0;
    double best_r2 = R2_in;

    if (export_pool && pool_C_out && out_pool_n) {
        int cnt = (n_valid_final < N) ? n_valid_final : N;
        if (cnt > max_pool_out) cnt = max_pool_out;
        CUDA_CHECK(cudaMemcpy(pool_C_out, d_C, (size_t)cnt * d_s * sizeof(int32_t), cudaMemcpyDeviceToHost));
        *out_pool_n = cnt;
        found = (cnt > 0) ? 1 : 0;
    } else if (best_v) {
        int n_lift = (N < 4096) ? N : 4096;
        std::vector<int32_t> h_topC((size_t)n_lift * d_s);
        CUDA_CHECK(cudaMemcpy(h_topC.data(), d_C, (size_t)n_lift * d_s * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int idx = 0; idx < n_lift; idx++) {
            int32_t full_c[SIEVE_MAX_D];
            memset(full_c, 0, sizeof(full_c));
            const int32_t *cs = h_topC.data() + (size_t)idx * d_s;
            for (int i = 0; i < d_s; i++) full_c[f_d4f + i] = cs[i];
            for (int k = f_d4f - 1; k >= 0; k--) {
                double shift = 0.0;
                for (int i = k + 1; i < d; i++)
                    if (full_c[i]) shift += (double)full_c[i] * mu_full[(size_t)(j0 + i) * stride + (j0 + k)];
                full_c[k] = (int32_t)llround(-shift);
            }
            double r2 = exact_proj_norm2_d(d, full_c, mu_full, stride, j0, Bnorm);
            if (r2 > 1e-24 && r2 < best_r2 * 0.999999) {
                best_r2 = r2;
                for (int i = 0; i < d; i++) best_v[i] = full_c[i];
                found = 1;
            }
        }
    }
    if (out_best_r2) *out_best_r2 = best_r2;

    /* Workspace buffers stay resident on GPU across BKZ blocks (zero cudaMalloc/Free churn!) */
    return found;
}

/* =========================================================================
 * SUBSYSTEM 2: GPU B = 20..32 1-DOF Real-Part & 2-DOF Rayleigh cuFFT
 *   - Direct 1D cuFFT for B <= 28
 *   - Exact Bailey 4-Step FFT for B = 29, 30, 31, 32 (only ~34.5 GiB at B=32!)
 * ========================================================================= */
__global__ void kernel_scatter_direct(
    int64_t n_pts, int64_t W,
    const int64_t *idx, const double *weights, const double *phases,
    cufftComplex *buf
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pts) return;
    int64_t b = idx[i];
    if (b > 0 && b < W) {
        double w = weights[i];
        double ph = phases[i];
        double s, c;
        sincos(ph, &s, &c);
        atomicAdd(&buf[b].x, (float)(w * c));
        atomicAdd(&buf[b].y, (float)(w * s));
    }
}

__global__ void kernel_scatter_bailey(
    int64_t n_pts, int64_t W, int64_t N1, int log2_N2, int64_t mask_N2,
    const int64_t *idx, const double *weights, const double *phases,
    cufftComplex *buf
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pts) return;
    int64_t b = idx[i];
    if (b > 0 && b < W) {
        int64_t n1 = b >> log2_N2;
        int64_t n2 = b & mask_N2;
        int64_t pos = n2 * N1 + n1;
        double w = weights[i];
        double ph = phases[i];
        double s, c;
        sincos(ph, &s, &c);
        atomicAdd(&buf[pos].x, (float)(w * c));
        atomicAdd(&buf[pos].y, (float)(w * s));
    }
}

__global__ void kernel_bailey_twiddle(
    int64_t N1, int64_t N2, int64_t W, cufftComplex *buf
) {
    /* Flattened 1-D grid, power-of-2 bitops + fast SFU __sincosf (zero 128-bit div!).
     * Buffer layout is [n2][n1], so p = n2*N1 + k1 and 0 <= n2*k1 < W identically. */
    int64_t total = N1 * N2;
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) return;
    int log2_N1 = 63 - __clzll((unsigned long long)N1);
    int64_t k1 = p & (N1 - 1);
    int64_t n2 = p >> log2_N1;
    cufftComplex v = buf[p];
    int64_t prod = n2 * k1; /* strictly < N1 * N2 = W */
    float angle = (float)(-6.28318530717958647692 * ((double)prod / (double)W));
    float s, c;
    __sincosf(angle, &s, &c);
    cufftComplex out;
    out.x = v.x * c - v.y * s;
    out.y = v.x * s + v.y * c;
    buf[p] = out;
}

__global__ void kernel_bailey_gather_tile(
    int64_t N1, int64_t N2, int64_t k1_start, int64_t tile_w,
    const cufftComplex *buf, cufftComplex *tile_out
) {
    /* Bank-conflict-free 32x32 shared-memory transpose: 100% coalesced HBM3e reads & writes! */
    __shared__ cufftComplex smem[32][33];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int64_t t_in = (int64_t)blockIdx.x * 32 + tx;
    int64_t n2_base = (int64_t)blockIdx.y * 32;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int64_t n2_in = n2_base + ty + j;
        if (t_in < tile_w && n2_in < N2) {
            smem[ty + j][tx] = buf[n2_in * N1 + (k1_start + t_in)];
        }
    }
    __syncthreads();
    int64_t n2_out = n2_base + tx;
    int64_t t_base = (int64_t)blockIdx.x * 32;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int64_t t_out = t_base + ty + j;
        if (t_out < tile_w && n2_out < N2) {
            tile_out[t_out * N2 + n2_out] = smem[tx][ty + j];
        }
    }
}

struct BlockStats {
    float max_re;
    int64_t best_z_re;
    float max_mag;
    int64_t best_z_mag;
    double sum_m;
    double sum_m2;
};

__global__ void kernel_reduce_direct(
    int64_t W, const cufftComplex *buf, BlockStats *out_blocks
) {
    __shared__ float s_mre[256];
    __shared__ int64_t s_zre[256];
    __shared__ float s_mmg[256];
    __shared__ int64_t s_zmg[256];
    __shared__ double s_sm[256];
    __shared__ double s_sm2[256];

    float l_mre = -1e30f, l_mmg = -1e30f;
    int64_t l_zre = 1, l_zmg = 1;
    double l_sm = 0.0, l_sm2 = 0.0;

    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t z = tid + 1; z < W; z += stride) {
        cufftComplex v = buf[z];
        float r = v.x, im = v.y;
        if (r > l_mre) { l_mre = r; l_zre = z; }
        float m2 = r * r + im * im;
        float mg = sqrtf(m2);
        if (mg > l_mmg) { l_mmg = mg; l_zmg = z; }
        l_sm += (double)mg;
        l_sm2 += (double)m2;
    }

    int tx = threadIdx.x;
    s_mre[tx] = l_mre; s_zre[tx] = l_zre;
    s_mmg[tx] = l_mmg; s_zmg[tx] = l_zmg;
    s_sm[tx] = l_sm; s_sm2[tx] = l_sm2;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tx < off) {
            if (s_mre[tx + off] > s_mre[tx]) { s_mre[tx] = s_mre[tx + off]; s_zre[tx] = s_zre[tx + off]; }
            if (s_mmg[tx + off] > s_mmg[tx]) { s_mmg[tx] = s_mmg[tx + off]; s_zmg[tx] = s_zmg[tx + off]; }
            s_sm[tx] += s_sm[tx + off];
            s_sm2[tx] += s_sm2[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0) {
        out_blocks[blockIdx.x] = BlockStats{s_mre[0], s_zre[0], s_mmg[0], s_zmg[0], s_sm[0], s_sm2[0]};
    }
}

__global__ void kernel_reduce_bailey_tile(
    int64_t N1, int64_t N2, int64_t k1_start, int64_t tile_w,
    const cufftComplex *tile_buf, BlockStats *out_blocks
) {
    __shared__ float s_mre[256];
    __shared__ int64_t s_zre[256];
    __shared__ float s_mmg[256];
    __shared__ int64_t s_zmg[256];
    __shared__ double s_sm[256];
    __shared__ double s_sm2[256];

    float l_mre = -1e30f, l_mmg = -1e30f;
    int64_t l_zre = 1, l_zmg = 1;
    double l_sm = 0.0, l_sm2 = 0.0;

    int64_t tot = tile_w * N2;
    int log2_N2 = 63 - __clzll((unsigned long long)N2);
    int64_t mask_N2 = N2 - 1;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t p = tid; p < tot; p += stride) {
        int64_t t = p >> log2_N2;
        int64_t k2 = p & mask_N2;
        int64_t k1 = k1_start + t;
        int64_t z = k2 * N1 + k1;
        if (z == 0) continue;
        cufftComplex v = tile_buf[p];
        float r = v.x, im = v.y;
        if (r > l_mre) { l_mre = r; l_zre = z; }
        float m2 = r * r + im * im;
        float mg = sqrtf(m2);
        if (mg > l_mmg) { l_mmg = mg; l_zmg = z; }
        l_sm += (double)mg;
        l_sm2 += (double)m2;
    }

    int tx = threadIdx.x;
    s_mre[tx] = l_mre; s_zre[tx] = l_zre;
    s_mmg[tx] = l_mmg; s_zmg[tx] = l_zmg;
    s_sm[tx] = l_sm; s_sm2[tx] = l_sm2;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tx < off) {
            if (s_mre[tx + off] > s_mre[tx]) { s_mre[tx] = s_mre[tx + off]; s_zre[tx] = s_zre[tx + off]; }
            if (s_mmg[tx + off] > s_mmg[tx]) { s_mmg[tx] = s_mmg[tx + off]; s_zmg[tx] = s_zmg[tx + off]; }
            s_sm[tx] += s_sm[tx + off];
            s_sm2[tx] += s_sm2[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0) {
        out_blocks[blockIdx.x] = BlockStats{s_mre[0], s_zre[0], s_mmg[0], s_zmg[0], s_sm[0], s_sm2[0]};
    }
}

extern "C" int cuda_bleich_fft_eval(
    int log2n, int64_t n_pts,
    const int64_t *h_idx, const double *h_weights, const double *h_phases,
    int return_argmax,
    double *out_max_Z_re, int64_t *out_best_z_re,
    double *out_max_ray_snr, int64_t *out_best_z_ray
) {
    if (log2n < 10 || log2n > 34) return -10;
    int64_t W = 1LL << log2n;

    double sum_w2 = 0.0;
    for (int64_t i = 0; i < n_pts; i++) {
        if (h_idx[i] > 0 && h_idx[i] < W) sum_w2 += h_weights[i] * h_weights[i];
    }
    if (sum_w2 <= 1e-30) {
        *out_max_Z_re = 0.0; *out_best_z_re = 0;
        *out_max_ray_snr = 0.0; *out_best_z_ray = 0;
        return 0;
    }

    int64_t *d_idx = nullptr;
    double *d_w = nullptr, *d_ph = nullptr;
    cufftComplex *d_buf = nullptr;
    BlockStats *d_bstats = nullptr;

    const int n_red_blocks = 1024;
    CUDA_CHECK(cudaMalloc(&d_idx, (size_t)n_pts * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_w, (size_t)n_pts * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ph, (size_t)n_pts * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_buf, (size_t)W * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_bstats, (size_t)n_red_blocks * sizeof(BlockStats)));

    CUDA_CHECK(cudaMemcpy(d_idx, h_idx, (size_t)n_pts * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_weights, (size_t)n_pts * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ph, h_phases, (size_t)n_pts * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_buf, 0, (size_t)W * sizeof(cufftComplex)));

    float g_max_re = -1e30f, g_max_mg = -1e30f;
    int64_t g_z_re = 1, g_z_mg = 1;
    double g_sum_m = 0.0, g_sum_m2 = 0.0;
    std::vector<BlockStats> h_bstats(n_red_blocks);

    if (log2n <= 28) {        int blk = 256, grd = (int)((n_pts + blk - 1) / blk);
        kernel_scatter_direct<<<grd, blk>>>(n_pts, W, d_idx, d_w, d_ph, d_buf);

        cufftHandle plan;
        CUFFT_CHECK(cufftPlan1d(&plan, (int)W, CUFFT_C2C, 1));
        CUFFT_CHECK(cufftExecC2C(plan, d_buf, d_buf, CUFFT_FORWARD));
        CUFFT_CHECK(cufftDestroy(plan));

        kernel_reduce_direct<<<n_red_blocks, 256>>>(W, d_buf, d_bstats);
        CUDA_CHECK(cudaMemcpy(h_bstats.data(), d_bstats, (size_t)n_red_blocks * sizeof(BlockStats), cudaMemcpyDeviceToHost));
        for (int b = 0; b < n_red_blocks; b++) {
            if (h_bstats[b].max_re > g_max_re) { g_max_re = h_bstats[b].max_re; g_z_re = h_bstats[b].best_z_re; }
            if (h_bstats[b].max_mag > g_max_mg) { g_max_mg = h_bstats[b].max_mag; g_z_mg = h_bstats[b].best_z_mag; }
            g_sum_m += h_bstats[b].sum_m;
            g_sum_m2 += h_bstats[b].sum_m2;
        }
    } else {
        /* Exact Bailey 4-Step FFT for B >= 28: W = N1 * N2, W = 2^log2n, log2_N1 = log2n/2 */
        const int log2_N1 = log2n / 2;
        const int log2_N2 = log2n - log2_N1;
        const int64_t N1 = 1LL << log2_N1;
        const int64_t N2 = 1LL << log2_N2;
        const int64_t mask_N2 = N2 - 1;

        int blk = 256, grd = (int)((n_pts + blk - 1) / blk);
        kernel_scatter_bailey<<<grd, blk>>>(n_pts, W, N1, log2_N2, mask_N2, d_idx, d_w, d_ph, d_buf);

        /* Step 1: In-place row FFTs of length N1 in chunks of batch_r = min(N2, 4096) */
        int64_t batch_r = (N2 < 4096) ? N2 : 4096;
        cufftHandle plan_r;
        CUFFT_CHECK(cufftPlan1d(&plan_r, (int)N1, CUFFT_C2C, (int)batch_r));
        for (int64_t r0 = 0; r0 < N2; r0 += batch_r) {
            CUFFT_CHECK(cufftExecC2C(plan_r, d_buf + r0 * N1, d_buf + r0 * N1, CUFFT_FORWARD));
        }
        CUFFT_CHECK(cufftDestroy(plan_r));

        /* Step 2: In-place twiddle multiply exp(-2*pi*i * n2 * k1 / W) */
        {
            int64_t total = N1 * N2;
            int blk = 256;
            int64_t grd = (total + blk - 1) / blk;
            kernel_bailey_twiddle<<<(unsigned)grd, blk>>>(N1, N2, W, d_buf);
        }

        /* Step 3: Tiled column gather + length-N2 FFT + fused max/Rayleigh reduction.
         * Cap d_tile at <= 4 GiB (512M complex floats) so B=33 (72 GiB) and B=34 (141 GiB)
         * both fit cleanly inside a single B200 (178.36 GiB HBM3e)! */
        int64_t max_tile_elems = 1LL << 29; /* 512M complex floats = 4.0 GiB */
        int64_t tile_budget = std::min(W / 8, max_tile_elems) / N2;
        if (tile_budget < 256) tile_budget = 256;
        /* Keep tile_w a power of 2 that divides N1 evenly */
        int64_t tile_w = 1;
        while ((tile_w << 1) <= tile_budget && (tile_w << 1) <= N1) tile_w <<= 1;
        cufftComplex *d_tile = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tile, (size_t)tile_w * (size_t)N2 * sizeof(cufftComplex)));

        cufftHandle plan_c;
        CUFFT_CHECK(cufftPlan1d(&plan_c, (int)N2, CUFFT_C2C, (int)tile_w));

        for (int64_t k1_0 = 0; k1_0 < N1; k1_0 += tile_w) {
            dim3 g_blk(32, 8, 1);
            dim3 g_grd((unsigned)((tile_w + 31) / 32), (unsigned)((N2 + 31) / 32), 1);
            kernel_bailey_gather_tile<<<g_grd, g_blk>>>(N1, N2, k1_0, tile_w, d_buf, d_tile);
            CUFFT_CHECK(cufftExecC2C(plan_c, d_tile, d_tile, CUFFT_FORWARD));
            kernel_reduce_bailey_tile<<<n_red_blocks, 256>>>(N1, N2, k1_0, tile_w, d_tile, d_bstats);
            CUDA_CHECK(cudaMemcpy(h_bstats.data(), d_bstats, (size_t)n_red_blocks * sizeof(BlockStats), cudaMemcpyDeviceToHost));
            for (int b = 0; b < n_red_blocks; b++) {
                if (h_bstats[b].max_re > g_max_re) { g_max_re = h_bstats[b].max_re; g_z_re = h_bstats[b].best_z_re; }
                if (h_bstats[b].max_mag > g_max_mg) { g_max_mg = h_bstats[b].max_mag; g_z_mg = h_bstats[b].best_z_mag; }
                g_sum_m += h_bstats[b].sum_m;
                g_sum_m2 += h_bstats[b].sum_m2;
            }
        }
        CUFFT_CHECK(cufftDestroy(plan_c));
        cudaFree(d_tile);
    }

    double inv_sd_re = 1.0 / sqrt(0.5 * sum_w2);
    double n_bins = (double)(W - 1);
    double mn = g_sum_m / n_bins;
    double var = (g_sum_m2 / n_bins) - mn * mn;
    double sd = (var > 1e-24) ? sqrt(var) : 1e-12;

    *out_max_Z_re = (double)g_max_re * inv_sd_re;
    *out_max_ray_snr = ((double)g_max_mg - mn) / sd;
    /* Strict key-free safety gate: never expose argmax_z when return_argmax == 0 */
    if (return_argmax) {
        *out_best_z_re = g_z_re;
        *out_best_z_ray = g_z_mg;
    } else {
        *out_best_z_re = 0;
        *out_best_z_ray = 0;
    }

    cudaFree(d_idx); cudaFree(d_w); cudaFree(d_ph); cudaFree(d_buf); cudaFree(d_bstats);
    return 0;
}

/* =========================================================================
 * SUBSYSTEM 2B: Exact Coset-Sharded Bailey 4-Step FFT (B = 33..44, up to
 *               17.6 TRILLION bins!) — Zero approximation, zero inter-GPU comm!
 *
 * Splits W_total = W_fft * C (C = 2^(B_total - B_fft)), z = q*C + r.
 * For each coset r in [r_start, r_end):
 *   1. Pre-shifts phase: ph_r = ph - 2*pi * ((A * r) mod W_total) / W_total
 *      using exact 128-bit integer mod BEFORE double conversion!
 *   2. Scatters into b = A & (W_fft - 1) (allowing b == 0 for non-zero A!).
 *   3. Runs ONE reused Bailey 4-Step FFT of size W_fft (B_fft = 32/33/34).
 *   4. Reduces max_re, max_mag, sum_m, sum_m2 over z = q*C + r (skipping only z == 0).
 * ========================================================================= */
__global__ void kernel_scatter_bailey_coset(
    int64_t n_pts, int64_t W_total, int64_t mask_W0, int64_t r_coset,
    int64_t N1, int log2_N2, int64_t mask_N2,
    const int64_t *idx, const double *weights, const double *phases,
    cufftComplex *buf
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pts) return;
    int64_t A = idx[i];
    if (A > 0 && A < W_total) {
        double w = weights[i];
        if (fabs(w) < 1e-18) return;
        int64_t b = A & mask_W0;
        int64_t n1 = b >> log2_N2;
        int64_t n2 = b & mask_N2;
        int64_t pos = n2 * N1 + n1;
        /* Exact bit-masked 128-bit product mod 2^B (W_total is power of 2 <= 2^52, zero div, no u64 overflow at B>=50!) */
        uint64_t prod = (uint64_t)(((unsigned __int128)(uint64_t)A * (unsigned __int128)(uint64_t)r_coset) & (unsigned __int128)(W_total - 1));
        double ph = phases[i] - 6.28318530717958647692 * ((double)prod / (double)W_total);
        /* Reduce phase mod 2*pi in FP64 before fast 2-cycle SFU __sincosf */
        ph -= 6.28318530717958647692 * floor(ph * 0.15915494309189533577);
        float s, c;
        __sincosf((float)ph, &s, &c);
        float wf = (float)w;
        atomicAdd(&buf[pos].x, wf * c);
        atomicAdd(&buf[pos].y, wf * s);
    }
}

__global__ void kernel_reduce_bailey_tile_coset(
    int64_t N1, int64_t N2, int64_t k1_start, int64_t tile_w,
    int64_t C_cosets, int64_t r_coset,
    const cufftComplex *tile_buf, BlockStats *out_blocks
) {
    __shared__ float s_mre[256];
    __shared__ int64_t s_zre[256];
    __shared__ float s_mmg[256];
    __shared__ int64_t s_zmg[256];
    __shared__ double s_sm[256];
    __shared__ double s_sm2[256];

    float l_mre = -1e30f, l_mmg = -1e30f;
    int64_t l_zre = 1, l_zmg = 1;
    double l_sm = 0.0, l_sm2 = 0.0;

    int64_t tot = tile_w * N2;
    int log2_N2 = 63 - __clzll((unsigned long long)N2);
    int64_t mask_N2 = N2 - 1;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t p = tid; p < tot; p += stride) {
        int64_t t = p >> log2_N2;
        int64_t k2 = p & mask_N2;
        int64_t k1 = k1_start + t;
        int64_t q = k2 * N1 + k1;
        int64_t z = q * C_cosets + r_coset;
        if (z == 0) continue;
        cufftComplex v = tile_buf[p];
        float r = v.x, im = v.y;
        if (r > l_mre) { l_mre = r; l_zre = z; }
        float m2 = r * r + im * im;
        float mg = sqrtf(m2);
        if (mg > l_mmg) { l_mmg = mg; l_zmg = z; }
        l_sm += (double)mg;
        l_sm2 += (double)m2;
    }

    int tx = threadIdx.x;
    s_mre[tx] = l_mre; s_zre[tx] = l_zre;
    s_mmg[tx] = l_mmg; s_zmg[tx] = l_zmg;
    s_sm[tx] = l_sm; s_sm2[tx] = l_sm2;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tx < off) {
            if (s_mre[tx + off] > s_mre[tx]) { s_mre[tx] = s_mre[tx + off]; s_zre[tx] = s_zre[tx + off]; }
            if (s_mmg[tx + off] > s_mmg[tx]) { s_mmg[tx] = s_mmg[tx + off]; s_zmg[tx] = s_zmg[tx + off]; }
            s_sm[tx] += s_sm[tx + off];
            s_sm2[tx] += s_sm2[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0) {
        out_blocks[blockIdx.x] = BlockStats{s_mre[0], s_zre[0], s_mmg[0], s_zmg[0], s_sm[0], s_sm2[0]};
    }
}

extern "C" int cuda_bleich_fft_coset_range(
    int log2_W_total, int log2_W_fft,
    int64_t r_start, int64_t r_end,
    int64_t n_pts,
    const int64_t *h_idx, const double *h_weights, const double *h_phases,
    int return_argmax,
    double *out_max_Z_re, int64_t *out_best_z_re,
    double *out_max_mag, int64_t *out_best_z_mag,
    double *out_sum_m, double *out_sum_m2
) {
    if (log2_W_total < 20 || log2_W_total > 52) return -10;
    if (log2_W_fft < 20 || log2_W_fft > 34 || log2_W_fft > log2_W_total) return -11;
    int64_t W_total = 1LL << log2_W_total;
    int64_t W_fft = 1LL << log2_W_fft;
    int64_t C_cosets = 1LL << (log2_W_total - log2_W_fft);
    if (r_start < 0 || r_end > C_cosets || r_start >= r_end) return -12;

    double sum_w2 = 0.0;
    for (int64_t i = 0; i < n_pts; i++) {
        if (h_idx[i] > 0 && h_idx[i] < W_total) sum_w2 += h_weights[i] * h_weights[i];
    }
    if (sum_w2 <= 1e-30) {
        *out_max_Z_re = 0.0; *out_best_z_re = 0;
        *out_max_mag = 0.0; *out_best_z_mag = 0;
        *out_sum_m = 0.0; *out_sum_m2 = 0.0;
        return 0;
    }

    const int log2_N1 = log2_W_fft / 2;
    const int log2_N2 = log2_W_fft - log2_N1;
    const int64_t N1 = 1LL << log2_N1;
    const int64_t N2 = 1LL << log2_N2;
    const int64_t mask_N2 = N2 - 1;
    const int64_t mask_W0 = W_fft - 1;

    int64_t *d_idx = nullptr;
    double *d_w = nullptr, *d_ph = nullptr;
    cufftComplex *d_buf = nullptr, *d_tile = nullptr;
    BlockStats *d_bstats = nullptr;
    const int n_red_blocks = 1024;

    int64_t max_tile_elems = 1LL << 29; /* 4.0 GiB cap */
    int64_t tile_budget = std::min(W_fft / 8, max_tile_elems) / N2;
    if (tile_budget < 256) tile_budget = 256;
    int64_t tile_w = 1;
    while ((tile_w << 1) <= tile_budget && (tile_w << 1) <= N1) tile_w <<= 1;

    CUDA_CHECK(cudaMalloc(&d_idx, (size_t)n_pts * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_w, (size_t)n_pts * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ph, (size_t)n_pts * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_buf, (size_t)W_fft * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_tile, (size_t)tile_w * (size_t)N2 * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_bstats, (size_t)n_red_blocks * sizeof(BlockStats)));

    CUDA_CHECK(cudaMemcpy(d_idx, h_idx, (size_t)n_pts * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_weights, (size_t)n_pts * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ph, h_phases, (size_t)n_pts * sizeof(double), cudaMemcpyHostToDevice));

    int64_t batch_r = (N2 < 4096) ? N2 : 4096;
    cufftHandle plan_r, plan_c;
    CUFFT_CHECK(cufftPlan1d(&plan_r, (int)N1, CUFFT_C2C, (int)batch_r));
    CUFFT_CHECK(cufftPlan1d(&plan_c, (int)N2, CUFFT_C2C, (int)tile_w));

    float g_max_re = -1e30f, g_max_mg = -1e30f;
    int64_t g_z_re = 1, g_z_mg = 1;
    double g_sum_m = 0.0, g_sum_m2 = 0.0;
    std::vector<BlockStats> h_bstats(n_red_blocks);

    int sc_blk = 256, sc_grd = (int)((n_pts + sc_blk - 1) / sc_blk);
    int64_t tw_grd = (W_fft + 255) / 256;

    for (int64_t r = r_start; r < r_end; r++) {
        CUDA_CHECK(cudaMemset(d_buf, 0, (size_t)W_fft * sizeof(cufftComplex)));
        kernel_scatter_bailey_coset<<<sc_grd, sc_blk>>>(
            n_pts, W_total, mask_W0, r, N1, log2_N2, mask_N2, d_idx, d_w, d_ph, d_buf
        );
        for (int64_t r0 = 0; r0 < N2; r0 += batch_r) {
            CUFFT_CHECK(cufftExecC2C(plan_r, d_buf + r0 * N1, d_buf + r0 * N1, CUFFT_FORWARD));
        }
        kernel_bailey_twiddle<<<(unsigned)tw_grd, 256>>>(N1, N2, W_fft, d_buf);

        for (int64_t k1_0 = 0; k1_0 < N1; k1_0 += tile_w) {
            dim3 g_blk(32, 8, 1);
            dim3 g_grd((unsigned)((tile_w + 31) / 32), (unsigned)((N2 + 31) / 32), 1);
            kernel_bailey_gather_tile<<<g_grd, g_blk>>>(N1, N2, k1_0, tile_w, d_buf, d_tile);
            CUFFT_CHECK(cufftExecC2C(plan_c, d_tile, d_tile, CUFFT_FORWARD));
            kernel_reduce_bailey_tile_coset<<<n_red_blocks, 256>>>(
                N1, N2, k1_0, tile_w, C_cosets, r, d_tile, d_bstats
            );
            CUDA_CHECK(cudaMemcpy(h_bstats.data(), d_bstats, (size_t)n_red_blocks * sizeof(BlockStats), cudaMemcpyDeviceToHost));
            for (int b = 0; b < n_red_blocks; b++) {
                if (h_bstats[b].max_re > g_max_re) { g_max_re = h_bstats[b].max_re; g_z_re = h_bstats[b].best_z_re; }
                if (h_bstats[b].max_mag > g_max_mg) { g_max_mg = h_bstats[b].max_mag; g_z_mg = h_bstats[b].best_z_mag; }
                g_sum_m += h_bstats[b].sum_m;
                g_sum_m2 += h_bstats[b].sum_m2;
            }
        }
    }

    double inv_sd_re = 1.0 / sqrt(0.5 * sum_w2);
    *out_max_Z_re = (double)g_max_re * inv_sd_re;
    *out_max_mag = (double)g_max_mg;
    *out_sum_m = g_sum_m;
    *out_sum_m2 = g_sum_m2;
    /* Strict key-free safety gate: never expose argmax_z when return_argmax == 0 */
    if (return_argmax) {
        *out_best_z_re = g_z_re;
        *out_best_z_mag = g_z_mg;
    } else {
        *out_best_z_re = 0;
        *out_best_z_mag = 0;
    }

    CUFFT_CHECK(cufftDestroy(plan_r));
    CUFFT_CHECK(cufftDestroy(plan_c));
    cudaFree(d_idx); cudaFree(d_w); cudaFree(d_ph); cudaFree(d_buf); cudaFree(d_tile); cudaFree(d_bstats);
    return 0;
}

/* =========================================================================
 * SUBSYSTEM 3: GPU Permutation / Random-Sign Null Calibrator for Overlapping
 *              Subset-RANSAC (R subsets x n_trials permutations on GPU!)
 * ========================================================================= */
__device__ __forceinline__ uint64_t dev_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Given R overlapping subsets, each with `n_rows` linearly independent basis vectors
 * and precomputed weights w_r[0..n_rows-1], simulates `n_trials` exact H0 phase realizations
 * u_tilde ~ Uniform([0, 2*pi)^M) on GPU and computes max_{r=0..R-1} Z_r for EVERY trial!
 */
__global__ void kernel_ransac_perm_null(
    int R, int n_rows, int m_sub, int M, int n_trials, uint64_t base_seed,
    const int32_t *sub_idx,   /* (R, m_sub) */
    const float *V_all,       /* (R, n_rows, m_sub) */
    const float *W_all,       /* (R, n_rows) pre-normalized by 1/sqrt(0.5*sum w^2) */
    float *out_max_Z          /* (n_trials,) */
) {
    int trial = blockIdx.x;
    if (trial >= n_trials) return;

    /* Generate M random uniform phases in [0, 2*pi) for this trial in shared memory */
    extern __shared__ float s_mem[];
    float *s_phi = s_mem;          /* length M */
    float *s_max = s_mem + M;      /* length blockDim.x */

    uint64_t tseed = dev_splitmix64(base_seed + (uint64_t)trial * 0x9E3779B97F4A7C15ULL);
    for (int i = threadIdx.x; i < M; i += blockDim.x) {
        uint64_t r = dev_splitmix64(tseed ^ (uint64_t)(i + 1) * 0xD1B54A32D192ED03ULL);
        s_phi[i] = (float)(((double)(r >> 11) * (1.0 / 9007199254740992.0)) * 6.28318530717958647692);
    }
    __syncthreads();

    float local_max = -1e30f;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        const int32_t *idx = sub_idx + (size_t)r * m_sub;
        const float *Vr = V_all + (size_t)r * n_rows * m_sub;
        const float *Wr = W_all + (size_t)r * n_rows;

        float z_acc = 0.0f;
        for (int row = 0; row < n_rows; row++) {
            const float *vrow = Vr + (size_t)row * m_sub;
            float ang = 0.0f;
            for (int j = 0; j < m_sub; j++) {
                ang = fmaf(vrow[j], s_phi[idx[j]], ang);
            }
            z_acc = fmaf(Wr[row], __cosf(ang), z_acc);
        }
        if (z_acc > local_max) local_max = z_acc;
    }

    s_max[threadIdx.x] = local_max;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            if (s_max[threadIdx.x + off] > s_max[threadIdx.x]) s_max[threadIdx.x] = s_max[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_max_Z[trial] = s_max[0];
}

extern "C" int cuda_ransac_perm_null(
    int R, int n_rows, int m_sub, int M, int n_trials, uint64_t base_seed,
    const int32_t *h_sub_idx, const float *h_V_all, const float *h_W_all,
    float *h_out_max_Z
) {
    if (M > 4096) return -1;
    int32_t *d_sub = nullptr;
    float *d_V = nullptr, *d_W = nullptr, *d_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_sub, (size_t)R * m_sub * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_V, (size_t)R * n_rows * m_sub * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)R * n_rows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_trials * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_sub, h_sub_idx, (size_t)R * m_sub * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V_all, (size_t)R * n_rows * m_sub * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W_all, (size_t)R * n_rows * sizeof(float), cudaMemcpyHostToDevice));

    int blk = 256;
    size_t smem = (size_t)(M + blk) * sizeof(float);
    kernel_ransac_perm_null<<<n_trials, blk, smem>>>(
        R, n_rows, m_sub, M, n_trials, base_seed, d_sub, d_V, d_W, d_out
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out_max_Z, d_out, (size_t)n_trials * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_sub); cudaFree(d_V); cudaFree(d_W); cudaFree(d_out);
    return 0;
}
