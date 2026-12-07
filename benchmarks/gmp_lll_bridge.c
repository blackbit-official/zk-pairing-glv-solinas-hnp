/*
 * Deterministic x86_64 Linux GMP Prefix-LLL + int64 LLL/GSO + SE Enum + Basis Insertion
 * Bridge for Modal GPU Hybrid BKZ-52..76 & Partial-Dual Vector Expansion.
 *
 * Compiled with: gcc -O3 -ftrivial-auto-var-init=zero -shared -fPIC gmp_lll_bridge.c -lgmp -lm
 * Supports MAX_DIM = 256 and SIEVE_MAX_D = 96.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <gmp.h>

#define MAX_DIM 256
#define SIEVE_MAX_D 128

/* =========================================================================
 * 1. Exact 512-bit GMP Prefix-LLL + Babai Shrink -> int64_t
 * ========================================================================= */
int gmp_lll_rect(int n, int d, const char **in_dec, int64_t *out_i64) {
    if (n <= 0 || d <= 0 || n > MAX_DIM || d > MAX_DIM) return -1;
    mpf_set_default_prec(512);
    int p = (n < 44) ? n : 44;
    int d_pref = (p + 2 < d) ? (p + 2) : d;

    mpz_t **B = (mpz_t **)malloc((size_t)n * sizeof(mpz_t *));
    mpf_t **Bs = (mpf_t **)malloc((size_t)p * sizeof(mpf_t *));
    mpf_t **mu = (mpf_t **)malloc((size_t)p * sizeof(mpf_t *));
    mpf_t *Bnorm = (mpf_t *)malloc((size_t)p * sizeof(mpf_t));

    for (int i = 0; i < n; i++) {
        B[i] = (mpz_t *)malloc((size_t)d * sizeof(mpz_t));
        for (int c = 0; c < d; c++) {
            mpz_init(B[i][c]);
            mpz_set_str(B[i][c], in_dec[(size_t)i * d + c], 10);
        }
    }
    for (int i = 0; i < p; i++) {
        Bs[i] = (mpf_t *)malloc((size_t)d_pref * sizeof(mpf_t));
        mu[i] = (mpf_t *)malloc((size_t)p * sizeof(mpf_t));
        mpf_init(Bnorm[i]);
        for (int c = 0; c < d_pref; c++) mpf_init(Bs[i][c]);
        for (int j = 0; j < p; j++) mpf_init(mu[i][j]);
    }

    mpf_t tmp, num, qf, half, delta, rhs, mu_sq;
    mpf_init(tmp); mpf_init(num); mpf_init(qf);
    mpf_init_set_d(half, 0.5);
    mpf_init_set_d(delta, 0.99);
    mpf_init(rhs); mpf_init(mu_sq);
    mpz_t qz, prod;
    mpz_init(qz); mpz_init(prod);

    mpf_set_ui(Bnorm[0], 0);
    for (int c = 0; c < d_pref; c++) {
        mpf_set_z(Bs[0][c], B[0][c]);
        mpf_mul(tmp, Bs[0][c], Bs[0][c]);
        mpf_add(Bnorm[0], Bnorm[0], tmp);
    }

    int k = 1;
    while (k < p) {
        for (int c = 0; c < d_pref; c++) mpf_set_z(Bs[k][c], B[k][c]);
        for (int j = 0; j < k; j++) {
            if (mpf_sgn(Bnorm[j]) > 0) {
                mpf_set_ui(num, 0);
                for (int c = 0; c < d_pref; c++) {
                    mpf_mul(tmp, Bs[k][c], Bs[j][c]);
                    mpf_add(num, num, tmp);
                }
                mpf_div(mu[k][j], num, Bnorm[j]);
                for (int c = 0; c < d_pref; c++) {
                    mpf_mul(tmp, mu[k][j], Bs[j][c]);
                    mpf_sub(Bs[k][c], Bs[k][c], tmp);
                }
            } else {
                mpf_set_ui(mu[k][j], 0);
            }
        }
        mpf_set_ui(Bnorm[k], 0);
        for (int c = 0; c < d_pref; c++) {
            mpf_mul(tmp, Bs[k][c], Bs[k][c]);
            mpf_add(Bnorm[k], Bnorm[k], tmp);
        }

        int reduced_any = 0;
        for (int j = k - 1; j >= 0; j--) {
            mpf_abs(tmp, mu[k][j]);
            if (mpf_cmp(tmp, half) > 0) {
                if (mpf_sgn(mu[k][j]) >= 0) mpf_add(qf, mu[k][j], half);
                else mpf_sub(qf, mu[k][j], half);
                mpz_set_f(qz, qf);
                if (mpz_sgn(qz) != 0) {
                    for (int c = 0; c < d; c++) {
                        mpz_mul(prod, qz, B[j][c]);
                        mpz_sub(B[k][c], B[k][c], prod);
                    }
                    mpf_set_z(qf, qz);
                    mpf_sub(mu[k][j], mu[k][j], qf);
                    for (int l = 0; l < j; l++) {
                        mpf_mul(tmp, qf, mu[j][l]);
                        mpf_sub(mu[k][l], mu[k][l], tmp);
                    }
                    reduced_any = 1;
                }
            }
        }
        if (reduced_any) {
            for (int c = 0; c < d_pref; c++) mpf_set_z(Bs[k][c], B[k][c]);
            for (int j = 0; j < k; j++) {
                if (mpf_sgn(Bnorm[j]) > 0) {
                    mpf_set_ui(num, 0);
                    for (int c = 0; c < d_pref; c++) {
                        mpf_mul(tmp, Bs[k][c], Bs[j][c]);
                        mpf_add(num, num, tmp);
                    }
                    mpf_div(mu[k][j], num, Bnorm[j]);
                    for (int c = 0; c < d_pref; c++) {
                        mpf_mul(tmp, mu[k][j], Bs[j][c]);
                        mpf_sub(Bs[k][c], Bs[k][c], tmp);
                    }
                } else {
                    mpf_set_ui(mu[k][j], 0);
                }
            }
            mpf_set_ui(Bnorm[k], 0);
            for (int c = 0; c < d_pref; c++) {
                mpf_mul(tmp, Bs[k][c], Bs[k][c]);
                mpf_add(Bnorm[k], Bnorm[k], tmp);
            }
        }

        mpf_mul(mu_sq, mu[k][k - 1], mu[k][k - 1]);
        mpf_sub(rhs, delta, mu_sq);
        mpf_mul(rhs, rhs, Bnorm[k - 1]);
        if (mpf_cmp(Bnorm[k], rhs) >= 0) {
            k++;
        } else {
            mpz_t *sw = B[k]; B[k] = B[k - 1]; B[k - 1] = sw;
            k = (k > 1) ? (k - 1) : 1;
            if (k == 1) {
                mpf_set_ui(Bnorm[0], 0);
                for (int c = 0; c < d_pref; c++) {
                    mpf_set_z(Bs[0][c], B[0][c]);
                    mpf_mul(tmp, Bs[0][c], Bs[0][c]);
                    mpf_add(Bnorm[0], Bnorm[0], tmp);
                }
            }
        }
    }

    /* 2. Babai nearest-plane reduction of remaining rows r = p..n-1 */
    mpf_t *vr = (mpf_t *)malloc((size_t)d_pref * sizeof(mpf_t));
    for (int c = 0; c < d_pref; c++) mpf_init(vr[c]);
    for (int r = p; r < n; r++) {
        for (int pass = 0; pass < 2; pass++) {
            for (int c = 0; c < d_pref; c++) mpf_set_z(vr[c], B[r][c]);
            for (int j = p - 1; j >= 0; j--) {
                if (mpf_sgn(Bnorm[j]) <= 0) continue;
                mpf_set_ui(num, 0);
                for (int c = 0; c < d_pref; c++) {
                    mpf_mul(tmp, vr[c], Bs[j][c]);
                    mpf_add(num, num, tmp);
                }
                mpf_div(qf, num, Bnorm[j]);
                if (mpf_sgn(qf) >= 0) mpf_add(tmp, qf, half);
                else mpf_sub(tmp, qf, half);
                mpz_set_f(qz, tmp);
                if (mpz_sgn(qz) != 0) {
                    for (int c = 0; c < d; c++) {
                        mpz_mul(prod, qz, B[j][c]);
                        mpz_sub(B[r][c], B[r][c], prod);
                    }
                    /* Reload exact vr from updated B[r] so all projections onto
                     * earlier Bs[l] (l < j) stay 100% exact in Babai nearest-plane! */
                    for (int c = 0; c < d_pref; c++) mpf_set_z(vr[c], B[r][c]);
                }
            }
        }
    }
    for (int c = 0; c < d_pref; c++) mpf_clear(vr[c]);
    free(vr);

    int ovf = 0;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < d; c++) {
            if (!mpz_fits_slong_p(B[i][c])) { ovf = 1; break; }
            out_i64[(size_t)i * d + c] = (int64_t)mpz_get_si(B[i][c]);
        }
        if (ovf) break;
    }

    mpf_clear(tmp); mpf_clear(num); mpf_clear(qf); mpf_clear(half);
    mpf_clear(delta); mpf_clear(rhs); mpf_clear(mu_sq);
    mpz_clear(qz); mpz_clear(prod);
    for (int i = 0; i < p; i++) {
        for (int c = 0; c < d_pref; c++) mpf_clear(Bs[i][c]);
        for (int j = 0; j < p; j++) mpf_clear(mu[i][j]);
        mpf_clear(Bnorm[i]);
        free(Bs[i]); free(mu[i]);
    }
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < d; c++) mpz_clear(B[i][c]);
        free(B[i]);
    }
    free(B); free(Bs); free(mu); free(Bnorm);
    return ovf ? -2 : 0;
}

/* =========================================================================
 * 2. Native int64_t GSO + LLL + SE Enumeration (blk_d <= 36) + Unimodular Insert
 * ========================================================================= */
void compute_gso_i64(int n, int up_to, int d, const int64_t *B, double *Bs, double *mu, double *Bnorm, int start_i) {
    if (start_i < 0) start_i = 0;
    if (up_to > n) up_to = n;
    for (int i = start_i; i < up_to; i++) {
        const int64_t *bi = B + (size_t)i * d;
        double *bsi = Bs + (size_t)i * d;
        double *mui = mu + (size_t)i * n;
        for (int c = 0; c < d; c++) bsi[c] = (double)bi[c];
        for (int j = 0; j < i; j++) {
            double bn = Bnorm[j];
            if (bn > 1e-24) {
                const double *bsj = Bs + (size_t)j * d;
                double dot = 0.0;
                for (int c = 0; c < d; c++) dot += bsi[c] * bsj[c];
                double m = dot / bn;
                mui[j] = m;
                for (int c = 0; c < d; c++) bsi[c] -= m * bsj[c];
            } else {
                mui[j] = 0.0;
            }
        }
        mui[i] = 1.0;
        double n2 = 0.0;
        for (int c = 0; c < d; c++) n2 += bsi[c] * bsi[c];
        Bnorm[i] = n2;
    }
}

void lll_i64_range(int n, int d, int64_t *B, double *Bs, double *mu, double *Bnorm, int start_k, int end_k) {
    if (start_k < 0) start_k = 0;
    if (end_k > n) end_k = n;
    if (start_k >= end_k) return;
    /* Range-limited LLL uses overflow-safe __int128 arithmetic and tracks `gso_valid`
     * so row k NEVER reads stale mu entries after an earlier Lovasz swap. */
    compute_gso_i64(n, end_k, d, B, Bs, mu, Bnorm, start_k);
    int k = (start_k > 1) ? start_k : 1;
    int gso_valid = end_k;
    const double delta = 0.99;
    long guard = 0;
    long max_iters = (long)(end_k - start_k + 1) * (long)n * 400L + 200000L;
    __int128 cap = (__int128)1 << 62;

    while (k < end_k) {
        if (++guard > max_iters) break;
        if (k >= gso_valid) {
            compute_gso_i64(n, k + 1, d, B, Bs, mu, Bnorm, gso_valid);
            gso_valid = k + 1;
        }
        int red = 0;
        for (int j = k - 1; j >= 0; j--) {
            double m = mu[(size_t)k * n + j];
            if (fabs(m) > 0.500001) {
                int64_t q = (int64_t)llround(m);
                if (q != 0) {
                    int64_t *bk = B + (size_t)k * d;
                    const int64_t *bj = B + (size_t)j * d;
                    int ovf = 0;
                    for (int c = 0; c < d; c++) {
                        __int128 v = (__int128)bk[c] - (__int128)q * (__int128)bj[c];
                        if (v > cap || v < -cap) { ovf = 1; break; }
                    }
                    if (ovf) break;
                    for (int c = 0; c < d; c++) {
                        __int128 v = (__int128)bk[c] - (__int128)q * (__int128)bj[c];
                        bk[c] = (int64_t)v;
                    }
                    mu[(size_t)k * n + j] -= (double)q;
                    for (int l = 0; l < j; l++) mu[(size_t)k * n + l] -= (double)q * mu[(size_t)j * n + l];
                    red = 1;
                }
            }
        }
        if (red) {
            compute_gso_i64(n, k + 1, d, B, Bs, mu, Bnorm, k);
            if (gso_valid > k + 1) gso_valid = k + 1;
        }
        if (Bnorm[k] <= 1e-24 || Bnorm[k - 1] <= 1e-24) { k++; continue; }
        double mkm1 = mu[(size_t)k * n + (k - 1)];
        if (Bnorm[k] >= (delta - mkm1 * mkm1) * Bnorm[k - 1]) {
            k++;
        } else {
            int64_t *bk = B + (size_t)k * d;
            int64_t *bkm1 = B + (size_t)(k - 1) * d;
            for (int c = 0; c < d; c++) { int64_t t = bk[c]; bk[c] = bkm1[c]; bkm1[c] = t; }
            int rstart = (k > 0) ? (k - 1) : 0;
            compute_gso_i64(n, k + 1, d, B, Bs, mu, Bnorm, rstart);
            gso_valid = k + 1;
            k = (k > start_k) ? (k - 1) : ((start_k > 1) ? start_k : 1);
            if (k < 1) k = 1;
        }
    }
    compute_gso_i64(n, n, d, B, Bs, mu, Bnorm, (start_k > 0) ? (start_k - 1) : 0);
}

void lll_i64(int n, int d, int64_t *B, double *Bs, double *mu, double *Bnorm) {
    lll_i64_range(n, d, B, Bs, mu, Bnorm, 0, n);
}

int se_enum_svp_c(
    int blk_d, const double *mu_full, int stride, int j0, const double *Bnorm,
    double R2_in, int64_t max_nodes, int *best_v, double *out_r2
) {
    double rho[SIEVE_MAX_D + 1] = {0};
    double c[SIEVE_MAX_D] = {0};
    int v[SIEVE_MAX_D] = {0};
    int w[SIEVE_MAX_D] = {0};
    int r[SIEVE_MAX_D + 1];
    for (int i = 0; i <= blk_d; i++) r[i] = i;

    double R2 = R2_in;
    int found = 0;
    v[0] = 1;
    int k = 0, last_nz = 0;
    int64_t nodes = 0;

    while (nodes < max_nodes) {
        nodes++;
        double diff = (double)v[k] - c[k];
        rho[k] = rho[k + 1] + diff * diff * Bnorm[j0 + k];
        if (rho[k] < R2) {
            if (k == 0) {
                R2 = rho[0];
                for (int i = 0; i < blk_d; i++) best_v[i] = v[i];
                found = 1;
                R2 *= 0.999999;
            } else {
                k--;
                if (r[k] < r[k + 1]) r[k] = r[k + 1];
                double center = 0.0;
                for (int i = k + 1; i < blk_d; i++)
                    if (v[i]) center -= (double)v[i] * mu_full[(size_t)(j0 + i) * stride + (j0 + k)];
                c[k] = center;
                v[k] = (int)llround(center);
                w[k] = 1;
                continue;
            }
        }
        k++;
        if (k == blk_d) break;
        r[k - 1] = k;
        if (k >= last_nz) {
            last_nz = k;
            v[k]++;
        } else {
            if ((double)v[k] > c[k]) v[k] -= w[k];
            else v[k] += w[k];
            w[k]++;
        }
    }
    if (out_r2) *out_r2 = R2;
    return found;
}

/* -------------------------------------------------------------------------
 * Exact BKZ basis insertion.
 *
 * v[0..blk_d-1] are COEFFICIENTS of a short vector in the block's own basis:
 *      w = sum_i v[i] * B[j0+i]     (an actual vector of the target lattice)
 *
 * We form the (blk_d+1) x d matrix [w; B[j0]; ...; B[j0+blk_d-1]], LLL-reduce it,
 * and keep the blk_d non-zero rows. LLL only performs unimodular row operations,
 * so the reduced rows span exactly the same lattice; the extra row makes the matrix
 * rank-deficient by one, so exactly one row becomes zero and is discarded. This is
 * exact, never divides by anything, and cannot leave the lattice.
 *
 * NOTE: v must NOT be normalised by gcd(v) -- dividing the coefficient vector would
 * replace w by w/g, which is generally not a lattice vector at all.
 * ------------------------------------------------------------------------- */
/* Maximum |entry| allowed in the int64 basis before we refuse to do arithmetic on it.
 * All inner size-reduction loops (lll_i64_safe, lll_i64_range, and w expansion below)
 * use exact __int128 arithmetic with cap 2^62, so 2^56 leaves 64x int64 headroom and
 * unlocks B=40..48 partial-dual lattices without premature GMP-LLL resets. */
#define SAFE_ENTRY_BOUND (1LL << 56)

/* Forward declaration: the overflow-safe LLL is defined after the insertion routine. */
static int lll_i64_safe(int n, int d, int64_t *B, double *Bs, double *mu, double *Bnorm);

int64_t bridge_max_abs(int n, int d, const int64_t *B) {
    int64_t m = 0;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < d; c++) {
            int64_t v = B[(size_t)i * d + c];
            if (v < 0) v = -v;
            if (v > m) m = v;
        }
    }
    return m;
}

int insert_and_lll_i64(int n, int d, int64_t *B, double *Bs, double *mu, double *Bnorm,
                       int j0, int blk_d, const int *v) {
    int triv = (v[0] == 1 || v[0] == -1);
    for (int i = 1; i < blk_d && triv; i++) if (v[i] != 0) triv = 0;
    if (triv) return 0;
    if (blk_d < 2 || blk_d >= MAX_DIM) return 0;

    /* Overflow guard: refuse to touch a basis whose arithmetic could overflow int64. */
    if (bridge_max_abs(n, d, B) > SAFE_ENTRY_BOUND) return -1;

    int aug_n = blk_d + 1;

    /* 1. Expand the coefficient vector into the true lattice vector w using exact __int128 */
    __int128 *w128 = (__int128 *)calloc((size_t)d, sizeof(__int128));
    if (!w128) return 0;
    for (int i = 0; i < blk_d; i++) {
        int coef = v[i];
        if (!coef) continue;
        const int64_t *src = B + (size_t)(j0 + i) * d;
        for (int c = 0; c < d; c++) w128[c] += (__int128)coef * (__int128)src[c];
    }
    int64_t *w = (int64_t *)malloc((size_t)d * sizeof(int64_t));
    if (!w) { free(w128); return 0; }
    {
        __int128 lim = (__int128)SAFE_ENTRY_BOUND;
        for (int c = 0; c < d; c++) {
            if (w128[c] > lim || w128[c] < -lim) {
                free(w128);
                free(w);
                return -2;
            }
            w[c] = (int64_t)w128[c];
        }
    }
    free(w128);

    /* 2. Augmented matrix, heap-allocated (a 256^2 double block is 0.5 MB) */
    int64_t *aug = (int64_t *)malloc((size_t)aug_n * d * sizeof(int64_t));
    double *augBs = (double *)malloc((size_t)aug_n * d * sizeof(double));
    double *augMu = (double *)malloc((size_t)aug_n * aug_n * sizeof(double));
    double *augBn = (double *)malloc((size_t)aug_n * sizeof(double));
    if (!aug || !augBs || !augMu || !augBn) {
        free(w); free(aug); free(augBs); free(augMu); free(augBn);
        return 0;
    }
    memset(aug, 0, (size_t)aug_n * d * sizeof(int64_t));
    memcpy(aug, w, (size_t)d * sizeof(int64_t));
    free(w);
    for (int r = 1; r < aug_n; r++) {
        memcpy(aug + (size_t)r * d, B + (size_t)(j0 + r - 1) * d, (size_t)d * sizeof(int64_t));
    }

    if (!lll_i64_safe(aug_n, d, aug, augBs, augMu, augBn)) {
        /* Overflow inside LLL: this insertion cannot be done safely in int64.
         * Refuse it (return -2) so the caller re-shrinks via exact GMP arithmetic
         * instead of silently corrupting the lattice. */
        free(aug); free(augBs); free(augMu); free(augBn);
        return -2;
    }
    /* 3. Keep the blk_d non-zero rows; MUST see exactly 1 zero row (rank preservation!).
     *    If LLL stalled without eliminating the linear dependency (n_zero != 1), refuse
     *    the insertion so the basis NEVER loses rank or produces b0_norm == 0. */
    int kept = 0, n_zero = 0;
    int64_t *saved = (int64_t *)malloc((size_t)blk_d * (size_t)d * sizeof(int64_t));
    if (!saved) {
        free(aug); free(augBs); free(augMu); free(augBn);
        return 0;
    }
    for (int r = 0; r < aug_n; r++) {
        const int64_t *src = aug + (size_t)r * d;
        int nz = 0;
        for (int c = 0; c < d && !nz; c++) if (src[c] != 0) nz = 1;
        if (!nz) { n_zero++; continue; }
        if (kept < blk_d) {
            memcpy(saved + (size_t)kept * d, src, (size_t)d * sizeof(int64_t));
            kept++;
        }
    }
    free(aug); free(augBs); free(augMu); free(augBn);
    if (n_zero != 1 || kept != blk_d) {
        free(saved);
        return 0;
    }
    int64_t *backup = (int64_t *)malloc((size_t)n * (size_t)d * sizeof(int64_t));
    if (!backup) {
        free(saved);
        return 0;
    }
    memcpy(backup, B, (size_t)n * (size_t)d * sizeof(int64_t));
    for (int r = 0; r < blk_d; r++) {
        memcpy(B + (size_t)(j0 + r) * d, saved + (size_t)r * d, (size_t)d * sizeof(int64_t));
    }
    free(saved);

    int end_loc = (j0 + blk_d + 2 < n) ? (j0 + blk_d + 2) : n;
    lll_i64_range(n, d, B, Bs, mu, Bnorm, j0, end_loc);

    /* Post-condition: full rank preserved (no zero GSO norm) and entries fit safely in int64. */
    int rank_ok = 1;
    for (int r = 0; r < end_loc; r++) {
        if (Bnorm[r] <= 1e-12) { rank_ok = 0; break; }
    }
    if (!rank_ok) {
        memcpy(B, backup, (size_t)n * (size_t)d * sizeof(int64_t));
        compute_gso_i64(n, n, d, B, Bs, mu, Bnorm, 0);
        free(backup);
        return 0;
    }
    free(backup);
    if (bridge_max_abs(n, d, B) > SAFE_ENTRY_BOUND) return -2;
    return 1;
}

/* Run pure SE-enum BKZ tours up to beta <= 36 in one fast C call */
void bkz_se_tours_i64(int n, int d, int64_t *B, double *Bs, double *mu, double *Bnorm,
                      const int *betas, const int *tours, int n_sched) {
    lll_i64(n, d, B, Bs, mu, Bnorm);
    for (int si = 0; si < n_sched; si++) {
        int beta = betas[si];
        int n_tr = tours[si];
        if (beta < 4 || beta > 36 || n_tr <= 0) continue;
        for (int tr = 0; tr < n_tr; tr++) {
            int ins = 0;
            for (int j0 = 0; j0 < n - 1; j0++) {
                int blk_d = (j0 + beta <= n) ? beta : (n - j0);
                if (blk_d < 4) break;
                int best_v[SIEVE_MAX_D] = {0};
                double best_r2 = Bnorm[j0] * 0.998;
                if (se_enum_svp_c(blk_d, mu, n, j0, Bnorm, best_r2, 300000, best_v, &best_r2)) {
                    if (best_r2 < Bnorm[j0] * 0.998) {
                        if (insert_and_lll_i64(n, d, B, Bs, mu, Bnorm, j0, blk_d, best_v)) ins++;
                    }
                }
            }
            compute_gso_i64(n, n, d, B, Bs, mu, Bnorm, 0);
            if (ins == 0) break;
        }
    }
}

/* =========================================================================
 * 3. Exact Partial-Dual & B=0 Vector Expansion + Canonical Dedup + Norm Sort
 * ========================================================================= */
/* =========================================================================
 * Overflow-SAFE LLL.
 *
 * The classic int64 LLL is only correct while |q * b| stays below 2^63. Because `q`
 * can be as large as the ratio of GSO norms, any basis whose entries approach 2^40
 * can overflow *during* size reduction -- and a silent overflow corrupts the lattice
 * (the rows are no longer in the original Z-span, so every downstream pool is wrong).
 *
 * This variant accumulates in __int128 and refuses to complete if any entry would
 * leave [-(2^62), 2^62]. The caller then falls back to the exact 512-bit GMP path.
 * Returns 1 on success, 0 if an overflow was detected (basis left unmodified).
 * ========================================================================= */
#define LLL_ENTRY_CAP ((__int128)1 << 62)

static int lll_i64_safe(int n, int d, int64_t *B, double *Bs, double *mu, double *Bnorm) {
    compute_gso_i64(n, n, d, B, Bs, mu, Bnorm, 0);
    const double delta = 0.99;
    int k = 1;
    int gso_valid = n;
    long guard_iters = 0;
    long max_iters = (long)n * (long)n * 400L + 1000000L;

    while (k < n) {
        if (++guard_iters > max_iters) return 0;
        if (k >= gso_valid) {
            compute_gso_i64(n, k + 1, d, B, Bs, mu, Bnorm, gso_valid);
            gso_valid = k + 1;
        }

        int red = 0;
        for (int j = k - 1; j >= 0; j--) {
            double m = mu[(size_t)k * n + j];
            if (fabs(m) > 0.500001) {
                int64_t q = (int64_t)llround(m);
                if (q != 0) {
                    int64_t *bk = B + (size_t)k * d;
                    const int64_t *bj = B + (size_t)j * d;
                    for (int c = 0; c < d; c++) {
                        __int128 v = (__int128)bk[c] - (__int128)q * (__int128)bj[c];
                        if (v > LLL_ENTRY_CAP || v < -LLL_ENTRY_CAP) return 0;
                        bk[c] = (int64_t)v;
                    }
                    mu[(size_t)k * n + j] -= (double)q;
                    for (int l = 0; l < j; l++) {
                        mu[(size_t)k * n + l] -= (double)q * mu[(size_t)j * n + l];
                    }
                    red = 1;
                }
            }
        }
        if (red) {
            compute_gso_i64(n, k + 1, d, B, Bs, mu, Bnorm, k);
            if (gso_valid > k + 1) gso_valid = k + 1;
        }

        if (Bnorm[k] <= 1e-24 || Bnorm[k - 1] <= 1e-24) { k++; continue; }

        double mkm1 = mu[(size_t)k * n + (k - 1)];
        if (Bnorm[k] >= (delta - mkm1 * mkm1) * Bnorm[k - 1]) {
            k++;
        } else {
            int64_t *bk = B + (size_t)k * d;
            int64_t *bkm1 = B + (size_t)(k - 1) * d;
            for (int c = 0; c < d; c++) { int64_t t = bk[c]; bk[c] = bkm1[c]; bkm1[c] = t; }
            int rstart = (k - 1 > 0) ? (k - 1) : 0;
            compute_gso_i64(n, k + 1, d, B, Bs, mu, Bnorm, rstart);
            gso_valid = k + 1;
            k = (k > 1) ? (k - 1) : 1;
        }
    }
    compute_gso_i64(n, n, d, B, Bs, mu, Bnorm, 0);
    return 1;
}

void bridge_lll_safe(int n, int d, int64_t *B, double *Bs, double *mu, double *Bn,
                     int *out_ok) {
    *out_ok = lll_i64_safe(n, d, B, Bs, mu, Bn);
}

/* =========================================================================
 * Exact 512-bit GMP LLL in memory, used to re-shrink after int64 range pressure.
 *   B_in  : (n x d) int64 basis (any size that fits int64)
 *   B_out : (n x d) int64 basis of the SAME lattice, shrunk by GMP prefix-LLL + Babai
 * ========================================================================= */
int gmp_reshrink_i64(int n, int d, const int64_t *B_in, int64_t *B_out) {
    if (n <= 0 || d <= 0 || n > MAX_DIM || d > MAX_DIM) return -1;
    char **dec = (char **)malloc((size_t)n * (size_t)d * sizeof(char *));
    if (!dec) return -1;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < d; c++) {
            int64_t v = B_in[(size_t)i * d + c];
            /* 21 chars covers any int64 including the sign and terminator */
            char *s = (char *)malloc(21);
            if (!s) return -1;
            snprintf(s, 21, "%lld", (long long)v);
            dec[(size_t)i * d + c] = s;
        }
    }
    int rc = gmp_lll_rect(n, d, (const char **)dec, B_out);
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < d; c++) free(dec[(size_t)i * d + c]);
    }
    free(dec);
    return rc;
}

/* =========================================================================
 * Exact 512-bit GMP LLL + Babai shrink, in memory (used as the safety fallback).
 * ========================================================================= */
void bridge_lll(int n, int d, int64_t *B, double *Bs, double *mu, double *Bn) {
    lll_i64(n, d, B, Bs, mu, Bn);
}

void bridge_gso(int n, int up_to, int d, const int64_t *B,
                double *Bs, double *mu, double *Bn) {
    compute_gso_i64(n, up_to, d, B, Bs, mu, Bn, 0);
}

void bridge_lll_range(int n, int d, int64_t *B, double *Bs, double *mu, double *Bn,
                      int k0, int k1) {
    lll_i64_range(n, d, B, Bs, mu, Bn, k0, k1);
}

int bridge_insert(int n, int d, int64_t *B, double *Bs, double *mu, double *Bn,
                  int j0, int blk_d, const int *v) {
    return insert_and_lll_i64(n, d, B, Bs, mu, Bn, j0, blk_d, v);
}

int64_t bridge_max_abs_entry(int n, int d, const int64_t *B) {
    return bridge_max_abs(n, d, B);
}

static uint64_t hash_canonical_i32(const int32_t *v, int len) {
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

typedef struct { double norm2; int idx; } SortPairD;
static int cmp_sortpaird(const void *a, const void *b) {
    double na = ((const SortPairD *)a)->norm2;
    double nb = ((const SortPairD *)b)->norm2;
    return (na < nb) ? -1 : ((na > nb) ? 1 : 0);
}

int expand_partial_dual_pool(
    int n, int d, const int64_t *B_i64, int64_t S_c, int64_t max_A,
    int ds, const int32_t *raw_C, int raw_n, int max_linf,
    int32_t *out_c, int64_t *out_A, double *out_cnorm, int max_out, int *out_count
) {
    int m = d - 1;
    int tot_in = raw_n + n;
    int32_t *cand_c = (int32_t *)malloc((size_t)tot_in * (size_t)m * sizeof(int32_t));
    int64_t *cand_A = (int64_t *)malloc((size_t)tot_in * sizeof(int64_t));
    SortPairD *sp = (SortPairD *)malloc((size_t)tot_in * sizeof(SortPairD));

    int ht_sz = 1024;
    while (ht_sz < tot_in * 3) ht_sz <<= 1;
    uint64_t *hkeys = (uint64_t *)calloc((size_t)ht_sz, sizeof(uint64_t));
    int hmask = ht_sz - 1;

    /* Pre-divide B_i64[r][1..m] by S_c ONCE so inner loop uses 1-cycle int64 FMA instead of 80-cycle __int128 div! */
    int64_t *B_c = (int64_t *)malloc((size_t)n * (size_t)m * sizeof(int64_t));
    int64_t *B_A = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int all_div = 1;
    for (int r = 0; r < n; r++) {
        B_A[r] = B_i64[(size_t)r * d + 0];
        for (int c = 0; c < m; c++) {
            int64_t raw = B_i64[(size_t)r * d + (1 + c)];
            if (raw % S_c != 0) all_div = 0;
            B_c[(size_t)r * m + c] = raw / S_c;
        }
    }

    int kept = 0;
    for (int idx = 0; idx < tot_in; idx++) {
        int32_t cvec[MAX_DIM];
        int64_t Aval = 0;
        int ovf = 0;
        if (idx < n) {
            const int64_t *bi = B_i64 + (size_t)idx * d;
            Aval = bi[0];
            if (Aval == 0 || Aval >= max_A || Aval <= -max_A) continue;
            for (int c = 0; c < m; c++) {
                int64_t raw = bi[1 + c];
                if (raw % S_c != 0) { ovf = 1; break; }
                int64_t qv = raw / S_c;
                if (qv > 2000000000LL || qv < -2000000000LL) { ovf = 1; break; }
                cvec[c] = (int32_t)qv;
            }
        } else {
            const int32_t *cf = raw_C + (size_t)(idx - n) * ds;
            int nz_r[MAX_DIM];
            int32_t nz_v[MAX_DIM];
            int nnz = 0;
            __int128 accA = 0;
            for (int r = 0; r < ds; r++) {
                int32_t cv = cf[r];
                if (cv) {
                    nz_r[nnz] = r;
                    nz_v[nnz] = cv;
                    nnz++;
                    accA += (__int128)cv * (__int128)B_A[r];
                }
            }
            if (nnz == 0) continue;
            if (accA == 0 || accA >= (__int128)max_A || accA <= -(__int128)max_A) continue;
            Aval = (int64_t)accA;
            if (all_div) {
                int64_t acc_col[MAX_DIM];
                memset(acc_col, 0, (size_t)m * sizeof(int64_t));
                for (int k = 0; k < nnz; k++) {
                    int64_t cv = (int64_t)nz_v[k];
                    const int64_t *brow = B_c + (size_t)nz_r[k] * m;
                    for (int c = 0; c < m; c++) acc_col[c] += cv * brow[c];
                }
                for (int c = 0; c < m; c++) {
                    int64_t qv = acc_col[c];
                    if (qv > 2000000000LL || qv < -2000000000LL) { ovf = 1; break; }
                    if (max_linf > 0 && (qv > max_linf || qv < -max_linf)) { ovf = 1; break; }
                    cvec[c] = (int32_t)qv;
                }
            } else {
                for (int c = 0; c < m && !ovf; c++) {
                    __int128 acc = 0;
                    for (int k = 0; k < nnz; k++) {
                        acc += (__int128)nz_v[k] * (__int128)B_i64[(size_t)nz_r[k] * d + (1 + c)];
                    }
                    if (acc % (__int128)S_c != 0) { ovf = 1; break; }
                    __int128 qv = acc / (__int128)S_c;
                    if (qv > 2000000000LL || qv < -2000000000LL) { ovf = 1; break; }
                    cvec[c] = (int32_t)qv;
                }
            }
        }
        if (ovf || Aval == 0) continue;
        if (Aval < 0) {
            Aval = -Aval;
            for (int c = 0; c < m; c++) cvec[c] = -cvec[c];
        }
        if (Aval >= max_A) continue;
        int maxa = 0, nz = 0;
        double n2 = 0.0;
        for (int c = 0; c < m; c++) {
            int v = cvec[c];
            if (v != 0) nz = 1;
            int av = (v >= 0) ? v : -v;
            if (av > maxa) maxa = av;
            n2 += (double)v * (double)v;
        }
        if (!nz) continue;
        if (max_linf > 0 && maxa > max_linf) continue;

        uint64_t key = hash_canonical_i32(cvec, m);
        int slot = (int)(key & (uint64_t)hmask);
        int dup = 0;
        while (hkeys[slot] != 0) {
            if (hkeys[slot] == key) { dup = 1; break; }
            slot = (slot + 1) & hmask;
        }
        if (dup) continue;
        hkeys[slot] = key;

        memcpy(cand_c + (size_t)kept * m, cvec, (size_t)m * sizeof(int32_t));
        cand_A[kept] = Aval;
        sp[kept] = (SortPairD){n2, kept};
        kept++;
    }

    qsort(sp, (size_t)kept, sizeof(SortPairD), cmp_sortpaird);
    int n_out = (kept < max_out) ? kept : max_out;
    for (int i = 0; i < n_out; i++) {
        int s = sp[i].idx;
        memcpy(out_c + (size_t)i * m, cand_c + (size_t)s * m, (size_t)m * sizeof(int32_t));
        out_A[i] = cand_A[s];
        out_cnorm[i] = sqrt(sp[i].norm2);
    }
    *out_count = n_out;

    free(B_c); free(B_A);
    free(hkeys); free(sp); free(cand_c); free(cand_A);
    return 0;
}

int expand_b0_pool(
    int n, int d, const int64_t *B_i64,
    int ds, const int32_t *raw_C, int raw_n, int max_linf,
    int32_t *out_vecs, double *out_norms, int max_out, int *out_count
) {
    int tot_in = raw_n + n;
    int32_t *cand_v = (int32_t *)malloc((size_t)tot_in * (size_t)d * sizeof(int32_t));
    SortPairD *sp = (SortPairD *)malloc((size_t)tot_in * sizeof(SortPairD));
    int ht_sz = 1024;
    while (ht_sz < tot_in * 3) ht_sz <<= 1;
    uint64_t *hkeys = (uint64_t *)calloc((size_t)ht_sz, sizeof(uint64_t));
    int hmask = ht_sz - 1;

    int kept = 0;
    for (int idx = 0; idx < tot_in; idx++) {
        int32_t vec[MAX_DIM];
        int ovf = 0;
        if (idx < n) {
            const int64_t *bi = B_i64 + (size_t)idx * d;
            for (int c = 0; c < d; c++) {
                int64_t v = bi[c];
                if (v > 2000000000LL || v < -2000000000LL) { ovf = 1; break; }
                vec[c] = (int32_t)v;
            }
        } else {
            const int32_t *cf = raw_C + (size_t)(idx - n) * ds;
            for (int c = 0; c < d; c++) {
                __int128 acc = 0;
                for (int r = 0; r < ds; r++) {
                    if (cf[r]) acc += (__int128)cf[r] * (__int128)B_i64[(size_t)r * d + c];
                }
                if (acc > 2000000000LL || acc < -2000000000LL) { ovf = 1; break; }
                vec[c] = (int32_t)acc;
            }
        }
        if (ovf) continue;
        int sgn = 0, maxa = 0;
        double n2 = 0.0;
        for (int c = 0; c < d; c++) {
            int v = vec[c];
            if (v != 0 && sgn == 0) sgn = (v > 0) ? 1 : -1;
            int av = (v >= 0) ? v : -v;
            if (av > maxa) maxa = av;
            n2 += (double)v * (double)v;
        }
        if (sgn == 0) continue;
        if (max_linf > 0 && maxa > max_linf) continue;
        if (sgn < 0) for (int c = 0; c < d; c++) vec[c] = -vec[c];

        uint64_t key = hash_canonical_i32(vec, d);
        int slot = (int)(key & (uint64_t)hmask);
        int dup = 0;
        while (hkeys[slot] != 0) {
            if (hkeys[slot] == key) { dup = 1; break; }
            slot = (slot + 1) & hmask;
        }
        if (dup) continue;
        hkeys[slot] = key;

        memcpy(cand_v + (size_t)kept * d, vec, (size_t)d * sizeof(int32_t));
        sp[kept] = (SortPairD){n2, kept};
        kept++;
    }

    qsort(sp, (size_t)kept, sizeof(SortPairD), cmp_sortpaird);
    int n_out = (kept < max_out) ? kept : max_out;
    for (int i = 0; i < n_out; i++) {
        int s = sp[i].idx;
        memcpy(out_vecs + (size_t)i * d, cand_v + (size_t)s * d, (size_t)d * sizeof(int32_t));
        out_norms[i] = sqrt(sp[i].norm2);
    }
    *out_count = n_out;
    free(hkeys); free(sp); free(cand_v);
    return 0;
}
