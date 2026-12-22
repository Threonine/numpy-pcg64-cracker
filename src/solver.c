/* PCG64 solvers for consecutive raw words and uniform doubles. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <emmintrin.h>
#include "lattice.h"

typedef unsigned __int128 u128;
typedef __int128          i128;
typedef uint64_t          u64;
typedef int64_t           i64;
typedef uint32_t          u32;
typedef uint8_t           u8;

static inline u128 make_u128(u64 hi, u64 lo) { return (((u128)hi) << 64) | lo; }

#define PCG_A_HI    2549297995355413924ULL
#define PCG_A_LO    4865540595714422341ULL
#define PCG_AINV_HI 566787436162029664ULL
#define PCG_AINV_LO 11001107174925446285ULL

static const u128 G_A = ((u128)PCG_A_HI << 64) | PCG_A_LO;
static const u128 G_AINV = ((u128)PCG_AINV_HI << 64) | PCG_AINV_LO;

static inline u64 rotr64(u64 val, unsigned int r) { return (val >> r) | (val << ((-r) & 63)); }
static inline u64 rotl64(u64 val, unsigned int r) { return (val << r) | (val >> ((-r) & 63)); }

static inline u64 pcg64_output(u128 state) {
    u64 x = ((u64)(state >> 64)) ^ ((u64)state);
    return rotr64(x, (unsigned int)(state >> 122));
}

static inline u128 mul_alpha(u128 x, int b) {
    return b ? (x + (x << 64)) : (x - (x << 64));
}

static inline u128 mul_alpha_inv(u128 x, int b) {
    return b ? (x - (x << 64)) : (x + (x << 64));
}

static void geom_sum_pow(u64 n, u128 a, u128 *out_sum, u128 *out_pow) {
    if (n == 0) { *out_sum = 0; *out_pow = 1; return; }
    if (n == 1) { *out_sum = 1; *out_pow = a; return; }
    u128 sh, ph;
    geom_sum_pow(n >> 1, a, &sh, &ph);
    u128 s_even = sh * (1 + ph);
    u128 p_even = ph * ph;
    if ((n & 1) == 0) { *out_sum = s_even; *out_pow = p_even; }
    else { *out_sum = 1 + a * s_even; *out_pow = p_even * a; }
}

static u128 inv_mod_u128(u128 x) {
    u128 inv = 1;
    for (int i = 0; i < 7; i++) inv *= (2 - x * inv);
    return inv;
}

static u128 rewind_state(u128 Ss, u128 c, u64 s_steps) {
    if (s_steps == 0) return Ss;
    /* S_{i-1} = A^{-1} S_i - A^{-1} c => S_0 = A^{-s} S_s - A^{-1} * polA_{A^{-1}}[s] * c */
    u128 pol_inv, pow_inv;
    geom_sum_pow(s_steps, G_AINV, &pol_inv, &pow_inv);
    return pow_inv * Ss - G_AINV * pol_inv * c;
}

static inline i64 fast_round_double(double x) { return (i64)__builtin_rint(x); }

/* Check state candidates against the supplied stream. */
static inline bool consistent_step_u64(u64 Xi, u128 nab, u64 s0_low, u64 s0_hi,
                                       u64 s0_58, u64 mask_low, int ell) {
    u64 w_i = (s0_low + (u64)nab) & mask_low;
    u64 mask_mid = (ell + 6 >= 64) ? ~0ULL : ((1ULL << (ell + 6)) - 1ULL);
    u64 pred0 = (s0_58 + (s0_hi << 6) + (u64)(nab >> 58)) & mask_mid;
    u64 pred1 = (pred0 + 1ULL) & mask_mid;
    for (unsigned int r = 0; r < 64; r++) {
        u64 Yi = rotl64(Xi, r);
        u64 cand = (r ^ (Yi >> 58)) + (((w_i ^ Yi) & mask_low) << 6);
        if (cand == pred0 || cand == pred1) return true;
    }
    return false;
}

typedef struct { u64 s0_low; u128 ds0_low; } beam_u64_t;

static bool determine_state_u64(const u64 *X_win, int n_avail, const u128 *polA1,
                                  u64 W0_ell, unsigned int r0, u128 dS0_low, int ell_start,
                                  u128 *out_Ss, u128 *out_c) {
    int n_chk = n_avail < 24 ? n_avail : 24;
    u64 Y0 = rotl64(X_win[0], r0);
    u64 S0_58_64 = r0 ^ (Y0 >> 58);
    beam_u64_t beams[64], next_beams[64];
    int n_beams = 1;
    beams[0].s0_low = W0_ell;
    beams[0].ds0_low = dS0_low;

    for (int ell = ell_start; ell < 58; ell++) {
        int next_ell = ell + 1;
        u64 mask_low = (next_ell == 64) ? ~0ULL : ((1ULL << next_ell) - 1ULL);
        u128 mask_ds = (((u128)1) << (64 + next_ell)) - 1;
        int n_next = 0;
        for (int b = 0; b < n_beams; b++) {
            for (u64 bs = 0; bs <= 1; bs++) {
                u64 cs0 = beams[b].s0_low | (bs << ell);
                u64 cs0h = (cs0 ^ Y0) & mask_low;
                for (u64 bds = 0; bds <= 1; bds++) {
                    u128 cds0 = beams[b].ds0_low | (((u128)bds) << (64 + ell));
                    bool ok = true;
                    for (int i = 1; i < n_chk; i++) {
                        if (!consistent_step_u64(X_win[i], (cds0 * polA1[i]) & mask_ds,
                                                 cs0, cs0h, S0_58_64, mask_low, next_ell)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok && n_next < 64) {
                        next_beams[n_next].s0_low = cs0;
                        next_beams[n_next].ds0_low = cds0;
                        n_next++;
                    }
                }
            }
        }
        if (n_next == 0) return false;
        memcpy(beams, next_beams, sizeof(beam_u64_t) * (size_t)n_next);
        n_beams = n_next;
    }

    for (int b = 0; b < n_beams; b++) {
        u64 L0 = beams[b].s0_low | (S0_58_64 << 58);
        u128 Ss_full = make_u128(L0 ^ Y0, L0);
        for (u64 top6 = 0; top6 < 64; top6++) {
            u128 c_full = (Ss_full + (beams[b].ds0_low | (((u128)top6) << 122))) - G_A * Ss_full;
            if ((c_full & 1) == 0) continue;
            u128 cur = Ss_full;
            bool match = true;
            int n_ver = n_avail < 12 ? n_avail : 12;
            for (int i = 0; i < n_ver; i++) {
                if (pcg64_output(cur) != X_win[i]) { match = false; break; }
                cur = G_A * cur + c_full;
            }
            if (match) {
                *out_Ss = Ss_full;
                *out_c = c_full;
                return true;
            }
        }
    }
    return false;
}

/* Verify the 53 visible bits of each uniform float. */
static bool consistent_float64_step(u64 X_trunc_i, u128 nabla_i, u64 s0_low,
                                    u64 s0_hi_low, u64 s0_58_64, int ell) {
    u64 mask_low = (ell == 64) ? ~0ULL : ((1ULL << ell) - 1ULL);
    u64 w_i = (s0_low + (u64)nabla_i) & mask_low;
    u64 s0_mid = s0_58_64 + (s0_hi_low << 6);
    u64 mask_mid = (ell + 6 >= 64) ? ~0ULL : ((1ULL << (ell + 6)) - 1ULL);
    u64 pred0 = (s0_mid + (u64)(nabla_i >> 58)) & mask_mid;
    u64 pred1 = (pred0 + 1ULL) & mask_mid;

    u64 X_base = X_trunc_i << 11;
    const u64 km_X = (~0ULL) << 11;
    for (unsigned int r = 0; r < 64; r++) {
        u64 Yi_base = rotl64(X_base, r);
        u64 km_Y = rotl64(km_X, r);
        u64 mask_T = (km_Y >> 58) | ((km_Y & mask_low) << 6);
        u64 cand_T = (r ^ (Yi_base >> 58)) + (((w_i ^ Yi_base) & mask_low) << 6);
        if (((cand_T ^ pred0) & mask_T) == 0 || ((cand_T ^ pred1) & mask_T) == 0) return true;
    }
    return false;
}

typedef struct { u64 s0_low; u128 ds0_low; u64 y0_partial; } f64_beam_t;

static bool determine_state_float64(const u64 *X_trunc, int n_avail, const u128 *polA1,
                                      u64 W0_ell, unsigned int r0, u64 Y0_init,
                                      u128 dS0_low, int ell_start,
                                      u128 *out_Ss, u128 *out_c) {
    int n_chk = n_avail < 48 ? n_avail : 48;
    const u64 km_X = (~0ULL) << 11;
    u64 km_Y0 = rotl64(km_X, r0);

    f64_beam_t beams[64], next_beams[64];
    int n_beams = 1;
    beams[0].s0_low = W0_ell;
    beams[0].ds0_low = dS0_low;
    beams[0].y0_partial = Y0_init;

    for (int ell = ell_start; ell < 58; ell++) {
        int next_ell = ell + 1;
        u64 mask_low = (next_ell == 64) ? ~0ULL : ((1ULL << next_ell) - 1ULL);
        u128 mask_ds = (((u128)1) << (64 + next_ell)) - 1;
        bool need_y0 = (((km_Y0 >> ell) & 1ULL) == 0ULL);
        int max_by = need_y0 ? 1 : 0;
        int n_next = 0;

        for (int b = 0; b < n_beams; b++) {
            for (int by = 0; by <= max_by; by++) {
                u64 y0_cur = beams[b].y0_partial | (((u64)by) << ell);
                u64 s0_58_64 = r0 ^ (y0_cur >> 58);
                for (u64 bs = 0; bs <= 1; bs++) {
                    u64 cand_s0 = beams[b].s0_low | (bs << ell);
                    u64 cand_s0_hi = (cand_s0 ^ y0_cur) & mask_low;
                    for (u64 bds = 0; bds <= 1; bds++) {
                        u128 cand_ds0 = beams[b].ds0_low | (((u128)bds) << (64 + ell));
                        bool ok = true;
                        for (int i = 1; i < n_chk; i++) {
                            u128 nab = (cand_ds0 * polA1[i]) & mask_ds;
                            if (!consistent_float64_step(X_trunc[i], nab, cand_s0, cand_s0_hi,
                                                         s0_58_64, next_ell)) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok && n_next < 64) {
                            next_beams[n_next].s0_low = cand_s0;
                            next_beams[n_next].ds0_low = cand_ds0;
                            next_beams[n_next].y0_partial = y0_cur;
                            n_next++;
                        }
                    }
                }
            }
        }
        if (n_next == 0) return false;
        memcpy(beams, next_beams, sizeof(f64_beam_t) * (size_t)n_next);
        n_beams = n_next;
    }

    for (int b = 0; b < n_beams; b++) {
        u64 y0_full = beams[b].y0_partial;
        u64 s0_58_64 = r0 ^ (y0_full >> 58);
        u64 L0 = beams[b].s0_low | (s0_58_64 << 58);
        u64 H0 = L0 ^ y0_full;
        u128 Ss_full = make_u128(H0, L0);
        for (u64 top6 = 0; top6 < 64; top6++) {
            u128 dS0_full = beams[b].ds0_low | (((u128)top6) << 122);
            u128 c_full = (Ss_full + dS0_full) - G_A * Ss_full;
            if ((c_full & 1) == 0) continue;
            u128 cur = Ss_full;
            bool match = true;
            int n_ver = n_avail < 16 ? n_avail : 16;
            for (int i = 0; i < n_ver; i++) {
                if ((pcg64_output(cur) >> 11) != X_trunc[i]) { match = false; break; }
                cur = G_A * cur + c_full;
            }
            if (match) {
                *out_Ss = Ss_full;
                *out_c = c_full;
                return true;
            }
        }
    }
    return false;
}

/* Check the next draw for each candidate. */
static bool verify_and_lift_u64_candidate(const u64 *X_win, int n_avail,
                                          const u128 *polA1, u128 P_q_inv,
                                          const u64 pre_Y_s1[9][64],
                                          int q, int ell_k, int total_bits,
                                          u64 w0_full, unsigned int r0, u128 dS_strided,
                                          u128 *out_Ss, u128 *out_c) {
    u64 mask_ell = (1ULL << ell_k) - 1ULL;
    u64 mask_mid = (1ULL << (6 + ell_k)) - 1ULL;
    u128 mask_64_ell = (((u128)1) << (64 + ell_k)) - 1;

    u64 Y0 = rotl64(X_win[0], r0);
    u64 s0_58 = r0 ^ (Y0 >> 58);
    u64 s0_hi = (w0_full ^ Y0) & mask_ell;
    u64 s0_mid = s0_58 + (s0_hi << 6);

    int s1_bits = total_bits - q;
    u128 s1_mask = (((u128)1) << s1_bits) - 1;
    u128 dS1_base = ((dS_strided >> q) * P_q_inv) & s1_mask;

    if (s1_bits >= 64 + ell_k) {
        u128 dS1_cand = dS1_base & mask_64_ell;
        for (int si = 1; si <= 6 && si < n_avail; si++) {
            if (!consistent_step_u64(X_win[si], (dS1_cand * polA1[si]) & mask_64_ell,
                                     w0_full, s0_hi, s0_58, mask_ell, ell_k)) return false;
        }
        return determine_state_u64(X_win, n_avail, polA1, w0_full, r0, dS1_cand, ell_k, out_Ss, out_c);
    }

    int need_q = (64 + ell_k) - s1_bits; /* 1 <= need_q <= 10 => max 1024 values */
    int low_p_bits = s1_bits - 58;       /* >= 1 */
    u64 low_p_mask = (1ULL << low_p_bits) - 1ULL;
    u64 tq_max = 1ULL << need_q;
    u64 tq_mask = tq_max - 1ULL;

    u64 w_1 = (w0_full + (u64)dS1_base) & mask_ell;
    u64 base_p0 = (s0_mid + (u64)(dS1_base >> 58)) & mask_mid;
    u64 base_p1 = (base_p0 + 1ULL) & mask_mid;

    u64 valid_tq[16];
    memset(valid_tq, 0, sizeof(valid_tq));
    bool any_tq = false;

    for (unsigned int r = 0; r < 64; r++) {
        u64 Y1 = pre_Y_s1[1][r];
        u64 cT = (r ^ (Y1 >> 58)) + (((w_1 ^ Y1) & mask_ell) << 6);
        if (((cT ^ base_p0) & low_p_mask) == 0) {
            u64 tq = (((cT - base_p0) & mask_mid) >> low_p_bits) & tq_mask;
            valid_tq[tq >> 6] |= (1ULL << (tq & 63));
            any_tq = true;
        }
        if (((cT ^ base_p1) & low_p_mask) == 0) {
            u64 tq = (((cT - base_p1) & mask_mid) >> low_p_bits) & tq_mask;
            valid_tq[tq >> 6] |= (1ULL << (tq & 63));
            any_tq = true;
        }
    }
    if (!any_tq) return false;

    int n_limbs = (int)((tq_max + 63ULL) >> 6);
    for (int limb = 0; limb < n_limbs; limb++) {
        u64 m64 = valid_tq[limb];
        while (m64 != 0) {
            unsigned int bit = (unsigned int)__builtin_ctzll(m64);
            m64 &= (m64 - 1ULL);
            u64 tq = ((u64)limb << 6) | bit;
            if (tq >= tq_max) break;
            u128 dS1_cand = (dS1_base | (((u128)tq) << s1_bits)) & mask_64_ell;
            bool ok = true;
            for (int si = 2; si <= 8 && si < n_avail; si++) {
                u128 nab = (dS1_cand * polA1[si]) & mask_64_ell;
                u64 w_i = (w0_full + (u64)nab) & mask_ell;
                u64 p0 = (s0_mid + (u64)(nab >> 58)) & mask_mid;
                u64 p1 = (p0 + 1ULL) & mask_mid;
                bool r_ok = false;
                for (unsigned int r = 0; r < 64; r++) {
                    u64 Ys = pre_Y_s1[si][r];
                    u64 cT = (r ^ (Ys >> 58)) + (((w_i ^ Ys) & mask_ell) << 6);
                    if (cT == p0 || cT == p1) { r_ok = true; break; }
                }
                if (!r_ok) { ok = false; break; }
            }
            if (ok) {
                if (determine_state_u64(X_win, n_avail, polA1, w0_full, r0,
                                          dS1_cand, ell_k, out_Ss, out_c)) {
                    return true;
                }
            }
        }
    }
    return false;
}

/* Integer outputs. */
#define N5_BUCKETS 16384 /* 16 x 16 x 8 x 8 buckets */

typedef struct {
    u64 *left_sorted;
    u32  max_left_alloc;
    u32  counts[N5_BUCKETS + 1];
    u32  ptr[N5_BUCKETS];
    u64  stat_sphere_surv;
} engine_5d_t;

static void engine_5d_init(engine_5d_t *e, u32 max_left) {
    e->max_left_alloc = max_left;
    e->left_sorted = (u64 *)malloc(sizeof(u64) * (size_t)max_left);
    if (!e->left_sorted) { perror("solver allocation"); exit(2); }
    e->stat_sphere_surv = 0;
}

static void engine_5d_free(engine_5d_t *e) {
    free(e->left_sorted);
    e->left_sorted = NULL;
}

static inline int unique_bins(u8 qc, u8 Bt, int sh, int msk, int *out) {
    if (Bt >= 128) {
        for (int i = 0; i <= msk; i++) out[i] = i;
        return msk + 1;
    }
    int b0 = ((u8)(qc - Bt)) >> sh;
    int b1 = ((u8)(qc + Bt)) >> sh;
    int cnt = 0, cur = b0;
    while (1) {
        out[cnt++] = cur;
        if (cur == b1 || cnt > msk) break;
        cur = (cur + 1) & msk;
    }
    return cnt;
}

/* Enumerate candidates with the nearest-planes algorithm. */
static inline void nearest_planes_z0(const aniso_lattice_t *lat, const u128 *U_cur,
                                           int k_enum, u128 *out_z0_list, int *out_n_z0) {
    const int d = lat->d;
    const int t_star = lat->t_star;
    double w_vec[6];
    if (lat->K_top == 64) {
        u64 u_star64 = (u64)U_cur[t_star];
        for (int i = 0; i < d; i++) {
            u64 diff64 = ((u64)U_cur[lat->other_ts[i]]) - u_star64;
            w_vec[i] = (double)diff64;
        }
    } else {
        for (int i = 0; i < d; i++) {
            int t = lat->other_ts[i];
            int ms = (int)lat->M_shift[i];
            u128 M_mask = (((u128)1) << ms) - 1;
            u128 diff_u = (U_cur[t] - U_cur[t_star]) & M_mask;
            int sh = ms - 64;
            if (sh > 0) {
                w_vec[i] = (double)((u64)(diff_u >> sh)) * (double)(1ULL << sh);
            } else {
                u64 mask64 = (ms == 64) ? ~0ULL : ((1ULL << ms) - 1ULL);
                w_vec[i] = (double)(((u64)diff_u) & mask64);
            }
        }
    }

    double ad[6];
    i64 cr[6];
    for (int i = 0; i < d; i++) {
        double s = 0.0;
        for (int j = 0; j < d; j++) s += w_vec[j] * lat->H_inv[j][i];
        ad[i] = s;
        cr[i] = fast_round_double(s);
    }

    if (lat->mod_z_bits <= 64 && k_enum <= 1) {
        u64 z64 = 0;
        for (int i = 0; i < d; i++) z64 += ((u64)cr[i]) * lat->z_basis_lo[i];
        u64 zmask64 = (lat->mod_z_bits == 64) ? ~0ULL : ((1ULL << lat->mod_z_bits) - 1ULL);
        out_z0_list[0] = (u128)(z64 & zmask64);
        *out_n_z0 = 1;
        return;
    }

    u128 mod_z_mask = (((u128)1) << lat->mod_z_bits) - 1;
    u128 z0_base = 0;
    for (int i = 0; i < d; i++) {
        u128 zb = make_u128(lat->z_basis_hi[i], lat->z_basis_lo[i]);
        z0_base += ((u128)(i128)cr[i]) * zb;
    }
    out_z0_list[0] = z0_base & mod_z_mask;
    int n_emit = 1;

    if (k_enum > 1) {
        /* Sort top 3 fractional coordinates closest to 0.5 */
        int idx_ord[6] = {0, 1, 2, 3, 4, 5};
        double dist_half[6];
        i64 sdir[6];
        for (int i = 0; i < d; i++) {
            double rem = ad[i] - (double)cr[i];
            sdir[i] = (rem >= 0.0) ? 1 : -1;
            dist_half[i] = 0.5 - fabs(rem);
        }
        for (int i = 0; i < d; i++) {
            for (int j = i + 1; j < d; j++) {
                if (dist_half[idx_ord[j]] < dist_half[idx_ord[i]]) {
                    int tmp = idx_ord[i]; idx_ord[i] = idx_ord[j]; idx_ord[j] = tmp;
                }
            }
        }
        int nb = (k_enum >= 8) ? 3 : ((k_enum >= 4) ? 2 : 1);
        if (nb > d) nb = d;
        for (int mask = 1; mask < (1 << nb); mask++) {
            u128 z_try = z0_base;
            for (int b = 0; b < nb; b++) {
                if ((mask >> b) & 1) {
                    int ci = idx_ord[b];
                    u128 zb = make_u128(lat->z_basis_hi[ci], lat->z_basis_lo[ci]);
                    z_try += ((u128)(i128)sdir[ci]) * zb;
                }
            }
            out_z0_list[n_emit++] = z_try & mod_z_mask;
        }
    }
    *out_n_z0 = n_emit;
}

/* Test one assignment for the integer stream. */
static bool run_5d_u64_task(const u64 *X_win, int n_avail,
                            const aniso_lattice_t *lat, int ell_g, int polarity_b,
                            double kappa, int k_enum,
                            const u8 rots[6][64], const int c_len[6],
                            engine_5d_t *eng, u64 w0_guess,
                            u128 *out_Ss, u128 *out_c) {
    const int q = lat->q;
    const u64 stride = 1ULL << q;
    const bool dpol = (lat->dual_polarity != 0);
    const int ell_eff = dpol ? ell_g : (ell_g + 1);
    const int K_top = lat->K_top;
    const int shift_to_64 = K_top - 64;
    const u128 mod_top_mask = (K_top == 128) ? (~(u128)0) : ((((u128)1) << K_top) - 1);
    const u64 mask_ell_eff = (1ULL << ell_eff) - 1ULL;

    u8 B[5];
    u8 B2_sat[5];
    u32 inv_sig2_q16[5];
    for (int m = 0; m < 5; m++) {
        double sig_frac = (lat->g_norms[m] / sqrt(12.0)) * ldexp(1.0, 58 - ell_eff - K_top);
        double sb = 256.0 * sig_frac;
        int bm = (int)ceil(kappa * sb + ldexp(6.0, -56));
        if (bm < 1) bm = 1;
        if (bm > 128) bm = 128;
        B[m] = (u8)bm;
        B2_sat[m] = (u8)((2 * bm > 255) ? 255 : (2 * bm));
        inv_sig2_q16[m] = (u32)floor(65536.0 / (sb * sb));
    }
    const u32 chi2_thresh = (u32)ceil(65536.0 * 7.5);

    u128 polA_s[8], powA_s[8], polA1[32], powA1[32];
    for (int t = 0; t < 8; t++) geom_sum_pow((u64)t * stride, G_A, &polA_s[t], &powA_s[t]);
    for (int i = 0; i < 32; i++) geom_sum_pow((u64)i, G_A, &polA1[i], &powA1[i]);
    u128 P_q_inv = inv_mod_u128(polA_s[1] >> q);

    u64 pre_Y_s1[9][64];
    for (int si = 1; si <= 8 && si < n_avail; si++) {
        for (unsigned int r = 0; r < 64; r++) pre_Y_s1[si][r] = rotl64(X_win[si], r);
    }

    /* The increment is odd. */
    u128 K_base[8];
    u128 U_hat[6][64];
    u64  v_step[6][64][5];

    for (int t = 0; t < 8; t++) {
        u128 st_b = powA_s[t] * (u128)w0_guess + polA_s[t] * 1ULL;
        K_base[t] = dpol ? mul_alpha(st_b, polarity_b) : st_b;
    }

    for (int t = 0; t < 6; t++) {
        u64 Xt = X_win[t * stride];
        int mt = dpol ? lat->m_vec[t] : 0;
        int u_bits = dpol ? (65 + mt) : 64;
        u128 u_mask = (((u128)1) << u_bits) - 1;
        u64 wt = ((u64)K_base[t]) & mask_ell_eff;
        u128 kt_hi = K_base[t] >> ell_eff;

        for (int idx = 0; idx < c_len[t]; idx++) {
            unsigned int r = rots[t][idx];
            u64 Yt = rotl64(Xt, r);
            u64 Tt;
            if (dpol) {
                u64 mod_phi_mask = (1ULL << (1 + ell_eff + mt)) - 1ULL;
                u64 phi_t = polarity_b
                    ? ((Yt + 2ULL * ((~Yt) & wt & mask_ell_eff)) & mod_phi_mask)
                    : ((Yt - 2ULL * (Yt & wt & mask_ell_eff)) & mod_phi_mask);
                Tt = (r ^ (Yt >> 58)) + (phi_t << 6);
            } else {
                Tt = (r ^ (Yt >> 58)) + (((wt ^ Yt) & mask_ell_eff) << 6);
            }
            u128 ut = ((((u128)Tt) << (58 - ell_eff)) - kt_hi) & u_mask;
            U_hat[t][idx] = ut;
            for (int m = 0; m < 5; m++) {
                u128 prod = (((u128)(i128)lat->g_dual[m][t]) * ut) & mod_top_mask;
                v_step[t][idx][m] = (u64)(prod >> shift_to_64);
            }
        }
    }

    /* Precompute fast L1 bitfield on strided t = 6 (and t = 7 if available) */
    bool has_t6 = ((int)(6 * stride) < n_avail);
    bool has_t7 = ((int)(7 * stride) < n_avail);
    u8 good_t6[16384], good_t7[16384];
    u128 sum6 = 0, sum7 = 0;
    {
        u128 ca = 1;
        for (int s = 0; s < 6; s++) { sum6 += ca; ca *= powA_s[1]; }
        sum7 = sum6 + ca;
    }
    const u64 mask_mid_eff = (1ULL << (6 + ell_eff)) - 1ULL;
    if (has_t6) {
        memset(good_t6, 0, sizeof(good_t6));
        u64 X6 = X_win[6 * stride];
        u64 max_b0 = dpol ? 0 : 1;
        u128 st6 = powA_s[6] * (u128)w0_guess + polA_s[6] * 1ULL;
        for (u64 b0 = 0; b0 <= max_b0; b0++) {
            u64 W6 = (((u64)st6) + (b0 << (ell_eff - 1))) & mask_ell_eff;
            for (unsigned int r = 0; r < 64; r++) {
                u64 Y6 = rotl64(X6, r);
                u64 g1 = (r ^ (Y6 >> 58)) + (((W6 ^ Y6) & mask_ell_eff) << 6);
                u64 g2 = (g1 - 1ULL) & mask_mid_eff;
                good_t6[g1 >> 3] |= (u8)(1U << (g1 & 7));
                good_t6[g2 >> 3] |= (u8)(1U << (g2 & 7));
                if (!dpol) {
                    u64 g3 = g1 ^ (1ULL << (6 + ell_eff - 1));
                    u64 g4 = g2 ^ (1ULL << (6 + ell_eff - 1));
                    good_t6[g3 >> 3] |= (u8)(1U << (g3 & 7));
                    good_t6[g4 >> 3] |= (u8)(1U << (g4 & 7));
                }
            }
        }
    }
    if (has_t7) {
        memset(good_t7, 0, sizeof(good_t7));
        u64 X7 = X_win[7 * stride];
        u64 max_b0 = dpol ? 0 : 1;
        u128 st7 = powA_s[7] * (u128)w0_guess + polA_s[7] * 1ULL;
        for (u64 b0 = 0; b0 <= max_b0; b0++) {
            u64 W7 = (((u64)st7) + (b0 << (ell_eff - 1))) & mask_ell_eff;
            for (unsigned int r = 0; r < 64; r++) {
                u64 Y7 = rotl64(X7, r);
                u64 g1 = (r ^ (Y7 >> 58)) + (((W7 ^ Y7) & mask_ell_eff) << 6);
                u64 g2 = (g1 - 1ULL) & mask_mid_eff;
                good_t7[g1 >> 3] |= (u8)(1U << (g1 & 7));
                good_t7[g2 >> 3] |= (u8)(1U << (g2 & 7));
                if (!dpol) {
                    u64 g3 = g1 ^ (1ULL << (6 + ell_eff - 1));
                    u64 g4 = g2 ^ (1ULL << (6 + ell_eff - 1));
                    good_t7[g3 >> 3] |= (u8)(1U << (g3 & 7));
                    good_t7[g4 >> 3] |= (u8)(1U << (g4 & 7));
                }
            }
        }
    }

    /* Sort the left table into buckets. */
    memset(eng->counts, 0, sizeof(eng->counts));
    for (int i2 = 0; i2 < c_len[2]; i2++) {
        u64 s20 = v_step[2][i2][0], s21 = v_step[2][i2][1];
        u64 s22 = v_step[2][i2][2], s23 = v_step[2][i2][3];
        for (int i1 = 0; i1 < c_len[1]; i1++) {
            u64 s10 = s20 + v_step[1][i1][0], s11 = s21 + v_step[1][i1][1];
            u64 s12 = s22 + v_step[1][i1][2], s13 = s23 + v_step[1][i1][3];
            for (int i0 = 0; i0 < c_len[0]; i0++) {
                u32 bkt = (((u32)((s10 + v_step[0][i0][0]) >> 60)) << 10)
                        | (((u32)((s11 + v_step[0][i0][1]) >> 60)) << 6)
                        | (((u32)((s12 + v_step[0][i0][2]) >> 61)) << 3)
                        | (((u32)((s13 + v_step[0][i0][3]) >> 61)));
                eng->counts[bkt + 1]++;
            }
        }
    }
    for (int b = 0; b < N5_BUCKETS; b++) {
        eng->counts[b + 1] += eng->counts[b];
        eng->ptr[b] = eng->counts[b];
    }

    for (u32 i2 = 0; i2 < (u32)c_len[2]; i2++) {
        u64 s2[5]; for (int m = 0; m < 5; m++) s2[m] = v_step[2][i2][m];
        for (u32 i1 = 0; i1 < (u32)c_len[1]; i1++) {
            u64 s1[5]; for (int m = 0; m < 5; m++) s1[m] = s2[m] + v_step[1][i1][m];
            u64 rot_hi = (((u64)i1 << 6) | ((u64)i2 << 12)) << 40;
            for (u32 i0 = 0; i0 < (u32)c_len[0]; i0++) {
                u64 v0 = s1[0] + v_step[0][i0][0], v1 = s1[1] + v_step[0][i0][1];
                u64 v2 = s1[2] + v_step[0][i0][2], v3 = s1[3] + v_step[0][i0][3];
                u64 v4 = s1[4] + v_step[0][i0][4];
                u32 bkt = (((u32)(v0 >> 60)) << 10) | (((u32)(v1 >> 60)) << 6)
                        | (((u32)(v2 >> 61)) << 3)  | (((u32)(v3 >> 61)));
                eng->left_sorted[eng->ptr[bkt]++] = (v0 >> 56) | ((v1 >> 56) << 8) | ((v2 >> 56) << 16)
                                                  | ((v3 >> 56) << 24) | ((v4 >> 56) << 32)
                                                  | ((u64)i0 << 40) | rot_hi;
            }
        }
    }

    const __m128i v_2B = _mm_set_epi8(
        (char)255, (char)255, (char)255, (char)255, (char)255, (char)255, (char)255, (char)255,
        (char)255, (char)255, (char)255,
        (char)B2_sat[4], (char)B2_sat[3], (char)B2_sat[2], (char)B2_sat[1], (char)B2_sat[0]
    );

    const int total_bits = dpol ? (K_top + ell_g) : (64 + ell_eff);
    const u128 total_mask = (((u128)1) << total_bits) - 1;
    const u128 mask_64_eff = (((u128)1) << (64 + ell_eff)) - 1;

    /* Stream the right side without storing a second table. */
    for (int i5 = 0; i5 < c_len[5]; i5++) {
        u64 r5[5]; for (int m = 0; m < 5; m++) r5[m] = v_step[5][i5][m];
        for (int i4 = 0; i4 < c_len[4]; i4++) {
            u64 r4[5]; for (int m = 0; m < 5; m++) r4[m] = r5[m] + v_step[4][i4][m];
            for (int i3 = 0; i3 < c_len[3]; i3++) {
                u8 rq[5];
                for (int m = 0; m < 5; m++) rq[m] = (u8)((-(r4[m] + v_step[3][i3][m])) >> 56);

                __m128i v_low = _mm_set_epi8(
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    (char)(u8)(rq[4] - B[4]), (char)(u8)(rq[3] - B[3]),
                    (char)(u8)(rq[2] - B[2]), (char)(u8)(rq[1] - B[1]), (char)(u8)(rq[0] - B[0])
                );

                int b0[16], b1[16], b2[8], b3[8];
                int n0 = unique_bins(rq[0], B[0], 4, 15, b0);
                int n1 = unique_bins(rq[1], B[1], 4, 15, b1);
                int n2 = unique_bins(rq[2], B[2], 5,  7, b2);
                int n3 = unique_bins(rq[3], B[3], 5,  7, b3);

                for (int a0 = 0; a0 < n0; a0++) {
                    int p0 = b0[a0] << 10;
                    for (int a1 = 0; a1 < n1; a1++) {
                        int p1 = p0 | (b1[a1] << 6);
                        for (int a2 = 0; a2 < n2; a2++) {
                            int p2 = p1 | (b2[a2] << 3);
                            for (int a3 = 0; a3 < n3; a3++) {
                                int bkt = p2 | b3[a3];
                                u32 k_end = eng->counts[bkt + 1];
                                for (u32 k = eng->counts[bkt]; k < k_end; k++) {
                                    u64 packed = eng->left_sorted[k];
                                    __m128i vL   = _mm_cvtsi64_si128((i64)packed);
                                    __m128i diff = _mm_sub_epi8(vL, v_low);
                                    __m128i over = _mm_subs_epu8(diff, v_2B);
                                    if (__builtin_expect((_mm_cvtsi128_si64(over) & 0xFFFFFFFFFFULL) == 0, 0)) {
                                        u32 chi2 = 0;
                                        for (int m = 0; m < 5; m++) {
                                            int dq = (int)(int8_t)((u8)(packed >> (m * 8)) - rq[m]);
                                            int adq = dq < 0 ? -dq : dq;
                                            if (adq > 0) adq -= 1;
                                            chi2 += (u32)(adq * adq) * inv_sig2_q16[m];
                                        }
                                        if (chi2 > chi2_thresh) continue;
                                        eng->stat_sphere_surv++;

                                        u32 rL = (u32)(packed >> 40);
                                        int idx0 = (int)(rL & 63U);
                                        int idx1 = (int)((rL >> 6) & 63U);
                                        int idx2 = (int)((rL >> 12) & 63U);

                                        u128 U_cur[6] = {
                                            U_hat[0][idx0], U_hat[1][idx1], U_hat[2][idx2],
                                            U_hat[3][i3],   U_hat[4][i4],   U_hat[5][i5]
                                        };
                                        unsigned int r0_real = rots[0][idx0];
                                        u64 Y0 = rotl64(X_win[0], r0_real);
                                        u64 s0_mid0 = (r0_real ^ (Y0 >> 58)) + (((w0_guess ^ Y0) & mask_ell_eff) << 6);

                                        u128 z0_cands[8];
                                        int n_z0 = 0;
                                        nearest_planes_z0(lat, U_cur, k_enum, z0_cands, &n_z0);

                                        for (int zi = 0; zi < n_z0; zi++) {
                                            u128 dS_str;
                                            if (dpol) {
                                                u128 dV0 = ((K_base[1] - K_base[0]) + (z0_cands[zi] << ell_g)) & total_mask;
                                                dS_str = mul_alpha_inv(dV0, polarity_b) & total_mask;
                                            } else {
                                                dS_str = ((K_base[1] - K_base[0]) + (z0_cands[zi] << ell_eff)) & total_mask;
                                            }

                                            if (has_t6) {
                                                u128 nab6 = (dS_str * sum6) & mask_64_eff;
                                                u64 p6 = (s0_mid0 + (u64)(nab6 >> 58)) & mask_mid_eff;
                                                if (((good_t6[p6 >> 3] >> (p6 & 7)) & 1U) == 0U) continue;
                                            }
                                            if (has_t7) {
                                                u128 nab7 = (dS_str * sum7) & mask_64_eff;
                                                u64 p7 = (s0_mid0 + (u64)(nab7 >> 58)) & mask_mid_eff;
                                                if (((good_t7[p7 >> 3] >> (p7 & 7)) & 1U) == 0U) continue;
                                            }

                                            u64 max_b0 = dpol ? 0 : 1;
                                            for (u64 b0_bit = 0; b0_bit <= max_b0; b0_bit++) {
                                                u64 w0_full = dpol ? w0_guess : (w0_guess | (b0_bit << (ell_eff - 1)));
                                                if (verify_and_lift_u64_candidate(X_win, n_avail, polA1, P_q_inv,
                                                                                  pre_Y_s1, q, ell_eff, total_bits,
                                                                                  w0_full, r0_real, dS_str,
                                                                                  out_Ss, out_c)) {
                                                    return true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return false;
}

/* Uniform float64 outputs. */
typedef struct {
    unsigned int r;
    u64 y_fill_mask;
} gap_sym_t;

static int build_gap_alphabet(int ell, int g_max, gap_sym_t *out_syms) {
    const u64 km_X = (~0ULL) << 11;
    int total = 0;
    for (unsigned int r = 0; r < 64; r++) {
        u64 km_Y = rotl64(km_X, r);
        int missing_bits[16];
        int n_miss = 0;
        for (int b = 0; b < ell; b++) {
            if (((km_Y >> b) & 1ULL) == 0ULL) missing_bits[n_miss++] = b;
        }
        for (int b = 58; b < 64; b++) {
            if (((km_Y >> b) & 1ULL) == 0ULL) missing_bits[n_miss++] = b;
        }
        if (n_miss <= g_max) {
            for (int mask = 0; mask < (1 << n_miss); mask++) {
                u64 y_fill = 0;
                for (int j = 0; j < n_miss; j++) {
                    if ((mask >> j) & 1) y_fill |= (1ULL << missing_bits[j]);
                }
                out_syms[total].r = r;
                out_syms[total].y_fill_mask = y_fill;
                total++;
            }
        }
    }
    return total;
}

static bool run_5d_float64_task(const u64 *X_trunc_win, int n_avail,
                                const aniso_lattice_t *lat, int ell, double kappa,
                                const gap_sym_t *alpha, int A_len,
                                engine_5d_t *eng, u64 w0_prime,
                                u128 *out_Ss, u128 *out_c) {
    const int q = lat->q;
    const u64 stride = 1ULL << q;
    const u64 mask_ell = (1ULL << ell) - 1ULL;
    const u64 mask_mid = (1ULL << (6 + ell)) - 1ULL;

    u8 B[5], B2_sat[5];
    u32 inv_sig2_q16[5];
    for (int m = 0; m < 5; m++) {
        double sig_frac = (lat->g_norms[m] / sqrt(12.0)) * ldexp(1.0, -6 - ell);
        double sb = 256.0 * sig_frac;
        int bm = (int)ceil(kappa * sb + ldexp(6.0, -56));
        if (bm < 1) bm = 1;
        if (bm > 128) bm = 128;
        B[m] = (u8)bm;
        B2_sat[m] = (u8)((2 * bm > 255) ? 255 : (2 * bm));
        inv_sig2_q16[m] = (u32)floor(65536.0 / (sb * sb));
    }
    const u32 chi2_thresh = (u32)ceil(65536.0 * 7.5);

    u128 polA_s[10], powA_s[10], polA1[64], powA1[64];
    for (int t = 0; t < 10; t++) geom_sum_pow((u64)t * stride, G_A, &polA_s[t], &powA_s[t]);
    for (int i = 0; i < 64; i++) geom_sum_pow((u64)i, G_A, &polA1[i], &powA1[i]);
    u128 P_q_inv = inv_mod_u128(polA_s[1] >> q);

    u64 pre_Y_s1[17][64], pre_maskT_ell[64];
    {
        const u64 km_X = (~0ULL) << 11;
        for (unsigned int r = 0; r < 64; r++) {
            u64 kmY = rotl64(km_X, r);
            pre_maskT_ell[r] = (kmY >> 58) | ((kmY & mask_ell) << 6);
        }
        for (int si = 1; si <= 16 && si < n_avail; si++) {
            u64 Xb = X_trunc_win[si] << 11;
            for (unsigned int r = 0; r < 64; r++) pre_Y_s1[si][r] = rotl64(Xb, r);
        }
    }

    /* Precompute strided L1 bitmaps at t = 6, 7, 8 (16 KiB each for ell<=11!) */
    u8 good_str[3][16384];
    int n_str_chk = 0;
    u128 sum_Aq[9];
    {
        u128 acc = 0, cp = 1;
        for (int t = 0; t <= 8; t++) { sum_Aq[t] = acc; acc += cp; cp *= powA_s[1]; }
        const u64 km_X = (~0ULL) << 11;
        for (int idx = 0; idx < 3; idx++) {
            int t = 6 + idx;
            if ((int)(t * stride) >= n_avail) break;
            memset(good_str[idx], 0, sizeof(good_str[idx]));
            u64 Xb = X_trunc_win[t * stride] << 11;
            u128 Kt_b = powA_s[t] * (u128)w0_prime + polA_s[t] * 1ULL;
            for (u64 b0 = 0; b0 <= 1; b0++) {
                u64 Wt = (((u64)Kt_b) + (b0 << (ell - 1))) & mask_ell;
                for (unsigned int r = 0; r < 64; r++) {
                    u64 Yb = rotl64(Xb, r);
                    u64 kmY = rotl64(km_X, r);
                    u64 maskT = (kmY >> 58) | ((kmY & mask_ell) << 6);
                    u64 baseT = ((r ^ (Yb >> 58)) + (((Wt ^ Yb) & mask_ell) << 6)) & maskT;
                    u64 inv_mask = (~maskT) & mask_mid;
                    u64 sub = 0;
                    do {
                        u64 g1 = baseT | sub;
                        u64 g2 = (g1 - 1ULL) & mask_mid;
                        u64 g3 = g1 ^ (1ULL << (6 + ell - 1));
                        u64 g4 = g2 ^ (1ULL << (6 + ell - 1));
                        good_str[idx][g1 >> 3] |= (u8)(1U << (g1 & 7));
                        good_str[idx][g2 >> 3] |= (u8)(1U << (g2 & 7));
                        good_str[idx][g3 >> 3] |= (u8)(1U << (g3 & 7));
                        good_str[idx][g4 >> 3] |= (u8)(1U << (g4 & 7));
                        sub = (sub - inv_mask) & inv_mask;
                    } while (sub != 0);
                }
            }
            n_str_chk++;
        }
    }

    u128 K_base[6];
    u64 U_hat[6][64], v_step[6][64][5];
    for (int t = 0; t < 6; t++) {
        K_base[t] = powA_s[t] * (u128)w0_prime + polA_s[t] * 1ULL;
        u64 kl = ((u64)K_base[t]) & mask_ell;
        u64 km = (u64)(K_base[t] >> ell);
        u64 Xb = X_trunc_win[t * stride] << 11;
        for (int a = 0; a < A_len; a++) {
            u64 Yt = rotl64(Xb, alpha[a].r) | alpha[a].y_fill_mask;
            u64 Tt = (alpha[a].r ^ (Yt >> 58)) + (((kl ^ Yt) & mask_ell) << 6);
            u64 ut = (Tt << (58 - ell)) - km;
            U_hat[t][a] = ut;
            for (int m = 0; m < 5; m++) v_step[t][a][m] = ((u64)lat->g_dual[m][t]) * ut;
        }
    }

    memset(eng->counts, 0, sizeof(eng->counts));
    for (int a2 = 0; a2 < A_len; a2++) {
        u64 s20 = v_step[2][a2][0], s21 = v_step[2][a2][1], s22 = v_step[2][a2][2], s23 = v_step[2][a2][3];
        for (int a1 = 0; a1 < A_len; a1++) {
            u64 s10 = s20 + v_step[1][a1][0], s11 = s21 + v_step[1][a1][1];
            u64 s12 = s22 + v_step[1][a1][2], s13 = s23 + v_step[1][a1][3];
            for (int a0 = 0; a0 < A_len; a0++) {
                u32 bkt = (((u32)((s10 + v_step[0][a0][0]) >> 60)) << 10)
                        | (((u32)((s11 + v_step[0][a0][1]) >> 60)) << 6)
                        | (((u32)((s12 + v_step[0][a0][2]) >> 61)) << 3)
                        | (((u32)((s13 + v_step[0][a0][3]) >> 61)));
                eng->counts[bkt + 1]++;
            }
        }
    }
    for (int b = 0; b < N5_BUCKETS; b++) {
        eng->counts[b + 1] += eng->counts[b];
        eng->ptr[b] = eng->counts[b];
    }
    for (u32 a2 = 0; a2 < (u32)A_len; a2++) {
        u64 s2[5]; for (int m = 0; m < 5; m++) s2[m] = v_step[2][a2][m];
        for (u32 a1 = 0; a1 < (u32)A_len; a1++) {
            u64 s1[5]; for (int m = 0; m < 5; m++) s1[m] = s2[m] + v_step[1][a1][m];
            u64 r_hi = (((u64)a1 << 6) | ((u64)a2 << 12)) << 40;
            for (u32 a0 = 0; a0 < (u32)A_len; a0++) {
                u64 v0 = s1[0] + v_step[0][a0][0], v1 = s1[1] + v_step[0][a0][1];
                u64 v2 = s1[2] + v_step[0][a0][2], v3 = s1[3] + v_step[0][a0][3];
                u64 v4 = s1[4] + v_step[0][a0][4];
                u32 bkt = (((u32)(v0 >> 60)) << 10) | (((u32)(v1 >> 60)) << 6)
                        | (((u32)(v2 >> 61)) << 3)  | (((u32)(v3 >> 61)));
                eng->left_sorted[eng->ptr[bkt]++] = (v0 >> 56) | ((v1 >> 56) << 8) | ((v2 >> 56) << 16)
                                                  | ((v3 >> 56) << 24) | ((v4 >> 56) << 32)
                                                  | ((u64)a0 << 40) | r_hi;
            }
        }
    }

    const __m128i v_2B = _mm_set_epi8(
        (char)255, (char)255, (char)255, (char)255, (char)255, (char)255, (char)255, (char)255,
        (char)255, (char)255, (char)255,
        (char)B2_sat[4], (char)B2_sat[3], (char)B2_sat[2], (char)B2_sat[1], (char)B2_sat[0]
    );
    const u128 mask_64_ell = (((u128)1) << (64 + ell)) - 1;

    for (int a5 = 0; a5 < A_len; a5++) {
        u64 r5[5]; for (int m = 0; m < 5; m++) r5[m] = v_step[5][a5][m];
        for (int a4 = 0; a4 < A_len; a4++) {
            u64 r4[5]; for (int m = 0; m < 5; m++) r4[m] = r5[m] + v_step[4][a4][m];
            for (int a3 = 0; a3 < A_len; a3++) {
                u8 rq[5];
                for (int m = 0; m < 5; m++) rq[m] = (u8)((-(r4[m] + v_step[3][a3][m])) >> 56);
                __m128i v_low = _mm_set_epi8(
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    (char)(u8)(rq[4] - B[4]), (char)(u8)(rq[3] - B[3]),
                    (char)(u8)(rq[2] - B[2]), (char)(u8)(rq[1] - B[1]), (char)(u8)(rq[0] - B[0])
                );
                int b0[16], b1[16], b2[8], b3[8];
                int n0 = unique_bins(rq[0], B[0], 4, 15, b0);
                int n1 = unique_bins(rq[1], B[1], 4, 15, b1);
                int n2 = unique_bins(rq[2], B[2], 5,  7, b2);
                int n3 = unique_bins(rq[3], B[3], 5,  7, b3);

                for (int i0 = 0; i0 < n0; i0++) {
                    int p0 = b0[i0] << 10;
                    for (int i1 = 0; i1 < n1; i1++) {
                        int p1 = p0 | (b1[i1] << 6);
                        for (int i2 = 0; i2 < n2; i2++) {
                            int p2 = p1 | (b2[i2] << 3);
                            for (int i3 = 0; i3 < n3; i3++) {
                                int bkt = p2 | b3[i3];
                                u32 kend = eng->counts[bkt + 1];
                                for (u32 k = eng->counts[bkt]; k < kend; k++) {
                                    u64 packed = eng->left_sorted[k];
                                    __m128i vL   = _mm_cvtsi64_si128((i64)packed);
                                    __m128i diff = _mm_sub_epi8(vL, v_low);
                                    __m128i over = _mm_subs_epu8(diff, v_2B);
                                    if (__builtin_expect((_mm_cvtsi128_si64(over) & 0xFFFFFFFFFFULL) == 0, 0)) {
                                        u32 chi2 = 0;
                                        for (int m = 0; m < 5; m++) {
                                            int dq = (int)(int8_t)((u8)(packed >> (m * 8)) - rq[m]);
                                            int adq = dq < 0 ? -dq : dq;
                                            if (adq > 0) adq -= 1;
                                            chi2 += (u32)(adq * adq) * inv_sig2_q16[m];
                                        }
                                        if (chi2 > chi2_thresh) continue;
                                        eng->stat_sphere_surv++;

                                        u32 sL = (u32)(packed >> 40);
                                        int sy0 = (int)(sL & 63U), sy1 = (int)((sL >> 6) & 63U), sy2 = (int)((sL >> 12) & 63U);
                                        u128 U_cur[6] = { U_hat[0][sy0], U_hat[1][sy1], U_hat[2][sy2],
                                                          U_hat[3][a3],  U_hat[4][a4],  U_hat[5][a5] };

                                        u128 z0_list[4];
                                        int n_z0 = 0;
                                        nearest_planes_z0(lat, U_cur, 1, z0_list, &n_z0);
                                        u128 dS_str = ((K_base[1] - K_base[0]) + (z0_list[0] << ell)) & mask_64_ell;

                                        unsigned int r0 = alpha[sy0].r;
                                        u64 Y0_init = rotl64(X_trunc_win[0] << 11, r0) | alpha[sy0].y_fill_mask;
                                        u64 s0_58 = r0 ^ (Y0_init >> 58);
                                        u64 s0_mid0 = s0_58 + (((w0_prime ^ Y0_init) & mask_ell) << 6);

                                        bool ok_str = true;
                                        for (int idx = 0; idx < n_str_chk; idx++) {
                                            u128 nab = (dS_str * sum_Aq[6 + idx]) & mask_64_ell;
                                            u64 pt = (s0_mid0 + (u64)(nab >> 58)) & mask_mid;
                                            if (((good_str[idx][pt >> 3] >> (pt & 7)) & 1U) == 0U) { ok_str = false; break; }
                                        }
                                        if (!ok_str) continue;

                                        int s1_bits = 64 + ell - q;
                                        u128 s1_mask = (((u128)1) << s1_bits) - 1;
                                        u128 dS1_base = ((dS_str >> q) * P_q_inv) & s1_mask;
                                        int low_p_bits = 6 + ell - q;
                                        u64 low_p_mask = (1ULL << low_p_bits) - 1ULL;
                                        u64 tq_max = 1ULL << q;
                                        u64 tq_mask = tq_max - 1ULL;

                                        for (u64 b0_bit = 0; b0_bit <= 1; b0_bit++) {
                                            u64 w0f = w0_prime | (b0_bit << (ell - 1));
                                            u64 s0m = s0_58 + (((w0f ^ Y0_init) & mask_ell) << 6);
                                            u64 w_1 = (w0f + (u64)dS1_base) & mask_ell;
                                            u64 bp0 = (s0m + (u64)(dS1_base >> 58)) & mask_mid;
                                            u64 bp1 = (bp0 + 1ULL) & mask_mid;

                                            u64 valid_tq[16];
                                            memset(valid_tq, 0, sizeof(valid_tq));
                                            bool any_tq = false;

                                            for (unsigned int r = 0; r < 64; r++) {
                                                u64 Yb = pre_Y_s1[1][r];
                                                u64 mT = pre_maskT_ell[r];
                                                u64 cT = (r ^ (Yb >> 58)) + (((w_1 ^ Yb) & mask_ell) << 6);
                                                u64 m_hi = (mT >> low_p_bits) & tq_mask;
                                                u64 inv_hi = (~m_hi) & tq_mask;
                                                u64 c_hi = (cT >> low_p_bits) & tq_mask;

                                                if (((cT ^ bp0) & mT & low_p_mask) == 0) {
                                                    u64 sub = 0;
                                                    do {
                                                        u64 tq = ((c_hi | sub) - (bp0 >> low_p_bits)) & tq_mask;
                                                        u64 p_test = (bp0 + (tq << low_p_bits)) & mask_mid;
                                                        if (((cT ^ p_test) & mT) == 0) {
                                                            valid_tq[tq >> 6] |= (1ULL << (tq & 63));
                                                            any_tq = true;
                                                        }
                                                        sub = (sub - inv_hi) & inv_hi;
                                                    } while (sub != 0);
                                                }
                                                if (((cT ^ bp1) & mT & low_p_mask) == 0) {
                                                    u64 sub = 0;
                                                    do {
                                                        u64 tq = ((c_hi | sub) - (bp1 >> low_p_bits)) & tq_mask;
                                                        u64 p_test = (bp1 + (tq << low_p_bits)) & mask_mid;
                                                        if (((cT ^ p_test) & mT) == 0) {
                                                            valid_tq[tq >> 6] |= (1ULL << (tq & 63));
                                                            any_tq = true;
                                                        }
                                                        sub = (sub - inv_hi) & inv_hi;
                                                    } while (sub != 0);
                                                }
                                            }
                                            if (!any_tq) continue;

                                            int n_limbs = (int)((tq_max + 63ULL) >> 6);
                                            for (int limb = 0; limb < n_limbs; limb++) {
                                                u64 m64 = valid_tq[limb];
                                                while (m64 != 0) {
                                                    unsigned int bit = (unsigned int)__builtin_ctzll(m64);
                                                    m64 &= (m64 - 1ULL);
                                                    u64 tq = ((u64)limb << 6) | bit;
                                                    if (tq >= tq_max) break;
                                                    u128 dS1_cand = dS1_base | (((u128)tq) << s1_bits);
                                                    bool ok12 = true;
                                                    for (int si = 2; si <= 16 && si < n_avail; si++) {
                                                        u128 nab = (dS1_cand * polA1[si]) & mask_64_ell;
                                                        u64 w_i = (w0f + (u64)nab) & mask_ell;
                                                        u64 p0 = (s0m + (u64)(nab >> 58)) & mask_mid;
                                                        u64 p1 = (p0 + 1ULL) & mask_mid;
                                                        bool r_ok = false;
                                                        for (unsigned int r = 0; r < 64; r++) {
                                                            u64 Yb = pre_Y_s1[si][r];
                                                            u64 mT = pre_maskT_ell[r];
                                                            u64 cT = (r ^ (Yb >> 58)) + (((w_i ^ Yb) & mask_ell) << 6);
                                                            if (((cT ^ p0) & mT) == 0 || ((cT ^ p1) & mT) == 0) {
                                                                r_ok = true; break;
                                                            }
                                                        }
                                                        if (!r_ok) { ok12 = false; break; }
                                                    }
                                                    if (ok12) {
                                                        if (determine_state_float64(X_trunc_win, n_avail, polA1,
                                                                                      w0f, r0, Y0_init, dS1_cand, ell,
                                                                                      out_Ss, out_c)) {
                                                            return true;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return false;
}

static bool solve_uint64(const u64 *X, int D, const aniso_lattice_t *lat,
                                   int ell_g, double kappa, u32 max_left,
                                   u128 *out_S0, u128 *out_c, int *out_tasks_run) {
    u8 rots[6][64];
    int c_len[6] = {64, 64, 64, 64, 64, 64};
    for (int t = 0; t < 6; t++) for (int r = 0; r < 64; r++) rots[t][r] = (u8)r;

    const u32 n_tasks = 1U << ell_g;
    const u32 mask_w0 = n_tasks - 1U;
    const int avail_shifts = D - 5 * (1 << lat->q) - 32;
    const int max_shifts = (avail_shifts > 8) ? 8 : ((avail_shifts > 1) ? avail_shifts : 1);
    _Atomic bool found = false;
    int total_tasks = 0;
    u128 best_S0 = 0, best_c = 0;

    for (int s = 0; s < max_shifts && !found; s++) {
        #pragma omp parallel
        {
            engine_5d_t local_eng;
            engine_5d_init(&local_eng, max_left);
            #pragma omp for schedule(dynamic, 4)
            for (u32 ti = 0; ti < n_tasks; ti++) {
                if (found) continue;
                u64 w0_guess = (u64)((ti * 0x9E3779B9U + 0x3C6EF373U) & mask_w0);
                #pragma omp atomic
                total_tasks++;
                u128 Ss = 0, rc = 0;
                if (run_5d_u64_task(X + s, D - s, lat, ell_g, 1, kappa, 1,
                                    rots, c_len, &local_eng, w0_guess, &Ss, &rc)) {
                    #pragma omp critical
                    {
                        if (!found) {
                            found = true;
                            best_S0 = rewind_state(Ss, rc, (u64)s);
                            best_c  = rc;
                        }
                    }
                }
            }
            engine_5d_free(&local_eng);
        }
    }
    *out_S0 = best_S0;
    *out_c  = best_c;
    *out_tasks_run = total_tasks;
    return found;
}

static bool solve_float64(const double *F, int D, const aniso_lattice_t *lat,
                                   int ell, int g_max, u32 max_left,
                                   u128 *out_S0, u128 *out_c,
                                   int *out_shifts_tested, int *out_tasks_run) {
    u64 *X_trunc = (u64 *)malloc(sizeof(u64) * (size_t)D);
    if (!X_trunc) { perror("float buffer"); exit(2); }
    for (int i = 0; i < D; i++) X_trunc[i] = (u64)(F[i] * 9007199254740992.0);

    gap_sym_t alpha[64];
    int A_len = build_gap_alphabet(ell, g_max, alpha);
    const int ell_g = ell - 1;
    const u32 n_tasks = 1U << ell_g;
    const u32 mask_w0 = n_tasks - 1U;
    const int max_s = D - 5 * (1 << lat->q) - 48;
    _Atomic bool found = false;
    int shifts_run = 0, tasks_run = 0;
    u128 best_S0 = 0, best_c = 0;

    for (int s = 0; s < max_s && !found; s++) {
        shifts_run++;
        #pragma omp parallel
        {
            engine_5d_t local_eng;
            engine_5d_init(&local_eng, max_left);
            #pragma omp for schedule(dynamic, 8)
            for (u32 ti = 0; ti < n_tasks; ti++) {
                if (found) continue;
                u64 w0p = (u64)((ti * 0x9E3779B9U + 0xA54FF53AU) & mask_w0);
                #pragma omp atomic
                tasks_run++;
                u128 Ss = 0, rc = 0;
                if (run_5d_float64_task(X_trunc + s, D - s, lat, ell, 2.00,
                                        alpha, A_len, &local_eng, w0p, &Ss, &rc)) {
                    #pragma omp critical
                    {
                        if (!found) {
                            found = true;
                            best_S0 = rewind_state(Ss, rc, (u64)s);
                            best_c  = rc;
                        }
                    }
                }
            }
            engine_5d_free(&local_eng);
        }
    }
    free(X_trunc);
    *out_S0 = best_S0;
    *out_c  = best_c;
    *out_shifts_tested = shifts_run;
    *out_tasks_run = tasks_run;
    return found;
}

#include "seed.h"
#include "three_words.h"

/* The solvers return the state at the first output, one step after
   the state stored by NumPy immediately following initialization. */
static void numpy_seed(u128 draw, u128 inc, u32 seed[4]) {
    const u128 before = (draw - inc) * G_AINV;
    const u128 init = (before - inc) * G_AINV - inc;
    const u32 words[4] = {
        (u32)(init >> 64), (u32)(init >> 96), (u32)init, (u32)(init >> 32)
    };
    u32 pool[4];
    for (int j = 0; j < 4; ++j)
        pool[j] = ss_psi_b_inv(words[j], j);
    seedseq_invert_pool_to_entropy128(pool, seed);
}

enum { N_RAW = 8192, N_FLOAT = 16384 };

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    u32 seed[4];
    if (!strcmp(argv[1], "three")) {
        u64 x[3];
        if (fread(x, sizeof(*x), 3, stdin) != 3 || getchar() != EOF) return 2;
        if (!solve_three_words(x, seed)) return 1;
        return fwrite(seed, sizeof(*seed), 4, stdout) == 4 ? 0 : 2;
    }
    int tasks = 0, shifts = 0;
    u128 draw = 0, inc = 0;
    bool found;
    if (!strcmp(argv[1], "uint64")) {
        u64 x[N_RAW];
        if (fread(x, sizeof(*x), N_RAW, stdin) != N_RAW || getchar() != EOF) return 2;
        found = solve_uint64(x, N_RAW, &LAT_5D_ISO_Q10, 10, 2.15,
                                       262144, &draw, &inc, &tasks);
    } else if (!strcmp(argv[1], "float64")) {
        double x[N_FLOAT];
        if (fread(x, sizeof(*x), N_FLOAT, stdin) != N_FLOAT || getchar() != EOF) return 2;
        for (int i = 0; i < N_FLOAT; i++) {
            if (!(x[i] >= 0.0 && x[i] < 1.0) || x[i] * 0x1p53 != floor(x[i] * 0x1p53))
                return 2;
        }
        found = solve_float64(x, N_FLOAT, &LAT_5D_ISO_Q10, 11, 0,
                                       52000, &draw, &inc, &shifts, &tasks);
    } else {
        return 2;
    }
    if (!found) return 1;
    numpy_seed(draw, inc, seed);
    return fwrite(seed, sizeof(*seed), 4, stdout) == 4 ? 0 : 2;
}
