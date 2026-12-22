/* PCG64 from the first three raw words of a NumPy stream. */
#ifndef PCG64_THREE_WORDS_H
#define PCG64_THREE_WORDS_H

#include <omp.h>
typedef uint16_t u16;

typedef struct {
    int d;
    int q;
    int drop; /* -1 for consecutive {0..d} (diff U[j+1]-U[j]), 0..7 for mod-2^q 8-choose-7 (anchored U[j+1]-U[0]) */
    int mults[7];
    uint64_t z0_coeff[6]; /* exact u_strided mod 2^64 multiplier per primal row */
    uint64_t H_primal[6][6];
    double Gs_B[6][6]; /* Gram-Schmidt orthogonal vectors B^*[i][c] */
    double Gs_Bn[6];   /* ||B^*[i]||_2^2 */
    int64_t g_dual[6][7];
    double g_norm2[6];
    uint64_t g_pos_sum[6]; /* sum_{g_t > 0} g_t for exact 1-norm bound */
} short_lattice_t;

static const short_lattice_t three_word_lattice =
    { 2, 0, -1, { 0, 1, 2, 0, 0, 0, 0 },
      { 1501403623ULL, 18446744071737334351ULL, 0ULL, 0ULL, 0ULL, 0ULL },
      { { 1501403623ULL, 18446744073404577091ULL, 0ULL, 0ULL, 0ULL, 0ULL }, { 18446744071737334351ULL, 18446744061823828299ULL, 0ULL, 0ULL, 0ULL, 0ULL }, { 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL }, { 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL }, { 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL }, { 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL } },
      { { 1.50140362300000000e+09, -3.04974525000000000e+08, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00 }, { -2.39678491957950163e+09, -1.17994824708995857e+10, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00 }, { 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00 }, { 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00 }, { 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00 }, { 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00 } },
      { 2.34722230005650176e+18, 1.44972364531790316e+20, 1.00000000000000000e+00, 1.00000000000000000e+00, 1.00000000000000000e+00, 1.00000000000000000e+00 },
      { { 304974525LL, 1196429098LL, -1501403623LL, 0LL, 0LL, 0LL, 0LL }, { -13105621417LL, 9072224190LL, 4033397227LL, 0LL, 0LL, 0LL, 0LL }, { 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL }, { 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL }, { 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL }, { 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL } },
      { 1.94387882508082151e+09, 1.64417413211046944e+10, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00 },
      { 1501403623ULL, 13105621417ULL, 0ULL, 0ULL, 0ULL, 0ULL } };

static int short_nearest_planes(const short_lattice_t *lat, const double *target, int n_planes, u64 *out_z0) {
    int d = lat->d;
    int n_branch = (n_planes >= 4) ? 2 : ((n_planes >= 2) ? 1 : 0);
    double rem_cur[4][6];
    u64 z0_cur[4];
    int n_cur = 1;
    for (int c = 0; c < d; c++) rem_cur[0][c] = target[c];
    z0_cur[0] = 0;

    for (int i = d - 1; i >= 0; i--) {
        bool branch = ((d - 1 - i) < n_branch);
        double nrem[4][6];
        u64 nz0[4];
        int n_next = 0;
        for (int b = 0; b < n_cur; b++) {
            double dot = 0.0;
            for (int c = 0; c < d; c++) dot += rem_cur[b][c] * lat->Gs_B[i][c];
            double ratio = dot / lat->Gs_Bn[i];
            i64 c_near = fast_round_double(ratio);
            i64 choices[2] = {0, 0};
            int n_ch = 1;
            choices[0] = c_near;
            if (branch) {
                choices[1] = c_near + ((ratio >= (double)c_near) ? 1 : -1);
                n_ch = 2;
            }
            for (int ci = 0; ci < n_ch; ci++) {
                i64 cf = choices[ci];
                double dcf = (double)cf;
                for (int c = 0; c < d; c++) {
                    /* The basis is stored modulo 2^64. Use the signed entry here. */
                    nrem[n_next][c] = rem_cur[b][c] - dcf * (double)(i64)lat->H_primal[i][c];
                }
                nz0[n_next] = z0_cur[b] + (u64)cf * lat->z0_coeff[i];
                n_next++;
            }
        }
        n_cur = n_next;
        for (int b = 0; b < n_cur; b++) {
            for (int c = 0; c < d; c++) rem_cur[b][c] = nrem[b][c];
            z0_cur[b] = nz0[b];
        }
    }

    int n_out = 0;
    for (int b = 0; b < n_cur; b++) {
        bool dup = false;
        for (int j = 0; j < n_out; j++) {
            if (out_z0[j] == z0_cur[b]) { dup = true; break; }
        }
        if (!dup) out_z0[n_out++] = z0_cur[b];
    }
    return n_out;
}

typedef struct {
    u64 l0_low;
    u128 ds0_low;
} lift_beam_t;

typedef struct {
    u128 S0;
    u128 c;
} key_pair_t;

static inline bool check_c58_prefilter(const u64 *L_top6, int n_rot, const u128 *polA1,
                                       u128 dS0_low, u128 mask_init_ds,
                                       u8 *out_C58, u8 *out_c64) {
    u64 lt0 = L_top6[0];
    for (int i = 1; i < n_rot; i++) {
        u128 nab_i = (dS0_low * polA1[i]) & mask_init_ds;
        u64 nab_top = ((u64)(nab_i >> 58)) & 63ULL;
        u64 c58 = (L_top6[i] - lt0 - nab_top) & 63ULL;
        if (c58 > 1ULL) return false;
        out_C58[i] = (u8)c58;
        out_c64[i] = (u8)((lt0 + nab_top + c58) >> 6);
    }
    return true;
}

#define MAX_LIFT_BEAM 8192

static int check_state_candidates(const u64 *X, int D,
                                        const unsigned int *rots_known, int n_rot,
                                        const u128 *polA1,
                                        u64 W0_ell, u128 dS0_low, int ell_start,
                                        key_pair_t *out_sols, int max_sols,
                                        int *out_max_beam) {
    if (n_rot < 2) {
        if (out_max_beam) *out_max_beam = 0;
        return 0;
    }
    u64 Y[16] = {0};
    u64 L_top6[16] = {0};
    for (int i = 0; i < n_rot; i++) {
        Y[i] = rotl64(X[i], rots_known[i]);
        L_top6[i] = ((u64)rots_known[i]) ^ (Y[i] >> 58);
    }

    u8 C58_req[16], c64[16];
    u128 mask_init_ds = (((u128)1) << (64 + ell_start)) - 1;
    if (!check_c58_prefilter(L_top6, n_rot, polA1, dS0_low, mask_init_ds, C58_req, c64)) {
        if (out_max_beam) *out_max_beam = 0;
        return 0;
    }

    u64 m0 = (1ULL << ell_start) - 1ULL;
    u64 H0_init = (W0_ell ^ Y[0]) & m0;
    for (int i = 1; i < n_rot; i++) {
        u128 nab_i = (dS0_low * polA1[i]) & mask_init_ds;
        u64 Li_low = (W0_ell + (u64)nab_i) & m0;
        u64 Hi_low = (H0_init + (u64)(nab_i >> 64) + (u64)c64[i]) & m0;
        if ((((Li_low ^ Hi_low) ^ Y[i]) & m0) != 0ULL) {
            if (out_max_beam) *out_max_beam = 0;
            return 0;
        }
    }

    static _Thread_local lift_beam_t beams[MAX_LIFT_BEAM], next_beams[MAX_LIFT_BEAM];
    int n_beams = 1;
    beams[0].l0_low = W0_ell;
    beams[0].ds0_low = dS0_low;
    int max_b = 1;

    for (int j = ell_start; j < 58; j++) {
        int next_j = j + 1;
        u64 m_cur = (1ULL << j) - 1ULL;
        u64 m_next = (1ULL << next_j) - 1ULL;
        u128 m_ds_next = (((u128)1) << (64 + next_j)) - 1;
        u64 y0_j = (Y[0] >> j) & 1ULL;
        u64 y1_j = (Y[1] >> j) & 1ULL;
        int n_next = 0;

        for (int b = 0; b < n_beams; b++) {
            u64 l0_cur = beams[b].l0_low;
            u128 ds_cur = beams[b].ds0_low;
            u64 h0_cur = (l0_cur ^ Y[0]) & m_cur;

            /* Zero-branching O(1) closed-form for dS0[64 + j] from i = 1 (polA[1] == 1) */
            u64 cl1_j = ((l0_cur + (((u64)ds_cur) & m_cur)) >> j) & 1ULL;
            u64 ch1_j = ((h0_cur + (((u64)(ds_cur >> 64)) & m_cur) + (u64)c64[1]) >> j) & 1ULL;
            u64 ds_j  = (((u64)ds_cur) >> j) & 1ULL;
            u64 b_ds  = y1_j ^ y0_j ^ ds_j ^ cl1_j ^ ch1_j;
            u128 cand_ds = ds_cur | (((u128)b_ds) << (64 + j));

            u128 nabs[16];
            int d_cap = (D < 16) ? D : 16;
            for (int i = 1; i < d_cap; i++) nabs[i] = (cand_ds * polA1[i]) & m_ds_next;

            for (u64 bs = 0; bs <= 1; bs++) {
                u64 cand_l0 = l0_cur | (bs << j);
                u64 cand_h0 = (cand_l0 ^ Y[0]) & m_next;
                bool ok = true;

                for (int i = 2; i < n_rot; i++) {
                    u64 li_full = cand_l0 + (((u64)nabs[i]) & m_next);
                    u64 hi_full = cand_h0 + (((u64)(nabs[i] >> 64)) & m_next) + (u64)c64[i];
                    if (((((li_full ^ hi_full) ^ Y[i]) >> j) & 1ULL) != 0ULL) { ok = false; break; }
                    if (next_j == 58 && ((li_full >> 58) & 1ULL) != (u64)C58_req[i]) { ok = false; break; }
                }
                if (ok && next_j == 58) {
                    u64 l1_full = cand_l0 + (((u64)nabs[1]) & m_next);
                    if (((l1_full >> 58) & 1ULL) != (u64)C58_req[1]) ok = false;
                }
                if (ok && d_cap > n_rot) {
                    for (int i = n_rot; i < d_cap; i++) {
                        if (!consistent_step_u64(X[i], nabs[i], cand_l0, cand_h0, L_top6[0], m_next, next_j)) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok && n_next < MAX_LIFT_BEAM) {
                    next_beams[n_next].l0_low = cand_l0;
                    next_beams[n_next].ds0_low = cand_ds;
                    n_next++;
                }
            }
        }
        n_beams = n_next;
        if (n_beams > max_b) max_b = n_beams;
        if (n_beams == 0) {
            if (out_max_beam) *out_max_beam = max_b;
            return 0;
        }
        memcpy(beams, next_beams, (size_t)n_beams * sizeof(lift_beam_t));
    }

    if (out_max_beam) *out_max_beam = max_b;
    int n_sol = 0;
    u128 mask_122 = (((u128)1) << 122) - 1;
    for (int b = 0; b < n_beams; b++) {
        u64 L0 = beams[b].l0_low | (L_top6[0] << 58);
        u64 H0 = L0 ^ Y[0];
        u128 S0_full = make_u128(H0, L0);
        u64 carry122 = (u64)(((S0_full & mask_122) + beams[b].ds0_low) >> 122);
        u64 top6 = (((u64)rots_known[1]) - (H0 >> 58) - carry122) & 63ULL;
        u128 dS0_full = beams[b].ds0_low | (((u128)top6) << 122);
        u128 S1_full = S0_full + dS0_full;
        u128 c_full = S1_full - G_A * S0_full;
        if ((c_full & 1) == 0) continue;

        u128 cur = S0_full;
        bool match = true;
        for (int i = 0; i < D; i++) {
            if (pcg64_output(cur) != X[i]) { match = false; break; }
            cur = G_A * cur + c_full;
        }
        if (match && n_sol < max_sols) {
            /* Deduplicate */
            bool dup = false;
            for (int s = 0; s < n_sol; s++) {
                if (out_sols[s].S0 == S0_full && out_sols[s].c == c_full) { dup = true; break; }
            }
            if (!dup) {
                out_sols[n_sol].S0 = S0_full;
                out_sols[n_sol].c  = c_full;
                n_sol++;
            }
        }
    }
    return n_sol;
}


static inline u32 ss_psi_b(u32 x, u32 j) {
    u32 kj = SS_INIT_B * pow_mod32(SS_MULT_B, j);
    u32 kj1 = kj * SS_MULT_B;
    return xs16_u32((x ^ kj) * kj1);
}

typedef struct {
    u64 v0, v1;
    u16 rot_L;
    u16 next;
} l2d_node_t;

static bool test_pool_word(const short_lattice_t *lat2, const u64 X3[3],
                                      const u128 *polA1, const u128 *powA1,
                                      u32 p2, u64 A2_32,
                                      u32 out_pool[4], u32 out_ent[4]) {
    u32 w2 = ss_psi_b(p2, 2);
    u32 w6 = ss_psi_b(p2, 6);
    u64 Wc33 = (((u64)w6) << 1) | 1ULL;
    u64 W0_32 = (A2_32 * ((u64)w2 + Wc33) + (((u64)PCG_A_LO) + 1ULL) * Wc33) & 0xFFFFFFFFULL;
    u64 Wc32  = Wc33 & 0xFFFFFFFFULL;

    /* Exact deterministic 1-norm bounds at ell = 32: E_j in [0, 2^26) */
    const u64 bnd0 = lat2->g_pos_sum[0] << 26; /* 0.005462 * 2^64 */
    const u64 bnd1 = lat2->g_pos_sum[1] << 26; /* 0.047678 * 2^64 */

    u64 U_hat[3][64];
    u64 v_step[3][64][2];
    for (int j = 0; j < 3; j++) {
        u128 Kj = powA1[j] * (u128)W0_32 + polA1[j] * (u128)Wc32;
        u64 Kj_lo = ((u64)Kj) & 0xFFFFFFFFULL;
        u64 Kj_mid = (u64)(Kj >> 32);
        for (unsigned int r = 0; r < 64; r++) {
            u64 Yj = rotl64(X3[j], r);
            u64 Tj = (r ^ (Yj >> 58)) + (((Kj_lo ^ Yj) & 0xFFFFFFFFULL) << 6);
            u64 uh = (Tj << 26) - Kj_mid;
            U_hat[j][r] = uh;
            v_step[j][r][0] = ((u64)lat2->g_dual[0][j]) * uh;
            v_step[j][r][1] = ((u64)lat2->g_dual[1][j]) * uh;
        }
    }

    /* 128 x 32 = 4096-bucket L1 hash table on (v0 >> 57, v1 >> 59) */
    u16 head[4096];
    memset(head, 0xFF, sizeof(head));
    l2d_node_t nodes[4096];
    u16 n_idx = 0;
    for (unsigned int r1 = 0; r1 < 64; r1++) {
        u64 s10 = v_step[1][r1][0], s11 = v_step[1][r1][1];
        for (unsigned int r0 = 0; r0 < 64; r0++) {
            u64 v0 = s10 + v_step[0][r0][0];
            u64 v1 = s11 + v_step[0][r0][1];
            u32 bkt = (u32)(((v0 >> 57) << 5) | (v1 >> 59));
            nodes[n_idx].v0 = v0;
            nodes[n_idx].v1 = v1;
            nodes[n_idx].rot_L = (u16)(r0 | (r1 << 6));
            nodes[n_idx].next = head[bkt];
            head[bkt] = n_idx++;
        }
    }

    u128 K1 = G_A * (u128)W0_32 + (u128)Wc32;
    u128 mask_96 = (((u128)1) << 96) - 1;
    u64 req_bit32 = (Wc33 >> 32) & 1ULL;

    for (unsigned int r2 = 0; r2 < 64; r2++) {
        u64 vr0 = -v_step[2][r2][0];
        u64 vr1 = -v_step[2][r2][1];
        int b0_lo = (int)((vr0 - bnd0) >> 57), b0_hi = (int)((vr0 + bnd0) >> 57);
        int b1_lo = (int)((vr1 - bnd1) >> 59), b1_hi = (int)((vr1 + bnd1) >> 59);

        for (int i0 = b0_lo; ; i0 = (i0 + 1) & 127) {
            for (int i1 = b1_lo; ; i1 = (i1 + 1) & 31) {
                u32 bkt = (u32)((i0 << 5) | i1);
                for (u16 cur = head[bkt]; cur != 0xFFFFU; cur = nodes[cur].next) {
                    i64 df0 = (i64)(nodes[cur].v0 - vr0);
                    if ((u64)(df0 < 0 ? -df0 : df0) > bnd0) continue;
                    i64 df1 = (i64)(nodes[cur].v1 - vr1);
                    if ((u64)(df1 < 0 ? -df1 : df1) > bnd1) continue;

                    unsigned int rots[3] = {
                        nodes[cur].rot_L & 63U,
                        (unsigned int)(nodes[cur].rot_L >> 6),
                        r2
                    };
                    double dU[2] = {
                        (double)(U_hat[1][rots[1]] - U_hat[0][rots[0]]),
                        (double)(U_hat[2][rots[2]] - U_hat[1][rots[1]])
                    };
                    u64 z_cands[4];
                    int nz = short_nearest_planes(lat2, dU, 1, z_cands);
                    for (int zi = 0; zi < nz; zi++) {
                        u128 dS0_96 = ((K1 - (u128)W0_32) + (((u128)z_cands[zi]) << 32)) & mask_96;
                        /* Bit-32 increment filter from Wc33 */
                        u128 c_low33 = dS0_96 - (G_A - 1) * (u128)W0_32;
                        if ((((u64)(c_low33 >> 32)) & 1ULL) != req_bit32) continue;

                        static _Thread_local key_pair_t sols[4096];
                        int ns = check_state_candidates(X3, 3, rots, 3, polA1, W0_32, dS0_96, 32, sols, 4096, NULL);
                        for (int si = 0; si < ns; si++) {
                            /* 2 backward steps: S0_draw -> S_pre -> initstate */
                            u128 S_pre = (sols[si].S0 - sols[si].c) * G_AINV;
                            u128 initstate = ((S_pre - sols[si].c) * G_AINV) - sols[si].c;
                            u64 u0 = (u64)(initstate >> 64);
                            u64 u1 = (u64)initstate;
                            if (((u32)u1) != w2) continue;
                            u32 cp3 = ss_psi_b_inv((u32)(u1 >> 32), 3);
                            /* Half-pool 32-bit filter BEFORE inverting pool[0], pool[1]! */
                            u32 exp_w7 = (u32)(sols[si].c >> 33);
                            if (ss_psi_b(cp3, 7) != exp_w7) continue;

                            u32 cp0 = ss_psi_b_inv((u32)u0, 0);
                            u32 cp1 = ss_psi_b_inv((u32)(u0 >> 32), 1);
                            u64 u2_chk = ((u64)ss_psi_b(cp0, 4)) | (((u64)ss_psi_b(cp1, 5)) << 32);
                            u64 u3_chk = ((u64)w6) | (((u64)exp_w7) << 32);
                            u128 c_chk = (make_u128(u2_chk, u3_chk) << 1) | 1;
                            if (c_chk == sols[si].c) {
                                out_pool[0] = cp0; out_pool[1] = cp1;
                                out_pool[2] = p2;  out_pool[3] = cp3;
                                seedseq_invert_pool_to_entropy128(out_pool, out_ent);
                                return true;
                            }
                        }
                    }
                }
                if (i1 == b1_hi) break;
            }
            if (i0 == b0_hi) break;
        }
    }
    return false;
}

/* Partition the entire 32-bit range across workers. The caller passes
   only the three outputs. All temporary candidate buffers are private. */
static bool solve_three_words(const u64 words[3], u32 seed[4]) {
    u128 sums[3], powers[3];
    for (unsigned i = 0; i < 3; ++i)
        geom_sum_pow(i, G_A, &sums[i], &powers[i]);
    const u32 a2 = (u32)(G_A * G_A);
    _Atomic bool found = false;

    #pragma omp parallel
    {
        const u64 step = omp_get_num_threads();
        u32 pool[4], candidate[4];
        for (u64 i = omp_get_thread_num(); i <= UINT32_MAX && !found; i += step) {
            if (!test_pool_word(&three_word_lattice, words, sums, powers,
                                (u32)i, a2, pool, candidate))
                continue;
            #pragma omp critical
            {
                if (!found) {
                    memcpy(seed, candidate, sizeof(candidate));
                    found = true;
                }
            }
            break;
        }
    }
    return found;
}
#endif
