/* NumPy SeedSequence with four 32-bit words. */
#define SS_INIT_A     0x43B0D7E5U
#define SS_MULT_A     0x931E8875U
#define SS_INIT_B     0x8B51F9DDU
#define SS_MULT_B     0x58F38DEDU
#define SS_MIX_MULT_L 0xCA01F9DDU
#define SS_MIX_MULT_R 0x4973F715U

static inline u32 xs16_u32(u32 x) { return x ^ (x >> 16); }

static u32 pow_mod32(u32 base, u32 exp) {
    u32 res = 1;
    while (exp > 0) {
        if (exp & 1U) res *= base;
        base *= base;
        exp >>= 1;
    }
    return res;
}

static u32 inv_mod32(u32 x) {
    u32 inv = 1;
    for (int i = 0; i < 5; i++) inv *= (2U - x * inv);
    return inv;
}

static inline u32 ss_psi_b_inv(u32 w, u32 j) {
    u32 kj = SS_INIT_B * pow_mod32(SS_MULT_B, j);
    u32 kj1 = kj * SS_MULT_B;
    u32 kj1_inv = inv_mod32(kj1);
    return (xs16_u32(w) * kj1_inv) ^ kj;
}

static inline u32 ss_hash_at(u32 v, u32 hc_before) {
    u32 hc_after = hc_before * SS_MULT_A;
    return xs16_u32((v ^ hc_before) * hc_after);
}

static inline u32 ss_unhash_at(u32 out, u32 hc_before) {
    u32 hc_after = hc_before * SS_MULT_A;
    return (xs16_u32(out) * inv_mod32(hc_after)) ^ hc_before;
}

static inline u32 ss_unmix_x(u32 out, u32 y) {
    return (xs16_u32(out) + SS_MIX_MULT_R * y) * inv_mod32(SS_MIX_MULT_L);
}

/* Recover the four words of a root integer seed. */
static void seedseq_invert_pool_to_entropy128(const u32 pool[4], u32 out_ent[4]) {
    u32 hcs[16];
    u32 cur = SS_INIT_A;
    for (int k = 0; k < 16; k++) {
        hcs[k] = cur;
        cur *= SS_MULT_A;
    }
    u32 p[4] = { pool[0], pool[1], pool[2], pool[3] };
    int idx = 15;
    for (int i = 3; i >= 0; i--) {
        for (int j = 3; j >= 0; j--) {
            if (i != j) {
                u32 hv = ss_hash_at(p[i], hcs[idx]);
                p[j] = ss_unmix_x(p[j], hv);
                idx--;
            }
        }
    }
    for (int i = 0; i < 4; i++) {
        out_ent[i] = ss_unhash_at(p[i], hcs[i]);
    }
}
