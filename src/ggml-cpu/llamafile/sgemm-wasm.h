// CrispASR: matrix products with 4, 5 and 8-bit weights in WebAssembly SIMD, for sgemm.cpp.
//
// WASM without relaxed SIMD has no 8-bit dot product. ggml_vec_dot_*() widens both sides to 16 bits again for
// every value of the result. Here eight rows of weights are widened once and used for all columns. Pairs of
// neighbouring weights lie next to each other for all eight rows, so i32x4.dot_i16x8 adds up four rows at a
// time and there are no sums across a register. All formats share the kernel; only the unpacking differs.
#pragma once

#include <wasm_simd128.h>

#include <vector>

namespace ggml_wasm_q {

constexpr int ROWS = 8;

// One block of 32 weights of eight rows.
struct packed {
    float   d[ROWS];
    float   m[ROWS];           // Q4_1 and Q5_1 only
    int16_t q[16][ROWS][2];
};

inline void bytes_of(const block_q8_0 & b, v128_t & lo, v128_t & hi) {
    lo = wasm_v128_load(b.qs);
    hi = wasm_v128_load(b.qs + 16);
}

inline void nibbles_of(const uint8_t * qs, v128_t & lo, v128_t & hi) {
    const v128_t x = wasm_v128_load(qs);
    lo = wasm_v128_and(x, wasm_i8x16_splat(0x0f));
    hi = wasm_u8x16_shr(x, 4);
}

// 0x10 in every byte whose bit in x is set.
inline v128_t fifth_bits_of(const uint8_t * x) {
    const v128_t bit = wasm_i8x16_const(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const v128_t two = wasm_i8x16_make(x[0], x[0], x[0], x[0], x[0], x[0], x[0], x[0],
                                       x[1], x[1], x[1], x[1], x[1], x[1], x[1], x[1]);
    return wasm_v128_and(wasm_i8x16_eq(wasm_v128_and(two, bit), bit), wasm_i8x16_splat(0x10));
}

inline void bytes_of(const block_q4_0 & b, v128_t & lo, v128_t & hi) {
    nibbles_of(b.qs, lo, hi);
    lo = wasm_i8x16_sub(lo, wasm_i8x16_splat(8));
    hi = wasm_i8x16_sub(hi, wasm_i8x16_splat(8));
}

inline void bytes_of(const block_q4_1 & b, v128_t & lo, v128_t & hi) {
    nibbles_of(b.qs, lo, hi);
}

inline void bytes_of(const block_q5_0 & b, v128_t & lo, v128_t & hi) {
    nibbles_of(b.qs, lo, hi);
    lo = wasm_i8x16_sub(wasm_v128_or(lo, fifth_bits_of(b.qh)), wasm_i8x16_splat(16));
    hi = wasm_i8x16_sub(wasm_v128_or(hi, fifth_bits_of(b.qh + 2)), wasm_i8x16_splat(16));
}

inline void bytes_of(const block_q5_1 & b, v128_t & lo, v128_t & hi) {
    nibbles_of(b.qs, lo, hi);
    lo = wasm_v128_or(lo, fifth_bits_of(b.qh));
    hi = wasm_v128_or(hi, fifth_bits_of(b.qh + 2));
}

template <typename T> inline float min_of(const T &) { return 0.0f; }
inline float min_of(const block_q4_1 & b) { return GGML_CPU_FP16_TO_FP32(b.m); }
inline float min_of(const block_q5_1 & b) { return GGML_CPU_FP16_TO_FP32(b.m); }

inline float sum_of(const block_q8_0 &) { return 0.0f; }
inline float sum_of(const block_q8_1 & b) { return GGML_CPU_FP16_TO_FP32(b.s); }

// Rows that do not exist (rows < ROWS) become zero.
template <typename T>
void pack(const T * a, int64_t lda, int64_t rows, int64_t k, packed * out) {
    for (int64_t l = 0; l < k; ++l) {
        packed & p = out[l];
        v128_t   w[ROWS][4];
        for (int r = 0; r < ROWS; ++r) {
            if (r >= rows) {
                p.d[r] = p.m[r] = 0.0f;
                w[r][0] = w[r][1] = w[r][2] = w[r][3] = wasm_i32x4_splat(0);
                continue;
            }
            const T & b = a[r * lda + l];
            v128_t    lo, hi;
            bytes_of(b, lo, hi);
            p.d[r]  = GGML_CPU_FP16_TO_FP32(b.d);
            p.m[r]  = min_of(b);
            w[r][0] = wasm_i16x8_extend_low_i8x16(lo);
            w[r][1] = wasm_i16x8_extend_high_i8x16(lo);
            w[r][2] = wasm_i16x8_extend_low_i8x16(hi);
            w[r][3] = wasm_i16x8_extend_high_i8x16(hi);
        }
        for (int g = 0; g < 4; ++g) {
            for (int r = 0; r < ROWS; r += 4) {
                const v128_t t0 = wasm_i32x4_shuffle(w[r + 0][g], w[r + 1][g], 0, 4, 1, 5);
                const v128_t t1 = wasm_i32x4_shuffle(w[r + 2][g], w[r + 3][g], 0, 4, 1, 5);
                const v128_t t2 = wasm_i32x4_shuffle(w[r + 0][g], w[r + 1][g], 2, 6, 3, 7);
                const v128_t t3 = wasm_i32x4_shuffle(w[r + 2][g], w[r + 3][g], 2, 6, 3, 7);
                wasm_v128_store(p.q[g * 4 + 0][r], wasm_i64x2_shuffle(t0, t1, 0, 2));
                wasm_v128_store(p.q[g * 4 + 1][r], wasm_i64x2_shuffle(t0, t1, 1, 3));
                wasm_v128_store(p.q[g * 4 + 2][r], wasm_i64x2_shuffle(t2, t3, 0, 2));
                wasm_v128_store(p.q[g * 4 + 3][r], wasm_i64x2_shuffle(t2, t3, 1, 3));
            }
        }
    }
}

struct column {
    float   d;
    float   s;
    int16_t q[32];
};

template <typename T>
inline void widen(const T * b, int64_t k, column * out) {
    for (int64_t l = 0; l < k; ++l) {
        out[l].d = GGML_CPU_FP16_TO_FP32(b[l].d);
        out[l].s = sum_of(b[l]);
        for (int i = 0; i < 32; i += 8) {
            wasm_v128_store(out[l].q + i, wasm_i16x8_load8x8(b[l].qs + i));
        }
    }
}

template <int COLS, bool MIN>
void kernel(const packed * a, const column * b, int64_t k, float out[COLS][ROWS]) {
    v128_t sum[COLS][2];
    for (int c = 0; c < COLS; ++c) {
        sum[c][0] = sum[c][1] = wasm_f32x4_splat(0.0f);
    }
    for (int64_t l = 0; l < k; ++l) {
        v128_t dot[COLS][2];
        for (int c = 0; c < COLS; ++c) {
            dot[c][0] = dot[c][1] = wasm_i32x4_splat(0);
        }
        for (int i = 0; i < 16; ++i) {
            const v128_t a0 = wasm_v128_load(a[l].q[i][0]);
            const v128_t a1 = wasm_v128_load(a[l].q[i][4]);
            for (int c = 0; c < COLS; ++c) {
                const v128_t pair = wasm_v128_load32_splat(b[c * k + l].q + 2 * i);
                dot[c][0] = wasm_i32x4_add(dot[c][0], wasm_i32x4_dot_i16x8(a0, pair));
                dot[c][1] = wasm_i32x4_add(dot[c][1], wasm_i32x4_dot_i16x8(a1, pair));
            }
        }
        for (int c = 0; c < COLS; ++c) {
            const v128_t d = wasm_f32x4_splat(b[c * k + l].d);
            for (int h = 0; h < 2; ++h) {
                const v128_t scale = wasm_f32x4_mul(wasm_v128_load(a[l].d + 4 * h), d);
                sum[c][h] = wasm_f32x4_add(sum[c][h], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(dot[c][h]), scale));
                if (MIN) {
                    sum[c][h] = wasm_f32x4_add(sum[c][h], wasm_f32x4_mul(wasm_v128_load(a[l].m + 4 * h),
                                                                         wasm_f32x4_splat(b[c * k + l].s)));
                }
            }
        }
    }
    for (int c = 0; c < COLS; ++c) {
        wasm_v128_store(out[c] + 0, sum[c][0]);
        wasm_v128_store(out[c] + 4, sum[c][1]);
    }
}

// The rows of A are shared out among the threads.
template <bool MIN, typename TA, typename TB>
void matmul(int64_t m, int64_t n, int64_t k, const TA * A, int64_t lda, const TB * B, int64_t ldb, float * C,
            int64_t ldc, int ith, int nth) {
    const int64_t       panels = (m + ROWS - 1) / ROWS;
    const int64_t       p1     = panels * (ith + 1) / nth;
    std::vector<packed> a(k);
    std::vector<column> b(2 * k);
    float               out[2][ROWS];
    for (int64_t p = panels * ith / nth; p < p1; ++p) {
        const int64_t i0   = p * ROWS;
        const int64_t rows = m - i0 < ROWS ? m - i0 : ROWS;
        pack(A + i0 * lda, lda, rows, k, a.data());
        for (int64_t j = 0; j < n; j += 2) {
            const int cols = n - j < 2 ? 1 : 2;
            for (int c = 0; c < cols; ++c) {
                widen(B + (j + c) * ldb, k, b.data() + c * k);
            }
            if (cols == 2) {
                kernel<2, MIN>(a.data(), b.data(), k, out);
            } else {
                kernel<1, MIN>(a.data(), b.data(), k, out);
            }
            for (int c = 0; c < cols; ++c) {
                for (int64_t r = 0; r < rows; ++r) {
                    C[(j + c) * ldc + i0 + r] = out[c][r];
                }
            }
        }
    }
}

}  // namespace ggml_wasm_q
