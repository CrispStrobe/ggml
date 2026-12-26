#pragma once

// Packs rows of F32 or F16 values into columns of F32 values.

#include "simd-mappings.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>

template <typename T>
static inline float simd_transpose_value(T x) {
    if constexpr (std::is_same_v<T, ggml_fp16_t>) {
        return GGML_CPU_FP16_TO_FP32(x);
    } else {
        return x;
    }
}

#if defined(__AVX512F__)
static constexpr int SIMD_TRANSPOSE_N = 16;

template <typename T>
static inline void simd_transpose_block(float * dst, int64_t stride, const T * const * rows, int n_rows, int64_t col) {
    __m512 a[16], b[16];
    for (int i = 0; i < 16; i++) {
        if (i >= n_rows) {
            a[i] = _mm512_setzero_ps();
        } else if constexpr (std::is_same_v<T, ggml_fp16_t>) {
            a[i] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(rows[i] + col)));
        } else {
            a[i] = _mm512_loadu_ps(rows[i] + col);
        }
    }
    for (int i = 0; i < 16; i += 2) {
        b[i + 0] = _mm512_unpacklo_ps(a[i], a[i + 1]);
        b[i + 1] = _mm512_unpackhi_ps(a[i], a[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {
        a[i + 0] = _mm512_shuffle_ps(b[i + 0], b[i + 2], 0x44);
        a[i + 1] = _mm512_shuffle_ps(b[i + 0], b[i + 2], 0xee);
        a[i + 2] = _mm512_shuffle_ps(b[i + 1], b[i + 3], 0x44);
        a[i + 3] = _mm512_shuffle_ps(b[i + 1], b[i + 3], 0xee);
    }
    // a[4*g + c] has, in its 128-bit lane l, column 4*l + c of rows 4*g .. 4*g + 3
    for (int c = 0; c < 4; c++) {
        const __m512 t0 = _mm512_shuffle_f32x4(a[0 + c], a[ 4 + c], 0x88);
        const __m512 t1 = _mm512_shuffle_f32x4(a[8 + c], a[12 + c], 0x88);
        const __m512 t2 = _mm512_shuffle_f32x4(a[0 + c], a[ 4 + c], 0xdd);
        const __m512 t3 = _mm512_shuffle_f32x4(a[8 + c], a[12 + c], 0xdd);
        _mm512_storeu_ps(dst + (col +  0 + c) * stride, _mm512_shuffle_f32x4(t0, t1, 0x88));
        _mm512_storeu_ps(dst + (col +  4 + c) * stride, _mm512_shuffle_f32x4(t2, t3, 0x88));
        _mm512_storeu_ps(dst + (col +  8 + c) * stride, _mm512_shuffle_f32x4(t0, t1, 0xdd));
        _mm512_storeu_ps(dst + (col + 12 + c) * stride, _mm512_shuffle_f32x4(t2, t3, 0xdd));
    }
}
#elif defined(__AVX2__) && defined(__F16C__)
static constexpr int SIMD_TRANSPOSE_N = 8;

template <typename T>
static inline void simd_transpose_block(float * dst, int64_t stride, const T * const * rows, int n_rows, int64_t col) {
    __m256 a[8], b[8];
    for (int i = 0; i < 8; i++) {
        if (i >= n_rows) {
            a[i] = _mm256_setzero_ps();
        } else if constexpr (std::is_same_v<T, ggml_fp16_t>) {
            a[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(rows[i] + col)));
        } else {
            a[i] = _mm256_loadu_ps(rows[i] + col);
        }
    }
    for (int i = 0; i < 8; i += 2) {
        b[i + 0] = _mm256_unpacklo_ps(a[i], a[i + 1]);
        b[i + 1] = _mm256_unpackhi_ps(a[i], a[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        a[i + 0] = _mm256_shuffle_ps(b[i + 0], b[i + 2], 0x44);
        a[i + 1] = _mm256_shuffle_ps(b[i + 0], b[i + 2], 0xee);
        a[i + 2] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0x44);
        a[i + 3] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0xee);
    }
    for (int c = 0; c < 4; c++) {
        _mm256_storeu_ps(dst + (col + 0 + c) * stride, _mm256_permute2f128_ps(a[c], a[4 + c], 0x20));
        _mm256_storeu_ps(dst + (col + 4 + c) * stride, _mm256_permute2f128_ps(a[c], a[4 + c], 0x31));
    }
}
#else
static constexpr int SIMD_TRANSPOSE_N = 1;
#endif

// dst[c * stride + r] = rows[r][c] for r < n_rows, 0 for n_rows <= r < stride
template <typename T>
static void simd_transpose_rows(float * dst, int64_t stride, const T * const * rows, int64_t n_rows, int64_t n_cols) {
    constexpr int64_t W = SIMD_TRANSPOSE_N;

    int64_t r = 0;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__F16C__))
    for (; r + W <= stride; r += W) {
        const int n = (int) std::clamp<int64_t>(n_rows - r, 0, W);
        int64_t c = 0;
        for (; c + W <= n_cols; c += W) {
            simd_transpose_block<T>(dst + r, stride, rows + r, n, c);
        }
        for (; c < n_cols; c++) {
            for (int64_t i = 0; i < W; i++) {
                dst[c * stride + r + i] = i < n ? simd_transpose_value(rows[r + i][c]) : 0.0f;
            }
        }
    }
#endif
    for (; r < stride; r++) {
        for (int64_t c = 0; c < n_cols; c++) {
            dst[c * stride + r] = r < n_rows ? simd_transpose_value(rows[r][c]) : 0.0f;
        }
    }
}
