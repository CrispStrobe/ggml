#pragma once

// Builds for a baseline of AVX2 compile repack.cpp a second and third time, for CPUs with VNNI
// (repack-avx512vnni.cpp, repack-avxvnni.cpp), and the baseline functions pass the call on to the
// version the CPU can run. GGML_REPACK_X86_VARIANTS says that these files are part of the build,
// GGML_REPACK_X86_VARIANT names the one being compiled.

#if defined(GGML_REPACK_X86_VARIANT)

#define GGML_REPACK_X86_PASTE_(name, variant) name##_##variant
#define GGML_REPACK_X86_PASTE(name, variant)  GGML_REPACK_X86_PASTE_(name, variant)
#define GGML_REPACK_X86_NAME(name)            GGML_REPACK_X86_PASTE(name, GGML_REPACK_X86_VARIANT)

// the names of the public functions of repack.cpp, for this copy only
#define ggml_quantize_mat_q8_0_4x8 GGML_REPACK_X86_NAME(ggml_quantize_mat_q8_0_4x8)
#define ggml_quantize_mat_q8_K_4x8 GGML_REPACK_X86_NAME(ggml_quantize_mat_q8_K_4x8)
#define ggml_gemv_q4_0_8x8_q8_0 GGML_REPACK_X86_NAME(ggml_gemv_q4_0_8x8_q8_0)
#define ggml_gemv_q4_K_8x8_q8_K GGML_REPACK_X86_NAME(ggml_gemv_q4_K_8x8_q8_K)
#define ggml_gemv_iq4_nl_8x8_q8_0 GGML_REPACK_X86_NAME(ggml_gemv_iq4_nl_8x8_q8_0)
#define ggml_gemv_mxfp4_8x8_q8_0 GGML_REPACK_X86_NAME(ggml_gemv_mxfp4_8x8_q8_0)
#define ggml_gemv_q2_K_8x8_q8_K GGML_REPACK_X86_NAME(ggml_gemv_q2_K_8x8_q8_K)
#define ggml_gemm_q4_0_8x8_q8_0 GGML_REPACK_X86_NAME(ggml_gemm_q4_0_8x8_q8_0)
#define ggml_gemm_q4_K_8x8_q8_K GGML_REPACK_X86_NAME(ggml_gemm_q4_K_8x8_q8_K)
#define ggml_gemm_iq4_nl_8x8_q8_0 GGML_REPACK_X86_NAME(ggml_gemm_iq4_nl_8x8_q8_0)
#define ggml_gemm_mxfp4_8x8_q8_0 GGML_REPACK_X86_NAME(ggml_gemm_mxfp4_8x8_q8_0)
#define ggml_gemm_q2_K_8x8_q8_K GGML_REPACK_X86_NAME(ggml_gemm_q2_K_8x8_q8_K)
#define ggml_gemv_q8_0_4x8_q8_0 GGML_REPACK_X86_NAME(ggml_gemv_q8_0_4x8_q8_0)
#define ggml_gemm_q8_0_4x8_q8_0 GGML_REPACK_X86_NAME(ggml_gemm_q8_0_4x8_q8_0)

#define GGML_REPACK_X86_DISPATCH(name, ...)

#elif defined(GGML_REPACK_X86_VARIANTS)

#include <cstdint>
#include <cstdlib>

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

// 2: AVX-512 with VNNI, 1: AVX-VNNI, 0: neither, or the OS does not save the registers.
// GGML_REPACK_X86_LEVEL in the environment lowers it, for tests.
static int ggml_repack_x86_detect() {
    unsigned r[4] = {};
    const auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        __cpuidex((int *) r, (int) leaf, (int) sub);
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) {
        return 0;
    }
    cpuid(1, 0);
    if (!(r[2] & (1u << 27))) { // OSXSAVE
        return 0;
    }
#if defined(_MSC_VER)
    const uint64_t saved = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const uint64_t saved = lo;
#endif
    cpuid(7, 0);
    const unsigned subleafs = r[0];
    const unsigned avx512   = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31); // F DQ CD BW VL
    int level = 0;
    if ((saved & 0xe6) == 0xe6 && (r[1] & avx512) == avx512 && (r[2] & (1u << 11))) {
        level = 2;
    } else if ((saved & 0x6) == 0x6 && subleafs >= 1) {
        cpuid(7, 1);
        level = (r[0] >> 4) & 1;
    }
    if (const char * limit = getenv("GGML_REPACK_X86_LEVEL")) {
        if (atoi(limit) == 1 && level == 2) {
            cpuid(7, 1);
            level = subleafs >= 1 ? (r[0] >> 4) & 1 : 0;
        } else if (atoi(limit) < level) {
            level = 0;
        }
    }
    return level;
}

static inline int ggml_repack_x86_level() {
    static const int level = ggml_repack_x86_detect();
    return level;
}

extern "C" {
void ggml_quantize_mat_q8_0_4x8_avx512vnni(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_K_4x8_avx512vnni(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_gemv_q4_0_8x8_q8_0_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_K_8x8_q8_K_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_iq4_nl_8x8_q8_0_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_mxfp4_8x8_q8_0_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q2_K_8x8_q8_K_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_8x8_q8_0_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_K_8x8_q8_K_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_iq4_nl_8x8_q8_0_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_mxfp4_8x8_q8_0_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q2_K_8x8_q8_K_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q8_0_4x8_q8_0_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q8_0_4x8_q8_0_avx512vnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_quantize_mat_q8_0_4x8_avxvnni(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_K_4x8_avxvnni(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_gemv_q4_0_8x8_q8_0_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_K_8x8_q8_K_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_iq4_nl_8x8_q8_0_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_mxfp4_8x8_q8_0_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q2_K_8x8_q8_K_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_8x8_q8_0_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_K_8x8_q8_K_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_iq4_nl_8x8_q8_0_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_mxfp4_8x8_q8_0_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q2_K_8x8_q8_K_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q8_0_4x8_q8_0_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q8_0_4x8_q8_0_avxvnni(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
}

#define GGML_REPACK_X86_DISPATCH(name, ...)     \
    do {                                        \
        switch (ggml_repack_x86_level()) {      \
            case 2: name##_avx512vnni(__VA_ARGS__); return; \
            case 1: name##_avxvnni(__VA_ARGS__); return;    \
            default: break;                     \
        }                                       \
    } while (0)

#else

#define GGML_REPACK_X86_DISPATCH(name, ...)

#endif
