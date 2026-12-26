#pragma once

// Builds for a baseline of AVX2 compile repack.cpp a second and third time, for CPUs with VNNI
// (repack-avx512vnni.cpp, repack-avxvnni.cpp), and the baseline functions pass the call on to the
// version the CPU can run. llamafile/sgemm.cpp and tiled/ are built and called the same way.
// GGML_REPACK_X86_VARIANTS says that these files are part of the build, GGML_REPACK_X86_VARIANT
// names the one being compiled.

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

#define llamafile_sgemm GGML_REPACK_X86_NAME(llamafile_sgemm)

// tiled/: public functions, then everything else that the linker would share between the copies
#define ggml_tiled_wdata_size GGML_REPACK_X86_NAME(ggml_tiled_wdata_size)
#define ggml_compute_forward_mul_mat_tiled GGML_REPACK_X86_NAME(ggml_compute_forward_mul_mat_tiled)
#define ggml_compute_forward_mul_mat_id_tiled GGML_REPACK_X86_NAME(ggml_compute_forward_mul_mat_id_tiled)
#define tiled_unpk_nib4 GGML_REPACK_X86_NAME(tiled_unpk_nib4)
#define tiled_unpk_2bit GGML_REPACK_X86_NAME(tiled_unpk_2bit)
#define tiled_unpk_or GGML_REPACK_X86_NAME(tiled_unpk_or)
#define tiled_unpk_sign32 GGML_REPACK_X86_NAME(tiled_unpk_sign32)
#define tiled_unpk_tern8 GGML_REPACK_X86_NAME(tiled_unpk_tern8)
#define tiled_lut8 GGML_REPACK_X86_NAME(tiled_lut8)
#define tiled_run_microtile GGML_REPACK_X86_NAME(tiled_run_microtile)
#define tiled_repack_src0 GGML_REPACK_X86_NAME(tiled_repack_src0)
#define tiled_repack_src1 GGML_REPACK_X86_NAME(tiled_repack_src1)

#define GGML_REPACK_X86_DISPATCH(name, ...)

#elif defined(GGML_REPACK_X86_VARIANTS)

#include <cstdint>
#include <cstdlib>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

// 2: AVX-512 with VNNI, 1: AVX-VNNI, 0: neither, or the OS does not save the registers.
// GGML_REPACK_X86_LEVEL in the environment lowers it, for tests.
static int ggml_repack_x86_detect() {
    unsigned r[4] = {};
    const auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        __cpuidex((int *) r, (int) leaf, (int) sub);
#else
        // not <cpuid.h>: its macros break the <intrin.h> of MinGW
        __asm__ __volatile__("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "0"(leaf), "2"(sub));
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
bool ggml_compute_forward_mul_mat_tiled_avx512vnni(const struct ggml_compute_params * params, struct ggml_tensor * dst);
bool ggml_compute_forward_mul_mat_tiled_avxvnni(const struct ggml_compute_params * params, struct ggml_tensor * dst);
bool ggml_compute_forward_mul_mat_id_tiled_avx512vnni(const struct ggml_compute_params * params, struct ggml_tensor * dst, int64_t cur_a, int64_t cne1, const int32_t * expert_rows, char * scratch);
bool ggml_compute_forward_mul_mat_id_tiled_avxvnni(const struct ggml_compute_params * params, struct ggml_tensor * dst, int64_t cur_a, int64_t cne1, const int32_t * expert_rows, char * scratch);
bool llamafile_sgemm_avx512vnni(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A, int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype, int Ctype);
bool llamafile_sgemm_avxvnni(const struct ggml_compute_params * params, int64_t m, int64_t n, int64_t k, const void * A, int64_t lda, const void * B, int64_t ldb, void * C, int64_t ldc, int Atype, int Btype, int Ctype);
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
