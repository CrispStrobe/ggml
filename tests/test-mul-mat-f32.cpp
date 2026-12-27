// Matrix products of every shape near the block sizes of the CPU kernels, against a plain loop, with F32, F16
// and block-quantized weights. And the conversion of every F16 value to F32.
//
// The kernels in src/ggml-cpu/llamafile/sgemm.cpp work on blocks of rows and columns and have separate code
// for what is left over: rows (m % 4), columns (n % 2..6) and the end of each sum (k % 4..16).

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// The minimum in a block of Q4_1 and Q5_1, the sum in one of Q8_1.
static float second_f16(const uint8_t * block) {
    ggml_fp16_t v;
    std::memcpy(&v, block + 2, 2);
    return ggml_fp16_to_fp32(v);
}

static int check(ggml_type type, int k, int m, int n, int n_threads) {
    ggml_context * ctx = ggml_init({ (size_t) 4 * (k * (m + n) + m * n) + (1 << 20), nullptr, false });
    ggml_tensor *  a   = ggml_new_tensor_2d(ctx, type, k, m);
    ggml_tensor *  b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    std::vector<float> av(k * m);
    float *        bv  = (float *) b->data;
    for (int i = 0; i < k * m; i++) {
        av[i] = std::sin(0.37f * i + 1.0f);
    }
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(av.data(), (ggml_fp16_t *) a->data, k * m);
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) a->data, av.data(), k * m);
    } else if (type == GGML_TYPE_F32) {
        std::copy(av.begin(), av.end(), (float *) a->data);
    } else {
        ggml_quantize_chunk(type, av.data(), a->data, 0, m, k, nullptr);
        ggml_get_type_traits(type)->to_float(a->data, av.data(), k * m);
    }
    for (int i = 0; i < k * n; i++) {
        bv[i] = std::cos(0.61f * i + 2.0f);
    }
    // The backend quantizes the columns to 8 bits, Q8_0 or Q8_1. Both hold the same numbers.
    const bool with_min = type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1;
    const int  blocks   = k / 32;
    std::vector<float> want_b(bv, bv + k * n);
    std::vector<float> sum_error(with_min ? blocks * n : 0);
    if (ggml_is_quantized(type)) {
        std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_1, k));
        for (int j = 0; j < n; j++) {
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(bv + j * k, q.data(), k);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q.data(), want_b.data() + j * k, k);
            if (with_min) {
                // Q8_1 adds the sum of each block, rounded to F16.
                ggml_get_type_traits_cpu(GGML_TYPE_Q8_1)->from_float(bv + j * k, q.data(), k);
                for (int l = 0; l < blocks; l++) {
                    double sum = 0;
                    for (int i = 0; i < 32; i++) {
                        sum += want_b[j * k + l * 32 + i];
                    }
                    sum_error[j * blocks + l] = second_f16(q.data() + l * ggml_type_size(GGML_TYPE_Q8_1)) - sum;
                }
            }
        }
    }

    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    int bad = ggml_graph_compute_with_ctx(ctx, gf, n_threads) != GGML_STATUS_SUCCESS;

    for (int j = 0; j < n && !bad; j++) {
        for (int i = 0; i < m && !bad; i++) {
            double want = 0;
            for (int l = 0; l < k; l++) {
                want += (double) av[i * k + l] * want_b[j * k + l];
            }
            for (int l = 0; l < blocks && with_min; l++) {
                const uint8_t * block = (const uint8_t *) a->data + i * a->nb[1] + l * a->nb[0];
                want += (double) second_f16(block) * sum_error[j * blocks + l];
            }
            const float got = ((float *) out->data)[j * m + i];
            if (!(std::fabs(got - want) <= 1e-6 * k + 1e-5)) {
                printf("%s k=%d m=%d n=%d threads=%d: [%d,%d] is %f, expected %f\n",
                       ggml_type_name(type), k, m, n, n_threads, i, j, got, want);
                bad = 1;
            }
        }
    }
    ggml_free(ctx);
    return bad;
}

static int check_f16_to_f32() {
    ggml_cpu_init();  // fills the table that some platforms use
    std::vector<ggml_fp16_t> x(65536);
    std::vector<float>       got(x.size()), want(x.size());
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = (ggml_fp16_t) i;
    }
    ggml_cpu_fp16_to_fp32(x.data(), got.data(), x.size());
    ggml_fp16_to_fp32_row(x.data(), want.data(), x.size());
    int bad = 0;
    for (size_t i = 0; i < x.size(); i++) {
        const bool same = std::isnan(want[i]) ? std::isnan(got[i]) : std::memcmp(&got[i], &want[i], 4) == 0;
        if (!same && bad++ == 0) {
            printf("F16 0x%04x is %g, expected %g\n", (unsigned) i, got[i], want[i]);
        }
    }
    return bad;
}

int main() {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    const int max_threads = 1;
#else
    const int max_threads = 3;
#endif
    int       cases       = 0;
    int       failed      = check_f16_to_f32();
    for (int n_threads = 1; n_threads <= max_threads; n_threads++) {
        for (int k : { 1, 3, 4, 7, 16, 32, 33, 64, 85, 160 }) {
            for (int m = 1; m <= 35; m++) {
                for (int n : { 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 37, 73 }) {
                    if (n_threads > 1 && m % 5 != 1 && m % 8 != 0) {
                        continue;  // starting threads takes most of the time
                    }
                    if (k % 32 == 0) {
                        for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
                                                GGML_TYPE_Q5_1 }) {
                            cases++;
                            failed += check(type, k, m, n, n_threads);
                        }
                    }
                    cases += 2;
                    failed += check(GGML_TYPE_F32, k, m, n, n_threads) + check(GGML_TYPE_F16, k, m, n, n_threads);
                }
            }
        }
    }
    printf("%d cases, %d failed\n", cases, failed);
    return failed != 0;
}
