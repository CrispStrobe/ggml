// Matrix products with F32 and F16 weights, of every shape near the block sizes of the CPU kernels, against a
// plain loop. And the conversion of every F16 value to F32.
//
// The kernels in src/ggml-cpu/llamafile/sgemm.cpp work on blocks of rows and columns and have separate code
// for what is left over: rows (m % 4), columns (n % 2..6) and the end of each sum (k % 4..16).

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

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
    } else {
        std::copy(av.begin(), av.end(), (float *) a->data);
    }
    for (int i = 0; i < k * n; i++) {
        bv[i] = std::cos(0.61f * i + 2.0f);
    }

    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    int bad = ggml_graph_compute_with_ctx(ctx, gf, n_threads) != GGML_STATUS_SUCCESS;

    for (int j = 0; j < n && !bad; j++) {
        for (int i = 0; i < m && !bad; i++) {
            double want = 0;
            for (int l = 0; l < k; l++) {
                want += (double) av[i * k + l] * bv[j * k + l];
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
        for (int k : { 1, 3, 4, 7, 16, 33, 64, 85 }) {
            for (int m = 1; m <= 35; m++) {
                for (int n : { 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 37, 73 }) {
                    if (n_threads > 1 && m % 5 != 1 && m % 8 != 0) {
                        continue;  // starting threads takes most of the time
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
