// F32 matrix products of every shape near the block sizes of the CPU kernels, against a plain loop.
//
// The kernels in src/ggml-cpu/llamafile/sgemm.cpp work on blocks of rows and columns and have separate code
// for what is left over: rows (m % 4), columns (n % 2..6) and the end of each sum (k % 4..16).

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int check(int k, int m, int n, int n_threads) {
    ggml_context * ctx = ggml_init({ (size_t) 4 * (k * (m + n) + m * n) + (1 << 20), nullptr, false });
    ggml_tensor *  a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor *  b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    float *        av  = (float *) a->data;
    float *        bv  = (float *) b->data;
    for (int i = 0; i < k * m; i++) {
        av[i] = std::sin(0.37f * i + 1.0f);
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
                printf("k=%d m=%d n=%d threads=%d: [%d,%d] is %f, expected %f\n", k, m, n, n_threads, i, j, got, want);
                bad = 1;
            }
        }
    }
    ggml_free(ctx);
    return bad;
}

int main() {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    const int max_threads = 1;
#else
    const int max_threads = 3;
#endif
    int       cases       = 0;
    int       failed      = 0;
    for (int n_threads = 1; n_threads <= max_threads; n_threads++) {
        for (int k : { 1, 3, 4, 7, 16, 33, 64, 85 }) {
            for (int m = 1; m <= 35; m++) {
                for (int n : { 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 37, 73 }) {
                    if (n_threads > 1 && m % 5 != 1 && m % 8 != 0) {
                        continue;  // starting threads takes most of the time
                    }
                    cases++;
                    failed += check(k, m, n, n_threads);
                }
            }
        }
    }
    printf("%d cases, %d failed\n", cases, failed);
    return failed != 0;
}
