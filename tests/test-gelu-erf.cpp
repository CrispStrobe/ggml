// The exact gelu of the CPU backend (GGML_UNARY_OP_GELU_ERF, GGML_GLU_OP_GEGLU_ERF)
// against erfc in double precision.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    std::vector<float> x;
    for (int i = -160000; i <= 160000; i++) {
        x.push_back(i * 1e-4f);
    }
    for (float v = 1e-30f; v < 1e30f; v *= 1.37f) {
        x.push_back(v);
        x.push_back(-v);
    }
    x.push_back(INFINITY);
    const int n = (int) x.size();

    ggml_context * ctx = ggml_init({ 64 * 1024 * 1024, nullptr, false });
    ggml_tensor *  a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor *  g   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    std::copy(x.begin(), x.end(), (float *) a->data);
    std::fill_n((float *) g->data, n, -2.0f);
    ggml_tensor * y  = ggml_gelu_erf(ctx, a);
    ggml_tensor * yg = ggml_geglu_erf_split(ctx, a, g);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_build_forward_expand(graph, yg);
    ggml_graph_compute_with_ctx(ctx, graph, 1);

    int    failed = 0;
    double worst  = 0;
    for (int i = 0; i < n; i++) {
        const double xi   = x[i];
        const double want = xi > 13 ? xi : 0.5 * xi * erfc(-xi / sqrt(2.0));
        const float  got  = ((float *) y->data)[i];
        const float  gotg = ((float *) yg->data)[i];
        if (std::isinf(want)) {
            failed += !std::isinf(got) || got < 0;
            continue;
        }
        // relative to the input: near 0 and in the left tail the result is a small fraction of it
        const double err = std::max(fabs(got - want), fabs(gotg / -2.0 - want)) / fabs(xi == 0 ? 1.0 : xi);
        worst = std::max(worst, err);
        if (!(err < 3e-7)) {
            if (failed++ < 5) {
                printf("x %g: %g instead of %g\n", xi, got, want);
            }
        }
    }
    ggml_free(ctx);
    printf("%d values, largest error %.2g of the input\n", n, worst);
    printf(failed ? "FAILED: %d\n" : "OK\n", failed);
    return failed != 0;
}
