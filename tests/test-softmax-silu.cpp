// GGML_OP_SOFT_MAX and SiLU on the CPU against the exp() of the C library. Every platform has its own vector
// version of exp(), with special cases for large and small numbers.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static int check(const char * name, const float * got, const std::vector<double> & want, const float * x) {
    for (size_t i = 0; i < want.size(); i++) {
        const double tolerance = 1e-6 * std::fabs(want[i]) + 1e-36;  // tiny ones may become 0
        if (!(std::fabs(got[i] - want[i]) <= tolerance)) {
            printf("%s: value %zu (%g) is %g, expected %g\n", name, i, x[i], got[i], want[i]);
            return 1;
        }
    }
    return 0;
}

int main() {
    int failed = 0;
    for (int n : { 1, 3, 4, 5, 16, 1501 }) {
        for (float range : { 1.0f, 20.0f, 86.0f, 200.0f }) {
            ggml_context * ctx = ggml_init({ 1 << 20, nullptr, false });
            ggml_tensor *  x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            float *        xv  = (float *) x->data;
            for (int i = 0; i < n; i++) {
                xv[i] = range * std::sin(1.7f * i + 0.5f);
            }
            if (n > 4) {
                xv[2] = -INFINITY;  // a masked position
            }
            ggml_tensor * soft = ggml_soft_max(ctx, x);
            ggml_tensor * silu = ggml_silu(ctx, x);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, soft);
            ggml_build_forward_expand(gf, silu);
            failed += ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS;

            const float         top = *std::max_element(xv, xv + n);
            double              sum = 0;
            std::vector<double> want_soft(n), want_silu(n);
            for (int i = 0; i < n; i++) {
                want_soft[i] = std::exp((double) (xv[i] - top));  // the difference is taken in F32
                sum += want_soft[i];
                want_silu[i] = xv[i] / (1 + std::exp(-(double) xv[i]));
            }
            for (double & v : want_soft) {
                v /= sum;
            }
            failed += check("softmax", (const float *) soft->data, want_soft, xv);
            if (n <= 4) {  // SiLU of minus infinity is not a number
                failed += check("silu", (const float *) silu->data, want_silu, xv);
            } else {
                xv[2] = 0.0f;
                want_silu[2] = 0.0;
                ggml_graph_compute_with_ctx(ctx, gf, 1);
                failed += check("silu", (const float *) silu->data, want_silu, xv);
            }
            ggml_free(ctx);
        }
    }
    printf("%d failed\n", failed);
    return failed != 0;
}
