// GGML_OP_SIN and GGML_OP_COS on the CPU against the C library in double precision, near zero, at the turning
// points and beyond the range of the vector version.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    std::vector<float> x;
    for (int i = -40000; i <= 40000; i++) {
        x.push_back(i * 0.00317f);
    }
    for (int i = -2000; i <= 2000; i++) {
        x.push_back((float) (i * 1.5707963267948966));  // sin or cos is almost 0
        x.push_back(i * 49.7f);
    }
    for (float v : { 0.0f, -0.0f, 1e-30f, -1e-30f, 1e5f, -1e5f, 123456.7f, -3e8f }) {
        x.push_back(v);
    }

    int64_t hash   = 0;
    int     failed = 0;
    for (int n : { (int) x.size(), 1, 2, 15, 17 }) {  // the last block is not full
        ggml_context * ctx = ggml_init({ x.size() * sizeof(float) * 4 + (1 << 20), nullptr, false });
        ggml_tensor *  t   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        memcpy(t->data, x.data() + x.size() - n, n * sizeof(float));
        ggml_tensor * out[] = { ggml_sin(ctx, t), ggml_cos(ctx, t) };
        ggml_cgraph * gf    = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out[0]);
        ggml_build_forward_expand(gf, out[1]);
        failed += ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS;
        for (int c = 0; c < 2; c++) {
            const float * y = (const float *) out[c]->data;
            for (int i = 0; i < n; i++) {
                const double v    = ((const float *) t->data)[i];
                const double want = c ? std::cos(v) : std::sin(v);
                int32_t      bits;
                memcpy(&bits, y + i, 4);
                hash = (hash * 31 + bits) % 1000000007;
                if (!(std::fabs(y[i] - want) <= 1.2e-7 * std::fabs(want) + 1e-11)) {
                    if (failed++ < 5) {
                        printf("%s(%.9g) is %.9g, expected %.9g\n", c ? "cos" : "sin", v, y[i], want);
                    }
                }
            }
        }
        ggml_free(ctx);
    }
    printf("checksum %lld, %d failed\n", (long long) hash, failed);
    return failed != 0;
}
