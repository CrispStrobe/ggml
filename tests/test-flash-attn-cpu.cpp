// The tiled flash attention of the CPU backend against its reference implementation, for lengths around the
// tile size of 64 and the vector sizes.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <vector>

static std::vector<float> values(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    for (float & x : v) {
        seed = seed * 1664525u + 1013904223u;
        x    = (float) (seed >> 8) / (1 << 23) - 1.0f;
    }
    return v;
}

static void set(ggml_tensor * t, const std::vector<float> & v) {
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(v.size());
        ggml_fp32_to_fp16_row(v.data(), h.data(), (int64_t) v.size());
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    int run = 0, failed = 0;
    double worst = 0;
    const int heads = 3;
    for (int width : { 32, 48 }) {
        for (int nq : { 1, 7, 8, 13, 63, 64, 70, 130 }) {
            for (int nk : { 1, 9, 16, 31, 64, 65, 129 }) {
                for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
                    for (bool masked : { false, true }) {
                        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
                        ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, nq, heads);
                        ggml_tensor * k    = ggml_new_tensor_3d(ctx, type, width, nk, heads);
                        ggml_tensor * v    = ggml_new_tensor_3d(ctx, type, width, nk, heads);
                        ggml_tensor * mask = masked ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq) : nullptr;
                        ggml_tensor * out  = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt((float) width), 0.0f, 0.0f);
                        ggml_cgraph * graph = ggml_new_graph(ctx);
                        ggml_build_forward_expand(graph, out);
                        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
                        set(q, values(ggml_nelements(q), 1));
                        set(k, values(ggml_nelements(k), 2));
                        set(v, values(ggml_nelements(v), 3));
                        if (masked) {
                            std::vector<float> m(ggml_nelements(mask));
                            for (int i = 0; i < nq; i++) {
                                for (int j = 0; j < nk; j++) {
                                    m[i * nk + j] = j > 0 && (i + j) % 3 == 0 ? -INFINITY : 0.0f;
                                }
                            }
                            set(mask, m);
                        }
                        std::vector<float> want(ggml_nelements(out)), got(want.size());
                        ggml_backend_cpu_set_n_threads(cpu, 1);
                        ggml_backend_cpu_set_use_ref(cpu, true);
                        ggml_backend_graph_compute(cpu, graph);
                        ggml_backend_tensor_get(out, want.data(), 0, ggml_nbytes(out));
                        ggml_backend_cpu_set_use_ref(cpu, false);
                        for (int n_threads : { 1, 3 }) {
                            ggml_backend_cpu_set_n_threads(cpu, n_threads);
                            ggml_backend_graph_compute(cpu, graph);
                            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
                            double diff = 0, norm = 0;
                            for (size_t i = 0; i < got.size(); i++) {
                                diff += ((double) got[i] - want[i]) * ((double) got[i] - want[i]);
                                norm += (double) want[i] * want[i];
                            }
                            const double err = std::sqrt(diff / norm);
                            worst = err > worst ? err : worst;
                            run++;
                            // with F16 the reference also rounds the queries to F16
                            if (!(err < (type == GGML_TYPE_F16 ? 1e-3 : 1e-5))) {
                                failed++;
                                printf("width %d, %d x %d, %s, mask %d, %d threads: error %g\n", width, nq, nk,
                                       ggml_type_name(type), masked, n_threads, err);
                            }
                        }
                        ggml_backend_buffer_free(buffer);
                        ggml_free(ctx);
                    }
                }
            }
        }
    }
    ggml_backend_free(cpu);
    printf("%d runs, largest error %.1e\n", run, worst);
    printf(failed ? "FAILED: %d\n" : "OK\n", failed);
    return failed != 0;
}
