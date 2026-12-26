// ggml_mul_mat with weights in the CPU backend's extra buffer types (CPU_REPACK, AMX, ...)
// against the same weights in a plain buffer, with and without batches of activations.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static std::vector<float> values(size_t n, unsigned seed) {
    std::vector<float> v(n);
    for (float & x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = (float) ((int) (seed >> 16) % 2001 - 1000) / 1000.0f;
    }
    return v;
}

struct shape {
    int64_t rows, batch2, batch3;
};

// Empty if the backend does not take the operation.
static std::vector<float> mul_mat(ggml_backend_t cpu, ggml_backend_buffer_type_t buft, const ggml_tensor * like,
                                  const std::vector<uint8_t> & weights, const std::vector<float> & x, shape s) {
    ggml_context * wctx = ggml_init({ ggml_tensor_overhead() * 2, nullptr, true });
    ggml_context * ctx  = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });

    ggml_tensor * w  = ggml_new_tensor(wctx, like->type, 4, like->ne);
    ggml_tensor * in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], s.rows, s.batch2, s.batch3);
    ggml_tensor * y  = ggml_mul_mat(ctx, w, in);

    std::vector<float> out;
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    if (wbuf && ggml_backend_supports_op(cpu, y)) {
        ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
        if (ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS) {
            out.resize(ggml_nelements(y));
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        }
        ggml_backend_buffer_free(buf);
    }
    if (wbuf) {
        ggml_backend_buffer_free(wbuf);
    }
    ggml_free(ctx);
    ggml_free(wctx);
    return out;
}

// more than one step of the kernels that work through a row in steps
static const int64_t width = 1280;

int main() {
    ggml_backend_t     cpu = ggml_backend_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t * bufts = get_extra_bufts ? get_extra_bufts(dev) : nullptr;

    int failed = 0;
    for (; bufts && *bufts; bufts++) {
        int run = 0, skipped = 0;
        for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_Q6_K, GGML_TYPE_F16 }) {
            for (int64_t matrices : { 1, 3 }) {
                ggml_context * ctx = ggml_init({ ggml_tensor_overhead(), nullptr, true });
                ggml_tensor *  w   = ggml_new_tensor_3d(ctx, type, width, 64, matrices);
                const std::vector<float> wf = values(ggml_nelements(w), 1);
                std::vector<uint8_t>     weights(ggml_nbytes(w));
                ggml_quantize_chunk(type, wf.data(), weights.data(), 0, 64 * matrices, width, nullptr);

                for (int n_threads : { 1, 3 }) {
                    ggml_backend_cpu_set_n_threads(cpu, n_threads);
                    for (shape s : { shape{ 1, 1, 1 }, { 13, 1, 1 }, { 1, 3, 1 }, { 4, 3, 1 }, { 35, 3, 2 } }) {
                        if (s.batch2 % matrices) {
                            continue;
                        }
                        const std::vector<float> x = values(width * s.rows * s.batch2 * s.batch3, 9);
                        const std::vector<float> b = mul_mat(cpu, *bufts, w, weights, x, s);
                        if (b.empty()) {
                            skipped++;
                            continue;
                        }
                        const std::vector<float> a =
                            mul_mat(cpu, ggml_backend_cpu_buffer_type(), w, weights, x, s);
                        double diff = 0, norm = 0;
                        for (size_t i = 0; i < a.size(); i++) {
                            diff += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
                            norm += (double) a[i] * a[i];
                        }
                        // Speculative decoding checks several tokens at once and has to get what one at a time gives.
                        if (matrices == 1 && s.batch2 * s.batch3 == 1 && s.rows > 1) {
                            size_t other = 0;
                            for (int64_t r = 0; r < s.rows; r++) {
                                const std::vector<float> one = mul_mat(cpu, *bufts, w, weights,
                                    std::vector<float>(x.begin() + r * width, x.begin() + (r + 1) * width), { 1, 1, 1 });
                                for (size_t i = 0; i < one.size(); i++) {
                                    other += one[i] != b[r * one.size() + i];
                                }
                            }
                            const bool x86_repack = strcmp(ggml_backend_buft_name(*bufts), "CPU_REPACK") == 0 && ggml_cpu_has_avx2();
                            if (x86_repack && other) {
                                failed++;
                                printf("%s: %s, %d threads: %d of %d values differ from one row at a time\n",
                                       ggml_backend_buft_name(*bufts), ggml_type_name(type), n_threads, (int) other, (int) b.size());
                            }
                        }
                        const double err = std::sqrt(diff / norm);
                        run++;
                        if (!(err < 0.02)) { // the kernels round activations differently
                            failed++;
                            printf("%s: %s, %d matrices, input %dx%dx%d, %d threads: error %g\n",
                                   ggml_backend_buft_name(*bufts), ggml_type_name(type), (int) matrices, (int) s.rows,
                                   (int) s.batch2, (int) s.batch3, n_threads, err);
                        }
                    }
                }
                ggml_free(ctx);
            }
        }
        printf("%s: %d products compared, %d not supported\n", ggml_backend_buft_name(*bufts), run, skipped);
    }
    ggml_backend_free(cpu);
    printf(failed ? "FAILED: %d\n" : "OK\n", failed);
    return failed != 0;
}
