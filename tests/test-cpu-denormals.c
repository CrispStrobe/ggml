// While a graph is computed on x86, denormal numbers count as zero, unless GGML_CPU_DENORMALS=1. The caller's thread
// computes a part of the graph and must get its own mode back.
// usage: test-cpu-denormals zero|kept
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 65536

static int callers_denormals_live(void) {
    volatile float tiny = 1e-39f, large = 1e20f;
    return tiny * large > 0.0f;
}

static int run(int n_threads, int use_ref, int want_zero) {
    struct ggml_init_params ip = { 16u*1024*1024, NULL, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    for (int i = 0; i < N; i++) {
        ((float *) a->data)[i] = i % 2 ? 1e-39f : 1e-30f;
        ((float *) b->data)[i] = 1e20f;
    }
    struct ggml_tensor * y = ggml_mul(ctx, a, b);
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    struct ggml_cplan plan = ggml_graph_plan(g, n_threads, NULL);
    plan.work_data = (uint8_t *) malloc(plan.work_size + 1);
    plan.use_ref = use_ref;
    int bad = ggml_graph_compute(g, &plan) != GGML_STATUS_SUCCESS;
    for (int i = 0; i < N; i++) {
        const float v = ((float *) y->data)[i];
        bad += i % 2 ? (v == 0.0f) != want_zero : !(v > 0.9e-10f && v < 1.1e-10f);
    }
    free(plan.work_data);
    ggml_free(ctx);
    return bad;
}

int main(int argc, char ** argv) {
    int zero = argc > 1 && strcmp(argv[1], "zero") == 0;
#if !defined(__x86_64__) && !defined(_M_X64)
    zero = 0; // unchanged on other CPUs
#endif
#if defined(__arm__) || defined(__wasm__)
    printf("denormal numbers depend on the CPU's vector unit here: not tested\n");
    return 0;
#endif
    ggml_cpu_init();
    if (!callers_denormals_live()) {
        printf("this program was built to flush denormal numbers: not tested\n");
        return 0;
    }
    int bad = 0;
    for (int n_threads = 1; n_threads <= 4; n_threads++) {
        const int b = run(n_threads, 0, zero) + run(n_threads, 1, 0), live = callers_denormals_live();
        printf("threads %d: %d wrong, caller's mode %s\n", n_threads, b, live ? "restored" : "CHANGED");
        bad += b + !live;
    }
    return bad != 0;
}
