// A graph of many small nodes, so that it spends its time in ggml_barrier(), with a known result.
// usage: test-cpu-barrier N_THREADS ROUNDS [pool]
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
int main(int c, char **v) {
    if (c < 3) {
        return 2;
    }
    int nt = atoi(v[1]), rounds = atoi(v[2]);
    struct ggml_init_params ip = { 64u*1024*1024, NULL, false };
    struct ggml_context * x = ggml_init(ip);
    struct ggml_tensor * a = ggml_new_tensor_2d(x, GGML_TYPE_F32, 64, 256), * one = ggml_new_tensor_2d(x, GGML_TYPE_F32, 64, 256);
    ggml_set_f32(a, 0); ggml_set_f32(one, 1);
    struct ggml_cgraph * g = ggml_new_graph_custom(x, 1024, false);
    struct ggml_tensor * t = a;
    for (int i = 0; i < 500; i++) t = ggml_add(x, t, one);
    ggml_build_forward_expand(g, t);
    struct ggml_threadpool_params tp = ggml_threadpool_params_default(nt);
    struct ggml_threadpool * p = c > 3 ? ggml_threadpool_new(&tp) : NULL;
    int bad = 0;
    for (int r = 0; r < rounds; r++) {
        int n = c > 3 ? 1 + r % nt : nt; // a pool of the caller's with a changing number of threads
        struct ggml_cplan plan = ggml_graph_plan(g, n, p);
        uint8_t * w = malloc(plan.work_size + 1); plan.work_data = w;
        ggml_graph_compute(g, &plan); free(w);
        const float * d = ggml_get_data_f32(t);
        for (int i = 0; i < 64*256; i++) bad += d[i] != 500.0f;
    }
    if (p) ggml_threadpool_free(p);
    printf("threads %d pool %d: %s\n", nt, p != NULL, bad ? "BAD" : "ok");
    return bad != 0;
}
