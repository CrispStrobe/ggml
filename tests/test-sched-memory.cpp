// The scheduler's tensors and backend ids grow with the graphs (see ggml_backend_sched_tensor_block).
// A second CPU backend stands for a device with memory of its own, so that inputs are copied.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <vector>

static struct ggml_backend_buffer_type dev_buft;

static bool dev_supports_op(ggml_backend_dev_t, const struct ggml_tensor *) { return true; }
static bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == &dev_buft; }
static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t) { return &dev_buft; }

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #x); return false; } } while (0)

// x + 1 + 2 + ... over n_inputs inputs, then n_steps times + inputs[0], each step on the other backend
static bool run(ggml_backend_sched_t sched, ggml_backend_t dev, ggml_backend_t cpu, int n_inputs, int n_steps, int n_runs) {
    const int n = n_inputs + n_steps;
    struct ggml_init_params params = {
        /* .mem_size =   */ 2*(n + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(2*(n + 8), false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc =   */ true
    };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2*(n + 8), false);
    std::vector<struct ggml_tensor *> inputs;
    for (int i = 0; i < n_inputs; i++) {
        inputs.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3));
        ggml_set_input(inputs[i]);
    }
    ggml_backend_sched_reset(sched);
    struct ggml_tensor * x = inputs[0];
    for (int i = 1; i < n_inputs; i++) {
        x = ggml_add(ctx, x, inputs[i]);
        ggml_backend_sched_set_tensor_backend(sched, x, dev);
    }
    for (int i = 0; i < n_steps; i++) {
        x = ggml_add(ctx, x, inputs[0]);
        ggml_backend_sched_set_tensor_backend(sched, x, i % 2 ? dev : cpu);
    }
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
    CHECK(ggml_backend_sched_get_n_splits(sched) >= n_steps);

    for (int r = 0; r < n_runs; r++) {
        float want = (float) (n_steps*(r + 1));
        for (int i = 0; i < n_inputs; i++) {
            const float v[3] = { (float) (i + r + 1), (float) (i + r + 1), (float) (i + r + 1) };
            ggml_backend_tensor_set(inputs[i], v, 0, sizeof(v));
            want += v[0];
        }
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        float got[3];
        ggml_backend_tensor_get(x, got, 0, sizeof(got));
        for (float g : got) {
            if (g != want) {
                fprintf(stderr, "inputs %d steps %d run %d: %f, not %f\n", n_inputs, n_steps, r, g, want);
                return false;
            }
        }
    }
    ggml_free(ctx);
    return true;
}

static size_t address_space_mib() {
    size_t pages = 0;
    if (FILE * f = fopen("/proc/self/statm", "r")) {
        if (fscanf(f, "%zu", &pages) != 1) {
            pages = 0;
        }
        fclose(f);
    }
    return pages/256; // 4 KiB pages; 0 where there is no /proc
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t dev = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    ggml_backend_cpu_set_n_threads(dev, 1);

    struct ggml_backend_device device = *ggml_backend_get_device(dev);
    dev_buft = *ggml_backend_cpu_buffer_type();
    dev_buft.iface.is_host = NULL;
    dev_buft.device = &device;
    device.iface.supports_op = dev_supports_op;
    device.iface.supports_buft = dev_supports_buft;
    device.iface.get_buffer_type = dev_get_buft;
    dev->device = &device;

    ggml_backend_t backends[] = { dev, cpu };

    const size_t before = address_space_mib();
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, NULL, 2, 262144, false, false);
    const size_t used = address_space_mib() - before;
    printf("a scheduler for 262144 nodes: %zu MiB\n", used);
    bool all_ok = used <= 64;
    ggml_backend_sched_free(sched);

    for (const bool parallel : { false, true }) {
        sched = ggml_backend_sched_new(backends, NULL, 2, 16384, parallel, false);
        bool ok = true;
        for (int round = 0; ok && round < 2; round++) {
            ok = run(sched, dev, cpu, 1, 1, 2) && run(sched, dev, cpu, 200, 3, 3) && run(sched, dev, cpu, 2, 5000, 2) &&
                 run(sched, dev, cpu, 33, 64, 2);
        }
        ggml_backend_sched_free(sched);
        printf("%s: %s\n", parallel ? "with pipeline copies" : "one copy", ok ? "OK" : "FAIL");
        all_ok = all_ok && ok;
    }

    ggml_backend_free(dev);
    ggml_backend_free(cpu);
    return all_ok ? 0 : 1;
}
