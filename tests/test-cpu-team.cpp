// ggml's own threads on Linux (ggml_team_compute): the result must not depend on how many threads compute, on cores that
// other programs take, on several callers at once, or on a fork. Runs on all systems; elsewhere it tests other threads.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#undef NDEBUG
#include <cassert>

struct model {
    std::vector<uint8_t> mem;
    std::vector<uint8_t> work;
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * out = nullptr;

    // matrix products, norms, soft_max and one decoding step of attention, n_layer times
    explicit model(int n_layer) : mem(24u*1024*1024) {
        ggml_init_params params = { mem.size(), mem.data(), false };
        ctx = ggml_init(params);
        unsigned seed = 1;
        auto random = [&](ggml_tensor * t) {
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                seed = seed*1103515245u + 12345u;
                const float v = ((seed >> 16) & 0x7fff)/16384.0f - 1.0f;
                if (t->type == GGML_TYPE_F16) {
                    ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(v);
                } else {
                    ((float *) t->data)[i] = v;
                }
            }
            return t;
        };
        const int d = 64, h = 4, n_kv = 1024;
        ggml_tensor * x    = random(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d*h, 1));
        ggml_tensor * w    = random(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d*h, d*h));
        ggml_tensor * k    = random(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, n_kv, h));
        ggml_tensor * v    = random(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, n_kv, h));
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 1);
        for (int i = 0; i < n_kv; i++) {
            ((ggml_fp16_t *) mask->data)[i] = ggml_fp32_to_fp16(i >= 3 && i < 700 ? 0.0f : -INFINITY);
        }
        for (int i = 0; i < n_layer; i++) {
            ggml_tensor * y = ggml_norm(ctx, ggml_mul_mat(ctx, w, x), 1e-5f);
            ggml_tensor * q = ggml_permute(ctx, ggml_reshape_3d(ctx, y, d, h, 1), 0, 2, 1, 3);
            ggml_tensor * a = ggml_flash_attn_ext(ctx, ggml_cont(ctx, q), k, v, mask, 0.125f, 0.0f, 0.0f);
            x = ggml_add(ctx, ggml_soft_max(ctx, y), ggml_reshape_2d(ctx, a, d*h, 1));
        }
        out = x;
        gf  = ggml_new_graph_custom(ctx, 16*n_layer + 16, false);
        ggml_build_forward_expand(gf, out);
    }
    model(const model &) = delete;
    ~model() { ggml_free(ctx); }

    std::vector<float> compute(int n_threads) {
        ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
        if (work.size() < plan.work_size) {
            work.resize(plan.work_size);
        }
        plan.work_data = work.data();
        assert(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS);
        const float * data = (const float *) out->data;
        return std::vector<float>(data, data + ggml_nelements(out));
    }
};

static bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

int main() {
    const std::vector<float> ref_short = model(2).compute(1);
    const std::vector<float> ref_long  = model(300).compute(1);
    for (float v : ref_long) {
        assert(std::isfinite(v));
    }

    // any number of threads, in any order
    {
        model m(2);
        for (int i = 0; i < 400; i++) {
            assert(same(m.compute(1 + (i*7) % 9), ref_short));
        }
        printf("numbers of threads: OK\n");
    }

    // every core is taken: the team gives up threads, also within a graph, and tries again
    {
        std::atomic<bool> stop{false};
        std::vector<std::thread> others;
        for (unsigned i = 0; i < std::min(8u, std::max(1u, std::thread::hardware_concurrency())); i++) {
            others.emplace_back([&] { while (!stop.load(std::memory_order_relaxed)) {} });
        }
        model a(300), b(2);
        const int64_t t_end = ggml_time_ms() + 4000;
        int n = 0;
        for (; n < 20 || (n < 4000 && ggml_time_ms() < t_end); n++) {
            assert(same(a.compute(n % 3 == 2 ? 3 : 8), ref_long));
            assert(same(b.compute(4), ref_short));
        }
        stop = true;
        for (auto & t : others) {
            t.join();
        }
        printf("no free core, %d rounds: OK\n", n);
    }

    // several callers, each with its own threads, which end with the caller
    for (int round = 0; round < 10; round++) {
        std::vector<std::thread> callers;
        for (int i = 0; i < 4; i++) {
            callers.emplace_back([&, i] {
                model m(2);
                for (int j = 0; j < 20; j++) {
                    assert(same(m.compute(2 + i), ref_short));
                }
            });
        }
        for (auto & t : callers) {
            t.join();
        }
    }
    printf("several callers: OK\n");

    // a graph inside of an operation
    {
        std::vector<uint8_t> mem(1024*1024);
        ggml_init_params params = { mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_set_zero(x);
        struct inner_t { const std::vector<float> * ref; std::atomic<int> n; } inner = { &ref_short, {0} };
        ggml_tensor * y = ggml_map_custom1(ctx, x, [](ggml_tensor * dst, const ggml_tensor *, int ith, int, void * data) {
            inner_t * inner = (inner_t *) data;
            model m(2);
            assert(same(m.compute(4), *inner->ref));
            inner->n++;
            if (ith == 0) {
                ggml_set_zero(dst);
            }
        }, GGML_N_TASKS_MAX, &inner);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        assert(ggml_graph_compute_with_ctx(ctx, gf, 4) == GGML_STATUS_SUCCESS);
        assert(inner.n > 0);
        ggml_free(ctx);
        printf("graph inside of a graph: OK\n");
    }

#if defined(__linux__) && !defined(__SANITIZE_THREAD__)
    // the threads do not exist in a child process. OpenMP's do not survive that, so only with ggml's own.
    const char * env = getenv("GGML_CPU_TEAM");
    if (env == nullptr || atoi(env) != 0) {
        model m(2);
        assert(same(m.compute(4), ref_short));
        fflush(stdout);
        const pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            alarm(60);
            _exit(same(m.compute(4), ref_short) ? 0 : 1);
        }
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        assert(same(m.compute(4), ref_short));
        printf("child process: OK\n");
    }
#endif

    return 0;
}
