#include "ggml-threading.h"
#include <mutex>

std::mutex ggml_critical_section_mutex;

void ggml_critical_section_start() {
    ggml_critical_section_mutex.lock();
}

void ggml_critical_section_end(void) {
    ggml_critical_section_mutex.unlock();
}

static thread_local bool ggml_thread_in_graph = false;

void ggml_set_in_graph(bool in_graph) {
    ggml_thread_in_graph = in_graph;
}

bool ggml_in_graph(void) {
    return ggml_thread_in_graph;
}
