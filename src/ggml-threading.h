#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_API void ggml_critical_section_start(void);
GGML_API void ggml_critical_section_end(void);

// Does the calling thread compute a graph on the CPU, on a thread of ggml's own? Code called from an operation asks,
// to start no threads. OpenMP's threads answer that with omp_in_parallel().
GGML_API void ggml_set_in_graph(bool in_graph);
GGML_API bool ggml_in_graph(void);

#ifdef __cplusplus
}
#endif
