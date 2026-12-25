// tiled.cpp and tiled-kernel.cpp once more, with the flags set for this file in CMakeLists.txt; see
// ../arch/x86/repack-variants.h.
#define GGML_REPACK_X86_VARIANT avx512vnni
#include "../arch/x86/repack-variants.h"
#include "tiled.cpp"
#include "tiled-kernel.cpp"
