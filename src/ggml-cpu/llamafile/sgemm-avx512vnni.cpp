// sgemm.cpp once more, with the flags set for this file in CMakeLists.txt; see ../arch/x86/repack-variants.h
#define GGML_REPACK_X86_VARIANT avx512vnni
#include "sgemm.cpp"
