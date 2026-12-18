add_library(mddsp STATIC
    transforms/dft.cpp
    transforms/fft.cpp
    transforms/kernels_scalar.cpp
    core/thread_pool.cpp
    transforms/real_fft.cpp
    transforms/stft.cpp
    transforms/dct.cpp
    mathematics/windows.cpp
    mathematics/convolution.cpp
    mathematics/generate.cpp
    filters/filter.cpp
    filters/design.cpp
    filters/analysis.cpp
    filters/fft_filter.cpp
    filters/fir_kernels_avx2.cpp
    spectral/psd.cpp
    audio/features.cpp
    audio/resample.cpp
    adaptive/adaptive.cpp
    backends/cuda.cpp
    graph/graph.cpp
    tuning/fft_cost_model.cpp)
add_library(mdDSP::mddsp ALIAS mddsp)

target_include_directories(mddsp
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})

set_target_properties(mddsp PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Vector kernels (ADR-0012): compiled for their instruction set in their own
# files and selected at run time, so the rest of the library keeps the
# baseline ISA and runs on any x86-64 processor. No FMA flags: the kernels
# must not contract a*b + c.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|amd64)$")
    target_sources(mddsp PRIVATE transforms/kernels_avx2.cpp transforms/kernels_avx512.cpp)
    if(MSVC)
        set_source_files_properties(transforms/kernels_avx2.cpp filters/fir_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(transforms/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    elseif(MINGW)
        # MinGW-w64 GCC does not align the stack to 32/64 bytes for spilled
        # AVX registers (GCC bug 54412): the aligned moves it emits for the
        # spills fault. Seen in Debug builds (vmovapd to a 16-byte-aligned
        # slot in fir_kernels_avx2.cpp, 14 crashing tests, Phase 9.5); Release
        # spills less but is not immune. The assembler option rewrites aligned
        # vector moves as unaligned ones, which are as fast on aligned data.
        set_source_files_properties(transforms/kernels_avx2.cpp filters/fir_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS
                                    "-mavx2;-Wa,-muse-unaligned-vector-move")
        set_source_files_properties(transforms/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                    "-mavx512f;-mavx512dq;-Wa,-muse-unaligned-vector-move")
    else()
        set_source_files_properties(transforms/kernels_avx2.cpp filters/fir_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
        set_source_files_properties(transforms/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq")
    endif()
endif()
# AArch64: Advanced SIMD is architectural, so the NEON kernels need no flags.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    target_sources(mddsp PRIVATE transforms/kernels_neon.cpp filters/fir_kernels_neon.cpp)
endif()
mddsp_target_options(mddsp)

if(MDDSP_HAVE_CUDA)
    target_sources(mddsp PRIVATE backends/cuda_kernels.cu)
    target_compile_definitions(mddsp PRIVATE MDDSP_HAVE_CUDA=1)
    # Static runtime: no CUDA DLL beside the library; the driver is loaded at
    # run time, and its absence is reported by cuda::available().
    target_link_libraries(mddsp PUBLIC CUDA::cudart_static)
    set_target_properties(mddsp PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    # No contraction of a*b+c (ADR-0004/0014); the kernels also use the _rn
    # intrinsics, so this is a second guard.
    target_compile_options(mddsp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
endif()
