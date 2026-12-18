add_executable(mddsp_fft_benchmark fft_benchmark.cpp)
target_link_libraries(mddsp_fft_benchmark PRIVATE mddsp mddsp_alloc_counter)
mddsp_target_options(mddsp_fft_benchmark)

add_executable(mddsp_phase2_benchmark phase2_benchmark.cpp)
target_link_libraries(mddsp_phase2_benchmark PRIVATE mddsp)
# Measures internal twiddle generators directly.
target_include_directories(mddsp_phase2_benchmark PRIVATE ${PROJECT_SOURCE_DIR}/src)
mddsp_target_options(mddsp_phase2_benchmark)

add_executable(mddsp_phase3_benchmark phase3_benchmark.cpp)
target_link_libraries(mddsp_phase3_benchmark PRIVATE mddsp)
mddsp_target_options(mddsp_phase3_benchmark)

add_executable(mddsp_phase4_benchmark phase4_benchmark.cpp)
target_link_libraries(mddsp_phase4_benchmark PRIVATE mddsp)
mddsp_target_options(mddsp_phase4_benchmark)

# Recorded in the benchmark output so results can be traced to a configuration.
if(CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type_upper)
    set(benchmark_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${build_type_upper}}")
else()
    set(benchmark_flags "${CMAKE_CXX_FLAGS} (multi-config generator)")
endif()
string(STRIP "${benchmark_flags}" benchmark_flags)
add_executable(mddsp_phase5_benchmark phase5_benchmark.cpp)
target_link_libraries(mddsp_phase5_benchmark PRIVATE mddsp)
mddsp_target_options(mddsp_phase5_benchmark)

add_executable(mddsp_audit_benchmark audit_benchmark.cpp)
target_link_libraries(mddsp_audit_benchmark PRIVATE mddsp)
mddsp_target_options(mddsp_audit_benchmark)

add_executable(mddsp_phase7_benchmark phase7_benchmark.cpp)
target_link_libraries(mddsp_phase7_benchmark PRIVATE mddsp mddsp_alloc_counter)
mddsp_target_options(mddsp_phase7_benchmark)

set(benchmark_targets mddsp_audit_benchmark mddsp_phase7_benchmark mddsp_fft_benchmark mddsp_phase2_benchmark mddsp_phase3_benchmark mddsp_phase4_benchmark
    mddsp_phase5_benchmark)
if(MDDSP_HAVE_CUDA)
    # cuFFT is linked only here, as a timing and accuracy reference.
    add_executable(mddsp_cuda_benchmark cuda_benchmark.cpp)
    target_link_libraries(mddsp_cuda_benchmark PRIVATE mddsp CUDA::cudart_static CUDA::cufft)
    mddsp_target_options(mddsp_cuda_benchmark)
    list(APPEND benchmark_targets mddsp_cuda_benchmark)
endif()
foreach(target ${benchmark_targets})
    target_compile_definitions(${target} PRIVATE
        MDDSP_BENCH_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
        MDDSP_BENCH_FLAGS="${benchmark_flags}")
endforeach()
