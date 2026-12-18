find_package(GTest 1.14 CONFIG QUIET)
if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(googletest
        URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
        URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

add_executable(mddsp_unit_tests
    test_aligned_allocator.cpp
    test_unit_root.cpp
    test_dft.cpp
    test_fft.cpp
    test_real_fft.cpp
    test_windows.cpp
    test_convolution.cpp
    test_stft.cpp
    test_filters.cpp
    test_spectral.cpp
    test_fft_any_length.cpp
    test_generate_dct.cpp
    test_streaming.cpp
    test_audio_adaptive.cpp
    test_simd.cpp
    test_threads.cpp
    test_cuda.cpp
    test_graph.cpp
    test_rows.cpp
    test_phase92.cpp
    test_concurrency.cpp
    test_guard_pages.cpp
    test_phase98.cpp
    test_phase98_concurrency.cpp)
target_link_libraries(mddsp_unit_tests PRIVATE mddsp GTest::gtest_main)
# Tests of internal helpers include headers from src/.
target_include_directories(mddsp_unit_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
mddsp_target_options(mddsp_unit_tests)

include(GoogleTest)
# Per-test limit (Phase 9.8): a test that hangs fails after 300 s instead of
# holding the CI job (the MSVC Debug job of run 50086836825 waited 84 min).
# The slowest test takes about 4 s on the CI runners and 18 s here (CUDA
# under ASan). A timed-out test is a failure.
set(MDDSP_TEST_TIMEOUT 300 CACHE STRING "CTest timeout per test, in seconds")
gtest_discover_tests(mddsp_unit_tests DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT ${MDDSP_TEST_TIMEOUT})

# Allocation instrumentation (Phase 9.3): counts heap allocations through
# tests/alloc/counter (replaced operator new/delete, or sanitizer hooks under
# ThreadSanitizer), so it is a separate executable.
add_executable(mddsp_alloc_tests ${PROJECT_SOURCE_DIR}/tests/alloc/test_allocations.cpp)
target_link_libraries(mddsp_alloc_tests PRIVATE mddsp mddsp_alloc_counter GTest::gtest_main)
mddsp_target_options(mddsp_alloc_tests)
gtest_discover_tests(mddsp_alloc_tests DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT ${MDDSP_TEST_TIMEOUT})
