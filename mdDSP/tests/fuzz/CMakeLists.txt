# Fuzz targets (Phase 9.8; docs/audit/phase9.8-safety-correctness.md).
#
# MDDSP_FUZZ_ENGINE=libfuzzer (Clang only): each target is linked with
#   -fsanitize=fuzzer and is a libFuzzer binary (combine with
#   MDDSP_SANITIZE=ON for ASan + UBSan).
# MDDSP_FUZZ_ENGINE=driver (default; any compiler): each target is linked
#   with fuzz_driver.cpp, a deterministic driver (fixed seed and run count),
#   and registered with CTest, so the targets also run under MSVC ASan and
#   GCC UBSan in the normal test suite.
set(MDDSP_FUZZ_ENGINE "driver" CACHE STRING "Fuzz engine: driver or libfuzzer (Clang)")
set_property(CACHE MDDSP_FUZZ_ENGINE PROPERTY STRINGS driver libfuzzer)
set(MDDSP_FUZZ_RUNS 2000 CACHE STRING "Inputs per target in the CTest driver runs")

set(_fuzz_targets fft filters resample rows graph features)
foreach(t ${_fuzz_targets})
    set(target mddsp_fuzz_${t})
    if(MDDSP_FUZZ_ENGINE STREQUAL "libfuzzer")
        if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            message(FATAL_ERROR "MDDSP_FUZZ_ENGINE=libfuzzer needs Clang")
        endif()
        add_executable(${target} fuzz_${t}.cpp)
        target_compile_options(${target} PRIVATE -fsanitize=fuzzer)
        target_link_options(${target} PRIVATE -fsanitize=fuzzer)
    else()
        add_executable(${target} fuzz_${t}.cpp fuzz_driver.cpp)
        add_test(NAME fuzz.${t} COMMAND ${target} --runs ${MDDSP_FUZZ_RUNS} --seed 1 --timeout 60
                 ${CMAKE_CURRENT_SOURCE_DIR}/corpus/${t})
        # 2000 inputs take at most 4 s on the CI runners (fuzz.features under
        # ASan) and 7 s here; the driver itself stops an input after 60 s.
        set_tests_properties(fuzz.${t} PROPERTIES TIMEOUT 300)
    endif()
    target_link_libraries(${target} PRIVATE mddsp)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    mddsp_target_options(${target})
endforeach()

# The driver's reports of abnormal ends: each self-test must print its report
# and end, within the timeout. On Windows a CRT dialog would make it time out
# instead (the MSVC Debug hang of CI run 50086836825).
if(NOT MDDSP_FUZZ_ENGINE STREQUAL "libfuzzer")
    add_test(NAME fuzz.driver_reports_hang COMMAND mddsp_fuzz_fft --self-test hang --timeout 2)
    add_test(NAME fuzz.driver_reports_uncaught_exception COMMAND mddsp_fuzz_fft --self-test uncaught)
    add_test(NAME fuzz.driver_reports_oversized_allocation COMMAND mddsp_fuzz_fft --self-test oversize)
    set_tests_properties(fuzz.driver_reports_hang PROPERTIES TIMEOUT 60
        PASS_REGULAR_EXPRESSION "FUZZ FINDING: input exceeded the 2 s per-input time limit")
    set_tests_properties(fuzz.driver_reports_uncaught_exception PROPERTIES TIMEOUT 60
        PASS_REGULAR_EXPRESSION "FUZZ FINDING: uncaught exception [^\n]*bad_alloc")
    # Under ThreadSanitizer the driver does not replace operator new (the
    # runtime defines it); the runtime enforces the same 2 GiB limit
    # (max_allocation_size_mb=2048) and reports it in its own words.
    set_tests_properties(fuzz.driver_reports_oversized_allocation PROPERTIES TIMEOUT 60
        PASS_REGULAR_EXPRESSION "FUZZ FINDING: allocation of [0-9]+ bytes exceeds the 2048 MiB limit;ThreadSanitizer: requested allocation size 0x[0-9a-f]+ .*exceeds maximum supported size of 0x80000000")
endif()
