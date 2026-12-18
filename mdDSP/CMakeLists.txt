cmake_minimum_required(VERSION 3.21)

project(mdDSP
    VERSION 0.9.0
    DESCRIPTION "Digital signal processing library implemented from first principles"
    LANGUAGES CXX)

option(MDDSP_BUILD_TESTS "Build the C++ test suite" ${PROJECT_IS_TOP_LEVEL})
option(MDDSP_BUILD_BENCHMARKS "Build benchmark executables" OFF)
option(MDDSP_BUILD_EXAMPLES "Build example programs" OFF)
option(MDDSP_BUILD_PYTHON "Build the Python extension module" OFF)
set(MDDSP_SANITIZE OFF CACHE STRING "OFF; ON or address (AddressSanitizer, plus UBSan with GCC/Clang); undefined (UBSan only, GCC/Clang); thread (ThreadSanitizer, GCC/Clang)")
set_property(CACHE MDDSP_SANITIZE PROPERTY STRINGS OFF ON address undefined thread)
option(MDDSP_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
set(MDDSP_ENABLE_CUDA AUTO CACHE STRING "Build the CUDA backend: AUTO (if a CUDA compiler is found), ON, OFF")
set_property(CACHE MDDSP_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)
include(mdDSPCompilerOptions)

# CUDA backend (ADR-0014). Languages must be enabled at the top level.
set(MDDSP_HAVE_CUDA OFF)
if(NOT MDDSP_ENABLE_CUDA STREQUAL "OFF")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            # The GPU of the build machine; set CMAKE_CUDA_ARCHITECTURES
            # explicitly (e.g. "75;86;89;120") for redistributable builds.
            if(CMAKE_VERSION VERSION_LESS 3.24)
                message(FATAL_ERROR "The CUDA backend needs CMake >= 3.24 for CMAKE_CUDA_ARCHITECTURES=native; "
                                    "set CMAKE_CUDA_ARCHITECTURES explicitly or MDDSP_ENABLE_CUDA=OFF")
            endif()
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(MDDSP_HAVE_CUDA ON)
        message(STATUS "mdDSP: CUDA backend enabled (${CMAKE_CUDA_COMPILER_VERSION}, architectures ${CMAKE_CUDA_ARCHITECTURES})")
    elseif(MDDSP_ENABLE_CUDA STREQUAL "ON")
        message(FATAL_ERROR "MDDSP_ENABLE_CUDA=ON but no CUDA compiler was found")
    else()
        message(STATUS "mdDSP: CUDA backend disabled (no CUDA compiler found)")
    endif()
endif()

add_subdirectory(src)

if(MDDSP_BUILD_TESTS OR MDDSP_BUILD_BENCHMARKS)
    add_subdirectory(tests/alloc/counter)  # allocation counter (tests and FFT benchmark)
endif()

if(MDDSP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/unit)
    add_subdirectory(tests/fuzz)  # Phase 9.8 fuzz targets (deterministic driver in CTest)
endif()

if(MDDSP_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(MDDSP_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(MDDSP_BUILD_PYTHON)
    add_subdirectory(python)
endif()

# A Python wheel contains only the extension module, not the C++ library.
if(NOT SKBUILD)
    include(CMakePackageConfigHelpers)

    install(TARGETS mddsp EXPORT mdDSPTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(DIRECTORY include/mddsp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT mdDSPTargets
        NAMESPACE mdDSP::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mdDSP)
    configure_package_config_file(cmake/mdDSPConfig.cmake.in
        ${PROJECT_BINARY_DIR}/mdDSPConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mdDSP)
    write_basic_package_version_file(${PROJECT_BINARY_DIR}/mdDSPConfigVersion.cmake
        COMPATIBILITY SameMinorVersion)
    install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/mddsp)
    install(FILES
        ${PROJECT_BINARY_DIR}/mdDSPConfig.cmake
        ${PROJECT_BINARY_DIR}/mdDSPConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mdDSP)
endif()
