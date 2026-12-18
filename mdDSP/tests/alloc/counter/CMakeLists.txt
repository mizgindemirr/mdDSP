# Heap-allocation counter for tests/alloc and the FFT benchmark
# (alloc_counter.hpp). The backend depends on the sanitizer: ThreadSanitizer's
# runtime defines the global operator new/delete itself, so a build with
# MDDSP_SANITIZE=thread counts through the sanitizer's malloc hooks instead
# of replacing the operators (a second definition is a duplicate symbol:
# CI run 50044315545, CI-014). An OBJECT library, so the operator
# replacements are always linked in, never dropped from an archive.
string(TOLOWER "${MDDSP_SANITIZE}" _mddsp_counter_sanitize)
if(_mddsp_counter_sanitize STREQUAL "thread")
    add_library(mddsp_alloc_counter OBJECT alloc_counter_sanitizer.cpp)
else()
    add_library(mddsp_alloc_counter OBJECT alloc_counter_replace.cpp)
endif()
target_include_directories(mddsp_alloc_counter PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
mddsp_target_options(mddsp_alloc_counter)

# The allocation tests call the sized forms of operator delete explicitly.
# libstdc++ declares them in <new> only when __cpp_sized_deallocation is set,
# which GCC and MSVC do by default and Clang before 19 does not
# (-fsized-deallocation; CI run 50056367561, CI-020). If a probe without the
# flag fails and one with it compiles, the flag is added for the counter and
# its users only (PUBLIC on this target), never for the library.
if(NOT MSVC)
    include(CheckCXXSourceCompiles)
    set(_mddsp_sized_src "#include <cstddef>
#include <new>
int main() { void* p = ::operator new(8); ::operator delete(p, std::size_t{8}); return 0; }")
    set(CMAKE_REQUIRED_FLAGS "-std=c++20")
    check_cxx_source_compiles("${_mddsp_sized_src}" MDDSP_SIZED_DEALLOCATION_BY_DEFAULT)
    if(NOT MDDSP_SIZED_DEALLOCATION_BY_DEFAULT)
        set(CMAKE_REQUIRED_FLAGS "-std=c++20 -fsized-deallocation")
        check_cxx_source_compiles("${_mddsp_sized_src}" MDDSP_SIZED_DEALLOCATION_WITH_FLAG)
        if(NOT MDDSP_SIZED_DEALLOCATION_WITH_FLAG)
            message(FATAL_ERROR "The allocation tests need sized deallocation (C++14), which this compiler "
                                "and standard library do not provide even with -fsized-deallocation")
        endif()
        target_compile_options(mddsp_alloc_counter PUBLIC -fsized-deallocation)
        message(STATUS "mdDSP allocation tests: sized deallocation enabled with -fsized-deallocation")
    endif()
    unset(CMAKE_REQUIRED_FLAGS)
endif()

