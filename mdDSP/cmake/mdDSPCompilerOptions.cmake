# Warning, floating-point and sanitizer settings.
#
# Sanitizer flags are applied directory-wide (to every target, including
# fetched dependencies such as GoogleTest), because mixing instrumented and
# uninstrumented standard-library containers fails to link with MSVC and gives
# false positives with GCC/Clang. Everything else is applied per target with
# mddsp_target_options(<target>).

string(TOLOWER "${MDDSP_SANITIZE}" _mddsp_sanitize)
if(_mddsp_sanitize STREQUAL "thread")
    if(MSVC)
        message(FATAL_ERROR "MDDSP_SANITIZE=thread needs GCC or Clang (MSVC has no ThreadSanitizer)")
    endif()
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
elseif(_mddsp_sanitize MATCHES "^(on|address|1|true|yes)$")
    if(MSVC)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/fsanitize=address> $<$<COMPILE_LANGUAGE:CXX>:/Zi>)
        add_link_options(/INCREMENTAL:NO /DEBUG)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
        add_link_options(-fsanitize=address,undefined)
    endif()
elseif(_mddsp_sanitize STREQUAL "undefined")
    # UndefinedBehaviorSanitizer alone. MinGW ships no UBSan runtime, so there
    # undefined behaviour traps (the test process stops at the faulting
    # instruction) instead of printing a diagnostic (Phase 9.5).
    if(MSVC)
        message(FATAL_ERROR "MDDSP_SANITIZE=undefined needs GCC or Clang (MSVC has no UBSan)")
    endif()
    add_compile_options(-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    if(MINGW)
        add_compile_options(-fsanitize-trap=undefined)
    else()
        add_link_options(-fsanitize=undefined)
    endif()
elseif(NOT _mddsp_sanitize MATCHES "^(off|0|false|no|)$")
    message(FATAL_ERROR "MDDSP_SANITIZE must be OFF, ON/address, undefined or thread, got '${MDDSP_SANITIZE}'")
endif()

# Floating-point model (ADR-0004, ADR-0012): results are bit-identical across
# kernels only if no compiler contracts a*b+c into an FMA, reassociates, or
# evaluates in extended precision. Configurations that cannot guarantee this
# are rejected here instead of silently producing different results.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.30)
    # Before VS 2022, /fp:precise allowed contractions when targeting AVX2.
    message(FATAL_ERROR "mdDSP needs MSVC 19.30 (Visual Studio 2022) or newer: older versions contract "
                        "a*b+c into FMA under /fp:precise")
endif()
foreach(flags_var CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_RELEASE CMAKE_CXX_FLAGS_RELWITHDEBINFO CMAKE_CXX_FLAGS_MINSIZEREL)
    if("${${flags_var}}" MATCHES "(-ffast-math|-Ofast|/fp:fast|-ffp-contract=fast|-fp-model=fast)")
        message(FATAL_ERROR "${flags_var} contains a fast-math option; mdDSP's bit-identity and error bounds "
                            "require IEEE semantics (docs/policy/api-stability.md)")
    endif()
endforeach()

function(mddsp_target_options target)
    target_compile_features(${target} PUBLIC cxx_std_20)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        # /fp:precise does not contract a*b+c into FMA since VS 2022 (checked
        # above); it is stated explicitly so the intent is visible.
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /utf-8 /fp:precise /Zc:__cplusplus>)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            # clang-cl maps /fp:precise to -ffp-contract=on (contraction allowed).
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/clang:-ffp-contract=off>)
        elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/Qfma->)
        endif()
        if(MDDSP_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/WX>)
        endif()
    else()
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:
            -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
            -ffp-contract=off>)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            # icpx defaults to a fast floating-point model.
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fp-model=precise>)
        endif()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(i[3-6]86|x86)$" OR
           (CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 4))
            # 32-bit x86: use SSE2 instead of x87 extended precision.
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-msse2 -mfpmath=sse>)
        endif()
        if(MDDSP_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
        endif()
    endif()
endfunction()
