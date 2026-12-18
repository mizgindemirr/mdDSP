# External consumer of an installed mdDSP: checks that find_package(mdDSP)
# and the exported mdDSP::mddsp target work outside the source tree
# (Phase 9.5). Built by the `package` CI job; not part of the main build.
cmake_minimum_required(VERSION 3.21)
project(mddsp_consumer CXX)
find_package(mdDSP 0.9 REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE mdDSP::mddsp)
target_compile_features(consumer PRIVATE cxx_std_20)
