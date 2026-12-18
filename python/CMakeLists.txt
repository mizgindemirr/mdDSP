find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 2.12 CONFIG REQUIRED)

pybind11_add_module(_mddsp bindings/module.cpp bindings/batch.cpp)
target_link_libraries(_mddsp PRIVATE mddsp)
mddsp_target_options(_mddsp)

if(SKBUILD)
    install(TARGETS _mddsp DESTINATION mddsp)
else()
    # Development layout: <build>/python/mddsp holds the package sources and
    # the extension, so tests run with PYTHONPATH=<build>/python.
    set(package_dir ${PROJECT_BINARY_DIR}/python/mddsp)
    set_target_properties(_mddsp PROPERTIES LIBRARY_OUTPUT_DIRECTORY "$<1:${package_dir}>")
    add_custom_target(mddsp_python_sources ALL
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/mddsp ${package_dir}
        COMMENT "Copying Python package sources")
endif()
