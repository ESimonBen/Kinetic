# KineticExample CMakeLists
set(KINETIC_EXAMPLE_SOURCES
    main.cpp
)

add_executable(KineticExample
    ${KINETIC_EXAMPLE_SOURCES}
)

target_link_libraries(KineticExample PRIVATE KineticCore)

target_compile_features(KineticExample PRIVATE cxx_std_23)

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES
    ${KINETIC_EXAMPLE_SOURCES}
)