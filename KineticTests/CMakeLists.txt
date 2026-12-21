# KineticTests CMakeLists
file(GLOB_RECURSE TEST_SOURCES CONFIGURE_DEPENDS
    *.h
    *.cpp
)

add_executable(KineticTests
    ${TEST_SOURCES}
)

target_link_libraries(KineticTests
    PRIVATE KineticCore
)

target_include_directories(KineticTests
    PRIVATE
        ${CMAKE_SOURCE_DIR}/external
)

add_test(
    NAME KineticTests
    COMMAND KineticTests
)

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR}
    FILES ${TEST_SOURCES}
)