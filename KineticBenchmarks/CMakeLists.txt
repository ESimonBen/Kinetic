# KineticBenchmarks CMakeLists
include(FetchContent)

# Prevent Google Benchmark from pulling in googletest
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1 # Choosing a specific tag, will update if needed
)

FetchContent_MakeAvailable(googlebenchmark)

file(GLOB_RECURSE KINETIC_BENCH_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)

add_executable(KineticBenchmarks ${KINETIC_BENCH_SOURCES})

target_link_libraries(KineticBenchmarks PRIVATE
    KineticCore
    benchmark::benchmark
)

target_compile_features(KineticBenchmarks PRIVATE cxx_std_23)

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR}
    FILES ${KINETIC_BENCH_SOURCES}
)