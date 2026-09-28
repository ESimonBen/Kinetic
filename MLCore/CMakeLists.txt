# MLCore CMakeLists
file(GLOB_RECURSE MLCORE_SOURCES CONFIGURE_DEPENDS
    src/*.cpp
)

file(GLOB_RECURSE MLCORE_HEADERS CONFIGURE_DEPENDS
    include/*.h
    include/*.inl
)

set(SIMD_AVX2_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/mlCore/simd/kernels_avx2.cpp")
set(SIMD_NEON_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/mlCore/simd/kernels_neon.cpp")

if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list (REMOVE_ITEM MLCORE_SOURCES ${SIMD_NEON_SOURCE})

    if (MSVC)
        set_source_files_properties(${SIMD_AVX2_SOURCE} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(${SIMD_AVX2_SOURCE} PROPERTIES COMPILE_OPTIONS "-mavx2;mfma")
    endif()
elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    list (REMOVE_ITEM MLCORE_SOURCES ${SIMD_AVX2_SOURCE})
else ()
    list (REMOVE_ITEM MLCORE_SOURCES ${SIMD_AVX2_SOURCE}${SIMD_NEON_SOURCE})
endif()

add_library(MLCore STATIC
    ${MLCORE_SOURCES}
    ${MLCORE_HEADERS}
)

target_compile_features(MLCore PUBLIC cxx_std_23)

target_include_directories(MLCore
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Mirror directory structure in Visual Studio
source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES
    ${MLCORE_SOURCES}
    ${MLCORE_HEADERS}
)