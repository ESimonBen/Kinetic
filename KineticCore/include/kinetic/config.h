 /// config.h
#pragma once
#include <cstddef>

/// Configuration detection
#ifdef _DEBUG
	#define KINETIC_DEBUG
#endif /// _DEBUG

/// Architecture detection
#if defined (__x86_64__) || defined (_M_X64)
	#define KINETIC_ARCH_X64
#elif defined (__aarch64__) || defined (_M_ARM64)
	#define KINETIC_ARCH_ARM64
#endif

/// Platform detection
#if defined (_WIN32)
	#define KINETIC_WINDOWS
#elif defined (__linux__)
	#define KINETIC_LINUX
#elif defined (__APPLE__)
	#define KINETIC_MACOS
#endif

/// SIMD detection
#if defined (KINETIC_ARCH_X64) || defined (KINETIC_ARCH_ARM64)
	#define KINETIC_SIMD_AVAILABLE
#endif

/// Compiler detection
#if defined (__clang__)
	#define KINETIC_CLANG
#elif defined (__GNUC__)
	#define KINETIC_GCC
#elif defined (_MSC_VER)
	#define KINETIC_MSVC
#endif

/// SIMD Alignment (32 bytes)
inline constexpr size_t KINETIC_SIMD_ALIGNMENT = 32;