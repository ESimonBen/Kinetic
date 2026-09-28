 /// config.h
#pragma once

/// Configuration detection
#ifdef _DEBUG
	#define MLCORE_DEBUG
#endif /// _DEBUG

/// Architecture detection
#if defined (__x86_64__) || defined (_M_X64)
	#define MLCORE_ARCH_X64
#elif defined (__aarch64__) || defined (_M_ARM64)
	#define MLCORE_ARCH_ARM64
#endif

/// Platform detection
#if defined (_WIN32)
	#define MLCORE_WINDOWS
#elif defined (__linux__)
	#define MLCORE_LINUX
#elif defined (__APPLE__)
	#define MLCORE_MACOS
#endif

/// SIMD detection
#if defined (MLCORE_ARCH_X64) || defined (MLCORE_ARCH_ARM64)
	#define MLCORE_SIMD_AVAILABLE
#endif

/// Compiler detection
#if defined (__clang__)
	#define MLCORE_CLANG
#elif defined (__GNUC__)
	#define MLCORE_GCC
#elif defined (_MSC_VER)
	#define MLCORE_MSVC
#endif

/// SIMD Alignment (32 bytes)
inline constexpr size_t MLCORE_SIMD_ALIGNMENT = 32;