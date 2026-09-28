/// cpuFeatures.cpp
#include <atomic>
#include <mlCore/config.h>
#include <mlCore/simd/cpuFeatures.h>

#if defined (MLCORE_ARCH_X64)
	#if defined (MLCORE_GCC) || defined (MLCORE_CLANG)
		#include <cpuid.h>;
	#elif defined (MLCORE_MSVC)
		#include <intrin.h>
	#endif
#elif defined (MLCORE_ARCH_ARM64)
	#if defined (MLCORE_WINDOWS)
		#include <processthreadsapi.h>
	#elif defined (MLCORE_LINUX)
		#include <sys/auxv.h>
		#include <asm/hwcap.h>
	#endif
#endif

namespace MLCore::SIMD {
	namespace {
		constexpr int kAutoDetect = -1;
		std::atomic<int> g_ForcedLevel{ kAutoDetect };
	}
	
	Level DetectBestLevel() {
		#if defined (MLCORE_ARCH_X64)
			#if defined (MLCORE_GCC) || defined (MLCORE_CLANG)
				__builtin_cpu_init();
				if (__builtin_cpu_supports("avx2")) {
					return Level::AVX2;
				}
			#elif defined (MLCORE_MSVC)
				int info[4];
				__cpuidex(info, 7, 0);
				if (info[1] & (1 << 5)) {
					return Level::AVX2;
				}
			#endif
			return Level::Scalar;
		#elif defined (MLCORE_ARCH_ARM64)
			#if defined (MLCORE_WINDOWS)
				return IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE) ? Level::NEON : Level::Scalar;
			#elif defined (MLCORE_LINUX)
				return (getauxval(AT_HWCAP) & HWCAP_ASIMD) ? Level::NEON : Level::Scalar;
			#elif defined (MLCORE_MACOS)
				return Level::NEON;
			#endif
		#else
			return Level::Scalar;
		#endif
	}
	
	Level CurrentLevel() {
		int forced = g_ForcedLevel.load(std::memory_order_relaxed);
		
		if (forced != kAutoDetect) {
			return static_cast<Level>(forced);
		}

		static Level level = DetectBestLevel();
		return level;
	}
	
	void ForceLevel(Level level) {
		g_ForcedLevel.store(static_cast<int>(level), std::memory_order_relaxed);
	}
	
	void ResetLevel() {
		g_ForcedLevel.store(kAutoDetect, std::memory_order_relaxed);
	}
}
