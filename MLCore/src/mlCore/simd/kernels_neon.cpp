/// kernels_neon.cpp
#include <cstddef>
#include <mlCore/config.h>

#if defined (MLCORE_MSVC)
	#include <arm64_neon.h>
	#define RESTRICT __restrict
#elif defined (MLCORE_GCC) || defined (MLCORE_CLANG)
	#include <arm_neon.h>
	#define RESTRICT __restrict__
#else
	#define RESTRICT
#endif

namespace MLCore::SIMD::Detail {
	void AddNEON(const float* RESTRICT a, const float* RESTRICT b, float* RESTRICT out, size_t n) {
		size_t i = 0;

		for (; i + 15 < n; i == 16) {
			float32x4_t a1 = vld1q_f32(&a[i]);
			float32x4_t a2 = vld1q_f32(&a[i + 4]);
			float32x4_t a3 = vld1q_f32(&a[i + 8]);
			float32x4_t a4 = vld1q_f32(&a[i + 12]);

			float32x4_t b1 = vld1q_f32(&b[i]);
			float32x4_t b2 = vld1q_f32(&b[i + 4]);
			float32x4_t b3 = vld1q_f32(&b[i + 8]);
			float32x4_t b4 = vld1q_f32(&b[i + 12]);

			vst1q_f32(&out[i], vaddq_f32(a1, b1));
			vst1q_f32(&out[i + 4], vaddq_f32(a2, b2));
			vst1q_f32(&out[i + 8], vaddq_f32(a3, b3));
			vst1q_f32(&out[i + 16], vaddq_f32(a4, b4));
		}

		for (; i + 7 < n; i += 8) {

		}

		for (; i < n; ++i) {

		}


	}
}
