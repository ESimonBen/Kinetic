/// kernelDetails.h
#pragma once
#include <cstddef>
#include <mlCore/config.h>

namespace MLCore::SIMD::Detail {
	void AddScalar(const float* a, const float* b, float* out, size_t n);
	void SubtractScalar(const float* a, const float* b, float* out, size_t n);
	void MultiplyScalar(const float* a, const float* b, float* out, size_t n);
	void DivideScalar(const float* a, const float* b, float* out, size_t n);

#if defined (MLCORE_ARCH_X64)
	void AddAVX2(const float* a, const float* b, float* out, size_t n);
	void SubtractAVX2(const float* a, const float* b, float* out, size_t n);
	void MultiplyAVX2(const float* a, const float* b, float* out, size_t n);
	void DivideAVX2(const float* a, const float* b, float* out, size_t n);
#endif

#if defined (MLCORE_ARCH_ARM64)
	void AddNEON(const float* a, const float* b, float* out, size_t n);
	void SubtractNEON(const float* a, const float* b, float* out, size_t n);
	void MultiplyNEON(const float* a, const float* b, float* out, size_t n);
	void DivideNEON(const float* a, const float* b, float* out, size_t n);
#endif

	void AddScalar(const double* a, const double* b, double* out, size_t n);
	void SubtractScalar(const double* a, const double* b, double* out, size_t n);
	void MultiplyScalar(const double* a, const double* b, double* out, size_t n);
	void DivideScalar(const double* a, const double* b, double* out, size_t n);

#if defined (MLCORE_ARCH_X64)
	void AddAVX2(const double* a, const double* b, double* out, size_t n);
	void SubtractAVX2(const double* a, const double* b, double* out, size_t n);
	void MultiplyAVX2(const double* a, const double* b, double* out, size_t n);
	void DivideAVX2(const double* a, const double* b, double* out, size_t n);
#endif

#if defined (MLCORE_ARCH_ARM64)
	void AddNEON(const double* a, const double* b, double* out, size_t n);
	void SubtractNEON(const double* a, const double* b, double* out, size_t n);
	void MultiplyNEON(const double* a, const double* b, double* out, size_t n);
	void DivideNEON(const double* a, const double* b, double* out, size_t n);
#endif
}