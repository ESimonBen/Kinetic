/// kernelDetails.h
#pragma once
#include <cstddef>
#include <kinetic/config.h>

namespace Kinetic::SIMD::Detail {
	void AddScalar(const float* a, const float* b, float* out, size_t n);
	void SubtractScalar(const float* a, const float* b, float* out, size_t n);
	void MultiplyScalar(const float* a, const float* b, float* out, size_t n);
	void DivideScalar(const float* a, const float* b, float* out, size_t n);
	void PowerScalar(const float* a, float power, float* out, size_t n);
	void ExpScalar(const float* a, float* b, size_t n);
	void LogScalar(const float* a, float* out, size_t n);
	void FillScalar(float* a, float val, size_t n);

#if defined (KINETIC_ARCH_X64)
	void AddAVX2(const float* a, const float* b, float* out, size_t n);
	void SubtractAVX2(const float* a, const float* b, float* out, size_t n);
	void MultiplyAVX2(const float* a, const float* b, float* out, size_t n);
	void DivideAVX2(const float* a, const float* b, float* out, size_t n);
	void PowerAVX2(const float* a, float power, float* out, size_t n);
	void ExpAVX2(const float* a, float* out, size_t n);
	void LogAVX2(const float* a, float* out, size_t n);
	void FillAVX2(float* a, float val, size_t n);
#endif

#if defined (KINETIC_ARCH_ARM64)
	void AddNEON(const float* a, const float* b, float* out, size_t n);
	void SubtractNEON(const float* a, const float* b, float* out, size_t n);
	void MultiplyNEON(const float* a, const float* b, float* out, size_t n);
	void DivideNEON(const float* a, const float* b, float* out, size_t n);
	void PowerNEON(const float* a, float power, float* out, size_t n);
	void ExpNEON(const float* a, float* b, size_t n);
	void LogNEON(const float* a, float* out, size_t n);
	void FillNEON(float* a, float val, size_t n);
#endif

	void AddScalar(const double* a, const double* b, double* out, size_t n);
	void SubtractScalar(const double* a, const double* b, double* out, size_t n);
	void MultiplyScalar(const double* a, const double* b, double* out, size_t n);
	void DivideScalar(const double* a, const double* b, double* out, size_t n);
	void PowerScalar(const double* a, double power, double* out, size_t n);
	void ExpScalar(const double* a, double* b, size_t n);
	void LogScalar(const double* a, double* out, size_t n);
	void FillScalar(double* a, double val, size_t n);

#if defined (KINETIC_ARCH_X64)
	void AddAVX2(const double* a, const double* b, double* out, size_t n);
	void SubtractAVX2(const double* a, const double* b, double* out, size_t n);
	void MultiplyAVX2(const double* a, const double* b, double* out, size_t n);
	void DivideAVX2(const double* a, const double* b, double* out, size_t n);
	void PowerAVX2(const double* a, double power, double* out, size_t n);
	void ExpAVX2(const double* a, double* b, size_t n);
	void LogAVX2(const double* a, double* out, size_t n);
	void FillAVX2(double* a, double val, size_t n);
#endif

#if defined (KINETIC_ARCH_ARM64)
	void AddNEON(const double* a, const double* b, double* out, size_t n);
	void SubtractNEON(const double* a, const double* b, double* out, size_t n);
	void MultiplyNEON(const double* a, const double* b, double* out, size_t n);
	void DivideNEON(const double* a, const double* b, double* out, size_t n);
	void PowerNEON(const double* a, double power, double* out, size_t n);
	void ExpNEON(const double* a, double* b, size_t n);
	void LogNEON(const double* a, double* out, size_t n);
	void FillNEON(double* a, double val, size_t n);
#endif

	void AddScalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void SubtractScalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void MultiplyScalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void DivideScalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void PowerScalar(const int32_t* a, int32_t power, int32_t* out, size_t n);
	void ExpScalar(const int32_t* a, int32_t* b, size_t n);
	void LogScalar(const int32_t* a, int32_t* out, size_t n);
	void FillScalar(int32_t* a, int32_t val, size_t n);

#if defined (KINETIC_ARCH_X64)
	void AddAVX2(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void SubtractAVX2(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void MultiplyAVX2(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void DivideAVX2(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void PowerAVX2(const int32_t* a, int32_t power, int32_t* out, size_t n);
	void ExpAVX2(const int32_t* a, int32_t* b, size_t n);
	void LogAVX2(const int32_t* a, int32_t* out, size_t n);
	void FillAVX2(int32_t* a, int32_t val, size_t n);
#endif

#if defined (KINETIC_ARCH_ARM64)
	void AddNEON(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void SubtractNEON(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void MultiplyNEON(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void DivideNEON(const int32_t* a, const int32_t* b, int32_t* out, size_t n);
	void PowerNEON(const int32_t* a, int32_t power, int32_t* out, size_t n);
	void ExpNEON(const int32_t* a, int32_t* b, size_t n);
	void LogNEON(const int32_t* a, int32_t* out, size_t n);
	void FillNEON(int32_t* a, int32_t val, size_t n);
#endif

	void AddScalar(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void SubtractScalar(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void MultiplyScalar(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void DivideScalar(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void PowerScalar(const int64_t* a, int64_t power, int64_t* out, size_t n);
	void ExpScalar(const int64_t* a, int64_t* b, size_t n);
	void LogScalar(const int64_t* a, int64_t* out, size_t n);
	void FillScalar(int64_t* a, int64_t val, size_t n);

#if defined (KINETIC_ARCH_X64)
	void AddAVX2(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void SubtractAVX2(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void MultiplyAVX2(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void DivideAVX2(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void PowerAVX2(const int64_t* a, int64_t power, int64_t* out, size_t n);
	void ExpAVX2(const int64_t* a, int64_t* b, size_t n);
	void LogAVX2(const int64_t* a, int64_t* out, size_t n);
	void FillAVX2(int64_t* a, int64_t val, size_t n);
#endif

#if defined (KINETIC_ARCH_ARM64)
	void AddNEON(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void SubtractNEON(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void MultiplyNEON(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void DivideNEON(const int64_t* a, const int64_t* b, int64_t* out, size_t n);
	void PowerNEON(const int64_t* a, int64_t power, int64_t* out, size_t n);
	void ExpNEON(const int64_t* a, int64_t* b, size_t n);
	void LogNEON(const int64_t* a, int64_t* out, size_t n);
	void FillNEON(int64_t* a, int64_t val, size_t n);
#endif
}