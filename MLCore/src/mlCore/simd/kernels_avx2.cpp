/// kernels_avx2.cpp
#include <cstddef>
#include <immintrin.h>
#include <mlCore/simd/kernelDetails.h>

#if defined (MLCORE_MSVC)
	#define RESTRICT __restrict
#elif defined (MLCORE_GCC) || defined (MLCORE_CLANG)
	#define RESTRICT __restrict__
#else
	#define RESTRICT
#endif

namespace MLCore::SIMD::Detail {
	/// <summary>
	/// Performs an element-wise addition of two float arrays and writes the result into the output array using AVX2 vectorized operations for performance.
	/// </summary>
	/// <param name="a">Pointer to the first input array of floats. Must point to at least n elements. Marked RESTRICT: must not alias b or out.</param>
	/// <param name="b">Pointer to the second input array of floats. Must point to at least n elements. Marked RESTRICT: must not alias a or out.</param>
	/// <param name="out">Pointer to the output array of floats where the element-wise sums are stored. Must point to at least n elements and must not alias a or b.</param>
	/// <param name="n">The number of elements to process from each array.</param>
	void AddAVX2(const float* a, const float* b, float* out, size_t n) {
		const float* RESTRICT restrictA = a;
		const float* RESTRICT restrictB = b;
		float* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256 a1 = _mm256_loadu_ps(&a[i]);
			__m256 a2 = _mm256_loadu_ps(&a[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&a[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&a[i + 24]);

			__m256 b1 = _mm256_loadu_ps(&b[i]);
			__m256 b2 = _mm256_loadu_ps(&b[i + 8]);
			__m256 b3 = _mm256_loadu_ps(&b[i + 16]);
			__m256 b4 = _mm256_loadu_ps(&b[i + 24]);

			_mm256_storeu_ps(&out[i], _mm256_add_ps(a1, b1));
			_mm256_storeu_ps(&out[i + 8], _mm256_add_ps(a2, b2));
			_mm256_storeu_ps(&out[i + 16], _mm256_add_ps(a3, b3));
			_mm256_storeu_ps(&out[i + 24], _mm256_add_ps(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&a[i]);
			__m256 vectorB = _mm256_loadu_ps(&b[i]);

			__m256 vectorOut = _mm256_add_ps(vectorA, vectorB);

			_mm256_storeu_ps(&out[i], vectorOut);
		}

		for (; i < n; ++i) {
			out[i] = a[i] + b[i];
		}
	}

	/// <summary>
	/// Performs element-wise subtraction of two float arrays (out[i] = a[i] - b[i]) using AVX2 vectorized operations, with scalar fallback for remaining elements.
	/// </summary>
	/// <param name="a">Pointer to the first input array of floats. Must point to at least n elements and is treated as non-aliased (RESTRICT).</param>
	/// <param name="b">Pointer to the second input array of floats. Must point to at least n elements and is treated as non-aliased (RESTRICT).</param>
	/// <param name="out">Pointer to the output array of floats. Must have space for at least n elements. Treated as non-aliased (RESTRICT) and must not overlap with a or b.</param>
	/// <param name="n">Number of float elements to process.</param>
	void SubtractAVX2(const float* a, const float* b, float* out, size_t n) {
		const float* RESTRICT restrictA = a;
		const float* RESTRICT restrictB = b;
		float* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256 a1 = _mm256_loadu_ps(&a[i]);
			__m256 a2 = _mm256_loadu_ps(&a[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&a[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&a[i + 24]);

			__m256 b1 = _mm256_loadu_ps(&b[i]);
			__m256 b2 = _mm256_loadu_ps(&b[i + 8]);
			__m256 b3 = _mm256_loadu_ps(&b[i + 16]);
			__m256 b4 = _mm256_loadu_ps(&b[i + 24]);

			_mm256_storeu_ps(&out[i], _mm256_sub_ps(a1, b1));
			_mm256_storeu_ps(&out[i + 8], _mm256_sub_ps(a2, b2));
			_mm256_storeu_ps(&out[i + 16], _mm256_sub_ps(a3, b3));
			_mm256_storeu_ps(&out[i + 24], _mm256_sub_ps(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&a[i]);
			__m256 vectorB = _mm256_loadu_ps(&b[i]);

			_mm256_storeu_ps(&out[i], _mm256_sub_ps(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			out[i] = a[i] - b[i];
		}
	}

	/// <summary>
	/// Performs element-wise multiplication of two float arrays and writes the results to an output array. The implementation uses AVX2 intrinsics for vectorized processing and falls back to a scalar loop for any remaining elements.
	/// </summary>
	/// <param name="a">Pointer to the first input float array (must point to at least n elements). Must not be null.</param>
	/// <param name="b">Pointer to the second input float array (must point to at least n elements). Must not be null.</param>
	/// <param name="out">Pointer to the output float array (must point to at least n elements) where results will be stored. Must not be null and, due to RESTRICT, must not alias (overlap) with a or b.</param>
	/// <param name="n">Number of elements to process from each array.</param>
	void MultiplyAVX2(const float* a, const float* b, float* out, size_t n) {
		const float* RESTRICT restrictA = a;
		const float* RESTRICT restrictB = b;
		float* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256 a1 = _mm256_loadu_ps(&a[i]);
			__m256 a2 = _mm256_loadu_ps(&a[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&a[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&a[i + 24]);

			__m256 b1 = _mm256_loadu_ps(&b[i]);
			__m256 b2 = _mm256_loadu_ps(&b[i + 8]);
			__m256 b3 = _mm256_loadu_ps(&b[i + 16]);
			__m256 b4 = _mm256_loadu_ps(&b[i + 24]);

			_mm256_storeu_ps(&out[i], _mm256_mul_ps(a1, b1));
			_mm256_storeu_ps(&out[i + 8], _mm256_mul_ps(a2, b2));
			_mm256_storeu_ps(&out[i + 16], _mm256_mul_ps(a3, b3));
			_mm256_storeu_ps(&out[i + 24], _mm256_mul_ps(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&a[i]);
			__m256 vectorB = _mm256_loadu_ps(&b[i]);

			_mm256_storeu_ps(&out[i], _mm256_mul_ps(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			out[i] = a[i] * b[i];
		}
	}

	/// <summary>
	/// Performs element-wise division of two float arrays, using AVX2 vector instructions for bulk processing and falling back to scalar division for remaining elements.
	/// </summary>
	/// <param name="a">Pointer to the numerator array of floats. Must point to at least n elements. Treated as RESTRICT (should not alias b or out).</param>
	/// <param name="b">Pointer to the denominator array of floats. Must point to at least n elements and contain no zero elements (to avoid division by zero). Treated as RESTRICT (should not alias a or out).</param>
	/// <param name="out">Pointer to the output array where the element-wise results will be stored. Must point to at least n elements. Treated as RESTRICT (should not alias a or b).</param>
	/// <param name="n">Number of elements to process from each array.</param>
	void DivideAVX2(const float* a, const float* b, float* out, size_t n) {
		const float* RESTRICT restrictA = a;
		const float* RESTRICT restrictB = b;
		float* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256 a1 = _mm256_loadu_ps(&a[i]);
			__m256 a2 = _mm256_loadu_ps(&a[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&a[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&a[i + 24]);

			__m256 b1 = _mm256_loadu_ps(&b[i]);
			__m256 b2 = _mm256_loadu_ps(&b[i + 8]);
			__m256 b3 = _mm256_loadu_ps(&b[i + 16]);
			__m256 b4 = _mm256_loadu_ps(&b[i + 24]);

			_mm256_storeu_ps(&out[i], _mm256_div_ps(a1, b1));
			_mm256_storeu_ps(&out[i + 8], _mm256_div_ps(a2, b2));
			_mm256_storeu_ps(&out[i + 16], _mm256_div_ps(a3, b3));
			_mm256_storeu_ps(&out[i + 24], _mm256_div_ps(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&a[i]);
			__m256 vectorB = _mm256_loadu_ps(&b[i]);

			_mm256_storeu_ps(&out[i], _mm256_div_ps(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			out[i] = a[i] / b[i];
		}
	}

	/// <summary>
	/// Performs element-wise addition of two double-precision arrays using AVX2 intrinsics and writes the results to an output array.
	/// </summary>
	/// <param name="a">Pointer to the first input array of doubles (read-only). Must point to at least n elements. Assumed non-aliased with b and out (RESTRICT).</param>
	/// <param name="b">Pointer to the second input array of doubles (read-only). Must point to at least n elements. Assumed non-aliased with a and out (RESTRICT).</param>
	/// <param name="out">Pointer to the output array where results are stored. Must point to at least n elements. Assumed non-aliased with a and b (RESTRICT).</param>
	/// <param name="n">Number of elements to process from each array. If zero, no elements are processed.</param>
	void AddAVX2(const double* a, const double* b, double* out, size_t n) {
		const double* RESTRICT restrictA = a;
		const double* RESTRICT restrictB = b;
		double* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256d a1 = _mm256_loadu_pd(&a[i]);
			__m256d a2 = _mm256_loadu_pd(&a[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&a[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&a[i + 12]);

			__m256d b1 = _mm256_loadu_pd(&b[i]);
			__m256d b2 = _mm256_loadu_pd(&b[i + 4]);
			__m256d b3 = _mm256_loadu_pd(&b[i + 8]);
			__m256d b4 = _mm256_loadu_pd(&b[i + 12]);

			_mm256_storeu_pd(&out[i], _mm256_add_pd(a1, b1));
			_mm256_storeu_pd(&out[i + 4], _mm256_add_pd(a2, b2));
			_mm256_storeu_pd(&out[i + 8], _mm256_add_pd(a3, b3));
			_mm256_storeu_pd(&out[i + 12], _mm256_add_pd(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&a[i]);
			__m256d vectorB = _mm256_loadu_pd(&b[i]);

			_mm256_storeu_pd(&out[i], _mm256_add_pd(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			out[i] = a[i] + b[i];
		}

	}

	/// <summary>
	/// Performs element-wise subtraction out[i] = a[i] - b[i] for n double-precision values using AVX2 vector instructions with a scalar fallback for remaining elements.
	/// </summary>
	/// <param name="a">Pointer to the first input array of doubles with at least n elements. Values read as a[i]. Marked RESTRICT: must not alias b or out.</param>
	/// <param name="b">Pointer to the second input array of doubles with at least n elements. Values read as b[i]. Marked RESTRICT: must not alias a or out.</param>
	/// <param name="out">Pointer to the output array of doubles with at least n elements. Results are written as out[i] = a[i] - b[i]. Marked RESTRICT: must not alias a or b.</param>
	/// <param name="n">Number of elements to process. If n is zero, no elements are processed.</param>
	void SubtractAVX2(const double* a, const double* b, double* out, size_t n) {
		const double* RESTRICT restrictA = a;
		const double* RESTRICT restrictB = b;
		double* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256d a1 = _mm256_loadu_pd(&a[i]);
			__m256d a2 = _mm256_loadu_pd(&a[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&a[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&a[i + 12]);

			__m256d b1 = _mm256_loadu_pd(&b[i]);
			__m256d b2 = _mm256_loadu_pd(&b[i + 4]);
			__m256d b3 = _mm256_loadu_pd(&b[i + 8]);
			__m256d b4 = _mm256_loadu_pd(&b[i + 12]);

			_mm256_storeu_pd(&out[i], _mm256_sub_pd(a1, b1));
			_mm256_storeu_pd(&out[i + 4], _mm256_sub_pd(a2, b2));
			_mm256_storeu_pd(&out[i + 8], _mm256_sub_pd(a3, b3));
			_mm256_storeu_pd(&out[i + 12], _mm256_sub_pd(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&a[i]);
			__m256d vectorB = _mm256_loadu_pd(&b[i]);

			_mm256_storeu_pd(&out[i], _mm256_sub_pd(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			out[i] = a[i] - b[i];
		}

	}

	/// <summary>
	/// Performs element-wise multiplication of two double arrays using AVX2 intrinsics and stores the results in the output array. The implementation processes large blocks with 256-bit vectors and handles remaining elements scalar-wise.
	/// </summary>
	/// <param name="a">Pointer to the first input array of doubles. Must point to at least n elements. Marked RESTRICT to indicate it does not alias b or out.</param>
	/// <param name="b">Pointer to the second input array of doubles. Must point to at least n elements. Marked RESTRICT to indicate it does not alias a or out.</param>
	/// <param name="out">Pointer to the output array where the element-wise products are written. Must point to at least n elements and must not alias a or b.</param>
	/// <param name="n">Number of elements to process from each array.</param>
	void MultiplyAVX2(const double* a, const double* b, double* out, size_t n) {
		const double* RESTRICT restrictA = a;
		const double* RESTRICT restrictB = b;
		double* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256d a1 = _mm256_loadu_pd(&a[i]);
			__m256d a2 = _mm256_loadu_pd(&a[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&a[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&a[i + 12]);

			__m256d b1 = _mm256_loadu_pd(&b[i]);
			__m256d b2 = _mm256_loadu_pd(&b[i + 4]);
			__m256d b3 = _mm256_loadu_pd(&b[i + 8]);
			__m256d b4 = _mm256_loadu_pd(&b[i + 12]);

			_mm256_storeu_pd(&out[i], _mm256_mul_pd(a1, b1));
			_mm256_storeu_pd(&out[i + 4], _mm256_mul_pd(a2, b2));
			_mm256_storeu_pd(&out[i + 8], _mm256_mul_pd(a3, b3));
			_mm256_storeu_pd(&out[i + 12], _mm256_add_pd(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&a[i]);
			__m256d vectorB = _mm256_loadu_pd(&b[i]);

			_mm256_storeu_pd(&out[i], _mm256_mul_pd(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			out[i] = a[i] * b[i];
		}
	}

	/// <summary>
	/// Performs element-wise division of two double-precision arrays using AVX2 vector instructions and writes the results to an output array.
	/// </summary>
	/// <param name="a">Pointer to the first input array (numerators). Must point to at least n elements. Marked RESTRICT: must not alias b or out.</param>
	/// <param name="b">Pointer to the second input array (denominators). Must point to at least n elements. Marked RESTRICT: must not alias a or out. Elements equal to zero produce IEEE floating-point results (Inf/NaN) or may raise exceptions depending on the floating-point environment.</param>
	/// <param name="out">Pointer to the output array where results (a[i] / b[i]) are stored. Must point to at least n elements. Marked RESTRICT: must not alias a or b.</param>
	/// <param name="n">Number of elements to process. The function computes results for indices 0 through n-1. If n is 0, the function does nothing.</param>
	void DivideAVX2(const double* a, const double* b, double* out, size_t n) {
		const double* RESTRICT restrictA = a;
		const double* RESTRICT restrictB = b;
		double* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 15) {
			__m256d a1 = _mm256_loadu_pd(&a[i]);
			__m256d a2 = _mm256_loadu_pd(&a[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&a[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&a[i + 12]);

			__m256d b1 = _mm256_loadu_pd(&b[i]);
			__m256d b2 = _mm256_loadu_pd(&b[i + 4]);
			__m256d b3 = _mm256_loadu_pd(&b[i + 8]);
			__m256d b4 = _mm256_loadu_pd(&b[i + 12]);

			_mm256_storeu_pd(&out[i], _mm256_div_pd(a1, b1));
			_mm256_storeu_pd(&out[i + 4], _mm256_div_pd(a2, b2));
			_mm256_storeu_pd(&out[i + 8], _mm256_div_pd(a3, b3));
			_mm256_storeu_pd(&out[i + 12], _mm256_div_pd(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&a[i]);
			__m256d vectorB = _mm256_loadu_pd(&b[i]);

			_mm256_storeu_pd(&out[i], _mm256_div_pd(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			out[i] = a[i] / b[i];
		}
	}
}
