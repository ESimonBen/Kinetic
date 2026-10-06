/// kernels_avx2.cpp
#include <cstdint>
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
	/// Multiplies corresponding 64-bit integers in two __m256i vectors and returns the lower 64 bits of each product (i.e., each product modulo 2^64).
	/// </summary>
	/// <param name="a">Input vector containing packed 64-bit integers (four 64-bit lanes).</param>
	/// <param name="b">Input vector containing packed 64-bit integers (four 64-bit lanes).</param>
	/// <returns>__m256i vector with the low 64 bits of the element-wise products of a and b (high overflow bits are discarded).</returns>
	inline __m256i _mm256_mul_epi64_avx2(__m256i a, __m256i b) {
		__m256i lowBits = _mm256_mul_epu32(a, b);

		__m256i aHigh = _mm256_srli_epi64(a, 32);
		__m256i bHigh = _mm256_srli_epi64(b, 32);

		__m256i cross1 = _mm256_mul_epu32(a, bHigh);
		__m256i cross2 = _mm256_mul_epu32(aHigh, b);

		__m256i crossSum = _mm256_add_epi64(cross1, cross2);
		__m256i crossShifted = _mm256_slli_epi64(crossSum, 32);

		return _mm256_add_epi64(lowBits, crossShifted);
	}

	/// <summary>
	/// Performs element-wise division of packed signed 64-bit integers in two __m256i vectors and returns a __m256i vector of quotients. The implementation extracts lanes to temporaries, does scalar 64-bit divisions, and reloads the results into a vector.
	/// </summary>
	/// <param name="a">A __m256i vector containing four signed 64-bit integers (numerators).</param>
	/// <param name="b">A __m256i vector containing four signed 64-bit integers (denominators).</param>
	/// <returns>A __m256i vector whose 64-bit lanes are the results of a[i] / b[i] for i = 0..3. Division uses signed integer semantics (truncation toward zero). Division by zero or signed overflow (for example INT64_MIN / -1) is undefined behavior. Note: AVX2 has no integer divide instruction, so this routine performs scalar divides via temporaries and memory loads/stores.</returns>
	inline __m256i _mm256_div_epi64_avx2(__m256i a, __m256i b) {
		alignas(32) int64_t arrayA[4];
		alignas(32) int64_t arrayB[4];
		alignas(32) int64_t arrayOut[4];

		_mm256_storeu_si256((__m256i*)arrayA, a);
		_mm256_storeu_si256((__m256i*)arrayB, b);

		arrayOut[0] = arrayA[0] / arrayB[0];
		arrayOut[1] = arrayA[1] / arrayB[1];
		arrayOut[2] = arrayA[2] / arrayB[2];
		arrayOut[3] = arrayA[3] / arrayB[3];

		return _mm256_loadu_si256((const __m256i*)arrayOut);
	}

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
			__m256 a1 = _mm256_loadu_ps(&restrictA[i]);
			__m256 a2 = _mm256_loadu_ps(&restrictA[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&restrictA[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&restrictA[i + 24]);

			__m256 b1 = _mm256_loadu_ps(&restrictB[i]);
			__m256 b2 = _mm256_loadu_ps(&restrictB[i + 8]);
			__m256 b3 = _mm256_loadu_ps(&restrictB[i + 16]);
			__m256 b4 = _mm256_loadu_ps(&restrictB[i + 24]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_add_ps(a1, b1));
			_mm256_storeu_ps(&restrictOut[i + 8], _mm256_add_ps(a2, b2));
			_mm256_storeu_ps(&restrictOut[i + 16], _mm256_add_ps(a3, b3));
			_mm256_storeu_ps(&restrictOut[i + 24], _mm256_add_ps(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&restrictA[i]);
			__m256 vectorB = _mm256_loadu_ps(&restrictB[i]);

			__m256 vectorOut = _mm256_add_ps(vectorA, vectorB);

			_mm256_storeu_ps(&restrictOut[i], vectorOut);
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] + restrictB[i];;
		}
	}

	/// <summary>
	/// Performs element-wise subtraction of two float arrays (restrictOut[i] = restrictA[i] - restrictB[i];) using AVX2 vectorized operations, with scalar fallback for remaining elements.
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
			__m256 a1 = _mm256_loadu_ps(&restrictA[i]);
			__m256 a2 = _mm256_loadu_ps(&restrictA[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&restrictA[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&restrictA[i + 24]);

			__m256 b1 = _mm256_loadu_ps(&restrictB[i]);
			__m256 b2 = _mm256_loadu_ps(&restrictB[i + 8]);
			__m256 b3 = _mm256_loadu_ps(&restrictB[i + 16]);
			__m256 b4 = _mm256_loadu_ps(&restrictB[i + 24]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_sub_ps(a1, b1));
			_mm256_storeu_ps(&restrictOut[i + 8], _mm256_sub_ps(a2, b2));
			_mm256_storeu_ps(&restrictOut[i + 16], _mm256_sub_ps(a3, b3));
			_mm256_storeu_ps(&restrictOut[i + 24], _mm256_sub_ps(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&restrictA[i]);
			__m256 vectorB = _mm256_loadu_ps(&restrictB[i]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_sub_ps(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] - restrictB[i];;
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
			__m256 a1 = _mm256_loadu_ps(&restrictA[i]);
			__m256 a2 = _mm256_loadu_ps(&restrictA[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&restrictA[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&restrictA[i + 24]);

			__m256 b1 = _mm256_loadu_ps(&restrictB[i]);
			__m256 b2 = _mm256_loadu_ps(&restrictB[i + 8]);
			__m256 b3 = _mm256_loadu_ps(&restrictB[i + 16]);
			__m256 b4 = _mm256_loadu_ps(&restrictB[i + 24]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_mul_ps(a1, b1));
			_mm256_storeu_ps(&restrictOut[i + 8], _mm256_mul_ps(a2, b2));
			_mm256_storeu_ps(&restrictOut[i + 16], _mm256_mul_ps(a3, b3));
			_mm256_storeu_ps(&restrictOut[i + 24], _mm256_mul_ps(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&restrictA[i]);
			__m256 vectorB = _mm256_loadu_ps(&restrictB[i]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_mul_ps(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] * restrictB[i];;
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
			__m256 a1 = _mm256_loadu_ps(&restrictA[i]);
			__m256 a2 = _mm256_loadu_ps(&restrictA[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&restrictA[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&restrictA[i + 24]);

			__m256 b1 = _mm256_loadu_ps(&restrictB[i]);
			__m256 b2 = _mm256_loadu_ps(&restrictB[i + 8]);
			__m256 b3 = _mm256_loadu_ps(&restrictB[i + 16]);
			__m256 b4 = _mm256_loadu_ps(&restrictB[i + 24]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_div_ps(a1, b1));
			_mm256_storeu_ps(&restrictOut[i + 8], _mm256_div_ps(a2, b2));
			_mm256_storeu_ps(&restrictOut[i + 16], _mm256_div_ps(a3, b3));
			_mm256_storeu_ps(&restrictOut[i + 24], _mm256_div_ps(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&restrictA[i]);
			__m256 vectorB = _mm256_loadu_ps(&restrictB[i]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_div_ps(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] / restrictB[i];;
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
			__m256d a1 = _mm256_loadu_pd(&restrictA[i]);
			__m256d a2 = _mm256_loadu_pd(&restrictA[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&restrictA[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&restrictA[i + 12]);

			__m256d b1 = _mm256_loadu_pd(&restrictB[i]);
			__m256d b2 = _mm256_loadu_pd(&restrictB[i + 4]);
			__m256d b3 = _mm256_loadu_pd(&restrictB[i + 8]);
			__m256d b4 = _mm256_loadu_pd(&restrictB[i + 12]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_add_pd(a1, b1));
			_mm256_storeu_pd(&restrictOut[i + 4], _mm256_add_pd(a2, b2));
			_mm256_storeu_pd(&restrictOut[i + 8], _mm256_add_pd(a3, b3));
			_mm256_storeu_pd(&restrictOut[i + 12], _mm256_add_pd(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&restrictA[i]);
			__m256d vectorB = _mm256_loadu_pd(&restrictB[i]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_add_pd(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] + restrictB[i];;
		}

	}

	/// <summary>
	/// Performs element-wise subtraction restrictOut[i] = restrictA[i] - restrictB[i]; for n double-precision values using AVX2 vector instructions with a scalar fallback for remaining elements.
	/// </summary>
	/// <param name="a">Pointer to the first input array of doubles with at least n elements. Values read as a[i]. Marked RESTRICT: must not alias b or out.</param>
	/// <param name="b">Pointer to the second input array of doubles with at least n elements. Values read as b[i]. Marked RESTRICT: must not alias a or out.</param>
	/// <param name="out">Pointer to the output array of doubles with at least n elements. Results are written as restrictOut[i] = restrictA[i] - restrictB[i];. Marked RESTRICT: must not alias a or b.</param>
	/// <param name="n">Number of elements to process. If n is zero, no elements are processed.</param>
	void SubtractAVX2(const double* a, const double* b, double* out, size_t n) {
		const double* RESTRICT restrictA = a;
		const double* RESTRICT restrictB = b;
		double* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256d a1 = _mm256_loadu_pd(&restrictA[i]);
			__m256d a2 = _mm256_loadu_pd(&restrictA[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&restrictA[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&restrictA[i + 12]);

			__m256d b1 = _mm256_loadu_pd(&restrictB[i]);
			__m256d b2 = _mm256_loadu_pd(&restrictB[i + 4]);
			__m256d b3 = _mm256_loadu_pd(&restrictB[i + 8]);
			__m256d b4 = _mm256_loadu_pd(&restrictB[i + 12]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_sub_pd(a1, b1));
			_mm256_storeu_pd(&restrictOut[i + 4], _mm256_sub_pd(a2, b2));
			_mm256_storeu_pd(&restrictOut[i + 8], _mm256_sub_pd(a3, b3));
			_mm256_storeu_pd(&restrictOut[i + 12], _mm256_sub_pd(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&restrictA[i]);
			__m256d vectorB = _mm256_loadu_pd(&restrictB[i]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_sub_pd(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] - restrictB[i];;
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
			__m256d a1 = _mm256_loadu_pd(&restrictA[i]);
			__m256d a2 = _mm256_loadu_pd(&restrictA[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&restrictA[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&restrictA[i + 12]);

			__m256d b1 = _mm256_loadu_pd(&restrictB[i]);
			__m256d b2 = _mm256_loadu_pd(&restrictB[i + 4]);
			__m256d b3 = _mm256_loadu_pd(&restrictB[i + 8]);
			__m256d b4 = _mm256_loadu_pd(&restrictB[i + 12]);


			_mm256_storeu_pd(&restrictOut[i], _mm256_mul_pd(a1, b1));
			_mm256_storeu_pd(&restrictOut[i + 4], _mm256_mul_pd(a2, b2));
			_mm256_storeu_pd(&restrictOut[i + 8], _mm256_mul_pd(a3, b3));
			_mm256_storeu_pd(&restrictOut[i + 12], _mm256_mul_pd(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&restrictA[i]);
			__m256d vectorB = _mm256_loadu_pd(&restrictB[i]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_mul_pd(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] * restrictB[i];;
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
			__m256d a1 = _mm256_loadu_pd(&restrictA[i]);
			__m256d a2 = _mm256_loadu_pd(&restrictA[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&restrictA[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&restrictA[i + 12]);

			__m256d b1 = _mm256_loadu_pd(&restrictB[i]);
			__m256d b2 = _mm256_loadu_pd(&restrictB[i + 4]);
			__m256d b3 = _mm256_loadu_pd(&restrictB[i + 8]);
			__m256d b4 = _mm256_loadu_pd(&restrictB[i + 12]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_div_pd(a1, b1));
			_mm256_storeu_pd(&restrictOut[i + 4], _mm256_div_pd(a2, b2));
			_mm256_storeu_pd(&restrictOut[i + 8], _mm256_div_pd(a3, b3));
			_mm256_storeu_pd(&restrictOut[i + 12], _mm256_div_pd(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&restrictA[i]);
			__m256d vectorB = _mm256_loadu_pd(&restrictB[i]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_div_pd(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] / restrictB[i];;
		}
	}

	/// <summary>
	/// Performs element-wise addition of two int arrays using AVX2 intrinsics and writes the results to an output array.
	/// </summary>
	/// <param name="a">Pointer to the first input array of ints. Must point to at least n elements. Treated as non-aliasing (restricted) within the function.</param>
	/// <param name="b">Pointer to the second input array of ints. Must point to at least n elements. Treated as non-aliasing (restricted) within the function.</param>
	/// <param name="out">Pointer to the output array where the element-wise sums are written. Must have space for at least n ints. Treated as non-aliasing (restricted) within the function.</param>
	/// <param name="n">The number of elements to process from each array.</param>
	void AddAVX2(const int32_t* a, const int32_t* b, int32_t* out, size_t n) {
		const int32_t* RESTRICT restrictA = a;
		const int32_t* RESTRICT restrictB = b;
		int32_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 8]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 16]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 24]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*)&restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 8]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 16]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 24]);

			_mm256_storeu_si256((__m256i*) & restrictOut[i], _mm256_add_epi32(a1, b1));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 8], _mm256_add_epi32(a2, b2));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 16], _mm256_add_epi32(a3, b3));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 24], _mm256_add_epi32(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*)&restrictB[i]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_add_epi32(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] + restrictB[i];
		}
	}

	/// <summary>
	/// Performs element-wise subtraction of two int arrays (out[i] = a[i] - b[i]) using AVX2 intrinsics. The function processes elements in 32- and 8-element AVX2 chunks and handles any remaining elements with scalar code.
	/// </summary>
	/// <param name="a">Pointer to the first input array of int values. Must point to at least n elements and must not alias b or out (restrict semantics).</param>
	/// <param name="b">Pointer to the second input array of int values. Must point to at least n elements and must not alias a or out (restrict semantics).</param>
	/// <param name="out">Pointer to the output array where results are written. Must point to at least n elements and must not alias a or b (restrict semantics).</param>
	/// <param name="n">Number of elements to process from each input array.</param>
	void SubtractAVX2(const int32_t* a, const int32_t* b, int32_t* out, size_t n) {
		const int32_t* RESTRICT restrictA = a;
		const int32_t* RESTRICT restrictB = b;
		int32_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 8]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 16]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 24]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*)&restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 8]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 16]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 24]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_sub_epi32(a1, b1));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_sub_epi32(a2, b2));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 16], _mm256_sub_epi32(a3, b3));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 24], _mm256_sub_epi32(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*)&restrictB[i]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_sub_epi32(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] - restrictB[i];
		}
	}

	/// <summary>
	/// Performs element-wise multiplication of two int arrays and writes the results into an output array. The implementation uses AVX2 vector instructions for bulk processing and falls back to scalar code for leftover elements.
	/// </summary>
	/// <param name="a">Pointer to the first input array of int values. Must point to at least n elements.</param>
	/// <param name="b">Pointer to the second input array of int values. Must point to at least n elements.</param>
	/// <param name="out">Pointer to the output array where results will be written. Must point to at least n elements. The code treats these pointers as restrict-qualified (should not alias) for correct and optimal behavior.</param>
	/// <param name="n">Number of elements to process. The function reads the first n elements from a and b and writes n elements to out.</param>
	void MultiplyAVX2(const int32_t* a, const int32_t* b, int32_t* out, size_t n) {
		const int32_t* RESTRICT restrictA = a;
		const int32_t* RESTRICT restrictB = b;
		int32_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 8]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 16]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 24]);
			
			__m256i b1 = _mm256_loadu_si256((const __m256i*)&restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 8]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 16]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 24]);

			_mm256_storeu_si256((__m256i*) & restrictOut[i], _mm256_mul_epi32(a1, b1));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 8], _mm256_mul_epi32(a2, b2));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 16], _mm256_mul_epi32(a3, b3));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 24], _mm256_mul_epi32(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*)&restrictB[i]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_mul_epi32(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] * restrictB[i];
		}
	}

	/// <summary>
	/// Performs element-wise integer division of two arrays using AVX2 intrinsics. The function vectorizes the operation in blocks (32 and 8 elements) and falls back to scalar division for any remaining elements.
	/// </summary>
	/// <param name="a">Pointer to the dividend array of int values. Must point to at least n elements.</param>
	/// <param name="b">Pointer to the divisor array of int values. Must point to at least n elements. Must not contain zero for any of the first n elements (division by zero is undefined).</param>
	/// <param name="out">Pointer to the output array of int values where results are stored. Must point to at least n elements.</param>
	/// <param name="n">Number of elements to process from each array.</param>
	void DivideAVX2(const int32_t* a, const int32_t* b, int32_t* out, size_t n) {
		const int32_t* RESTRICT restrictA = a;
		const int32_t* RESTRICT restrictB = b;
		int32_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 8]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 16]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 24]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*)&restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 8]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 16]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 24]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_div_epi32(a1, b1));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_div_epi32(a2, b2));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 16], _mm256_div_epi32(a3, b3));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 24], _mm256_div_epi32(a4, b4));
		}

		for (; i + 7 < n; i += 8) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*)&restrictB[i]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_div_epi32(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] / restrictB[i];
		}
	}

	void AddAVX2(const int64_t* a, const int64_t* b, int64_t* out, size_t n) {
		const int64_t* RESTRICT restrictA = a;
		const int64_t* RESTRICT restrictB = b;
		int64_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*) & restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 4]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 4]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 12]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*) & restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 4]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 4]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 12]);

			_mm256_storeu_si256((__m256i*) & restrictOut[i], _mm256_add_epi64(a1, b1));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 8], _mm256_add_epi64(a2, b2));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 16], _mm256_add_epi64(a3, b3));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 24], _mm256_add_epi64(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*) & restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*) & restrictB[i]);

			_mm256_storeu_si256((__m256i*) & restrictOut[i], _mm256_add_epi64(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] + restrictB[i];
		}
	}

	void SubtractAVX2(const int64_t* a, const int64_t* b, int64_t* out, size_t n) {
		const int64_t* RESTRICT restrictA = a;
		const int64_t* RESTRICT restrictB = b;
		int64_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 4]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 4]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 12]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*)&restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 4]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 4]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 12]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_sub_epi64(a1, b1));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_sub_epi64(a2, b2));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 16], _mm256_sub_epi64(a3, b3));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 24], _mm256_sub_epi64(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*)&restrictB[i]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_sub_epi64(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] - restrictB[i];
		}
	}

	void MultiplyAVX2(const int64_t* a, const int64_t* b, int64_t* out, size_t n) {
		const int64_t* RESTRICT restrictA = a;
		const int64_t* RESTRICT restrictB = b;
		int64_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 4]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 4]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 12]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*)&restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 4]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 4]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 12]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_mul_epi64_avx2(a1, b1));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_mul_epi64_avx2(a2, b2));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 16], _mm256_mul_epi64_avx2(a3, b3));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 24], _mm256_mul_epi64_avx2(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*)&restrictB[i]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_mul_epi64_avx2(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] + restrictB[i];
		}
	}

	void DivideAVX2(const int64_t* a, const int64_t* b, int64_t* out, size_t n) {
		const int64_t* RESTRICT restrictA = a;
		const int64_t* RESTRICT restrictB = b;
		int64_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*) & restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 4]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 4]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 12]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*) & restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 4]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 4]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 12]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_div_epi64_avx2(a1, b1));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_div_epi64_avx2(a2, b2));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 16], _mm256_div_epi64_avx2(a3, b3));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 24], _mm256_div_epi64_avx2(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*)&restrictB[i]);

			_mm256_storeu_si256((__m256i*) & restrictOut[i], _mm256_div_epi64_avx2(vectorA, vectorB));
		}

		for (; i < n; ++i) {
			restrictOut[i] = restrictA[i] / restrictB[i];
		}
	}
}
