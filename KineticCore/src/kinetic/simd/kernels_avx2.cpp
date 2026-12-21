/// kernels_avx2.cpp
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <immintrin.h>
#include <kinetic/simd/kernelDetails.h>

#if defined (KINETIC_MSVC)
	#define RESTRICT __restrict
#elif defined (KINETIC_GCC) || defined (KINETIC_CLANG)
	#define RESTRICT __restrict__
#else
	#define RESTRICT
#endif

namespace Kinetic::SIMD::Detail {
	/// <summary>
	/// Multiplies corresponding 64-bit integers in two __m256i vectors and returns the lower 64 bits of each product (i.e., each product modulo 2^64).
	/// </summary>
	/// <param name="a">Input vector containing packed 64-bit integers (four 64-bit lanes).</param>
	/// <param name="b">Input vector containing packed 64-bit integers (four 64-bit lanes).</param>
	/// <returns>__m256i vector with the low 64 bits of the element-wise products of a and b (high overflow bits are discarded).</returns>
	__m256i _mm256_mullo_epi64_avx2(__m256i a, __m256i b) {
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
	__m256i _mm256_div_epi64_avx2(__m256i a, __m256i b) {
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
	/// Computes the element-wise exponential (e^x) for eight single-precision floats in an AVX2 __m256 vector using range reduction, a degree-5 polynomial approximation, and exponent scaling. Optimized for AVX2 with FMA; results are approximate.
	/// </summary>
	/// <param name="exp">Input __m256 vector containing eight single-precision floating-point exponents (x). Each lane is processed independently.</param>
	/// <returns>A __m256 vector where each lane contains an approximation of e^(input lane). Note: the implementation is performance-oriented and may not fully handle special values (NaN/Inf) or extreme inputs (overflow/underflow) exactly like the standard library expf.</returns>
	__m256 _mm256_exp_ps_avx2(__m256 exp) {
		/// Constants used in calculation
		__m256 inverseLn2 = _mm256_set1_ps(1.4426950408889634f);
		__m256 ln2High = _mm256_set1_ps(0.693145751953125f);
		__m256 ln2Low = _mm256_set1_ps(1.4286068203094172e-6f);

		/// Find integer k = round(exp / ln(2))
		__m256 k = _mm256_round_ps(_mm256_mul_ps(exp, inverseLn2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

		/// r = exp - k * ln(2)
		__m256 r = _mm256_sub_ps(exp, _mm256_mul_ps(k, ln2High));
		r = _mm256_sub_ps(r, _mm256_mul_ps(k, ln2Low));

		/// Polynomial evaluation (Taylor/Minimax for e^r on range [-0.35, 0.35])
		/// e^r ~= 1 + r + c2*r^2 + c3*r^3 + c4*r^4 + c5*r^5
		__m256 c5 = _mm256_set1_ps(0.0013790518f);
		__m256 c4 = _mm256_set1_ps(0.0083691401f);
		__m256 c3 = _mm256_set1_ps(0.041668873f);
		__m256 c2 = _mm256_set1_ps(0.166666524f);
		__m256 c1 = _mm256_set1_ps(0.500000000f);

		/// Horner's scheme using Fused Multiply-Add (FMA)
		__m256 p = _mm256_fmadd_ps(c5, r, c4);
		p = _mm256_fmadd_ps(p, r, c3);
		p = _mm256_fmadd_ps(p, r, c2);
		p = _mm256_fmadd_ps(p, r, c1);
		p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
		p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f)); /// p ~= e^r

		/// Scale by 2^k using bit-shifting on IEEE-754 exponents
		__m256i kInt = _mm256_cvtps_epi32(k);
		__m256i doubleKInt = _mm256_slli_epi32(_mm256_add_epi32(kInt, _mm256_set1_epi32(127)), 23);
		__m256 doubleK = _mm256_castsi256_ps(doubleKInt);

		return _mm256_mul_ps(p, doubleK); /// Result = e^r * 2^k
	}

	/// <summary>
	/// Computes an approximate element-wise exponential (e^z) for four double-precision values stored in an AVX2 __m256d vector using argument reduction, a polynomial approximation, and exponent scaling.
	/// </summary>
	/// <param name="z">Input __m256d vector containing four double-precision values for which to compute the exponential.</param>
	/// <returns>A __m256d vector with the element-wise exponential e^z for each lane. The result is an approximation produced by a polynomial and scaling method (requires AVX2/FMA) and may not precisely handle all special cases such as NaN, infinity, overflow, or underflow.</returns>
	__m256d _mm256_exp_pd_avx2(__m256d exp) {
		__m256d inverseLn2 = _mm256_set1_pd(1.4426950408889634);
		__m256d ln2High = _mm256_set1_pd(0.6931471805599453);
		__m256d ln2Low = _mm256_set1_pd(2.3190468138462996e-17);

		/// Argument Reduction
		__m256d kDouble = _mm256_round_pd(_mm256_mul_pd(exp, inverseLn2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
		__m256d r = _mm256_sub_pd(exp, _mm256_mul_pd(kDouble, ln2High));
		r = _mm256_sub_pd(r, _mm256_mul_pd(kDouble, ln2Low));

		/// High-precision Polynomial Evaluation for Doubles (Higher degree required)
		__m256d c3 = _mm256_set1_pd(0.16666666666666666);
		__m256d c2 = _mm256_set1_pd(0.5);

		__m256d p = _mm256_fmadd_pd(c3, r, c2);
		p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
		p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));

		/// Scale by 2^k (64-bit integers use a 52-bit mantissa shift)
		/// AVX2 lacks a direct 64-bit element shift by dynamic/vector amounts, so we use addition
		__m128i kInt = _mm256_cvtpd_epi32(kDouble); /// Converts 4 doubles to lower 4 lanes of an epi32

		/// Pad out to 64-bit integers manually or use a standard floating point math trick:
		/// Adding 2^52 + bias allows hardware to automatically structure the exponent bits
		__m256d twoK = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(kInt), 52));
		/// Note: To cleanly apply bias natively, we add the standard double representation fields
		return _mm256_mul_pd(p, _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(twoK), _mm256_set1_epi64x(0x3FF0000000000000))));
	}

	/// <summary>
	/// Computes the element-wise exponential (e^x) for eight packed 32-bit integers using AVX2: inputs are converted to single-precision floats, processed by a vector exp implementation, and converted back to integers.
	/// </summary>
	/// <param name="z_int">A __m256i holding eight packed 32-bit integer input values; each element is converted to float and fed to the vector exponential routine.</param>
	/// <returns>A __m256i with eight 32-bit integers, each equal to the result of converting exp((float)input) back to an integer. The float-to-int conversion uses _mm256_cvtps_epi32 and therefore follows its rounding behavior (dependent on the MXCSR rounding mode, commonly round-to-nearest).</returns>
	__m256i _mm256_exp_epi32_avx2(__m256i exp) {
		/// Convert 8 integers to 8 single-precision floats
		__m256 expFloat = _mm256_cvtepi32_ps(exp);

		/// Evaluate using the floating point pipeline
		__m256 resFloat = _mm256_exp_ps_avx2(expFloat);

		/// Convert back to 32-bit integers (truncating or rounding)
		return _mm256_cvtps_epi32(resFloat);
	}

	/// <summary>
	/// Computes the element-wise exponential (e^x) of four 64-bit integer lanes using AVX2 by converting inputs to double, evaluating the exponential in double precision, and converting the results back to 64-bit integers.
	/// </summary>
	/// <param name="exp">A __m256i vector containing four 64-bit integer input values (one value per lane).</param>
	/// <returns>A __m256i vector with four 64-bit integers holding the results of applying exp to each input lane. Each result is produced by converting the computed double to int64_t with a C-style cast (truncation toward zero). Overflow, NaN, or infinity cases are not specially handled.</returns>
	__m256i _mm256_exp_epi64_avx2(__m256i exp) {
		/// Note: AVX2 does not have a single instruction to convert 64-bit ints directly to 64-bit doubles.
		/// We can extract them, or use Clang/GCC auto-conversion vector builtins, or do an overlay trick:

		/// Standard low-overhead route: extract lanes or use standard vector casting loops
		/// For pure AVX2 assembly mimicking, we load/unpack into doubles:
		double system_buffer[4];
		_mm256_storeu_si256((__m256i*)system_buffer, exp); /// Temporary spill to vector stack

		__m256d expDouble = _mm256_set_pd(system_buffer[3], system_buffer[2], system_buffer[1], system_buffer[0]);

		/// Compute using double precision pipeline
		__m256d resDouble = _mm256_exp_pd_avx2(expDouble);

		/// Convert doubles back to 64-bit integers
		/// AVX2 lacks _mm256_cvttpd_epi64, which was introduced in AVX-512.
		/// So we store back to a buffer or truncate via scalar conversion helpers.
		_mm256_storeu_pd(system_buffer, resDouble);

		return _mm256_set_epi64x((int64_t)system_buffer[3], (int64_t)system_buffer[2], (int64_t)system_buffer[1], (int64_t)system_buffer[0]);
	}

	__m256 _mm256_log_ps_avx2(__m256 x) {
		/// Floating point bit-mask representations
		__m256i mantissaMask = _mm256_set1_epi32(0x007FFFFF);
		__m256i exponentMask = _mm256_set1_epi32(0x7F800000);
		__m256 one = _mm256_set1_ps(1.0f);
		__m256 ln2 = _mm256_set1_ps(0.69314718f);

		/// Extract exponent k using bit tricks
		__m256i xInt = _mm256_castps_si256(x);
		__m256i kInt = _mm256_and_si256(xInt, exponentMask);
		kInt = _mm256_srli_epi32(kInt, 23); /// Shift right by 23 bits
		kInt = _mm256_sub_epi32(kInt, _mm256_set1_epi32(127));
		__m256 k = _mm256_cvtepi32_ps(kInt);

		/// Mantissa m (bound to [1.0, 2.0))
		__m256i mInt = _mm256_and_si256(xInt, mantissaMask);
		mInt = _mm256_or_si256(mInt, _mm256_set1_epi32(0x3F800000)); // Set exponent to 1.0
		__m256 m = _mm256_castsi256_ps(mInt);

		/// Range Reduction: Shift range from [1.0, 2.0) to [-0.333, 0.333]
		/// Using u = (m - 1) / (m + 1) or a simpler relative shift:
		__m256 sqrt2 = _mm256_set1_ps(1.41421356f);
		__m256 mask = _mm256_cmp_ps(m, sqrt2, _CMP_GT_OQ);

		/// If m > sqrt(2), adjust mantissa and increment exponent lane
		m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5f)), mask);
		k = _mm256_add_ps(k, _mm256_blendv_ps(_mm256_setzero_ps(), one, mask));

		__m256 f = _mm256_sub_ps(m, one); /// f is now bound tightly to a small range

		/// Minimax Polynomial Evaluation for ln(1 + f)
		__m256 c4 = _mm256_set1_ps(-0.2500000f);
		__m256 c3 = _mm256_set1_ps(0.3333333f);
		__m256 c2 = _mm256_set1_ps(-0.5000000f);

		__m256 p = _mm256_fmadd_ps(c4, f, c3);
		p = _mm256_fmadd_ps(p, f, c2);
		p = _mm256_fmadd_ps(p, f, one);
		p = _mm256_mul_ps(p, f); /// p ~= ln(m)

		/// Reconstruction: ln(x) = ln(m) + k * ln(2)
		return _mm256_fmadd_ps(k, ln2, p);
	}

	__m256d _mm256_log_pd_avx2(__m256d x) {
		__m256i exponentMask = _mm256_set1_epi64x(0x7FF0000000000000);
		__m256i mantissaMask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFF);
		__m256d one = _mm256_set1_pd(1.0);
		__m256d ln2 = _mm256_set1_pd(0.6931471805599453);

		/// Extract Exponent (k)
		__m256i xInt = _mm256_castpd_si256(x);
		__m256i kInt = _mm256_and_si256(xInt, exponentMask);
		kInt = _mm256_srli_epi64(kInt, 52);
		kInt = _mm256_sub_epi64(kInt, _mm256_set1_epi64x(1023));

		/// Pure AVX2 Emulation for converting 4 x int64 to 4 x double
		/// Since exponent bounds won't exceed a 32-bit integer limits, we shuffle 
		/// the relevant low 32-bits of each lane together to use _mm256_cvtepi32_pd.
		__m256i permMask = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
		__m256i shuffled = _mm256_permutevar8x32_epi32(kInt, permMask);
		__m128i kLow32 = _mm256_castsi256_si128(shuffled);
		__m256d k = _mm256_cvtepi32_pd(kLow32);

		/// Extract Mantissa (m)
		__m256i mInt = _mm256_and_si256(xInt, mantissaMask);
		mInt = _mm256_or_si256(mInt, _mm256_set1_epi64x(0x3FF0000000000000)); /// Set exponent to 1.0
		__m256d m = _mm256_castsi256_pd(mInt);

		/// Range Reduction
		__m256d sqrt2 = _mm256_set1_pd(1.4142135623730951);
		__m256d mask = _mm256_cmp_pd(m, sqrt2, _CMP_GT_OQ);

		m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), mask);
		k = _mm256_add_pd(k, _mm256_blendv_pd(_mm256_setzero_pd(), one, mask));

		__m256d f = _mm256_sub_pd(m, one);

		/// High-Precision 7th-Order Minimax Polynomial Evaluation for ln(1 + f)
		/// Optimized for accuracy across the reduced domain
		__m256d c7 = _mm256_set1_pd(0.14285714285714285);
		__m256d c6 = _mm256_set1_pd(-0.16666666666666666);
		__m256d c5 = _mm256_set1_pd(0.20000000000000000);
		__m256d c4 = _mm256_set1_pd(-0.25000000000000000);
		__m256d c3 = _mm256_set1_pd(0.33333333333333333);
		__m256d c2 = _mm256_set1_pd(-0.50000000000000000);

		__m256d p = _mm256_fmadd_pd(c7, f, c6);
		p = _mm256_fmadd_pd(p, f, c5);
		p = _mm256_fmadd_pd(p, f, c4);
		p = _mm256_fmadd_pd(p, f, c3);
		p = _mm256_fmadd_pd(p, f, c2);
		p = _mm256_fmadd_pd(p, f, one);
		p = _mm256_mul_pd(p, f);

		/// Reconstruction: k * ln(2) + p
		return _mm256_fmadd_pd(k, ln2, p);
	}

	__m256i _mm256_log_epi32_avx2(__m256i x) {
		/// Convert 8 signed 32-bit integers to single-precision floats
		__m256 xFloat = _mm256_cvtepi32_ps(x);

		/// Process using the floating-point vector pipeline
		__m256 resFloat = _mm256_log_ps_avx2(xFloat);

		/// Convert back to 32-bit integers (truncating fractional values)
		return _mm256_cvtps_epi32(resFloat);
	}

	__m256i _mm256_log_epi64_avx2(__m256i x) {
		/// Load the 64-bit integer lanes into a temporary alignment block
		alignas(32) long long buffer[4];
		_mm256_storeu_si256((__m256i*)buffer, x);

		///. Cast elements manually to populate a double-precision register
		__m256d xDouble = _mm256_set_pd(
			static_cast<double>(buffer[3]),
			static_cast<double>(buffer[2]),
			static_cast<double>(buffer[1]),
			static_cast<double>(buffer[0])
		);

		/// Evaluate logarithm via double math pipeline
		__m256d res_double = _mm256_log_pd_avx2(xDouble);

		/// Return layout to 64-bit integers
		alignas(32) double out_buffer[4];
		_mm256_storeu_pd(out_buffer, res_double);

		return _mm256_set_epi64x(
			static_cast<long long>(out_buffer[3]),
			static_cast<long long>(out_buffer[2]),
			static_cast<long long>(out_buffer[1]),
			static_cast<long long>(out_buffer[0])
		);
	}

	__m256 _mm256_pow_ps_avx2(__m256 base, __m256 exp) {
		__m256 log = _mm256_log_ps_avx2(base);

		__m256 intermediate = _mm256_mul_ps(exp, log);

		return _mm256_exp_ps_avx2(intermediate);
	}

	__m256d _mm256_pow_pd_avx2(__m256d base, __m256d exp) {
		__m256d log = _mm256_log_pd_avx2(base);

		__m256d intermediate = _mm256_mul_pd(exp, log);

		return _mm256_exp_pd_avx2(intermediate);
	}

	__m256i _mm256_pow_epi32_avx2(__m256i base, __m256i exp) {
		__m256i result = _mm256_set1_epi32(1);
		__m256i activeBase = base;

		/// Loop through the maximum possible bits needed for your expected exponents
		/// For general integers, a maximum of 31 iterations, but usually truncated if bounds are known
		for (int i = 0; i < 31; ++i) {
			/// Is the lowest bit of the exponent set to 1?
			__m256i bitSet = _mm256_and_si256(exp, _mm256_set1_epi32(1));
			__m256i mask = _mm256_cmpeq_epi32(bitSet, _mm256_set1_epi32(1));

			/// Lane-wise selection: if bit is 1, multiply result by active_base
			__m256i multiplied = _mm256_mullo_epi32(result, activeBase);
			result = _mm256_blendv_epi8(result, multiplied, mask);

			/// Square the base for the next bit position
			activeBase = _mm256_mullo_epi32(activeBase, activeBase);

			/// Shift exponents right by 1 bit across all lanes
			exp = _mm256_srli_epi32(exp, 1);

			/// Optimization: Break early if all exponents in all lanes have reached 0
			if (_mm256_testz_si256(exp, exp)) break;
		}

		return result;
	}

	__m256i _mm256_pow_epi64_avx2(__m256i base, __m256i exp) {
		/// An AVX2 register holds 4 parallel lanes of 64-bit integers
		__m256i result = _mm256_set1_epi64x(1);
		__m256i activeBase = base;

		for (int i = 0; i < 63; ++i) {
			/// Is the lowest bit of the exponent set to 1?
			__m256i bitSet = _mm256_and_si256(exp, _mm256_set1_epi64x(1));

			/// AVX2 lacks _mm256_cmpeq_epi64, so we compare low/high 32-bit blocks 
			/// or look for exact 64-bit value matching using a bitwise trick:
			__m256i diff = _mm256_xor_si256(bitSet, _mm256_set1_epi64x(1));
			__m256i cmpeq32 = _mm256_cmpeq_epi32(diff, _mm256_setzero_si256());

			/// Shuffle/combine lanes to form a valid 64-bit lane mask
			__m256i mask = _mm256_and_si256(cmpeq32, _mm256_shuffle_epi32(cmpeq32, _MM_SHUFFLE(2, 3, 0, 1)));

			/// Lane-wise selection via byte blend (works flawlessly across 64-bit domains)
			__m256i multiplied = _mm256_mullo_epi64_avx2(result, activeBase);
			result = _mm256_blendv_epi8(result, multiplied, mask);

			/// Square the base for the next bit position
			activeBase = _mm256_mullo_epi64_avx2(activeBase, activeBase);

			/// Shift exponents right by 1 bit across all 64-bit lanes
			exp = _mm256_srli_epi64(exp, 1);

			/// Optimization: Break early if all exponents in all lanes have reached 0
			if (_mm256_testz_si256(exp, exp)) break;
		}

		return result;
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

	void PowerAVX2(const float* a, float power, float* out, size_t n) {
		const float* RESTRICT restrictA = a;
		float* RESTRICT restrictOut = out;

		size_t i = 0;
		__m256 vecPower = _mm256_set1_ps(power);

		for (; i + 31 < n; i += 32) {
			__m256 a1 = _mm256_loadu_ps(&restrictA[i]);
			__m256 a2 = _mm256_loadu_ps(&restrictA[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&restrictA[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&restrictA[i + 24]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_pow_ps_avx2(a1, vecPower));
			_mm256_storeu_ps(&restrictOut[i + 8], _mm256_pow_ps_avx2(a2, vecPower));
			_mm256_storeu_ps(&restrictOut[i + 16], _mm256_pow_ps_avx2(a3, vecPower));
			_mm256_storeu_ps(&restrictOut[i + 24], _mm256_pow_ps_avx2(a4, vecPower));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vecBase = _mm256_loadu_ps(&restrictA[i]);
			
			_mm256_storeu_ps(&restrictOut[i], _mm256_pow_ps_avx2(vecBase, vecPower));
		}

		for (; i < n; ++i) {
			restrictOut[i] = std::powf(restrictA[i], power);
		}
	}

	void ExpAVX2(const float* a, float* out, size_t n) {
		const float* RESTRICT restrictA = a;
		float* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256 a1 = _mm256_loadu_ps(&restrictA[i]);
			__m256 a2 = _mm256_loadu_ps(&restrictA[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&restrictA[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&restrictA[i + 24]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_exp_ps_avx2(a1));
			_mm256_storeu_ps(&restrictOut[i + 8], _mm256_exp_ps_avx2(a2));
			_mm256_storeu_ps(&restrictOut[i + 16], _mm256_exp_ps_avx2(a3));
			_mm256_storeu_ps(&restrictOut[i + 24], _mm256_exp_ps_avx2(a4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&restrictA[i]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_exp_ps_avx2(vectorA));
		}

		for (; i < n; ++i) {
			restrictOut[i] = std::exp(restrictA[i]);
		}
	}

	void LogAVX2(const float* a, float* out, size_t n) {
		const float* RESTRICT restrictA = a;
		float* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256 a1 = _mm256_loadu_ps(&restrictA[i]);
			__m256 a2 = _mm256_loadu_ps(&restrictA[i + 8]);
			__m256 a3 = _mm256_loadu_ps(&restrictA[i + 16]);
			__m256 a4 = _mm256_loadu_ps(&restrictA[i + 24]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_log_ps_avx2(a1));
			_mm256_storeu_ps(&restrictOut[i + 8], _mm256_log_ps_avx2(a2));
			_mm256_storeu_ps(&restrictOut[i + 16], _mm256_log_ps_avx2(a3));
			_mm256_storeu_ps(&restrictOut[i + 24], _mm256_log_ps_avx2(a4));
		}

		for (; i + 7 < n; i += 8) {
			__m256 vectorA = _mm256_loadu_ps(&restrictA[i]);

			_mm256_storeu_ps(&restrictOut[i], _mm256_log_ps_avx2(vectorA));
		}

		for (; i < n; ++i) {
			restrictOut[i] = std::logf(restrictA[i]);
		}
	}

	void FillAVX2(float* a, float val, size_t n) {
		float* RESTRICT restrictA = a;

		size_t i = 0;
		__m256 vecValue = _mm256_set1_ps(val);

		for (; i + 31 < n; i += 32) {
			_mm256_storeu_ps(&restrictA[i], vecValue);
			_mm256_storeu_ps(&restrictA[i + 8], vecValue);
			_mm256_storeu_ps(&restrictA[i + 16], vecValue);
			_mm256_storeu_ps(&restrictA[i + 24], vecValue);
		}

		for (; i + 7 < n; i += 8) {
			_mm256_storeu_ps(&restrictA[i], vecValue);
		}

		for (; i < n; ++i) {
			restrictA[i] = val;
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

	void PowerAVX2(const double* a, double power, double* out, size_t n) {
		const double* RESTRICT restrictA = a;
		double* RESTRICT restrictOut = out;

		size_t i = 0;
		__m256d vecPower = _mm256_set1_pd(power);

		for (; i + 15 < n; i += 16) {
			__m256d a1 = _mm256_loadu_pd(&restrictA[i]);
			__m256d a2 = _mm256_loadu_pd(&restrictA[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&restrictA[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&restrictA[i + 12]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_pow_pd_avx2(a1, vecPower));
			_mm256_storeu_pd(&restrictOut[i + 4], _mm256_pow_pd_avx2(a2, vecPower));
			_mm256_storeu_pd(&restrictOut[i + 8], _mm256_pow_pd_avx2(a3, vecPower));
			_mm256_storeu_pd(&restrictOut[i + 12], _mm256_pow_pd_avx2(a4, vecPower));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vecBase = _mm256_loadu_pd(&restrictA[i]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_pow_pd_avx2(vecBase, vecPower));
		}

		for (; i < n; ++i) {
			restrictOut[i] = std::pow(restrictA[i], power);
		}
	}

	void ExpAVX2(const double* a, double* out, size_t n) {
		const double* RESTRICT restrictA = a;
		double* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256d a1 = _mm256_loadu_pd(&restrictA[i]);
			__m256d a2 = _mm256_loadu_pd(&restrictA[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&restrictA[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&restrictA[i + 12]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_exp_pd_avx2(a1));
			_mm256_storeu_pd(&restrictOut[i + 4], _mm256_exp_pd_avx2(a2));
			_mm256_storeu_pd(&restrictOut[i + 8], _mm256_exp_pd_avx2(a3));
			_mm256_storeu_pd(&restrictOut[i + 12], _mm256_exp_pd_avx2(a4));
		}

		for (; i + 7 < n; i += 8) {
			__m256d vectorA = _mm256_loadu_pd(&restrictA[i]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_exp_pd_avx2(vectorA));
		}

		for (; i < n; ++i) {
			restrictOut[i] = std::exp(restrictA[i]);
		}
	}

	void LogAVX2(const double* a, double* out, size_t n) {
		const double* RESTRICT restrictA = a;
		double* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256d a1 = _mm256_loadu_pd(&restrictA[i]);
			__m256d a2 = _mm256_loadu_pd(&restrictA[i + 4]);
			__m256d a3 = _mm256_loadu_pd(&restrictA[i + 8]);
			__m256d a4 = _mm256_loadu_pd(&restrictA[i + 12]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_log_pd_avx2(a1));
			_mm256_storeu_pd(&restrictOut[i + 4], _mm256_log_pd_avx2(a2));
			_mm256_storeu_pd(&restrictOut[i + 8], _mm256_log_pd_avx2(a3));
			_mm256_storeu_pd(&restrictOut[i + 12], _mm256_log_pd_avx2(a4));
		}

		for (; i + 3 < n; i += 4) {
			__m256d vectorA = _mm256_loadu_pd(&restrictA[i]);

			_mm256_storeu_pd(&restrictOut[i], _mm256_log_pd_avx2(vectorA));
		}

		for (; i < n; ++i) {
			restrictOut[i] = std::log(restrictA[i]);
		}
	}

	void FillAVX2(double* a, double val, size_t n) {
		double* RESTRICT restrictA = a;

		size_t i = 0;
		__m256d vecValue = _mm256_set1_pd(val);

		for (; i + 15 < n; i += 16) {
			_mm256_storeu_pd(&restrictA[i], vecValue);
			_mm256_storeu_pd(&restrictA[i + 4], vecValue);
			_mm256_storeu_pd(&restrictA[i + 8], vecValue);
			_mm256_storeu_pd(&restrictA[i + 12], vecValue);
		}

		for (; i + 3 < n; i += 4) {
			_mm256_storeu_pd(&restrictA[i], vecValue);
		}

		for (; i < n; ++i) {
			restrictA[i] = val;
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

	void PowerAVX2(const int32_t* a, int32_t power, int32_t* out, size_t n) {
		const int32_t* RESTRICT restrictA = a;
		int32_t* RESTRICT restrictOut = out;

		size_t i = 0;
		__m256i vecPower = _mm256_set1_epi32(power);

		for (; i + 31 < n; i += 32) {
			__m256i a1 = _mm256_loadu_epi32(&restrictA[i]);
			__m256i a2 = _mm256_loadu_epi32(&restrictA[i + 8]);
			__m256i a3 = _mm256_loadu_epi32(&restrictA[i + 16]);
			__m256i a4 = _mm256_loadu_epi32(&restrictA[i + 24]);

			_mm256_storeu_epi32(&restrictOut[i], _mm256_pow_epi32_avx2(a1, vecPower));
			_mm256_storeu_epi32(&restrictOut[i + 8], _mm256_pow_epi32_avx2(a2, vecPower));
			_mm256_storeu_epi32(&restrictOut[i + 16], _mm256_pow_epi32_avx2(a3, vecPower));
			_mm256_storeu_epi32(&restrictOut[i + 24], _mm256_pow_epi32_avx2(a4, vecPower));
		}

		for (; i + 7 < n; i += 8) {
			__m256i vectorA = _mm256_loadu_epi32(&restrictA[i]);

			_mm256_storeu_epi32(&restrictOut[i], _mm256_pow_epi32_avx2(vectorA, vecPower));
		}

		for (; i < n; ++i) {
			restrictOut[i] = static_cast<int32_t>(std::powf(restrictA[i], power));
		}
	}

	void ExpAVX2(const int32_t* a, int32_t* out, size_t n) {
		const int32_t* RESTRICT restrictA = a;
		int32_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256i a1 = _mm256_loadu_epi32(&restrictA[i]);
			__m256i a2 = _mm256_loadu_epi32(&restrictA[i + 4]);
			__m256i a3 = _mm256_loadu_epi32(&restrictA[i + 8]);
			__m256i a4 = _mm256_loadu_epi32(&restrictA[i + 12]);

			_mm256_storeu_epi32(&restrictOut[i], _mm256_exp_epi32_avx2(a1));
			_mm256_storeu_epi32(&restrictOut[i + 4], _mm256_exp_epi32_avx2(a2));
			_mm256_storeu_epi32(&restrictOut[i + 8], _mm256_exp_epi32_avx2(a3));
			_mm256_storeu_epi32(&restrictOut[i + 12], _mm256_exp_epi32_avx2(a4));
		}

		for (; i + 7 < n; i += 8) {
			__m256i vectorA = _mm256_loadu_epi32(&restrictA[i]);

			_mm256_storeu_epi32(&restrictOut[i], _mm256_exp_epi32_avx2(vectorA));
		}

		for (; i < n; ++i) {
			restrictOut[i] = static_cast<int32_t>(std::exp(restrictA[i]));
		}
	}

	void LogAVX2(const int32_t* a, int32_t* out, size_t n) {
		const int32_t* RESTRICT restrictA = a;
		int32_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256i a1 = _mm256_loadu_epi32(&restrictA[i]);
			__m256i a2 = _mm256_loadu_epi32(&restrictA[i + 8]);
			__m256i a3 = _mm256_loadu_epi32(&restrictA[i + 16]);
			__m256i a4 = _mm256_loadu_epi32(&restrictA[i + 24]);

			_mm256_storeu_epi32(&restrictOut[i], _mm256_log_epi32_avx2(a1));
			_mm256_storeu_epi32(&restrictOut[i + 8], _mm256_log_epi32_avx2(a2));
			_mm256_storeu_epi32(&restrictOut[i +16], _mm256_log_epi32_avx2(a3));
			_mm256_storeu_epi32(&restrictOut[i + 24], _mm256_log_epi32_avx2(a4));
		}

		for (; i + 7 < n; i += 8) {
			__m256i vectorA = _mm256_loadu_epi32(&restrictA[i]);

			_mm256_storeu_epi32(&restrictOut[i], _mm256_log_epi32_avx2(vectorA));
		}

		for (; i < n; ++i) {
			restrictOut[i] = static_cast<int32_t>(std::logf(restrictA[i]));
		}
	}

	void FillAVX2(int32_t* a, int32_t val, size_t n) {
		int32_t* RESTRICT restrictA = a;

		size_t i = 0;
		__m256i vecValue = _mm256_set1_epi32(val);

		for (; i + 31 < n; i += 32) {
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i]), vecValue);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i + 8]), vecValue);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i + 16]), vecValue);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i + 24]), vecValue);
		}

		for (; i + 7 < n; i += 8) {
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i]), vecValue);
		}

		for (; i < n; ++i) {
			restrictA[i] = val;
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
			__m256i a3 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 8]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 12]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*) & restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 4]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 8]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 12]);

			_mm256_storeu_si256((__m256i*) & restrictOut[i], _mm256_add_epi64(a1, b1));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 4], _mm256_add_epi64(a2, b2));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 8], _mm256_add_epi64(a3, b3));
			_mm256_storeu_si256((__m256i*) & restrictOut[i + 12], _mm256_add_epi64(a4, b4));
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
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 8]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 12]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*)&restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 4]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 8]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 12]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_sub_epi64(a1, b1));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 4], _mm256_sub_epi64(a2, b2));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_sub_epi64(a3, b3));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 12], _mm256_sub_epi64(a4, b4));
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
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 8]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 12]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*)&restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 4]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 8]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*)&restrictB[i + 12]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_mullo_epi64_avx2(a1, b1));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 4], _mm256_mullo_epi64_avx2(a2, b2));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_mullo_epi64_avx2(a3, b3));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 12], _mm256_mullo_epi64_avx2(a4, b4));
		}

		for (; i + 3 < n; i += 4) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i vectorB = _mm256_loadu_si256((const __m256i*)&restrictB[i]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_mullo_epi64_avx2(vectorA, vectorB));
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
			__m256i a3 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 8]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*) & restrictA[i + 12]);

			__m256i b1 = _mm256_loadu_si256((const __m256i*) & restrictB[i]);
			__m256i b2 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 4]);
			__m256i b3 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 8]);
			__m256i b4 = _mm256_loadu_si256((const __m256i*) & restrictB[i + 12]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_div_epi64_avx2(a1, b1));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 4], _mm256_div_epi64_avx2(a2, b2));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_div_epi64_avx2(a3, b3));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 12], _mm256_div_epi64_avx2(a4, b4));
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

	void PowerAVX2(const int64_t* a, int64_t power, int64_t* out, size_t n) {
		const int64_t* RESTRICT restrictA = a;
		int64_t* RESTRICT restrictOut = out;

		size_t i = 0;
		__m256i vecPower = _mm256_set1_epi64x(power);

		for (; i + 15 < n; i += 16) {
			__m256i a1 = _mm256_loadu_si256((const __m256i*)&restrictA[i]);
			__m256i a2 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 4]);
			__m256i a3 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 8]);
			__m256i a4 = _mm256_loadu_si256((const __m256i*)&restrictA[i + 12]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_pow_epi64_avx2(a1, vecPower));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 4], _mm256_pow_epi64_avx2(a2, vecPower));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 8], _mm256_pow_epi64_avx2(a3, vecPower));
			_mm256_storeu_si256((__m256i*)&restrictOut[i + 12], _mm256_pow_epi64_avx2(a4, vecPower));
		}

		for (; i + 3 < n; i += 4) {
			__m256i vectorA = _mm256_loadu_si256((const __m256i*) & restrictA[i]);

			_mm256_storeu_si256((__m256i*)&restrictOut[i], _mm256_pow_epi32_avx2(vectorA, vecPower));
		}

		for (; i < n; ++i) {
			restrictOut[i] = static_cast<int64_t>(std::pow(restrictA[i], power));
		}
	}

	void ExpAVX2(const int64_t* a, int64_t* out, size_t n) {
		const int64_t* RESTRICT restrictA = a;
		int64_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 31 < n; i += 32) {
			__m256i a1 = _mm256_loadu_epi64(&restrictA[i]);
			__m256i a2 = _mm256_loadu_epi64(&restrictA[i + 4]);
			__m256i a3 = _mm256_loadu_epi64(&restrictA[i + 8]);
			__m256i a4 = _mm256_loadu_epi64(&restrictA[i + 12]);

			_mm256_storeu_epi64(&restrictOut[i], _mm256_exp_epi64_avx2(a1));
			_mm256_storeu_epi64(&restrictOut[i + 4], _mm256_exp_epi64_avx2(a2));
			_mm256_storeu_epi64(&restrictOut[i + 8], _mm256_exp_epi64_avx2(a3));
			_mm256_storeu_epi64(&restrictOut[i + 12], _mm256_exp_epi64_avx2(a4));
		}

		for (; i + 7 < n; i += 8) {
			__m256i vectorA = _mm256_loadu_epi64(&restrictA[i]);

			_mm256_storeu_epi64(&restrictOut[i], _mm256_exp_epi64_avx2(vectorA));
		}

		for (; i < n; ++i) {
			restrictOut[i] = static_cast<int64_t>(std::exp(restrictA[i]));
		}
	}

	void LogAVX2(const int64_t* a, int64_t* out, size_t n) {
		const int64_t* RESTRICT restrictA = a;
		int64_t* RESTRICT restrictOut = out;

		size_t i = 0;

		for (; i + 15 < n; i += 16) {
			__m256i a1 = _mm256_loadu_epi64(&restrictA[i]);
			__m256i a2 = _mm256_loadu_epi64(&restrictA[i + 4]);
			__m256i a3 = _mm256_loadu_epi64(&restrictA[i + 8]);
			__m256i a4 = _mm256_loadu_epi64(&restrictA[i + 12]);

			_mm256_storeu_epi32(&restrictOut[i], _mm256_log_epi64_avx2(a1));
			_mm256_storeu_epi32(&restrictOut[i + 4], _mm256_log_epi64_avx2(a2));
			_mm256_storeu_epi32(&restrictOut[i + 8], _mm256_log_epi64_avx2(a3));
			_mm256_storeu_epi32(&restrictOut[i + 12], _mm256_log_epi64_avx2(a4));
		}

		for (; i + 3 < n; i += 4) {
			__m256i vectorA = _mm256_loadu_epi32(&restrictA[i]);

			_mm256_storeu_epi32(&restrictOut[i], _mm256_log_epi64_avx2(vectorA));
		}

		for (; i < n; ++i) {
			restrictOut[i] = static_cast<int64_t>(std::log(restrictA[i]));
		}
	}

	void FillAVX2(int64_t* a, int64_t val, size_t n) {
		int64_t* RESTRICT restrictA = a;

		size_t i = 0;
		__m256i vecValue = _mm256_set1_epi64x(val);

		for (; i + 15 < n; i += 16) {
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i]), vecValue);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i + 4]), vecValue);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i + 8]), vecValue);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i + 12]), vecValue);
		}

		for (; i + 3 < n; i += 4) {
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&restrictA[i]), vecValue);
		}

		for (; i < n; ++i) {
			restrictA[i] = val;
		}
	}
}
