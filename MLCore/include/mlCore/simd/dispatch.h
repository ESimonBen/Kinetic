/// dispatch.h
#pragma once
#include <assert.h>
#include <mlCore/simd/kernels.h>

namespace MLCore::SIMD {
	template <typename T>
	inline void AddDispatch(const T* a, const T* b, T* out, size_t n) {
		auto fn = GetKernels<T>().Add;
		assert(fn != nullptr);
		fn(a, b, out, n);
	}

	template <typename T>
	inline void SubtractDispatch(const T* a, const T* b, T* out, size_t n) {
		auto fn = GetKernels<T>().Subtract;
		assert(fn != nullptr);
		fn(a, b, out, n);
	}

	template <typename T>
	inline void MultiplyDispatch(const T* a, const T* b, T* out, size_t n) {
		auto fn = GetKernels<T>().Multiply;
		assert(fn != nullptr);
		fn(a, b, out, n);
	}

	/// <summary>
	/// Selects and invokes the registered division kernel for type T to perform element-wise division of two input arrays into an output array for n elements. The function asserts that a kernel is available before calling it.
	/// </summary>
	/// <typeparam name="T">Element type of the input and output arrays.</typeparam>
	/// <param name="a">Pointer to the first input array (dividends). Elements are not modified.</param>
	/// <param name="b">Pointer to the second input array (divisors). Elements are not modified.</param>
	/// <param name="out">Pointer to the output array where results (quotients) will be written.</param>
	/// <param name="n">Number of elements to process.</param>
	template <typename T>
	inline void DivideDispatch(const T* a, const T* b, T* out, size_t n) {
		auto fn = GetKernels<T>().Divide;
		assert(fn != nullptr);
		fn(a, b, out, n);
	}
}