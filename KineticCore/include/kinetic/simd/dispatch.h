/// dispatch.h
#pragma once
#include <assert.h>
#include <kinetic/simd/kernels.h>

namespace Kinetic::SIMD {
	template <typename T>
	void AddDispatch(const T* a, const T* b, T* out, size_t n) {
		auto fn = GetKernels<T>().Add;
		assert(fn != nullptr);
		fn(a, b, out, n);
	}

	template <typename T>
	void SubtractDispatch(const T* a, const T* b, T* out, size_t n) {
		auto fn = GetKernels<T>().Subtract;
		assert(fn != nullptr);
		fn(a, b, out, n);
	}

	template <typename T>
	void MultiplyDispatch(const T* a, const T* b, T* out, size_t n) {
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
	void DivideDispatch(const T* a, const T* b, T* out, size_t n) {
		auto fn = GetKernels<T>().Divide;
		assert(fn != nullptr);
		fn(a, b, out, n);
	}

	template <typename T>
	void PowerDispatch(const T* a, T val, T* out, size_t n) {
		auto fn = GetKernels<T>().Power;
		assert(fn != nullptr);
		fn(a, val, out, n);
	}

	template <typename T>
	void ExpDispatch(const T* a, T* out, size_t n) {
		auto fn = GetKernels<T>().Exp;
		assert(fn != nullptr);
		fn(a, out, n);
	}

	template <typename T>
	void LogDispatch(const T* a, T* out, size_t n) {
		auto fn = GetKernels<T>().Log;
		assert(fn != nullptr);
		fn(a, out, n);
	}

	template <typename T>
	void FillDispatch(T* a, T val, size_t n) {
		auto fn = GetKernels<T>().Fill;
		assert(fn != nullptr);
		fn(a, val, n);
	}
}