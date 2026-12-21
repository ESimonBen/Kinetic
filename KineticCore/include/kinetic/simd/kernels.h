/// kernels.h
#pragma once
#include <cstddef>

namespace Kinetic::SIMD {
	/// <summary>
	/// Container for function pointers (kernels) that perform elementwise operations on arrays of type T.
	/// </summary>
	/// <typeparam name="T">The element type for which the elementwise operation kernels are defined.</typeparam>
	template <typename T>
	struct ElementwiseKernels {
		using BinaryOp = void(*)(const T*, const T*, T*, size_t);
		using ScalarOp = void(*)(const T*, T, T*, size_t);
		using UnaryOp = void(*)(const T*, T*, size_t);
		using InPlaceOp = void(*)(T*, T, size_t);

		BinaryOp Add = nullptr;
		BinaryOp Subtract = nullptr;
		BinaryOp Multiply = nullptr;
		BinaryOp Divide = nullptr;
		ScalarOp Power = nullptr;
		UnaryOp Exp = nullptr;
		UnaryOp Log = nullptr;
		InPlaceOp Fill = nullptr;
	};

	/// <summary>
	/// Returns a reference to the elementwise kernels for the specified type.
	/// </summary>
	/// <typeparam name="T">The element type for which to retrieve kernels.</typeparam>
	/// <returns>A non-const reference to the ElementwiseKernels instance associated with type T, allowing modification.</returns>
	template <typename T>
	ElementwiseKernels<T>& GetKernels();
}
