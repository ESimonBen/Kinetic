/// strides.h
#pragma once
#include <kinetic/utils/shape.h>

namespace Kinetic::Utils{
	/// <summary>
	/// Compute contiguous (row-major) memory strides for the given shape's dimensions.
	/// </summary>
	/// <param name="shape">The shape whose dimensions are used to compute strides. If the shape has no dimensions, an empty vector is returned.</param>
	/// <returns>A vector of strides where each element equals the product of all subsequent dimensions (i.e., strides[i] = product of dims[i+1..end]); the last stride is 1.</returns>
	inline std::vector<size_t> ComputeContiguousStrides(const Shape& shape) {
		const std::vector<size_t>& dims = shape.Dims();
		std::vector<size_t> strides(dims.size());

		if (!dims.empty()) {
			strides.back() = 1;
			const size_t dimsSize = dims.size();

			for (size_t i = dimsSize - 1; i > 0 ; --i) {
				strides[i - 1] = strides[i] * dims[i];
			}
		}

		return strides;
	}

	/// <summary>
	/// Computes contiguous (row-major) strides for a multidimensional shape.
	/// </summary>
	/// <param name="dims">A vector of dimension sizes (dims[i] is the size of dimension i). May be empty.</param>
	/// <returns>A vector of strides of the same length as dims. The last stride is 1; each earlier stride equals the product of all subsequent dimension sizes (i.e., strides[i] = product(dims[i+1..end])). Returns an empty vector if dims is empty.</returns>
	inline std::vector<size_t> ComputeContiguousStrides(const std::vector<size_t>& dims) {
		std::vector<size_t> strides(dims.size());

		if (!dims.empty()) {
			strides.back() = 1;
			const size_t dimsSize = dims.size();

			for (size_t i = dimsSize - 1; i > 0; --i) {
				strides[i - 1] = strides[i] * dims[i];
			}
		}

		return strides;
	}
}