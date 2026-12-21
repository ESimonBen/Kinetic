 /// reduction.h
#pragma once
#include <kinetic/tensor/tensor.h>

namespace Kinetic::Operations {
	TensorCore::Tensor GlobalSum(const TensorCore::Tensor& A);

	TensorCore::Tensor GlobalMean(const TensorCore::Tensor& A);

	TensorCore::Tensor GlobalMax(const TensorCore::Tensor& A);

	TensorCore::Tensor GlobalMin(const TensorCore::Tensor& A);

	TensorCore::Tensor AxisSum(const TensorCore::Tensor& A, int64_t axis, bool keepDims = false);

	TensorCore::Tensor AxisMean(const TensorCore::Tensor& A, int64_t axis, bool keepDims = false);

	TensorCore::Tensor AxisMax(const TensorCore::Tensor& A, int64_t axis, bool keepDims = false);

	TensorCore::Tensor AxisMin(const TensorCore::Tensor& A, int64_t axis, bool keepDims = false);

	TensorCore::Tensor GlobalArgmax(const TensorCore::Tensor& A);

	TensorCore::Tensor GlobalArgmin(const TensorCore::Tensor& A);

	TensorCore::Tensor AxisArgmax(const TensorCore::Tensor& A, int64_t axis, bool keepDims = false);

	TensorCore::Tensor AxisArgmin(const TensorCore::Tensor& A, int64_t axis, bool keepDims = false);
}