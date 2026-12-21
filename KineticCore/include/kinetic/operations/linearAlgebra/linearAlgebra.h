 /// linalg.h
#pragma once
#include <tuple>
#include <kinetic/tensor/tensor.h>

namespace Kinetic::Operations {
	TensorCore::Tensor MatMultiply(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor Transpose(const TensorCore::Tensor& A);

	TensorCore::Tensor Dot(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/*std::tuple<TensorCore::Tensor, TensorCore::Tensor, TensorCore::Tensor> LU(const TensorCore::Tensor& A, bool pivot = true);*/

	std::tuple<TensorCore::Tensor, TensorCore::Tensor> LUFactorize(const TensorCore::Tensor& A, bool pivot = true);

	TensorCore::Tensor LUSolve(TensorCore::Tensor& LU, TensorCore::Tensor& pivots, TensorCore::Tensor& B, bool pivot = true, bool adjoint = false);

	/*std::tuple<TensorCore::Tensor, TensorCore::Tensor> LUUnpack(const TensorCore::Tensor& LU, const TensorCore::Tensor& pivots, bool unpackData = true, bool unpackPivots = true);*/

	TensorCore::Tensor Inverse(const TensorCore::Tensor& A);
}