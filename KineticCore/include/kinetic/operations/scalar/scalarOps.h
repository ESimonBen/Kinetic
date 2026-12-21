 /// scalarOps.h
#pragma once
#include <kinetic/tensor/tensor.h>

namespace Kinetic::Operations {
	/// Creates and returns a new tensor in which Scalar has been added element-wise to Input. The output is allocated using the provided allocator. If the input requires gradients, the output will be marked to require gradients and its gradient function will be set accordingly.
	/// </summary>
	/// <param name="A">The input tensor whose elements will be incremented by Scalar. The output preserves the input shape. Passed by const reference.</param>
	/// <param name="scalar">The scalar value to add to each element of the input tensor.</param>
	/// <returns>A TensorCore::Tensor with the same shape as Input containing the element-wise sums. If Input.RequiresGrad() is true, the returned tensor will require gradients and have its gradient function set.</returns>
	TensorCore::Tensor ScalarAdd(const TensorCore::Tensor& A, const Utils::Scalar& scalar);

	/// <summary>
	/// Subtracts a scalar value from a tensor, or a tensor from a scalar, and returns the resulting tensor.
	/// </summary>
	/// <param name="A">The input tensor.</param>
	/// <param name="scalar">The scalar value to subtract or be subtracted.</param>
	/// <param name="scalarOnLeft">If true, computes (scalar - A); if false (default), computes (A - scalar).</param>
	/// <returns>A tensor containing the result of the scalar-tensor subtraction.</returns>
	TensorCore::Tensor ScalarSub(const TensorCore::Tensor& A, const Utils::Scalar& scalar, bool scalarOnLeft = false);

	/// <summary>
	/// Multiplies each element of the input tensor by a scalar value.
	/// </summary>
	/// <param name="A">The input tensor to be multiplied.</param>
	/// <param name="scalar">The scalar value to multiply each element of the tensor by.</param>
	/// <returns>A new tensor where each element is the product of the corresponding element in the input tensor and the scalar.</returns>
	TensorCore::Tensor ScalarMul(const TensorCore::Tensor& A, const Utils::Scalar& scalar);

	/// <summary>
	/// Divides a tensor by a scalar value, optionally placing the scalar on the left side of the division.
	/// </summary>
	/// <param name="A">The input tensor to be divided.</param>
	/// <param name="scalar">The scalar value to divide by.</param>
	/// <param name="scalarOnLeft">If true, computes scalar divided by tensor (scalar / A); otherwise, computes tensor divided by scalar (A / scalar). Defaults to false.</param>
	/// <returns>A tensor resulting from the division operation.</returns>
	TensorCore::Tensor ScalarDiv(const TensorCore::Tensor& A, const Utils::Scalar& scalar, bool scalarOnLeft = false);
}