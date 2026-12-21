 /// elementwise.h
#pragma once
#include <kinetic/tensor/tensor.h>

namespace Kinetic::Operations {
	/// <summary>
	/// Adds two tensors element-wise, supporting broadcasting. Returns a new tensor with the broadcasted shape.
	/// </summary>
	/// <param name="A">Left-hand input tensor. Not modified. Must be broadcastable with B.</param>
	/// <param name="B">Right-hand input tensor. Not modified. Must be broadcastable with A.</param>
	/// <returns>A tensor containing the element-wise sum of A and B using broadcast rules. If A or B requires gradients, the result will require gradients and have an appropriate gradient function attached.</returns>
	TensorCore::Tensor Add(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/// <summary>
	/// Performs element-wise subtraction of two tensors with broadcasting support. Throws std::runtime_error if the tensor shapes cannot be broadcast. If either input requires gradients, the result will require gradients and its gradient function will be set.
	/// </summary>
	/// <param name="A">Const reference to the left-hand tensor operand. Its shape may be equal to B's shape or broadcast-compatible with B.</param>
	/// <param name="B">Const reference to the right-hand tensor operand. Its shape may be equal to A's shape or broadcast-compatible with A.</param>
	/// <returns>A newly allocated TensorCore::Tensor containing the element-wise difference A - B using the broadcasted shape. If A.RequiresGrad() or B.RequiresGrad() is true, the returned tensor will have RequiresGrad set and an appropriate gradient function attached.</returns>
	TensorCore::Tensor Subtract(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/// <summary>
	/// Performs elementwise multiplication of two tensors, supporting broadcasting. Throws std::runtime_error if the tensor shapes cannot be broadcast together.
	/// </summary>
	/// <param name="A">Left-hand input tensor. Not modified. Its values are used (with broadcasting) to compute the product.</param>
	/// <param name="B">Right-hand input tensor. Not modified. Its values are used (with broadcasting) to compute the product.</param>
	/// <returns>A newly allocated TensorCore::Tensor whose shape is the broadcasted shape of A and B and whose elements are the elementwise products. If either input requires gradients, the returned tensor will require gradients and will have its gradient function set to AutoGrad::MulGradFn.</returns>
	TensorCore::Tensor Multiply(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/// <summary>
	/// Performs element-wise division of two tensors with broadcasting support and returns a newly allocated result tensor. If either input requires gradients, the result is marked to require gradients and a division gradient function is attached. Throws a runtime_error if the tensor shapes cannot be broadcast together.
	/// </summary>
	/// <param name="A">The dividend tensor (left operand). May have a different shape than B if broadcastable.</param>
	/// <param name="B">The divisor tensor (right operand). May have a different shape than A if broadcastable.</param>
	/// <returns>A TensorCore::Tensor containing the element-wise quotient of A and B (after applying broadcasting). If A.RequiresGrad() or B.RequiresGrad() is true, the returned tensor will require gradients and have its gradient function set accordingly.</returns>
	TensorCore::Tensor Divide(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor Power(const TensorCore::Tensor& A, const Utils::Scalar& power);

	/// <summary>
	/// Computes the element-wise exponential of the input tensor.
	/// </summary>
	/// <param name="A">Input tensor (const reference). Each element is passed to std::exp.</param>
	/// <returns>A TensorCore::Tensor with the same shape as A where each element is std::exp(A[i]). If A.RequiresGrad() is true, the returned tensor will require gradients and its gradient function will be set to AutoGrad::ExpGradFn associated with A's implementation.</returns>
	TensorCore::Tensor Exp(const TensorCore::Tensor& A);

	/// <summary>
	/// Computes the natural logarithm (base e) of each element in the input tensor.
	/// </summary>
	/// <param name="A">The input tensor whose elements will be transformed.</param>
	/// <returns>A tensor where each element is the natural logarithm of the corresponding element in the input tensor.</returns>
	TensorCore::Tensor Log(const TensorCore::Tensor& A);

	/// <summary>
	/// Computes the element-wise absolute value of a tensor.
	/// </summary>
	/// <param name="A">The input tensor whose absolute values are to be computed.</param>
	/// <returns>A tensor containing the absolute values of each element in the input tensor.</returns>
	TensorCore::Tensor Abs(const TensorCore::Tensor& A);

	/// <summary>
	/// Clamps each element of the input tensor to lie within the specified minimum and maximum scalar values.
	/// </summary>
	/// <param name="A">The input tensor whose elements will be clamped.</param>
	/// <param name="min">The minimum scalar value. Elements less than this value are set to this value.</param>
	/// <param name="max">The maximum scalar value. Elements greater than this value are set to this value.</param>
	/// <returns>A tensor where each element is clamped to the range [min, max].</returns>
	TensorCore::Tensor Clamp(const TensorCore::Tensor& A, const Utils::Scalar& min, const Utils::Scalar& max);

	/// <summary>
	/// Compares two tensors element-wise for equality.
	/// </summary>
	/// <param name="A">The first tensor to compare.</param>
	/// <param name="B">The second tensor to compare.</param>
	/// <returns>A tensor of the same shape as the inputs, where each element is true if the corresponding elements in A and B are equal, and false otherwise.</returns>
	/*TensorCore::Tensor Equal(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/// <summary>
	/// Compares two tensors element-wise and returns a tensor indicating where the elements are not equal.
	/// </summary>
	/// <param name="A">The first input tensor.</param>
	/// <param name="B">The second input tensor.</param>
	/// <returns>A tensor of the same shape as the inputs, with each element set to true (or 1) if the corresponding elements of A and B are not equal, and false (or 0) otherwise.</returns>
	TensorCore::Tensor NotEqual(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/// <summary>
	/// Performs an element-wise greater-than comparison between two tensors.
	/// </summary>
	/// <param name="A">The first input tensor.</param>
	/// <param name="B">The second input tensor.</param>
	/// <returns>A tensor of the same shape as the inputs, where each element is 1 if the corresponding element in A is greater than in B, and 0 otherwise.</returns>
	TensorCore::Tensor GreaterThan(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/// <summary>
	/// Compares two tensors element-wise and returns a tensor indicating where elements of the first tensor are less than those of the second tensor.
	/// </summary>
	/// <param name="A">The first input tensor.</param>
	/// <param name="B">The second input tensor.</param>
	/// <returns>A tensor of the same shape as the inputs, with each element set to true (or 1) if the corresponding element in A is less than that in B, and false (or 0) otherwise.</returns>
	TensorCore::Tensor LessThan(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/// <summary>
	/// Compares two tensors element-wise and returns a tensor indicating where elements of the first tensor are greater than or equal to the corresponding elements of the second tensor.
	/// </summary>
	/// <param name="A">The first input tensor.</param>
	/// <param name="B">The second input tensor.</param>
	/// <returns>A tensor of the same shape as the inputs, where each element is true if the corresponding element in A is greater than or equal to that in B, and false otherwise.</returns>
	TensorCore::Tensor GreaterThanOrEqual(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	/// <summary>
	/// Compares two tensors element-wise and returns a tensor indicating where elements of the first tensor are less than or equal to the corresponding elements of the second tensor.
	/// </summary>
	/// <param name="A">The first input tensor.</param>
	/// <param name="B">The second input tensor.</param>
	/// <returns>A tensor of the same shape as the inputs, where each element is true if the corresponding element in A is less than or equal to the corresponding element in B, and false otherwise.</returns>
	TensorCore::Tensor LessThanOrEqual(const TensorCore::Tensor& A, const TensorCore::Tensor& B);*/
}