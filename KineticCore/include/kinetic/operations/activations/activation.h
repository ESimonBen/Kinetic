/// activation.h
#pragma once
#include <kinetic/tensor/tensor.h>

namespace Kinetic::Operations {
	/// <summary>
	/// Applies the Rectified Linear Unit (ReLU) activation element-wise to the input tensor.
	/// </summary>
	/// <typeparam name="T">Element type of the tensor (e.g., float, double).</typeparam>
	/// <param name="A">Input tensor whose elements will be replaced by max(0, value).</param>
	/// <returns>A new TensorCore::Tensor with the same shape as A containing ReLU(A). If A.RequiresGrad() is true, the returned tensor will require gradients and its gradient function will be set to the corresponding ReLU gradient function.</returns>
	template <typename T>
	TensorCore::Tensor<T> ReLU(const TensorCore::Tensor<T>& A);

	/// <summary>
	/// Applies the Leaky ReLU activation elementwise to an input tensor, returning a new tensor with the same shape. Positive values are kept; negative values are scaled by alpha. If the input requires gradients, the result will also require gradients and have an appropriate gradient function attached.
	/// </summary>
	/// <typeparam name="T">The numeric element type of the tensor (e.g., float, double).</typeparam>
	/// <param name="A">The input tensor to transform.</param>
	/// <param name="alpha">Slope for negative input values (multiplier applied to elements &lt;= 0).</param>
	/// <returns>A new Tensor with the same shape as A containing the Leaky ReLU result for each element. If A.RequiresGrad() is true, the returned tensor will require gradients and have its gradient function set.</returns>
	template <typename T>
	TensorCore::Tensor<T> LeakyReLU(const TensorCore::Tensor<T>& A, T alpha);

	/// <summary>
	/// Applies the Parametric ReLU (PReLU) activation element-wise to input tensor A using alpha as the negative slope (scalar or per-channel).
	/// </summary>
	/// <typeparam name="T">Element type of the tensors (numeric type used for values and computation).</typeparam>
	/// <param name="A">Input tensor. Must not be empty. The result has the same shape as A. If alpha is per-channel, A must have rank >= 2 and alpha length must match A's channel/feature dimension (the 2nd dimension).</param>
	/// <param name="alpha">Scalar (size 1) or 1D tensor providing per-channel negative slopes. Must not be empty and must be compatible with A (either size 1 or size equal to A.Dims()[1]).</param>
	/// <returns>A tensor with the same shape as A where each element is A[i] if A[i] > 0, otherwise alpha * A[i] (alpha interpreted as scalar or per-channel). If A or alpha requires gradients, the returned tensor will require gradients and an appropriate gradient function will be attached.</returns>
	template <typename T>
	TensorCore::Tensor<T> PReLU(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& weight);

	/// <summary>
	/// Computes the element-wise sigmoid activation 1 / (1 + exp(-x)) for each element of the input tensor.
	/// </summary>
	/// <typeparam name="T">Element type of the tensor (e.g., float, double) used for computations.</typeparam>
	/// <param name="A">Input tensor whose elements will be transformed by the sigmoid function.</param>
	/// <returns>A new tensor with the same shape as A where each element is the sigmoid of the corresponding element in A, allocated using the provided allocator.</returns>
	template <typename T>
	TensorCore::Tensor<T> Sigmoid(const TensorCore::Tensor<T>& A);

	/// <summary>
	/// Computes the element-wise hyperbolic tangent (tanh) of the input tensor.
	/// </summary>
	/// <typeparam name="T">The numeric type of the tensor elements (e.g., float, double).</typeparam>
	/// <param name="A">Input tensor whose elements will be transformed by tanh.</param>
	/// <returns>A new tensor where each element is tanh of the corresponding element in A, computed as (exp(x) - exp(-x)) / (exp(x) + exp(-x)).</returns>
	template <typename T>
	TensorCore::Tensor<T> Tanh(const TensorCore::Tensor<T>& A);

	/// <summary>
	/// Computes the softmax of all elements in the input tensor using a numerically stable formulation and returns a new tensor with the same shape whose elements sum to 1. (Should not be used in actual machine learning contexts, debugging / teaching moment for me only)
	/// </summary>
	/// <typeparam name="T">Element type of the tensor (e.g., float or double).</typeparam>
	/// <param name="A">Input tensor whose elements are used to compute the softmax. The operation is applied over all elements (flattened tensor). If A.RequiresGrad() is true, the returned tensor will be configured to propagate gradients.</param>
	/// <returns>A TensorCore::Tensor with the same shape as A containing the softmax-normalized values (computed as exp(A[i] - max(A)) / sum(exp(A[j] - max(A)))) and, if A required gradients, configured to compute gradients through a Softmax gradient function.</returns>
	template <typename T>
	TensorCore::Tensor<T> SoftmaxAll(const TensorCore::Tensor<T>& A); /// Should not be used in actual machine learning contexts, debugging / teaching moment for me only

	/// <summary>
	/// Computes the softmax along the specified axis of the input tensor using a numerically stable implementation (subtracts the maximum before exponentiation). If the input requires gradients, the returned tensor will also require gradients and a corresponding gradient function will be attached. Throws std::out_of_range if axis is out of bounds.
	/// </summary>
	/// <typeparam name="T">Element type of the tensor (e.g., float or double). Must support numeric operations such as std::exp and numeric_limits::infinity().</typeparam>
	/// <param name="A">The input tensor. Softmax will be computed over slices along the specified axis.</param>
	/// <param name="axis">The axis index along which to compute softmax. Must be less than A.Rank(); otherwise std::out_of_range is thrown.</param>
	/// <returns>A new TensorCore::Tensor with the same shape as A where values along the given axis are replaced by their softmax probabilities (each slice along the axis sums to 1). If A.RequiresGrad() was true, the returned tensor will require gradients and have an attached gradient function.</returns>
	template <typename T>
	TensorCore::Tensor<T> Softmax(const TensorCore::Tensor<T>& A, size_t axis);

	/// <summary>
	/// Computes the log-softmax of the input tensor along the specified axis using a numerically stable method.
	/// </summary>
	/// <typeparam name="T">Element type of the tensor (e.g., float, double) for which the log-softmax is computed.</typeparam>
	/// <param name="A">Input tensor whose log-softmax will be computed. The output has the same shape as this tensor.</param>
	/// <param name="axis">Index of the axis (dimension) along which to compute the log-softmax. Throws std::out_of_range if axis >= A.Rank().</param>
	/// <returns>A tensor of the same shape as A containing the log-softmax values computed along the specified axis.</returns>
	template <typename T>
	TensorCore::Tensor<T> LogSoftmax(const TensorCore::Tensor<T>& A, size_t axis); /// Because of numerical stability, apparently
}

#include "activation.inl"
