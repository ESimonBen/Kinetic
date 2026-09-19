 /// activationLayers.h
#pragma once
#include <mlCore/module/module.h>

namespace MLCore::NN {
	/// <summary>
	/// A ReLU (Rectified Linear Unit) layer that applies an element-wise ReLU activation to an input tensor.
	/// </summary>
	/// <typeparam name="T">The numeric element type of the tensor (for example float or double).</typeparam>
	template <typename T>
	class ReLULayer : public Module<T> {
	public:
		/// <summary>
		/// Default constructor for ReLULayer that performs default initialization.
		/// </summary>
		ReLULayer() = default;

		/// <summary>
		/// Applies the ReLU activation function to the input tensor and returns a new tensor with the result, using the input tensor's allocator for output allocation.
		/// </summary>
		///	<typeparam name="T">Element type of the tensor (for example float or double).</typeparam>
		/// <param name="input">Const reference to the input tensor whose elements will be transformed by ReLU. The function does not modify the input and uses input.GetAllocator() to allocate the result.</param>
		/// <returns>A TensorCore::Tensor<T> containing the element-wise ReLU of the input tensor.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input);
	};

	/// <summary>
	/// A templated Leaky ReLU activation layer that applies the leaky rectified linear unit to input tensors and stores a negative-slope parameter.
	/// </summary>
	/// <typeparam name="T">The numeric type used for tensor elements (for example, float or double).</typeparam>
	template <typename T>
	class LeakyReLULayer : public Module<T> {
	public:
		/// <summary>
		/// Initializes a LeakyReLULayer with the specified negative-slope coefficient.
		/// </summary>
		/// <typeparam name="T">Numeric type used for the layer's parameters and computations (for example, float or double).</typeparam>
		/// <param name="alpha">Leakiness coefficient (slope applied to negative inputs). Must be non-negative; the constructor asserts that alpha >= 0.</param>
		LeakyReLULayer(T alpha = static_cast<T>(.01));

		/// <summary>
		/// Applies the layer's Leaky ReLU activation to the input tensor and returns the resulting tensor.
		/// </summary>
		/// <typeparam name="T">The element type of the tensor (e.g., float, double) used for the tensor's values.</typeparam>
		/// <param name="input">Const reference to the input tensor whose elements will be transformed; the tensor's allocator is used for the output allocation.</param>
		/// <returns>A new TensorCore::Tensor<T> containing the element-wise Leaky ReLU output (x >= 0 ? x : m_Alpha * x), allocated with the input's allocator.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input);

		/// <summary>
		/// Returns the layer's alpha (negative slope) parameter.
		/// </summary>
		/// <typeparam name="T">The numeric type used by the layer (e.g., float, double).</typeparam>
		/// <returns>The alpha value (negative slope) for the LeakyReLU layer, of type T.</returns>
		T Alpha() const;

	private:
		const T m_Alpha; /// Slope for negative input values (multiplier applied to elements <= 0).
	};

	/// <summary>
	/// Layer that applies the hyperbolic tangent (tanh) activation elementwise to an input tensor.
	/// </summary>
	/// <typeparam name="T">The numeric type of the tensor elements (e.g., float, double).</typeparam>
	template <typename T>
	class TanhLayer : public Module<T> {
	public:
		/// <summary>
		/// Default constructor that default-initializes a TanhLayer instance.
		/// </summary>
		TanhLayer() = default;

		/// <summary>
		/// Applies the hyperbolic tangent (tanh) activation to the input tensor and returns the resulting tensor.
		/// </summary>
		/// <typeparam name="T">The element type of the tensor (for example, float or double).</typeparam>
		/// <param name="input">The input tensor whose elements will be transformed by tanh. Passed as a const reference; the input's allocator is used for any required allocations.</param>
		/// <returns>A TensorCore::Tensor<T> containing the element-wise tanh of the input tensor, allocated using the input's allocator.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input);
	};

	/// <summary>
	/// A layer that applies the sigmoid activation function element-wise to an input tensor. The Forward method computes the sigmoid of each element and returns the resulting tensor. Note: Do NOT use this with BCEWithLogits, as that already uses the Sigmoid activation function internally
	/// </summary>
	/// <typeparam name="T">The numeric type of the tensor elements (for example, float or double).</typeparam>
	template <typename T>
	class SigmoidLayer : public Module<T> {
	public:
		/// <summary>
		/// Default constructor for SigmoidLayer that performs default member initialization.
		/// </summary>
		SigmoidLayer() = default;

		/// <summary>
		/// Applies the sigmoid activation element-wise to the input tensor and returns the resulting tensor.
		/// </summary>
		/// <typeparam name="T">The element type of the tensor (e.g., float, double) used for computations.</typeparam>
		/// <param name="input">The input tensor to which the sigmoid activation is applied. The allocator associated with this tensor is used for allocating the output.</param>
		/// <returns>A tensor of type TensorCore::Tensor containing the element-wise sigmoid of the input, allocated using the input tensor's allocator.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input);
	};

	/// <summary>
	/// Layer that applies the softmax function along a specified axis, producing probability values that sum to 1 along that axis.
	/// </summary>
	/// <typeparam name="T">Numeric element type of the tensor (e.g., float or double).</typeparam>
	template <typename T>
	class  SoftmaxLayer : public Module<T> {
	public:
		/// <summary>
		/// Constructs a SoftmaxLayer configured to compute softmax along a specified axis.
		/// </summary>
		/// <typeparam name="T">The element/data type used by the layer (for example, float or double).</typeparam>
		/// <param name="axis">The axis (dimension index) along which the softmax operation will be applied.</param>
		SoftmaxLayer(size_t axis);

		/// <summary>
		/// Applies the softmax activation to an input tensor along the layer's configured axis.
		/// </summary>
		/// <typeparam name="T">Element type of the tensor (e.g., float, double) used for computations.</typeparam>
		/// <param name="input">Input tensor to which softmax will be applied. The tensor shape should match the layer's expected dimensions; softmax is computed along the layer's m_Axis.</param>
		/// <returns>A tensor of the same shape as input where values have been transformed by the softmax function along m_Axis (normalized probabilities along that axis).</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input);

	private:
		size_t m_Axis; /// Axis to apply softmax accros
	};

	/// <summary>
	/// Layer that computes the log-softmax of an input tensor along a specified axis.
	/// </summary>
	/// <typeparam name="T">Element type of the tensors (e.g., float or double).</typeparam>
	template <typename T>
	class LogSoftmaxLayer : public Module<T> {
	public:
		/// <summary>
		/// Constructs a LogSoftmaxLayer and initializes the axis over which to compute the log-softmax.
		/// </summary>
		/// <typeparam name="T">The numeric type used by the layer for computations (e.g., float, double) or the tensor element type.</typeparam>
		/// <param name="axis">Index of the axis (dimension) over which the log-softmax will be computed; stored in the layer as m_Axis.</param>
		LogSoftmaxLayer(size_t axis);

		/// <summary>
		/// Computes the log-softmax of the input tensor along the layer's configured axis.
		/// </summary>
		/// <typeparam name="T">Element type of the tensor (e.g., float, double).</typeparam>
		/// <param name="input">Input tensor whose log-softmax will be computed.</param>
		/// <returns>A tensor of the same shape as the input containing the log-softmax values computed along the layer's axis.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input);

	private:
		size_t m_Axis; /// Axis to apply log-softmax accros
	};
}
#include "activationLayers.inl"