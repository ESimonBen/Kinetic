 /// activationLayers.h
#pragma once
#include <kinetic/module/module.h>

namespace Kinetic::NN {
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
		/// <returns>A TensorCore::Tensor containing the element-wise ReLU of the input tensor.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input) override;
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
		/// <returns>A new TensorCore::Tensor containing the element-wise Leaky ReLU output (x >= 0 ? x : m_Alpha * x), allocated with the input's allocator.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input) override;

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
	/// Parametric ReLU (PReLU) neural network layer that applies an elementwise PReLU activation with one or more learnable alpha parameters.
	/// </summary>
	/// <typeparam name="T">Numeric type used for tensor values and layer parameters (e.g., float or double).</typeparam>
	template <typename T>
	class PReLULayer : public Module<T> {
	public:
		/// <summary>
		/// Constructs a PReLULayer and initializes its alpha parameters with a given value.
		/// </summary>
		/// <typeparam name="T">The numeric type of the layer parameters (e.g., float or double).</typeparam>
		/// <param name="numParams">The number of alpha parameters to allocate (size of the layer).</param>
		/// <param name="initVal">The initial value used to fill each alpha parameter.</param>
		PReLULayer(size_t numParams = 1, T initVal = static_cast<T>(0.1));

		/// <summary>
		/// Performs the forward pass of a PReLU layer by applying the Parametric ReLU activation to the input tensor using the layer's alpha parameters.
		/// </summary>
		/// <typeparam name="T">The element type of the tensor (e.g., float, double).</typeparam>
		/// <param name="input">The input tensor to which the PReLU activation will be applied (passed by const reference).</param>
		/// <returns>A tensor of the same shape and element type as the input with the PReLU activation applied.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input) override;

	protected:
		/// <summary>
		/// Appends this layer's parameter references to the provided collection.
		/// </summary>
		/// <typeparam name="T">The numeric/data type used by the layer's Parameter (e.g., float or double).</typeparam>
		/// <param name="out">A vector of reference_wrappers to Parameter that will be modified; the function appends references to this layer's parameters (e.g., m_Weight).</param>
		virtual void CollectParameters(std::vector<std::reference_wrapper<Parameter<T>>>& out) override;

		/// <summary>
		/// Appends this layer's weight parameter to the provided output collection of parameter references.
		/// </summary>
		/// <typeparam name="T">The value type used by the layer and its Parameter objects (e.g., float or double).</typeparam>
		/// <param name="out">A reference to a vector that will receive references (std::reference_wrapper of const Parameters) to the layer's parameters; the function appends the layer's weight parameter to this vector.</param>
		virtual void CollectParameters(std::vector<std::reference_wrapper<const Parameter<T>>>& out) const override;

		/// <summary>
		/// Appends the layer's named parameters to the provided output vector, using the given name as a prefix.
		/// </summary>
		/// <typeparam name="T">Type used by the layer and its parameters (the element type of NamedParameter and m_Alpha).</typeparam>
		/// <param name="name">Prefix to use for parameter names. If empty, the parameter name is used as-is; otherwise the prefix and a '.' are prepended (e.g., prefix + "." + suffix).</param>
		/// <param name="out">Vector to which NamedParameter entries are appended. This function emplaces a NamedParameter for "alpha" bound to the layer's m_Alpha member.</param>
		virtual void CollectNamedParameters(const std::string& name, std::vector<NamedParameter<T>>& out);

		/// <summary>
		/// Appends this layer's named parameters to an output vector, qualifying parameter names with the provided base name. Specifically, it adds the alpha parameter (referencing m_Alpha).
		/// </summary>
		/// <typeparam name="T">Type of the layer's parameters and of the ConstNamedParameter entries (the type of m_Alpha).</typeparam>
		/// <param name="name">Base name used to qualify parameter names. If empty, parameter names are just the suffix (e.g., alpha); otherwise names are prefixed with name + '.' (e.g., name.alpha).</param>
		/// <param name="out">Output vector to which ConstNamedParameter entries are appended. The function emplaces an entry for the alpha parameter and preserves any existing contents.</param>
		virtual void CollectNamedParameters(const std::string& name, std::vector<ConstNamedParameter<T>>& out) const;

	private:
		Parameter<T> m_Alpha; /// Member variable that holds an alpha parameter.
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
		/// <returns>A TensorCore::Tensor containing the element-wise tanh of the input tensor, allocated using the input's allocator.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input) override;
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
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input) override;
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
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input) override;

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
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& input) override;

	private:
		size_t m_Axis; /// Axis to apply log-softmax accros
	};
}
#include "activationLayers.inl"