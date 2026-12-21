/// lossLayers.h
#pragma once
#include <kinetic/operations/loss/loss.h>

namespace Kinetic::NN {
	/// <summary>
	/// Invokes the loss layer's forward computation to produce a loss tensor from predictions and targets.
	/// </summary>
	/// <typeparam name="T">The element type of the tensors (e.g., float, double) used for predictions, targets, and the resulting loss.</typeparam>
	template <typename T>
	class LossLayer {
	public:
		/// <summary>
		/// Virtual defaulted destructor for the LossLayer class.
		/// </summary>
		virtual ~LossLayer() = default;

		/// <summary>
		/// Abstract forward operation that produces a tensor result from predicted and target tensors. Implementations must override this method.
		/// </summary>
		/// <param name="pred">A tensor containing the predicted values (input to the forward operation).</param>
		/// <param name="target">A tensor containing the target or ground-truth values (input to the forward operation).</param>
		/// <returns>A Tensor containing the result of the forward operation as defined by the overriding implementation.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) = 0;


		/// <summary>
		/// Call operator that forwards prediction and target tensors to the layer's Forward method to compute the loss/output.
		/// </summary>
		/// <typeparam name="T">Element type stored in the tensors (e.g., float, double).</typeparam>
		/// <param name="pred">Const reference to the predicted tensor (model output).</param>
		/// <param name="target">Const reference to the target/ground-truth tensor.</param>
		/// <returns>A TensorCore::Tensor containing the loss or layer output produced by Forward(pred, target).</returns>
		TensorCore::Tensor<T> operator()(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target);
	};

	/// <summary>
	/// Mean Squared Error (MSE) loss layer template that computes the elementwise squared error between predicted and target tensors and reduces it according to the specified axis and reduction configuration.
	/// </summary>
	/// <typeparam name="T">The element type of the tensors (e.g., float or double).</typeparam>
	template <typename T>
	class MSELayer : public LossLayer<T> {
	public:
		/// <summary>
		/// Constructs an MSELayer instance with the specified reduction axis and configuration. Validates the axis and throws on invalid values.
		/// </summary>
		/// <typeparam name="T">The numeric type used by the layer (element/data type handled by MSELayer).</typeparam>
		/// <param name="axis">The axis along which to compute the reduction. Use a non-negative index to select an axis, or -1 to indicate the default (final) axis. Values less than -1 are invalid and cause an exception.</param>
		/// <param name="config">An Operations::Reduction value that specifies the reduction configuration to use for this layer.</param>
		MSELayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean);

		/// <summary>
		/// Computes the mean squared error (MSE) between prediction and target tensors using the layer's configuration and axis.
		/// </summary>
		/// <typeparam name="T">Element type of the tensor (for example, float or double).</typeparam>
		/// <param name="pred">Const reference to the tensor of predicted values. Must have a shape compatible with target.</param>
		/// <param name="target">Const reference to the tensor of ground-truth values. Must have a shape compatible with pred.</param>
		/// <returns>A Tensor containing the computed mean squared error. If m_Axis == -1 the MSE is computed across all elements according to m_Config; otherwise it is computed along the configured axis (m_Axis) using m_Config, so the result shape depends on the axis and configuration.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis; /// Member 64-bit signed integer that stores an axis value or index.
		Operations::Reduction m_Config; /// Holds reduction configuration settings for loss functions.
	};

	/// <summary>
	/// A layer that computes the Mean Absolute Error (MAE) between predicted and target tensors, optionally reduced along a specified axis using the configured reduction mode.
	/// </summary>
	/// <typeparam name="T">The numeric element type of the tensors (e.g., float or double).</typeparam>
	template <typename T>
	class MAELayer : public LossLayer<T> {
	public:
		/// <summary>
		/// Constructs an MAELayer with the specified reduction axis and configuration. Initializes member variables and throws std::runtime_error if axis is negative and not equal to -1.
		/// </summary>
		/// <typeparam name="T">The data type of the layer's elements.</typeparam>
		/// <param name="axis">The axis index to reduce. Must be non-negative or -1 to indicate the final axis; any other negative value causes a std::runtime_error.</param>
		/// <param name="config">Reduction configuration (Operations::Reduction) that specifies the reduction operation and related settings.</param>
		MAELayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean);

		/// <summary>
		/// Computes the mean absolute error (MAE) between predicted and target tensors, using the layer's configuration to determine the reduction axis.
		/// </summary>
		/// <typeparam name="T">Element type of the tensor (e.g., float, double) returned in the result.</typeparam>
		/// <param name="pred">Const reference to the tensor of predicted values. Must have a shape compatible with target.</param>
		/// <param name="target">Const reference to the tensor of ground-truth values. Must have a shape compatible with pred.</param>
		/// <returns>A Tensor containing the mean absolute error. If m_Axis == -1 the function uses the default/configured reduction from m_Config; otherwise it reduces along the axis given by m_Axis.</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis; /// Member 64-bit signed integer that stores an axis value or index.
		Operations::Reduction m_Config; /// Holds reduction configuration settings for loss functions.
	};

	/// <summary>
	/// Computes the binary cross-entropy (BCE) loss between predicted values and target labels.
	/// </summary>
	/// <typeparam name="T">Numeric element type for the tensors (for example float or double).</typeparam>
	template <typename T>
	class BCELayer : public LossLayer<T> {
	public:
		/// <summary>
		/// Constructs a BCELayer with the specified axis and reduction configuration. Validates the axis: must be >= 0 or -1 to indicate the default/final axis; otherwise throws std::runtime_error.
		/// </summary>
		/// <typeparam name="T">The element or tensor value type used by the layer.</typeparam>
		/// <param name="axis">Axis index to apply the layer's operation. Must be non-negative or -1 to indicate the default/final axis.</param>
		/// <param name="config">Reduction configuration (Operations::Reduction) that controls how outputs are reduced (e.g., sum, mean).</param>
		BCELayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean);

		/// <summary>
		/// Computes the binary cross-entropy loss between prediction and target tensors. If m_Axis == -1 the loss is computed using m_Config for the full tensor; otherwise the loss is computed along the specified axis (converted to size_t) with m_Config.
		/// </summary>
		/// <typeparam name="T">Element type of the tensors (e.g., float or double).</typeparam>
		/// <param name="pred">Prediction tensor (const reference). Must have the same shape as target; typically contains predicted probabilities.</param>
		/// <param name="target">Target (ground-truth) tensor (const reference). Must have the same shape as pred.</param>
		/// <returns>A Tensor containing the binary cross-entropy loss. The exact shape and reduction behavior depend on m_Axis and m_Config (e.g., a scalar loss or per-axis losses).</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis; /// Member 64-bit signed integer that stores an axis value or index.
		Operations::Reduction m_Config; /// Holds reduction configuration settings for loss functions.
	};

	/// <summary>
	/// Template layer that computes binary cross-entropy loss from logits (combines sigmoid + BCE) for predicted logits and target values. Inherits from LossLayer and supports specifying the reduction and computation axis.
	/// </summary>
	/// <typeparam name="T">Numeric type of the tensor elements (for example, float or double).</typeparam>
	template <typename T>
	class BCELogitsLayer : public LossLayer<T> {
	public:
		/// <summary>
		/// Initializes a BCELogitsLayer with the given axis and reduction configuration. Throws std::runtime_error if axis is negative and not equal to -1 (where -1 denotes the final axis).
		/// </summary>
		/// <typeparam name="T">The data type used by the layer (e.g., float, double, or a custom numeric type).</typeparam>
		/// <param name="axis">Index of the axis to operate on. Must be non-negative or -1 to indicate the final axis.</param>
		/// <param name="config">Reduction configuration of type Operations::Reduction that specifies how reductions are applied.</param>
		BCELogitsLayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean);

		/// <summary>
		/// Computes the binary cross-entropy (BCE) loss from logits between the prediction and target tensors. The computation is controlled by the layer's configuration and axis: when m_Axis == -1 a default path is used; otherwise m_Axis is cast to size_t and used as the computation axis.
		/// </summary>
		/// <typeparam name="T">Element type of the tensors (e.g., float or double).</typeparam>
		/// <param name="pred">Const reference to the tensor of predicted logits. Shape must be compatible with target.</param>
		/// <param name="target">Const reference to the tensor of target labels / ground truth. Shape must be compatible with pred.</param>
		/// <returns>A Tensor containing the computed BCE loss. The output shape and reduction behavior depend on the layer's m_Config and the effective axis (m_Axis).</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis; /// Member 64-bit signed integer that stores an axis value or index.
		Operations::Reduction m_Config; /// Holds reduction configuration settings for loss functions.
	};

	/// <summary>
	/// Cross-entropy loss layer that computes the cross-entropy between predictions and targets. Inherits from LossLayer and provides a Forward method to evaluate the loss.
	/// </summary>
	/// <typeparam name="T">Numeric data type for tensor elements (e.g., float or double).</typeparam>
	template <typename T>
	class CELayer : public LossLayer<T> {
	public:
		/// <summary>
		/// Constructs a CELayer, initializes the reduction axis and configuration, and validates the axis value (throws on invalid axis).
		/// </summary>
		/// <typeparam name="T">The numeric/data type used by the layer for computations.</typeparam>
		/// <param name="axis">Index of the axis to reduce over. Must be non-negative or -1 to indicate the final axis; otherwise a std::runtime_error is thrown.</param>
		/// <param name="config">Reduction configuration (Operations::Reduction) that determines how the reduction is performed.</param>
		/// <param name="avgOverClasses">If true, average results over classes; if false, do not average over classes.</param>
		CELayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean, bool avgOverClasses = false);

		/// <summary>
		/// Computes the cross-entropy loss between predicted and target tensors using the layer's configuration. If m_Axis == -1, the overload without an explicit axis is used; otherwise the specified axis is used.
		/// </summary>
		/// <typeparam name="T">The element type of the tensors (for example float or double).</typeparam>
		/// <param name="pred">Const reference to the predicted tensor (probabilities or logits). Shape should be compatible with target.</param>
		/// <param name="target">Const reference to the target tensor (labels as one-hot vectors or distributions). Shape should match pred.</param>
		/// <returns>A Tensor containing the computed cross-entropy values. The exact shape and whether values are averaged depends on the layer configuration (m_Axis, m_Config, m_AvgOverClasses).</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis; /// Member 64-bit signed integer that stores an axis value or index.
		Operations::Reduction m_Config; /// Holds reduction configuration settings for loss functions.
		bool m_AvgOverClasses; /// Boolean flag determining if classes should be averages
	};

	/// <summary>
	/// Layer that computes cross-entropy loss from logits (unnormalized scores) along a specified axis.
	/// </summary>
	/// <typeparam name="T">Element type of input/output tensors and computed loss (for example float or double).</typeparam>
	template <typename T>
	class CELogitsLayer : public LossLayer<T> {
	public:
		/// <summary>
		/// Constructs a CELogitsLayer instance, initializing the axis, reduction configuration, and averaging behavior. Throws std::runtime_error if axis is negative and not -1.
		/// </summary>
		/// <typeparam name="T">Element type used by the layer (e.g., numeric or tensor element type).</typeparam>
		/// <param name="axis">Index of the axis to operate on. Must be non-negative or -1 to indicate the final axis; if negative and not -1 a std::runtime_error is thrown.</param>
		/// <param name="config">Reduction configuration (Operations::Reduction) that controls the reduction behavior for the layer.</param>
		/// <param name="avgOverClasses">If true, average the result over classes; if false, do not average over classes.</param>
		CELogitsLayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean, bool avgOverClasses = false);

		/// <summary>
		/// Compute cross-entropy loss from logits between predicted and target tensors using the layer's configuration. Selects an overload of Operations::CrossEntropyWithLogits based on the layer member m_Axis.
		/// </summary>
		/// <typeparam name="T">Numeric element type of the tensors (e.g., float or double).</typeparam>
		/// <param name="pred">Const reference to a tensor of predicted logits. Shape must be compatible with target; element type is T.</param>
		/// <param name="target">Const reference to a tensor of target labels or target distributions (e.g., one-hot or probabilities). Shape must match pred; element type is T.</param>
		/// <returns>A TensorCore::Tensor containing the cross-entropy loss values. Exact reduction/shape is determined by the layer's configuration (m_Config), the m_AvgOverClasses flag, and whether m_Axis is used (if m_Axis == -1 the axis-specific overload is not used).</returns>
		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis; /// Member 64-bit signed integer that stores an axis value or index.
		Operations::Reduction m_Config; /// Holds reduction configuration settings for loss functions.
		bool m_AvgOverClasses; /// Boolean flag determining if classes should be averages
	};
}

#include "lossLayers.inl"