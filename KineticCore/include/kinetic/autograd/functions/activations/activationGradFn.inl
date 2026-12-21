 /// activationGradFn.inl
#include <kinetic/operations/scalar/scalar.h>
#include <kinetic/operations/elementwise/elementwise.h>

namespace Kinetic::AutoGrad {
	template <typename T>
	inline ReLUGradFn<T>::ReLUGradFn(std::shared_ptr<TensorCore::TensorImpl<T>> a)
		: GradFn<T>(a)
	{}
	
	template <typename T>
	inline void ReLUGradFn<T>::Backward(const TensorCore::Tensor<T>& gradOutput) {
		TensorCore::Tensor<T> input{ this->inputs[0] };

		if (gradOutput.GetShape() != input.GetShape()) {
			throw std::runtime_error("Activation backward shape mismatch");
		}

		if (!input.RequiresGrad()) {
			return;
		}

		TensorCore::Tensor<T> gradientOut = gradOutput.Detach();
		TensorCore::Tensor<T> gradInput{ input.GetShape(), input.GetAllocator() };


		for (size_t i = 0; i < gradInput.NumElements(); ++i) {
			gradInput[i] = (input[i] > static_cast<T>(0)) ? gradientOut[i] : static_cast<T>(0);
		}

		input.Backward(gradInput);
	}
	
	template <typename T>
	inline LeakyReLUGradFn<T>::LeakyReLUGradFn(std::shared_ptr<TensorCore::TensorImpl<T>> a, T alpha)
		: GradFn<T>(a), alpha(alpha)
	{}
	
	template <typename T>
	inline void LeakyReLUGradFn<T>::Backward(const TensorCore::Tensor<T>& gradOutput) {
		TensorCore::Tensor<T> input{ this->inputs[0] };

		if (gradOutput.GetShape() != input.GetShape()) {
			throw std::runtime_error("Activation backward shape mismatch");
		}

		if (!input.RequiresGrad()) {
			return;
		}

		TensorCore::Tensor<T> gradientOut = gradOutput.Detach();
		TensorCore::Tensor<T> gradInput{ input.GetShape(), input.GetAllocator() };

		size_t size = gradInput.NumElements();

		for (size_t i = 0; i < size; ++i) {
			gradInput[i] = (input[i] > static_cast<T>(0)) ? gradientOut[i] : alpha * gradientOut[i];
		}

		input.Backward(gradInput);
	}
	
	template <typename T>
	inline PReLUGradFn<T>::PReLUGradFn(std::shared_ptr<TensorCore::TensorImpl<T>> a, std::shared_ptr<TensorCore::TensorImpl<T>> alpha)
		: GradFn<T>({ a, alpha })
	{}
	
	template <typename T>
	inline void PReLUGradFn<T>::Backward(const TensorCore::Tensor<T>& gradOutput) {
		TensorCore::Tensor<T> input{ this->inputs[0] };
		TensorCore::Tensor<T> alpha{ this->inputs[1] };

		if (gradOutput.GetShape() != input.GetShape()) {
			throw std::runtime_error("Activation backward shape mismatch");
		}

		TensorCore::Tensor<T> gradientOut = gradOutput.Detach();
		size_t size = input.NumElements();
		size_t alphaSize = alpha.NumElements();

		if (input.RequiresGrad()) {
			TensorCore::Tensor<T> gradInput{ input.GetShape(), input.GetAllocator() };

			if (alphaSize == 1) {
				T alpha_val = alpha[0];
				for (size_t i = 0; i < size; ++i) {
					gradInput[i] = (input[i] > static_cast<T>(0)) ? gradientOut[i] : alpha_val * gradientOut[i];
				}
			}
			else {
				size_t innerDimSize = 1;
				for (size_t d = 2; d < input.Rank(); ++d) {
					innerDimSize *= input.GetShape()[d];
				}
				size_t channelStride = innerDimSize;
				size_t batchStride = alphaSize * channelStride;

				for (size_t i = 0; i < size; ++i) {
					size_t c = (i % batchStride) / channelStride;
					gradInput[i] = (input[i] > static_cast<T>(0)) ? gradientOut[i] : alpha[c] * gradientOut[i];
				}
			}

			input.Backward(gradInput);
		}

		if (alpha.RequiresGrad()) {
			TensorCore::Tensor<T> gradAlpha{ alpha.GetShape(), alpha.GetAllocator() };

			for (size_t c = 0; c < alphaSize; ++c) {
				gradAlpha[c] = static_cast<T>(0);
			}

			if (alphaSize == 1) {
				for (size_t i = 0; i < size; ++i) {
					if (input[i] <= static_cast<T>(0)) {
						gradAlpha[0] += input[i] * gradientOut[i];
					}
				}
			}
			else {
				size_t innerDimSize = 1;
				for (size_t d = 2; d < input.Rank(); ++d) {
					innerDimSize *= input.GetShape()[d];
				}
				size_t channelStride = innerDimSize;
				size_t batchStride = alphaSize * channelStride;

				// Accumulate partial gradients for each specific channel
				for (size_t i = 0; i < size; ++i) {
					if (input[i] <= static_cast<T>(0)) {
						size_t c = (i % batchStride) / channelStride;
						gradAlpha[c] += input[i] * gradientOut[i];
					}
				}
			}

			alpha.Backward(gradAlpha);
		}
	}
	
	template <typename T>
	inline SoftmaxGradFn<T>::SoftmaxGradFn(std::shared_ptr<TensorCore::TensorImpl<T>> a, std::shared_ptr<TensorCore::TensorImpl<T>> output)
		: GradFn<T>(a), m_OutputImpl(output)
	{}
	
	template <typename T>
	inline void SoftmaxGradFn<T>::Backward(const TensorCore::Tensor<T>& gradOutput) {
		static_assert(std::is_floating_point_v<T>, "Softmax requires floating point type");

		TensorCore::Tensor<T> input{ this->inputs[0] };

		if (gradOutput.GetShape() != input.GetShape()) {
			throw std::runtime_error("Activation backward shape mismatch");
		}

		if (!input.RequiresGrad()) {
			return;
		}

		auto lockedOutputImpl = m_OutputImpl.lock();

		if (!lockedOutputImpl) {
			throw std::runtime_error("ERROR: SoftmaxGradFn: Output tensor no longer exists");
		}

		TensorCore::Tensor<T> gradientOut = gradOutput.Detach();
		TensorCore::Tensor<T> output = TensorCore::Tensor<T>{ lockedOutputImpl }.Detach();

		size_t size = input.NumElements();

		T sum = 0;

		for (size_t i = 0; i < size; ++i) {
			sum += gradientOut[i] * output[i];
		}

		TensorCore::Tensor<T> gradInput = Operations::Multiply(output, Operations::ScalarSubtract(gradientOut, sum, false));


		input.Backward(gradInput);
	}
	
	template <typename T>
	inline AxisSoftmaxGradFn<T>::AxisSoftmaxGradFn(std::shared_ptr<TensorCore::TensorImpl<T>> a, std::shared_ptr<TensorCore::TensorImpl<T>> output, size_t axis)
		: GradFn<T>(a), m_OutputImpl(output), m_Axis(axis)
	{}
	
	template <typename T>
	inline void AxisSoftmaxGradFn<T>::Backward(const TensorCore::Tensor<T>& gradOutput) {
		TensorCore::Tensor<T> input{ this->inputs[0] };

		if (gradOutput.GetShape() != input.GetShape()) {
			throw std::runtime_error("Activation backward shape mismatch");
		}

		if (!input.RequiresGrad()) {
			return;
		}

		auto lockedOutputImpl = m_OutputImpl.lock();

		if (!lockedOutputImpl) {
			throw std::runtime_error("ERROR: AxisSoftmaxGradFn: Output tensor no longer exists");
		}

		TensorCore::Tensor<T> gradientOut = gradOutput.Detach();
		TensorCore::Tensor<T> y = TensorCore::Tensor<T>{ lockedOutputImpl }.Detach();

		TensorCore::Tensor<T> gradInput{ input.GetShape(), input.GetAllocator() };
		gradInput.Fill(static_cast<T>(0));

		const std::vector<size_t>& dims = input.Dims();
		size_t rank = input.Rank();

		/// Outer and inner size calculation
		size_t outer = 1;
		for (size_t i = 0; i < m_Axis; ++i) {
			outer *= dims[i];
		}

		size_t inner = 1;
		for (size_t i = m_Axis + 1; i < rank; ++i) {
			inner *= dims[i];
		}

		size_t axisSize = dims[m_Axis];

		for (size_t o = 0; o < outer; ++o) {
			for (size_t i = 0; i < inner; ++i) {
				size_t base = o * axisSize * inner + i;

				T dot = static_cast<T>(0);

				for (size_t j = 0; j < axisSize; ++j) {
					size_t idx = base + j * inner;
					dot += gradientOut[idx] * y[idx];
				}

				for (size_t j = 0; j < axisSize; ++j) {
					size_t idx = base + j * inner;
					gradInput[idx] += y[idx] * (gradientOut[idx] - dot);
				}
			}
		}

		input.Backward(gradInput);
	}
}
