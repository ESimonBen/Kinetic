/// lossLayers.h
#pragma once
#include <mlCore/operations/loss/loss.h>

namespace MLCore::NN {
	template <typename T>
	class LossLayer {
	public:
		virtual ~LossLayer() = default;

		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) = 0;

		TensorCore::Tensor<T> operator()(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target);
	};

	template <typename T>
	class MSELayer : public LossLayer<T> {
	public:
		MSELayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean);

		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis;
		Operations::Reduction m_Config;
	};

	template <typename T>
	class MAELayer : public LossLayer<T> {
	public:
		MAELayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean);

		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis;
		Operations::Reduction m_Config;
	};

	template <typename T>
	class BCELayer : public LossLayer<T> {
	public:
		BCELayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean);

		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis;
		Operations::Reduction m_Config;
	};

	template <typename T>
	class BCELogitsLayer : public LossLayer<T> {
	public:
		BCELogitsLayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean);

		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis;
		Operations::Reduction m_Config;
	};

	template <typename T>
	class CELayer : public LossLayer<T> {
	public:
		CELayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean, bool avgOverClasses = false);

		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis;
		Operations::Reduction m_Config;
		bool m_AvgOverClasses;
	};

	template <typename T>
	class CELogitsLayer : public LossLayer<T> {
	public:
		CELogitsLayer(int64_t axis = -1, Operations::Reduction config = Operations::Reduction::Mean, bool avgOverClasses = false);

		virtual TensorCore::Tensor<T> Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) override;

	private:
		int64_t m_Axis;
		Operations::Reduction m_Config;
		bool m_AvgOverClasses;
	};
}

#include "lossLayers.inl"