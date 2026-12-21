/// lossLayers.inl
#include "lossLayers.h"

namespace Kinetic::NN {
	template <typename T>
	inline TensorCore::Tensor<T> LossLayer<T>::operator()(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) {
		return Forward(pred, target);
	}
	
	template <typename T>
	inline MSELayer<T>::MSELayer(int64_t axis, Operations::Reduction config)
		: m_Axis(axis), m_Config(config) {
		if (m_Axis < 0 && m_Axis != -1) {
			throw std::runtime_error("ERROR: Either specify an axis or default to final axis");
		}
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> MSELayer<T>::Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) {
		if (m_Axis == -1) {
			return Operations::MeanSquaredError(pred, target, m_Config);
		}

		return Operations::MeanSquaredError(pred, target, static_cast<size_t>(m_Axis), m_Config);
	}
	
	template <typename T>
	inline MAELayer<T>::MAELayer(int64_t axis, Operations::Reduction config)
		: m_Axis(axis), m_Config(config) {
		if (m_Axis < 0 && m_Axis != -1) {
			throw std::runtime_error("ERROR: Either specify an axis or default to final axis");
		}
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> MAELayer<T>::Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) {
		if (m_Axis == -1) {
			return Operations::MeanAbsoluteError(pred, target, m_Config);
		}

		return Operations::MeanAbsoluteError(pred, target, static_cast<size_t>(m_Axis), m_Config);
	}
	
	template <typename T>
	inline BCELayer<T>::BCELayer(int64_t axis, Operations::Reduction config)
		: m_Axis(axis), m_Config(config) {
		if (m_Axis < 0 && m_Axis != -1) {
			throw std::runtime_error("ERROR: Either specify an axis or default to final axis");
		}
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> BCELayer<T>::Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) {
		if (m_Axis == -1) {
			return Operations::BinaryCrossEntropy(pred, target, m_Config);
		}

		return Operations::BinaryCrossEntropy(pred, target, static_cast<size_t>(m_Axis), m_Config);
	}
	
	template <typename T>
	inline BCELogitsLayer<T>::BCELogitsLayer(int64_t axis, Operations::Reduction config)
		: m_Axis(axis), m_Config(config) {
		if (m_Axis < 0 && m_Axis != -1) {
			throw std::runtime_error("ERROR: Either specify an axis or default to final axis");
		}
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> BCELogitsLayer<T>::Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) {
		if (m_Axis == -1) {
			return Operations::BinaryCrossEntropyWithLogits(pred, target, m_Config);
		}

		return Operations::BinaryCrossEntropyWithLogits(pred, target, static_cast<size_t>(m_Axis), m_Config);
	}
	
	template <typename T>
	inline CELayer<T>::CELayer(int64_t axis, Operations::Reduction config, bool avgOverClasses)
		: m_Axis(axis), m_Config(config), m_AvgOverClasses(avgOverClasses) {
		if (m_Axis < 0 && m_Axis != -1) {
			throw std::runtime_error("ERROR: Either specify an axis or default to final axis");
		}
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> CELayer<T>::Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) {
		if (m_Axis == -1) {
			return Operations::CrossEntropy(pred, target, m_Config, m_AvgOverClasses);
		}

		return Operations::CrossEntropy(pred, target, m_Axis, m_Config, m_AvgOverClasses);
	}
	
	template <typename T>
	inline CELogitsLayer<T>::CELogitsLayer(int64_t axis, Operations::Reduction config, bool avgOverClasses)
		: m_Axis(axis), m_Config(config), m_AvgOverClasses(avgOverClasses) {
		if (m_Axis < 0 && m_Axis != -1) {
			throw std::runtime_error("ERROR: Either specify an axis or default to final axis");
		}
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> CELogitsLayer<T>::Forward(const TensorCore::Tensor<T>& pred, const TensorCore::Tensor<T>& target) {
		if (m_Axis == -1) {
			return Operations::CrossEntropyWithLogits(pred, target, m_Config, m_AvgOverClasses);
		}

		return Operations::CrossEntropyWithLogits(pred, target, m_Axis, m_Config, m_AvgOverClasses);
	}
}