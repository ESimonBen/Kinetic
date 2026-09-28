 /// activationLayers.h
#include <mlCore/operations/activations/activation.h>

namespace MLCore::NN {
	template <typename T>
	inline TensorCore::Tensor<T> ReLULayer<T>::Forward(const TensorCore::Tensor<T>& input) {
		return Operations::ReLU(input);
	}
	
	template <typename T>
	inline LeakyReLULayer<T>::LeakyReLULayer(T alpha)
		: m_Alpha(alpha) {
		if (m_Alpha < static_cast<T>(0)) {
			throw std::invalid_argument("ERROR: LeakyReLULayer: Alpha must be non-negative");
		}
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> LeakyReLULayer<T>::Forward(const TensorCore::Tensor<T>& input) {
		return Operations::LeakyReLU(input, m_Alpha);
	}
	
	template <typename T>
	inline T LeakyReLULayer<T>::Alpha() const {
		return m_Alpha;
	}
	
	template <typename T>
	inline PReLULayer<T>::PReLULayer(size_t numParams, T initVal)
		: m_Alpha(Utils::Shape{ numParams }) {
		m_Alpha.Data().Fill(initVal);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> PReLULayer<T>::Forward(const TensorCore::Tensor<T>& input) {
		return Operations::PReLU(input, m_Alpha.Data());
	}
	
	template <typename T>
	inline void PReLULayer<T>::CollectParameters(std::vector<std::reference_wrapper<Parameter<T>>>& out) {
		out.push_back(std::ref(m_Weight));
	}
	
	template <typename T>
	inline void PReLULayer<T>::CollectParameters(std::vector<std::reference_wrapper<const Parameter<T>>>& out) const {
		out.push_back(std::cref(m_Weight));
	}
	
	template <typename T>
	inline void PReLULayer<T>::CollectNamedParameters(const std::string& name, std::vector<NamedParameter<T>>& out) {
		auto MakeName = [&](const std::string& suffix) {
			return (name.empty()) ? suffix : name + "." + suffix;
		};

		out.emplace_back(MakeName("alpha"), std::ref(m_Alpha));
	}
	
	template <typename T>
	inline void PReLULayer<T>::CollectNamedParameters(const std::string& name, std::vector<ConstNamedParameter<T>>& out) const {
		auto MakeName = [&](const std::string& suffix) {
			return (name.empty()) ? suffix : name + "." + suffix;
			};

		out.emplace_back(MakeName("alpha"), std::cref(m_Alpha));
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> TanhLayer<T>::Forward(const TensorCore::Tensor<T>& input) {
		return Operations::Tanh(input);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> SigmoidLayer<T>::Forward(const TensorCore::Tensor<T>& input) {
		return Operations::Sigmoid(input);
	}
	
	template <typename T>
	inline SoftmaxLayer<T>::SoftmaxLayer(size_t axis)
		: m_Axis(axis)
	{}
	
	template <typename T>
	inline TensorCore::Tensor<T> SoftmaxLayer<T>::Forward(const TensorCore::Tensor<T>& input) {
		return Operations::Softmax(input, m_Axis);
	}
	
	template <typename T>
	inline LogSoftmaxLayer<T>::LogSoftmaxLayer(size_t axis)
		: m_Axis(axis)
	{}
	
	template <typename T>
	inline TensorCore::Tensor<T> LogSoftmaxLayer<T>::Forward(const TensorCore::Tensor<T>& input) {
		return Operations::LogSoftmax(input, m_Axis);
	}
}