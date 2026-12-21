/// module.inl
#include <string>
#include "module.h"

namespace Kinetic::NN {
	template <typename T>
	inline void Module<T>::Add(const std::string& name, std::unique_ptr<Module<T>> mod) {
		m_Submodules.emplace_back(RegisteredModule<T>{name, std::move(mod)});
	}
	
	template <typename T>
	inline void Module<T>::Add(std::unique_ptr<Module<T>> mod) {
		Add("layer" + std::to_string(++m_NameCounter), std::move(mod));
	}
	
	template <typename T>
	inline std::vector<std::reference_wrapper<NN::Parameter<T>>> Module<T>::GetParameters(){
		std::vector<std::reference_wrapper<NN::Parameter<T>>> out;
		CollectSubmoduleParameters(out);

		return out;
	}
	
	template <typename T>
	inline std::vector<std::reference_wrapper<const NN::Parameter<T>>> Module<T>::GetParameters() const {
		std::vector<std::reference_wrapper<const NN::Parameter<T>>> out;
		CollectSubmoduleParameters(out);

		return out;
	}
	
	template <typename T>
	inline std::vector<NamedParameter<T>> Module<T>::GetNamedParameters() {
		std::vector<NamedParameter<T>> out;
		CollectNamedSubmoduleParameters("", out);

		return out;
	}
	
	template <typename T>
	inline std::vector<ConstNamedParameter<T>> Module<T>::GetNamedParameters() const {
		std::vector<ConstNamedParameter<T>> out;
		CollectNamedSubmoduleParameters("", out);

		return out;
	}
	
	template <typename T>
	inline void Module<T>::CollectSubmoduleParameters(std::vector<std::reference_wrapper<NN::Parameter<T>>>& out) {
		CollectParameters(out);

		for (const RegisteredModule<T>& sub : m_Submodules) {
			sub.module->CollectSubmoduleParameters(out);
		}
	}
	
	template <typename T>
	inline void Module<T>::CollectSubmoduleParameters(std::vector<std::reference_wrapper<const NN::Parameter<T>>>& out) const {
		CollectParameters(out);

		for (const RegisteredModule<T>& sub : m_Submodules) {
			sub.module->CollectSubmoduleParameters(out);
		}
	}
	
	template <typename T>
	inline void Module<T>::CollectNamedSubmoduleParameters(const std::string& name, std::vector<NamedParameter<T>>& out) {
		CollectNamedParameters(name, out);

		for (RegisteredModule<T>& sub : m_Submodules) {
			std::string childPrefix = (name.empty()) ? sub.name : name + "." + sub.name;

			sub.module->CollectNamedSubmoduleParameters(childPrefix, out);
		}
	}
	
	template <typename T>
	inline void Module<T>::CollectNamedSubmoduleParameters(const std::string& name, std::vector<ConstNamedParameter<T>>& out) const {
		CollectNamedParameters(name, out);

		for (const RegisteredModule<T>& sub : m_Submodules) {
			std::string childPrefix = (name.empty()) ? sub.name : name + "." + sub.name;

			sub.module->CollectNamedSubmoduleParameters(childPrefix, out);
		}
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> Module<T>::operator()(const TensorCore::Tensor<T>& input) {
		return Forward(input);
	}
	
	template <typename T>
	inline void Module<T>::Train() {
		m_IsTraining = true;

		for (RegisteredModule<T>& sub : this->m_Submodules) {
			sub.module->Train();
		}
	}
	
	template <typename T>
	inline void Module<T>::Evaluate() {
		m_IsTraining = false;

		for (RegisteredModule<T>& sub : this->m_Submodules) {
			sub.module->Evaluate();
		}
	}
	
	template <typename T>
	inline bool Module<T>::IsTraining() const {
		return m_IsTraining;
	}
}