 /// gradientFn.inl

namespace Kinetic::AutoGrad {
	inline GradFn::GradFn(std::shared_ptr<TensorCore::TensorImpl> impl) 
		: inputs {std::move(impl)}
	{}
	
	inline GradFn::GradFn(std::vector<std::shared_ptr<TensorCore::TensorImpl>> gradInput)
		: inputs(std::move(gradInput))
	{}
}