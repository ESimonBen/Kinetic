/// unaryIterationPlan.h
#pragma once
#include <kinetic/tensor/tensor.h>

namespace Kinetic::Kernels {
	struct UnaryIterationPlan {
		Utils::Shape shape;
		std::vector<size_t> strides;
		size_t numElements = 0;
		bool flatContiguous = false;
	};

	static UnaryIterationPlan MakeUnaryIterationPlan(const TensorCore::Tensor& tensor) {
		return { tensor.GetShape(), tensor.Strides(), tensor.NumElements(), tensor.IsContiguous() };
	}

	template <typename T, typename Fn>
	void UnaryStrided(const T* src, T* dst, const UnaryIterationPlan& plan, Fn&& op) {
		const size_t rank = plan.shape.Rank();

		for (size_t i = 0; i < plan.numElements; ++i) {
			size_t remaining = i, offset = 0;

			for (size_t d = rank; d-- > 0;) {
				const size_t coord = remaining % plan.shape[d];
				remaining /= plan.shape[d];
				offset += coord * plan.strides[d];
			}

			dst[i] = op(src[offset]);
		}
	}
}