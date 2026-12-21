/// binaryIterationPlan.h
#pragma once
#include <vector>
#include <utility>
#include <cstddef>
#include <kinetic/utils/shape.h>
#include <kinetic/tensor/tensor.h>
#include <kinetic/operations/broadcast/broadcast.h>

namespace Kinetic::Kernels {
	struct BinaryIterationPlan {
		BroadcastInfo info;
		size_t numElements = 0;
		bool flatContiguous = false;
	};

	static BinaryIterationPlan MakeBinaryIterationPlan(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		BroadcastInfo info = ComputeBroadcast(A.GetShape(), A.Strides(), B.GetShape(), B.Strides());

		BinaryIterationPlan plan;
		plan.numElements = info.shape.NumElements();
		plan.info = std::move(info);
		plan.flatContiguous = (A.GetShape() == plan.info.shape && B.GetShape() == plan.info.shape) && (A.IsContiguous() && B.IsContiguous());

		return plan;
	}
}