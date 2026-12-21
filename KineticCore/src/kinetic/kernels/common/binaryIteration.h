/// binaryIteration.h
#pragma once
#include "binaryIterationPlan.h"

namespace Kinetic::Kernels {
	template <typename T, typename BinaryOp>
	void BinaryStrided(const T* a, const T* b, T* out, const BinaryIterationPlan& plan, BinaryOp&& op) {
		size_t rank = plan.info.shape.Rank();

		for (size_t linear = 0; linear < plan.numElements; ++linear) {
			size_t remaining = linear;

			size_t offsetA = 0;
			size_t offsetB = 0;

			for (size_t d = rank; d-- > 0;) {
				size_t dimension = plan.info.shape[d];
				size_t coordinate = remaining % dimension;

				remaining /= dimension;

				offsetA += coordinate * plan.info.strideA[d];
				offsetB += coordinate * plan.info.strideB[d];
			}

			out[linear] = op(a[offsetA], b[offsetB]);
		}
	}
}