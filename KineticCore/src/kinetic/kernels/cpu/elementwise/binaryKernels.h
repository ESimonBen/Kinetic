/// binaryKernels.h
#pragma once
#include <cstdint>
#include <kernels/common/binaryIterationPlan.h>

namespace Kinetic::Kernels::CPU {
	enum class BinaryKind : uint8_t {
		Add,
		Subtract,
		Multiply,
		Divide
	};

	template <typename T>
	void Binary(BinaryKind op, const T* a, const T* b, T* out, const BinaryIterationPlan& plan);
}