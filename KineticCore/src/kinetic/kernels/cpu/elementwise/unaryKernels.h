/// unaryKernels.h
#pragma once
#include <cstdint>
#include <kernels/common/unaryIterationPlan.h>

namespace Kinetic::Kernels::CPU {
	enum class UnaryKind : uint8_t {
		Power,
		Exp,
		Log,
		Abs, 
		Clamp
	};

	template <typename T>
	void Unary(UnaryKind kind, const T* src, T* dst, const UnaryIterationPlan& plan, T a = {}, T b = {});
}