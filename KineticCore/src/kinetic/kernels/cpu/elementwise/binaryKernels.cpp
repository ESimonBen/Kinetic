/// binaryKernels.cpp
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <kinetic/simd/dispatch.h>
#include <kernels/common/binaryIteration.h>
#include <kernels/cpu/elementwise/binaryKernels.h>

namespace Kinetic::Kernels::CPU {
	template <typename T>
	void Binary(BinaryKind op, const T* a, const T* b, T* out, const BinaryIterationPlan& plan) {
		if (plan.flatContiguous) {
			switch (op) {
			case BinaryKind::Add:
				SIMD::AddDispatch<T>(a, b, out, plan.numElements);
				return;

			case BinaryKind::Subtract:
				SIMD::SubtractDispatch<T>(a, b, out, plan.numElements);
				return;

			case BinaryKind::Multiply:
				SIMD::MultiplyDispatch<T>(a, b, out, plan.numElements);
				return;

			case BinaryKind::Divide:
				SIMD::DivideDispatch<T>(a, b, out, plan.numElements);
				return;
			}
		}

		switch (op) {
		case BinaryKind::Add:
			BinaryStrided(a, b, out, plan, [](T x, T y) { return x + y; });
			return;
		case BinaryKind::Subtract:
			BinaryStrided(a, b, out, plan, [](T x, T y) { return x - y; });
			return;
		case BinaryKind::Multiply:
			BinaryStrided(a, b, out, plan, [](T x, T y) { return x * y; });
			return;
		case BinaryKind::Divide:
			BinaryStrided(a, b, out, plan, [](T x, T y) {
				if constexpr (std::is_integral_v<T>) {
					if (y == 0) {
						throw std::domain_error("Integer division by zero");
					}

					if (x == std::numeric_limits<T>::min() && y == T{ -1 }) {
						throw std::overflow_error("Integer division overflow");
					}
				}

				return x / y;
				}
			);
			return;
		}
	}

#define BINARY_INSTANTIATE(T) \
	template void Binary<T>(BinaryKind, const T*, const T*, T*, const BinaryIterationPlan&); \

	BINARY_INSTANTIATE(float);
	BINARY_INSTANTIATE(double);
	BINARY_INSTANTIATE(int32_t);
	BINARY_INSTANTIATE(int64_t);

#undef BINARY_INSTANTIATE
}