/// unaryKernels.cpp
#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <type_traits>
#include <kinetic/simd/dispatch.h>
#include <kernels/cpu/elementwise/unaryKernels.h>

namespace Kinetic::Kernels::CPU {
	template <typename T>
	void Unary(UnaryKind kind, const T* src, T* dst, const UnaryIterationPlan& plan, T a, T b) {
		if (plan.flatContiguous) {
			if (kind == UnaryKind::Power) {
				SIMD::PowerDispatch(src, a, dst, plan.numElements);
				return;
			}

			if (kind == UnaryKind::Exp) {
				SIMD::ExpDispatch(src, dst, plan.numElements);
				return;
			}

			if (kind == UnaryKind::Exp) {
				SIMD::LogDispatch(src, dst, plan.numElements);
				return;
			}

			if (kind == UnaryKind::Abs) {
				for (size_t i = 0; i < plan.numElements; ++i) {
					dst[i] = (src[i] < 0) ? -src[i] : src[i];
				}

				return;
			}

			if (kind == UnaryKind::Clamp) {
				for (size_t i = 0; i < plan.numElements; ++i) {
					T maxOfMin = (src[i] < a) ? a : src[i];
					T minOfMax = (maxOfMin > b) ? b : maxOfMin;

					dst[i] = minOfMax;
				}

				return;
			}
		}

		switch (kind) {
		case UnaryKind::Power:
			UnaryStrided(src, dst, plan, [a](T x) { return static_cast<T>(std::pow(x, a)); });
			return;

		case UnaryKind::Exp:
			UnaryStrided(src, dst, plan, [](T x) { return static_cast<T>(std::exp(x)); });
			return;

		case UnaryKind::Log:
			UnaryStrided(src, dst, plan, [](T x) { return static_cast<T>(std::log(x)); });
			return;

		case UnaryKind::Abs:
			UnaryStrided(src, dst, plan, [](T x) { 
					if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
						if (x == std::numeric_limits<T>::min()) {
							throw std::overflow_error("ERROR: Signed integer minimum is not representable");
						}
					}

					return static_cast<T>(std::abs(x)); 
				}
			);
			return;

		case UnaryKind::Clamp:
			if (a > b) {
				throw std::invalid_argument("ERROR: min > max");
			}

			UnaryStrided(src, dst, plan, [a, b](T x) { return static_cast<T>(std::clamp(x, a, b)); });
			return;

		default:
			throw std::runtime_error("ERROR: Unknown unary operation kind");
		}
	}

#define UNARY_INSTANTIATE(T) \
	template void Unary<T>(UnaryKind, const T*, T*, const UnaryIterationPlan&, T, T); \

	UNARY_INSTANTIATE(float);
	UNARY_INSTANTIATE(double);
	UNARY_INSTANTIATE(int32_t);
	UNARY_INSTANTIATE(int64_t);

#undef UNARY_INSTANTIATE
}