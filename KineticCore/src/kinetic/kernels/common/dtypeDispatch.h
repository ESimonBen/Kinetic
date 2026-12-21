/// dtypeDispatch.h
#pragma once
#include <kinetic/utils/dataType.h>

namespace Kinetic::Kernels {
	template <typename Fn>
	decltype(auto) DispatchNumeric(DType type, Fn&& fn) {
		switch (type) {
		case DType::Float32:
			return std::forward<Fn>(fn).template operator()<float>();

		case DType::Float64:
			return std::forward<Fn>(fn).template operator()<double>();

		case DType::Int32:
			return std::forward<Fn>(fn).template operator()<int32_t>();

		case DType::Int64:
			return std::forward<Fn>(fn).template operator()<int64_t>();

		case DType::Unknown:
		default:
			throw std::invalid_argument("ERROR: Invalid numerical data type");
		}
	}
}