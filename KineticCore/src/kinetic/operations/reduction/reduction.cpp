/// reduction.cpp
#include <limits>
#include <kinetic/operations/scalar/scalarOps.h>
#include <kinetic/operations/reduction/reduction.h>

namespace Kinetic::Operations {
	template <typename T>
	void GlobalSumImpl(const TensorCore::Tensor& A, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		size_t size = A.NumElements();
		T sum = 0;

		for (size_t i = 0; i < size; ++i) {
			sum += src[i];
		}

		dst[0] = sum;
	}

	TensorCore::Tensor GlobalSum(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensor cannot be null");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get global sum of boolean tensor");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ Utils::Shape{1}, type, A.GetDevice(), A.GetAllocator()};

		switch (type) {
		case DType::Float32:
			GlobalSumImpl<float>(A, B);
			break;

		case DType::Float64:
			GlobalSumImpl<double>(A, B);
			break;

		case DType::Int32:
			GlobalSumImpl<int32_t>(A, B);
			break;

		case DType::Int64:
			GlobalSumImpl<int64_t>(A, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	TensorCore::Tensor GlobalMean(const TensorCore::Tensor& A) {
		return ScalarDiv(GlobalSum(A), static_cast<int64_t>(A.NumElements()));
	}

	template <typename T>
	void GlobalMaxImpl(const TensorCore::Tensor& A, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		size_t size = A.NumElements();
		T max = std::numeric_limits<T>::lowest();

		for (size_t i = 0; i < size; ++i) {
			max = (max > src[i]) ? max : src[i];
		}

		dst[0] = max;
	}

	TensorCore::Tensor GlobalMax(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensor cannot be null");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get global max of boolean tensor");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ Utils::Shape{1}, type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			GlobalMaxImpl<float>(A, B);
			break;

		case DType::Float64:
			GlobalMaxImpl<double>(A, B);
			break;

		case DType::Int32:
			GlobalMaxImpl<int32_t>(A, B);
			break;

		case DType::Int64:
			GlobalMaxImpl<int64_t>(A, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	template <typename T>
	void GlobalMinImpl(const TensorCore::Tensor& A, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		size_t size = A.NumElements();
		T min = std::numeric_limits<T>::max();

		for (size_t i = 0; i < size; ++i) {
			min = (min < src[i]) ? min : src[i];
		}

		dst[0] = min;
	}

	TensorCore::Tensor GlobalMin(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensor cannot be null");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get global min of boolean tensor");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ Utils::Shape{1}, type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			GlobalMinImpl<float>(A, B);
			break;

		case DType::Float64:
			GlobalMinImpl<double>(A, B);
			break;

		case DType::Int32:
			GlobalMinImpl<int32_t>(A, B);
			break;

		case DType::Int64:
			GlobalMinImpl<int64_t>(A, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	template <typename T>
	void AxisSumImpl(const TensorCore::Tensor& A, int64_t axis, bool keepDims, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const std::vector<size_t>& dims = A.Dims();
		size_t rank = A.Rank();

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		size_t outer = 1;
		for (size_t i = 0; i < axis; ++i) {
			outer *= dims[i];
		}
		
		size_t inner = 1;
		for (size_t i = axis + 1; i < rank; ++i) {
			inner *= dims[i];
		}
		
		size_t axisSize = dims[axis];

		std::vector<size_t> outCoords(result.Rank());
		
		for (size_t o = 0; o < outer; ++o) {
			for (size_t i = 0; i < inner; ++i) {
				size_t base = o * axisSize * inner + i;
		
				T sum = static_cast<T>(0);
		
				for (size_t j = 0; j < axisSize; ++j) {
					sum += src[base + j * inner];
				}
		
				size_t tmp = o;
		
				for (int b = ((int)axis) - 1; b >= 0; --b) {
					outCoords[b] = tmp % dims[b];
					tmp /= dims[b];
				}
		
				if (keepDims) {
					outCoords[axis] = 0;
				}
		
				tmp = i;
		
				for (int b = ((int)rank) - 1; b > (int)axis; --b) {
					size_t outIdx = (keepDims) ? b : b - 1;
					outCoords[outIdx] = tmp % dims[b];
					tmp /= dims[b];
				}
		
				std::vector<int64_t> finalOutCoords{ outCoords.begin(), outCoords.end() };
				result(finalOutCoords) = sum;
			}
		}
	}

	TensorCore::Tensor AxisSum(const TensorCore::Tensor& A, int64_t axis, bool keepDims) {
		if (axis >= static_cast<int64_t>(A.Rank()) || axis < (-1 * static_cast<int64_t>(A.Rank()))) {
			throw std::out_of_range("ERROR: AxisSum: Axis out of bounds");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get axis sum of boolean tensor");
		}

		if (axis < 0) {
			axis += static_cast<int64_t>(A.Rank());
		}

		const std::vector<size_t>& dims = A.Dims();

		size_t rank = A.Rank();
		
		/// This is assuming that keepDims is fault, and needs to be changed for all axis-based and reduction operations/functions
		std::vector<size_t> outDims = dims;
		
		if (keepDims) {
			outDims[axis] = 1;
		}
		else {
			outDims.erase(outDims.begin() + axis);
		
			if (outDims.empty()) {
				outDims.push_back(1);
			}
		}
		
		DType type = A.DataType();

		TensorCore::Tensor B{ outDims, type, A.GetDevice(), A.GetAllocator()};

		switch (type) {
		case DType::Float32:
			AxisSumImpl<float>(A, axis, keepDims, B);
			break;

		case DType::Float64:
			AxisSumImpl<float>(A, axis, keepDims, B);
			break;

		case DType::Int32:
			AxisSumImpl<int32_t>(A, axis, keepDims, B);
			break;

		case DType::Int64:
			AxisSumImpl<int32_t>(A, axis, keepDims, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	TensorCore::Tensor AxisMean(const TensorCore::Tensor& A, int64_t axis, bool keepDims) {
		size_t dim = A.Dims()[axis + static_cast<int64_t>(A.Rank())];

		return ScalarDiv(AxisSum(A, axis, keepDims), static_cast<int>(dim));
	}

	template <typename T>
	void AxisMaxImpl(const TensorCore::Tensor& A, int64_t axis, bool keepDims, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		const std::vector<size_t>& dims = A.Dims();
		size_t rank = A.Rank();

		/// Outer and inner size calculation
		size_t outer = 1;
		for (size_t i = 0; i < axis; ++i) {
			outer *= dims[i];
		}

		size_t inner = 1;
		for (size_t i = axis + 1; i < rank; ++i) {
			inner *= dims[i];
		}

		size_t axisSize = dims[axis];

		for (size_t o = 0; o < outer; ++o) {
			for (size_t i = 0; i < inner; ++i) {
				size_t base = o * axisSize * inner + i;

				T max = src[base];

				for (size_t j = 1; j < axisSize; ++j) {
					T testVal = src[base + j * inner];
					max = (max > testVal) ? max : testVal;
				}

				dst[o * inner + i] = max;
			}
		}
	}

	TensorCore::Tensor AxisMax(const TensorCore::Tensor& A, int64_t axis, bool keepDims) {
		if (axis >= static_cast<int64_t>(A.Rank()) || axis < (-1 * static_cast<int64_t>(A.Rank()))) {
			throw std::out_of_range("ERROR: AxisSum: Axis out of bounds");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get axis max of boolean tensor");
		}

		if (axis < 0) {
			axis += static_cast<int64_t>(A.Rank());
		}

		const std::vector<size_t>& dims = A.Dims();

		size_t rank = A.Rank();

		/// This is assuming that keepDims is fault, and needs to be changed for all axis-based and reduction operations/functions
		std::vector<size_t> outDims = dims;

		if (keepDims) {
			outDims[axis] = 1;
		}
		else {
			outDims.erase(outDims.begin() + axis);

			if (outDims.empty()) {
				outDims.push_back(1);
			}
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ outDims, type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			AxisMaxImpl<float>(A, axis, keepDims, B);
			break;

		case DType::Float64:
			AxisMaxImpl<double>(A, axis, keepDims, B);
			break;

		case DType::Int32:
			AxisMaxImpl<int32_t>(A, axis, keepDims, B);
			break;

		case DType::Int64:
			AxisMaxImpl<int64_t>(A, axis, keepDims, B);
			break;
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	template <typename T>
	void AxisMinImpl(const TensorCore::Tensor& A, int64_t axis, bool keepDims, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		const std::vector<size_t>& dims = A.Dims();
		size_t rank = A.Rank();

		/// Outer and inner size calculation
		size_t outer = 1;
		for (size_t i = 0; i < axis; ++i) {
			outer *= dims[i];
		}

		size_t inner = 1;
		for (size_t i = axis + 1; i < rank; ++i) {
			inner *= dims[i];
		}

		size_t axisSize = dims[axis];

		for (size_t o = 0; o < outer; ++o) {
			for (size_t i = 0; i < inner; ++i) {
				size_t base = o * axisSize * inner + i;

				T min = src[base];

				for (size_t j = 1; j < axisSize; ++j) {
					T testVal = src[base + j * inner];
					min = (min < testVal) ? min : testVal;
				}

				dst[o * inner + i] = min;
			}
		}
	}

	TensorCore::Tensor AxisMin(const TensorCore::Tensor& A, int64_t axis, bool keepDims) {
		if (axis >= static_cast<int64_t>(A.Rank()) || axis < (-1 * static_cast<int64_t>(A.Rank()))) {
			throw std::out_of_range("ERROR: AxisSum: Axis out of bounds");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get axis min of boolean tensor");
		}

		if (axis < 0) {
			axis += static_cast<int64_t>(A.Rank());
		}

		const std::vector<size_t>& dims = A.Dims();

		size_t rank = A.Rank();

		/// This is assuming that keepDims is fault, and needs to be changed for all axis-based and reduction operations/functions
		std::vector<size_t> outDims = dims;

		if (keepDims) {
			outDims[axis] = 1;
		}
		else {
			outDims.erase(outDims.begin() + axis);

			if (outDims.empty()) {
				outDims.push_back(1);
			}
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ outDims, type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			AxisMinImpl<float>(A, axis, keepDims, B);
			break;

		case DType::Float64:
			AxisMinImpl<double>(A, axis, keepDims, B);
			break;

		case DType::Int32:
			AxisMinImpl<int32_t>(A, axis, keepDims, B);
			break;

		case DType::Int64:
			AxisMinImpl<int64_t>(A, axis, keepDims, B);
			break;
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	template <typename T>
	void GlobalArgmaxImpl(const TensorCore::Tensor& A, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		int64_t* dst = result.DataPtr<int64_t>();
		dst[0] = 0;

		size_t size = A.NumElements();

		for (size_t i = 0; i < size; ++i) {
			dst[0] = (src[dst[0]] > src[i]) ? dst[0] : static_cast<int64_t>(i);
		}
	}

	TensorCore::Tensor GlobalArgmax(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensor cannot be null");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get global argmax of boolean tensor");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ Utils::Shape{1}, DType::Int64, A.GetDevice(), A.GetAllocator()};

		switch (type) {
		case DType::Float32:
			GlobalArgmaxImpl<float>(A, B);
			break;

		case DType::Float64:
			GlobalArgmaxImpl<double>(A, B);
			break;

		case DType::Int32:
			GlobalArgmaxImpl<int32_t>(A, B);
			break;

		case DType::Int64:
			GlobalArgmaxImpl<int64_t>(A, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		return B;
	}

	template <typename T>
	void GlobalArgminImpl(const TensorCore::Tensor& A, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		int64_t* dst = result.DataPtr<int64_t>();
		dst[0] = 0;

		size_t size = A.NumElements();

		for (size_t i = 0; i < size; ++i) {
			dst[0] = (src[dst[0]] < src[i]) ? dst[0] : static_cast<int64_t>(i);
		}
	}

	TensorCore::Tensor GlobalArgmin(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensor cannot be null");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get global argmax of boolean tensor");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ Utils::Shape{1}, DType::Int64, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			GlobalArgminImpl<float>(A, B);
			break;

		case DType::Float64:
			GlobalArgminImpl<double>(A, B);
			break;

		case DType::Int32:
			GlobalArgminImpl<int32_t>(A, B);
			break;

		case DType::Int64:
			GlobalArgminImpl<int64_t>(A, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		return B;
	}

	template <typename T>
	void AxisArgmaxImpl(const TensorCore::Tensor& A, int64_t axis, bool keepDims, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		int64_t* dst = result.DataPtr<int64_t>();

		const std::vector<size_t>& dims = A.Dims();
		size_t rank = A.Rank();

		/// Outer and inner size calculation
		size_t outer = 1;
		for (size_t i = 0; i < axis; ++i) {
			outer *= dims[i];
		}

		size_t inner = 1;
		for (size_t i = axis + 1; i < rank; ++i) {
			inner *= dims[i];
		}

		size_t axisSize = dims[axis];

		for (size_t o = 0; o < outer; ++o) {
			for (size_t i = 0; i < inner; ++i) {
				size_t base = o * axisSize * inner + i;

				size_t maxIdx = 0;
				T max = src[base];

				for (size_t j = 0; j < axisSize; ++j) {
					T testVal = src[base + j * inner];
					if (testVal > max) {
						max = testVal;
						maxIdx = j;
					}
				}

				dst[o * inner + i] = static_cast<int64_t>(maxIdx);
			}
		}
	}

	TensorCore::Tensor AxisArgmax(const TensorCore::Tensor& A, int64_t axis, bool keepDims) {
		if (axis >= static_cast<int64_t>(A.Rank()) || axis < (-1 * static_cast<int64_t>(A.Rank()))) {
			throw std::out_of_range("ERROR: AxisSum: Axis out of bounds");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get axis min of boolean tensor");
		}

		if (axis < 0) {
			axis += static_cast<int64_t>(A.Rank());
		}

		const std::vector<size_t>& dims = A.Dims();

		size_t rank = A.Rank();

		/// This is assuming that keepDims is fault, and needs to be changed for all axis-based and reduction operations/functions
		std::vector<size_t> outDims = dims;

		if (keepDims) {
			outDims[axis] = 1;
		}
		else {
			outDims.erase(outDims.begin() + axis);

			if (outDims.empty()) {
				outDims.push_back(1);
			}
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ outDims, DType::Int64, A.GetDevice(), A.GetAllocator()};

		switch (type) {
		case DType::Float32:
			AxisArgmaxImpl<float>(A, axis, keepDims, B);
			break;

		case DType::Float64:
			AxisArgmaxImpl<double>(A, axis, keepDims, B);
			break;

		case DType::Int32:
			AxisArgmaxImpl<int32_t>(A, axis, keepDims, B);
			break;

		case DType::Int64:
			AxisArgmaxImpl<int64_t>(A, axis, keepDims, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return B;
	}

	template <typename T>
	void AxisArgminImpl(const TensorCore::Tensor& A, int64_t axis, bool keepDims, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		int64_t* dst = result.DataPtr<int64_t>();

		const std::vector<size_t>& dims = A.Dims();
		size_t rank = A.Rank();

		/// Outer and inner size calculation
		size_t outer = 1;
		for (size_t i = 0; i < axis; ++i) {
			outer *= dims[i];
		}

		size_t inner = 1;
		for (size_t i = axis + 1; i < rank; ++i) {
			inner *= dims[i];
		}

		size_t axisSize = dims[axis];

		for (size_t o = 0; o < outer; ++o) {
			for (size_t i = 0; i < inner; ++i) {
				size_t base = o * axisSize * inner + i;

				size_t minIdx = 0;
				T min = src[base];

				for (size_t j = 0; j < axisSize; ++j) {
					T testVal = src[base + j * inner];
					if (testVal < min) {
						min = testVal;
						minIdx = j;
					}
				}

				dst[o * inner + i] = static_cast<int64_t>(minIdx);
			}
		}
	}

	TensorCore::Tensor AxisArgmin(const TensorCore::Tensor& A, int64_t axis, bool keepDims) {
		if (axis >= static_cast<int64_t>(A.Rank()) || axis < (-1 * static_cast<int64_t>(A.Rank()))) {
			throw std::out_of_range("ERROR: AxisSum: Axis out of bounds");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot get axis min of boolean tensor");
		}

		if (axis < 0) {
			axis += static_cast<int64_t>(A.Rank());
		}

		const std::vector<size_t>& dims = A.Dims();

		size_t rank = A.Rank();

		/// This is assuming that keepDims is fault, and needs to be changed for all axis-based and reduction operations/functions
		std::vector<size_t> outDims = dims;

		if (keepDims) {
			outDims[axis] = 1;
		}
		else {
			outDims.erase(outDims.begin() + axis);

			if (outDims.empty()) {
				outDims.push_back(1);
			}
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ outDims, DType::Int64, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			AxisArgminImpl<float>(A, axis, keepDims, B);
			break;

		case DType::Float64:
			AxisArgminImpl<double>(A, axis, keepDims, B);
			break;

		case DType::Int32:
			AxisArgminImpl<int32_t>(A, axis, keepDims, B);
			break;

		case DType::Int64:
			AxisArgminImpl<int64_t>(A, axis, keepDims, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return B;
	}
}
