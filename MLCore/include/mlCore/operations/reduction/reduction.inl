 /// reduction.inl
#include <limits>
#include <concepts>
#include <stdexcept>
#include <mlCore/operations/scalar/scalar.h>
#include <mlCore/operations/operatorOverloads.h>
#include <mlCore/autograd/functions/reduction/reductionGradFn.h>

namespace MLCore::Operations {
	template <typename T>
	inline TensorCore::Tensor<T> GlobalSum(const TensorCore::Tensor<T>& A) {
		static_assert(std::is_arithmetic_v<T>, "ERROR: T must be an arithmetic type");

		Memory::ArenaAllocator& allocator = A.GetAllocator();
		TensorCore::Tensor<T> result{ {1}, allocator };

		if (A.IsEmpty()) {
			result[0] = static_cast<T>(0);
		}
		else {
			T sum = static_cast<T>(0);
			const size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				sum += A[i];
			}

			result[0] = sum;
		}

		if (A.RequiresGrad()) {
			result.SetRequiresGrad(true);
			result.SetGradFn(std::make_shared<AutoGrad::GlobalSumGradFn<T>>(A.GetImpl()));
		}

		return result;
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> GlobalMean(const TensorCore::Tensor<T>& A) {
		static_assert(std::is_floating_point_v<T>, "ERROR: T must be a floating point type");

		size_t size = A.NumElements();

		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: GlobalMean: Tensor was empty");
		}

		TensorCore::Tensor<T> result = ScalarDivide(GlobalSum(A), static_cast<T>(size), false);

		return result;
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> GlobalMax(const TensorCore::Tensor<T>& A) {
		static_assert(std::totally_ordered<T>, "ERROR: T must be totally ordered");

		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: GlobalMax: Tensor is empty");
		}

		const size_t size = A.NumElements();
		T max = A[0];

		Memory::ArenaAllocator& allocator = A.GetAllocator();
		TensorCore::Tensor<T> result{ {1}, allocator };

		for (size_t i = 1; i < size; ++i) {
			max = (max > A[i]) ? max : A[i];
		}

		result[0] = max;

		if (A.RequiresGrad()) {
			result.SetRequiresGrad(true);
			result.SetGradFn(std::make_shared<AutoGrad::GlobalMaxGradFn<T>>(A.GetImpl(), max));
		}

		return result;
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> GlobalMin(const TensorCore::Tensor<T>& A) {
		static_assert(std::totally_ordered<T>, "ERROR: T must be totally ordered");

		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: GlobalMin: Tensor is empty");
		}

		const size_t size = A.NumElements();
		T min = A[0];

		Memory::ArenaAllocator& allocator = A.GetAllocator();
		TensorCore::Tensor<T> result{ {1}, allocator };

		for (size_t i = 1; i < size; ++i) {
			min = (min < A[i]) ? min : A[i];
		}

		result[0] = min;

		if (A.RequiresGrad()) {
			result.SetRequiresGrad(true);
			result.SetGradFn(std::make_shared<AutoGrad::GlobalMinGradFn<T>>(A.GetImpl(), min));
		}

		return result;
	}
	
	template <typename T>
	TensorCore::Tensor<T> AxisSum(const TensorCore::Tensor<T>& A, int64_t axis, bool keepDims) {
		if (axis >= static_cast<int64_t>(A.Rank()) || axis < (-1 * static_cast<int64_t>(A.Rank()))) {
			throw std::out_of_range("ERROR: AxisSum: Axis out of bounds");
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

		Memory::ArenaAllocator& allocator = A.GetAllocator();
		TensorCore::Tensor<T> result{ outDims, allocator };

		// Outer and inner size calculation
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
					sum += A[base + j * inner];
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

		if (A.RequiresGrad()) {
			result.SetRequiresGrad(true);
			result.SetGradFn(std::make_shared<AutoGrad::AxisSumGradFn<T>>(A.GetImpl(), static_cast<size_t>(axis), keepDims));
		}

		return result;
	}
	
	template <typename T>
	TensorCore::Tensor<T> AxisMean(const TensorCore::Tensor<T>& A, size_t axis, bool keepDims) {
		if (axis >= A.Rank()) {
			throw std::out_of_range("ERROR: AxisMean: Axis out of bounds");
		}

		size_t axisSize = A.Dims()[axis];

		TensorCore::Tensor<T> result = ScalarDivide(AxisSum(A, axis, keepDims), static_cast<T>(axisSize), false);

		if (A.RequiresGrad()) {
			result.SetRequiresGrad(true);
		}

		return result;
	}
	
	template <typename T>
	TensorCore::Tensor<T> AxisMax(const TensorCore::Tensor<T>& A, size_t axis, bool keepDims) {
		if (axis >= A.Rank()) {
			throw std::out_of_range("ERROR: AxisMax: Axis out of bounds");
		}

		const std::vector<size_t>& dims = A.Dims();
		size_t rank = A.Rank();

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

		Memory::ArenaAllocator& allocator = A.GetAllocator();

		TensorCore::Tensor<T> result{ outDims, allocator };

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

				T max = A[base];

				for (size_t j = 1; j < axisSize; ++j) {
					T testVal = A[base + j * inner];
					max = (max > testVal) ? max : testVal;
				}

				result[o * inner + i] = max;
			}
		}

		if (A.RequiresGrad()) {
			result.SetRequiresGrad(true);
			result.SetGradFn(std::make_shared<AutoGrad::AxisMaxGradFn<T>>(A.GetImpl(), axis, keepDims));
		}

		return result;
	}
	
	template <typename T>
	TensorCore::Tensor<T> AxisMin(const TensorCore::Tensor<T>& A, size_t axis, bool keepDims) {
		if (axis >= A.Rank()) {
			throw std::out_of_range("ERROR: AxisMin: Axis out of bounds");
		}

		const std::vector<size_t>& dims = A.Dims();
		size_t rank = A.Rank();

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

		Memory::ArenaAllocator& allocator = A.GetAllocator();
		TensorCore::Tensor<T> result{ outDims, allocator };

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

				T min = A[base];

				for (size_t j = 0; j < axisSize; ++j) {
					T testVal = A[base + j * inner];
					min = (min < testVal) ? min : testVal;
				}

				result[o * inner + i] = min;
			}
		}

		if (A.RequiresGrad()) {
			result.SetRequiresGrad(true);
			result.SetGradFn(std::make_shared<AutoGrad::AxisMinGradFn<T>>(A.GetImpl(), axis, keepDims));
		}

		return result;
	}

	template <typename T>
	inline TensorCore::Tensor<int64_t> GlobalArgmax(const TensorCore::Tensor<T>& A) {
		static_assert(std::totally_ordered<T>, "ERROR: T must be totally ordered");

		const size_t size = A.NumElements();
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: GlobalMax: Tensor is empty");
		}

		Memory::ArenaAllocator& allocator = A.GetAllocator();
		TensorCore::Tensor<int64_t> result{ {1}, allocator };
		result[0] = 0;

		for (size_t i = 0; i < size; ++i) {
			result[0] = (A[result[0]] > A[i]) ? result[0] : static_cast<int64_t>(i);
		}

		result.SetRequiresGrad(false);

		return result;
	}

	template <typename T>
	inline TensorCore::Tensor<int64_t> GlobalArgmin(const TensorCore::Tensor<T>& A) {
		return -(GlobalArgmax(-A));
	}

	template <typename T>
	inline TensorCore::Tensor<int64_t> AxisArgmax(const TensorCore::Tensor<T>& A, size_t axis, bool keepDims) {
		if (axis >= A.Rank()) {
			throw std::out_of_range("ERROR: AxisArgmax: Axis out of bounds");
		}

		const std::vector<size_t>& dims = A.Dims();
		size_t rank = A.Rank();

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

		Memory::ArenaAllocator& allocator = A.GetAllocator();
		TensorCore::Tensor<int64_t> result{ outDims, allocator };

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
				T max = A[base];

				for (size_t j = 0; j < axisSize; ++j) {
					T testVal = A[base + j * inner];
					if (testVal > max) {
						max = testVal;
						maxIdx = j;
					}
				}

				result[o * inner + i] = static_cast<int64_t>(maxIdx);
			}
		}

		result.SetRequiresGrad(false);

		return result;
	}

	template <typename T>
	inline TensorCore::Tensor<int64_t> AxisArgmin(const TensorCore::Tensor<T>& A, size_t axis, bool keepDims) {
		return -(AxisArgmax(-A, axis, keepDims));
	}
}