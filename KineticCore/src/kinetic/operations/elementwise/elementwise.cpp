/// elementwise.cpp
#include <kinetic/simd/dispatch.h>	
#include <kernels/common/dtypeDispatch.h>
#include <kinetic/memory/allocatorPolicy.h>
#include <kernels/cpu/elementwise/binaryKernels.h>
#include <kinetic/operations/broadcast/broadcast.h>
#include <kinetic/operations/elementwise/elementwise.h>

namespace Kinetic::Operations {
	TensorCore::Tensor Add(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Addition between boolean tensors is forbidden");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		DType type = TensorCore::ResultType(A, B);
		Device device = A.GetDevice();

		auto lhs = (A.DataType() == type) ? A : A.To(type);
		auto rhs = (B.DataType() == type) ? B : B.To(type);

		auto plan = Kernels::MakeBinaryIterationPlan(lhs, rhs);

		TensorCore::Tensor out{ plan.info.shape, type, device, resultAllocator };

		switch (device.type) {
		case DeviceType::CPU:
			Kernels::DispatchNumeric(type, [&]<typename T>() {
				Kernels::CPU::Binary<T>(Kernels::CPU::BinaryKind::Add, lhs.DataPtr<T>(), rhs.DataPtr<T>(), out.DataPtr<T>(), plan);
			});
			break;

		case DeviceType::GPU:
			throw std::runtime_error("ERROR: GPU backend not implemented");
		}

		if (A.RequiresGrad() || B.RequiresGrad()) {
			out.SetRequiresGrad(true);
		}

		return out;
	}

	TensorCore::Tensor Subtract(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Subtraction between boolean tensors is forbidden");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type = TensorCore::ResultType(A, B);
		Device device = A.GetDevice();

		auto lhs = (A.DataType() == type) ? A : A.To(type);
		auto rhs = (B.DataType() == type) ? B : B.To(type);

		auto plan = Kernels::MakeBinaryIterationPlan(lhs, rhs);

		TensorCore::Tensor out{ plan.info.shape, type, device, resultAllocator};

		switch (device.type) {
		case DeviceType::CPU:
			Kernels::DispatchNumeric(type, [&]<typename T>() {
				Kernels::CPU::Binary<T>(Kernels::CPU::BinaryKind::Subtract, lhs.DataPtr<T>(), rhs.DataPtr<T>(), out.DataPtr<T>(), plan);
			});
			break;

		case DeviceType::GPU:
			throw std::runtime_error("ERROR: GPU backend not implemented");
		}


		if (A.RequiresGrad() || B.RequiresGrad()) {
			out.SetRequiresGrad(true);
		}

		return out;
	}

	TensorCore::Tensor Multiply(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Multiplication between boolean tensors is forbidden");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type = TensorCore::ResultType(A, B);
		Device device = A.GetDevice();

		auto lhs = (A.DataType() == type) ? A : A.To(type);
		auto rhs = (B.DataType() == type) ? B : B.To(type);

		auto plan = Kernels::MakeBinaryIterationPlan(lhs, rhs);

		TensorCore::Tensor out{ plan.info.shape, type, device, resultAllocator };

		switch (device.type) {
		case DeviceType::CPU:
			Kernels::DispatchNumeric(type, [&]<typename T>() {
				Kernels::CPU::Binary<T>(Kernels::CPU::BinaryKind::Multiply, lhs.DataPtr<T>(), rhs.DataPtr<T>(), out.DataPtr<T>(), plan);
			});
			break;

		case DeviceType::GPU:
			throw std::runtime_error("ERROR: GPU backend not implemented");
		}


		if (A.RequiresGrad() || B.RequiresGrad()) {
			out.SetRequiresGrad(true);
		}

		return out;
	}

	TensorCore::Tensor Divide(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Division between boolean tensors is forbidden");
		}
		
		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type;

		if ((A.DataType() == DType::Float64 || B.DataType() == DType::Float64) || (A.DataType() == DType::Int64 || B.DataType() == DType::Int64)) {
			type = DType::Float64;
		}
		else {
			type = DType::Float32;
		}

		Device device = A.GetDevice();

		auto lhs = (A.DataType() == type) ? A : A.To(type);
		auto rhs = (B.DataType() == type) ? B : B.To(type);

		auto plan = Kernels::MakeBinaryIterationPlan(lhs, rhs);

		TensorCore::Tensor out{ plan.info.shape, type, device, resultAllocator };

		switch (device.type) {
		case DeviceType::CPU:
			Kernels::DispatchNumeric(type, [&]<typename T>() {
				Kernels::CPU::Binary<T>(Kernels::CPU::BinaryKind::Divide, lhs.DataPtr<T>(), rhs.DataPtr<T>(), out.DataPtr<T>(), plan);
			});
			break;

		case DeviceType::GPU:
			throw std::runtime_error("ERROR: GPU backend not implemented");
		}


		if (A.RequiresGrad() || B.RequiresGrad()) {
			out.SetRequiresGrad(true);
		}

		return out;
	}

	template <typename T>
	void PowerImpl(const TensorCore::Tensor& A, const Utils::Scalar& power, TensorCore::Tensor& B) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T pow = power.To<T>();
		T* dst = B.DataPtr<T>();
		size_t size = A.NumElements();

		if (A.IsContiguous()) {
			SIMD::PowerDispatch<T>(src, pow, dst, size);
		}
		else {
			const auto& shape = A.GetShape();
			const auto& stridesA = A.Strides();
			const auto& stridesB = B.Strides();

			size_t rank = A.Rank();

			std::vector<size_t> indices(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t aOffset = 0;
				size_t bOffset = 0;

				for (size_t d = 0; d < rank; ++d) {
					aOffset += indices[d] * stridesA[d];
					bOffset += indices[d] * stridesB[d];
				}

				dst[bOffset] = std::pow(src[aOffset], pow);

				for (int64_t d = static_cast<int64_t>(rank - 1); d >= 0; --d) {
					indices[d]++;

					if (indices[d] < shape[d]) {
						break;
					}

					indices[d] = 0;
				}
			}
		}
	}

	TensorCore::Tensor Power(const TensorCore::Tensor& A, const Utils::Scalar& power) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not implemented yet");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Power with boolean tensors is forbidden");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			PowerImpl<float>(A, power, B);
			break;

		case DType::Float64:
			PowerImpl<double>(A, power, B);
			break;

		case DType::Int32:
			PowerImpl<int32_t>(A, power, B);
			break;

		case DType::Int64:
			PowerImpl<int64_t>(A, power, B);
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
	void ExpImpl(const TensorCore::Tensor& A, TensorCore::Tensor& B) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = B.DataPtr<T>();
		size_t size = A.NumElements();

		if (A.IsContiguous()) {
			SIMD::ExpDispatch<T>(src, dst, A.NumElements());
		}
		else {
			const auto& shape = A.GetShape();
			const auto& stridesA = A.Strides();
			const auto& stridesB = B.Strides();

			size_t rank = A.Rank();

			std::vector<size_t> indices(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t aOffset = 0;
				size_t bOffset = 0;

				for (size_t d = 0; d < rank; ++d) {
					aOffset += indices[d] * stridesA[d];
					bOffset += indices[d] * stridesB[d];
				}

				dst[bOffset] = std::exp(src[aOffset]);

				for (int64_t d = static_cast<int64_t>(rank - 1); d >= 0; --d) {
					indices[d]++;

					if (indices[d] < shape[d]) {
						break;
					}

					indices[d] = 0;
				}
			}
		}
	}

	TensorCore::Tensor Exp(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not implemented yet");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Exponentiation of boolean tensors is forbidden");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			ExpImpl<float>(A, B);
			break;

		case DType::Float64:
			ExpImpl<double>(A, B);
			break;

		case DType::Int32:
			ExpImpl<int32_t>(A, B);
			break;

		case DType::Int64:
			ExpImpl<int64_t>(A, B);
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
	void LogImpl(const TensorCore::Tensor& A, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();
		size_t size = A.NumElements();

		if (A.IsContiguous()) {
			SIMD::LogDispatch<T>(src, dst, A.NumElements());
		}
		else {
			const auto& shape = A.GetShape();
			const auto& stridesA = A.Strides();
			const auto& stridesB = result.Strides();

			size_t rank = A.Rank();

			std::vector<size_t> indices(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t aOffset = 0;
				size_t bOffset = 0;

				for (size_t d = 0; d < rank; ++d) {
					aOffset += indices[d] * stridesA[d];
					bOffset += indices[d] * stridesB[d];
				}

				dst[bOffset] = std::log(src[aOffset]);

				for (int64_t d = static_cast<int64_t>(rank - 1); d >= 0; --d) {
					indices[d]++;

					if (indices[d] < shape[d]) {
						break;
					}

					indices[d] = 0;
				}
			}
		}
	}

	TensorCore::Tensor Log(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not implemented yet");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Logarithm of boolean tensors is forbidden");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			LogImpl<float>(A, B);
			break;

		case DType::Float64:
			LogImpl<double>(A, B);
			break;

		case DType::Int32:
			LogImpl<int32_t>(A, B);
			break;

		case DType::Int64:
			LogImpl<int64_t>(A, B);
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
	void AbsImpl(const TensorCore::Tensor& A, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		size_t size = A.NumElements();

		if (A.IsContiguous()) {
			for (size_t i = 0; i < size; ++i) {
				dst[i] = (src[i] < 0) ? -src[i] : src[i];
			}
		}
		else {
			const auto& shape = A.GetShape();
			const auto& stridesA = A.Strides();
			const auto& stridesB = result.Strides();

			size_t rank = A.Rank();

			std::vector<size_t> indices(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t aOffset = 0;
				size_t bOffset = 0;

				for (size_t d = 0; d < rank; ++d) {
					aOffset += indices[d] * stridesA[d];
					bOffset += indices[d] * stridesB[d];
				}

				dst[bOffset] = (src[aOffset] < 0) ? -src[aOffset] : src[aOffset];

				for (int64_t d = static_cast<int64_t>(rank - 1); d >= 0; --d) {
					indices[d]++;

					if (indices[d] < shape[d]) {
						break;
					}

					indices[d] = 0;
				}
			}
		}
	}

	TensorCore::Tensor Abs(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not implemented yet");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Absolute value of boolean tensors is forbidden");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			AbsImpl<float>(A, B);
			break;

		case DType::Float64:
			AbsImpl<double>(A, B);
			break;

		case DType::Int32:
			AbsImpl<int32_t>(A, B);
			break;

		case DType::Int64:
			AbsImpl<int64_t>(A, B);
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
	void ClampImpl(const TensorCore::Tensor& A, const Utils::Scalar& min, const Utils::Scalar& max, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		size_t size = A.NumElements();
		T minVal = min.To<T>();
		T maxVal = max.To<T>();

		if (A.IsContiguous()) {
			for (size_t i = 0; i < size; ++i) {
				T inp = src[i];
				dst[i] = std::min(std::max(inp, minVal), maxVal);
			}
		}
		else {
			const auto& shape = A.GetShape();
			const auto& stridesA = A.Strides();
			const auto& stridesB = result.Strides();

			size_t rank = A.Rank();

			std::vector<size_t> indices(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t aOffset = 0;
				size_t bOffset = 0;

				for (size_t d = 0; d < rank; ++d) {
					aOffset += indices[d] * stridesA[d];
					bOffset += indices[d] * stridesB[d];
				}

				T inp = src[aOffset];
				dst[bOffset] = std::min(std::max(inp, minVal), maxVal);

				for (int64_t d = static_cast<int64_t>(rank - 1); d >= 0; --d) {
					indices[d]++;

					if (indices[d] < shape[d]) {
						break;
					}

					indices[d] = 0;
				}
			}
		}
	}

	TensorCore::Tensor Clamp(const TensorCore::Tensor& A, const Utils::Scalar& min, const Utils::Scalar& max) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not implemented yet");
		}

		if (A.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Clamping of boolean tensors is forbidden");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			ClampImpl<float>(A, min, max, B);
			break;

		case DType::Float64:
			ClampImpl<double>(A, min, max, B);
			break;

		case DType::Int32:
			ClampImpl<int32_t>(A, min, max, B);
			break;

		case DType::Int64:
			ClampImpl<int64_t>(A, min, max, B);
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

	/*template <typename T>
	void EqualImpl(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, const BroadcastInfo& info) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* srcA = A.DataPtr<T>();
		const T* srcB = B.DataPtr<T>();
		bool* dst = result.DataPtr<bool>();

		size_t size = A.NumElements();
		T tolerance = static_cast<T>(1e-5);

		if (A.GetShape() == B.GetShape() && (A.IsContiguous() && B.IsContiguous())) {
			for (size_t i = 0; i < size; ++i) {
				bool condition = (std::abs(srcA[i] - srcB[i]) <= tolerance);
				dst[i] = condition;
			}
		}
		else {
			for (size_t i = 0; i < size; ++i) {
				size_t idxA = 0, idxB = 0, tmp = i;

				for (size_t j = 0; j < result.Rank(); ++j) {
					size_t dimIndex = tmp / result.Strides()[j];
					tmp %= result.Strides()[j];

					idxA += dimIndex * info.strideA[j];
					idxB += dimIndex * info.strideB[j];
				}

				dst[i] = (std::abs(srcA[idxA] - srcB[idxB]) <= tolerance);
			}
		}
	}

	template <>
	void EqualImpl<bool>(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, const BroadcastInfo& info) {
		if (A.DataType() != DTypeOf<bool>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const bool* srcA = A.DataPtr<bool>();
		const bool* srcB = B.DataPtr<bool>();
		bool* dst = result.DataPtr<bool>();

		size_t size = A.NumElements();

		if (A.GetShape() == B.GetShape() && (A.IsContiguous() && B.IsContiguous())) {
			for (size_t i = 0; i < size; ++i) {
				dst[i] = srcA[i] == srcB[i];
			}
		}
		else {
			for (size_t i = 0; i < size; ++i) {
				size_t idxA = 0, idxB = 0, tmp = i;

				for (size_t j = 0; j < result.Rank(); ++j) {
					size_t dimIndex = tmp / result.Strides()[j];
					tmp %= result.Strides()[j];

					idxA += dimIndex * info.strideA[j];
					idxB += dimIndex * info.strideB[j];
				}

				dst[i] = srcA[idxA] == srcB[idxB];
			}
		}
	}

	TensorCore::Tensor Equal(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}
		
		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type = TensorCore::ResultType(A, B);

		TensorCore::Tensor newA = A.To(type);
		TensorCore::Tensor newB = B.To(type);

		auto info = ComputeBroadcast(A.GetShape(), A.Strides(), B.GetShape(), B.Strides());

		TensorCore::Tensor C{ info.shape, DType::Bool, A.GetDevice(), resultAllocator };

		switch (type) {
		case DType::Float32:
			EqualImpl<float>(newA, newB, C, info);
			break;

		case DType::Float64:
			EqualImpl<double>(newA, newB, C, info);
			break;

		case DType::Int32:
			EqualImpl<int32_t>(newA, newB, C, info);
			break;

		case DType::Int64:
			EqualImpl<int64_t>(newA, newB, C, info);
			break;

		case DType::Bool:
			EqualImpl<bool>(newA, newB, C, info);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		C.SetRequiresGrad(false);

		return C;
	}

	template <typename T>
	void NotEqualImpl(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, const BroadcastInfo& info) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* srcA = A.DataPtr<T>();
		const T* srcB = B.DataPtr<T>();
		bool* dst = result.DataPtr<bool>();

		size_t size = A.NumElements();
		T tolerance = static_cast<T>(1e-5);

		if (A.GetShape() == B.GetShape() && (A.IsContiguous() && B.IsContiguous())) {
			for (size_t i = 0; i < size; ++i) {
				bool condition = (std::abs(srcA[i] - srcB[i]) > tolerance);
				dst[i] = condition;
			}
		}
		else {
			for (size_t i = 0; i < size; ++i) {
				size_t idxA = 0, idxB = 0, tmp = i;

				for (size_t j = 0; j < result.Rank(); ++j) {
					size_t dimIndex = tmp / result.Strides()[j];
					tmp %= result.Strides()[j];

					idxA += dimIndex * info.strideA[j];
					idxB += dimIndex * info.strideB[j];
				}

				dst[i] = (std::abs(srcA[i] - srcB[i]) > tolerance);
			}
		}
	}

	template <>
	void NotEqualImpl<bool>(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, const BroadcastInfo& info) {
		if (A.DataType() != DTypeOf<bool>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const bool* srcA = A.DataPtr<bool>();
		const bool* srcB = B.DataPtr<bool>();
		bool* dst = result.DataPtr<bool>();

		size_t size = A.NumElements();

		if (A.IsContiguous() && B.IsContiguous()) {
			for (size_t i = 0; i < size; ++i) {
				dst[i] = (srcA[i] != srcB[i]);
			}
		}
		else {
			for (size_t i = 0; i < size; ++i) {
				size_t idxA = 0, idxB = 0, tmp = i;

				for (size_t j = 0; j < result.Rank(); ++j) {
					size_t dimIndex = tmp / result.Strides()[j];
					tmp %= result.Strides()[j];

					idxA += dimIndex * info.strideA[j];
					idxB += dimIndex * info.strideB[j];
				}

				dst[i] = srcA[idxA] != srcB[idxB];
			}
		}
	}

	TensorCore::Tensor NotEqual(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}
		
		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type = TensorCore::ResultType(A, B);

		TensorCore::Tensor newA = A.To(type);
		TensorCore::Tensor newB = B.To(type);

		auto info = ComputeBroadcast(A.GetShape(), A.Strides(), B.GetShape(), B.Strides());

		TensorCore::Tensor C{ info.shape, DType::Bool, A.GetDevice(), resultAllocator };

		switch (type) {
		case DType::Float32:
			NotEqualImpl<float>(newA, newB, C, info);
			break;

		case DType::Float64:
			NotEqualImpl<double>(newA, newB, C, info);
			break;

		case DType::Int32:
			NotEqualImpl<int32_t>(newA, newB, C, info);
			break;

		case DType::Int64:
			NotEqualImpl<int64_t>(newA, newB, C, info);
			break;

		case DType::Bool:
			NotEqualImpl<bool>(newA, newB, C, info);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return C;
	}

	template <typename T>
	void GreaterThanImpl(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, const BroadcastInfo& info) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* srcA = A.DataPtr<T>();
		const T* srcB = B.DataPtr<T>();
		bool* dst = result.DataPtr<bool>();

		size_t size = A.NumElements();
		T tolerance = static_cast<T>(1e-5);

		if (A.GetShape() == B.GetShape() && (A.IsContiguous() && B.IsContiguous())) {
			for (size_t i = 0; i < size; ++i) {
				dst[i] = srcA[i] > (srcB[i] + tolerance);
			}
		}
		else {
			for (size_t i = 0; i < size; ++i) {
				size_t idxA = 0, idxB = 0, tmp = i;

				for (size_t j = 0; j < result.Rank(); ++j) {
					size_t dimIndex = tmp / result.Strides()[j];
					tmp %= result.Strides()[j];

					idxA += dimIndex * info.strideA[j];
					idxB += dimIndex * info.strideB[j];
				}

				dst[i] = srcA[idxA] > (srcB[idxB] + tolerance);
			}
		}
	}

	TensorCore::Tensor GreaterThan(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Inequalities between boolean tensors are forbidden");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type = TensorCore::ResultType(A, B);

		TensorCore::Tensor newA = A.To(type);
		TensorCore::Tensor newB = B.To(type);

		auto info = ComputeBroadcast(A.GetShape(), A.Strides(), B.GetShape(), B.Strides());

		TensorCore::Tensor C{ info.shape, DType::Bool, A.GetDevice(), resultAllocator };

		switch (type) {
		case DType::Float32:
			GreaterThanImpl<float>(newA, newB, C, info);
			break;

		case DType::Float64:
			GreaterThanImpl<double>(newA, newB, C, info);
			break;

		case DType::Int32:
			GreaterThanImpl<int32_t>(newA, newB, C, info);
			break;

		case DType::Int64:
			GreaterThanImpl<int64_t>(newA, newB, C, info);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return C;
	}

	template <typename T>
	void LessThanImpl(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, const BroadcastInfo& info) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* srcA = A.DataPtr<T>();
		const T* srcB = B.DataPtr<T>();
		bool* dst = result.DataPtr<bool>();

		size_t size = A.NumElements();
		T tolerance = static_cast<T>(1e-5);

		if (A.GetShape() == B.GetShape() && (A.IsContiguous() && B.IsContiguous())) {
			for (size_t i = 0; i < size; ++i) {
				dst[i] = (srcB[i] - srcA[i]) > tolerance;
			}
		}
		else {
			for (size_t i = 0; i < size; ++i) {
				size_t idxA = 0, idxB = 0, tmp = i;

				for (size_t j = 0; j < result.Rank(); ++j) {
					size_t dimIndex = tmp / result.Strides()[j];
					tmp %= result.Strides()[j];

					idxA += dimIndex * info.strideA[j];
					idxB += dimIndex * info.strideB[j];
				}

				dst[i] = (srcB[idxA] - srcA[idxB]) > tolerance;
			}
		}
	}

	TensorCore::Tensor LessThan(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Inequalities between boolean tensors are forbidden");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type = TensorCore::ResultType(A, B);

		TensorCore::Tensor newA = A.To(type);
		TensorCore::Tensor newB = B.To(type);

		auto info = ComputeBroadcast(A.GetShape(), A.Strides(), B.GetShape(), B.Strides());

		TensorCore::Tensor C{ info.shape, DType::Bool, A.GetDevice(), resultAllocator };

		switch (type) {
		case DType::Float32:
			LessThanImpl<float>(newA, newB, C, info);
			break;

		case DType::Float64:
			LessThanImpl<double>(newA, newB, C, info);
			break;

		case DType::Int32:
			LessThanImpl<int32_t>(newA, newB, C, info);
			break;

		case DType::Int64:
			LessThanImpl<int64_t>(newA, newB, C, info);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return C;
	}

	template <typename T>
	void GreaterThanOrEqualImpl(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, const BroadcastInfo& info) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* srcA = A.DataPtr<T>();
		const T* srcB = B.DataPtr<T>();
		bool* dst = result.DataPtr<bool>();

		size_t size = A.NumElements();
		T tolerance = static_cast<T>(1e-5);

		if (A.GetShape() == B.GetShape() && (A.IsContiguous() && B.IsContiguous())) {
			for (size_t i = 0; i < size; ++i) {
				dst[i] = (srcA[i] - srcB[i]) >= -tolerance;
			}
		}
		else {
			for (size_t i = 0; i < size; ++i) {
				size_t idxA = 0, idxB = 0, tmp = i;

				for (size_t j = 0; j < result.Rank(); ++j) {
					size_t dimIndex = tmp / result.Strides()[j];
					tmp %= result.Strides()[j];

					idxA += dimIndex * info.strideA[j];
					idxB += dimIndex * info.strideB[j];
				}

				dst[i] = (srcA[i] - srcB[i]) >= -tolerance;
			}
		}
	}

	TensorCore::Tensor GreaterThanOrEqual(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Inequalities between boolean tensors are forbidden");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type = TensorCore::ResultType(A, B);

		TensorCore::Tensor newA = A.To(type);
		TensorCore::Tensor newB = B.To(type);

		auto info = ComputeBroadcast(A.GetShape(), A.Strides(), B.GetShape(), B.Strides());

		TensorCore::Tensor C{ info.shape, DType::Bool, A.GetDevice(), resultAllocator };

		switch (type) {
		case DType::Float32:
			GreaterThanOrEqualImpl<float>(newA, newB, C, info);
			break;

		case DType::Float64:
			GreaterThanOrEqualImpl<double>(newA, newB, C, info);
			break;

		case DType::Int32:
			GreaterThanOrEqualImpl<int32_t>(newA, newB, C, info);
			break;

		case DType::Int64:
			GreaterThanOrEqualImpl<int64_t>(newA, newB, C, info);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return C;
	}

	template <typename T>
	void LessThanOrEqualImpl(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, const BroadcastInfo& info) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* srcA = A.DataPtr<T>();
		const T* srcB = B.DataPtr<T>();
		bool* dst = result.DataPtr<bool>();

		size_t size = A.NumElements();
		T tolerance = static_cast<T>(1e-5);

		if (A.GetShape() == B.GetShape() && (A.IsContiguous() && B.IsContiguous())) {
			for (size_t i = 0; i < size; ++i) {
				T absVal = (srcA[i] - srcB[i]) < 0 ? -(srcA[i] - srcB[i]) : (srcA[i] - srcB[i]);
				dst[i] = (srcA[i] < srcB[i]) || (absVal <= tolerance);
			}
		}
		else {
			for (size_t i = 0; i < size; ++i) {
				size_t idxA = 0, idxB = 0, tmp = i;

				for (size_t j = 0; j < result.Rank(); ++j) {
					size_t dimIndex = tmp / result.Strides()[j];
					tmp %= result.Strides()[j];

					idxA += dimIndex * info.strideA[j];
					idxB += dimIndex * info.strideB[j];
				}

				T absVal = (srcA[idxA] - srcB[idxB]) < 0 ? -(srcA[idxA] - srcB[idxB]) : (srcA[idxA] - srcB[idxB]);
				dst[i] = (srcA[idxA] < srcB[idxB]) || (absVal <= tolerance);
			}
		}
	}

	TensorCore::Tensor LessThanOrEqual(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operands must share a device");
		}

		if (A.GetDevice() != Device::CPU() || B.GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU backends not made yet");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Inequalities between boolean tensors are forbidden");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		if (!CanBroadcast(A.GetShape(), B.GetShape())) {
			throw std::runtime_error("ERROR: Tensor shapes cannot broadcast");
		}

		DType type = TensorCore::ResultType(A, B);

		TensorCore::Tensor newA = A.To(type);
		TensorCore::Tensor newB = B.To(type);

		auto info = ComputeBroadcast(A.GetShape(), A.Strides(), B.GetShape(), B.Strides());

		TensorCore::Tensor C{ info.shape, DType::Bool, A.GetDevice(), resultAllocator };

		switch (type) {
		case DType::Float32:
			LessThanOrEqualImpl<float>(newA, newB, C, info);
			break;

		case DType::Float64:
			LessThanOrEqualImpl<double>(newA, newB, C, info);
			break;

		case DType::Int32:
			LessThanOrEqualImpl<int32_t>(newA, newB, C, info);
			break;

		case DType::Int64:
			LessThanOrEqualImpl<int64_t>(newA, newB, C, info);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return C;
	}*/
}