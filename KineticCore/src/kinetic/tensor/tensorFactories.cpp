/// tensorFactories.cpp
#include <kinetic/tensor/tensorFactories.h>
#include <kinetic/memory/allocatorPolicy.h>
#include <kinetic/memory/allocatorRegistry.h>

namespace Kinetic::TensorCore {
	Tensor Zeros(const Utils::Shape& shape, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		Tensor result{ shape, type, device, allocator, requiresGrad };

		if (result.DataType() == DType::Bool) {
			result.Fill(false);
			return result;
		}

		result.Fill(0);
		return result;
	}

	Tensor Zeros(std::initializer_list<size_t> dims, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		return Zeros(Utils::Shape{ dims }, type, device, allocator, requiresGrad);
	}

	Tensor Ones(const Utils::Shape& shape, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		Tensor result{ shape, type, device, allocator, requiresGrad };

		if (result.DataType() == DType::Bool) {
			result.Fill(true);
			return result;
		}

		result.Fill(1);
		return result;
	}

	Tensor Ones(std::initializer_list<size_t> dims, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		return Ones(Utils::Shape{ dims }, type, device, allocator, requiresGrad);
	}

	Tensor Custom(const Utils::Shape& shape, Utils::Scalar value, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		if (value.Type() == DType::Bool) {
			type = DType::Bool;
		}

		Tensor result{ shape, type, device, allocator, requiresGrad };
		result.Fill(value);
		return result;
	}

	Tensor Custom(std::initializer_list<size_t> dims, Utils::Scalar value, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		return Custom(Utils::Shape{ dims }, value, type, device, allocator, requiresGrad);
	}

	template <typename T>
	void RandIntImpl(T start, T end, Tensor& random) {
		if (random.DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		T* randomData = random.DataPtr<T>();
		size_t size = random.NumElements();

		auto& gen = Runtime::MLContext::GetRNG();
		std::uniform_int_distribution<T> dist(start, end - 1);

		for (size_t i = 0; i < size; ++i) {
			randomData[i] = dist(gen);
		}
	}

	Tensor RandInt(const Utils::Scalar& start, const Utils::Scalar& end, const Utils::Shape& shape, DType type, Device device, Memory::AllocatorHandle allocator) {
		if (type != DType::Int32 && type != DType::Int64) {
			throw std::invalid_argument("ERROR: RandomInt only accepts integer types");
		}

		Tensor random{ shape, type, device, allocator };

		switch (type) {
		case DType::Int32:
			RandIntImpl<int32_t>(start.To<int32_t>(), end.To<int32_t>(), random);
			break;

		case DType::Int64:
			RandIntImpl<int64_t>(start.To<int64_t>(), end.To<int64_t>(), random);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return random;
	}

	Tensor RandInt(const Utils::Scalar& start, const Utils::Scalar& end, std::initializer_list<size_t> dims, DType type, Device device, Memory::AllocatorHandle allocator) {
		return RandInt(start, end, Utils::Shape{ dims }, type, device, allocator);
	}

	Tensor RandInt(const Utils::Scalar& end, const Utils::Shape& shape, DType type, Device device, Memory::AllocatorHandle allocator) {
		return RandInt(0, end, shape, type, device, allocator);
	}

	Tensor RandInt(const Utils::Scalar& end, std::initializer_list<size_t> dims, DType type, Device device, Memory::AllocatorHandle allocator) {
		return RandInt(0, end, dims, type, device, allocator);
	}

	template <typename T>
	void RandImpl(T start, T end, Tensor& random) {
		if (random.DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		T* randomData = random.DataPtr<T>();
		size_t size = random.NumElements();

		auto& gen = Runtime::MLContext::GetRNG();
		std::uniform_real_distribution<T> dist(start, end);

		for (size_t i = 0; i < size; ++i) {
			randomData[i] = dist(gen);
		}
	}

	Tensor Rand(const Utils::Scalar& start, const Utils::Scalar& end, const Utils::Shape& shape, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		if (type != DType::Float32 && type != DType::Float64) {
			throw std::invalid_argument("ERROR: Random only accepts floating-point types");
		}

		Tensor random{ shape, type, device, allocator, requiresGrad };

		switch (type) {
		case DType::Float32:
			RandImpl<float>(start.To<float>(), end.To<float>(), random);
			break;

		case DType::Float64:
			RandImpl<double>(start.To<double>(), end.To<double>(), random);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return random;
	}

	Tensor Rand(const Utils::Scalar& start, const Utils::Scalar& end, std::initializer_list<size_t> dims, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		return Rand(start, end, Utils::Shape{ dims }, type, device, allocator, requiresGrad);
	}

	Tensor Rand(const Utils::Shape& shape, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		return Rand(0.0, 1.0, shape, type, device, allocator, requiresGrad);
	}

	Tensor Rand(std::initializer_list<size_t> dims, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		return Rand(0.0, 1.0, dims, type, device, allocator, requiresGrad);
	}

	Tensor Range(const Utils::Scalar& start, const Utils::Scalar& end, Utils::Scalar stepSize, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		if (type == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot create a range of booleans");
		}
		
		if (stepSize == 0) {
			throw std::runtime_error("ERROR: Step size cannot be 0");
		}

		if (start == end || (start < end && stepSize < 0) || (start > end && stepSize > 0)) {
			Tensor empty{ Utils::Shape(), type };
			return empty;
		}

		Utils::Scalar size = (start < end) ? ((end - start) + stepSize - 1) / stepSize : ((end - start) + stepSize + 1) / stepSize;

		Tensor result{ {static_cast<size_t>(size.To<int64_t>())}, type, device, allocator, requiresGrad };
		result.FillRange(start, stepSize);

		return result;
	}

	Tensor LinSpace(const Utils::Scalar& start, const Utils::Scalar& end, int64_t numElements, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		if (type == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot create a linspace of booleans");
		}

		if (numElements < 0) {
			throw std::runtime_error("ERROR: Cannot have negative number of elements");
		}

		if (numElements == 0) {
			Tensor empty{ Utils::Shape{}, type, device, allocator };
			return empty;
		}

		if (numElements == 1) {
			Tensor scalar{ Utils::Shape{1}, type, device, allocator};
			scalar[0] = start;
			return scalar;
		}

		Tensor result{ {static_cast<size_t>(numElements)}, type, device, allocator, requiresGrad };

		for (int64_t i = 0; i < numElements; ++i) {
			double weight = static_cast<double>(i) / (numElements - 1);
			result[i] = start + weight * (end - start);
		}

		result[numElements - 1] = end;

		return result;
	}

	Tensor Identity(size_t n, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		Tensor result{ {n, n}, type, device, allocator, requiresGrad };

		if (type == DType::Bool) {
			result.Fill(false);

			for (size_t i = 0; i < n; ++i) {
				result(i, i) = true;
			}
		}
		else {
			result.Fill(0);

			for (size_t i = 0; i < n; ++i) {
				result(i, i) = 1;
			}
		}

		return result;
	}

	Tensor Eye(size_t n, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		return Identity(n, type, device, allocator, requiresGrad);
	}

	Tensor Eye(size_t n, size_t m, DType type, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		if (n == m) {
			return Identity(n, type, device, allocator, requiresGrad);
		}

		Tensor result{ {n, m}, type, device, allocator, requiresGrad };

		if (type == DType::Bool) {
			result.Fill(false);

			if (m < n) {
				for (size_t i = 0; i < m; ++i) {
					result(i, i) = true;
				}

				return result;
			}

			for (size_t i = 0; i < n; ++i) {
				result(i, i) = true;
			}
		}
		else {
			result.Fill(0);

			if (m < n) {
				for (size_t i = 0; i < m; ++i) {
					result(i, i) = 1;
				}

				return result;
			}

			for (size_t i = 0; i < n; ++i) {
				result(i, i) = 1;
			}
		}

		return result;
	}

	Tensor Slice(const Tensor& tensor, int64_t dim, size_t start, size_t end) {
		if (tensor.Rank() < 1) {
			throw std::runtime_error("ERROR: Cannot slice scalar tensor");
		}

		if (dim >= static_cast<int64_t>(tensor.Rank()) || dim < (-1 * static_cast<int64_t>(tensor.Rank()))) {
			throw std::out_of_range("ERROR: Invalid slice range");
		}

		if (dim < 0) {
			dim += static_cast<int64_t>(tensor.Rank());
		}

		if (start >= tensor.Dims()[dim] || end > tensor.Dims()[dim] || start >= end) {
			throw std::out_of_range("ERROR: Invalid slice range");
		}

		std::vector<size_t> newDims = tensor.Dims();
		newDims[dim] = end - start;

		auto newImpl = std::make_shared<TensorImpl>(
			Utils::Shape{ newDims },
			tensor.m_Impl->strides,
			tensor.m_Impl->storage,
			tensor.m_Impl->device,
			tensor.m_Impl->allocator,
			tensor.m_Impl->offset + (start * tensor.m_Impl->strides[dim]),
			tensor.m_Impl->requiresGrad,
			nullptr,
			nullptr
		);

		return Tensor{ newImpl };
	}

	Tensor SliceRows(const Tensor& tensor, size_t start, size_t end) {
		int64_t dim = static_cast<int64_t>(tensor.Rank() - 2);
		return Slice(tensor, dim, start, end);
	}

	Tensor SliceColumns(const Tensor& tensor, size_t start, size_t end) {
		int64_t dim = static_cast<int64_t>(tensor.Rank() - 1);
		return Slice(tensor, dim, start, end);
	}

	template <typename T>
	void ConcatImpl(const std::vector<Tensor>& tensors, Tensor& result) {
		if (result.DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		size_t writeOffset = 0;

		T* destPtr = result.DataPtr<T>();

		for (const Tensor& tensor : tensors) {
			if (tensor.IsEmpty()) {
				continue;
			}

			const T* srcPtr = tensor.DataPtr<T>();
			size_t size = tensor.NumElements();

			if (tensor.IsContiguous()) {
				std::copy(srcPtr, srcPtr + size, destPtr + writeOffset);

				writeOffset += size;
			}
			else {
				const std::vector<size_t>& dims = tensor.Dims();
				const std::vector<size_t>& strides = tensor.Strides();
				size_t rank = tensor.Rank();

				std::vector<size_t> index(rank, 0);

				for (size_t i = 0; i < size; ++i) {
					size_t srcOffset = 0;

					for (size_t d = 0; d < rank; ++d) {
						srcOffset += index[d] * strides[d];
					}

					destPtr[writeOffset++] = srcPtr[srcOffset];

					for (size_t d = rank; d-- > 0;) {
						if (++index[d] < dims[d]) {
							break;
						}

						index[d] = 0;
					}
				}
			}
		}
	}

	template <typename T>
	void ConcatImpl(const std::vector<Tensor>& tensors, size_t axis, Tensor& result) {
		if (result.DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const std::vector<size_t>& outDims = result.Dims();
		size_t rank = result.Rank();

		size_t outerSize = 1;
		for (size_t i = 0; i < axis; ++i) {
			outerSize *= outDims[i];
		}

		size_t innerSize = 1;
		for (size_t i = axis + 1; i < rank; ++i) {
			innerSize *= outDims[i];
		}

		size_t outAxisDim = outDims[axis];
		T* destPtr = result.DataPtr<T>();

		for (size_t outer = 0; outer < outerSize; ++outer) {
			size_t currentAxisOffset = 0;

			for (const Tensor& tensor : tensors) {
				size_t currAxisDim = tensor.Dims()[axis];
				const T* srcPtr = tensor.DataPtr<T>();

				if (tensor.IsContiguous()) {
					size_t srcBlockSize = currAxisDim * innerSize;
					size_t srcStartIdx = outer * srcBlockSize;
					size_t destStartIdx = (outer * outAxisDim * innerSize) + (currentAxisOffset * innerSize);

					std::copy(srcPtr + srcStartIdx, srcPtr + srcStartIdx + srcBlockSize, destPtr + destStartIdx);
				}
				else {
					const std::vector<size_t>& srcDims = tensor.Dims();
					const std::vector<size_t>& srcStrides = tensor.Strides();

					std::vector<size_t> index(rank, 0);

					size_t tempOuter = outer;
					for (int d = static_cast<int>(axis) - 1; d >= 0; --d) {
						index[d] = tempOuter % srcDims[d];
						tempOuter /= srcDims[d];
					}

					size_t totalInnerElements = currAxisDim * innerSize;
					for (size_t i = 0; i < totalInnerElements; ++i) {

						size_t srcOffset = 0;
						for (size_t d = 0; d < rank; ++d) {
							srcOffset += index[d] * srcStrides[d];
						}

						size_t destStartIdx = (outer * outAxisDim * innerSize) +
							((currentAxisOffset + index[axis]) * innerSize);

						size_t destInnerOffset = 0;
						size_t tempInner = 0;
						if (axis + 1 < rank) {
							size_t multiplier = 1;
							for (int d = static_cast<int>(rank) - 1; d > static_cast<int>(axis); --d) {
								destInnerOffset += index[d] * multiplier;
								multiplier *= outDims[d];
							}
						}

						destPtr[destStartIdx + destInnerOffset] = srcPtr[srcOffset];

						for (size_t d = rank; d-- > 0;) {
							if (++index[d] < srcDims[d]) {
								break;
							}

							index[d] = 0;
						}
					}
				}

				currentAxisOffset += currAxisDim;
			}
		}
	}

	Tensor Concat(const std::vector<Tensor>& tensors) {
		if (tensors.empty()) {
			throw std::runtime_error("ERROR: Cannot concatenate empty tensors");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(tensors);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Tensor allocator mismatch in concatenation");
		}

		/// Reference tensor
		const Tensor& firstTensor = tensors[0];

		const auto& baseDims = firstTensor.Dims();
		size_t rank = firstTensor.Rank();
		DType type = firstTensor.DataType();
		Device device = firstTensor.GetDevice();


		if (rank == 0) {
			throw std::runtime_error("ERROR: Cannot concatenate scalar tensors");
		}

		size_t tensorsSize = tensors.size();

		for (size_t i = 1; i < tensorsSize; ++i) {
			/// Current Tensor
			const Tensor& currentTensor = tensors[i];

			if (currentTensor.GetDevice() != device) {
				throw std::runtime_error("ERROR: Operations between tensors on different devices is forbidden");
			}

			if (currentTensor.Rank() != rank) {
				throw std::runtime_error("ERROR: Tensor rank mismatch in concatenation");
			}

			if (currentTensor.DataType() != type) {
				throw std::runtime_error("ERROR: Tensor data type mismatch");
			}

			const auto& dims = currentTensor.Dims();

			for (size_t d = 1; d < rank; ++d) {
				if (dims[d] != baseDims[d]) {
					throw std::runtime_error("ERROR: Tensor shape mismatch in concatenation");
				}
			}
		}

		/// Find output shape
		std::vector<size_t> outDims = baseDims;
		outDims[0] = 0;

		for (const Tensor& tensor : tensors) {
			outDims[0] += tensor.Dims()[0];
		}

		/// Copy data into output tensor
		Tensor result{ outDims, type, device, resultAllocator};

		for (const Tensor& tensor : tensors) {
			if (tensor.RequiresGrad()) {
				result.SetRequiresGrad(true);
				break;
			}
		}

		switch (type) {
		case DType::Float32:
			ConcatImpl<float>(tensors, result);
			break;

		case DType::Float64:
			ConcatImpl<double>(tensors, result);
			break;

		case DType::Int32:
			ConcatImpl<int32_t>(tensors, result);
			break;

		case DType::Int64:
			ConcatImpl<int64_t>(tensors, result);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		return result;
	}

	Tensor Concat(std::initializer_list<Tensor> tensors) {
		return Concat(std::vector<Tensor>(tensors));
	}

	Tensor Concat(const std::vector<Tensor>& tensors, size_t axis) {
		if (tensors.empty()) {
			throw std::runtime_error("ERROR: Cannot concatenate empty tensors");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(tensors);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Tensor allocator mismatch in concatenation");
		}

		/// Reference tensor
		const Tensor& firstTensor = tensors[0];

		const auto& baseDims = firstTensor.Dims();
		size_t rank = firstTensor.Rank();
		DType type = firstTensor.DataType();
		Device device = firstTensor.GetDevice();

		if (rank == 0) {
			throw std::runtime_error("ERROR: Cannot concatenate scalar tensors");
		}

		if (axis >= rank) {
			throw std::runtime_error("ERROR: Concatenation axis out of bounds");
		}

		size_t tensorsSize = tensors.size();

		for (size_t i = 1; i < tensorsSize; ++i) {
			/// Current Tensor
			const Tensor& currentTensor = tensors[i];

			if (currentTensor.GetDevice() != device) {
				throw std::runtime_error("ERROR: Operations between tensors on different devices is forbidden");
			}

			if (currentTensor.Rank() != rank) {
				throw std::runtime_error("ERROR: Tensor rank mismatch in concatenation");
			}

			if (currentTensor.DataType() != type) {
				throw std::runtime_error("ERROR: Tensor data type mismatch");
			}

			const auto& dims = currentTensor.Dims();

			for (size_t d = 0; d < rank; ++d) {
				if (d != axis && dims[d] != baseDims[d]) {
					throw std::runtime_error("ERROR: Tensor shape mismatch in concatenation");
				}
			}
		}

		/// Find output shape
		std::vector<size_t> outDims = baseDims;
		outDims[axis] = 0;

		for (const Tensor& tensor : tensors) {
			outDims[axis] += tensor.Dims()[axis];
		}

		Tensor result{ outDims, type, device, resultAllocator};

		for (const Tensor& tensor : tensors) {
			if (tensor.RequiresGrad()) {
				result.SetRequiresGrad(true);
				break;
			}
		}

		switch (type) {
		case DType::Float32:
			ConcatImpl<float>(tensors, axis, result);
			break;

		case DType::Float64:
			ConcatImpl<double>(tensors, axis, result);
			break;

		case DType::Int32:
			ConcatImpl<int32_t>(tensors, axis, result);
			break;

		case DType::Int64:
			ConcatImpl<int64_t>(tensors, axis, result);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		return result;
	}

	Tensor Concat(std::initializer_list<Tensor> tensors, size_t axis) {
		std::vector<Tensor> vector(tensors);

		return Concat(vector, axis);
	}
}