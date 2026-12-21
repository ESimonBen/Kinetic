/// tensor.cpp
#include <cmath>
#include <limits>
#include <iostream>
#include <type_traits>
#include <kinetic/tensor/tensor.h>
#include <kinetic/simd/dispatch.h>
#include <kinetic/runtime/context.h>
#include <kinetic/memory/allocatorRegistry.h>

namespace {
	template <typename SrcType, typename DstType>
	DstType ConvertValue(SrcType val) {
		if constexpr (std::is_floating_point_v<SrcType> && std::is_integral_v<DstType>) {
			if (!std::isfinite(val)) {
				throw std::runtime_error("Cannot convert NaN or infinity to integer");
			}

			const long double truncated = std::trunc(static_cast<long double>(val));

			const long double lower = static_cast<long double>(std::numeric_limits<DstType>::lowest());
			const long double upper = static_cast<long double>(std::numeric_limits<DstType>::max());

			if (truncated < lower || truncated > upper) {
				throw std::runtime_error("Floating-point value outside integer range");
			}
		}

		return static_cast<DstType>(val);
	}
}

namespace Kinetic::TensorCore {
	Tensor::Tensor(const Utils::Shape& shape, DType dtype, Device device, Memory::AllocatorHandle allocator, bool requiresGrad) {
		if (dtype == DType::Unknown) {
			throw std::runtime_error("ERROR: Cannot use unknown type");
		}

		if ((dtype != DType::Float32 && dtype != DType::Float64) && requiresGrad) {
			throw std::runtime_error("ERROR: Must be floating-point to be differentiable");
		}

		if (!IsValidDevice(device)) {
			throw std::invalid_argument("ERROR: Invalid device");
		}

		if (!allocator) {
			allocator = Memory::AllocatorRegistry::Instance().GetDefault(device);
		}

		if (!allocator->SupportsDevice(device)) {
			throw std::invalid_argument("ERROR: Allocator does not support requested device");
		}

		auto storage = Memory::MakeStorage(allocator, shape.NumElements(), dtype);

		m_Impl = std::make_shared<TensorImpl>(shape, Utils::ComputeContiguousStrides(shape), std::move(storage), device, std::move(allocator), 0, requiresGrad);
	}

	Tensor::Tensor(std::initializer_list<size_t> dims, DType dtype, Device device, Memory::AllocatorHandle allocator, bool requiresGrad)
		: Tensor(Utils::Shape{ dims }, dtype, device, allocator, requiresGrad)
	{}

	Tensor::Tensor(const std::vector<size_t>& dims, DType dtype, Device device, Memory::AllocatorHandle allocator, bool requiresGrad)
		: Tensor(Utils::Shape{ dims }, dtype, device, allocator, requiresGrad)
	{}

	Tensor::Tensor(std::shared_ptr<TensorImpl> impl)
		: m_Impl(std::move(impl)) {
		if (!m_Impl) {
			throw std::runtime_error("ERROR: Tensor implementation cannot be null");
		}
	}

	const Utils::Shape& Tensor::GetShape() const {
		return m_Impl->shape;
	}

	const Device Tensor::GetDevice() const {
		return m_Impl->device;
	}

	Memory::AllocatorHandle Tensor::GetAllocator() const {
		return m_Impl->allocator;
	}

	std::shared_ptr<TensorImpl> Tensor::GetImpl() const {
		return m_Impl;
	}

	const std::vector<size_t>& Tensor::Dims() const {
		return m_Impl->shape.Dims();
	}

	const std::vector<size_t>& Tensor::Strides() const {
		return m_Impl->strides;
	}

	size_t Tensor::NumElements() const {
		return m_Impl->shape.NumElements();
	}

	size_t Tensor::Rank() const {
		return m_Impl->shape.Rank();
	}

	DType Tensor::DataType() const {
		return m_Impl->storage.DataType();
	}
	
	void* Tensor::Data() const {
		if (GetDevice() != Device::CPU()) {
			throw std::runtime_error("ERROR: GPU memory is not CPU-accessible");
		}
		
		return m_Impl->storage.Data();
	}

	Tensor Tensor::Clone() const {
		DType type = DataType();

		switch (type) {
		case DType::Float32:
			return CloneImpl<float>();

		case DType::Float64:
			return CloneImpl<double>();

		case DType::Int32:
			return CloneImpl<int32_t>();

		case DType::Int64:
			return CloneImpl<int64_t>();

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}
	}

	void Tensor::Fill(Utils::Scalar value) {
		DType type = DataType();

		switch (type) {
		case DType::Float32:
			FillImpl<float>(value.To<float>());
			break;

		case DType::Float64:
			FillImpl<double>(value.To<double>());
			break;

		case DType::Int32:
			FillImpl<int32_t>(value.To<int32_t>());
			break;

		case DType::Int64:
			FillImpl<int64_t>(value.To<int64_t>());
			break;

		case DType::Bool:
			FillImpl<bool>(value.To<bool>());
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unkown data type");
		}
	}

	void Tensor::FillRange(Utils::Scalar value, Utils::Scalar stepSize) {
		DType type = DataType();

		switch (type) {
		case DType::Float32:
			FillRangeImpl<float>(value.To<float>(), stepSize.To<float>());
			break;

		case DType::Float64:
			FillRangeImpl<double>(value.To<double>(), stepSize.To<double>());
			break;

		case DType::Int32:
			FillRangeImpl<int32_t>(value.To<int32_t>(), stepSize.To<int32_t>());
			break;

		case DType::Int64:
			FillRangeImpl<int64_t>(value.To<int64_t>(), stepSize.To<int64_t>());
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unkown data type");
		}
	}

	bool Tensor::RequiresGrad() const {
		return m_Impl->requiresGrad;
	}

	bool Tensor::HasGrad() const {
		return m_Impl->grad != nullptr;
	}

	bool Tensor::HasGradFn() const {
		return m_Impl->gradFn != nullptr;
	}

	void Tensor::SetRequiresGrad(bool requiresGrad) {
		if (DataType() == DType::Int32 || DataType() == DType::Int64) {
			throw std::runtime_error("ERROR: SetRequiresGrad: Must be floating-point to be differentiable");
		}

		m_Impl->requiresGrad = requiresGrad;
	}

	void Tensor::SetGradFn(std::shared_ptr<AutoGrad::GradFn> gradFn) {
		m_Impl->gradFn = std::move(gradFn);
	}

	void Tensor::InitializeGrad() {
		if (!m_Impl->grad) {
			Tensor grad{ GetShape(), DataType(), GetDevice(), GetAllocator()};
			grad.Fill(0);
			m_Impl->grad = grad.GetImpl();
		}
	}

	void Tensor::ZeroGrad() {
		if (m_Impl->grad) {
			Tensor grad{ m_Impl->grad };
			grad.Fill(0);
		}
	}

	Tensor::MutableIterator Tensor::begin() {
		return { this, 0 };
	}

	Tensor::MutableIterator Tensor::end() {
		return { this, NumElements() };
	}

	Tensor::ConstIterator Tensor::begin() const {
		return { this, 0 };
	}

	Tensor::ConstIterator Tensor::end() const {
		return { this, NumElements() };
	}

	Tensor::ConstIterator Tensor::cbegin() const {
		return { this, 0 };
	}

	Tensor::ConstIterator Tensor::cend() const {
		return { this, NumElements() };
	}

	void Tensor::AccumulateGrad(const Tensor& gradOutput) {
		if (!RequiresGrad()) {
			return;
		}

		if (gradOutput.DataType() != DataType()) {
			throw std::runtime_error("ERROR: AccumulateGrad: Gradient type mismatch");
		}

		if (gradOutput.GetShape() != GetShape()) {
			throw std::runtime_error("ERROR: AccumulateGrad: Gradient shape mismatch");
		}

		InitializeGrad();

		Tensor gradTensor{ m_Impl->grad };

		DType type = DataType();

		switch (type) {
		case DType::Float32:
			AccumulateGradImpl<float>(gradTensor, gradOutput);
			break;

		case DType::Float64:
			AccumulateGradImpl<double>(gradTensor, gradOutput);
			break;

		case DType::Int32:
			AccumulateGradImpl<int32_t>(gradTensor, gradOutput);
			break;

		case DType::Int64:
			AccumulateGradImpl<int64_t>(gradTensor, gradOutput);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}
	}

	void Tensor::Backward() {
		if (!RequiresGrad()) {
			return;
		}

		if (NumElements() != 1) {
			throw std::runtime_error("ERROR: Backward() without gradOutput only allowed for scalar tensors");
		}

		Tensor gradOutput{ GetShape(), DataType(), GetDevice(), GetAllocator()};
		gradOutput.Fill(1);

		Backward(gradOutput);
	}

	void Tensor::Backward(const Tensor& gradOutput) {
		if (!RequiresGrad()) {
			return;
		}

		 AccumulateGrad(gradOutput);

		if (HasGradFn()) {
			m_Impl->gradFn->Backward(gradOutput);
		}
	}

	Tensor Tensor::Grad() {
		if (!HasGrad()) {
			throw std::runtime_error("ERROR: Grad: Gradient doesn't exist");
		}

		return Tensor{ m_Impl->grad };
	}

	const Tensor Tensor::Grad() const {
		if (!HasGrad()) {
			throw std::runtime_error("ERROR: Grad: Gradient doesn't exist");
		}

		return Tensor{ m_Impl->grad };
	}

	std::shared_ptr<AutoGrad::GradFn> Tensor::GradFn() {
		return m_Impl->gradFn;
	}

	const std::shared_ptr<AutoGrad::GradFn> Tensor::GradFn() const {
		return m_Impl->gradFn;
	}

	bool Tensor::IsEmpty() const {
		return NumElements() == 0;
	}

	bool Tensor::IsContiguous() const {
		const std::vector<size_t>& dims = m_Impl->shape.Dims();
		const std::vector<size_t>& strides = m_Impl->strides;

		if (dims.empty()) return true;

		size_t dimsSize = dims.size();
		size_t expectedStride = 1;

		for (size_t i = dimsSize; i-- > 0;) {
			if (dims[i] == 0) {
				return true;
			}

			if (dims[i] != 1 && strides[i] != expectedStride) {
				return false;
			}
			expectedStride *= dims[i];
		}

		return true;
	}

	Tensor Tensor::Detach() const {
		auto impl = std::make_shared<TensorImpl>(
			m_Impl->shape,
			m_Impl->strides,
			m_Impl->storage,
			m_Impl->device,
			m_Impl->allocator,
			m_Impl->offset
		);

		return Tensor{ impl };
	}

	Tensor::MutableElement Tensor::operator[](int64_t i) {
		if (i >= static_cast<int64_t>(NumElements()) || i < (-1 * static_cast<int64_t>(NumElements()))) {
			throw std::out_of_range("ERROR: Tensor linear index out of bounds");
		}

		if (i < 0) {
			i += static_cast<int64_t>(NumElements());
		}

		size_t elementOffset = ComputeLinearOffset(static_cast<size_t>(i));

		const size_t byteOffset = elementOffset * DTypeSize(DataType());

		return MutableElement(static_cast<char*>(Data()) + byteOffset, DataType());
	}

	Tensor::ConstElement Tensor::operator[](int64_t i) const {
		if (i >= static_cast<int64_t>(NumElements()) || i < (-1 * static_cast<int64_t>(NumElements()))) {
			throw std::out_of_range("ERROR: Tensor linear index out of bounds");
		}

		if (i < 0) {
			i += static_cast<int64_t>(NumElements());
		}

		size_t elementOffset = ComputeLinearOffset(static_cast<size_t>(i));

		const size_t byteOffset = elementOffset * DTypeSize(DataType());

		return ConstElement(static_cast<char*>(Data()) + byteOffset, DataType());
	}

	Tensor::MutableElement Tensor::operator()(const std::vector<int64_t>& indices) {
		if (indices.size() != Rank()) {
			throw std::runtime_error("ERROR: Tensor indexing dimension mismatch");
		}

		size_t rank = Rank();
		std::vector<size_t> normalized(rank);

		for (size_t d = 0; d < rank; ++d) {
			int64_t index = indices[d];
			int64_t dimSize = static_cast<int64_t>(Dims()[d]);

			if (index >= dimSize || index < -dimSize) {
				throw std::out_of_range(
					"ERROR: Tensor dimension index out of bounds"
				);
			}

			if (index < 0) {
				index += dimSize;
			}

			normalized[d] = static_cast<size_t>(index);
		}

		size_t offset = ComputeOffset(normalized);
		size_t byteOffset = offset * DTypeSize(DataType());

		return MutableElement{ static_cast<char*>(m_Impl->storage.Data()) + byteOffset, DataType() };
	}

	Tensor::ConstElement Tensor::operator()(const std::vector<int64_t>& indices) const {
		if (indices.size() != Rank()) {
			throw std::runtime_error("ERROR: Tensor indexing dimension mismatch");
		}

		size_t rank = Rank();
		std::vector<size_t> normalized(rank);

		for (size_t d = 0; d < rank; ++d) {
			int64_t index = indices[d];
			int64_t dimSize = static_cast<int64_t>(Dims()[d]);

			if (index >= dimSize || index < -dimSize) {
				throw std::out_of_range(
					"ERROR: Tensor dimension index out of bounds"
				);
			}

			if (index < 0) {
				index += dimSize;
			}

			normalized[d] = static_cast<size_t>(index);
		}

		size_t offset = ComputeOffset(normalized);
		size_t byteOffset = offset * DTypeSize(DataType());

		return ConstElement{ static_cast<char*>(m_Impl->storage.Data()) + byteOffset, DataType() };
	}

	Tensor::MutableElement Tensor::At(size_t index) {
		return (*this)[static_cast<int64_t>(index)];
	}

	Tensor::ConstElement Tensor::At(size_t index) const {
		return (*this)[static_cast<int64_t>(index)];
	}

	Tensor Tensor::Contiguous() {
		if (IsContiguous()) {
			return *this;
		}

		Tensor contiguous{ GetShape(), DataType(), GetDevice(), GetAllocator(), RequiresGrad() };

		DType type = DataType();

		switch (type) {
		case DType::Float32:
			ContiguousImpl<float>(contiguous);
			break;

		case DType::Float64:
			ContiguousImpl<double>(contiguous);
			break;

		case DType::Int32:
			ContiguousImpl<int32_t>(contiguous);
			break;

		case DType::Int64:
			ContiguousImpl<int64_t>(contiguous);
			break;

		case DType::Bool:
			ContiguousImpl<bool>(contiguous);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		return contiguous;
	}

	Tensor Tensor::To(DType type) const {
		if (type == DType::Unknown) {
			throw std::runtime_error("ERROR: Invalid destination data type");
		}

		if (type == DataType()) {
			return *this;
		}

		if (RequiresGrad()) {
			throw std::runtime_error("ERROR: DType conversion with autograd is not supported yet");
		}

		Tensor result{ GetShape(), type, GetDevice(), GetAllocator(), RequiresGrad()};

		DType srcType = DataType();

		switch (srcType) {
		case DType::Float32:
			CastDispatch<float>(result);
			break;

		case DType::Float64:
			CastDispatch<double>(result);
			break;

		case DType::Int32:
			CastDispatch<int32_t>(result);
			break;

		case DType::Int64:
			CastDispatch<int64_t>(result);
			break;

		case DType::Bool:
			CastDispatch<bool>(result);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		return result;
	}

	static std::ostream& PrintTensor(std::ostream& os, const Tensor& tensor, size_t edgeSize = 3) {
		os << tensor.GetShape();
		os << "Strides: {";

		const auto& strides = tensor.Strides();
		size_t stridesSize = strides.size();

		for (size_t i = 0; i < stridesSize; ++i) {
			os << strides[i];

			if (i == stridesSize - 1) {
				os << "}\n";
				continue;
			}

			os << " ";
		}

		size_t size = tensor.NumElements();

		os << "Number of elements: " << size << "\n";
		os << "Data Type: " << tensor.DataType();
		os << "Values: \n[";

		if (size == 0) {
			os << "]\n";
		}
		else if (size <= 1000) {
			for (size_t i = 0; i < size; ++i) {
				os << tensor[i];

				if (i == size - 1) {
					os << "]\n";
					continue;
				}

				os << " ";
			}
		}
		else {
			for (size_t i = 0; i < edgeSize; ++i) {
				os << tensor[i] << " ";
			}

			os << ". . . ";

			for (size_t i = size - edgeSize; i < size; ++i) {
				os << tensor[i];

				if (i == (size - 1)) {
					os << "]\n";
					continue;
				}

				os << " ";
			}
		}

		os << "Requires Gradient: " << ((tensor.RequiresGrad()) ? "True" : "False") << "\n";
		os << "Contiguous: " << ((tensor.IsContiguous()) ? "True" : "False") << "\n\n";

		return os;
	}

	static std::ostream& operator<<(std::ostream& os, const Tensor& tensor) {
		return PrintTensor(os, tensor);
	}

	void Tensor::Print() const {
		PrintTensor(std::cout, *(this));
	}

	size_t Tensor::ComputeOffset(const std::vector<size_t>& indices) const {
		if (indices.size() != Rank()) {
			throw std::runtime_error("ERROR: Tensor index dimension mismatch");
		}

		const std::vector<size_t>& dims = Dims();
		size_t offset = 0;
		size_t rank = Rank();

		for (size_t i = 0; i < rank; ++i) {
			if (indices[i] >= dims[i]) {
				throw std::out_of_range("ERROR: Tensor index out of bounds");
			}

			offset += indices[i] * m_Impl->strides[i];
		}

		return offset;
	}

	size_t Tensor::ComputeLinearOffset(size_t linearIndex) const {
		if (linearIndex >= NumElements()) {
			throw std::runtime_error("ERROR: Tensor linear index out of bounds");
		}

		if (IsContiguous()) {
			return m_Impl->offset + linearIndex;
		}

		const auto& dims = Dims();
		const auto& strides = Strides();

		size_t offset = m_Impl->offset;

		for (size_t d = Rank(); d-- > 0;) {
			size_t coordinate = linearIndex % dims[d];
			linearIndex /= dims[d];

			offset += coordinate * strides[d];
		}

		return offset;
	}

	template <typename T>
	inline void Tensor::FillImpl(T value) {
		if (DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: FillImpl: Type mismatch");
		}

		T* data = DataPtr<T>();
		size_t size = NumElements();

		if (IsContiguous()) {
			if constexpr (std::is_same_v<T, bool>) {
				std::fill_n(data, size, value);
			}
			else {
				SIMD::FillDispatch(data, value, size);
			}
		}
		else {
			const std::vector<size_t>& dims = Dims();
			size_t rank = Rank();
			std::vector<size_t> index(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t offset = ComputeOffset(index);

				data[offset] = value;

				for (size_t d = rank; d-- > 0;) {
					if (++index[d] < dims[d]) {
						break;
					}

					index[d] = 0;
				}
			}
		}
	}

	template <typename T>
	inline void Tensor::FillRangeImpl(T value, T stepSize) {
		if (DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: FillRangeImpl: Type mismatch");
		}

		if (stepSize == static_cast<T>(0)) {
			FillImpl(value);
			return;
		}

		T* data = DataPtr<T>();
		size_t size = NumElements();

		if (IsContiguous()) {
			for (size_t i = 0; i < size; ++i) {
				data[i] = value + (static_cast<T>(i) * stepSize);
			}
		}
		else {
			const std::vector<size_t>& dims = Dims();
			size_t rank = Rank();
			std::vector<size_t> index(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t offset = ComputeOffset(index);

				data[offset] = value + (static_cast<T>(i) * stepSize);

				for (size_t d = rank; d-- > 0;) {
					if (++index[d] < dims[d]) {
						break;
					}

					index[d] = 0;
				}
			}
		}
	}

	template <typename T>
	inline Tensor Tensor::CloneImpl() const {
		if (DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: CloneImpl: Type mismatch");
		}

		Tensor clone{ GetShape(), DataType(), GetDevice(), GetAllocator() };
		size_t size = NumElements();

		T* data = DataPtr<T>();
		T* cloneData = clone.DataPtr<T>();

		if (IsContiguous() && clone.IsContiguous()) {
			for (size_t i = 0; i < size; ++i) {
				cloneData[i] = data[i];
			}
		}
		else {
			const std::vector<size_t>& dims = Dims();
			size_t rank = Rank();
			std::vector<size_t> index(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t offset = ComputeOffset(index);

				cloneData[i] = data[offset];

				for (size_t d = rank; d-- > 0;) {
					if (++index[d] < dims[d]) {
						break;
					}

					index[d] = 0;
				}
			}
		}

		return clone;
	}

	template <typename T>
	inline void Tensor::AccumulateGradImpl(Tensor& gradTensor, const Tensor& gradOutput) {
		if (DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: AccumulateImpl: Type mismatch");
		}

		T* gradData = gradTensor.DataPtr<T>();
		const T* gradOutData = gradOutput.DataPtr<T>();

		size_t size = gradTensor.NumElements();

		if (gradTensor.IsContiguous() && gradOutput.IsContiguous()) {
			for (size_t i = 0; i < size; ++i) {
				gradData[i] += gradOutData[i];
			}
		}
		else {
			const std::vector<size_t>& dims = Dims();
			size_t rank = Rank();
			std::vector<size_t> index(rank, 0);

			for (size_t i = 0; i < size; ++i) {
				size_t dstOffset = gradTensor.ComputeOffset(index);
				size_t srcOffset = gradOutput.ComputeOffset(index);

				gradData[dstOffset] += gradOutData[srcOffset];

				for (size_t d = rank; d-- > 0;) {
					if (++index[d] < dims[d]) {
						break;
					}

					index[d] = 0;
				}
			}
		}
	}

	template <typename T>
	inline void Tensor::ContiguousImpl(Tensor& contiguous) {
		if (DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: ContiguousImpl: Type mismatch");
		}

		T* contiguousData = contiguous.DataPtr<T>();
		const T* thisData = DataPtr<T>();

		size_t size = NumElements();

		const std::vector<size_t>& dims = Dims();
		size_t rank = Rank();

		std::vector<size_t> index(rank, 0);

		/// This will only be called if the tensor is not contiguous, so the strides implementation only exists
		for (size_t i = 0; i < size; ++i) {
			size_t srcOffset = ComputeOffset(index);

			contiguousData[i] = thisData[srcOffset];

			for (size_t d = rank; d-- > 0;) {
				if (++index[d] < dims[d]) {
					break;
				}

				index[d] = 0;
			}
		}
	}

	template <typename SrcType>
	inline void Tensor::CastDispatch(Tensor& result) const {
		DType type = result.DataType();

		switch (type) {
		case DType::Float32:
			CastImpl<SrcType, float>(result);
			break;

		case DType::Float64:
			CastImpl<SrcType, double>(result);
			break;

		case DType::Int32:
			CastImpl<SrcType, int32_t>(result);
			break;

		case DType::Int64:
			CastImpl<SrcType, int64_t>(result);
			break;

		case DType::Bool:
			CastImpl<SrcType, bool>(result);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}
	}

	template <typename SrcType, typename DstType>
	inline void Tensor::CastImpl(Tensor& result) const {
		const SrcType* srcPtr = DataPtr<SrcType>();
		DstType* dstPtr = result.DataPtr<DstType>();

		size_t size = NumElements();

		if (IsContiguous()) {
			for (size_t i = 0; i < size; ++i) {
				dstPtr[i] = ConvertValue<SrcType, DstType>(srcPtr[i]);
			}

			return;
		}

		const std::vector<size_t> dims = Dims();
		const std::vector<size_t> strides = Strides();

		size_t rank = Rank();

		std::vector<size_t> index(rank, 0);

		for (size_t i = 0; i < size; ++i) {
			size_t srcOffset = ComputeOffset(index);
			dstPtr[i] = ConvertValue<SrcType, DstType>(srcPtr[srcOffset]);

			for (size_t d = rank; d-- > 0;) {
				if (++index[d] < dims[d]) {
					break;
				}

				index[d] = 0;
			}
		}
	}

	DType ResultType(const Tensor& A, const Tensor& B) {
		DType a = A.DataType();
		DType b = B.DataType();

		if (a == DType::Unknown || b == DType::Unknown) {
			throw std::runtime_error("ERROR: Cannot have promotion rules for unknown types");
		}

		DType type = DType::Unknown;

		if (a == DType::Float64 || b == DType::Float64) {
			type = DType::Float64;
		}
		else if (a == DType::Float32 || b == DType::Float32) {
			type = DType::Float32;
		}
		else if (a == DType::Int64 || b == DType::Int64) {
			type = DType::Int64;
		}
		else if (a == DType::Int32 || b == DType::Int32) {
			type = DType::Int32;
		}
		else if (a == DType::Bool || b == DType::Bool) {
			type = DType::Bool;
		}

		return type;
	}
}