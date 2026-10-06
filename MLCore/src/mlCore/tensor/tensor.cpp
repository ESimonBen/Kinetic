/// tensor.cpp
#include <mlCore/tensor/tensor.h>
#include <mlCore/runtime/context.h>
#include <mlCore/memory/allocatorPolicy.h>

namespace MLCore::TensorCore {
	Tensor::Tensor(const Utils::Shape& shape, DType dtype, Memory::ArenaAllocator& allocator) {
		if (dtype == DType::Unknown) {
			throw std::runtime_error("ERROR: Cannot use unknown type");
		}

		auto storage = MakeStorage(allocator, shape.NumElements(), dtype);

		m_Impl = std::make_shared<TensorImpl>(shape, Utils::ComputeContiguousStrides(shape), storage, allocator);
	}

	Tensor::Tensor(std::initializer_list<size_t> dims, DType dtype, Memory::ArenaAllocator& allocator)
		: Tensor(Utils::Shape{ dims }, dtype, allocator)
	{}

	Tensor::Tensor(const std::vector<size_t>& dims, DType dtype, Memory::ArenaAllocator& allocator)
		: Tensor(Utils::Shape{ dims }, dtype, allocator)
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

	Memory::ArenaAllocator& Tensor::GetAllocator() const {
		return *(m_Impl->allocator);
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
		return m_Impl->storage.Data();
	}

	template <typename T>
	inline T* Tensor::DataPtr() const {
		if (DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: DataPtr: Type mismatch");
		}

		T* storage = static_cast<T*>(m_Impl->storage.Data());

		return storage + m_Impl->offset;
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
		m_Impl->requiresGrad = requiresGrad;
	}

	void Tensor::SetGradFn(std::shared_ptr<AutoGrad::GradFn> gradFn) {
		m_Impl->gradFn = std::move(gradFn);
	}

	void Tensor::InitializeGrad() {
		if (!m_Impl->grad) {
			Tensor grad{ GetShape(), DataType(), GetAllocator() };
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

		Tensor gradOutput{ GetShape(), DataType(), GetAllocator() };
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

		if (dims.empty() || dims.size() == 1) {
			return true;
		}

		size_t dimsSize = dims.size();
		size_t expectedStride = 1;

		for (size_t i = dimsSize; i-- > 0;) {
			if (dims[i] == 0) {
				return true;
			}

			if (strides[i] != expectedStride) {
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
			*(m_Impl->allocator),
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

		return MutableElement(static_cast<char*>(m_Impl->storage.Data()) + byteOffset, DataType());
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

		return ConstElement(static_cast<char*>(m_Impl->storage.Data()) + byteOffset, DataType());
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

	template <typename... Indices, typename>
	inline Tensor::MutableElement Tensor::operator()(Indices... indices) {
		std::vector<int64_t> idx{ static_cast<int64_t>(indices)... };

		return (*this)(idx);
	}

	template <typename... Indices, typename>
	inline Tensor::ConstElement Tensor::operator()(Indices... indices) const {
		std::vector<int64_t> idx{ static_cast<int64_t>(indices)... };

		return (*this)(idx);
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

		const std::vector<size_t>& dims = Dims();
		size_t totalElements = NumElements();

		std::vector<size_t> newStrides = Utils::ComputeContiguousStrides(dims);

		Memory::Storage newStorage = Memory::MakeStorage(GetAllocator(), totalElements, DataType());

		auto newImpl = std::make_shared<TensorImpl>(
			GetShape(),
			newStrides,
			newStorage,
			GetAllocator()
		);

		Tensor contiguous{ newImpl };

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

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		return contiguous;
	}

	static std::ostream& PrintTensor(std::ostream& os, const Tensor& tensor, size_t edgeSize = 3) {
		os << tensor.GetShape();

		size_t size = tensor.NumElements();

		os << "Number of elements: " << size << "\n";
		os << "Data Type: " << tensor.DataType();
		os << "Values: \n[";

		if (size <= 1000) {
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
		size_t offset = m_Impl->offset;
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
			for (size_t i = 0; i < size; ++i) {
				data[i] = value;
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
	inline Tensor Tensor::CloneImpl() const {
		if (DataType() != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: CloneImpl: Type mismatch");
		}

		Tensor clone{ GetShape(), DataType(), GetAllocator() };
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

				cloneData[offset] = data[offset];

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
				size_t offset = ComputeOffset(index);

				gradData[offset] += gradOutData[offset];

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

	Tensor Zeros(const Utils::Shape& shape, DType type) {
		Tensor result{ shape, type };
		result.Fill(0);
		return result;
	}

	Tensor Zeros(std::initializer_list<size_t> dims, DType type) {
		return Zeros(Utils::Shape{ dims }, type);
	}

	Tensor Ones(const Utils::Shape& shape, DType type) {
		Tensor result{ shape, type };
		result.Fill(1);
		return result;
	}

	Tensor Ones(std::initializer_list<size_t> dims, DType type) {
		return Ones(Utils::Shape{ dims }, type);
	}

	Tensor Custom(const Utils::Shape& shape, Utils::Scalar value, DType type) {
		Tensor result{ shape, type };
		result.Fill(value);
		return result;
	}

	Tensor Custom(std::initializer_list<size_t> dims, Utils::Scalar value, DType type) {
		return Custom(Utils::Shape{ dims }, value, type);
	}

	Tensor Range(const Utils::Scalar& start, const Utils::Scalar& end, Utils::Scalar stepSize, DType type) {
		if (stepSize == 0) {
			throw std::runtime_error("ERROR: Step size cannot be 0");
		}

		if (start == end || (start < end && stepSize < 0) || (start > end && stepSize > 0)) {
			Tensor empty{ Utils::Shape(), type };
			return empty;
		}

		Utils::Scalar size = (start < end) ? ((end - start) + stepSize - 1) / stepSize : ((end - start) + stepSize + 1) / stepSize;

		Tensor result{ {static_cast<size_t>(size.To<int64_t>())}, type };
		result.FillRange(start, stepSize);

		return result;
	}

	Tensor LinSpace(const Utils::Scalar& start, const Utils::Scalar& end, int64_t numElements, DType type) {
		if (numElements < 0) {
			throw std::runtime_error("ERROR: Cannot have negative number of elements");
		}

		if (numElements == 0) {
			Tensor empty{ Utils::Shape(), type };
			return empty;
		}

		if (numElements == 1) {
			Tensor scalar{ Utils::Shape(), type };
			scalar[0] = start;
			return scalar;
		}

		Tensor result{ {static_cast<size_t>(numElements)}, type };

		for (int64_t i = 0; i < numElements; ++i) {
			double weight = static_cast<double>(i) / (numElements - 1);
			result[i] = start + weight * (end - start);
		}

		result[numElements - 1] = end;

		return result;
	}

	Tensor Identity(size_t n) {
		Tensor result{ {n, n} };
		result.Fill(0);

		for (size_t i = 0; i < n; ++i) {
			result(i, i) = 1;
		}

		return result;
	}

	Tensor Eye(size_t n) {
		return Identity(n);
	}

	Tensor Eye(size_t n, size_t m) {
		if (n == m) {
			return Identity(n);
		}

		Tensor result{ {n, m} };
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
			*(tensor.m_Impl->allocator),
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

		Memory::ArenaAllocator* resultAllocator = Memory::ResolveOperationAllocator(tensors);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Tensor allocator mismatch in concatenation");
		}

		/// Reference tensor
		const Tensor& firstTensor = tensors[0];

		const auto& baseDims = firstTensor.Dims();
		size_t rank = firstTensor.Rank();
		DType type = firstTensor.DataType();


		if (rank == 0) {
			throw std::runtime_error("ERROR: Cannot concatenate scalar tensors");
		}

		size_t tensorsSize = tensors.size();

		for (size_t i = 1; i < tensorsSize; ++i) {
			/// Current Tensor
			const Tensor& currentTensor = tensors[i];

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
		Tensor result{ outDims, type, *resultAllocator };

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

		Memory::ArenaAllocator* resultAllocator = Memory::ResolveOperationAllocator(tensors);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Tensor allocator mismatch in concatenation");
		}

		/// Reference tensor
		const Tensor& firstTensor = tensors[0];

		const auto& baseDims = firstTensor.Dims();
		size_t rank = firstTensor.Rank();
		DType type = firstTensor.DataType();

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

		Tensor result{ outDims, firstTensor.DataType(), *resultAllocator };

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