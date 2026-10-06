 /// tensor.h
#pragma once
#include <memory>
#include <vector>
#include <ostream>
#include <mlCore/utils/shape.h>
#include <mlCore/utils/strides.h>
#include <mlCore/memory/storage.h>
#include <mlCore/runtime/context.h>
#include <mlCore/autograd/gradientFn.h>
#include <mlCore/tensor/tensorIterator.h>

namespace MLCore::TensorCore {
	/// <summary>
	/// Implementation detail for a tensor object that holds shape, element storage, allocator, offset, and autograd metadata.
	/// </summary>
	struct TensorImpl {
		Utils::Shape shape;
		std::vector<size_t> strides;
		Memory::Storage storage;
		Memory::ArenaAllocator* allocator;
		size_t offset;
		bool requiresGrad;
		std::shared_ptr<TensorImpl> grad;
		std::shared_ptr<AutoGrad::GradFn> gradFn;

		TensorImpl(const Utils::Shape& shape, std::vector<size_t> strides, Memory::Storage storage, Memory::ArenaAllocator& allocator,
			size_t offset = 0, bool requiresGrad = false, std::shared_ptr<TensorImpl> grad = nullptr, std::shared_ptr<AutoGrad::GradFn> gradFn = nullptr)
			: shape(shape), strides(std::move(strides)), storage(storage), allocator(&allocator), offset(offset),
			requiresGrad(requiresGrad), grad(std::move(grad)), gradFn(std::move(gradFn)) {
			if (this->strides.size() != shape.Rank()) {
				throw std::runtime_error("ERROR: TensorImpl stride rank does not match shape rank");
			}
		}
	};

	class Tensor {
		using MutableElement = TensorElement<false>;
		using ConstElement = TensorElement<true>;
		using MutableIterator = TensorIterator<false>;
		using ConstIterator = TensorIterator<true>;

	public:
		Tensor(const Utils::Shape& shape, DType dtype = DType::Float32, Memory::ArenaAllocator& allocator = Runtime::MLContext::GetThreadAllocator());

		Tensor(std::initializer_list<size_t> dims, DType dtype = DType::Float32, Memory::ArenaAllocator& allocator = Runtime::MLContext::GetThreadAllocator());

		Tensor(const std::vector<size_t>& dims, DType dtype = DType::Float32, Memory::ArenaAllocator& allocator = Runtime::MLContext::GetThreadAllocator());

		Tensor(std::shared_ptr<TensorImpl> impl);

		const Utils::Shape& GetShape() const;

		Memory::ArenaAllocator& GetAllocator() const;

		std::shared_ptr<TensorImpl> GetImpl() const;

		const std::vector<size_t>& Dims() const;

		const std::vector<size_t>& Strides() const;

		size_t NumElements() const;

		size_t Rank() const;

		DType DataType() const;

		void* Data() const;

		template <typename T>
		T* DataPtr() const;

		Tensor Clone() const;

		void Fill(Utils::Scalar value);

		void FillRange(Utils::Scalar value, Utils::Scalar stepSize = 1);

		bool RequiresGrad() const;

		bool HasGrad() const;

		bool HasGradFn() const;
		
		void SetRequiresGrad(bool requiresGrad);

		void SetGradFn(std::shared_ptr<AutoGrad::GradFn> gradFn);

		void InitializeGrad();

		void ZeroGrad();

		MutableIterator begin();

		MutableIterator end();

		ConstIterator begin() const;

		ConstIterator end() const;

		ConstIterator cbegin() const;

		ConstIterator cend() const;

		void AccumulateGrad(const Tensor& gradOutput);

		void Backward();

		void Backward(const Tensor& gradOutput);

		Tensor Grad();

		const Tensor Grad() const;

		std::shared_ptr<AutoGrad::GradFn> GradFn();

		const std::shared_ptr<AutoGrad::GradFn> GradFn() const;

		bool IsEmpty() const;

		bool IsContiguous() const;

		Tensor Detach() const;

		MutableElement operator[](int64_t i);

		ConstElement operator[](int64_t i) const;

		MutableElement operator()(const std::vector<int64_t>& indices);

		ConstElement operator()(const std::vector<int64_t>& indices) const;

		template <typename... Indices, typename = std::enable_if_t<(std::is_integral_v<Indices> && ...)>>
		MutableElement operator()(Indices... indices);

		template <typename... Indices, typename = std::enable_if_t<(std::is_integral_v<Indices> && ...)>>
		ConstElement operator()(Indices... indices) const;

		MutableElement At(size_t index);

		ConstElement At(size_t index) const;

		friend Tensor Slice(const Tensor& tensor, int64_t dim, size_t start, size_t end);

		Tensor Contiguous();

		void Print() const;

	private:
		size_t ComputeOffset(const std::vector<size_t>& indices) const;

		size_t ComputeLinearOffset(size_t linearIndex) const;

		template <typename T>
		void FillImpl(T value);

		template <typename T>
		void FillRangeImpl(T value, T stepSize);

		template <typename T>
		Tensor CloneImpl() const;

		template <typename T>
		void AccumulateGradImpl(Tensor& gradTensor, const Tensor& gradOutput);

		template <typename T>
		void ContiguousImpl(Tensor& contiguous);

	private:
		std::shared_ptr<TensorImpl> m_Impl;
	};

	Tensor Zeros(const Utils::Shape& shape, DType type = DType::Float32);

	Tensor Zeros(std::initializer_list<size_t> dims, DType type = DType::Float32);

	Tensor Ones(const Utils::Shape& shape, DType type = DType::Float32);

	Tensor Ones(std::initializer_list<size_t> dims, DType type = DType::Float32);

	Tensor Custom(const Utils::Shape& shape, Utils::Scalar value, DType type = DType::Float32);

	Tensor Custom(std::initializer_list<size_t> dims, Utils::Scalar value, DType type = DType::Float32);
	
	Tensor Range(const Utils::Scalar& start, const Utils::Scalar& end, Utils::Scalar stepSize = 1, DType type = DType::Float32);

	Tensor LinSpace(const Utils::Scalar& start, const Utils::Scalar& end, int64_t numElements, DType type = DType::Float32);

	Tensor Identity(size_t n);

	Tensor Eye(size_t n);

	Tensor Eye(size_t n, size_t m);

	Tensor SliceRows(const Tensor& tensor, size_t start, size_t end);

	Tensor SliceColumns(const Tensor& tensor, size_t start, size_t end);

	Tensor Concat(const std::vector<Tensor>& tensors);

	Tensor Concat(std::initializer_list<Tensor> tensors);

	Tensor Concat(const std::vector<Tensor>& tensors, size_t axis);

	Tensor Concat(std::initializer_list<Tensor> tensors, size_t axis);
}