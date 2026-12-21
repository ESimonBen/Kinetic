 /// tensor.h
#pragma once
#include <memory>
#include <vector>
#include <ostream>
#include <kinetic/utils/shape.h>
#include <kinetic/utils/strides.h>
#include <kinetic/memory/storage.h>
#include <kinetic/runtime/context.h>
#include <kinetic/autograd/gradientFn.h>
#include <kinetic/tensor/tensorIterator.h>

namespace Kinetic::TensorCore {
	/// <summary>
	/// Implementation detail for a tensor object that holds shape, element storage, allocator, offset, and autograd metadata.
	/// </summary>
	struct TensorImpl {
		Utils::Shape shape;
		std::vector<size_t> strides;
		Memory::Storage storage;
		Device device;
		Memory::AllocatorHandle allocator;
		size_t offset;
		bool requiresGrad;
		std::shared_ptr<TensorImpl> grad;
		std::shared_ptr<AutoGrad::GradFn> gradFn;

		TensorImpl(const Utils::Shape& shape, std::vector<size_t> strides, Memory::Storage storage, Device device = Device::CPU(), Memory::AllocatorHandle allocator = nullptr,
			size_t offset = 0, bool requiresGrad = false, std::shared_ptr<TensorImpl> grad = nullptr, std::shared_ptr<AutoGrad::GradFn> gradFn = nullptr)
			: shape(shape), strides(std::move(strides)), storage(storage), device(device), allocator(allocator), offset(offset),
			requiresGrad(requiresGrad), grad(std::move(grad)), gradFn(std::move(gradFn)) {
			if (!allocator) {
				throw std::invalid_argument("ERROR: TensorImpl requires a valid allocator");
			}
			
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
		Tensor(const Utils::Shape& shape, DType dtype = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

		Tensor(std::initializer_list<size_t> dims, DType dtype = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

		Tensor(const std::vector<size_t>& dims, DType dtype = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

		Tensor(std::shared_ptr<TensorImpl> impl);

		const Utils::Shape& GetShape() const;

		const Device GetDevice() const;

		Memory::AllocatorHandle GetAllocator() const;

		std::shared_ptr<TensorImpl> GetImpl() const;

		const std::vector<size_t>& Dims() const;

		const std::vector<size_t>& Strides() const;

		size_t NumElements() const;

		size_t Rank() const;

		DType DataType() const;

		/// <summary>
		/// Returns the pointer to the block of memory allocated to this tensor. If the tensor
		/// was sliced from an original, this returns the pointer to the original tensor block.
		/// </summary>
		/// <returns></returns>
		void* Data() const;

		/// <summary>
		/// Returns the pointer to the block of memory allocated to this tensor. If the tensor
		/// was sliced from an original, this returns the pointer to the SLICED tensor block.
		/// </summary>
		/// <typeparam name="T"></typeparam>
		/// <returns></returns>
		template <typename T>
		T* DataPtr() const {
			if (DataType() != DTypeOf<T>()) {
				throw std::runtime_error("ERROR: DataPtr: Type mismatch");
			}

			if (GetDevice() != Device::CPU()) {
				throw std::runtime_error("ERROR: GPU memory is not CPU-accessible");
			}

			T* storage = static_cast<T*>(m_Impl->storage.Data());

			return storage + m_Impl->offset;
		}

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
		MutableElement operator()(Indices... indices) {
			std::vector<int64_t> idx{ static_cast<int64_t>(indices)... };

			return (*this)(idx);
		}

		template <typename... Indices, typename = std::enable_if_t<(std::is_integral_v<Indices> && ...)>>
		ConstElement operator()(Indices... indices) const {
			std::vector<int64_t> idx{ static_cast<int64_t>(indices)... };

			return (*this)(idx);
		}

		MutableElement At(size_t index);

		ConstElement At(size_t index) const;

		friend Tensor Slice(const Tensor& tensor, int64_t dim, size_t start, size_t end);

		Tensor Contiguous();

		Tensor To(DType type) const;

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

		template <typename SrcType>
		void CastDispatch(Tensor& result) const;

		template <typename SrcType, typename DstType>
		void CastImpl(Tensor& result) const;

	private:
		std::shared_ptr<TensorImpl> m_Impl;
	};

	DType ResultType(const Tensor& A, const Tensor& B);
}