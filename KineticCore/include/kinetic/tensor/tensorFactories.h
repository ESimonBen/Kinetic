/// tensorFactories.h
#pragma once
#include <kinetic/tensor/tensor.h>

namespace Kinetic::TensorCore {
	Tensor Zeros(const Utils::Shape& shape, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Zeros(std::initializer_list<size_t> dims, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Ones(const Utils::Shape& shape, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Ones(std::initializer_list<size_t> dims, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Custom(const Utils::Shape& shape, Utils::Scalar value, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Custom(std::initializer_list<size_t> dims, Utils::Scalar value, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor RandInt(const Utils::Scalar& start, const Utils::Scalar& end, const Utils::Shape& shape, DType type = DType::Int32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {});

	Tensor RandInt(const Utils::Scalar& start, const Utils::Scalar& end, std::initializer_list<size_t> dims, DType type = DType::Int32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {});

	Tensor RandInt(const Utils::Scalar& end, const Utils::Shape& shape, DType type = DType::Int32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {});

	Tensor RandInt(const Utils::Scalar& end, std::initializer_list<size_t> dims, DType type = DType::Int32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {});

	Tensor Rand(const Utils::Scalar& start, const Utils::Scalar& end, const Utils::Shape& shape, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Rand(const Utils::Scalar& start, const Utils::Scalar& end, std::initializer_list<size_t> dims, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Rand(const Utils::Shape& shape, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Rand(std::initializer_list<size_t> dims, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Range(const Utils::Scalar& start, const Utils::Scalar& end, Utils::Scalar stepSize = 1, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor LinSpace(const Utils::Scalar& start, const Utils::Scalar& end, int64_t numElements, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Identity(size_t n, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Eye(size_t n, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor Eye(size_t n, size_t m, DType type = DType::Float32, Device device = Device::CPU(), Memory::AllocatorHandle allocator = {}, bool requiresGrad = false);

	Tensor SliceRows(const Tensor& tensor, size_t start, size_t end);

	Tensor SliceColumns(const Tensor& tensor, size_t start, size_t end);

	Tensor Concat(const std::vector<Tensor>& tensors);

	Tensor Concat(std::initializer_list<Tensor> tensors);

	Tensor Concat(const std::vector<Tensor>& tensors, size_t axis);

	Tensor Concat(std::initializer_list<Tensor> tensors, size_t axis);
}