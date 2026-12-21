/// allocatorPolicy.h
#pragma once
#include <kinetic/tensor/tensor.h>

namespace Kinetic::Memory {
	enum class AllocationPolicy {
		Default,
		Inherit
	};

	AllocatorHandle ResolveOperationAllocator(const TensorCore::Tensor& A, const TensorCore::Tensor& B, AllocationPolicy policy = AllocationPolicy::Default);

	AllocatorHandle ResolveOperationAllocator(std::initializer_list<const TensorCore::Tensor*> tensors, AllocationPolicy policy = AllocationPolicy::Default);

	AllocatorHandle ResolveOperationAllocator(const std::vector<TensorCore::Tensor>& tensors, AllocationPolicy policy = AllocationPolicy::Default);

}