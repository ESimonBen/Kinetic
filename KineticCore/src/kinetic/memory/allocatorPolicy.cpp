/// allocatorPolicy.cpp
#include <kinetic/memory/allocatorPolicy.h>
#include <kinetic/memory/allocatorRegistry.h>

namespace Kinetic::Memory {
    namespace {
        AllocatorHandle Resolve(const TensorCore::Tensor* const* inputs, std::size_t size, AllocationPolicy policy) {
            if (!size || !inputs[0]) {
                throw std::invalid_argument("ERROR: No input tensors");
            }

            const auto device = inputs[0]->GetDevice();

            for (std::size_t i = 0; i < size; ++i) {
                if (!inputs[i] || inputs[i]->GetDevice() != device)
                    throw std::invalid_argument("ERROR: Tensors are on different devices");
            }

            if (policy == AllocationPolicy::Inherit) {
                auto allocator = inputs[0]->GetAllocator();

                if (!allocator || !allocator->SupportsDevice(device)) {
                    throw std::runtime_error("ERROR: Invalid inherited allocator");
                }
                    
                return allocator;
            }

            return AllocatorRegistry::Instance().GetDefault(device);
        }
    }

    AllocatorHandle ResolveOperationAllocator(const TensorCore::Tensor& A, const TensorCore::Tensor& B, AllocationPolicy policy) {
        const TensorCore::Tensor* inputs[] = { &A, &B };

        return Resolve(inputs, 2, policy);
    }

    AllocatorHandle ResolveOperationAllocator(std::initializer_list<const TensorCore::Tensor*> tensors, AllocationPolicy policy) {
        // std::initializer_list::begin() points to const Tensor* const elements.
        return Resolve(tensors.begin(), tensors.size(), policy);
    }

    AllocatorHandle ResolveOperationAllocator(const std::vector<TensorCore::Tensor>& tensors, AllocationPolicy policy) {
        if (tensors.empty()) {
            throw std::invalid_argument("ERROR: No input tensors");
        }

        const auto device = tensors.front().GetDevice();

        for (const auto& t : tensors) {
            if (t.GetDevice() != device)
                throw std::invalid_argument("ERROR: Tensors are on different devices");
        }

        if (policy == AllocationPolicy::Inherit) {
            auto allocator = tensors.front().GetAllocator();

            if (!allocator || !allocator->SupportsDevice(device)) {
                throw std::runtime_error("ERROR: Invalid inherited allocator");
            }

            return allocator;
        }

        return AllocatorRegistry::Instance().GetDefault(device);
    }
}