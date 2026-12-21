/// allocator.h
#pragma once
#include <memory>
#include <cstddef>
#include <kinetic/device/device.h>

namespace Kinetic::Memory {
	class IAllocator {
	public:
		virtual ~IAllocator() = default;

		virtual void* Allocate(size_t bytes, size_t alignment) = 0;

		virtual void Deallocate(void* ptr, size_t bytes, size_t alignment) = 0;

		// Describes supported memory spaces; does NOT choose the Tensor's device.
		// Existing host allocators work without modification.
		// A GPU allocator must override this and actually allocate device memory.
		[[nodiscard]] virtual bool SupportsDevice(Device device) const noexcept {
			return device == Device::CPU(); // Temporary fix
		}
	};

	using AllocatorHandle = std::shared_ptr<IAllocator>;
}