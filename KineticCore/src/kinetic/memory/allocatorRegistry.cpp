/// allocatorRegistry.cpp
#include <utility>
#include <stdexcept>
#include <kinetic/memory/bfcAllocator.h>
#include <kinetic/memory/cacheAllocator.h>
#include <kinetic/memory/allocatorRegistry.h>

namespace Kinetic::Memory {
	AllocatorRegistry& AllocatorRegistry::Instance() {
		static AllocatorRegistry registry;
		return registry;
	}

	AllocatorRegistry::Key AllocatorRegistry::MakeKey(Device device) {
		if (!IsValidDevice(device)) {
			throw std::invalid_argument("ERROR: Invalid device index");
		}

		return { device.type, device.index };
	}

	void AllocatorRegistry::SetDefault(Device device, AllocatorHandle allocator) {
		auto key = MakeKey(device);

		if (!allocator || !allocator->SupportsDevice(device)) {
			throw std::invalid_argument("ERROR: Allocator cannot serve requested device");
		}

		std::lock_guard<std::mutex> lock(m_Mutex);

		m_Defaults[key] = std::move(allocator);
	}

	AllocatorHandle AllocatorRegistry::GetDefault(Device device){
		auto key = MakeKey(device);

		std::lock_guard<std::mutex> lock(m_Mutex);

		if (auto it = m_Defaults.find(key); it != m_Defaults.end()) {
			return it->second;
		}

		switch (device.type) {
		case DeviceType::CPU:
			{
				auto allocator = std::make_shared<BFCAllocator>();
				m_Defaults[key] = allocator;
				return allocator;
			}

		case DeviceType::GPU:
			/*{
				auto allocator = std::make_shared<CacheAllocator>();
				m_Defaults[key] = allocator;
				return allocator;
			}*/
			throw std::runtime_error("ERROR: No GPU allocator registered");

		default:
			throw std::runtime_error("ERROR: Unknown device type");
		}
	}
}