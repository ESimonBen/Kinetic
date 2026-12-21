/// allocatorRegistry.h
#pragma once
#include <map>
#include <mutex>
#include <kinetic/memory/allocator.h>

namespace Kinetic::Memory {
	class AllocatorRegistry final {
	public:
		static AllocatorRegistry& Instance();

		void SetDefault(Device device, AllocatorHandle allocator);

		[[nodiscard]] AllocatorHandle GetDefault(Device device);

	private:
		using Key = std::pair<DeviceType, int32_t>;

		AllocatorRegistry() = default;

		static Key MakeKey(Device device);

		std::mutex m_Mutex;
		std::map<Key, AllocatorHandle> m_Defaults;
	};
}