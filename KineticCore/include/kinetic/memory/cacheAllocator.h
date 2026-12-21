/// cacheAllocator.h
#pragma once
#include <mutex>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <kinetic/config.h>
#include <kinetic/memory/allocator.h>

namespace Kinetic::Memory {
	class CacheAllocator : public IAllocator {
		struct FreeNode {
			FreeNode* next;
		};

		struct FixedPool {
			size_t blockSize;
			FreeNode* head = nullptr;
			size_t allocated = 0;
			size_t cached = 0;

			FixedPool(size_t size)
				: blockSize(size)
			{}
		};

	public:
		struct Stats {
			size_t reservedBytes = 0;
			size_t cachedBytes = 0;
			size_t liveBlockBytes = 0;
			size_t liveRequestedBytes = 0;
			size_t peakLiveBlockBytes = 0;
		};

		CacheAllocator(std::vector<size_t> customPoolSizes = { 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
					   131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608 });

		~CacheAllocator();

		CacheAllocator(const CacheAllocator&) = delete;
		CacheAllocator& operator=(const CacheAllocator&) = delete;
		CacheAllocator(CacheAllocator&&) = delete;
		CacheAllocator& operator=(CacheAllocator&&) = delete;

		virtual void* Allocate(size_t bytes, size_t alignment) override;

		template <typename T>
		T* Allocate(size_t count);

		virtual void Deallocate(void* ptr, size_t bytes, size_t alignment) override;

		void PurgeCache();

		Stats GetStats() const;

		size_t GetTotalAllocatedBytes() const;

		size_t GetCachedFreeBytes() const;

	private:
		size_t NormalizeAlignment(size_t alignment);

		FixedPool* FindPool(size_t size);

	private:
		std::vector<FixedPool> m_Pools;
		mutable std::mutex m_Mutex;
		Stats m_Stats;
	};
}