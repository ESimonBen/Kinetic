/// cacheAllocator.cpp
#include <algorithm>
#include <stdexcept>
#include <kinetic/memory/cacheAllocator.h>

namespace Kinetic::Memory {
	size_t CacheAllocator::NormalizeAlignment(size_t alignment) {
		if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
			throw std::invalid_argument("ERROR: Alignment must be a nonzero power of two");
		}

		return std::max(alignment, alignof(std::max_align_t));
	}

	CacheAllocator::FixedPool* CacheAllocator::FindPool(size_t size) {
		auto it = std::lower_bound(m_Pools.begin(), m_Pools.end(), size,
			[](const FixedPool& pool, size_t requestedSize) {
				return pool.blockSize < requestedSize;
			}
		);

		if (it != m_Pools.end()) {
			return &(*it);
		}

		return nullptr;
	}

	CacheAllocator::CacheAllocator(std::vector<size_t> customPoolSizes) {
		for (auto& size : customPoolSizes) {
			size = std::max(size, sizeof(FreeNode));
		}

		std::sort(customPoolSizes.begin(), customPoolSizes.end());
		customPoolSizes.erase(std::unique(customPoolSizes.begin(), customPoolSizes.end()), customPoolSizes.end());

		for (auto size : customPoolSizes) {
			m_Pools.emplace_back(size);
		}
	}

	CacheAllocator::~CacheAllocator() {
		PurgeCache();
	}

	void* CacheAllocator::Allocate(size_t bytes, size_t alignment) {
		if (bytes == 0) {
			return nullptr;
		}

		if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
			throw std::invalid_argument("Alignment must be a nonzero power of two");
		}

		std::lock_guard<std::mutex> lock(m_Mutex);

		FixedPool* pool = alignment <= alignof(std::max_align_t) ? FindPool(bytes) : nullptr;
		size_t blockBytes = pool ? pool->blockSize : bytes;

		void* result = nullptr;
		bool reused = false;

		if (pool && pool->head) {
			reused = true;
			FreeNode* node = pool->head;
			pool->head = node->next;
			pool->cached--;
			result = node;
		}
		else {
			size_t allocAlign = pool ? std::max(alignof(std::max_align_t), alignof(FreeNode)) : alignment;
			result = ::operator new(blockBytes, std::align_val_t(pool ? alignof(std::max_align_t) : allocAlign));

			if (pool) {
				pool->allocated++;
			}

			m_Stats.reservedBytes += blockBytes;
		}

		if (reused) {
			m_Stats.cachedBytes -= blockBytes;
		}

		m_Stats.liveBlockBytes += blockBytes;
		m_Stats.liveRequestedBytes += bytes;
		m_Stats.peakLiveBlockBytes = std::max(m_Stats.peakLiveBlockBytes, m_Stats.liveBlockBytes);

		#ifdef KINETIC_DEBUG
			std::memset(result, 0xCD, blockBytes);
		#endif

		return result;
	}

	template <typename T>
	inline T* CacheAllocator::Allocate(size_t count) {
		return static_cast<T*>(Allocate(count * sizeof(T), alignof(T)));
	}

	void CacheAllocator::Deallocate(void* ptr, size_t bytes, size_t alignment) {
		if (!ptr) {
			return;
		}

		alignment = NormalizeAlignment(alignment);

		std::lock_guard<std::mutex> lock(m_Mutex);

		FixedPool* pool = alignment <= alignof(std::max_align_t) ? FindPool(bytes) : nullptr;
		size_t blockBytes = pool ? pool->blockSize : bytes;

		m_Stats.liveBlockBytes -= blockBytes;
		m_Stats.liveRequestedBytes -= bytes;

		#ifdef KINETIC_DEBUG
			std::memset(ptr, 0xDD, blockBytes);
		#endif

		if (pool) {
			auto* node = static_cast<FreeNode*>(ptr);
			node->next = pool->head;
			pool->head = node;
			++pool->cached;
			m_Stats.cachedBytes += blockBytes;
		}
		else {
			::operator delete(ptr, std::align_val_t(alignment));
			m_Stats.reservedBytes -= blockBytes;
		}
	}

	void CacheAllocator::PurgeCache() {
		std::lock_guard<std::mutex> lock(m_Mutex);

		for (auto& pool : m_Pools) {
			while (pool.head) {
				auto* node = pool.head;
				pool.head = node->next;
				::operator delete(node, std::align_val_t(alignof(std::max_align_t)));
				--pool.allocated;
				m_Stats.reservedBytes -= pool.blockSize;
				m_Stats.cachedBytes -= pool.blockSize;
			}

			pool.cached = 0;
		}
	}

	CacheAllocator::Stats CacheAllocator::GetStats() const {
		std::lock_guard lock(m_Mutex);
		return m_Stats;
	}

	size_t CacheAllocator::GetTotalAllocatedBytes() const {
		return GetStats().reservedBytes;
	}

	size_t CacheAllocator::GetCachedFreeBytes() const {
		return GetStats().cachedBytes;
	}
}