/// bfcAllocator.h
#include <map>
#include <mutex>
#include <vector>
#include <memory>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <kinetic/memory/allocator.h>

namespace Kinetic::Memory {
	class BFCAllocator final : public IAllocator {
	public:
		struct Stats {
			size_t reservedBytes = 0;
			size_t cachedBytes = 0;
			size_t liveBlockBytes = 0;
			size_t liveRequestedBytes = 0;
			size_t peakLiveBlockBytes = 0;
			size_t regionCount = 0;
			size_t freeChunkCount = 0;
			size_t largestFreeChunk = 0;
			size_t splitCount = 0;
			size_t coalesceCount = 0;
		};

		explicit BFCAllocator(size_t initialRegionBytes = 1 << 20, size_t granularity = 64);

		~BFCAllocator() override;

		BFCAllocator(const BFCAllocator&) = delete;

		BFCAllocator& operator=(const BFCAllocator&) = delete;

		BFCAllocator(BFCAllocator&&) = delete;

		BFCAllocator& operator=(BFCAllocator&&) = delete;

		void* Allocate(size_t bytes, size_t alignment) override;

		template <typename T>
		T* Allocate(size_t count);

		void Deallocate(void* ptr, size_t bytes, size_t alignment) override;

		void PurgeCache();

		Stats GetStats() const;

		size_t GetTotalAllocatedBytes() const;

		size_t GetCachedFreeBytes() const;

	private:
		struct Region;

		struct Chunk {
			std::byte* ptr = nullptr;
			size_t size = 0;
			size_t requested = 0;
			size_t alignment = 0;
			bool inUse = false;
			Region* region = nullptr;
			Chunk* prev = nullptr;
			Chunk* next = nullptr;
		};

		struct Region {
			void* base = nullptr;
			size_t size = 0;
			size_t alignment = 0;
			Chunk* head = nullptr;
		};

		using FreeKey = std::pair<size_t, uintptr_t>;
		using FreeMap = std::map<FreeKey, Chunk*>;

		static size_t NormalizeAlignment(size_t alignment);

		static size_t RoundUp(size_t value, size_t alignment);

		static FreeKey Key(const Chunk* chunk);

		void InsertFree(Chunk* chunk);

		void RemoveFree(Chunk* chunk);

		Chunk* FindBestFit(size_t size, size_t alignment) const;

		void GrowRegion(size_t requiredSize, size_t alignment);

		void SplitChunk(Chunk* chunk, size_t size);

		Chunk* Coalesce(Chunk* chunk);

		void DestroyRegion(Region& region) noexcept;

		void ValidateInvariants() const;

	private:
		mutable std::mutex m_Mutex;
		std::unordered_map<void*, Chunk*> m_Live;
		Stats m_Stats;
		std::vector<std::unique_ptr<Region>> m_Regions;
		FreeMap m_Free;
		size_t m_InitialRegionBytes;
		size_t m_Granularity;
	};
}