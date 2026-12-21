/// bfcAllocator.cpp
#include <new>
#include <limits>
#include <utility>
#include <cassert>
#include <algorithm>
#include <stdexcept>
#include <kinetic/memory/bfcAllocator.h>

namespace Kinetic::Memory {
	namespace {
		bool IsPowerOfTwo(size_t x) {
			return x && !(x & (x - 1));
		}
	}

	size_t BFCAllocator::NormalizeAlignment(size_t alignment) {
		if (!IsPowerOfTwo(alignment)) {
			throw std::invalid_argument("Alignment must be a nonzero power of two");
		}

		return std::max(alignment, alignof(std::max_align_t));
	}

	size_t BFCAllocator::RoundUp(size_t value, size_t alignment) {
		if (value > std::numeric_limits<size_t>::max() - (alignment - 1)) {
			throw std::bad_alloc();
		}

		return (value + alignment - 1) & ~(alignment - 1);
	}

	BFCAllocator::FreeKey BFCAllocator::Key(const Chunk* chunk) {
		return { chunk->size, reinterpret_cast<std::uintptr_t>(chunk->ptr) };
	}

	BFCAllocator::BFCAllocator(size_t initialRegionBytes, size_t granularity)
		: m_InitialRegionBytes(initialRegionBytes), m_Granularity(granularity) {
		if (!IsPowerOfTwo(granularity) || granularity < alignof(std::max_align_t)) {
			throw std::invalid_argument("Granularity must be a power of two >= max_align_t alignment");
		}

		if (initialRegionBytes == 0) {
			throw std::invalid_argument("Initial region size must be nonzero");
		}

		m_InitialRegionBytes = RoundUp(initialRegionBytes, granularity);
	}

	BFCAllocator::~BFCAllocator() {
		/// Outstanding allocations indicate a broken owner/allocator lifetime contract.
		assert(m_Live.empty() && "BFCAllocator destroyed with live allocations");

		for (auto& region : m_Regions) {
			DestroyRegion(*region);
		}
	}

	void BFCAllocator::InsertFree(Chunk* chunk) {
		assert(chunk && !chunk->inUse);

		m_Free.emplace(Key(chunk), chunk);
		m_Stats.cachedBytes += chunk->size;
	}

	void BFCAllocator::RemoveFree(Chunk* chunk) {
		auto erased = m_Free.erase(Key(chunk));
		assert(erased == 1);

		(void)erased;
		m_Stats.cachedBytes -= chunk->size;
	}

	BFCAllocator::Chunk* BFCAllocator::FindBestFit(size_t size, size_t alignment) const {
		/// Region bases and chunk boundaries are granularity-aligned. For larger alignments,
		/// this MVP only accepts an already-aligned free-chunk start (no prefix splitting).
		for (auto it = m_Free.lower_bound({ size, 0 }); it != m_Free.end(); ++it) {
			if ((reinterpret_cast<std::uintptr_t>(it->second->ptr) & (alignment - 1)) == 0) {
				return it->second;
			}
		}

		return nullptr;
	}

	void BFCAllocator::GrowRegion(size_t requiredSize, size_t alignment) {
		const size_t regionAlignment = std::max(m_Granularity, alignment);
		const size_t regionSize = RoundUp(std::max(m_InitialRegionBytes, requiredSize), regionAlignment);

		auto region = std::make_unique<Region>();
		auto chunk = std::make_unique<Chunk>();

		region->base = ::operator new(regionSize, std::align_val_t(regionAlignment));
		region->size = regionSize;
		region->alignment = regionAlignment;

		chunk->ptr = static_cast<std::byte*>(region->base);
		chunk->size = regionSize;
		chunk->region = region.get();
		region->head = chunk.get();

		try {
			m_Regions.push_back(std::move(region));

			try { 
				InsertFree(chunk.get()); 
			}
			catch (...) {
				auto failed = std::move(m_Regions.back());
				m_Regions.pop_back();
				::operator delete(failed->base, std::align_val_t(failed->alignment));
				throw;
			}
		}
		catch (...) {
			if (region && region->base) {
				::operator delete(region->base, std::align_val_t(region->alignment));
			}

			throw;
		}

		chunk.release();
		m_Stats.reservedBytes += regionSize;
	}

	void BFCAllocator::SplitChunk(Chunk* chunk, size_t size) {
		assert(chunk && !chunk->inUse && chunk->size >= size);

		if (chunk->size - size < m_Granularity) {
			return;
		}

		auto remainder = std::make_unique<Chunk>();
		remainder->ptr = chunk->ptr + size;
		remainder->size = chunk->size - size;
		remainder->region = chunk->region;
		remainder->prev = chunk;
		remainder->next = chunk->next;

		InsertFree(remainder.get());

		if (chunk->next) {
			chunk->next->prev = remainder.get();
		}

		chunk->next = remainder.get();
		chunk->size = size;
		remainder.release();
		++m_Stats.splitCount;
	}

	BFCAllocator::Chunk* BFCAllocator::Coalesce(Chunk* chunk) {
		if (chunk->prev && !chunk->prev->inUse) {
			Chunk* prev = chunk->prev;
			RemoveFree(prev);
			prev->size += chunk->size;
			prev->next = chunk->next;

			if (chunk->next) {
				chunk->next->prev = prev;
			}

			delete chunk;
			chunk = prev;
			++m_Stats.coalesceCount;
		}

		if (chunk->next && !chunk->next->inUse) {
			Chunk* next = chunk->next;
			RemoveFree(next);
			chunk->size += next->size;
			chunk->next = next->next;

			if (next->next) {
				next->next->prev = chunk;
			}

			delete next;
			++m_Stats.coalesceCount;
		}

		return chunk;
	}

	void* BFCAllocator::Allocate(size_t bytes, size_t alignment) {
		if (bytes == 0) {
			return nullptr;
		}

		alignment = NormalizeAlignment(alignment);
		const size_t rounded = RoundUp(bytes, m_Granularity);

		std::lock_guard<std::mutex> lock(m_Mutex);
		Chunk* chunk = FindBestFit(rounded, alignment);

		if (!chunk) {
			GrowRegion(rounded, alignment);
			chunk = FindBestFit(rounded, alignment);

			if (!chunk) {
				throw std::bad_alloc();
			}
		}
		
		auto [it, inserted] = m_Live.try_emplace(chunk->ptr, nullptr);

		if (!inserted) {
			throw std::logic_error("Duplicate live allocation pointer");
		}

		try {
			RemoveFree(chunk);
			SplitChunk(chunk, rounded);
		}
		catch (...) {
			InsertFree(chunk);
			m_Live.erase(it);
			throw;
		}

		chunk->inUse = true;
		chunk->requested = bytes;
		chunk->alignment = alignment;
		it->second = chunk;
		m_Stats.liveBlockBytes += chunk->size;
		m_Stats.liveRequestedBytes += bytes;
		m_Stats.peakLiveBlockBytes = std::max(m_Stats.peakLiveBlockBytes, m_Stats.liveBlockBytes);

		return chunk->ptr;
	}

	void BFCAllocator::Deallocate(void* ptr, size_t bytes, size_t alignment) {
		if (!ptr) {
			return;
		}

		/// Keep Deallocate non-throwing for StorageBlock destructors: invalid calls are contract violations.
		std::lock_guard<std::mutex> lock(m_Mutex);
		auto it = m_Live.find(ptr);

		if (it == m_Live.end()) {
			std::terminate();
		}

		Chunk* chunk = it->second;
		if (bytes != chunk->requested || !IsPowerOfTwo(alignment) || NormalizeAlignment(alignment) != chunk->alignment) {
			std::terminate();
		}

		/// Reserve free-index capacity before modifying ownership state, so failure cannot strand a live block.
		/// std::map insertion can allocate; if allocation fails during destruction, terminate explicitly.
		try {
			m_Free.emplace(Key(chunk), chunk);
		}
		catch (...) {
			std::terminate();
		}

		m_Stats.cachedBytes += chunk->size;
		m_Live.erase(it);
		m_Stats.liveBlockBytes -= chunk->size;
		m_Stats.liveRequestedBytes -= chunk->requested;

		chunk->inUse = false;
		chunk->requested = 0;
		chunk->alignment = 0;

		/// Remove the provisional entry, merge adjacent free chunks, and reinsert the final block.
		RemoveFree(chunk);
		chunk = Coalesce(chunk);

		try { 
			InsertFree(chunk); 
		}
		catch (...) { 
			std::terminate(); 
		}
	}

	void BFCAllocator::DestroyRegion(Region& region) noexcept {
		Chunk* chunk = region.head;

		while (chunk) {
			Chunk* next = chunk->next;
			delete chunk;
			chunk = next;
		}

		::operator delete(region.base, std::align_val_t(region.alignment));
	}

	void BFCAllocator::PurgeCache() {
		std::lock_guard<std::mutex> lock(m_Mutex);

		for (auto it = m_Regions.begin(); it != m_Regions.end();) {
			Region& region = **it;
			Chunk* head = region.head;

			if (head && !head->inUse && !head->next && head->size == region.size) {
				RemoveFree(head);
				m_Stats.reservedBytes -= region.size;
				DestroyRegion(region);
				it = m_Regions.erase(it);
			}
			else {
				++it;
			}
		}
	}

	BFCAllocator::Stats BFCAllocator::GetStats() const {
		std::lock_guard<std::mutex> lock(m_Mutex);

		Stats stats = m_Stats;
		stats.regionCount = m_Regions.size();
		stats.freeChunkCount = m_Free.size();
		stats.largestFreeChunk = m_Free.empty() ? 0 : m_Free.rbegin()->first.first;

		return stats;
	}

	size_t BFCAllocator::GetTotalAllocatedBytes() const {
		return GetStats().reservedBytes;
	}

	size_t BFCAllocator::GetCachedFreeBytes() const {
		return GetStats().cachedBytes;
	}
}