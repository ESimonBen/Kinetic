 /// allocator.inl
#include <new>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include "allocator.h"

namespace MLCore::Memory {
	inline ArenaAllocator::ArenaAllocator(size_t arenaSize)
		: m_Capacity(arenaSize), m_Offset(0) {
		m_Arena = std::malloc(arenaSize);

		if (!m_Arena) {
			throw std::bad_alloc();
		}

		#ifdef MLCORE_DEBUG
			std::memset(m_Arena, 0xCD, arenaSize);
		#endif
	}

	inline ArenaAllocator::~ArenaAllocator() {
		std::free(m_Arena);
		m_Arena = nullptr;
	}
	
	inline void* ArenaAllocator::Allocate(size_t size, size_t alignment) {
		if (!m_Arena) {
			throw std::bad_alloc();
		}

		if (size == 0) {
			return nullptr;
		}

		uintptr_t currentAddress = reinterpret_cast<uintptr_t>(m_Arena) + m_Offset;
		uintptr_t alignedAddress = (currentAddress + alignment - 1) & ~(alignment - 1); // Alignment formula to get aligned address
		size_t adjustment = alignedAddress - currentAddress;

		if (m_Offset + adjustment + size > m_Capacity) {
			throw std::bad_alloc();
		}

		m_Offset += adjustment;

		void* result = reinterpret_cast<void*>(static_cast<char*>(m_Arena) + m_Offset);

		#ifdef MLCORE_DEBUG
			std::memset(result, 0xCD, size); /// Set each byte of "result" to the value 0xCD for "requiredBytes" number of bytes
		#endif

		m_Offset += size;

		return result;
	}
	
	template <typename T>
	inline T* ArenaAllocator::Allocate(size_t size) {
		return static_cast<T*>(Allocate(size * sizeof(T), alignof(T)));
	}

	inline void ArenaAllocator::Reset() {
		#ifdef MLCORE_DEBUG
			assert(m_DebugPersistentRanges.empty() && "Reset() would reclaim allocations registered as persistent — persistent objects (Parameter, TensorDataset) must live on the shared arena, never a thread-local scratch arena.");
			std::memset(m_Arena, 0xDD, m_Capacity);
		#endif

		m_Offset = 0;
	}

	inline size_t ArenaAllocator::Capacity() const {
		return m_Capacity;
	}

	inline size_t ArenaAllocator::UsedBytes() const {
		return m_Offset;
	}
	
	inline size_t ArenaAllocator::Remaining() const {
		return m_Capacity - m_Offset;
	}
	
	inline bool ArenaAllocator::IsInitialized() const {
		return m_Arena != nullptr;
	}
	
	inline size_t ArenaAllocator::Checkpoint() const {
		return m_Offset;
	}
	
	inline void ArenaAllocator::RestoreCheckpoint(size_t checkpoint) {
		if (checkpoint > m_Offset) {
			throw std::out_of_range("ERROR: RestoreCheckpoint: Cannot restore checkpoint in unitialized memory");
		}

		#ifdef MLCORE_DEBUG
			const uintptr_t base = reinterpret_cast<uintptr_t>(m_Arena);

			for (const auto& [ptr, bytes]: m_DebugPersistentRanges) {
				const uintptr_t rangeOffset = reinterpret_cast<uintptr_t>(ptr) - base;
				assert(rangeOffset + bytes <= checkpoint && "RestoreCheckpoint would reclaim a registered persistent allocation — the checkpoint was taken before this object was constructed");
			}
			
			std::memset(static_cast<char*>(m_Arena) + checkpoint, 0xDD, m_Offset - checkpoint);
		#endif

		m_Offset = checkpoint;
	}

	#ifdef MLCORE_DEBUG
	inline void ArenaAllocator::RegisterPersistent(const void* ptr, size_t bytes) {
		m_DebugPersistentRanges.emplace_back(ptr, bytes);
	}
	#endif
}