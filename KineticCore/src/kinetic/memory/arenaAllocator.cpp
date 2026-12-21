/// arenaAllocator.cpp
#include <new>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <kinetic/memory/arenaAllocator.h>

namespace Kinetic::Memory {
	ArenaAllocator::ArenaAllocator(size_t arenaSize)
		: m_Capacity(arenaSize), m_Offset(0) {
		m_Arena = std::malloc(arenaSize);

		if (!m_Arena) {
			throw std::bad_alloc();
		}

		#ifdef KINETIC_DEBUG
			std::memset(m_Arena, 0xCD, arenaSize);
		#endif
	}

	ArenaAllocator::~ArenaAllocator() {
		std::free(m_Arena);
		m_Arena = nullptr;
	}

	void* ArenaAllocator::Allocate(size_t bytes, size_t alignment) {
		if (!m_Arena) {
			throw std::bad_alloc();
		}

		if (bytes == 0) {
			return nullptr;
		}

		uintptr_t currentAddress = reinterpret_cast<uintptr_t>(m_Arena) + m_Offset;
		uintptr_t alignedAddress = (currentAddress + alignment - 1) & ~(alignment - 1); // Alignment formula to get aligned address
		size_t adjustment = alignedAddress - currentAddress;

		if (m_Offset + adjustment + bytes > m_Capacity) {
			throw std::bad_alloc();
		}

		m_Offset += adjustment;

		void* result = reinterpret_cast<void*>(static_cast<char*>(m_Arena) + m_Offset);

		#ifdef KINETIC_DEBUG
			std::memset(result, 0xCD, bytes); /// Set each byte of "result" to the value 0xCD for "requiredBytes" number of bytes
		#endif

		m_Offset += bytes;

		return result;
	}

	void ArenaAllocator::Reset() {
		#ifdef KINETIC_DEBUG
			assert(m_DebugPersistentRanges.empty() && "Reset() would reclaim allocations registered as persistent — persistent objects (Parameter, TensorDataset) must live on the shared arena, never a thread-local scratch arena.");
			std::memset(m_Arena, 0xDD, m_Capacity);
		#endif

		m_Offset = 0;
	}

	size_t ArenaAllocator::Capacity() const {
		return m_Capacity;
	}

	size_t ArenaAllocator::UsedBytes() const {
		return m_Offset;
	}

	size_t ArenaAllocator::Remaining() const {
		return m_Capacity - m_Offset;
	}

	bool ArenaAllocator::IsInitialized() const {
		return m_Arena != nullptr;
	}

	size_t ArenaAllocator::Checkpoint() const {
		return m_Offset;
	}

	void ArenaAllocator::RestoreCheckpoint(size_t checkpoint) {
		if (checkpoint > m_Offset) {
			throw std::out_of_range("ERROR: RestoreCheckpoint: Cannot restore checkpoint in unitialized memory");
		}

		#ifdef KINETIC_DEBUG
			const uintptr_t base = reinterpret_cast<uintptr_t>(m_Arena);

			for (const auto& [ptr, bytes] : m_DebugPersistentRanges) {
				const uintptr_t rangeOffset = reinterpret_cast<uintptr_t>(ptr) - base;
				assert(rangeOffset + bytes <= checkpoint && "RestoreCheckpoint would reclaim a registered persistent allocation — the checkpoint was taken before this object was constructed");
			}

			std::memset(static_cast<char*>(m_Arena) + checkpoint, 0xDD, m_Offset - checkpoint);
		#endif

		m_Offset = checkpoint;
	}

	#ifdef KINETIC_DEBUG
		void ArenaAllocator::RegisterPersistent(const void* ptr, size_t bytes) {
			m_DebugPersistentRanges.emplace_back(ptr, bytes);
		}
	#endif
}