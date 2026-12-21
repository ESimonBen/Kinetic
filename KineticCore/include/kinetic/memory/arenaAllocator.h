/// allocator.h
#pragma once
#include <vector>
#include <kinetic/config.h>
#include <kinetic/memory/allocator.h>

namespace Kinetic::Memory {
	/// <summary>
	/// A simple arena (region) allocator that provides fast linear allocation from a contiguous block of memory. The allocator reserves a fixed-capacity buffer and hands out raw memory without individual deallocations; allocations are reclaimed by calling Reset.
	/// </summary>
	class ArenaAllocator : public IAllocator {
	public:
		/// <summary>
		/// Constructs an ArenaAllocator by allocating a contiguous memory arena of the specified size. Initializes internal capacity and offset, and (when KINETIC_DEBUG is defined) fills the arena with 0xCD. Throws std::bad_alloc if allocation fails.
		/// </summary>
		/// <param name="arenaSize">The size in bytes of the arena to allocate.</param>
		ArenaAllocator(size_t arenaSize = 0x40000000);

		/// <summary>
		/// Destructor for ArenaAllocator that frees the arena memory and clears the internal pointer.
		/// </summary>
		~ArenaAllocator();

		/// <summary>
		/// Deleted copy constructor
		/// </summary>
		ArenaAllocator(const ArenaAllocator&) = delete;

		/// <summary>
		/// Deleted copy assignment operator
		/// </summary>
		ArenaAllocator& operator=(const ArenaAllocator&) = delete;

		/// <summary>
		/// Allocates a block of memory of the given size from the arena, returning a pointer aligned to the requested alignment. Updates the allocator's internal offset. Throws std::bad_alloc if the arena is not set or there is insufficient capacity. If size is 0, returns nullptr. In debug builds the returned memory is filled with 0xCD.
		/// </summary>
		/// <param name="size">The number of bytes to allocate. If zero, the function returns nullptr and does not advance the allocator.</param>
		/// <param name="alignment">The required alignment in bytes for the returned pointer. The pointer returned will be aligned to this value (alignment should be a non-zero power of two; behavior is undefined otherwise).</param>
		/// <returns>A pointer to the allocated memory block aligned to 'alignment', or nullptr if size is 0.</returns>
		virtual void* Allocate(size_t bytes, size_t alignment) override;

		/// <summary>
		/// Allocates storage for a given number of objects of type T from the arena and returns a pointer to the first element.
		/// </summary>
		/// <typeparam name="T">The element type to allocate.</typeparam>
		/// <param name="size">The number of T objects to allocate.</param>
		/// <returns>A pointer to the first of the allocated T objects (nullptr or implementation-defined on allocation failure). The allocation is sized for size * sizeof(T) and aligned to alignof(T).</returns>
		template <typename T>
		T* Allocate(size_t size) {
			return static_cast<T*>(Allocate(size * sizeof(T), alignof(T)));
		}

		virtual void Deallocate(void* ptr, size_t bytes, size_t alignment) override{}

		/// <summary>
		/// Resets the allocator to its initial state. In debug builds, fills the arena memory with 0xDD and sets the internal offset back to 0. This does not free the underlying memory buffer.
		/// </summary>
		void Reset();

		/// <summary>
		/// Returns the total capacity of the arena allocator.
		/// </summary>
		/// <returns>The arena's capacity as a size_t value.</returns>
		size_t Capacity() const;

		/// <summary>
		/// Returns the number of bytes currently used by the arena allocator.
		/// </summary>
		/// <returns>The number of bytes used in the arena (size_t), as represented by m_Offset.</returns>
		size_t UsedBytes() const;

		/// <summary>
		/// Returns the number of bytes remaining in the arena allocator without modifying its state.
		/// </summary>
		/// <returns>The number of bytes available for allocation (computed as m_Capacity - m_Offset).</returns>
		size_t Remaining() const;

		/// <summary>
		/// Checks whether the allocator has been initialized (i.e., has a non-null arena).
		/// </summary>
		/// <returns>true if the allocator is initialized (m_Arena is not null); otherwise false.</returns>
		bool IsInitialized() const;

		/// <summary>
		/// Returns the current allocation offset (checkpoint) of the arena allocator.
		/// </summary>
		/// <returns>A size_t value representing the current offset within the arena. This value serves as a checkpoint of the allocator's state and can be used later to restore or roll back to this position.</returns>
		size_t Checkpoint() const;

		/// <summary>
		/// Restores the allocator's allocation offset to a previously recorded checkpoint, releasing any allocations made after that checkpoint. In debug builds (KINETIC_DEBUG) the freed memory is overwritten with 0xDD. If the provided checkpoint is greater than the current offset, std::out_of_range is thrown.
		/// </summary>
		/// <param name="checkpoint">The offset (in bytes) to restore the allocator to. Must be less than or equal to the current allocation offset; otherwise std::out_of_range is thrown.</param>
		void RestoreCheckpoint(size_t checkpoint);

		#ifdef KINETIC_DEBUG
		/// <summary>
		/// Registers a persistent memory range (pointer and size) in the allocator's debug tracking list.
		/// </summary>
		/// <param name="ptr">Pointer to the start of the memory range to mark as persistent for debugging purposes.</param>
		/// <param name="bytes">Size in bytes of the memory range to register.</param>
		void RegisterPersistent(const void* ptr, size_t bytes);
		#endif

	private:
		void* m_Arena; /// Pointer to a memory arena buffer.
		size_t m_Capacity; /// Holds the total capacity of the memory arena, in bytes.
		size_t m_Offset; /// A size_t variable that stores an offset value.

		#ifdef KINETIC_DEBUG
			std::vector<std::pair<const void*, size_t>> m_DebugPersistentRanges; /// Container of persistent debug memory ranges, each represented as a pointer and a size.
		#endif
	};

	class ArenaScope {
	public:
		explicit ArenaScope(ArenaAllocator& arena)
			: m_Arena(arena), m_Checkpoint(arena.Checkpoint())
		{}

		~ArenaScope() {
			m_Arena.RestoreCheckpoint(m_Checkpoint);
		}

		ArenaScope(const ArenaScope&) = delete;
		ArenaScope& operator=(const ArenaScope&) = delete;

	private:
		ArenaAllocator& m_Arena;
		size_t m_Checkpoint;
	 };
}