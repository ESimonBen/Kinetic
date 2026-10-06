 /// storage.h
#pragma once
#include <cstddef>
#include <mlCore/utils/dataType.h>
#include <mlCore/memory/allocator.h>

namespace MLCore::Memory {
	/// <summary>
	/// Represents a lightweight storage handle that references a contiguous block of memory with an associated size and data type. The class performs shallow copies (shares the pointer) and supports move semantics to transfer the pointer without copying the underlying storage.
	/// </summary>
	class Storage {
	public:
		/// <summary>
		/// Initializes a Storage object with a data pointer, size, and data type. Validates that if size is non-zero the data pointer must be non-null, otherwise throws std::runtime_error.
		/// </summary>
		/// <param name="data">Pointer to the storage memory. May be nullptr only when size is 0.</param>
		/// <param name="size">Size of the storage (in bytes or units as defined by the context). If non-zero, data must be non-null.</param>
		/// <param name="dataType">Specifies the type of the stored data (DType).</param>
		Storage(void* data, size_t size, DType dataType)
			: m_Data(data), m_Size(size), m_DataType(dataType) {
			if (!m_Data && m_Size != 0) {
				throw std::runtime_error("ERROR: Storage data must exist or size must be 0");
			}
		}

		/// <summary>
		/// Copy constructor that initializes a new Storage object by copying the members of another Storage. The constructor performs a member-wise copy of m_Data, m_Size, and m_DataType and is noexcept.
		/// </summary>
		/// <param name="other">The Storage instance to copy from.</param>
		Storage(const Storage& other) noexcept
			: m_Data(other.m_Data), m_Size(other.m_Size), m_DataType(other.m_DataType)
		{}

		/// <summary>
		/// Copy assignment operator that assigns the contents of another Storage to this object. Performs member-wise assignment of m_Data, m_Size, and m_DataType with a self-assignment check and is noexcept.
		/// </summary>
		/// <param name="other">The source Storage to copy from.</param>
		/// <returns>A reference to this Storage after assignment (i.e., *this).</returns>
		Storage& operator=(const Storage& other) noexcept {
			if (this != &other) {
				m_Data = other.m_Data;
				m_Size = other.m_Size;
				m_DataType = other.m_DataType;
			}

			return *this;
		}

		/// <summary>
		/// Move constructor (noexcept) that transfers ownership of internal resources from another Storage instance to this one, leaving the source in a valid, empty state.
		/// </summary>
		/// <param name="other">Rvalue reference to a Storage object whose internal resources will be moved into this instance. After the move, other.m_Data is set to nullptr, other.m_Size to 0, and other.m_DataType to DType::Unknown.</param>
		Storage(Storage&& other) noexcept
			: m_Data(other.m_Data), m_Size(other.m_Size), m_DataType(other.m_DataType) {
			other.m_Data = nullptr;
			other.m_Size = 0;
			other.m_DataType = DType::Unknown;
		}

		/// <summary>
		/// Move-assigns another Storage into this one, transferring ownership of its resources.
		/// </summary>
		/// <param name="other">Rvalue-reference to the Storage to move from. Its internal resources (m_Data, m_Size, m_DataType) are transferred to this object. After the move, other is left in a valid but empty state (m_Data = nullptr, m_Size = 0, m_DataType = DType::Unknown). A self-assignment check prevents action if this and other are the same object.</param>
		/// <returns>A reference to this Storage after the move (i.e., *this).</returns>
		Storage& operator=(Storage&& other) noexcept {
			if (this != &other) {
				m_Data = other.m_Data;
				m_Size = other.m_Size;
				m_DataType = other.m_DataType;

				other.m_Data = nullptr;
				other.m_Size = 0;
				other.m_DataType = DType::Unknown;
			}

			return *this;
		}

		/// <summary>
		/// Returns a pointer to the object's internal data.
		/// </summary>
		/// <returns>A void pointer to the internal data member m_Data.</returns>
		void* Data() {
			return m_Data;
		}

		/// <summary>
		/// Returns a pointer to the object's internal data without allowing modification.
		/// </summary>
		/// <returns>A const void* pointer to the object's internal data buffer. The data cannot be modified through this pointer; the method is const and does not modify the object.</returns>
		const void* Data() const {
			return m_Data;
		}

		/// <summary>
		/// Returns the current size stored in the object.
		/// </summary>
		/// <returns>The stored size as a size_t value.</returns>
		size_t Size() const {
			return m_Size;
		}

		/// <summary>
		/// Returns the data type stored in the object.
		/// </summary>
		/// <returns>The current data type (DType) held by the object.</returns>
		DType DataType() const {
			return m_DataType;
		}

	private:
		void* m_Data; /// Opaque pointer to associated data or memory.
		size_t m_Size; /// Holds the size associated with an object, typically the number of elements.
		DType m_DataType; /// Member variable that holds a data type value.
	};

	/// <summary>
	/// Allocates memory from the given arena and returns a Storage object that wraps the allocated buffer for the specified element count and data type.
	/// </summary>
	/// <param name="allocator">The ArenaAllocator used to allocate the memory buffer.</param>
	/// <param name="size">The number of elements to allocate space for (element count, not bytes).</param>
	/// <param name="dtype">The data type of the elements; used to determine element size and alignment via DTypeSize/DTypeAlign.</param>
	/// <returns>A Storage object wrapping the allocated memory buffer for the specified number of elements and data type (the Storage is initialized with the allocated pointer, size, and dtype).</returns>
	inline Storage MakeStorage(ArenaAllocator& allocator, size_t size, DType dtype) {
		void* data = allocator.Allocate(size * DTypeSize(dtype), DTypeAlign(dtype));
		return Storage(data, size, dtype);
	}
}