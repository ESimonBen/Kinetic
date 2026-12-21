/// storage.h
#pragma once
#include <kinetic/utils/dataType.h>
#include <kinetic/memory/allocator.h>

namespace Kinetic::Memory {
	struct StorageBlock{
		void* data;
		size_t bytes;
		size_t alignment;
		Device device;
		AllocatorHandle allocator;

		StorageBlock(void* data, size_t bytes, size_t alignment, Device device, AllocatorHandle owner)
			: data(data), bytes(bytes), alignment(alignment), device(device), allocator(std::move(owner))
		{}

		~StorageBlock() {
			if (data) {
				allocator->Deallocate(data, bytes, alignment);
			}
		}
	};

	class Storage {
	public:
		Storage(std::shared_ptr<StorageBlock> block, size_t size, DType type);

		void* Data() noexcept;

		const void* Data() const noexcept;

		size_t Size() const;

		DType DataType() const;

		std::shared_ptr<StorageBlock> Block() const;

		Device GetDevice() const noexcept;

	private:
		std::shared_ptr<StorageBlock> m_Block;
		size_t m_Size;
		DType m_DataType;
	};

	Storage MakeStorage(AllocatorHandle allocator, size_t size, DType type, Device device);

	Storage MakeStorage(AllocatorHandle allocator, size_t size, DType type);
}