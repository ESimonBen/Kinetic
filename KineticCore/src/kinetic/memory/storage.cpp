/// storage.cpp
#include <kinetic/memory/storage.h>
#include <kinetic/memory/storageHelper.h>

namespace Kinetic::Memory {
	Storage::Storage(std::shared_ptr<StorageBlock> block, size_t size, DType type)
		: m_Block(std::move(block)), m_Size(size), m_DataType(type)
	{}

	void* Storage::Data() noexcept {
		return m_Block ? m_Block->data : nullptr;
	}

	const void* Storage::Data() const noexcept {
		return m_Block ? m_Block->data : nullptr;
	}

	size_t Storage::Size() const {
		return m_Size;
	}

	DType Storage::DataType() const {
		return m_DataType;
	}

	std::shared_ptr<StorageBlock> Storage::Block() const {
		return m_Block;
	}

	Device Storage::GetDevice() const noexcept {
		return m_Block ? m_Block->device : Device::CPU();
	}

	Storage MakeStorage(AllocatorHandle allocator, size_t size, DType type, Device device) {
		if (!IsValidDevice(device)) {
			throw std::invalid_argument("ERROR: Invalid device");
		}

		if (!allocator || !allocator->SupportsDevice(device)) {
			throw std::invalid_argument("ERROR: Incompatible allocator");
		}

		if (type == DType::Unknown) {
			throw std::invalid_argument("ERROR: Unknown data type");
		}

		size_t bytes = StorageHelper::CalculateBytesRequired(size, type);
		size_t alignment = StorageHelper::GetAlignment(type);

		void* data = allocator->Allocate(bytes, alignment);

		if (bytes != 0 && !data) {
			throw std::bad_alloc();
		}

		try {
			return Storage{ std::make_shared<StorageBlock>(data, bytes, alignment, device, allocator), size, type };
		}
		catch (...) {
			allocator->Deallocate(data, bytes, alignment);
			throw;
		}
	}

	Storage MakeStorage(AllocatorHandle allocator, size_t size, DType type) {
		return MakeStorage(std::move(allocator), size, type, Device::CPU());
	}
}