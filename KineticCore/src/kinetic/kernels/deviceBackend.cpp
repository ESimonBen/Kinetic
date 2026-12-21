/// deviceBackend.cpp
#include <string>
#include <stdexcept>
#include <kernels/deviceBackend.h>

namespace Kinetic::Kernels {
	class CPUBackend final : public DeviceBackend {
	public:
		Device SupportedDevice() const noexcept override {
			return Device::CPU();
		}
	};

	void DeviceBackend::ValidateDevice(Device device) const {
		if (device != SupportedDevice()) {
			throw std::invalid_argument("ERROR: Backend does not support requested device");
		}
	}
	
	BackendRegistry& BackendRegistry::Instance() {
		static BackendRegistry registry;
		return registry;
	}

	void BackendRegistry::InitializeCPUBackend() {
		std::call_once(m_CPUInit, [this] {m_CPUBackend = std::make_unique<CPUBackend>(); });
	}

	DeviceBackend& BackendRegistry::GetCPUBackend() {
		InitializeCPUBackend();
		return *m_CPUBackend;
	}

	DeviceBackend& BackendRegistry::GetBackend(Device device) {
		if (!IsValidDevice(device)) {
			throw std::invalid_argument("ERROR: Invalid device");
		}

		if (device.type != DeviceType::CPU) {
			throw std::runtime_error("ERROR: GPU backend is not implemented"); // Will replace this once I complete GPU backend(s)
		}

		return GetCPUBackend();
	}
}