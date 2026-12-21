/// device.h
#pragma once
#include <cstdint>

namespace Kinetic {
	enum class DeviceType : uint8_t {
		CPU,
		GPU
	};

	struct Device {
		DeviceType type = DeviceType::CPU;
		int32_t index = 0;

		[[nodiscard]] static constexpr Device CPU() noexcept {
			return { DeviceType::CPU, 0 };
		}

		[[nodiscard]] static constexpr Device GPU(int32_t index = 0) noexcept {
			return { DeviceType::GPU, index };
		}

		bool operator==(const Device&) const = default;

		bool operator!=(const Device&) const = default;
	};

	[[nodiscard]] constexpr bool IsValidDevice(Device d) noexcept {
		return d.index >= 0 && (d.type != DeviceType::CPU || d.index == 0);
	}
}