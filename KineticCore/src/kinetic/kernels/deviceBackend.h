/// deviceBackend.h
#pragma once
#include <mutex>
#include <memory>
#include <kinetic/device/device.h>

namespace Kinetic::Kernels {
    /// <summary>
    /// Provides access to device-specific kernel implementations.
    /// Each device backend encapsulates the selection and invocation of operation kernels.
    /// </summary>
    class DeviceBackend {
    public:
        virtual ~DeviceBackend() = default;

        /// <summary>
        /// Returns the device this backend supports.
        /// </summary>
        [[nodiscard]] virtual Device SupportedDevice() const noexcept = 0;

        /// <summary>
        /// Validates that the backend can handle the given device.
        /// Throws std::invalid_argument if the device is not supported.
        /// </summary>
        virtual void ValidateDevice(Device device) const;
    };

    /// <summary>
    /// Factory to create and retrieve device backends.
    /// Currently only CPU is supported.
    /// </summary>
    class BackendRegistry {
    public:
        static BackendRegistry& Instance();

        /// <summary>
        /// Returns the backend for the given device.
        /// Throws std::invalid_argument if the device type is not supported.
        /// </summary>
        [[nodiscard]] DeviceBackend& GetBackend(Device device);

        /// <summary>
        /// Returns the backend for CPU operations.
        /// </summary>
        [[nodiscard]] DeviceBackend& GetCPUBackend();

    private:
        BackendRegistry() = default;
        std::unique_ptr<DeviceBackend> m_CPUBackend;
        std::once_flag m_CPUInit;
        void InitializeCPUBackend();
    };
}