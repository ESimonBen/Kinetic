/// operationDispatch.h
#pragma once
#include <kinetic/tensor/tensor.h>
#include <kinetic/device/device.h>
#include <kinetic/utils/dataType.h>

namespace Kinetic::Operations::Detail {
    /// <summary>
    /// Validates that all tensors have a compatible device for operation execution.
    /// Currently only CPU is supported. Throws std::invalid_argument if any tensor is on GPU.
    /// </summary>
    void ValidateDevicesCompatible(const std::vector<TensorCore::Tensor>& tensors, const char* operation);

    /// <summary>
    /// Validates that all tensors have the same dtype.
    /// Throws std::runtime_error if dtypes are mixed.
    /// </summary>
    void ValidateDTypesCompatible(const std::vector<TensorCore::Tensor>& tensors, const char* operation);

    /// <summary>
    /// Validates that the output tensor has compatible device and dtype with inputs.
    /// Throws on mismatch.
    /// </summary>
    void ValidateOutputTensor(const TensorCore::Tensor& output, 
                               const std::vector<TensorCore::Tensor>& inputs,
                               const char* operation);
}
