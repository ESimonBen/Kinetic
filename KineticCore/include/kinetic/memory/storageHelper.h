/// storageHelper.h
#pragma once
#include <kinetic/utils/dataType.h>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace Kinetic::Memory {
    /// <summary>
    /// Helper to safely calculate memory requirements and detect overflow.
    /// </summary>
    class StorageHelper {
    public:
        /// <summary>
        /// Calculates the total byte size needed for a given number of elements of a dtype.
        /// Throws std::overflow_error if the calculation would overflow.
        /// </summary>
        static size_t CalculateBytesRequired(size_t elementCount, DType dtype) {
            if (elementCount == 0) {
                return 0;
            }

            size_t elementSize = DTypeSize(dtype);

            if (elementCount > std::numeric_limits<size_t>::max() / elementSize) {
                throw std::overflow_error(
                    "ERROR: Element count and dtype size cause integer overflow in byte calculation"
                );
            }

            return elementCount * elementSize;
        }

        /// <summary>
        /// Returns the alignment requirement for the given dtype.
        /// </summary>
        static size_t GetAlignment(DType dtype) {
            return DTypeAlign(dtype);
        }
    };
}
