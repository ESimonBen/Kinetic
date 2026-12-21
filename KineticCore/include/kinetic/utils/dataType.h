 /// dataType.h
#pragma once
#include <cstdint>
#include <ostream>

namespace Kinetic {
	/// <summary>
	/// Represents a data type identifier with a 32-bit unsigned underlying type.
	/// </summary>
	enum class DType : uint32_t {
		Float32,
		Float64,
		Int32,
		Int64,
		Bool,
		Unknown,
	};

	constexpr auto Float32 = DType::Float32;
	constexpr auto Float64 = DType::Float64;
	constexpr auto Int32 = DType::Int32;
	constexpr auto Int64 = DType::Int64;
	constexpr auto Bool = DType::Bool;

	/// <summary>
	/// Writes a human-readable name of the DType value to the given output stream, followed by a newline.
	/// </summary>
	/// <param name="os">The output stream to receive the textual representation.</param>
	/// <param name="type">The DType value to be written (e.g., Float32, Float64, Int32, Int64, Unknown).</param>
	/// <returns>A reference to the same std::ostream passed in, allowing chained stream operations.</returns>
	inline std::ostream& operator<<(std::ostream& os, DType type) {
		switch (type) {
		case DType::Float32:
			os << "Float32\n";
			break;

		case DType::Float64:
			os << "Float64\n";
			break;

		case DType::Int32:
			os << "Int32\n";
			break;

		case DType::Int64:
			os << "Int64\n";
			break;

		case DType::Bool:
			os << "Bool\n";
			break;

		case DType::Unknown:
			os << "Unknown\n";
			break;
		}

		return os;
	}

	/// <summary>
	/// Primary template that associates a C++ type with a DType enumeration; the default mapping yields DType::Unknown.
	/// </summary>
	/// <typeparam name="T">The C++ type being described by the trait.</typeparam>
	template <typename T>
	struct DTypeTraits {
		static constexpr DType value = DType::Unknown;
	};

	/// <summary>
	/// Explicit specialization of DTypeTraits for float that defines the trait value as DType::Float32.
	/// </summary>
	template <>
	struct DTypeTraits<float> {
		static constexpr DType value = DType::Float32;
	};

	/// <summary>
	/// Specialization of DTypeTraits for the double type that maps it to DType::Float64.
	/// </summary>
	template <>
	struct DTypeTraits<double> {
		static constexpr DType value = DType::Float64;
	};

	/// <summary>
	/// Specialization of DTypeTraits for int32_t that exposes the corresponding DType enumerator.
	/// </summary>
	template <>
	struct DTypeTraits<int32_t> {
		static constexpr DType value = DType::Int32;
	};

	/// <summary>
	/// Full specialization of DTypeTraits for int64_t that maps the C++ type int64_t to the DType::Int64 enumeration value.
	/// </summary>
	template <>
	struct DTypeTraits<int64_t> {
		static constexpr DType value = DType::Int64;
	};

	template <>
	struct DTypeTraits<bool> {
		static constexpr DType value = DType::Bool;
	};

	/// <summary>
	/// Retrieves the DType associated with the template type T using DTypeTraits, evaluated at compile time.
	/// </summary>
	/// <typeparam name="T">The type for which the corresponding DType is obtained.</typeparam>
	/// <returns>The DType value provided by DTypeTraits::value (a compile-time constant).</returns>
	template <typename T>
	inline constexpr DType DTypeOf() {
		return DTypeTraits<T>::value;
	}

	/// <summary>
	/// Returns the size in bytes for the specified DType. Throws std::runtime_error if the type is DType::Unknown or otherwise unrecognized.
	/// </summary>
	/// <param name="type">The data type to query (DType enum). Supported cases: DType::Float32, DType::Float64, DType::Int32, DType::Int64, DType::Bool.</param>
	/// <returns>The size in bytes corresponding to the given DType (size_t).</returns>
	inline size_t DTypeSize(DType type) {
		switch (type) {
		case DType::Float32:
			return sizeof(float);

		case DType::Float64:
			return sizeof(double);

		case DType::Int32:
			return sizeof(int);

		case DType::Int64:
			return sizeof(long long);

		case DType::Bool:
			return sizeof(bool);

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unkown data type");
		}
	}

	/// <summary>
	/// Returns the alignment (in bytes) required for the specified DType.
	/// </summary>
	/// <param name="dtype">The data type (DType enum) for which to obtain the alignment.</param>
	/// <returns>The alignment in bytes for the given data type.</returns>
	inline size_t DTypeAlign(DType dtype) {
		switch (dtype) {
		case DType::Float32:
			return alignof(float);

		case DType::Float64:
			return alignof(double);

		case DType::Int32:
			return alignof(int);

		case DType::Int64:
			return alignof(long long);

		case DType::Bool:
			return alignof(bool);

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unkown data type");
		}
	}
}