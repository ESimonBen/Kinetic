/// scalar.h
#pragma once
#include <compare>
#include <mlCore/utils/dataType.h>

namespace MLCore::Utils {
	/// <summary>
	/// Represents a typed scalar value that can hold a 32-bit float, 64-bit float, 32-bit int, or 64-bit int. Provides construction from those types, type-aware conversions, and arithmetic and comparison operators.
	/// </summary>
	class Scalar {
	public:
		/// <summary>
		/// Constructs a Scalar that represents a 32-bit floating-point value.
		/// </summary>
		/// <param name="value">The float value to store in the Scalar.</param>
		Scalar(float value)
			: m_Type(DType::Float32) {
			m_Value.f32 = value;
		}

		/// <summary>
		/// Constructs a Scalar initialized from a double, setting its type to DType::Float64 and storing the value in m_Value.f64.
		/// </summary>
		/// <param name="value">The double value to store in the scalar.</param>
		Scalar(double value)
			: m_Type(DType::Float64) {
			m_Value.f64 = value;
		}

		/// <summary>
		/// Constructs a Scalar representing a 32-bit integer and initializes it with the provided value.
		/// </summary>
		/// <param name="value">The integer value used to initialize the scalar (stored in m_Value.i32).</param>
		Scalar(int32_t value)
			: m_Type(DType::Int32) {
			m_Value.i32 = value;
		}

		/// <summary>
		/// Constructs a Scalar initialized from a 64-bit signed integer.
		/// </summary>
		/// <param name="value">The 64-bit signed integer to store in the Scalar.</param>
		Scalar(int64_t value)
			: m_Type(DType::Int64) {
			m_Value.i64 = value;
		}

		/// <summary>
		/// Constructs a Scalar with the specified DType and initializes its stored value to zero for supported types (Float32, Float64, Int32, Int64). Throws std::runtime_error if dtype is DType::Unknown or otherwise invalid.
		/// </summary>
		/// <param name="dtype">The data type of the scalar. Determines which member of the internal storage is initialized to zero and sets the object's m_Type.</param>
		Scalar(DType dtype)
			: m_Type(dtype) {
			switch (m_Type) {
			case DType::Float32:
				m_Value.f32 = 0.0f;
				break;

			case DType::Float64:
				m_Value.f64 = 0.0;
				break;

			case DType::Int32:
				m_Value.i32 = 0;
				break;

			case DType::Int64:
				m_Value.i64 = 0ll;
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Invalid scalar DType");
			}
		}

		/// <summary>
		/// Converts the object's stored scalar value to the specified type T. The conversion is performed with static_cast from the underlying representation (Float32, Float64, Int32, Int64). Throws std::runtime_error if the stored type is DType::Unknown or otherwise unrecognized.
		/// </summary>
		/// <typeparam name="T">Target type to convert the stored scalar to. T must be a type that can be constructed from float, double, int32_t, or int64_t via static_cast.</typeparam>
		/// <returns>The stored scalar value converted to type T.</returns>
		template <typename T>
		T To() const {
			switch (m_Type) {
			case DType::Float32:
				return static_cast<T>(m_Value.f32);

			case DType::Float64:
				return static_cast<T>(m_Value.f64);

			case DType::Int32:
				return static_cast<T>(m_Value.i32);

			case DType::Int64:
				return static_cast<T>(m_Value.i64);

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Invalid scalar DType");
			}
		}

		/// <summary>
		/// Returns the stored type value for the object.
		/// </summary>
		/// <returns>The object's type as a DType. The method is const and does not modify the object.</returns>
		DType Type() const {
			return m_Type;
		}

		/// <summary>
		/// Compares this Scalar with another for equality by converting values according to the stored DType. Throws std::runtime_error if the scalar type is Unknown or invalid.
		/// </summary>
		/// <param name="other">The other Scalar to compare against.</param>
		/// <returns>true if the two Scalars are equal after the type-specific conversion; otherwise false.</returns>
		bool operator==(const Scalar& other) const {
			switch (m_Type) {
			case DType::Float32:
				return this->To<float>() == other.To<float>();

			case DType::Float64:
				return this->To<double>() == other.To<float>();

			case DType::Int32:
				return this->To<int>() == other.To<int>();

			case DType::Int64:
				return this->To<long long>() == other.To<long long>();

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Invalid scalar DType");
			}
		}

		/// <summary>
		/// Performs a three-way comparison (spaceship operator) between this Scalar and another Scalar, selecting the underlying numeric type based on the scalar's DType.
		/// </summary>
		/// <param name="other">The Scalar to compare against.</param>
		/// <returns>A std::partial_ordering value indicating whether this Scalar is less, equal, greater, or unordered relative to other.</returns>
		std::partial_ordering operator<=>(const Scalar& other) const {
			switch (m_Type) {
			case DType::Float32:
				return this->To<float>() <=> other.To<float>();

			case DType::Float64:
				return this->To<double>() <=> other.To<float>();

			case DType::Int32:
				return this->To<int>() <=> other.To<int>();

			case DType::Int64:
				return this->To<long long>() <=> other.To<long long>();

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Invalid scalar DType");
			}
		}

		/// <summary>
		/// Adds two Scalar objects and returns a new Scalar containing their sum. The operation selects the arithmetic type based on scalarA.Type() and supports Float32, Float64, Int32, and Int64. Throws std::runtime_error for Unknown or unsupported DType.
		/// </summary>
		/// <param name="scalarA">Left-hand operand; its DType is used to determine the arithmetic type for the addition and the DType of the returned Scalar.</param>
		/// <param name="scalarB">Right-hand operand; converted to the same arithmetic type as scalarA before performing the addition.</param>
		/// <returns>A Scalar representing the sum of scalarA and scalarB, with DType matching scalarA.Type().</returns>
		friend Scalar operator+(const Scalar& scalarA, const Scalar& scalarB) {
			DType type = scalarA.Type();

			switch (type) {
			case DType::Float32:
				return Scalar{ scalarA.To<float>() + scalarB.To<float>() };

			case DType::Float64:
				return Scalar{ scalarA.To<double>() + scalarB.To<double>() };

			case DType::Int32:
				return Scalar{ scalarA.To<int>() + scalarB.To<int>() };

			case DType::Int64:
				return Scalar{ scalarA.To<long long>() + scalarB.To<long long>() };

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Invalid scalar DType");
			}
		}

		/// <summary>
		/// Subtracts scalarB from scalarA and returns the result as a Scalar. The operation uses scalarA.Type() to select the underlying numeric type (Float32, Float64, Int32, Int64). Throws std::runtime_error if the DType is Unknown or otherwise unsupported.
		/// </summary>
		/// <param name="scalarA">Left-hand operand. Its DType determines the numeric type used for the subtraction.</param>
		/// <param name="scalarB">Right-hand operand. Converted to scalarA's DType before performing the subtraction.</param>
		/// <returns>A Scalar containing the result of scalarA - scalarB, with the same DType as scalarA.</returns>
		friend Scalar operator-(const Scalar& scalarA, const Scalar& scalarB) {
			DType type = scalarA.Type();

			switch (type) {
			case DType::Float32:
				return Scalar{ scalarA.To<float>() - scalarB.To<float>() };

			case DType::Float64:
				return Scalar{ scalarA.To<double>() - scalarB.To<double>() };

			case DType::Int32:
				return Scalar{ scalarA.To<int>() - scalarB.To<int>() };

			case DType::Int64:
				return Scalar{ scalarA.To<long long>() - scalarB.To<long long>() };

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Invalid scalar DType");
			}
		}

		/// <summary>
		/// Multiplies two Scalar values, performing the operation according to scalarA's DType. Supports Float32, Float64, Int32, and Int64; throws std::runtime_error for Unknown or unsupported DType.
		/// </summary>
		/// <param name="scalarA">Left operand: const reference to a Scalar whose DType determines the arithmetic type used for the multiplication.</param>
		/// <param name="scalarB">Right operand: const reference to a Scalar that will be converted to scalarA's DType for the multiplication.</param>
		/// <returns>A Scalar holding the product of the two inputs, constructed using the same DType as scalarA.</returns>
		friend Scalar operator*(const Scalar& scalarA, const Scalar& scalarB) {
			DType type = scalarA.Type();

			switch (type) {
			case DType::Float32:
				return Scalar{ scalarA.To<float>() * scalarB.To<float>() };

			case DType::Float64:
				return Scalar{ scalarA.To<double>() * scalarB.To<double>() };

			case DType::Int32:
				return Scalar{ scalarA.To<int>() * scalarB.To<int>() };

			case DType::Int64:
				return Scalar{ scalarA.To<long long>() * scalarB.To<long long>() };

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Invalid scalar DType");
			}
		}

		/// <summary>
		/// Divides two Scalar values, performing the operation using the numeric type indicated by the left-hand operand's DType.
		/// </summary>
		/// <param name="scalarA">Left-hand operand. Its DType determines the numeric type used to convert both operands and perform the division.</param>
		/// <param name="scalarB">Right-hand operand. It is converted to the type of scalarA before division.</param>
		/// <returns>A Scalar holding the quotient computed by converting both operands to scalarA's DType. If scalarA.Type() is Unknown (or unsupported), the function throws a std::runtime_error.</returns>
		friend Scalar operator/(const Scalar& scalarA, const Scalar& scalarB) {
			if (scalarA.Type() != scalarB.Type()) {
				throw std::runtime_error("ERROR: Type mismatch");
			}

			DType type = scalarA.Type();

			switch (type) {
			case DType::Float32:
				return Scalar{ scalarA.To<float>() / scalarB.To<float>() };

			case DType::Float64:
				return Scalar{ scalarA.To<double>() / scalarB.To<double>() };

			case DType::Int32:
				return Scalar{ scalarA.To<int>() / scalarB.To<int>() };

			case DType::Int64:
				return Scalar{ scalarA.To<long long>() / scalarB.To<long long>() };

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Invalid scalar DType");
			}
		}

	private:
		/// <summary>
		/// A union that can store a numeric value in one of several representations.
		/// </summary>
		union Value {
			float f32;
			double f64;
			int i32;
			long long i64;
		} m_Value;

		DType m_Type; /// Member variable that holds the data type of the scalar.
	};
}