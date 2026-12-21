/// scalar.h
#pragma once
#include <compare>
#include <kinetic/utils/dataType.h>

namespace Kinetic::Utils {
	/// <summary>
	/// Represents a typed scalar value that can hold a 32-bit float, 64-bit float, 32-bit int, or 64-bit int. Provides construction from those types, type-aware conversions, and arithmetic and comparison operators.
	/// </summary>
	class Scalar {
	public:
		/// <summary>
		/// Constructs a Scalar that represents a 32-bit floating-point value.
		/// </summary>
		/// <param name="value">The float value to store in the Scalar.</param>
		Scalar(float value);

		/// <summary>
		/// Constructs a Scalar initialized from a double, setting its type to DType::Float64 and storing the value in m_Value.f64.
		/// </summary>
		/// <param name="value">The double value to store in the scalar.</param>
		Scalar(double value);

		/// <summary>
		/// Constructs a Scalar representing a 32-bit integer and initializes it with the provided value.
		/// </summary>
		/// <param name="value">The integer value used to initialize the scalar (stored in m_Value.i32).</param>
		Scalar(int32_t value);

		/// <summary>
		/// Constructs a Scalar initialized from a 64-bit signed integer.
		/// </summary>
		/// <param name="value">The 64-bit signed integer to store in the Scalar.</param>
		Scalar(int64_t value);

		/// <summary>
		/// Constructs a Scalar initialized from a 8-bit boolean value.
		/// </summary>
		/// <param name="value">The 8-bit boolean to store in the Scalar.</param>
		Scalar(bool value);

		/// <summary>
		/// Constructs a Scalar with the specified DType and initializes its stored value to zero for supported types (Float32, Float64, Int32, Int64). Throws std::runtime_error if dtype is DType::Unknown or otherwise invalid.
		/// </summary>
		/// <param name="dtype">The data type of the scalar. Determines which member of the internal storage is initialized to zero and sets the object's m_Type.</param>
		Scalar(DType dtype);

		/// <summary>
		/// Converts the object's stored scalar value to the specified type T. The conversion is performed with static_cast from the underlying representation (Float32, Float64, Int32, Int64). Throws std::runtime_error if the stored type is DType::Unknown or otherwise unrecognized.
		/// </summary>
		/// <typeparam name="T">Target type to convert the stored scalar to. T must be a type that can be constructed from float, double, int32_t, or int64_t via static_cast.</typeparam>
		/// <returns>The stored scalar value converted to type T.</returns>
		template <typename T>
		T To() const;

		/// <summary>
		/// Returns the stored type value for the object.
		/// </summary>
		/// <returns>The object's type as a DType. The method is const and does not modify the object.</returns>
		DType Type() const;

		/// <summary>
		/// Compares this Scalar with another for equality by converting values according to the stored DType. Throws std::runtime_error if the scalar type is Unknown or invalid.
		/// </summary>
		/// <param name="other">The other Scalar to compare against.</param>
		/// <returns>true if the two Scalars are equal after the type-specific conversion; otherwise false.</returns>
		bool operator==(const Scalar& other) const;

		bool operator!=(const Scalar& other) const;

		bool operator>(const Scalar& other) const;

		bool operator<(const Scalar& other) const;

		bool operator>=(const Scalar& other) const;

		bool operator<=(const Scalar& other) const;

		/// <summary>
		/// Adds two Scalar objects and returns a new Scalar containing their sum. The operation selects the arithmetic type based on scalarA.Type() and supports Float32, Float64, Int32, and Int64. Throws std::runtime_error for Unknown or unsupported DType.
		/// </summary>
		/// <param name="scalarA">Left-hand operand; its DType is used to determine the arithmetic type for the addition and the DType of the returned Scalar.</param>
		/// <param name="scalarB">Right-hand operand; converted to the same arithmetic type as scalarA before performing the addition.</param>
		/// <returns>A Scalar representing the sum of scalarA and scalarB, with DType matching scalarA.Type().</returns>
		friend Scalar operator+(const Scalar& scalarA, const Scalar& scalarB);

		/// <summary>
		/// Subtracts scalarB from scalarA and returns the result as a Scalar. The operation uses scalarA.Type() to select the underlying numeric type (Float32, Float64, Int32, Int64). Throws std::runtime_error if the DType is Unknown or otherwise unsupported.
		/// </summary>
		/// <param name="scalarA">Left-hand operand. Its DType determines the numeric type used for the subtraction.</param>
		/// <param name="scalarB">Right-hand operand. Converted to scalarA's DType before performing the subtraction.</param>
		/// <returns>A Scalar containing the result of scalarA - scalarB, with the same DType as scalarA.</returns>
		friend Scalar operator-(const Scalar& scalarA, const Scalar& scalarB);

		/// <summary>
		/// Multiplies two Scalar values, performing the operation according to scalarA's DType. Supports Float32, Float64, Int32, and Int64; throws std::runtime_error for Unknown or unsupported DType.
		/// </summary>
		/// <param name="scalarA">Left operand: const reference to a Scalar whose DType determines the arithmetic type used for the multiplication.</param>
		/// <param name="scalarB">Right operand: const reference to a Scalar that will be converted to scalarA's DType for the multiplication.</param>
		/// <returns>A Scalar holding the product of the two inputs, constructed using the same DType as scalarA.</returns>
		friend Scalar operator*(const Scalar& scalarA, const Scalar& scalarB);

		/// <summary>
		/// Divides two Scalar values, performing the operation using the numeric type indicated by the left-hand operand's DType.
		/// </summary>
		/// <param name="scalarA">Left-hand operand. Its DType determines the numeric type used to convert both operands and perform the division.</param>
		/// <param name="scalarB">Right-hand operand. It is converted to the type of scalarA before division.</param>
		/// <returns>A Scalar holding the quotient computed by converting both operands to scalarA's DType. If scalarA.Type() is Unknown (or unsupported), the function throws a std::runtime_error.</returns>
		friend Scalar operator/(const Scalar& scalarA, const Scalar& scalarB);

	private:
		bool IsFloat() const;

		bool IsIntegral() const;

		bool Is32Bit() const;

		bool Is64Bit() const;

	private:
		/// <summary>
		/// A union that can store a numeric value in one of several representations.
		/// </summary>
		union Value {
			float f32;
			double f64;
			int i32;
			long long i64;
			bool b8;
		} m_Value;

		DType m_Type; /// Member variable that holds the data type of the scalar.
	};

	std::ostream& operator<<(std::ostream& os, const Scalar& scalar);
}