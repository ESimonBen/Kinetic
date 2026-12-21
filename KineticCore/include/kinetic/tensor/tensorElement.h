/// tensorElement.h
#pragma once
#include <kinetic/utils/scalar.h>

namespace Kinetic::TensorCore {
	/// <summary>
	/// Represents a single element of a tensor with runtime-typed storage. Provides type-checked access, conversion, arithmetic assignment with a Utils::Scalar, and streaming support. The pointer qualifier (const or non-const) is selected by the template boolean isConst.
	/// </summary>
	/// <typeparam name="isConst">Compile-time boolean. If true, the internal data pointer is const-qualified (const void*); if false, it is a mutable pointer (void*).</typeparam>
	template <bool isConst>
	class TensorElement {
	public:
		/// <summary>
		/// Const member function that returns the object's stored data type.
		/// </summary>
		/// <returns>The current DType value stored in the object (the m_Type member).</returns>
		DType DataType() const {
			return m_Type;
		}

		/// <summary>
		/// Assigns a scalar value to this TensorElement, converting the scalar to the element's runtime data type (m_Type). Throws std::runtime_error if the data type is unknown or unsupported.
		/// </summary>
		/// <param name="value">The scalar value to assign. Converted via value.To() to the appropriate C++ type (float, double, int, long long) depending on this TensorElement's m_Type.</param>
		/// <returns>A reference to this TensorElement after assignment (i.e., *this).</returns>
		TensorElement& operator=(const Utils::Scalar& value) {
			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) = value.To<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) = value.To<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) = value.To<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) = value.To<long long>();
				break;

			case DType::Bool:
				*static_cast<bool*>(m_Data) = value.To<bool>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		TensorElement& operator=(const TensorElement& element) {
			if (m_Type != element.DataType()) {
				throw std::runtime_error("ERROR: Element type mismatch");
			}

			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) = element.Get<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) = element.Get<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) = element.Get<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) = element.Get<long long>();
				break;

			case DType::Bool:
				*static_cast<bool*>(m_Data) = element.Get<bool>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		/// <summary>
		/// Adds a scalar value to this TensorElement in place. Supports DType::Float32, DType::Float64, DType::Int32, and DType::Int64. Throws std::runtime_error if the scalar's type does not match the element's type or if the element's DType is Unknown.
		/// </summary>
		/// <param name="value">The scalar value to add. Must have the same type as this element (checked via value.Type()). The scalar is converted to the element's underlying C++ type before performing the addition.</param>
		/// <returns>A reference to the modified TensorElement (*this).</returns>
		TensorElement& operator+=(const Utils::Scalar& value) {
			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) += value.To<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) += value.To<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) += value.To<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) += value.To<long long>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		TensorElement& operator+=(const TensorElement& element) {
			if (m_Type != element.DataType()) {
				throw std::runtime_error("ERROR: Element type mismatch");
			}

			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) += element.Get<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) += element.Get<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) += element.Get<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) += element.Get<long long>();
				break;

			case DType::Bool:
				*static_cast<bool*>(m_Data) += element.Get<bool>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		/// <summary>
		/// Subtracts the given scalar from this TensorElement in place. Verifies that the scalar type matches the element's data type and performs the subtraction for supported numeric types.
		/// </summary>
		/// <param name="value">The scalar value to subtract from this TensorElement. Must have the same DType as the element; the value is converted to the element's concrete type (float, double, int, or long long) before subtraction.</param>
		/// <returns>A reference to this TensorElement after subtraction (i.e., *this). The function may throw std::runtime_error on a mismatched type or an unknown/unsupported data type.</returns>
		TensorElement& operator-=(const Utils::Scalar& value) {
			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) -= value.To<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) -= value.To<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) -= value.To<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) -= value.To<long long>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		TensorElement& operator-=(const TensorElement& element) {
			if (m_Type != element.DataType()) {
				throw std::runtime_error("ERROR: Element type mismatch");
			}

			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) -= element.Get<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) -= element.Get<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) -= element.Get<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) -= element.Get<long long>();
				break;

			case DType::Bool:
				*static_cast<bool*>(m_Data) -= element.Get<bool>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		/// <summary>
		/// Multiply this TensorElement's stored value in place by the given scalar. The function verifies that the scalar's type matches the element's data type and supports Float32, Float64, Int32, and Int64; it throws a runtime_error on type mismatch or unknown data type.
		/// </summary>
		/// <param name="value">The scalar multiplier. Must have the same data type as the TensorElement (checked via value.Type()). Converted to the corresponding C++ type using Utils::Scalar::To().</param>
		/// <returns>Reference to the modified TensorElement (*this).</returns>
		TensorElement& operator*=(const Utils::Scalar& value) {
			if (m_Type != value.Type()) {
				throw std::runtime_error("ERROR: Mismatched types");
			}

			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) *= value.To<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) *= value.To<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) *= value.To<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) *= value.To<long long>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		TensorElement& operator*=(const TensorElement& element) {
			if (m_Type != element.DataType()) {
				throw std::runtime_error("ERROR: Element type mismatch");
			}

			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) *= element.Get<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) *= element.Get<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) *= element.Get<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) *= element.Get<long long>();
				break;

			case DType::Bool:
				*static_cast<bool*>(m_Data) *= element.Get<bool>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		/// <summary>
		/// Divides this TensorElement in-place by a scalar value, updating and returning the element. The function checks that the scalar's type matches the element's DType and supports Float32, Float64, Int32, and Int64.
		/// </summary>
		/// <param name="value">Scalar value to divide by. Its DType must match the TensorElement's type; the value is converted with value.To() for the corresponding underlying type.</param>
		/// <returns>Reference to this TensorElement after it has been divided (i.e., *this).</returns>
		TensorElement& operator/=(const Utils::Scalar& value) {
			if (m_Type != value.Type()) {
				throw std::runtime_error("ERROR: Mismatched types");
			}

			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) /= value.To<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) /= value.To<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) /= value.To<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) /= value.To<long long>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		TensorElement& operator/=(const TensorElement& element) {
			if (m_Type != element.DataType()) {
				throw std::runtime_error("ERROR: Element type mismatch");
			}

			switch (m_Type) {
			case DType::Float32:
				*static_cast<float*>(m_Data) /= element.Get<float>();
				break;

			case DType::Float64:
				*static_cast<double*>(m_Data) /= element.Get<double>();
				break;

			case DType::Int32:
				*static_cast<int*>(m_Data) /= element.Get<int>();
				break;

			case DType::Int64:
				*static_cast<long long*>(m_Data) /= element.Get<long long>();
				break;

			case DType::Bool:
				*static_cast<bool*>(m_Data) /= element.Get<bool>();
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return *this;
		}

		/// <summary>
		/// Returns the stored value as type T after verifying the stored type matches T.
		/// </summary>
		/// <typeparam name="T">The type to retrieve. The stored type must match T (i.e., DTypeOf() must equal m_Type).</typeparam>
		/// <returns>The stored value converted to type T, returned by value. Throws std::runtime_error if the stored type does not match T. May be undefined behavior if m_Data is null or does not actually point to an object of type T.</returns>
		template <typename T>
		T Get() const {
			if (m_Type != DTypeOf<T>()) {
				throw std::runtime_error("ERROR: Mismatched types");
			}

			return *static_cast<T*>(m_Data);
		}

		/// <summary>
		/// Converts the stored value to the specified type T and returns it by value. If the stored runtime type does not match DTypeOf(), the function throws a std::runtime_error.
		/// </summary>
		/// <typeparam name="T">The target type to convert to. The stored runtime type must equal DTypeOf(); otherwise a std::runtime_error is thrown.</typeparam>
		template <typename T>
		operator T() const {
			if (m_Type != DTypeOf<T>()) {
				throw std::runtime_error("ERROR: Mismatched types");
			}

			return *const_cast<T*>(static_cast<const T*>(m_Data));
		}

		/// <summary>
		/// Writes the value of a TensorElement to the given output stream using the element's DType to determine the cast. Throws std::runtime_error if the data type is Unknown or unhandled.
		/// </summary>
		/// <param name="os">Output stream to which the tensor element's value is written.</param>
		/// <param name="element">TensorElement that contains a type tag (m_Type) and a pointer to the element data (m_Data); the function reads and prints the value according to the type.</param>
		/// <returns>A reference to the same std::ostream passed in (os), allowing stream chaining.</returns>
		friend std::ostream& PrintTensorElement(std::ostream& os, TensorElement element) {
			void* data = const_cast<void*>(element.m_Data);

			switch (element.m_Type) {
			case DType::Float32:
				os << *static_cast<float*>(data);
				break;

			case DType::Float64:
				os << *static_cast<double*>(data);
				break;

			case DType::Int32:
				os << *static_cast<int32_t*>(data);
				break;

			case DType::Int64:
				os << *static_cast<int64_t*>(data);
				break;

			case DType::Bool:
				os << ((*static_cast<bool*>(data)) ? "True" : "False");
				break;

			case DType::Unknown:
			default:
				throw std::runtime_error("ERROR: Unkown data type");
			}

			return os;
		}

		/// <summary>
		/// Writes a TensorElement to an output stream using PrintTensorElement.
		/// </summary>
		/// <param name="os">The output stream to write to (std::ostream&).</param>
		/// <param name="element">The TensorElement value to be printed to the stream.</param>
		/// <returns>A reference to the same std::ostream used for output, allowing chained insertions.</returns>
		friend std::ostream& operator<<(std::ostream& os, TensorElement element) {
			return PrintTensorElement(os, element);
		}

	private:
		using Pointer = std::conditional_t<isConst, const void*, void*>; /// Type alias that selects a pointer type with or without const qualification based on a compile-time boolean.
		friend class Tensor;

		/// <summary>
		/// Initializes a TensorElement with the provided data pointer and data type. Throws std::runtime_error if data is null.
		/// </summary>
		/// <param name="data">Pointer to the tensor's data storage. Must be non-null; the constructor throws std::runtime_error if this is null.</param>
		/// <param name="dtype">The data type (DType) describing the elements stored at data.</param>
		TensorElement(void* data, DType dtype)
			: m_Data(data), m_Type(dtype) {
			if (!m_Data) {
				throw std::runtime_error("ERROR: TensorElement must have data to access");
			}
		}
		
		Pointer m_Data; /// Member variable that stores a Pointer to data.
		DType m_Type; /// Member variable of type DType named m_Type.
	};
}