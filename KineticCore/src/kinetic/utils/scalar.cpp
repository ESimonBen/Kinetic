/// scalar.cpp
#include <kinetic/utils/scalar.h>

namespace Kinetic::Utils {
	Scalar::Scalar(float value)
		: m_Type(DType::Float32) {
		m_Value.f32 = value;
	}

	Scalar::Scalar(double value)
		: m_Type(DType::Float64) {
		m_Value.f64 = value;
	}

	Scalar::Scalar(int32_t value)
		: m_Type(DType::Int32) {
		m_Value.i32 = value;
	}

	Scalar::Scalar(int64_t value)
		: m_Type(DType::Int64) {
		m_Value.i64 = value;
	}

	Scalar::Scalar(bool value)
		: m_Type(DType::Bool) {
		m_Value.b8 = value;
	}

	Scalar::Scalar(DType dtype)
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

		case DType::Bool:
			m_Value.b8 = false;
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Invalid scalar DType");
		}
	}

	template <typename T>
	inline T Scalar::To() const {
		switch (m_Type) {
		case DType::Float32:
			return static_cast<T>(m_Value.f32);

		case DType::Float64:
			return static_cast<T>(m_Value.f64);

		case DType::Int32:
			return static_cast<T>(m_Value.i32);

		case DType::Int64:
			return static_cast<T>(m_Value.i64);

		case DType::Bool:
			return static_cast<T>(m_Value.b8);

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Invalid scalar DType");
		}
	}

	DType Scalar::Type() const {
		return m_Type;
	}

	bool Scalar::operator==(const Scalar& other) const {
		switch (m_Type) {
		case DType::Float32:
			return this->To<float>() == other.To<float>();

		case DType::Float64:
			return this->To<double>() == other.To<float>();

		case DType::Int32:
			return this->To<int>() == other.To<int>();

		case DType::Int64:
			return this->To<long long>() == other.To<long long>();

		case DType::Bool:
			return this->To<bool>() == other.To<bool>();

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Invalid scalar DType");
		}
	}

	bool Scalar::operator!=(const Scalar& other) const {
		switch (m_Type) {
		case DType::Float32:
			return this->To<float>() != other.To<float>();

		case DType::Float64:
			return this->To<double>() != other.To<float>();

		case DType::Int32:
			return this->To<int>() != other.To<int>();

		case DType::Int64:
			return this->To<long long>() != other.To<long long>();

		case DType::Bool:
			return this->To<bool>() != other.To<bool>();

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Invalid scalar DType");
		}
	}

	bool Scalar::operator>(const Scalar& other) const {
		if (Type() == DType::Bool || other.Type() == DType::Bool) {
			throw std::runtime_error("ERROR: Inequality between bools is forbidden");
		}

		switch (m_Type) {
		case DType::Float32:
			return this->To<float>() > other.To<float>();

		case DType::Float64:
			return this->To<double>() > other.To<float>();

		case DType::Int32:
			return this->To<int>() > other.To<int>();

		case DType::Int64:
			return this->To<long long>() > other.To<long long>();

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Invalid scalar DType");
		}
	}

	bool Scalar::operator<(const Scalar& other) const {
		if (Type() == DType::Bool || other.Type() == DType::Bool) {
			throw std::runtime_error("ERROR: Inequality between bools is forbidden");
		}

		switch (m_Type) {
		case DType::Float32:
			return this->To<float>() < other.To<float>();

		case DType::Float64:
			return this->To<double>() < other.To<float>();

		case DType::Int32:
			return this->To<int>() < other.To<int>();

		case DType::Int64:
			return this->To<long long>() < other.To<long long>();

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Invalid scalar DType");
		}
	}

	bool Scalar::operator>=(const Scalar& other) const {
		if (Type() == DType::Bool || other.Type() == DType::Bool) {
			throw std::runtime_error("ERROR: Inequality between bools is forbidden");
		}

		switch (m_Type) {
		case DType::Float32:
			return this->To<float>() >= other.To<float>();

		case DType::Float64:
			return this->To<double>() >= other.To<float>();

		case DType::Int32:
			return this->To<int>() >= other.To<int>();

		case DType::Int64:
			return this->To<long long>() >= other.To<long long>();

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Invalid scalar DType");
		}
	}

	bool Scalar::operator<=(const Scalar& other) const {
		if (Type() == DType::Bool || other.Type() == DType::Bool) {
			throw std::runtime_error("ERROR: Inequality between bools is forbidden");
		}

		switch (m_Type) {
		case DType::Float32:
			return this->To<float>() <= other.To<float>();

		case DType::Float64:
			return this->To<double>() <= other.To<float>();

		case DType::Int32:
			return this->To<int>() <= other.To<int>();

		case DType::Int64:
			return this->To<long long>() <= other.To<long long>();

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Invalid scalar DType");
		}
	}

	Scalar operator+(const Scalar& scalarA, const Scalar& scalarB) {
		if (scalarA.Type() == DType::Bool || scalarB.Type() == DType::Bool) {
			throw std::runtime_error("ERROR: Addition between boolean scalars is forbidden");
		}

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

	Scalar operator-(const Scalar& scalarA, const Scalar& scalarB) {
		if (scalarA.Type() == DType::Bool || scalarB.Type() == DType::Bool) {
			throw std::runtime_error("ERROR: Subtraction between boolean scalars is forbidden");
		}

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

	Scalar operator*(const Scalar& scalarA, const Scalar& scalarB) {
		if (scalarA.Type() == DType::Bool || scalarB.Type() == DType::Bool) {
			throw std::runtime_error("ERROR: Multiplication between boolean scalars is forbidden");
		}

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

	Scalar operator/(const Scalar& scalarA, const Scalar& scalarB) {
		if (scalarA.Type() == DType::Bool || scalarB.Type() == DType::Bool) {
			throw std::runtime_error("ERROR: Division between boolean scalars is forbidden");
		}

		DType type = DType::Unknown;

		if (scalarA.Is64Bit() || scalarB.Is64Bit()) {
			type = DType::Float64;
		}
		else {
			type = DType::Float32;
		}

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

	bool Scalar::IsFloat() const {
		return m_Type == DType::Float32 || m_Type == DType::Float64;
	}

	bool Scalar::IsIntegral() const {
		return m_Type == DType::Int32 || m_Type == DType::Int64;
	}

	bool Scalar::Is32Bit() const {
		return m_Type == DType::Int32 || m_Type == DType::Float32;
	}

	bool Scalar::Is64Bit() const {
		return m_Type == DType::Int64 || m_Type == DType::Float64;
	}

	std::ostream& operator<<(std::ostream& os, const Scalar& scalar) {
		DType type = scalar.Type();

		os << "Type: " << type;
		os << "Value: ";

		switch (type) {
		case DType::Float32:
			os << scalar.To<float>() << "\n";
			break;

		case DType::Float64:
			os << scalar.To<double>() << "\n";
			break;

		case DType::Int32:
			os << scalar.To<int32_t>() << "\n";
			break;

		case DType::Int64:
			os << scalar.To<int64_t>() << "\n";
			break;

		case DType::Bool:
			os << ((scalar.To<bool>()) ? "True" : "False") << "\n";
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		return os;
	}
}