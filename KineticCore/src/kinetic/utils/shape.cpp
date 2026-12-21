/// shape.cpp
 /// shape.inl
#include <numeric>
#include <iostream>
#include <stdexcept>
#include <kinetic/utils/shape.h>

namespace Kinetic::Utils {
	Shape::Shape(const std::vector<size_t>& dims)
		: m_Dims(dims) {
		if (m_Dims.empty()) {
			m_NumElements = 0;
			return;
		}

		m_NumElements = 1;
		for (size_t d : m_Dims) {
			m_NumElements *= d;
		}
	}

	Shape::Shape(const Shape& other) noexcept
		: m_Dims(other.m_Dims), m_NumElements(other.m_NumElements)
	{}

	Shape::Shape(Shape&& other) noexcept
		: m_Dims(std::move(other.m_Dims)), m_NumElements(other.m_NumElements)
	{}

	Shape& Shape::operator=(const Shape& other) noexcept {
		if (*this != other) {
			m_Dims = other.m_Dims;
			m_NumElements = other.m_NumElements;
		}

		return *this;
	}

	Shape& Shape::operator=(Shape&& other) noexcept {
		if (*this != other) {
			m_Dims = std::move(other.m_Dims);
			m_NumElements = other.m_NumElements;
		}

		return *this;
	}

	size_t Shape::operator[](size_t i) const {
		return m_Dims[i];
	}

	size_t Shape::Rank() const {
		return m_Dims.size();
	}

	size_t Shape::NumElements() const {
		return m_NumElements;
	}

	const std::vector<size_t>& Shape::Dims() const {
		return m_Dims;
	}

	void Shape::Print() const {
		PrintShape(std::cout, (*this));
	}

	std::ostream& PrintShape(std::ostream& os, const Shape& shape) {
		os << "Shape: {";

		size_t size = shape.Rank();

		for (size_t i = 0; i < size; ++i) {
			os << shape[i];

			if (i == size - 1) {
				continue;
			}

			os << " ";
		}

		os << "}\n";

		return os;
	}

	bool Shape::operator==(const Shape& other) const {
		return m_Dims == other.m_Dims;
	}

	bool Shape::operator!=(const Shape& other) const {
		return !(*this == other);
	}

	std::ostream& operator<<(std::ostream& os, const Shape& shape) {
		return PrintShape(os, shape);
	}
}