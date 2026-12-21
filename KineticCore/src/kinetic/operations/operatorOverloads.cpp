/// operatorOverloads.cpp
#include <kinetic/operations/scalar/scalarOps.h>
#include <kinetic/operations/operatorOverloads.h>
#include <kinetic/operations/elementwise/elementwise.h>

namespace Kinetic::Operations {
	TensorCore::Tensor operator+(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return Add(A, B);
	}

	TensorCore::Tensor operator-(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return Subtract(A, B);
	}

	TensorCore::Tensor operator*(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return Multiply(A, B);
	}

	TensorCore::Tensor operator/(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return Divide(A, B);
	}

	TensorCore::Tensor operator+(const TensorCore::Tensor& A, const Utils::Scalar& Scalar) {
		return ScalarAdd(A, Scalar);
	}

	TensorCore::Tensor operator+(const Utils::Scalar& Scalar, const TensorCore::Tensor& A) {
		return ScalarAdd(A, Scalar);
	}

	TensorCore::Tensor operator-(const TensorCore::Tensor& A, const Utils::Scalar& Scalar) {
		return ScalarSub(A, Scalar, false);
	}

	TensorCore::Tensor operator-(const Utils::Scalar& Scalar, const TensorCore::Tensor& A) {
		return ScalarSub(A, Scalar, true);
	}

	TensorCore::Tensor operator-(const TensorCore::Tensor& A) {
		return ScalarMul(A, -1);
	}

	TensorCore::Tensor operator*(const TensorCore::Tensor& A, const Utils::Scalar& scalar) {
		return ScalarMul(A, scalar);
	}

	TensorCore::Tensor operator*(const Utils::Scalar& scalar, const TensorCore::Tensor& A) {
		return ScalarMul(A, scalar);
	}

	TensorCore::Tensor operator/(const TensorCore::Tensor& A, const Utils::Scalar& scalar) {
		return ScalarDiv(A, scalar, false);
	}

	TensorCore::Tensor operator/(const Utils::Scalar& scalar, const TensorCore::Tensor& A) {
		return ScalarDiv(A, scalar, true);
	}

	/*TensorCore::Tensor operator==(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return Equal(A, B);
	}

	TensorCore::Tensor operator!=(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return NotEqual(A, B);
	}

	TensorCore::Tensor operator>(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return GreaterThan(A, B);
	}

	TensorCore::Tensor operator<(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return LessThan(A, B);
	}

	TensorCore::Tensor operator>=(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return GreaterThanOrEqual(A, B);
	}

	TensorCore::Tensor operator<=(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		return LessThanOrEqual(A, B);
	}*/
}