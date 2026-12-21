/// operatorOverloads.h
#pragma once
#include <kinetic/utils/scalar.h>
#include <kinetic/tensor/tensor.h>

namespace Kinetic::Operations {
	TensorCore::Tensor operator+(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator-(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator*(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator/(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator+(const TensorCore::Tensor& A, const Utils::Scalar& Scalar);

	TensorCore::Tensor operator+(const Utils::Scalar& Scalar, const TensorCore::Tensor& A);

	void operator+=(TensorCore::Tensor& A, const TensorCore::Tensor& B);

	void operator+=(TensorCore::Tensor& A, const Utils::Scalar& scalar);

	TensorCore::Tensor operator++(TensorCore::Tensor& A);

	TensorCore::Tensor operator++(TensorCore::Tensor& A, int);

	TensorCore::Tensor operator-(const TensorCore::Tensor& A, const Utils::Scalar& Scalar);

	TensorCore::Tensor operator-(const Utils::Scalar& Scalar, const TensorCore::Tensor& A);

	TensorCore::Tensor operator-(const TensorCore::Tensor& A);

	void operator-=(TensorCore::Tensor& A, const TensorCore::Tensor& B);

	void operator-=(TensorCore::Tensor& A, const Utils::Scalar& scalar);

	TensorCore::Tensor operator--(TensorCore::Tensor& A);

	TensorCore::Tensor operator--(TensorCore::Tensor& A, int);

	TensorCore::Tensor operator*(const TensorCore::Tensor& A, const Utils::Scalar& scalar);

	TensorCore::Tensor operator*(const Utils::Scalar& scalar, const TensorCore::Tensor& A);

	void operator*=(TensorCore::Tensor& A, const TensorCore::Tensor& B);

	void operator*=(TensorCore::Tensor& A, const Utils::Scalar& scalar);

	TensorCore::Tensor operator/(const TensorCore::Tensor& A, const Utils::Scalar& scalar);

	TensorCore::Tensor operator/(const Utils::Scalar& scalar, const TensorCore::Tensor& A);

	void operator/=(TensorCore::Tensor& A, const TensorCore::Tensor& B);

	void operator/=(TensorCore::Tensor& A, const Utils::Scalar& scalar); 

	TensorCore::Tensor operator==(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator!=(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator>(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator<(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator>=(const TensorCore::Tensor& A, const TensorCore::Tensor& B);

	TensorCore::Tensor operator<=(const TensorCore::Tensor& A, const TensorCore::Tensor& B);
}