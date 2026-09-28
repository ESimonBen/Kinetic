#include "operatorOverloads.h"
/// operatorOverloads.inl

namespace MLCore::Operations {
	template <typename T>
	inline TensorCore::Tensor<T> operator+(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return Add(A, B);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator-(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return Subtract(A, B);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator*(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return Multiply(A, B);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator/(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return Divide(A, B);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator+(const TensorCore::Tensor<T>& Input, T Scalar) {
		return ScalarAdd(Input, Scalar);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator+(T Scalar, const TensorCore::Tensor<T>& Input) {
		return ScalarAdd(Input, Scalar);
	}
	
	template<typename T>
	inline TensorCore::Tensor<T> operator++(TensorCore::Tensor<T>& Input) {
		Input = ScalarAdd(Input, static_cast<T>(1));
		return Input;
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator++(TensorCore::Tensor<T>& Input, int) {
		TensorCore::Tensor<T> Temp = Input;
		++Input;
		return Temp;
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator-(const TensorCore::Tensor<T>& Input, T Scalar) {
		return ScalarSubtract(Input, Scalar, false);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator-(T Scalar, const TensorCore::Tensor<T>& Input) {
		return ScalarSubtract(Input, Scalar, true);
	}

	template <typename T>
	inline TensorCore::Tensor<T> operator-(const TensorCore::Tensor<T>& Input) {
		return Negate(Input);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator--(TensorCore::Tensor<T>& Input) {
		Input = ScalarSubtract(Input, static_cast<T>(1), false);
		return Input;
	}

	template <typename T>
	inline TensorCore::Tensor<T> operator--(TensorCore::Tensor<T>& Input, int) {
		TensorCore::Tensor<T> Temp = Input;
		++Input;
		return Temp;
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator*(const TensorCore::Tensor<T>& Input, T Scalar) {
		return ScalarMultiply(Input, Scalar);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator*(T Scalar, const TensorCore::Tensor<T>& Input) {
		return ScalarMultiply(Input, Scalar);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator/(const TensorCore::Tensor<T>& Input, T Scalar) {
		return ScalarDivide(Input, Scalar, false);
	}
	
	template <typename T>
	inline TensorCore::Tensor<T> operator/(T Scalar, const TensorCore::Tensor<T>& Input) {
		return ScalarDivide(Input, Scalar, true);
	}
	
	template<typename T>
	inline TensorCore::Tensor<T> operator==(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return Equal(A, B);
	}
	
	template<typename T>
	inline TensorCore::Tensor<T> operator!=(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return NotEqual(A, B);
	}
	
	template<typename T>
	inline TensorCore::Tensor<T> operator>(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return GreaterThan(A, B);
	}
	
	template<typename T>
	inline TensorCore::Tensor<T> operator<(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return LessThan(A, B);
	}
	
	template<typename T>
	inline TensorCore::Tensor<T> operator>=(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return GreaterThanOrEqual(A, B);
	}
	
	template<typename T>
	inline TensorCore::Tensor<T> operator<=(const TensorCore::Tensor<T>& A, const TensorCore::Tensor<T>& B) {
		return LessThanOrEqual(A, B);
	}
}