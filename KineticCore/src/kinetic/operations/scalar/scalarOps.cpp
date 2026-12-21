/// scalarOps.cpp
#include <kinetic/operations/scalar/scalarOps.h>

namespace Kinetic::Operations {
	template <typename T>
	void ScalarAddImpl(const TensorCore::Tensor& A, const Utils::Scalar& scalar, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();
		T val = scalar.To<T>();

		size_t size = A.NumElements();

		for (size_t i = 0; i < size; ++i) {
			dst[i] = src[i] + val;
		}
	}

	TensorCore::Tensor ScalarAdd(const TensorCore::Tensor& A, const Utils::Scalar& scalar) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator()};

		switch (type) {
		case DType::Float32:
			ScalarAddImpl<float>(A, scalar, B);
			break;

		case DType::Float64:
			ScalarAddImpl<double>(A, scalar, B);
			break;

		case DType::Int32:
			ScalarAddImpl<int32_t>(A, scalar, B);
			break;

		case DType::Int64:
			ScalarAddImpl<int64_t>(A, scalar, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	template <typename T>
	void ScalarSubImpl(const TensorCore::Tensor& A, const Utils::Scalar& scalar, TensorCore::Tensor& result, bool scalarOnLeft) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();
		T val = scalar.To<T>();

		size_t size = A.NumElements();

		for (size_t i = 0; i < size; ++i) {
			dst[i] = (scalarOnLeft) ? val - src[i] : src[i] - val;
		}
	}

	TensorCore::Tensor ScalarSub(const TensorCore::Tensor& A, const Utils::Scalar& scalar, bool scalarOnLeft) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			ScalarSubImpl<float>(A, scalar, B, scalarOnLeft);
			break;

		case DType::Float64:
			ScalarSubImpl<double>(A, scalar, B, scalarOnLeft);
			break;

		case DType::Int32:
			ScalarSubImpl<int32_t>(A, scalar, B, scalarOnLeft);
			break;

		case DType::Int64:
			ScalarSubImpl<int64_t>(A, scalar, B, scalarOnLeft);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	template <typename T>
	void ScalarMulImpl(const TensorCore::Tensor& A, const Utils::Scalar& scalar, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();
		T val = scalar.To<T>();

		size_t size = A.NumElements();

		for (size_t i = 0; i < size; ++i) {
			dst[i] = src[i] * val;
		}
	}

	TensorCore::Tensor ScalarMul(const TensorCore::Tensor& A, const Utils::Scalar& scalar) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			ScalarMulImpl<float>(A, scalar, B);
			break;

		case DType::Float64:
			ScalarMulImpl<double>(A, scalar, B);
			break;

		case DType::Int32:
			ScalarMulImpl<int32_t>(A, scalar, B);
			break;

		case DType::Int64:
			ScalarMulImpl<int64_t>(A, scalar, B);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}

	template <typename T>
	void ScalarDivImpl(const TensorCore::Tensor& A, const Utils::Scalar& scalar, TensorCore::Tensor& result, bool scalarOnLeft) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* src = A.DataPtr<T>();
		T* dst = result.DataPtr<T>();
		T val = scalar.To<T>();

		size_t size = A.NumElements();

		for (size_t i = 0; i < size; ++i) {
			dst[i] = (scalarOnLeft) ? val / src[i] : src[i] / val;
		}
	}

	TensorCore::Tensor ScalarDiv(const TensorCore::Tensor& A, const Utils::Scalar& scalar, bool scalarOnLeft) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		DType type = A.DataType();

		TensorCore::Tensor B{ A.GetShape(), type, A.GetDevice(), A.GetAllocator() };

		switch (type) {
		case DType::Float32:
			ScalarDivImpl<float>(A, scalar, B, scalarOnLeft);
			break;

		case DType::Float64:
			ScalarDivImpl<double>(A, scalar, B, scalarOnLeft);
			break;

		case DType::Int32:
			ScalarDivImpl<int32_t>(A, scalar, B, scalarOnLeft);
			break;

		case DType::Int64:
			ScalarDivImpl<int64_t>(A, scalar, B, scalarOnLeft);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("Unknown data type");
		}

		if (A.RequiresGrad()) {
			B.SetRequiresGrad(true);
		}

		return B;
	}
}