/// linearAlgebra.cpp
#include <numeric>
#include <utility>
#include <kinetic/memory/allocatorPolicy.h>
#include <kinetic/tensor/tensorFactories.h>
#include <kinetic/operations/operatorOverloads.h>
#include <kinetic/operations/linearAlgebra/linearAlgebra.h>

namespace Kinetic::Operations {
	template <typename T>
	void MatMultiplyImpl(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result, size_t M, size_t K, size_t N) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* srcA = A.DataPtr<T>();
		const T* srcB = B.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		// Only contiguous implementation for now
		for (size_t i = 0; i < M; ++i) {
			for (size_t k = 0; k < K; ++k) {
				T aVal = srcA[i * K + k];

				for (size_t j = 0; j < N; ++j) {
					dst[i * N + j] += aVal * srcB[k * N + j];
				}
			}
		}
	}

	TensorCore::Tensor MatMultiply(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		// Eventually will add batched matrix multiplication for tensors
		// above 2 dimensions broadcasting with those tensors with batches
		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operations between tensors on different devices are forbidden");
		}
		
		if (A.Rank() != 2 or B.Rank() != 2) {
			throw std::runtime_error("ERROR: Only 2D tensors are supported for now");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot do matrix multiplication with boolean tensors");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		if (!resultAllocator) {
			throw std::runtime_error("ERROR: Operations between tensors on different allocators are forbidden");
		}

		size_t M = A.Dims()[0];
		size_t K = A.Dims()[1];
		size_t N = B.Dims()[1];

		if (K != B.Dims()[0]) {
			throw std::runtime_error("ERROR: Inner dimensions do not match");
		}

		DType type = TensorCore::ResultType(A, B);

		TensorCore::Tensor newA = A.To(type);
		TensorCore::Tensor newB = B.To(type);

		TensorCore::Tensor C{ {M, N}, type, A.GetDevice(), resultAllocator};
		C.Fill(0);

		switch (type) {
		case DType::Float32:
			MatMultiplyImpl<float>(newA, newB, C, M, K, N);
			break;

		case DType::Float64:
			MatMultiplyImpl<double>(newA, newB, C, M, K, N);
			break;

		case DType::Int32:
			MatMultiplyImpl<int32_t>(newA, newB, C, M, K, N);
			break;

		case DType::Int64:
			MatMultiplyImpl<int64_t>(newA, newB, C, M, K, N);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		if (A.RequiresGrad() || B.RequiresGrad()) {
			C.SetRequiresGrad(true);
		}

		return C;
	}

	TensorCore::Tensor Transpose(const TensorCore::Tensor& A) {
		if (A.Rank() != 2) {
			throw std::runtime_error("ERROR: Only 2D tensors are supported for now");
		}

		std::vector<size_t> dims = { A.Dims()[1], A.Dims()[0] };
		std::vector<size_t> strides = { A.Strides()[1], A.Strides()[0] };

		auto impl = std::make_shared<TensorCore::TensorImpl>(
			Utils::Shape{ dims },
			strides,
			A.GetImpl()->storage,
			A.GetDevice(),
			A.GetAllocator(),
			A.GetImpl()->offset,
			A.RequiresGrad()
		);

		TensorCore::Tensor result{ impl };

		return result;
	}

	template <typename T>
	void DotImpl(const TensorCore::Tensor& A, const TensorCore::Tensor& B, TensorCore::Tensor& result) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* srcA = A.DataPtr<T>();
		const T* srcB = B.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		size_t size = A.NumElements();
		
		// Contiguous implementation only
		for (size_t i = 0; i < size; ++i) {
			dst[0] += srcA[i] * srcB[i];
		}
	}

	TensorCore::Tensor Dot(const TensorCore::Tensor& A, const TensorCore::Tensor& B) {
		if (A.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if (A.GetDevice() != B.GetDevice()) {
			throw std::runtime_error("ERROR: Operations between tensors on different devices are forbidden");
		}

		if (A.DataType() == DType::Bool || B.DataType() == DType::Bool) {
			throw std::runtime_error("ERROR: Cannot do matrix multiplication with boolean tensors");
		}

		if (A.Rank() != 1 || B.Rank() != 1 || A.NumElements() != B.NumElements()) {
			throw std::runtime_error("ERROR: Only 1D tensors of the same size supported");
		}

		Memory::AllocatorHandle resultAllocator = Memory::ResolveOperationAllocator(A, B);

		DType type = TensorCore::ResultType(A, B);

		TensorCore::Tensor newA = A.To(type);
		TensorCore::Tensor newB = B.To(type);

		TensorCore::Tensor C{ {1}, type, A.GetDevice(), resultAllocator};
		C.Fill(0);

		switch (type) {
		case DType::Float32:
			DotImpl<float>(newA, newB, C);
			break;

		case DType::Float64:
			DotImpl<double>(newA, newB, C);
			break;

		case DType::Int32:
			DotImpl<int32_t>(newA, newB, C);
			break;

		case DType::Int64:
			DotImpl<int64_t>(newA, newB, C);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		if (A.RequiresGrad() || B.RequiresGrad()) {
			C.SetRequiresGrad(true);
		}

		return C;
	}

	template <typename T>
	void LUFactorizeImpl(const TensorCore::Tensor& A, TensorCore::Tensor& LU, TensorCore::Tensor& pivots, bool pivot) {
		DType type = A.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		// TODO
		const T* src = A.DataPtr<T>();
		T* luDst = LU.DataPtr<T>();
		int32_t* pivotDst = pivots.DataPtr<int32_t>();

		size_t rank = A.Rank();
		size_t rows = A.Dims()[rank - 1];
		size_t cols = A.Dims()[rank - 2];

		std::copy_n(src, rows * cols, luDst);

		const size_t kMax = std::min(rows, cols);

		for (size_t k = 0; k < kMax; ++k) {
			size_t pivotRow = k;

			if (pivot) {
				T maxVal = std::abs(luDst[k * cols + k]);

				for (size_t i = k + 1; i < rows; ++i) {
					T value = std::abs(luDst[i * cols + k]);

					if (value > maxVal) {
						maxVal = value;
						pivotRow = i;
					}
				}
			}

			pivotDst[k] = static_cast<int32_t>(pivotRow);

			if (pivotRow != k) {
				for (size_t j = 0; j < cols; ++j) {
					std::swap(luDst[k * cols + j], luDst[pivotRow * cols + j]);
				}
			}

			const T diagonal = luDst[k * cols + k];

			if (diagonal == static_cast<T>(0)) {
				throw std::runtime_error("ERROR: Zero pivot encountered");
			}

			for (size_t i = k + 1; i < rows; ++i) {
				luDst[i * cols + k] /= diagonal;

				const T multiplier = luDst[i * cols + k];

				// Update the trailing submatrix.
				for (size_t j = k + 1; j < cols; ++j) {
					luDst[i * cols + j] -= multiplier * luDst[k * cols + j];
				}
			}
		}
	}

	std::tuple<TensorCore::Tensor, TensorCore::Tensor> LUFactorize(const TensorCore::Tensor& A, bool pivot) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensor cannot be null");
		}

		if (A.DataType() != DType::Float32 && A.DataType() != DType::Float64) {
			throw std::runtime_error("ERROR: Cannot find LU factor of integral or boolean tensor");
		}

		if (A.Rank() != 2) {
			throw std::runtime_error("ERROR: Cannot get LU of non-2D tensor");
		}

		DType type = A.DataType();

		size_t rank = A.Rank();
		size_t pivotSize = std::min(A.Dims()[rank - 1], A.Dims()[rank - 2]);

		TensorCore::Tensor LU{ A.GetShape(), type, A.GetDevice(), A.GetAllocator()};
		TensorCore::Tensor pivots{ {pivotSize}, DType::Int32, A.GetDevice(), A.GetAllocator()};

		switch (type) {
		case DType::Float32:
			LUFactorizeImpl<float>(A, LU, pivots, pivot);
			break;

		case DType::Float64:
			LUFactorizeImpl<double>(A, LU, pivots, pivot);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error("ERROR: Unknown data type");
		}

		if (A.RequiresGrad()) {
			LU.SetRequiresGrad(true);
		}

		return { LU, pivots };
	}

	template <typename T>
	void LUSolveImpl(const TensorCore::Tensor& LU, const TensorCore::Tensor& pivots, const TensorCore::Tensor& B, TensorCore::Tensor& result, bool pivot, bool adjoint) {
		DType type = LU.DataType();

		if (type != DTypeOf<T>()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		const T* luSrc = LU.DataPtr<T>();
		const int32_t* pivotSrc = (pivot) ? pivots.DataPtr<int32_t>() : nullptr;
		const T* b = B.DataPtr<T>();
		T* dst = result.DataPtr<T>();

		Memory::ArenaScope scope(Runtime::MLContext::GetThreadScratchAllocator());

		size_t n = LU.Dims()[0];
		size_t rhsCount = result.Rank() == 1 ? 1 : result.Dims()[1];

		auto& allocator = Runtime::MLContext::GetThreadScratchAllocator();

		T* rhs = allocator.Allocate<T>(n);
		T* solution = allocator.Allocate<T>(n);
		T* workspace = allocator.Allocate<T>(n);

		for (size_t col = 0; col < rhsCount; ++col) {
			for (size_t row = 0; row < n; ++row) {
				rhs[row] = result.Rank() == 1 ? b[row] : b[row * rhsCount + col];
			}

			std::copy_n(rhs, n, workspace);

			if (!adjoint) {
				if (pivot) {
					for (size_t k = 0; k < n; ++k) {
						const int32_t p = pivotSrc[k];

						if (p < 0 || static_cast<size_t>(p) >= n) {
							throw std::runtime_error("ERROR: Invalid pivot index");
						}

						std::swap(workspace[k], workspace[static_cast<size_t>(p)]);
					}
				}

				for (size_t i = 0; i < n; ++i) {
					T sum = workspace[i];

					for (size_t j = 0; j < i; ++j) {
						sum -= luSrc[i * n + j] * workspace[j];
					}

					workspace[i] = sum;
				}

				for (size_t i = n; i-- > 0;) {
					T sum = workspace[i];

					for (size_t j = i + 1; j < n; ++j) {
						sum -= luSrc[i * n + j] * solution[j];
					}

					const T diagonal = luSrc[i * n + i];

					if (diagonal == T{ 0 }) {
						throw std::runtime_error("ERROR: Singular matrix");
					}

					solution[i] = sum / diagonal;
				}
			}
			else {
				for (size_t i = 0; i < n; ++i) {
					T sum = workspace[i];

					for (size_t j = 0; j < i; ++j) {
						sum -= luSrc[j * n + i] * solution[j];
					}

					const T diagonal = luSrc[i * n + i];

					if (diagonal == T{ 0 }) {
						throw std::runtime_error("ERROR: Singular matrix");
					}

					solution[i] = sum / diagonal;
				}

				for (size_t i = n; i-- > 0;) {
					T sum = solution[i];

					for (size_t j = i + 1; j < n; ++j) {
						sum -= luSrc[j * n + i] * workspace[j];
					}

					workspace[i] = sum;
				}

				if (pivot) {
					for (size_t k = n; k-- > 0;) {
						const int32_t p = pivots[k];

						if (p < 0 || static_cast<size_t>(p) >= n) {
							throw std::runtime_error("ERROR: Invalid pivot index");
						}

						std::swap(workspace[k], workspace[static_cast<size_t>(p)]);
					}
				}

				std::copy_n(workspace, n, solution);
			}

			// Scatter the solution into the result.
			for (size_t row = 0; row < n; ++row) {
				if (result.Rank() == 1) {
					dst[row] = solution[row];
				}
				else {
					dst[row * rhsCount + col] = solution[row];
				}
			}
		}
	}

	TensorCore::Tensor LUSolve(TensorCore::Tensor& LU, TensorCore::Tensor& pivots, TensorCore::Tensor& B, bool pivot, bool adjoint) {
		if (LU.IsEmpty() || pivots.IsEmpty() || B.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensors cannot be null");
		}

		if ((LU.GetDevice() != pivots.GetDevice()) || (LU.GetDevice() != B.GetDevice())) {
			throw std::runtime_error("ERROR: Operations between tensors on different devices are forbidden");
		}

		if ((LU.DataType() != DType::Float32 && LU.DataType() != DType::Float64) || (B.DataType() != DType::Float32 && B.DataType() != DType::Float64)) {
			throw std::runtime_error("ERROR: Cannot solve LU factorization of integral or boolean tensor");
		}

		if (LU.Rank() != 2 || LU.Dims()[0] != LU.Dims()[1]) {
			throw std::runtime_error("ERROR: Tensor must be a square matrix");
		}

		if (B.DataType() != LU.DataType()) {
			throw std::runtime_error("ERROR: Type mismatch");
		}

		Memory::AllocatorHandle allocator = Memory::ResolveOperationAllocator(LU, B);

		if (!allocator) {
			throw std::runtime_error("ERROR: Incompatible allocators");
		}

		TensorCore::Tensor luInput = LU.IsContiguous() ? LU : LU.Contiguous();

		TensorCore::Tensor rhsInput = B.IsContiguous() ? B : B.Contiguous();

		TensorCore::Tensor pivotInput = pivots.IsContiguous() ? pivots : pivots.Contiguous();

		TensorCore::Tensor result { B.GetShape(), B.DataType(), B.GetDevice(), allocator};
		 
		switch (LU.DataType()) {
		case DType::Float32:
			LUSolveImpl<float>(luInput, pivotInput, rhsInput, result, pivot, adjoint);
			break;

		case DType::Float64:
			LUSolveImpl<double>(luInput, pivotInput, rhsInput, result, pivot, adjoint);
			break;

		case DType::Unknown:
		default:
			throw std::runtime_error(
				"LUSolve: Unsupported dtype");
		}

		if (LU.RequiresGrad()) {
			result.SetRequiresGrad(true);
		}

		return result;
	}

	TensorCore::Tensor Inverse(const TensorCore::Tensor& A) {
		if (A.IsEmpty()) {
			throw std::runtime_error("ERROR: Input tensor cannot be null");
		}

		if (A.DataType() != DType::Float32 && A.DataType() != DType::Float64) {
			throw std::runtime_error("ERROR: Cannot find inverse of integral or boolean tensor");
		}

		if (A.Rank() != 2 || A.Dims()[0] != A.Dims()[1]) {
			throw std::runtime_error("ERROR: Tensor must be a square matrix");
		}

		auto [LU, pivots] = LUFactorize(A);
		auto identity = TensorCore::Identity(A.Dims()[0], A.DataType(), A.GetDevice(), A.GetAllocator());
		auto inverse = LUSolve(LU, pivots, identity);

		return inverse;
	}
}