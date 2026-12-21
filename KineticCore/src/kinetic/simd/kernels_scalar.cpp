/// kernels_scalar.cpp
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <kinetic/simd/kernelDetails.h>

namespace Kinetic::SIMD::Detail {
	/// <summary>
	/// Performs element-wise addition of two float arrays and stores the results in an output array.
	/// </summary>
	/// <param name="a">Pointer to the first operand array (must point to at least n floats).</param>
	/// <param name="b">Pointer to the second operand array (must point to at least n floats).</param>
	/// <param name="out">Pointer to the output array (must point to at least n floats) where sums are written.</param>
	/// <param name="n">Number of elements to process.</param>
	void AddScalar(const float* a, const float* b, float* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] + b[i];
		}
	}

	/// <summary>
	/// Performs element-wise subtraction of two float arrays and stores the results in an output array.
	/// </summary>
	/// <param name="a">Pointer to the first operand array (must point to at least n floats).</param>
	/// <param name="b">Pointer to the second operand array (must point to at least n floats).</param>
	/// <param name="out">Pointer to the output array (must point to at least n floats) where differences are written.</param>
	/// <param name="n">Number of elements to process.</param>
	void SubtractScalar(const float* a, const float* b, float* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] - b[i];
		}
	}

	/// <summary>
	/// Performs element-wise multiplication of two float arrays and stores the results in an output array.
	/// </summary>
	/// <param name="a">Pointer to the first operand array (must point to at least n floats).</param>
	/// <param name="b">Pointer to the second operand array (must point to at least n floats).</param>
	/// <param name="out">Pointer to the output array (must point to at least n floats) where products are written.</param>
	/// <param name="n">Number of elements to process.</param>
	void MultiplyScalar(const float* a, const float* b, float* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] * b[i];
		}
	}

	/// <summary>
	/// Performs element-wise division of two float arrays and stores the results in an output array.
	/// </summary>
	/// <param name="a">Pointer to the dividend array (must point to at least n floats).</param>
	/// <param name="b">Pointer to the divisor array (must point to at least n floats; elements should not be zero).</param>
	/// <param name="out">Pointer to the output array (must point to at least n floats) where quotients are written.</param>
	/// <param name="n">Number of elements to process.</param>
	void DivideScalar(const float* a, const float* b, float* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] / b[i];
		}
	}

	void PowerScalar(const float* a, float power, float* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = std::powf(a[i], power);
		}
	}

	void ExpScalar(const float* a, float* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = std::expf(a[i]);
		}
	}

	void LogScalar(const float* a, float* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = std::logf(a[i]);
		}
	}

	void FillScalar(float* a, float val, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			a[i] = val;
		}
	}

	/// <summary>
	/// Performs element-wise addition of two double arrays and stores the results in an output array.
	/// </summary>
	/// <param name="a">Pointer to the first operand array (must point to at least n doubles).</param>
	/// <param name="b">Pointer to the second operand array (must point to at least n doubles).</param>
	/// <param name="out">Pointer to the output array (must point to at least n doubles) where sums are written.</param>
	void AddScalar(const double* a, const double* b, double* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] + b[i];
		}
	}

	/// <summary>
	/// Performs element-wise subtraction of two double arrays and stores the results in an output array.
	/// </summary>
	/// <param name="a">Pointer to the first operand array (must point to at least n doubles).</param>
	/// <param name="b">Pointer to the second operand array (must point to at least n doubles).</param>
	/// <param name="out">Pointer to the output array (must point to at least n doubles) where differences are written.</param>
	void SubtractScalar(const double* a, const double* b, double* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] - b[i];
		}
	}

	/// <summary>
	/// Performs element-wise multiplication of two double arrays and stores the results in an output array.
	/// </summary>
	/// <param name="a">Pointer to the first operand array (must point to at least n doubles).</param>
	/// <param name="b">Pointer to the second operand array (must point to at least n doubles).</param>
	/// <param name="out">Pointer to the output array (must point to at least n doubles) where products are written.</param>
	void MultiplyScalar(const double* a, const double* b, double* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] * b[i];
		}
	}

	/// <summary>
	/// Performs element-wise division of two double arrays and stores the results in an output array.
	/// </summary>
	/// <param name="a">Pointer to the dividend array (must point to at least n doubles).</param>
	/// <param name="b">Pointer to the divisor array (must point to at least n doubles; elements should not be zero).</param>
	/// <param name="out">Pointer to the output array (must point to at least n doubles) where quotients are written.</param>
	void DivideScalar(const double* a, const double* b, double* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] / b[i];
		}
	}

	void PowerScalar(const double* a, double power, double* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = std::pow(a[i], power);
		}
	}

	void ExpScalar(const double* a, double* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = std::exp(a[i]);
		}
	}

	void LogScalar(const double* a, double* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = std::log(a[i]);
		}
	}

	void FillScalar(double* a, double val, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			a[i] = val;
		}
	}

	void AddScalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] + b[i];
		}
	}

	void SubtractScalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] - b[i];
		}
	}

	void MultiplyScalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] * b[i];
		}
	}

	void DivideScalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] / b[i];
		}
	}

	void PowerScalar(const int32_t* a, int32_t power, int32_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = static_cast<int32_t>(std::powf(a[i], power));
		}
	}

	void ExpScalar(const int32_t* a, int32_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = static_cast<int32_t>(std::expf(a[i]));
		}
	}

	void LogScalar(const int32_t* a, int32_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = static_cast<int32_t>(std::logf(a[i]));
		}
	}

	void FillScalar(int32_t* a, int32_t val, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			a[i] = val;
		}
	}

	void AddScalar(const int64_t* a, const int64_t* b, int64_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] + b[i];
		}
	}

	void SubtractScalar(const int64_t* a, const int64_t* b, int64_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] - b[i];
		}
	}

	void MultiplyScalar(const int64_t* a, const int64_t* b, int64_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] * b[i];
		}
	}

	void DivideScalar(const int64_t* a, const int64_t* b, int64_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = a[i] / b[i];
		}
	}

	void PowerScalar(const int64_t* a, int64_t power, int64_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = static_cast<int64_t>(std::pow(a[i], power));
		}
	}

	void ExpScalar(const int64_t* a, int64_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = static_cast<int64_t>(std::exp(a[i]));
		}
	}

	void LogScalar(const int64_t* a, int64_t* out, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			out[i] = static_cast<int64_t>(std::log(a[i]));
		}
	}

	void FillScalar(int64_t* a, int64_t val, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			a[i] = val;
		}
	}
}