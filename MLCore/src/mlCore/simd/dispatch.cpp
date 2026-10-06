/// dispatch.cpp
#include <cstdio>
#include <cstdint>
#include <mlCore/config.h>
#include <mlCore/simd/kernels.h>
#include <mlCore/simd/cpuFeatures.h>
#include <mlCore/simd/kernelDetails.h>

namespace MLCore::SIMD {
	template <>
	ElementwiseKernels<float>& GetKernels() {
		static ElementwiseKernels<float> kernels = [] {
			ElementwiseKernels<float> k;
			switch (CurrentLevel()) {
				#if defined (MLCORE_ARCH_X64)
					case Level::AVX2:
						k.Add = Detail::AddAVX2;
						k.Subtract = Detail::SubtractAVX2;
						k.Multiply = Detail::MultiplyAVX2;
						k.Divide = Detail::DivideAVX2;
						break;
				#endif
				#if defined (MLCORE_ARCH_ARM64)
					case Level::NEON:
						k.Add = Detail::AddNEON;
						k.Subtract = Detail::SubtractNEON;
						k.Multiply = Detail::MultiplyNEON;
						k.Divide = Detail::DivideNEON;
						break;
				#endif

				case Level::Scalar:
				default:
					k.Add = Detail::AddScalar;
					k.Subtract = Detail::SubtractScalar;
					k.Multiply = Detail::MultiplyScalar;
					k.Divide = Detail::DivideScalar;
					break;
			}

			return k;
		}();

		return kernels;
	}

	template <>
	ElementwiseKernels<double>& GetKernels() {
		static ElementwiseKernels<double> kernels = [] {
			ElementwiseKernels<double> k;

			switch (CurrentLevel()) {
				#if defined (MLCORE_ARCH_X64)
					case Level::AVX2:
						k.Add = Detail::AddAVX2;
						k.Subtract = Detail::SubtractAVX2;
						k.Multiply = Detail::MultiplyAVX2;
						k.Divide = Detail::DivideAVX2;
						break;
				#endif
				#if defined (MLCORE_ARCH_ARM64)
					case Level::NEON:
						k.Add = Detail::AddNEON;
						k.Subtract = Detail::SubtractNEON;
						k.Multiply = Detail::MultiplyNEON;
						k.Divide = Detail::DivideNEON;
						break;
				#endif

				case Level::Scalar:
				default:
					k.Add = Detail::AddScalar;
					k.Subtract = Detail::SubtractScalar;
					k.Multiply = Detail::MultiplyScalar;
					k.Divide = Detail::DivideScalar;
					break;
			}

			return k;
		}();

		return kernels;
	}

	template <>
	ElementwiseKernels<int32_t>& GetKernels() {
		static ElementwiseKernels<int32_t> kernels = [] {
			ElementwiseKernels<int32_t> k;

			switch (CurrentLevel()) {
				#if defined (MLCORE_ARCH_X64)
					case Level::AVX2:
						k.Add = Detail::AddAVX2;
						k.Subtract = Detail::SubtractAVX2;
						k.Multiply = Detail::MultiplyAVX2;
						k.Divide = Detail::DivideAVX2;
						break;
				#endif
				#if defined (MLCORE_ARCH_ARM64)
					case Level::NEON:
						k.Add = Detail::AddNEON;
						k.Subtract = Detail::SubtractNEON;
						k.Multiply = Detail::MultiplyNEON;
						k.Divide = Detail::DivideNEON;
						break;
				#endif

			case Level::Scalar:
			default:
				k.Add = Detail::AddScalar;
				k.Subtract = Detail::SubtractScalar;
				k.Multiply = Detail::MultiplyScalar;
				k.Divide = Detail::DivideScalar;
				break;
			}

			return k;
		}();

		return kernels;
	}

	template <>
	ElementwiseKernels<int64_t>& GetKernels() {
		static ElementwiseKernels<int64_t> kernels = [] {
			ElementwiseKernels<int64_t> k;

			switch (CurrentLevel()) {
				#if defined (MLCORE_ARCH_X64)
					case Level::AVX2:
						k.Add = Detail::AddAVX2;
						k.Subtract = Detail::SubtractAVX2;
						k.Multiply = Detail::MultiplyAVX2;
						k.Divide = Detail::DivideAVX2;
						break;
				#endif
				#if defined (MLCORE_ARCH_ARM64)
					case Level::NEON:
						k.Add = Detail::AddNEON;
						k.Subtract = Detail::SubtractNEON;
						k.Multiply = Detail::MultiplyNEON;
						k.Divide = Detail::DivideNEON;
						break;
				#endif

			case Level::Scalar:
			default:
				k.Add = Detail::AddScalar;
				k.Subtract = Detail::SubtractScalar;
				k.Multiply = Detail::MultiplyScalar;
				k.Divide = Detail::DivideScalar;
				break;
			}

			return k;
		}();

		return kernels;
	}
}