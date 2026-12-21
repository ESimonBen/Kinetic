/// dispatch.cpp
#include <cstdio>
#include <cstdint>
#include <kinetic/config.h>
#include <kinetic/simd/kernels.h>
#include <kinetic/simd/cpuFeatures.h>
#include <kinetic/simd/kernelDetails.h>

namespace Kinetic::SIMD {
	template <>
	ElementwiseKernels<float>& GetKernels() {
		static ElementwiseKernels<float> kernels = [] {
			ElementwiseKernels<float> k;
			switch (CurrentLevel()) {
				#if defined (KINETIC_ARCH_X64)
					case Level::AVX2:
						k.Add = Detail::AddAVX2;
						k.Subtract = Detail::SubtractAVX2;
						k.Multiply = Detail::MultiplyAVX2;
						k.Divide = Detail::DivideAVX2;
						k.Power = Detail::PowerAVX2;
						k.Exp = Detail::ExpAVX2;
						k.Log = Detail::LogAVX2;
						k.Fill = Detail::FillAVX2;
						break;
				#endif
				#if defined (KINETIC_ARCH_ARM64)
					case Level::NEON:
						k.Add = Detail::AddNEON;
						k.Subtract = Detail::SubtractNEON;
						k.Multiply = Detail::MultiplyNEON;
						k.Divide = Detail::DivideNEON;
						k.Exp = Detail::ExpNEON;
						break;
				#endif

				case Level::Scalar:
				default:
					k.Add = Detail::AddScalar;
					k.Subtract = Detail::SubtractScalar;
					k.Multiply = Detail::MultiplyScalar;
					k.Divide = Detail::DivideScalar;
					k.Power = Detail::PowerScalar;
					k.Exp = Detail::ExpScalar;
					k.Log = Detail::LogScalar;
					k.Fill = Detail::FillScalar;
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
				#if defined (KINETIC_ARCH_X64)
					case Level::AVX2:
						k.Add = Detail::AddAVX2;
						k.Subtract = Detail::SubtractAVX2;
						k.Multiply = Detail::MultiplyAVX2;
						k.Divide = Detail::DivideAVX2;
						k.Power = Detail::PowerAVX2;
						k.Exp = Detail::ExpAVX2;
						k.Log = Detail::LogAVX2;
						k.Fill = Detail::FillAVX2;
						break;
				#endif
				#if defined (KINETIC_ARCH_ARM64)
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
					k.Power = Detail::PowerScalar;
					k.Exp = Detail::ExpScalar;
					k.Log = Detail::LogScalar;
					k.Fill = Detail::FillScalar;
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
				#if defined (KINETIC_ARCH_X64)
					case Level::AVX2:
						k.Add = Detail::AddAVX2;
						k.Subtract = Detail::SubtractAVX2;
						k.Multiply = Detail::MultiplyAVX2;
						k.Divide = Detail::DivideAVX2;
						k.Power = Detail::PowerAVX2;
						k.Exp = Detail::ExpAVX2;
						k.Log = Detail::LogAVX2;
						k.Fill = Detail::FillAVX2;
						break;
				#endif
				#if defined (KINETIC_ARCH_ARM64)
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
				k.Power = Detail::PowerScalar;
				k.Exp = Detail::ExpScalar;
				k.Log = Detail::LogScalar;
				k.Fill = Detail::FillScalar;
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
				#if defined (KINETIC_ARCH_X64)
					case Level::AVX2:
						k.Add = Detail::AddAVX2;
						k.Subtract = Detail::SubtractAVX2;
						k.Multiply = Detail::MultiplyAVX2;
						k.Divide = Detail::DivideAVX2;
						k.Power = Detail::PowerAVX2;
						k.Exp = Detail::ExpAVX2;
						k.Log = Detail::LogAVX2;
						k.Fill = Detail::FillAVX2;
						break;
				#endif
				#if defined (KINETIC_ARCH_ARM64)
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
				k.Power = Detail::PowerScalar;
				k.Exp = Detail::ExpScalar;
				k.Log = Detail::LogScalar;
				k.Fill = Detail::FillScalar;
				break;
			}

			return k;
		}();

		return kernels;
	}
}