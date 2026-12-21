/// simdTests.cpp
#include <doctest/doctest.h>
#include <kinetic/simd/cpuFeatures.h>

using namespace Kinetic::SIMD;

TEST_SUITE("SIMD Tests") {
	TEST_CASE("CPU SIMD Detection") {
		SUBCASE("DetectBestLevel returns a valid level") {
			Level level = DetectBestLevel();
			bool isValidLevel = level == Level::AVX2 || level == Level::NEON || level == Level::Scalar;

			CHECK(isValidLevel);
		}

		SUBCASE("ForceLeve overrides CurrentLevel and ResetLevel resets it") {
			Level detected = DetectBestLevel();

			ForceLevel(Level::Scalar);

			CHECK(CurrentLevel() == Level::Scalar);

			ResetLevel();

			CHECK(CurrentLevel() == detected);
		}
	}
}
