/// reductionTests.cpp
#include <doctest/doctest.h>
#include <kinetic/operations/reduction/reduction.h>

using namespace Kinetic::Utils;

using namespace Kinetic::TensorCore;
using namespace Kinetic::Operations;

TEST_SUITE("Reduction Operations Tests") {
	TEST_CASE("GlobalSum") {
		SUBCASE("GlobalSum Calculation") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = GlobalSum(A);

			CHECK(B.GetShape() == Shape(1));
			CHECK(B[0] == 21);
		}

		SUBCASE("GlobalSum on an empty tensor returns 0") {
			Tensor<float> A(Shape{});

			auto B = GlobalSum(A);

			CHECK(B.GetShape() == Shape(1));
			CHECK(B[0] == 0);
		}

		SUBCASE("GlobalSum propagates requires-grad") {
			Tensor<float> A({2, 2});
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = GlobalSum(A);

			CHECK(B.RequiresGrad());
		}
	}

	TEST_CASE("GlobalMean") {
		SUBCASE("GlobalMean Calculation") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = GlobalMean(A);

			CHECK(B.GetShape() == Shape(1));
			CHECK(B[0] == 3.5);
		}

		SUBCASE("GlobalMean throws if the tensor is empty") {
			Tensor<float> A(Shape{});

			CHECK_THROWS_AS(GlobalMean(A), std::runtime_error);
		}

		SUBCASE("GlobalMean propagates requires-grad") {
			Tensor<float> A({ 2, 3 });
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = GlobalMean(A);

			CHECK(B.RequiresGrad());
		}
	}

	TEST_CASE("GlobalMax") {
		SUBCASE("GlobalMax Operation") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = GlobalMax(A);

			CHECK(B.GetShape() == Shape(1));
			CHECK(B[0] == 6);
		}

		SUBCASE("GlobalMax throws if the tensor is empty") {
			Tensor<float> A(Shape{});

			CHECK_THROWS_AS(GlobalMax(A), std::runtime_error);
		}

		SUBCASE("GlobalMax propagates requires-grad") {
			Tensor<float> A({ 2, 3 });
			A.Fill(4.0f);
			A.SetRequiresGrad(true);

			auto B = GlobalMax(A);

			CHECK(B.RequiresGrad());
		}
	}

	TEST_CASE("GlobalMin") {
		SUBCASE("GlobalMin Operation") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = GlobalMin(A);

			CHECK(B.GetShape() == Shape(1));
			CHECK(B[0] == 1);
		}

		SUBCASE("GlobalMin throws if the tensor is empty") {
			Tensor<float> A(Shape{});

			CHECK_THROWS_AS(GlobalMin(A), std::runtime_error);
		}

		SUBCASE("GlobalMin propagates requires-grad") {
			Tensor<float> A({ 2, 3 });
			A.Fill(5.0f);
			A.SetRequiresGrad(true);

			auto B = GlobalMin(A);

			CHECK(B.RequiresGrad());
		}
	}

	TEST_CASE("AxisSum") {
		SUBCASE("AxisSum Calculation (KeepDims)") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = AxisSum(A, 0, true);

			CHECK(B.GetShape() == Shape(1, 3));
			CHECK(B[0] == 5);
			CHECK(B[1] == 7);
			CHECK(B[2] == 9);
		}

		SUBCASE("AxisSum Calculation (No KeepDims)") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = AxisSum(A, 0, false);

			CHECK(B.GetShape() == Shape(3));
			CHECK(B[0] == 5);
			CHECK(B[1] == 7);
			CHECK(B[2] == 9);
		}

		SUBCASE("AxisSum with invalid axis throws") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			CHECK_THROWS_AS(AxisSum(A, 2), std::out_of_range);
		}

		SUBCASE("AxisSum with empty dims throws") {
			Tensor<float> A(Shape{});

			CHECK_THROWS_AS(AxisSum(A, 0), std::out_of_range);
		}

		SUBCASE("AxisSum propagates requires-grad") {
			Tensor<float> A({ 2, 3 });
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = AxisSum(A, 1);

			CHECK(B.RequiresGrad());
		}
	}

	TEST_CASE("AxisMean") {
		SUBCASE("AxisMean Calculation (KeepDims)") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = AxisMean(A, 0, true);

			CHECK(B.GetShape() == Shape(1, 3));
			CHECK(B[0] == doctest::Approx(2.5f));
			CHECK(B[1] == doctest::Approx(3.5f));
			CHECK(B[2] == doctest::Approx(4.5f));
		}

		SUBCASE("AxisMean Calculation (No KeepDims)") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = AxisMean(A, 0, false);

			CHECK(B.GetShape() == Shape(3));
			CHECK(B[0] == doctest::Approx(2.5f));
			CHECK(B[1] == doctest::Approx(3.5f));
			CHECK(B[2] == doctest::Approx(4.5f));
		}

		SUBCASE("AxisMean with invalid axis throws") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			CHECK_THROWS_AS(AxisMean(A, 2), std::out_of_range);
		}

		SUBCASE("AxisMean with empty dims throws") {
			Tensor<float> A(Shape{});

			CHECK_THROWS_AS(AxisMean(A, 0), std::out_of_range);
		}

		SUBCASE("AxisMean propagates requires-grad") {
			Tensor<float> A({ 2, 3 });
			A.Fill(5.0f);
			A.SetRequiresGrad(true);

			auto B = AxisMean(A, 0);

			CHECK(B.RequiresGrad());
		}
	}

	TEST_CASE("AxisMax") {
		SUBCASE("AxisMax Operation (KeepDims)") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = AxisMax(A, 0, true);

			CHECK(B.GetShape() == Shape(1, 3));
			CHECK(B[0] == 4);
			CHECK(B[1] == 5);
			CHECK(B[2] == 6);
		}

		SUBCASE("AxisMax Operation (No KeepDims)") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = AxisMax(A, 0, false);

			CHECK(B.GetShape() == Shape(3));
			CHECK(B[0] == 4);
			CHECK(B[1] == 5);
			CHECK(B[2] == 6);
		}

		SUBCASE("AxisMax with invalid axis throws") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			CHECK_THROWS_AS(AxisMax(A, 2), std::out_of_range);
		}

		SUBCASE("AxisMax with empty dims") {
			Tensor<float> A(Shape{});

			CHECK_THROWS_AS(AxisMax(A, 0), std::out_of_range);
		}

		SUBCASE("AxisMax propagates requires-grad") {
			Tensor<float> A({ 2, 3 });
			A.Fill(2.0f);
			A.SetRequiresGrad(true);

			auto B = AxisMax(A, 0);

			CHECK(B.RequiresGrad());
		}
	}

	TEST_CASE("AxisMin") {
		SUBCASE("AxisMin Operation (KeepDims)") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = AxisMin(A, 0, true);

			CHECK(B.GetShape() == Shape(1, 3));
			CHECK(B[0] == 1);
			CHECK(B[1] == 2);
			CHECK(B[2] == 3);
		}

		SUBCASE("AxisMin Operation (No KeepDims)") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			auto B = AxisMin(A, 0, false);

			CHECK(B.GetShape() == Shape(3));
			CHECK(B[0] == 1);
			CHECK(B[1] == 2);
			CHECK(B[2] == 3);
		}

		SUBCASE("AxisMin with invalid axis throws") {
			Tensor<float> A({ 2, 3 });
			size_t size = A.NumElements();

			for (size_t i = 0; i < size; ++i) {
				A[i] = static_cast<float>(i + 1);
			}

			CHECK_THROWS_AS(AxisMin(A, 2), std::out_of_range);
		}

		SUBCASE("AxisMin with empty dims") {
			Tensor<float> A(Shape{});

			CHECK_THROWS_AS(AxisMin(A, 0), std::out_of_range);
		}

		SUBCASE("AxisMin propagates requires-grad") {
			Tensor<float> A({ 2, 3 });
			A.Fill(2.0f);
			A.SetRequiresGrad(true);

			auto B = AxisMin(A, 0);

			CHECK(B.RequiresGrad());
		}
	}
}
