/// scalarGradTests.cpp
#include <doctest/doctest.h>
#include <kinetic/operations/scalar/scalar.h>

using namespace Kinetic::Utils;

using namespace Kinetic::TensorCore;
using namespace Kinetic::Operations;

TEST_SUITE("Scalar Gradient Tests") {
	TEST_CASE("Scalar Add Gradient") {
		SUBCASE("Scalar Add Gradient Operation") {
			Tensor<float> A({ 2, 3 });
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = ScalarAdd(A, 4.0f);
			CHECK(B.GetShape() == Shape(2, 3));
			CHECK(B.RequiresGrad());

			auto loss = GlobalSum(B);
			loss.Backward();

			auto gradA = A.Grad();
			CHECK(gradA.GetShape() == Shape(2, 3));

			for (auto& val : gradA) {
				CHECK(val == 1.0f);
			}
		}

		SUBCASE("Null input throws") {
			Tensor<float> A(Shape{});
			A.SetRequiresGrad(true);

			CHECK_THROWS_AS(ScalarAdd(A, 2.0f), std::runtime_error);
		}
	}
	
	TEST_CASE("Scalar Subtract Gradient") {
		SUBCASE("Scalar Subtract Gradient Operation (Scalar on Right)") {
			Tensor<float> A({ 2, 3 });
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = ScalarSubtract(A, 4.0f, false);
			CHECK(B.GetShape() == Shape(2, 3));
			CHECK(B.RequiresGrad());

			auto loss = GlobalSum(B);
			loss.Backward();

			auto gradA = A.Grad();
			CHECK(gradA.GetShape() == Shape(2, 3));

			for (auto& val : gradA) {
				CHECK(val == 1.0f);
			}
		}

		SUBCASE("Scalar Subtract Gradient Operation (Scalar on Left)") {
			Tensor<float> A({ 2, 3 });
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = ScalarSubtract(A, 4.0f, true);
			CHECK(B.GetShape() == Shape(2, 3));
			CHECK(B.RequiresGrad());

			auto loss = GlobalSum(B);
			loss.Backward();

			auto gradA = A.Grad();
			CHECK(gradA.GetShape() == Shape(2, 3));

			for (auto& val : gradA) {
				CHECK(val == -1.0f);
			}
		}

		SUBCASE("Null input throws") {
			Tensor<float> A(Shape{});
			A.SetRequiresGrad(true);

			CHECK_THROWS_AS(ScalarSubtract(A, 2.0f, false), std::runtime_error);
		}
	}

	TEST_CASE("Scalar Multiply Gradient") {
		SUBCASE("Scalar Multiply Gradient Operation") {
			Tensor<float> A({ 2, 3 });
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = ScalarMultiply(A, 4.0f);
			CHECK(B.GetShape() == Shape(2, 3));
			CHECK(B.RequiresGrad());

			auto loss = GlobalSum(B);
			loss.Backward();

			auto gradA = A.Grad();
			CHECK(gradA.GetShape() == Shape(2, 3));

			for (auto& val : gradA) {
				CHECK(val == 4.0f);
			}
		}

		SUBCASE("Null input throws") {
			Tensor<float> A(Shape{});
			A.SetRequiresGrad(true);

			CHECK_THROWS_AS(ScalarMultiply(A, 2.0f), std::runtime_error);
		}
	}

	TEST_CASE("Scalar Divide Gradient") {
		SUBCASE("Scalar Divide Gradient Operation (Scalar on Right)") {
			Tensor<float> A({ 2, 3 });
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = ScalarDivide(A, 4.0f, false);
			CHECK(B.GetShape() == Shape(2, 3));
			CHECK(B.RequiresGrad());

			auto loss = GlobalSum(B);
			loss.Backward();

			auto gradA = A.Grad();
			CHECK(gradA.GetShape() == Shape(2, 3));

			for (auto& val : gradA) {
				CHECK(val == doctest::Approx(0.25f));
			}
		}

		SUBCASE("Scalar Divide Gradient Operation (Scalar on Left)") {
			Tensor<float> A({ 2, 3 });
			A.Fill(3.0f);
			A.SetRequiresGrad(true);

			auto B = ScalarDivide(A, 4.0f, true);
			CHECK(B.GetShape() == Shape(2, 3));
			CHECK(B.RequiresGrad());

			auto loss = GlobalSum(B);
			loss.Backward();

			auto gradA = A.Grad();
			CHECK(gradA.GetShape() == Shape(2, 3));

			for (auto& val : gradA) {
				CHECK(val == doctest::Approx(-0.444444f));
			}
		}

		SUBCASE("Null input throws") {
			Tensor<float> A(Shape{});
			A.SetRequiresGrad(true);

			CHECK_THROWS_AS(ScalarDivide(A, 2.0f, false), std::runtime_error);
		}
	}
}
