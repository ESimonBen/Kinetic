/// scalarTests.cpp
#include <doctest/doctest.h>
#include <kinetic/operations/scalar/scalar.h>

using namespace Kinetic::Utils;

using namespace Kinetic::TensorCore;
using namespace Kinetic::Operations;

TEST_SUITE("Scalar Operations Tests") {
    TEST_CASE("ScalarAdd") {
        SUBCASE("ScalarAdd adds scalar to each element") {
            Tensor<float> A({ 4 });

            A[0] = 1;
            A[1] = 2;
            A[2] = 3;
            A[3] = 4;

            auto B = ScalarAdd(A, 5.0f);

            CHECK(B.GetShape() == Shape(4));

            CHECK(B[0] == doctest::Approx(6));
            CHECK(B[1] == doctest::Approx(7));
            CHECK(B[2] == doctest::Approx(8));
            CHECK(B[3] == doctest::Approx(9));
        }

        SUBCASE("ScalarAdd propagates requires-grad") {
            Tensor<float> A({ 2 });

            A.SetRequiresGrad(true);

            auto B = ScalarAdd(A, 3.0f);

            CHECK(B.RequiresGrad());
        }
    }

    TEST_CASE("ScalarSubtract") {
        SUBCASE("ScalarSubtract computes tensor minus scalar") {
            Tensor<float> A({ 3 });

            A[0] = 5;
            A[1] = 6;
            A[2] = 7;

            auto B = ScalarSubtract(A, 2.0f, false);

            CHECK(B[0] == doctest::Approx(3));
            CHECK(B[1] == doctest::Approx(4));
            CHECK(B[2] == doctest::Approx(5));
        }

        SUBCASE("ScalarSubtract computes scalar minus tensor") {
            Tensor<float> A({ 3 });

            A[0] = 5;
            A[1] = 6;
            A[2] = 7;

            auto B = ScalarSubtract(A, 10.0f, true);

            CHECK(B[0] == doctest::Approx(5));
            CHECK(B[1] == doctest::Approx(4));
            CHECK(B[2] == doctest::Approx(3));
        }

        SUBCASE("ScalarSubtract propogates requires-grad") {
            Tensor<float> A({ 2 });

            A.SetRequiresGrad(true);

            CHECK(ScalarSubtract(A, 1.0f, false).RequiresGrad());
            CHECK(ScalarSubtract(A, 1.0f, true).RequiresGrad());
        }
    }

    TEST_CASE("ScalarMultiply") {
        SUBCASE("ScalarMultiply multiplies each element") {
            Tensor<float> A({ 3 });

            A[0] = 2;
            A[1] = -3;
            A[2] = 4;

            auto B = ScalarMultiply(A, 2.0f);

            CHECK(B[0] == doctest::Approx(4));
            CHECK(B[1] == doctest::Approx(-6));
            CHECK(B[2] == doctest::Approx(8));
        }

        SUBCASE("ScalarMultiply propagates requires-grad") {
            Tensor<float> A({ 2 });

            A.SetRequiresGrad(true);

            auto B = ScalarMultiply(A, 2.0f);

            CHECK(B.RequiresGrad());
        }
    }

    TEST_CASE("ScalarDivide") {
        SUBCASE("ScalarDivide computes tensor divided by scalar") {
            Tensor<float> A({ 3 });

            A[0] = 6;
            A[1] = 8;
            A[2] = 10;

            auto B = ScalarDivide(A, 2.0f, false);

            CHECK(B[0] == doctest::Approx(3));
            CHECK(B[1] == doctest::Approx(4));
            CHECK(B[2] == doctest::Approx(5));
        }

        SUBCASE("ScalarDivide computes scalar divided by tensor") {
            Tensor<float> A({ 3 });

            A[0] = 2;
            A[1] = 4;
            A[2] = 5;

            auto B = ScalarDivide(A, 20.0f, true);

            CHECK(B[0] == doctest::Approx(10));
            CHECK(B[1] == doctest::Approx(5));
            CHECK(B[2] == doctest::Approx(4));
        }

        SUBCASE("ScalarDivide throws when dividing by zero scalar") {
            Tensor<float> A({ 2 });

            A[0] = 1;
            A[1] = 2;

            CHECK_THROWS_AS(
                ScalarDivide(A, 0.0f, false),
                std::runtime_error
            );
        }

        SUBCASE("ScalarDivide throws when tensor contains zero") {
            Tensor<float> A({ 3 });

            A[0] = 1;
            A[1] = 0;
            A[2] = 2;

            CHECK_THROWS_AS(
                ScalarDivide(A, 10.0f, true),
                std::runtime_error
            );
        }

        SUBCASE("ScalarDivide propogates requires-grad") {
            Tensor<float> A({ 2 });
            A.Fill(5.0f);

            A.SetRequiresGrad(true);

            auto B = ScalarDivide(A, 2.0f, false);
            auto C = ScalarDivide(A, 2.0f, true);

            CHECK(B.RequiresGrad());
            CHECK(C.RequiresGrad());
        }

        SUBCASE("ScalarDivide integer division behaves correctly") {
            Tensor<int> A({ 2 });

            A[0] = 5;
            A[1] = 7;

            auto B = ScalarDivide(A, 2, false);

            CHECK(B[0] == 2);
            CHECK(B[1] == 3);
        }
    }

    TEST_CASE("Scalar operations preserve shape") {
        Tensor<float> A({ 2, 3 });

        CHECK(ScalarAdd(A, 1.0f).GetShape() == Shape(2, 3));
        CHECK(ScalarMultiply(A, 2.0f).GetShape() == Shape(2, 3));
        CHECK(ScalarSubtract(A, 1.0f, false).GetShape() == Shape(2, 3));
        CHECK(ScalarDivide(A, 2.0f, false).GetShape() == Shape(2, 3));
    }
}
