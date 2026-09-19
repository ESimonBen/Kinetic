/// modelBenchmarks.cpp
#include <chrono>
#include <benchmark/benchmark.h>
#include <mlCore/runtime/context.h>
#include <mlCore/module/sequential.h>
#include <mlCore/module/layers/layers.h>
#include <mlCore/operations/operations.h>
#include <mlCore/schedulers/schedulers.h>
#include <mlCore/optimizers/optimizers.h>

using namespace MLCore;
using namespace MLCore::NN;
using namespace MLCore::Utils;
using namespace MLCore::Runtime;
using namespace MLCore::TensorCore;
using namespace MLCore::Operations;
using namespace MLCore::Optimizers;
using namespace MLCore::Schedulers;

static void BM_LinearModel(benchmark::State& state) {
    const size_t datasetSize = static_cast<size_t>(state.range(0));

	Tensor<float> input{ {datasetSize, 2}, MLContext::GetSharedAllocator() };
    input.Fill(0.1f);
    input.SetRequiresGrad(true);

	Tensor<float> target{ {datasetSize, 1}, MLContext::GetSharedAllocator() };
    target.Fill(1.0f);

    Sequential<float> model;
    model.Emplace<LinearLayer<float>>(2, 3);
    model.Emplace<LeakyReLULayer<float>>(); /// Defaults to an alpha of .01
    model.Emplace<LinearLayer<float>>(3, 1);

    auto params = model.GetParameters();

    SGDMomentum opt{ params, 0.1f, 0.1f };
    StepLR<float> scheduler{ opt, 100, .99f };

    for (auto _ : state) {
        auto start = std::chrono::high_resolution_clock::now();

        auto output = model(input);
        auto loss = BinaryCrossEntropyWithLogits(output, target, Reduction::Mean);

        opt.ZeroGrad();
        loss.Backward();
        opt.Step();
        scheduler.UpdateLR();

        auto end = std::chrono::high_resolution_clock::now();
        auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        state.SetIterationTime(elapsed_seconds.count());

        MLContext::GetAllocator().Reset();
    }

    state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * (int64_t)datasetSize));
}

BENCHMARK(BM_LinearModel)->RangeMultiplier(2)->Range(1 << 1, 1 << 5)->UseManualTime()->Iterations(3000);

static void BM_ConvModel(benchmark::State& state) {
    const size_t datasetSize = static_cast<size_t>(state.range(0));

    Tensor<float> input{{datasetSize, 1, 4, 4}, MLContext::GetSharedAllocator()};
    input.FillRange(1.0f);
    input.SetRequiresGrad(true);

    Tensor<float> target{ {datasetSize, 2}, MLContext::GetSharedAllocator() };
    target.Fill(1.0f);

    Sequential<float> model;
    model.Emplace<Conv2DLayer<float>>(1, 2, 2, 2);
    model.Emplace<LeakyReLULayer<float>>();
    model.Emplace<MaxPool2DLayer<float>>(2, 2);
    model.Emplace<FlattenLayer<float>>();
    model.Emplace<LinearLayer<float>>(2, 2);

    auto params = model.GetParameters();

    SGDMomentum opt{ params, 0.1f, 0.1f };
    StepLR<float> scheduler{ opt, 2, .99f };

    for (auto _ : state) {
        auto start = std::chrono::high_resolution_clock::now();

        auto output = model(input);
        auto loss = CrossEntropyWithLogits(output, target, Reduction::Mean);

        opt.ZeroGrad();
        loss.Backward();
        opt.Step();
        scheduler.UpdateLR();

        auto end = std::chrono::high_resolution_clock::now();
        auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        state.SetIterationTime(elapsed_seconds.count());

        MLContext::GetAllocator().Reset();
    }

    state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * (int64_t)datasetSize));
}

BENCHMARK(BM_ConvModel)->RangeMultiplier(2)->Range(1 << 1, 1 << 5)->UseManualTime()->Iterations(3000);