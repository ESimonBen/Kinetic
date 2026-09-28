/// main.cpp
#include <iostream>
#include <mlCore/simd/cpuFeatures.h>
#include <mlCore/training/trainer.h>
#include <mlCore/module/sequential.h>
#include <mlCore/module/layers/layers.h>
#include <mlCore/operations/operations.h>
#include <mlCore/schedulers/schedulers.h>
#include <mlCore/optimizers/optimizers.h>
#include <mlCore/serialization/checkpoint.h>

using namespace MLCore;
using namespace MLCore::NN;
using namespace MLCore::Data;
using namespace MLCore::Utils;
using namespace MLCore::Training;
using namespace MLCore::TensorCore;
using namespace MLCore::Operations;
using namespace MLCore::Optimizers;
using namespace MLCore::Schedulers;
using namespace MLCore::Serialization;

void TestMNIST() {
    std::cout << "=== Fake MNIST Model Test ===\n";

    /// -----------------------------
    /// 1. Dataset (Fake MNIST)
    /// -----------------------------
    constexpr size_t datasetSize = 8;  // More samples
    Tensor<float> x{ {datasetSize, 1, 28, 28}, Runtime::MLContext::GetSharedAllocator() };
    x.FillRange(0.5f);  // Non-zero values (or randomize)

    Tensor<float> y{ {datasetSize, 10}, Runtime::MLContext::GetSharedAllocator() };
    y.Fill(0.0f);

    // Create proper one-hot targets for all samples
    for (size_t i = 0; i < datasetSize; ++i) {
        y[i * 10 + (i % 10)] = 1.0f;  // Cycle through classes
    }

    /// -----------------------------
    /// 2. Base Model
    /// -----------------------------

    Sequential<float> model;
    model.EmplaceNamed<Conv2DLayer<float>>("conv2DLayer1", 1, 32, 3, 3);
    model.EmplaceNamed<ReLULayer<float>>("reLULayer1");
    model.EmplaceNamed<MaxPool2DLayer<float>>("maxPool2DLayer1", 2, 2);
    model.EmplaceNamed<Conv2DLayer<float>>("conv2DLayer2", 32, 64, 3, 3);
    model.EmplaceNamed<ReLULayer<float>>("reLULayer2");
    model.EmplaceNamed<MaxPool2DLayer<float>>("maxPool2DLayer2", 2, 2);
    model.EmplaceNamed<FlattenLayer<float>>("flattenLayer");
    model.EmplaceNamed<LinearLayer<float>>("linearLayer1", 1600, 128);
    model.EmplaceNamed<ReLULayer<float>>("reLULayer3");
    model.EmplaceNamed<LinearLayer<float>>("linearLayer2", 128, 10);
    model.EmplaceNamed<SoftmaxLayer<float>>("softmaxLayer", 1);

    Checkpoint::Save(model, "../../models/base_model.ckpt");

    /// Model A (Test Continuous)
    Sequential<float> modelA;
    modelA.EmplaceNamed<Conv2DLayer<float>>("conv2DLayer1", 1, 32, 3, 3);
    modelA.EmplaceNamed<ReLULayer<float>>("reLULayer1");
    modelA.EmplaceNamed<MaxPool2DLayer<float>>("maxPool2DLayer1", 2, 2);
    modelA.EmplaceNamed<Conv2DLayer<float>>("conv2DLayer2", 32, 64, 3, 3);
    modelA.EmplaceNamed<ReLULayer<float>>("reLULayer2");
    modelA.EmplaceNamed<MaxPool2DLayer<float>>("maxPool2DLayer2", 2, 2);
    modelA.EmplaceNamed<FlattenLayer<float>>("flattenLayer");
    modelA.EmplaceNamed<LinearLayer<float>>("linearLayer1", 1600, 128);
    modelA.EmplaceNamed<ReLULayer<float>>("reLULayer3");
    modelA.EmplaceNamed<LinearLayer<float>>("linearLayer2", 128, 10);
    modelA.EmplaceNamed<SoftmaxLayer<float>>("softmaxLayer", 1);

    Checkpoint::Load(modelA, "../../models/base_model.ckpt");

    /// Collect parameters
    auto paramsA = modelA.GetParameters();
    auto namedParamsA = modelA.GetNamedParameters();

    SGDMomentum optA{ paramsA, 10.f, 0.1f };

    StepLR<float> schedulerA{ optA, 200, .99f };

    CELayer<float> lossLayerA;

    /// -----------------------------
    /// 3. Training loop
    /// -----------------------------
    Trainer<float> trainerA{ modelA, optA, lossLayerA};

    trainerA.SetScheduler(schedulerA, SchedulerStepMode::Epoch);

    trainerA.AddMetric("Accuracy",
        [](const TensorCore::Tensor<float>& pred,
            const TensorCore::Tensor<float>& target) -> float {

                size_t batchSize = pred.Dims()[0];
                size_t numClasses = pred.Dims()[1];

                size_t correct = 0;

                for (size_t batch = 0; batch < batchSize; ++batch) {

                    size_t predictedClass = 0;
                    size_t targetClass = 0;

                    float maxPred = pred[batch * numClasses];
                    float maxTarget = target[batch * numClasses];

                    for (size_t cls = 1; cls < numClasses; ++cls) {

                        float predValue = pred[batch * numClasses + cls];
                        float targetValue = target[batch * numClasses + cls];

                        if (predValue > maxPred) {
                            maxPred = predValue;
                            predictedClass = cls;
                        }

                        if (targetValue > maxTarget) {
                            maxTarget = targetValue;
                            targetClass = cls;
                        }
                    }

                    if (predictedClass == targetClass) {
                        ++correct;
                    }
                }

                return static_cast<float>(correct) /
                    static_cast<float>(batchSize);
        });

    trainerA.SetBestMetricTracking("Accuracy", MetricMode::Max);

    trainerA.OnEpochEnd =
        [](const EpochStats<float>& stats) {

        if (stats.epoch % 2 == 0) {
            std::cout
                << "Epoch " << stats.epoch
                << " | Train Loss: " << stats.trainLoss
                << " | Train Accuracy: "
                << (stats.trainMetrics.at("Accuracy") * 100) << "%"
                << " | Val Loss: " << stats.valLoss
                << " | Val Accuracy: "
                << (stats.valMetrics.at("Accuracy") * 100) << "%"
                << '\n';

            std::cout << "Learning Rates: ";

            for (auto& lr : stats.learningRates) {
                std::cout << lr << " ";
            }

            std::cout << std::endl;
        }
     };
    
    trainerA.Fit(x, y, x, y, 10, 4);

    std::cout << std::endl;

    /// Model B (Pause/Resume)
    Sequential<float> modelB;
    modelB.EmplaceNamed<Conv2DLayer<float>>("conv2DLayer1", 1, 32, 3, 3);
    modelB.EmplaceNamed<ReLULayer<float>>("reLULayer1");
    modelB.EmplaceNamed<MaxPool2DLayer<float>>("maxPool2DLayer1", 2, 2);
    modelB.EmplaceNamed<Conv2DLayer<float>>("conv2DLayer2", 32, 64, 3, 3);
    modelB.EmplaceNamed<ReLULayer<float>>("reLULayer2");
    modelB.EmplaceNamed<MaxPool2DLayer<float>>("maxPool2DLayer2", 2, 2);
    modelB.EmplaceNamed<FlattenLayer<float>>("flattenLayer");
    modelB.EmplaceNamed<LinearLayer<float>>("linearLayer1", 1600, 128);
    modelB.EmplaceNamed<ReLULayer<float>>("reLULayer3");
    modelB.EmplaceNamed<LinearLayer<float>>("linearLayer2", 128, 10);
    modelB.EmplaceNamed<SoftmaxLayer<float>>("softmaxLayer", 1);

    Checkpoint::Load(modelB, "../../models/base_model.ckpt");

    /// Collect parameters
    auto paramsB = modelB.GetParameters();
    auto namedParamsB = modelB.GetNamedParameters();

    SGDMomentum optB{ paramsB, 10.0f, 0.1f };

    StepLR<float> schedulerB{ optB, 2, .99f };
    
    CELayer<float> lossLayerB;

    /// -----------------------------
    /// 3. Training loop
    /// -----------------------------
    Trainer<float> trainerB{ modelB, optB, lossLayerB };

    trainerB.SetScheduler(schedulerB, SchedulerStepMode::Epoch);

    trainerB.AddMetric("Accuracy",
        [](const TensorCore::Tensor<float>& pred,
            const TensorCore::Tensor<float>& target) -> float {

                size_t batchSize = pred.Dims()[0];
                size_t numClasses = pred.Dims()[1];

                size_t correct = 0;

                for (size_t batch = 0; batch < batchSize; ++batch) {

                    size_t predictedClass = 0;
                    size_t targetClass = 0;

                    float maxPred = pred[batch * numClasses];
                    float maxTarget = target[batch * numClasses];

                    for (size_t cls = 1; cls < numClasses; ++cls) {

                        float predValue = pred[batch * numClasses + cls];
                        float targetValue = target[batch * numClasses + cls];

                        if (predValue > maxPred) {
                            maxPred = predValue;
                            predictedClass = cls;
                        }

                        if (targetValue > maxTarget) {
                            maxTarget = targetValue;
                            targetClass = cls;
                        }
                    }

                    if (predictedClass == targetClass) {
                        ++correct;
                    }
                }

                return static_cast<float>(correct) /
                    static_cast<float>(batchSize);
        });

    trainerB.SetBestMetricTracking("Accuracy", MetricMode::Max);

    trainerB.OnEpochEnd =
        [](const EpochStats<float>& stats) {

        if (stats.epoch % 2 == 0) {
            std::cout
                << "Epoch " << stats.epoch
                << " | Train Loss: " << stats.trainLoss
                << " | Train Accuracy: "
                << (stats.trainMetrics.at("Accuracy") * 100) << "%"
                << " | Val Loss: "
                << stats.valLoss
                << " | Val Accuracy: "
                << (stats.valMetrics.at("Accuracy") * 100) << "%"
                << '\n';

            std::cout << "Learning Rates: ";

            for (auto& lr : stats.learningRates) {
                std::cout << lr << " ";
            }

            std::cout << std::endl;
        }
        };

    trainerB.Fit(x, y, x, y, 5, 4);

    TrainerState<float> stateB = trainerB.GetState();

    Checkpoint::Save(modelB, "../../models/saved_model.ckpt", &optB, &schedulerB, &stateB);

    /// Resume Model
    Sequential<float> modelC;
    modelC.EmplaceNamed<Conv2DLayer<float>>("conv2DLayer1", 1, 32, 3, 3);
    modelC.EmplaceNamed<ReLULayer<float>>("reLULayer1");
    modelC.EmplaceNamed<MaxPool2DLayer<float>>("maxPool2DLayer1", 2, 2);
    modelC.EmplaceNamed<Conv2DLayer<float>>("conv2DLayer2", 32, 64, 3, 3);
    modelC.EmplaceNamed<ReLULayer<float>>("reLULayer2");
    modelC.EmplaceNamed<MaxPool2DLayer<float>>("maxPool2DLayer2", 2, 2);
    modelC.EmplaceNamed<FlattenLayer<float>>("flattenLayer");
    modelC.EmplaceNamed<LinearLayer<float>>("linearLayer1", 1600, 128);
    modelC.EmplaceNamed<ReLULayer<float>>("reLULayer3");
    modelC.EmplaceNamed<LinearLayer<float>>("linearLayer2", 128, 10);
    modelC.EmplaceNamed<SoftmaxLayer<float>>("softmaxLayer", 1);

    /// Collect parameters
    auto paramsC = modelC.GetParameters();
    auto namedParamsC = modelC.GetNamedParameters();

    SGDMomentum optC{ paramsC, 10.0f, 0.1f };

    StepLR<float> schedulerC{ optC, 2, .99f };

    CELayer<float> lossLayerC;

    /// -----------------------------
    /// 3. Training loop
    /// -----------------------------
    Trainer<float> trainerC{ modelC, optC, lossLayerC };

    trainerC.SetScheduler(schedulerC, SchedulerStepMode::Epoch);

    trainerC.AddMetric("Accuracy",
        [](const TensorCore::Tensor<float>& pred,
            const TensorCore::Tensor<float>& target) -> float {

                size_t batchSize = pred.Dims()[0];
                size_t numClasses = pred.Dims()[1];

                size_t correct = 0;

                for (size_t batch = 0; batch < batchSize; ++batch) {

                    size_t predictedClass = 0;
                    size_t targetClass = 0;

                    float maxPred = pred[batch * numClasses];
                    float maxTarget = target[batch * numClasses];

                    for (size_t cls = 1; cls < numClasses; ++cls) {

                        float predValue = pred[batch * numClasses + cls];
                        float targetValue = target[batch * numClasses + cls];

                        if (predValue > maxPred) {
                            maxPred = predValue;
                            predictedClass = cls;
                        }

                        if (targetValue > maxTarget) {
                            maxTarget = targetValue;
                            targetClass = cls;
                        }
                    }

                    if (predictedClass == targetClass) {
                        ++correct;
                    }
                }

                return static_cast<float>(correct) /
                    static_cast<float>(batchSize);
        });

    trainerC.SetBestMetricTracking("Accuracy", MetricMode::Max);

    trainerC.OnEpochEnd =
        [](const EpochStats<float>& stats) {

        if (stats.epoch % 2 == 0) {
            std::cout
                << "Epoch " << stats.epoch
                << " | Train Loss: " << stats.trainLoss
                << " | Train Accuracy: "
                << (stats.trainMetrics.at("Accuracy") * 100) << "%"
                << " | Val Loss: "
                << stats.valLoss
                << " | Val Accuracy: "
                << (stats.valMetrics.at("Accuracy") * 100) << "%"
                << '\n';

            std::cout << "Learning Rates: ";

            for (auto& lr : stats.learningRates) {
                std::cout << lr << " ";
            }

            std::cout << std::endl;
        }
    };

    TrainerState<float> stateC;

    Checkpoint::Load(modelC, "../../models/saved_model.ckpt", &optC, &schedulerC, &stateC);
    trainerC.LoadState(stateC);

    trainerC.Fit(x, y, x, y, 5, 4);
}

int main() {
    /*TestMNIST();*/

    auto tensor = Range(5.0f, -5.0f, -1.0f);
    auto alpha = Custom({ 1 }, 0.1f);

    auto output = PReLU(tensor, alpha);

    output.Print();

    return 0;
}