// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2025 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#include "XA2DE.h"
#include "bayesnet/utils/Parallel.h"
#include "bayesnet/utils/TensorUtils.h"

namespace bayesnet {
    XA2DE::XA2DE() : semaphore_{ CountingSemaphore::getInstance() }, Boost(false)
    {
        validHyperparameters = { "joint_parents", "max_memory_gb", "aggregation", "min_frequency" };
        aode_.setMinFrequency(1);
    }
    void XA2DE::setHyperparameters(const nlohmann::json& hyperparameters_)
    {
        auto hyperparameters = hyperparameters_;
        if (hyperparameters.contains("joint_parents")) {
            joint_parents_ = hyperparameters["joint_parents"];
            hyperparameters.erase("joint_parents");
        }
        if (hyperparameters.contains("max_memory_gb")) {
            const auto& value = hyperparameters["max_memory_gb"];
            if (!value.is_number() || value.get<double>() < 0.0) {
                throw std::invalid_argument("Invalid max_memory_gb value, must be a number >= 0");
            }
            max_memory_gb_ = value.get<double>();
            hyperparameters.erase("max_memory_gb");
        }
        if (hyperparameters.contains("aggregation")) {
            const auto& value = hyperparameters["aggregation"];
            if (!value.is_string() || (value != "joint" && value != "posterior")) {
                throw std::invalid_argument("Invalid aggregation value, valid values [joint, posterior]");
            }
            // Nothing of the fit depends on it: it also reaches a fitted model
            aode_.setAggregation(value == "joint" ? Xa2de::Aggregation::JOINT : Xa2de::Aggregation::POSTERIOR);
            hyperparameters.erase("aggregation");
        }
        if (hyperparameters.contains("min_frequency")) {
            const auto& value = hyperparameters["min_frequency"];
            if (!value.is_number_integer() || value.get<long>() < 0) {
                throw std::invalid_argument("Invalid min_frequency: " + value.dump() + ". It must be an integer, 0 or greater");
            }
            // As the aggregation, it also reaches a fitted model
            aode_.setMinFrequency(value.get<long>());
            hyperparameters.erase("min_frequency");
        }
        Classifier::setHyperparameters(hyperparameters);
    }
    void XA2DE::trainModel(const torch::Tensor& weights, const bayesnet::Smoothing& smoothing)
    {
        auto X = TensorUtils::to_matrix(dataset.slice(0, 0, dataset.size(0) - 1));
        auto y = TensorUtils::to_vector<int>(dataset.index({ -1, "..." }));
        // Every instance weighs the same, whatever the weights received: the
        // engine counts instances
        const size_t memoryLimit = max_memory_gb_ > 0.0 ? std::max<size_t>(1, static_cast<size_t>(max_memory_gb_ * static_cast<double>(size_t(1) << 30))) : 0;
        aode_.fit(X, y, features, className, states, smoothing, joint_parents_, 0, memoryLimit);
    }
    //
    // Predict
    //
    torch::Tensor XA2DE::predict(torch::Tensor& X)
    {
        auto X_ = TensorUtils::to_matrix(X);
        torch::Tensor y = torch::tensor(predict(X_));
        return y;
    }
    torch::Tensor XA2DE::predict_proba(torch::Tensor& X)
    {
        auto X_ = TensorUtils::to_matrix(X);
        auto probabilities = predict_proba(X_);
        auto n_samples = X.size(1);
        int n_classes = probabilities[0].size();
        auto y = torch::zeros({ n_samples, n_classes });
        for (int i = 0; i < n_samples; i++) {
            for (int j = 0; j < n_classes; j++) {
                y[i][j] = probabilities[i][j];
            }
        }
        return y;
    }
    std::vector<std::vector<double>> XA2DE::predict_proba(std::vector<std::vector<int>>& test_data)
    {
        return predict_proba(static_cast<const std::vector<std::vector<int>>&>(test_data));
    }
    std::vector<std::vector<double>> XA2DE::predict_proba(const std::vector<std::vector<int>>& test_data)
    {
        if (!fitted) {
            throw std::logic_error(CLASSIFIER_NOT_FITTED);
        }
        int test_size = test_data[0].size();
        int sample_size = test_data.size();
        auto probabilities = std::vector<std::vector<double>>(test_size, std::vector<double>(aode_.statesClass()));

        int chunk_size = std::min(150, int(test_size / semaphore_.getMaxCount()) + 1);
        parallelChunks(test_size, chunk_size, "XA2DE", [&](size_t begin, size_t end) {
            std::vector<int> instance(sample_size);
            for (size_t sample = begin; sample < end; ++sample) {
                for (int feature = 0; feature < sample_size; ++feature) {
                    instance[feature] = test_data[feature][sample];
                }
                probabilities[sample] = aode_.predict_proba(instance);
            }
            });
        return probabilities;
    }
    std::vector<int> XA2DE::predict(std::vector<std::vector<int>>& test_data)
    {
        if (!fitted) {
            throw std::logic_error(CLASSIFIER_NOT_FITTED);
        }
        auto probabilities = predict_proba(test_data);
        std::vector<int> predictions(probabilities.size(), 0);
        for (size_t i = 0; i < probabilities.size(); i++) {
            predictions[i] = std::distance(probabilities[i].begin(), std::max_element(probabilities[i].begin(), probabilities[i].end()));
        }
        return predictions;
    }
    float XA2DE::score(torch::Tensor& X, torch::Tensor& y)
    {
        auto X_ = TensorUtils::to_matrix(X);
        auto y_ = TensorUtils::to_vector<int>(y);
        return score(X_, y_);
    }
    float XA2DE::score(std::vector<std::vector<int>>& test_data, std::vector<int>& labels)
    {
        std::vector<int> predictions = predict(test_data);
        int correct = 0;
        for (size_t i = 0; i < predictions.size(); i++) {
            if (predictions[i] == labels[i]) {
                correct++;
            }
        }
        return static_cast<float>(correct) / predictions.size();
    }
    //
    // statistics
    //
    int XA2DE::getNumberOfNodes() const { return aode_.getNumberOfNodes(); }
    int XA2DE::getNumberOfEdges() const { return aode_.getNumberOfEdges(); }
    long XA2DE::getNumberOfStates() const { return aode_.getNumberOfStates(); }
    int XA2DE::getClassNumStates() const { return aode_.getClassNumStates(); }
}
