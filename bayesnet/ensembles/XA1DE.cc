// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2025 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#include "XA1DE.h"
#include "bayesnet/utils/TensorUtils.h"

namespace bayesnet {
    XA1DE::XA1DE()
    {
        validHyperparameters = { "min_frequency" };
    }
    void XA1DE::setHyperparameters(const nlohmann::json& hyperparameters_)
    {
        auto hyperparameters = hyperparameters_;
        if (hyperparameters.contains("min_frequency")) {
            const auto& value = hyperparameters["min_frequency"];
            if (!value.is_number_integer() || value.get<long>() < 0) {
                throw std::invalid_argument("Invalid min_frequency: " + value.dump() + ". It must be an integer, 0 or greater");
            }
            min_frequency_ = value.get<long>();
            hyperparameters.erase("min_frequency");
        }
        ExpClf::setHyperparameters(hyperparameters);
    }
    void XA1DE::trainModel(const torch::Tensor& weights, const bayesnet::Smoothing& smoothing)
    {
        auto X = TensorUtils::to_matrix(dataset.slice(0, 0, dataset.size(0) - 1));
        auto y = TensorUtils::to_vector<int>(dataset.index({ -1, "..." }));
        int num_instances = X[0].size();
        weights_ = torch::full({ num_instances }, 1.0);
        //normalize_weights(num_instances);
        aode_.setMinFrequency(min_frequency_);
        aode_.fit(X, y, features, className, states, weights_, true, smoothing);
    }
}
