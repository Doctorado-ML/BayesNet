// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2025 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#ifndef XA1DE_H
#define XA1DE_H
#include "Xaode.hpp"
#include "ExpClf.h"
#include <bayesnet/network/Smoothing.h>

namespace bayesnet {
    // fit throws std::runtime_error, before reserving anything, if the two tables
    // of pairs of the engine need more than the physical memory of the machine
    // (BayesNet#60).
    class XA1DE : public ExpClf {
    public:
        XA1DE();
        virtual ~XA1DE() override = default;
        // min_frequency: a SPODE takes part in the prediction of an instance
        // only if the value of its superparent appears in at least that many
        // training instances; with none left, the prediction is naive Bayes.
        // 1 by default, as the A1DE of Weka; 0 is no limit
        void setHyperparameters(const nlohmann::json& hyperparameters_) override;
        nlohmann::json getHyperparameters() const override { return { { "min_frequency", min_frequency_ } }; }
    protected:
        void buildModel(const torch::Tensor& weights) override {};
        // Every instance weighs the same: the weights that fit receives are
        // not used, as in 1.5.1
        void trainModel(const torch::Tensor& weights, const bayesnet::Smoothing& smoothing) override;
    private:
        long min_frequency_ = 1;
    };
}
#endif // XA1DE_H