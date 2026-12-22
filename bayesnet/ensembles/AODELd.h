// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2024 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#ifndef AODELD_H
#define AODELD_H
#include "bayesnet/classifiers/Proposal.h"
#include "bayesnet/classifiers/SPODELd.h"
#include "Ensemble.h"

namespace bayesnet {
    class AODELd : public Ensemble, public Proposal {
    public:
        AODELd(bool predict_voting = true);
        virtual ~AODELd() = default;
        AODELd& fit(torch::Tensor& X_, torch::Tensor& y_, const std::vector<std::string>& features_, const std::string& className_, std::map<std::string, std::vector<int>>& states_, const Smoothing& smoothing) override;
        std::vector<std::string> graph(const std::string& name = "AODELd") const override;
        void setHyperparameters(const nlohmann::json& hyperparameters_) override
        {
            hyperparameters = hyperparameters_;
        }
        // Those of the local discretization, which the SPODELd models take
        // when the ensemble is fitted: the defaults and, over them, what the
        // last call to setHyperparameters received. Unlike in the other
        // classifiers, a call replaces what the one before gave
        nlohmann::json getHyperparameters() const override
        {
            auto effective = Proposal::getHyperparameters();
            if (hyperparameters.is_object()) {
                effective.update(hyperparameters);
            }
            return effective;
        }
    protected:
        void trainModel(const torch::Tensor& weights, const Smoothing& smoothing) override;
        void buildModel(const torch::Tensor& weights) override;
    private:
        nlohmann::json hyperparameters = {}; // Hyperparameters for the model
    };
}
#endif // !AODELD_H