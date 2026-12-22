// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2025 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#ifndef XA2DE_H
#define XA2DE_H
#include <vector>
#include <string>
#include <torch/torch.h>
#include <bayesnet/ensembles/Boost.h>
#include <bayesnet/network/Smoothing.h>
#include "bayesnet/utils/CountingSemaphore.h"
#include "Xa2de.hpp"

namespace bayesnet {
    // Optimized A2DE: an ensemble of the C(n,2) SP2DE submodels evaluated through
    // the Xa2de engine, on integer counts kept once per triple of features (no
    // boosting, uniform significance). The A2DE counterpart of XA1DE.
    //
    // Hyperparameters:
    //   aggregation    "joint" (default): the joints of the SP2DE are added up
    //                  and normalized once, as in Webb et al. (2012) and Weka.
    //                  "posterior": the mean of their posteriors, as in 1.5.1.
    //                  It can be changed in a fitted model.
    //   min_frequency  a SP2DE takes part in the prediction of an instance
    //                  only if the values the instance gives to its two
    //                  superparents appear together in at least that many
    //                  training instances. With none left the answer is that
    //                  of AODE with the same limit and, with no superparent
    //                  left either, naive Bayes, as in Weka. 1 by default, as
    //                  in Weka; 0 is no limit, as in 1.5.1. It can be changed
    //                  in a fitted model.
    //   max_memory_gb  most memory that the fit may take; 0, the physical one.
    //   joint_parents  kept for the number of edges it reports.
    class XA2DE : public Boost {
    public:
        XA2DE();
        virtual ~XA2DE() override = default;
        // BaseClassifier interface (delegates to the flat engine, bypassing Network)
        std::vector<int> predict(std::vector<std::vector<int>>& X) override;
        torch::Tensor predict(torch::Tensor& X) override;
        torch::Tensor predict_proba(torch::Tensor& X) override;
        // The virtual of the base, which takes the data without const. The
        // other one, with const, is an overload of this class: without this
        // override it hid the one of the base, and through a pointer to
        // BaseClassifier the answer was that of Ensemble (BayesNet#73)
        std::vector<std::vector<double>> predict_proba(std::vector<std::vector<int>>& X) override;
        std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<int>>& X);
        float score(std::vector<std::vector<int>>& X, std::vector<int>& y) override;
        float score(torch::Tensor& X, torch::Tensor& y) override;
        int getNumberOfNodes() const override;
        int getNumberOfEdges() const override;
        long getNumberOfStates() const override;
        int getClassNumStates() const override;
        std::vector<std::string> show() const override { return {}; }
        std::vector<std::string> topological_order()  override { return {}; }
        std::string dump_cpt() const override { return ""; }
        void setDebug(bool debug) { this->debug = debug; }
        bayesnet::status_t getStatus() const override { return status; }
        std::vector<std::string> getNotes() const override { return notes; }
        std::vector<std::string> graph(const std::string& title = "") const override { return {}; }
        void setHyperparameters(const nlohmann::json& hyperparameters_) override;
        nlohmann::json getHyperparameters() const override
        {
            return {
                { "joint_parents", joint_parents_ },
                { "max_memory_gb", max_memory_gb_ },
                { "aggregation", aode_.aggregation() == Xa2de::Aggregation::JOINT ? "joint" : "posterior" },
                { "min_frequency", aode_.getMinFrequency() },
            };
        }
    protected:
        void buildModel(const torch::Tensor& weights) override {};
        // Every instance weighs the same: the weights that fit receives are
        // not used, as in 1.5.1. The engine counts instances
        void trainModel(const torch::Tensor& weights, const bayesnet::Smoothing& smoothing) override;
        bool debug = false;
        Xa2de aode_;
        bool joint_parents_ = true;
        // Most memory that the fit of the engine may take, in gigabytes
        // (1 GB = 2^30 bytes); 0, the physical memory of the machine. Over it,
        // fit throws before reserving anything
        double max_memory_gb_ = 0.0;
        const std::string CLASSIFIER_NOT_FITTED = "Classifier has not been fitted";
    private:
        CountingSemaphore& semaphore_;
    };
}
#endif // XA2DE_H
