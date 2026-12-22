// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2024 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#ifndef KDB_H
#define KDB_H
#include <torch/torch.h>
#include "Classifier.h"
#include "bayesnet/utils/JsonFloat.h"
namespace bayesnet {
    class KDB : public Classifier {
    public:
        explicit KDB(int k, float theta = 0.03);
        virtual ~KDB() = default;
        void setHyperparameters(const nlohmann::json& hyperparameters_) override;
        nlohmann::json getHyperparameters() const override { return { { "k", k }, { "theta", jsonFloat(theta) } }; }
        std::vector<std::string> graph(const std::string& name = "KDB") const override;
    protected:
        int k;
        float theta;
        void add_m_edges(int idx, std::vector<int>& S, torch::Tensor& weights);
        void buildModel(const torch::Tensor& weights) override;
    };
}
#endif
