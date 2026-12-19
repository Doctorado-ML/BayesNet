// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

// Level 2 test of the 2.0.0 development. It repeats the protocol of the
// BoostA2DE experiment (5 seeds x 5 stratified folds, pkilog discretization
// fitted on the train of every fold) with a model of this tree and writes the
// accuracy of every fold, to be compared with the results of the experiment
// (compare.py). It is not part of the suite.
//
// The load, the partition and the discretization are not written again:
// Dataset.cpp and Discretization.cpp of Platform are compiled in, with the same
// folding and fimdlp. Adapted from tests/protocolo.cc of the experiment audit.
//
// usage: protocol <datasets folder/> <dataset> <model> <hyperparameters> <smoothing> <value> <out.json> [threads]
//   model            XBAODE, XBA2DE, XA1DE or XA2DE
//   hyperparameters  JSON, e.g. '{"beta":5}'
//   smoothing        ADDITIVE, M_ESTIMATE, NONE, or LEGACY_1_OVER_N: ADDITIVE
//                    with alpha = value / N, N the training instances of the
//                    fold, which is what XA1DE gave in 1.5.1 (value = 1)
//
// With a prefix, a seed and a fold after the threads, only that fold is run and
// it is written for Weka: <prefix>_train.arff and <prefix>_test.arff, with the
// discretized values as the model sees them, and <prefix>_model.json with the
// class distribution of every test instance in double (XA1DE only).
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#include <nlohmann/json.hpp>
#include <torch/torch.h>
#include <folding.hpp>
#include "common/Dataset.h"
#include "bayesnet/config.h"
#include "bayesnet/ensembles/XA1DE.h"
#include "bayesnet/ensembles/XA2DE.h"
#include "bayesnet/ensembles/XBAODE.h"
#include "bayesnet/ensembles/XBA2DE.h"
#include "bayesnet/utils/TensorUtils.h"
using json = nlohmann::json;

static std::unique_ptr<bayesnet::BaseClassifier> create(const std::string& model)
{
    if (model == "XBAODE") return std::make_unique<bayesnet::XBAODE>();
    if (model == "XBA2DE") return std::make_unique<bayesnet::XBA2DE>();
    if (model == "XA1DE") return std::make_unique<bayesnet::XA1DE>();
    if (model == "XA2DE") return std::make_unique<bayesnet::XA2DE>();
    throw std::invalid_argument("Unknown model: " + model);
}

int main(int argc, char** argv)
{
    if (argc < 8) {
        std::cerr << "usage: protocol <datasets folder/> <dataset> <model> <hyperparameters> <smoothing> <value> <out.json> [threads [prefix seed fold]]\n";
        return 2;
    }
    const std::string path = argv[1], name = argv[2], model = argv[3], smoothingKind = argv[5], output = argv[7];
    const json hyperparameters = json::parse(argv[4]);
    const double value = std::stod(argv[6]);
    const int threads = argc > 8 ? std::stoi(argv[8]) : 1;
    torch::set_num_threads(1);
    platform::Dataset dataset(path, name, "-1", true, platform::CSVJSON, {}, "pkilog");
    dataset.load();
    auto [X, y] = dataset.getTensors();
    auto features = dataset.getFeatures();
    auto className = dataset.getClassName();
    json out = { { "dataset", name }, { "model", model }, { "hyperparameters", hyperparameters }, { "smoothing", smoothingKind },
        { "value", value }, { "bayesnet", project_version.data() }, { "git", git_sha.data() }, { "samples", dataset.getNSamples() },
        { "features", dataset.getNFeatures() }, { "classes", dataset.getNClasses() }, { "folds", json::array() } };
    if (argc > 11) {
        // One fold, written for Weka
        const std::string prefix = argv[9];
        const int seed = std::stoi(argv[10]), nfold = std::stoi(argv[11]);
        if (model != "XA1DE" && model != "XA2DE") throw std::invalid_argument("The dump for Weka is for XA1DE and XA2DE only");
        folding::StratifiedKFold fold(5, y, seed);
        auto [train, test] = fold.getFold(nfold);
        auto [X_train, X_test, y_train, y_test] = dataset.getTrainTestTensors(train, test);
        auto states = dataset.getStates();
        auto model_ = create(model);
        auto& clf = *model_;
        clf.setHyperparameters(hyperparameters);
        const double n = static_cast<double>(y_train.size(0));
        clf.fit(X_train, y_train, features, className, states,
            smoothingKind == "LEGACY_1_OVER_N" ? bayesnet::Smoothing::additive(value / n) : bayesnet::Smoothing::fromString(smoothingKind, value));
        auto Xtr = bayesnet::TensorUtils::to_matrix(X_train), Xte = bayesnet::TensorUtils::to_matrix(X_test);
        auto ytr = bayesnet::TensorUtils::to_vector<int>(y_train), yte = bayesnet::TensorUtils::to_vector<int>(y_test);
        for (int part = 0; part < 2; ++part) {
            const auto& XX = part ? Xte : Xtr;
            const auto& yy = part ? yte : ytr;
            std::ofstream arff(prefix + (part ? "_test.arff" : "_train.arff"));
            arff << "@relation fold\n";
            for (size_t f = 0; f < features.size(); ++f) {
                arff << "@attribute a" << f << " {";
                for (size_t v = 0; v < states.at(features[f]).size(); ++v) arff << (v ? "," : "") << v;
                arff << "}\n";
            }
            arff << "@attribute class {";
            for (size_t v = 0; v < states.at(className).size(); ++v) arff << (v ? "," : "") << v;
            arff << "}\n@data\n";
            for (size_t r = 0; r < yy.size(); ++r) {
                for (size_t f = 0; f < features.size(); ++f) arff << XX[f][r] << ",";
                arff << yy[r] << "\n";
            }
        }
        // By vectors, the answer is in double
        out["seed"] = seed;
        out["fold"] = nfold;
        out["y_test"] = yte;
        out["proba"] = clf.predict_proba(Xte);
        std::ofstream(prefix + "_model.json") << out.dump();
        return 0;
    }
    struct Task { int seed, fold; };
    std::vector<Task> tasks;
    for (int seed : { 42, 123, 456, 789, 1024 }) {
        for (int fold = 0; fold < 5; ++fold) tasks.push_back({ seed, fold });
    }
    std::vector<json> results(tasks.size());
    std::mutex mutex;
    std::atomic<size_t> next{ 0 };
    const auto start = std::chrono::steady_clock::now();
    auto work = [&]() {
        for (size_t i; (i = next.fetch_add(1)) < tasks.size();) {
            torch::Tensor X_train, X_test, y_train, y_test;
            std::map<std::string, std::vector<int>> states;
            {
                // The discretization of the fold lives in the Dataset: one at a time
                std::lock_guard<std::mutex> lock(mutex);
                folding::StratifiedKFold fold(5, y, tasks[i].seed);
                auto [train, test] = fold.getFold(tasks[i].fold);
                auto tensors = dataset.getTrainTestTensors(train, test);
                X_train = std::get<0>(tensors).clone();
                X_test = std::get<1>(tensors).clone();
                y_train = std::get<2>(tensors).clone();
                y_test = std::get<3>(tensors).clone();
                states = dataset.getStates();
            }
            const double n = static_cast<double>(y_train.size(0));
            const auto smoothing = smoothingKind == "LEGACY_1_OVER_N" ? bayesnet::Smoothing::additive(value / n)
                                                                      : bayesnet::Smoothing::fromString(smoothingKind, value);
            auto clf = create(model);
            clf->setHyperparameters(hyperparameters);
            clf->fit(X_train, y_train, features, className, states, smoothing);
            // As Platform: the class of the largest probability, and the hits
            // as float over the total
            auto predicted = clf->predict_proba(X_test).argmax(1);
            const float accuracy = (predicted == y_test).sum().item<float>() / static_cast<float>(y_test.size(0));
            results[i] = { { "seed", tasks[i].seed }, { "fold", tasks[i].fold }, { "n_train", y_train.size(0) }, { "n_test", y_test.size(0) },
                { "acc", accuracy }, { "nodes", clf->getNumberOfNodes() }, { "notes", clf->getNotes() }, { "smoothing", smoothing.toString() } };
            std::lock_guard<std::mutex> lock(mutex);
            std::cerr << name << " " << tasks[i].seed << "/" << tasks[i].fold << " "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, std::min<int>(threads, tasks.size())); ++t) pool.emplace_back(work);
    for (auto& thread : pool) thread.join();
    for (auto& result : results) out["folds"].push_back(result);
    out["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::ofstream(output) << out.dump();
    return 0;
}
