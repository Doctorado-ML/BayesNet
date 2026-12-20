// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

// Tests of the brute force reference of the AnDE family (AnDEOracle.h) and, with
// it, of the engines of the library. The oracle is checked against three things
// that do not depend on it: cases computed by hand, the A1DE and the A2DE of
// Weka on the folds of tests/data/weka, and the properties of the algorithm.
// See tests/README.md.

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <nlohmann/json.hpp>
#include "AnDEOracle.h"
#include "TestUtils.h"
#include "bayesnet/config.h"
#include "bayesnet/classifiers/XSPODE.h"
#include "bayesnet/classifiers/XSP2DE.h"
#include "bayesnet/ensembles/XA1DE.h"
#include "bayesnet/ensembles/XA2DE.h"
#include "bayesnet/ensembles/Xaode.hpp"
#include "Xaode2de.hpp"
#include "bayesnet/ensembles/Xa2de.hpp"

using json = nlohmann::json;
using ande_oracle::Aggregation;
using ande_oracle::AnDE;
using ande_oracle::Estimate;
using ande_oracle::Instance;
using ande_oracle::SPnDE;
using Catch::Matchers::WithinAbs;

namespace {
    const double HAND = 1e-12;  // cases computed by hand
    const double WEKA = 1e-9;   // Weka and the engines of the library

    // ---------------------------------------------------------------------
    // The dataset of the cases computed by hand. Two features and two classes:
    //
    //    x0  x1  class
    //     0   0    0
    //     0   1    0
    //     1   1    0
    //     1   2    1
    //     0   2    1
    //
    // x0 has 2 values. x1 is declared with 4, and the value 3 never appears.
    // ---------------------------------------------------------------------
    const std::vector<Instance> HAND_X = { {0, 0}, {0, 1}, {1, 1}, {1, 2}, {0, 2} };
    const std::vector<int> HAND_Y = { 0, 0, 0, 1, 1 };
    const std::vector<int> HAND_CARDINALITY = { 2, 4 };
    const int HAND_CLASSES = 2;

    void requireDistribution(const std::vector<double>& actual, const std::vector<double>& expected, double tolerance)
    {
        REQUIRE(actual.size() == expected.size());
        for (size_t c = 0; c < expected.size(); ++c) {
            INFO("class " << c);
            REQUIRE_THAT(actual[c], WithinAbs(expected[c], tolerance));
        }
    }
    std::vector<double> exp_all(std::vector<double> logs)
    {
        for (auto& value : logs) {
            value = std::exp(value);
        }
        return logs;
    }

    // ---------------------------------------------------------------------
    // Folds of tests/data/weka: a discretized train and test and what the A1DE
    // and the A2DE of Weka answer for the test.
    // ---------------------------------------------------------------------
    const char VALUE_BASE = '0'; // a value v is stored as the character '0' + v
    const int MAX_CARDINALITY = 78;

    struct Fold {
        std::string dataset;
        std::vector<int> cardinality;
        int numClasses;
        std::vector<Instance> X_train, X_test; // one instance per row
        std::vector<int> y_train, y_test;
        json weka;
    };
    std::string weka_dir()
    {
        return std::string(data_path.begin(), data_path.end()) + "weka/";
    }
    std::vector<int> decode(const std::string& text)
    {
        std::vector<int> values;
        values.reserve(text.size());
        for (char c : text) {
            values.push_back(c - VALUE_BASE);
        }
        return values;
    }
    std::string encode(const torch::Tensor& values)
    {
        auto v = values.to(torch::kInt32).contiguous();
        std::string text;
        for (int64_t i = 0; i < v.size(0); ++i) {
            text.push_back(static_cast<char>(VALUE_BASE + v[i].item<int>()));
        }
        return text;
    }
    std::vector<Instance> rows(const json& columns)
    {
        std::vector<Instance> result;
        for (size_t f = 0; f < columns.size(); ++f) {
            auto column = decode(columns[f].get<std::string>());
            if (result.empty()) {
                result.assign(column.size(), Instance(columns.size()));
            }
            for (size_t i = 0; i < column.size(); ++i) {
                result[i][f] = column[i];
            }
        }
        return result;
    }
    Fold load_fold(const std::string& dataset)
    {
        std::ifstream file(weka_dir() + dataset + ".json");
        if (!file.is_open()) {
            FAIL("Fold not found: " << weka_dir() + dataset + ".json");
        }
        auto content = json::parse(file);
        Fold fold;
        fold.dataset = dataset;
        fold.cardinality = content.at("cardinalities").get<std::vector<int>>();
        fold.numClasses = content.at("classes").get<int>();
        fold.X_train = rows(content.at("train").at("X"));
        fold.y_train = decode(content.at("train").at("y").get<std::string>());
        fold.X_test = rows(content.at("test").at("X"));
        fold.y_test = decode(content.at("test").at("y").get<std::string>());
        fold.weka = content.at("weka");
        return fold;
    }
    // Largest difference with the distributions of Weka, and how many
    // predictions differ
    struct Comparison {
        double maxDifference = 0.0;
        int differentPredictions = 0;
    };
    template <typename Predictor>
    Comparison compare_with_weka(const Fold& fold, const std::string& model, Predictor posterior)
    {
        Comparison result;
        const auto& expected = fold.weka.at(model).at("proba");
        REQUIRE(expected.size() == fold.X_test.size());
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            const auto weka = expected[i].get<std::vector<double>>(); // throws on a null (NaN in Weka)
            const std::vector<double> actual = posterior(i);
            REQUIRE(actual.size() == weka.size());
            for (size_t c = 0; c < weka.size(); ++c) {
                result.maxDifference = std::max(result.maxDifference, std::abs(actual[c] - weka[c]));
            }
            result.differentPredictions += ande_oracle::argmax(actual) != ande_oracle::argmax(weka) ? 1 : 0;
        }
        return result;
    }
    // Tensors and names with which the classifiers of the library are fitted
    struct LibraryData {
        torch::Tensor X_train, y_train, X_test;
        std::vector<std::string> features;
        std::string className = "class";
        std::map<std::string, std::vector<int>> states;
    };
    torch::Tensor to_tensor(const std::vector<Instance>& X, size_t numFeatures)
    {
        auto tensor = torch::zeros({ static_cast<int64_t>(numFeatures), static_cast<int64_t>(X.size()) }, torch::kInt32);
        for (size_t i = 0; i < X.size(); ++i) {
            for (size_t f = 0; f < numFeatures; ++f) {
                tensor[f][i] = X[i][f];
            }
        }
        return tensor;
    }
    LibraryData library_data(const std::vector<Instance>& X_train, const std::vector<int>& y_train, const std::vector<Instance>& X_test,
        const std::vector<int>& cardinality, int numClasses)
    {
        LibraryData data;
        data.X_train = to_tensor(X_train, cardinality.size());
        data.X_test = to_tensor(X_test, cardinality.size());
        data.y_train = torch::tensor(y_train, torch::kInt32);
        for (size_t f = 0; f < cardinality.size(); ++f) {
            data.features.push_back("f" + std::to_string(f));
            data.states[data.features.back()] = std::vector<int>(cardinality[f]);
            std::iota(data.states[data.features.back()].begin(), data.states[data.features.back()].end(), 0);
        }
        data.states[data.className] = std::vector<int>(numClasses);
        std::iota(data.states[data.className].begin(), data.states[data.className].end(), 0);
        return data;
    }
    // The library takes one vector per feature. Through tensors the engines answer
    // in float32; through vectors, in double, which is what is compared here.
    std::vector<std::vector<int>> columns(const std::vector<Instance>& X, size_t numFeatures)
    {
        std::vector<std::vector<int>> result(numFeatures, std::vector<int>(X.size()));
        for (size_t i = 0; i < X.size(); ++i) {
            for (size_t f = 0; f < numFeatures; ++f) {
                result[f][i] = X[i][f];
            }
        }
        return result;
    }
}

TEST_CASE("Oracle: SPODE computed by hand", "[Oracle]")
{
    const Instance x = { 0, 1 };
    SECTION("ADDITIVE, alpha = 1")
    {
        // In instances, with a = 1. Counts: n(c) = 3, 2.
        // Superparent x0, x0 = 0:  n(c, x0=0) = 2, 1;  n(c, x0=0, x1=1) = 1, 0
        //   P(c)               = (3+1)/(5+2) = 4/7       (2+1)/(5+2) = 3/7
        //   P(x0=0 | c)        = (2+1)/(3+2) = 3/5       (1+1)/(2+2) = 1/2
        //   P(x1=1 | c, x0=0)  = (1+1)/(2+4) = 1/3       (0+1)/(1+4) = 1/5
        //   joint              = 4/35                    3/70
        //   posterior          = 8/11                    3/11
        SPnDE sp0({ 0 }, Estimate::ADDITIVE, 1.0);
        sp0.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(exp_all(sp0.logJoint(x)), { 4.0 / 35, 3.0 / 70 }, HAND);
        requireDistribution(sp0.posterior(x), { 8.0 / 11, 3.0 / 11 }, HAND);
        // Superparent x1, x1 = 1:  n(c, x1=1) = 2, 0;  n(c, x1=1, x0=0) = 1, 0
        //   P(x1=1 | c)        = (2+1)/(3+4) = 3/7       (0+1)/(2+4) = 1/6
        //   P(x0=0 | c, x1=1)  = (1+1)/(2+2) = 1/2       (0+1)/(0+2) = 1/2
        //   joint              = 4/7 3/7 1/2 = 6/49      3/7 1/6 1/2 = 1/28
        //   posterior          = 24/31                   7/31
        SPnDE sp1({ 1 }, Estimate::ADDITIVE, 1.0);
        sp1.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(exp_all(sp1.logJoint(x)), { 6.0 / 49, 1.0 / 28 }, HAND);
        requireDistribution(sp1.posterior(x), { 24.0 / 31, 7.0 / 31 }, HAND);
    }
    SECTION("ADDITIVE, alpha = 1/2")
    {
        // Superparent x0, with a = 1/2:
        //   P(c)               = (3+1/2)/(5+1) = 7/12      (2+1/2)/(5+1) = 5/12
        //   P(x0=0 | c)        = (2+1/2)/(3+1) = 5/8       (1+1/2)/(2+1) = 1/2
        //   P(x1=1 | c, x0=0)  = (1+1/2)/(2+2) = 3/8       (0+1/2)/(1+2) = 1/6
        //   joint              = 35/256                    5/144
        SPnDE sp0({ 0 }, Estimate::ADDITIVE, 0.5);
        sp0.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(exp_all(sp0.logJoint(x)), { 35.0 / 256, 5.0 / 144 }, HAND);
        requireDistribution(sp0.posterior(x), { 63.0 / 79, 16.0 / 79 }, HAND);
    }
    SECTION("M_ESTIMATE, m = 1")
    {
        // The root is the joint of class and superparent, as in Webb and in Weka.
        // Superparent x0, x0 = 0:
        //   P(c, x0=0)         = (2+1/(2*2))/(5+1) = 3/8     (1+1/4)/6 = 5/24
        //   P(x1=1 | c, x0=0)  = (1+1/4)/(2+1) = 5/12        (0+1/4)/(1+1) = 1/8
        //   joint              = 5/32                        5/192
        //   posterior          = 6/7                         1/7
        SPnDE sp0({ 0 }, Estimate::M_ESTIMATE, 1.0);
        sp0.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(exp_all(sp0.logJoint(x)), { 5.0 / 32, 5.0 / 192 }, HAND);
        requireDistribution(sp0.posterior(x), { 6.0 / 7, 1.0 / 7 }, HAND);
        // Superparent x1, x1 = 1:
        //   P(c, x1=1)         = (2+1/(2*4))/(5+1) = 17/48   (0+1/8)/6 = 1/48
        //   P(x0=0 | c, x1=1)  = (1+1/2)/(2+1) = 1/2         (0+1/2)/(0+1) = 1/2
        //   joint              = 17/96                       1/96
        //   posterior          = 17/18                       1/18
        SPnDE sp1({ 1 }, Estimate::M_ESTIMATE, 1.0);
        sp1.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(exp_all(sp1.logJoint(x)), { 17.0 / 96, 1.0 / 96 }, HAND);
        requireDistribution(sp1.posterior(x), { 17.0 / 18, 1.0 / 18 }, HAND);
    }
    SECTION("M_ESTIMATE, m = 2")
    {
        //   P(c, x0=0)         = (2+2/4)/(5+2) = 5/14        (1+2/4)/7 = 3/14
        //   P(x1=1 | c, x0=0)  = (1+2/4)/(2+2) = 3/8         (0+2/4)/(1+2) = 1/6
        //   joint              = 15/112                      1/28
        SPnDE sp0({ 0 }, Estimate::M_ESTIMATE, 2.0);
        sp0.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(exp_all(sp0.logJoint(x)), { 15.0 / 112, 1.0 / 28 }, HAND);
        requireDistribution(sp0.posterior(x), { 15.0 / 19, 4.0 / 19 }, HAND);
    }
    SECTION("A value never seen in train")
    {
        // x = (0, 3). Superparent x0:
        //   ADDITIVE    P(x1=3 | c, x0=0) = (0+1)/(2+4) = 1/6,  (0+1)/(1+4) = 1/5
        //               joint = 4/7 3/5 1/6 = 2/35,  3/7 1/2 1/5 = 3/70;  posterior 4/7, 3/7
        //   M_ESTIMATE  P(x1=3 | c, x0=0) = (0+1/4)/(2+1) = 1/12,  (0+1/4)/(1+1) = 1/8
        //               joint = 3/8 1/12 = 1/32,  5/24 1/8 = 5/192;  posterior 6/11, 5/11
        const Instance unseen = { 0, 3 };
        SPnDE additive({ 0 }, Estimate::ADDITIVE, 1.0);
        additive.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(additive.posterior(unseen), { 4.0 / 7, 3.0 / 7 }, HAND);
        SPnDE mEstimate({ 0 }, Estimate::M_ESTIMATE, 1.0);
        mEstimate.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(mEstimate.posterior(unseen), { 6.0 / 11, 5.0 / 11 }, HAND);
        // Superparent x1 = 3, never seen: with the m-estimate both classes get the
        // same joint, (0+1/8)/6 (0+1/2)/(0+1) = 1/96
        SPnDE sp1({ 1 }, Estimate::M_ESTIMATE, 1.0);
        sp1.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(exp_all(sp1.logJoint(unseen)), { 1.0 / 96, 1.0 / 96 }, HAND);
        REQUIRE(sp1.parentsFrequency(unseen) == 0);
        REQUIRE(additive.parentsFrequency(unseen) == 3);
    }
}

TEST_CASE("Oracle: weights", "[Oracle]")
{
    const Instance x = { 0, 1 };
    SECTION("By hand, with weights that are not uniform")
    {
        // Weights 1/8, 2/8, 1/8, 1/8, 3/8: W = 1 and N = 5, so one instance of
        // pseudocount is 1/5. Sums of weights: n(c) = 1/2, 1/2; superparent x0 = 0:
        // n(c, x0=0) = 3/8, 3/8;  n(c, x0=0, x1=1) = 2/8, 0.
        //   ADDITIVE, alpha = 1 (a = 1/5)
        //     P(c)              = (1/2+1/5)/(1+2/5) = 1/2            1/2
        //     P(x0=0 | c)       = (3/8+1/5)/(1/2+2/5) = 23/36        23/36
        //     P(x1=1 | c, x0=0) = (1/4+1/5)/(3/8+4/5) = 18/47        (1/5)/(3/8+4/5) = 8/47
        //     joint             = 23/188                             23/423
        //     posterior         = 9/13                               4/13
        //   M_ESTIMATE, m = 1 (M = 1/5)
        //     P(c, x0=0)        = (3/8+(1/5)/4)/(1+1/5) = 17/48      17/48
        //     P(x1=1 | c, x0=0) = (1/4+(1/5)/4)/(3/8+1/5) = 12/23    ((1/5)/4)/(3/8+1/5) = 2/23
        //     joint             = 17/92                              17/552
        //     posterior         = 6/7                                1/7
        const std::vector<double> weights = { 1.0 / 8, 2.0 / 8, 1.0 / 8, 1.0 / 8, 3.0 / 8 };
        SPnDE additive({ 0 }, Estimate::ADDITIVE, 1.0);
        additive.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, weights);
        requireDistribution(exp_all(additive.logJoint(x)), { 23.0 / 188, 23.0 / 423 }, HAND);
        requireDistribution(additive.posterior(x), { 9.0 / 13, 4.0 / 13 }, HAND);
        SPnDE mEstimate({ 0 }, Estimate::M_ESTIMATE, 1.0);
        mEstimate.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, weights);
        requireDistribution(exp_all(mEstimate.logJoint(x)), { 17.0 / 92, 17.0 / 552 }, HAND);
        requireDistribution(mEstimate.posterior(x), { 6.0 / 7, 1.0 / 7 }, HAND);
    }
    SECTION("The result does not depend on what the weights add up to")
    {
        auto estimate = GENERATE(Estimate::ADDITIVE, Estimate::M_ESTIMATE);
        const std::vector<double> base = { 1.0 / 8, 2.0 / 8, 1.0 / 8, 1.0 / 8, 3.0 / 8 };
        SPnDE reference({ 0 }, estimate, 1.0);
        reference.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, base);
        for (double factor : { 5.0, 8.0, 1000.0 }) {
            std::vector<double> scaled = base;
            for (auto& w : scaled) {
                w *= factor;
            }
            SPnDE other({ 0 }, estimate, 1.0);
            other.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, scaled);
            requireDistribution(exp_all(other.logJoint(x)), exp_all(reference.logJoint(x)), HAND);
        }
        // Without weights every instance weighs 1/N: the same as all of them weighing 1
        SPnDE uniform({ 0 }, estimate, 1.0), units({ 0 }, estimate, 1.0);
        uniform.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        units.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, std::vector<double>(HAND_X.size(), 1.0));
        requireDistribution(exp_all(units.logJoint(x)), exp_all(uniform.logJoint(x)), HAND);
    }
}

TEST_CASE("Oracle: AODE computed by hand", "[Oracle]")
{
    const Instance x = { 0, 1 };
    SECTION("Sum of joints (Webb)")
    {
        // ADDITIVE:    4/35 + 6/49 = 58/245,   3/70 + 1/28 = 11/140   ->  232/309, 77/309
        AnDE additive(1, Aggregation::JOINT, Estimate::ADDITIVE, 1.0, 0);
        additive.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(additive.posterior(x), { 232.0 / 309, 77.0 / 309 }, HAND);
        // M_ESTIMATE:  5/32 + 17/96 = 1/3,     5/192 + 1/96 = 7/192   ->  64/71, 7/71
        AnDE mEstimate(1, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, 0);
        mEstimate.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(mEstimate.posterior(x), { 64.0 / 71, 7.0 / 71 }, HAND);
        REQUIRE(mEstimate.predict(x) == 0);
    }
    SECTION("Mean of posteriors (BayesNet 1.5.1)")
    {
        // ADDITIVE:    (8/11 + 24/31)/2 = 256/341,   (3/11 + 7/31)/2 = 85/341
        AnDE additive(1, Aggregation::POSTERIOR, Estimate::ADDITIVE, 1.0, 0);
        additive.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(additive.posterior(x), { 256.0 / 341, 85.0 / 341 }, HAND);
        // M_ESTIMATE:  (6/7 + 17/18)/2 = 227/252,    (1/7 + 1/18)/2 = 25/252
        AnDE mEstimate(1, Aggregation::POSTERIOR, Estimate::M_ESTIMATE, 1.0, 0);
        mEstimate.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(mEstimate.posterior(x), { 227.0 / 252, 25.0 / 252 }, HAND);
    }
    SECTION("Frequency limit and what is done when no superparent passes it")
    {
        const Instance unseen = { 0, 3 }; // x0 = 0 is in 3 instances and x1 = 3 in none
        // F = 1: only x0 is a valid superparent, so AODE is that SPODE
        AnDE additive(1, Aggregation::JOINT, Estimate::ADDITIVE, 1.0, 1);
        additive.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        REQUIRE(additive.validModels(unseen).size() == 1);
        REQUIRE(additive.orderUsed(unseen) == 1);
        requireDistribution(additive.posterior(unseen), { 4.0 / 7, 3.0 / 7 }, HAND);
        AnDE mEstimate(1, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, 1);
        mEstimate.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(mEstimate.posterior(unseen), { 6.0 / 11, 5.0 / 11 }, HAND);
        // F = 0: both take part. M_ESTIMATE: 1/32 + 1/96 = 1/24,  5/192 + 1/96 = 7/192  ->  8/15, 7/15
        AnDE all(1, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, 0);
        all.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        REQUIRE(all.validModels(unseen).size() == 2);
        requireDistribution(all.posterior(unseen), { 8.0 / 15, 7.0 / 15 }, HAND);
        // F = 4: no superparent is valid and the answer is naive Bayes
        //   M_ESTIMATE  P(c) = (3+1/2)/6 = 7/12, (2+1/2)/6 = 5/12
        //               P(x0=0 | c) = (2+1/2)/(3+1) = 5/8, (1+1/2)/(2+1) = 1/2
        //               P(x1=3 | c) = (0+1/4)/(3+1) = 1/16, (0+1/4)/(2+1) = 1/12
        //               joint = 35/1536, 5/288   ->   21/37, 16/37
        //   ADDITIVE    P(c) = 4/7, 3/7;  P(x0=0 | c) = 3/5, 1/2;  P(x1=3 | c) = (0+1)/(3+4) = 1/7, (0+1)/(2+4) = 1/6
        //               joint = 12/245, 1/28   ->   48/83, 35/83
        AnDE limitM(1, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, 4);
        limitM.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        REQUIRE(limitM.validModels(unseen).empty());
        REQUIRE(limitM.orderUsed(unseen) == 0);
        requireDistribution(limitM.posterior(unseen), { 21.0 / 37, 16.0 / 37 }, HAND);
        AnDE limitAdditive(1, Aggregation::JOINT, Estimate::ADDITIVE, 1.0, 4);
        limitAdditive.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        requireDistribution(limitAdditive.posterior(unseen), { 48.0 / 83, 35.0 / 83 }, HAND);
        // A limit above the number of instances is still naive Bayes
        AnDE beyond(1, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, 6);
        beyond.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        REQUIRE(beyond.orderUsed(unseen) == 0);
        requireDistribution(beyond.posterior(unseen), { 21.0 / 37, 16.0 / 37 }, HAND);
        // A2DE with two features has one pair, (x0, x1) = (0, 3), never seen: with
        // F = 1 it falls back to AODE, which has x0 left
        AnDE a2de(2, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, 1);
        a2de.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
        REQUIRE(a2de.orderUsed(unseen) == 1);
        requireDistribution(a2de.posterior(unseen), { 6.0 / 11, 5.0 / 11 }, HAND);
    }
}

TEST_CASE("Oracle: properties of the algorithm", "[Oracle]")
{
    auto fold = load_fold("glass");
    auto estimate = GENERATE(Estimate::ADDITIVE, Estimate::M_ESTIMATE);
    auto aggregation = GENERATE(Aggregation::JOINT, Aggregation::POSTERIOR);
    const int order = GENERATE(1, 2);
    AnDE model(order, aggregation, estimate, 1.0, 0);
    model.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
    SECTION("The probabilities add up to 1")
    {
        for (const auto& x : fold.X_test) {
            double total = 0.0;
            for (double p : model.posterior(x)) {
                REQUIRE(p >= 0.0);
                total += p;
            }
            REQUIRE_THAT(total, WithinAbs(1.0, HAND));
        }
    }
    SECTION("The order of the instances does not matter")
    {
        auto X = fold.X_train;
        auto y = fold.y_train;
        std::reverse(X.begin(), X.end());
        std::reverse(y.begin(), y.end());
        AnDE reversed(order, aggregation, estimate, 1.0, 0);
        reversed.fit(X, y, fold.cardinality, fold.numClasses);
        for (const auto& x : fold.X_test) {
            requireDistribution(reversed.posterior(x), model.posterior(x), HAND);
        }
    }
    SECTION("The order of the features does not matter")
    {
        const size_t n = fold.cardinality.size();
        auto reverse_features = [n](const std::vector<Instance>& X) {
            auto result = X;
            for (auto& x : result) {
                std::reverse(x.begin(), x.end());
            }
            return result;
        };
        auto cardinality = fold.cardinality;
        std::reverse(cardinality.begin(), cardinality.end());
        AnDE reversed(order, aggregation, estimate, 1.0, 0);
        reversed.fit(reverse_features(fold.X_train), fold.y_train, cardinality, fold.numClasses);
        const auto X_test = reverse_features(fold.X_test);
        for (size_t i = 0; i < X_test.size(); ++i) {
            requireDistribution(reversed.posterior(X_test[i]), model.posterior(fold.X_test[i]), HAND);
        }
    }
}

TEST_CASE("Oracle: with two features A2DE is its only SP2DE", "[Oracle]")
{
    auto estimate = GENERATE(Estimate::ADDITIVE, Estimate::M_ESTIMATE);
    auto aggregation = GENERATE(Aggregation::JOINT, Aggregation::POSTERIOR);
    AnDE a2de(2, aggregation, estimate, 1.0, 0);
    a2de.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
    SPnDE sp2de({ 0, 1 }, estimate, 1.0);
    sp2de.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES);
    REQUIRE(a2de.models().size() == 1);
    for (const Instance& x : std::vector<Instance>{ {0, 0}, {0, 1}, {1, 2}, {1, 3} }) {
        requireDistribution(a2de.posterior(x), sp2de.posterior(x), HAND);
    }
}

TEST_CASE("Oracle: the same answers as the A1DE and the A2DE of Weka", "[Oracle]")
{
    // Weka with its default options (-F 1 -M 1.0) is the m-estimate with m = 1,
    // the sum of joints and the frequency limit 1.
    SECTION("A1DE")
    {
        std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders", "spambase");
        auto fold = load_fold(dataset);
        REQUIRE(fold.weka.at("a1de").at("options").get<std::string>() == "-F 1 -M 1.0");
        AnDE aode(1, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, 1);
        aode.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
        auto result = compare_with_weka(fold, "a1de", [&](size_t i) { return aode.posterior(fold.X_test[i]); });
        INFO("Dataset: " << dataset << " largest difference: " << result.maxDifference);
        REQUIRE(result.differentPredictions == 0);
        REQUIRE(result.maxDifference <= WEKA);
    }
    SECTION("A2DE")
    {
        // Not spambase: its 1,596 pairs take minutes with the maps of the oracle
        std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders");
        auto fold = load_fold(dataset);
        REQUIRE(fold.weka.at("a2de").at("options").get<std::string>() == "-F 1 -M 1.0");
        AnDE a2de(2, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, 1);
        a2de.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
        auto result = compare_with_weka(fold, "a2de", [&](size_t i) { return a2de.posterior(fold.X_test[i]); });
        INFO("Dataset: " << dataset << " largest difference: " << result.maxDifference);
        REQUIRE(result.differentPredictions == 0);
        REQUIRE(result.maxDifference <= WEKA);
    }
}

TEST_CASE("Oracle: the engines of 1.5.1 with the ORIGINAL smoothing", "[Oracle]")
{
    // With weights 1/N the ORIGINAL smoothing of 1.5.1 adds one instance to every
    // cell: ADDITIVE with alpha = 1. XA1DE, which trains with weights 1, has
    // its own case below.
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes");
    auto fold = load_fold(dataset);
    auto data = library_data(fold.X_train, fold.y_train, fold.X_test, fold.cardinality, fold.numClasses);
    const auto smoothing = bayesnet::Smoothing::additive();
    SECTION("XSpode is a SPODE")
    {
        const int parent = GENERATE(0, 2);
        bayesnet::XSpode clf(parent);
        clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, smoothing);
        auto X_test = columns(fold.X_test, fold.cardinality.size());
        auto proba = clf.predict_proba(X_test);
        SPnDE oracle({ parent }, Estimate::ADDITIVE, 1.0);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("XSp2de is a SP2DE")
    {
        bayesnet::XSp2de clf(0, 2);
        clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, smoothing);
        auto X_test = columns(fold.X_test, fold.cardinality.size());
        auto proba = clf.predict_proba(X_test);
        SPnDE oracle({ 0, 2 }, Estimate::ADDITIVE, 1.0);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("XA2DE is the sum of the joints of every SP2DE")
    {
        bayesnet::XA2DE clf;
        clf.setHyperparameters({ {"min_frequency", 0} });
        clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, smoothing);
        auto X_test = columns(fold.X_test, fold.cardinality.size());
        auto proba = clf.predict_proba(X_test);
        AnDE oracle(2, Aggregation::JOINT, Estimate::ADDITIVE, 1.0, 0);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("XA2DE with the posterior aggregation is the mean of the posteriors of every SP2DE")
    {
        bayesnet::XA2DE clf;
        clf.setHyperparameters({ {"aggregation", "posterior"}, {"min_frequency", 0} });
        clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, smoothing);
        auto X_test = columns(fold.X_test, fold.cardinality.size());
        auto proba = clf.predict_proba(X_test);
        AnDE oracle(2, Aggregation::POSTERIOR, Estimate::ADDITIVE, 1.0, 0);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
}

// The four engines (XSpode, XSp2de, Xaode and Xaode2de) fitted with weights,
// and what each of them answers for the test instances of a fold
namespace {
    // Weights that are not uniform and add up to `target`
    std::vector<double> scaled_weights(size_t size, double target)
    {
        std::vector<double> weights(size);
        double sum = 0.0;
        for (size_t i = 0; i < size; ++i) {
            weights[i] = 1.0 + 0.5 * (i % 3) + 0.25 * (i % 2);
            sum += weights[i];
        }
        for (auto& w : weights) w *= target / sum;
        return weights;
    }
    using Answers = std::vector<std::vector<double>>;
    Answers engine_answers(const std::string& engine, const Fold& fold, const std::vector<double>& weights, const bayesnet::Smoothing& smoothing)
    {
        auto data = library_data(fold.X_train, fold.y_train, fold.X_test, fold.cardinality, fold.numClasses);
        auto w = torch::tensor(weights, torch::kFloat64);
        auto X_test = columns(fold.X_test, fold.cardinality.size());
        if (engine == "XSpode" || engine == "XSp2de") {
            auto dataset = torch::cat({ data.X_train, data.y_train.view({ 1, -1 }) }, 0);
            if (engine == "XSpode") {
                bayesnet::XSpode clf(1);
                clf.fit(dataset, data.features, data.className, data.states, w, smoothing);
                return clf.predict_proba(X_test);
            }
            bayesnet::XSp2de clf(0, 2);
            clf.fit(dataset, data.features, data.className, data.states, w, smoothing);
            return clf.predict_proba(X_test);
        }
        auto X_train = columns(fold.X_train, fold.cardinality.size());
        auto y_train = fold.y_train;
        Answers answers;
        if (engine == "Xaode") {
            bayesnet::Xaode aode;
            aode.fit(X_train, y_train, data.features, data.className, data.states, w, true, smoothing);
            for (const auto& instance : fold.X_test) answers.push_back(aode.predict_proba(instance));
            return answers;
        }
        bayesnet::Xaode2de a2de;
        a2de.fit(X_train, y_train, data.features, data.className, data.states, w, true, smoothing);
        for (const auto& instance : fold.X_test) answers.push_back(a2de.predict_proba(instance));
        return answers;
    }
}
TEST_CASE("The smoothing of the engines does not depend on the scale of the weights", "[Oracle][Smoothing]")
{
    // The same weights multiplied by any constant give the same answers:
    // adding up to 1, to the number of instances or to anything else
    std::string dataset = GENERATE("iris", "glass", "diabetes");
    std::string engine = GENERATE("XSpode", "XSp2de", "Xaode", "Xaode2de");
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::additive(0.5),
        bayesnet::Smoothing::mEstimate(), bayesnet::Smoothing::mEstimate(3.0));
    INFO(dataset << " " << engine << " " << smoothing.toString());
    auto fold = load_fold(dataset);
    const size_t n = fold.X_train.size();
    auto reference = engine_answers(engine, fold, scaled_weights(n, 1.0), smoothing);
    REQUIRE(reference.size() == fold.X_test.size());
    for (double target : { static_cast<double>(n), 0.01, 12345.0 }) {
        auto answers = engine_answers(engine, fold, scaled_weights(n, target), smoothing);
        REQUIRE(answers.size() == reference.size());
        for (size_t i = 0; i < answers.size(); ++i) {
            requireDistribution(answers[i], reference[i], 1e-10);
        }
    }
}
TEST_CASE("Oracle: the engines with weights and the additive smoothing", "[Oracle][Smoothing]")
{
    // Weights that are not uniform and do not add up to 1: the pseudocount is
    // alpha instances, each worth the sum of the weights over N
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes");
    const double alpha = GENERATE(1.0, 0.5);
    auto fold = load_fold(dataset);
    const size_t n = fold.X_train.size();
    const double target = GENERATE(1.0, 37.0);
    auto weights = scaled_weights(n, target == 1.0 ? 1.0 : static_cast<double>(n) * 0.37);
    const auto smoothing = bayesnet::Smoothing::additive(alpha);
    INFO(dataset << " alpha " << alpha << " weights adding up to " << (target == 1.0 ? 1.0 : n * 0.37));
    SECTION("XSpode is a SPODE")
    {
        auto proba = engine_answers("XSpode", fold, weights, smoothing);
        SPnDE oracle({ 1 }, Estimate::ADDITIVE, alpha);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("XSp2de is a SP2DE")
    {
        auto proba = engine_answers("XSp2de", fold, weights, smoothing);
        SPnDE oracle({ 0, 2 }, Estimate::ADDITIVE, alpha);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("Xaode is the sum of the joints of every SPODE")
    {
        auto proba = engine_answers("Xaode", fold, weights, smoothing);
        AnDE oracle(1, Aggregation::JOINT, Estimate::ADDITIVE, alpha, 0);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("Xaode2de is the mean of the posteriors of every SP2DE")
    {
        auto proba = engine_answers("Xaode2de", fold, weights, smoothing);
        AnDE oracle(2, Aggregation::POSTERIOR, Estimate::ADDITIVE, alpha, 0);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
}
TEST_CASE("Oracle: XA1DE adds one instance to every cell", "[Oracle][Smoothing]")
{
    // XA1DE trains with weights of 1. In 1.5.1 its pseudocount was 1/N of an
    // instance; with the scale rule alpha = 1 is one instance per cell, and
    // XA1DE is the AODE of the oracle: the sum of the joints of every SPODE.
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes");
    auto fold = load_fold(dataset);
    auto data = library_data(fold.X_train, fold.y_train, fold.X_test, fold.cardinality, fold.numClasses);
    bayesnet::XA1DE clf;
    clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, bayesnet::Smoothing::additive());
    auto X_test = columns(fold.X_test, fold.cardinality.size());
    auto proba = clf.predict_proba(X_test);
    AnDE oracle(1, Aggregation::JOINT, Estimate::ADDITIVE, 1.0, 0);
    oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
    for (size_t i = 0; i < fold.X_test.size(); ++i) {
        requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
    }
    // What 1.5.1 gave is alpha = 1/N
    bayesnet::XA1DE old;
    old.fit(data.X_train, data.y_train, data.features, data.className, data.states, bayesnet::Smoothing::additive(1.0 / fold.X_train.size()));
    auto probaOld = old.predict_proba(X_test);
    AnDE oracleOld(1, Aggregation::JOINT, Estimate::ADDITIVE, 1.0 / fold.X_train.size(), 0);
    oracleOld.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
    for (size_t i = 0; i < fold.X_test.size(); ++i) {
        requireDistribution(probaOld[i], oracleOld.posterior(fold.X_test[i]), WEKA);
    }
}

// ---------------------------------------------------------------------
// M_ESTIMATE in the AnDE family: the root is the joint of the class and the
// superparents, P(c, x_S) = (n + M / (K |S|)) / (W + M) with M = m W / N, as in
// Webb and in Weka, and not the product of P(c) and P(x_S | c)
// ---------------------------------------------------------------------
namespace {
    // The first `numFeatures` features of a fold
    Fold first_features(const Fold& fold, size_t numFeatures)
    {
        Fold result = fold;
        result.cardinality.resize(numFeatures);
        for (auto* X : { &result.X_train, &result.X_test }) {
            for (auto& x : *X) x.resize(numFeatures);
        }
        return result;
    }
    // Whether every value of x appears in train: the frequency limit of Weka
    // leaves no superparent out
    bool every_value_seen(const Fold& fold, const Instance& x)
    {
        for (size_t f = 0; f < x.size(); ++f) {
            bool seen = false;
            for (const auto& t : fold.X_train) {
                if (t[f] == x[f]) {
                    seen = true;
                    break;
                }
            }
            if (!seen) return false;
        }
        return true;
    }
    // Whether x, with all its values together, appears in train
    bool instance_seen(const Fold& fold, const Instance& x)
    {
        return std::find(fold.X_train.begin(), fold.X_train.end(), x) != fold.X_train.end();
    }
    // Answers of a classifier of the library fitted on the dataset computed by
    // hand, with weights (none: the ones of the classifier, 1 / N)
    template <typename Model>
    std::vector<double> hand_answer(Model& clf, const Instance& x, const bayesnet::Smoothing& smoothing, const std::vector<double>& weights = {})
    {
        auto data = library_data(HAND_X, HAND_Y, { x }, HAND_CARDINALITY, HAND_CLASSES);
        auto dataset = torch::cat({ data.X_train, data.y_train.view({ 1, -1 }) }, 0);
        auto w = weights.empty() ? torch::full({ static_cast<int64_t>(HAND_X.size()) }, 1.0 / HAND_X.size(), torch::kFloat64)
                                 : torch::tensor(weights, torch::kFloat64);
        clf.fit(dataset, data.features, data.className, data.states, w, smoothing);
        auto X_test = columns({ x }, HAND_CARDINALITY.size());
        return clf.predict_proba(X_test)[0];
    }
}
TEST_CASE("M_ESTIMATE: the root of the engines is a joint, by hand", "[Oracle][Smoothing]")
{
    // The dataset and the numbers of "Oracle: SPODE computed by hand"
    const Instance x = { 0, 1 };
    const Instance unseen = { 0, 3 };
    const auto m1 = bayesnet::Smoothing::mEstimate();
    SECTION("XSpode")
    {
        //   P(c, x0=0)         = (2+1/(2*2))/(5+1) = 3/8     (1+1/4)/6 = 5/24
        //   P(x1=1 | c, x0=0)  = (1+1/4)/(2+1) = 5/12        (0+1/4)/(1+1) = 1/8
        //   posterior          = 6/7                         1/7
        // With the root as P(c) P(x0 | c) it would be 7/12 5/8 5/12 and
        // 5/12 1/2 1/8: 35/41 and 6/41
        bayesnet::XSpode sp0(0);
        requireDistribution(hand_answer(sp0, x, m1), { 6.0 / 7, 1.0 / 7 }, HAND);
        requireDistribution(hand_answer(sp0, unseen, m1), { 6.0 / 11, 5.0 / 11 }, HAND);
        requireDistribution(hand_answer(sp0, x, bayesnet::Smoothing::mEstimate(2.0)), { 15.0 / 19, 4.0 / 19 }, HAND);
        //   P(c, x1=1)         = (2+1/(2*4))/(5+1) = 17/48   (0+1/8)/6 = 1/48
        //   P(x0=0 | c, x1=1)  = (1+1/2)/(2+1) = 1/2         (0+1/2)/(0+1) = 1/2
        bayesnet::XSpode sp1(1);
        requireDistribution(hand_answer(sp1, x, m1), { 17.0 / 18, 1.0 / 18 }, HAND);
        // x1 = 3 never seen: both classes get the same joint
        requireDistribution(hand_answer(sp1, unseen, m1), { 0.5, 0.5 }, HAND);
    }
    SECTION("XSpode with weights")
    {
        // Weights 1, 2, 1, 1, 3 (W = 8, N = 5, M = 8/5) and superparent x1 = 1:
        // n(c, x1=1) = 3, 0;  n(c, x1=1, x0=0) = 2, 0
        //   P(c, x1=1)         = (3+(8/5)/8)/(8+8/5) = 1/3     ((8/5)/8)/(48/5) = 1/48
        //   P(x0=0 | c, x1=1)  = (2+4/5)/(3+8/5) = 14/23       (4/5)/(8/5) = 1/2
        //   joint              = 14/69                         1/96
        //   posterior          = 448/471                       23/471
        bayesnet::XSpode sp1(1);
        const std::vector<double> weights = { 1.0, 2.0, 1.0, 1.0, 3.0 };
        requireDistribution(hand_answer(sp1, x, m1, weights), { 448.0 / 471, 23.0 / 471 }, HAND);
        // The same weights adding up to 1
        std::vector<double> normalized = weights;
        for (auto& w : normalized) w /= 8.0;
        requireDistribution(hand_answer(sp1, x, m1, normalized), { 448.0 / 471, 23.0 / 471 }, HAND);
    }
    SECTION("XSp2de")
    {
        // Both features are superparents and there are no children:
        //   P(c, x0=0, x1=1) = (1+1/(2*8))/(5+1) = 17/96     (0+1/16)/6 = 1/96
        bayesnet::XSp2de sp2(0, 1);
        requireDistribution(hand_answer(sp2, x, m1), { 17.0 / 18, 1.0 / 18 }, HAND);
        // x1 = 3 never seen
        requireDistribution(hand_answer(sp2, unseen, m1), { 0.5, 0.5 }, HAND);
    }
    SECTION("XSp2de with independent superparents has no joint: table by table")
    {
        //   P(c)         = (3+1/2)/6 = 7/12        (2+1/2)/6 = 5/12
        //   P(x0=0 | c)  = (2+1/2)/(3+1) = 5/8     (1+1/2)/(2+1) = 1/2
        //   P(x1=1 | c)  = (2+1/4)/(3+1) = 9/16    (0+1/4)/(2+1) = 1/12
        //   joint        = 105/512                 5/288
        bayesnet::XSp2de sp2(0, 1);
        sp2.setHyperparameters({ { "joint_parents", false } });
        requireDistribution(hand_answer(sp2, x, m1), { 189.0 / 205, 16.0 / 205 }, HAND);
    }
    SECTION("Xaode and Xaode2de")
    {
        auto data = library_data(HAND_X, HAND_Y, { x }, HAND_CARDINALITY, HAND_CLASSES);
        auto X_train = columns(HAND_X, HAND_CARDINALITY.size());
        auto y_train = HAND_Y;
        auto w = torch::full({ 5 }, 1.0, torch::kFloat64);
        // AODE: the sum of the joints of the two SPODE, 5/32 + 17/96 and 5/192 + 1/96
        bayesnet::Xaode aode;
        aode.fit(X_train, y_train, data.features, data.className, data.states, w, true, m1);
        requireDistribution(aode.predict_proba(x), { 64.0 / 71, 7.0 / 71 }, HAND);
        // A2DE: its only SP2DE
        bayesnet::Xaode2de a2de;
        a2de.fit(X_train, y_train, data.features, data.className, data.states, w, true, m1);
        requireDistribution(a2de.predict_proba(x), { 17.0 / 18, 1.0 / 18 }, HAND);
    }
}
TEST_CASE("Oracle: the engines with the m-estimate", "[Oracle][Smoothing]")
{
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes");
    const double m = GENERATE(1.0, 3.0);
    // Uniform weights adding up to 1 and to N, and weights that are not uniform
    const std::string kind = GENERATE("1/N", "1", "not uniform");
    auto fold = load_fold(dataset);
    const size_t n = fold.X_train.size();
    const auto weights = kind == "1/N" ? std::vector<double>(n, 1.0 / n) : kind == "1" ? std::vector<double>(n, 1.0) : scaled_weights(n, n * 0.37);
    const auto smoothing = bayesnet::Smoothing::mEstimate(m);
    INFO(dataset << " m " << m << " weights " << kind);
    SECTION("XSpode is a SPODE")
    {
        auto proba = engine_answers("XSpode", fold, weights, smoothing);
        SPnDE oracle({ 1 }, Estimate::M_ESTIMATE, m);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("XSp2de is a SP2DE")
    {
        auto proba = engine_answers("XSp2de", fold, weights, smoothing);
        SPnDE oracle({ 0, 2 }, Estimate::M_ESTIMATE, m);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("Xaode is the sum of the joints of every SPODE")
    {
        auto proba = engine_answers("Xaode", fold, weights, smoothing);
        AnDE oracle(1, Aggregation::JOINT, Estimate::M_ESTIMATE, m, 0);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
    SECTION("Xaode2de is the mean of the posteriors of every SP2DE")
    {
        auto proba = engine_answers("Xaode2de", fold, weights, smoothing);
        AnDE oracle(2, Aggregation::POSTERIOR, Estimate::M_ESTIMATE, m, 0);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
}
TEST_CASE("M_ESTIMATE: the same answers as Weka", "[Oracle][Smoothing]")
{
    // Weka with its default options is the m-estimate with m = 1. Its frequency
    // limit, which the library does not have yet, leaves out the superparents
    // whose values do not appear (together, when they are two) in train: those
    // test instances are not compared.
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders", "spambase");
    auto fold = load_fold(dataset);
    const auto smoothing = bayesnet::Smoothing::mEstimate();
    auto compare = [&](const Fold& used, const std::string& model, const Answers& proba, bool together) {
        const auto& expected = fold.weka.at(model).at("proba");
        REQUIRE(fold.weka.at(model).at("options").get<std::string>() == "-F 1 -M 1.0");
        REQUIRE(expected.size() == proba.size());
        int compared = 0;
        for (size_t i = 0; i < proba.size(); ++i) {
            if (!(together ? instance_seen(used, used.X_test[i]) : every_value_seen(used, used.X_test[i]))) continue;
            INFO(dataset << " " << model << " test instance " << i);
            requireDistribution(proba[i], expected[i].get<std::vector<double>>(), WEKA);
            ++compared;
        }
        REQUIRE(compared * 10 >= static_cast<int>(proba.size()) * 9);
    };
    SECTION("A single superparent and no children: the root alone")
    {
        // The A1DE of Weka on the first feature and its A2DE on the first two
        for (double weight : { 1.0, 1.0 / fold.X_train.size() }) {
            const std::vector<double> weights(fold.X_train.size(), weight);
            for (const std::string model : { "spode_root", "sp2de_root" }) {
                auto used = first_features(fold, model == "spode_root" ? 1 : 2);
                auto data = library_data(used.X_train, used.y_train, used.X_test, used.cardinality, used.numClasses);
                auto train = torch::cat({ data.X_train, data.y_train.view({ 1, -1 }) }, 0);
                auto w = torch::tensor(weights, torch::kFloat64);
                auto X_test = columns(used.X_test, used.cardinality.size());
                if (model == "spode_root") {
                    bayesnet::XSpode clf(0);
                    clf.fit(train, data.features, data.className, data.states, w, smoothing);
                    compare(used, model, clf.predict_proba(X_test), true);
                } else {
                    bayesnet::XSp2de clf(0, 1);
                    clf.fit(train, data.features, data.className, data.states, w, smoothing);
                    compare(used, model, clf.predict_proba(X_test), true);
                }
            }
        }
    }
    SECTION("Xaode with weights of 1 is the A1DE of Weka")
    {
        compare(fold, "a1de", engine_answers("Xaode", fold, std::vector<double>(fold.X_train.size(), 1.0), smoothing), false);
    }
}

// ---------------------------------------------------------------------
// The engine of XA1DE (Xaode) computes in logarithms: sum of logarithms per
// superparent and a single normalization of the sum of the joints
// ---------------------------------------------------------------------
namespace {
    // An Xaode fitted on rows of instances, with weights of 1
    bayesnet::Xaode fitted_aode(const std::vector<Instance>& X, const std::vector<int>& y, const std::vector<int>& cardinality, int numClasses,
        const bayesnet::Smoothing& smoothing)
    {
        auto data = library_data(X, y, {}, cardinality, numClasses);
        auto X_train = columns(X, cardinality.size());
        auto y_train = y;
        auto w = torch::full({ static_cast<int64_t>(X.size()) }, 1.0, torch::kFloat64);
        bayesnet::Xaode aode;
        aode.fit(X_train, y_train, data.features, data.className, data.states, w, true, smoothing);
        return aode;
    }
    void requireProbabilities(const std::vector<double>& p)
    {
        double total = 0.0;
        for (double v : p) {
            REQUIRE(std::isfinite(v));
            REQUIRE(v >= 0.0);
            total += v;
        }
        REQUIRE_THAT(total, WithinAbs(1.0, HAND));
    }
}
TEST_CASE("Xaode does not underflow", "[Oracle][XA1DE]")
{
    // 60 features of 50 values, 1200 instances and an almost null smoothing.
    // Every value appears with every class, but most of the cells of the
    // children are empty, with probabilities of about 1e-31. The joint of every
    // SPODE and every class is far below the smallest double (about 1e-324),
    // whatever the factor it starts from: in linear space every class gets 0.
    // On real data it takes hundreds of features to get there (cnae-9, 856).
    const int n = 60, card = 50, classes = 2, m = 1200;
    unsigned state = 12345;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state >> 16;
    };
    auto instance_of = [&](int) {
        Instance x(n);
        // Noise: no value is left without instances of a class, which would
        // give that class a uniform table and a joint that is not small
        for (int f = 0; f < n; ++f) x[f] = next() % card;
        return x;
    };
    std::vector<Instance> X;
    std::vector<int> y;
    for (int i = 0; i < m; ++i) {
        y.push_back(i % classes);
        X.push_back(instance_of(y.back()));
    }
    const std::vector<int> cardinality(n, card);
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(1e-30), bayesnet::Smoothing::mEstimate(1e-28));
    INFO(smoothing.toString());
    auto aode = fitted_aode(X, y, cardinality, classes, smoothing);
    AnDE oracle(1, Aggregation::JOINT, smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE, smoothing.value(), 0);
    oracle.fit(X, y, cardinality, classes, std::vector<double>(m, 1.0));
    const double smallest = std::log(std::numeric_limits<double>::denorm_min());
    for (int i = 0; i < 10; ++i) {
        const auto x = instance_of(i % classes);
        // The largest joint of any SPODE is out of the range of a double, even
        // multiplied by the largest double
        double top = -INFINITY;
        for (const auto& model : oracle.models()) {
            const auto joint = model.logJoint(x);
            top = std::max(top, *std::max_element(joint.begin(), joint.end()));
        }
        REQUIRE(top + std::log(std::numeric_limits<double>::max()) < smallest);
        auto p = aode.predict_proba(x);
        requireProbabilities(p);
        requireDistribution(p, oracle.posterior(x), WEKA);
        for (int parent : { 0, 1, n - 1 }) {
            requireDistribution(aode.predict_proba_spode(x, parent), oracle.models()[parent].posterior(x), WEKA);
        }
    }
}
TEST_CASE("Xaode without smoothing", "[Oracle][XA1DE]")
{
    // Empty cells give probabilities of 0 and tables with nothing in them (0/0):
    // no NaN, no exception, and a distribution for every instance (BayesNet#62)
    std::string dataset = GENERATE("glass", "ecoli", "iris");
    auto fold = load_fold(dataset);
    auto aode = fitted_aode(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, bayesnet::Smoothing::none());
    for (const auto& x : fold.X_test) {
        std::vector<double> p;
        REQUIRE_NOTHROW(p = aode.predict_proba(x));
        requireProbabilities(p);
    }
    // By hand, on the dataset of 5 instances. x = (0, 1):
    //   SPODE x0=0: P(c) P(x0=0|c) P(x1=1|c,x0=0) = 3/5 2/3 1/2 = 1/5     2/5 1/2 0 = 0
    //   SPODE x1=1: P(c) P(x1=1|c) P(x0=0|c,x1=1) = 3/5 2/3 1/2 = 1/5     2/5 0 (0/0) = 0
    auto hand = fitted_aode(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, bayesnet::Smoothing::none());
    requireDistribution(hand.predict_proba({ 0, 1 }), { 1.0, 0.0 }, HAND);
    // x = (1, 0) never seen together and x1=0 only with class 0, x0=1 with both:
    //   SPODE x0=1: 3/5 1/3 0 = 0       2/5 1/2 0 = 0
    //   SPODE x1=0: 3/5 1/3 0 = 0       0
    // Every class gets 0: the answer is the uniform distribution, and the
    // prediction the first class
    requireDistribution(hand.predict_proba({ 1, 0 }), { 0.5, 0.5 }, HAND);
    REQUIRE(ande_oracle::argmax(hand.predict_proba({ 1, 0 })) == 0);
}
TEST_CASE("Xaode: border cases", "[Oracle][XA1DE]")
{
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::mEstimate());
    const auto estimate = smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE;
    INFO(smoothing.toString());
    SECTION("A value never seen in train")
    {
        auto aode = fitted_aode(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, smoothing);
        AnDE oracle(1, Aggregation::JOINT, estimate, 1.0, 0);
        oracle.fit(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, std::vector<double>(5, 1.0));
        const Instance unseen = { 0, 3 };
        requireDistribution(aode.predict_proba(unseen), oracle.posterior(unseen), HAND);
        if (smoothing.jointRoot()) {
            // 1/32 + 1/96 = 1/24 and 5/192 + 1/96 = 7/192
            requireDistribution(aode.predict_proba(unseen), { 8.0 / 15, 7.0 / 15 }, HAND);
        }
    }
    SECTION("A feature with a single state")
    {
        // The feature in the middle is always 0 and is declared with one value
        const std::vector<Instance> X = { {0, 0, 0}, {0, 0, 1}, {1, 0, 1}, {1, 0, 2}, {0, 0, 2} };
        const std::vector<int> cardinality = { 2, 1, 3 };
        auto aode = fitted_aode(X, HAND_Y, cardinality, 2, smoothing);
        AnDE oracle(1, Aggregation::JOINT, estimate, 1.0, 0);
        oracle.fit(X, HAND_Y, cardinality, 2, std::vector<double>(5, 1.0));
        for (const Instance& x : std::vector<Instance>{ {0, 0, 1}, {1, 0, 0}, {1, 0, 2} }) {
            requireDistribution(aode.predict_proba(x), oracle.posterior(x), HAND);
        }
    }
    SECTION("A fold without one of the classes")
    {
        // Three classes are declared and the last one has no instance
        auto aode = fitted_aode(HAND_X, HAND_Y, HAND_CARDINALITY, 3, smoothing);
        AnDE oracle(1, Aggregation::JOINT, estimate, 1.0, 0);
        oracle.fit(HAND_X, HAND_Y, HAND_CARDINALITY, 3, std::vector<double>(5, 1.0));
        for (const Instance& x : std::vector<Instance>{ {0, 1}, {1, 2}, {0, 3} }) {
            auto p = aode.predict_proba(x);
            requireProbabilities(p);
            requireDistribution(p, oracle.posterior(x), HAND);
            REQUIRE(p[2] > 0.0);
            REQUIRE(p[2] < p[0]);
        }
        // Without smoothing the class that is not there gets exactly 0
        auto unsmoothed = fitted_aode(HAND_X, HAND_Y, HAND_CARDINALITY, 3, bayesnet::Smoothing::none());
        auto p = unsmoothed.predict_proba({ 0, 1 });
        requireDistribution(p, { 1.0, 0.0, 0.0 }, HAND);
    }
    SECTION("An exact tie goes to the first class")
    {
        // Two instances that mirror each other, and a test instance that takes
        // one value from each: the two classes get the same sum, term by term
        const std::vector<Instance> X = { {0, 0}, {1, 1} };
        const std::vector<int> y = { 0, 1 };
        auto aode = fitted_aode(X, y, { 2, 2 }, 2, smoothing);
        auto p = aode.predict_proba({ 0, 1 });
        REQUIRE(p[0] == p[1]);
        REQUIRE(p[0] == 0.5);
        REQUIRE(ande_oracle::argmax(aode.predict_proba({ 0, 1 })) == 0);
        REQUIRE(ande_oracle::argmax(aode.predict_proba({ 1, 0 })) == 0);
    }
}
TEST_CASE("Xaode: properties of the algorithm", "[Oracle][XA1DE]")
{
    std::string dataset = GENERATE("iris", "glass", "diabetes");
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::mEstimate());
    auto fold = load_fold(dataset);
    INFO(dataset << " " << smoothing.toString());
    auto aode = fitted_aode(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    SECTION("The probabilities add up to 1")
    {
        for (const auto& x : fold.X_test) requireProbabilities(aode.predict_proba(x));
    }
    SECTION("The order of the instances does not matter")
    {
        auto X = fold.X_train;
        auto y = fold.y_train;
        std::reverse(X.begin(), X.end());
        std::reverse(y.begin(), y.end());
        auto reversed = fitted_aode(X, y, fold.cardinality, fold.numClasses, smoothing);
        for (const auto& x : fold.X_test) requireDistribution(reversed.predict_proba(x), aode.predict_proba(x), HAND);
    }
    SECTION("The order of the features does not matter")
    {
        auto reverse_features = [](std::vector<Instance> X) {
            for (auto& x : X) std::reverse(x.begin(), x.end());
            return X;
        };
        auto cardinality = fold.cardinality;
        std::reverse(cardinality.begin(), cardinality.end());
        auto reversed = fitted_aode(reverse_features(fold.X_train), fold.y_train, cardinality, fold.numClasses, smoothing);
        const auto X_test = reverse_features(fold.X_test);
        for (size_t i = 0; i < X_test.size(); ++i) {
            requireDistribution(reversed.predict_proba(X_test[i]), aode.predict_proba(fold.X_test[i]), HAND);
        }
    }
    SECTION("Every SPODE of the engine is the XSpode with that superparent")
    {
        auto data = library_data(fold.X_train, fold.y_train, fold.X_test, fold.cardinality, fold.numClasses);
        auto train = torch::cat({ data.X_train, data.y_train.view({ 1, -1 }) }, 0);
        auto w = torch::full({ static_cast<int64_t>(fold.X_train.size()) }, 1.0, torch::kFloat64);
        auto X_test = columns(fold.X_test, fold.cardinality.size());
        for (size_t parent = 0; parent < fold.cardinality.size(); ++parent) {
            bayesnet::XSpode spode(parent);
            spode.fit(train, data.features, data.className, data.states, w, smoothing);
            auto expected = spode.predict_proba(X_test);
            for (size_t i = 0; i < fold.X_test.size(); ++i) {
                requireDistribution(aode.predict_proba_spode(fold.X_test[i], parent), expected[i], WEKA);
            }
        }
    }
}

// ---------------------------------------------------------------------
// The frequency limit of Webb and of Weka: a SPODE takes part in the
// prediction of an instance only if the value the instance gives to its
// superparent appears in at least min_frequency training instances. If none
// does, the answer is naive Bayes
// ---------------------------------------------------------------------
TEST_CASE("XA1DE is the A1DE of Weka", "[Oracle][XA1DE]")
{
    // With its default hyperparameters (min_frequency 1) and the m-estimate
    // with m = 1, which are the default options of Weka, on every test instance
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders", "spambase");
    auto fold = load_fold(dataset);
    REQUIRE(fold.weka.at("a1de").at("options").get<std::string>() == "-F 1 -M 1.0");
    auto data = library_data(fold.X_train, fold.y_train, fold.X_test, fold.cardinality, fold.numClasses);
    bayesnet::XA1DE clf;
    clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, bayesnet::Smoothing::mEstimate());
    auto X_test = columns(fold.X_test, fold.cardinality.size());
    auto proba = clf.predict_proba(X_test);
    auto result = compare_with_weka(fold, "a1de", [&](size_t i) { return proba[i]; });
    INFO("Dataset: " << dataset << " largest difference: " << result.maxDifference);
    REQUIRE(result.differentPredictions == 0);
    REQUIRE(result.maxDifference <= WEKA);
}

TEST_CASE("The frequency limit: the oracle, the engine and XA1DE against Weka", "[Oracle][XA1DE]")
{
    // The A1DE of Weka with a limit of 30 instances, which leaves some
    // superparents out, and with a limit that no value reaches, which is naive
    // Bayes for every instance
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders", "spambase");
    const std::string model = GENERATE("a1de_f30", "a1de_nb");
    const long limit = model == "a1de_f30" ? 30 : 1000000;
    auto fold = load_fold(dataset);
    INFO(dataset << " " << model);
    REQUIRE(fold.weka.at(model).at("options").get<std::string>() == "-F " + std::to_string(limit) + " -M 1.0");
    auto check = [&](const Answers& proba) {
        auto result = compare_with_weka(fold, model, [&](size_t i) { return proba[i]; });
        INFO("largest difference: " << result.maxDifference);
        REQUIRE(result.differentPredictions == 0);
        REQUIRE(result.maxDifference <= WEKA);
    };
    AnDE oracle(1, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, limit);
    oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, std::vector<double>(fold.X_train.size(), 1.0));
    SECTION("The oracle")
    {
        Answers proba;
        int naiveBayes = 0;
        for (const auto& x : fold.X_test) {
            proba.push_back(oracle.posterior(x));
            naiveBayes += oracle.orderUsed(x) == 0 ? 1 : 0;
        }
        check(proba);
        if (model == "a1de_nb") REQUIRE(naiveBayes == static_cast<int>(fold.X_test.size()));
    }
    SECTION("The engine")
    {
        auto aode = fitted_aode(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, bayesnet::Smoothing::mEstimate());
        aode.setMinFrequency(limit);
        Answers proba;
        for (const auto& x : fold.X_test) proba.push_back(aode.predict_proba(x));
        check(proba);
    }
    SECTION("XA1DE")
    {
        auto data = library_data(fold.X_train, fold.y_train, fold.X_test, fold.cardinality, fold.numClasses);
        bayesnet::XA1DE clf;
        clf.setHyperparameters({ { "min_frequency", limit } });
        clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, bayesnet::Smoothing::mEstimate());
        auto X_test = columns(fold.X_test, fold.cardinality.size());
        check(clf.predict_proba(X_test));
    }
}
TEST_CASE("Xaode: the frequency limit", "[Oracle][XA1DE]")
{
    SECTION("By hand")
    {
        // The numbers of "Oracle: AODE computed by hand". x = (0, 3): x0 = 0 is
        // in 3 instances and x1 = 3 in none
        const Instance unseen = { 0, 3 };
        auto additive = fitted_aode(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, bayesnet::Smoothing::additive());
        auto mEstimate = fitted_aode(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, bayesnet::Smoothing::mEstimate());
        // Without a limit, which is how the engine starts, both SPODE take part
        REQUIRE(mEstimate.getMinFrequency() == 0);
        requireDistribution(mEstimate.predict_proba(unseen), { 8.0 / 15, 7.0 / 15 }, HAND);
        // Limit 1: only x0 is a valid superparent, and AODE is that SPODE
        additive.setMinFrequency(1);
        mEstimate.setMinFrequency(1);
        requireDistribution(additive.predict_proba(unseen), { 4.0 / 7, 3.0 / 7 }, HAND);
        requireDistribution(mEstimate.predict_proba(unseen), { 6.0 / 11, 5.0 / 11 }, HAND);
        // Limit 3: x0 = 0 has exactly 3 instances and still takes part
        mEstimate.setMinFrequency(3);
        requireDistribution(mEstimate.predict_proba(unseen), { 6.0 / 11, 5.0 / 11 }, HAND);
        // Limit 4: no superparent is valid and the answer is naive Bayes
        //   M_ESTIMATE  P(c) = 7/12, 5/12;  P(x0=0 | c) = 5/8, 1/2;  P(x1=3 | c) = 1/16, 1/12
        //   ADDITIVE    P(c) = 4/7, 3/7;    P(x0=0 | c) = 3/5, 1/2;  P(x1=3 | c) = 1/7, 1/6
        additive.setMinFrequency(4);
        mEstimate.setMinFrequency(4);
        requireDistribution(additive.predict_proba(unseen), { 48.0 / 83, 35.0 / 83 }, HAND);
        requireDistribution(mEstimate.predict_proba(unseen), { 21.0 / 37, 16.0 / 37 }, HAND);
        // The limit counts instances, not weights, and can be taken away again
        mEstimate.setMinFrequency(0);
        requireDistribution(mEstimate.predict_proba(unseen), { 8.0 / 15, 7.0 / 15 }, HAND);
        REQUIRE_THROWS_AS(mEstimate.setMinFrequency(-1), std::invalid_argument);
    }
    SECTION("Against the oracle")
    {
        std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes");
        auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::mEstimate(), bayesnet::Smoothing::mEstimate(3.0));
        const long limit = GENERATE(1, 2, 10, 40, 100000);
        auto fold = load_fold(dataset);
        INFO(dataset << " " << smoothing.toString() << " limit " << limit);
        // Weights that are not uniform: the limit counts instances
        const auto weights = scaled_weights(fold.X_train.size(), fold.X_train.size() * 0.37);
        auto proba = [&]() {
            auto data = library_data(fold.X_train, fold.y_train, {}, fold.cardinality, fold.numClasses);
            auto X_train = columns(fold.X_train, fold.cardinality.size());
            auto y_train = fold.y_train;
            bayesnet::Xaode aode;
            aode.setMinFrequency(limit); // before the fit, and the fit keeps it
            aode.fit(X_train, y_train, data.features, data.className, data.states, torch::tensor(weights, torch::kFloat64), true, smoothing);
            REQUIRE(aode.getMinFrequency() == limit);
            Answers answers;
            for (const auto& x : fold.X_test) answers.push_back(aode.predict_proba(x));
            return answers;
        }();
        AnDE oracle(1, Aggregation::JOINT, smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE, smoothing.value(), limit);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, weights);
        for (size_t i = 0; i < fold.X_test.size(); ++i) {
            requireDistribution(proba[i], oracle.posterior(fold.X_test[i]), WEKA);
        }
    }
}

// ---------------------------------------------------------------------
// The engine of XA2DE on integer counts (Xa2de): a table per triple of
// features and tables of logarithms indexed by the count. It adds up the
// joints of the pairs, as Webb, or averages their posteriors, as 1.5.1
// ---------------------------------------------------------------------
namespace {
    const auto JOINT = bayesnet::Xa2de::Aggregation::JOINT;
    const auto POSTERIOR = bayesnet::Xa2de::Aggregation::POSTERIOR;
    // The engine with the mean of the posteriors of the pairs, as 1.5.1
    bayesnet::Xa2de fitted_a2de(const std::vector<Instance>& X, const std::vector<int>& y, const std::vector<int>& cardinality, int numClasses,
        const bayesnet::Smoothing& smoothing, bayesnet::Xa2de::Aggregation aggregation = POSTERIOR)
    {
        auto data = library_data(X, y, {}, cardinality, numClasses);
        auto X_train = columns(X, cardinality.size());
        auto y_train = y;
        bayesnet::Xa2de a2de;
        a2de.setAggregation(aggregation);
        a2de.fit(X_train, y_train, data.features, data.className, data.states, smoothing);
        return a2de;
    }
    // The engine as it comes: the sum of the joints of the pairs, as Webb
    bayesnet::Xa2de fitted_webb(const std::vector<Instance>& X, const std::vector<int>& y, const std::vector<int>& cardinality, int numClasses,
        const bayesnet::Smoothing& smoothing)
    {
        auto data = library_data(X, y, {}, cardinality, numClasses);
        auto X_train = columns(X, cardinality.size());
        auto y_train = y;
        bayesnet::Xa2de a2de;
        a2de.fit(X_train, y_train, data.features, data.className, data.states, smoothing);
        return a2de;
    }
    // The engine of 1.5.1, with the weights of XA2DE: 1 / N
    bayesnet::Xaode2de fitted_old_a2de(const std::vector<Instance>& X, const std::vector<int>& y, const std::vector<int>& cardinality, int numClasses,
        const bayesnet::Smoothing& smoothing)
    {
        auto data = library_data(X, y, {}, cardinality, numClasses);
        auto X_train = columns(X, cardinality.size());
        auto y_train = y;
        auto w = torch::full({ static_cast<int64_t>(X.size()) }, 1.0 / X.size(), torch::kFloat64);
        bayesnet::Xaode2de a2de;
        a2de.fit(X_train, y_train, data.features, data.className, data.states, w, true, smoothing);
        return a2de;
    }
}
TEST_CASE("Xa2de gives what the engine of 1.5.1 gives", "[Oracle][XA2DE]")
{
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders");
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::additive(0.5), bayesnet::Smoothing::mEstimate(),
        bayesnet::Smoothing::mEstimate(3.0), bayesnet::Smoothing::none());
    auto fold = load_fold(dataset);
    INFO(dataset << " " << smoothing.toString());
    auto a2de = fitted_a2de(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    auto old = fitted_old_a2de(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    REQUIRE(a2de.getNumberOfNodes() == old.getNumberOfNodes());
    REQUIRE(a2de.getNumberOfEdges() == old.getNumberOfEdges());
    REQUIRE(a2de.getNumberOfStates() == old.getNumberOfStates());
    REQUIRE(a2de.getClassNumStates() == old.getClassNumStates());
    REQUIRE(a2de.nPairs() == old.nPairs());
    for (const auto& x : fold.X_test) {
        auto p = a2de.predict_proba(x);
        requireProbabilities(p);
        requireDistribution(p, old.predict_proba(x), WEKA);
    }
    // And on its own training data
    for (size_t i = 0; i < fold.X_train.size(); i += 7) {
        requireDistribution(a2de.predict_proba(fold.X_train[i]), old.predict_proba(fold.X_train[i]), WEKA);
    }
}
TEST_CASE("Xa2de is the mean of the posteriors of every SP2DE", "[Oracle][XA2DE]")
{
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes");
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::additive(0.5), bayesnet::Smoothing::mEstimate(),
        bayesnet::Smoothing::mEstimate(3.0));
    auto fold = load_fold(dataset);
    INFO(dataset << " " << smoothing.toString());
    auto a2de = fitted_a2de(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    AnDE oracle(2, Aggregation::POSTERIOR, smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE, smoothing.value(), 0);
    oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
    for (const auto& x : fold.X_test) {
        requireDistribution(a2de.predict_proba(x), oracle.posterior(x), WEKA);
    }
}
TEST_CASE("Xa2de predicts the same with 1, 4 and 12 threads", "[Oracle][XA2DE]")
{
    // Not close: the same doubles. The counts are integers, and nothing else
    // of the fit depends on the threads
    std::string dataset = GENERATE("glass", "ecoli", "diabetes");
    auto fold = load_fold(dataset);
    auto smoothing = GENERATE(bayesnet::Smoothing::mEstimate(), bayesnet::Smoothing::additive());
    auto data = library_data(fold.X_train, fold.y_train, {}, fold.cardinality, fold.numClasses);
    auto X_train = columns(fold.X_train, fold.cardinality.size());
    bayesnet::Xa2de one, four, twelve;
    one.fit(X_train, fold.y_train, data.features, data.className, data.states, smoothing, true, 1);
    four.fit(X_train, fold.y_train, data.features, data.className, data.states, smoothing, true, 4);
    twelve.fit(X_train, fold.y_train, data.features, data.className, data.states, smoothing, true, 12);
    for (const auto& x : fold.X_test) {
        const auto p = one.predict_proba(x);
        REQUIRE(four.predict_proba(x) == p);
        REQUIRE(twelve.predict_proba(x) == p);
    }
}
TEST_CASE("Xa2de: by hand and border cases", "[Oracle][XA2DE]")
{
    const auto m1 = bayesnet::Smoothing::mEstimate();
    SECTION("With two features A2DE is its only SP2DE")
    {
        // The dataset of 5 instances. x = (0, 1):
        //   M_ESTIMATE  P(c, x0=0, x1=1) = (1+1/16)/6 = 17/96     (0+1/16)/6 = 1/96
        //   ADDITIVE    P(c) P(x0=0, x1=1 | c) = 4/7 (1+1)/(3+8) = 8/77     3/7 (0+1)/(2+8) = 3/70
        auto a2de = fitted_a2de(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, m1);
        REQUIRE(a2de.nPairs() == 1);
        requireDistribution(a2de.predict_proba({ 0, 1 }), { 17.0 / 18, 1.0 / 18 }, HAND);
        // x1 = 3 never seen: both classes get the same joint
        requireDistribution(a2de.predict_proba({ 0, 3 }), { 0.5, 0.5 }, HAND);
        auto additive = fitted_a2de(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, bayesnet::Smoothing::additive());
        requireDistribution(additive.predict_proba({ 0, 1 }), { 80.0 / 113, 33.0 / 113 }, HAND);
    }
    SECTION("Three features, by hand")
    {
        // x2 is a copy of the class. x = (0, 1, 0), M_ESTIMATE m = 1 (W = N = 5):
        //   pair (x0,x1) = (0,1): n = 1, 0; child x2=0: n = 1, 0
        //     root (1+1/16)/6 = 17/96            (1/16)/6 = 1/96
        //     child (1+1/2)/(1+1) = 3/4          (0+1/2)/(0+1) = 1/2
        //     joint 17/128                       1/192         posterior 51/53, 2/53
        //   pair (x0,x2) = (0,0): n = 2, 0; child x1=1: n = 1, 0
        //     root (2+1/8)/6 = 17/48             (1/8)/6 = 1/48
        //     child (1+1/4)/(2+1) = 5/12         (0+1/4)/(0+1) = 1/4
        //     joint 85/576                       1/192         posterior 85/88, 3/88
        //   pair (x1,x2) = (1,0): n = 2, 0; child x0=0: n = 1, 0
        //     root (2+1/16)/6 = 11/32            (1/16)/6 = 1/96
        //     child (1+1/2)/(2+1) = 1/2          (0+1/2)/(0+1) = 1/2
        //     joint 11/64                        1/192         posterior 33/34, 1/34
        //   mean of the three posteriors
        const std::vector<Instance> X = { {0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 2, 1}, {0, 2, 1} };
        auto a2de = fitted_a2de(X, HAND_Y, { 2, 4, 2 }, 2, m1);
        REQUIRE(a2de.nPairs() == 3);
        const double c0 = (51.0 / 53 + 85.0 / 88 + 33.0 / 34) / 3, c1 = (2.0 / 53 + 3.0 / 88 + 1.0 / 34) / 3;
        requireDistribution(a2de.predict_proba({ 0, 1, 0 }), { c0, c1 }, HAND);
    }
    SECTION("A feature with a single state, a fold without a class and no smoothing")
    {
        const std::vector<Instance> X = { {0, 0, 0}, {0, 0, 1}, {1, 0, 1}, {1, 0, 2}, {0, 0, 2} };
        const std::vector<int> cardinality = { 2, 1, 3 };
        for (const auto& smoothing : { bayesnet::Smoothing::additive(), m1, bayesnet::Smoothing::none() }) {
            INFO(smoothing.toString());
            // Three classes are declared and the last one has no instance
            auto a2de = fitted_a2de(X, HAND_Y, cardinality, 3, smoothing);
            auto old = fitted_old_a2de(X, HAND_Y, cardinality, 3, smoothing);
            for (const Instance& x : std::vector<Instance>{ {0, 0, 1}, {1, 0, 0}, {1, 0, 2}, {0, 0, 0} }) {
                auto p = a2de.predict_proba(x);
                requireProbabilities(p);
                requireDistribution(p, old.predict_proba(x), HAND);
            }
        }
        // Without smoothing, an instance that no pair has seen: every class
        // gets 0 from every SP2DE and the answer is the uniform distribution
        auto unsmoothed = fitted_a2de(X, HAND_Y, cardinality, 3, bayesnet::Smoothing::none());
        requireDistribution(unsmoothed.predict_proba({ 1, 0, 0 }), { 1.0 / 3, 1.0 / 3, 1.0 / 3 }, HAND);
    }
    SECTION("One feature has no pairs: the uniform distribution")
    {
        const std::vector<Instance> X = { {0}, {1}, {1}, {0}, {1} };
        auto a2de = fitted_a2de(X, HAND_Y, { 2 }, 2, m1);
        REQUIRE(a2de.nPairs() == 0);
        requireDistribution(a2de.predict_proba({ 1 }), { 0.5, 0.5 }, HAND);
    }
    SECTION("A value out of range is rejected")
    {
        auto a2de = fitted_a2de(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, m1);
        REQUIRE_THROWS_AS(a2de.predict_proba({ 0, 4 }), std::out_of_range);
        REQUIRE_THROWS_AS(a2de.predict_proba({ -1, 0 }), std::out_of_range);
    }
}
TEST_CASE("Xa2de: properties of the algorithm", "[Oracle][XA2DE]")
{
    std::string dataset = GENERATE("iris", "glass", "diabetes");
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::mEstimate());
    auto fold = load_fold(dataset);
    INFO(dataset << " " << smoothing.toString());
    auto a2de = fitted_a2de(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    SECTION("The order of the instances does not matter")
    {
        auto X = fold.X_train;
        auto y = fold.y_train;
        std::reverse(X.begin(), X.end());
        std::reverse(y.begin(), y.end());
        auto reversed = fitted_a2de(X, y, fold.cardinality, fold.numClasses, smoothing);
        // Integer counts: not a bit of difference
        for (const auto& x : fold.X_test) REQUIRE(reversed.predict_proba(x) == a2de.predict_proba(x));
    }
    SECTION("The order of the features does not matter")
    {
        auto reverse_features = [](std::vector<Instance> X) {
            for (auto& x : X) std::reverse(x.begin(), x.end());
            return X;
        };
        auto cardinality = fold.cardinality;
        std::reverse(cardinality.begin(), cardinality.end());
        auto reversed = fitted_a2de(reverse_features(fold.X_train), fold.y_train, cardinality, fold.numClasses, smoothing);
        const auto X_test = reverse_features(fold.X_test);
        for (size_t i = 0; i < X_test.size(); ++i) {
            requireDistribution(reversed.predict_proba(X_test[i]), a2de.predict_proba(fold.X_test[i]), HAND);
        }
    }
    SECTION("A second fit forgets the first one")
    {
        auto other = load_fold(dataset == "iris" ? "glass" : "iris");
        auto data = library_data(fold.X_train, fold.y_train, {}, fold.cardinality, fold.numClasses);
        auto otherData = library_data(other.X_train, other.y_train, {}, other.cardinality, other.numClasses);
        auto X_other = columns(other.X_train, other.cardinality.size());
        auto y_other = other.y_train;
        auto X_train = columns(fold.X_train, fold.cardinality.size());
        auto y_train = fold.y_train;
        bayesnet::Xa2de again;
        again.setAggregation(POSTERIOR);
        again.fit(X_other, y_other, otherData.features, otherData.className, otherData.states, smoothing);
        again.fit(X_train, y_train, data.features, data.className, data.states, smoothing);
        for (const auto& x : fold.X_test) REQUIRE(again.predict_proba(x) == a2de.predict_proba(x));
    }
}
TEST_CASE("Xa2de with many features and joints out of the range of a double", "[Oracle][XA2DE]")
{
    // 40 features of 12 values, 600 instances of noise and an almost null
    // smoothing: most cells of the children are empty and the joint of every
    // SP2DE is far below the smallest double. No NaN and no null vector
    const int n = 40, card = 12, classes = 3, m = 600;
    unsigned state = 2026;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state >> 16;
    };
    std::vector<Instance> X(m, Instance(n));
    std::vector<int> y(m);
    for (int i = 0; i < m; ++i) {
        y[i] = i % classes;
        for (int f = 0; f < n; ++f) X[i][f] = next() % card;
    }
    const std::vector<int> cardinality(n, card);
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(1e-30), bayesnet::Smoothing::mEstimate(1e-28));
    INFO(smoothing.toString());
    auto a2de = fitted_a2de(X, y, cardinality, classes, smoothing);
    auto old = fitted_old_a2de(X, y, cardinality, classes, smoothing);
    REQUIRE(a2de.nPairs() == n * (n - 1) / 2);
    for (int i = 0; i < 8; ++i) {
        Instance x(n);
        for (int f = 0; f < n; ++f) x[f] = next() % card;
        auto p = a2de.predict_proba(x);
        requireProbabilities(p);
        requireDistribution(p, old.predict_proba(x), WEKA);
    }
}

// ---------------------------------------------------------------------
// Aggregation of Webb: the sum of the joints of the pairs, normalized once
// ---------------------------------------------------------------------
TEST_CASE("Xa2de adds up the joints unless it is told otherwise", "[Oracle][XA2DE]")
{
    bayesnet::Xa2de a2de;
    REQUIRE(a2de.aggregation() == JOINT);
    a2de.setAggregation(POSTERIOR);
    REQUIRE(a2de.aggregation() == POSTERIOR);
}
TEST_CASE("Xa2de is the sum of the joints of every SP2DE", "[Oracle][XA2DE]")
{
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders");
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::additive(0.5), bayesnet::Smoothing::mEstimate(),
        bayesnet::Smoothing::mEstimate(3.0));
    auto fold = load_fold(dataset);
    INFO(dataset << " " << smoothing.toString());
    auto a2de = fitted_webb(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    AnDE oracle(2, Aggregation::JOINT, smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE, smoothing.value(), 0);
    oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
    for (const auto& x : fold.X_test) {
        auto p = a2de.predict_proba(x);
        requireProbabilities(p);
        requireDistribution(p, oracle.posterior(x), WEKA);
        REQUIRE(a2de.predict(x) == ande_oracle::argmax(p));
    }
}
TEST_CASE("Xa2de: the aggregation is chosen when predicting", "[Oracle][XA2DE]")
{
    // The same fitted engine gives one answer or the other: nothing of the
    // fit depends on the aggregation
    std::string dataset = GENERATE("glass", "diabetes");
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::mEstimate());
    auto fold = load_fold(dataset);
    auto a2de = fitted_webb(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    auto posterior = fitted_a2de(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    auto joint = fitted_webb(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    int different = 0;
    for (const auto& x : fold.X_test) {
        if (a2de.predict_proba(x) != posterior.predict_proba(x)) different++;
    }
    // They are two algorithms
    REQUIRE(different > 0);
    a2de.setAggregation(POSTERIOR);
    for (const auto& x : fold.X_test) REQUIRE(a2de.predict_proba(x) == posterior.predict_proba(x));
    a2de.setAggregation(JOINT);
    for (const auto& x : fold.X_test) REQUIRE(a2de.predict_proba(x) == joint.predict_proba(x));
}
TEST_CASE("Xa2de with the sum of joints: by hand and border cases", "[Oracle][XA2DE]")
{
    const auto m1 = bayesnet::Smoothing::mEstimate();
    SECTION("With two features A2DE is its only SP2DE")
    {
        // A single pair: both aggregations are its posterior
        auto a2de = fitted_webb(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, m1);
        requireDistribution(a2de.predict_proba({ 0, 1 }), { 17.0 / 18, 1.0 / 18 }, HAND);
        requireDistribution(a2de.predict_proba({ 0, 3 }), { 0.5, 0.5 }, HAND);
        auto additive = fitted_webb(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, bayesnet::Smoothing::additive());
        requireDistribution(additive.predict_proba({ 0, 1 }), { 80.0 / 113, 33.0 / 113 }, HAND);
    }
    SECTION("Three features, by hand")
    {
        // The case of "Xa2de: by hand and border cases". x = (0, 1, 0), m = 1:
        //   pair (x0,x1)  joint 17/128 = 153/1152     1/192 = 6/1152
        //   pair (x0,x2)  joint 85/576 = 170/1152     1/192 = 6/1152
        //   pair (x1,x2)  joint 11/64  = 198/1152     1/192 = 6/1152
        //   sum                          521/1152              18/1152
        const std::vector<Instance> X = { {0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 2, 1}, {0, 2, 1} };
        auto a2de = fitted_webb(X, HAND_Y, { 2, 4, 2 }, 2, m1);
        requireDistribution(a2de.predict_proba({ 0, 1, 0 }), { 521.0 / 539, 18.0 / 539 }, HAND);
        // The mean of the posteriors is another number
        auto posterior = fitted_a2de(X, HAND_Y, { 2, 4, 2 }, 2, m1);
        REQUIRE(std::abs(posterior.predict_proba({ 0, 1, 0 })[0] - 521.0 / 539) > 1e-4);
    }
    SECTION("A feature with a single state, a fold without a class and no smoothing")
    {
        const std::vector<Instance> X = { {0, 0, 0}, {0, 0, 1}, {1, 0, 1}, {1, 0, 2}, {0, 0, 2} };
        const std::vector<int> cardinality = { 2, 1, 3 };
        for (const auto& smoothing : { bayesnet::Smoothing::additive(), m1 }) {
            INFO(smoothing.toString());
            // Three classes are declared and the last one has no instance
            auto a2de = fitted_webb(X, HAND_Y, cardinality, 3, smoothing);
            AnDE oracle(2, Aggregation::JOINT, smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE, smoothing.value(), 0);
            oracle.fit(X, HAND_Y, cardinality, 3);
            for (const Instance& x : std::vector<Instance>{ {0, 0, 1}, {1, 0, 0}, {1, 0, 2}, {0, 0, 0} }) {
                auto p = a2de.predict_proba(x);
                requireProbabilities(p);
                requireDistribution(p, oracle.posterior(x), HAND);
            }
        }
        // Without smoothing: a pair that gives 0 to every class adds nothing,
        // and the classes that no pair has seen with x get 0
        auto unsmoothed = fitted_webb(X, HAND_Y, cardinality, 3, bayesnet::Smoothing::none());
        for (const Instance& x : std::vector<Instance>{ {0, 0, 1}, {1, 0, 2}, {0, 0, 0} }) {
            auto p = unsmoothed.predict_proba(x);
            requireProbabilities(p);
            REQUIRE(p[2] == 0.0);
        }
        // An instance that no pair has seen: the uniform distribution
        requireDistribution(unsmoothed.predict_proba({ 1, 0, 0 }), { 1.0 / 3, 1.0 / 3, 1.0 / 3 }, HAND);
    }
    SECTION("One feature has no pairs: the uniform distribution")
    {
        const std::vector<Instance> X = { {0}, {1}, {1}, {0}, {1} };
        auto a2de = fitted_webb(X, HAND_Y, { 2 }, 2, m1);
        requireDistribution(a2de.predict_proba({ 1 }), { 0.5, 0.5 }, HAND);
    }
}
TEST_CASE("Xa2de with the sum of joints: joints out of the range of a double", "[Oracle][XA2DE]")
{
    // As "Xa2de with many features...", with 24 features so that the brute
    // force reference takes seconds: the joint of every SP2DE is
    // far below the smallest double, and adding them up as they are would give
    // 0 to every class
    const int n = 24, card = 12, classes = 3, m = 600;
    unsigned state = 2026;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state >> 16;
    };
    std::vector<Instance> X(m, Instance(n));
    std::vector<int> y(m);
    for (int i = 0; i < m; ++i) {
        y[i] = i % classes;
        for (int f = 0; f < n; ++f) X[i][f] = next() % card;
    }
    const std::vector<int> cardinality(n, card);
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(1e-30), bayesnet::Smoothing::mEstimate(1e-28));
    INFO(smoothing.toString());
    auto a2de = fitted_webb(X, y, cardinality, classes, smoothing);
    AnDE oracle(2, Aggregation::JOINT, smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE, smoothing.value(), 0);
    oracle.fit(X, y, cardinality, classes);
    for (int i = 0; i < 4; ++i) {
        Instance x(n);
        for (int f = 0; f < n; ++f) x[f] = next() % card;
        auto p = a2de.predict_proba(x);
        requireProbabilities(p);
        requireDistribution(p, oracle.posterior(x), WEKA);
    }
}

// ---------------------------------------------------------------------
// The frequency limit in A2DE: a SP2DE takes part in the prediction of an
// instance only if the values the instance gives to its two superparents
// appear together in at least that many training instances. With no pair
// left the answer is that of AODE with the same limit and, with no
// superparent left either, naive Bayes: what the A2DE of Weka does
// ---------------------------------------------------------------------
TEST_CASE("XA2DE is the A2DE of Weka", "[Oracle][XA2DE]")
{
    // With its default hyperparameters (sum of joints, min_frequency 1) and
    // the m-estimate with m = 1, which are the default options of Weka
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders", "spambase");
    auto fold = load_fold(dataset);
    REQUIRE(fold.weka.at("a2de").at("options").get<std::string>() == "-F 1 -M 1.0");
    auto data = library_data(fold.X_train, fold.y_train, fold.X_test, fold.cardinality, fold.numClasses);
    bayesnet::XA2DE clf;
    clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, bayesnet::Smoothing::mEstimate());
    auto X_test = columns(fold.X_test, fold.cardinality.size());
    auto proba = clf.predict_proba(X_test);
    auto result = compare_with_weka(fold, "a2de", [&](size_t i) { return proba[i]; });
    INFO("Dataset: " << dataset << " largest difference: " << result.maxDifference);
    REQUIRE(result.differentPredictions == 0);
    REQUIRE(result.maxDifference <= WEKA);
}
TEST_CASE("The frequency limit of A2DE: the oracle, the engine and XA2DE against Weka", "[Oracle][XA2DE]")
{
    // The A2DE of Weka with a limit of 30 instances, which leaves pairs out;
    // of 150, which leaves some instances without pairs, and they are
    // answered by AODE; and with a limit that nothing reaches, which is naive
    // Bayes for every instance
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders", "spambase");
    const std::string model = GENERATE("a2de_f30", "a2de_f150", "a2de_nb");
    const long limit = model == "a2de_f30" ? 30 : model == "a2de_f150" ? 150 : 1000000;
    auto fold = load_fold(dataset);
    INFO(dataset << " " << model);
    REQUIRE(fold.weka.at(model).at("options").get<std::string>() == "-F " + std::to_string(limit) + " -M 1.0");
    auto check = [&](const Answers& proba) {
        auto result = compare_with_weka(fold, model, [&](size_t i) { return proba[i]; });
        INFO("largest difference: " << result.maxDifference);
        REQUIRE(result.differentPredictions == 0);
        REQUIRE(result.maxDifference <= WEKA);
    };
    SECTION("The oracle")
    {
        // Brute force: the 1596 SP2DE of spambase take minutes
        if (dataset == "spambase") return;
        AnDE oracle(2, Aggregation::JOINT, Estimate::M_ESTIMATE, 1.0, limit);
        oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
        Answers proba;
        std::vector<int> used(3, 0);
        for (const auto& x : fold.X_test) {
            proba.push_back(oracle.posterior(x));
            used[oracle.orderUsed(x)]++;
        }
        check(proba);
        if (model == "a2de_nb") REQUIRE(used[0] == static_cast<int>(fold.X_test.size()));
        // With 150 the whole test of glass is left without pairs and is
        // answered by AODE, and so are ten instances of diabetes, where the
        // other 144 are answered by A2DE
        if (model == "a2de_f150" && dataset == "glass") REQUIRE(used == std::vector<int>{ 0, 42, 0 });
        if (model == "a2de_f150" && dataset == "diabetes") REQUIRE(used == std::vector<int>{ 0, 10, 144 });
    }
    SECTION("The engine")
    {
        auto a2de = fitted_webb(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, bayesnet::Smoothing::mEstimate());
        a2de.setMinFrequency(limit);
        Answers proba;
        for (const auto& x : fold.X_test) proba.push_back(a2de.predict_proba(x));
        check(proba);
    }
    SECTION("XA2DE")
    {
        auto data = library_data(fold.X_train, fold.y_train, fold.X_test, fold.cardinality, fold.numClasses);
        bayesnet::XA2DE clf;
        clf.setHyperparameters({ { "min_frequency", limit } });
        clf.fit(data.X_train, data.y_train, data.features, data.className, data.states, bayesnet::Smoothing::mEstimate());
        auto X_test = columns(fold.X_test, fold.cardinality.size());
        check(clf.predict_proba(X_test));
    }
}
TEST_CASE("Xa2de: the frequency limit", "[Oracle][XA2DE]")
{
    SECTION("No limit unless it is asked for, and it is kept across fits")
    {
        bayesnet::Xa2de a2de;
        REQUIRE(a2de.getMinFrequency() == 0);
        a2de.setMinFrequency(3);
        REQUIRE(a2de.getMinFrequency() == 3);
        REQUIRE_THROWS_AS(a2de.setMinFrequency(-1), std::invalid_argument);
        REQUIRE(a2de.getMinFrequency() == 3);
    }
    SECTION("By hand: two features, the pair never seen")
    {
        // The dataset of 5 instances, M_ESTIMATE m = 1. x = (0, 3): x1 = 3
        // never appears, so the pair (0, 3) has no instance and with a limit
        // of 1 the only SP2DE is left out. AODE with the same limit: the SPODE
        // of x1 is left out too (x1 = 3, 0 instances) and that of x0 stays
        // (x0 = 0, 3 instances):
        //   root   P(c, x0=0) = (2 + 1/4)/6          (1 + 1/4)/6
        //   child  P(x1=3 | c, x0=0) = (0 + 1/4)/(2 + 1)     (0 + 1/4)/(1 + 1)
        //   joint  (9/4)(1/4)/18 = 1/32             (5/4)(1/4)/12 = 5/192
        //   posterior 6/11, 5/11
        auto a2de = fitted_webb(HAND_X, HAND_Y, HAND_CARDINALITY, HAND_CLASSES, bayesnet::Smoothing::mEstimate());
        // Without limit, the SP2DE answers: both classes get the same joint
        requireDistribution(a2de.predict_proba({ 0, 3 }), { 0.5, 0.5 }, HAND);
        a2de.setMinFrequency(1);
        requireDistribution(a2de.predict_proba({ 0, 3 }), { 6.0 / 11, 5.0 / 11 }, HAND);
        // A pair that was seen: the SP2DE, as without limit
        requireDistribution(a2de.predict_proba({ 0, 1 }), { 17.0 / 18, 1.0 / 18 }, HAND);
        // The pair (0, 1) has 1 instance; x0 = 0 has 3 and x1 = 1 has 2. With a
        // limit of 3 only the SPODE of x0 is left:
        //   root   (2 + 1/4)/6                       (1 + 1/4)/6
        //   child  P(x1=1 | c, x0=0) = (1 + 1/4)/(2 + 1)     (0 + 1/4)/(1 + 1)
        //   joint  (9/4)(5/4)/18 = 5/32             (5/4)(1/4)/12 = 5/192
        //   posterior 6/7, 1/7
        a2de.setMinFrequency(3);
        requireDistribution(a2de.predict_proba({ 0, 1 }), { 6.0 / 7, 1.0 / 7 }, HAND);
        // With a limit of 4 no superparent is left: naive Bayes
        //   P(c) = (3 + 1/2)/6    (2 + 1/2)/6
        //   P(x0=0 | c) = (2 + 1/2)/(3 + 1)    (1 + 1/2)/(2 + 1)
        //   P(x1=1 | c) = (2 + 1/4)/(3 + 1)    (0 + 1/4)/(2 + 1)
        //   product  (7/12)(5/8)(9/16) = 105/512    (5/12)(1/2)(1/12) = 5/288
        a2de.setMinFrequency(4);
        const double nb0 = 105.0 / 512, nb1 = 5.0 / 288;
        requireDistribution(a2de.predict_proba({ 0, 1 }), { nb0 / (nb0 + nb1), nb1 / (nb0 + nb1) }, HAND);
        // And back to no limit
        a2de.setMinFrequency(0);
        requireDistribution(a2de.predict_proba({ 0, 1 }), { 17.0 / 18, 1.0 / 18 }, HAND);
    }
    SECTION("One feature: no pairs. With a limit, AODE; without it, the uniform distribution")
    {
        const std::vector<Instance> X = { {0}, {1}, {1}, {0}, {1} };
        auto a2de = fitted_webb(X, HAND_Y, { 2 }, 2, bayesnet::Smoothing::mEstimate());
        requireDistribution(a2de.predict_proba({ 1 }), { 0.5, 0.5 }, HAND);
        a2de.setMinFrequency(1);
        // The SPODE of x0 without children: P(c, x0=1) = (2 + 1/4)/6, (1 + 1/4)/6
        requireDistribution(a2de.predict_proba({ 1 }), { 9.0 / 14, 5.0 / 14 }, HAND);
    }
}
TEST_CASE("Xa2de with a frequency limit is the A2DE of the reference", "[Oracle][XA2DE]")
{
    // The reference is brute force: four light datasets
    std::string dataset = GENERATE("iris", "glass", "ecoli", "liver-disorders");
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::mEstimate(3.0));
    const long limit = GENERATE(1, 5, 30, 1000000);
    auto fold = load_fold(dataset);
    INFO(dataset << " " << smoothing.toString() << " limit " << limit);
    auto a2de = fitted_webb(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    a2de.setMinFrequency(limit);
    const auto estimate = smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE;
    AnDE oracle(2, Aggregation::JOINT, estimate, smoothing.value(), limit);
    oracle.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
    // With the mean of the posteriors the pairs left out are the same ones.
    // When none is left the answer is the AODE of Weka, a sum of joints
    auto posterior = fitted_a2de(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses, smoothing);
    posterior.setMinFrequency(limit);
    AnDE oraclePosterior(2, Aggregation::POSTERIOR, estimate, smoothing.value(), limit);
    oraclePosterior.fit(fold.X_train, fold.y_train, fold.cardinality, fold.numClasses);
    for (const auto& x : fold.X_test) {
        auto p = a2de.predict_proba(x);
        requireProbabilities(p);
        requireDistribution(p, oracle.posterior(x), WEKA);
        auto q = posterior.predict_proba(x);
        requireProbabilities(q);
        requireDistribution(q, oracle.orderUsed(x) == 2 ? oraclePosterior.posterior(x) : oracle.posterior(x), WEKA);
    }
}

TEST_CASE("Xa2de with counts of 32 bits predicts as the reference", "[Oracle][XA2DE]")
{
    // Over 65,535 training instances the counts are kept in 32 bits and the
    // prediction reads them from another table: 70,000 instances of three
    // features, against the brute force reference
    const int n = 3, card = 3, classes = 2, m = 70000;
    unsigned state = 7;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state >> 16;
    };
    std::vector<Instance> X(m, Instance(n));
    std::vector<int> y(m);
    for (int i = 0; i < m; ++i) {
        for (int f = 0; f < n; ++f) X[i][f] = next() % card;
        // The class depends on the features, with noise
        y[i] = (X[i][0] + X[i][1] + (next() % 4 == 0 ? 1 : 0)) % classes;
    }
    const std::vector<int> cardinality(n, card);
    auto smoothing = GENERATE(bayesnet::Smoothing::additive(), bayesnet::Smoothing::mEstimate());
    INFO(smoothing.toString());
    auto a2de = fitted_webb(X, y, cardinality, classes, smoothing);
    REQUIRE(a2de.counts().wide());
    AnDE oracle(2, Aggregation::JOINT, smoothing.jointRoot() ? Estimate::M_ESTIMATE : Estimate::ADDITIVE, smoothing.value(), 0);
    oracle.fit(X, y, cardinality, classes);
    for (int a = 0; a < card; ++a) {
        for (int b = 0; b < card; ++b) {
            for (int c = 0; c < card; ++c) {
                const Instance x = { a, b, c };
                auto p = a2de.predict_proba(x);
                requireProbabilities(p);
                requireDistribution(p, oracle.posterior(x), WEKA);
            }
        }
    }
}

// Not a test: writes the folds that tests/weka/generate.sh gives to Weka. It is
// hidden, so it only runs when asked for by name, with the folder in
// WEKA_DUMP_DIR.
TEST_CASE("Dump the folds for Weka", "[.WekaDump]")
{
    const char* folder = std::getenv("WEKA_DUMP_DIR");
    REQUIRE(folder != nullptr);
    for (const std::string dataset : { "iris", "glass", "ecoli", "diabetes", "heart-statlog", "liver-disorders", "spambase" }) {
        auto raw = RawDatasets(dataset, true);
        const int64_t n = raw.X_train.size(0);
        json fold;
        fold["dataset"] = dataset;
        fold["origin"] = "tests/data/" + dataset + ".arff, discretized with mdlp on the whole dataset by RawDatasets; train and test are "
            "fold 0 of folding::StratifiedKFold(5, y, 271)";
        fold["encoding"] = "one string per feature; the value of an instance is its character minus '0'";
        fold["features"] = raw.features;
        fold["classes"] = raw.classNumStates;
        auto cardinalities = json::array();
        for (const auto& feature : raw.features) {
            REQUIRE(raw.states.at(feature).size() <= MAX_CARDINALITY);
            cardinalities.push_back(raw.states.at(feature).size());
        }
        REQUIRE(raw.classNumStates <= MAX_CARDINALITY);
        fold["cardinalities"] = cardinalities;
        const std::vector<std::tuple<std::string, torch::Tensor, torch::Tensor>> parts = { { "train", raw.X_train, raw.y_train },
            { "test", raw.X_test, raw.y_test } };
        for (const auto& [part, X, y] : parts) {
            auto columns = json::array();
            for (int64_t f = 0; f < n; ++f) {
                columns.push_back(encode(X[f]));
            }
            fold[part]["X"] = columns;
            fold[part]["y"] = encode(y);
            // The same data in ARFF, with every value declared, for Weka
            std::ofstream arff(std::string(folder) + "/" + dataset + "_" + part + ".arff");
            arff << "@relation " << dataset << "_" << part << "\n";
            for (int64_t f = 0; f < n; ++f) {
                arff << "@attribute a" << f << " {";
                for (size_t v = 0; v < cardinalities[f].get<size_t>(); ++v) {
                    arff << (v ? "," : "") << v;
                }
                arff << "}\n";
            }
            arff << "@attribute class {";
            for (int v = 0; v < raw.classNumStates; ++v) {
                arff << (v ? "," : "") << v;
            }
            arff << "}\n@data\n";
            auto Xi = X.to(torch::kInt32);
            auto yi = y.to(torch::kInt32);
            for (int64_t i = 0; i < Xi.size(1); ++i) {
                for (int64_t f = 0; f < n; ++f) {
                    arff << Xi[f][i].item<int>() << ",";
                }
                arff << yi[i].item<int>() << "\n";
            }
        }
        std::ofstream(std::string(folder) + "/" + dataset + ".json") << fold.dump();
    }
}
