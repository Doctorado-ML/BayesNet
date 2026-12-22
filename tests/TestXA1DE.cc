// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2025 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#include <type_traits>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "bayesnet/ensembles/XA1DE.h"
#include "bayesnet/ensembles/XBA2DE.h"
#include "bayesnet/ensembles/XBAODE.h"
#include "bayesnet/ensembles/XA2DE.h"
#include "bayesnet/classifiers/XSPODE.h"
#include "TestUtils.h"
#include <algorithm>
#include <cmath>

// Cardinalities as the X engines derive them from the data (max value + 1),
// features first and the class apart, to compute the expected number of cells.
static std::pair<std::vector<int>, int> cardinalities(const RawDatasets& raw)
{
    std::vector<int> k;
    for (const auto& column : raw.Xv) k.push_back(*std::max_element(column.begin(), column.end()) + 1);
    return { k, *std::max_element(raw.yv.begin(), raw.yv.end()) + 1 };
}

TEST_CASE("Fit and Score", "[XA1DE]")
{
    auto raw = RawDatasets("glass", true);
    auto clf = bayesnet::XA1DE();
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 90);
    REQUIRE(clf.getNumberOfEdges() == 153);
    // Cells of the probability tables: the sum over the 9 SPODEs of glass.
    auto [k, C] = cardinalities(raw);
    long cells = 0;
    for (int sp = 0; sp < 9; ++sp) cells += bayesnet::XSpode::cellsOfSpode(k, C, sp);
    REQUIRE(clf.getNumberOfStates() == cells);
    REQUIRE(clf.getNumberOfStates() == 4008);
    REQUIRE(clf.getClassNumStates() == 6);
    REQUIRE(clf.score(raw.Xv, raw.yv) == Catch::Approx(0.799065).epsilon(raw.epsilon));
    REQUIRE(clf.getVersion() == std::string(project_version.begin(), project_version.end()));
}
TEST_CASE("M_ESTIMATE smooths every table of XA1DE", "[XA1DE]")
{
    // The engine of 1.5.1 had no case for CESTNIK and fell back to no
    // smoothing, which on glass ends in "Can't normalize array. Sum is NaN".
    // With the smoothing object every table is smoothed with its own
    // cardinality.
    auto raw = RawDatasets("glass", true);
    auto probabilities = [&](const bayesnet::Smoothing& smoothing) {
        auto clf = bayesnet::XA1DE();
        clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, smoothing);
        return clf.predict_proba(raw.Xv);
    };
    auto distance = [](const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
        double d = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
            for (size_t j = 0; j < a[i].size(); ++j)
                d = std::max(d, std::abs(a[i][j] - b[i][j]));
        return d;
    };
    auto mEstimate = probabilities(bayesnet::Smoothing::mEstimate(raw.nSamples));
    auto additive = probabilities(bayesnet::Smoothing::additive(raw.nSamples));
    REQUIRE(mEstimate.size() == static_cast<size_t>(raw.nSamples));
    for (const auto& row : mEstimate) {
        double sum = 0.0;
        for (double p : row) {
            REQUIRE(std::isfinite(p));
            sum += p;
        }
        REQUIRE(sum == Catch::Approx(1.0).epsilon(1e-9));
    }
    // It is not the additive smoothing: the mass is shared among the cells
    REQUIRE(distance(additive, mEstimate) > 1e-3);
}
TEST_CASE("XA1DE without smoothing answers a distribution", "[XA1DE]")
{
    // glass has empty cells and empty tables: in linear space they gave NaN and
    // the prediction, which runs in threads, ended the program (BayesNet#62)
    auto raw = RawDatasets("glass", true);
    auto clf = bayesnet::XA1DE();
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, bayesnet::Smoothing::none());
    auto proba = clf.predict_proba(raw.Xv);
    REQUIRE(proba.size() == static_cast<size_t>(raw.nSamples));
    for (const auto& row : proba) {
        double sum = 0.0;
        for (double p : row) {
            REQUIRE(std::isfinite(p));
            REQUIRE(p >= 0.0);
            sum += p;
        }
        REQUIRE(sum == Catch::Approx(1.0).epsilon(1e-9));
    }
    // The score that 1.5.1 gave with ORIGINAL, whose smoothing in XA1DE was
    // 1/N of an instance per cell: almost none
    REQUIRE(clf.score(raw.Xv, raw.yv) == Catch::Approx(0.82243).epsilon(raw.epsilon));
}
TEST_CASE("XA1DE rejects the hyperparameters it does not have", "[XA1DE]")
{
    auto clf = bayesnet::XA1DE();
    // Its only hyperparameter is min_frequency
    REQUIRE(clf.getValidHyperparameters() == std::vector<std::string>{ "min_frequency" });
    REQUIRE_NOTHROW(clf.setHyperparameters(nlohmann::json::object()));
    // A name that does not exist
    REQUIRE_THROWS_AS(clf.setHyperparameters({ { "no_such_thing", 1 } }), std::invalid_argument);
    REQUIRE_THROWS_WITH(clf.setHyperparameters({ { "no_such_thing", 1 } }), Catch::Matchers::ContainsSubstring("no_such_thing"));
    // Hyperparameters of the boosted ensembles, which XA1DE inherits the class
    // of but does not use
    for (const nlohmann::json& hyperparameters : { nlohmann::json{ { "order", "rand" } }, nlohmann::json{ { "bisection", true } },
             nlohmann::json{ { "predict_voting", true } }, nlohmann::json{ { "joint_parents", false } } }) {
        INFO(hyperparameters.dump());
        REQUIRE_THROWS_AS(clf.setHyperparameters(hyperparameters), std::invalid_argument);
    }
    // And the model still fits and answers after a rejection
    auto raw = RawDatasets("iris", true);
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.score(raw.Xv, raw.yv) > 0.9);
}
TEST_CASE("XA1DE: the min_frequency hyperparameter", "[XA1DE]")
{
    auto raw = RawDatasets("glass", true);
    auto probabilities = [&](const nlohmann::json& hyperparameters) {
        auto clf = bayesnet::XA1DE();
        clf.setHyperparameters(hyperparameters);
        clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        return clf.predict_proba(raw.Xv);
    };
    // 1 by default, as Weka. On the training data every value has been seen, so
    // 0, which takes the limit away, gives the same
    auto byDefault = probabilities(nlohmann::json::object());
    REQUIRE(probabilities({ { "min_frequency", 1 } }) == byDefault);
    REQUIRE(probabilities({ { "min_frequency", 0 } }) == byDefault);
    // A limit that leaves superparents out changes the answers
    REQUIRE(probabilities({ { "min_frequency", 30 } }) != byDefault);
    // Values that are not a count of instances
    auto clf = bayesnet::XA1DE();
    for (const nlohmann::json& value : { nlohmann::json(-1), nlohmann::json(1.5), nlohmann::json("1"), nlohmann::json(true), nlohmann::json(nullptr) }) {
        INFO(value.dump());
        REQUIRE_THROWS_AS(clf.setHyperparameters({ { "min_frequency", value } }), std::invalid_argument);
    }
    REQUIRE_THROWS_WITH(clf.setHyperparameters({ { "min_frequency", -1 } }), Catch::Matchers::ContainsSubstring("min_frequency"));
    // A valid value next to a name that does not exist is rejected too
    REQUIRE_THROWS_AS(clf.setHyperparameters({ { "min_frequency", 2 }, { "no_such_thing", 1 } }), std::invalid_argument);
}
TEST_CASE("predict_proba with vectors through a pointer to BaseClassifier", "[XA1DE][XA2DE][XBAODE][XBA2DE]")
{
    // XA1DE and XA2DE declared predict_proba(const vector&), which hid the
    // virtual of the base instead of overriding it: through the base, the
    // answer was that of an ensemble without models (BayesNet#73)
    auto raw = RawDatasets("glass", true);
    auto fit = [&raw](bayesnet::BaseClassifier& clf) {
        clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    };
    auto requireAnswer = [&raw](bayesnet::BaseClassifier& clf) {
        std::vector<std::vector<double>> proba;
        REQUIRE_NOTHROW(proba = clf.predict_proba(raw.Xv));
        auto labels = clf.predict(raw.Xv);
        REQUIRE(proba.size() == static_cast<size_t>(raw.nSamples));
        for (size_t i = 0; i < proba.size(); ++i) {
            REQUIRE(proba[i].size() == static_cast<size_t>(raw.classNumStates));
            double sum = 0.0;
            for (double p : proba[i]) sum += p;
            REQUIRE(std::abs(sum - 1.0) < 1e-9);
            REQUIRE(std::distance(proba[i].begin(), std::max_element(proba[i].begin(), proba[i].end())) == labels[i]);
        }
        return proba;
    };
    SECTION("XA1DE")
    {
        bayesnet::XA1DE clf;
        fit(clf);
        const auto& constX = raw.Xv;
        REQUIRE(requireAnswer(clf) == clf.predict_proba(constX));
        REQUIRE(clf.predict_proba(raw.Xv) == clf.predict_proba(constX));
    }
    SECTION("XA2DE")
    {
        bayesnet::XA2DE clf;
        fit(clf);
        const auto& constX = raw.Xv;
        REQUIRE(requireAnswer(clf) == clf.predict_proba(constX));
        REQUIRE(clf.predict_proba(raw.Xv) == clf.predict_proba(constX));
    }
    SECTION("XBAODE")
    {
        bayesnet::XBAODE clf;
        fit(clf);
        requireAnswer(clf);
    }
    SECTION("XBA2DE")
    {
        bayesnet::XBA2DE clf;
        fit(clf);
        requireAnswer(clf);
    }
    SECTION("Not fitted")
    {
        bayesnet::XA1DE a1de;
        bayesnet::XA2DE a2de;
        bayesnet::BaseClassifier* models[] = { &a1de, &a2de };
        for (auto* clf : models) {
            REQUIRE_THROWS_AS(clf->predict_proba(raw.Xv), std::logic_error);
            REQUIRE_THROWS_WITH(clf->predict_proba(raw.Xv), "Classifier has not been fitted");
        }
    }
}
