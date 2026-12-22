// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2025 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#include <type_traits>
#include <memory>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <algorithm>
#include <cmath>
#include "bayesnet/ensembles/XA2DE.h"
#include "bayesnet/classifiers/XSP2DE.h"
#include "TestUtils.h"

// Score of XA2DE on the training data of glass with the sum of joints: 173
// hits of 214. With the mean of the posteriors of 1.5.1 they are 177 (0.827103)
const double SCORE_JOINT_GLASS = 0.808411;

TEST_CASE("Fit and Score", "[XA2DE]")
{
    auto raw = RawDatasets("glass", true);
    auto clf = bayesnet::XA2DE();
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 360);   // C(9,2)=36 pairs * (9+1) nodes
    REQUIRE(clf.getNumberOfEdges() == 864);   // 36 pairs * (3*9-4+1) edges (joint superparents)
    REQUIRE(clf.getClassNumStates() == 6);
    REQUIRE(clf.getVersion() == std::string(project_version.begin(), project_version.end()));
    REQUIRE(clf.score(raw.Xv, raw.yv) == Catch::Approx(SCORE_JOINT_GLASS).epsilon(raw.epsilon));
    // The mean of the posteriors, as 1.5.1: its score
    auto old = bayesnet::XA2DE();
    old.setHyperparameters({ {"aggregation", "posterior"} });
    old.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(old.score(raw.Xv, raw.yv) == Catch::Approx(0.827103).epsilon(raw.epsilon));
}

// The flat engine's single-pair posterior must equal the trusted XSp2de exactly
// (same joint-parents + CESTNIK + log-space math, no averaging involved).
TEST_CASE("Single pair equals XSp2de", "[XA2DE]")
{
    auto raw = RawDatasets("iris", true);
    std::vector<std::vector<int>> X2 = { raw.Xv[0], raw.Xv[1] };
    std::vector<std::string> f2 = { raw.features[0], raw.features[1] };

    auto clf = bayesnet::XA2DE();
    clf.fit(X2, raw.yv, f2, raw.className, raw.states, raw.smoothing);
    auto xa = clf.predict_proba(X2);

    auto sp = bayesnet::XSp2de(0, 1);
    sp.fit(X2, raw.yv, f2, raw.className, raw.states, raw.smoothing);

    int nSamples = raw.yv.size();
    int mism = 0;
    for (int s = 0; s < nSamples; ++s) {
        std::vector<int> inst = { X2[0][s], X2[1][s] };
        auto p = sp.predict_proba(inst);
        for (int c = 0; c < (int)p.size(); ++c) {
            if (std::abs(p[c] - xa[s][c]) > 1e-9) { mism++; break; }
        }
    }
    REQUIRE(mism == 0);
}

// With the posterior aggregation A2DE is the average of the C(n,2) SP2DE submodel
// posteriors. Build that average explicitly from XSp2de and require XA2DE to
// reproduce the predictions exactly.
TEST_CASE("Matches averaged XSp2de over all pairs", "[XA2DE]")
{
    auto raw = RawDatasets("iris", true);
    int n = static_cast<int>(raw.features.size());
    int nSamples = static_cast<int>(raw.yv.size());

    auto clf = bayesnet::XA2DE();
    clf.setHyperparameters({ {"aggregation", "posterior"} });
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto xa2de_pred = clf.predict(raw.Xv);

    std::vector<std::unique_ptr<bayesnet::XSp2de>> pairs;
    for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 1; j < n; ++j) {
            auto sp = std::make_unique<bayesnet::XSp2de>(i, j);
            sp->fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
            pairs.push_back(std::move(sp));
        }
    }
    int nClasses = pairs[0]->getClassNumStates();
    std::vector<int> oracle_pred(nSamples, 0);
    for (int s = 0; s < nSamples; ++s) {
        std::vector<int> instance(n);
        for (int f = 0; f < n; ++f) instance[f] = raw.Xv[f][s];
        std::vector<double> acc(nClasses, 0.0);
        for (auto& sp : pairs) {
            auto p = sp->predict_proba(instance);
            for (int c = 0; c < nClasses; ++c) acc[c] += p[c];
        }
        oracle_pred[s] = std::distance(acc.begin(), std::max_element(acc.begin(), acc.end()));
    }
    REQUIRE(xa2de_pred == oracle_pred);
    // The size in cells is additive too: A2DE holds the tables of every SP2DE.
    long cells = 0;
    for (auto& sp : pairs) cells += sp->getNumberOfStates();
    REQUIRE(clf.getNumberOfStates() == cells);
}

TEST_CASE("CESTNIK smoothing runs and differs from ORIGINAL", "[XA2DE]")
{
    auto raw = RawDatasets("glass", true);
    auto clf1 = bayesnet::XA2DE();
    clf1.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, bayesnet::Smoothing::additive());
    auto clf2 = bayesnet::XA2DE();
    clf2.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, bayesnet::Smoothing::mEstimate(raw.nSamples));
    REQUIRE(clf1.score(raw.Xv, raw.yv) > 0.5);
    REQUIRE(clf2.score(raw.Xv, raw.yv) > 0.5);
    REQUIRE(clf1.score(raw.Xv, raw.yv) != clf2.score(raw.Xv, raw.yv));
}
TEST_CASE("The memory of the engine is estimated before fitting", "[XA2DE]")
{
    // The estimate is what the engine holds once fitted, to the byte: counts,
    // tables of logarithms and the offsets of the blocks
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes");
    auto raw = RawDatasets(dataset, true);
    std::vector<int> card;
    for (const auto& feature : raw.features) card.push_back(static_cast<int>(raw.states.at(feature).size()));
    bayesnet::Xa2de engine;
    engine.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    const size_t held = bayesnet::Xa2de::estimateBytes(card, raw.classNumStates, raw.nSamples);
    REQUIRE(held == engine.bytes());
    // To fit takes something else for a while: more with more threads
    const size_t one = bayesnet::Xa2de::estimateFitBytes(card, raw.classNumStates, raw.nSamples, 1);
    const size_t twelve = bayesnet::Xa2de::estimateFitBytes(card, raw.classNumStates, raw.nSamples, 12);
    REQUIRE(one > held);
    const size_t pairs = card.size() * (card.size() - 1) / 2;
    REQUIRE(twelve == one + (std::min<size_t>(12, pairs) - 1) * raw.nSamples * sizeof(size_t));
    // 32 bits over 65,535 instances: the counts double, the rest grows with the instances
    REQUIRE(bayesnet::Xa2de::estimateBytes(card, raw.classNumStates, 70000) > 2 * bayesnet::TripleCounts::estimateBytes(card, raw.classNumStates, 65535));
}
TEST_CASE("The memory of this machine is known", "[XA2DE]")
{
    // At least the 64 MiB that these tests need, and less than 1 PiB
    REQUIRE(bayesnet::physicalMemory() > (size_t(64) << 20));
    REQUIRE(bayesnet::physicalMemory() < (size_t(1) << 50));
}
TEST_CASE("The engine does not fit what does not fit in its memory limit", "[XA2DE]")
{
    auto raw = RawDatasets("glass", true);
    std::vector<int> card;
    for (const auto& feature : raw.features) card.push_back(static_cast<int>(raw.states.at(feature).size()));
    const size_t needed = bayesnet::Xa2de::estimateFitBytes(card, raw.classNumStates, raw.nSamples, 4);
    bayesnet::Xa2de engine;
    // With exactly what it needs, it fits
    REQUIRE_NOTHROW(engine.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing, true, 4, needed));
    std::vector<int> instance;
    for (const auto& column : raw.Xv) instance.push_back(column[0]);
    REQUIRE_NOTHROW(engine.predict_proba(instance));
    // With a byte less, it does not, and says why
    REQUIRE_THROWS_AS(engine.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing, true, 4, needed - 1), std::runtime_error);
    REQUIRE_THROWS_WITH(engine.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing, true, 4, needed - 1),
        Catch::Matchers::ContainsSubstring("9 features") && Catch::Matchers::ContainsSubstring("214 instances") && Catch::Matchers::ContainsSubstring("MiB")
        && Catch::Matchers::ContainsSubstring("limit"));
    // And the engine is left without a model, not with the previous one
    REQUIRE_THROWS_AS(engine.predict_proba(instance), std::logic_error);
    REQUIRE(engine.bytes() == 0);
    // A model that no machine holds: 2,000 features of 50 values. Nothing is reserved
    std::vector<int> huge(2000, 50);
    const double gib = static_cast<double>(bayesnet::Xa2de::estimateBytes(huge, 2, 1000)) / (size_t(1) << 30);
    REQUIRE(gib > 100000.0);
}
TEST_CASE("XA2DE: the max_memory_gb hyperparameter", "[XA2DE]")
{
    auto raw = RawDatasets("glass", true);
    auto clf = bayesnet::XA2DE();
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto expected = clf.predict_proba(raw.Xv);
    SECTION("A limit that is enough changes nothing")
    {
        auto limited = bayesnet::XA2DE();
        limited.setHyperparameters({ { "max_memory_gb", 1.0 } });
        limited.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        REQUIRE(limited.predict_proba(raw.Xv) == expected);
    }
    SECTION("0 is the memory of the machine")
    {
        auto limited = bayesnet::XA2DE();
        limited.setHyperparameters({ { "max_memory_gb", 0 } });
        limited.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        REQUIRE(limited.predict_proba(raw.Xv) == expected);
    }
    SECTION("A limit that is not enough is an error that says what is needed")
    {
        auto limited = bayesnet::XA2DE();
        // 1e-6 GiB are 1,073 bytes
        limited.setHyperparameters({ { "max_memory_gb", 1e-6 } });
        REQUIRE_THROWS_AS(limited.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing), std::runtime_error);
        REQUIRE_THROWS_WITH(limited.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing),
            Catch::Matchers::ContainsSubstring("max_memory_gb"));
    }
    SECTION("Wrong values")
    {
        REQUIRE_THROWS_AS(clf.setHyperparameters({ { "max_memory_gb", -1 } }), std::invalid_argument);
        REQUIRE_THROWS_AS(clf.setHyperparameters({ { "max_memory_gb", "a lot" } }), std::invalid_argument);
    }
}

// By default A2DE adds up the joints of its SP2DE and normalizes once (Webb).
// XSp2de gives its posterior and not its joint, so the joint is rebuilt here
// as that posterior times the total of the joint, which is known by hand.
TEST_CASE("XA2DE with three features is the sum of the joints of its SP2DE", "[XA2DE]")
{
    // Five instances, the case computed by hand in TestAnDEOracle.cc
    std::vector<std::vector<int>> X = { {0, 0, 1, 1, 0}, {0, 1, 1, 2, 2}, {0, 0, 0, 1, 1} };
    std::vector<int> y = { 0, 0, 0, 1, 1 };
    std::vector<std::string> features = { "x0", "x1", "x2" };
    std::map<std::string, std::vector<int>> states = { {"x0", {0, 1}}, {"x1", {0, 1, 2, 3}}, {"x2", {0, 1}}, {"class", {0, 1}} };
    auto clf = bayesnet::XA2DE();
    clf.fit(X, y, features, "class", states, bayesnet::Smoothing::mEstimate());
    std::vector<std::vector<int>> test = { {0}, {1}, {0} };
    auto p = clf.predict_proba(test);
    REQUIRE(p[0][0] == Catch::Approx(521.0 / 539).margin(1e-12));
    REQUIRE(p[0][1] == Catch::Approx(18.0 / 539).margin(1e-12));
    // The joints of the three SP2DE, computed by hand: 17/128 and 1/192,
    // 85/576 and 1/192, 11/64 and 1/192. Each XSp2de gives its own, normalized
    const std::vector<std::pair<double, double>> joints = { {17.0 / 128, 1.0 / 192}, {85.0 / 576, 1.0 / 192}, {11.0 / 64, 1.0 / 192} };
    const std::vector<std::pair<int, int>> pairs = { {0, 1}, {0, 2}, {1, 2} };
    double sum0 = 0, sum1 = 0;
    for (size_t i = 0; i < pairs.size(); ++i) {
        auto sp = bayesnet::XSp2de(pairs[i].first, pairs[i].second);
        sp.fit(X, y, features, "class", states, bayesnet::Smoothing::mEstimate());
        auto posterior = sp.predict_proba(std::vector<int>{ 0, 1, 0 });
        const double total = joints[i].first + joints[i].second;
        REQUIRE(posterior[0] == Catch::Approx(joints[i].first / total).margin(1e-12));
        sum0 += posterior[0] * total;
        sum1 += posterior[1] * total;
    }
    REQUIRE(p[0][0] == Catch::Approx(sum0 / (sum0 + sum1)).margin(1e-12));
    REQUIRE(p[0][1] == Catch::Approx(sum1 / (sum0 + sum1)).margin(1e-12));
}
TEST_CASE("XA2DE: the aggregation hyperparameter", "[XA2DE]")
{
    auto raw = RawDatasets("glass", true);
    auto joint = bayesnet::XA2DE();
    joint.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto asked = bayesnet::XA2DE();
    asked.setHyperparameters({ {"aggregation", "joint"} });
    asked.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto posterior = bayesnet::XA2DE();
    posterior.setHyperparameters({ {"aggregation", "posterior"} });
    posterior.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    // "joint" is the default
    REQUIRE(joint.predict_proba(raw.Xv) == asked.predict_proba(raw.Xv));
    // and it is not the mean of the posteriors
    REQUIRE(joint.predict_proba(raw.Xv) != posterior.predict_proba(raw.Xv));
    // Both are distributions
    for (const auto& row : joint.predict_proba(raw.Xv)) {
        double total = 0;
        for (double value : row) {
            REQUIRE(std::isfinite(value));
            REQUIRE(value >= 0.0);
            total += value;
        }
        REQUIRE(total == Catch::Approx(1.0).margin(1e-12));
    }
    // It can change once fitted: nothing of the fit depends on it
    joint.setHyperparameters({ {"aggregation", "posterior"} });
    REQUIRE(joint.predict_proba(raw.Xv) == posterior.predict_proba(raw.Xv));
    joint.setHyperparameters({ {"aggregation", "joint"} });
    REQUIRE(joint.predict_proba(raw.Xv) == asked.predict_proba(raw.Xv));
    // Through the interface of tensors too
    REQUIRE(torch::equal(joint.predict(raw.Xt), asked.predict(raw.Xt)));
    // Anything else is rejected, and so is a hyperparameter it does not have
    auto clf = bayesnet::XA2DE();
    REQUIRE_THROWS_AS(clf.setHyperparameters({ {"aggregation", "mean"} }), std::invalid_argument);
    REQUIRE_THROWS_WITH(clf.setHyperparameters({ {"aggregation", "mean"} }), "Invalid aggregation value, valid values [joint, posterior]");
    REQUIRE_THROWS_AS(clf.setHyperparameters({ {"aggregation", 1} }), std::invalid_argument);
    REQUIRE_THROWS_AS(clf.setHyperparameters({ {"aggregation", nullptr} }), std::invalid_argument);
    REQUIRE_THROWS_AS(clf.setHyperparameters({ {"agregation", "joint"} }), std::invalid_argument);
}

TEST_CASE("XA2DE: the min_frequency hyperparameter", "[XA2DE]")
{
    // Three instances with x0 = 0 and two with x0 = 1; x1 = 3 is declared and
    // never seen. With the default limit, 1, the pair (0, 3) is left out and
    // the answer is that of AODE: 6/11 and 5/11 (by hand in TestAnDEOracle.cc)
    std::vector<std::vector<int>> X = { {0, 0, 1, 1, 0}, {0, 1, 1, 2, 2} };
    std::vector<int> y = { 0, 0, 0, 1, 1 };
    std::vector<std::string> features = { "x0", "x1" };
    std::map<std::string, std::vector<int>> states = { {"x0", {0, 1}}, {"x1", {0, 1, 2, 3}}, {"class", {0, 1}} };
    std::vector<std::vector<int>> unseen = { {0}, {3} };
    auto clf = bayesnet::XA2DE();
    clf.fit(X, y, features, "class", states, bayesnet::Smoothing::mEstimate());
    auto p = clf.predict_proba(unseen);
    REQUIRE(p[0][0] == Catch::Approx(6.0 / 11).margin(1e-12));
    REQUIRE(p[0][1] == Catch::Approx(5.0 / 11).margin(1e-12));
    // 1 is the default
    auto one = bayesnet::XA2DE();
    one.setHyperparameters({ {"min_frequency", 1} });
    one.fit(X, y, features, "class", states, bayesnet::Smoothing::mEstimate());
    REQUIRE(one.predict_proba(unseen) == p);
    // 0 is no limit: the SP2DE answers, and both classes get the same joint
    auto none = bayesnet::XA2DE();
    none.setHyperparameters({ {"min_frequency", 0} });
    none.fit(X, y, features, "class", states, bayesnet::Smoothing::mEstimate());
    auto q = none.predict_proba(unseen);
    REQUIRE(q[0][0] == Catch::Approx(0.5).margin(1e-12));
    // It can change once fitted
    clf.setHyperparameters({ {"min_frequency", 0} });
    REQUIRE(clf.predict_proba(unseen) == q);
    clf.setHyperparameters({ {"min_frequency", 1} });
    REQUIRE(clf.predict_proba(unseen) == p);
    // A second fit keeps it
    none.fit(X, y, features, "class", states, bayesnet::Smoothing::mEstimate());
    REQUIRE(none.predict_proba(unseen) == q);
    // On its own training data every pair has been seen: the limit of 1
    // changes nothing
    auto raw = RawDatasets("glass", true);
    auto withLimit = bayesnet::XA2DE();
    withLimit.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto without = bayesnet::XA2DE();
    without.setHyperparameters({ {"min_frequency", 0} });
    without.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(withLimit.predict_proba(raw.Xv) == without.predict_proba(raw.Xv));
    // What is not an integer, 0 or greater, is rejected
    auto bad = bayesnet::XA2DE();
    REQUIRE_THROWS_AS(bad.setHyperparameters({ {"min_frequency", -1} }), std::invalid_argument);
    REQUIRE_THROWS_AS(bad.setHyperparameters({ {"min_frequency", 1.5} }), std::invalid_argument);
    REQUIRE_THROWS_AS(bad.setHyperparameters({ {"min_frequency", "1"} }), std::invalid_argument);
    REQUIRE_THROWS_AS(bad.setHyperparameters({ {"min_frequency", true} }), std::invalid_argument);
    REQUIRE_THROWS_WITH(bad.setHyperparameters({ {"min_frequency", -1} }), "Invalid min_frequency: -1. It must be an integer, 0 or greater");
}

TEST_CASE("XA2DE: not fitted, and what it has nothing to say about", "[XA2DE]")
{
    auto raw = RawDatasets("iris", true);
    auto clf = bayesnet::XA2DE();
    // Before fitting it does not predict
    REQUIRE_THROWS_AS(clf.predict(raw.Xv), std::logic_error);
    REQUIRE_THROWS_AS(clf.predict_proba(raw.Xv), std::logic_error);
    REQUIRE_THROWS_WITH(clf.predict(raw.Xv), "Classifier has not been fitted");
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    // It is not a network: no nodes to show, no order and no tables to dump
    REQUIRE(clf.show().empty());
    REQUIRE(clf.topological_order().empty());
    REQUIRE(clf.dump_cpt().empty());
    REQUIRE(clf.graph("XA2DE").empty());
    REQUIRE(clf.getNotes().empty());
    REQUIRE(clf.getStatus() == bayesnet::NORMAL);
}
