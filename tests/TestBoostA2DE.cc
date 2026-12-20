// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2024 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#include <type_traits>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/generators/catch_generators.hpp>
#include "bayesnet/utils/BayesMetrics.h"
#include "bayesnet/ensembles/BoostA2DE.h"

// Test helper that exposes the protected ensemble internals needed to verify
// the behaviour of the "weightless" hyperparameter.
class TestBoostA2DE : public bayesnet::BoostA2DE {
public:
    TestBoostA2DE() : bayesnet::BoostA2DE() {}
    const std::vector<double>& get_significances() const { return significanceModels; }
    unsigned get_n_models() const { return n_models; }
};
#include "TestUtils.h"


TEST_CASE("Build basic model", "[BoostA2DE]")
{
    auto raw = RawDatasets("diabetes", true);
    auto clf = bayesnet::BoostA2DE();
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 27);
    REQUIRE(clf.getNumberOfEdges() == 54);
    REQUIRE(clf.getNotes().size() == 3);
    REQUIRE(clf.getNotes()[0] == "Convergence threshold reached & 15 models eliminated");
    REQUIRE(clf.getNotes()[1] == "Pairs not used in train: 10");
    REQUIRE(clf.getNotes()[2] == "Number of models: 3");
    auto score = clf.score(raw.Xv, raw.yv);
    REQUIRE(score == Catch::Approx(0.90234375).epsilon(raw.epsilon));
}
TEST_CASE("Feature_select IWSS", "[BoostA2DE]")
{
    auto raw = RawDatasets("glass", true);
    auto clf = bayesnet::BoostA2DE();
    clf.setHyperparameters({ {"select_features", "IWSS"}, {"threshold", 0.5 } });
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 360);
    REQUIRE(clf.getNumberOfEdges() == 756);
    REQUIRE(clf.getNotes().size() == 2);
    REQUIRE(clf.getNotes()[0] == "Used features in initialization: 9 of 9 with IWSS");
    REQUIRE(clf.getNotes()[1] == "Number of models: 36");
}
TEST_CASE("Feature_select FCBF", "[BoostA2DE]")
{
    auto raw = RawDatasets("glass", true);
    auto clf = bayesnet::BoostA2DE();
    clf.setHyperparameters({ {"select_features", "FCBF"}, {"threshold", 1e-7 } });
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 160);
    REQUIRE(clf.getNumberOfEdges() == 336);
    REQUIRE(clf.getNotes().size() == 2);
    REQUIRE(clf.getNotes()[0] == "Used features in initialization: 5 of 9 with FCBF");
    REQUIRE(clf.getNotes()[1] == "Number of models: 16");
}
TEST_CASE("Test used features in train note and score", "[BoostA2DE]")
{
    auto raw = RawDatasets("diabetes", true);
    auto clf = bayesnet::BoostA2DE(true);
    clf.setHyperparameters({
        {"order", "asc"},
        {"convergence", true},
        {"select_features","CFS"},
        });
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 252);
    REQUIRE(clf.getNumberOfEdges() == 504);
    REQUIRE(clf.getNotes().size() == 2);
    REQUIRE(clf.getNotes()[0] == "Used features in initialization: 8 of 8 with CFS");
    REQUIRE(clf.getNotes()[1] == "Number of models: 28");
    auto score = clf.score(raw.Xv, raw.yv);
    auto scoret = clf.score(raw.Xt, raw.yt);
    REQUIRE(score == Catch::Approx(0.875f).epsilon(raw.epsilon));
    REQUIRE(scoret == Catch::Approx(0.875f).epsilon(raw.epsilon));
}
TEST_CASE("Voting vs proba", "[BoostA2DE]")
{
    auto raw = RawDatasets("iris", true);
    auto clf = bayesnet::BoostA2DE(false);
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto score_proba = clf.score(raw.Xv, raw.yv);
    auto pred_proba = clf.predict_proba(raw.Xv);
    clf.setHyperparameters({
        {"predict_voting",true},
        });
    auto score_voting = clf.score(raw.Xv, raw.yv);
    auto pred_voting = clf.predict_proba(raw.Xv);
    REQUIRE(score_proba == Catch::Approx(0.959999979).epsilon(raw.epsilon));
    REQUIRE(score_voting == Catch::Approx(0.959999979).epsilon(raw.epsilon));
    REQUIRE(pred_voting[83][2] == Catch::Approx(0.575567067).epsilon(raw.epsilon));
    REQUIRE(pred_proba[83][2] == Catch::Approx(0.377594117).epsilon(raw.epsilon));
    REQUIRE(clf.dump_cpt().size() == 21954);
    REQUIRE(clf.topological_order() == std::vector<std::string>());
}
TEST_CASE("Order asc, desc & random", "[BoostA2DE]")
{
    auto raw = RawDatasets("glass", true);
    std::map<std::string, double> scores{
        {"asc", 0.855140209f }, { "desc", 0.82710278f }, { "rand", 0.855140209f }
    };
    for (const std::string& order : { "asc", "desc", "rand" }) {
        auto clf = bayesnet::BoostA2DE();
        nlohmann::json hyperparameters = {
            {"order", order},
            {"bisection", false},
            {"maxTolerance", 1},
            {"convergence", false},
            };
        // order = "rand" needs a seed
        if (order == "rand") hyperparameters["seed"] = 1;
        clf.setHyperparameters(hyperparameters);
        clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        auto score = clf.score(raw.Xv, raw.yv);
        auto scoret = clf.score(raw.Xt, raw.yt);
        INFO("BoostA2DE order: " + order);
        REQUIRE(score == Catch::Approx(scores[order]).epsilon(raw.epsilon));
        REQUIRE(scoret == Catch::Approx(scores[order]).epsilon(raw.epsilon));
    }
}
TEST_CASE("Oddities2", "[BoostA2DE]")
{
    auto clf = bayesnet::BoostA2DE();
    auto raw = RawDatasets("iris", true);
    auto bad_hyper = nlohmann::json{
        { { "order", "duck" } },
        { { "select_features", "duck" } },
        { { "maxTolerance", 0 } },
        { { "maxTolerance", 7 } },
    };
    for (const auto& hyper : bad_hyper.items()) {
        INFO("BoostA2DE hyper: " + hyper.value().dump());
        REQUIRE_THROWS_AS(clf.setHyperparameters(hyper.value()), std::invalid_argument);
    }
    REQUIRE_THROWS_AS(clf.setHyperparameters({ {"maxTolerance", 0 } }), std::invalid_argument);
    auto bad_hyper_fit = nlohmann::json{
        { { "select_features","IWSS" }, { "threshold", -0.01 } },
        { { "select_features","IWSS" }, { "threshold", 0.51 } },
        { { "select_features","FCBF" }, { "threshold", 1e-8 } },
        { { "select_features","FCBF" }, { "threshold", 1.01 } },
    };
    for (const auto& hyper : bad_hyper_fit.items()) {
        INFO("BoostA2DE hyper: " + hyper.value().dump());
        clf.setHyperparameters(hyper.value());
        REQUIRE_THROWS_AS(clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing), std::invalid_argument);
    }
}
TEST_CASE("No features selected", "[BoostA2DE]")
{
    // Check that the note "No features selected in initialization" is added
    //
    auto raw = RawDatasets("iris", true);
    auto clf = bayesnet::BoostA2DE();
    clf.setHyperparameters({ {"select_features","FCBF"}, {"threshold", 1 } });
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNotes().size() == 1);
    REQUIRE(clf.getNotes()[0] == "No features selected in initialization");
}
TEST_CASE("Bisection Best", "[BoostA2DE]")
{
    auto clf = bayesnet::BoostA2DE();
    auto raw = RawDatasets("kdd_JapaneseVowels", true, 1200, true, false);
    clf.setHyperparameters({
        {"bisection", true},
        {"maxTolerance", 3},
        {"convergence", true},
        {"block_update", false},
        {"convergence_best", true},
        });
    clf.fit(raw.X_train, raw.y_train, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 405);
    REQUIRE(clf.getNumberOfEdges() == 972);
    REQUIRE(clf.getNotes().size() == 3);
    REQUIRE(clf.getNotes().at(0) == "Convergence threshold reached & 15 models eliminated");
    REQUIRE(clf.getNotes().at(1) == "Pairs not used in train: 49");
    REQUIRE(clf.getNotes().at(2) == "Number of models: 27");
    auto score = clf.score(raw.X_test, raw.y_test);
    auto scoret = clf.score(raw.X_test, raw.y_test);
    REQUIRE(score == Catch::Approx(0.991666675f).epsilon(raw.epsilon));
    REQUIRE(scoret == Catch::Approx(0.991666675f).epsilon(raw.epsilon));
}
TEST_CASE("Block Update", "[BoostA2DE]")
{
    auto clf = bayesnet::BoostA2DE();
    auto raw = RawDatasets("spambase", true, 500);
    clf.setHyperparameters({
        {"bisection", true},
        {"block_update", true},
        {"maxTolerance", 3},
        {"convergence", true},
        });
    clf.fit(raw.X_train, raw.y_train, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 58);
    REQUIRE(clf.getNumberOfEdges() == 165);
    REQUIRE(clf.getNotes().size() == 3);
    REQUIRE(clf.getNotes()[0] == "Convergence threshold reached & 15 models eliminated");
    REQUIRE(clf.getNotes()[1] == "Pairs not used in train: 1580");
    REQUIRE(clf.getNotes()[2] == "Number of models: 1");
    auto score = clf.score(raw.X_test, raw.y_test);
    auto scoret = clf.score(raw.X_test, raw.y_test);
    REQUIRE(score == Catch::Approx(1.0f).epsilon(raw.epsilon));
    REQUIRE(scoret == Catch::Approx(1.0f).epsilon(raw.epsilon));
    //
    // std::cout << "Number of nodes " << clf.getNumberOfNodes() << std::endl;
    // std::cout << "Number of edges " << clf.getNumberOfEdges() << std::endl;
    // std::cout << "Notes size " << clf.getNotes().size() << std::endl;
    // for (auto note : clf.getNotes()) {
    //     std::cout << note << std::endl;
    // }
    // std::cout << "Score " << score << std::endl;
}
TEST_CASE("Test graph b2a2de", "[BoostA2DE]")
{
    auto raw = RawDatasets("iris", true);
    auto clf = bayesnet::BoostA2DE();
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto graph = clf.graph();
    REQUIRE(graph.size() == 78);
    REQUIRE(graph[0] == "digraph BayesNet {\nlabel=<BayesNet BoostA2DE_0>\nfontsize=30\nfontcolor=blue\nlabelloc=t\nlayout=circo\n");
    REQUIRE(graph[1] == "\"class\" [shape=circle, fontcolor=red, fillcolor=lightblue, style=filled ] \n");
}
TEST_CASE("Weightless all SP2DE significances are 1.0", "[BoostA2DE]")
{
    auto raw = RawDatasets("iris", true);
    for (const auto& extra : std::vector<nlohmann::json>{ {}, { {"select_features", "CFS"} },
                                                           { {"bisection", true}, {"block_update", true} } }) {
        nlohmann::json hyper = extra;
        hyper["weightless"] = true;
        TestBoostA2DE clf;
        clf.setHyperparameters(hyper);
        clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        auto significances = clf.get_significances();
        INFO("hyperparameters: " << extra.dump());
        REQUIRE(significances.size() == clf.get_n_models());
        REQUIRE(significances.size() > 0);
        for (const auto& significance : significances) {
            REQUIRE(significance == Catch::Approx(1.0).epsilon(raw.epsilon));
        }
    }
    // Sanity counter-test: weighted significances are not all 1.0.
    TestBoostA2DE weighted;
    weighted.setHyperparameters({ {"weightless", false}, {"convergence", false} });
    weighted.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto significances = weighted.get_significances();
    REQUIRE(std::any_of(significances.begin(), significances.end(),
        [&](double s) { return s != Catch::Approx(1.0).epsilon(raw.epsilon); }));
}
