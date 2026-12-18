// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2024 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <stdexcept>
#include "bayesnet/classifiers/XSPODE.h"
#include "TestUtils.h"
#include <algorithm>

// Cardinalities as the X engines derive them from the data (max value + 1),
// features first and the class apart, to compute the expected number of cells.
static std::pair<std::vector<int>, int> cardinalities(const RawDatasets& raw)
{
    std::vector<int> k;
    for (const auto& column : raw.Xv) k.push_back(*std::max_element(column.begin(), column.end()) + 1);
    return { k, *std::max_element(raw.yv.begin(), raw.yv.end()) + 1 };
}

TEST_CASE("fit vector test", "[XSPODE]") {
  auto raw = RawDatasets("iris", true);
  auto scores = std::vector<float>({1.0f, 1.0f, 1.0f, 1.0f});
  for (int i = 0; i < 4; ++i) {
    auto clf = bayesnet::XSpode(i);
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states,
            raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 5);
    REQUIRE(clf.getNumberOfEdges() == 9);
    REQUIRE(clf.getNotes().size() == 0);
    REQUIRE(clf.score(raw.X_test, raw.y_test) == Catch::Approx(scores.at(i)));
  }
}
TEST_CASE("fit dataset test", "[XSPODE]") {
  auto raw = RawDatasets("iris", true);
  auto scores = std::vector<float>({1.0f, 1.0f, 1.0f, 1.0f});
  for (int i = 0; i < 4; ++i) {
    auto clf = bayesnet::XSpode(i);
    clf.fit(raw.dataset, raw.features, raw.className, raw.states,
            raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 5);
    REQUIRE(clf.getNumberOfEdges() == 9);
    REQUIRE(clf.getNotes().size() == 0);
    REQUIRE(clf.score(raw.X_test, raw.y_test) == Catch::Approx(scores.at(i)));
  }
}
TEST_CASE("tensors dataset predict & predict_proba", "[XSPODE]") {
  auto raw = RawDatasets("iris", true);
  auto scores = std::vector<float>({1.0f, 1.0f, 1.0f, 1.0f});
  auto probs_expected = std::vector<std::vector<float>>({ 
      {0.999017, 0.000306908, 0.000676449}, 
      {0.99831, 0.00119304, 0.000497099}, 
      {0.998432, 0.00078416, 0.00078416}, 
      {0.998801, 0.000599438, 0.000599438}
  });
  for (int i = 0; i < 4; ++i) {
    auto clf = bayesnet::XSpode(i);
    clf.fit(raw.Xt, raw.yt, raw.features, raw.className, raw.states,
            raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 5);
    REQUIRE(clf.getNumberOfEdges() == 9);
    REQUIRE(clf.getNotes().size() == 0);
    REQUIRE(clf.score(raw.X_test, raw.y_test) == Catch::Approx(scores.at(i)));
    // Get the first 4 lines of X_test to do predict_proba
    auto X_reduced = raw.X_test.slice(1, 0, 4);
    auto proba = clf.predict_proba(X_reduced);
    for (int p = 0; p < 3; ++p) {
      REQUIRE(proba[0][p].item<double>() == Catch::Approx(probs_expected.at(i).at(p)));
    }
  }
}

TEST_CASE("mfeat-factors dataset test", "[XSPODE]") {
  auto raw = RawDatasets("mfeat-factors", true);
  auto scores = std::vector<float>({0.99, 0.9825, 0.9825, 0.99});
  for (int i = 0; i < 4; ++i) {
    auto clf = bayesnet::XSpode(i);
    clf.fit(raw.Xt, raw.yt, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfNodes() == 217);
    REQUIRE(clf.getNumberOfEdges() == 433);
    REQUIRE(clf.getNotes().size() == 0);
    auto [k, C] = cardinalities(raw);
    REQUIRE(clf.getNumberOfStates() == bayesnet::XSpode::cellsOfSpode(k, C, i));
    REQUIRE(clf.score(raw.X_test, raw.y_test) == Catch::Approx(scores.at(i)));
  }
}
TEST_CASE("Laplace predict", "[XSPODE]") {
  auto raw = RawDatasets("iris", true);
  auto scores = std::vector<float>({1.0f, 0.966666639, 1.0f, 0.966666639});
  for (int i = 0; i < 4; ++i) {
    auto clf = bayesnet::XSpode(0);
    clf.setHyperparameters({ {"parent", i} });
    clf.fit(raw.Xt, raw.yt, raw.features, raw.className, raw.states, bayesnet::Smoothing::additive(raw.nSamples));
    REQUIRE(clf.getNumberOfNodes() == 5);
    REQUIRE(clf.getNumberOfEdges() == 9);
    REQUIRE(clf.getNotes().size() == 0);
    auto [k, C] = cardinalities(raw);
    REQUIRE(clf.getNumberOfStates() == bayesnet::XSpode::cellsOfSpode(k, C, i));
    REQUIRE(clf.getNFeatures() == 4);
    REQUIRE(clf.score(raw.X_test, raw.y_test) == Catch::Approx(scores.at(i)));
  }
}
TEST_CASE("Not fitted model predict", "[XSPODE]")
{
    auto raw = RawDatasets("iris", true);
    auto clf = bayesnet::XSpode(0);
    REQUIRE_THROWS_AS(clf.predict(std::vector<int>({1,2,3})), std::logic_error);
}
TEST_CASE("Test instance predict", "[XSPODE]")
{
    auto raw = RawDatasets("iris", true);
    auto clf = bayesnet::XSpode(0);
    clf.fit(raw.Xt, raw.yt, raw.features, raw.className, raw.states, bayesnet::Smoothing::additive());
    // {1,2,3,4} lies outside the states of iris (petalwidth has 3): it used to be
    // read out of range and is now rejected (BayesNet#47).
    REQUIRE_THROWS_AS(clf.predict(std::vector<int>({1,2,3,4})), std::out_of_range);
    REQUIRE(clf.predict(std::vector<int>({1,2,2,2})) == 2);
    REQUIRE(clf.score(raw.Xv, raw.yv) == Catch::Approx(0.973333359f));
    // The m-estimate with m = N, as many pseudo instances as the dataset has.
    // It was the CESTNIK of 1.5.1 while the root was P(c) P(x_sp | c); since
    // 2.0.0 the root is the joint P(c, x_sp) and the answers are others.
    clf.fit(raw.Xt, raw.yt, raw.features, raw.className, raw.states, bayesnet::Smoothing::mEstimate(raw.nSamples));
    REQUIRE(clf.predict(std::vector<int>({1,2,2,2})) == 1);
    REQUIRE(clf.score(raw.Xv, raw.yv) == Catch::Approx(0.946666658f));
}
TEST_CASE("Test to_string and fitx", "[XSPODE]")
{
  auto raw = RawDatasets("iris", true);
  auto clf = bayesnet::XSpode(0);
  auto weights = torch::full({raw.Xt.size(1)}, 1.0 / raw.Xt.size(1), torch::kFloat64);
  clf.fitx(raw.Xt, raw.yt, weights, bayesnet::Smoothing::additive());
  REQUIRE(clf.getNumberOfNodes() == 5);
  REQUIRE(clf.getNumberOfEdges() == 9);
  REQUIRE(clf.getNotes().size() == 0);
  REQUIRE(clf.getNumberOfStates() == 129); // iris, superparent 0: 3 + 3*3 + 3*3*13 cells
  REQUIRE(clf.getNFeatures() == 4);
  REQUIRE(clf.score(raw.X_test, raw.y_test) == Catch::Approx(1.0f));
  REQUIRE(clf.to_string().size() == 1966);
  REQUIRE(clf.graph("Not yet implemented") == std::vector<std::string>({"Not yet implemented"}));
}
TEST_CASE("Number of states is the number of probability cells", "[XSPODE]") {
  // The formula: C + C k_sp + C k_sp sum_{l != sp} k_l, with C the class
  // cardinality and k the feature cardinalities derived from the data.
  auto raw = RawDatasets("iris", true);
  auto [k, C] = cardinalities(raw);
  for (int sp = 0; sp < 4; ++sp) {
    long children = 0;
    for (int f = 0; f < 4; ++f) if (f != sp) children += k[f];
    long expected = C + C * k[sp] + C * k[sp] * children;
    REQUIRE(bayesnet::XSpode::cellsOfSpode(k, C, sp) == expected);
    auto clf = bayesnet::XSpode(sp);
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    REQUIRE(clf.getNumberOfStates() == expected);
  }
}
