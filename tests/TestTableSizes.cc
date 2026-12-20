// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// Sizes and positions of the tables of Xaode, XSpode and XSp2de (BayesNet#60).
// They were computed with int of 32 bits: over 2^31 - 1 cells the product
// overflowed, which is undefined behaviour and in practice a negative or
// truncated size. The tests declare features with so many states that the
// tables would have more cells than that, with a handful of instances: the
// size must come out right, and the model must say that it does not fit
// instead of reserving a wrong size.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <climits>
#include <map>
#include <numeric>
#include <string>
#include <vector>
#include "bayesnet/classifiers/XSP2DE.h"
#include "bayesnet/classifiers/XSPODE.h"
#include "bayesnet/ensembles/XA1DE.h"
#include "bayesnet/ensembles/Xaode.hpp"
#include "bayesnet/network/Smoothing.h"
#include "bayesnet/utils/Memory.h"

using Catch::Matchers::ContainsSubstring;

namespace {
    // Five instances of `features` features, each declared with `card` states
    struct Declared {
        std::vector<std::vector<int>> X;
        std::vector<int> y = { 0, 1, 0, 1, 1 };
        std::vector<std::string> features;
        std::string className = "class";
        std::map<std::string, std::vector<int>> states;
    };
    Declared declared(int features, int card)
    {
        Declared d;
        std::vector<int> values(card);
        std::iota(values.begin(), values.end(), 0);
        for (int f = 0; f < features; ++f) {
            d.features.push_back("f" + std::to_string(f));
            d.X.push_back({ 0, 1, f % 2, 1, 0 });
            d.states[d.features.back()] = values;
        }
        d.states[d.className] = { 0, 1 };
        return d;
    }
    const size_t INT_RANGE = static_cast<size_t>(INT_MAX);
}

TEST_CASE("The sizes of the tables are computed in 64 bits", "[Sizes]")
{
    // Xaode: sum over the pairs i < j of k_i k_j, times the classes
    REQUIRE(bayesnet::Xaode::tableCells({ 2, 3, 4 }, 2) == (2 * 3 + 2 * 4 + 3 * 4) * 2);
    REQUIRE(bayesnet::Xaode::tableCells({ 5 }, 3) == 0);
    // 4 features of 100,000 states and 2 classes: 6 pairs of 10^10 cells, by 2
    const size_t aode = bayesnet::Xaode::tableCells({ 100000, 100000, 100000, 100000 }, 2);
    REQUIRE(aode == 120000000000ULL);
    REQUIRE(aode > INT_RANGE);
    // isolet, the largest XA1DE of the BoostA2DE experiment, is far from it;
    // 3,000 features of 22 states are over it
    REQUIRE(bayesnet::Xaode::tableCells(std::vector<int>(3000, 22), 2) == 4354548000ULL);
    // XSpode: C + C k_s + C k_s sum of the others
    REQUIRE(bayesnet::XSpode::cellsOfSpode({ 100000, 100000, 100000 }, 2, 0) == 2L + 200000L + 2L * 100000L * 200000L);
    REQUIRE(static_cast<size_t>(bayesnet::XSpode::cellsOfSpode({ 100000, 100000, 100000 }, 2, 0)) > INT_RANGE);
    // XSp2de: C + C k_1 + C k_2 + C k_1 k_2 + C k_1 k_2 sum of the others
    REQUIRE(bayesnet::XSp2de::cellsOfSp2de({ 5000, 5000, 5000 }, 2, 0, 1) == 2L + 10000L + 10000L + 50000000L + 50000000L * 5000L);
    REQUIRE(static_cast<size_t>(bayesnet::XSp2de::cellsOfSp2de({ 5000, 5000, 5000 }, 2, 0, 1)) > INT_RANGE);
    REQUIRE(bayesnet::XSp2de::estimateFootprint({ 5000, 5000, 5000 }, 2, 0, 1) > 2ULL * 250000000000ULL * sizeof(double));
}
TEST_CASE("A model whose tables do not fit says so before reserving them", "[Sizes]")
{
    // Tables of terabytes: no machine of today has them. With the sizes in 32
    // bits these fits reserved a wrong size, or tried to
    REQUIRE(bayesnet::physicalMemory() < (size_t(1) << 40));
    SECTION("XA1DE")
    {
        auto d = declared(4, 100000);
        bayesnet::XA1DE clf;
        REQUIRE_THROWS_AS(clf.fit(d.X, d.y, d.features, d.className, d.states, bayesnet::Smoothing::additive()), std::runtime_error);
        REQUIRE_THROWS_WITH(clf.fit(d.X, d.y, d.features, d.className, d.states, bayesnet::Smoothing::additive()),
            ContainsSubstring("Xaode") && ContainsSubstring("needs 1788.14 GiB") && ContainsSubstring("physical memory"));
    }
    SECTION("XSpode")
    {
        auto d = declared(3, 100000);
        bayesnet::XSpode clf(0);
        REQUIRE_THROWS_AS(clf.fit(d.X, d.y, d.features, d.className, d.states, bayesnet::Smoothing::additive()), std::runtime_error);
        REQUIRE_THROWS_WITH(clf.fit(d.X, d.y, d.features, d.className, d.states, bayesnet::Smoothing::additive()),
            ContainsSubstring("XSpode") && ContainsSubstring("needs 596.05 GiB") && ContainsSubstring("physical memory"));
    }
    SECTION("XSp2de")
    {
        auto d = declared(3, 5000);
        bayesnet::XSp2de clf(0, 1);
        REQUIRE_THROWS_AS(clf.fit(d.X, d.y, d.features, d.className, d.states, bayesnet::Smoothing::additive()), std::runtime_error);
        REQUIRE_THROWS_WITH(clf.fit(d.X, d.y, d.features, d.className, d.states, bayesnet::Smoothing::additive()),
            ContainsSubstring("XSp2de") && ContainsSubstring("needs 3725.29 GiB") && ContainsSubstring("physical memory"));
    }
}
TEST_CASE("Declared states that the data does not reach do not change the answer", "[Sizes]")
{
    // The tables are larger and laid out with other offsets; with no smoothing
    // the cells that no instance reaches add nothing, so the model answers the
    // same on the values it has seen
    // 60 states: the SP2DE holds 2 children of 60^3 cells per class, a few MiB
    auto small = declared(4, 2), large = declared(4, 60);
    SECTION("XA1DE")
    {
        bayesnet::XA1DE a, b;
        a.setHyperparameters({ {"min_frequency", 0} });
        b.setHyperparameters({ {"min_frequency", 0} });
        a.fit(small.X, small.y, small.features, small.className, small.states, bayesnet::Smoothing::none());
        b.fit(large.X, large.y, large.features, large.className, large.states, bayesnet::Smoothing::none());
        REQUIRE(a.predict_proba(small.X) == b.predict_proba(large.X));
    }
    SECTION("XSpode")
    {
        bayesnet::XSpode a(1), b(1);
        a.fit(small.X, small.y, small.features, small.className, small.states, bayesnet::Smoothing::none());
        b.fit(large.X, large.y, large.features, large.className, large.states, bayesnet::Smoothing::none());
        REQUIRE(a.predict_proba(small.X) == b.predict_proba(large.X));
    }
    SECTION("XSp2de")
    {
        bayesnet::XSp2de a(1, 3), b(1, 3);
        a.fit(small.X, small.y, small.features, small.className, small.states, bayesnet::Smoothing::none());
        b.fit(large.X, large.y, large.features, large.className, large.states, bayesnet::Smoothing::none());
        REQUIRE(a.predict_proba(small.X) == b.predict_proba(large.X));
    }
}
