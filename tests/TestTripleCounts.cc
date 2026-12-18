// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

// The counts of the A2DE engine: N(x_i, x_j, x_k, c) kept once per triple of
// features i < j < k, as integers of 16 or 32 bits. They are compared with the
// counts made the slow way, instance by instance, in maps.

#include <array>
#include <map>
#include <numeric>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "TestUtils.h"
#include "bayesnet/ensembles/TripleCounts.hpp"

using bayesnet::TripleCounts;

namespace {
    std::vector<int> cardinalities(const RawDatasets& raw)
    {
        std::vector<int> result;
        for (const auto& feature : raw.features) result.push_back(static_cast<int>(raw.states.at(feature).size()));
        return result;
    }
    // m instances of n features, all with the same values
    std::vector<std::vector<int>> constant(int n, int m, int value)
    {
        return std::vector<std::vector<int>>(n, std::vector<int>(m, value));
    }
}

TEST_CASE("Triple counts are the counts made instance by instance", "[Counts]")
{
    std::string dataset = GENERATE("iris", "glass", "ecoli", "diabetes");
    auto raw = RawDatasets(dataset, true);
    const auto card = cardinalities(raw);
    const int n = static_cast<int>(card.size()), C = raw.classNumStates, m = raw.nSamples;
    TripleCounts counts;
    counts.fit(raw.Xv, raw.yv, card, C);
    REQUIRE(counts.numFeatures() == n);
    REQUIRE(counts.numClasses() == C);
    REQUIRE(counts.numInstances() == m);
    REQUIRE(counts.bits() == 16);
    // The slow way
    std::map<int, long> byClass;
    std::map<std::array<int, 5>, long> byPair;
    std::map<std::array<int, 7>, long> byTriple;
    for (int t = 0; t < m; ++t) {
        const int c = raw.yv[t];
        byClass[c]++;
        for (int j = 1; j < n; ++j) {
            for (int i = 0; i < j; ++i) {
                byPair[{ i, j, raw.Xv[i][t], raw.Xv[j][t], c }]++;
                for (int k = j + 1; k < n; ++k) {
                    byTriple[{ i, j, k, raw.Xv[i][t], raw.Xv[j][t], raw.Xv[k][t], c }]++;
                }
            }
        }
    }
    auto get = [](const auto& counts, const auto& key) {
        auto it = counts.find(key);
        return it == counts.end() ? 0L : it->second;
    };
    for (int c = 0; c < C; ++c) REQUIRE(counts.classCount(c) == get(byClass, c));
    long cells = 0, total = 0;
    for (int j = 1; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            long pairTotal = 0;
            for (int vi = 0; vi < card[i]; ++vi) {
                for (int vj = 0; vj < card[j]; ++vj) {
                    for (int c = 0; c < C; ++c) {
                        const long expected = get(byPair, std::array<int, 5>{ i, j, vi, vj, c });
                        // In any order of the features
                        if (counts.pair(i, j, vi, vj, c) != expected || counts.pair(j, i, vj, vi, c) != expected) {
                            FAIL("pair " << i << "," << j << " values " << vi << "," << vj << " class " << c);
                        }
                        pairTotal += expected;
                    }
                }
            }
            REQUIRE(pairTotal == m);
            for (int k = j + 1; k < n; ++k) {
                long tripleTotal = 0;
                for (int vi = 0; vi < card[i]; ++vi) {
                    for (int vj = 0; vj < card[j]; ++vj) {
                        for (int vk = 0; vk < card[k]; ++vk) {
                            for (int c = 0; c < C; ++c) {
                                const long expected = get(byTriple, std::array<int, 7>{ i, j, k, vi, vj, vk, c });
                                const bool same = counts.triple(i, j, k, vi, vj, vk, c) == expected && counts.triple(k, i, j, vk, vi, vj, c) == expected
                                    && counts.triple(j, k, i, vj, vk, vi, c) == expected && counts.triple(k, j, i, vk, vj, vi, c) == expected;
                                if (!same) {
                                    FAIL("triple " << i << "," << j << "," << k << " values " << vi << "," << vj << "," << vk << " class " << c);
                                }
                                tripleTotal += expected;
                                ++cells;
                            }
                        }
                    }
                }
                REQUIRE(tripleTotal == m);
                total += tripleTotal;
            }
        }
    }
    // Every instance is counted once in every triple
    const long triples = static_cast<long>(n) * (n - 1) * (n - 2) / 6;
    REQUIRE(total == triples * m);
    REQUIRE(counts.tripleCells() == static_cast<size_t>(cells));
    // 16 bits per cell, and the estimate made before reserving is exact
    REQUIRE(counts.bytes() == (counts.pairCells() + counts.tripleCells()) * 2);
    REQUIRE(counts.bytes() == TripleCounts::estimateBytes(card, C, m));
    // Xaode2de keeps every triple three times, and the pairs once, as doubles:
    // 12 times the memory of the triples, which are nearly all of it
    const size_t xaode2de = (counts.tripleCells() * 3 + counts.pairCells()) * sizeof(double);
    INFO("bytes " << counts.bytes() << " against " << xaode2de << " of Xaode2de");
    REQUIRE(counts.bytes() * 4 <= xaode2de);
    if (n >= 7) REQUIRE(counts.bytes() * 10 <= xaode2de);
}
TEST_CASE("Triple counts: 16 bits up to 65535 instances and 32 from there", "[Counts]")
{
    // Three binary features and every instance in the same cell, which gets
    // the largest count there can be: the number of instances
    const int m = GENERATE(65534, 65535, 65536, 70000);
    auto X = constant(3, m, 1);
    std::vector<int> y(m, 0);
    y[0] = 1; // one instance of the other class
    TripleCounts counts;
    counts.fit(X, y, { 2, 2, 2 }, 2);
    INFO("instances " << m);
    REQUIRE(counts.bits() == (m <= 65535 ? 16 : 32));
    REQUIRE(counts.numInstances() == m);
    REQUIRE(counts.classCount(0) == m - 1);
    REQUIRE(counts.classCount(1) == 1);
    REQUIRE(counts.triple(0, 1, 2, 1, 1, 1, 0) == m - 1);
    REQUIRE(counts.triple(0, 1, 2, 1, 1, 1, 1) == 1);
    REQUIRE(counts.triple(0, 1, 2, 0, 1, 1, 0) == 0);
    for (int j = 1; j < 3; ++j) {
        for (int i = 0; i < j; ++i) {
            REQUIRE(counts.pair(i, j, 1, 1, 0) == m - 1);
            REQUIRE(counts.pair(i, j, 1, 0, 0) == 0);
        }
    }
    // With a single class the cell holds every instance: 65535 is the last
    // count that fits in 16 bits
    std::vector<int> one(m, 0);
    counts.fit(X, one, { 2, 2, 2 }, 1);
    REQUIRE(counts.triple(0, 1, 2, 1, 1, 1, 0) == m);
    REQUIRE(counts.pair(0, 2, 1, 1, 0) == m);
    REQUIRE(TripleCounts::estimateBytes({ 2, 2, 2 }, 1, m) == counts.bytes());
}
TEST_CASE("Triple counts: few features, refit and wrong data", "[Counts]")
{
    TripleCounts counts;
    SECTION("Two features have a pair and no triple; one has neither")
    {
        std::vector<std::vector<int>> X = { { 0, 1, 1, 0 }, { 2, 2, 0, 1 } };
        std::vector<int> y = { 0, 1, 1, 0 };
        counts.fit(X, y, { 2, 3 }, 2);
        REQUIRE(counts.tripleCells() == 0);
        REQUIRE(counts.pair(0, 1, 1, 2, 1) == 1);
        REQUIRE(counts.pair(0, 1, 0, 2, 0) == 1);
        REQUIRE(counts.pair(0, 1, 0, 0, 0) == 0);
        std::vector<std::vector<int>> single = { { 0, 1, 1, 0 } };
        counts.fit(single, y, { 2 }, 2);
        REQUIRE(counts.tripleCells() == 0);
        REQUIRE(counts.pairCells() == 0);
        REQUIRE(counts.classCount(0) == 2);
    }
    SECTION("A second fit forgets the first one")
    {
        auto raw = RawDatasets("glass", true);
        counts.fit(raw.Xv, raw.yv, cardinalities(raw), raw.classNumStates);
        auto X = constant(3, 10, 0);
        std::vector<int> y(10, 0);
        counts.fit(X, y, { 2, 2, 2 }, 2);
        REQUIRE(counts.numFeatures() == 3);
        REQUIRE(counts.numInstances() == 10);
        REQUIRE(counts.triple(0, 1, 2, 0, 0, 0, 0) == 10);
        REQUIRE(counts.pair(1, 2, 0, 0, 0) == 10);
        REQUIRE(counts.classCount(0) == 10);
    }
    SECTION("Wrong data")
    {
        auto X = constant(3, 4, 0);
        std::vector<int> y(4, 0);
        // A value or a class out of its declared range, sizes that do not match
        X[1][2] = 2;
        REQUIRE_THROWS_AS(counts.fit(X, y, { 2, 2, 2 }, 2), std::out_of_range);
        X[1][2] = -1;
        REQUIRE_THROWS_AS(counts.fit(X, y, { 2, 2, 2 }, 2), std::out_of_range);
        X[1][2] = 0;
        y[3] = 2;
        REQUIRE_THROWS_AS(counts.fit(X, y, { 2, 2, 2 }, 2), std::out_of_range);
        y[3] = 0;
        REQUIRE_THROWS_AS(counts.fit(X, y, { 2, 2 }, 2), std::invalid_argument);
        REQUIRE_THROWS_AS(counts.fit(X, y, { 2, 0, 2 }, 2), std::invalid_argument);
        y.pop_back();
        REQUIRE_THROWS_AS(counts.fit(X, y, { 2, 2, 2 }, 2), std::invalid_argument);
        // The same feature twice is not a pair or a triple
        y.push_back(0);
        counts.fit(X, y, { 2, 2, 2 }, 2);
        REQUIRE_THROWS_AS(counts.pair(1, 1, 0, 0, 0), std::invalid_argument);
        REQUIRE_THROWS_AS(counts.triple(0, 1, 1, 0, 0, 0, 0), std::invalid_argument);
    }
}
