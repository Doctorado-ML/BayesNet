// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************

// The loop in threads of the library (bayesnet/utils/Parallel.h), and what
// it is for: an exception thrown while a model predicts in threads reaches the
// caller instead of ending the process (BayesNet#62).

#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "bayesnet/classifiers/TAN.h"
#include "bayesnet/classifiers/XSPODE.h"
#include "bayesnet/classifiers/XSP2DE.h"
#include "bayesnet/ensembles/XA1DE.h"
#include "bayesnet/ensembles/XA2DE.h"
#include "bayesnet/ensembles/XBAODE.h"
#include "bayesnet/ensembles/XBA2DE.h"
#include "bayesnet/utils/CountingSemaphore.h"
#include "bayesnet/utils/Parallel.h"
#include "TestUtils.h"

namespace {
    void requireEverySlot()
    {
        auto& semaphore = CountingSemaphore::getInstance();
        REQUIRE(semaphore.getCount() == semaphore.getMaxCount());
    }
}

TEST_CASE("The loop in threads goes once through every index", "[Threads]")
{
    const size_t n = GENERATE(0, 1, 7, 150, 1000);
    const size_t chunk = GENERATE(0, 1, 7, 150, 5000);
    std::vector<std::atomic<int>> seen(n);
    std::atomic<size_t> calls{ 0 };
    bayesnet::parallelChunks(n, chunk, "Test", [&](size_t begin, size_t end) {
        calls++;
        for (size_t i = begin; i < end; ++i) seen[i]++;
        });
    for (size_t i = 0; i < n; ++i) REQUIRE(seen[i] == 1);
    // A chunk of 0 is a chunk of 1
    const size_t size = chunk == 0 ? 1 : chunk;
    REQUIRE(calls == (n + size - 1) / size);
    requireEverySlot();
}
TEST_CASE("An exception inside the loop in threads reaches the caller", "[Threads]")
{
    const size_t n = 1000;
    std::atomic<size_t> done{ 0 };
    auto body = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            if (i == 500) throw std::out_of_range("index 500");
            done++;
        }
        };
    REQUIRE_THROWS_AS(bayesnet::parallelChunks(n, 10, "Test", body), std::out_of_range);
    requireEverySlot();
    REQUIRE_THROWS_WITH(bayesnet::parallelChunks(n, 10, "Test", body), "index 500");
    requireEverySlot();
    // Every chunk throws: one of the exceptions comes out, and only one
    REQUIRE_THROWS_AS(bayesnet::parallelChunks(n, 1, "Test", [](size_t, size_t) { throw std::runtime_error("all of them"); }), std::runtime_error);
    requireEverySlot();
    // Something that is not a std::exception
    REQUIRE_THROWS_AS(bayesnet::parallelChunks(n, 1, "Test", [](size_t begin, size_t) { if (begin == 3) throw 42; }), int);
    requireEverySlot();
    // And the loop works as before afterwards
    done = 0;
    bayesnet::parallelChunks(n, 10, "Test", [&](size_t begin, size_t end) { done += end - begin; });
    REQUIRE(done == n);
}
TEST_CASE("A value out of range while predicting in threads is an exception for the caller", "[Threads]")
{
    // The value has no cell in the tables: the engines throw std::out_of_range
    // from inside the thread that predicts that instance. It ended the process.
    auto raw = RawDatasets("glass", true);
    std::unique_ptr<bayesnet::BaseClassifier> clf;
    SECTION("XA1DE") { clf = std::make_unique<bayesnet::XA1DE>(); }
    SECTION("XA2DE") { clf = std::make_unique<bayesnet::XA2DE>(); }
    SECTION("XSpode") { clf = std::make_unique<bayesnet::XSpode>(0); }
    SECTION("XSp2de") { clf = std::make_unique<bayesnet::XSp2de>(0, 1); }
    SECTION("XBAODE") { clf = std::make_unique<bayesnet::XBAODE>(); }
    SECTION("XBA2DE") { clf = std::make_unique<bayesnet::XBA2DE>(); }
    clf->fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto expected = clf->predict_proba(raw.Xv);
    auto bad = raw.Xv;
    bad[2][raw.nSamples / 2] = 1000;
    REQUIRE_THROWS_AS(clf->predict_proba(bad), std::out_of_range);
    REQUIRE_THROWS_WITH(clf->predict_proba(bad), Catch::Matchers::ContainsSubstring("1000"));
    REQUIRE_THROWS_AS(clf->predict(bad), std::out_of_range);
    REQUIRE_THROWS_AS(clf->score(bad, raw.yv), std::out_of_range);
    requireEverySlot();
    // The model is as it was
    REQUIRE(clf->predict_proba(raw.Xv) == expected);
}
TEST_CASE("A value out of range in a network model is an exception for the caller", "[Threads]")
{
    auto raw = RawDatasets("iris", true);
    bayesnet::TAN clf;
    clf.fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
    auto expected = clf.predict_proba(raw.Xv);
    auto bad = raw.Xv;
    bad[2][raw.nSamples / 2] = 1000;
    REQUIRE_THROWS(clf.predict_proba(bad));
    REQUIRE_THROWS(clf.predict(bad));
    requireEverySlot();
    REQUIRE(clf.predict_proba(raw.Xv) == expected);
}
