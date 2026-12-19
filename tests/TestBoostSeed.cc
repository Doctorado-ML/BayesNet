// ***************************************************************
// SPDX-FileCopyrightText: Copyright 2026 Ricardo Montañana Gómez
// SPDX-FileType: SOURCE
// SPDX-License-Identifier: MIT
// ***************************************************************
// The seed of order = "rand" in the four boosting ensembles (step 6.2 of the
// 2.0.0 development). The order is shuffled with a seed that combines the
// hyperparameter seed, which is mandatory, with the fingerprint of the data
// that fit receives: every training set has a permutation of its own.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "bayesnet/ensembles/BoostA2DE.h"
#include "bayesnet/ensembles/BoostAODE.h"
#include "bayesnet/ensembles/XBA2DE.h"
#include "bayesnet/ensembles/XBAODE.h"
#include "bayesnet/utils/Fingerprint.h"
#include "TestUtils.h"

using json = nlohmann::json;
using Catch::Matchers::ContainsSubstring;

namespace {
    using Maker = std::function<std::unique_ptr<bayesnet::BaseClassifier>()>;
    struct Model {
        std::string name;
        Maker make;
    };
    const std::vector<Model>& models()
    {
        static const std::vector<Model> all = {
            { "BoostAODE", []() { return std::make_unique<bayesnet::BoostAODE>(); } },
            { "BoostA2DE", []() { return std::make_unique<bayesnet::BoostA2DE>(); } },
            { "XBAODE", []() { return std::make_unique<bayesnet::XBAODE>(); } },
            { "XBA2DE", []() { return std::make_unique<bayesnet::XBA2DE>(); } },
        };
        return all;
    }
    // The note that publishes the seed the order was shuffled with
    std::string seed_note(const bayesnet::BaseClassifier& clf)
    {
        for (const auto& note : clf.getNotes()) {
            if (note.rfind("Random order:", 0) == 0) return note;
        }
        return "";
    }
    std::string expected_note(uint64_t seed, uint64_t fingerprint)
    {
        std::ostringstream text;
        text << "Random order: seed " << seed << ", fingerprint of the training data " << std::hex << std::setw(16) << std::setfill('0') << fingerprint
            << std::dec << ", shuffled with " << bayesnet::randomOrderSeed(seed, fingerprint);
        return text.str();
    }
    // The first half and the second half of the instances: two training sets
    // of the same dataset
    void halves(const RawDatasets& raw, std::vector<std::vector<int>>& X1, std::vector<int>& y1, std::vector<std::vector<int>>& X2, std::vector<int>& y2)
    {
        const size_t m = raw.yv.size();
        for (const auto& feature : raw.Xv) {
            X1.emplace_back();
            X2.emplace_back();
            for (size_t i = 0; i < m; ++i) (i % 2 == 0 ? X1 : X2).back().push_back(feature[i]);
        }
        for (size_t i = 0; i < m; ++i) (i % 2 == 0 ? y1 : y2).push_back(raw.yv[i]);
    }
}

TEST_CASE("The seed of the random order: combination with the fingerprint", "[Seed][Fingerprint]")
{
    // FNV-1a of the 8 bytes of the seed and the 8 of the fingerprint, folded to
    // 32 bits. Values from another implementation (Python)
    REQUIRE(bayesnet::randomOrderSeed(0, 0) == 3906960348u);
    REQUIRE(bayesnet::randomOrderSeed(1, 0) == 1959282133u);
    REQUIRE(bayesnet::randomOrderSeed(0, 1) == 1060455156u);
    REQUIRE(bayesnet::randomOrderSeed(271, 0x2d3301a2273f21d6ULL) == 2524193673u);
    REQUIRE(bayesnet::randomOrderSeed(0xffffffffffffffffULL, 0xffffffffffffffffULL) == 599891293u);
}
TEST_CASE("order = rand needs a seed, and a seed needs order = rand", "[Seed]")
{
    for (const auto& model : models()) {
        INFO(model.name);
        auto clf = model.make();
        // Without seed
        REQUIRE_THROWS_AS(clf->setHyperparameters({ {"order", "rand"} }), std::invalid_argument);
        REQUIRE_THROWS_WITH(clf->setHyperparameters({ {"order", "rand"} }), ContainsSubstring("seed"));
        // A seed with another order, given or by default, would have no effect
        REQUIRE_THROWS_AS(clf->setHyperparameters({ {"seed", 1} }), std::invalid_argument);
        REQUIRE_THROWS_AS(clf->setHyperparameters({ {"order", "desc"}, {"seed", 1} }), std::invalid_argument);
        REQUIRE_THROWS_AS(clf->setHyperparameters({ {"order", "asc"}, {"seed", 1} }), std::invalid_argument);
        REQUIRE_THROWS_WITH(clf->setHyperparameters({ {"order", "asc"}, {"seed", 1} }), ContainsSubstring("seed"));
        // What is not an integer, 0 or greater
        for (const json& bad : { json(-1), json(1.5), json("1"), json(true), json(nullptr) }) {
            INFO("seed: " << bad.dump());
            REQUIRE_THROWS_AS(clf->setHyperparameters({ {"order", "rand"}, {"seed", bad} }), std::invalid_argument);
        }
        // Both together are accepted, 0 too
        REQUIRE_NOTHROW(clf->setHyperparameters({ {"order", "rand"}, {"seed", 0} }));
        REQUIRE_NOTHROW(clf->setHyperparameters({ {"order", "rand"}, {"seed", 20261219} }));
        // Once it is rand, the seed can change on its own
        REQUIRE_NOTHROW(clf->setHyperparameters({ {"seed", 7} }));
        // and to leave rand is to leave the seed: nothing else is needed
        REQUIRE_NOTHROW(clf->setHyperparameters({ {"order", "desc"} }));
        REQUIRE_THROWS_AS(clf->setHyperparameters({ {"order", "rand"} }), std::invalid_argument);
    }
}
TEST_CASE("A rejected call changes nothing", "[Seed]")
{
    auto raw = RawDatasets("glass", true);
    for (const auto& model : models()) {
        INFO(model.name);
        auto reference = model.make();
        reference->setHyperparameters({ {"order", "asc"} });
        reference->fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        auto clf = model.make();
        clf->setHyperparameters({ {"order", "asc"} });
        REQUIRE_THROWS_AS(clf->setHyperparameters({ {"order", "rand"} }), std::invalid_argument);
        REQUIRE_THROWS_AS(clf->setHyperparameters({ {"seed", 3} }), std::invalid_argument);
        clf->fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        // Still asc, and no trace of a seed
        REQUIRE(clf->predict(raw.Xv) == reference->predict(raw.Xv));
        REQUIRE(clf->getNotes() == reference->getNotes());
        REQUIRE(seed_note(*clf).empty());
    }
}
TEST_CASE("The seed the order was shuffled with is in the notes", "[Seed]")
{
    auto raw = RawDatasets("glass", true);
    const uint64_t fingerprint = bayesnet::fingerprint(raw.Xv, raw.yv);
    for (const auto& model : models()) {
        // With and without the validation split of convergence: the
        // fingerprint is that of the data that fit receives
        for (bool convergence : { true, false }) {
            INFO(model.name << " convergence " << convergence);
            auto clf = model.make();
            clf->setHyperparameters({ {"order", "rand"}, {"seed", 17}, {"convergence", convergence} });
            clf->fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
            REQUIRE(seed_note(*clf) == expected_note(17, fingerprint));
            // The same from tensors
            auto fromTensors = model.make();
            fromTensors->setHyperparameters({ {"order", "rand"}, {"seed", 17}, {"convergence", convergence} });
            fromTensors->fit(raw.Xt, raw.yt, raw.features, raw.className, raw.states, raw.smoothing);
            REQUIRE(seed_note(*fromTensors) == expected_note(17, fingerprint));
        }
        // With another order there is no such note
        auto desc = model.make();
        desc->fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        REQUIRE(seed_note(*desc).empty());
    }
}
TEST_CASE("Same data and same seed, same model; another seed or another training set, another permutation", "[Seed]")
{
    auto raw = RawDatasets("glass", true);
    std::vector<std::vector<int>> X1, X2;
    std::vector<int> y1, y2;
    halves(raw, X1, y1, X2, y2);
    for (const auto& model : models()) {
        INFO(model.name);
        auto fitted = [&](int seed, std::vector<std::vector<int>>& X, std::vector<int>& y) {
            auto clf = model.make();
            clf->setHyperparameters({ {"order", "rand"}, {"seed", seed} });
            clf->fit(X, y, raw.features, raw.className, raw.states, raw.smoothing);
            return clf;
        };
        auto a = fitted(5, raw.Xv, raw.yv), b = fitted(5, raw.Xv, raw.yv);
        // The same model: the graph names every model of the ensemble in order
        REQUIRE(a->graph("seed") == b->graph("seed"));
        REQUIRE(a->getNotes() == b->getNotes());
        REQUIRE(a->predict_proba(raw.Xv) == b->predict_proba(raw.Xv));
        // Fitted again, the same
        a->fit(raw.Xv, raw.yv, raw.features, raw.className, raw.states, raw.smoothing);
        REQUIRE(a->graph("seed") == b->graph("seed"));
        REQUIRE(a->getNotes() == b->getNotes());
        // Another seed on the same data
        auto c = fitted(6, raw.Xv, raw.yv);
        REQUIRE(seed_note(*c) != seed_note(*a));
        // and the order is really another one: among a few seeds, not every
        // model answers the same
        bool different = c->predict_proba(raw.Xv) != a->predict_proba(raw.Xv);
        for (int other = 7; other < 12 && !different; ++other) {
            different = fitted(other, raw.Xv, raw.yv)->predict_proba(raw.Xv) != a->predict_proba(raw.Xv);
        }
        REQUIRE(different);
        // Two training sets of the same dataset with the same seed
        auto first = fitted(5, X1, y1), second = fitted(5, X2, y2);
        REQUIRE(seed_note(*first) == expected_note(5, bayesnet::fingerprint(X1, y1)));
        REQUIRE(seed_note(*second) == expected_note(5, bayesnet::fingerprint(X2, y2)));
        REQUIRE(seed_note(*first) != seed_note(*second));
    }
}
